"""FundStatePacket schema, pure offline builder, anonymizer, and anti-leakage gate."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from hl_quant.autopilot.caps import _compute_sleeve_hard_cap, _evaluate_promoted_pool_for_autopilot, fixed_sleeve_cap
from hl_quant.autopilot.config import (
    SLEEVE_REBALANCE_COST_BPS,
    AutopilotConfig,
    _EVENT_ALPHA_SLEEVES,
    _XSEC_ALPHA_SLEEVES,
)
from hl_quant.autopilot.evidence_allocation import _complete_daily_returns
from hl_quant.autopilot.expected_returns import _select_payback_return_series, estimate_sleeve_expected_apr_pct
from hl_quant.autopilot.portfolios.allocators import _aligned_return_matrix, _dated_daily_returns
from hl_quant.autopilot.rebalance_costs import RebalanceCosts
from hl_quant.autopilot.risk_budget import (
    MAX_ACTIVE_SLEEVE_WEIGHT,
    QUARANTINE,
    RESERVE,
    SAFETY_CEILINGS,
    XS,
    PaperRiskPolicy,
    coin_weights,
)
from hl_quant.autopilot.yield_stack import _compute_yield_stack_blended_apr
from hl_quant.common.io import dict_or_empty, read_json_safe, write_json_atomic
from hl_quant.common.num import as_float, as_int
from hl_quant.common.sealed_files import has_file
from hl_quant.common.state_io import exclusive_directory
from hl_quant.domain.sleeve_pnl import (
    LEGACY_SLEEVE_COSTS_KEYS,
    PNL_READER_ENGINES,
    SLEEVE_COSTS_KEY,
    SleevePnl,
    read_sleeve_pnl,
)
from hl_quant.domain.strategy_registry import STRATEGY_REGISTRY, telemetry_sleeve_folders
from hl_quant.portfolio.dvol_vrp_filter import evaluate_dvol_vrp_scale
from hl_quant.portfolio.shadow_sleeve_exposures import SHADOW_ORTHOGONAL_SLEEVE_FOLDERS
from hl_quant.portfolio.sleeve_trades import recent_sleeve_trades
from hl_quant.portfolio.yield_stack_mix import stack_leg_cost_bps

# 1.1: coin exposures are shares of the portfolio's own NAV (1.0: USD of the live fund's last orders).
# 1.2: costs, funding and positions come from the child books (null when a book does not report them, 1.0-1.1: always
# 0), the issuers of the Yield Stack, the executor's rebalance rules and the notional a dollar of a sleeve trades.
PACKET_VERSION = "1.2"
DAYS_PER_YEAR = 365.0
HLP_RESERVE = "hlp_savings_reserve"
YIELD_STACK = "hyperevm_yield_stack"
# ``min_rebalance_cost_deployed_frac`` of the live config, for packets that do not carry the executor's notional.
_MIN_DEPLOYED_BUY = 0.25
RISK_MODE = Literal["normal", "freeze", "defensive"]
ASSET_CLASS = Literal[
    "passive_fixed",
    "passive_reserve",
    "carry_arb",
    "xsec_alpha",
    "vol_mm",
    "directional",
]

_ENGINE_TO_ASSET_CLASS: dict[str, ASSET_CLASS] = {
    "carry": "carry_arb",
    "fixed_rate": "carry_arb",
    "xsec": "xsec_alpha",
    "pairs": "xsec_alpha",
    "event": "xsec_alpha",
    "mm": "vol_mm",
    "options": "vol_mm",
    "directional": "directional",
}


def _sleeve_asset_class(sleeve_id: str) -> ASSET_CLASS:
    if sleeve_id == "hyperevm_yield_stack":
        return "passive_fixed"
    if sleeve_id in ("tier0_lending_reserve", "hlp_savings_reserve", "uninvested_cash", "cash"):
        return "passive_reserve"
    if sleeve_id == "crisis_cta":
        return "directional"
    spec = STRATEGY_REGISTRY.resolve(sleeve_id)
    if spec is not None and spec.engine in _ENGINE_TO_ASSET_CLASS:
        return _ENGINE_TO_ASSET_CLASS[spec.engine]
    if "mm" in sleeve_id or "vrp" in sleeve_id:
        return "vol_mm"
    return "xsec_alpha"


_FORBIDDEN_SUBSTRINGS: tuple[str, ...] = (
    "pendle",
    "hyperevm",
    "hyperliquid",
    "binance",
    "okx",
    "bybit",
    "boros",
    "hip-3",
    "hip3",
    "hl_he65",
    "hl_he2",
    "hl_cur50",
    "promoted_alpha_pool",
    "tier0_lending_reserve",
)

_FORBIDDEN_TICKERS: tuple[str, ...] = (
    "BTC",
    "ETH",
    "SOL",
    "HYPE",
    "XRP",
    "DOGE",
    "SUI",
    "AVAX",
    "AAVE",
    "TAO",
    "ADA",
    "ARB",
    "UNI",
    "BNB",
    "LINK",
    "STRK",
    "WLD",
    "KPEPE",
    "ENA",
    "XMR",
)

_ISO_DATE_RE = re.compile(r"\b20\d{2}-\d{2}-\d{2}\b")
_UNIX_MS_RE = re.compile(r"(?<!\.)\b1[6-9]\d{11}\b")
_TICKER_RE = re.compile(r"\b(" + "|".join(_FORBIDDEN_TICKERS) + r")\b")


class SleeveMetricsWindow(BaseModel):
    model_config = ConfigDict(extra="ignore")

    days: int = 0
    return_pct: float = 0.0
    apr_pct: float = 0.0
    ann_vol_pct: float = 0.0
    sharpe: float = 0.0
    sortino: float = 0.0
    max_dd_pct: float = 0.0
    current_dd_pct: float = 0.0
    positive_days_pct: float = 0.0


class SleeveStateRow(BaseModel):
    model_config = ConfigDict(extra="ignore")

    sleeve_id: str
    asset_class: ASSET_CLASS
    current_weight: float = 0.0
    target_weight: float = 0.0
    allocation_usd: float = 0.0
    deployed_frac: float = 1.0
    windows: dict[str, SleeveMetricsWindow] = Field(default_factory=dict)
    h1_return_pct: float = 0.0
    h2_return_pct: float = 0.0
    # Totals of the sleeve's whole book since its start (not this portfolio's share); ``None``: not reported.
    # ``cum_basis_usd`` is the book's price P&L (basis, pairs, coins) before costs.
    cum_funding_usd: float | None = None
    cum_basis_usd: float | None = None
    cum_costs_usd: float | None = None
    fee_drag_ratio: float | None = None
    turnover_daily: float | None = None
    open_positions_count: int | None = None
    gross_leverage: float = 0.0
    expected_apr_pct: float = 0.0
    readiness_tier: str = "ready"
    graduation_stage: str | None = None
    quarantined: bool = False
    is_xs_cluster: bool = False
    is_passive: bool = False
    lockup_hours_remaining: float = 0.0
    # The part of ``current_weight`` the vault does not pay out yet. 0 in a packet recorded without it: the executor
    # holds the locked part back by itself, so an unknown lock is no reason to reject a decision.
    locked_weight: float = 0.0
    rebalance_cost_bps_oneway: float = 0.0
    # Notional the executor trades (and pays ``rebalance_cost_bps_oneway`` on) per $1 moved into / out of the sleeve.
    traded_notional_buy: float | None = None
    traded_notional_sell: float | None = None
    daily_returns_30d: list[float] = Field(default_factory=list)
    coin_exposures: dict[str, float] = Field(default_factory=dict)
    net_delta_frac: float = 0.0
    issuer_exposures: dict[str, float] = Field(default_factory=dict)
    # Set only while the drawdown brake holds this sleeve below ``max_active_sleeve_weight``, and for HLP: the most
    # the executor would buy.
    max_weight: float | None = None


class CrossSleeveStructure(BaseModel):
    model_config = ConfigDict(extra="ignore")

    corr_14d: dict[str, dict[str, float]] = Field(default_factory=dict)
    corr_30d: dict[str, dict[str, float]] = Field(default_factory=dict)
    effective_bets_n_eff: float = 1.0
    top_coin_net_exposure: dict[str, float] = Field(default_factory=dict)
    top_coin_gross_exposure: dict[str, float] = Field(default_factory=dict)
    yield_stack_issuers: dict[str, float] = Field(default_factory=dict)
    tier0_apr_pct: float = 4.5
    yield_stack_rates: dict[str, float] = Field(default_factory=dict)
    btc_dvol_vrp_pct: float | None = None


class RiskConstraintsPacket(BaseModel):
    model_config = ConfigDict(extra="ignore")

    xs_cap: float = 0.45
    cta_cap: float = 0.02
    coin_cap: float = 0.035
    net_delta_cap: float = 0.03
    max_active_sleeve_weight: float = 0.40
    min_tier0_weight: float = 0.05
    max_yield_stack_weight: float = 0.55
    max_step_per_rebal: float = 0.15
    quarantined_sleeves: list[str] = Field(default_factory=list)


class ExecutionRule(BaseModel):
    """The executor trades when one weight shifts by ``min_shift`` or all shifts add up to ``min_total_shift``."""

    model_config = ConfigDict(extra="ignore")

    min_shift: float
    min_total_shift: float | None = None
    cooldown_hours: float = 0.0
    # Until the pause after the last rebalance ends; a decision still in force then is executed.
    hours_left: float = 0.0


class ExecutionRulesPacket(BaseModel):
    """What the executor does with a decision (``rebalance_plan`` / ``rebalance_costs`` / ``rebalance_decision``)."""

    model_config = ConfigDict(extra="ignore")

    rotation: ExecutionRule
    # Capital leaving Tier-0 while no active sleeve is cut.
    from_reserve: ExecutionRule
    # A shift that costs nothing and raises the expected APR.
    free: ExecutionRule | None = None
    # Tier-0 holds more than its cap: a large outflow counts as ``from_reserve`` even next to a small cut.
    reserve_over_cap: bool = False
    # An active sleeve moves at most this much per rebalance, the rest of the shift is dropped.
    max_active_step: float | None = None
    # A decision that sells the Yield Stack is not executed at all until then (24 h after its last purchase) ...
    yield_stack_sale_hours_left: float = 0.0
    # ... nor when its expected gain does not repay the cost within this many days.
    yield_stack_sale_max_payback_days: float | None = None


class FundStatePacket(BaseModel):
    model_config = ConfigDict(extra="ignore")

    packet_version: str = PACKET_VERSION
    packet_hash: str = ""
    step_index: int = 0
    ts_ms: int | None = None
    relative_hour: float = 0.0
    hours_since_last_rebal: float = 0.0
    portfolio_nav_usd: float = 250_000.0
    current_drawdown_pct: float = 0.0
    risk_mode: RISK_MODE = "normal"
    anonymized: bool = False
    sleeves: list[SleeveStateRow] = Field(default_factory=list)
    cross_structure: CrossSleeveStructure = Field(default_factory=CrossSleeveStructure)
    constraints: RiskConstraintsPacket = Field(default_factory=RiskConstraintsPacket)
    execution: ExecutionRulesPacket | None = None


def reserve_sleeve_id(packet: FundStatePacket) -> str | None:
    """Tier-0: the sleeve that takes what the others leave.

    HLP is a passive reserve as well, but a risky pool with a 4-day lockup, and never stands in for it. Anonymized
    packets keep the order of the names, where Tier-0 comes after HLP.
    """
    passive = sorted(
        s.sleeve_id for s in packet.sleeves if s.asset_class == "passive_reserve" and s.sleeve_id != HLP_RESERVE
    )
    return RESERVE if RESERVE in passive else (passive[-1] if passive else None)


def move_cost_frac(row: SleeveStateRow, delta_weight: float) -> float:
    """Cost of changing a sleeve's weight by ``delta_weight``, as a share of NAV.

    Fees are paid on the notional traded, not on the margin behind it: an XS book at 1.2x gross holds 0.3 of its
    capital as margin.
    """
    quoted = row.traded_notional_buy if delta_weight > 0.0 else row.traded_notional_sell
    if quoted is None:  # a packet recorded before 1.2, or a synthetic one
        margin = max(_MIN_DEPLOYED_BUY, row.deployed_frac) if delta_weight > 0.0 else row.deployed_frac
        quoted = max(margin, row.gross_leverage) if row.deployed_frac > 0.0 else margin
    return abs(delta_weight) * quoted * (row.rebalance_cost_bps_oneway / 1e4)


def compute_packet_hash(packet: FundStatePacket) -> str:
    """Canonical SHA-256 hash over packet contents excluding ``packet_hash``."""
    data = packet.model_dump(mode="json")
    data.pop("packet_hash", None)
    raw = json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _safe_daily_track(info: Mapping[str, Any]) -> np.ndarray:
    full = info.get("full_returns")
    if isinstance(full, list) and len(full) >= 2:
        rets = [float(r) for r in full if isinstance(r, (int, float)) and math.isfinite(float(r))]
        raw_dts = info.get("full_returns_dt_hours")
        dts = [float(d) for d in raw_dts] if isinstance(raw_dts, list) and len(raw_dts) == len(rets) else None
    else:
        rets, dts = _select_payback_return_series(dict(info))
    if len(rets) < 2:
        return np.zeros(0, dtype=float)
    return np.asarray(_complete_daily_returns(rets, dts), dtype=float)


def _window_metrics(series: np.ndarray, *, tier0_apr_pct: float) -> SleeveMetricsWindow:
    n = int(series.size)
    if n == 0:
        return SleeveMetricsWindow()
    cum = float(np.prod(1.0 + series) - 1.0)
    ret_pct = cum * 100.0
    apr_pct = ((1.0 + cum) ** (DAYS_PER_YEAR / max(n, 1)) - 1.0) * 100.0 if cum > -0.99 else -100.0
    apr_pct = max(-100.0, min(500.0, apr_pct))
    sd = float(np.std(series, ddof=1)) if n >= 2 else 0.0
    rf_daily = max(0.0, tier0_apr_pct) / 100.0 / DAYS_PER_YEAR
    excess = series - rf_daily
    ann_vol = sd * math.sqrt(DAYS_PER_YEAR) * 100.0
    sharpe = (float(np.mean(excess)) / sd * math.sqrt(DAYS_PER_YEAR)) if sd > 1e-12 else 0.0
    downside = excess[excess < 0.0]
    down_sd = float(np.sqrt(np.mean(np.square(downside)))) if downside.size > 0 else 0.0
    sortino = (float(np.mean(excess)) / down_sd * math.sqrt(DAYS_PER_YEAR)) if down_sd > 1e-12 else sharpe
    curve = np.cumprod(1.0 + series)
    peaks = np.maximum.accumulate(np.concatenate(([1.0], curve)))[1:]
    dds = 1.0 - curve / np.maximum(peaks, 1e-12)
    max_dd = float(np.max(dds)) * 100.0 if dds.size else 0.0
    cur_dd = float(dds[-1]) * 100.0 if dds.size else 0.0
    pos_pct = float(np.mean(series > 0.0)) * 100.0
    return SleeveMetricsWindow(
        days=n,
        return_pct=round(ret_pct, 4),
        apr_pct=round(apr_pct, 4),
        ann_vol_pct=round(ann_vol, 4),
        sharpe=round(max(-20.0, min(20.0, sharpe)), 4),
        sortino=round(max(-20.0, min(20.0, sortino)), 4),
        max_dd_pct=round(max_dd, 4),
        current_dd_pct=round(cur_dd, 4),
        positive_days_pct=round(pos_pct, 2),
    )


def _corr_matrix(
    tracks: Mapping[str, np.ndarray], window_days: int, dated: Mapping[str, dict[str, float]] | None = None
) -> tuple[dict[str, dict[str, float]], float]:
    """Correlations over the same calendar days when the tracks are dated, else over their last days."""
    eligible = sorted(k for k, arr in tracks.items() if arr.size >= max(3, min(window_days, 7)))
    if len(eligible) < 2:
        n_eff = float(len(eligible)) if eligible else 1.0
        return {k: {k: 1.0} for k in eligible}, round(n_eff, 4)
    n = min(window_days, *(int(tracks[k].size) for k in eligible))
    if n < 3:
        return {k: {k: 1.0} for k in eligible}, float(len(eligible))
    mat, n = _aligned_return_matrix(
        eligible, {k: tracks[k][-n:] for k in eligible}, dict(dated or {}), lookback_days=n, min_days=min(n, 7)
    )
    p = mat.shape[1]
    stds = np.std(mat, axis=0, ddof=1)
    valid = stds > 1e-12
    z = np.zeros_like(mat, dtype=float)
    z[:, valid] = (mat[:, valid] - np.mean(mat[:, valid], axis=0)) / stds[valid]
    sample_corr = (z.T @ z) / max(n - 1, 1)
    sample_corr = np.clip(sample_corr, -1.0, 1.0)
    sample_corr[~valid, :] = 0.0
    sample_corr[:, ~valid] = 0.0
    np.fill_diagonal(sample_corr, 1.0)
    # Bounded finite-sample shrinkage toward Identity on standardized returns
    # (prevents heterogeneous-vol Ledoit-Wolf from collapsing correlations to +/-0.02).
    alpha = min(0.50, max(0.10, p / (p + 2.0 * n)))
    corr = (1.0 - alpha) * sample_corr + alpha * np.eye(p, dtype=float)
    corr = 0.5 * (corr + corr.T)
    corr = np.clip(corr, -1.0, 1.0)
    np.fill_diagonal(corr, 1.0)
    out: dict[str, dict[str, float]] = {}
    for i, a in enumerate(eligible):
        out[a] = {b: round(float(corr[i, j]), 4) for j, b in enumerate(eligible)}
    eigvals = np.maximum(np.linalg.eigvalsh(corr), 0.0)
    s1 = float(np.sum(eigvals))
    s2 = float(np.sum(np.square(eigvals)))
    n_eff = (s1 * s1 / s2) if s2 > 1e-12 else 1.0
    return out, round(n_eff, 4)


def _risk_mode_from_state(state: Mapping[str, Any]) -> RISK_MODE:
    rt = state.get("risk_telemetry") or {}
    lb = rt.get("loss_budget") or {}
    mode = str(lb.get("mode") or rt.get("risk_mode") or "normal").strip().lower()
    if mode in ("freeze", "defensive", "normal"):
        return mode  # type: ignore[return-value]
    return "normal"


def _coin_exposures_from_netting(netting_snapshot: Mapping[str, Any] | None) -> tuple[dict[str, float], dict[str, float]]:
    if not isinstance(netting_snapshot, Mapping):
        return {}, {}
    net_map: dict[str, float] = {}
    gross_map: dict[str, float] = {}
    pre = netting_snapshot.get("pretrade_net_deltas") or {}
    if isinstance(pre, Mapping):
        raw_net = pre.get("net_targets_by_coin") or {}
        if isinstance(raw_net, Mapping):
            for coin, val in raw_net.items():
                net_map[str(coin)] = round(as_float(val), 4)
    per_coin = netting_snapshot.get("per_coin") or []
    if isinstance(per_coin, list):
        for item in per_coin:
            if not isinstance(item, Mapping):
                continue
            coin = str(item.get("coin") or "")
            if not coin:
                continue
            gross_map[coin] = round(abs(as_float(item.get("gross_usd", item.get("gross_notional_usd")))), 4)
            if coin not in net_map:
                net_map[coin] = round(as_float(item.get("net_usd", item.get("net_notional_usd"))), 4)
    top_net = dict(sorted(net_map.items(), key=lambda kv: -abs(kv[1]))[:10])
    top_gross = dict(sorted(gross_map.items(), key=lambda kv: -abs(kv[1]))[:10])
    return top_net, top_gross


def _own_coin_exposures(
    exposures: Mapping[str, Mapping[str, float]], state: Mapping[str, Any], nav: float
) -> tuple[dict[str, float], dict[str, float]]:
    """``(net, gross)`` of the ten largest coins this portfolio holds, as shares of its NAV (the caps' unit)."""
    weights = {str(k): max(0.0, as_float(v)) for k, v in (state.get("actual_weights") or {}).items()}
    for name, usd in (state.get("portable_alpha_overlay_usd") or {}).items():
        weights[str(name)] = weights.get(str(name), 0.0) + max(0.0, as_float(usd)) / nav
    held = {name: dict(legs) for name, legs in exposures.items() if weights.get(name, 0.0) > 0.0}
    net = coin_weights(weights, held)
    gross = coin_weights(weights, {name: {c: abs(v) for c, v in legs.items()} for name, legs in held.items()})

    def top(values: dict[str, float]) -> dict[str, float]:
        ranked = sorted(values.items(), key=lambda kv: (-abs(kv[1]), kv[0]))[:10]
        return {coin: round(v, 6) for coin, v in ranked if abs(v) >= 1e-6}

    return top(net), top(gross)


def read_book_ledgers(data_root: Path) -> dict[str, SleevePnl]:
    """Funding, price P&L and costs every child book has booked since its start, from the checkpoints the tick reads."""
    out: dict[str, SleevePnl] = {}
    for name, folder in {**telemetry_sleeve_folders(), **SHADOW_ORTHOGONAL_SLEEVE_FOLDERS}.items():
        spec = STRATEGY_REGISTRY.resolve(name)
        if spec is None or spec.engine not in PNL_READER_ENGINES:
            continue
        doc = read_json_safe(Path(data_root) / folder / "state.json")
        if isinstance(doc, dict) and any(key in doc for key in (SLEEVE_COSTS_KEY, *LEGACY_SLEEVE_COSTS_KEYS)):
            out[name] = read_sleeve_pnl(
                spec.engine,
                doc,
                equity_usd=as_float(doc.get("equity_usd")),
                starting_capital_usd=as_float(doc.get("starting_capital_usd")),
            )
    return out


def _reported(info: Mapping[str, Any], *keys: str) -> float | None:
    raw = next((info[key] for key in keys if info.get(key) is not None), None)
    return None if raw is None else as_float(raw)


def _book_totals(info: Mapping[str, Any], book: SleevePnl | None) -> dict[str, float | None]:
    """The ledger columns of a packet row; a figure nobody reports stays ``None``."""
    funding = book.funding_usd if book is not None else _reported(info, "cum_funding_usd")
    price = book.price_usd if book is not None else _reported(info, "cum_basis_usd")
    costs = book.costs_usd if book is not None else _reported(info, "cum_costs_usd", "cum_cost_usd")
    gross = _reported(info, "gross_pnl_usd")
    if gross is None and book is not None:
        gross = None if price is None else book.gross_alpha_usd
    elif gross is None:
        gross = abs(funding or 0.0) + abs(price or 0.0)
    return {
        "cum_funding_usd": None if funding is None else round(funding, 2),
        "cum_basis_usd": None if price is None else round(price, 2),
        "cum_costs_usd": None if costs is None else round(abs(costs), 2),
        "fee_drag_ratio": None
        if costs is None or gross is None
        else round(min(10.0, abs(costs) / max(abs(gross), 1.0)), 4),
    }


def _execution_rules(
    cfg: AutopilotConfig, state: Mapping[str, Any], *, ts_ms: int, tier0_weight: float
) -> ExecutionRulesPacket:
    """The executor's bands and pauses at ``ts_ms``, the way ``rebalance_plan._rebalance_bands`` applies them."""
    last_ms = max(as_int(state.get("last_rebalance_ms")), as_int(state.get("last_rebalance_ts_ms")))
    since_h = (ts_ms - last_ms) / 3_600_000.0 if ts_ms > 0 and last_ms > 0 else math.inf

    def rule(min_shift_pct: float, pause_h: float) -> ExecutionRule:
        total = float(cfg.rebalance_l1_deadband_pct)
        jitter_h = min(max(0.0, float(cfg.rebalance_cooldown_jitter_minutes)) / 60.0, 0.25 * pause_h)
        return ExecutionRule(
            min_shift=round(min_shift_pct / 100.0, 6),
            min_total_shift=round(max(total, min_shift_pct) / 100.0, 6) if total > 0.0 else None,
            cooldown_hours=pause_h,
            hours_left=round(max(0.0, pause_h - jitter_h - since_h), 2),
        )

    pause_h = max(0.0, float(cfg.min_rebalance_interval_hours))
    reserve_band = float(cfg.reserve_to_alpha_deadband_pct) or float(cfg.rebalance_deadband_pct)
    free_h = float(cfg.zero_cost_rebalance_min_interval_hours)
    free_band = min(float(cfg.zero_cost_rebalance_deadband_pct) or math.inf, float(cfg.rebalance_deadband_pct))
    trades = recent_sleeve_trades(dict(state), last_rebal_ms=last_ms)
    stack_bought_ms = as_int((trades.get(YIELD_STACK) or {}).get("buy"))
    paid_stack = float(cfg.yield_stack_rebalance_cost_bps) > 0.0
    return ExecutionRulesPacket(
        rotation=rule(float(cfg.rebalance_deadband_pct), pause_h),
        from_reserve=rule(reserve_band, min(pause_h, float(cfg.reserve_to_alpha_cooldown_hours) or pause_h)),
        free=rule(free_band, free_h) if free_h > 0.0 else None,
        reserve_over_cap=cfg.max_tier0_reserve_weight < 0.999
        and tier0_weight > cfg.max_tier0_reserve_weight + reserve_band / 100.0,
        max_active_step=float(cfg.max_rebalance_step_weight) or None,
        yield_stack_sale_hours_left=round(max(0.0, 24.0 - (ts_ms - stack_bought_ms) / 3_600_000.0), 2)
        if paid_stack and stack_bought_ms > 0 and ts_ms > 0
        else 0.0,
        yield_stack_sale_max_payback_days=max(float(cfg.yield_stack_switch_payback_days) * 2.0, 28.0)
        if paid_stack
        else None,
    )


def _hlp_lockup(state: Mapping[str, Any], cfg: AutopilotConfig, *, nav: float, ts_ms: int) -> tuple[float, float]:
    """``(hours left, weight)`` of the HLP deposits still inside the lockup, the only vault that has one.

    Counted as the executor does before it sells (``FundHoldings.locked_hlp_weight``): each deposit is free on its own
    date, and a lock below its dust limit holds nothing back.
    """
    at = ts_ms if ts_ms > 0 else as_int(state.get("last_tick_ms"))
    weight = max(0.0, as_float(dict_or_empty(state.get("actual_weights")).get(HLP_RESERVE)))
    gross = as_float(state.get("gross_equity_usd"), nav)
    deposits = [(as_int(t.get("ts_ms")), as_float(t.get("amount_usd"))) for t in state.get("hlp_tranches") or [] if isinstance(t, Mapping)]
    if not deposits:
        deposits = [(as_int(state.get("hlp_last_deposit_ts_ms")), weight * gross)]
    lockup_ms = max(0.0, cfg.hlp_lockup_hours) * 3_600_000.0
    locked = {ms: usd for ms, usd in deposits if ms > 0 and usd > 0.0 and at - ms < lockup_ms}
    total = sum(max(0.0, usd) for _ms, usd in deposits)
    share = sum(usd for ms, usd in deposits if ms in locked) / total if total > 0.0 else 0.0
    if share * weight * gross < max(10.0, 0.0005 * gross):
        return 0.0, 0.0
    return min(lockup_ms, lockup_ms - (at - max(locked))) / 3_600_000.0, share * weight


def build_fund_state_packet(
    *,
    sleeves: Mapping[str, Mapping[str, Any]],
    state: Mapping[str, Any],
    cfg: AutopilotConfig,
    policy: PaperRiskPolicy | None = None,
    ts_ms: int = 0,
    step_index: int = 0,
    relative_hour: float = 0.0,
    netting_snapshot: Mapping[str, Any] | None = None,
    sleeve_exposures: Mapping[str, Mapping[str, float]] | None = None,
    allowed_sleeves: Sequence[str] | None = None,
    btc_dvol: float | None = None,
    daily_closes: Mapping[str, Sequence[float]] | None = None,
    books: Mapping[str, SleevePnl] | None = None,
) -> FundStatePacket:
    """Build a deterministic, offline ``FundStatePacket`` from frozen tick inputs.

    ``sleeve_exposures`` is the signed coin exposure per $1 of each sleeve, the reading the executor's own coin
    and net delta caps use. With it the packet shows this portfolio's coins, and the validator can check the caps.
    ``books`` are the ledgers of the child books (``read_book_ledgers``).
    """
    tier0_info = sleeves.get(RESERVE) or {}
    tier0_apr = max(0.0, as_float(tier0_info.get("apr_pct"), cfg.default_tier0_lending_apr_pct))
    nav = max(1.0, as_float(state.get("net_equity_usd"), cfg.starting_capital_usd))
    actual_w = state.get("actual_weights") or {}
    target_w = state.get("target_weights") or {}
    alloc_usd = state.get("sleeve_allocations_usd") or {}
    ys_info_pre = sleeves.get("hyperevm_yield_stack") or {}
    ys_apr_state = as_float(state.get("yield_stack_apr_pct"), 0.0)
    if ys_apr_state > 0.0:
        ys_apr = ys_apr_state
    else:
        ys_w_ref = max(as_float(actual_w.get("hyperevm_yield_stack"), 0.0), float(cfg.max_yield_stack_weight), 0.10)
        ys_blended, _ = _compute_yield_stack_blended_apr(cfg, dict(tier0_info), ys_w_ref)
        ys_apr = ys_blended if ys_blended > 0.0 else as_float(ys_info_pre.get("apr_pct"), 0.0)
    last_rebal_ms = as_int(state.get("last_rebalance_ms"), 0)
    hours_since_rebal = max(0.0, (ts_ms - last_rebal_ms) / 3_600_000.0) if ts_ms > 0 and last_rebal_ms > 0 else 0.0

    net_share = as_float(state.get("net_share_price"), 1.0)
    hwm_share = max(net_share, as_float(state.get("hwm_net_share_price"), 1.0))
    cur_dd_pct = round(max(0.0, (1.0 - net_share / max(hwm_share, 1e-12)) * 100.0), 4)

    passive_set = {RESERVE, YIELD_STACK, HLP_RESERVE}
    allowed_set = set(allowed_sleeves) | passive_set if allowed_sleeves else None
    # The executor buys HLP up to ``target_hlp_reserve_weight`` only. A model shown more asks for it, the book never
    # gets there, and the missing weight keeps starting empty rebalances and their cooldown.
    hlp_room = max(0.0, min(float(cfg.target_hlp_reserve_weight), float(cfg.max_hlp_reserve_weight)))
    hidden = {"uninvested_cash", "cash"}
    if hlp_room <= 1e-6 and as_float(actual_w.get(HLP_RESERVE)) <= 1e-6:
        hidden.add(HLP_RESERVE)
    sleeve_names = sorted(
        k
        for k in (set(sleeves.keys()) | set(actual_w.keys()) | set(target_w.keys()))
        if k not in hidden and (allowed_set is None or k in allowed_set)
    )

    sleeves_dict: dict[str, dict[str, Any]] = {str(k): dict(v) for k, v in sleeves.items()}
    rebal_costs = RebalanceCosts(cfg=cfg, sleeves=sleeves_dict, gross_before_rebal=nav)
    stack_mix = {
        str(k): round(as_float(v), 6)
        for k, v in dict_or_empty(state.get("yield_stack_held_mix")).items()
        if as_float(v) > 1e-6
    }
    tracks: dict[str, np.ndarray] = {}
    rows: list[SleeveStateRow] = []
    for name in sleeve_names:
        info = sleeves_dict.get(name) or {}
        track = _safe_daily_track(info)
        tracks[name] = track
        windows = {
            "24h": _window_metrics(track[-1:], tier0_apr_pct=tier0_apr),
            "7d": _window_metrics(track[-7:], tier0_apr_pct=tier0_apr),
            "14d": _window_metrics(track[-14:], tier0_apr_pct=tier0_apr),
            "30d": _window_metrics(track[-30:], tier0_apr_pct=tier0_apr),
            "all": _window_metrics(track, tier0_apr_pct=tier0_apr),
        }
        half = track.size // 2
        h1 = float(np.prod(1.0 + track[:half]) - 1.0) * 100.0 if half >= 1 else 0.0
        h2 = float(np.prod(1.0 + track[half:]) - 1.0) * 100.0 if track.size - half >= 1 else 0.0
        turnover = _reported(info, "turnover_daily")
        positions = _reported(info, "open_positions_count", "open_positions", "positions_count")
        reb_bps = (
            stack_leg_cost_bps(
                cfg, state.get("yield_stack_held_mix") or {}, state.get("yield_stack_held_lots") or {}
            )
            if name == "hyperevm_yield_stack"
            else 0.0
            if name == RESERVE
            else float(SLEEVE_REBALANCE_COST_BPS.get(name, cfg.rebalance_cost_bps))
        )
        if name == RESERVE:
            expected_apr = tier0_apr
        elif name == "hyperevm_yield_stack" and ys_apr > 0.0:
            expected_apr = ys_apr
        else:
            has_obs_inputs = (
                info.get("apr_pct") is not None
                or bool(info.get("returns"))
                or bool(info.get("full_returns"))
                or (
                    name in (_XSEC_ALPHA_SLEEVES | _EVENT_ALPHA_SLEEVES)
                    and as_float(info.get("equity_usd"), 0.0) > 0.0
                    and as_float(info.get("starting_capital_usd"), 0.0) > 0.0
                )
            )
            if has_obs_inputs:
                expected_apr = estimate_sleeve_expected_apr_pct(
                    name, sleeves_dict, cfg=cfg, tier0_apr_pct=tier0_apr
                )
            else:
                expected_apr = as_float(
                    info.get("expected_net_apr_pct"),
                    windows["30d"].apr_pct if windows["30d"].days >= 3 else 0.0,
                )
        grad_stage: str | None = None
        if name == "promoted_alpha_pool_paper" and (
            isinstance(info.get("pool_tick_metrics"), Mapping)
            or isinstance(info.get("graduation"), Mapping)
            or "active_models" in info
        ):
            grad_stage = str(_evaluate_promoted_pool_for_autopilot(dict(info), cfg).get("stage") or "") or None
        lockup_h, locked_w = _hlp_lockup(state, cfg, nav=nav, ts_ms=ts_ms) if name == HLP_RESERVE else (0.0, 0.0)
        coin_exp = (sleeve_exposures or {}).get(name) or info.get("coin_exposures")
        parsed_coin_exp = (
            {str(c): round(as_float(v), 6) for c, v in coin_exp.items()}
            if isinstance(coin_exp, Mapping)
            else {}
        )
        net_frac = sum(parsed_coin_exp.values()) if sleeve_exposures is not None else as_float(info.get("net_delta_frac"))
        own_cap = fixed_sleeve_cap(name, cfg)
        braked_cap: float | None = None
        if own_cap is not None:
            hard_cap = _compute_sleeve_hard_cap(
                name, sleeves_dict, cfg=cfg, internal_hlp_share=0.0, sa_confirmed=False, ma_confirmed=False
            )
            braked_cap = round(hard_cap, 6) if hard_cap < own_cap - 1e-9 else None
        elif name == HLP_RESERVE:
            braked_cap = round(hlp_room, 6)
        issuer_exp = info.get("issuer_exposures") or (stack_mix if name == YIELD_STACK else None)
        parsed_issuer_exp = (
            {str(c): round(as_float(v), 6) for c, v in issuer_exp.items()}
            if isinstance(issuer_exp, Mapping)
            else {}
        )
        rows.append(
            SleeveStateRow(
                sleeve_id=name,
                asset_class=_sleeve_asset_class(name),
                current_weight=round(max(0.0, as_float(actual_w.get(name))), 6),
                target_weight=round(max(0.0, as_float(target_w.get(name))), 6),
                allocation_usd=round(max(0.0, as_float(alloc_usd.get(name), as_float(actual_w.get(name)) * nav)), 2),
                deployed_frac=round(max(0.0, min(1.0, as_float(info.get("deployed_frac"), 1.0))), 4),
                windows=windows,
                h1_return_pct=round(h1, 4),
                h2_return_pct=round(h2, 4),
                **_book_totals(info, (books or {}).get(name)),
                turnover_daily=None if turnover is None else round(max(0.0, turnover), 4),
                open_positions_count=None if positions is None else max(0, int(positions)),
                gross_leverage=round(max(0.0, as_float(info.get("gross_leverage", info.get("leverage")))), 4),
                expected_apr_pct=round(max(-100.0, min(200.0, expected_apr)), 4),
                readiness_tier=str(info.get("readiness_tier") or "ready"),
                graduation_stage=grad_stage,
                quarantined=name in QUARANTINE,
                is_xs_cluster=name in XS,
                is_passive=name in passive_set,
                lockup_hours_remaining=round(lockup_h, 2),
                locked_weight=round(locked_w, 6),
                rebalance_cost_bps_oneway=round(max(0.0, reb_bps), 3),
                traded_notional_buy=1.0
                if name in passive_set
                else round(rebal_costs.traded_notional_per_usd(name, 1.0, 0.0), 4),
                traded_notional_sell=1.0
                if name in passive_set
                else round(rebal_costs.traded_notional_per_usd(name, 0.0, 1.0), 4),
                daily_returns_30d=[round(float(x), 8) for x in track[-30:].tolist()],
                coin_exposures=parsed_coin_exp,
                net_delta_frac=round(net_frac, 6),
                issuer_exposures=parsed_issuer_exp,
                max_weight=braked_cap,
            )
        )

    dated = {name: _dated_daily_returns(sleeves_dict.get(name) or {}) for name in sleeve_names}
    corr_14d, _ = _corr_matrix(tracks, 14, dated)
    corr_30d, n_eff = _corr_matrix(tracks, 30, dated)
    top_net, top_gross = (
        _coin_exposures_from_netting(netting_snapshot)
        if sleeve_exposures is None
        else _own_coin_exposures(sleeve_exposures, state, nav)
    )

    ys_info = sleeves.get("hyperevm_yield_stack") or {}
    ys_rates_raw = ys_info.get("yield_stack_protocol_aprs") or tier0_info.get("yield_stack_protocol_aprs") or {}
    ys_rates = (
        {str(k): round(as_float(v), 4) for k, v in ys_rates_raw.items()}
        if isinstance(ys_rates_raw, Mapping)
        else {}
    )
    ys_issuers_raw = (
        ys_info.get("issuer_shares") or tier0_info.get("yield_stack_issuer_shares") or stack_mix
    )
    ys_issuers = (
        {str(k): round(as_float(v), 4) for k, v in ys_issuers_raw.items()}
        if isinstance(ys_issuers_raw, Mapping)
        else {}
    )
    vrp_diag = evaluate_dvol_vrp_scale(btc_dvol=btc_dvol, daily_closes=daily_closes)
    btc_dvol_vrp_pct = vrp_diag["vrp_pct"] if vrp_diag["vrp_pct"] is not None else None

    eff_xs = float(policy.xs_cap) if policy is not None else float(SAFETY_CEILINGS["xs_cap"])
    eff_cta = float(policy.cta_cap) if policy is not None else float(SAFETY_CEILINGS["cta_cap"])
    eff_coin = float(policy.coin_cap) if policy is not None else float(SAFETY_CEILINGS["coin_cap"])
    eff_nd = float(policy.net_delta_cap) if policy is not None else float(SAFETY_CEILINGS["net_delta_cap"])

    pkt = FundStatePacket(
        packet_version=PACKET_VERSION,
        step_index=step_index,
        ts_ms=ts_ms if ts_ms > 0 else None,
        relative_hour=round(float(relative_hour), 2),
        hours_since_last_rebal=round(hours_since_rebal, 2),
        portfolio_nav_usd=round(nav, 2),
        current_drawdown_pct=cur_dd_pct,
        risk_mode=_risk_mode_from_state(state),
        anonymized=False,
        sleeves=rows,
        cross_structure=CrossSleeveStructure(
            corr_14d=corr_14d,
            corr_30d=corr_30d,
            effective_bets_n_eff=n_eff,
            top_coin_net_exposure=top_net,
            top_coin_gross_exposure=top_gross,
            yield_stack_issuers=ys_issuers,
            tier0_apr_pct=round(tier0_apr, 4),
            yield_stack_rates=ys_rates,
            btc_dvol_vrp_pct=btc_dvol_vrp_pct,
        ),
        constraints=RiskConstraintsPacket(
            xs_cap=min(eff_xs, float(SAFETY_CEILINGS["xs_cap"])),
            cta_cap=min(eff_cta, float(SAFETY_CEILINGS["cta_cap"])),
            coin_cap=min(eff_coin, float(SAFETY_CEILINGS["coin_cap"])),
            net_delta_cap=min(eff_nd, float(SAFETY_CEILINGS["net_delta_cap"])),
            max_active_sleeve_weight=float(MAX_ACTIVE_SLEEVE_WEIGHT),
            min_tier0_weight=float(cfg.min_tier0_reserve_weight),
            max_yield_stack_weight=float(cfg.max_yield_stack_weight),
            max_step_per_rebal=0.15,
            quarantined_sleeves=sorted(k for k in sleeve_names if k in QUARANTINE),
        ),
        execution=_execution_rules(cfg, state, ts_ms=ts_ms, tier0_weight=as_float(actual_w.get(RESERVE))),
    )
    return pkt.model_copy(update={"packet_hash": compute_packet_hash(pkt)})


def anonymize_packet(packet: FundStatePacket) -> tuple[FundStatePacket, dict[str, str]]:
    """Strip sleeve names, dates, timestamps, tickers, and protocol names for public benchmarking."""
    sorted_ids = sorted(s.sleeve_id for s in packet.sleeves)
    sleeve_map = {sid: f"sleeve_{idx + 1:02d}" for idx, sid in enumerate(sorted_ids)}

    coins: set[str] = set(packet.cross_structure.top_coin_net_exposure.keys()) | set(
        packet.cross_structure.top_coin_gross_exposure.keys()
    )
    issuers: set[str] = set(packet.cross_structure.yield_stack_issuers.keys()) | set(
        packet.cross_structure.yield_stack_rates.keys()
    )
    for row in packet.sleeves:
        coins.update(row.coin_exposures.keys())
        issuers.update(row.issuer_exposures.keys())
    coin_map = {c: f"asset_{idx + 1:02d}" for idx, c in enumerate(sorted(coins))}
    issuer_map = {k: f"issuer_{idx + 1:02d}" for idx, k in enumerate(sorted(issuers))}

    anon_sleeves = [
        row.model_copy(
            update={
                "sleeve_id": sleeve_map[row.sleeve_id],
                "coin_exposures": {coin_map[c]: v for c, v in sorted(row.coin_exposures.items())},
                "issuer_exposures": {issuer_map[k]: v for k, v in sorted(row.issuer_exposures.items())},
            }
        )
        for row in sorted(packet.sleeves, key=lambda r: sleeve_map[r.sleeve_id])
    ]

    def _remap_corr(mat: dict[str, dict[str, float]]) -> dict[str, dict[str, float]]:
        return {
            sleeve_map[a]: {sleeve_map[b]: val for b, val in sorted(cols.items()) if b in sleeve_map}
            for a, cols in sorted(mat.items())
            if a in sleeve_map
        }

    anon_cross = CrossSleeveStructure(
        corr_14d=_remap_corr(packet.cross_structure.corr_14d),
        corr_30d=_remap_corr(packet.cross_structure.corr_30d),
        effective_bets_n_eff=packet.cross_structure.effective_bets_n_eff,
        top_coin_net_exposure={
            coin_map[c]: v for c, v in packet.cross_structure.top_coin_net_exposure.items() if c in coin_map
        },
        top_coin_gross_exposure={
            coin_map[c]: v for c, v in packet.cross_structure.top_coin_gross_exposure.items() if c in coin_map
        },
        yield_stack_issuers={
            issuer_map[k]: v for k, v in packet.cross_structure.yield_stack_issuers.items() if k in issuer_map
        },
        tier0_apr_pct=packet.cross_structure.tier0_apr_pct,
        yield_stack_rates={
            issuer_map[k]: v for k, v in packet.cross_structure.yield_stack_rates.items() if k in issuer_map
        },
        btc_dvol_vrp_pct=packet.cross_structure.btc_dvol_vrp_pct,
    )
    anon_constraints = packet.constraints.model_copy(
        update={
            "quarantined_sleeves": sorted(
                sleeve_map[s] for s in packet.constraints.quarantined_sleeves if s in sleeve_map
            )
        }
    )
    anon_pkt = packet.model_copy(
        update={
            "ts_ms": None,
            "anonymized": True,
            "sleeves": anon_sleeves,
            "cross_structure": anon_cross,
            "constraints": anon_constraints,
        }
    )
    anon_pkt = anon_pkt.model_copy(update={"packet_hash": compute_packet_hash(anon_pkt)})
    return anon_pkt, sleeve_map


def assert_anonymized_clean(payload: Any) -> None:
    """Raise ``ValueError`` if serialized payload leaks dates, unix timestamps, tickers, or protocol names."""
    if isinstance(payload, BaseModel):
        raw = payload.model_dump_json()
    else:
        raw = json.dumps(payload, ensure_ascii=True, default=str)
    lower = raw.lower()
    for token in _FORBIDDEN_SUBSTRINGS:
        if token in lower:
            raise ValueError(f"Anonymization leak: forbidden token {token!r}")
    if _ISO_DATE_RE.search(raw):
        raise ValueError("Anonymization leak: ISO date detected")
    if _UNIX_MS_RE.search(raw):
        raise ValueError("Anonymization leak: unix millisecond timestamp detected")
    ticker_hit = _TICKER_RE.search(raw)
    if ticker_hit:
        raise ValueError(f"Anonymization leak: asset ticker {ticker_hit.group(0)!r}")


def record_episode_snapshot(data_root: Path, packet: FundStatePacket, *, ts_ms: int, overwrite: bool = True) -> Path:
    """Atomically archive a live packet and its anonymized twin (without reverse ID map)."""
    day_str = datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d")
    out_path = Path(data_root) / "hl_ai_council" / "episodes" / day_str / f"{int(ts_ms)}.json"
    # ``closed_days`` compresses the folder under the same lock: a write in the middle of that would be deleted.
    with exclusive_directory(out_path.parent):
        if not overwrite and has_file(out_path):
            return out_path
        anon_pkt, _ = anonymize_packet(packet)
        assert_anonymized_clean(anon_pkt)
        write_json_atomic(
            out_path,
            {
                "version": PACKET_VERSION,
                "ts_ms": int(ts_ms),
                "packet": packet.model_dump(mode="json"),
                "anonymized_packet": anon_pkt.model_dump(mode="json"),
            },
        )
    return out_path
