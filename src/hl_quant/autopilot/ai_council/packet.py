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
from hl_quant.common.io import write_json_atomic
from hl_quant.common.num import as_float, as_int
from hl_quant.domain.strategy_registry import STRATEGY_REGISTRY
from hl_quant.portfolio.dvol_vrp_filter import evaluate_dvol_vrp_scale
from hl_quant.portfolio.yield_stack_mix import stack_leg_cost_bps

# 1.1: coin exposures are shares of the portfolio's own NAV (1.0: USD of the live fund's last orders).
PACKET_VERSION = "1.1"
DAYS_PER_YEAR = 365.0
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
    cum_funding_usd: float = 0.0
    cum_basis_usd: float = 0.0
    cum_costs_usd: float = 0.0
    fee_drag_ratio: float = 0.0
    turnover_daily: float = 0.0
    open_positions_count: int = 0
    gross_leverage: float = 0.0
    expected_apr_pct: float = 0.0
    readiness_tier: str = "ready"
    graduation_stage: str | None = None
    quarantined: bool = False
    is_xs_cluster: bool = False
    is_passive: bool = False
    lockup_hours_remaining: float = 0.0
    rebalance_cost_bps_oneway: float = 0.0
    daily_returns_30d: list[float] = Field(default_factory=list)
    coin_exposures: dict[str, float] = Field(default_factory=dict)
    net_delta_frac: float = 0.0
    issuer_exposures: dict[str, float] = Field(default_factory=dict)
    # Set only while the drawdown brake holds this sleeve below ``max_active_sleeve_weight``.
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
) -> FundStatePacket:
    """Build a deterministic, offline ``FundStatePacket`` from frozen tick inputs.

    ``sleeve_exposures`` is the signed coin exposure per $1 of each sleeve, the reading the executor's own coin
    and net delta caps use. With it the packet shows this portfolio's coins, and the validator can check the caps.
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

    passive_set = {RESERVE, "hyperevm_yield_stack", "hlp_savings_reserve"}
    allowed_set = set(allowed_sleeves) | passive_set if allowed_sleeves else None
    sleeve_names = sorted(
        k
        for k in (set(sleeves.keys()) | set(actual_w.keys()) | set(target_w.keys()))
        if k not in ("uninvested_cash", "cash") and (allowed_set is None or k in allowed_set)
    )

    sleeves_dict: dict[str, dict[str, Any]] = {str(k): dict(v) for k, v in sleeves.items()}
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
        cum_costs = abs(as_float(info.get("cum_costs_usd"), as_float(info.get("cum_cost_usd"))))
        cum_funding = as_float(info.get("cum_funding_usd"))
        cum_basis = as_float(info.get("cum_basis_usd"))
        gross_alpha = abs(as_float(info.get("gross_pnl_usd"), abs(cum_funding) + abs(cum_basis)))
        fee_drag = (cum_costs / max(gross_alpha, 1.0)) if cum_costs > 0.0 else 0.0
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
        lockup_h = max(0.0, as_float(info.get("lockup_hours_remaining")))
        if name == "hlp_savings_reserve" and lockup_h <= 0.0:
            lockup_h = max(0.0, as_float(state.get("hlp_lockup_hours_remaining")))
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
        issuer_exp = info.get("issuer_exposures")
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
                cum_funding_usd=round(cum_funding, 2),
                cum_basis_usd=round(cum_basis, 2),
                cum_costs_usd=round(cum_costs, 2),
                fee_drag_ratio=round(min(10.0, fee_drag), 4),
                turnover_daily=round(max(0.0, as_float(info.get("turnover_daily"))), 4),
                open_positions_count=max(0, as_int(info.get("open_positions_count", info.get("open_positions")))),
                gross_leverage=round(max(0.0, as_float(info.get("gross_leverage", info.get("leverage")))), 4),
                expected_apr_pct=round(max(-100.0, min(200.0, expected_apr)), 4),
                readiness_tier=str(info.get("readiness_tier") or "ready"),
                graduation_stage=grad_stage,
                quarantined=name in QUARANTINE,
                is_xs_cluster=name in XS,
                is_passive=name in passive_set,
                lockup_hours_remaining=round(lockup_h, 2),
                rebalance_cost_bps_oneway=round(max(0.0, reb_bps), 3),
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
    ys_issuers_raw = ys_info.get("issuer_shares") or tier0_info.get("yield_stack_issuer_shares") or {}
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
    if not overwrite and out_path.exists():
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
