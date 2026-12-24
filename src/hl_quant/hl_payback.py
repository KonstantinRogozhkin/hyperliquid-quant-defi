"""Capital & Payback («Окупаемость и капитал») telemetry and scenario forecasting.

Computes transparent, dollar-denominated breakeven distance, real-time net carry velocity,
round-trip fee recovery progress, 30d/90d 3-scenario equity fan trajectories, deal-level
payback anatomy, and a Churn-vs-Carry / thin-book outlier detector across all desk engines.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime, timedelta, timezone
import json
import math
from pathlib import Path
from typing import Any

import pandas as pd

from hl_quant.portfolio.payback_bridge import attribute_active_sleeve_pnl, attribute_remaining_autopilot_pnl, is_metamodel_disabled, metamodel_churn_row, resolve_hlp_reserve_earned_usd
from hl_quant.common.num import strict_float
from hl_quant.portfolio.carry_forecast import projected_spread_apr
from hl_quant.portfolio.fund_positions import SleeveBook, build_fund_positions, is_resting_order, yield_stack_rows
from hl_quant.hl_analytics_risk import _read_parquet_cached, is_dry_run_audit_rec, metamodel_position_gross
from hl_quant.hl_funding_survival import (
    HORIZONS_H as SURVIVAL_HORIZONS_H,
    CarryLifetimeEV as CarryLifetimeEV,
    FundingSurvivalResult as FundingSurvivalResult,
    compute_expected_lifetime_carry_ev as compute_expected_lifetime_carry_ev,
    estimate_funding_survival_curve as estimate_funding_survival_curve,
)
from hl_quant.common.io import dict_or_empty, read_json_safe
from hl_quant.common.portfolio_store import portfolio_store
from hl_quant.common.degradation import note_degraded

EXPERIMENTAL_STRATEGY_IDS: frozenset[str] = frozenset(
    {"metamodel_paper", "testnet_alo_live", "mm_paper_queue"}
)
SANDBOX_PAPER_STRATEGY_IDS: frozenset[str] = frozenset(
    {"boros_paper", "micro_alpha_paper", "metamodel_paper", "promoted_alpha_pool_paper"}
)


def _sf(raw: Any, default: float = 0.0) -> float:
    if raw is None or isinstance(raw, bool):
        return default
    try:
        val = float(raw)
    except (TypeError, ValueError, OverflowError):
        return default
    return val if math.isfinite(val) else default


def estimate_concave_impact_bps(
    order_usd: float,
    top5_depth_usd: float,
    *,
    sigma_bps: float = 15.0,
    eta: float = 0.5,
) -> float:
    """Estimate nonlinear concave exit/entry price impact ``sigma_bps * (Q / depth5) ** eta`` (bps)."""
    q = max(0.0, _sf(order_usd, 0.0))
    d = max(0.0, _sf(top5_depth_usd, 0.0))
    if q <= 0.0 or d <= 0.0:
        return 0.0
    eff_eta = min(0.85, max(0.35, _sf(eta, 0.5)))
    sig = max(0.0, _sf(sigma_bps, 15.0))
    return round(min(500.0, sig * ((q / d) ** eff_eta)), 3)


_HYPEREVM_TIER0_POOL_KEYS: tuple[tuple[str, str], ...] = (
    ("morpho_feusd_apy_pct", "morpho_feusd_tvl_usd"),
    ("hyperlend_usdc_apy_pct", "hyperlend_usdc_tvl_usd"),
    ("felix_usdc_apy_pct", "felix_usdc_tvl_usd"),
    ("morpho_feusdt0_apy_pct", "morpho_feusdt0_tvl_usd"),
    ("hyperbeat_usdc_apy_pct", "hyperbeat_usdc_tvl_usd"),
    ("felix_feusd_stability_apy_pct", "felix_feusd_stability_tvl_usd"),
    ("hyperliquid_earn_usdc_apy_pct", "hyperliquid_earn_usdc_tvl_usd"),
)

_CROSS_CHAIN_TIER0_POOL_KEYS: tuple[tuple[str, str], ...] = (
    ("arb_morpho_gtusdgp_apy_pct", "arb_morpho_gtusdgp_tvl_usd"),
)


def compute_tier0_lending_apr_from_snapshots(
    ys_doc: dict[str, Any] | None,
    evm_doc: dict[str, Any] | None = None,
    *,
    default_tier0_apr_pct: float = 10.42,
    min_tvl_usd: float = 1_000_000.0,
) -> float | None:
    """Resolve live Tier-0 lending APR across all 7 HyperEVM pools + cross-chain Tier-0 top-3 average."""
    from hl_quant.hl_hyperevm_yield_stack import is_tier0_lending_pool_eligible

    tier0_candidates: list[float] = []
    cross_chain_tier0: list[float] = []
    if isinstance(ys_doc, dict):
        ys_in = ys_doc["inputs"] if isinstance(ys_doc.get("inputs"), dict) else ys_doc
        for apy_key, tvl_key in _HYPEREVM_TIER0_POOL_KEYS:
            if not is_tier0_lending_pool_eligible(ys_in, apy_key):
                continue
            apy_v = _sf(ys_in.get(apy_key), 0.0)
            tvl_v = ys_in.get(tvl_key)
            if apy_v > 0.0 and (tvl_v is None or _sf(tvl_v, 0.0) >= min_tvl_usd):
                tier0_candidates.append(min(25.0, apy_v))
        for apy_key, tvl_key in _CROSS_CHAIN_TIER0_POOL_KEYS:
            apy_v = _sf(ys_in.get(apy_key), 0.0)
            tvl_v = ys_in.get(tvl_key)
            if apy_v > 0.0 and (tvl_v is None or _sf(tvl_v, 0.0) >= max(min_tvl_usd, 5_000_000.0)):
                cross_chain_tier0.append(min(25.0, apy_v))

    if not tier0_candidates and isinstance(evm_doc, dict):
        for key in ("tier0_lending_apr_pct", "tier0_apr_pct", "best_stable_lending_apr_pct", "stable_lending_apr_pct"):
            val = _sf(evm_doc.get(key), 0.0)
            if val > 0.0:
                tier0_candidates.append(min(25.0, val))
        evm_in = evm_doc["inputs"] if isinstance(evm_doc.get("inputs"), dict) else evm_doc
        for apy_key, tvl_key in _HYPEREVM_TIER0_POOL_KEYS:
            if not is_tier0_lending_pool_eligible(evm_in, apy_key):
                continue
            apy_v = _sf(evm_in.get(apy_key), 0.0)
            tvl_v = evm_in.get(tvl_key)
            if apy_v > 0.0 and (tvl_v is None or _sf(tvl_v, 0.0) >= min_tvl_usd):
                tier0_candidates.append(min(25.0, apy_v))

    if cross_chain_tier0:
        hevm_best = max(tier0_candidates) if tier0_candidates else float(default_tier0_apr_pct)
        top_pools = sorted([hevm_best, *cross_chain_tier0], reverse=True)[:3]
        return sum(top_pools) / len(top_pools)
    if tier0_candidates:
        return max(tier0_candidates)
    return None


def resolve_live_reserve_benchmark_apr(
    data_root: Path | None,
    *,
    default_tier0_apr_pct: float = 10.42,
    default_hlp_apr_pct: float = 11.0,
) -> tuple[float, float, float]:
    """Resolve live Tier-0 stable lending APR, HLP APR, and ``max(tier0_apr, hlp_apr)``."""
    tier0_apr = float(default_tier0_apr_pct)
    hlp_apr = float(default_hlp_apr_pct)
    if data_root is None:
        return tier0_apr, hlp_apr, max(tier0_apr, hlp_apr)

    roots = [data_root]
    paper_sub = data_root / "paper"
    if paper_sub != data_root:
        roots.append(paper_sub)

    for root in roots:
        ys_doc = read_json_safe(root / "hl_hyperevm_yield_stack" / "snapshot.json")
        evm_doc = read_json_safe(root / "hl_hyperevm_defi" / "snapshot.json")
        resolved_t0 = compute_tier0_lending_apr_from_snapshots(
            ys_doc,
            evm_doc,
            default_tier0_apr_pct=float(default_tier0_apr_pct),
        )
        if resolved_t0 is not None:
            tier0_apr = resolved_t0
            break

    for root in roots:
        oc_doc = read_json_safe(root / "hl_onchain_events" / "latest_snapshot.json")
        if oc_doc:
            mm_pnl = dict_or_empty(oc_doc.get("hlp_mm_pnl"))
            for cand in (oc_doc.get("hlp_apr_pct"), oc_doc.get("hlp_apr"), mm_pnl.get("hlp_apr_pct")):
                val = _sf(cand, 0.0)
                if val > 0.0:
                    hlp_apr = val
                    return tier0_apr, hlp_apr, max(tier0_apr, hlp_apr)
        evm_doc = read_json_safe(root / "hl_hyperevm_defi" / "snapshot.json")
        if evm_doc:
            val = _sf(evm_doc.get("hlp_apr_pct"), 0.0)
            if val > 0.0:
                hlp_apr = val
                return tier0_apr, hlp_apr, max(tier0_apr, hlp_apr)
            for vault in (evm_doc.get("vaults") or []):
                if isinstance(vault, dict) and "hlp" in str(vault.get("name") or "").lower():
                    v_apr = _sf(vault.get("apr_pct"), 0.0)
                    if v_apr > 0.0:
                        hlp_apr = v_apr
                        return tier0_apr, hlp_apr, max(tier0_apr, hlp_apr)
        ys_doc = read_json_safe(root / "hl_hyperevm_yield_stack" / "snapshot.json")
        if ys_doc:
            ys_in = ys_doc["inputs"] if isinstance(ys_doc.get("inputs"), dict) else ys_doc
            val = _sf(ys_in.get("hlp_apr_pct"), 0.0)
            if val > 0.0:
                hlp_apr = val
                return tier0_apr, hlp_apr, max(tier0_apr, hlp_apr)

    return tier0_apr, hlp_apr, max(tier0_apr, hlp_apr)


def compute_carry_net_roe_apr(
    *,
    spread_apr_pct: float,
    leg_notional_usd: float,
    total_locked_capital_usd: float,
    rt_cost_bps: float,
    amort_days: float = 14.0,
    collateral_yield_apr_pct: float = 0.0,
) -> float:
    """Compute Net ROE (%) on full locked capital across BOTH legs after amortized RT cost."""
    gross_annual = float(leg_notional_usd) * ((float(spread_apr_pct) + float(collateral_yield_apr_pct)) / 100.0)
    amort_cost_annual = float(leg_notional_usd) * (float(rt_cost_bps) / 1e4) * (365.0 / max(1.0, float(amort_days)))
    return ((gross_annual - amort_cost_annual) / max(float(total_locked_capital_usd), 1e-9)) * 100.0


def evaluate_carry_survival_ev(
    spread_history_apr_pct: Sequence[float] | Any,
    *,
    current_spread_apr_pct: float,
    rt_fee_bps: float,
    est_slippage_bps: float,
    exit_threshold_apr_pct: float = 0.0,
    horizons_h: Sequence[float] = SURVIVAL_HORIZONS_H,
    prior_half_life_hours: float = 24.0,
    expected_basis_decay_bps: float = 0.0,
    reserve_opportunity_apr_pct: float | None = 6.5,
    capital_lock_mult: float = 1.0,
    mean_reversion_decay_rate: float = 0.0,
    min_breakeven_survival_prob: float = 0.5,
    step_hours: float = 1.0,
    data_root: Path | None = None,
) -> CarryLifetimeEV:
    """Opt-in convenience wrapper combining survival estimation and lifetime carry EV gating.

    When ``reserve_opportunity_apr_pct`` is ``None``, resolves live Tier-0 reserve APR from
    ``data_root`` via :func:`resolve_live_reserve_benchmark_apr`.
    """
    eff_reserve_apr = (
        resolve_live_reserve_benchmark_apr(data_root)[0]
        if reserve_opportunity_apr_pct is None
        else float(reserve_opportunity_apr_pct)
    )
    survival = estimate_funding_survival_curve(
        spread_history_apr_pct,
        current_spread_apr_pct=current_spread_apr_pct,
        exit_threshold_apr_pct=exit_threshold_apr_pct,
        horizons_h=horizons_h,
        prior_half_life_hours=prior_half_life_hours,
        step_hours=step_hours,
    )
    return compute_expected_lifetime_carry_ev(
        current_spread_apr_pct=current_spread_apr_pct,
        survival=survival,
        rt_fee_bps=rt_fee_bps,
        est_slippage_bps=est_slippage_bps,
        expected_basis_decay_bps=expected_basis_decay_bps,
        reserve_opportunity_apr_pct=eff_reserve_apr,
        capital_lock_mult=capital_lock_mult,
        mean_reversion_decay_rate=mean_reversion_decay_rate,
        min_breakeven_survival_prob=min_breakeven_survival_prob,
    )


def reserve_yield_blocked(data_root: Path | None, now_ms: int) -> bool:
    """True while the fund's reserve guard refuses Tier-0 yield (USDT0 off peg, stale quote or protocol data).

    The fund books 0 on its own reserve then, and it also takes the books' return, so their idle cash must
    not keep earning a rate nobody observed. A data root without the worker's peg quote has no guard.
    """
    from hl_quant.autopilot.reserve_guard import QUOTE_FILE, reserve_guard

    if data_root is None or not (data_root / QUOTE_FILE).is_file():
        return False
    return reserve_guard(data_root, now_ms).blocked


def accrue_idle_cash_reserve_yield(
    state: dict[str, Any],
    *,
    now_ms: int,
    locked_capital_usd: float,
    equity_usd: float,
    reserve_apr_pct: float | None = None,
    data_root: Path | None = None,
    has_open_positions: bool = False,
    margin_buffer_share: float = 0.05,
    dt_cap_hours: float = 24.0,
    prev_tick_ms: int | None = None,
    enabled: bool = True,
) -> dict[str, Any]:
    """Compute idempotent Tier-0 reserve yield accrual on unallocated sleeve cash.

    Resolves live Tier-0 stablecoin lending APR via ``resolve_live_reserve_benchmark_apr`` when
    ``reserve_apr_pct`` is ``None``; a blocked reserve guard makes that live rate 0, as in the fund.
    Never double-accrues when ``now_ms <= last_idle_accrual_ms``.
    """
    if not enabled:
        eff_apr = 0.0
    elif reserve_apr_pct is not None:
        eff_apr = max(0.0, _sf(reserve_apr_pct, 0.0))
    elif reserve_yield_blocked(data_root, now_ms):
        eff_apr = 0.0
    else:
        eff_apr = max(0.0, resolve_live_reserve_benchmark_apr(data_root)[0])

    last_ms = int(_sf(state.get("last_idle_accrual_ms"), 0.0))
    cap_h = max(0.0, _sf(dt_cap_hours, 24.0))
    if last_ms > 0:
        dt_hours = 0.0 if now_ms <= last_ms else min(cap_h, (now_ms - last_ms) / 3_600_000.0)
    elif prev_tick_ms is not None and prev_tick_ms > 0 and now_ms > prev_tick_ms:
        dt_hours = min(cap_h, (now_ms - prev_tick_ms) / 3_600_000.0)
    else:
        dt_hours = 0.0

    eq = max(0.0, _sf(equity_usd, 0.0))
    locked = max(0.0, _sf(locked_capital_usd, 0.0))
    unallocated = max(0.0, eq - locked)
    buf_share = min(0.10, max(0.0, _sf(margin_buffer_share, 0.05)))
    buf_usd = 0.0 if not has_open_positions else min(unallocated, eq * buf_share)
    computed_swept = max(0.0, unallocated - buf_usd) if (enabled and eff_apr > 0.0) else 0.0
    prev_swept_raw = state.get("swept_treasury_usd")
    prev_swept = max(0.0, _sf(prev_swept_raw, 0.0)) if prev_swept_raw is not None else -1.0

    if enabled and eff_apr > 0.0:
        if prev_swept > 0.0:
            accrual_base = min(prev_swept, unallocated) if unallocated > 0.0 else 0.0
        else:
            accrual_base = computed_swept
        tick_yield = accrual_base * (eff_apr / 100.0) * (dt_hours / 8_760.0) if dt_hours > 0.0 else 0.0
    else:
        accrual_base = 0.0
        tick_yield = 0.0

    return {
        "reserve_apr_pct": round(eff_apr, 4),
        "dt_hours": round(dt_hours, 6),
        "accrual_base_usd": round(accrual_base, 4),
        "tick_reserve_yield_usd": round(tick_yield, 6),
        "prev_swept_usd": round(max(0.0, prev_swept), 4) if prev_swept >= 0.0 else 0.0,
        "last_idle_accrual_ms": last_ms,
    }


def apply_idle_cash_reserve_sweep_to_state(
    state: dict[str, Any],
    *,
    now_ms: int,
    locked_capital_usd: float,
    equity_usd: float,
    reserve_apr_pct: float,
    tick_reserve_yield_usd: float,
    has_open_positions: bool,
    margin_buffer_share: float = 0.05,
    prev_swept_usd: float = 0.0,
    prev_last_idle_ms: int = 0,
    signal_triggered: bool = False,
    nav_guard_triggered: bool = False,
    enabled: bool = True,
) -> dict[str, Any]:
    """Persist standardized Tier-0 idle-cash sweep & reserve yield telemetry onto a sleeve state."""
    eq = max(0.0, _sf(equity_usd, 0.0))
    locked = max(0.0, _sf(locked_capital_usd, 0.0))
    unallocated = max(0.0, eq - locked)
    eff_apr = max(0.0, _sf(reserve_apr_pct, 0.0)) if enabled else 0.0
    buf_share = min(0.10, max(0.0, _sf(margin_buffer_share, 0.05)))
    if enabled:
        buf_usd = 0.0 if not has_open_positions else min(unallocated, eq * buf_share)
        swept_usd = max(0.0, unallocated - buf_usd)
        free_cash_usd = buf_usd
    else:
        buf_usd = 0.0
        swept_usd = 0.0
        free_cash_usd = unallocated

    prev_sw = max(0.0, _sf(prev_swept_usd, 0.0))
    pulled_back = max(0.0, prev_sw - swept_usd) if (enabled and prev_sw > swept_usd) else 0.0
    in_treasury = bool(enabled and (not has_open_positions) and swept_usd > 0.0)
    eff_tick_yield = 0.0 if nav_guard_triggered else max(0.0, _sf(tick_reserve_yield_usd, 0.0))

    prev_cum = max(
        0.0,
        _sf(state.get("cum_idle_yield_usd"), _sf(state.get("reserve_yield_usd"), 0.0)),
    )
    new_cum = round(prev_cum + eff_tick_yield, 4)

    state["idle_cash_usd"] = round(swept_usd if enabled else unallocated, 4)
    state["free_cash_usd"] = round(free_cash_usd, 4)
    state["margin_buffer_usd"] = round(buf_usd, 4)
    state["swept_treasury_usd"] = round(swept_usd, 4)
    state["swept_to_treasury_usd"] = round(swept_usd, 4)
    state["pooled_treasury_usd"] = round(swept_usd, 4)
    state["in_centralized_treasury"] = in_treasury
    state["capital_pullback_on_signal"] = bool(signal_triggered and pulled_back > 0.0)
    state["capital_pulled_back_usd"] = round(pulled_back, 4)
    state["reserve_apr_pct"] = round(eff_apr, 4)
    state["treasury_lending_apr_pct"] = round(eff_apr, 2)
    state["tick_reserve_yield_usd"] = round(eff_tick_yield, 4)
    state["tick_idle_yield_usd"] = round(eff_tick_yield, 4)
    state["reserve_yield_usd"] = new_cum
    state["idle_cash_yield_usd"] = new_cum
    state["cum_idle_yield_usd"] = new_cum
    state["cum_tier0_lending_yield_usd"] = round(
        max(new_cum, _sf(state.get("cum_tier0_lending_yield_usd"), 0.0)), 4
    )
    state["last_idle_accrual_ms"] = int(prev_last_idle_ms) if nav_guard_triggered else int(now_ms)
    return {
        "idle_cash_usd": state["idle_cash_usd"],
        "free_cash_usd": state["free_cash_usd"],
        "swept_treasury_usd": state["swept_treasury_usd"],
        "reserve_apr_pct": state["reserve_apr_pct"],
        "tick_reserve_yield_usd": state["tick_reserve_yield_usd"],
        "reserve_yield_usd": state["reserve_yield_usd"],
    }


def _fmt_cap_tag(cap: float) -> str:
    c = max(0.0, float(cap))
    if c >= 1_000.0 and abs(c - round(c / 1_000.0) * 1_000.0) <= 25.0:
        return f"${int(round(c / 1_000.0))}k"
    if c >= 1_000.0 and abs(c - round(c / 500.0) * 500.0) <= 10.0:
        return f"${c / 1_000.0:.1f}k"
    return f"${c:,.0f}"


def _fmt_signed_usd(val: float) -> str:
    if val >= 0.005:
        return f"+${val:,.2f}"
    if val <= -0.005:
        return f"-${abs(val):,.2f}"
    return "$0.00"


def format_spot_leg_label(sym: str, pos: dict[str, Any]) -> str:
    raw_pair = str(pos.get("spot_pair") or "").strip()
    spot_tok = str(pos.get("spot_token") or "").strip()
    if raw_pair.startswith("@"):
        return f"{spot_tok or sym}/USDC ({raw_pair})"
    return raw_pair or f"{spot_tok or sym}/USDC"


def _parse_utc_ms(raw: Any) -> int:
    if not raw:
        return 0
    s = str(raw).strip()
    for fmt in ("%Y-%m-%d %H:%M:%S UTC", "%Y-%m-%d %H:%M UTC", "%Y-%m-%dT%H:%M:%SZ"):
        try:
            dt = datetime.strptime(s, fmt).replace(tzinfo=timezone.utc)
            return int(dt.timestamp() * 1000)
        except ValueError:
            continue
    return 0


def _live_hours_held(pos: dict[str, Any], now_ms: int) -> float:
    stored = max(0.0, _sf(pos.get("hours_held"), 0.0))
    opened_ms = int(_sf(pos.get("opened_ms"), 0.0))
    if opened_ms <= 0:
        opened_ms = _parse_utc_ms(pos.get("opened_at_utc"))
    if opened_ms > 0 and now_ms > opened_ms:
        return max(stored, (now_ms - opened_ms) / 3_600_000.0)
    return stored


def _extract_positions_list(raw_positions: Any) -> list[tuple[str, dict[str, Any]]]:
    out: list[tuple[str, dict[str, Any]]] = []
    if isinstance(raw_positions, dict):
        for k, v in raw_positions.items():
            if isinstance(v, dict):
                sym = str(v.get("base_symbol") or v.get("coin") or k)
                out.append((sym, v))
    elif isinstance(raw_positions, list):
        for item in raw_positions:
            if isinstance(item, dict):
                sym = str(item.get("base_symbol") or item.get("coin") or "UNKNOWN")
                out.append((sym, item))
    return out


_TS_COL_CANDIDATES: tuple[str, ...] = ("tick_ms", "ts_ms", "tick_hour_ms", "hour_ms", "observed_at_ms")


def _ticks_observed_days(df: pd.DataFrame | None) -> float:
    if df is None or df.empty:
        return 1.0
    ts_col = next((c for c in _TS_COL_CANDIDATES if c in df.columns), None)
    if ts_col is None:
        return max(1.0 / 24.0, len(df) / 24.0)
    vals = pd.to_numeric(df[ts_col], errors="coerce").dropna()
    if len(vals) < 2:
        return 1.0 / 24.0
    span_days = (float(vals.max()) - float(vals.min())) / 86_400_000.0
    return max(1.0 / 24.0, span_days)


def _post_bootstrap_cost_usd(df: pd.DataFrame | None, cost_col: str, fallback_total_cost: float) -> float:
    """Exclude tick-0 cold-start initial portfolio build fee when >= 2 ticks exist."""
    if df is None or df.empty or cost_col not in df.columns or len(df) < 2:
        return max(0.0, fallback_total_cost)
    ts_col = next((c for c in _TS_COL_CANDIDATES if c in df.columns), None)
    ordered = df.sort_values(ts_col) if ts_col is not None else df
    vals = pd.to_numeric(ordered[cost_col], errors="coerce").fillna(0.0).abs()
    return float(vals.iloc[1:].sum())


def _observed_rotation(ticks: pd.DataFrame | None, daily_cost: float) -> float:
    """One cumulative snapshot cannot distinguish opening costs from recurring turnover."""
    if ticks is None or len(ticks) < 2:
        return 0.0
    ts_col = next((key for key in _TS_COL_CANDIDATES if key in ticks.columns), None)
    if ts_col is None or pd.to_numeric(ticks[ts_col], errors="coerce").nunique() < 2:
        return 0.0
    return daily_cost


def _sleeve_churn_cost_usd(
    df: pd.DataFrame | None,
    cost_col: str,
    *,
    total_costs_usd: float,
    open_entry_costs_usd: float,
    open_positions: list[tuple[str, dict[str, Any]]] | None = None,
) -> float:
    """Compute ongoing rotation/churn costs without double-subtracting open entry fees.

    - When ``df`` lacks ``cost_col`` or has ``< 2`` ticks, returns ``max(0, total_costs_usd - open_entry_costs_usd)``
      so ``open_entry_costs_usd`` is never subtracted twice from the fallback.
    - When slicing ``df.iloc[1:]`` (excluding tick-0 cold-start fees), subtracts ONLY entry fees of
      currently open positions opened strictly after tick-0 (``opened_ms > tick0_ts``), because positions
      opened at/before tick-0 already had their entry costs excluded by ``iloc[1:]``.
    """
    if df is None or df.empty or cost_col not in df.columns or len(df) < 2:
        return max(0.0, total_costs_usd - open_entry_costs_usd)
    ts_col = next((c for c in _TS_COL_CANDIDATES if c in df.columns), None)
    ordered = df.sort_values(ts_col) if ts_col is not None else df
    post_costs = _post_bootstrap_cost_usd(ordered, cost_col, 0.0)
    tick0_ts = _sf(ordered[ts_col].iloc[0], 0.0) if ts_col is not None else 0.0
    if open_positions is not None and tick0_ts > 0.0:
        post_tick0_open_entry = 0.0
        for _sym, pos in open_positions:
            if not isinstance(pos, dict):
                continue
            opened_ms = int(_sf(pos.get("opened_ms"), 0.0))
            if opened_ms <= 0:
                opened_ms = _parse_utc_ms(pos.get("opened_at_utc"))
            if opened_ms > tick0_ts:
                post_tick0_open_entry += abs(_sf(pos.get("cum_cost_usd"), _sf(pos.get("entry_cost_usd"), 0.0)))
        return max(0.0, post_costs - post_tick0_open_entry)
    return max(0.0, post_costs)


def _testnet_open_lot_stats(fills_df: pd.DataFrame | None, now_ms: int) -> dict[str, tuple[float | None, float]]:
    """Compute ``{coin: (hours_held, open_lot_fees_usd)}`` since the latest flat-to-open transition."""
    if fills_df is None or fills_df.empty or "coin" not in fills_df.columns:
        return {}
    ts_col = next((c for c in ("time_ms", "time", "ts_ms") if c in fills_df.columns), None)
    if ts_col is None:
        return {}
    work = fills_df.copy()
    work["_ts"] = pd.to_numeric(work[ts_col], errors="coerce")
    work = work.dropna(subset=["_ts"]).sort_values("_ts")
    out: dict[str, tuple[float | None, float]] = {}
    for coin, grp in work.groupby("coin"):
        opened_ts: float | None = None
        lot_fees = 0.0
        for row in grp.to_dict("records"):
            start_pos = _sf(row.get("startPosition"), 0.0)
            sz = abs(_sf(row.get("sz"), 0.0))
            side = str(row.get("side") or "").upper()
            signed_fill = sz if side in ("B", "BUY") else (-sz if side in ("A", "S", "SELL") else 0.0)
            end_pos = start_pos + signed_fill
            fee_abs = abs(_sf(row.get("fee"), 0.0))
            t_val = float(row["_ts"])
            if abs(end_pos) <= 1e-9:
                opened_ts = None
                lot_fees = 0.0
            elif abs(start_pos) <= 1e-9 or (start_pos * end_pos < 0.0):
                opened_ts = t_val
                lot_fees = fee_abs
            else:
                if opened_ts is None:
                    opened_ts = t_val
                lot_fees += fee_abs
        if opened_ts is not None and opened_ts > 0:
            hrs = max(0.0, (now_ms - opened_ts) / 3_600_000.0) if now_ms > opened_ts else 0.0
            out[str(coin)] = (round(hrs, 1), lot_fees)
    return out


def _build_usd_history_from_ticks(
    df: pd.DataFrame | None,
    *,
    starting_capital_usd: float,
    current_equity_usd: float,
    eq_col_candidates: tuple[str, ...],
    now_utc: datetime,
) -> list[dict[str, Any]]:
    today_str = now_utc.strftime("%Y-%m-%d")
    if df is None or df.empty:
        prev_day = (now_utc - timedelta(days=1)).strftime("%Y-%m-%d")
        return [
            {"date": prev_day, "equity_usd": round(starting_capital_usd, 2)},
            {"date": today_str, "equity_usd": round(current_equity_usd, 2)},
        ]
    ts_col = next((c for c in _TS_COL_CANDIDATES if c in df.columns), None)
    eq_col = next((c for c in eq_col_candidates if c in df.columns), None)
    if ts_col is None or eq_col is None:
        prev_day = (now_utc - timedelta(days=1)).strftime("%Y-%m-%d")
        return [
            {"date": prev_day, "equity_usd": round(starting_capital_usd, 2)},
            {"date": today_str, "equity_usd": round(current_equity_usd, 2)},
        ]
    work = df[[ts_col, eq_col]].copy()
    if "nav_guard_triggered" in df.columns:
        guard = df["nav_guard_triggered"].fillna(False).astype(bool)
        work = work[~guard]
    work["ts"] = pd.to_numeric(work[ts_col], errors="coerce")
    work["eq"] = pd.to_numeric(work[eq_col], errors="coerce")
    work = work.dropna(subset=["ts", "eq"])
    work = work[(work["ts"] > 0) & (work["eq"] > 0)].sort_values("ts")
    if work.empty:
        prev_day = (now_utc - timedelta(days=1)).strftime("%Y-%m-%d")
        return [
            {"date": prev_day, "equity_usd": round(starting_capital_usd, 2)},
            {"date": today_str, "equity_usd": round(current_equity_usd, 2)},
        ]
    work["date"] = pd.to_datetime(work["ts"], unit="ms", utc=True).dt.strftime("%Y-%m-%d")
    daily = work.groupby("date", as_index=False)[["eq"]].last().sort_values("date")
    first_dt = datetime.strptime(str(daily["date"].iloc[0]), "%Y-%m-%d").replace(tzinfo=timezone.utc)
    anchor_date = (first_dt - timedelta(days=1)).strftime("%Y-%m-%d")
    pts: list[dict[str, Any]] = [{"date": anchor_date, "equity_usd": round(starting_capital_usd, 2)}]
    for row in daily.itertuples(index=False):
        pts.append({"date": str(row.date), "equity_usd": round(strict_float(row.eq), 2)})
    if pts[-1]["date"] == today_str:
        pts[-1]["equity_usd"] = round(current_equity_usd, 2)
    else:
        pts.append({"date": today_str, "equity_usd": round(current_equity_usd, 2)})
    return pts[-90:]


def _build_testnet_usd_history(
    data_root: Path,
    *,
    starting_capital_usd: float,
    current_equity_usd: float,
    now_utc: datetime,
) -> tuple[list[dict[str, Any]], int]:
    today_str = now_utc.strftime("%Y-%m-%d")
    audit_path = data_root / "hl_testnet_audit.jsonl"
    by_day: dict[str, float] = {}
    min_live_ts_ms = 0
    if audit_path.is_file():
        try:
            for line in audit_path.read_text(encoding="utf-8", errors="replace").splitlines():
                s = line.strip()
                if not s:
                    continue
                try:
                    rec = json.loads(s)
                except ValueError:
                    continue
                if not isinstance(rec, dict) or is_dry_run_audit_rec(rec):
                    continue
                ts_ms = int(_sf(rec.get("ts_ms"), 0.0))
                eq = _sf(rec.get("equity_usd"), 0.0)
                cap_b = _sf(rec.get("capital_base_usd"), 0.0)
                if ts_ms <= 0 or eq <= 0:
                    continue
                if min_live_ts_ms == 0 or ts_ms < min_live_ts_ms:
                    min_live_ts_ms = ts_ms
                adj_eq = starting_capital_usd + (eq - cap_b) if cap_b > 0 else eq
                day_s = datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d")
                by_day[day_s] = adj_eq
        except OSError:
            pass
    if not by_day:
        prev_day = (now_utc - timedelta(days=1)).strftime("%Y-%m-%d")
        return (
            [
                {"date": prev_day, "equity_usd": round(starting_capital_usd, 2)},
                {"date": today_str, "equity_usd": round(current_equity_usd, 2)},
            ],
            min_live_ts_ms,
        )
    sorted_days = sorted(by_day.keys())
    first_dt = datetime.strptime(sorted_days[0], "%Y-%m-%d").replace(tzinfo=timezone.utc)
    pts = [{"date": (first_dt - timedelta(days=1)).strftime("%Y-%m-%d"), "equity_usd": round(starting_capital_usd, 2)}]
    for d in sorted_days:
        pts.append({"date": d, "equity_usd": round(by_day[d], 2)})
    if pts[-1]["date"] == today_str:
        pts[-1]["equity_usd"] = round(current_equity_usd, 2)
    else:
        pts.append({"date": today_str, "equity_usd": round(current_equity_usd, 2)})
    return pts[-90:], min_live_ts_ms


def _build_forecast_fan(
    *,
    now_utc: datetime,
    current_equity_usd: float,
    starting_capital_usd: float,
    net_carry_per_day_usd: float,
    target_working_apr_pct: float,
    conservative_apr_pct: float,
    horizon_days: int,
    step_days: int,
    days_observed: float = 30.0,
) -> list[dict[str, Any]]:
    target_daily = starting_capital_usd * (target_working_apr_pct / 100.0) / 365.0
    cons_floor_daily = starting_capital_usd * (conservative_apr_pct / 100.0) / 365.0
    turnover_drag_daily = starting_capital_usd * 0.012 / 365.0
    cons_base = net_carry_per_day_usd if net_carry_per_day_usd > 0 else cons_floor_daily
    cons_daily = max(0.0, 0.5 * max(cons_base, cons_floor_daily) - 0.25 * turnover_drag_daily)
    cur_daily = net_carry_per_day_usd
    damp_short_negative = cur_daily < 0.0 and days_observed < 14.0
    damp_tau_days = 5.0

    points: list[dict[str, Any]] = []
    offsets = list(range(0, horizon_days + 1, step_days))
    if offsets[-1] != horizon_days:
        offsets.append(horizon_days)
    for d in offsets:
        dt_str = (now_utc + timedelta(days=d)).strftime("%Y-%m-%d")
        if damp_short_negative and d > 0:
            cur_delta = cur_daily * damp_tau_days * (1.0 - math.exp(-float(d) / damp_tau_days))
        else:
            cur_delta = cur_daily * d
        points.append(
            {
                "day_offset": d,
                "date": dt_str,
                "current_pace_usd": round(current_equity_usd + cur_delta, 2),
                "target_mode_usd": round(current_equity_usd + target_daily * d, 2),
                "conservative_usd": round(current_equity_usd + cons_daily * d, 2),
            }
        )
    return points


def _finalize_strategy_row(
    *,
    strategy_id: str,
    label_en: str,
    label_ru: str,
    category: str,
    is_live: bool,
    starting_capital_usd: float,
    current_equity_usd: float,
    sunk_entry_fees_usd: float,
    est_exit_cost_usd: float,
    earned_carry_usd: float,
    basis_mtm_usd: float,
    gross_carry_per_day_usd: float,
    mgmt_fee_per_day_usd: float,
    ongoing_fee_burn_per_day_usd: float = 0.0,
    open_positions_count: int,
    active_notional_usd: float,
    reserve_notional_usd: float,
    target_working_apr_pct: float,
    conservative_apr_pct: float,
    history: list[dict[str, Any]],
    now_utc: datetime,
    days_observed: float = 30.0,
    idle_reason_en: str = "In cash — awaiting session / spread",
    idle_reason_ru: str = "В кэше — ждёт сессию / спред",
) -> dict[str, Any]:
    start_cap = max(1.0, starting_capital_usd)
    net_delta_usd = current_equity_usd - start_cap
    net_delta_pct = (net_delta_usd / start_cap) * 100.0
    gap_to_start_usd = max(0.0, start_cap - current_equity_usd)
    exit_c = max(0.0, est_exit_cost_usd)
    liq_surplus_usd = max(0.0, current_equity_usd - exit_c - start_cap)
    total_fee_budget_usd = max(0.0, sunk_entry_fees_usd) + exit_c
    breakeven_required_usd = max(0.0, start_cap + exit_c - current_equity_usd)
    profit_above_start_usd = liq_surplus_usd if breakeven_required_usd <= 0.01 else max(0.0, current_equity_usd - start_cap)

    net_carry_per_day_usd = gross_carry_per_day_usd - mgmt_fee_per_day_usd - ongoing_fee_burn_per_day_usd
    net_carry_per_month_usd = net_carry_per_day_usd * 30.0
    capital_base = current_equity_usd if strategy_id == "autopilot" and current_equity_usd > 0 else start_cap
    current_net_apr_pct = (net_carry_per_day_usd * 365.0 / capital_base) * 100.0
    target_daily_usd = capital_base * (target_working_apr_pct / 100.0) / 365.0

    if total_fee_budget_usd <= 1e-6:
        raw_recovered_pct = 100.0 if net_delta_usd >= -1e-6 else 0.0
    else:
        raw_recovered_pct = max(0.0, (max(0.0, earned_carry_usd) / total_fee_budget_usd) * 100.0)
    fees_recovered_pct = min(100.0, raw_recovered_pct)

    eta_days: float | None = None
    eta_date_utc: str | None = None
    eta_target_mode_days: float | None = (
        round(breakeven_required_usd / target_daily_usd, 1)
        if breakeven_required_usd > 0.01 and target_daily_usd > 0.01
        else (0.0 if breakeven_required_usd <= 0.01 else None)
    )

    if (
        breakeven_required_usd <= 0.01
        and open_positions_count == 0
        and liq_surplus_usd <= 0.01
        and sunk_entry_fees_usd <= 0.01
    ):
        status_code = "in_cash_waiting"
        eta_days = 0.0
        eta_date_utc = None
        status_en = idle_reason_en
        status_ru = idle_reason_ru
    elif breakeven_required_usd <= 0.01:
        status_code = "in_profit"
        eta_days = 0.0
        eta_date_utc = now_utc.strftime("%Y-%m-%d")
        status_en = f"In net profit (+${liq_surplus_usd:,.2f})"
        status_ru = f"В чистом плюсе (+${liq_surplus_usd:,.2f})"
    elif net_carry_per_day_usd > max(0.01, start_cap * 1e-5):
        raw_eta = breakeven_required_usd / net_carry_per_day_usd
        eta_days = round(min(raw_eta, 999.0), 1)
        eta_date_utc = (now_utc + timedelta(days=min(raw_eta, 999.0))).strftime("%Y-%m-%d")
        status_code = "recovering"
        status_en = f"~{eta_days:.1f}d to breakeven ({eta_date_utc})"
        status_ru = f"~{eta_days:.1f} дн. до нуля ({eta_date_utc})"
    elif open_positions_count == 0 and reserve_notional_usd <= 0.01:
        status_code = "in_cash_waiting"
        status_en = idle_reason_en
        status_ru = idle_reason_ru
    elif open_positions_count > 0 and net_carry_per_day_usd >= -0.01:
        status_code = "active_positions"
        status_en = f"Active ({open_positions_count} open) — awaiting convergence / carry"
        status_ru = f"В позиции ({open_positions_count} откр.) — ожидание схождения / кэри"
    elif net_carry_per_day_usd >= -0.01:
        status_code = "in_cash_waiting"
        status_en = "Near-flat pace — sleeves awaiting spreads"
        status_ru = "Околонулевой ход — рукава ждут спред"
    else:
        status_code = "churn_exceeds_carry"
        status_en = "Fee / thin-book drag > live carry"
        status_ru = "Комиссии / стакан выше текущего кэри"

    return {
        "strategy_id": strategy_id,
        "label_en": label_en,
        "label_ru": label_ru,
        "category": category,
        "is_live": is_live,
        "is_experimental": bool(strategy_id in EXPERIMENTAL_STRATEGY_IDS),
        "starting_capital_usd": round(start_cap, 2),
        "current_equity_usd": round(current_equity_usd, 2),
        "net_delta_usd": round(net_delta_usd, 2),
        "net_delta_pct": round(net_delta_pct, 4),
        "gap_to_start_usd": round(gap_to_start_usd, 2),
        "profit_above_start_usd": round(profit_above_start_usd, 2),
        "sunk_entry_fees_usd": round(max(0.0, sunk_entry_fees_usd), 2),
        "est_exit_cost_usd": round(exit_c, 2),
        "total_fee_budget_usd": round(total_fee_budget_usd, 2),
        "breakeven_required_usd": round(breakeven_required_usd, 2),
        "earned_carry_usd": round(earned_carry_usd, 2),
        "basis_mtm_usd": round(basis_mtm_usd, 2),
        "fees_recovered_pct": round(fees_recovered_pct, 1),
        "raw_fees_recovered_pct": round(raw_recovered_pct, 1),
        "gross_carry_per_day_usd": round(gross_carry_per_day_usd, 2),
        "mgmt_fee_per_day_usd": round(mgmt_fee_per_day_usd, 2),
        "ongoing_fee_burn_per_day_usd": round(ongoing_fee_burn_per_day_usd, 2),
        "net_carry_per_day_usd": round(net_carry_per_day_usd, 2),
        "net_carry_per_month_usd": round(net_carry_per_month_usd, 2),
        "current_net_apr_pct": round(current_net_apr_pct, 2),
        "target_working_apr_pct": round(target_working_apr_pct, 2),
        "conservative_apr_pct": round(conservative_apr_pct, 2),
        "open_positions_count": int(open_positions_count),
        "active_notional_usd": round(active_notional_usd, 2),
        "reserve_notional_usd": round(reserve_notional_usd, 2),
        "days_observed": round(float(days_observed), 1),
        "eta_breakeven_days": eta_days,
        "eta_breakeven_date_utc": eta_date_utc,
        "eta_target_mode_days": eta_target_mode_days,
        "status_code": status_code,
        "status_en": status_en,
        "status_ru": status_ru,
        "history": history,
        "forecast_30d": _build_forecast_fan(
            now_utc=now_utc,
            current_equity_usd=current_equity_usd,
            starting_capital_usd=start_cap,
            net_carry_per_day_usd=net_carry_per_day_usd,
            target_working_apr_pct=target_working_apr_pct,
            conservative_apr_pct=conservative_apr_pct,
            horizon_days=30,
            step_days=5,
            days_observed=days_observed,
        ),
        "forecast_90d": _build_forecast_fan(
            now_utc=now_utc,
            current_equity_usd=current_equity_usd,
            starting_capital_usd=start_cap,
            net_carry_per_day_usd=net_carry_per_day_usd,
            target_working_apr_pct=target_working_apr_pct,
            conservative_apr_pct=conservative_apr_pct,
            horizon_days=90,
            step_days=10,
            days_observed=days_observed,
        ),
    }


def _deal_payback_pct(tot_c: float, rem_usd: float) -> float:
    if tot_c <= 1e-6:
        return 100.0
    if rem_usd <= 0.001:
        return 100.0
    return min(99.9, max(0.0, ((tot_c - rem_usd) / tot_c) * 100.0))


def _build_closed_deals_analytics(
    data_root: Path,
    *,
    sp_state: dict[str, Any] | None,
    cd_state: dict[str, Any] | None,
    h3_state: dict[str, Any] | None,
    tn_per_coin: list[Any],
    sp_tag: str,
    cd_tag: str,
    h3_tag: str,
    tn_tag: str,
    cx_state: dict[str, Any] | None = None,
    sa_state: dict[str, Any] | None = None,
    cx_tag: str = "$100k",
    sa_tag: str = "$100k",
    paper_closed_rows_out: list[dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Summarize closed-deal payback hit-rates and recent round-trips across ledgers."""
    summaries: list[dict[str, Any]] = []
    recent: list[dict[str, Any]] = []

    def _clean_opt_str(val: Any) -> str:
        if val is None:
            return ""
        try:
            if pd.isna(val):
                return ""
        except (TypeError, ValueError):  # array-like values: ambiguous truth value, not a scalar NA
            pass
        s = str(val).strip()
        return "" if s.lower() == "nan" else s

    def _fmt_ts(ms: int) -> str:
        if ms <= 0:
            return "—"
        return datetime.fromtimestamp(ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    # 1. Spot + Perp closed deals
    sp_trades = _read_parquet_cached(data_root / "hl_spot_perp_paper" / "trades.parquet")
    sp_closed_rows: list[dict[str, Any]] = []
    if sp_trades is not None and not sp_trades.empty and "action" in sp_trades.columns:
        open_ts_by_sym: dict[str, int] = {}
        open_cost_by_sym: dict[str, float] = {}
        for row in sp_trades.to_dict("records"):
            act = str(row.get("action") or "").upper()
            sym = str(row.get("base_symbol") or row.get("coin") or "UNKNOWN")
            t_ms = int(_sf(row.get("tick_ms"), _sf(row.get("ts_ms"), 0.0)))
            if act == "OPEN":
                open_ts_by_sym[sym] = t_ms
                open_cost_by_sym[sym] = abs(_sf(row.get("cost_usd"), 0.0))
            elif act == "CLOSE":
                o_ts = open_ts_by_sym.get(sym, 0)
                hrs_raw = row.get("hours_held")
                hrs = _sf(hrs_raw, (t_ms - o_ts) / 3_600_000.0 if (o_ts > 0 and t_ms > o_ts) else 0.0)
                exit_c = abs(_sf(row.get("cost_usd"), 0.0))
                rt_c = _sf(row.get("round_trip_cost_usd"), open_cost_by_sym.get(sym, exit_c) + exit_c)
                has_net = row.get("final_net_pnl_usd") is not None and not pd.isna(row.get("final_net_pnl_usd"))
                row_fund = row.get("funding_pnl_usd") if row.get("funding_pnl_usd") is not None and not pd.isna(row.get("funding_pnl_usd")) else row.get("cum_funding_usd")
                row_basis = row.get("basis_pnl_usd") if row.get("basis_pnl_usd") is not None and not pd.isna(row.get("basis_pnl_usd")) else row.get("cum_basis_mtm_usd")
                row_collat = row.get("collateral_yield_usd") if row.get("collateral_yield_usd") is not None and not pd.isna(row.get("collateral_yield_usd")) else row.get("cum_collateral_yield_usd")
                if has_net:
                    net_v = _sf(row.get("final_net_pnl_usd"), 0.0)
                elif row.get("net_pnl_usd") is not None and not pd.isna(row.get("net_pnl_usd")):
                    net_v = _sf(row.get("net_pnl_usd"), 0.0)
                elif row_fund is not None and not pd.isna(row_fund):
                    net_v = _sf(row_fund, 0.0) + _sf(row_basis, 0.0) + _sf(row_collat, 0.0) - rt_c
                else:
                    net_v = None
                paid_ok = bool(row.get("paid_back")) if row.get("paid_back") is not None and not pd.isna(row.get("paid_back")) else (bool(net_v is not None and net_v >= 0.0))
                sp_closed_rows.append(
                    {
                        "_ts_ms": t_ms,
                        "strategy_id": "spot_perp_paper",
                        "strategy_label_en": "Spot + Perp + HLP",
                        "strategy_label_ru": "Спот + Перп + HLP",
                        "symbol": sym,
                        "closed_at_utc": str(row.get("observed_at_utc") or _fmt_ts(t_ms)),
                        "hours_held": round(max(0.0, hrs), 1),
                        "round_trip_cost_usd": round(rt_c, 2),
                        "net_pnl_usd": round(net_v, 2) if net_v is not None else None,
                        "paid_back": paid_ok,
                        "reason": _clean_opt_str(row.get("reason")) or _clean_opt_str(row.get("exit_reason")) or "exit",
                    }
                )
    sp_closed_cnt = max(len(sp_closed_rows), int(_sf((sp_state or {}).get("closed_positions_count"), 0.0)))
    sp_paid_cnt = max(
        sum(1 for r in sp_closed_rows if r["paid_back"]),
        int(_sf((sp_state or {}).get("payback_achieved_count"), 0.0)),
    )
    sp_has_row_net = any(r["net_pnl_usd"] is not None for r in sp_closed_rows)
    sp_has_missing_row_net = any(r["net_pnl_usd"] is None for r in sp_closed_rows)
    sp_state_has_cum = isinstance(sp_state, dict) and (
        sp_state.get("cum_costs_usd") is not None or sp_state.get("cum_funding_usd") is not None
    )
    if sp_has_row_net and not sp_has_missing_row_net:
        sp_real_pnl: float | None = round(sum(r["net_pnl_usd"] for r in sp_closed_rows if r["net_pnl_usd"] is not None), 2)
    elif sp_closed_cnt > 0 and sp_state_has_cum and sp_state is not None:
        sp_open_pos = _extract_positions_list(sp_state.get("positions"))
        open_f = sum(_sf(p.get("cum_funding_usd"), 0.0) for _, p in sp_open_pos)
        open_b = sum(_sf(p.get("cum_basis_mtm_usd"), 0.0) for _, p in sp_open_pos)
        open_y = sum(_sf(p.get("cum_collateral_yield_usd"), 0.0) for _, p in sp_open_pos)
        open_c = sum(abs(_sf(p.get("cum_cost_usd"), _sf(p.get("entry_cost_usd"), 0.0))) for _, p in sp_open_pos)
        closed_f = _sf(sp_state.get("cum_funding_usd"), 0.0) - open_f
        closed_b = _sf(sp_state.get("cum_basis_mtm_usd"), 0.0) - open_b
        closed_y = _sf(sp_state.get("cum_collateral_yield_usd"), 0.0) - open_y
        closed_c = max(0.0, abs(_sf(sp_state.get("cum_costs_usd"), 0.0)) - open_c)
        sp_real_pnl = round(closed_f + closed_b + closed_y - closed_c, 2)
    elif sp_has_row_net:
        sp_real_pnl = round(sum(r["net_pnl_usd"] for r in sp_closed_rows if r["net_pnl_usd"] is not None), 2)
    else:
        sp_real_pnl = None
    summaries.append(
        {
            "strategy_id": "spot_perp_paper",
            "label_en": f"Spot + Perp + HLP ({sp_tag})",
            "label_ru": f"Спот + Перп + HLP ({sp_tag})",
            "closed_count": sp_closed_cnt,
            "paid_back_count": sp_paid_cnt,
            "payback_hit_rate_pct": round((sp_paid_cnt / sp_closed_cnt) * 100.0, 1) if sp_closed_cnt > 0 else None,
            "avg_hold_hours": round(sum(r["hours_held"] for r in sp_closed_rows) / len(sp_closed_rows), 1)
            if sp_closed_rows
            else None,
            "realized_net_pnl_usd": sp_real_pnl,
        }
    )
    recent.extend(sp_closed_rows)
    if paper_closed_rows_out is not None:
        paper_closed_rows_out.extend(sp_closed_rows)

    # 2. Cross-DEX, 3. HIP-3, and optional CEXxDEX / Stat-Arb closed deals
    pair_specs: list[tuple[str, str, dict[str, Any] | None, str, str, str, str]] = [
        (
            "cross_dex_paper",
            "hl_cross_dex_paper",
            cd_state,
            f"Cross-DEX HL×Lighter×Ext ({cd_tag})",
            f"Кросс-DEX HL×Lighter×Ext ({cd_tag})",
            "Cross-DEX HL×Lighter×Ext",
            "Кросс-DEX HL×Lighter×Ext",
        ),
        (
            "hip3_paper",
            "hl_hip3_paper",
            h3_state,
            f"HIP-3 Cross-Builder ({h3_tag})",
            f"HIP-3 Меж-площадочный ({h3_tag})",
            "HIP-3 Cross-Builder",
            "HIP-3 Меж-площадочный",
        ),
    ]
    if isinstance(cx_state, dict):
        pair_specs.append(
            (
                "cex_dex_paper",
                "hl_cex_dex_paper",
                cx_state,
                f"CEX×DEX HL×OKX/Bybit/Bin ({cx_tag})",
                f"CEX×DEX HL×OKX/Bybit/Bin ({cx_tag})",
                "CEX×DEX HL×OKX/Bybit/Bin",
                "CEX×DEX HL×OKX/Bybit/Bin",
            )
        )
    if isinstance(sa_state, dict):
        pair_specs.append(
            (
                "stat_arb_paper",
                "hl_stat_arb_paper",
                sa_state,
                f"Stat-Arb Pairs ({sa_tag})",
                f"Стат-арбитраж пар ({sa_tag})",
                "Stat-Arb Pairs",
                "Стат-арбитраж пар",
            )
        )
    for st_id, folder, st_doc, lbl_en, lbl_ru, short_en, short_ru in pair_specs:
        tr_df = _read_parquet_cached(data_root / folder / "trades.parquet")
        c_rows: list[dict[str, Any]] = []
        if tr_df is not None and not tr_df.empty and "action" in tr_df.columns:
            open_cost_map: dict[str, float] = {}
            open_ts_map: dict[str, int] = {}
            partial_net_map: dict[str, float] = {}
            partial_rt_map: dict[str, float] = {}
            for row in tr_df.to_dict("records"):
                act = str(row.get("action") or "").upper()
                sym = str(row.get("pair") or row.get("base_symbol") or row.get("coin") or "UNKNOWN")
                t_ms = int(_sf(row.get("ts_ms"), _sf(row.get("tick_ms"), 0.0)))
                if act == "OPEN":
                    open_cost_map[sym] = abs(_sf(row.get("cost_usd"), 0.0))
                    partial_net_map[sym] = 0.0
                    partial_rt_map[sym] = 0.0
                    if t_ms > 0:
                        open_ts_map[sym] = t_ms
                elif act == "PARTIAL_CLOSE":
                    partial_net_map[sym] = partial_net_map.get(sym, 0.0) + _sf(row.get("final_net_pnl_usd"), 0.0)
                    raw_p_rt = row.get("round_trip_cost_usd")
                    p_cost = abs(_sf(row.get("cost_usd"), 0.0))
                    partial_rt_map[sym] = partial_rt_map.get(sym, 0.0) + (
                        abs(_sf(raw_p_rt, 0.0))
                        if (raw_p_rt is not None and not pd.isna(raw_p_rt))
                        else p_cost
                    )
                elif act == "CLOSE":
                    o_ts = open_ts_map.get(sym, 0)
                    raw_hrs = row.get("hours_held")
                    hrs_fallback = (t_ms - o_ts) / 3_600_000.0 if (o_ts > 0 and t_ms > o_ts) else 0.0
                    hrs = max(0.0, _sf(raw_hrs, hrs_fallback) if (raw_hrs is not None and not pd.isna(raw_hrs)) else hrs_fallback)
                    exit_c = abs(_sf(row.get("cost_usd"), 0.0))
                    raw_rt = row.get("round_trip_cost_usd")
                    rt_c = (
                        abs(_sf(raw_rt, 0.0))
                        if (raw_rt is not None and not pd.isna(raw_rt))
                        else (open_cost_map.get(sym, exit_c) + exit_c)
                    ) + partial_rt_map.pop(sym, 0.0)
                    net_v = _sf(row.get("final_net_pnl_usd"), 0.0) + partial_net_map.pop(sym, 0.0)
                    paid_ok = net_v >= -1e-6
                    c_rows.append(
                        {
                            "_ts_ms": t_ms,
                            "strategy_id": st_id,
                            "strategy_label_en": short_en,
                            "strategy_label_ru": short_ru,
                            "symbol": sym,
                            "closed_at_utc": _fmt_ts(t_ms),
                            "hours_held": round(hrs, 1),
                            "round_trip_cost_usd": round(rt_c, 2),
                            "net_pnl_usd": round(net_v, 2),
                            "paid_back": paid_ok,
                            "reason": _clean_opt_str(row.get("exit_reason")) or _clean_opt_str(row.get("reason")) or "apr_decay",
                        }
                    )
        closed_cnt = max(len(c_rows), int(_sf((st_doc or {}).get("closed_pairs_count"), 0.0)))
        paid_cnt = max(sum(1 for r in c_rows if r["paid_back"]), int(_sf((st_doc or {}).get("payback_achieved_count"), 0.0)))
        summaries.append(
            {
                "strategy_id": st_id,
                "label_en": lbl_en,
                "label_ru": lbl_ru,
                "closed_count": closed_cnt,
                "paid_back_count": paid_cnt,
                "payback_hit_rate_pct": round((paid_cnt / closed_cnt) * 100.0, 1) if closed_cnt > 0 else None,
                "avg_hold_hours": round(sum(r["hours_held"] for r in c_rows) / len(c_rows), 1) if c_rows else None,
                "realized_net_pnl_usd": round(sum(r["net_pnl_usd"] for r in c_rows if r["net_pnl_usd"] is not None), 2)
                if c_rows
                else None,
            }
        )
        recent.extend(c_rows)
        if paper_closed_rows_out is not None:
            paper_closed_rows_out.extend(c_rows)

    # 4. Closed coins on Live Testnet ALO
    tn_closed: list[dict[str, Any]] = []
    for pc in tn_per_coin:
        if not isinstance(pc, dict):
            continue
        pos_sz = _sf(pc.get("position_sz"), 0.0)
        fills_cnt = int(_sf(pc.get("fills_count"), 0.0))
        c_net = _sf(pc.get("net_pnl_usd"), 0.0)
        c_fees = abs(_sf(pc.get("fees_usd"), 0.0))
        if abs(pos_sz) <= 1e-12 and (fills_cnt > 0 or abs(c_net) > 0.005 or c_fees > 0.005):
            c_sym = str(pc.get("coin") or "UNKNOWN")
            tn_closed.append(
                {
                    "_ts_ms": 0,
                    "strategy_id": "testnet_alo_live",
                    "strategy_label_en": "Live Testnet ALO",
                    "strategy_label_ru": "Живой Testnet ALO",
                    "symbol": c_sym,
                    "closed_at_utc": "Closed",
                    "hours_held": None,
                    "round_trip_cost_usd": round(c_fees, 2),
                    "net_pnl_usd": round(c_net, 2),
                    "paid_back": c_net >= 0.0,
                    "reason": "rebalance_close",
                }
            )
    tn_paid = sum(1 for r in tn_closed if r["paid_back"])
    summaries.append(
        {
            "strategy_id": "testnet_alo_live",
            "label_en": f"Live Testnet ALO ({tn_tag})",
            "label_ru": f"Живой Testnet ALO ({tn_tag})",
            "closed_count": len(tn_closed),
            "paid_back_count": tn_paid,
            "payback_hit_rate_pct": round((tn_paid / len(tn_closed)) * 100.0, 1) if tn_closed else None,
            "avg_hold_hours": None,
            "realized_net_pnl_usd": round(sum(r["net_pnl_usd"] for r in tn_closed if r["net_pnl_usd"] is not None), 2)
            if tn_closed
            else None,
        }
    )
    recent.extend(tn_closed)

    recent.sort(key=lambda r: (int(r.get("_ts_ms") or 0), abs(_sf(r.get("net_pnl_usd"), 0.0))), reverse=True)
    clean_recent = [{k: v for k, v in r.items() if k != "_ts_ms"} for r in recent[:12]]
    return summaries, clean_recent


def _build_boros_locks(ov: dict[str, Any], sp_pos_list: list[tuple[str, dict[str, Any]]]) -> list[dict[str, Any]]:
    """Extract actionable Pendle Boros fixed-rate funding lock markets for HL carry underlyings."""
    boros_doc = dict_or_empty(ov.get("boros"))
    markets = boros_doc["markets"] if isinstance(boros_doc.get("markets"), list) else []
    held_syms = {sym.upper() for sym, _ in sp_pos_list}
    locks: list[dict[str, Any]] = []
    for m in markets:
        if not isinstance(m, dict):
            continue
        if m.get("is_spread_market") or not m.get("is_hyperliquid", True):
            continue
        bid_apr = m.get("best_bid_apr_pct")
        if bid_apr is None or _sf(bid_apr, 0.0) <= 1.0:
            continue
        und = str(m.get("underlying") or "").upper()
        fl_apr = _sf(m.get("floating_apr_pct"), 0.0)
        fx_apr = _sf(bid_apr, 0.0)
        days_m = _sf(m.get("days_to_maturity"), 0.0)
        if days_m < 2.0:
            continue
        edge = fx_apr - fl_apr
        is_held = und in held_syms
        locks.append(
            {
                "market_id": int(_sf(m.get("market_id"), 0.0)),
                "underlying": und,
                "symbol": str(m.get("name") or m.get("symbol") or und),
                "days_to_maturity": round(days_m, 1),
                "fixed_bid_apr_pct": round(fx_apr, 2),
                "floating_apr_pct": round(fl_apr, 2),
                "lock_edge_pct": round(edge, 2),
                "held_in_spot_perp": is_held,
                "note_en": (
                    f"Locks +{fx_apr:.2f}% fixed APR for {days_m:.0f}d ({edge:+.2f}% vs floating) — eliminates funding-flip risk."
                ),
                "note_ru": (
                    f"Фиксирует +{fx_apr:.2f}% годовых на {days_m:.0f} дн. ({edge:+.2f}% к плавающей) — убирает риск смены знака фандинга."
                ),
            }
        )
    locks.sort(key=lambda r: (1 if r["held_in_spot_perp"] else 0, r["fixed_bid_apr_pct"]), reverse=True)
    return locks[:6]


def _ticks_max_drawdown_pct(
    df: pd.DataFrame | None,
    *,
    starting_capital_usd: float | None = None,
) -> float | None:
    """Compute true peak-to-trough max drawdown (%) across a ticks.parquet equity series.

    When ``starting_capital_usd`` is supplied (> 0), seeds the initial running peak at
    ``starting_capital_usd`` (or ``1.0`` for share-price columns) for parity with ``/analytics``.
    """
    if df is None or df.empty:
        return None
    work = df
    if "tick_ms" in work.columns:
        try:
            work = work.sort_values("tick_ms", kind="mergesort")
        except Exception as exc:
            note_degraded(__name__, "ticks_sort", exc)
    if "nav_guard_triggered" in work.columns:
        try:
            work = work[~work["nav_guard_triggered"].fillna(False).astype(bool)]
        except Exception as exc:
            note_degraded(__name__, "nav_guard_filter", exc)
    has_start_peak = (
        starting_capital_usd is not None
        and math.isfinite(float(starting_capital_usd))
        and float(starting_capital_usd) > 0.0
    )
    min_len = 1 if has_start_peak else 2
    series: pd.Series | None = None
    chosen_col: str | None = None
    for col in ("net_equity_usd", "equity_usd", "gross_equity_usd", "net_share_price", "gross_share_price"):
        if col in work.columns:
            cand = pd.to_numeric(work[col], errors="coerce").dropna()
            cand = cand[cand > 0.0]
            if len(cand) >= min_len:
                series = cand
                chosen_col = col
                break
    if series is None or len(series) < min_len or chosen_col is None:
        return None
    if has_start_peak and starting_capital_usd is not None:
        peak = float(starting_capital_usd) if chosen_col in ("net_equity_usd", "equity_usd", "gross_equity_usd") else 1.0
    else:
        peak = -1.0
    max_dd = 0.0
    for val in series.tolist():
        v = float(val)
        if not math.isfinite(v) or v <= 0.0:
            continue
        if v > peak:
            peak = v
        elif peak > 0.0:
            dd = (peak - v) / peak * 100.0
            if dd > max_dd:
                max_dd = dd
    return round(max_dd, 4)


def _build_go_live_gate(
    strategies: list[dict[str, Any]],
    closed_summary: list[dict[str, Any]],
    churn_detectors: list[dict[str, Any]],
    ov: dict[str, Any],
    *,
    rolling_paper_deals: list[dict[str, Any]] | None = None,
    rolling_window_days: float = 14.0,
    rolling_max_deals: int = 20,
    now_ms: int | None = None,
    excluded_strategy_ids: set[str] | frozenset[str] | None = None,
    cohort_cutoff_ms: int = 0,
    testnet_risk: dict[str, Any] | None = None,
    autopilot_max_dd_pct: float | None = None,
    reconciliation_bridge: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate objective readiness gates before enabling Mainnet real-capital execution.

    The rolling window of closed deals ends at ``now_ms`` (at the newest deal when no time is given).
    """
    ap_churn = next((c for c in churn_detectors if c.get("strategy_id") == "autopilot"), None) or {}
    ap = next((s for s in strategies if s.get("strategy_id") == "autopilot"), strategies[0] if strategies else {})
    ap_days = _sf(ap_churn.get("days_observed"), _sf(ap.get("days_observed"), 0.0))
    ap_start = _sf(ap.get("starting_capital_usd"), 250_000.0)
    ap_eq = _sf(ap.get("current_equity_usd"), ap_start)
    ap_net_pct = _sf(ap.get("net_delta_pct"), 0.0)
    # True peak-to-trough MaxDD including starting_capital_usd in the running peak (parity with /analytics)
    ap_dd_candidates: list[float] = [abs(min(0.0, ap_net_pct))]
    ap_hist = ap["history"] if isinstance(ap.get("history"), list) else []
    if ap_hist and ap_start > 0.0:
        h_peak = float(ap_start)
        h_max_dd = 0.0
        for h_pt in ap_hist:
            if not isinstance(h_pt, dict):
                continue
            h_eq = _sf(h_pt.get("equity_usd"), 0.0)
            if h_eq <= 0.0:
                continue
            if h_eq > h_peak:
                h_peak = h_eq
            elif h_peak > 0.0:
                h_max_dd = max(h_max_dd, (h_peak - h_eq) / h_peak * 100.0)
        if h_max_dd > 0.0:
            ap_dd_candidates.append(h_max_dd)
    if autopilot_max_dd_pct is not None and math.isfinite(float(autopilot_max_dd_pct)):
        ap_dd_candidates.append(max(0.0, float(autopilot_max_dd_pct)))
    if ap.get("max_drawdown_pct") is not None:
        ap_dd_candidates.append(max(0.0, _sf(ap.get("max_drawdown_pct"), 0.0)))
    ap_ov_st = dict_or_empty(ov.get("autopilot"))
    hwm_sp = max(1.0, _sf(ap_ov_st.get("hwm_net_share_price"), 0.0))
    cur_sp = _sf(ap_ov_st.get("net_share_price"), 0.0)
    if cur_sp > 0.0 and hwm_sp > cur_sp:
        ap_dd_candidates.append((hwm_sp - cur_sp) / hwm_sp * 100.0)
    hwm_g_sp = max(1.0, _sf(ap_ov_st.get("hwm_gross_share_price"), 0.0))
    cur_g_sp = _sf(ap_ov_st.get("gross_share_price"), 0.0)
    if cur_g_sp > 0.0 and hwm_g_sp > cur_g_sp:
        ap_dd_candidates.append((hwm_g_sp - cur_g_sp) / hwm_g_sp * 100.0)
    ap_dd_pct = round(max(ap_dd_candidates), 2)
    ap_pace = _sf(ap.get("net_carry_per_day_usd"), 0.0)

    excl = set(excluded_strategy_ids) if excluded_strategy_ids is not None else set(SANDBOX_PAPER_STRATEGY_IDS)
    excl.add("testnet_alo_live")
    paper_closed = [c for c in closed_summary if str(c.get("strategy_id") or "") not in excl]
    all_closed = sum(int(_sf(c.get("closed_count"), 0.0)) for c in paper_closed)
    all_paid = sum(int(_sf(c.get("paid_back_count"), 0.0)) for c in paper_closed)

    if rolling_paper_deals:
        eligible_deals = [
            r
            for r in rolling_paper_deals
            if str(r.get("strategy_id") or "") not in excl
            and (cohort_cutoff_ms <= 0 or int(r.get("_ts_ms") or 0) >= cohort_cutoff_ms)
        ]
        ordered_deals = sorted(
            eligible_deals,
            # Of deals closed at the same instant, the losing ones come first: the cut must not favour a pass.
            key=lambda r: (int(r.get("_ts_ms") or 0), 0 if r.get("paid_back") else 1),
            reverse=True,
        )
        max_deal_ts = max((int(r.get("_ts_ms") or 0) for r in ordered_deals), default=0)
        if max_deal_ts > 0 and rolling_window_days > 0.0:
            window_end_ms = max_deal_ts if now_ms is None else now_ms
            cutoff_ms = window_end_ms - int(rolling_window_days * 86_400_000)
            window_deals = [r for r in ordered_deals if int(r.get("_ts_ms") or 0) >= cutoff_ms][: max(1, rolling_max_deals)]
        else:
            window_deals = ordered_deals[: max(1, rolling_max_deals)]
        tot_closed = len(window_deals)
        tot_paid = sum(1 for r in window_deals if bool(r.get("paid_back")))
        if cohort_cutoff_ms <= 0 and all_closed > 0 and not eligible_deals:
            tot_closed, tot_paid = all_closed, all_paid
    else:
        tot_closed = all_closed
        tot_paid = all_paid

    hit_rate_pct = (tot_paid / tot_closed * 100.0) if tot_closed > 0 else 0.0

    f2c = ap_churn.get("fee_to_carry_ratio")
    f2c_val = _sf(f2c, 9.99) if f2c is not None else None

    attr = dict_or_empty(ov.get("attribution"))
    alo_fill = _sf(attr.get("real_alo_fill_rate_pct"), 0.0)
    total_fills = int(_sf(attr.get("total_fills"), 0.0))
    tn_risk = (
        testnet_risk
        if isinstance(testnet_risk, dict)
        else dict_or_empty(ov.get("testnet_risk"))
    )
    tn_risk_present = bool(
        isinstance(tn_risk, dict)
        and any(
            k in tn_risk and tn_risk.get(k) is not None
            for k in (
                "drawdown_from_peak_pct",
                "drawdown_pct",
                "capital_loss_pct",
                "unmanaged_orphan_positions",
                "equity_usd",
            )
        )
    )
    tn_dd_pct = _sf(tn_risk.get("drawdown_from_peak_pct"), _sf(tn_risk.get("drawdown_pct"), 0.0)) if tn_risk_present else 0.0
    tn_cap_loss_pct = _sf(tn_risk.get("capital_loss_pct"), 0.0) if tn_risk_present else 0.0
    tn_unmanaged_orphans = int(_sf(tn_risk.get("unmanaged_orphan_positions"), 0.0)) if tn_risk_present else 0
    tn_max_dd_gate = 5.0
    tn_worst_dd_pct = max(tn_dd_pct, tn_cap_loss_pct)
    tn_dd_breached = tn_risk_present and tn_worst_dd_pct >= tn_max_dd_gate
    tn_orphans_active = tn_risk_present and tn_unmanaged_orphans > 0

    ws = dict_or_empty(ov.get("worker_status"))
    jobs = [j for j in (ws.get("jobs") or []) if isinstance(j, dict)]
    failed_jobs = sum(1 for j in jobs if str(j.get("state") or "").lower() in ("failed", "error"))

    # Fail-closed Circuit Breaker & Exchange Reconciliation + Paper<->Live Bridge tracking diff
    cb_doc = ov["circuit_breaker"] if isinstance(ov.get("circuit_breaker"), dict) else None
    cb_present = cb_doc is not None and ("tripped" in cb_doc)
    cb_tripped = bool(cb_doc.get("tripped")) if cb_doc is not None and cb_present else False
    cb_pass = cb_present and (not cb_tripped)

    recon_doc = ov["reconciliation"] if isinstance(ov.get("reconciliation"), dict) else None
    recon_present = recon_doc is not None and isinstance(recon_doc.get("ok"), bool)
    recon_ok = bool(recon_doc.get("ok")) if recon_doc is not None and recon_present else False
    bridge_doc = (
        reconciliation_bridge
        if isinstance(reconciliation_bridge, dict)
        else (ov["reconciliation_bridge"] if isinstance(ov.get("reconciliation_bridge"), dict) else None)
    )
    bridge_diff_bps: float | None = None
    bridge_univ_bps: float | None = None
    if isinstance(bridge_doc, dict):
        raw_td = bridge_doc.get("total_tracking_diff_bps")
        if raw_td is not None and math.isfinite(_sf(raw_td, float("nan"))):
            bridge_diff_bps = round(_sf(raw_td, 0.0), 2)
        bridge_comp = (
            dict_or_empty(bridge_doc.get("bridge_components_bps"))
        )
        raw_um = bridge_doc.get("universe_mismatch_bps")
        if raw_um is None:
            raw_um = bridge_comp.get("universe_mismatch_bps")
        if raw_um is not None and math.isfinite(_sf(raw_um, float("nan"))):
            bridge_univ_bps = round(_sf(raw_um, 0.0), 2)
    elif isinstance(attr.get("paper_comparison"), dict):
        pc_td_pct = attr["paper_comparison"].get("tracking_diff_pct")
        if pc_td_pct is not None and math.isfinite(_sf(pc_td_pct, float("nan"))):
            bridge_diff_bps = round(_sf(pc_td_pct, 0.0) * 100.0, 2)
    bridge_max_diff_bps = 250.0
    bridge_breached = bridge_diff_bps is not None and abs(bridge_diff_bps) > bridge_max_diff_bps
    completeness = (bridge_doc or {}).get("data_completeness")
    comparable = (
        bridge_diff_bps is not None
        and (bridge_doc or {}).get("window_applied") is True
        and isinstance(completeness, dict)
        and all(completeness.get(k) is True for k in ("has_paper_comparison", "comparable_sources", "has_window_fills"))
    )
    recon_pass = recon_present and recon_ok and comparable and not bridge_breached

    c1_pass = ap_days >= 14.0
    c2_pass = tot_closed >= 5 and hit_rate_pct >= 60.0
    c3_pass = ap_eq >= ap_start and ap_dd_pct < 3.0
    c4_pass = f2c_val is not None and f2c_val <= 0.50 and ap_pace > 0.0
    c5_pass = alo_fill >= 85.0 and total_fills >= 20 and tn_risk_present and not tn_dd_breached and not tn_orphans_active
    c6_pass = len(jobs) >= 1 and failed_jobs == 0

    criteria = [
        {
            "id": "observation_days",
            "label_en": "Continuous Observation Window",
            "label_ru": "Непрерывное наблюдение",
            "target_en": ">= 14 days",
            "target_ru": ">= 14 дней",
            "actual_en": f"{ap_days:.1f} days",
            "actual_ru": f"{ap_days:.1f} дн.",
            "passed": c1_pass,
            "progress_pct": round(min(100.0, max(0.0, ap_days / 14.0 * 100.0)), 1),
        },
        {
            "id": "closed_hit_rate",
            "label_en": "Closed-Deal Payback Hit-Rate (14d / last 20)",
            "label_ru": "Окупаемость закрытых сделок (14 дн. / посл. 20)",
            "target_en": ">= 60% (>= 5 deals)",
            "target_ru": ">= 60% (>= 5 сделок)",
            "actual_en": (
                f"{tot_paid}/{tot_closed} ({hit_rate_pct:.0f}%)"
                + (f" [all: {all_paid}/{all_closed}]" if all_closed > tot_closed else "")
                if tot_closed > 0
                else "0/0 deals"
            ),
            "actual_ru": (
                f"{tot_paid}/{tot_closed} ({hit_rate_pct:.0f}%)"
                + (f" [всего: {all_paid}/{all_closed}]" if all_closed > tot_closed else "")
                if tot_closed > 0
                else "0/0 сделок"
            ),
            "all_time_closed": all_closed,
            "all_time_paid": all_paid,
            "window_closed": tot_closed,
            "window_paid": tot_paid,
            "passed": c2_pass,
            "progress_pct": round(
                min(100.0, max(0.0, (min(tot_closed, 5) / 5.0 * 40.0) + (min(hit_rate_pct, 60.0) / 60.0 * 60.0)))
                if tot_closed > 0
                else 0.0,
                1,
            ),
        },
        {
            "id": "autopilot_surplus_dd",
            "label_en": "Autopilot Net Surplus & MaxDD",
            "label_ru": "Плюс Автопилота и просадка",
            "target_en": f">= ${ap_start:,.0f} & DD < 3%",
            "target_ru": f">= ${ap_start:,.0f} и DD < 3%",
            "actual_en": f"${ap_eq:,.2f} ({ap_net_pct:+.2f}%, MaxDD {ap_dd_pct:.2f}%)",
            "actual_ru": f"${ap_eq:,.2f} ({ap_net_pct:+.2f}%, MaxDD {ap_dd_pct:.2f}%)",
            "max_drawdown_pct": round(ap_dd_pct, 2),
            "passed": c3_pass,
            "progress_pct": (
                100.0
                if c3_pass
                else round(
                    max(
                        0.0,
                        min(
                            75.0 if ap_dd_pct >= 3.0 else 95.0,
                            (ap_eq / max(ap_start, 1.0)) * (75.0 if ap_dd_pct >= 3.0 else 95.0),
                        ),
                    ),
                    1,
                )
            ),
        },
        {
            "id": "fee_to_carry",
            "label_en": "Fee Churn vs Carry Ratio",
            "label_ru": "Комиссии к доходу кэри",
            "target_en": "<= 0.50x & +carry",
            "target_ru": "<= 0.50x и +кэри",
            "actual_en": (
                f"{f2c_val:.2f}x ({_fmt_signed_usd(ap_pace)}/d)" if f2c_val is not None else f"No carry ({_fmt_signed_usd(ap_pace)}/d)"
            ),
            "actual_ru": (
                f"{f2c_val:.2f}x ({_fmt_signed_usd(ap_pace)}/дн)" if f2c_val is not None else f"Нет кэри ({_fmt_signed_usd(ap_pace)}/дн)"
            ),
            "passed": c4_pass,
            "progress_pct": (
                100.0
                if c4_pass
                else (round(min(90.0, max(10.0, 0.50 / max(f2c_val, 0.50) * 100.0)), 1) if (f2c_val is not None and ap_pace > 0) else 0.0)
            ),
        },
        {
            "id": "testnet_alo_quality",
            "label_en": "Testnet ALO Fill Quality & Risk Hygiene",
            "label_ru": "Качество ALO и гигиена риска Testnet",
            "target_en": ">= 85% (>= 20 fills), DD < 5%, 0 orphans",
            "target_ru": ">= 85% (>= 20 сделок), DD < 5%, 0 сирот",
            "actual_en": (
                f"{alo_fill:.1f}% ({total_fills} fills)"
                + (" · No risk telemetry" if not tn_risk_present else "")
                + (f" · DD {tn_worst_dd_pct:.1f}%" if tn_dd_breached else "")
                + (f" · {tn_unmanaged_orphans} orphan(s)" if tn_orphans_active else "")
            ),
            "actual_ru": (
                f"{alo_fill:.1f}% ({total_fills} филл.)"
                + (" · Нет данных риска" if not tn_risk_present else "")
                + (f" · DD {tn_worst_dd_pct:.1f}%" if tn_dd_breached else "")
                + (f" · {tn_unmanaged_orphans} сирот" if tn_orphans_active else "")
            ),
            "testnet_risk_telemetry_present": tn_risk_present,
            "testnet_drawdown_pct": round(tn_dd_pct, 2),
            "testnet_capital_loss_pct": round(tn_cap_loss_pct, 2),
            "testnet_unmanaged_orphans": tn_unmanaged_orphans,
            "passed": c5_pass,
            "progress_pct": round(
                (
                    min(75.0, max(0.0, alo_fill / 85.0 * 75.0))
                    if ((not tn_risk_present) or tn_dd_breached or tn_orphans_active)
                    else min(100.0, max(0.0, alo_fill / 85.0 * 100.0))
                )
                if total_fills > 0
                else 0.0,
                1,
            ),
        },
        {
            "id": "worker_reliability",
            "label_en": "Worker & Pipeline Reliability",
            "label_ru": "Стабильность воркера",
            "target_en": "0 failed jobs",
            "target_ru": "0 упавших задач",
            "actual_en": f"{failed_jobs}/{len(jobs)} failed" if jobs else "No worker telemetry",
            "actual_ru": f"{failed_jobs}/{len(jobs)} ошибок" if jobs else "Нет телеметрии воркера",
            "passed": c6_pass,
            "progress_pct": 100.0 if c6_pass else 0.0,
        },
        {
            "id": "agent_wallet_verified",
            "label_en": "Trade-Only Agent Wallet",
            "label_ru": "Торговый Agent-кошелёк",
            "target_en": "is_agent_wallet == true",
            "target_ru": "is_agent_wallet == true",
            "actual_en": (
                "Verified (trade-only)"
                if any(
                    isinstance(r, dict) and r.get("mode") != "dry_run" and r.get("is_agent_wallet") is True
                    for r in (ov.get("testnet_audit_recent") or ov.get("testnet_audit") or [])
                )
                else "Not verified yet"
            ),
            "actual_ru": (
                "Подтверждён (trade-only)"
                if any(
                    isinstance(r, dict) and r.get("mode") != "dry_run" and r.get("is_agent_wallet") is True
                    for r in (ov.get("testnet_audit_recent") or ov.get("testnet_audit") or [])
                )
                else "Не подтверждён"
            ),
            "passed": any(
                isinstance(r, dict) and r.get("mode") != "dry_run" and r.get("is_agent_wallet") is True
                for r in (ov.get("testnet_audit_recent") or ov.get("testnet_audit") or [])
            ),
            "progress_pct": 100.0
            if any(
                isinstance(r, dict) and r.get("mode") != "dry_run" and r.get("is_agent_wallet") is True
                for r in (ov.get("testnet_audit_recent") or ov.get("testnet_audit") or [])
            )
            else 0.0,
        },
        {
            "id": "global_circuit_breaker_clear",
            "label_en": "Global Circuit Breaker Clear",
            "label_ru": "Глобальный стоп-кран снят",
            "target_en": "tripped == false",
            "target_ru": "tripped == false",
            "actual_en": "Tripped" if cb_tripped else ("Clear" if cb_present else "No telemetry"),
            "actual_ru": "Сработал" if cb_tripped else ("Чисто" if cb_present else "Нет данных"),
            "passed": cb_pass,
            "progress_pct": 100.0 if cb_pass else 0.0,
        },
        {
            "id": "reconciliation_clean",
            "label_en": "Exchange Reconciliation Clean",
            "label_ru": "Сверка с биржей без расхождений",
            "target_en": "ok == true & |bridge diff| <= 250 bps",
            "target_ru": "ok == true и |мост| <= 250 б.п.",
            "actual_en": (
                "No telemetry"
                if not recon_present
                else (
                    "Drift Detected"
                    if not recon_ok
                    else (
                        f"Bridge diff {bridge_diff_bps:+.0f} bps"
                        if (comparable and bridge_breached and bridge_diff_bps is not None)
                        else ("Clean" if comparable else "Insufficient matched fills or returns")
                    )
                )
            ),
            "actual_ru": (
                "Нет данных"
                if not recon_present
                else (
                    "Расхождение"
                    if not recon_ok
                    else (
                        f"Мост {bridge_diff_bps:+.0f} б.п."
                        if (comparable and bridge_breached and bridge_diff_bps is not None)
                        else ("Чисто" if comparable else "Нет сопоставимых исполнений или доходностей")
                    )
                )
            ),
            "bridge_tracking_diff_bps": bridge_diff_bps,
            "bridge_universe_mismatch_bps": bridge_univ_bps,
            "passed": recon_pass,
            "progress_pct": 100.0 if recon_pass else 0.0,
        },
    ]

    passed_count = sum(1 for c in criteria if c["passed"])
    total_count = len(criteria)
    ready = passed_count == total_count
    readiness_pct = round((passed_count / max(total_count, 1)) * 100.0, 1)
    return {
        "ready_for_mainnet": ready,
        "passed_count": passed_count,
        "total_count": total_count,
        "readiness_pct": readiness_pct,
        "summary_en": (
            f"All {total_count} Mainnet Go-Live gates passed — ready for supervised Mainnet review."
            if ready
            else f"{passed_count}/{total_count} gates passed — keep accumulating paper & Testnet evidence before Mainnet."
        ),
        "summary_ru": (
            f"Все {total_count} критериев допуска пройдены — система готова к проверке перед запуском на Mainnet."
            if ready
            else f"Пройдено {passed_count} из {total_count} критериев — продолжаем набор статистики на Paper и Testnet."
        ),
        "criteria": criteria,
    }


def format_payback_telegram_digest(
    payback_payload: dict[str, Any],
    overview: dict[str, Any] | None = None,
) -> str:
    """Format concise daily HTML Telegram digest summarizing capital trajectory & payback speed."""
    import html as _html

    gen = str(payback_payload.get("generated_at_utc") or "")
    strategies = payback_payload.get("strategies") or []
    ap = next((s for s in strategies if s.get("strategy_id") == "autopilot"), strategies[0] if strategies else {})
    closed_sum = payback_payload.get("closed_summary") or []
    churn_list = payback_payload.get("churn_detectors") or []
    tn_ch = next((c for c in churn_list if c.get("strategy_id") == "testnet_alo_live"), None)

    ap_eq = _sf(ap.get("current_equity_usd"), 0.0)
    ap_start = _sf(ap.get("starting_capital_usd"), 250_000.0)
    ap_gap = _sf(ap.get("breakeven_required_usd"), 0.0)
    ap_pace = _sf(ap.get("net_carry_per_day_usd"), 0.0)
    ap_res = _sf(ap.get("reserve_notional_usd"), 0.0)
    ap_status = str(ap.get("status_ru") or "—")

    tot_closed = sum(int(_sf(c.get("closed_count"), 0.0)) for c in closed_sum if c.get("strategy_id") != "testnet_alo_live")
    tot_paid = sum(int(_sf(c.get("paid_back_count"), 0.0)) for c in closed_sum if c.get("strategy_id") != "testnet_alo_live")
    hit_str = f"{tot_paid}/{tot_closed} ({tot_paid / tot_closed * 100.0:.0f}%)" if tot_closed > 0 else "0/0"

    parts = [
        f"<h1>💰 Окупаемость и капитал · {_html.escape(gen)}</h1>",
        (
            f"<p><b>Автопилот (${ap_start:,.0f}):</b> <b>${ap_eq:,.2f}</b> · "
            + (f"до нуля <b>+${ap_gap:,.2f}</b>" if ap_gap > 0.01 else f"плюс <b>+${_sf(ap.get('profit_above_start_usd'), 0.0):,.2f}</b>")
            + f"<br><b>Чистая скорость:</b> <b>{_fmt_signed_usd(ap_pace)}/день</b> · {_html.escape(ap_status)}"
            + f"<br><b>Резервы:</b> ${ap_res:,.0f} · <b>Окупаемость закрытых пар:</b> {hit_str}</p>"
        ),
    ]
    rows = [
        "<tr><th align='left'>Портфель</th><th align='right'>Баланс</th><th align='right'>Ход $/дн</th><th align='left'>Статус</th></tr>"
    ]
    for st in strategies:
        lbl = _html.escape(str(st.get("label_ru") or st.get("strategy_id") or ""))
        eq_v = _sf(st.get("current_equity_usd"), 0.0)
        pace_v = _sf(st.get("net_carry_per_day_usd"), 0.0)
        st_txt = _html.escape(str(st.get("status_ru") or "—"))
        rows.append(
            f"<tr><td align='left'><b>{lbl}</b></td>"
            f"<td align='right'>${eq_v:,.2f}</td>"
            f"<td align='right'>{_fmt_signed_usd(pace_v)}</td>"
            f"<td align='left'>{st_txt}</td></tr>"
        )
    parts.append("<table bordered striped>" + "".join(rows) + "</table>")

    blocked = (tn_ch or {}).get("recent_blocked_coins") or []
    alerts = ((overview or {}).get("onchain_events") or {}).get("active_alert_keys") or []
    footer_bits: list[str] = []
    if blocked:
        footer_bits.append(f"🛡 Testnet отсек тонкий стакан: <code>{_html.escape(', '.join(str(x) for x in blocked))}</code>")
    if alerts:
        footer_bits.append(f"⚡ On-chain алерты: <code>{_html.escape(', '.join(str(x) for x in alerts))}</code>")
    if footer_bits:
        parts.append("<p>" + " · ".join(footer_bits) + "</p>")
    return "\n".join(parts)


def build_payback_payload(
    data_root: Path,
    *,
    overview: dict[str, Any] | None = None,
    now_utc: datetime | None = None,
) -> dict[str, Any]:
    """Build complete Capital & Payback payload for ``GET /api/v1/payback`` and ``overview.payback``."""
    # Imported lazily: the dashboard stack (tear sheet, MM model) is only needed by the API payload,
    # not by the scheduler jobs that import this module for the reserve-benchmark APR.
    from hl_quant.hl_portfolio_dashboard import collect_dashboard_payload, normalize_autopilot_state

    now = now_utc or datetime.now(tz=timezone.utc)
    now_ms = int(now.timestamp() * 1000)
    ov = overview if overview is not None else collect_dashboard_payload(data_root)

    autopilot = ov.get("autopilot")
    if not isinstance(autopilot, dict):
        autopilot = normalize_autopilot_state(
            read_json_safe(portfolio_store(data_root).state),
            ticks_path=portfolio_store(data_root).ticks,
        )
    sp_state = ov["spot_perp_paper"] if isinstance(ov.get("spot_perp_paper"), dict) else read_json_safe(data_root / "hl_spot_perp_paper" / "state.json")
    cd_state = ov["cross_dex_paper"] if isinstance(ov.get("cross_dex_paper"), dict) else read_json_safe(data_root / "hl_cross_dex_paper" / "state.json")
    h3_state = ov["hip3_paper"] if isinstance(ov.get("hip3_paper"), dict) else read_json_safe(data_root / "hl_hip3_paper" / "state.json")
    cx_state = ov["cex_dex_paper"] if isinstance(ov.get("cex_dex_paper"), dict) else read_json_safe(data_root / "hl_cex_dex_paper" / "state.json")
    sa_state = ov["stat_arb_paper"] if isinstance(ov.get("stat_arb_paper"), dict) else read_json_safe(data_root / "hl_stat_arb_paper" / "state.json")
    mm_paper = ov["paper"] if isinstance(ov.get("paper"), dict) else None
    mm_state = read_json_safe(data_root / "hl_metamodel" / "state.json") or {}
    tn_attr = ov["attribution"] if isinstance(ov.get("attribution"), dict) else read_json_safe(data_root / "hl_testnet_attribution" / "attribution.json")
    tn_risk = ov["testnet_risk"] if isinstance(ov.get("testnet_risk"), dict) else read_json_safe(data_root / "hl_testnet_risk" / "latest.json")
    tn_hwm = read_json_safe(data_root / "hl_testnet_hwm.json") or {}
    tn_audit_recent = ov["testnet_audit_recent"] if isinstance(ov.get("testnet_audit_recent"), list) else []

    ap_ticks_df = _read_parquet_cached(portfolio_store(data_root).ticks)
    sp_ticks_df = _read_parquet_cached(data_root / "hl_spot_perp_paper" / "ticks.parquet")
    cd_ticks_df = _read_parquet_cached(data_root / "hl_cross_dex_paper" / "ticks.parquet")
    h3_ticks_df = _read_parquet_cached(data_root / "hl_hip3_paper" / "ticks.parquet")
    cx_ticks_df = _read_parquet_cached(data_root / "hl_cex_dex_paper" / "ticks.parquet")
    sa_ticks_df = _read_parquet_cached(data_root / "hl_stat_arb_paper" / "ticks.parquet")
    mm_ticks_df = _read_parquet_cached(data_root / "hl_metamodel" / "ticks.parquet")
    tn_fills_df = _read_parquet_cached(data_root / "hl_testnet_attribution" / "fills.parquet")

    open_positions_rows: list[dict[str, Any]] = []
    strategies: list[dict[str, Any]] = []

    # 1. Spot + Perp + HLP Reserve ($100k)
    sp_start = _sf((sp_state or {}).get("starting_capital_usd"), 100_000.0)
    sp_eq = _sf((sp_state or {}).get("equity_usd"), sp_start)
    sp_hlp_usd = _sf((sp_state or {}).get("hlp_reserve_usd"), 0.0)
    sp_hlp_apr = _sf((sp_state or {}).get("hlp_apr_pct"), 0.0)
    sp_fund = _sf((sp_state or {}).get("cum_funding_usd"), 0.0)
    sp_hlp_yield = _sf((sp_state or {}).get("cum_hlp_yield_usd"), 0.0)
    sp_col_yield = _sf((sp_state or {}).get("cum_collateral_yield_usd"), 0.0)
    sp_basis = _sf((sp_state or {}).get("cum_basis_mtm_usd"), 0.0)
    sp_costs = abs(_sf((sp_state or {}).get("cum_costs_usd"), 0.0))
    sp_pos_list = _extract_positions_list((sp_state or {}).get("positions"))
    sp_days = max(1.0 / 24.0, _ticks_observed_days(sp_ticks_df))
    sp_pair_daily = 0.0
    sp_exit_cost = 0.0
    sp_active_ntl = 0.0
    sp_open_entry_costs = 0.0
    for sym, p in sp_pos_list:
        perp_ntl = abs(_sf(p.get("perp_notional_usd"), _sf(p.get("spot_notional_usd"), 0.0)))
        spot_ntl = abs(_sf(p.get("spot_notional_usd"), perp_ntl))
        if (
            p.get("rate_mode") == "boros_fixed"
            and now_ms < int(_sf(p.get("boros_maturity_ms"), 0.0))
            and _sf(p.get("boros_locked_apr_pct"), 0.0) > 0.0
        ):
            live_apr = _sf(p.get("boros_locked_apr_pct"), 0.0)
        else:
            live_apr = _sf(p.get("live_funding_apr_pct"), _sf(p.get("entry_funding_apr_pct"), 0.0))
        entry_c = abs(_sf(p.get("cum_cost_usd"), _sf(p.get("entry_cost_usd"), 0.0)))
        sp_open_entry_costs += entry_c
        stored_exit = _sf(p.get("est_exit_cost_usd"), 0.0)
        est_exit_c = stored_exit if stored_exit > 0 else (perp_ntl + spot_ntl) * 0.00045
        tot_c = entry_c + est_exit_c
        col_apr_p = _sf(p.get("collateral_apr_pct"), 0.0)
        earned_c = _sf(p.get("cum_funding_usd"), 0.0) + _sf(p.get("cum_collateral_yield_usd"), 0.0)
        b_mtm = _sf(p.get("cum_basis_mtm_usd"), 0.0)
        net_p = _sf(p.get("net_pnl_usd"), earned_c + b_mtm - entry_c)
        d_carry = (perp_ntl * (live_apr / 100.0) + spot_ntl * (col_apr_p / 100.0)) / 365.0
        eff_live_apr = live_apr + (col_apr_p * (spot_ntl / perp_ntl) if perp_ntl > 0 else col_apr_p)
        sp_pair_daily += d_carry
        sp_exit_cost += est_exit_c
        sp_active_ntl += perp_ntl + spot_ntl
        rem_usd = max(0.0, tot_c - (earned_c + b_mtm))
        eta_h = round((rem_usd / d_carry) * 24.0, 1) if rem_usd > 0.001 and d_carry > 0.001 else (0.0 if rem_usd <= 0.001 else None)
        pb_pct = _deal_payback_pct(tot_c, rem_usd)
        carry_pb = round(min(100.0, max(0.0, (earned_c / tot_c) * 100.0)), 1) if tot_c > 0.001 else 100.0
        open_positions_rows.append(
            {
                "strategy_id": "spot_perp_paper",
                "strategy_label_en": "Spot + Perp + HLP",
                "strategy_label_ru": "Спот + Перп + HLP",
                "symbol": sym,
                "direction": f"Long {format_spot_leg_label(sym, p)} / Short Perp",
                "notional_usd": round(perp_ntl, 2),
                "hours_held": round(_live_hours_held(p, now_ms), 1),
                "entry_plus_exit_cost_usd": round(tot_c, 2),
                "earned_carry_usd": round(earned_c, 2),
                "basis_mtm_usd": round(b_mtm, 2),
                "net_pnl_usd": round(net_p, 2),
                "payback_pct": round(pb_pct, 1),
                "carry_payback_pct": carry_pb,
                "carry_per_day_usd": round(d_carry, 2),
                "live_apr_pct": round(eff_live_apr, 2),
                "eta_breakeven_hours": eta_h,
                "status_code": "in_profit" if rem_usd <= 0.001 else ("recovering" if eta_h is not None else "churn_exceeds_carry"),
                "status_en": "Paid back" if rem_usd <= 0.001 else (f"~{eta_h:.0f}h left" if eta_h is not None else "Negative funding"),
                "status_ru": "Окупилась" if rem_usd <= 0.001 else (f"~{eta_h:.0f} ч до нуля" if eta_h is not None else "Отриц. фандинг"),
            }
        )
    sp_hlp_daily = sp_hlp_usd * (sp_hlp_apr / 100.0) / 365.0
    sp_swept = max(0.0, _sf((sp_state or {}).get("swept_treasury_usd"), 0.0))
    sp_t0_apr = _sf(
        (sp_state or {}).get("treasury_lending_apr_pct"),
        resolve_live_reserve_benchmark_apr(data_root)[0],
    )
    sp_idle_yield = max(
        0.0,
        _sf(
            (sp_state or {}).get("cum_tier0_lending_yield_usd"),
            _sf((sp_state or {}).get("cum_idle_yield_usd"), 0.0),
        ),
    )
    sp_t0_daily = sp_swept * (max(0.0, sp_t0_apr) / 100.0) / 365.0
    if sp_hlp_usd > 1.0:
        open_positions_rows.append(
            {
                "strategy_id": "spot_perp_paper",
                "strategy_label_en": "Spot + Perp + HLP",
                "strategy_label_ru": "Спот + Перп + HLP",
                "symbol": "HLP Vault",
                "direction": "Idle USDC Reserve",
                "notional_usd": round(sp_hlp_usd, 2),
                "hours_held": round(sp_days * 24.0, 1),
                "entry_plus_exit_cost_usd": 0.0,
                "earned_carry_usd": round(sp_hlp_yield, 2),
                "basis_mtm_usd": 0.0,
                "net_pnl_usd": round(sp_hlp_yield, 2),
                "payback_pct": 100.0,
                "carry_payback_pct": 100.0,
                "carry_per_day_usd": round(sp_hlp_daily, 2),
                "live_apr_pct": round(sp_hlp_apr, 2),
                "eta_breakeven_hours": 0.0,
                "status_code": "in_profit",
                "status_en": "Zero-fee vault yield",
                "status_ru": "Доход хранилища без комиссий",
            }
        )
    if sp_swept > 1.0:
        open_positions_rows.append(
            {
                "strategy_id": "spot_perp_paper",
                "strategy_label_en": "Spot + Perp + HLP",
                "strategy_label_ru": "Спот + Перп + HLP",
                "symbol": "Tier-0 Treasury Sweep",
                "direction": "HyperEVM Lending Reserve",
                "notional_usd": round(sp_swept, 2),
                "hours_held": round(sp_days * 24.0, 1),
                "entry_plus_exit_cost_usd": 0.0,
                "earned_carry_usd": round(sp_idle_yield, 2),
                "basis_mtm_usd": 0.0,
                "net_pnl_usd": round(sp_idle_yield, 2),
                "payback_pct": 100.0,
                "carry_payback_pct": 100.0,
                "carry_per_day_usd": round(sp_t0_daily, 2),
                "live_apr_pct": round(sp_t0_apr, 2),
                "eta_breakeven_hours": 0.0,
                "status_code": "in_profit",
                "status_en": "Zero-fee lending reserve",
                "status_ru": "Резерв лендинга (0% комиссий)",
            }
        )
    sp_gross_daily = sp_pair_daily + sp_hlp_daily + sp_t0_daily
    sp_tag = _fmt_cap_tag(sp_start)
    sp_churn_costs = _sleeve_churn_cost_usd(
        sp_ticks_df,
        "tick_costs_usd",
        total_costs_usd=sp_costs,
        open_entry_costs_usd=sp_open_entry_costs,
        open_positions=sp_pos_list,
    )
    sp_daily_fees = sp_churn_costs / max(sp_days, 1.0)
    sp_rotation = _observed_rotation(sp_ticks_df, sp_daily_fees)
    sp_row = _finalize_strategy_row(
        strategy_id="spot_perp_paper",
        label_en=f"Spot + Perp + HLP ({sp_tag})",
        label_ru=f"Спот + Перп + HLP ({sp_tag})",
        category="Market Neutral",
        is_live=False,
        starting_capital_usd=sp_start,
        current_equity_usd=sp_eq,
        sunk_entry_fees_usd=sp_costs,
        est_exit_cost_usd=sp_exit_cost,
        earned_carry_usd=sp_fund + sp_hlp_yield + sp_col_yield + sp_idle_yield,
        basis_mtm_usd=sp_basis,
        gross_carry_per_day_usd=sp_gross_daily,
        ongoing_fee_burn_per_day_usd=sp_rotation,
        mgmt_fee_per_day_usd=0.0,
        open_positions_count=len(sp_pos_list),
        active_notional_usd=sp_active_ntl,
        reserve_notional_usd=sp_hlp_usd + sp_swept,
        target_working_apr_pct=11.5,
        conservative_apr_pct=6.5,
        history=_build_usd_history_from_ticks(
            sp_ticks_df,
            starting_capital_usd=sp_start,
            current_equity_usd=sp_eq,
            eq_col_candidates=("equity_usd",),
            now_utc=now,
        ),
        now_utc=now,
        days_observed=sp_days,
        idle_reason_en="In HLP / cash — awaiting positive funding streak",
        idle_reason_ru="В резерве HLP / кэше — ждёт положительный фандинг",
    )

    # 2. Cross-DEX HL x Lighter x Extended ($50k default)
    cd_start = _sf((cd_state or {}).get("starting_capital_usd"), 50_000.0)
    cd_eq = _sf((cd_state or {}).get("equity_usd"), cd_start)
    cd_fund = _sf((cd_state or {}).get("cum_funding_usd"), 0.0)
    cd_basis = _sf((cd_state or {}).get("cum_basis_mtm_usd"), 0.0)
    cd_costs = abs(_sf((cd_state or {}).get("cum_costs_usd"), 0.0))
    cd_pos_list = _extract_positions_list((cd_state or {}).get("positions"))
    cd_days = max(1.0 / 24.0, _ticks_observed_days(cd_ticks_df))
    cd_daily = 0.0
    cd_exit_cost = 0.0
    cd_active_ntl = 0.0
    cd_open_entry_costs = 0.0
    for sym, p in cd_pos_list:
        hl_ntl = abs(_sf(p.get("hl_notional_usd"), 0.0))
        oth_ntl = abs(_sf(p.get("other_notional_usd"), 0.0))
        leg_ntl = 0.5 * (hl_ntl + oth_ntl) if (hl_ntl > 0 and oth_ntl > 0) else abs(_sf(p.get("leg_notional_usd"), 0.0))
        live_apr = _sf(p.get("live_spread_apr_pct"), _sf(p.get("entry_spread_apr_pct"), 0.0))
        entry_c = abs(_sf(p.get("cum_cost_usd"), _sf(p.get("entry_cost_usd"), 0.0)))
        cd_open_entry_costs += entry_c
        stored_exit = _sf(p.get("est_exit_cost_usd"), 0.0)
        est_exit_c = stored_exit if stored_exit > 0 else leg_ntl * 0.00065
        tot_c = entry_c + est_exit_c
        earned_c = _sf(p.get("cum_funding_usd"), 0.0)
        b_mtm = _sf(p.get("cum_basis_mtm_usd"), 0.0)
        net_p = _sf(p.get("net_pnl_usd"), earned_c + b_mtm - entry_c)
        d_carry = leg_ntl * (live_apr / 100.0) / 365.0
        cd_daily += d_carry
        cd_exit_cost += est_exit_c
        cd_active_ntl += 2.0 * leg_ntl
        rem_usd = max(0.0, tot_c - (earned_c + b_mtm))
        eta_h = round((rem_usd / d_carry) * 24.0, 1) if rem_usd > 0.001 and d_carry > 0.001 else (0.0 if rem_usd <= 0.001 else None)
        pb_pct = _deal_payback_pct(tot_c, rem_usd)
        carry_pb = round(min(100.0, max(0.0, (earned_c / tot_c) * 100.0)), 1) if tot_c > 0.001 else 100.0
        open_positions_rows.append(
            {
                "strategy_id": "cross_dex_paper",
                "strategy_label_en": "Cross-DEX HL×Lighter×Ext",
                "strategy_label_ru": "Кросс-DEX HL×Lighter×Ext",
                "symbol": sym,
                "direction": str(p.get("direction") or "HL vs Lighter"),
                "notional_usd": round(leg_ntl, 2),
                "hours_held": round(_live_hours_held(p, now_ms), 1),
                "entry_plus_exit_cost_usd": round(tot_c, 2),
                "earned_carry_usd": round(earned_c, 2),
                "basis_mtm_usd": round(b_mtm, 2),
                "net_pnl_usd": round(net_p, 2),
                "payback_pct": round(pb_pct, 1),
                "carry_payback_pct": carry_pb,
                "carry_per_day_usd": round(d_carry, 2),
                "live_apr_pct": round(live_apr, 2),
                "eta_breakeven_hours": eta_h,
                "status_code": "in_profit" if rem_usd <= 0.001 else ("recovering" if eta_h is not None else "churn_exceeds_carry"),
                "status_en": "Paid back" if rem_usd <= 0.001 else (f"~{eta_h:.0f}h left" if eta_h is not None else "Spread flipped"),
                "status_ru": "Окупилась" if rem_usd <= 0.001 else (f"~{eta_h:.0f} ч до нуля" if eta_h is not None else "Спред сжался"),
            }
        )
    cd_tag = _fmt_cap_tag(cd_start)
    cd_swept = max(0.0, _sf((cd_state or {}).get("swept_treasury_usd"), 0.0))
    cd_idle_yield = max(
        0.0,
        _sf((cd_state or {}).get("cum_idle_yield_usd"), _sf((cd_state or {}).get("reserve_yield_usd"), 0.0)),
    )
    cd_res_apr = max(
        0.0,
        _sf((cd_state or {}).get("reserve_apr_pct"), _sf((cd_state or {}).get("treasury_lending_apr_pct"), 0.0)),
    )
    cd_res_daily = cd_swept * (cd_res_apr / 100.0) / 365.0
    cd_churn_costs = _sleeve_churn_cost_usd(
        cd_ticks_df,
        "tick_costs_usd",
        total_costs_usd=cd_costs,
        open_entry_costs_usd=cd_open_entry_costs,
        open_positions=cd_pos_list,
    )
    cd_daily_fees = cd_churn_costs / max(cd_days, 1.0)
    cd_rotation = _observed_rotation(cd_ticks_df, cd_daily_fees)
    cd_row = _finalize_strategy_row(
        strategy_id="cross_dex_paper",
        label_en=f"Cross-DEX HL×Lighter×Ext ({cd_tag})",
        label_ru=f"Кросс-DEX HL×Lighter×Ext ({cd_tag})",
        category="Market Neutral",
        is_live=False,
        starting_capital_usd=cd_start,
        current_equity_usd=cd_eq,
        sunk_entry_fees_usd=cd_costs,
        est_exit_cost_usd=cd_exit_cost,
        earned_carry_usd=cd_fund + cd_idle_yield,
        basis_mtm_usd=cd_basis,
        gross_carry_per_day_usd=cd_daily + cd_res_daily,
        ongoing_fee_burn_per_day_usd=cd_rotation,
        mgmt_fee_per_day_usd=0.0,
        open_positions_count=len(cd_pos_list),
        active_notional_usd=cd_active_ntl,
        reserve_notional_usd=cd_swept,
        target_working_apr_pct=9.0,
        conservative_apr_pct=4.5,
        history=_build_usd_history_from_ticks(
            cd_ticks_df,
            starting_capital_usd=cd_start,
            current_equity_usd=cd_eq,
            eq_col_candidates=("equity_usd",),
            now_utc=now,
        ),
        now_utc=now,
        days_observed=cd_days,
        idle_reason_en="In cash — awaiting >15% Cross-DEX spread",
        idle_reason_ru="В кэше — ждёт спред >15% между DEX",
    )

    # 3. HIP-3 Cross-Builder ($50k default)
    h3_start = _sf((h3_state or {}).get("starting_capital_usd"), 50_000.0)
    h3_eq = _sf((h3_state or {}).get("equity_usd"), h3_start)
    h3_fund = _sf((h3_state or {}).get("cum_funding_usd"), 0.0)
    h3_basis = _sf((h3_state or {}).get("cum_basis_mtm_usd"), 0.0)
    h3_costs = abs(_sf((h3_state or {}).get("cum_costs_usd"), 0.0))
    h3_pos_list = _extract_positions_list((h3_state or {}).get("positions"))
    h3_days = max(1.0 / 24.0, _ticks_observed_days(h3_ticks_df))
    h3_daily = 0.0
    h3_exit_cost = 0.0
    h3_active_ntl = 0.0
    h3_open_entry_costs = 0.0
    for sym, p in h3_pos_list:
        s_ntl = abs(_sf(p.get("short_notional_usd"), 0.0))
        l_ntl = abs(_sf(p.get("long_notional_usd"), 0.0))
        leg_ntl = 0.5 * (s_ntl + l_ntl) if (s_ntl > 0 and l_ntl > 0) else abs(_sf(p.get("leg_notional_usd"), 0.0))
        live_apr = _sf(p.get("live_spread_apr_pct"), _sf(p.get("entry_spread_apr_pct"), 0.0))
        entry_c = abs(_sf(p.get("cum_cost_usd"), _sf(p.get("entry_cost_usd"), 0.0)))
        h3_open_entry_costs += entry_c
        stored_exit = _sf(p.get("est_exit_cost_usd"), 0.0)
        est_exit_c = stored_exit if stored_exit > 0 else leg_ntl * 0.0009
        tot_c = entry_c + est_exit_c
        earned_c = _sf(p.get("cum_funding_usd"), 0.0)
        b_mtm = _sf(p.get("cum_basis_mtm_usd"), 0.0)
        net_p = _sf(p.get("net_pnl_usd"), earned_c + b_mtm - entry_c)
        d_carry = leg_ntl * (live_apr / 100.0) / 365.0
        h3_daily += d_carry
        h3_exit_cost += est_exit_c
        h3_active_ntl += 2.0 * leg_ntl
        rem_usd = max(0.0, tot_c - (earned_c + b_mtm))
        eta_h = round((rem_usd / d_carry) * 24.0, 1) if rem_usd > 0.001 and d_carry > 0.001 else (0.0 if rem_usd <= 0.001 else None)
        pb_pct = _deal_payback_pct(tot_c, rem_usd)
        carry_pb = round(min(100.0, max(0.0, (earned_c / tot_c) * 100.0)), 1) if tot_c > 0.001 else 100.0
        dir_str = str(
            p.get("direction")
            or (
                f"Short {p['short_symbol']} / Long {p['long_symbol']}"
                if p.get("short_symbol") and p.get("long_symbol")
                else "HIP-3 Pair"
            )
        )
        open_positions_rows.append(
            {
                "strategy_id": "hip3_paper",
                "strategy_label_en": "HIP-3 Cross-Builder",
                "strategy_label_ru": "HIP-3 Меж-площадочный",
                "symbol": sym,
                "direction": dir_str,
                "notional_usd": round(leg_ntl, 2),
                "hours_held": round(_live_hours_held(p, now_ms), 1),
                "entry_plus_exit_cost_usd": round(tot_c, 2),
                "earned_carry_usd": round(earned_c, 2),
                "basis_mtm_usd": round(b_mtm, 2),
                "net_pnl_usd": round(net_p, 2),
                "payback_pct": round(pb_pct, 1),
                "carry_payback_pct": carry_pb,
                "carry_per_day_usd": round(d_carry, 2),
                "live_apr_pct": round(live_apr, 2),
                "eta_breakeven_hours": eta_h,
                "status_code": "in_profit" if rem_usd <= 0.001 else ("recovering" if eta_h is not None else "churn_exceeds_carry"),
                "status_en": "Paid back" if rem_usd <= 0.001 else (f"~{eta_h:.0f}h left" if eta_h is not None else "Weekend / flat spread"),
                "status_ru": "Окупилась" if rem_usd <= 0.001 else (f"~{eta_h:.0f} ч до нуля" if eta_h is not None else "Выходные / узкий спред"),
            }
        )
    h3_tag = _fmt_cap_tag(h3_start)
    h3_swept = max(0.0, _sf((h3_state or {}).get("swept_treasury_usd"), 0.0))
    h3_idle_yield = max(
        0.0,
        _sf((h3_state or {}).get("cum_idle_yield_usd"), _sf((h3_state or {}).get("reserve_yield_usd"), 0.0)),
    )
    h3_res_apr = max(
        0.0,
        _sf((h3_state or {}).get("reserve_apr_pct"), _sf((h3_state or {}).get("treasury_lending_apr_pct"), 0.0)),
    )
    h3_res_daily = h3_swept * (h3_res_apr / 100.0) / 365.0
    h3_churn_costs = _sleeve_churn_cost_usd(
        h3_ticks_df,
        "tick_costs_usd",
        total_costs_usd=h3_costs,
        open_entry_costs_usd=h3_open_entry_costs,
        open_positions=h3_pos_list,
    )
    h3_daily_fees = h3_churn_costs / max(h3_days, 1.0)
    h3_rotation = _observed_rotation(h3_ticks_df, h3_daily_fees)
    h3_row = _finalize_strategy_row(
        strategy_id="hip3_paper",
        label_en=f"HIP-3 Cross-Builder ({h3_tag})",
        label_ru=f"HIP-3 Меж-площадочный ({h3_tag})",
        category="Market Neutral",
        is_live=False,
        starting_capital_usd=h3_start,
        current_equity_usd=h3_eq,
        sunk_entry_fees_usd=h3_costs,
        est_exit_cost_usd=h3_exit_cost,
        earned_carry_usd=h3_fund + h3_idle_yield,
        basis_mtm_usd=h3_basis,
        gross_carry_per_day_usd=h3_daily + h3_res_daily,
        ongoing_fee_burn_per_day_usd=h3_rotation,
        mgmt_fee_per_day_usd=0.0,
        open_positions_count=len(h3_pos_list),
        active_notional_usd=h3_active_ntl,
        reserve_notional_usd=h3_swept,
        target_working_apr_pct=8.5,
        conservative_apr_pct=4.0,
        history=_build_usd_history_from_ticks(
            h3_ticks_df,
            starting_capital_usd=h3_start,
            current_equity_usd=h3_eq,
            eq_col_candidates=("equity_usd",),
            now_utc=now,
        ),
        now_utc=now,
        days_observed=h3_days,
        idle_reason_en="In cash — awaiting TradFi / RWA session open",
        idle_reason_ru="В кэше — ждёт открытие сессии TradFi / RWA",
    )

    # 3b. CEX x DEX HL x OKX/Bybit/Binance ($100k default, optional until first tick)
    cx_row: dict[str, Any] | None = None
    cx_eq = _sf((cx_state or {}).get("equity_usd"), 100_000.0)
    cx_days = max(1.0 / 24.0, _ticks_observed_days(cx_ticks_df))
    cx_daily = 0.0
    cx_projected: dict[str, float] = {}
    cx_fund = _sf((cx_state or {}).get("cum_funding_usd"), 0.0)
    cx_costs = abs(_sf((cx_state or {}).get("cum_costs_usd"), 0.0))
    cx_open_entry_costs = 0.0
    cx_exit_cost = 0.0
    cx_active_ntl = 0.0
    cx_swept = 0.0
    cx_idle_yield = 0.0
    cx_res_daily = 0.0
    cx_pos_list: list[tuple[str, dict[str, Any]]] = []
    cx_tag = _fmt_cap_tag(_sf((cx_state or {}).get("starting_capital_usd"), 100_000.0))
    if isinstance(cx_state, dict):
        cx_start = _sf(cx_state.get("starting_capital_usd"), 100_000.0)
        cx_basis = _sf(cx_state.get("cum_basis_mtm_usd"), 0.0)
        cx_pos_list = _extract_positions_list(cx_state.get("positions"))
        for sym, p in cx_pos_list:
            hl_ntl = abs(_sf(p.get("hl_notional_usd"), 0.0))
            cex_ntl = abs(_sf(p.get("cex_notional_usd"), _sf(p.get("other_notional_usd"), 0.0)))
            leg_ntl = 0.5 * (hl_ntl + cex_ntl) if (hl_ntl > 0 and cex_ntl > 0) else abs(_sf(p.get("leg_notional_usd"), 0.0))
            live_apr = _sf(p.get("live_spread_apr_pct"), _sf(p.get("entry_spread_apr_pct"), 0.0))
            entry_c = abs(_sf(p.get("cum_cost_usd"), _sf(p.get("entry_cost_usd"), 0.0)))
            cx_open_entry_costs += entry_c
            stored_exit = _sf(p.get("est_exit_cost_usd"), 0.0)
            est_exit_c = stored_exit if stored_exit > 0 else leg_ntl * 0.0007
            tot_c = entry_c + est_exit_c
            earned_c = _sf(p.get("cum_funding_usd"), 0.0)
            b_mtm = _sf(p.get("cum_basis_mtm_usd"), 0.0)
            net_p = _sf(p.get("net_pnl_usd"), earned_c + b_mtm - entry_c)
            d_carry = leg_ntl * (live_apr / 100.0) / 365.0
            cx_daily += d_carry
            coin = str(p.get("coin") or sym).upper()
            projected = leg_ntl * projected_spread_apr(p, live_apr) / 36_500.0
            cx_projected[coin] = cx_projected.get(coin, 0.0) + projected
            cx_exit_cost += est_exit_c
            cx_active_ntl += 2.0 * leg_ntl
            rem_usd = max(0.0, tot_c - (earned_c + b_mtm))
            eta_h = round((rem_usd / d_carry) * 24.0, 1) if rem_usd > 0.001 and d_carry > 0.001 else (0.0 if rem_usd <= 0.001 else None)
            pb_pct = _deal_payback_pct(tot_c, rem_usd)
            carry_pb = round(min(100.0, max(0.0, (earned_c / tot_c) * 100.0)), 1) if tot_c > 0.001 else 100.0
            open_positions_rows.append(
                {
                    "strategy_id": "cex_dex_paper",
                    "strategy_label_en": "CEX×DEX HL×OKX/Bybit/Bin",
                    "strategy_label_ru": "CEX×DEX HL×OKX/Bybit/Bin",
                    "symbol": sym,
                    "direction": str(p.get("direction") or "HL vs CEX"),
                    "notional_usd": round(leg_ntl, 2),
                    "hours_held": round(_live_hours_held(p, now_ms), 1),
                    "entry_plus_exit_cost_usd": round(tot_c, 2),
                    "earned_carry_usd": round(earned_c, 2),
                    "basis_mtm_usd": round(b_mtm, 2),
                    "net_pnl_usd": round(net_p, 2),
                    "payback_pct": round(pb_pct, 1),
                    "carry_payback_pct": carry_pb,
                    "carry_per_day_usd": round(d_carry, 2),
                    "live_apr_pct": round(live_apr, 2),
                    "eta_breakeven_hours": eta_h,
                    "status_code": "in_profit" if rem_usd <= 0.001 else ("recovering" if eta_h is not None else "churn_exceeds_carry"),
                    "status_en": "Paid back" if rem_usd <= 0.001 else (f"~{eta_h:.0f}h left" if eta_h is not None else "Spread flipped"),
                    "status_ru": "Окупилась" if rem_usd <= 0.001 else (f"~{eta_h:.0f} ч до нуля" if eta_h is not None else "Спред сжался"),
                }
            )
        cx_swept = max(0.0, _sf(cx_state.get("swept_treasury_usd"), 0.0))
        cx_idle_yield = max(
            0.0,
            _sf(cx_state.get("cum_idle_yield_usd"), _sf(cx_state.get("reserve_yield_usd"), 0.0)),
        )
        cx_res_apr = max(
            0.0,
            _sf(cx_state.get("reserve_apr_pct"), _sf(cx_state.get("treasury_lending_apr_pct"), 0.0)),
        )
        cx_res_daily = cx_swept * (cx_res_apr / 100.0) / 365.0
        cx_churn_costs = _sleeve_churn_cost_usd(
            cx_ticks_df,
            "tick_costs_usd",
            total_costs_usd=cx_costs,
            open_entry_costs_usd=cx_open_entry_costs,
            open_positions=cx_pos_list,
        )
        cx_daily_fees = cx_churn_costs / max(cx_days, 1.0)
        cx_rotation = _observed_rotation(cx_ticks_df, cx_daily_fees)
        cx_row = _finalize_strategy_row(
            strategy_id="cex_dex_paper",
            label_en=f"CEX×DEX HL×OKX/Bybit/Bin ({cx_tag})",
            label_ru=f"CEX×DEX HL×OKX/Bybit/Bin ({cx_tag})",
            category="Market Neutral",
            is_live=False,
            starting_capital_usd=cx_start,
            current_equity_usd=cx_eq,
            sunk_entry_fees_usd=cx_costs,
            est_exit_cost_usd=cx_exit_cost,
            earned_carry_usd=cx_fund + cx_idle_yield,
            basis_mtm_usd=cx_basis,
            gross_carry_per_day_usd=cx_daily + cx_res_daily,
            ongoing_fee_burn_per_day_usd=cx_rotation,
            mgmt_fee_per_day_usd=0.0,
            open_positions_count=len(cx_pos_list),
            active_notional_usd=cx_active_ntl,
            reserve_notional_usd=cx_swept,
            target_working_apr_pct=10.0,
            conservative_apr_pct=5.0,
            history=_build_usd_history_from_ticks(
                cx_ticks_df,
                starting_capital_usd=cx_start,
                current_equity_usd=cx_eq,
                eq_col_candidates=("equity_usd",),
                now_utc=now,
            ),
            now_utc=now,
            days_observed=cx_days,
            idle_reason_en="In cash — awaiting persistent CEX×DEX spread",
            idle_reason_ru="В кэше — ждёт устойчивый спред CEX×DEX",
        )

    # 3c. Stat-Arb Pairs ($100k default, optional until first tick)
    sa_row: dict[str, Any] | None = None
    sa_eq = _sf((sa_state or {}).get("equity_usd"), 100_000.0)
    sa_days = max(1.0 / 24.0, _ticks_observed_days(sa_ticks_df))
    sa_daily = 0.0
    sa_res_daily = 0.0
    sa_funding = _sf((sa_state or {}).get("cum_funding_usd"), 0.0)
    sa_price_pnl = _sf((sa_state or {}).get("cum_pair_pnl_usd"), 0.0) - sa_funding
    sa_costs = abs(_sf((sa_state or {}).get("cum_costs_usd"), 0.0))
    sa_open_entry_costs = 0.0
    sa_exit_cost = 0.0
    sa_active_ntl = 0.0
    sa_pos_list: list[tuple[str, dict[str, Any]]] = []
    sa_tag = _fmt_cap_tag(_sf((sa_state or {}).get("starting_capital_usd"), 100_000.0))
    if isinstance(sa_state, dict):
        sa_start = _sf(sa_state.get("starting_capital_usd"), 100_000.0)
        sa_pos_list = _extract_positions_list(sa_state.get("positions"))
        for pair_sym, p in sa_pos_list:
            ntl_a = abs(_sf(p.get("notional_a_usd"), 0.0))
            ntl_b = abs(_sf(p.get("notional_b_usd"), 0.0))
            pair_ntl = 0.5 * (ntl_a + ntl_b) if (ntl_a > 0 and ntl_b > 0) else abs(_sf(p.get("leg_notional_usd"), 0.0))
            entry_c = abs(_sf(p.get("cum_cost_usd"), 0.0))
            sa_open_entry_costs += entry_c
            est_exit_c = entry_c if entry_c > 0 else pair_ntl * 0.0008
            tot_c = entry_c + est_exit_c
            p_pnl = _sf(p.get("cum_pair_pnl_usd"), 0.0)
            net_p = _sf(p.get("net_pnl_usd"), p_pnl - entry_c)
            sa_exit_cost += est_exit_c
            sa_active_ntl += ntl_a + ntl_b
            rem_usd = max(0.0, tot_c - p_pnl)
            pb_pct = _deal_payback_pct(tot_c, rem_usd)
            hrs_p = _live_hours_held(p, now_ms)
            # Stat-Arb pairs earn mean-reversion price spread MTM, not funding carry;
            # never extrapolate short-horizon price MTM into carry_per_day_usd / carry_payback_pct.
            open_positions_rows.append(
                {
                    "strategy_id": "stat_arb_paper",
                    "strategy_label_en": "Stat-Arb Pairs",
                    "strategy_label_ru": "Стат-арбитраж пар",
                    "symbol": pair_sym,
                    "direction": str(p.get("direction") or pair_sym),
                    "notional_usd": round(pair_ntl, 2),
                    "hours_held": round(hrs_p, 1),
                    "entry_plus_exit_cost_usd": round(tot_c, 2),
                    "earned_carry_usd": 0.0,
                    "basis_mtm_usd": round(p_pnl, 2),
                    "net_pnl_usd": round(net_p, 2),
                    "payback_pct": round(pb_pct, 1),
                    "carry_payback_pct": 0.0,
                    "carry_per_day_usd": 0.0,
                    "live_apr_pct": 0.0,
                    "eta_breakeven_hours": 0.0 if rem_usd <= 0.001 else None,
                    "status_code": "in_profit" if rem_usd <= 0.001 else "recovering",
                    "status_en": "Paid back" if rem_usd <= 0.001 else "Mean-reverting pair",
                    "status_ru": "Окупилась" if rem_usd <= 0.001 else "В возврате к среднему",
                }
            )
        # Pair P&L includes funding. Only the signed funding stream belongs in carry.
        sa_daily = sa_funding / max(sa_days, 7.0)
        sa_swept = max(0.0, _sf(sa_state.get("swept_treasury_usd"), 0.0))
        sa_idle_yield = max(
            0.0,
            _sf(sa_state.get("cum_idle_yield_usd"), _sf(sa_state.get("cum_idle_reserve_yield_usd"), 0.0)),
        )
        sa_t0_apr = _sf(
            sa_state.get("reserve_apr_pct"),
            _sf(sa_state.get("idle_reserve_apr_pct"), resolve_live_reserve_benchmark_apr(data_root)[0]),
        )
        sa_res_daily = sa_swept * (sa_t0_apr / 100.0) / 365.0
        sa_churn_costs = _sleeve_churn_cost_usd(
            sa_ticks_df,
            "tick_costs_usd",
            total_costs_usd=sa_costs,
            open_entry_costs_usd=sa_open_entry_costs,
            open_positions=sa_pos_list,
        )
        sa_daily_fees = sa_churn_costs / max(sa_days, 1.0)
        sa_rotation = _observed_rotation(sa_ticks_df, sa_daily_fees)
        sa_row = _finalize_strategy_row(
            strategy_id="stat_arb_paper",
            label_en=f"Stat-Arb Pairs ({sa_tag})",
            label_ru=f"Стат-арбитраж пар ({sa_tag})",
            category="Market Neutral",
            is_live=False,
            starting_capital_usd=sa_start,
            current_equity_usd=sa_eq,
            sunk_entry_fees_usd=sa_costs,
            est_exit_cost_usd=sa_exit_cost,
            earned_carry_usd=sa_idle_yield + sa_funding,
            basis_mtm_usd=0.0,
            gross_carry_per_day_usd=sa_daily + sa_res_daily,
            ongoing_fee_burn_per_day_usd=sa_rotation,
            mgmt_fee_per_day_usd=0.0,
            open_positions_count=len(sa_pos_list),
            active_notional_usd=sa_active_ntl,
            reserve_notional_usd=sa_swept,
            target_working_apr_pct=12.0,
            conservative_apr_pct=6.0,
            history=_build_usd_history_from_ticks(
                sa_ticks_df,
                starting_capital_usd=sa_start,
                current_equity_usd=sa_eq,
                eq_col_candidates=("equity_usd",),
                now_utc=now,
            ),
            now_utc=now,
            days_observed=sa_days,
            idle_reason_en="In cash — awaiting cointegrated z-score entry",
            idle_reason_ru="В кэше — ждёт сигнал коинтеграции",
        )
        sa_row["alpha_price_pnl_usd"] = round(sa_price_pnl, 2)

    # 4. Paper Metamodel HL+CEX ($100k)
    _ws = ov.get("worker_status")
    mm_disabled = is_metamodel_disabled(mm_state, mm_paper, _ws if isinstance(_ws, dict) else read_json_safe(data_root / "hl_worker_status.json"))
    mm_start = _sf((mm_paper or {}).get("starting_capital_usd"), _sf(mm_state.get("starting_capital_usd"), 100_000.0))
    mm_eq = _sf((mm_paper or {}).get("equity_usd"), _sf(mm_state.get("equity_usd"), mm_start))
    mm_fund = _sf((mm_paper or {}).get("cum_funding_usd"), _sf(mm_state.get("cum_funding_usd"), 0.0))
    mm_costs = abs(_sf((mm_paper or {}).get("cum_costs_usd"), _sf(mm_state.get("cum_costs_usd"), 0.0)))
    if mm_ticks_df is not None and not mm_ticks_df.empty:
        if mm_fund == 0.0 and "fund_pnl_usd" in mm_ticks_df.columns:
            mm_fund = float(pd.to_numeric(mm_ticks_df["fund_pnl_usd"], errors="coerce").fillna(0.0).sum())
        if mm_costs == 0.0 and "cost_pnl_usd" in mm_ticks_df.columns:
            mm_costs = abs(float(pd.to_numeric(mm_ticks_df["cost_pnl_usd"], errors="coerce").fillna(0.0).sum()))
    mm_days = _ticks_observed_days(mm_ticks_df)
    mm_basis = (mm_eq - mm_start) - mm_fund + mm_costs
    mm_pos_raw = dict_or_empty(mm_state.get("positions")) if not mm_disabled else {}
    mm_open_items = [
        (str(sym), v)
        for sym, v in mm_pos_raw.items()
        if isinstance(v, dict) and metamodel_position_gross(v) >= 1e-4
    ]
    mm_open_cnt = len(mm_open_items)
    mm_active_ntl = sum(metamodel_position_gross(v) * mm_eq for _, v in mm_open_items)
    mm_exit_cost = mm_active_ntl * 0.00035
    mm_ongoing_costs = _post_bootstrap_cost_usd(mm_ticks_df, "cost_pnl_usd", mm_costs)
    mm_daily_carry = 0.0 if mm_disabled else (mm_fund / mm_days if mm_days > 0 else 0.0)
    mm_daily_fee_burn = 0.0 if mm_disabled else (mm_ongoing_costs / mm_days if mm_days > 0 else 0.0)
    for sym, v in sorted(mm_open_items, key=lambda kv: -metamodel_position_gross(kv[1])):
        hl_w = _sf(v.get("hl_weight"), 0.0)
        cex_w = _sf(v.get("cex_weight"), 0.0)
        cex_v = str(v.get("cex_venue") or "").upper() or "CEX"
        if abs(hl_w) >= 1e-4 and abs(cex_w) >= 1e-4:
            mm_dir = f"{'Long' if hl_w > 0 else 'Short'} HL / {'Long' if cex_w > 0 else 'Short'} {cex_v}"
        elif abs(hl_w) >= 1e-4:
            mm_dir = f"{'Long' if hl_w > 0 else 'Short'} HL (XS)"
        else:
            mm_dir = f"{'Long' if cex_w > 0 else 'Short'} {cex_v}"
        pos_ntl = metamodel_position_gross(v) * mm_eq
        est_rt_c = pos_ntl * (0.0007 + 0.5 * _sf(v.get("l2_spread_bps"), 2.0) * 1e-4)
        c_net = _sf(v.get("cum_pnl_usd"), 0.0)
        c_pb = 100.0 if c_net >= 0 else min(99.9, max(0.0, ((est_rt_c + c_net) / max(est_rt_c, 1e-6)) * 100.0))
        open_positions_rows.append(
            {
                "strategy_id": "metamodel_paper",
                "strategy_label_en": "Paper Metamodel HL+CEX",
                "strategy_label_ru": "Метамодель HL+CEX",
                "symbol": sym,
                "direction": mm_dir,
                "notional_usd": round(pos_ntl, 2),
                "hours_held": None,
                "entry_plus_exit_cost_usd": round(est_rt_c, 2),
                "earned_carry_usd": 0.0,
                "basis_mtm_usd": round(c_net, 2),
                "net_pnl_usd": round(c_net, 2),
                "payback_pct": round(c_pb, 1),
                "carry_per_day_usd": 0.0,
                "live_apr_pct": 0.0,
                "eta_breakeven_hours": 0.0 if c_net >= 0 else None,
                "status_code": "in_profit" if c_net >= 0 else "recovering",
                "status_en": "Net positive" if c_net >= 0 else "Active leg",
                "status_ru": "В плюсе" if c_net >= 0 else "В работе",
            }
        )
    mm_tag = _fmt_cap_tag(mm_start)
    mm_row = _finalize_strategy_row(
        strategy_id="metamodel_paper",
        label_en=f"Paper Metamodel HL+CEX ({mm_tag})",
        label_ru=f"Метамодель HL+CEX ({mm_tag})",
        category="Multi-Factor",
        is_live=False,
        starting_capital_usd=mm_start,
        current_equity_usd=mm_eq,
        sunk_entry_fees_usd=mm_costs,
        est_exit_cost_usd=mm_exit_cost,
        earned_carry_usd=mm_fund,
        basis_mtm_usd=mm_basis,
        gross_carry_per_day_usd=mm_daily_carry,
        mgmt_fee_per_day_usd=0.0,
        ongoing_fee_burn_per_day_usd=mm_daily_fee_burn,
        open_positions_count=mm_open_cnt,
        active_notional_usd=mm_active_ntl,
        reserve_notional_usd=0.0,
        target_working_apr_pct=12.0,
        conservative_apr_pct=6.0,
        history=_build_usd_history_from_ticks(
            mm_ticks_df,
            starting_capital_usd=mm_start,
            current_equity_usd=mm_eq,
            eq_col_candidates=("equity_usd",),
            now_utc=now,
        ),
        now_utc=now,
        days_observed=mm_days,
    )

    # 5. Capital Autopilot ($250k) — aggregates ALL sleeves (incl. HLP Savings Reserve & Crisis CTA) minus 1% mgmt fee
    ap_start = _sf((autopilot or {}).get("starting_capital_usd"), 250_000.0)
    ap_eq = _sf((autopilot or {}).get("net_equity_usd"), _sf((autopilot or {}).get("equity_usd"), ap_start))
    ap_gross_eq = _sf(
        (autopilot or {}).get("gross_equity_usd"),
        _sf((autopilot or {}).get("equity_usd"), ap_eq),
    )
    ap_mgmt = abs(_sf((autopilot or {}).get("cum_mgmt_fee_usd"), 0.0))
    ap_perf = abs(_sf((autopilot or {}).get("cum_perf_fee_usd"), 0.0)) + abs(_sf((autopilot or {}).get("accrued_perf_fee_usd"), 0.0))
    ap_reb_cost = abs(_sf((autopilot or {}).get("cum_rebalance_cost_usd"), 0.0))
    ap_sleeves = (autopilot or {})["sleeves"] if isinstance((autopilot or {}).get("sleeves"), list) else []
    ap_days = max(1.0 / 24.0, _ticks_observed_days(ap_ticks_df))

    eff_hlp_apr = sp_hlp_apr
    if eff_hlp_apr <= 0.0:
        evm_vaults = ((ov.get("hyperevm") or {}).get("vaults")) if isinstance(ov.get("hyperevm"), dict) else None
        if isinstance(evm_vaults, list) and evm_vaults and isinstance(evm_vaults[0], dict):
            eff_hlp_apr = _sf(evm_vaults[0].get("apr_pct"), 0.0)
    if eff_hlp_apr <= 0.0 and isinstance(ov.get("yield_stack"), dict):
        eff_hlp_apr = _sf(((ov.get("yield_stack") or {}).get("inputs") or {}).get("hlp_apr_pct"), 13.5)

    cd_total_daily = cd_daily + cd_res_daily
    h3_total_daily = h3_daily + h3_res_daily
    cx_total_daily = cx_daily + cx_res_daily
    sleeve_by_name = {
        "spot_perp_paper": (sp_eq, sp_days, sp_gross_daily, sp_fund + sp_hlp_yield + sp_col_yield + sp_idle_yield, sp_costs, sp_open_entry_costs, sp_exit_cost, sp_active_ntl, sp_hlp_usd + sp_swept, len(sp_pos_list), sp_rotation),
        "cross_dex_paper": (cd_eq, cd_days, cd_total_daily, cd_fund + cd_idle_yield, cd_costs, cd_open_entry_costs, cd_exit_cost, cd_active_ntl, cd_swept, len(cd_pos_list), cd_rotation),
        "hip3_paper": (h3_eq, h3_days, h3_total_daily, h3_fund + h3_idle_yield, h3_costs, h3_open_entry_costs, h3_exit_cost, h3_active_ntl, h3_swept, len(h3_pos_list), h3_rotation),
        "metamodel_paper": (mm_eq, mm_days, mm_daily_carry, mm_fund, mm_costs, 0.0, mm_exit_cost, mm_active_ntl, 0.0, mm_open_cnt, _observed_rotation(mm_ticks_df, mm_daily_fee_burn)),
    }
    if cx_row is not None:
        sleeve_by_name["cex_dex_paper"] = (cx_eq, cx_days, cx_total_daily, cx_fund + cx_idle_yield, cx_costs, cx_open_entry_costs, cx_exit_cost, cx_active_ntl, cx_swept, len(cx_pos_list), cx_rotation)
    if sa_row is not None:
        sleeve_by_name["stat_arb_paper"] = (sa_eq, sa_days, sa_daily + sa_res_daily, sa_idle_yield + sa_funding, sa_costs, sa_open_entry_costs, sa_exit_cost, sa_active_ntl, sa_swept, len(sa_pos_list), sa_rotation)

    # Additional active paper sleeves (xsec_alpha, xs_funding_shock, micro_alpha, boros) for complete Autopilot payback tracking
    _extra_sleeve_specs = (
        ("xsec_alpha_paper", "hl_xsec_alpha_paper", 50_000.0, 0.00025),
        ("xs_funding_shock_paper", "hl_xs_funding_shock_paper", 50_000.0, 0.00025),
        ("xs_session_vol_paper", "hl_xs_session_vol_paper", 50_000.0, 0.00025),
        ("xs_clv_pressure_paper", "hl_xs_clv_pressure_paper", 50_000.0, 0.00025),
        ("xs_funding_vr_paper", "hl_xs_funding_vr_paper", 50_000.0, 0.00025),
        ("promoted_alpha_pool_paper", "hl_promoted_alpha_pool_paper", 50_000.0, 0.00025),
        ("micro_alpha_paper", "hl_micro_alpha_paper", 25_000.0, 0.00035),
        ("boros_paper", "hl_boros_paper", 50_000.0, 0.0005),
    )
    sleeve_alpha_price_pnl: dict[str, float] = {}
    if sa_row is not None:
        sleeve_alpha_price_pnl["stat_arb_paper"] = sa_price_pnl

    def _book_deal_rows(strategy_id: str) -> list[dict[str, Any]]:
        return [row for row in open_positions_rows if row["strategy_id"] == strategy_id]

    # The same books for ``fund_positions`` (Spot+Perp lists its own reserves among its rows).
    fund_books: dict[str, SleeveBook] = {}
    fund_books["spot_perp_paper"] = SleeveBook(sp_eq, _book_deal_rows("spot_perp_paper"))
    fund_books["cross_dex_paper"] = SleeveBook(
        cd_eq, _book_deal_rows("cross_dex_paper"), idle_usd=cd_swept, idle_apr_pct=cd_res_apr, idle_yield_usd=cd_idle_yield
    )
    fund_books["hip3_paper"] = SleeveBook(
        h3_eq, _book_deal_rows("hip3_paper"), idle_usd=h3_swept, idle_apr_pct=h3_res_apr, idle_yield_usd=h3_idle_yield
    )
    fund_books["metamodel_paper"] = SleeveBook(mm_eq, _book_deal_rows("metamodel_paper"))
    if cx_row is not None:
        fund_books["cex_dex_paper"] = SleeveBook(
            cx_eq, _book_deal_rows("cex_dex_paper"), idle_usd=cx_swept, idle_apr_pct=cx_res_apr, idle_yield_usd=cx_idle_yield
        )
    if sa_row is not None:
        fund_books["stat_arb_paper"] = SleeveBook(
            sa_eq, _book_deal_rows("stat_arb_paper"), idle_usd=sa_swept, idle_apr_pct=max(0.0, sa_t0_apr), idle_yield_usd=sa_idle_yield
        )
    fund_own_rows: dict[str, list[dict[str, Any]]] = {}
    _fallback_t0_apr_pb = resolve_live_reserve_benchmark_apr(data_root)[0]
    for _es_id, _es_folder, _es_default_start, _es_exit_rate in _extra_sleeve_specs:
        _es_state = read_json_safe(data_root / _es_folder / "state.json")
        if not isinstance(_es_state, dict) or not _es_state:
            continue
        _es_ticks_df = _read_parquet_cached(data_root / _es_folder / "ticks.parquet")
        _es_start = max(1.0, _sf(_es_state.get("starting_capital_usd"), _es_default_start))
        _es_eq = max(1.0, _sf(_es_state.get("equity_usd"), _es_start))
        _es_days = max(1.0 / 24.0, _ticks_observed_days(_es_ticks_df))
        _es_costs = abs(_sf(_es_state.get("cum_costs_usd"), _sf(_es_state.get("cum_cost_usd"), 0.0)))
        _es_swept = max(0.0, _sf(_es_state.get("swept_treasury_usd"), 0.0))
        _es_idle_yield = max(
            0.0,
            _sf(_es_state.get("cum_idle_yield_usd"), _sf(_es_state.get("cum_idle_reserve_yield_usd"), 0.0)),
        )
        _es_t0_apr = _sf(_es_state.get("reserve_apr_pct"), _sf(_es_state.get("idle_reserve_apr_pct"), _fallback_t0_apr_pb))
        _es_res_daily = _es_swept * (max(0.0, _es_t0_apr) / 100.0) / 365.0
        _es_pos_list = _extract_positions_list(_es_state.get("positions"))
        if _es_id == "micro_alpha_paper":
            # A resting ALO quote is not a position yet: no notional, no exit cost, no open-deal count.
            _es_pos_list = [(s, p) for s, p in _es_pos_list if not is_resting_order(p)]
            _es_pos_list.extend(_extract_positions_list(_es_state.get("settlement_positions")))
        _es_active_ntl = 0.0
        _es_open_entry_c = 0.0
        _es_carry_daily = 0.0
        for _sym_e, _pe in _es_pos_list:
            _ntl_e = abs(_sf(_pe.get("notional_usd"), _sf(_pe.get("leg_notional_usd"), 0.0)))
            _es_active_ntl += _ntl_e
            _es_open_entry_c += abs(_sf(_pe.get("cum_cost_usd"), _sf(_pe.get("entry_cost_usd"), 0.0)))
            if _es_id == "boros_paper" and _ntl_e > 0.0:
                _b_apr = _sf(_pe.get("live_spread_apr_pct"), _sf(_pe.get("entry_spread_apr_pct"), 0.0))
                _es_carry_daily += _ntl_e * (_b_apr / 100.0) / 365.0
        _es_rotation = _sleeve_churn_cost_usd(
            _es_ticks_df, "tick_costs_usd", total_costs_usd=_es_costs,
            open_entry_costs_usd=_es_open_entry_c, open_positions=_es_pos_list,
        ) / max(_es_days, 1.0)
        _es_exit_cost = _es_active_ntl * _es_exit_rate
        if _es_id == "boros_paper":
            _es_earned = _sf(_es_state.get("cum_funding_usd"), 0.0) + _es_idle_yield
            _es_daily_tot = _es_carry_daily + _es_res_daily
        else:
            _es_funding = _sf(_es_state.get("cum_funding_usd"), 0.0)
            _es_price_pnl = (
                _sf(_es_state.get("cum_price_pnl_usd"), 0.0)
                + _sf(_es_state.get("cum_settlement_price_pnl_usd"), 0.0)
                + _sf(_es_state.get("cum_bounce_pnl_usd"), 0.0)
            )
            # Keep earned_carry strictly funding + Tier-0 idle yield; track signed XS/micro price MTM separately.
            _es_earned = _es_funding + _es_idle_yield
            sleeve_alpha_price_pnl[_es_id] = _es_price_pnl
            _es_daily_tot = _es_funding / max(_es_days, 7.0) + _es_res_daily
        sleeve_by_name[_es_id] = (
            _es_eq,
            _es_days,
            _es_daily_tot,
            _es_earned,
            _es_costs,
            _es_open_entry_c,
            _es_exit_cost,
            _es_active_ntl,
            _es_swept,
            len(_es_pos_list),
            _observed_rotation(_es_ticks_df, _es_rotation),
        )
        fund_books[_es_id] = SleeveBook(
            _es_eq, state=_es_state, exit_cost_rate=_es_exit_rate,
            idle_usd=_es_swept, idle_apr_pct=max(0.0, _es_t0_apr), idle_yield_usd=_es_idle_yield,
        )
    ap_cx_ratio = 0.0
    ap_rotation_daily = 0.0
    ap_gross_daily = 0.0
    ap_earned_carry = 0.0
    ap_alpha_price_pnl = 0.0
    ap_alpha_price_pnl_by_sleeve: dict[str, float] = {}
    ap_exit_cost = 0.0
    ap_active_ntl = 0.0
    ap_reserve_ntl = 0.0
    ap_open_cnt = 0
    ap_sleeve_cum_pnl = (
        autopilot["sleeve_cum_pnl_usd"]
        if isinstance(autopilot, dict) and isinstance(autopilot.get("sleeve_cum_pnl_usd"), dict)
        else {}
    )
    cta_st = (autopilot or {})["cta_state"] if isinstance((autopilot or {}).get("cta_state"), dict) else {}
    # Preserve the pre-split net expense once. Historical funding credits
    # must not cancel new, separately measured trading fees.
    if "cum_turnover_cost_usd" in cta_st:
        cta_cum_cost = max(0.0, _sf(cta_st.get("legacy_net_cost_usd"), 0.0)) + max(
            0.0, _sf(cta_st.get("cum_turnover_cost_usd"), 0.0)
        )
    else:
        cta_cum_cost = max(0.0, _sf(cta_st.get("cum_cost_usd"), 0.0))
    ap_sunk_fees = ap_mgmt + ap_perf + ap_reb_cost + cta_cum_cost
    ap_rt_pb_top = (autopilot.get("risk_telemetry") or {}) if isinstance(autopilot, dict) else {}
    eff_tier0_apr_ap = max(0.0, _sf(ap_rt_pb_top.get("tier0_lending_apr_pct"), 5.0))
    reserve_blocked = dict_or_empty(ap_rt_pb_top.get("reserve_guard")).get("blocked") is True
    _ap_attributed_cum_sleeves: set[str] = set()
    fund_positions: list[dict[str, Any]] = []
    if ap_sleeves:
        for sl in ap_sleeves:
            if not isinstance(sl, dict):
                continue
            s_name = str(sl.get("name") or "")
            alloc_usd = _sf(sl.get("allocation_usd"), ap_start * _sf(sl.get("actual_weight_pct"), 0.0) / 100.0)
            if alloc_usd <= 0.01:
                continue
            if s_name in sleeve_by_name:
                b_eq, b_days, b_daily, b_carry, b_costs, b_open_c, b_exit, b_act, b_res, b_cnt, b_rotation = sleeve_by_name[s_name]
                live_ratio = alloc_usd / max(b_eq, 1.0)
                hist_overlap = min(1.0, ap_days / max(b_days, 1e-6))
                if s_name == "cex_dex_paper":
                    ap_cx_ratio += live_ratio
                ap_gross_daily += b_daily * live_ratio
                ap_rotation_daily += b_rotation * live_ratio
                _cd, _ad, _sd = attribute_active_sleeve_pnl(s_name, sleeve_cum_pnl=ap_sleeve_cum_pnl, attributed=_ap_attributed_cum_sleeves, alpha_by_sleeve=ap_alpha_price_pnl_by_sleeve, sleeve_alpha_price_pnl=sleeve_alpha_price_pnl, b_carry=b_carry, b_costs=b_costs, b_open_c=b_open_c, live_ratio=live_ratio, hist_overlap=hist_overlap)
                ap_earned_carry += _cd; ap_alpha_price_pnl += _ad; ap_sunk_fees += _sd
                ap_exit_cost += b_exit * live_ratio
                ap_active_ntl += b_act * live_ratio
                ap_reserve_ntl += b_res * live_ratio
                ap_open_cnt += b_cnt
            elif s_name == "uninvested_cash":
                ap_reserve_ntl += alloc_usd
            elif s_name == "tier0_lending_reserve":
                _ap_attributed_cum_sleeves.add(s_name); eff_tier0_apr = 0.0 if reserve_blocked else eff_tier0_apr_ap
                t0_dir_daily = alloc_usd * (eff_tier0_apr / 100.0) / 365.0
                if isinstance(autopilot, dict) and "cum_tier0_lending_yield_usd" in autopilot:
                    t0_dir_earned = max(0.0, _sf(autopilot.get("cum_tier0_lending_yield_usd"), 0.0))
                    t0_first_ms = int(_sf(autopilot.get("tier0_lending_first_ts_ms"), 0.0))
                    t0_hours_held = (
                        max(0.0, (now.timestamp() * 1000.0 - t0_first_ms) / 3_600_000.0)
                        if t0_first_ms > 0
                        else 0.0
                    )
                else:
                    t0_dir_earned = 0.0
                    t0_hours_held = 0.0
                ap_gross_daily += t0_dir_daily
                ap_earned_carry += t0_dir_earned
                ap_reserve_ntl += alloc_usd
                open_positions_rows.insert(
                    0,
                    {
                        "strategy_id": "autopilot",
                        "strategy_label_en": "Capital Autopilot",
                        "strategy_label_ru": "Автопилот капитала",
                        "symbol": f"Tier-0 Lending ({(alloc_usd / max(ap_eq, 1.0)) * 100.0:.1f}%)",
                        "direction": "HyperEVM Stable Lending Reserve",
                        "notional_usd": round(alloc_usd, 2),
                        "hours_held": round(t0_hours_held, 1),
                        "entry_plus_exit_cost_usd": 0.0,
                        "earned_carry_usd": round(t0_dir_earned, 2),
                        "basis_mtm_usd": 0.0,
                        "net_pnl_usd": round(t0_dir_earned, 2),
                        "payback_pct": 100.0,
                        "carry_payback_pct": 100.0,
                        "carry_per_day_usd": round(t0_dir_daily, 2),
                        "live_apr_pct": round(eff_tier0_apr, 2),
                        "eta_breakeven_hours": 0.0,
                        "status_code": "in_profit",
                        "status_en": "Zero-fee lending reserve",
                        "status_ru": "Резерв лендинга (0% комиссий)",
                    },
                )
                fund_own_rows[s_name] = [open_positions_rows[0]]
            elif s_name == "hlp_savings_reserve":
                _ap_attributed_cum_sleeves.add(s_name)
                hlp_dir_daily = alloc_usd * (eff_hlp_apr / 100.0) / 365.0
                hlp_dir_earned = resolve_hlp_reserve_earned_usd(autopilot, ap_sleeve_cum_pnl, hlp_dir_daily * ap_days if (ap_ticks_df is not None and not ap_ticks_df.empty) else 0.0)
                ap_gross_daily += hlp_dir_daily
                ap_earned_carry += hlp_dir_earned
                ap_reserve_ntl += alloc_usd
                open_positions_rows.insert(
                    0,
                    {
                        "strategy_id": "autopilot",
                        "strategy_label_en": "Capital Autopilot",
                        "strategy_label_ru": "Автопилот капитала",
                        "symbol": f"HLP Savings ({(alloc_usd / max(ap_eq, 1.0)) * 100.0:.1f}%)",
                        "direction": "Direct HLP Vault Reserve",
                        "notional_usd": round(alloc_usd, 2),
                        "hours_held": round(ap_days * 24.0, 1),
                        "entry_plus_exit_cost_usd": 0.0,
                        "earned_carry_usd": round(hlp_dir_earned, 2),
                        "basis_mtm_usd": 0.0,
                        "net_pnl_usd": round(hlp_dir_earned, 2),
                        "payback_pct": 100.0,
                        "carry_payback_pct": 100.0,
                        "carry_per_day_usd": round(hlp_dir_daily, 2),
                        "live_apr_pct": round(eff_hlp_apr, 2),
                        "eta_breakeven_hours": 0.0,
                        "status_code": "in_profit",
                        "status_en": "Zero-fee vault yield",
                        "status_ru": "Доход хранилища без комиссий",
                    },
                )
                fund_own_rows[s_name] = [open_positions_rows[0]]
            elif s_name == "hyperevm_yield_stack":
                from hl_quant.autopilot.config import AutopilotConfig
                from hl_quant.hl_hyperevm_yield_stack import is_allocatable_yield_stack_strategy; _ap_attributed_cum_sleeves.add(s_name)

                ys_blended_ap = _sf((autopilot or {}).get("yield_stack_apr_pct"), 0.0)
                if reserve_blocked:
                    ys_eff_apr = 0.0
                elif ys_blended_ap > 0.0:
                    ys_eff_apr = ys_blended_ap
                else:
                    ys_doc_pb = dict_or_empty(ov.get("yield_stack"))
                    ys_strats_pb = ys_doc_pb["strategies"] if isinstance(ys_doc_pb.get("strategies"), list) else []
                    ys_eff_apr = max(
                        (
                            _sf(s.get("net_deposit_apr_pct"), 0.0)
                            for s in ys_strats_pb
                            if isinstance(s, dict)
                            and is_allocatable_yield_stack_strategy(s)
                            and (s.get("liq_buffer_pct") is None or _sf(s.get("liq_buffer_pct"), 0.0) >= 20.0)
                        ),
                        default=0.0,
                    )
                ys_dir_daily = alloc_usd * (max(0.0, ys_eff_apr) / 100.0) / 365.0
                if "hyperevm_yield_stack" in ap_sleeve_cum_pnl:
                    ys_dir_earned = max(0.0, _sf(ap_sleeve_cum_pnl.get("hyperevm_yield_stack"), 0.0))
                else:
                    ys_dir_earned = (
                        ys_dir_daily * ap_days
                        if (ap_ticks_df is not None and not ap_ticks_df.empty)
                        else 0.0
                    )
                ap_gross_daily += ys_dir_daily
                ap_earned_carry += ys_dir_earned
                ap_reserve_ntl += alloc_usd
                # Unlike Tier-0, leaving the stack is not free: the fund pays this on every withdrawal.
                ys_exit_bps = max(0.0, AutopilotConfig().yield_stack_rebalance_cost_bps)
                ap_exit_cost += alloc_usd * ys_exit_bps / 1e4
                fund_own_rows[s_name] = yield_stack_rows(
                    autopilot or {}, alloc_usd, stack_apr_pct=max(0.0, ys_eff_apr), tier0_apr_pct=eff_tier0_apr_ap,
                    exit_cost_bps=ys_exit_bps, blocked=reserve_blocked,
                )
            elif s_name == "crisis_cta":
                from hl_quant.hl_autopilot import _load_local_funding_apr_map; _ap_attributed_cum_sleeves.add(s_name)

                cta_lev = abs(_sf(cta_st.get("gross_leverage"), 0.0))
                cta_ntl = alloc_usd * cta_lev
                cta_exit = cta_ntl * 0.00045
                cta_collat_enabled = bool(cta_st.get("collateral_yield_enabled", True))
                # Conservative CTA idle-sweep aligned with hl_telemetry_diagnostics._cta_idle_cash_and_swept_tier0:
                # cap swept collateral share at uninvested max(0, 1 - gross_lev) and <= 0.90.
                cta_uninvested_frac = max(0.0, 1.0 - min(1.0, cta_lev))
                if cta_collat_enabled and cta_uninvested_frac > 0.0:
                    raw_cta_swept = cta_st.get("idle_collateral_swept_share")
                    if raw_cta_swept is not None:
                        cta_idle_sh = min(cta_uninvested_frac, max(0.0, min(0.90, _sf(raw_cta_swept, 0.0))))
                    else:
                        cta_idle_sh = min(cta_uninvested_frac, 0.90)
                else:
                    cta_idle_sh = 0.0
                cta_collat_daily = 0.0 if reserve_blocked else alloc_usd * cta_idle_sh * (eff_tier0_apr_ap / 100.0) / 365.0
                persisted_cta_fund = (
                    dict_or_empty(cta_st.get("funding_apr_by_coin"))
                )
                cta_fund_map = {**_load_local_funding_apr_map(data_root), **persisted_cta_fund}
                cta_fallback_cost_apr = abs(_sf(cta_st.get("funding_cost_fallback_apr_pct"), 10.0))
                cta_weights = dict_or_empty(cta_st.get("weights"))
                cta_opened_map = dict_or_empty(cta_st.get("leg_opened_ms"))
                cta_active = [(str(k), _sf(w, 0.0)) for k, w in cta_weights.items() if abs(_sf(w, 0.0)) >= 1e-4]
                cta_funding_daily = 0.0
                ap_exit_cost += cta_exit
                ap_active_ntl += cta_ntl
                ap_reserve_ntl += alloc_usd * cta_idle_sh
                ap_open_cnt += len(cta_active)
                for k_sym, w_val in cta_active:
                    leg_u = abs(w_val) * alloc_usd
                    base_k = k_sym.split(":", 1)[-1].upper()
                    f_apr_raw = cta_fund_map.get(k_sym, cta_fund_map.get(base_k))
                    # Longs (w > 0) pay positive funding; shorts (w < 0) receive positive funding.
                    # When no live/local funding rate exists for a coin, retain Autopilot's conservative cost fallback.
                    leg_carry_apr = (
                        (-_sf(f_apr_raw, 0.0) if w_val > 0.0 else _sf(f_apr_raw, 0.0))
                        if f_apr_raw is not None
                        else -cta_fallback_cost_apr
                    )
                    leg_daily = leg_u * (leg_carry_apr / 100.0) / 365.0
                    cta_funding_daily += leg_daily
                    opened_ms_raw = cta_opened_map.get(k_sym)
                    cta_held_h = (
                        round(max(0.0, (now_ms - int(opened_ms_raw)) / 3_600_000.0), 1)
                        if isinstance(opened_ms_raw, (int, float)) and int(opened_ms_raw) > 0
                        else None
                    )
                    cta_leg_net_pnl = 0.0
                    cta_leg_status = (
                        "in_profit"
                        if cta_leg_net_pnl > 0.0
                        else ("flat" if leg_carry_apr >= 0.0 else "recovering")
                    )
                    open_positions_rows.append(
                        {
                            "strategy_id": "autopilot",
                            "strategy_label_en": "Capital Autopilot",
                            "strategy_label_ru": "Автопилот капитала",
                            "symbol": f"{k_sym} (CTA)",
                            "direction": f"{'Long' if w_val > 0 else 'Short'} Perp TSMOM",
                            "notional_usd": round(leg_u, 2),
                            "hours_held": cta_held_h,
                            "entry_plus_exit_cost_usd": round(leg_u * 0.0009, 2),
                            "earned_carry_usd": 0.0,
                            "basis_mtm_usd": 0.0,
                            "net_pnl_usd": round(cta_leg_net_pnl, 2),
                            "payback_pct": 0.0,
                            "carry_per_day_usd": round(leg_daily, 2),
                            "live_apr_pct": round(leg_carry_apr, 2),
                            "eta_breakeven_hours": None,
                            "status_code": cta_leg_status,
                            "status_en": "Crisis tail hedge",
                            "status_ru": "Защитный CTA-рукав",
                        }
                    )
                    fund_own_rows.setdefault(s_name, []).append(
                        {**open_positions_rows[-1], "category": "cta", "side": "long" if w_val > 0 else "short", "payback_pct": None}
                    )
                ap_gross_daily += cta_collat_daily + cta_funding_daily
        # Add disjoint yield-bearing perp margin collateral + standing cross-sleeve margin netting recycle
        # (both strictly disjoint from Tier-0 idle sweep, as enforced in hl_capital_efficiency.py).
        ap_cap_eff_pb = (
            dict_or_empty(ap_rt_pb_top.get("capital_efficiency"))
        )
        if ap_cap_eff_pb.get("yield_bearing_margin_enabled"):
            collat_inc_apr = max(0.0, _sf(ap_cap_eff_pb.get("portfolio_incremental_apr_pct"), 0.0))
            if collat_inc_apr > 0.0:
                ap_gross_daily += ap_eq * (collat_inc_apr / 100.0) / 365.0
        if ap_cap_eff_pb.get("standing_margin_netting_recycle_enabled") and not reserve_blocked:
            raw_recycled_u = ap_cap_eff_pb.get("recycled_hc_margin_usd")
            if raw_recycled_u is not None:
                recycled_principal_u = max(0.0, _sf(raw_recycled_u, 0.0))
                if recycled_principal_u > 0.0 and eff_tier0_apr_ap > 0.0:
                    ap_gross_daily += recycled_principal_u * (eff_tier0_apr_ap / 100.0) / 365.0
            else:
                recycle_inc_apr = max(0.0, _sf(ap_rt_pb_top.get("standing_margin_recycle_apr_pct"), 0.0))
                hc_locked_pb = _sf(ap_cap_eff_pb.get("hc_locked_margin_usd"), -1.0)
                if hc_locked_pb >= 0.0 and ap_eq > 0.0:
                    max_recycle_apr = (0.50 * hc_locked_pb / ap_eq) * max(0.0, eff_tier0_apr_ap)
                    recycle_inc_apr = min(recycle_inc_apr, max_recycle_apr)
                if recycle_inc_apr > 0.0:
                    ap_gross_daily += ap_eq * (recycle_inc_apr / 100.0) / 365.0
        # Gated Portable Alpha Overlay: add strictly pure excess alpha minus Tier-0 opportunity cost
        # of incremental HyperCore margin (zero double-counting with Tier-0 sweep or collateral yield).
        ap_pa_pb = (
            dict_or_empty(ap_rt_pb_top.get("portable_alpha"))
        )
        if ap_pa_pb.get("enabled") and isinstance(ap_pa_pb.get("overlay_usd"), dict):
            ov_margin_map = (
                dict_or_empty(ap_pa_pb.get("per_sleeve_overlay_margin_usd"))
            )
            for ov_s, raw_ov_u in ap_pa_pb["overlay_usd"].items():
                ov_u = max(0.0, _sf(raw_ov_u, 0.0))
                if ov_u <= 0.01 or ov_s not in sleeve_by_name:
                    continue
                b_eq, _b_days, b_daily, _b_carry, _b_costs, _b_open_c, b_exit, b_act, b_res, _b_cnt, b_rotation = sleeve_by_name[ov_s]
                ov_ratio = ov_u / max(b_eq, 1.0)
                b_idle_daily = max(0.0, b_res) * (eff_tier0_apr_ap / 100.0) / 365.0
                if ov_s == "cex_dex_paper":
                    ap_cx_ratio += ov_ratio
                ov_excess_daily = (b_daily - b_idle_daily) * ov_ratio
                ov_m_u = (
                    max(0.0, _sf(ov_margin_map.get(ov_s), 0.0))
                    if ov_s in ov_margin_map
                    else ov_u * min(1.0, max(0.0, 1.0 - max(0.0, b_res) / max(b_eq, 1.0)))
                )
                ov_opp_daily = ov_m_u * (eff_tier0_apr_ap / 100.0) / 365.0
                ap_gross_daily += ov_excess_daily - ov_opp_daily
                ap_rotation_daily += b_rotation * ov_ratio
                ap_exit_cost += b_exit * ov_ratio
                ap_active_ntl += b_act * ov_ratio
                ap_reserve_ntl = max(0.0, ap_reserve_ntl - ov_m_u)
        from hl_quant.autopilot.market_data import _load_local_funding_apr_map as _fund_leg_funding_apr

        fund_positions = build_fund_positions(
            ap_sleeves,
            books=fund_books,
            fund_rows=fund_own_rows,
            overlay_usd=dict_or_empty(ap_pa_pb.get("overlay_usd")) if ap_pa_pb.get("enabled") else None,
            funding_apr_by_coin=_fund_leg_funding_apr(data_root),
            now_ms=now_ms,
        )
        _ex_c, _ex_a = attribute_remaining_autopilot_pnl(autopilot, ap_sleeve_cum_pnl, _ap_attributed_cum_sleeves, ap_alpha_price_pnl_by_sleeve)
        ap_earned_carry += _ex_c; ap_alpha_price_pnl += _ex_a
        # When crisis_cta is at 0% allocation, sleeve_cum_pnl_usd["crisis_cta"] is NET of cta_cum_cost
        # while ap_sunk_fees also retains cta_cum_cost. Gross up ap_alpha_price_pnl by cta_cum_cost so
        # ap_basis_mtm does not absorb a phantom +cta_cum_cost offset.
        if (
            cta_cum_cost > 0.0
            and "crisis_cta" not in _ap_attributed_cum_sleeves
            and "crisis_cta" in ap_sleeve_cum_pnl
            and abs(_sf(ap_sleeve_cum_pnl.get("crisis_cta"), 0.0)) > 1e-6
        ):
            ap_alpha_price_pnl += cta_cum_cost
            ap_alpha_price_pnl_by_sleeve["crisis_cta"] = round(
                ap_alpha_price_pnl_by_sleeve.get("crisis_cta", 0.0) + cta_cum_cost, 2
            )
    else:
        ap_gross_daily = (
            sp_gross_daily * (85_000.0 / max(sp_eq, 1.0))
            + cd_daily * (65_000.0 / max(cd_eq, 1.0))
            + h3_daily * (50_000.0 / max(h3_eq, 1.0))
            + 37_500.0 * (eff_hlp_apr / 100.0) / 365.0
        )
        ap_reserve_ntl = sp_hlp_usd * (85_000.0 / max(sp_eq, 1.0)) + 37_500.0
    ap_rt_mgmt = (autopilot.get("risk_telemetry") or {}) if isinstance(autopilot, dict) else {}
    raw_mgmt_mult = ap_rt_mgmt.get("mgmt_fee_base_mult")
    if raw_mgmt_mult is not None:
        eff_mgmt_mult = max(0.0, min(1.0, _sf(raw_mgmt_mult, 1.0)))
    elif ap_sleeves:
        eff_mgmt_mult = max(0.0, min(1.0, 1.0 - (ap_reserve_ntl / max(ap_eq, 1.0))))
    else:
        eff_mgmt_mult = 1.0
    ap_mgmt_daily = ap_eq * eff_mgmt_mult * 0.01 / 365.0
    ap_post_reb = _post_bootstrap_cost_usd(ap_ticks_df, "rebalance_cost_usd", 0.0)
    ap_rebal_span_d = max(ap_days, 1.0)
    if (
        ap_ticks_df is not None
        and len(ap_ticks_df) > 2
        and "rebalance_cost_usd" in ap_ticks_df.columns
        and "tick_ms" in ap_ticks_df.columns
    ):
        post_df = ap_ticks_df.sort_values("tick_ms").iloc[1:]
        max_t_ms = int(_sf(post_df["tick_ms"].max(), 0.0))
        if max_t_ms > 0:
            win_df = post_df[post_df["tick_ms"] >= max_t_ms - 14 * 86_400_000]
            if not win_df.empty:
                ap_post_reb = float(win_df["rebalance_cost_usd"].fillna(0.0).abs().sum())
                span_d = (max_t_ms - int(_sf(win_df["tick_ms"].min(), max_t_ms))) / 86_400_000.0
                ap_rebal_span_d = max(min(ap_days, 14.0), span_d, 1.0)
    ap_rebal_daily = ap_post_reb / ap_rebal_span_d
    ap_daily_fee_burn = ap_mgmt_daily + ap_rebal_daily + ap_rotation_daily
    spot_net_daily = ap_gross_daily - ap_daily_fee_burn
    ap_gross_daily -= (cx_daily - sum(cx_projected.values())) * ap_cx_ratio
    ap_basis_mtm = (ap_eq - ap_start) - ap_earned_carry - ap_alpha_price_pnl + ap_sunk_fees
    ap_tag = _fmt_cap_tag(ap_start)
    ap_row = _finalize_strategy_row(
        strategy_id="autopilot",
        label_en=f"Capital Autopilot ({ap_tag})",
        label_ru=f"Автопилот капитала ({ap_tag})",
        category="Multi-Strategy",
        is_live=False,
        starting_capital_usd=ap_start,
        current_equity_usd=ap_eq,
        sunk_entry_fees_usd=ap_sunk_fees,
        est_exit_cost_usd=ap_exit_cost,
        earned_carry_usd=ap_earned_carry,
        basis_mtm_usd=ap_basis_mtm,
        gross_carry_per_day_usd=ap_gross_daily,
        mgmt_fee_per_day_usd=ap_mgmt_daily,
        ongoing_fee_burn_per_day_usd=ap_rebal_daily + ap_rotation_daily,
        open_positions_count=ap_open_cnt,
        active_notional_usd=ap_active_ntl,
        reserve_notional_usd=ap_reserve_ntl,
        target_working_apr_pct=10.0,
        conservative_apr_pct=5.0,
        history=_build_usd_history_from_ticks(
            ap_ticks_df,
            starting_capital_usd=ap_start,
            current_equity_usd=ap_eq,
            eq_col_candidates=("net_equity_usd", "equity_usd", "gross_equity_usd"),
            now_utc=now,
        ),
        now_utc=now,
        days_observed=ap_days,
    )
    ap_row["spot_net_carry_per_day_usd"] = round(spot_net_daily, 2)
    if ap_cx_ratio > 0 and cx_projected:
        leader, contribution = max(cx_projected.items(), key=lambda entry: entry[1])
        if contribution > 0:
            ap_row["largest_cex_dex_coin"] = leader
            ap_row["net_carry_without_top_cex_dex_per_day_usd"] = round(
                ap_gross_daily - ap_daily_fee_burn - contribution * ap_cx_ratio, 2
            )
    ap_row["gross_equity_usd"] = round(ap_gross_eq, 2)
    ap_row["net_equity_usd"] = round(ap_eq, 2)
    ap_row["reference_tier0_apr_pct"] = None if reserve_blocked else ap_rt_pb_top.get("tier0_lending_apr_pct")
    ap_row["sleeve_rotation_per_day_usd"] = round(ap_rotation_daily, 2)
    ap_row["observed_net_apr_pct"] = None
    ap_row["observed_net_pnl_per_day_usd"] = None
    if ap_ticks_df is not None and "tick_ms" in ap_ticks_df:
        marks = pd.to_numeric(ap_ticks_df["tick_ms"], errors="coerce").dropna()
        marks = marks[marks > 0]
        if marks.nunique() >= 2:
            elapsed_days = (marks.max() - marks.min()) / 86_400_000.0
            observed_daily = (ap_eq - ap_start) / elapsed_days
            ap_row["observed_net_pnl_per_day_usd"] = round(observed_daily, 2)
            if ap_start > 0:
                ap_row["observed_net_apr_pct"] = round(observed_daily * 36_500 / ap_start, 2)
    ap_row["alpha_price_pnl_usd"] = round(ap_alpha_price_pnl, 2)
    ap_row["alpha_price_pnl_by_sleeve_usd"] = dict(sorted(ap_alpha_price_pnl_by_sleeve.items()))

    # 6. Live Hyperliquid Testnet ALO
    tn_attr_ts = int(_sf((tn_attr or {}).get("observed_at_ms"), 0.0))
    tn_risk_ts = int(_sf((tn_risk or {}).get("observed_at_ms"), 0.0))
    tn_risk_newer = tn_risk is not None and tn_risk_ts >= tn_attr_ts and _sf(tn_risk.get("equity_usd"), 0.0) > 0
    tn_net_flow_cand = 0.0
    if tn_risk_newer and isinstance(tn_risk, dict) and tn_risk.get("net_external_flow_usd") is not None:
        tn_net_flow_cand = _sf(tn_risk.get("net_external_flow_usd"), 0.0)
    elif isinstance(tn_attr, dict) and tn_attr.get("net_external_flow_usd") is not None:
        tn_net_flow_cand = _sf(tn_attr.get("net_external_flow_usd"), 0.0)
    elif tn_hwm.get("net_external_flow_usd") is not None:
        tn_net_flow_cand = _sf(tn_hwm.get("net_external_flow_usd"), 0.0)

    if tn_net_flow_cand > 0.0:
        tn_cap_base = tn_net_flow_cand
    else:
        tn_cap_base = max(
            0.0,
            _sf((tn_attr or {}).get("deposited_capital_usd"), 0.0),
            _sf((tn_risk or {}).get("capital_base_usd"), 0.0),
            _sf(tn_hwm.get("capital_base_usd"), 0.0),
            _sf(tn_hwm.get("initial_capital_usd"), 0.0),
        )
    if tn_cap_base <= 0 and tn_audit_recent:
        for r_aud in tn_audit_recent:
            if isinstance(r_aud, dict) and not is_dry_run_audit_rec(r_aud) and _sf(r_aud.get("capital_base_usd"), 0.0) > 0:
                tn_cap_base = _sf(r_aud.get("capital_base_usd"), 0.0)
                break
    if tn_cap_base <= 0 and isinstance(tn_attr, dict) and _sf(tn_attr.get("equity_usd"), 0.0) > 0 and tn_attr.get("net_attributed_pnl_usd") is not None:
        tn_cap_base = max(1.0, _sf(tn_attr.get("equity_usd"), 0.0) - _sf(tn_attr.get("net_attributed_pnl_usd"), 0.0))
    if tn_cap_base <= 0:
        tn_cap_base = 1_000.0

    if tn_risk_newer:
        raw_tn_eq = _sf((tn_risk or {}).get("equity_usd"), tn_cap_base)
        tn_open_cnt = int(_sf((tn_risk or {}).get("open_positions"), _sf((tn_risk or {}).get("open_positions_count"), 0.0)))
    elif tn_attr is not None and _sf(tn_attr.get("equity_usd"), 0.0) > 0:
        raw_tn_eq = _sf(tn_attr.get("equity_usd"), tn_cap_base)
        tn_open_cnt = int(_sf(tn_attr.get("open_positions_count"), 0.0))
    else:
        raw_tn_eq = tn_cap_base
        tn_open_cnt = 0

    tn_eq = raw_tn_eq

    tn_fund = _sf((tn_attr or {}).get("funding_pnl_usd"), 0.0)
    tn_fees = abs(_sf((tn_attr or {}).get("fees_usd"), 0.0))
    tn_price_pnl = _sf((tn_attr or {}).get("realized_price_pnl_usd"), 0.0) + _sf((tn_attr or {}).get("unrealized_price_pnl_usd"), 0.0)
    tn_per_coin = (tn_attr or {})["per_coin"] if isinstance((tn_attr or {}).get("per_coin"), list) else []
    tn_attr_by_coin = {str(pc.get("coin")): pc for pc in tn_per_coin if isinstance(pc, dict) and pc.get("coin")}
    tn_risk_per_coin = (tn_risk or {})["per_coin"] if isinstance((tn_risk or {}).get("per_coin"), list) else []
    tn_risk_by_coin = {str(rc.get("coin")): rc for rc in tn_risk_per_coin if isinstance(rc, dict) and rc.get("coin")}
    tn_lot_stats = _testnet_open_lot_stats(tn_fills_df, now_ms)

    tn_active_ntl = 0.0
    if tn_risk_newer and tn_risk_per_coin:
        for rc in tn_risk_per_coin:
            if not isinstance(rc, dict):
                continue
            szi = _sf(rc.get("szi"), 0.0)
            pos_usd = abs(_sf(rc.get("notional_usd"), 0.0))
            if abs(szi) <= 1e-12 or pos_usd <= 0.01:
                continue
            tn_active_ntl += pos_usd
            c_sym = str(rc.get("coin") or "UNKNOWN")
            pc_attr = tn_attr_by_coin.get(c_sym, {})
            hrs_lot, lot_fees = tn_lot_stats.get(c_sym, (None, abs(_sf(pc_attr.get("fees_usd"), 0.0))))
            c_est_exit = pos_usd * 0.00015
            c_tot_c = lot_fees + c_est_exit
            c_fund = _sf(pc_attr.get("funding_pnl_usd"), 0.0)
            c_mtm = _sf(rc.get("unrealized_pnl_mark_usd"), 0.0)
            c_net = c_fund + c_mtm - lot_fees
            rem_c = max(0.0, c_tot_c - (c_fund + c_mtm))
            c_pb = _deal_payback_pct(c_tot_c, rem_c)
            raw_f_apr = rc.get("funding_apr_pct")
            dir_apr = ((-1.0 if szi > 0 else 1.0) * _sf(raw_f_apr, 0.0)) if raw_f_apr is not None else 0.0
            d_carry = pos_usd * (dir_apr / 100.0) / 365.0
            eta_h = round((rem_c / d_carry) * 24.0, 1) if rem_c > 0.001 and d_carry > 0.001 else (0.0 if rem_c <= 0.001 else None)
            lev_m = str(pc_attr.get("leverage_mode") or "cross")
            open_positions_rows.append(
                {
                    "strategy_id": "testnet_alo_live",
                    "strategy_label_en": "Live Testnet ALO",
                    "strategy_label_ru": "Живой Testnet ALO",
                    "symbol": c_sym,
                    "direction": ("Long Perp" if szi > 0 else "Short Perp") + f" ({lev_m})",
                    "notional_usd": round(pos_usd, 2),
                    "hours_held": hrs_lot,
                    "entry_plus_exit_cost_usd": round(c_tot_c, 2),
                    "earned_carry_usd": round(c_fund, 2),
                    "basis_mtm_usd": round(c_mtm, 2),
                    "net_pnl_usd": round(c_net, 2),
                    "payback_pct": round(c_pb, 1),
                    "carry_per_day_usd": round(d_carry, 2),
                    "live_apr_pct": round(dir_apr, 2),
                    "eta_breakeven_hours": eta_h,
                    "status_code": "in_profit" if rem_c <= 0.001 else ("recovering" if eta_h is not None else "churn_exceeds_carry"),
                    "status_en": "Net positive" if rem_c <= 0.001 else (f"~{eta_h:.0f}h left" if eta_h is not None else "Directional / Testnet book"),
                    "status_ru": "В плюсе" if rem_c <= 0.001 else (f"~{eta_h:.0f} ч до нуля" if eta_h is not None else "Перекос стакана Testnet"),
                }
            )
    else:
        for pc in tn_per_coin:
            if not isinstance(pc, dict):
                continue
            pos_sz = _sf(pc.get("position_sz"), 0.0)
            pos_usd = abs(_sf(pc.get("position_usd"), 0.0))
            if abs(pos_sz) <= 1e-12 or pos_usd <= 0.01:
                continue
            tn_active_ntl += pos_usd
            c_sym = str(pc.get("coin") or "UNKNOWN")
            hrs_lot, lot_fees = tn_lot_stats.get(c_sym, (None, abs(_sf(pc.get("fees_usd"), 0.0))))
            c_est_exit = pos_usd * 0.00015
            c_tot_c = lot_fees + c_est_exit
            c_fund = _sf(pc.get("funding_pnl_usd"), 0.0)
            c_mtm = _sf(pc.get("unrealized_pnl_usd"), _sf(pc.get("realized_pnl_usd"), 0.0))
            c_net = _sf(pc.get("net_pnl_usd"), c_fund + c_mtm - lot_fees)
            rem_c = 0.0 if c_net >= 0 else max(0.0, c_tot_c - (c_fund + c_mtm))
            c_pb = _deal_payback_pct(c_tot_c, rem_c)
            rc_match = tn_risk_by_coin.get(c_sym, {})
            raw_f_apr = rc_match.get("funding_apr_pct")
            dir_apr = ((-1.0 if pos_sz > 0 else 1.0) * _sf(raw_f_apr, 0.0)) if raw_f_apr is not None else 0.0
            d_carry = pos_usd * (dir_apr / 100.0) / 365.0
            open_positions_rows.append(
                {
                    "strategy_id": "testnet_alo_live",
                    "strategy_label_en": "Live Testnet ALO",
                    "strategy_label_ru": "Живой Testnet ALO",
                    "symbol": c_sym,
                    "direction": ("Long Perp" if pos_sz > 0 else "Short Perp") + f" ({pc.get('leverage_mode') or 'cross'})",
                    "notional_usd": round(pos_usd, 2),
                    "hours_held": hrs_lot,
                    "entry_plus_exit_cost_usd": round(c_tot_c, 2),
                    "earned_carry_usd": round(c_fund, 2),
                    "basis_mtm_usd": round(c_mtm, 2),
                    "net_pnl_usd": round(c_net, 2),
                    "payback_pct": round(c_pb, 1),
                    "carry_per_day_usd": round(d_carry, 2),
                    "live_apr_pct": round(dir_apr, 2),
                    "eta_breakeven_hours": 0.0 if c_net >= 0 else None,
                    "status_code": "in_profit" if c_net >= 0 else "churn_exceeds_carry",
                    "status_en": "Net positive" if c_net >= 0 else "Directional / Testnet book",
                    "status_ru": "В плюсе" if c_net >= 0 else "Перекос стакана Testnet",
                }
            )

    tn_hist, min_tn_ts_ms = _build_testnet_usd_history(
        data_root,
        starting_capital_usd=tn_cap_base,
        current_equity_usd=tn_eq,
        now_utc=now,
    )
    if min_tn_ts_ms > 0 and now_ms > min_tn_ts_ms:
        tn_days = max(1.0 / 24.0, (now_ms - min_tn_ts_ms) / 86_400_000.0)
    else:
        tn_days = max(1.0, float(max(1, len(tn_hist) - 1)))
    tn_daily_carry = tn_fund / tn_days
    tn_daily_fees = tn_fees / tn_days
    tn_exit_cost = tn_active_ntl * 0.00015
    tn_tag = _fmt_cap_tag(tn_cap_base)
    tn_row = _finalize_strategy_row(
        strategy_id="testnet_alo_live",
        label_en=f"Live Testnet ALO ({tn_tag})",
        label_ru=f"Живой Testnet ALO ({tn_tag})",
        category="Execution Validation",
        is_live=True,
        starting_capital_usd=tn_cap_base,
        current_equity_usd=tn_eq,
        sunk_entry_fees_usd=tn_fees,
        est_exit_cost_usd=tn_exit_cost,
        earned_carry_usd=tn_fund,
        basis_mtm_usd=tn_price_pnl,
        gross_carry_per_day_usd=tn_daily_carry,
        mgmt_fee_per_day_usd=0.0,
        ongoing_fee_burn_per_day_usd=tn_daily_fees,
        open_positions_count=tn_open_cnt,
        active_notional_usd=tn_active_ntl,
        reserve_notional_usd=0.0,
        target_working_apr_pct=15.0,
        conservative_apr_pct=8.0,
        history=tn_hist,
        now_utc=now,
        days_observed=tn_days,
    )

    strategies = [ap_row, sp_row, cd_row, h3_row]
    if cx_row is not None:
        strategies.append(cx_row)
    if sa_row is not None:
        strategies.append(sa_row)
    strategies.extend([mm_row, tn_row])

    mm_sess: dict[str, Any] | None = None
    for cand in (
        ov.get("mm_paper_queue"),
        read_json_safe(data_root / "hl_mm_paper_queue" / "summary.json"),
        ov.get("mm_session"),
        read_json_safe(data_root / "hl_mm_testnet" / "summary.json"),
    ):
        if isinstance(cand, dict) and isinstance(cand.get("summaries"), dict) and cand["summaries"]:
            mm_sess = cand
            break
    mm_q_row: dict[str, Any] | None = None
    if isinstance(mm_sess, dict) and isinstance(mm_sess.get("summaries"), dict) and mm_sess["summaries"]:
        mm_q_start = _sf(mm_sess.get("starting_capital_usd"), 10_000.0)
        mm_q_eq = _sf(mm_sess.get("equity_usd"), mm_q_start)
        mm_q_sums = mm_sess["summaries"]
        mm_q_ntl = 0.0
        mm_q_pos_cnt = 0
        mm_q_fills = 0
        mm_q_w_mk = 0.0
        for c_sym, s_obj in mm_q_sums.items():
            if not isinstance(s_obj, dict):
                continue
            inv_u = abs(_sf(s_obj.get("inventory_usd"), 0.0))
            f_cnt = int(_sf(s_obj.get("fills_count"), 0.0))
            mk_bps = _sf(s_obj.get("vw_markout_5s_bps"), 0.0)
            c_pnl = _sf(s_obj.get("net_pnl_usd"), 0.0)
            mm_q_fills += f_cnt
            mm_q_w_mk += f_cnt * mk_bps
            if inv_u > 0.01:
                mm_q_pos_cnt += 1
                mm_q_ntl += inv_u
                open_positions_rows.append(
                    {
                        "strategy_id": "mm_paper_queue",
                        "strategy_label_en": "Paper MM Queue (AS)",
                        "strategy_label_ru": "Paper MM (AS стакан)",
                        "symbol": str(c_sym),
                        "direction": f"AS Queue ({f_cnt} fills · {mk_bps:+.1f} bps 5s)",
                        "notional_usd": round(inv_u, 2),
                        "hours_held": None,
                        "entry_plus_exit_cost_usd": 0.0,
                        "earned_carry_usd": 0.0,
                        "basis_mtm_usd": round(c_pnl, 2),
                        "net_pnl_usd": round(c_pnl, 2),
                        "payback_pct": 100.0 if c_pnl >= 0 else 0.0,
                        "carry_per_day_usd": 0.0,
                        "live_apr_pct": 0.0,
                        "eta_breakeven_hours": 0.0 if c_pnl >= 0 else None,
                        "status_code": "in_profit" if c_pnl >= 0 else "churn_exceeds_carry",
                        "status_en": "Positive markout" if c_pnl >= 0 else "Adverse markout",
                        "status_ru": "Плюсовой маркаут" if c_pnl >= 0 else "Отриц. маркаут",
                    }
                )
        pq_ticks_path = data_root / "hl_mm_paper_queue" / "ticks.parquet"
        mm_q_ticks_df = _read_parquet_cached(
            pq_ticks_path if pq_ticks_path.is_file() else (data_root / "hl_mm_testnet" / "ticks.parquet")
        )
        mm_q_days = max(1.0 / 24.0, _ticks_observed_days(mm_q_ticks_df))
        mm_q_net_pnl = mm_q_eq - mm_q_start
        mm_q_daily = mm_q_net_pnl / max(mm_q_days, 1.0)
        mm_q_tag = _fmt_cap_tag(mm_q_start)
        mm_q_row = _finalize_strategy_row(
            strategy_id="mm_paper_queue",
            label_en=f"Paper MM Queue ({mm_q_tag})",
            label_ru=f"Paper MM стакан ({mm_q_tag})",
            category="Experiments (0% Weight)",
            is_live=False,
            starting_capital_usd=mm_q_start,
            current_equity_usd=mm_q_eq,
            sunk_entry_fees_usd=0.0,
            est_exit_cost_usd=0.0,
            earned_carry_usd=max(0.0, mm_q_net_pnl),
            basis_mtm_usd=min(0.0, mm_q_net_pnl),
            gross_carry_per_day_usd=max(0.0, mm_q_daily),
            mgmt_fee_per_day_usd=0.0,
            ongoing_fee_burn_per_day_usd=abs(min(0.0, mm_q_daily)),
            open_positions_count=mm_q_pos_cnt,
            active_notional_usd=mm_q_ntl,
            reserve_notional_usd=0.0,
            target_working_apr_pct=12.0,
            conservative_apr_pct=5.0,
            history=_build_usd_history_from_ticks(
                mm_q_ticks_df,
                starting_capital_usd=mm_q_start,
                current_equity_usd=mm_q_eq,
                eq_col_candidates=("equity_usd",),
                now_utc=now,
            ),
            now_utc=now,
            days_observed=mm_q_days,
        )
        strategies.append(mm_q_row)
    else:
        mm_q_fills = 0
        mm_q_w_mk = 0.0
        mm_q_days = 1.0
        mm_q_daily = 0.0
        mm_q_tag = "$10k"

    # Section 4: Churn vs Carry & Thin-Book Outlier Detector (all 6 desk portfolios)
    worst_coin: str | None = None
    worst_coin_pnl: float = 0.0
    best_coin: str | None = None
    best_coin_pnl: float = 0.0
    for pc in tn_per_coin:
        if not isinstance(pc, dict):
            continue
        c_name = str(pc.get("coin") or "")
        c_net = _sf(pc.get("net_pnl_usd"), 0.0)
        if c_name and (worst_coin is None or c_net < worst_coin_pnl):
            worst_coin = c_name
            worst_coin_pnl = c_net
        if c_name and (best_coin is None or c_net > best_coin_pnl):
            best_coin = c_name
            best_coin_pnl = c_net
    tn_total_loss_abs = abs(min(0.0, tn_eq - tn_cap_base))
    worst_loss_share_pct = (
        min(100.0, (abs(min(0.0, worst_coin_pnl)) / tn_total_loss_abs) * 100.0)
        if tn_total_loss_abs > 0.01 and worst_coin_pnl < 0
        else 0.0
    )
    rec_15pct_days = (
        round(tn_row["breakeven_required_usd"] / max(tn_cap_base * 0.15 / 365.0, 0.01), 0)
        if tn_row["breakeven_required_usd"] > 0.01
        else 0.0
    )
    recent_thin_blocked: list[str] = []
    recent_oracle_blocked: list[str] = []
    for r_aud in tn_audit_recent[:8]:
        if isinstance(r_aud, dict):
            for c_b in r_aud.get("thin_book_blocked_coins") or []:
                if str(c_b) not in recent_thin_blocked:
                    recent_thin_blocked.append(str(c_b))
            for c_o in r_aud.get("oracle_band_blocked_coins") or []:
                if str(c_o) not in recent_oracle_blocked:
                    recent_oracle_blocked.append(str(c_o))

    def _classify_carry_churn_verdict(daily_carry: float, daily_fees: float) -> str:
        if daily_carry <= 0.01 and daily_fees <= 0.01:
            return "idle_cash"
        if daily_carry <= 0.01 or daily_fees > daily_carry:
            return "fee_churn_warning"
        if (daily_fees / daily_carry) >= 0.50:
            return "watch_carry"
        return "healthy_carry"

    sp_verdict = _classify_carry_churn_verdict(sp_gross_daily, sp_daily_fees)

    cd_verdict = _classify_carry_churn_verdict(cd_total_daily, cd_daily_fees)

    h3_verdict = _classify_carry_churn_verdict(h3_total_daily, h3_daily_fees)

    ap_verdict = _classify_carry_churn_verdict(ap_gross_daily, ap_daily_fee_burn)

    churn_detectors = [
        {
            "strategy_id": "autopilot",
            "label_en": f"Capital Autopilot ({ap_tag})",
            "label_ru": f"Автопилот капитала ({ap_tag})",
            "days_observed": round(ap_days, 1),
            "daily_carry_usd": round(ap_gross_daily, 2),
            "daily_fee_burn_usd": round(ap_daily_fee_burn, 2),
            "fee_to_carry_ratio": round(ap_daily_fee_burn / max(ap_gross_daily, 0.01), 2) if ap_gross_daily > 0.01 else None,
            "verdict": ap_verdict,
            "note_en": f"HLP + active sleeves earn {_fmt_signed_usd(ap_gross_daily)}/day vs -${ap_daily_fee_burn:.2f}/day management, rebalancing and sleeve turnover.",
            "note_ru": f"Резерв HLP и активные рукава дают {_fmt_signed_usd(ap_gross_daily)}/день против -${ap_daily_fee_burn:.2f}/день управления, ребаланса и ротации позиций.",
            "worst_coin": None,
            "worst_coin_pnl_usd": None,
            "worst_coin_share_pct": None,
            "best_coin": None,
            "best_coin_pnl_usd": None,
            "recovery_days_at_15pct_apr": None,
            "thin_book_guards_active": False,
            "recent_blocked_coins": [],
        },
        {
            "strategy_id": "spot_perp_paper",
            "label_en": f"Spot + Perp + HLP ({sp_tag})",
            "label_ru": f"Спот + Перп + HLP ({sp_tag})",
            "days_observed": round(sp_days, 1),
            "daily_carry_usd": round(sp_gross_daily, 2),
            "daily_fee_burn_usd": round(sp_daily_fees, 2),
            "fee_to_carry_ratio": round(sp_daily_fees / max(sp_gross_daily, 0.01), 2) if sp_gross_daily > 0.01 else None,
            "verdict": sp_verdict,
            "note_en": (
                f"Live funding + HLP reserve (+${sp_gross_daily:.2f}/d) outpaces closed-slot rotation fees (-${sp_daily_fees:.2f}/d)."
                if sp_verdict == "healthy_carry"
                else (
                    f"Elevated fee-to-carry watch: rotation fees (-${sp_daily_fees:.2f}/d) consume >=50% of live carry (+${sp_gross_daily:.2f}/d)."
                    if sp_verdict == "watch_carry"
                    else (
                        "Waiting in cash / HLP for persistent positive funding."
                        if sp_verdict == "idle_cash"
                        else f"Recent slot exits (-${sp_daily_fees:.2f}/d) temporarily exceed live carry (+${sp_gross_daily:.2f}/d); HLP + open pairs are recovering."
                    )
                )
            ),
            "note_ru": (
                f"Доход пар и HLP (+${sp_gross_daily:.2f}/дн) перекрывает комиссии ротации (-${sp_daily_fees:.2f}/дн)."
                if sp_verdict == "healthy_carry"
                else (
                    f"Зона наблюдения: комиссии ротации (-${sp_daily_fees:.2f}/дн) составляют >=50% от кэри (+${sp_gross_daily:.2f}/дн)."
                    if sp_verdict == "watch_carry"
                    else (
                        "Ждёт устойчивого положительного фандинга в кэше / HLP."
                        if sp_verdict == "idle_cash"
                        else f"Комиссии недавней ротации слотов (-${sp_daily_fees:.2f}/дн) пока выше текущего кэри (+${sp_gross_daily:.2f}/дн); резерв HLP и открытые пары отбивают расход."
                    )
                )
            ),
            "worst_coin": None,
            "worst_coin_pnl_usd": None,
            "worst_coin_share_pct": None,
            "best_coin": None,
            "best_coin_pnl_usd": None,
            "recovery_days_at_15pct_apr": None,
            "thin_book_guards_active": False,
            "recent_blocked_coins": [],
        },
        {
            "strategy_id": "cross_dex_paper",
            "label_en": f"Cross-DEX HL×Lighter×Ext ({cd_tag})",
            "label_ru": f"Кросс-DEX HL×Lighter×Ext ({cd_tag})",
            "days_observed": round(cd_days, 1),
            "daily_carry_usd": round(cd_total_daily, 2),
            "daily_fee_burn_usd": round(cd_daily_fees, 2),
            "fee_to_carry_ratio": round(cd_daily_fees / max(cd_total_daily, 0.01), 2) if cd_total_daily > 0.01 else None,
            "verdict": cd_verdict,
            "note_en": (
                f"Active Cross-DEX spread & reserve carry (+${cd_total_daily:.2f}/d) exceeds rotation fee drag (-${cd_daily_fees:.2f}/d); 8h min-hold guard active."
                if cd_verdict == "healthy_carry"
                else (
                    f"Elevated fee-to-carry watch: rotation fees (-${cd_daily_fees:.2f}/d) consume >=50% of carry (+${cd_total_daily:.2f}/d)."
                    if cd_verdict == "watch_carry"
                    else (
                        "In cash — awaiting >=15% persistent Cross-DEX spread."
                        if cd_verdict == "idle_cash"
                        else f"Early pair rotation fees (-${cd_daily_fees:.2f}/d) > live carry (+${cd_total_daily:.2f}/d); 8h min-hold soft-exit guard active."
                    )
                )
            ),
            "note_ru": (
                f"Кэри кросс-DEX пар и резерва (+${cd_total_daily:.2f}/дн) выше расхода на ротацию (-${cd_daily_fees:.2f}/дн); включено удержание >=8 ч."
                if cd_verdict == "healthy_carry"
                else (
                    f"Зона наблюдения: комиссии ротации (-${cd_daily_fees:.2f}/дн) составляют >=50% от кэри (+${cd_total_daily:.2f}/дн)."
                    if cd_verdict == "watch_carry"
                    else (
                        "В кэше — ждёт устойчивый спред >=15% между DEX."
                        if cd_verdict == "idle_cash"
                        else f"Комиссии ранней ротации пар (-${cd_daily_fees:.2f}/дн) выше текущего кэри (+${cd_total_daily:.2f}/дн); включён фильтр удержания >=8 ч."
                    )
                )
            ),
            "worst_coin": None,
            "worst_coin_pnl_usd": None,
            "worst_coin_share_pct": None,
            "best_coin": None,
            "best_coin_pnl_usd": None,
            "recovery_days_at_15pct_apr": None,
            "thin_book_guards_active": False,
            "recent_blocked_coins": [],
        },
        {
            "strategy_id": "hip3_paper",
            "label_en": f"HIP-3 Cross-Builder ({h3_tag})",
            "label_ru": f"HIP-3 Меж-площадочный ({h3_tag})",
            "days_observed": round(h3_days, 1),
            "daily_carry_usd": round(h3_total_daily, 2),
            "daily_fee_burn_usd": round(h3_daily_fees, 2),
            "fee_to_carry_ratio": round(h3_daily_fees / max(h3_total_daily, 0.01), 2) if h3_total_daily > 0.01 else None,
            "verdict": h3_verdict,
            "note_en": (
                f"Active HIP-3 builder spread & reserve carry (+${h3_total_daily:.2f}/d) exceeds rotation fee burn (-${h3_daily_fees:.2f}/d)."
                if h3_verdict == "healthy_carry"
                else (
                    f"Elevated fee-to-carry watch: rotation fees (-${h3_daily_fees:.2f}/d) consume >=50% of carry (+${h3_total_daily:.2f}/d)."
                    if h3_verdict == "watch_carry"
                    else (
                        "In cash — zero weekend fee burn while awaiting US TradFi / RWA session spreads."
                        if h3_verdict == "idle_cash"
                        else f"Prior session rotation fees (-${h3_daily_fees:.2f}/d) > weekend carry (+${h3_total_daily:.2f}/d); 8h min-hold guard active."
                    )
                )
            ),
            "note_ru": (
                f"Спред HIP-3 пар и резерва (+${h3_total_daily:.2f}/дн) перекрывает комиссии ротации (-${h3_daily_fees:.2f}/дн)."
                if h3_verdict == "healthy_carry"
                else (
                    f"Зона наблюдения: комиссии ротации (-${h3_daily_fees:.2f}/дн) составляют >=50% от кэри (+${h3_total_daily:.2f}/дн)."
                    if h3_verdict == "watch_carry"
                    else (
                        "В кэше — нулевой расход комиссий в ожидании сессии TradFi / RWA."
                        if h3_verdict == "idle_cash"
                        else f"Комиссии прошлых сделок (-${h3_daily_fees:.2f}/дн) выше кэри выходного дня (+${h3_total_daily:.2f}/дн); включён фильтр >=8 ч."
                    )
                )
            ),
            "worst_coin": None,
            "worst_coin_pnl_usd": None,
            "worst_coin_share_pct": None,
            "best_coin": None,
            "best_coin_pnl_usd": None,
            "recovery_days_at_15pct_apr": None,
            "thin_book_guards_active": False,
            "recent_blocked_coins": [],
        },
        metamodel_churn_row(mm_tag=mm_tag, mm_days=mm_days, mm_daily_carry=mm_daily_carry, mm_daily_fee_burn=mm_daily_fee_burn, mm_disabled=mm_disabled, fmt_signed_usd=_fmt_signed_usd),
        {
            "strategy_id": "testnet_alo_live",
            "label_en": f"Live Testnet ALO ({tn_tag})",
            "label_ru": f"Живой Testnet ALO ({tn_tag})",
            "days_observed": round(tn_days, 1),
            "daily_carry_usd": round(tn_daily_carry, 2),
            "daily_fee_burn_usd": round(tn_daily_fees, 2),
            "fee_to_carry_ratio": round(tn_daily_fees / max(tn_daily_carry, 0.01), 2)
            if tn_daily_carry > 0.01
            else None,
            "verdict": "thin_book_outlier" if worst_loss_share_pct >= 40.0 else ("fee_churn_warning" if tn_daily_fees > max(0.0, tn_daily_carry) else "healthy_carry"),
            "note_en": (
                f"{worst_coin} caused {worst_loss_share_pct:.0f}% of drawdown ({_fmt_signed_usd(worst_coin_pnl)}) on thin Testnet book"
                + (f" (vs {best_coin} {_fmt_signed_usd(best_coin_pnl)}). " if best_coin and best_coin_pnl > 0 else ". ")
                + "4 thin-book guards active: <=45bps spread, >=$250/5x L2 depth, <=1% oracle band, <=8% alt cap & 3% exit collar."
                if worst_coin and worst_coin_pnl < 0
                else "4 thin-book guards active: <=45bps spread, >=$250/5x L2 depth, <=1% oracle band, <=8% alt cap & 3% exit collar."
            ),
            "note_ru": (
                f"Монета {worst_coin} дала {worst_loss_share_pct:.0f}% просадки ({_fmt_signed_usd(worst_coin_pnl)}) на пустом стакане Testnet"
                + (f" (тогда как {best_coin} принёс {_fmt_signed_usd(best_coin_pnl)}). " if best_coin and best_coin_pnl > 0 else ". ")
                + "Включены 4 защиты: спред <=45 б.п., глубина L2 >=$250 / 5x ордера, коридор оракула <=1%, лимит альткоина <=8% и 3% коридор выхода."
                if worst_coin and worst_coin_pnl < 0
                else "Включены 4 защиты от пустого стакана: спред <=45 б.п., глубина L2 >=$250 / 5x ордера, оракул <=1%, лимит альта <=8% и 3% коридор выхода."
            ),
            "worst_coin": worst_coin,
            "worst_coin_pnl_usd": round(worst_coin_pnl, 2) if worst_coin else None,
            "worst_coin_share_pct": round(worst_loss_share_pct, 1) if worst_coin else None,
            "best_coin": best_coin,
            "best_coin_pnl_usd": round(best_coin_pnl, 2) if best_coin else None,
            "recovery_days_at_15pct_apr": rec_15pct_days,
            "thin_book_guards_active": True,
            "thin_book_guards": {
                "max_entry_spread_bps": 45.0,
                "min_entry_top5_depth_usd": 250.0,
                "min_entry_depth_order_mult": 5.0,
                "max_entry_oracle_dev_pct": 1.0,
                "max_alt_coin_weight_pct": 8.0,
                "max_exit_oracle_collar_pct": 3.0,
                "concave_impact_eta": 0.5,
                "concave_impact_at_min_depth_bps": estimate_concave_impact_bps(50.0, 250.0),
            },
            "recent_blocked_coins": sorted(set(recent_thin_blocked + recent_oracle_blocked)),
        },
    ]

    if cx_row is not None:
        cx_verdict = _classify_carry_churn_verdict(cx_total_daily, cx_daily_fees)
        churn_detectors.append(
            {
                "strategy_id": "cex_dex_paper",
                "label_en": f"CEX×DEX HL×OKX/Bybit/Bin ({cx_tag})",
                "label_ru": f"CEX×DEX HL×OKX/Bybit/Bin ({cx_tag})",
                "days_observed": round(cx_days, 1),
                "daily_carry_usd": round(cx_total_daily, 2),
                "daily_fee_burn_usd": round(cx_daily_fees, 2),
                "fee_to_carry_ratio": round(cx_daily_fees / max(cx_total_daily, 0.01), 2) if cx_total_daily > 0.01 else None,
                "verdict": cx_verdict,
                "note_en": (
                    f"Active CEX×DEX spread & reserve carry (+${cx_total_daily:.2f}/d) vs rotation fees (-${cx_daily_fees:.2f}/d)."
                    if cx_verdict != "idle_cash"
                    else "In cash — awaiting persistent CEX×DEX spread >=15% APR."
                ),
                "note_ru": (
                    f"Кэри CEX×DEX и резерва (+${cx_total_daily:.2f}/дн) против комиссий (-${cx_daily_fees:.2f}/дн)."
                    if cx_verdict != "idle_cash"
                    else "В кэше — ждёт устойчивый спред CEX×DEX >=15% годовых."
                ),
                "worst_coin": None,
                "worst_coin_pnl_usd": None,
                "worst_coin_share_pct": None,
                "best_coin": None,
                "best_coin_pnl_usd": None,
                "recovery_days_at_15pct_apr": None,
                "thin_book_guards_active": False,
                "recent_blocked_coins": [],
            }
        )

    if sa_row is not None:
        sa_total_daily = sa_daily + sa_res_daily
        sa_verdict = "idle_cash" if (sa_total_daily <= 0.01 and sa_daily_fees <= 0.01) else "non_carry_sleeve"
        churn_detectors.append(
            {
                "strategy_id": "stat_arb_paper",
                "label_en": f"Stat-Arb Pairs ({sa_tag})",
                "label_ru": f"Стат-арбитраж пар ({sa_tag})",
                "days_observed": round(sa_days, 1),
                "daily_carry_usd": round(sa_total_daily, 2),
                "daily_fee_burn_usd": round(sa_daily_fees, 2),
                "fee_to_carry_ratio": None,
                "verdict": sa_verdict,
                "note_en": f"Cointegrated mean-reversion pairs & reserve pace (+${sa_total_daily:.2f}/d) vs closed-pair fees (-${sa_daily_fees:.2f}/d).",
                "note_ru": f"Темп стат-арбитражных пар и резерва (+${sa_total_daily:.2f}/дн) против комиссий закрытых кругов (-${sa_daily_fees:.2f}/дн).",
                "worst_coin": None,
                "worst_coin_pnl_usd": None,
                "worst_coin_share_pct": None,
                "best_coin": None,
                "best_coin_pnl_usd": None,
                "recovery_days_at_15pct_apr": None,
                "thin_book_guards_active": False,
                "recent_blocked_coins": [],
            }
        )

    if mm_q_row is not None:
        avg_mk_bps = (mm_q_w_mk / mm_q_fills) if mm_q_fills > 0 else 0.0
        churn_detectors.append(
            {
                "strategy_id": "mm_paper_queue",
                "label_en": f"Paper MM Queue ({mm_q_tag})",
                "label_ru": f"Paper MM стакан ({mm_q_tag})",
                "days_observed": round(mm_q_days, 1),
                "daily_carry_usd": round(max(0.0, mm_q_daily), 2),
                "daily_fee_burn_usd": round(abs(min(0.0, mm_q_daily)), 2),
                "fee_to_carry_ratio": None,
                "verdict": "non_carry_sleeve" if avg_mk_bps >= 0.0 else "fee_churn_warning",
                "note_en": f"Avellaneda-Stoikov queue simulator ({mm_q_fills} fills, 5s markout {avg_mk_bps:+.2f} bps) · 0% Autopilot weight.",
                "note_ru": f"Симулятор очереди Avellaneda-Stoikov ({mm_q_fills} сделок, 5с маркаут {avg_mk_bps:+.2f} б.п.) · 0% вес в Автопилоте.",
                "worst_coin": None,
                "worst_coin_pnl_usd": None,
                "worst_coin_share_pct": None,
                "best_coin": None,
                "best_coin_pnl_usd": None,
                "recovery_days_at_15pct_apr": None,
                "thin_book_guards_active": False,
                "recent_blocked_coins": [],
            }
        )

    paper_closed_rows: list[dict[str, Any]] = []
    closed_summary, recent_closed_deals = _build_closed_deals_analytics(
        data_root,
        sp_state=sp_state,
        cd_state=cd_state,
        h3_state=h3_state,
        tn_per_coin=tn_per_coin,
        sp_tag=sp_tag,
        cd_tag=cd_tag,
        h3_tag=h3_tag,
        tn_tag=tn_tag,
        cx_state=cx_state,
        sa_state=sa_state,
        cx_tag=cx_tag,
        sa_tag=sa_tag,
        paper_closed_rows_out=paper_closed_rows,
    )
    boros_locks = _build_boros_locks(ov, sp_pos_list)

    # Dynamically graduate any experimental sleeve into Core if Autopilot actually allocates >$1 (>0.01%) to it
    allocated_sleeves: set[str] = set()
    zero_target_sleeves: set[str] = set()
    raw_ap_state = read_json_safe(portfolio_store(data_root).state) or {}
    for alloc_map in (
        (autopilot.get("sleeve_allocations_usd") if isinstance(autopilot, dict) else None),
        raw_ap_state.get("sleeve_allocations_usd"),
    ):
        if isinstance(alloc_map, dict):
            for k_sl, v_usd in alloc_map.items():
                if _sf(v_usd, 0.0) > 1.0:
                    allocated_sleeves.add(str(k_sl))
    if isinstance(autopilot, dict) and isinstance(autopilot.get("sleeves"), list):
        for sl_row in autopilot["sleeves"]:
            if not isinstance(sl_row, dict):
                continue
            sl_name = str(sl_row.get("name") or "")
            if (
                _sf(sl_row.get("allocation_usd"), 0.0) > 1.0
                or _sf(sl_row.get("actual_weight_pct"), 0.0) > 0.01
                or _sf(sl_row.get("target_weight_pct"), 0.0) > 0.01
            ):
                allocated_sleeves.add(sl_name)
            elif (
                sl_name
                and _sf(sl_row.get("target_weight_pct"), 0.0) <= 0.0
                and _sf(sl_row.get("actual_weight_pct"), 0.0) <= 0.0
            ):
                zero_target_sleeves.add(sl_name)

    excluded_for_hit_rate = (SANDBOX_PAPER_STRATEGY_IDS - allocated_sleeves) | (zero_target_sleeves - allocated_sleeves)
    ap_ticks_mdd = _ticks_max_drawdown_pct(ap_ticks_df, starting_capital_usd=ap_start)
    recon_bridge_for_gate: dict[str, Any] | None = (
        ov["reconciliation_bridge"] if isinstance(ov.get("reconciliation_bridge"), dict) else None
    )
    if recon_bridge_for_gate is None and (data_root / "hl_testnet_attribution" / "attribution.json").is_file():
        try:
            from hl_quant.hl_diagnostics_doctor import build_live_reconciliation_bridge_payload

            recon_bridge_for_gate = build_live_reconciliation_bridge_payload(data_root, window="7d")
        except Exception:
            recon_bridge_for_gate = None
    go_live_gate = _build_go_live_gate(
        strategies,
        closed_summary,
        churn_detectors,
        ov,
        rolling_paper_deals=paper_closed_rows,
        now_ms=now_ms,
        excluded_strategy_ids=excluded_for_hit_rate,
        testnet_risk=tn_risk,
        autopilot_max_dd_pct=ap_ticks_mdd,
        reconciliation_bridge=recon_bridge_for_gate,
    )

    effective_exp_ids = set(EXPERIMENTAL_STRATEGY_IDS)
    if "metamodel_paper" in allocated_sleeves:
        effective_exp_ids.discard("metamodel_paper")
    if "mm_paper_queue" in allocated_sleeves or "mm_as_sleeve" in allocated_sleeves:
        effective_exp_ids.discard("mm_paper_queue")

    for st_row in strategies:
        if isinstance(st_row, dict):
            st_row["is_experimental"] = bool(st_row.get("strategy_id") in effective_exp_ids)

    for item_list in (open_positions_rows, churn_detectors, closed_summary, recent_closed_deals):
        for item in item_list:
            if isinstance(item, dict):
                item["is_experimental"] = bool(item.get("strategy_id") in effective_exp_ids)

    return {
        "generated_at_utc": now.strftime("%Y-%m-%d %H:%M UTC"),
        "primary_strategy_id": "autopilot",
        "strategies": strategies,
        "open_positions": open_positions_rows,
        "fund_positions": fund_positions,
        "churn_detectors": churn_detectors,
        "closed_summary": closed_summary,
        "recent_closed_deals": recent_closed_deals,
        "boros_locks": boros_locks,
        "go_live_gate": go_live_gate,
    }
