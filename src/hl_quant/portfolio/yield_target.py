"""Transparent 20% primary APY portfolio yield decomposition and gap tracker.

Pure stdlib math module (zero I/O, zero network, zero SQLite, zero venue adapters).
Computes an honest, strictly additive net-APY bridge from active sleeve carry/alpha,
Yield Stack / Tier-0 collateral base, idle-floor reallocation uplift, cross-sleeve
pre-trade netting fee savings, and risk-capped stress-alpha overlays, plus the exact
remaining gap to the portfolio's target net APY (default ``20.0%``; optional stretch
targets such as ``30.0%`` can be passed explicitly via :class:`YieldTargetConfig`).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
import math
from typing import Any

__all__ = [
    "YieldTargetConfig",
    "YieldTargetBreakdown",
    "evaluate_portfolio_yield_target",
]

_YIELD_RESERVE_TOKENS: tuple[str, ...] = (
    "yield_stack",
    "tier0",
    "lending",
    "hlp",
    "reserve",
    "treasury",
    "savings",
)


def _finite(val: object, default: float = 0.0) -> float:
    if isinstance(val, bool) or type(val).__name__ in ("bool", "bool_"):
        return default
    try:
        x = float(val)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default
    return x if math.isfinite(x) else default


def _is_yield_reserve_sleeve(sleeve_id: str) -> bool:
    low = str(sleeve_id or "").strip().lower()
    return any(tok in low for tok in _YIELD_RESERVE_TOKENS)


def _extract_stress_metrics(bundle: object) -> tuple[float, float]:
    if bundle is None:
        return 0.0, 0.0
    if isinstance(bundle, Mapping):
        return (
            max(0.0, _finite(bundle.get("total_notional_usd"), 0.0)),
            max(0.0, _finite(bundle.get("expected_weighted_alpha_bps"), 0.0)),
        )
    return (
        max(0.0, _finite(getattr(bundle, "total_notional_usd", 0.0), 0.0)),
        max(0.0, _finite(getattr(bundle, "expected_weighted_alpha_bps", 0.0), 0.0)),
    )


@dataclass(frozen=True, slots=True)
class YieldTargetConfig:
    """Configuration for portfolio net-APY target decomposition."""

    target_net_apy_pct: float = 20.0
    max_gross_leverage: float = 2.0
    assumed_rebalances_per_year: float = 365.0
    one_way_cost_bps: float = 3.0


@dataclass(frozen=True, slots=True)
class YieldTargetBreakdown:
    """Exact additive net-APY bridge and remaining gap to ``target_net_apy_pct``."""

    target_net_apy_pct: float
    current_expected_net_apy_pct: float
    baseline_sleeve_apy_pct: float
    idle_floor_reallocation_gain_apy_pct: float
    cross_sleeve_netting_savings_apy_pct: float
    stress_alpha_gain_apy_pct: float
    yield_stack_contribution_apy_pct: float
    gap_to_target_apy_pct: float
    progress_pct: float
    top_levers: list[dict[str, Any]]
    on_track_for_target: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def evaluate_portfolio_yield_target(
    *,
    equity_usd: float,
    sleeve_weights: Mapping[str, float] | None = None,
    sleeve_expected_apr_pct: Mapping[str, float] | None = None,
    yield_stack_weight: float | None = None,
    yield_stack_apr_pct: float = 0.0,
    freed_idle_weight: float = 0.0,
    freed_idle_capital_usd: float | None = None,
    idle_base_apr_pct: float = 0.0,
    reallocation_target_apr_pct: float | None = None,
    opposing_sleeve_flow_usd: float = 0.0,
    netting_turnover_ratio: float = 1.0,
    stress_alpha_bundle: object | None = None,
    stress_alpha_notional_usd: float | None = None,
    stress_alpha_expected_bps: float | None = None,
    stress_events_per_year: float = 52.0,
    config: YieldTargetConfig | None = None,
) -> YieldTargetBreakdown:
    """Compute an honest, strictly additive net-APY bridge and gap to target APY."""
    cfg = config or YieldTargetConfig()
    target_apy = max(0.0, _finite(cfg.target_net_apy_pct, 20.0))
    max_gross = max(0.0, _finite(cfg.max_gross_leverage, 2.0))
    rebal_yr = max(0.0, _finite(cfg.assumed_rebalances_per_year, 365.0))
    cost_bps = max(0.0, _finite(cfg.one_way_cost_bps, 3.0))
    eq = max(0.0, _finite(equity_usd, 0.0))

    if eq <= 0.0:
        return YieldTargetBreakdown(
            round(target_apy, 4), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, round(target_apy, 4), 0.0, [], False
        )

    weights, aprs = sleeve_weights or {}, sleeve_expected_apr_pct or {}
    active_w, baseline_raw, reserve_w, reserve_raw = 0.0, 0.0, 0.0, 0.0
    for raw_id, raw_w in weights.items():
        sid = str(raw_id)
        w = max(0.0, _finite(raw_w, 0.0))
        if w <= 0.0:
            continue
        apr = _finite(aprs.get(sid, 0.0), 0.0)
        if _is_yield_reserve_sleeve(sid):
            if yield_stack_weight is None:
                reserve_w += w
                reserve_raw += w * apr
        else:
            active_w += w
            baseline_raw += w * apr

    if yield_stack_weight is not None:
        reserve_w = max(0.0, _finite(yield_stack_weight, 0.0))
        reserve_raw = reserve_w * _finite(yield_stack_apr_pct, 0.0)

    bundle_ntl, bundle_bps = _extract_stress_metrics(stress_alpha_bundle)
    eff_stress_ntl = (
        max(0.0, _finite(stress_alpha_notional_usd, 0.0))
        if stress_alpha_notional_usd is not None
        else bundle_ntl
    )
    eff_stress_bps = (
        max(0.0, _finite(stress_alpha_expected_bps, 0.0))
        if stress_alpha_expected_bps is not None
        else bundle_bps
    )
    eff_events = max(0.0, _finite(stress_events_per_year, 52.0))
    stress_w = eff_stress_ntl / eq
    stress_raw = stress_w * (eff_stress_bps / 100.0) * eff_events

    total_gross_w = active_w + reserve_w + stress_w
    lev_scale = (max_gross / total_gross_w) if (max_gross > 0.0 and total_gross_w > max_gross + 1e-12) else 1.0

    baseline_apy = round(baseline_raw * lev_scale, 4)
    yield_stack_apy = round(reserve_raw * lev_scale, 4)
    stress_apy = round(stress_raw * lev_scale, 4)

    if freed_idle_capital_usd is not None and _finite(freed_idle_weight, 0.0) <= 0.0:
        eff_freed_w = max(0.0, min(1.0, _finite(freed_idle_capital_usd, 0.0) / eq))
    else:
        eff_freed_w = max(0.0, min(1.0, _finite(freed_idle_weight, 0.0)))
    base_idle_apr = max(0.0, _finite(idle_base_apr_pct, 0.0))
    realloc_apr = (
        max(0.0, _finite(reallocation_target_apr_pct, 0.0))
        if reallocation_target_apr_pct is not None
        else max(0.0, _finite(yield_stack_apr_pct, 0.0))
    )
    uplift_apr = max(0.0, realloc_apr - base_idle_apr)
    idle_gain_apy = round(eff_freed_w * uplift_apr, 4)

    opp_flow = max(0.0, _finite(opposing_sleeve_flow_usd, 0.0))
    turnover_ratio = max(0.0, _finite(netting_turnover_ratio, 1.0))
    eff_opp_flow = opp_flow * turnover_ratio
    netting_savings_apy = round(((eff_opp_flow * (cost_bps * 1e-4) * rebal_yr) / eq) * 100.0, 4)

    current_apy = round(baseline_apy + yield_stack_apy + idle_gain_apy + netting_savings_apy + stress_apy, 4)
    gap_apy = round(max(0.0, target_apy - current_apy), 4)
    progress = round(max(0.0, min(100.0, (current_apy / target_apy) * 100.0)), 2) if target_apy > 0.0 else 100.0
    on_track = bool(current_apy >= target_apy - 1e-9)

    levers: list[dict[str, Any]] = [
        {
            "lever": "baseline_active_sleeves",
            "category": "active_carry_and_alpha",
            "contribution_apy_pct": baseline_apy,
            "status": "active" if baseline_apy > 0.0 else "idle",
            "detail": f"Active gross weight={active_w:.2f}x (lev_scale={lev_scale:.2f})",
        },
        {
            "lever": "yield_stack_collateral_base",
            "category": "yield_reserve",
            "contribution_apy_pct": yield_stack_apy,
            "status": "active" if yield_stack_apy > 0.0 else "idle",
            "detail": f"Reserve weight={reserve_w:.2f}x",
        },
        {
            "lever": "cross_sleeve_netting_savings",
            "category": "execution_efficiency",
            "contribution_apy_pct": netting_savings_apy,
            "status": "active" if netting_savings_apy > 0.0 else "idle",
            "detail": (
                f"Opposing flow=${opp_flow:,.0f} @ {cost_bps:.1f}bps x {rebal_yr:.0f}/yr"
                if abs(turnover_ratio - 1.0) <= 1e-9
                else f"Opposing flow=${opp_flow:,.0f} x {turnover_ratio:.2%} turnover @ {cost_bps:.1f}bps x {rebal_yr:.0f}/yr"
            ),
        },
        {
            "lever": "idle_floor_reallocation",
            "category": "capital_efficiency",
            "contribution_apy_pct": idle_gain_apy,
            "status": "active" if idle_gain_apy > 0.0 else "idle",
            "detail": f"Freed idle weight={eff_freed_w:.2%}, uplift={uplift_apr:.2f}%",
        },
        {
            "lever": "stress_alpha_overlay",
            "category": "stress_alpha",
            "contribution_apy_pct": stress_apy,
            "status": "active" if stress_apy > 0.0 else "idle",
            "detail": f"Notional=${eff_stress_ntl:,.0f}, alpha={eff_stress_bps:.2f}bps x {eff_events:.0f}/yr",
        },
    ]
    levers.sort(key=lambda row: -float(row["contribution_apy_pct"]))
    if gap_apy > 0.0:
        levers.append(
            {
                "lever": "remaining_gap_to_target",
                "category": "gap",
                "contribution_apy_pct": gap_apy,
                "status": "gap_open",
                "detail": f"Requires +{gap_apy:.2f}% additional net APY to reach {target_apy:.1f}% target",
            }
        )

    return YieldTargetBreakdown(
        target_net_apy_pct=round(target_apy, 4),
        current_expected_net_apy_pct=current_apy,
        baseline_sleeve_apy_pct=baseline_apy,
        idle_floor_reallocation_gain_apy_pct=idle_gain_apy,
        cross_sleeve_netting_savings_apy_pct=netting_savings_apy,
        stress_alpha_gain_apy_pct=stress_apy,
        yield_stack_contribution_apy_pct=yield_stack_apy,
        gap_to_target_apy_pct=gap_apy,
        progress_pct=progress,
        top_levers=levers,
        on_track_for_target=on_track,
    )
