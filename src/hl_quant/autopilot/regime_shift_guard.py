"""Non-protective regime-shift payback and cooldown guard for Autopilot.

Protective exits (``hard_limit_breach``, ``paper_risk_budget``, ``circuit_breaker_halted``)
and initial fund deployments always bypass this guard immediately.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class RegimeShiftGateResult:
    """Decision from the non-protective ``regime_shift`` payback/cooldown gate."""

    allowed: bool
    reason: str
    payback_days_est: float | None = None


def evaluate_non_protective_regime_shift_gate(
    *,
    trigger_reason: str,
    est_cost_usd: float,
    turnover_usd: float,
    delta_expected_daily_net_carry_usd: float,
    hours_since_last_regime_flip: float | None = None,
    is_initial: bool = False,
    cb_halted: bool = False,
    min_high_cost_bps: float = 8.0,
    max_payback_days: float = 14.0,
    min_cooldown_hours: float = 24.0,
) -> RegimeShiftGateResult:
    """Decide whether a ``regime_shift`` rebalance may proceed.

    Rules (verified against the 2026-12-18/19 live autopilot churn cluster where
    4 consecutive ~15 bps reserve round-trips burned $603.32 in 21 hours):
    1. Protective exits and initial deployments always execute immediately.
    2. Non-``regime_shift`` triggers and low-cost rotations (< ``min_high_cost_bps``)
       are unaffected by this gate.
    3. High-cost non-protective ``regime_shift`` rotations require:
       - positive expected daily net carry uplift (``> 0``),
       - estimated payback ``<= max_payback_days``,
       - cooldown ``>= min_cooldown_hours`` since the previous regime flip (if known).
    """
    norm_reason = str(trigger_reason or "").strip().lower()
    if is_initial or cb_halted or norm_reason in {"hard_limit_breach", "paper_risk_budget", "circuit_breaker_halted"}:
        return RegimeShiftGateResult(allowed=True, reason="protective_or_initial_bypass")
    if norm_reason != "regime_shift":
        return RegimeShiftGateResult(allowed=True, reason="not_regime_shift")

    if not math.isfinite(est_cost_usd) or not math.isfinite(turnover_usd):
        return RegimeShiftGateResult(allowed=False, reason="non_finite_cost_input", payback_days_est=None)
    cost = max(0.0, float(est_cost_usd))
    turnover = max(0.0, float(turnover_usd))
    cost_bps = (cost / turnover) * 10_000.0 if turnover > 1e-9 else 0.0
    if cost <= 0.01 or cost_bps < float(min_high_cost_bps):
        return RegimeShiftGateResult(allowed=True, reason="low_cost_rotation")

    delta_daily = (
        float(delta_expected_daily_net_carry_usd)
        if math.isfinite(delta_expected_daily_net_carry_usd)
        else 0.0
    )
    if delta_daily <= 0.0:
        return RegimeShiftGateResult(allowed=False, reason="non_positive_carry_uplift", payback_days_est=None)

    payback_days = round(cost / delta_daily, 2)
    if payback_days > float(max_payback_days):
        return RegimeShiftGateResult(
            allowed=False,
            reason="payback_exceeds_limit",
            payback_days_est=payback_days,
        )

    if (
        hours_since_last_regime_flip is not None
        and math.isfinite(hours_since_last_regime_flip)
        and float(hours_since_last_regime_flip) < float(min_cooldown_hours)
    ):
        return RegimeShiftGateResult(
            allowed=False,
            reason="regime_flip_cooldown_active",
            payback_days_est=payback_days,
        )

    return RegimeShiftGateResult(allowed=True, reason="payback_and_cooldown_ok", payback_days_est=payback_days)
