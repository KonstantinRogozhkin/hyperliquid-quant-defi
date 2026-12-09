"""Counterfactual benchmark evaluation (No-Trade, 1/N, Tier-0+HLP) and bounded auto-gamma calibration.

Pure stdlib math module (zero I/O, zero network, zero storage/SDK dependencies):

- :class:`CounterfactualCalibratorConfig`: window floor, bounded TC-aversion
  ``gamma`` range and step sizes, rebalance deadband range, and tolerance band;
- :class:`CounterfactualReport`: cumulative returns and relative alphas vs
  ``No-Trade``, ``1/N``, and ``Tier-0+HLP`` plus recommended ``gamma`` / deadband;
- :func:`evaluate_counterfactual_calibration`: evaluates whether active rebalancing
  added net value over holding still (``No-Trade``) and applies bounded step updates
  to turnover aversion and rebalance deadband.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math
from typing import Any

__all__ = [
    "CounterfactualCalibratorConfig",
    "CounterfactualReport",
    "evaluate_counterfactual_calibration",
]


def _finite(val: object, default: float) -> float:
    if isinstance(val, bool) or type(val).__name__ in ("bool", "bool_"):
        return default
    try:
        x = float(val)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default
    return x if math.isfinite(x) else default


def _is_finite_number(val: object) -> bool:
    if isinstance(val, bool) or type(val).__name__ in ("bool", "bool_"):
        return False
    try:
        x = float(val)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return False
    return math.isfinite(x)


@dataclass(frozen=True, slots=True)
class CounterfactualCalibratorConfig:
    """Configuration for counterfactual turnover-aversion calibration."""

    min_window_periods: int = 7
    base_tc_aversion_gamma: float = 1.0
    min_tc_aversion_gamma: float = 0.5
    max_tc_aversion_gamma: float = 4.0
    gamma_step_up: float = 0.25
    gamma_step_down: float = 0.10
    base_rebalance_deadband_pct: float = 8.0
    max_rebalance_deadband_pct: float = 18.0
    underperformance_tolerance_bps: float = 5.0


@dataclass(frozen=True, slots=True)
class CounterfactualReport:
    """Counterfactual performance attribution and bounded turnover calibration."""

    periods: int
    active_net_return_bps: float
    no_trade_return_bps: float
    equal_weight_return_bps: float
    tier0_hlp_return_bps: float
    alpha_vs_no_trade_bps: float
    alpha_vs_equal_weight_bps: float
    alpha_vs_tier0_hlp_bps: float
    rebalancing_value_added: bool
    recommended_tc_aversion_gamma: float
    recommended_rebalance_deadband_pct: float
    action: str
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "periods": int(self.periods),
            "active_net_return_bps": float(self.active_net_return_bps),
            "no_trade_return_bps": float(self.no_trade_return_bps),
            "equal_weight_return_bps": float(self.equal_weight_return_bps),
            "tier0_hlp_return_bps": float(self.tier0_hlp_return_bps),
            "alpha_vs_no_trade_bps": float(self.alpha_vs_no_trade_bps),
            "alpha_vs_equal_weight_bps": float(self.alpha_vs_equal_weight_bps),
            "alpha_vs_tier0_hlp_bps": float(self.alpha_vs_tier0_hlp_bps),
            "rebalancing_value_added": bool(self.rebalancing_value_added),
            "recommended_tc_aversion_gamma": float(self.recommended_tc_aversion_gamma),
            "recommended_rebalance_deadband_pct": float(self.recommended_rebalance_deadband_pct),
            "action": str(self.action),
            "reason": str(self.reason),
        }


def evaluate_counterfactual_calibration(
    active_net_returns_bps: Sequence[float],
    no_trade_returns_bps: Sequence[float],
    equal_weight_returns_bps: Sequence[float],
    tier0_hlp_returns_bps: Sequence[float],
    *,
    current_gamma: float = 1.0,
    current_deadband_pct: float = 8.0,
    config: CounterfactualCalibratorConfig | None = None,
) -> CounterfactualReport:
    """Compare active net returns against counterfactual baselines and tune ``gamma``.

    - If aligned finite ``periods < min_window_periods``: ``"hold"`` (no parameter churn).
    - If ``alpha_vs_no_trade_bps < -underperformance_tolerance_bps``: active rebalancing
      trailed holding still -> ``"increase_turnover_penalty"`` (raise ``gamma`` by
      ``gamma_step_up`` and widen deadband, both strictly bounded).
    - If ``alpha_vs_no_trade_bps > underperformance_tolerance_bps``: active rebalancing
      clearly added net value -> ``"relax_turnover_penalty"`` (step ``gamma`` down by
      ``gamma_step_down`` and tighten deadband, strictly bounded).
    - Otherwise: ``"hold"`` inside the tolerance band.
    """
    cfg = config or CounterfactualCalibratorConfig()
    min_periods = max(1, int(cfg.min_window_periods))
    min_gamma = max(0.0, _finite(cfg.min_tc_aversion_gamma, 0.5))
    max_gamma = max(min_gamma, _finite(cfg.max_tc_aversion_gamma, 4.0))
    step_up = max(0.0, _finite(cfg.gamma_step_up, 0.25))
    step_down = max(0.0, _finite(cfg.gamma_step_down, 0.10))
    base_deadband = max(0.0, _finite(cfg.base_rebalance_deadband_pct, 8.0))
    max_deadband = max(base_deadband, _finite(cfg.max_rebalance_deadband_pct, 18.0))
    tol_bps = max(0.0, _finite(cfg.underperformance_tolerance_bps, 5.0))

    cur_gamma = max(
        min_gamma,
        min(max_gamma, _finite(current_gamma, cfg.base_tc_aversion_gamma)),
    )
    cur_deadband = max(
        base_deadband,
        min(max_deadband, _finite(current_deadband_pct, base_deadband)),
    )

    n_aligned = min(
        len(active_net_returns_bps),
        len(no_trade_returns_bps),
        len(equal_weight_returns_bps),
        len(tier0_hlp_returns_bps),
    )

    active_sum = 0.0
    no_trade_sum = 0.0
    equal_weight_sum = 0.0
    tier0_hlp_sum = 0.0
    valid_periods = 0

    for i in range(n_aligned):
        a = active_net_returns_bps[i]
        nt = no_trade_returns_bps[i]
        ew = equal_weight_returns_bps[i]
        t0 = tier0_hlp_returns_bps[i]
        if (
            _is_finite_number(a)
            and _is_finite_number(nt)
            and _is_finite_number(ew)
            and _is_finite_number(t0)
        ):
            active_sum += float(a)
            no_trade_sum += float(nt)
            equal_weight_sum += float(ew)
            tier0_hlp_sum += float(t0)
            valid_periods += 1

    alpha_vs_no_trade = active_sum - no_trade_sum
    alpha_vs_equal_weight = active_sum - equal_weight_sum
    alpha_vs_tier0_hlp = active_sum - tier0_hlp_sum
    rebalancing_value_added = valid_periods > 0 and alpha_vs_no_trade > 0.0

    deadband_step_up = max(0.5, 4.0 * step_up)
    deadband_step_down = max(0.25, 4.0 * step_down)

    if valid_periods < min_periods:
        action = "hold"
        rec_gamma = cur_gamma
        rec_deadband = cur_deadband
        reason = f"insufficient_window_periods ({valid_periods} < {min_periods})"
    elif alpha_vs_no_trade < -tol_bps:
        action = "increase_turnover_penalty"
        rec_gamma = min(max_gamma, cur_gamma + step_up)
        rec_deadband = min(max_deadband, cur_deadband + deadband_step_up)
        reason = f"active_trailed_no_trade_by_{abs(alpha_vs_no_trade):.2f}_bps"
    elif alpha_vs_no_trade > tol_bps:
        action = "relax_turnover_penalty"
        rec_gamma = max(min_gamma, cur_gamma - step_down)
        rec_deadband = max(base_deadband, cur_deadband - deadband_step_down)
        reason = f"active_beat_no_trade_by_{alpha_vs_no_trade:.2f}_bps"
    else:
        action = "hold"
        rec_gamma = cur_gamma
        rec_deadband = cur_deadband
        reason = f"within_tolerance_band ({alpha_vs_no_trade:+.2f}_bps)"

    return CounterfactualReport(
        periods=valid_periods,
        active_net_return_bps=float(active_sum),
        no_trade_return_bps=float(no_trade_sum),
        equal_weight_return_bps=float(equal_weight_sum),
        tier0_hlp_return_bps=float(tier0_hlp_sum),
        alpha_vs_no_trade_bps=float(alpha_vs_no_trade),
        alpha_vs_equal_weight_bps=float(alpha_vs_equal_weight),
        alpha_vs_tier0_hlp_bps=float(alpha_vs_tier0_hlp),
        rebalancing_value_added=bool(rebalancing_value_added),
        recommended_tc_aversion_gamma=float(rec_gamma),
        recommended_rebalance_deadband_pct=float(rec_deadband),
        action=action,
        reason=reason,
    )
