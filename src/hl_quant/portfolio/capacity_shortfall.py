"""Concave marginal capacity, implementation shortfall haircut, RoSM hurdle, and idle-floor release.

Pure stdlib math module (zero I/O, zero network, zero storage/SDK dependencies):

- :class:`CapacityShortfallConfig`: capacity impact, shortfall haircut, isolated-margin
  RoSM multiplier, and idle-floor release thresholds;
- :func:`compute_marginal_capacity_apr_pct`: square-root market-impact capacity curve
  where marginal cost is exactly ``1.5x`` average impact;
- :func:`apply_shortfall_haircut_bps`: non-sign-flipping shrinkage of expected alpha
  by measured Paper->Live implementation shortfall;
- :func:`compute_rosm_hurdle_adjusted_alpha_bps`: Return-on-Stressed-Margin (RoSM)
  hurdle adjustment penalizing isolated HIP-3 markets by ``isolated_margin_multiplier``;
- :func:`compute_dynamic_idle_floor_release`: smooth release of frozen floor slack
  for sleeves sitting with zero open positions and minimal capital deployment.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import math
from typing import Any

from hl_quant.common.num import as_float

__all__ = [
    "CapacityShortfallConfig",
    "compute_marginal_capacity_apr_pct",
    "apply_shortfall_haircut_bps",
    "compute_rosm_hurdle_adjusted_alpha_bps",
    "compute_dynamic_idle_floor_release",
    "venue_capped_total",
]

_HOURS_PER_YEAR: float = 8760.0


@dataclass(frozen=True, slots=True)
class CapacityShortfallConfig:
    """Configuration for capacity decay, shortfall haircuts, RoSM, and idle floors."""

    impact_coeff_k_bps: float = 25.0
    default_adv_usd: float = 5_000_000.0
    isolated_margin_multiplier: float = 2.0
    shortfall_haircut_weight: float = 1.0
    max_shortfall_haircut_bps: float = 50.0
    idle_floor_release_threshold_deployed_frac: float = 0.05
    min_retained_floor_frac: float = 0.15
    partial_idle_release_threshold_deployed_frac: float = 0.35
    partial_idle_safety_buffer_frac: float = 0.15


def compute_marginal_capacity_apr_pct(
    base_apr_pct: float,
    capital_usd: float,
    adv_usd: float,
    *,
    turnover_per_year: float = 24.0,
    impact_coeff_k_bps: float = 25.0,
) -> tuple[float, float]:
    """Compute ``(net_avg_apr_pct, marginal_apr_pct)`` under concave square-root impact.

    With per-turn average impact :math:`\\text{impact}(C) = k \\sqrt{C / V}` (in bps),
    annualized average cost in APR percentage points is
    :math:`c_{\\text{avg}}(C) = T \\cdot (k / 100) \\cdot \\sqrt{C / V}`.
    Because total annual PnL :math:`\\text{base} \\cdot C - c_{\\text{avg}}(C) \\cdot C`
    scales its cost term as :math:`C^{3/2}`, the marginal APR cost is exactly
    :math:`\\frac{3}{2} c_{\\text{avg}}(C)`.
    """
    base_apr = as_float(base_apr_pct, 0.0)
    cap = max(0.0, as_float(capital_usd, 0.0))
    adv = max(1e-9, as_float(adv_usd, 1.0))
    turnover = max(0.0, as_float(turnover_per_year, 24.0))
    k_bps = max(0.0, as_float(impact_coeff_k_bps, 25.0))

    if cap <= 0.0 or turnover <= 0.0 or k_bps <= 0.0:
        return (float(base_apr), float(base_apr))

    avg_impact_cost_apr_pct = turnover * (k_bps / 100.0) * math.sqrt(cap / adv)
    net_avg_apr_pct = base_apr - avg_impact_cost_apr_pct
    marginal_apr_pct = base_apr - 1.5 * avg_impact_cost_apr_pct
    return (float(net_avg_apr_pct), float(marginal_apr_pct))


def apply_shortfall_haircut_bps(
    expected_alpha_bps: float,
    measured_shortfall_bps: float,
    *,
    weight: float = 1.0,
    max_haircut_bps: float = 50.0,
) -> float:
    """Shrink expected alpha magnitude toward zero by measured Paper->Live shortfall.

    Never flips the sign of ``expected_alpha_bps`` and never inflates alpha when
    ``measured_shortfall_bps <= 0``.
    """
    alpha = as_float(expected_alpha_bps, 0.0)
    shortfall = max(0.0, as_float(measured_shortfall_bps, 0.0))
    w = max(0.0, as_float(weight, 1.0))
    cap = max(0.0, as_float(max_haircut_bps, 50.0))

    haircut = min(cap, w * shortfall)
    if alpha > 0.0:
        return float(max(0.0, alpha - haircut))
    if alpha < 0.0:
        return float(min(0.0, alpha + haircut))
    return 0.0


def compute_rosm_hurdle_adjusted_alpha_bps(
    alpha_bps: float,
    *,
    horizon_hours: float = 24.0,
    leverage: float = 3.0,
    only_isolated: bool = False,
    idle_collateral_apr_pct: float = 5.0,
    isolated_margin_multiplier: float = 2.0,
) -> float:
    """Subtract Return-on-Stressed-Margin (RoSM) collateral hurdle from alpha magnitude.

    Converts ``idle_collateral_apr_pct`` over ``horizon_hours`` into per-notional bps
    scaled by stressed margin requirement ``(1 / leverage) * (isolated_margin_multiplier
    if only_isolated else 1.0)`` and shrinks ``alpha_bps`` toward zero without flipping
    its sign.
    """
    alpha = as_float(alpha_bps, 0.0)
    hours = max(0.0, as_float(horizon_hours, 24.0))
    lev = max(1e-6, as_float(leverage, 3.0))
    idle_apr = max(0.0, as_float(idle_collateral_apr_pct, 5.0))
    iso_mult = max(1.0, as_float(isolated_margin_multiplier, 2.0)) if only_isolated else 1.0

    period_collateral_yield_bps = (idle_apr * 100.0) * (hours / _HOURS_PER_YEAR)
    stressed_margin_frac = (1.0 / lev) * iso_mult
    hurdle_bps = period_collateral_yield_bps * stressed_margin_frac

    if alpha > 0.0:
        return float(max(0.0, alpha - hurdle_bps))
    if alpha < 0.0:
        return float(min(0.0, alpha + hurdle_bps))
    return 0.0


def compute_dynamic_idle_floor_release(
    base_floors: Mapping[str, float],
    deployed_frac_by_sleeve: Mapping[str, float],
    open_positions_by_sleeve: Mapping[str, int],
    *,
    config: CapacityShortfallConfig | None = None,
) -> dict[str, Any]:
    """Smoothly release idle floor weight from empty or under-deployed sleeves.

    - Sleeves with ``open_positions == 0`` and ``deployed_frac < threshold`` smoothly
      scale their retained floor fraction linearly from ``min_retained_floor_frac`` (at
      ``deployed_frac == 0``) up to ``1.0`` (at ``deployed_frac >= threshold``).
    - Sleeves with ``deployed_frac < partial_idle_release_threshold_deployed_frac``
      (default ``0.35``, even when ``open_positions >= 1``) release unused floor slack
      while retaining ``max(min_retained_floor_frac, deployed_frac + safety_buffer)``
      to cover active deployment plus safety headroom.
    """
    cfg = config or CapacityShortfallConfig()
    threshold = max(1e-9, as_float(cfg.idle_floor_release_threshold_deployed_frac, 0.05))
    min_retained = max(0.0, min(1.0, as_float(cfg.min_retained_floor_frac, 0.15)))
    partial_threshold = max(0.0, min(1.0, as_float(cfg.partial_idle_release_threshold_deployed_frac, 0.35)))
    safety_buffer = max(0.0, min(1.0, as_float(cfg.partial_idle_safety_buffer_frac, 0.15)))

    adjusted_floors: dict[str, float] = {}
    released_by_sleeve: dict[str, float] = {}

    for sleeve_id, raw_floor in base_floors.items():
        key = str(sleeve_id)
        base_floor = max(0.0, as_float(raw_floor, 0.0))
        positions = max(0, int(as_float(open_positions_by_sleeve.get(key, 0), 0.0)))
        deployed = max(0.0, min(1.0, as_float(deployed_frac_by_sleeve.get(key, 0.0), 0.0)))

        if base_floor <= 0.0:
            adjusted = 0.0
            released = 0.0
        elif positions == 0 and deployed < threshold:
            ramp = deployed / threshold
            retained_frac = min_retained + (1.0 - min_retained) * ramp
            adjusted = base_floor * retained_frac
            released = max(0.0, base_floor - adjusted)
        elif deployed < partial_threshold:
            retained_frac = max(min_retained, min(1.0, deployed + safety_buffer))
            adjusted = base_floor * retained_frac
            released = max(0.0, base_floor - adjusted)
        else:
            adjusted = base_floor
            released = 0.0

        adjusted_floors[key] = float(adjusted)
        released_by_sleeve[key] = float(released)

    return {
        "adjusted_floors": adjusted_floors,
        "released_total_weight": float(sum(released_by_sleeve.values())),
        "released_by_sleeve": released_by_sleeve,
        "threshold_deployed_frac": float(threshold),
        "min_retained_floor_frac": float(min_retained),
        "partial_threshold_deployed_frac": float(partial_threshold),
        "partial_safety_buffer_frac": float(safety_buffer),
    }


def venue_capped_total(by_venue: list[float], max_share: float = 0.25) -> float:
    """Largest book that keeps every venue within both its own depth and ``max_share`` of the book.

    With fewer venues than ``1 / max_share`` no split meets the share, so depth alone is the limit.
    """
    depths = sorted(by_venue, reverse=True)
    if len(depths) * max_share < 1.0:
        return sum(depths)
    # The k deepest venues sit at the share cap, the rest are filled to their depth.
    for k in range(len(depths)):
        total = sum(depths[k:]) / (1.0 - k * max_share)
        if depths[k] <= max_share * total * (1.0 + 1e-12):
            return total
    return sum(depths)
