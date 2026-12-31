"""Forward carry of a pair: the CEX×DEX spread to project and the net return on its locked capital, no ledgers."""

from typing import Any

from hl_quant.common.num import as_float


def projected_spread_apr(position: dict[str, Any], live_apr: float) -> float:
    """Limit upside to the direction-adjusted trailing spread. Never smooth away a loss."""
    if live_apr <= 0:
        return live_apr
    trailing = as_float(position.get("ewma_12h_apr_pct"), as_float(position.get("ewma_spread_apr_pct"), live_apr))
    return min(live_apr, max(0.0, trailing))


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
