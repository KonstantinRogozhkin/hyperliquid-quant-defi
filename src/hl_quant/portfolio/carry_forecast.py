"""CEX×DEX spread used for forward projections, separate from trade and funding ledgers."""

from typing import Any

from hl_quant.common.num import as_float


def projected_spread_apr(position: dict[str, Any], live_apr: float) -> float:
    """Limit upside to the direction-adjusted trailing spread. Never smooth away a loss."""
    if live_apr <= 0:
        return live_apr
    trailing = as_float(position.get("ewma_12h_apr_pct"), as_float(position.get("ewma_spread_apr_pct"), live_apr))
    return min(live_apr, max(0.0, trailing))
