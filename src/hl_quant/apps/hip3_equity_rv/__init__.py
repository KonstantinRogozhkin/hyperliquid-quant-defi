"""HIP-3 equity/RWA sector-neutral relative-value dispersion paper sleeve."""

from hl_quant.apps.hip3_equity_rv.config import DEFAULT_CLUSTERS, STRATEGY_ID, Hip3EquityRvConfig
from hl_quant.apps.hip3_equity_rv.engine import (
    compute_sector_neutral_targets,
    run_hip3_equity_rv_paper_tick,
)

__all__ = [
    "DEFAULT_CLUSTERS",
    "STRATEGY_ID",
    "Hip3EquityRvConfig",
    "compute_sector_neutral_targets",
    "run_hip3_equity_rv_paper_tick",
]
