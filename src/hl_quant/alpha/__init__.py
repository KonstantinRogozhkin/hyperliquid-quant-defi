"""Pure alpha signal generators (zero external I/O, adapters, or storage)."""

from __future__ import annotations

from hl_quant.alpha.markout import (
    MarkoutConfig,
    MarkoutEstimate,
    classify_markout_tier,
    compute_passive_markout_cost_bps,
)

__all__: list[str] = [
    "MarkoutConfig",
    "MarkoutEstimate",
    "classify_markout_tier",
    "compute_passive_markout_cost_bps",
]
