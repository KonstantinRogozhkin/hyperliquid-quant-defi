"""Plain L2 order-book snapshot value types shared by market data, alpha and execution.

Pure dataclasses (no I/O, no outer-layer imports) so ``data/`` can build them without importing
``execution`` or the MM engine. Re-exported unchanged (same objects) from their historical homes:
:class:`L2TopBook` from :mod:`hl_quant.execution.adapters.paper_l2`, :class:`L2BookSnapshot` from
:mod:`hl_quant.alpha.mm.quoting` and ``hl_quant.hl_mm_avellaneda_stoikov``.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["L2BookSnapshot", "L2TopBook"]


@dataclass(frozen=True, slots=True)
class L2TopBook:
    """Point-in-time L2 top-of-book & depth snapshot for :class:`~hl_quant.execution.adapters.paper_l2.PaperL2QueueAdapter`."""

    coin: str
    best_bid: float
    best_ask: float
    bid_usd1: float
    ask_usd1: float
    top5_depth_usd: float
    ts_ms: int = 0
    impact_eta: float = 0.5
    impact_coeff_bps: float = 15.0


@dataclass(frozen=True, slots=True)
class L2BookSnapshot:
    """Top-of-book snapshot with microprice and OBI5 consumed by ``compute_as_quotes``."""

    coin: str
    observed_ms: int
    best_bid: float
    best_ask: float
    bid_sz1: float
    ask_sz1: float
    imbalance5: float
    mid_px: float
    microprice: float
    book_spread_bps: float
