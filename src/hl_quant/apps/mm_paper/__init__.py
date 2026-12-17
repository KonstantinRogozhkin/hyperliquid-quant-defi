"""Paper Avellaneda-Stoikov market-making tick: the logic behind ``scripts/analytics/run_hl_mm_paper_tick.py``.

- ``refs``: CEX / HIP-3 lead-reference mids and funding APRs;
- ``warmup``: T-KAN micro-burst warm-up;
- ``universe``: liquidation biases, calibrated-coin priority, calibration bootstrap;
- ``tick``: ``run_mm_paper_tick`` (one burst tick or the persistent WebSocket loop).
"""

from __future__ import annotations

from hl_quant.apps.mm_paper.tick import run_mm_paper_tick

__all__ = ["run_mm_paper_tick"]
