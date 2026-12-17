"""Avellaneda-Stoikov calibration on real Hyperliquid ticks: the logic behind ``scripts/analytics/run_hl_mm_calibration.py``.

- ``capture``: calibration coin list, bus-snapshot reuse, live-BBO prefilter;
- ``fitting``: T-KAN fit, toxicity backfill, size decimals, atomic writes;
- ``run``: ``run_mm_calibration`` (capture, calibrate, sweep, write calibration.json / tkan_models.json / report).
"""

from __future__ import annotations

from hl_quant.apps.mm_calibration.run import run_mm_calibration

__all__ = ["run_mm_calibration"]
