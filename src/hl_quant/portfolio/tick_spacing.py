"""Which ticks of a sleeve's ledger make return intervals."""

from __future__ import annotations

import numpy as np

# Shorter intervals say nothing about volatility; ticks this close are read as one.
_MIN_TICK_SPACING_H = 0.15


def spaced_ticks(ts_ms: np.ndarray) -> list[int]:
    """Positions of ticks at least ``_MIN_TICK_SPACING_H`` apart, from the first tick to the last one.

    Micro-Alpha ticks 4-5 minutes apart and CEX x DEX 7. Stretching such an interval to the minimum made the track
    longer than the time it covers (16% and 7%) and its APR as much lower; skipping the tick in between keeps both.
    """
    gap = _MIN_TICK_SPACING_H * 3_600_000.0
    if len(ts_ms) < 3 or float(np.diff(ts_ms).min()) >= gap:
        return list(range(len(ts_ms)))
    kept, kept_ms = [0], float(ts_ms[0])
    for i, ts in enumerate(ts_ms.tolist()):
        if ts - kept_ms >= gap:
            kept.append(i)
            kept_ms = ts
    last = len(ts_ms) - 1
    if kept[-1] != last:
        if len(kept) > 1:
            kept[-1] = last
        else:
            kept.append(last)
    return kept
