"""Fixed start of the history that promoted models replay on every live tick."""

from __future__ import annotations

import numpy as np

MS_PER_HOUR = 3_600_000
HISTORY_ANCHOR_HOURS = 168
MIN_HISTORY_HOURS = 672  # the longest model lookback fits in it


def anchored_start(hours: np.ndarray) -> int:
    """Index of the first weekly boundary (UTC epoch weeks) in ``hours``, or 0 when too little history remains.

    Models with memory (previous portfolio with an EMA or a deadband) begin from flat at the first row. A window that
    slides every hour hands them another "previous portfolio" every hour, and the live book churns for no reason.
    """
    week_ms = HISTORY_ANCHOR_HOURS * MS_PER_HOUR
    anchor_ms = -(-int(hours[0]) // week_ms) * week_ms
    start = int(np.searchsorted(np.asarray(hours), anchor_ms))
    return start if len(hours) - start >= MIN_HISTORY_HOURS else 0
