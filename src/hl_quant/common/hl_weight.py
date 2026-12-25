"""Hyperliquid request weight spent by the public history routes of this process.

Hyperliquid allows 1,200 weight a minute per IP. The backend shares its IP with the worker, whose ticks and risk
watch read prices and candles through the same allowance, so anonymous history requests get only a part of it.
The live arb table is not charged here: its own cache keeps it at one 20-weight call per 4 seconds (300 a minute)
for all visitors together.
"""

from __future__ import annotations

from collections import deque
import threading
import time

WINDOW_S = 60.0
INFO_WEIGHT = 20  # most ``/info`` calls; list answers add 1 per 60 candles or per 20 other rows
PUBLIC_WEIGHT_PER_MIN = 400  # about 8 new pairs a minute at 50 weight (7 days of candles and funding) per coin


class HyperliquidWeightExceeded(RuntimeError):
    """The public history routes used up their share of the Hyperliquid allowance for this minute."""


_lock = threading.Lock()
_spent: deque[tuple[float, int]] = deque()


def spend_info_weight(rows: int, rows_per_weight: int) -> None:
    """Charge one ``/info`` call that returns about ``rows`` rows, or refuse it before it is sent."""
    weight = INFO_WEIGHT + max(0, int(rows)) // rows_per_weight
    now_m = time.monotonic()
    with _lock:
        while _spent and _spent[0][0] <= now_m - WINDOW_S:
            _spent.popleft()
        if sum(w for _, w in _spent) + weight > PUBLIC_WEIGHT_PER_MIN:
            raise HyperliquidWeightExceeded(f"over {PUBLIC_WEIGHT_PER_MIN} weight a minute")
        _spent.append((now_m, weight))


def weight_exceeded(warnings: object) -> bool:
    """Whether the warnings of a history payload say that a read was refused by :func:`spend_info_weight`."""
    return isinstance(warnings, (list, tuple)) and any(HyperliquidWeightExceeded.__name__ in str(w) for w in warnings)


def reset_spent_weight() -> None:
    with _lock:
        _spent.clear()


__all__ = ["HyperliquidWeightExceeded", "reset_spent_weight", "spend_info_weight", "weight_exceeded"]
