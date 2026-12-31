"""Which deploy epoch of a sleeve a trade belongs to (``telemetry.deploy_epochs``)."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections.abc import Callable
from functools import cache
from typing import Any

__all__ = ["segment_finder"]


def segment_finder(segments: list[dict[str, Any]]) -> Callable[[int, tuple[str, str]], dict[str, Any] | None]:
    """``find(trade_ms, (build_sha, config_hash))``: the epoch a trade belongs to.

    ``segments`` come from ticks in time order, so their starts and their ends are both sorted.
    """
    keys = [(s["build_sha"], s["config_hash"]) for s in segments]
    starts = [s["start_ms"] for s in segments]
    ends = [s["end_ms"] for s in segments]
    any_build = all(k == ("unknown", "unknown") for k in keys)

    @cache  # before the first tick or after the last one, the nearest epoch of a build does not depend on the time
    def nearest(key: tuple[str, str], before: bool) -> dict[str, Any] | None:
        same_key = [s for s, k in zip(segments, keys, strict=True) if k == key]
        if not same_key and (key == ("unknown", "unknown") or any_build):
            same_key = segments
        if not same_key:
            return None
        return min(same_key, key=lambda s: s["start_ms"] if before else -s["end_ms"])

    def find(t_ms: int, key: tuple[str, str]) -> dict[str, Any] | None:
        first, stop = bisect_left(ends, t_ms), bisect_right(starts, t_ms)
        if first < stop:  # inside these epochs; more than one only when they share a tick time
            return segments[next((i for i in range(stop - 1, first - 1, -1) if keys[i] == key), stop - 1)]
        if 0 < stop < len(segments):  # between two epochs: the later one, unless the trade names the earlier one
            return segments[stop - 1 if keys[stop] != key and keys[stop - 1] == key else stop]
        return nearest(key, stop == 0)

    return find
