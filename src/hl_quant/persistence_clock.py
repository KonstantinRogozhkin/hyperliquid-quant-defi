"""Wall-clock-aware persistence streaks shared by the paper engines.

Streak gates such as ``min_clean_streak=2`` were historically counted in *script invocations*.
Manual re-runs, worker restarts and bootstrap ticks could therefore satisfy a "2 x 4h" gate in a
few minutes and churn capital through fees. A streak here only advances when at least
``min_spacing_hours`` of wall-clock time has elapsed since its last increment; extra invocations
inside that window leave it unchanged (they neither advance nor reset a still-qualifying streak).

Persisted value format: ``{"n": int, "first_ms": int, "last_inc_ms": int}``. Legacy integer
values are accepted and migrated with ``last_inc_ms=0`` (the next qualifying tick advances).
"""

from __future__ import annotations

from collections.abc import Iterable, MutableMapping
from typing import Any

MS_PER_HOUR = 3_600_000
DEFAULT_MIN_SPACING_HOURS = 3.5  # 4h cron cadence with jitter tolerance
# A streak is "consecutive" only while qualifying ticks keep arriving: a gap longer than this
# (worker down, job failing) restarts the streak at 1 instead of silently continuing it.
GAP_SPACING_MULTIPLE = 2.5
MIN_GAP_HOURS = 8.5


def streak_count(value: object) -> int:
    """Return the integer streak length from a persisted streak value (legacy int or dict)."""
    if isinstance(value, dict):
        try:
            return int(value.get("n", 0) or 0)
        except (TypeError, ValueError):
            return 0
    try:
        return int(value or 0)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return 0


def _normalize(value: object) -> dict[str, int]:
    if isinstance(value, dict):
        return {
            "n": streak_count(value),
            "first_ms": int(value.get("first_ms", 0) or 0),
            "last_inc_ms": int(value.get("last_inc_ms", 0) or 0),
        }
    return {"n": streak_count(value), "first_ms": 0, "last_inc_ms": 0}


def advance_streak(
    value: object,
    *,
    qualifies: bool,
    now_ms: int,
    min_spacing_hours: float = DEFAULT_MIN_SPACING_HOURS,
    max_gap_hours: float | None = None,
) -> dict[str, int]:
    """Advance (or reset) one streak honoring the minimum wall-clock spacing between increments.

    ``max_gap_hours`` (default ``max(8.5h, 2.5 x spacing)``): if the last increment is older than
    this, the ticks in between were missed, so the streak restarts at 1 rather than continuing.
    """
    cur = _normalize(value)
    if not qualifies:
        return {"n": 0, "first_ms": 0, "last_inc_ms": 0}
    spacing_ms = int(max(0.0, min_spacing_hours) * MS_PER_HOUR)
    if max_gap_hours is not None:
        gap_h = max_gap_hours
    elif min_spacing_hours <= 0.0:
        gap_h = 0.0
    elif min_spacing_hours < 1.0:
        gap_h = max(2.0, GAP_SPACING_MULTIPLE * min_spacing_hours)
    else:
        gap_h = max(MIN_GAP_HOURS, GAP_SPACING_MULTIPLE * min_spacing_hours)
    gap_ms = int(max(0.0, gap_h) * MS_PER_HOUR)
    if cur["n"] <= 0 or (cur["last_inc_ms"] > 0 and gap_ms > 0 and now_ms - cur["last_inc_ms"] > gap_ms):
        return {"n": 1, "first_ms": now_ms, "last_inc_ms": now_ms}
    if now_ms - cur["last_inc_ms"] >= spacing_ms:
        return {"n": cur["n"] + 1, "first_ms": cur["first_ms"] or now_ms, "last_inc_ms": now_ms}
    return cur


def update_streak_map(
    prev: MutableMapping[str, Any] | None,
    qualifying_keys: Iterable[str],
    *,
    now_ms: int,
    min_spacing_hours: float = DEFAULT_MIN_SPACING_HOURS,
    keep_non_qualifying: bool = False,
    decay_step: int | None = None,
) -> dict[str, dict[str, int]]:
    """Return a new streak map: qualifying keys advance, all others reset (or decay by ``decay_step``)."""
    prev_map = dict(prev or {})
    q = set(qualifying_keys)
    out: dict[str, dict[str, int]] = {}
    for key in q:
        out[key] = advance_streak(prev_map.get(key), qualifies=True, now_ms=now_ms, min_spacing_hours=min_spacing_hours)
    step = int(decay_step) if (decay_step is not None and int(decay_step) > 0) else 0
    if step > 0:
        for key, raw_val in prev_map.items():
            if key in q:
                continue
            cur = _normalize(raw_val)
            next_n = cur["n"] - step
            if next_n > 0:
                out[key] = {
                    "n": next_n,
                    "first_ms": cur["first_ms"],
                    "last_inc_ms": cur["last_inc_ms"],
                }
            elif keep_non_qualifying:
                out[key] = {"n": 0, "first_ms": 0, "last_inc_ms": 0}
    elif keep_non_qualifying:
        for key in prev_map:
            if key not in q:
                out[key] = {"n": 0, "first_ms": 0, "last_inc_ms": 0}
    return out


def settled_hours_between(prev_ms: int, now_ms: int, *, cap_hours: float) -> float:
    """Number of hourly ``:00`` funding settlements crossed in ``(prev_ms, now_ms]`` (capped)."""
    if prev_ms <= 0 or now_ms <= prev_ms:
        return 0.0
    return min(float(cap_hours), float(max(0, (now_ms // MS_PER_HOUR) - (prev_ms // MS_PER_HOUR))))


def position_accrual_start_ms(pos: MutableMapping[str, Any], fallback_prev_ms: int) -> int:
    """Per-position accrual clock: positions skipped on a tick (missing quote) keep their own
    ``last_accrual_ms`` so the next quoted tick accrues the whole skipped interval."""
    try:
        v = int(pos.get("last_accrual_ms") or 0)
    except (TypeError, ValueError):
        v = 0
    return v if v > 0 else int(fallback_prev_ms)
