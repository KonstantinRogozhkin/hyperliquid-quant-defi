"""Pure parser of the minute and hour fields of a 5-field cron expression (stdlib only, no clock)."""

from __future__ import annotations


def parse_cron_field(expr: str, lo: int, hi: int) -> tuple[int, ...] | None:
    """Values of one cron field: ``*``, ``*/N``, ``a``, ``a-b``, ``a-b/n`` and ``,`` lists; ``None`` if malformed."""
    values: set[int] = set()
    for part in str(expr or "").split(","):
        base, has_step, step_text = part.strip().partition("/")
        base = base.strip()
        try:
            step = int(step_text.strip()) if has_step else 1
            if base == "*":
                start, end = lo, hi
            elif "-" in base:
                first, last = base.split("-", 1)
                start, end = int(first.strip()), int(last.strip())
            else:
                start = int(base)
                end = hi if has_step else start
        except ValueError:
            return None
        if step <= 0 or start < lo or end > hi or start > end:
            return None
        values.update(range(start, end + 1, step))
    return tuple(sorted(values)) if values else None


def parse_cron_minutes_hours(cron_expr: str) -> tuple[tuple[int, ...] | None, tuple[int, ...] | None]:
    """``(minutes, hours)`` of a cron expression; ``(None, None)`` when either field is malformed.

    ``hours`` is ``None`` when the job runs every hour (``*`` or a field that lists all 24 hours).
    """
    fields = str(cron_expr or "").split()
    if len(fields) < 2:
        return None, None
    minutes = parse_cron_field(fields[0], 0, 59)
    hours = parse_cron_field(fields[1], 0, 23)
    if minutes is None or hours is None:
        return None, None
    return minutes, None if len(hours) == 24 else hours
