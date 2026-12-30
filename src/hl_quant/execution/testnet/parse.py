"""Lenient number parsing for exchange payloads."""

from __future__ import annotations

from typing import Any


def opt_float(raw: Any) -> float | None:
    """``float(raw)``, or ``None`` for what does not parse.

    Unlike ``common.num.opt_finite_float`` it lets booleans, NaN and infinities through: the callers here
    check the range of a value themselves.
    """
    try:
        return float(raw)
    except (TypeError, ValueError):
        return None


def opt_float_pair(first: Any, second: Any) -> tuple[float, float] | None:
    """Both values through :func:`opt_float`, or ``None`` when either does not parse."""
    try:
        return float(first), float(second)
    except (TypeError, ValueError):
        return None
