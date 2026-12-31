"""Ceilings in code for the Testnet risk limits that an environment setting can change.

A setting may move such a limit only up to its ceiling. What a value means is decided here once, for the
executor, its reduce-only watchdog, the read-only risk probe and the live market maker:

* a number up to the ceiling is used as written, a larger one becomes the ceiling;
* zero or less has its own reading per limit (``at_zero_or_less``): for the capital floor it used to switch the
  floor off and now gives the loosest floor allowed, for the market maker's stop it stays the strictest one;
* anything else (text, NaN, infinity) is unreadable: :func:`bounded_limit` raises. A job that opens positions
  refuses to run, a job that only reduces them works on ``fallback``.

The entry filters (spread, depth, oracle distance and so on) have no ceiling here, only the last rule: a filter
nobody can read must not let an entry through, and must not stop the job that closes positions.

``RiskLimits`` itself is not bounded: these are the rules for settings, not for the risk formulas.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import math
from types import MappingProxyType


@dataclass(frozen=True, slots=True)
class LimitBound:
    fallback: float
    ceiling: float
    at_zero_or_less: float | None = None  # ``None``: zero or less is unreadable


TESTNET_LIMIT_BOUNDS: Mapping[str, LimitBound] = MappingProxyType(
    {
        "HL_TESTNET_MAX_CHILD_USD": LimitBound(fallback=250.0, ceiling=1_000.0),
        "HL_TESTNET_MAX_CAPITAL_LOSS_PCT": LimitBound(fallback=10.0, ceiling=20.0, at_zero_or_less=20.0),
        "HL_MM_TESTNET_MAX_DD_PCT": LimitBound(fallback=5.0, ceiling=20.0, at_zero_or_less=0.0),
    }
)


class UnreadableLimitError(ValueError):
    """A limit setting that is not a usable number. The message names the setting, never its value."""


def number_or_nan(raw: object) -> float:
    """``raw`` as a float, NaN for anything that is not a number (so that the bounds decide what it means)."""
    try:
        return float(raw)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return math.nan


def bounded_limit(name: str, raw: object) -> float:
    """The limit ``name`` as its setting may set it. Raises :class:`UnreadableLimitError` on an unusable value."""
    bound = TESTNET_LIMIT_BOUNDS.get(name)
    value = number_or_nan(raw)
    if bound is None:
        if not math.isfinite(value):
            raise UnreadableLimitError(f"{name} must be a number")
        return value
    if value <= 0.0 and bound.at_zero_or_less is not None and math.isfinite(value):
        return bound.at_zero_or_less
    if not math.isfinite(value) or value <= 0.0:
        raise UnreadableLimitError(f"{name} must be a number above 0 and up to {bound.ceiling:g}")
    return min(value, bound.ceiling)


__all__ = ["TESTNET_LIMIT_BOUNDS", "LimitBound", "UnreadableLimitError", "bounded_limit", "number_or_nan"]
