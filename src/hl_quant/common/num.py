"""Canonical defensive numeric coercion helpers (ADR-003 ``common`` layer).

These functions replace dozens of byte-identical private ``_f`` / ``_opt_f`` /
``_int_safe`` copies scattered across the package. Their semantics are pinned to
the **majority** behaviour of those copies (audited 2026-12-11) and must not
drift, because callers rely on them to sanitize untrusted JSON / API payloads:

* ``bool`` **and** ``numpy.bool_`` are rejected (``True`` is *not* ``1.0``);
  detection of ``numpy.bool_`` is by type name, so numpy is not imported.
* ``None`` and any value ``float()`` rejects with ``TypeError``/``ValueError``
  (non-numeric strings, dicts, lists, objects) map to the fallback.
* Numeric strings are accepted exactly as ``float()`` parses them
  (``"1.5"``, ``" 2 "``, ``"1e3"``); ``"nan"`` / ``"inf"`` are non-finite and
  therefore map to the fallback.
* ``NaN`` / ``±inf`` map to the fallback.
* ``OverflowError`` from ``float()`` (Python ints beyond ~1.8e308) is **not**
  caught and propagates, exactly like the original copies.

Copies whose behaviour differs (e.g. accepting ``numpy.bool_``, treating ``""``
specially, swallowing ``OverflowError``) intentionally keep their local helper.

This module is stdlib-only and import-cycle-free so that pure layers
(``domain/``, ``alpha/``, ``portfolio/``, ``risk/``) may depend on it.
"""

from __future__ import annotations

import math
from typing import SupportsFloat, SupportsIndex

__all__ = [
    "as_float",
    "as_int",
    "clean_text",
    "combine_leg_slippage_bps",
    "lenient_float",
    "opt_finite_float",
    "round_shown",
    "signed_shown",
    "strict_float",
]


def round_shown(value: float, digits: int) -> float:
    """``round`` for a number that is shown: what rounds to zero has no sign (``-0.001`` -> ``0.0``, never ``-0.0``)."""
    shown = round(value, digits)
    return shown if shown else abs(shown)


def signed_shown(value: float, digits: int) -> str:
    """``+1.20`` or ``-1.20`` for a text, and an unsigned ``0.00`` for what rounds to zero."""
    shown = round_shown(value, digits)
    return f"{shown:+.{digits}f}" if shown else f"{shown:.{digits}f}"


def clean_text(value: object, default: str = "") -> str:
    """Return stripped text for display, replacing booleans, non-finite floats, and null-like tokens."""
    if value is None or isinstance(value, bool):
        return default
    if isinstance(value, float) and not math.isfinite(value):
        return default
    s = str(value).strip()
    if not s or s.lower() in {"nan", "inf", "-inf", "none", "null", "nat"}:
        return default
    return s


def combine_leg_slippage_bps(evm_slip_bps: float, extra_slip_bps: float) -> float:
    """Combine EVM swap slippage with hedge/stable leg slippage, strictly bounded in [0, 9999] bps."""
    evm_s = min(9999.0, max(0.0, float(evm_slip_bps)))
    if evm_s >= 9999.0:
        return 9999.0
    extra_s = min(9999.0, max(0.0, float(extra_slip_bps)))
    combined = (1.0 - (1.0 - evm_s / 1e4) * (1.0 - extra_s / 1e4)) * 1e4
    return round(min(9999.0, max(0.0, combined)), 2)


def strict_float(value: object) -> float:
    """Parse a required scalar, preserving float's errors and non-finite values.

    Unlike as_float, never turn a missing observation into a zero price or rate.
    """
    if isinstance(value, (float, int, str, bytes, bytearray, SupportsFloat, SupportsIndex)):
        return float(value)
    raise TypeError(f"Expected a numeric scalar, got {type(value).__name__}")


def _is_bool_like(value: object) -> bool:
    return isinstance(value, bool) or type(value).__name__ in ("bool", "bool_")


def as_float(value: object, default: float = 0.0) -> float:
    """Coerce ``value`` to a finite ``float`` or return ``default``.

    ``bool``/``numpy.bool_``, ``None``, non-numeric input, ``NaN`` and ``±inf``
    all return ``default`` (which is returned as-is, without validation).
    """
    if _is_bool_like(value):
        return default
    try:
        x = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default
    return x if math.isfinite(x) else default


def lenient_float(value: object, default: float = 0.0) -> float:
    """:func:`as_float` of the payback report and the reserve accrual, which never raise on a number.

    Unlike :func:`as_float` it maps an integer too large for a float to ``default`` and reads ``numpy.bool_`` as 0 or 1.
    """
    if value is None or isinstance(value, bool):
        return default
    try:
        val = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError, OverflowError):
        return default
    return val if math.isfinite(val) else default


def opt_finite_float(value: object) -> float | None:
    """Coerce ``value`` to a finite ``float`` or return ``None``.

    Same acceptance rules as :func:`as_float`, with ``None`` as the fallback.
    """
    if value is None or _is_bool_like(value):
        return None
    try:
        x = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def as_int(value: object, default: int = 0) -> int:
    """Coerce ``value`` to an ``int`` via a finite ``float`` or return ``default``.

    The value is first parsed with :func:`float` (so ``"3.9"`` -> ``3`` and
    ``2.99`` -> ``2``: truncation toward zero, not rounding) and then passed to
    :func:`int`. Consequently integers above ``2**53`` lose precision, matching
    the original copies. ``bool``/``numpy.bool_``, ``None``, non-numeric input,
    ``NaN`` and ``±inf`` return ``default``.
    """
    if value is None or _is_bool_like(value):
        return default
    try:
        x = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default
    if not math.isfinite(x):
        return default
    return int(x)
