"""Visible, secret-safe record of best-effort fallbacks ("degradations").

Best-effort readers (scanners, DeFi/HyperEVM reads, diagnostics) fall back to an empty or default value
when an upstream API or a parse fails. Doing that silently hides real outages as "no data". Instead each
such fallback calls :func:`note_degraded`, which

* logs one line naming the module and the operation, with the exception summarised by
  :func:`hl_quant.log_safety.safe_exc_summary` (type plus redacted, truncated message; never a
  traceback, which could echo request payloads or keys), and
* increments an in-process counter keyed by ``(module, op)`` that telemetry can export as
  ``hl_degradations_total{module,op}`` (see :func:`degradation_counts`).

The caller keeps its fallback value, so behaviour is unchanged apart from visibility.
"""

from __future__ import annotations

import logging
import threading
from collections import Counter

from hl_quant.log_safety import safe_exc_summary

_LOCK = threading.Lock()
_COUNTS: Counter[tuple[str, str]] = Counter()
_MAX_KEYS = 512  # bounded label cardinality: op names are code literals, this is only a safety net


def _short_module(module: str) -> str:
    return module.removeprefix("hl_quant.")


def note_degraded(module: str, op: str, exc: BaseException | None = None, *, level: int = logging.DEBUG) -> None:
    """Count and log one best-effort fallback of ``op`` in ``module`` (pass ``__name__``)."""
    key = (_short_module(module), str(op))
    with _LOCK:
        if key in _COUNTS or len(_COUNTS) < _MAX_KEYS:
            _COUNTS[key] += 1
    logger = logging.getLogger(module)
    if logger.isEnabledFor(level):
        detail = safe_exc_summary(exc) if exc is not None else "no exception"
        logger.log(level, "degraded %s.%s: %s", key[0], key[1], detail)


def warn_degraded(module: str, op: str, exc: BaseException | None = None) -> None:
    """:func:`note_degraded` at WARNING level, for fallbacks an operator should see without debug logs."""
    note_degraded(module, op, exc, level=logging.WARNING)


def degradation_counts() -> dict[tuple[str, str], int]:
    """Snapshot of ``{(module, op): count}`` since process start (or the last reset)."""
    with _LOCK:
        return dict(_COUNTS)


def reset_degradations() -> None:
    """Clear all counters (tests)."""
    with _LOCK:
        _COUNTS.clear()


__all__ = ["degradation_counts", "note_degraded", "reset_degradations", "warn_degraded"]
