"""Visible, secret-safe record of best-effort fallbacks ("degradations").

Best-effort readers (scanners, DeFi/HyperEVM reads, diagnostics) fall back to an empty or default value
when an upstream API or a parse fails. Doing that silently hides real outages as "no data". Instead each
such fallback calls :func:`note_degraded`, which

* logs one line naming the module and the operation, with the exception summarised by
  :func:`hl_quant.log_safety.safe_exc_summary` (type plus redacted, truncated message; never a
  traceback, which could echo request payloads or keys), and
* increments an in-process counter keyed by ``(module, op)`` (see :func:`degradation_counts`).

The counters of a worker job outlive its process: the worker names a report file in ``REPORT_ENV``, the job writes
its counters there and the worker turns them into ``hl_degradations_total{worker_job,module,op}``
(``hl_quant.scheduling.degradations``). Only names and numbers are written, never an exception. Any other process
has no such file and only counts.

The caller keeps its fallback value, so behaviour is unchanged apart from visibility.
"""

from __future__ import annotations

import atexit
from collections.abc import Mapping
import json
import logging
import os
from pathlib import Path
import re
import threading
from collections import Counter

from hl_quant.common.env import env_str
from hl_quant.log_safety import redact_log_text, safe_exc_summary

REPORT_ENV = "HL_DEGRADATION_REPORT"

_LOCK = threading.Lock()
_COUNTS: Counter[tuple[str, str]] = Counter()
_MAX_KEYS = 512  # bounded label cardinality: op names are code literals, this is only a safety net
_MAX_REPORT_BYTES = 1 << 18
_MAX_NAME_LEN = 64
_NOT_A_NAME = re.compile(r"[^A-Za-z0-9_.-]+")
_LINE_NUMBER = re.compile(r"_\d+$")


def _short_module(module: str) -> str:
    return module.removeprefix("hl_quant.")


def public_name(raw: str) -> str:
    """``raw`` as a metric label: without what follows ``:`` (a URL, a coin) and without a trailing line number."""
    name = _NOT_A_NAME.sub("_", redact_log_text(raw).partition(":")[0])
    return _LINE_NUMBER.sub("", name)[:_MAX_NAME_LEN] or "unnamed"


def _report(counts: Mapping[tuple[str, str], int]) -> None:
    """Append ``counts`` to the worker's report file, if it gave this process one. Never raises.

    The file is not created here: a child that outlives its job must not leave a new one behind.
    """
    path = env_str(REPORT_ENV)
    if not path or not counts:
        return
    lines = "".join(json.dumps([os.getpid(), module, op, n]) + "\n" for (module, op), n in counts.items())
    try:
        fd = os.open(path, os.O_WRONLY | os.O_APPEND)
        try:
            os.write(fd, lines.encode("utf-8"))
        finally:
            os.close(fd)
    except OSError as exc:  # the job matters more than its report
        logging.getLogger(__name__).debug("degradation report not written: %s", type(exc).__name__)


def public_degradation_counts() -> Counter[tuple[str, str]]:
    """:func:`degradation_counts` under the names of the metric, in the order they first appeared."""
    out: Counter[tuple[str, str]] = Counter()
    for (module, op), n in degradation_counts().items():
        out[public_name(module), public_name(op)] += n
    return out


def _start_over() -> None:
    """In a forked child: the parent reports its own counts, and a thread that held the lock is not here to release it."""
    global _LOCK
    _LOCK = threading.Lock()
    _COUNTS.clear()


os.register_at_fork(after_in_child=_start_over)
# After a normal end, ``sys.exit`` or an unhandled exception. A killed process has reported the pairs, not the totals.
atexit.register(lambda: _report(public_degradation_counts()))


def _report_line(line: bytes) -> tuple[tuple[int, str, str], int] | None:
    try:
        pid, module, op, n = json.loads(line)
        return (int(pid), public_name(module), public_name(op)), max(1, int(n))
    except (ValueError, TypeError, AttributeError):
        return None


def read_report(path: Path) -> dict[tuple[str, str], int]:
    """The counters of every process that wrote to ``path``. A torn or foreign line is ignored."""
    try:
        with path.open("rb") as stream:
            raw = stream.read(_MAX_REPORT_BYTES)
    except OSError:
        return {}
    last: dict[tuple[int, str, str], int] = dict(filter(None, map(_report_line, raw.splitlines())))
    out: Counter[tuple[str, str]] = Counter()
    for (_pid, module, op), n in last.items():
        out[module, op] += n
    return dict(out)


def note_degraded(module: str, op: str, exc: BaseException | None = None, *, level: int = logging.DEBUG) -> None:
    """Count and log one best-effort fallback of ``op`` in ``module`` (pass ``__name__``)."""
    key = (_short_module(module), str(op))
    with _LOCK:
        first = key not in _COUNTS and len(_COUNTS) < _MAX_KEYS
        if first or key in _COUNTS:
            _COUNTS[key] += 1
    if first:
        _report({(public_name(key[0]), public_name(key[1])): 1})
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


__all__ = [
    "REPORT_ENV",
    "degradation_counts",
    "note_degraded",
    "public_degradation_counts",
    "public_name",
    "read_report",
    "reset_degradations",
    "warn_degraded",
]
