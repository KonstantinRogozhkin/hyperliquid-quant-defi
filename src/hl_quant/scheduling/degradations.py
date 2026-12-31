"""What the worker keeps of the best-effort fallbacks (``common.degradation``) of its jobs.

A job that reads nothing from a dead source still exits with 0 and rewrites its artifact, so the exit code, the
schedule and the file age all look healthy. The status entry of the job (``hl_worker_status.json``) therefore has a
small table, ``degradations``, one row per ``(module, op)``: how often it fell back in total and since when it does
so in every run. ``telemetry.collectors.worker`` exports it.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
import os
from pathlib import Path
import tempfile
from typing import Any

from hl_quant.common.degradation import read_report

Pair = tuple[str, str]

# Rows per job. With 48 jobs a metric family stays below ``telemetry.core.MAX_SERIES_PER_FAMILY``.
MAX_ROWS = 20
OTHER: Pair = ("other", "other")


def new_report_file() -> str | None:
    """An empty private file for one job process, or ``None`` when the disk refuses it: the job runs anyway."""
    try:
        fd, path = tempfile.mkstemp(prefix="hl-degraded-")
    except OSError:
        return None
    os.close(fd)
    return path


def take_report(path: str | None) -> dict[Pair, int]:
    """Read the report of a finished job process and remove the file."""
    if path is None:
        return {}
    try:
        return read_report(Path(path))
    finally:
        Path(path).unlink(missing_ok=True)


def _limited(found: Mapping[Pair, int], order: Iterable[Pair]) -> dict[Pair, int]:
    """``found`` cut to ``MAX_ROWS``: the first pairs of ``order`` by name, the sum of the rest as ``OTHER``."""
    counts = {pair: found[pair] for pair in list(order)[: MAX_ROWS - 1]}
    if rest := sum(found.values()) - sum(counts.values()):
        counts[OTHER] = counts.get(OTHER, 0) + rest
    return counts


def own_degradation_rows(counts: Mapping[Pair, int]) -> list[dict[str, Any]]:
    """Totals of the worker process itself (its watchers) since it started; it has no runs, so no series."""
    return [{"module": m, "op": op, "total": n} for (m, op), n in _limited(counts, counts).items()]


def degradation_rows(raw: Any) -> list[dict[str, Any]]:
    """The valid rows of a table read back from the status file (absent in files of older builds)."""
    rows = raw if isinstance(raw, list) else []
    return [r for r in rows if isinstance(r, dict) and r.get("module") and r.get("op") and isinstance(r.get("total"), int)]


def merge_degradations(raw: Any, found: Mapping[Pair, int], *, at_utc: str, healthy: bool) -> list[dict[str, Any]]:
    """The job's table after a run that finished at ``at_utc`` and reported ``found``.

    ``since_utc`` is the first run of an unbroken series. A healthy run without the pair ends it. A failed run does
    not: it may never have got to that read.
    """
    known: dict[Pair, dict[str, Any]] = {(str(r["module"]), str(r["op"])): r for r in degradation_rows(raw)}
    rows: list[dict[str, Any]] = []
    # Pairs already in the table keep their row, so the same ones do not take turns in ``other``.
    for pair, count in _limited(found, sorted(found, key=lambda p: (p not in known, -found[p], p))).items():
        prev = known.pop(pair, {})
        rows.append(
            {
                "module": pair[0],
                "op": pair[1],
                "total": int(prev.get("total", 0)) + count,
                "last_count": count,
                "since_utc": prev.get("since_utc") or at_utc,
                "last_utc": at_utc,
            }
        )
    rows += [{**row, "last_count": 0, "since_utc": None} if healthy else row for row in known.values()]
    rows.sort(key=lambda r: str(r.get("last_utc") or ""), reverse=True)
    return rows[:MAX_ROWS]


__all__ = [
    "MAX_ROWS",
    "OTHER",
    "degradation_rows",
    "merge_degradations",
    "new_report_file",
    "own_degradation_rows",
    "take_report",
]
