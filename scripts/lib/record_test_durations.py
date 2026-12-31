"""Pytest plugin: record the CPU seconds of the slow test files for ``scripts/ops/ci_test_shard.py``.

Run it on the whole suite in one process when a part of CI has become clearly longer than the others::

    PYTHONPATH=. .venv/bin/pytest -q -n 0 -p scripts.lib.record_test_durations

CPU time, child processes included, not wall time: a test that waits for four sandboxes loads the runner like four
tests. Files under a second are left out, they all weigh the same. A run of some files updates only those.
"""

from __future__ import annotations

from collections.abc import Iterator
import json
from pathlib import Path
import resource

import pytest

from scripts.ops.ci_test_shard import DURATIONS, REPO_ROOT, read_durations

SLOW_FILE_S = 1.0
_seconds: dict[str, float] = {}


def _cpu_seconds() -> float:
    used = (resource.getrusage(who) for who in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN))
    return sum(u.ru_utime + u.ru_stime for u in used)


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_protocol(item: pytest.Item) -> Iterator[None]:
    started = _cpu_seconds()
    yield
    path = item.path.relative_to(REPO_ROOT).as_posix()
    _seconds[path] = _seconds.get(path, 0.0) + _cpu_seconds() - started


def merged(old: dict[str, float], seconds: dict[str, float]) -> dict[str, float]:
    """``old`` with the files of this run replaced; deleted files and quick ones drop out."""
    rows = {path: s for path, s in old.items() if path not in seconds and (REPO_ROOT / path).is_file()}
    rows |= {path: round(s, 1) for path, s in seconds.items() if s >= SLOW_FILE_S}
    return dict(sorted(rows.items()))


def pytest_sessionfinish() -> None:
    if _seconds:
        path = Path(DURATIONS)
        path.write_text(json.dumps(merged(read_durations(path), _seconds), indent=1) + "\n", encoding="utf-8")
