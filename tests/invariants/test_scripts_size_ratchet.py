"""Ratchet: Python CLI scripts under ``scripts/`` stay thin and may only shrink.

``scripts/`` holds CLI entrypoints (argument parsing, then a call into ``hl_quant``); business logic belongs
in ``src/hl_quant`` (for runners, ``hl_quant.apps.<name>``) where it can be reused and tested. The scripts
are frozen by ``tests/fixtures/scripts_lines_baseline.json`` (path -> line count):

1. A script in the baseline may not grow above its line count. Move the new logic into ``src/hl_quant``
   and call it from the script. Shrinking is always allowed.
2. A script that is not in the baseline (a new one) must stay within ``NEW_SCRIPT_MAX_LINES``. New scripts
   never enter the baseline, so this cap stays their limit.
3. The baseline stays tight: a removed script must leave it and a shrunk script lowers its limit.
   Tighten it (it never loosens: no new scripts, no higher limits) with::

       SCRIPTS_RATCHET_UPDATE=1 .venv/bin/pytest -q -n 0 tests/invariants/test_scripts_size_ratchet.py
"""

from __future__ import annotations

import json
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_ROOT = REPO_ROOT / "scripts"
BASELINE_PATH = REPO_ROOT / "tests" / "fixtures" / "scripts_lines_baseline.json"
NEW_SCRIPT_MAX_LINES = 300
UPDATE = os.environ.get("SCRIPTS_RATCHET_UPDATE", "").strip() == "1"
_UPDATE_CMD = "SCRIPTS_RATCHET_UPDATE=1 .venv/bin/pytest -q -n 0 tests/invariants/test_scripts_size_ratchet.py"


def _line_count(path: Path) -> int:
    # Same measure as the root ratchet and the v2 line budget.
    return len(path.read_text(encoding="utf-8").splitlines())


def _current() -> dict[str, int]:
    return {p.relative_to(REPO_ROOT).as_posix(): _line_count(p) for p in sorted(SCRIPTS_ROOT.rglob("*.py"))}


def _load_baseline() -> dict[str, int]:
    data = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))
    assert isinstance(data, dict) and all(isinstance(v, int) for v in data.values()), "baseline must map path -> int"
    return data


def tightened(baseline: dict[str, int], current: dict[str, int]) -> dict[str, int]:
    """Baseline after a tightening pass: drop removed scripts, lower limits; never add or raise."""
    return {path: min(limit, current[path]) for path, limit in sorted(baseline.items()) if path in current}


def _baseline() -> dict[str, int]:
    baseline = _load_baseline()
    if UPDATE:
        new = tightened(baseline, _current())
        if new != baseline:
            BASELINE_PATH.write_text(json.dumps(new, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        return new
    return baseline


def test_scripts_do_not_grow() -> None:
    baseline = _baseline()
    grown = {path: (baseline[path], n) for path, n in _current().items() if path in baseline and n > baseline[path]}
    assert not grown, (
        "Script(s) under scripts/ grew above their ratchet baseline:\n"
        + "\n".join(f"  {path}: {n} lines > limit {limit} (+{n - limit})" for path, (limit, n) in sorted(grown.items()))
        + "\nScripts are thin CLIs: put the new logic in src/hl_quant (runners: hl_quant.apps.<name>) and call it "
        "from the script. Never raise a limit in tests/fixtures/scripts_lines_baseline.json."
    )


def test_new_scripts_stay_thin() -> None:
    baseline = _baseline()
    fat = {path: n for path, n in _current().items() if path not in baseline and n > NEW_SCRIPT_MAX_LINES}
    assert not fat, (
        f"New script(s) under scripts/ exceed {NEW_SCRIPT_MAX_LINES} lines:\n"
        + "\n".join(f"  {path}: {n} lines" for path, n in sorted(fat.items()))
        + "\nKeep the script to argument parsing plus a call into src/hl_quant (runners: hl_quant.apps.<name>). "
        "Never add a script to tests/fixtures/scripts_lines_baseline.json by hand."
    )


def test_baseline_is_tight() -> None:
    baseline = _baseline()
    current = _current()
    expected = tightened(baseline, current)
    loose = sorted(
        f"{path}: {limit} -> {expected[path]}" if path in expected else f"{path}: removed"
        for path, limit in baseline.items()
        if expected.get(path) != limit
    )
    assert not loose, "Scripts shrank or were removed; tighten the ratchet baseline:\n  " + "\n  ".join(loose) + f"\nRun: {_UPDATE_CMD}"


def test_moved_runners_stay_thin() -> None:
    """The four runners whose logic moved to ``hl_quant.apps`` keep a thin-CLI budget of their own."""
    baseline = _load_baseline()
    for path in (
        "scripts/analytics/run_hl_testnet_executor.py",
        "scripts/ops/run_hl_low_latency_runner.py",
        "scripts/analytics/run_hl_mm_paper_tick.py",
        "scripts/analytics/run_hl_mm_calibration.py",
    ):
        assert baseline[path] <= NEW_SCRIPT_MAX_LINES, f"{path}: baseline {baseline[path]} > {NEW_SCRIPT_MAX_LINES}"


def test_tightening_never_loosens() -> None:
    baseline = {"scripts/a.py": 10, "scripts/b.py": 20, "scripts/gone.py": 5}
    current = {"scripts/a.py": 12, "scripts/b.py": 15, "scripts/new.py": 1}
    assert tightened(baseline, current) == {"scripts/a.py": 10, "scripts/b.py": 15}
