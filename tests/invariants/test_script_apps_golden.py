"""Golden snapshots of the heavy CLI scripts (testnet executor, low-latency runner, MM paper tick, MM
calibration, micro-alpha paper tick), pinned before their logic moved into ``src/hl_quant/apps/``.

Every scenario in ``script_apps_golden.SCENARIOS`` runs the real CLI offline (see that module for
which seams are faked) and is compared with ``tests/fixtures/script_apps_golden/<name>.json``:
byte-for-byte first, then structurally with numbers within a 1e-9 relative tolerance (Linux and
macOS libm differ in the last ulp). A pure refactoring of these scripts must keep every snapshot.

Regenerate only for an intentional behaviour change::

    SCRIPT_APPS_GOLDEN_UPDATE=1 .venv/bin/pytest -q -n 0 tests/invariants/test_script_apps_golden.py
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from tests.invariants.script_apps_golden import GOLDEN_DIR, SCENARIOS, SCRIPTS, SECRET_VALUE_RE, compare, run_scenario

UPDATE = os.environ.get("SCRIPT_APPS_GOLDEN_UPDATE", "").strip() == "1"


def test_every_script_has_scenarios_and_goldens() -> None:
    covered = {name.split("__", 1)[0] for name in SCENARIOS}
    assert covered == set(SCRIPTS)
    stale = sorted(p.stem for p in GOLDEN_DIR.glob("*.json") if p.stem not in SCENARIOS)
    assert not stale, f"golden files without a scenario: {stale}"
    if not UPDATE:
        missing = sorted(n for n in SCENARIOS if not (GOLDEN_DIR / f"{n}.json").is_file())
        assert not missing, f"scenarios without a golden file: {missing}"


def test_golden_fixtures_hold_no_secrets_or_host_paths() -> None:
    for path in sorted(GOLDEN_DIR.glob("*.json")):
        text = path.read_text(encoding="utf-8")
        assert not SECRET_VALUE_RE.search(text), f"{path.name}: secret-like value in golden fixture"
        assert "pytest-of-" not in text and "/Users/" not in text and "/home/" not in text, f"{path.name}: host path"


@pytest.mark.parametrize("name", sorted(SCENARIOS))
def test_script_golden(name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    actual = run_scenario(name, tmp_path / "root", monkeypatch)
    golden_path = GOLDEN_DIR / f"{name}.json"
    if UPDATE:
        golden_path.parent.mkdir(parents=True, exist_ok=True)
        golden_path.write_text(actual, encoding="utf-8")
        return
    mismatch = compare(golden_path.read_text(encoding="utf-8"), actual)
    assert mismatch is None, f"{name}: script output drifted from golden snapshot at {mismatch}"


@pytest.mark.parametrize("name", sorted(SCENARIOS))
def test_script_golden_is_deterministic(name: str, tmp_path: Path) -> None:
    with pytest.MonkeyPatch.context() as mp:
        first = run_scenario(name, tmp_path / "a", mp)
    with pytest.MonkeyPatch.context() as mp:
        second = run_scenario(name, tmp_path / "b" / "c", mp)
    assert compare(first, second) is None
    assert str(tmp_path) not in first
