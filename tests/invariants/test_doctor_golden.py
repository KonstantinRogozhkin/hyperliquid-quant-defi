"""Golden snapshots of ``evaluate_system_invariants`` (INV-01..INV-12) in every reachable status.

Statuses: ``PASS``, ``WARN``, ``FAIL`` (warning or critical) and ``UNKNOWN`` (a PASS computed from a missing or
stale source; any check that raises is ``UNKNOWN`` too, see ``tests/test_diagnostics_broken_records.py``).
``test_every_reachable_status_is_covered`` pins which invariant can take which of them, so a new branch needs a scenario. Inputs and the regeneration recipe: ``tests/invariants/doctor_golden_record.py``.

Regenerate only for an intentional change of the Doctor::

    DOCTOR_GOLDEN_UPDATE=1 .venv/bin/pytest -q -n 0 tests/invariants/test_doctor_golden.py
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from tests.invariants.carry_golden import first_mismatch, without_negative_zero
from tests.invariants.doctor_golden import GOLDEN_DIR, INPUTS_DIR, load_scenario, render_scenario, scenario_names

UPDATE = os.environ.get("DOCTOR_GOLDEN_UPDATE", "").strip() == "1"

_COMMON = {("PASS", "ok"), ("UNKNOWN", "warning")}
_FAIL_CRITICAL = ("FAIL", "critical")
_FAIL_WARNING = ("FAIL", "warning")
_WARN = ("WARN", "warning")
REACHABLE: dict[str, set[tuple[str, str]]] = {
    "INV-01": {*_COMMON, _FAIL_CRITICAL},
    "INV-02": {*_COMMON, _WARN, _FAIL_CRITICAL},
    "INV-03": {*_COMMON, _FAIL_CRITICAL},
    "INV-04": {*_COMMON, _FAIL_WARNING},
    "INV-05": {*_COMMON, _FAIL_CRITICAL},
    "INV-06": {*_COMMON, _WARN, _FAIL_CRITICAL},
    "INV-07": {*_COMMON, _FAIL_WARNING, _FAIL_CRITICAL},
    "INV-08": {*_COMMON, _FAIL_CRITICAL},
    "INV-09": {("PASS", "ok"), _FAIL_WARNING},
    "INV-10": {("PASS", "ok"), _FAIL_WARNING},
    "INV-11": {*_COMMON, _WARN},
    "INV-12": {*_COMMON, _WARN, _FAIL_CRITICAL},
}


@pytest.mark.parametrize("name", scenario_names())
def test_doctor_golden(name: str, tmp_path: Path) -> None:
    scenario = load_scenario(INPUTS_DIR / f"{name}.json")
    actual = render_scenario(scenario, tmp_path / "data")
    golden_path = GOLDEN_DIR / f"{name}.json"
    if UPDATE:
        golden_path.write_text(actual, encoding="utf-8")
        return
    expected = golden_path.read_text(encoding="utf-8")
    if actual != expected:
        mismatch = first_mismatch(json.loads(without_negative_zero(expected)), json.loads(without_negative_zero(actual)))
        assert mismatch is None, f"{name}: Doctor drifted from its golden snapshot at {mismatch}"


def test_every_reachable_status_is_covered() -> None:
    seen: dict[str, set[tuple[str, str]]] = {}
    for name in scenario_names():
        doc = json.loads((GOLDEN_DIR / f"{name}.json").read_text(encoding="utf-8"))
        if "raised" in doc:
            continue
        invariants = doc["result"]["__tuple__"][0]
        assert [inv["id"] for inv in invariants] == list(REACHABLE), f"{name}: order of the invariants changed"
        for inv in invariants:
            seen.setdefault(inv["id"], set()).add((inv["status"], inv["severity"]))
    assert seen == REACHABLE
