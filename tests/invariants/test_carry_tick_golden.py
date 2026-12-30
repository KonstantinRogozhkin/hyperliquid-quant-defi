"""Golden snapshots of the paper ticks: carry (cex_dex, spot_perp, cross_dex, hip3), stat_arb, micro_alpha and MM queue.

Each scenario in ``tests/fixtures/carry_tick_golden/inputs/<call>__NN.json`` is one tick call
recorded from the regular test suite (see ``carry_golden_record.py``) and picked greedily for line
coverage of the tick function; ``<call>__mNN`` scenarios are mutations of recorded ones (clock,
exit-relevant position/config fields, quote funding) picked for exit-rule lines the recorded ones
miss (see ``carry_golden_mutate.py``). The return value and every file the tick leaves under the scenario
root are compared with ``tests/fixtures/carry_tick_golden/<call>__NN.txt``: byte-for-byte first,
then structurally with numbers within a 1e-9 relative tolerance, because Linux and macOS libm differ
in the last ulp of ``exp``/``log``. Dict keys are sorted (set-iteration order depends on
``PYTHONHASHSEED``). A structural refactoring of the carry lifecycle must keep every snapshot.

Regenerate only for an intentional behaviour change::

    CARRY_GOLDEN_UPDATE=1 .venv/bin/pytest -q -n 0 tests/invariants/test_carry_tick_golden.py
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from tests.invariants.carry_golden import (
    ENTRYPOINTS,
    GOLDEN_DIR,
    INPUTS_DIR,
    SECRET_VALUE_RE,
    first_mismatch,
    load_scenario,
    render_scenario,
    scenario_names,
)

UPDATE = os.environ.get("CARRY_GOLDEN_UPDATE", "").strip() == "1"


def test_golden_fixtures_hold_no_secrets() -> None:
    for path in sorted(GOLDEN_DIR.rglob("*")):
        if path.is_file():
            text = path.read_text(encoding="utf-8")
            assert not SECRET_VALUE_RE.search(text), f"{path.name}: secret-like value in golden fixture"
            assert "pytest-of-" not in text and "/Users/" not in text, f"{path.name}: host path in golden fixture"


def test_golden_scenarios_present() -> None:
    names = scenario_names()
    calls = {load_scenario(INPUTS_DIR / f"{n}.json")["call"] for n in names}
    assert calls == set(ENTRYPOINTS), f"ticks without a scenario: {sorted(set(ENTRYPOINTS) - calls)}"
    for name in names:
        assert (GOLDEN_DIR / f"{name}.txt").is_file() or UPDATE, f"missing golden output for {name}"


@pytest.mark.parametrize("name", scenario_names())
def test_carry_tick_golden(name: str, tmp_path: Path) -> None:
    scenario = load_scenario(INPUTS_DIR / f"{name}.json")
    actual = render_scenario(scenario, tmp_path / "root")
    golden_path = GOLDEN_DIR / f"{name}.txt"
    if UPDATE:
        golden_path.write_text(actual, encoding="utf-8")
        return
    expected = golden_path.read_text(encoding="utf-8")
    if actual != expected:
        mismatch = first_mismatch(json.loads(expected), json.loads(actual))
        assert mismatch is None, f"{name}: carry tick output drifted from golden snapshot at {mismatch}"


@pytest.mark.parametrize("call", sorted(ENTRYPOINTS))
def test_carry_tick_golden_is_deterministic(call: str, tmp_path: Path) -> None:
    name = next(n for n in scenario_names() if n.startswith(f"{call}__"))
    scenario = load_scenario(INPUTS_DIR / f"{name}.json")
    first = render_scenario(scenario, tmp_path / "a")
    second = render_scenario(scenario, tmp_path / "b" / "c")
    assert first == second
    assert str(tmp_path) not in first
