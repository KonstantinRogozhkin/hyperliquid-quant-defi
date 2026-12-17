"""Golden snapshots of the desk analytics (``hl_quant.hl_analytics_risk``) and ``/api/v1/analytics``.

Each scenario in ``tests/fixtures/analytics_golden/inputs/<name>.json`` is one call recorded from the
regular test suite (``build_desk_analytics_payload`` for every window, ``compute_series_performance``,
correlation / OLS, consolidated risk exposure, readiness & capacity, the row P&L-bridge / neutrality /
idle-cash helpers) plus ``api_v1_analytics`` replays of the richest payload inputs through
``GET /api/v1/analytics``. Together they execute ~90% of the module's lines. The result is rendered
with sorted keys and compared with ``tests/fixtures/analytics_golden/<name>.json``: byte-for-byte
first, then structurally with numbers within a 1e-9 relative tolerance (Linux and macOS libm differ
in the last ulp of ``exp``/``log``). A structural refactoring (e.g. splitting the module into a
package) must keep every snapshot identical. See ``analytics_golden.py`` for the harness and
``analytics_golden_record.py`` for the regeneration recipe.

Regenerate only for an intentional payload change::

    ANALYTICS_GOLDEN_UPDATE=1 .venv/bin/pytest -q -n 0 tests/invariants/test_analytics_golden.py
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from tests.invariants.analytics_golden import (
    API_CALL,
    ENTRYPOINTS,
    GOLDEN_DIR,
    INPUTS_DIR,
    first_mismatch,
    load_scenario,
    render_scenario,
    scenario_names,
)

UPDATE = os.environ.get("ANALYTICS_GOLDEN_UPDATE", "").strip() == "1"


def test_golden_scenarios_present() -> None:
    names = scenario_names()
    assert names, "no golden scenarios found"
    calls = {load_scenario(INPUTS_DIR / f"{n}.json")["call"] for n in names}
    expected = {*ENTRYPOINTS, API_CALL}
    assert calls == expected, f"entrypoints without a scenario: {sorted(expected - calls)}"
    windows = {
        load_scenario(INPUTS_DIR / f"{n}.json")["kwargs"].get("window") for n in names if n.startswith(API_CALL)
    }
    assert {"itd", "24h", "7d", "since_deploy"} <= windows
    for name in names:
        assert (GOLDEN_DIR / f"{name}.json").is_file() or UPDATE, f"missing golden output for {name}"


@pytest.mark.parametrize("name", scenario_names())
def test_analytics_golden(name: str, tmp_path: Path) -> None:
    scenario = load_scenario(INPUTS_DIR / f"{name}.json")
    actual = render_scenario(scenario, tmp_path / "root")
    golden_path = GOLDEN_DIR / f"{name}.json"
    if UPDATE:
        golden_path.write_text(actual, encoding="utf-8")
        return
    expected = golden_path.read_text(encoding="utf-8")
    if actual == expected:
        return
    mismatch = first_mismatch(json.loads(expected), json.loads(actual))
    assert mismatch is None, f"{name}: analytics output drifted from golden snapshot at {mismatch}"


def test_api_scenarios_are_served_ok() -> None:
    for name in scenario_names():
        if name.startswith(API_CALL):
            doc = json.loads((GOLDEN_DIR / f"{name}.json").read_text(encoding="utf-8"))
            assert doc["result"]["status_code"] == 200, name
            assert doc["result"]["json"]["leaderboard"], f"{name}: empty leaderboard"


@pytest.mark.parametrize("name", scenario_names()[:3])
def test_analytics_golden_is_deterministic(name: str, tmp_path: Path) -> None:
    scenario = load_scenario(INPUTS_DIR / f"{name}.json")
    first = render_scenario(scenario, tmp_path / "a")
    second = render_scenario(scenario, tmp_path / "b" / "c")
    assert first == second
    assert str(tmp_path) not in first
