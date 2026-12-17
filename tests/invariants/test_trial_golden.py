"""Golden of the forward-trial readers and statistics, recorded before the trial moved into the portfolios.

``tests/fixtures/forward_trial_golden`` holds a trial summary of a few days of synthetic history
(``trial_golden.py``) and what ``trial_scoreboard``, ``/overview.autopilot_trial`` and ``/portfolios.trial``
served from it, plus the bootstrap statistics on 40 completed days. Recorder: ``trial_golden_record.py``.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from hl_quant.api.app import create_app
from hl_quant.autopilot.trial import paired_comparison, score_trial
from hl_quant.autopilot.trial_view import trial_scoreboard
from hl_quant.common.io import read_json_safe, write_json_atomic
from tests.invariants.trial_golden import FIXTURE_DIR, paired_profiles, score_inputs

GOLDEN = json.loads((FIXTURE_DIR / "golden.json").read_text(encoding="utf-8"))
SUMMARY = read_json_safe(FIXTURE_DIR / "summary.json")


def assert_close(actual: Any, expected: Any, path: str = "$") -> None:
    """Equal up to the last ulp (Linux CI and macOS differ there), dict keys in any order."""
    if isinstance(expected, dict):
        assert isinstance(actual, dict) and set(actual) == set(expected), path
        for key, value in expected.items():
            assert_close(actual[key], value, f"{path}.{key}")
    elif isinstance(expected, list):
        assert isinstance(actual, list) and len(actual) == len(expected), path
        for i, (a, e) in enumerate(zip(actual, expected, strict=True)):
            assert_close(a, e, f"{path}[{i}]")
    elif isinstance(expected, float) and not isinstance(expected, bool):
        assert isinstance(actual, (int, float)) and math.isclose(actual, expected, rel_tol=1e-9, abs_tol=1e-9), path
    else:
        assert actual == expected, path


def install_summary(data_root: Path, summary: dict[str, Any]) -> None:
    write_json_atomic(data_root / "hl_autopilot/forward_trial/summary.json", summary)


def test_scoreboard_of_the_recorded_summary_is_unchanged() -> None:
    assert_close(trial_scoreboard(SUMMARY), GOLDEN["scoreboard"])


def test_overview_and_portfolios_serve_the_recorded_scoreboard(tmp_path: Path) -> None:
    install_summary(tmp_path, SUMMARY)
    client = TestClient(create_app(data_root=tmp_path, warmup=False))
    assert_close(client.get("/api/v1/overview").json()["autopilot_trial"], GOLDEN["overview_autopilot_trial"])
    assert_close(client.get("/api/v1/portfolios").json()["trial"], GOLDEN["portfolios_trial"])


def test_bootstrap_statistics_are_unchanged() -> None:
    assert_close([score_trial(excess, **kwargs) for excess, kwargs in score_inputs()], GOLDEN["score"])
    assert_close(paired_comparison(paired_profiles()), GOLDEN["paired"])
