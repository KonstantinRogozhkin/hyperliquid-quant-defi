"""Golden snapshots of the payback report (``/api/v1/payback``, the Telegram digest) and the reserve-yield helpers.

The scenarios (``payback_golden.py``) are a hand-written fund with every book on disk, the same fund with missing,
broken or older files, an empty data root, and calls recorded from the regular test suite. Together they execute over
99% of the lines of the payload builder. Each result is compared with ``tests/fixtures/payback_golden/<name>.json``,
key order included: byte for byte first, then structurally with numbers within a 1e-9 relative tolerance (Linux and
macOS libm differ in the last ulp of ``exp``/``log``). A structural refactoring must keep every snapshot identical.

Regenerate only for an intentional payload change::

    PAYBACK_GOLDEN_UPDATE=1 .venv/bin/pytest -q -n 0 tests/invariants/test_payback_golden.py
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest

from tests.invariants.carry_golden import SECRET_VALUE_RE
from tests.invariants.payback_golden import (
    ENTRYPOINTS,
    GOLDEN_DIR,
    INPUTS_DIR,
    PAYLOAD_CALL,
    first_mismatch,
    render_scenario,
    scenarios,
)

UPDATE = os.environ.get("PAYBACK_GOLDEN_UPDATE", "").strip() == "1"
SCENARIOS = scenarios()


def _golden(name: str) -> dict[str, Any]:
    return json.loads((GOLDEN_DIR / f"{name}.json").read_text(encoding="utf-8"))


def test_every_entrypoint_and_snapshot_is_covered() -> None:
    assert {s["call"] for s in SCENARIOS.values()} == set(ENTRYPOINTS)
    if not UPDATE:
        assert {p.stem for p in GOLDEN_DIR.glob("*.json")} == set(SCENARIOS), "snapshots and scenarios differ"
    for path in INPUTS_DIR.glob("*.json"):
        assert not SECRET_VALUE_RE.search(path.read_text(encoding="utf-8")), f"{path.name}: secret-like value"


@pytest.mark.parametrize("name", list(SCENARIOS))
def test_payback_golden(name: str, tmp_path: Path) -> None:
    actual = render_scenario(SCENARIOS[name], tmp_path / "root")
    golden_path = GOLDEN_DIR / f"{name}.json"
    if UPDATE:
        golden_path.write_text(actual, encoding="utf-8")
        return
    expected = golden_path.read_text(encoding="utf-8")
    if actual == expected:
        return
    mismatch = first_mismatch(json.loads(expected), json.loads(actual))
    assert mismatch is None, f"{name}: payback output drifted from golden snapshot at {mismatch}"


@pytest.mark.parametrize("name", ["synthetic_regular_fund", "synthetic_regular_fund_from_disk"])
def test_payback_golden_is_deterministic(name: str, tmp_path: Path) -> None:
    first = render_scenario(SCENARIOS[name], tmp_path / "a")
    assert first == render_scenario(SCENARIOS[name], tmp_path / "b" / "c")
    assert str(tmp_path) not in first


def test_regular_fund_snapshot_shows_every_section() -> None:
    """The snapshot of the whole fund is worth nothing if a section of it went missing when it was recorded."""
    payload = _golden("synthetic_regular_fund")["result"]
    assert SCENARIOS["synthetic_regular_fund"]["call"] == PAYLOAD_CALL
    assert len(payload["strategies"]) == 9
    assert {row["strategy_id"] for row in payload["open_positions"]} == {row["strategy_id"] for row in payload["strategies"]}
    assert {"spread", "leg", "reserve", "cta"} <= {row["category"] for row in payload["fund_positions"]}
    assert all(payload[key] for key in ("churn_detectors", "closed_summary", "recent_closed_deals", "boros_locks"))
    assert len(payload["go_live_gate"]["criteria"]) == 9
