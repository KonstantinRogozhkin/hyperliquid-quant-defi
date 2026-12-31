"""A rollback past the ``state_format`` field and the way back: two ticks in a row with the code swapped in between.

``BASE`` is a commit from before the field. Its code must read files that have it, and the current code must read
its files, with the same second tick as when one version runs both. CI checks out two commits and skips this module;
run it locally (it needs the history of ``main``)::

    .venv/bin/pytest -q -n 0 tests/invariants/test_state_format_rollback.py

Delete it with ``state_format_compat.py`` once a rollback to ``BASE`` is out of the question.
"""

from __future__ import annotations

import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
from typing import Any

import pytest

from tests.invariants.carry_golden import without_state_format
from tests.invariants.state_format_compat import next_tick, recorded_ticks

BASE = "4356412b"
REPO = Path(__file__).resolve().parents[2]
PER_CALL = 3

pytestmark = pytest.mark.skipif(
    subprocess.run(["git", "cat-file", "-e", f"{BASE}^{{tree}}"], cwd=REPO, capture_output=True).returncode != 0,
    reason=f"{BASE} is not in this checkout",
)


def _scenarios() -> dict[str, dict[str, Any]]:
    """A few recorded ticks of every kind, those that continue from an own state first."""
    by_call: dict[str, list[str]] = {}
    ticks = recorded_ticks()
    for name, scenario in sorted(ticks.items(), key=lambda kv: (not any("state.json" in f for f in kv[1]["files"]), kv[0])):
        by_call.setdefault(scenario["call"], []).append(name)
    return {name: ticks[name] for names in by_call.values() for name in names[:PER_CALL]}


@pytest.fixture(scope="module")
def run(tmp_path_factory: pytest.TempPathFactory) -> Any:
    tmp = tmp_path_factory.mktemp("rollback")
    archive = subprocess.run(["git", "archive", BASE, "src", "config"], cwd=REPO, capture_output=True, check=True).stdout
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        tar.extractall(tmp / "old", filter="data")

    def _run(code: str, scenarios: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
        home = tmp / "old" if code == "old" else REPO
        source, target = tmp / "in.json", tmp / "out.json"
        source.write_text(json.dumps(scenarios), encoding="utf-8")
        env = {k: v for k, v in os.environ.items() if not k.startswith("HL_")}
        env |= {"PYTHONPATH": f"{home / 'src'}{os.pathsep}{REPO}", "HL_DISABLE_DOTENV": "1", "PYTHONHASHSEED": "0"}
        cmd = [sys.executable, "-m", "tests.invariants.state_format_compat", str(source), str(target)]
        done = subprocess.run(cmd, cwd=home, env=env, capture_output=True, text=True, timeout=240)
        assert done.returncode == 0, done.stderr[-2000:]
        return json.loads(target.read_text(encoding="utf-8"))

    return _run


def _own_states(outcome: dict[str, Any]) -> list[dict[str, Any]]:
    return [json.loads(c["__text__"]) for f, c in outcome["files"].items() if f.endswith("/state.json")]


def _plain(value: Any) -> Any:
    """Without what ``BASE`` does not know: the field, which it carries along, the ledger of the Yield Stack lots and
    ``risk_telemetry.stale_books``.

    The ledger and the mark are for display only: old code drops them, and the current code rebuilds the ledger from
    the archive and the mark from the books on every tick.
    """
    if isinstance(value, dict):
        lots = {"yield_stack"} if {"as_of_ms", "sleeves"} <= set(value) else set()
        return {k: _plain(v) for k, v in without_state_format(value).items() if k not in lots | {"stale_books"}}
    return [_plain(v) for v in value] if isinstance(value, list) else value


def _comparable(outcome: dict[str, Any]) -> Any:
    return _plain(json.loads(outcome["text"])) if outcome["files"] else outcome["text"]  # no files: the tick raised


def test_the_next_tick_is_the_same_after_a_rollback_and_after_the_way_back(run: Any) -> None:
    scenarios = _scenarios()
    first = {code: run(code, scenarios) for code in ("old", "new")}
    for name in scenarios:
        assert _comparable(first["new"][name]) == _comparable(first["old"][name]), name
        assert not any("state_format" in s for s in _own_states(first["old"][name])), name
    written = [name for name in scenarios if any("state_format" in s for s in _own_states(first["new"][name]))]
    assert len(written) >= 5 * PER_CALL  # the comparison below is about files that do have the field
    then = {code: {n: next_tick(scenarios[n], first[code][n]["files"]) for n in scenarios} for code in first}
    expected = run("old", then["old"])
    for reader, writer in (("old", "new"), ("new", "old"), ("new", "new")):
        actual = run(reader, then[writer])
        for name in scenarios:
            assert _comparable(actual[name]) == _comparable(expected[name]), f"{name}: {writer} wrote, {reader} read"
