"""Run recorded ticks and hand their files over, under whichever ``hl_quant`` is on the path.

``test_state_format_rollback.py`` chains two ticks and swaps the code between them. It needs only modules that also
exist in the code from before the ``state_format`` field. The network is blocked: ``conftest.py`` guards only pytest::

    PYTHONPATH=<old>/src:. .venv/bin/python -m tests.invariants.state_format_compat <scenarios.json> <out.json>
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
from typing import Any

from tests.invariants import carry_golden, test_autopilot_golden as fund_golden
from tests.invariants.carry_golden_select import _block_network

HOUR_MS = 3_600_000


def recorded_ticks() -> dict[str, dict[str, Any]]:
    """Every recorded tick of the fund and of a book that commits through ``paper_ledger``."""
    out: dict[str, dict[str, Any]] = {}
    for harness in (carry_golden, fund_golden):
        for path in sorted(harness.INPUTS_DIR.glob("run_*_tick__*.json")):
            if not path.stem.startswith("run_mm_"):  # the market maker keeps no ``state.json``
                out[path.stem] = json.loads(path.read_text(encoding="utf-8"))
    return out


def next_tick(scenario: dict[str, Any], files: dict[str, Any]) -> dict[str, Any]:
    """The same call four hours later on the files the first one left."""
    now = int(scenario["now_ms"]) + 4 * HOUR_MS
    kwargs = {**scenario["kwargs"], "now_ms": now} if "now_ms" in scenario["kwargs"] else scenario["kwargs"]
    return {**scenario, "now_ms": now, "kwargs": kwargs, "files": files}


def run_all(scenarios: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Result and files of every tick; an error is a result too."""
    out: dict[str, dict[str, Any]] = {}
    for name, scenario in scenarios.items():
        harness = fund_golden if scenario["call"] == "run_autopilot_tick" else carry_golden
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve() / "root"
            try:
                text = harness.render_scenario(scenario, root)
            except Exception as exc:  # noqa: BLE001 - compared between the two versions
                out[name] = {"text": f"{type(exc).__name__}: {exc}".replace(str(root), "<ROOT>"), "files": {}}
                continue
            out[name] = {"text": text, "files": carry_golden.capture_files(root)}
    return out


if __name__ == "__main__":
    _block_network()
    source, target = map(Path, sys.argv[1:3])
    target.write_text(json.dumps(run_all(json.loads(source.read_text(encoding="utf-8")))), encoding="utf-8")
