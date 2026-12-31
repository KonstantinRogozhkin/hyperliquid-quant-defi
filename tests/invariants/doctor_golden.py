"""Shared harness for the Doctor golden snapshots (``test_doctor_golden.py``).

A scenario is one call of ``hl_quant.diagnostics.doctor.evaluate_system_invariants``: its tagged arguments,
the ``HL_*`` environment, a fixed ``now_ms`` and every file under ``data_root`` before the call. INV-09 reads
the *modification time* of ``hl_mm_calibration/calibration.json``, so every file gets ``now_ms`` minus
``file_age_min`` (default 0) as its mtime.

The entrypoint is resolved at replay time, so the snapshots hold for the monolith and for whatever package
replaces it. Results are compared as JSON in the original key order, numbers within the tolerance of
``carry_golden.first_mismatch`` (Linux and macOS libm differ in the last ulp).

Scenarios come from the regular test suite (``doctor_golden_record.py``: record, then a greedy pick by executed
lines and by ``(invariant, status)``) plus a few hand-written ``edge_*`` ones for branches no test reaches.
"""

from __future__ import annotations

import importlib
import json
import os
from pathlib import Path
from typing import Any

from tests.invariants.analytics_golden import decode
from tests.invariants.carry_golden import ROOT_TOKEN, SECRET_ENV_RE, FrozenEnv, materialize_files, to_jsonable

GOLDEN_DIR = Path(__file__).resolve().parents[1] / "fixtures" / "doctor_golden"
INPUTS_DIR = GOLDEN_DIR / "inputs"

DOCTOR_CALL = "evaluate_system_invariants"
GATES_CALL = "build_gates_diagnostics_payload"
ATTRIBUTION_CALL = "build_autopilot_attribution_payload"
# The gates and attribution scenarios live with the other telemetry payloads
# (``test_telemetry_diagnostics_golden.py``); the record / mutate tools replay all three through this harness.
MODULES: dict[str, str] = {
    DOCTOR_CALL: "hl_quant.diagnostics.doctor",
    GATES_CALL: "hl_quant.diagnostics.telemetry.gates",
    ATTRIBUTION_CALL: "hl_quant.diagnostics.telemetry.attribution",
}


def scenario_names() -> list[str]:
    return sorted(p.stem for p in INPUTS_DIR.glob("*.json"))


def load_scenario(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    assert isinstance(data, dict), f"{path.name}: scenario root must be an object"
    assert data.get("call") in MODULES, f"{path.name}: unknown entrypoint {data.get('call')!r}"
    assert isinstance(data.get("now_ms"), int) and data["now_ms"] > 0, f"{path.name}: now_ms required"
    leaked = sorted(k for k in data.get("env", {}) if SECRET_ENV_RE.search(k))
    assert not leaked, f"{path.name}: credential-like env vars in scenario: {leaked}"
    return data


def call_scenario(scenario: dict[str, Any], root: Path) -> Any:
    """Materialize the inputs under ``root`` and run the entrypoint at the frozen time."""
    root.mkdir(parents=True, exist_ok=True)
    materialize_files(root, scenario["files"])
    ages = scenario.get("file_age_min", {})
    for rel in scenario["files"]:
        stamp = int(scenario["now_ms"]) / 1000.0 - float(ages.get(rel, 0.0)) * 60.0
        os.utime(root / rel, (stamp, stamp))
    fn = getattr(importlib.import_module(MODULES[scenario["call"]]), scenario["call"])
    kwargs = {k: decode(v, root) for k, v in scenario.get("kwargs", {}).items()}
    env = {k: v.replace(ROOT_TOKEN, str(root)) for k, v in scenario.get("env", {}).items()}
    with FrozenEnv(int(scenario["now_ms"]), env):
        return fn(root, **kwargs)


def render_scenario(scenario: dict[str, Any], root: Path) -> str:
    """Key order is part of the snapshot (no ``sort_keys``); an exception of the entrypoint is a result too."""
    try:
        doc = {"result": to_jsonable(call_scenario(scenario, root))}
    except Exception as exc:  # noqa: BLE001 - only the checks are guarded: which error of their inputs escapes is behaviour
        doc = {"raised": f"{type(exc).__name__}: {exc}"}
    return (json.dumps(doc, indent=1, ensure_ascii=False) + "\n").replace(str(root), ROOT_TOKEN)
