"""Shared harness for the payback golden snapshots (``test_payback_golden.py``).

A scenario is one call of a public ``hl_quant.hl_payback`` entrypoint: its tagged arguments, the
``HL_*`` environment, a fixed ``now_ms`` and every file under the data root before the call. Entrypoints
are resolved on ``hl_quant.hl_payback`` at replay time, so the snapshots hold for the module and for any
re-export facade that replaces it. A ``build_payback_payload`` scenario also renders the Telegram digest of
the payload; the other calls also render their arguments after the call (``apply_idle_cash_reserve_sweep_to_state``
writes into the state it is given).

Unlike the analytics snapshots, keys are **not** sorted: their order is part of the ``/api/v1/payback`` payload.

Scenarios come from two places: ``payback_golden_synthetic.py`` (an empty root, a whole fund with closed deals and
reserves, missing and broken files) and calls recorded from the regular test suite (``inputs/*.json``), picked for
line coverage by ``payback_golden_tool.py``; see that module for the recipe and for the old-vs-new comparison.
"""

from __future__ import annotations

from datetime import datetime
import importlib
import json
from pathlib import Path
from typing import Any

from tests.invariants.analytics_golden import decode as _decode, encode as _encode
from tests.invariants.carry_golden import (
    ROOT_TOKEN,
    SECRET_ENV_RE,
    FrozenEnv,
    first_mismatch,
    materialize_files,
    to_jsonable,
)
from tests.invariants.payback_golden_synthetic import scenarios as synthetic_scenarios

GOLDEN_DIR = Path(__file__).resolve().parents[1] / "fixtures" / "payback_golden"
INPUTS_DIR = GOLDEN_DIR / "inputs"
MODULE = "hl_quant.hl_payback"
PAYLOAD_CALL = "build_payback_payload"
_LAZY_READER = "hl_quant.hl_portfolio_dashboard"

ENTRYPOINTS: tuple[str, ...] = (
    PAYLOAD_CALL,
    "_build_go_live_gate",
    "accrue_idle_cash_reserve_yield",
    "apply_idle_cash_reserve_sweep_to_state",
    "resolve_live_reserve_benchmark_apr",
    "compute_tier0_lending_apr_from_snapshots",
    "reserve_yield_blocked",
    "compute_carry_net_roe_apr",
    "evaluate_carry_survival_ev",
)

__all__ = [
    "ENTRYPOINTS",
    "GOLDEN_DIR",
    "INPUTS_DIR",
    "MODULE",
    "PAYLOAD_CALL",
    "decode",
    "encode",
    "first_mismatch",
    "render_scenario",
    "scenarios",
]


def encode(value: Any, root: Path | None = None) -> Any:
    return {"__dt__": value.isoformat()} if type(value) is datetime else _encode(value, root)


def decode(value: Any, root: Path | None = None) -> Any:
    if isinstance(value, dict) and set(value) == {"__dt__"}:
        return datetime.fromisoformat(value["__dt__"])
    return _decode(value, root)


def render_scenario(scenario: dict[str, Any], root: Path) -> str:
    """Materialize inputs under ``root``, run the entrypoint and serialize its result in key order."""
    root.mkdir(parents=True, exist_ok=True)
    materialize_files(root, scenario["files"])
    args = [decode(a, root) for a in scenario["args"]]
    kwargs = {k: decode(v, root) for k, v in scenario["kwargs"].items()}
    env = {k: v.replace(ROOT_TOKEN, str(root)) for k, v in scenario.get("env", {}).items()}
    mod = importlib.import_module(MODULE)
    importlib.import_module(_LAZY_READER)  # imported inside the call otherwise, after the clock was frozen
    doc: dict[str, Any]
    with FrozenEnv(int(scenario["now_ms"]), env):
        result = getattr(mod, scenario["call"])(*args, **kwargs)
        doc = {"result": to_jsonable(result)}
        if scenario["call"] == PAYLOAD_CALL:
            doc["digest"] = mod.format_payback_telegram_digest(result, kwargs.get("overview")).splitlines()
        else:
            doc["args_after"] = to_jsonable([args, kwargs])
    return (json.dumps(doc, indent=1, ensure_ascii=False) + "\n").replace(str(root), ROOT_TOKEN)


def scenarios() -> dict[str, dict[str, Any]]:
    """Every committed scenario by name: the hand-written ones, then the recorded ones."""
    out = {f"synthetic_{name}": scenario for name, scenario in synthetic_scenarios().items()}
    for path in sorted(INPUTS_DIR.glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        assert isinstance(data, dict), f"{path.name}: scenario root must be an object"
        assert data.get("call") in ENTRYPOINTS, f"{path.name}: unknown entrypoint {data.get('call')!r}"
        assert isinstance(data.get("now_ms"), int) and data["now_ms"] > 0, f"{path.name}: now_ms required"
        leaked = sorted(k for k in data.get("env", {}) if SECRET_ENV_RE.search(k))
        assert not leaked, f"{path.name}: credential-like env vars in scenario: {leaked}"
        out[path.stem] = data
    return out
