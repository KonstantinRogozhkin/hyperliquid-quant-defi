"""Shared harness for the desk analytics golden snapshots (``test_analytics_golden.py``).

A scenario is one recorded call of a public ``hl_quant.hl_analytics_risk`` entrypoint (the
``/api/v1/analytics`` payload builder and the leaderboard / correlation / OLS / risk-exposure /
readiness / P&L-bridge helpers it is assembled from): its tagged arguments (``pandas.Series``,
tuples and paths under the scenario root included), the ``HL_*`` environment, a fixed ``now_ms`` and
every file under the scenario root before the call. ``api_v1_analytics`` scenarios replay the same
inputs through ``GET /api/v1/analytics`` of ``create_app`` (the served, sanitized JSON).

Entrypoints are resolved on ``hl_quant.hl_analytics_risk`` at replay time, so the snapshots hold for
the module and for any re-export facade that replaces it.

Results are rendered as JSON with sorted keys and compared byte-for-byte first, then structurally
with numbers within a 1e-9 relative tolerance (``first_mismatch``): Linux and macOS libm differ in the
last ulp of ``exp``/``log``.

Scenarios are recorded from the regular test suite by ``analytics_golden_record.py`` and picked
greedily for line coverage by ``analytics_golden_select.py``; see the record module for the recipe.
"""

from __future__ import annotations

import importlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from tests.invariants.carry_golden import (
    ROOT_TOKEN,
    SECRET_ENV_RE,
    FrozenEnv,
    Unencodable,
    first_mismatch,
    materialize_files,
    to_jsonable,
)

GOLDEN_DIR = Path(__file__).resolve().parents[1] / "fixtures" / "analytics_golden"
INPUTS_DIR = GOLDEN_DIR / "inputs"
MODULE = "hl_quant.hl_analytics_risk"
API_CALL = "api_v1_analytics"

# Public entrypoints (and the row helpers the suite calls directly) recorded as scenarios.
ENTRYPOINTS: tuple[str, ...] = (
    "build_desk_analytics_payload",
    "compute_series_performance",
    "compute_monthly_returns",
    "compute_correlation_matrix",
    "compute_shrunk_correlation_matrix",
    "compute_ols_market_exposure",
    "build_consolidated_risk_exposure",
    "compute_strategy_readiness_and_capacity",
    "extract_sleeve_cash_and_sweep",
    "_compute_row_pnl_bridge",
    "_compute_row_neutrality_audit",
    "_compute_row_idle_cash_and_capital_eff",
)
CALLS: tuple[str, ...] = (*ENTRYPOINTS, API_CALL)

__all__ = [
    "API_CALL",
    "CALLS",
    "ENTRYPOINTS",
    "INPUTS_DIR",
    "GOLDEN_DIR",
    "ROOT_TOKEN",
    "SECRET_ENV_RE",
    "Unencodable",
    "decode",
    "encode",
    "first_mismatch",
    "load_scenario",
    "render_scenario",
    "scenario_names",
]


def _scalar(value: Any) -> Any:
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
        return int(value)
    if isinstance(value, (float, np.floating)):
        f = float(value)
        return {"__float__": repr(f)} if (math.isnan(f) or math.isinf(f)) else f
    if isinstance(value, pd.Timestamp):
        return {"__ts__": value.isoformat()}
    if value is None or isinstance(value, (bool, str)):
        return value
    raise Unencodable(type(value).__name__)


def encode(value: Any, root: Path | None = None) -> Any:
    """Tag Python values so ``decode`` restores the same types (Series, tuples, sets, paths)."""
    if isinstance(value, Path):
        if root is not None and (value == root or root in value.parents):
            return {"__path__": value.relative_to(root).as_posix()}
        raise Unencodable("path outside scenario root")
    if isinstance(value, pd.Series):
        return {
            "__series__": {
                "index": [_scalar(v) for v in value.index.tolist()],
                "values": [_scalar(v) for v in value.tolist()],
                "dtype": str(value.dtype),
                "name": _scalar(value.name),
            }
        }
    if isinstance(value, tuple):
        return {"__tuple__": [encode(v, root) for v in value]}
    if isinstance(value, list):
        return [encode(v, root) for v in value]
    if isinstance(value, (set, frozenset)):
        return {"__set__": [encode(v, root) for v in sorted(value, key=repr)], "frozen": isinstance(value, frozenset)}
    if isinstance(value, dict):
        if all(isinstance(k, str) for k in value) and not any(k.startswith("__") and k.endswith("__") for k in value):
            return {k: encode(v, root) for k, v in value.items()}
        return {"__items__": [[encode(k, root), encode(v, root)] for k, v in value.items()]}
    return _scalar(value)


def decode(value: Any, root: Path | None = None) -> Any:
    if isinstance(value, list):
        return [decode(v, root) for v in value]
    if isinstance(value, dict):
        keys = set(value)
        if keys == {"__float__"}:
            return float(value["__float__"])
        if keys == {"__ts__"}:
            return pd.Timestamp(value["__ts__"])
        if keys == {"__series__"}:
            spec = value["__series__"]
            return pd.Series(
                [decode(v, root) for v in spec["values"]],
                index=[decode(v, root) for v in spec["index"]],
                dtype=spec["dtype"],
                name=decode(spec["name"], root),
            )
        if keys == {"__tuple__"}:
            return tuple(decode(v, root) for v in value["__tuple__"])
        if keys == {"__set__", "frozen"}:
            items = [decode(v, root) for v in value["__set__"]]
            return frozenset(items) if value["frozen"] else set(items)
        if keys == {"__items__"}:
            return {decode(k, root): decode(v, root) for k, v in value["__items__"]}
        if keys == {"__path__"}:
            return root / value["__path__"] if root is not None else value
        return {k: decode(v, root) for k, v in value.items()}
    return value


def _call_api(root: Path, kwargs: dict[str, Any]) -> Any:
    from fastapi.testclient import TestClient

    from hl_quant.api import app as api_app

    params = {k: kwargs[k] for k in ("window", "epoch_id") if kwargs.get(k) is not None}
    app = api_app.create_app(
        data_root=root, build_sha=kwargs.get("build_sha"), built_at=kwargs.get("built_at"), warmup=False
    )
    with TestClient(app) as client:
        resp = client.get("/api/v1/analytics", params=params)
    return {"status_code": resp.status_code, "json": resp.json()}


def render_scenario(scenario: dict[str, Any], root: Path) -> str:
    """Materialize inputs under ``root``, run the entrypoint and serialize its result."""
    root.mkdir(parents=True, exist_ok=True)
    materialize_files(root, scenario["files"])
    args = [decode(a, root) for a in scenario["args"]]
    kwargs = {k: decode(v, root) for k, v in scenario["kwargs"].items()}
    env = {k: v.replace(ROOT_TOKEN, str(root)) for k, v in scenario.get("env", {}).items()}
    with FrozenEnv(int(scenario["now_ms"]), env):
        if scenario["call"] == API_CALL:
            result = _call_api(root, kwargs)
        else:
            fn = getattr(importlib.import_module(MODULE), scenario["call"])
            result = fn(*args, **kwargs)
    text = json.dumps({"result": to_jsonable(result)}, indent=1, ensure_ascii=False, sort_keys=True) + "\n"
    return text.replace(str(root), ROOT_TOKEN)


def load_scenario(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    assert isinstance(data, dict), f"{path.name}: scenario root must be an object"
    assert data.get("call") in CALLS, f"{path.name}: unknown entrypoint {data.get('call')!r}"
    assert isinstance(data.get("now_ms"), int) and data["now_ms"] > 0, f"{path.name}: now_ms required"
    leaked = sorted(k for k in data.get("env", {}) if SECRET_ENV_RE.search(k))
    assert not leaked, f"{path.name}: credential-like env vars in scenario: {leaked}"
    return data


def scenario_names() -> list[str]:
    return sorted(p.stem for p in INPUTS_DIR.glob("*.json"))
