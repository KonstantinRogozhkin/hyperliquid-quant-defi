"""Byte-exact golden snapshots of the telemetry diagnostics payload builders.

Covers the public read-side entrypoints of ``hl_quant.hl_telemetry_diagnostics``:
``build_trades_payload``, ``build_trade_timeline_payload``, ``build_gates_diagnostics_payload``,
``build_autopilot_attribution_payload``, ``build_risk_stress_payload``,
``compute_execution_funnel_and_te``, ``iter_open_positions_excess_roe``,
``build_metrics_diagnostics_bundle`` and ``compute_deploy_epoch_comparison``.

Each scenario in ``tests/fixtures/telemetry_diagnostics_golden/inputs/<name>.json`` holds the
entrypoint name, its positional/keyword arguments, a fixed ``now_ms`` and the ``data_root`` files
(JSON/text verbatim, parquet as typed column data). The scenarios were recorded from the inputs the
regular test suite feeds these builders and picked greedily for line coverage. The full JSON output
(key order included) is compared byte-for-byte with ``tests/fixtures/telemetry_diagnostics_golden/<name>.json``,
so any structural refactoring of the module (e.g. splitting it into submodules) must keep every
snapshot identical.

Wall-clock time is pinned by replacing ``datetime`` in every ``hl_quant`` module that imported it and
``time.time``; this works no matter which module the implementation lives in.

Regenerate only for an intentional payload change::

    TELEMETRY_DIAG_GOLDEN_UPDATE=1 .venv/bin/pytest -q -n 0 tests/invariants/test_telemetry_diagnostics_golden.py
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

import pandas as pd
import pytest

from hl_quant import hl_telemetry_diagnostics as td
from tests.invariants.carry_golden import without_negative_zero
from tests.invariants.registry_golden import later_names, without_idle_later

GOLDEN_DIR = Path(__file__).resolve().parents[1] / "fixtures" / "telemetry_diagnostics_golden"
INPUTS_DIR = GOLDEN_DIR / "inputs"
UPDATE = os.environ.get("TELEMETRY_DIAG_GOLDEN_UPDATE", "").strip() == "1"
DATA_ROOT_TOKEN = "<DATA_ROOT>"

ENTRYPOINTS = (
    "build_trades_payload",
    "build_trade_timeline_payload",
    "build_gates_diagnostics_payload",
    "build_autopilot_attribution_payload",
    "build_risk_stress_payload",
    "compute_execution_funnel_and_te",
    "iter_open_positions_excess_roe",
    "build_metrics_diagnostics_bundle",
    "compute_deploy_epoch_comparison",
)


def _scenario_names() -> list[str]:
    return sorted(p.stem for p in INPUTS_DIR.glob("*.json"))


def load_scenario(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    assert isinstance(data, dict), f"{path.name}: scenario root must be an object"
    assert data.get("call") in ENTRYPOINTS, f"{path.name}: unknown entrypoint {data.get('call')!r}"
    assert isinstance(data.get("now_ms"), int) and data["now_ms"] > 0, f"{path.name}: now_ms required"
    return data


def materialize_data_root(root: Path, files: dict[str, Any]) -> None:
    """Write scenario artifacts deterministically into ``root``."""
    root.mkdir(parents=True, exist_ok=True)
    for rel, content in sorted(files.items()):
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        if "__parquet__" in content:
            spec = content["__parquet__"]
            df = pd.DataFrame(spec["data"], columns=spec["columns"])
            for col, dtype in spec["dtypes"].items():
                if dtype.startswith("datetime64"):
                    df[col] = pd.to_datetime(df[col], utc="UTC" in dtype or "tz" in dtype)
                elif dtype != "object":
                    df[col] = df[col].astype(dtype)
            df.to_parquet(path, index=False)
        else:
            path.write_text(content["__text__"], encoding="utf-8")


class _FrozenClock:
    """Pins ``datetime.now``/``datetime.utcnow`` in all ``hl_quant`` modules and ``time.time``."""

    def __init__(self, now_ms: int) -> None:
        self.now = datetime.fromtimestamp(now_ms / 1000.0, tz=timezone.utc)
        self._saved: list[tuple[Any, str, Any]] = []

    def __enter__(self) -> _FrozenClock:
        frozen = self.now

        class FrozenDatetime(datetime):
            @classmethod
            def now(cls, tz=None):  # type: ignore[override]
                return frozen.astimezone(tz) if tz is not None else frozen.replace(tzinfo=None)

            @classmethod
            def utcnow(cls):  # type: ignore[override]
                return frozen.replace(tzinfo=None)

        for name, mod in list(sys.modules.items()):
            if (name == "hl_quant" or name.startswith("hl_quant.")) and getattr(mod, "datetime", None) is datetime:
                self._saved.append((mod, "datetime", datetime))
                mod.datetime = FrozenDatetime  # type: ignore[attr-defined]
        self._saved.append((time, "time", time.time))
        frozen_ts = frozen.timestamp()
        time.time = lambda: frozen_ts  # type: ignore[assignment]
        return self

    def __exit__(self, *exc: object) -> None:
        for obj, attr, value in reversed(self._saved):
            setattr(obj, attr, value)


def render_scenario(scenario: dict[str, Any], data_root: Path) -> str:
    materialize_data_root(data_root, scenario["files"])
    fn = getattr(td, scenario["call"])
    with _FrozenClock(scenario["now_ms"]):
        result = fn(data_root, *scenario.get("args", []), **scenario.get("kwargs", {}))
    text = json.dumps(result, indent=1, ensure_ascii=False, allow_nan=True, default=str) + "\n"
    return text.replace(str(data_root), DATA_ROOT_TOKEN)


def test_golden_scenarios_present() -> None:
    names = _scenario_names()
    assert names, "no golden scenarios found"
    calls = {load_scenario(INPUTS_DIR / f"{n}.json")["call"] for n in names}
    assert calls == set(ENTRYPOINTS), f"entrypoints without a scenario: {sorted(set(ENTRYPOINTS) - calls)}"
    for name in names:
        assert (GOLDEN_DIR / f"{name}.json").is_file() or UPDATE, f"missing golden output for {name}"


@pytest.mark.parametrize("name", _scenario_names())
def test_telemetry_diagnostics_golden(name: str, tmp_path: Path) -> None:
    scenario = load_scenario(INPUTS_DIR / f"{name}.json")
    actual = render_scenario(scenario, tmp_path / "data")
    golden_path = GOLDEN_DIR / f"{name}.json"
    if UPDATE:
        golden_path.write_text(actual, encoding="utf-8")
        return
    expected = golden_path.read_text(encoding="utf-8")
    if later_names():
        kept = without_idle_later(json.loads(expected), json.loads(actual))
        actual = json.dumps(kept, indent=1, ensure_ascii=False, allow_nan=True) + "\n"
    assert without_negative_zero(actual) == without_negative_zero(expected), (
        f"{name}: telemetry diagnostics payload drifted from golden snapshot"
    )


@pytest.mark.parametrize("name", _scenario_names()[:3])
def test_telemetry_diagnostics_golden_is_deterministic(name: str, tmp_path: Path) -> None:
    scenario = load_scenario(INPUTS_DIR / f"{name}.json")
    first = render_scenario(scenario, tmp_path / "a")
    second = render_scenario(scenario, tmp_path / "b")
    assert first == second
    assert str(tmp_path) not in first
