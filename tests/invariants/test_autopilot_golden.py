"""Byte-exact golden snapshots of the Autopilot allocator (``hl_quant.hl_autopilot``).

Covers ``run_autopilot_tick`` (return value *and* every file it leaves in ``data_root`` /
``state_dir``), ``compute_autopilot_target_weights``, ``collect_desk_sleeve_metrics``,
``compute_portable_alpha_overlay`` and the Markdown / Telegram formatters.

Each scenario in ``tests/fixtures/autopilot_golden/inputs/<name>.json`` holds the entrypoint, its
tagged arguments (``AutopilotConfig``, tuples, ``data_root`` / ``state_dir`` placeholders), the
``HL_*`` environment at call time, a fixed ``now_ms`` and the input files. Scenarios were recorded
from the inputs the regular test suite feeds these functions and picked greedily for line coverage.
The serialized result is compared with ``tests/fixtures/autopilot_golden/<name>.txt``: byte-for-byte
first, then structurally with numbers within a 1e-9 relative tolerance (``first_mismatch``), because
Linux and macOS libm differ in the last ulp of ``exp``/``log``. A structural refactoring of the
allocator must keep every snapshot identical. Dict keys are
sorted and JSON artifacts are parsed before rendering: several Autopilot dicts are built by
iterating sets of sleeve names, so their key order depends on ``PYTHONHASHSEED`` and is not a
contract (values are).

Wall-clock time is pinned by replacing ``datetime`` in every ``hl_quant`` module that imported it
plus ``time.time`` (``time.sleep`` is a no-op); network stays blocked by ``tests/conftest.py``.

Regenerate only for an intentional allocator change::

    AUTOPILOT_GOLDEN_UPDATE=1 .venv/bin/pytest -q -p no:xdist tests/invariants/test_autopilot_golden.py
"""

from __future__ import annotations

from dataclasses import asdict, fields, is_dataclass
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import sys
import time
from typing import Any

import numpy as np
import pandas as pd
import pytest

from hl_quant import hl_autopilot as ap
from tests.invariants.carry_golden import without_state_format
from tests.invariants.registry_golden import without_idle_later

GOLDEN_DIR = Path(__file__).resolve().parents[1] / "fixtures" / "autopilot_golden"
INPUTS_DIR = GOLDEN_DIR / "inputs"
UPDATE = os.environ.get("AUTOPILOT_GOLDEN_UPDATE", "").strip() == "1"
# Scenario env must never carry credentials (a developer ``.env`` can leak into ``os.environ``).
_SECRET_ENV_RE = re.compile(r"(KEY|SECRET|TOKEN|PRIVATE|PASSWORD|PASSPHRASE|MNEMONIC|ADDRESS|WALLET|SEED|AUTH|COOKIE)", re.I)
_SECRET_VALUE_RE = re.compile(r"0x[0-9a-fA-F]{40}|\b[0-9a-fA-F]{64}\b|\b\d{8,12}:[A-Za-z0-9_-]{30,}\b")
ROOT_TOKEN = "<ROOT>"

ENTRYPOINTS = (
    "run_autopilot_tick",
    "compute_autopilot_target_weights",
    "collect_desk_sleeve_metrics",
    "compute_portable_alpha_overlay",
    "format_autopilot_markdown",
    "format_autopilot_telegram_rich_html",
)


class Unencodable(TypeError):
    """Raised when an argument cannot be recorded as a scenario."""


def encode(value: Any, root: Path | None = None) -> Any:
    """Tag Python values so ``decode`` restores the same types (tuples, config, numpy scalars, paths)."""
    if isinstance(value, Path):
        if root is not None and (value == root or root in value.parents):
            return {"__path__": value.relative_to(root).as_posix()}
        raise Unencodable("path outside scenario root")
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        f = float(value)
        if math.isnan(f) or math.isinf(f):
            return {"__float__": repr(f)}
        return f
    if isinstance(value, ap.AutopilotConfig):
        return {"__autopilot_config__": {f.name: encode(getattr(value, f.name), root) for f in fields(value)}}
    if isinstance(value, tuple):
        return {"__tuple__": [encode(v, root) for v in value]}
    if isinstance(value, list):
        return [encode(v, root) for v in value]
    if isinstance(value, dict):
        if not all(isinstance(k, str) for k in value):
            raise Unencodable("non-string dict key")
        if any(k.startswith("__") and k.endswith("__") for k in value):
            raise Unencodable("reserved key")
        return {k: encode(v, root) for k, v in value.items()}
    raise Unencodable(type(value).__name__)


def decode(value: Any) -> Any:
    if isinstance(value, list):
        return [decode(v) for v in value]
    if isinstance(value, dict):
        if set(value) == {"__float__"}:
            return float(value["__float__"])
        if set(value) == {"__tuple__"}:
            return tuple(decode(v) for v in value["__tuple__"])
        if set(value) == {"__autopilot_config__"}:
            return ap.AutopilotConfig(**{k: decode(v) for k, v in value["__autopilot_config__"].items()})
        if set(value) == {"__path__"}:
            return value
        return {k: decode(v) for k, v in value.items()}
    return value


def _to_jsonable(value: Any) -> Any:
    """Canonical, order-preserving rendering of results (tuples/dataclasses/numpy/pandas included)."""
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        f = float(value)
        return repr(f) if (math.isnan(f) or math.isinf(f)) else f
    if is_dataclass(value) and not isinstance(value, type):
        return {"__dataclass__": type(value).__name__, **{k: _to_jsonable(v) for k, v in asdict(value).items()}}
    if isinstance(value, tuple):
        return {"__tuple__": [_to_jsonable(v) for v in value]}
    if isinstance(value, (list, set, frozenset)):
        seq = list(value) if isinstance(value, list) else sorted(value, key=repr)
        return [_to_jsonable(v) for v in seq]
    if isinstance(value, dict):
        return {str(k): _to_jsonable(v) for k, v in value.items()}
    if isinstance(value, Path):
        return {"__path__": str(value)}
    if isinstance(value, pd.DataFrame):
        return {"__frame__": json.loads(value.to_json(orient="split", date_format="iso", double_precision=15))}
    if isinstance(value, pd.Series):
        return {"__series__": json.loads(value.to_json(orient="split", date_format="iso", double_precision=15))}
    return {"__repr__": repr(value)}


def materialize_files(root: Path, files: dict[str, Any]) -> None:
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


def snapshot_files(root: Path) -> dict[str, Any]:
    """Read back every file under ``root`` (parquet as records) for the golden comparison."""
    out: dict[str, Any] = {}
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        rel = path.relative_to(root).as_posix()
        if path.suffix == ".parquet":
            df = pd.read_parquet(path)
            out[rel] = {
                "dtypes": {str(c): str(t) for c, t in df.dtypes.items()},
                "rows": json.loads(df.to_json(orient="values", date_format="iso", double_precision=15, default_handler=str)),
            }
        elif path.suffix == ".json":
            doc = json.loads(path.read_text(encoding="utf-8"))
            out[rel] = {"json": without_state_format(doc) if path.name == "state.json" else doc}
        elif path.suffix == ".jsonl":
            out[rel] = {"jsonl": [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]}
        else:
            out[rel] = path.read_text(encoding="utf-8", errors="replace")
    return out


class FrozenEnv:
    """Pins wall-clock time in all ``hl_quant`` modules, disables ``time.sleep`` and fixes ``HL_*`` env."""

    def __init__(self, now_ms: int, env: dict[str, str]) -> None:
        self.now = datetime.fromtimestamp(now_ms / 1000.0, tz=timezone.utc)
        self.env = env
        self._saved: list[tuple[Any, str, Any]] = []
        self._saved_env: dict[str, str] = {}

    def __enter__(self) -> FrozenEnv:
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
        frozen_ts = frozen.timestamp()
        self._saved.append((time, "time", time.time))
        self._saved.append((time, "sleep", time.sleep))
        time.time = lambda: frozen_ts  # type: ignore[assignment]
        time.sleep = lambda _s: None  # type: ignore[assignment]
        self._saved_env = {k: v for k, v in os.environ.items() if k.startswith("HL_")}
        for k in self._saved_env:
            del os.environ[k]
        os.environ.update(self.env)
        return self

    def __exit__(self, *exc: object) -> None:
        for obj, attr, value in reversed(self._saved):
            setattr(obj, attr, value)
        for k in [k for k in os.environ if k.startswith("HL_")]:
            del os.environ[k]
        os.environ.update(self._saved_env)


def _resolve_paths(value: Any, root: Path) -> Any:
    if isinstance(value, dict):
        if set(value) == {"__path__"}:
            return root / value["__path__"]
        return {k: _resolve_paths(v, root) for k, v in value.items()}
    if isinstance(value, list):
        return [_resolve_paths(v, root) for v in value]
    return value


def render_scenario(scenario: dict[str, Any], root: Path, extra_kwargs: dict[str, Any] | None = None) -> str:
    """Materialize inputs under ``root``, run the entrypoint, serialize result + resulting files.

    ``extra_kwargs`` are passed to the entrypoint as is (e.g. a ``risk_policy``, which a scenario cannot encode).
    """
    root.mkdir(parents=True, exist_ok=True)
    materialize_files(root, scenario["files"])
    args = [_resolve_paths(decode(a), root) for a in scenario["args"]]
    kwargs = {k: _resolve_paths(decode(v), root) for k, v in scenario["kwargs"].items()}
    kwargs.update(extra_kwargs or {})
    fn = getattr(ap, scenario["call"])
    with FrozenEnv(int(scenario["now_ms"]), dict(scenario.get("env", {}))):
        result = fn(*args, **kwargs)
        files_after = snapshot_files(root) if scenario.get("snapshot_files") else None
    doc = {"result": _to_jsonable(result)}
    if files_after is not None:
        doc["files_after"] = files_after
    text = json.dumps(doc, indent=1, ensure_ascii=False, sort_keys=True) + "\n"
    return text.replace(str(root), ROOT_TOKEN)


REL_TOL = 1e-9
ABS_TOL = 1e-9


def first_mismatch(expected: Any, actual: Any, path: str = "$") -> str | None:
    """Structural comparison: keys, strings, bools and nulls exact; numbers within ``REL_TOL``.

    Linux and macOS libm/BLAS differ in the last ulp of transcendental results (``exp``/``log``),
    so byte equality only holds on one platform. Any real drift moves values far beyond 1e-9.
    """
    if isinstance(expected, bool) or isinstance(actual, bool) or expected is None or actual is None:
        return None if (expected is actual or (type(expected) is type(actual) and expected == actual)) else f"{path}: {expected!r} != {actual!r}"
    if isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
        return None if math.isclose(expected, actual, rel_tol=REL_TOL, abs_tol=ABS_TOL) else f"{path}: {expected!r} != {actual!r}"
    if isinstance(expected, dict) and isinstance(actual, dict):
        if list(expected) != list(actual):
            return f"{path}: keys {sorted(set(expected) ^ set(actual))} differ"
        for k in expected:
            found = first_mismatch(expected[k], actual[k], f"{path}.{k}")
            if found:
                return found
        return None
    if isinstance(expected, list) and isinstance(actual, list):
        if len(expected) != len(actual):
            return f"{path}: length {len(expected)} != {len(actual)}"
        for i, (e, a) in enumerate(zip(expected, actual, strict=True)):
            found = first_mismatch(e, a, f"{path}[{i}]")
            if found:
                return found
        return None
    return None if (type(expected) is type(actual) and expected == actual) else f"{path}: {expected!r} != {actual!r}"


def _scenario_names() -> list[str]:
    return sorted(p.stem for p in INPUTS_DIR.glob("*.json"))


def load_scenario(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    assert isinstance(data, dict), f"{path.name}: scenario root must be an object"
    assert data.get("call") in ENTRYPOINTS, f"{path.name}: unknown entrypoint {data.get('call')!r}"
    assert isinstance(data.get("now_ms"), int) and data["now_ms"] > 0, f"{path.name}: now_ms required"
    leaked = sorted(k for k in data.get("env", {}) if _SECRET_ENV_RE.search(k))
    assert not leaked, f"{path.name}: credential-like env vars in scenario: {leaked}"
    return data


def test_golden_fixtures_hold_no_secrets() -> None:
    for path in sorted(GOLDEN_DIR.rglob("*")):
        if path.is_file():
            text = path.read_text(encoding="utf-8")
            assert not _SECRET_VALUE_RE.search(text), f"{path.name}: secret-like value in golden fixture"
            assert "pytest-of-" not in text and "/Users/" not in text, f"{path.name}: host path in golden fixture"


def test_golden_scenarios_present() -> None:
    names = _scenario_names()
    assert names, "no golden scenarios found"
    calls = {load_scenario(INPUTS_DIR / f"{n}.json")["call"] for n in names}
    assert calls == set(ENTRYPOINTS), f"entrypoints without a scenario: {sorted(set(ENTRYPOINTS) - calls)}"
    for name in names:
        assert (GOLDEN_DIR / f"{name}.txt").is_file() or UPDATE, f"missing golden output for {name}"


@pytest.mark.parametrize("name", _scenario_names())
def test_autopilot_golden(name: str, tmp_path: Path) -> None:
    scenario = load_scenario(INPUTS_DIR / f"{name}.json")
    actual = render_scenario(scenario, tmp_path / "root")
    golden_path = GOLDEN_DIR / f"{name}.txt"
    if UPDATE:
        golden_path.write_text(actual, encoding="utf-8")
        return
    expected = golden_path.read_text(encoding="utf-8")
    if actual != expected:
        golden = json.loads(expected)
        mismatch = first_mismatch(golden, without_idle_later(golden, json.loads(actual)))
        assert mismatch is None, f"{name}: Autopilot output drifted from golden snapshot at {mismatch}"


@pytest.mark.parametrize("name", [n for n in _scenario_names() if n.startswith("run_autopilot_tick")][:2])
def test_autopilot_golden_is_deterministic(name: str, tmp_path: Path) -> None:
    scenario = load_scenario(INPUTS_DIR / f"{name}.json")
    first = render_scenario(scenario, tmp_path / "a")
    second = render_scenario(scenario, tmp_path / "b" / "c")
    assert first == second
    assert str(tmp_path) not in first
