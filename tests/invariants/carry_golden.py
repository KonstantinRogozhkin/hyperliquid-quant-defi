"""Shared harness for the carry-sleeve tick golden snapshots (``test_carry_tick_golden.py``).

A scenario is one recorded call of a carry paper tick (``run_cex_dex_paper_tick``,
``run_spot_perp_paper_tick``, ``run_cross_dex_paper_tick``, ``run_hip3_paper_tick``,
``run_stat_arb_paper_tick``), of the MM queue tick (``run_mm_paper_queue_tick``) or of the micro-alpha
tick (``run_micro_alpha_paper_tick``): its tagged arguments (configs and quotes are dataclasses,
``book_fetcher`` / ``settled_funding_fetcher`` are replaced by the table of calls they answered), the
``HL_*`` environment, a fixed ``now_ms`` and every file under the scenario root (``state_dir`` and its
siblings) before the call. ``render_scenario`` replays it and serializes the return value plus every
file left under the root.

Scenarios are recorded from the regular test suite by ``carry_golden_record.py`` and picked greedily
for line coverage of the tick functions; see that module for the regeneration recipe.
"""

from __future__ import annotations

from dataclasses import fields, is_dataclass
from datetime import datetime, timezone
import enum
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import re
import sys
import time
from typing import Any

import httpx
import numpy as np
import pandas as pd

GOLDEN_DIR = Path(__file__).resolve().parents[1] / "fixtures" / "carry_tick_golden"
INPUTS_DIR = GOLDEN_DIR / "inputs"
ROOT_TOKEN = "<ROOT>"

ENTRYPOINTS: dict[str, str] = {
    "run_cex_dex_paper_tick": "hl_quant.hl_cex_dex_paper",
    "run_spot_perp_paper_tick": "hl_quant.hl_spot_perp_arb",
    "run_cross_dex_paper_tick": "hl_quant.hl_cross_dex_paper",
    "run_hip3_paper_tick": "hl_quant.hl_hip3_paper",
    "run_stat_arb_paper_tick": "hl_quant.hl_stat_arb_paper",
    "run_mm_paper_queue_tick": "hl_quant.hl_mm_avellaneda_stoikov",
    "run_micro_alpha_paper_tick": "hl_quant.hl_micro_alpha_paper",
}
# Line coverage (scenario selection) of entrypoints that only wrap the real tick in a lock.
COVERAGE_FUNCTIONS: dict[str, str] = {"run_stat_arb_paper_tick": "_run_stat_arb_paper_tick_locked"}

# Scenario env must never carry credentials (a developer ``.env`` can leak into ``os.environ``).
SECRET_ENV_RE = re.compile(r"(KEY|SECRET|TOKEN|PRIVATE|PASSWORD|PASSPHRASE|MNEMONIC|ADDRESS|WALLET|SEED|AUTH|COOKIE)", re.I)
SECRET_VALUE_RE = re.compile(r"0x[0-9a-fA-F]{40}|\b[0-9a-fA-F]{64}\b|\b\d{8,12}:[A-Za-z0-9_-]{30,}\b")


class Unencodable(TypeError):
    """Raised when an argument cannot be recorded as a scenario."""


def _qualname(obj: type) -> str:
    return f"{obj.__module__}:{obj.__qualname__}"


def _resolve_type(spec: str) -> Any:
    mod_name, _, qual = spec.partition(":")
    obj: Any = importlib.import_module(mod_name)
    for part in qual.split("."):
        obj = getattr(obj, part)
    return obj


def encode(value: Any, root: Path | None = None) -> Any:
    """Tag Python values so ``decode`` restores the same types (dataclasses, tuples, numpy scalars, paths)."""
    if isinstance(value, Path):
        if root is not None and (value == root or root in value.parents):
            return {"__path__": value.relative_to(root).as_posix()}
        raise Unencodable("path outside scenario root")
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, enum.Enum):
        return {"__enum__": _qualname(type(value)), "value": encode(value.value, root)}
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        f = float(value)
        if math.isnan(f) or math.isinf(f):
            return {"__float__": repr(f)}
        return f
    if is_dataclass(value) and not isinstance(value, type):
        if "<locals>" in type(value).__qualname__:
            raise Unencodable("local dataclass")
        return {"__dc__": _qualname(type(value)), "f": {f.name: encode(getattr(value, f.name), root) for f in fields(value)}}
    # A test may have patched ``httpx.Client`` with a factory function.
    if isinstance(httpx.Client, type) and isinstance(value, httpx.Client):
        if type(value._transport) is not httpx.HTTPTransport:  # noqa: SLF001 - recording only plain clients
            raise Unencodable("client with custom transport")
        return {"__httpx_client__": True}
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
    raise Unencodable(type(value).__name__)


class ReplayFetcher:
    """Answers a recorded ``book_fetcher`` / ``settled_funding_fetcher`` from its call table."""

    def __init__(self, calls: list[Any]) -> None:
        self._table: dict[str, Any] = {}
        for key, outcome in calls:
            self._table.setdefault(key, outcome)
        self.missing: list[str] = []

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        key = call_key(args, kwargs)
        if key not in self._table:
            self.missing.append(key)
            return None
        outcome = self._table[key]
        if isinstance(outcome, dict) and set(outcome) == {"__raise__", "msg"}:
            raise _resolve_type(outcome["__raise__"])(outcome["msg"])
        return decode(outcome)


def info_client(answers: dict[str, Any]) -> httpx.Client:
    """An ``httpx.Client`` answering ``POST /info`` from a table keyed by the sorted JSON body (else HTTP 500)."""

    def handler(request: httpx.Request) -> httpx.Response:
        key = json.dumps(json.loads(request.content or b"{}"), sort_keys=True)
        answer = answers.get(key, {"status": 500})
        if answer.get("raise"):
            raise httpx.ConnectError("scenario: connection refused", request=request)
        return httpx.Response(int(answer.get("status", 200)), json=answer.get("json"))

    return httpx.Client(transport=httpx.MockTransport(handler))


def call_key(args: tuple[Any, ...], kwargs: dict[str, Any]) -> str:
    return json.dumps(encode([list(args), dict(sorted(kwargs.items()))]), sort_keys=True)


def decode(value: Any, fetchers: list[ReplayFetcher] | None = None, root: Path | None = None) -> Any:
    if isinstance(value, list):
        return [decode(v, fetchers, root) for v in value]
    if isinstance(value, dict):
        keys = set(value)
        if keys == {"__float__"}:
            return float(value["__float__"])
        if keys == {"__tuple__"}:
            return tuple(decode(v, fetchers, root) for v in value["__tuple__"])
        if keys == {"__set__", "frozen"}:
            items = [decode(v, fetchers, root) for v in value["__set__"]]
            return frozenset(items) if value["frozen"] else set(items)
        if keys == {"__items__"}:
            return {decode(k, fetchers, root): decode(v, fetchers, root) for k, v in value["__items__"]}
        if keys == {"__enum__", "value"}:
            return _resolve_type(value["__enum__"])(decode(value["value"], fetchers, root))
        if keys == {"__dc__", "f"}:
            cls = _resolve_type(value["__dc__"])
            vals = {k: decode(v, fetchers, root) for k, v in value["f"].items()}
            init_names = {f.name for f in fields(cls) if f.init}
            obj = cls(**{k: v for k, v in vals.items() if k in init_names})
            for k, v in vals.items():
                if k not in init_names:
                    object.__setattr__(obj, k, v)
            return obj
        if keys == {"__httpx_client__"}:
            return httpx.Client()
        if keys == {"__http_info__"}:
            return info_client(value["__http_info__"])
        if keys == {"__fetcher__"}:
            fetcher = ReplayFetcher(value["__fetcher__"])
            if fetchers is not None:
                fetchers.append(fetcher)
            return fetcher
        if keys == {"__path__"}:
            return root / value["__path__"] if root is not None else value
        return {k: decode(v, fetchers, root) for k, v in value.items()}
    return value


def to_jsonable(value: Any) -> Any:
    """Canonical rendering of results (tuples/dataclasses/numpy/pandas included)."""
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, enum.Enum):
        return {"__enum__": type(value).__name__, "value": to_jsonable(value.value)}
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        f = float(value)
        return repr(f) if (math.isnan(f) or math.isinf(f)) else f
    if is_dataclass(value) and not isinstance(value, type):
        return {"__dataclass__": type(value).__name__, **{f.name: to_jsonable(getattr(value, f.name)) for f in fields(value)}}
    if isinstance(value, tuple):
        return {"__tuple__": [to_jsonable(v) for v in value]}
    if isinstance(value, (list, set, frozenset)):
        seq = list(value) if isinstance(value, list) else sorted(value, key=repr)
        return [to_jsonable(v) for v in seq]
    if isinstance(value, dict):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, Path):
        return {"__path__": str(value)}
    if isinstance(value, pd.DataFrame):
        return {"__frame__": json.loads(value.to_json(orient="split", date_format="iso", double_precision=15))}
    if isinstance(value, pd.Series):
        return {"__series__": json.loads(value.to_json(orient="split", date_format="iso", double_precision=15))}
    return {"__repr__": type(value).__name__}


def capture_files(root: Path, *, max_bytes: int = 2_000_000) -> dict[str, Any]:
    """Read every file under ``root`` as text (parquet as a records table) to replay it later."""
    out: dict[str, Any] = {}
    total = 0
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        rel = path.relative_to(root).as_posix()
        total += path.stat().st_size
        if total > max_bytes:
            raise Unencodable("scenario root too large")
        if path.suffix == ".parquet":
            df = pd.read_parquet(path)
            out[rel] = {
                "__parquet__": {
                    "columns": [str(c) for c in df.columns],
                    "dtypes": {str(c): str(t) for c, t in df.dtypes.items()},
                    "data": json.loads(df.to_json(orient="values", date_format="iso", double_precision=15)),
                }
            }
        else:
            try:
                out[rel] = {"__text__": path.read_text(encoding="utf-8")}
            except UnicodeDecodeError as exc:
                raise Unencodable("binary file") from exc
    return out


def materialize_files(root: Path, files: dict[str, Any]) -> None:
    """Write the scenario files. ``{"__commit__": [names]}`` is a ledger commit record: digests of its neighbours."""
    for rel, content in sorted(files.items(), key=lambda item: ("__commit__" in item[1], item[0])):
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        if "__commit__" in content:
            digests = {name: hashlib.sha256((path.parent / name).read_bytes()).hexdigest() for name in content["__commit__"]}
            path.write_text(json.dumps(digests), encoding="utf-8")
        elif "__parquet__" in content:
            spec = content["__parquet__"]
            df = pd.DataFrame(spec["data"], columns=spec["columns"])
            for col, dtype in spec["dtypes"].items():
                if dtype.startswith("datetime64"):
                    df[col] = pd.to_datetime(df[col], utc="UTC" in dtype or "tz" in dtype)
                elif dtype != "object":
                    df[col] = df[col].astype(dtype)
            df.to_parquet(path, index=False)
        else:
            path.write_text(content["__text__"].replace(ROOT_TOKEN, str(root)), encoding="utf-8")


def without_state_format(doc: Any) -> Any:
    """The version field belongs to the file, not to the tick: ``tests/test_state_format.py`` checks it.

    Spelled out, because this harness also runs on code from before the field (``carry_golden_mutate baseline``).
    """
    return {k: v for k, v in doc.items() if k != "state_format"} if isinstance(doc, dict) else doc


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
            try:
                doc = json.loads(path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                out[rel] = path.read_text(encoding="utf-8", errors="replace")
                continue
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
        self._saved.append((time, "perf_counter_ns", time.perf_counter_ns))  # MM tick stores T-KAN latencies
        time.time = lambda: frozen_ts  # type: ignore[assignment]
        time.sleep = lambda _s: None  # type: ignore[assignment]
        time.perf_counter_ns = lambda: 0  # type: ignore[assignment]
        self._saved_env = {k: v for k, v in os.environ.items() if k.startswith("HL_")}
        for k in self._saved_env:
            del os.environ[k]
        os.environ.update(self.env)
        return self

    def __exit__(self, *exc: object) -> None:
        for obj, attr, value in reversed(self._saved):
            setattr(obj, attr, value)
        # The latency benchmark is cached per process for minutes: measured on the stopped clock, it would read 0 in
        # the next test of this process.
        if (tear_sheet := sys.modules.get("hl_quant.hl_tear_sheet")) is not None:
            tear_sheet._latency_cache = None  # type: ignore[attr-defined]
        for k in [k for k in os.environ if k.startswith("HL_")]:
            del os.environ[k]
        os.environ.update(self._saved_env)


def render_scenario(scenario: dict[str, Any], root: Path) -> str:
    """Materialize inputs under ``root``, run the tick, serialize result + resulting files."""
    root.mkdir(parents=True, exist_ok=True)
    materialize_files(root, scenario["files"])
    fetchers: list[ReplayFetcher] = []
    kwargs = {k: decode(v, fetchers, root) for k, v in scenario["kwargs"].items()}
    args = [decode(a, fetchers, root) for a in scenario["args"]]
    fn = getattr(importlib.import_module(ENTRYPOINTS[scenario["call"]]), scenario["call"])
    env = {k: v.replace(ROOT_TOKEN, str(root)) for k, v in scenario.get("env", {}).items()}
    try:
        with FrozenEnv(int(scenario["now_ms"]), env):
            result = fn(*args, **kwargs)
            files_after = snapshot_files(root)
    finally:
        for a in [*args, *kwargs.values()]:
            if isinstance(a, httpx.Client):
                a.close()
    doc: dict[str, Any] = {"result": to_jsonable(result), "files_after": files_after}
    missing = [m for f in fetchers for m in f.missing]
    if missing:
        doc["unrecorded_fetcher_calls"] = missing
    text = json.dumps(doc, indent=1, ensure_ascii=False, sort_keys=True) + "\n"
    return text.replace(str(root), ROOT_TOKEN)


REL_TOL = 1e-9
ABS_TOL = 1e-9


_NEGATIVE_ZERO = re.compile(r"(?<![\d.])-(?=0\.0+(?![\d.eE]))")


def without_negative_zero(text: str) -> str:
    """``-0.0`` as ``0.0`` in a rendered snapshot (also inside messages, as in ``$-0.00``).

    Python 3.12 sums floats with compensation and 3.11 does not, so a sum that cancels out rounds to either zero.
    """
    return _NEGATIVE_ZERO.sub("", text).replace("$+0.00", "$0.00")


def first_mismatch(expected: Any, actual: Any, path: str = "$") -> str | None:
    """Structural comparison: keys, strings, bools and nulls exact; numbers within ``REL_TOL``.

    Linux and macOS libm differ in the last ulp of transcendental results (``exp``/``log``),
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


def load_scenario(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    assert isinstance(data, dict), f"{path.name}: scenario root must be an object"
    assert data.get("call") in ENTRYPOINTS, f"{path.name}: unknown entrypoint {data.get('call')!r}"
    assert isinstance(data.get("now_ms"), int) and data["now_ms"] > 0, f"{path.name}: now_ms required"
    leaked = sorted(k for k in data.get("env", {}) if SECRET_ENV_RE.search(k))
    assert not leaked, f"{path.name}: credential-like env vars in scenario: {leaked}"
    return data


def scenario_names() -> list[str]:
    return sorted(p.stem for p in INPUTS_DIR.glob("*.json"))
