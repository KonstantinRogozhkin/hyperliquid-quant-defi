"""Record Doctor, gates and attribution calls of the regular test suite and pick golden scenarios (not collected by pytest).

    # 1. pytest plugin: save every call with its inputs
    rm -rf /tmp/doctor_rec && DOCTOR_GOLDEN_RECORD_DIR=/tmp/doctor_rec .venv/bin/pytest -q -n 2 \\
        -p tests.invariants.doctor_golden_record $(grep -rlE 'evaluate_system_invariants|build_gates_diagnostics|\\
        build_doctor_diagnostics|build_autopilot_attribution|/api/v1/diagnostics' tests --include='test_*.py')
    # 2. greedy pick by executed lines and by (invariant, status); prints the uncovered lines
    .venv/bin/python -m tests.invariants.doctor_golden_record /tmp/doctor_rec
    DOCTOR_GOLDEN_UPDATE=1 .venv/bin/pytest -q -n 0 tests/invariants/test_doctor_golden.py
    TELEMETRY_DIAG_GOLDEN_UPDATE=1 .venv/bin/pytest -q -n 0 tests/invariants/test_telemetry_diagnostics_golden.py

Hand-written ``edge_*`` inputs are never deleted and count as already covered. ``--coverage`` only reports what
the committed scenarios execute. Calls whose arguments cannot be encoded, and replays that raise or render
differently twice, are dropped.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Iterable
import functools
import importlib
import itertools
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from types import CodeType, FunctionType
from typing import Any

from tests.invariants.analytics_golden import encode
from tests.invariants.carry_golden import ROOT_TOKEN, SECRET_ENV_RE, Unencodable, capture_files
from tests.invariants.doctor_golden import (
    ATTRIBUTION_CALL,
    DOCTOR_CALL,
    GATES_CALL,
    INPUTS_DIR,
    MODULES,
    call_scenario,
    load_scenario,
    render_scenario,
)

TELEMETRY_INPUTS_DIR = INPUTS_DIR.parents[1] / "telemetry_diagnostics_golden" / "inputs"
MAX_ROOT_BYTES = 400_000
RAISED = ("raised",)
MAX_SCENARIO_BYTES = 60_000

_counter = itertools.count()


# --------------------------------------------------------------------------- record


def _wrap(name: str, real: Any, out_dir: Path) -> Any:
    @functools.wraps(real)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        try:
            root = Path(args[0])
            env = {k: v for k, v in os.environ.items() if k.startswith("HL_")}
            if len(args) > 1 or any(SECRET_ENV_RE.search(k) for k in env):
                raise Unencodable("positional arguments or credential-like env")
            files = capture_files(root, max_bytes=MAX_ROOT_BYTES)
            now = kwargs.get("now_ms") or int(time.time() * 1000)
            ages: dict[str, float] = {}
            for rel, spec in files.items():
                if "__text__" in spec:
                    spec["__text__"] = spec["__text__"].replace(str(root), ROOT_TOKEN)
                if rel.endswith("calibration.json"):
                    age = round((time.time() - (root / rel).stat().st_mtime) / 60.0, 1)
                    if age > 0.1:
                        ages[rel] = age
            scenario = {
                "call": name,
                "test": os.environ.get("PYTEST_CURRENT_TEST", "").rsplit(" ", 1)[0],
                "now_ms": int(now),
                "env": {k: v.replace(str(root), ROOT_TOKEN) for k, v in sorted(env.items())},
                "kwargs": {k: encode(v, root) for k, v in kwargs.items() if k != "histories"},
                "file_age_min": ages,
                "files": files,
            }
            path = out_dir / f"{os.getpid()}_{next(_counter):05d}.json"
            path.write_text(json.dumps(scenario, ensure_ascii=False), encoding="utf-8")
        except (Unencodable, OSError, ValueError, TypeError, IndexError):
            pass
        return real(*args, **kwargs)

    return wrapper


def pytest_configure(config: Any) -> None:  # noqa: ARG001 - pytest hook signature
    target = os.environ.get("DOCTOR_GOLDEN_RECORD_DIR")
    if not target:
        return
    out_dir = Path(target)
    out_dir.mkdir(parents=True, exist_ok=True)
    for call, module in MODULES.items():
        importlib.import_module("hl_quant.api.app")
        real = getattr(importlib.import_module(module), call)
        wrapped = _wrap(call, real, out_dir)
        for name, mod in list(sys.modules.items()):
            if name.startswith("hl_quant") and getattr(mod, call, None) is real:
                setattr(mod, call, wrapped)


# --------------------------------------------------------------------------- coverage


def _code_lines(code: CodeType) -> set[int]:
    lines = {ln for _, _, ln in code.co_lines() if ln and ln != code.co_firstlineno}
    for const in code.co_consts:
        if isinstance(const, CodeType):
            lines |= _code_lines(const)
    return lines


def target_lines(call: str) -> dict[str, set[int]]:
    """Executable lines of the entrypoint and, once it is split, of every function of its helper package."""
    fn = getattr(importlib.import_module(MODULES[call]), call)
    out = {fn.__code__.co_filename: _code_lines(fn.__code__)}
    package = {
        DOCTOR_CALL: "hl_quant.diagnostics.invariants",
        GATES_CALL: "hl_quant.diagnostics.telemetry.gate_report",
        ATTRIBUTION_CALL: "hl_quant.diagnostics.telemetry.attribution_report",
    }[call]
    try:
        root = importlib.import_module(package)
    except ModuleNotFoundError:
        return out
    for path in sorted(Path(root.__path__[0]).glob("*.py")):
        mod = importlib.import_module(f"{package}.{path.stem}") if path.stem != "__init__" else root
        for obj in vars(mod).values():
            funcs = (
                [obj] if isinstance(obj, FunctionType) else list(vars(obj).values()) if isinstance(obj, type) else []
            )
            for item in funcs:
                code = getattr(getattr(item, "func", getattr(item, "fget", item)), "__code__", None)
                if isinstance(code, CodeType) and code.co_filename == str(path):
                    out.setdefault(str(path), set()).update(_code_lines(code))
    return out


def run_covered(call: Callable[[], Any], filenames: Iterable[str]) -> tuple[set[tuple[str, int]], Any]:
    """Executed lines of ``filenames`` and the result (the exception itself when ``call`` raises)."""
    hits: set[tuple[str, int]] = set()
    wanted = set(filenames)
    tool = sys.monitoring.COVERAGE_ID

    def on_line(code: CodeType, line: int) -> Any:
        if code.co_filename in wanted:
            hits.add((code.co_filename, line))
            return None
        return sys.monitoring.DISABLE

    sys.monitoring.use_tool_id(tool, "doctor_golden")
    sys.monitoring.register_callback(tool, sys.monitoring.events.LINE, on_line)
    sys.monitoring.set_events(tool, sys.monitoring.events.LINE)
    try:
        result = call()
    except Exception as exc:  # noqa: BLE001 - reported to the caller
        result = exc
    finally:
        sys.monitoring.set_events(tool, 0)
        sys.monitoring.register_callback(tool, sys.monitoring.events.LINE, None)
        sys.monitoring.free_tool_id(tool)
        sys.monitoring.restart_events()
    return hits, result


def scenario_hits(scenario: dict[str, Any], lines: dict[str, set[int]]) -> set[Any]:
    """Executed target lines, plus ``(invariant, status, severity)`` for the Doctor and scopes for the gates."""
    with tempfile.TemporaryDirectory() as tmp:
        hits, result = run_covered(lambda: call_scenario(scenario, Path(tmp) / "r"), lines)
    keys: set[Any] = {(f, ln) for f, ln in hits if ln in lines[f]}
    if isinstance(result, Exception):
        keys.add(RAISED)
    elif scenario["call"] == DOCTOR_CALL:
        keys |= {(inv["id"], inv["status"], inv["severity"]) for inv in result[0]}
    elif scenario["call"] == GATES_CALL:
        keys |= {("scope", s, row["pass_rate_scope"]) for s, row in result["by_strategy"].items()}
    return keys


def _is_line(key: Any) -> bool:
    return len(key) == 2


def report(call: str, covered: set[Any], lines: dict[str, set[int]]) -> None:
    total = sum(len(v) for v in lines.values())
    done = sum(1 for k in covered if _is_line(k))
    print(f"{call}: {done}/{total} lines = {100.0 * done / max(total, 1):.1f}%")
    for f, wanted in lines.items():
        missing = sorted(wanted - {k[1] for k in covered if _is_line(k) and k[0] == f})
        if missing:
            print(f"  {Path(f).name} missing: {missing}")
    if call == DOCTOR_CALL:
        statuses: dict[str, list[str]] = {}
        for key in sorted(k for k in covered if len(k) == 3):
            statuses.setdefault(key[0], []).append(f"{key[1]}/{key[2]}")
        for inv_id, seen in statuses.items():
            print(f"  {inv_id}: {', '.join(seen)}")


def _committed(call: str) -> list[Path]:
    pattern, folder = ("*.json", INPUTS_DIR) if call == DOCTOR_CALL else (f"{call}__*.json", TELEMETRY_INPUTS_DIR)
    return sorted(folder.glob(pattern))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("record_dir", type=Path, nargs="?")
    ap.add_argument("--coverage", action="store_true")
    ap.add_argument("--call", choices=sorted(MODULES), help="only this entrypoint (default: all)")
    ns = ap.parse_args()
    for call in [ns.call] if ns.call else MODULES:
        lines = target_lines(call)
        covered: set[Any] = set()
        keep = (
            _committed(call)
            if ns.coverage
            else [p for p in _committed(call) if call != DOCTOR_CALL or p.stem.startswith("edge_")]
        )
        for path in keep:
            covered |= scenario_hits(load_scenario(path), lines)
        if ns.coverage or ns.record_dir is None:
            report(call, covered, lines)
            continue
        pool: list[tuple[dict[str, Any], set[Any], int]] = []
        seen: set[str] = set()
        for path in sorted(p for p in ns.record_dir.glob("*.json") if p.stat().st_size <= MAX_SCENARIO_BYTES):
            raw = path.read_text(encoding="utf-8")
            scenario = json.loads(raw)
            digest = json.dumps({k: v for k, v in scenario.items() if k != "test"}, sort_keys=True)
            if scenario["call"] != call or digest in seen:
                continue
            seen.add(digest)
            try:
                hits = scenario_hits(scenario, lines)
                if RAISED in hits:
                    continue
                with tempfile.TemporaryDirectory() as tmp:
                    if render_scenario(scenario, Path(tmp) / "a") != render_scenario(scenario, Path(tmp) / "b" / "c"):
                        continue
            except Exception as exc:  # noqa: BLE001 - a replay that fails is simply not a scenario
                print(f"dropped {path.name}: {type(exc).__name__}")
                continue
            pool.append((scenario, hits, len(raw)))
        print(f"{call}: {len(pool)} replayable")
        if call == DOCTOR_CALL:
            for old in INPUTS_DIR.glob("recorded_*.json"):
                old.unlink()
        n = len(_committed(call)) if call != DOCTOR_CALL else 0
        while pool:
            best = max(pool, key=lambda c: (len(c[1] - covered) / (c[2] + 4000), -c[2]))
            if not best[1] - covered:
                break
            n += 1
            covered |= best[1]
            pool.remove(best)
            out = (
                INPUTS_DIR / f"recorded_{n:02d}.json"
                if call == DOCTOR_CALL
                else TELEMETRY_INPUTS_DIR / f"{call}__{n:02d}.json"
            )
            out.write_text(json.dumps(best[0], ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        report(call, covered, lines)


if __name__ == "__main__":
    main()
