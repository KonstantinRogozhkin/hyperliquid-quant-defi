"""Record, pick and mutate payback golden scenarios (see ``payback_golden.py``). Not collected by pytest.

Regenerate the committed scenarios (only when the payload changes on purpose)::

    rm -rf /tmp/payback_rec && PAYBACK_GOLDEN_RECORD_DIR=/tmp/payback_rec .venv/bin/pytest -q -n 2 \\
        -p tests.invariants.payback_golden_tool $(grep -rl hl_payback tests --include='test_*.py')
    .venv/bin/python -m tests.invariants.payback_golden_tool select /tmp/payback_rec
    PAYBACK_GOLDEN_UPDATE=1 .venv/bin/pytest -q -n 0 tests/invariants/test_payback_golden.py

``select`` picks recordings for the lines that the hand-written scenarios (``payback_golden_synthetic.py``) miss and
prints the share of the payload builder's lines that all committed scenarios execute (``coverage`` prints only that).

Before and after a structural refactor compare thousands of mutated inputs, byte for byte. A mutation shifts the
clock, drops or breaks files, trims ledgers and rewrites values and keys of the states and of the overview; a call
that raised must raise the same exception::

    # the old code, e.g. a ``git archive origin/main`` copy (with ``config/``) on PYTHONPATH
    PYTHONPATH=<old>/src:. .venv/bin/python -m tests.invariants.payback_golden_tool baseline <record_dir> <out_dir>
    .venv/bin/python -m tests.invariants.payback_golden_tool compare <out_dir>
"""

from __future__ import annotations

import ast
from collections import Counter
from collections.abc import Iterator
import copy
import functools
import gzip
import hashlib
import importlib
import itertools
import json
import multiprocessing as mp
import os
from pathlib import Path
import random
import signal
import sys
import tempfile
import time
from typing import Any

from tests.invariants.analytics_golden import Unencodable
from tests.invariants.analytics_golden_select import NETWORK_ATTEMPTS, _block_network
from tests.invariants.carry_golden import ROOT_TOKEN, SECRET_ENV_RE, capture_files, first_mismatch
from tests.invariants.payback_golden import (
    ENTRYPOINTS,
    INPUTS_DIR,
    MODULE,
    PAYLOAD_CALL,
    encode,
    render_scenario,
    scenarios,
)

# The code under test: the pre-split monolith was all of it in ``hl_payback.py``, the facade now.
CODE_FILES: tuple[str, ...] = (
    "hl_payback.py",
    "analytics/payback/*.py",
    "autopilot/reserve_yield.py",
    "portfolio/reserve_sweep.py",
    "portfolio/carry_forecast.py",
)

_counter = itertools.count()
_depth = 0


# ---------------------------------------------------------------- record (pytest plugin)


def _scenario_root(values: list[Any]) -> Path | None:
    """The ``tmp_path`` of the recording test, also under xdist (``pytest-<n>/popen-gw<k>/<test>``)."""
    paths = [v for v in values if isinstance(v, Path)]
    if not paths:
        return None
    parts = paths[0].parts
    idx = next((i for i, p in enumerate(parts) if p.startswith("pytest-") and not p.startswith("pytest-of-")), None)
    if idx is None or idx + 1 >= len(parts):
        raise Unencodable("path outside pytest tmp dir")
    root = Path(*parts[: idx + (3 if parts[idx + 1].startswith("popen-gw") else 2)])
    if not all(p == root or root in p.parents for p in paths):
        raise Unencodable("paths in different roots")
    return root


def _scenario(name: str, args: tuple[Any, ...], kwargs: dict[str, Any]) -> dict[str, Any]:
    root = _scenario_root([*args, *kwargs.values()])
    env = {k: v for k, v in os.environ.items() if k.startswith("HL_")}
    if any(SECRET_ENV_RE.search(k) for k in env):
        raise Unencodable("credential-like env")
    files = capture_files(root) if root is not None else {}
    for spec in files.values():
        if "__text__" in spec and root is not None:
            spec["__text__"] = spec["__text__"].replace(str(root), ROOT_TOKEN)
    return {
        "call": name,
        "test": os.environ.get("PYTEST_CURRENT_TEST", "").rsplit(" ", 1)[0],
        "now_ms": int(time.time() * 1000),
        "env": {k: (v.replace(str(root), ROOT_TOKEN) if root else v) for k, v in sorted(env.items())},
        "args": [encode(a, root) for a in args],
        "kwargs": {k: encode(v, root) for k, v in kwargs.items()},
        "files": files,
    }


def _wrap(name: str, real: Any, out_dir: Path) -> Any:
    @functools.wraps(real)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        global _depth
        if _depth:
            return real(*args, **kwargs)
        try:
            text = json.dumps(_scenario(name, args, kwargs), ensure_ascii=False)
        except (Unencodable, OSError, TypeError, ValueError):
            text = ""
        _depth += 1
        try:
            result = real(*args, **kwargs)
        finally:
            _depth -= 1
        if text:
            (out_dir / f"{os.getpid()}_{next(_counter):05d}.json").write_text(text, encoding="utf-8")
        return result

    return wrapper


def pytest_configure(config: Any) -> None:  # noqa: ARG001 - pytest hook signature
    if not os.environ.get("PAYBACK_GOLDEN_RECORD_DIR"):
        return
    out_dir = Path(os.environ["PAYBACK_GOLDEN_RECORD_DIR"])
    out_dir.mkdir(parents=True, exist_ok=True)
    mod = importlib.import_module(MODULE)
    for fn_name in ENTRYPOINTS:
        setattr(mod, fn_name, _wrap(fn_name, getattr(mod, fn_name), out_dir))


def _recorded(record_dir: Path) -> Iterator[dict[str, Any]]:
    seen: set[str] = set()
    for path in sorted(record_dir.glob("*.json")):
        scenario = json.loads(path.read_text(encoding="utf-8"))
        key = json.dumps({k: v for k, v in scenario.items() if k not in ("test", "now_ms")}, sort_keys=True)
        digest = hashlib.sha256(key.encode()).hexdigest()
        if digest not in seen:
            seen.add(digest)
            yield scenario


# ---------------------------------------------------------------- line coverage


def code_lines(root: Path | None = None) -> dict[str, set[int]]:
    """``{file: executable lines inside functions}`` of the payback code."""
    pkg = root or Path(importlib.import_module("hl_quant").__file__ or "").parent
    out: dict[str, set[int]] = {}
    for path in sorted(p for pattern in CODE_FILES for p in pkg.glob(pattern)):
        lines: set[int] = set()
        code = compile(path.read_text(encoding="utf-8"), str(path), "exec")
        stack = [c for c in code.co_consts if hasattr(c, "co_code")]
        while stack:
            fn = stack.pop()
            stack.extend(c for c in fn.co_consts if hasattr(c, "co_code"))
            if fn.co_flags & 0x02:  # CO_NEWLOCALS: functions, not class bodies
                lines |= {ln for _, _, ln in fn.co_lines() if ln and ln != fn.co_firstlineno}
        out[str(path)] = lines
    return out


def covered(scenario: dict[str, Any], files: set[str], workdir: Path) -> tuple[set[tuple[str, int]], str]:
    hits: set[tuple[str, int]] = set()
    tool = sys.monitoring.COVERAGE_ID

    def on_line(code: Any, line: int) -> Any:
        if code.co_filename in files:
            hits.add((code.co_filename, line))
        return sys.monitoring.DISABLE

    sys.monitoring.use_tool_id(tool, "payback_golden")
    sys.monitoring.register_callback(tool, sys.monitoring.events.LINE, on_line)
    sys.monitoring.set_events(tool, sys.monitoring.events.LINE)
    sys.monitoring.restart_events()
    try:
        text = render_scenario(scenario, workdir)
    finally:
        sys.monitoring.set_events(tool, 0)
        sys.monitoring.register_callback(tool, sys.monitoring.events.LINE, None)
        sys.monitoring.free_tool_id(tool)
    return hits, text


def report_coverage(hits: set[tuple[str, int]]) -> None:
    for file, lines in code_lines().items():
        got = {ln for f, ln in hits if f == file} & lines
        print(f"{Path(file).name}: {len(got)}/{len(lines)} lines ({100.0 * len(got) / max(1, len(lines)):.1f}%)")
        tree = ast.parse(Path(file).read_text(encoding="utf-8"))
        for fn in tree.body:
            if not isinstance(fn, ast.FunctionDef):
                continue
            own = {ln for ln in lines if fn.lineno <= ln <= (fn.end_lineno or fn.lineno)}
            if missing := sorted(own - got):
                share = 100.0 * (len(own) - len(missing)) / max(1, len(own))
                print(f"  {fn.name}: {share:.1f}% of {len(own)}, missing {missing[:40]}")


def committed_hits() -> set[tuple[str, int]]:
    files = set(code_lines())
    hits: set[tuple[str, int]] = set()
    with tempfile.TemporaryDirectory() as tmp:
        for name, scenario in scenarios().items():
            hits |= covered(scenario, files, Path(tmp) / name)[0]
    return hits


def select(record_dir: Path, max_per_call: int = 30) -> None:
    """Greedy pick: per entrypoint, the recorded calls that execute lines no earlier scenario executed."""
    _block_network()
    INPUTS_DIR.mkdir(parents=True, exist_ok=True)
    for old in INPUTS_DIR.glob("*.json"):
        old.unlink()
    files, total = set(code_lines()), committed_hits()
    dropped: Counter[str] = Counter()
    pools: dict[str, list[tuple[dict[str, Any], set[tuple[str, int]], int]]] = {c: [] for c in ENTRYPOINTS}
    for scenario in _recorded(record_dir):
        NETWORK_ATTEMPTS.clear()
        with tempfile.TemporaryDirectory() as tmp:
            try:
                hits, first = covered(scenario, files, Path(tmp) / "a")
                second = render_scenario(scenario, Path(tmp) / "b" / "c")
            except Exception as exc:  # noqa: BLE001 - any failing replay is simply not a scenario
                dropped[type(exc).__name__] += 1
                continue
        if NETWORK_ATTEMPTS or first != second:
            dropped["network" if NETWORK_ATTEMPTS else "nondeterministic"] += 1
            continue
        pools[scenario["call"]].append((scenario, hits, len(json.dumps(scenario))))
    for call, pool in pools.items():
        n = 0
        while pool and n < max_per_call:
            best = max(pool, key=lambda c: (len(c[1] - total), len(c[1]), -c[2]))
            if not best[1] - total and n:
                break
            n += 1
            total |= best[1]
            pool.remove(best)
            text = json.dumps(best[0], ensure_ascii=False, indent=1) + "\n"
            (INPUTS_DIR / f"{call.lstrip('_')}__{n:02d}.json").write_text(text, encoding="utf-8")
        print(f"{call}: {n} scenarios")
    print(f"dropped={dict(dropped)}")
    report_coverage(total)


# ---------------------------------------------------------------- old code vs new code

_NUMBERS = (0, 0.0, -1.0, 0.4, 3, 250.0, 1e9, None, "nan", "12.5", "x", True)


def _mutate_json(obj: Any, rng: random.Random, p: float) -> Any:
    if isinstance(obj, dict):
        out = {k: _mutate_json(v, rng, p) for k, v in obj.items() if rng.random() > p * 0.4}
        if out and rng.random() < p * 0.3:
            out[rng.choice(list(out))] = rng.choice([None, [], {}, "broken", 7])
        return out
    if isinstance(obj, list):
        return [_mutate_json(v, rng, p) for v in obj if rng.random() > p * 0.3]
    if isinstance(obj, bool):
        return (not obj) if rng.random() < p else obj
    if isinstance(obj, (int, float)) and rng.random() < p:
        return rng.choice(_NUMBERS) if rng.random() < 0.35 else obj * rng.choice([-1, 0, 0.1, 0.5, 2, 10])
    return obj


def _mutate_ledger(spec: dict[str, Any], rng: random.Random) -> None:
    rows, columns = spec["data"], spec["columns"]
    if rng.random() < 0.3:
        spec["data"] = rows = rows[: rng.choice([0, 1, 2, max(1, len(rows) // 2)])]
    if rng.random() < 0.3 and columns:
        drop = rng.randrange(len(columns))
        spec["dtypes"].pop(columns[drop], None)
        spec["columns"] = columns = columns[:drop] + columns[drop + 1 :]
        spec["data"] = rows = [r[:drop] + r[drop + 1 :] for r in rows]
    for row in rows:
        for i, col in enumerate(columns):
            is_float = str(spec["dtypes"].get(col, "")).startswith("float")
            if is_float and rng.random() < 0.15:
                row[i] = None if row[i] is None or rng.random() < 0.2 else row[i] * rng.choice([-1.0, 0.0, 0.5, 3.0])


def mutate(base: dict[str, Any], rng: random.Random) -> dict[str, Any]:
    sc = copy.deepcopy(base)
    sc.pop("test", None)
    p = rng.choice([0.02, 0.06, 0.15, 0.3])
    shift = rng.choice([0, 0, 1, 9, 26, 24 * 20, -5]) * 3_600_000
    sc["now_ms"] += shift
    if "now_utc" in sc["kwargs"] and shift:
        sc["kwargs"].pop("now_utc")
    if isinstance(sc["kwargs"].get("overview"), dict):
        sc["kwargs"]["overview"] = _mutate_json(sc["kwargs"]["overview"], rng, p) if rng.random() < 0.9 else None
    for rel in list(sc["files"]):
        spec, roll = sc["files"][rel], rng.random()
        if roll < 0.04:
            del sc["files"][rel]
        elif roll < 0.08:
            sc["files"][rel] = {"__text__": rng.choice(["", "{broken", "[]", "null"])}
        elif "__parquet__" in spec:
            _mutate_ledger(spec["__parquet__"], rng)
        elif rel.endswith(".json"):
            try:
                spec["__text__"] = json.dumps(_mutate_json(json.loads(spec["__text__"]), rng, p))
            except ValueError:
                continue
    if base["call"] != PAYLOAD_CALL:
        sc["args"] = [a if _is_path(a) else _mutate_json(a, rng, p) if isinstance(a, (dict, list)) else a for a in sc["args"]]
        for k, v in sc["kwargs"].items():
            if isinstance(v, (int, float)) and not isinstance(v, bool) and not k.endswith("_ms") and rng.random() < 0.4:
                sc["kwargs"][k] = v * rng.choice([0, 0.3, 2, -1])
            elif isinstance(v, bool) and rng.random() < 0.3:
                sc["kwargs"][k] = not v
    return sc


def _is_path(value: Any) -> bool:
    return isinstance(value, dict) and set(value) in ({"__path__"}, {"__dt__"})


def _alarm(_signum: int, _frame: Any) -> None:
    raise TimeoutError("payback replay took longer than 60s")


def _render(sc: dict[str, Any], files: set[str] | None) -> tuple[str, set[tuple[str, int]]]:
    signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(60)
    try:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "r"
            if files is None:
                return render_scenario(sc, root), set()
            hits, text = covered(sc, files, root)
            return text, hits
    except Exception as exc:  # noqa: BLE001 - the new code must raise the same exception
        return json.dumps({"raised": type(exc).__name__, "text": str(exc)[:300].replace(tmp, "<TMP>")}), set()
    finally:
        signal.alarm(0)


def _baseline_one(job: tuple[str, dict[str, Any], Path]) -> tuple[str, set[tuple[str, int]]]:
    sid, sc, out_dir = job
    text, hits = _render(sc, set(code_lines()))
    (out_dir / f"{sid}.json.gz").write_bytes(gzip.compress(json.dumps({"sc": sc, "out": text}).encode()))
    return ("raised" if text.startswith('{"raised"') else "ok"), hits


def _compare_one(path: str) -> tuple[str, str]:
    doc = json.loads(gzip.decompress(Path(path).read_bytes()))
    actual, expected = _render(doc["sc"], None)[0], doc["out"]
    if actual == expected:
        return path, "same"
    found = first_mismatch(json.loads(expected), json.loads(actual))
    return path, f"{'close' if found is None else 'DIFF'} {doc['sc']['call']} {found}"


def baseline(record_dir: Path, out_dir: Path, variants: int, workers: int) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    synthetic = [s for name, s in scenarios().items() if name.startswith("synthetic_")]
    bases = [*synthetic, *_recorded(record_dir)]
    jobs = [
        (f"{i:04d}_{v:02d}", mutate(base, random.Random(f"{i}-{v}")) if v else base, out_dir)
        for i, base in enumerate(bases)
        for v in range(variants if base["call"] == PAYLOAD_CALL else max(2, variants // 4))
    ]
    print(f"module={importlib.import_module(MODULE).__file__} bases={len(bases)} scenarios={len(jobs)}", flush=True)
    counts: Counter[str] = Counter()
    hits: set[tuple[str, int]] = set()
    with mp.get_context("spawn").Pool(workers, initializer=_block_network) as pool:
        for status, got in pool.imap_unordered(_baseline_one, jobs, chunksize=4):
            counts[status] += 1
            hits |= got
    print(dict(counts))
    report_coverage(hits)


def compare(out_dir: Path, workers: int) -> int:
    paths = sorted(str(p) for p in out_dir.glob("*.json.gz"))
    counts: Counter[str] = Counter()
    bad: list[tuple[str, str]] = []
    print(f"module={importlib.import_module(MODULE).__file__} scenarios={len(paths)}", flush=True)
    with mp.get_context("spawn").Pool(workers, initializer=_block_network) as pool:
        for path, status in pool.imap_unordered(_compare_one, paths, chunksize=8):
            counts[status.split(" ")[0]] += 1
            if status != "same":
                bad.append((Path(path).name, status))
    print(dict(counts))
    for name, status in sorted(bad)[:40]:
        print(name, status[:300])
    return 1 if bad else 0


def main(argv: list[str]) -> int:
    cmd, rest = (argv[0] if argv else ""), argv[1:]
    workers = int(os.environ.get("PAYBACK_GOLDEN_WORKERS", "2"))
    if cmd == "select" and rest:
        select(Path(rest[0]))
    elif cmd == "coverage":
        report_coverage(committed_hits())
    elif cmd == "baseline" and len(rest) >= 2:
        baseline(Path(rest[0]), Path(rest[1]), int(rest[2]) if len(rest) > 2 else 12, workers)
    elif cmd == "compare" and rest:
        return compare(Path(rest[0]), workers)
    else:
        print(__doc__)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
