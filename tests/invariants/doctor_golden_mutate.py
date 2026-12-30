"""Differential check of the Doctor, gates and attribution payloads on mutated scenarios (old code vs new code).

The committed golden set is small; before a structural refactor render thousands of mutations of its scenarios with
the *old* code and compare them byte-for-byte with the *new* code. A mutation rewrites numbers, timestamps, strings
and flags anywhere in the arguments, JSON files, JSONL lines and Parquet cells, drops or duplicates keys and rows,
switches the window and, rarely, breaks a type or a whole file. An exception is a result too: its type and text
must stay the same.

    # 1. baseline with the old code, e.g. a ``git archive origin/main src config`` copy
    PYTHONPATH=<old>/src:. .venv/bin/python -m tests.invariants.doctor_golden_mutate baseline <out_dir> [<record_dir>]
    # 2. after the refactor, with the working tree
    .venv/bin/python -m tests.invariants.doctor_golden_mutate compare <out_dir> [<record_dir>]

``<record_dir>`` (from ``doctor_golden_record.py``) adds the recorded calls to the committed scenarios.
``DOCTOR_MUTATE_N`` is the number of mutations per scenario (default 60), ``DOCTOR_MUTATE_CALL`` limits the run to
one entrypoint, ``DOCTOR_MUTATE_SEED`` starts another series.
"""

from __future__ import annotations

from collections import Counter
import copy
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import random
import sys
import tempfile
from typing import Any

from tests.invariants.doctor_golden import DOCTOR_CALL, GATES_CALL, INPUTS_DIR, MODULES, load_scenario, render_scenario

H = 3_600_000
PER_SCENARIO = int(os.environ.get("DOCTOR_MUTATE_N", "60"))
SEED = os.environ.get("DOCTOR_MUTATE_SEED", "0")
ONLY = os.environ.get("DOCTOR_MUTATE_CALL", "")
WINDOWS = ("24h", "7d", "since_deploy", "itd", "90m", "bogus")
GATE_WORDS = ("payback_gate", "l2_slippage", "min_oi", "other", "blacklisted_pair", "cooldown", "ewma_gate", "strange")
MAX_FULL_SIZE = 60_000


def _number(value: float, rng: random.Random, now: int) -> Any:
    if value > 1_000_000_000_000:  # a timestamp in ms
        return rng.choice(
            [value + rng.choice([-1, 1]) * rng.choice([1, 5, 23, 25, 97, 200]) * H, now - 24 * H, now, 0, None]
        )
    pick = rng.choice(
        [
            0,
            0.0,
            -value,
            value * 0.01,
            value * 0.5,
            value * 3,
            value * 100,
            value + 1,
            None,
            str(value),
            -5.0,
            49.9,
            1e-7,
            "nan",
        ]
    )
    return int(pick) if isinstance(value, int) and isinstance(pick, float) and rng.random() < 0.6 else pick


def mutate_doc(node: Any, rng: random.Random, now: int, rate: float) -> Any:
    if isinstance(node, dict):
        out: dict[str, Any] = {}
        for k, v in node.items():
            if rng.random() < rate * 0.25:
                continue
            out[k] = mutate_doc(v, rng, now, rate)
        if out and rng.random() < rate * 0.2:
            out[rng.choice(["junk", "0", "x|y"])] = rng.choice([1, "x", [], {}, None])
        return "broken" if rng.random() < rate * 0.01 else out
    if isinstance(node, list):
        items = [mutate_doc(v, rng, now, rate) for v in node if rng.random() > rate * 0.2]
        if items and rng.random() < rate * 0.5:
            items.append(copy.deepcopy(rng.choice(items)))
        if rng.random() < rate * 0.1:
            rng.shuffle(items)
        return 7 if rng.random() < rate * 0.01 else items
    if rng.random() > rate:
        return node
    if isinstance(node, bool):
        return rng.choice([not node, None, "yes"])
    if isinstance(node, (int, float)):
        return _number(node, rng, now)
    if isinstance(node, str):
        return rng.choice([node.upper(), "", None, "0", *GATE_WORDS]) if rng.random() < 0.5 else node
    return node


def _mutate_text(text: str, rng: random.Random, now: int, rate: float) -> str:
    if rng.random() < rate * 0.1:
        return rng.choice(["", "[]", "{broken", "null", '{"a": 1}'])
    lines = text.strip().splitlines()
    try:
        return json.dumps(mutate_doc(json.loads(text), rng, now, rate))
    except json.JSONDecodeError:
        pass
    out: list[str] = []
    for line in lines:
        try:
            out.append(json.dumps(mutate_doc(json.loads(line), rng, now, rate)))
        except json.JSONDecodeError:
            out.append(line)
    return "\n".join(out) + "\n"


def _mutate_parquet(spec: dict[str, Any], rng: random.Random, now: int, rate: float) -> None:
    dtypes = [spec["dtypes"][c] for c in spec["columns"]]
    rows: list[list[Any]] = []
    for row in spec["data"]:
        if rng.random() < rate * 0.2:
            continue
        new = []
        for value, dtype in zip(row, dtypes, strict=True):
            if value is not None and rng.random() < rate:
                if dtype.startswith("int"):
                    value = (
                        int(value + rng.choice([-1, 1]) * rng.choice([1, 7, 30, 97]) * H)
                        if value > 1e12
                        else int(value * 2)
                    )
                elif dtype.startswith("float"):
                    value = float(value) * rng.choice([-1.0, 0.0, 0.1, 5.0])
                elif dtype == "bool":
                    value = not value
                elif isinstance(value, str) and value.startswith("{"):
                    value = _mutate_text(value, rng, now, rate)
            new.append(value)
        rows.append(new)
    spec["data"] = rows


def mutate(base: dict[str, Any], rng: random.Random) -> dict[str, Any]:
    sc = copy.deepcopy(base)
    sc.pop("test", None)
    now = int(sc["now_ms"]) + rng.choice([0, 0, 0, 1, 5, 30]) * H + rng.choice([0, 0, 1_234_567])
    sc["now_ms"] = now
    rate = rng.choice([0.0, 0.02, 0.05, 0.12, 0.3])
    kwargs = sc["kwargs"]
    if "now_ms" in kwargs:
        kwargs["now_ms"] = now
    if rng.random() < 0.4:
        kwargs["window"] = rng.choice(WINDOWS)
    if rng.random() < 0.3:
        kwargs["build_sha"], kwargs["built_at"] = (
            "mutated",
            rng.choice(["2026-12-08T10:00:00Z", "2026-12-04 16:30 UTC", "", None]),
        )
    if sc["call"] == GATES_CALL:
        if rng.random() < 0.3:
            kwargs["limit"] = rng.choice([1, 3, 500, 0])
    else:
        for key in ("overview", "analytics", "trades_payload", "autopilot_attr"):
            if key in kwargs:
                kwargs[key] = None if rng.random() < 0.08 else mutate_doc(kwargs[key], rng, now, rate)
    for rel in list(sc["files"]):
        spec = sc["files"][rel]
        if rng.random() < rate * 0.2:
            del sc["files"][rel]
        elif "__text__" in spec:
            spec["__text__"] = _mutate_text(spec["__text__"], rng, now, rate)
        else:
            _mutate_parquet(spec["__parquet__"], rng, now, rate)
    sc["file_age_min"] = {
        rel: rng.choice([0.0, 100.0, 299.0, 301.0, 5000.0]) for rel in sc["files"] if "calibration" in rel
    }
    return sc


def bases(record_dir: Path | None) -> list[tuple[str, dict[str, Any]]]:
    telemetry_dir = INPUTS_DIR.parents[1] / "telemetry_diagnostics_golden" / "inputs"
    paths = sorted(INPUTS_DIR.glob("*.json"))
    paths += [p for call in MODULES if call != DOCTOR_CALL for p in sorted(telemetry_dir.glob(f"{call}__*.json"))]
    paths += sorted(record_dir.glob("*.json")) if record_dir else []
    out: list[tuple[str, dict[str, Any]]] = []
    seen: set[str] = set()
    for path in paths:
        sc = load_scenario(path)
        digest = hashlib.sha256(json.dumps({**sc, "test": ""}, sort_keys=True).encode()).hexdigest()
        if digest not in seen and (not ONLY or sc["call"] == ONLY):
            seen.add(digest)
            out.append((path.stem, sc))
    return out


def _render(job: tuple[str, dict[str, Any]]) -> tuple[str, str]:
    name, scenario = job
    with tempfile.TemporaryDirectory() as tmp:
        return name, render_scenario(scenario, Path(tmp) / "r")


def run(record_dir: Path | None) -> dict[str, tuple[str, str]]:
    """``{mutation: (sha256, first line of the outcome)}``."""
    jobs: list[tuple[str, dict[str, Any]]] = []
    for name, base in bases(record_dir):
        n = PER_SCENARIO if len(json.dumps(base)) <= MAX_FULL_SIZE else max(2, PER_SCENARIO // 10)
        for i in range(n):
            jobs.append((f"{base['call']}:{name}:{i}", mutate(base, random.Random(f"{SEED}:{name}:{i}"))))
    out: dict[str, tuple[str, str]] = {}
    with mp.get_context("spawn").Pool(2) as pool:
        for name, text in pool.imap_unordered(_render, jobs, chunksize=8):
            doc = json.loads(text)
            out[name] = (
                hashlib.sha256(text.encode()).hexdigest(),
                str(doc["raised"]).splitlines()[0] if "raised" in doc else "ok",
            )
    return out


def main() -> None:
    mode, out_dir = sys.argv[1], Path(sys.argv[2])
    record_dir = Path(sys.argv[3]) if len(sys.argv) > 3 else None
    out_dir.mkdir(parents=True, exist_ok=True)
    import hl_quant

    print("code under test:", Path(hl_quant.__file__).parent)
    result = run(record_dir)
    store = out_dir / f"baseline_{ONLY or 'all'}_{SEED}.json"
    if mode == "baseline":
        store.write_text(json.dumps(result), encoding="utf-8")
    else:
        expected = {k: tuple(v) for k, v in json.loads(store.read_text(encoding="utf-8")).items()}
        assert set(expected) == set(result), "the scenario set changed since the baseline"
        diff = sorted(k for k in expected if expected[k] != result[k])
        print(f"compared={len(expected)} different={len(diff)}")
        for name in diff[:20]:
            print(" ", name, expected[name][1], "->", result[name][1])
        if diff:
            raise SystemExit(1)
    for call in MODULES:
        kinds = Counter(v[1].split(":")[0] for k, v in result.items() if k.startswith(call))
        if kinds:
            distinct = len({v[0] for k, v in result.items() if k.startswith(call)})
            print(f"{call}: {sum(kinds.values())} runs, {distinct} distinct results, {dict(kinds)}")


if __name__ == "__main__":
    main()
