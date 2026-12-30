"""Differential check of the Testnet executor on random scenarios (old code vs new code; a tool, not a test).

``test_executor_golden.py`` pins a few dozen scenarios. Before and after a structural refactor of the rebalance
cycle, the two-leg entry or the leg reconciliation, replay thousands of ``executor_scenarios.random_spec`` seeds
on both sides and compare every call, log record, file and ledger row byte for byte::

    # 1. the old code, e.g. a ``git archive origin/main`` copy (with ``config/``) first on PYTHONPATH
    PYTHONPATH=<old>/src:. .venv/bin/python -m tests.invariants.executor_golden_mutate baseline <out_dir> 0 5000
    # 2. the working tree
    PYTHONPATH=src:. .venv/bin/python -m tests.invariants.executor_golden_mutate compare <out_dir>

Hash randomization is switched off (the executor sums over sets, so the last digit of a float may depend on it).
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterator
import gzip
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import tempfile
from typing import Any

os.environ.setdefault("HL_DISABLE_DOTENV", "1")

from hl_quant import hl_testnet_executor as ex
from tests.invariants.carry_golden import first_mismatch
from tests.invariants.executor_replay import patched, run_spec
from tests.invariants.executor_scenarios import random_spec

WORKERS = 2
CHUNK = 250


def render(seed: int) -> str:
    spec = json.loads(json.dumps(random_spec(seed)))
    with tempfile.TemporaryDirectory() as tmp, patched() as monkey:
        return json.dumps(run_spec(spec, Path(tmp) / "r", monkey, raw=True), ensure_ascii=False)


def _render_chunk(seeds: range) -> list[tuple[int, str]]:
    return [(seed, render(seed)) for seed in seeds]


def _run(first: int, last: int) -> Iterator[tuple[int, str]]:
    chunks = [range(lo, min(lo + CHUNK, last)) for lo in range(first, last, CHUNK)]
    with mp.get_context("spawn").Pool(WORKERS) as pool:
        for rows in pool.imap(_render_chunk, chunks):
            yield from rows


def outcome(run: dict[str, Any]) -> str:
    """What the scenario exercised, for the summary line."""
    parts = []
    for name in ("cycle", "reconcile"):
        res = run.get(name)
        if res is not None:
            parts.append(f"{name}:{'raised' if 'raised' in res else res.get('derisk_mode') or res.get('status')}")
    return " ".join(parts)


def baseline(out_dir: Path, first: int, last: int) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"seeds_{first:06d}_{last:06d}.jsonl.gz"
    with gzip.open(path, "wt", encoding="utf-8", compresslevel=3) as fh:
        for seed, text in _run(first, last):
            fh.write(json.dumps({"seed": seed, "text": text}) + "\n")
    print(f"baseline: seeds {first}..{last - 1} of {ex.__file__} -> {path}")


def compare(out_dir: Path) -> int:
    same = 0
    kinds: Counter[str] = Counter()
    bad: list[str] = []
    print(f"comparing with {ex.__file__}")
    for path in sorted(out_dir.glob("seeds_*.jsonl.gz")):
        first, last = (int(x) for x in path.name.removesuffix(".jsonl.gz").split("_")[1:])
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            for line, (seed, text) in zip(fh, _run(first, last), strict=True):
                rec = json.loads(line)
                assert rec["seed"] == seed
                kinds[outcome(json.loads(rec["text"]))] += 1
                if rec["text"] == text:
                    same += 1
                else:
                    where = first_mismatch(json.loads(rec["text"]), json.loads(text)) or "numbers differ below 1e-9"
                    bad.append(f"seed {seed}: {where[:300]}")
    for kind, n in kinds.most_common():
        print(f"{n:6d}  {kind}")
    print(f"identical: {same} of {same + len(bad)}")
    print("\n".join(bad[:20]))
    return 1 if bad else 0


def main() -> int:
    if os.environ.get("PYTHONHASHSEED") != "0":
        os.environ["PYTHONHASHSEED"] = "0"
        os.execv(sys.executable, [sys.executable, "-m", "tests.invariants.executor_golden_mutate", *sys.argv[1:]])
    args = sys.argv[1:]
    if len(args) == 4 and args[0] == "baseline":
        baseline(Path(args[1]), int(args[2]), int(args[3]))
        return 0
    if len(args) == 2 and args[0] == "compare":
        return compare(Path(args[1]))
    raise SystemExit(__doc__)


if __name__ == "__main__":
    raise SystemExit(main())
