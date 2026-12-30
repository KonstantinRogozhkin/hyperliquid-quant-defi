"""Pick carry-tick golden scenarios from a recording (see ``carry_golden_record.py``).

Every recorded call is replayed twice offline; calls that raise, hit the network or render
differently twice are dropped. The rest are picked greedily by the lines of the four tick
functions (nested closures included) they execute, until no scenario adds a line.

    .venv/bin/python -m tests.invariants.carry_golden_select <record_dir> [--max-per-call N]
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import inspect
import json
from pathlib import Path
import socket
import sys
import tempfile
from typing import Any

from tests.invariants.carry_golden import COVERAGE_FUNCTIONS, ENTRYPOINTS, INPUTS_DIR, render_scenario


NETWORK_ATTEMPTS: list[str] = []


def _block_network() -> None:
    def _refuse(*a: Any, **_k: Any) -> Any:
        NETWORK_ATTEMPTS.append(repr(a[:2]))
        raise OSError("network blocked while selecting carry golden scenarios")

    socket.getaddrinfo = _refuse  # type: ignore[assignment]
    socket.socket.connect = _refuse  # type: ignore[assignment]


def _tick_ranges() -> dict[str, tuple[str, int, int]]:
    out: dict[str, tuple[str, int, int]] = {}
    for fn_name, mod_name in ENTRYPOINTS.items():
        # Unwrap ``serialized_tick``: ``getsourcefile`` alone would name the file of the decorator.
        fn = inspect.unwrap(getattr(importlib.import_module(mod_name), COVERAGE_FUNCTIONS.get(fn_name, fn_name)))
        lines, start = inspect.getsourcelines(fn)
        out[fn_name] = (inspect.getsourcefile(fn) or "", start, start + len(lines) - 1)
    return out


def _covered(scenario: dict[str, Any], rng: tuple[str, int, int], workdir: Path) -> tuple[set[int], str]:
    filename, lo, hi = rng
    hits: set[int] = set()
    tool = sys.monitoring.COVERAGE_ID

    def on_line(code: Any, line: int) -> Any:
        if code.co_filename == filename and lo <= line <= hi:
            hits.add(line)
            return None
        return sys.monitoring.DISABLE

    sys.monitoring.use_tool_id(tool, "carry_golden_select")
    sys.monitoring.register_callback(tool, sys.monitoring.events.LINE, on_line)
    sys.monitoring.set_events(tool, sys.monitoring.events.LINE)
    try:
        text = render_scenario(scenario, workdir)
    finally:
        sys.monitoring.set_events(tool, 0)
        sys.monitoring.register_callback(tool, sys.monitoring.events.LINE, None)
        sys.monitoring.free_tool_id(tool)
    return hits, text


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("record_dir", type=Path)
    ap.add_argument("--max-per-call", type=int, default=40)
    ap.add_argument("--only", default=None, help="re-select only this entrypoint's scenarios (keep the others)")
    ns = ap.parse_args()
    _block_network()
    ranges = _tick_ranges()
    seen: set[str] = set()
    candidates: list[tuple[str, dict[str, Any], set[int], int]] = []
    dropped: dict[str, int] = {}
    for path in sorted(ns.record_dir.glob("*.json")):
        raw = path.read_text(encoding="utf-8")
        scenario = json.loads(raw)
        digest = hashlib.sha256(
            json.dumps({k: v for k, v in scenario.items() if k != "test"}, sort_keys=True).encode()
        ).hexdigest()
        if digest in seen:
            continue
        seen.add(digest)
        call = scenario["call"]
        NETWORK_ATTEMPTS.clear()
        with tempfile.TemporaryDirectory() as tmp:
            try:
                hits, first = _covered(scenario, ranges[call], Path(tmp) / "a")
                second = render_scenario(scenario, Path(tmp) / "b" / "c")
            except Exception as exc:  # noqa: BLE001 - any failing replay is simply not a scenario
                dropped[type(exc).__name__] = dropped.get(type(exc).__name__, 0) + 1
                continue
        if NETWORK_ATTEMPTS:
            dropped["network"] = dropped.get("network", 0) + 1
            continue
        if first != second:
            dropped["nondeterministic"] = dropped.get("nondeterministic", 0) + 1
            continue
        if "unrecorded_fetcher_calls" in first:
            dropped["unrecorded_fetcher_calls"] = dropped.get("unrecorded_fetcher_calls", 0) + 1
            continue
        candidates.append((call, scenario, hits, len(raw)))
    print(f"replayable={len(candidates)} dropped={dropped}")

    # Replace the recorded scenarios; keep the ``__mNN`` mutations (see carry_golden_mutate.py).
    INPUTS_DIR.mkdir(parents=True, exist_ok=True)
    calls = [ns.only] if ns.only else list(ENTRYPOINTS)
    for old in INPUTS_DIR.glob("*.json"):
        if "__m" not in old.stem and old.stem.split("__")[0] in calls:
            old.unlink()
    for call in calls:
        pool = [c for c in candidates if c[0] == call]
        union = set().union(*(c[2] for c in pool)) if pool else set()
        covered: set[int] = set()
        picked: list[tuple[str, dict[str, Any], set[int], int]] = []
        while pool and len(picked) < ns.max_per_call:
            best = max(pool, key=lambda c: (len(c[2] - covered), -c[3]))
            if not best[2] - covered:
                break
            picked.append(best)
            covered |= best[2]
            pool.remove(best)
        _, lo, hi = ranges[call]
        print(f"{call}: {len(picked)} scenarios cover {len(covered)}/{len(union)} reachable lines (function {hi - lo + 1} lines)")
        for i, (_, scenario, _, _) in enumerate(picked, start=1):
            out = INPUTS_DIR / f"{call}__{i:02d}.json"
            out.write_text(json.dumps(scenario, ensure_ascii=False, sort_keys=True, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
