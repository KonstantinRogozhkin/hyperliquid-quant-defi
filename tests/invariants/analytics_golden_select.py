"""Pick desk analytics golden scenarios from a recording (see ``analytics_golden_record.py``).

Every recorded call is replayed twice offline; calls that raise, hit the network or render
differently twice are dropped. The rest are picked greedily per entrypoint by the lines of
``hl_quant/hl_analytics_risk.py`` they execute, until no scenario adds a line. The richest picked
``build_desk_analytics_payload`` inputs are also replayed through ``GET /api/v1/analytics`` for every
window (``api_v1_analytics`` scenarios).

    .venv/bin/python -m tests.invariants.analytics_golden_select <record_dir> [--max-per-call N]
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

from tests.invariants.analytics_golden import API_CALL, ENTRYPOINTS, INPUTS_DIR, MODULE, render_scenario

NETWORK_ATTEMPTS: list[str] = []
API_WINDOWS: tuple[str, ...] = ("itd", "24h", "7d", "since_deploy")
API_SOURCES = 2


def _block_network() -> None:
    def _refuse(*a: Any, **_k: Any) -> Any:
        NETWORK_ATTEMPTS.append(repr(a[:2]))
        raise OSError("network blocked while selecting analytics golden scenarios")

    socket.getaddrinfo = _refuse  # type: ignore[assignment]
    socket.socket.connect = _refuse  # type: ignore[assignment]


def _covered(scenario: dict[str, Any], filename: str, workdir: Path) -> tuple[set[int], str]:
    hits: set[int] = set()
    tool = sys.monitoring.COVERAGE_ID

    def on_line(code: Any, line: int) -> Any:
        if code.co_filename == filename:
            hits.add(line)
            return None
        return sys.monitoring.DISABLE

    sys.monitoring.use_tool_id(tool, "analytics_golden_select")
    sys.monitoring.register_callback(tool, sys.monitoring.events.LINE, on_line)
    sys.monitoring.set_events(tool, sys.monitoring.events.LINE)
    try:
        text = render_scenario(scenario, workdir)
    finally:
        sys.monitoring.set_events(tool, 0)
        sys.monitoring.register_callback(tool, sys.monitoring.events.LINE, None)
        sys.monitoring.free_tool_id(tool)
    return hits, text


def _replay(scenario: dict[str, Any], filename: str, dropped: dict[str, int]) -> set[int] | None:
    NETWORK_ATTEMPTS.clear()
    with tempfile.TemporaryDirectory() as tmp:
        try:
            hits, first = _covered(scenario, filename, Path(tmp) / "a")
            second = render_scenario(scenario, Path(tmp) / "b" / "c")
        except Exception as exc:  # noqa: BLE001 - any failing replay is simply not a scenario
            dropped[type(exc).__name__] = dropped.get(type(exc).__name__, 0) + 1
            return None
    if NETWORK_ATTEMPTS:
        dropped["network"] = dropped.get("network", 0) + 1
        return None
    if first != second:
        dropped["nondeterministic"] = dropped.get("nondeterministic", 0) + 1
        return None
    return hits


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("record_dir", type=Path)
    ap.add_argument("--max-per-call", type=int, default=25)
    ns = ap.parse_args()
    _block_network()
    filename = inspect.getsourcefile(importlib.import_module(MODULE)) or ""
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
        hits = _replay(scenario, filename, dropped)
        if hits is not None:
            candidates.append((scenario["call"], scenario, hits, len(raw)))
    print(f"replayable={len(candidates)} dropped={dropped}")

    INPUTS_DIR.mkdir(parents=True, exist_ok=True)
    for old in INPUTS_DIR.glob("*.json"):
        old.unlink()
    total: set[int] = set()
    desk_picked: list[tuple[dict[str, Any], set[int], int]] = []
    for call in ENTRYPOINTS:
        pool = [c for c in candidates if c[0] == call]
        union = set().union(*(c[2] for c in pool)) if pool else set()
        before = len(total)
        picked: list[tuple[str, dict[str, Any], set[int], int]] = []
        # Lines are shared across entrypoints (the payload builder runs every helper), so a helper
        # scenario is only kept for lines no earlier scenario executed; each entrypoint keeps one.
        while pool and len(picked) < ns.max_per_call:
            best = max(pool, key=lambda c: (len(c[2] - total), len(c[2]), -c[3]))
            if not best[2] - total and picked:
                break
            picked.append(best)
            total |= best[2]
            pool.remove(best)
        print(f"{call}: {len(picked)} scenarios add {len(total) - before} lines ({len(union)} reachable)")
        for i, (_, scenario, hits, size) in enumerate(picked, start=1):
            out = INPUTS_DIR / f"{call}__{i:02d}.json"
            out.write_text(json.dumps(scenario, ensure_ascii=False, sort_keys=True, indent=1) + "\n", encoding="utf-8")
            if call == "build_desk_analytics_payload":
                desk_picked.append((scenario, hits, size))

    # The served JSON: the inputs that execute the most analytics lines, through the real router.
    sources = sorted(desk_picked, key=lambda c: (-len(c[1]), -c[2]))[:API_SOURCES]
    n = 0
    for scenario, _, _ in sources:
        base_kwargs = {k: v for k, v in scenario["kwargs"].items() if k in ("build_sha", "built_at")}
        for window in API_WINDOWS:
            api_scenario = {**scenario, "call": API_CALL, "args": [], "kwargs": {**base_kwargs, "window": window}}
            if _replay(api_scenario, filename, dropped) is None:
                continue
            n += 1
            out = INPUTS_DIR / f"{API_CALL}__{n:02d}.json"
            out.write_text(json.dumps(api_scenario, ensure_ascii=False, sort_keys=True, indent=1) + "\n", encoding="utf-8")
    print(f"{API_CALL}: {n} scenarios; module lines covered in total: {len(total)}; dropped={dropped}")


if __name__ == "__main__":
    main()
