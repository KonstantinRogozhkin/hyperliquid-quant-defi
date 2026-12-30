"""Differential check of the carry ticks on mutated scenarios (old code vs new code).

The committed golden set (``test_carry_tick_golden.py``) is small; before a structural refactor of
the carry lifecycle, render thousands of mutations of the recorded scenarios with the *old* code and
compare them with the *new* code. A mutation shifts the clock, rewrites exit-relevant position
fields (hours held, payback, EWMAs, negative-carry stretch, streaks), exit-related config fields and
the funding of the injected quotes, and a second tick replays the files the first one left behind.

    # 1. baseline with the old code, e.g. a ``git archive origin/main`` copy on PYTHONPATH
    PYTHONPATH=<old>/src:. .venv/bin/python -m tests.invariants.carry_golden_mutate baseline <record_dir> <out_dir>
    # 2. after the refactor, with the working tree
    .venv/bin/python -m tests.invariants.carry_golden_mutate compare <out_dir>

``<record_dir>`` comes from ``carry_golden_record.py``. ``CARRY_MUTATE_FOCUS=entry`` mutates the
entry side instead (streak / EWMA / history maps, entry config fields, freed slots), for refactors of
the entry gates. The MM queue and micro-alpha ticks bring their own mutations
(``mm_golden_mutations.py``, ``micro_alpha_golden_mutations.py``). ``baseline`` also stores, per mutation, the
tick-function lines it executed (``coverage.json``); the ``__mNN`` golden scenarios were picked
from it greedily for exit-rule lines the recorded scenarios miss.
"""

from __future__ import annotations

from collections import Counter
import copy
import gzip
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import random
import re
import signal
import sys
import tempfile
from typing import Any

from tests.invariants.carry_golden import ROOT_TOKEN, capture_files, first_mismatch, render_scenario
from tests.invariants.carry_golden_select import _block_network, _covered, _tick_ranges
from tests.invariants import micro_alpha_golden_mutations, mm_golden_mutations

H = 3_600_000
CFG_RE = re.compile(
    r"exit|flip|hyst|underwater|uw_|payback|hold|sustained|confirm|ewma|bleed|reserve_benchmark|idle_cash|tier0|defer|blackout|"
    r"settlement|hlp|treasury|capital_adjusted|spacing|missing|oracle|combo|review|boros|proxy|passive",
    re.I,
)
ENTRY_CFG_RE = re.compile(
    r"entry|persist|streak|spacing|half_life|breakeven|payback|roe|reserve|tier0|soft_|starter|hurdle|ewma|discount|"
    r"credit|slip|basis|oracle|growth|slot|margin|max_slots|apr|oi_|clip|alo|maker|combo|stability|confirm",
    re.I,
)
FOCUS = os.environ.get("CARRY_MUTATE_FOCUS", "").strip().lower()
STREAK_MAPS = ("clean_streaks", "combo_streaks", "spread_streaks", "low_apr_streaks")
EWMA_MAPS = ("ewma_apr_by_key", "ewma_entry_apr_by_symbol", "ewma_exit_apr_by_symbol", "median_oracle_div_bps_by_key")
FUND_KEYS = {"funding_apr_pct", "funding_rate_h", "funding_rate", "predicted_funding_apr_pct", "funding_8h_pct"}


def _streak(rng: random.Random, now: int) -> object:
    n = rng.choice([0, 1, 1, 2, 3])
    return {"n": n, "first_ms": now - 24 * H, "last_inc_ms": now - rng.choice([1, 4, 5, 12]) * H}


def mutate_position(pos: dict, rng: random.Random, now: int) -> None:
    def maybe(p: float = 0.4) -> bool:
        return rng.random() < p

    if maybe():
        hh = rng.choice([0.5, 3.0, 8.0, 13.0, 30.0, 80.0, 200.0])
        pos["hours_held"] = hh
        if maybe(0.7):
            pos["opened_ms"] = int(now - hh * H)
    if maybe():
        pos["payback_achieved"] = rng.random() < 0.5
    for key in ("ewma_spread_apr_pct", "ewma_12h_apr_pct", "ewma_apr_pct", "live_spread_apr_pct", "entry_spread_apr_pct",
                "entry_funding_apr_pct", "live_locked_roe_apr_pct", "ewma_funding_apr_pct"):
        if key in pos and maybe(0.35):
            pos[key] = rng.choice([-60.0, -25.0, -8.0, -1.0, 0.0, 2.0, 6.0, 12.0, 25.0, 70.0])
    if maybe():
        pos["neg_carry_streak_hours"] = rng.choice([0.0, 1.0, 3.0, 6.0, 13.0, 30.0])
    if maybe():
        pos["neg_carry_cum_bleed_usd"] = rng.choice([0.0, 0.3, 2.0, 8.0, 60.0])
    for key in ("hard_flip_streak", "ewma_exit_streak", "low_apr_streak", "sustained_neg_streak", "oracle_div_streak", "missing_streak"):
        if maybe(0.3):
            pos[key] = _streak(rng, now)
    if maybe(0.3):
        pos["underwater_roe_streak"] = rng.choice([0, 1, 2, 3]) if rng.random() < 0.4 else _streak(rng, now)
    for key in ("margin_locked_usd", "est_exit_cost_usd", "entry_cost_usd", "cum_funding_usd", "entry_breakeven_hours", "borrow_apr_pct"):
        if key in pos and maybe(0.3):
            v = pos[key]
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                pos[key] = float(v) * rng.choice([0.0, 0.2, 0.5, 2.0, 5.0])
    if maybe(0.25):
        pos["_last_hyst_ms"] = rng.choice([0, now - H, now - 4 * H, now - 30 * H])
    if "live_oracle_div_bps" in pos and maybe(0.3):
        pos["live_oracle_div_bps"] = rng.choice([0.0, 5.0, 25.0, 60.0, 400.0])
    if maybe(0.1):
        pos["split_margin_leg_liquidated"] = True


def mutate_entry_state(st: dict, rng: random.Random, now: int) -> None:
    """Entry focus: free slots, rewrite streak / EWMA maps and thin the spread histories."""
    positions = st.get("positions")
    if isinstance(positions, dict):
        for k in list(positions):
            if rng.random() < 0.4:
                positions.pop(k)
    for name in STREAK_MAPS:
        m = st.get(name)
        if isinstance(m, dict):
            for k in list(m):
                if rng.random() < 0.5:
                    m[k] = _streak(rng, now)
    for name in EWMA_MAPS:
        m = st.get(name)
        if isinstance(m, dict):
            for k, v in list(m.items()):
                if isinstance(v, (int, float)) and not isinstance(v, bool) and rng.random() < 0.4:
                    m[k] = float(v) * rng.choice([-1.0, 0.0, 0.3, 0.7, 1.5, 3.0])
    for name in ("apr_history_by_key", "spread_history_by_key", "funding_history_by_symbol"):
        m = st.get(name)
        if isinstance(m, dict):
            for k, v in list(m.items()):
                if isinstance(v, list) and v and rng.random() < 0.4:
                    m[k] = v[-rng.choice([1, 2, 3, 6]):] if rng.random() < 0.5 else []
    if rng.random() < 0.2:
        st["last_tick_ms"] = 0


def mutate_cfg(cfg: dict, rng: random.Random) -> None:
    f = cfg["f"]
    pattern = ENTRY_CFG_RE if FOCUS == "entry" else CFG_RE
    for k, v in list(f.items()):
        if not pattern.search(k) or rng.random() > 0.3:
            continue
        if isinstance(v, bool):
            f[k] = not v
        elif isinstance(v, int):
            f[k] = rng.choice([0, 1, 2, 3, max(0, v * 2), max(0, v // 2)])
        elif isinstance(v, float):
            f[k] = rng.choice([0.0, v * 0.5, v * 2.0, -abs(v), abs(v) + 5.0, 24.0, 1.0])


def mutate_quotes(obj: object, rng: random.Random, factor: dict) -> None:
    if isinstance(obj, list):
        for x in obj:
            mutate_quotes(x, rng, factor)
    elif isinstance(obj, dict):
        if set(obj) == {"__fetcher__"}:
            return
        if "__dc__" in obj and "f" in obj and obj["__dc__"].endswith("Config"):
            return
        fields = obj.get("f") if "__dc__" in obj else obj
        if isinstance(fields, dict):
            for k, v in list(fields.items()):
                if k in FUND_KEYS and isinstance(v, (int, float)) and not isinstance(v, bool) and rng.random() < 0.6:
                    fields[k] = float(v) * factor.setdefault(id(fields), rng.choice([-2.0, -1.0, -0.3, 0.0, 0.3, 0.7, 1.5, 3.0]))
                else:
                    mutate_quotes(v, rng, factor)


def mutate(base: dict, rng: random.Random) -> dict:
    if base["call"] == mm_golden_mutations.CALL:
        return mm_golden_mutations.mutate(base, rng)
    if base["call"] == micro_alpha_golden_mutations.CALL:
        return micro_alpha_golden_mutations.mutate(base, rng)
    sc = copy.deepcopy(base)
    now = int(sc["now_ms"]) + rng.choice([0, 1, 4, 4, 9, 25]) * H
    sc["now_ms"] = now
    if "now_ms" in sc["kwargs"]:
        sc["kwargs"]["now_ms"] = now
    for rel, spec in sc["files"].items():
        if "__text__" in spec and rel.endswith("state.json"):
            try:
                st = json.loads(spec["__text__"])
            except json.JSONDecodeError:
                continue
            if FOCUS == "entry":
                mutate_entry_state(st, rng, now)
            for pos in (st.get("positions") or {}).values():
                if isinstance(pos, dict):
                    mutate_position(pos, rng, now)
            if isinstance(st.get("low_apr_streaks"), dict) and rng.random() < 0.3:
                for k in list(st["low_apr_streaks"]):
                    st["low_apr_streaks"][k] = _streak(rng, now)
            spec["__text__"] = json.dumps(st)
    if rng.random() < 0.8 and isinstance(sc["kwargs"].get("cfg"), dict):
        mutate_cfg(sc["kwargs"]["cfg"], rng)
    if rng.random() < 0.7:
        mutate_quotes({k: v for k, v in sc["kwargs"].items() if k != "cfg"}, rng, {})
    sc.pop("test", None)
    return sc


def chain(base: dict) -> dict | None:
    """Second tick: inputs are the files the first tick left behind, 4h later."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "r"
        try:
            render_scenario(base, root)
            files = capture_files(root)
        except Exception:  # noqa: BLE001
            return None
    for spec in files.values():
        if "__text__" in spec:
            spec["__text__"] = spec["__text__"].replace(str(root), ROOT_TOKEN)
    sc = copy.deepcopy(base)
    sc["files"] = files
    sc["now_ms"] = int(base["now_ms"]) + 4 * H
    if "now_ms" in sc["kwargs"]:
        sc["kwargs"]["now_ms"] = sc["now_ms"]
    return sc


_RANGES: dict[str, tuple[str, int, int]] = {}


def _init() -> None:
    _block_network()
    _RANGES.update(_tick_ranges())


def _alarm(_signum: int, _frame: Any) -> None:
    raise TimeoutError("carry tick replay took longer than 60s")


def _baseline_one(args: tuple[str, dict[str, Any], Path]) -> tuple[str, str, list[int] | None, str]:
    sid, sc, out_dir = args
    signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(60)
    try:
        with tempfile.TemporaryDirectory() as tmp:
            hits, text = _covered(sc, _RANGES[sc["call"]], Path(tmp) / "r")
    except Exception as exc:  # noqa: BLE001 - a failing mutation is recorded, not fatal
        return sid, sc["call"], None, type(exc).__name__
    finally:
        signal.alarm(0)
    # Keep the key order of the rendered scenario: maps with "btc" and "BTC" depend on it.
    (out_dir / "sc" / f"{sid}.json.gz").write_bytes(gzip.compress(json.dumps(sc).encode()))
    (out_dir / "out" / f"{sid}.txt.gz").write_bytes(gzip.compress(text.encode()))
    return sid, sc["call"], sorted(hits), "ok"


def _compare_one(path: str) -> tuple[str, str]:
    p = Path(path)
    sid = p.name.split(".")[0]
    sc = json.loads(gzip.decompress(p.read_bytes()))
    expected = gzip.decompress((p.parent.parent / "out" / f"{sid}.txt.gz").read_bytes()).decode()
    signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(60)
    try:
        with tempfile.TemporaryDirectory() as tmp:
            actual = render_scenario(sc, Path(tmp) / "r")
    except Exception as exc:  # noqa: BLE001 - reported as a difference
        return sid, f"ERROR {type(exc).__name__}: {exc}"
    finally:
        signal.alarm(0)
    if actual == expected:
        return sid, "same"
    mismatch = first_mismatch(json.loads(expected), json.loads(actual))
    return sid, "close" if mismatch is None else f"DIFF {sc['call']} {mismatch}"


def baseline(record_dir: Path, out_dir: Path, variants: int = 12, workers: int = 8) -> None:
    (out_dir / "sc").mkdir(parents=True, exist_ok=True)
    (out_dir / "out").mkdir(parents=True, exist_ok=True)
    _init()
    bases: list[dict[str, Any]] = []
    seen: set[str] = set()
    for p in sorted(record_dir.glob("*.json")):
        sc = json.loads(p.read_text(encoding="utf-8"))
        digest = hashlib.sha256(json.dumps({a: b for a, b in sc.items() if a != "test"}, sort_keys=True).encode()).hexdigest()
        if digest in seen:
            continue
        seen.add(digest)
        bases.append(sc)
        second = chain(sc)
        if second is not None:
            bases.append(second)
    jobs = [
        (f"{bi:04d}_{v:02d}", mutate(base, random.Random(f"{bi}-{v}")), out_dir)
        for bi, base in enumerate(bases)
        for v in range(variants)
    ]
    print(f"bases={len(bases)} mutations={len(jobs)}", flush=True)
    cov: dict[str, Any] = {}
    # spawn, not fork: the ticks use thread pools and a forked worker can inherit a held lock.
    with mp.get_context("spawn").Pool(workers, initializer=_init) as pool:
        for sid, call, hits, status in pool.imap_unordered(_baseline_one, jobs, chunksize=4):
            cov[sid] = {"call": call, "hits": hits, "status": status}
    (out_dir / "coverage.json").write_text(json.dumps(cov), encoding="utf-8")
    print(Counter(v["status"] for v in cov.values()))


def compare(out_dir: Path, workers: int = 8) -> int:
    paths = sorted(str(p) for p in (out_dir / "sc").glob("*.json.gz"))
    counts: Counter[str] = Counter()
    bad: list[tuple[str, str]] = []
    with mp.get_context("spawn").Pool(workers, initializer=_block_network) as pool:
        for sid, status in pool.imap_unordered(_compare_one, paths, chunksize=8):
            counts[status.split(" ")[0]] += 1
            if status not in ("same", "close"):
                bad.append((sid, status))
    print(counts)
    for sid, status in sorted(bad)[:40]:
        print(sid, status[:300])
    return 1 if bad else 0


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "baseline" and len(sys.argv) >= 4:
        baseline(Path(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else 12)
    elif cmd == "compare" and len(sys.argv) == 3:
        sys.exit(compare(Path(sys.argv[2])))
    else:
        sys.exit(__doc__)
