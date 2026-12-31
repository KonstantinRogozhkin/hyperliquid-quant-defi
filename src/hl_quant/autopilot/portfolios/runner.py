"""Tick every virtual portfolio of the fund on the market snapshot of the live fund's tick.

The live Autopilot tick runs first and fills a market snapshot (daily closes, mids, funding). The child books'
files are then frozen once (``freeze_inputs``: a copy of the inventory every tick reads, checked against
concurrent writers), and each enabled virtual portfolio runs the same Autopilot tick in its own state directory
with its own capital and policy, on that copy and on one shared reading of the child sleeves. So every portfolio
of a run, the forward-trial arms included, sees the same inputs and their tracks can be compared day by day.

After the ticks the worker stores each portfolio's leaderboard row (``performance.json``) and its child-cost
stress (``cost_stress.json``), and rebuilds the forward-trial summary (:mod:`.cohort`). No network calls, no
orders, and nothing is written outside ``<data_root>/hl_portfolios``.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import time
from typing import Any

from hl_quant.autopilot.config import AutopilotConfig, logger
from hl_quant.autopilot.portfolios.cohort import (
    AI_ARENA_COHORT,
    child_costs,
    cohort_arms,
    record_cost_stress,
    write_ai_arena_summary,
    write_trial_summary,
)
from hl_quant.autopilot.portfolios.funding_study import STUDIES, funding_report
from hl_quant.autopilot.portfolios.spec import PORTFOLIOS_DIR, PortfolioSpec
from hl_quant.autopilot.portfolios.v6_inputs import arm_inputs, prepare_sleeves
from hl_quant.common.v6_books import BOOKS, V6_ARMS
from hl_quant.autopilot.portfolios.v3_lab import ARMS, lab_report
from hl_quant.autopilot.tick import run_autopilot_tick
from hl_quant.autopilot.tick_inputs import _read_tick_sleeves
from hl_quant.autopilot.trial_inputs import freeze_inputs
from hl_quant.common.io import dict_or_empty, write_json_atomic
from hl_quant.common.num import as_float, as_int
from hl_quant.common.portfolio_store import portfolio_store
from hl_quant.domain.sleeve_pnl import SleevePnl
from hl_quant.hl_portfolio_netting import extract_sleeve_exposures_per_usd, frozen_exposure_cache
from hl_quant.log_safety import safe_exc_summary

# A child book written while its files are copied spoils the snapshot; the copy is retried this many times.
FREEZE_ATTEMPTS = 3
TICK_SNAPSHOT_VERSION = 1
_FROZEN_PREFIX = ".frozen-"
_RUN_INPUTS_PREFIX = f"{_FROZEN_PREFIX}run-"
# A copy no run can still be using (the longest job is far shorter): its process was killed before it could clean up.
FROZEN_LEFTOVER_MS = 24 * 3_600_000
# A snapshot older than this is not ticked on: the primary fund stopped ticking, and stale prices would
# only add a misleading point to every portfolio's track.
TICK_SNAPSHOT_MAX_AGE_MS = 3 * 3_600_000


def write_tick_snapshot(data_root: Path, *, ts_ms: int, market: dict[str, Any], cfg: AutopilotConfig) -> Path:
    """Publish the primary tick's market snapshot and config for the fund-portfolio job (immutable per tick)."""
    path = portfolio_store(data_root).tick_snapshot
    write_json_atomic(path, {"version": TICK_SNAPSHOT_VERSION, "ts_ms": int(ts_ms), "market": market, "cfg": cfg.to_dict()})
    return path


def read_tick_snapshot(data_root: Path, *, now_ms: int) -> tuple[int, dict[str, Any], AutopilotConfig] | None:
    """``(ts_ms, market, cfg)`` of the primary's last tick, or ``None`` when missing, malformed or stale."""
    from hl_quant.common.io import read_json_safe

    doc = read_json_safe(portfolio_store(data_root).tick_snapshot)
    if not isinstance(doc, dict) or doc.get("version") != TICK_SNAPSHOT_VERSION:
        return None
    ts_ms = as_int(doc.get("ts_ms"))
    market = doc.get("market")
    raw_cfg = doc.get("cfg")
    if ts_ms <= 0 or not isinstance(market, dict) or not market.get("closes") or not isinstance(raw_cfg, dict):
        return None
    if now_ms - ts_ms > TICK_SNAPSHOT_MAX_AGE_MS:
        return None
    return ts_ms, market, AutopilotConfig.from_dict(raw_cfg)


def run_portfolio_tick_live(data_root: Path, cfg: AutopilotConfig, spec: PortfolioSpec, *, now_ms: int) -> dict[str, Any]:
    """Out-of-cycle tick of one virtual portfolio on fresh market data (its minute risk watch asked for it).

    Like the primary fund's urgent tick it fetches its own market data and reads the child books as they
    are. The live fund is never touched.
    """
    if spec.is_primary or not spec.enabled:
        raise ValueError(f"{spec.id} is not an enabled virtual portfolio")
    if spec.id in V6_ARMS:
        # An urgent tick can refresh coin histories. Give it a private writable copy, even for A and B.
        with frozen_inputs(data_root, {}) as frozen:
            return _tick_one(data_root, frozen, cfg, {}, None, child_costs(frozen), spec, now_ms)
    return _tick_one(data_root, Path(data_root), cfg, {}, None, child_costs(Path(data_root)), spec, now_ms)


@contextmanager
def frozen_inputs(data_root: Path, market: dict[str, Any]) -> Iterator[Path]:
    """A read-only copy of the files the tick reads, under ``hl_portfolios`` (same filesystem, dot-named)."""
    base = Path(data_root) / PORTFOLIOS_DIR
    base.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, FREEZE_ATTEMPTS + 1):
        with TemporaryDirectory(dir=base, prefix=_FROZEN_PREFIX) as tmp:
            frozen = Path(tmp)
            try:
                freeze_inputs(Path(data_root), frozen, market)
            except RuntimeError:
                if attempt == FREEZE_ATTEMPTS:
                    raise
                continue
            with frozen_exposure_cache(frozen):
                yield frozen
            return


def _is_leftover(copy: Path) -> bool:
    try:
        return time.time() * 1000.0 - copy.stat().st_mtime * 1000.0 > FROZEN_LEFTOVER_MS
    except OSError:  # another process removed it
        return False


@contextmanager
def run_inputs(data_root: Path, market: dict[str, Any], *, now_ms: int) -> Iterator[tuple[Path, Callable[[], None]]]:
    """``(frozen copy, finished)`` for one run of the portfolio job on the snapshot of ``now_ms``.

    A deploy can kill the run halfway. The copy therefore stays on disk until ``finished()`` is called: the next
    run on the same snapshot gives the remaining arms the inputs the first ones had, not the books of a later
    moment. The job lock allows one run at a time, so a copy of any other snapshot is a leftover. An unnamed copy may
    belong to the AI Council, which runs beside this job: only an old one is a leftover.
    """
    base = Path(data_root) / PORTFOLIOS_DIR
    kept = base / f"{_RUN_INPUTS_PREFIX}{now_ms}"
    for old in base.glob(f"{_FROZEN_PREFIX}*"):
        if old != kept and (old.name.startswith(_RUN_INPUTS_PREFIX) or _is_leftover(old)):
            shutil.rmtree(old, ignore_errors=True)
    if not kept.is_dir():
        with frozen_inputs(data_root, market) as frozen:
            # Renamed only when complete, so a half-made copy is never reused.
            frozen.rename(kept)
            frozen.mkdir()
    done = False

    def finished() -> None:
        nonlocal done
        done = True

    with frozen_exposure_cache(kept):
        yield kept, finished
    if done:
        shutil.rmtree(kept, ignore_errors=True)


def run_portfolio_ticks(
    data_root: Path,
    cfg: AutopilotConfig,
    market: dict[str, Any],
    specs: list[PortfolioSpec],
    *,
    now_ms: int,
) -> dict[str, Any]:
    """Tick each enabled virtual portfolio. One failing portfolio never stops the others."""
    if not market or not market.get("closes"):
        raise ValueError("Portfolio ticks need the market snapshot of the fund tick")
    todo = [spec for spec in specs if not spec.is_primary and spec.enabled]
    if not todo:
        return {}
    results: dict[str, Any] = {}
    exposures: dict[str, dict[str, float]] = {}
    books: dict[str, SleevePnl] = {}
    with run_inputs(data_root, deepcopy(market), now_ms=now_ms) as (frozen, finished):
        # One reading of the child books for every portfolio of this run.
        sleeves = _read_tick_sleeves(frozen, cfg)
        costs = child_costs(frozen)
        for spec in todo:
            results[spec.id] = _tick_one(data_root, frozen, cfg, market, sleeves, costs, spec, now_ms)
        if cohort_arms(todo, AI_ARENA_COHORT):
            from hl_quant.autopilot.ai_council.packet import read_book_ledgers

            books = read_book_ledgers(frozen)
            exposures, _ = extract_sleeve_exposures_per_usd(
                frozen,
                cta_state=dict_or_empty((portfolio_store(data_root).read_state() or {}).get("cta_state")),
                include_hedges=True,
            )
        # A failed arm is retried on this snapshot; it must then read what the others read.
        if all(r.get("status") != "failed" for r in results.values()):
            finished()
    write_json_atomic(
        data_root / PORTFOLIOS_DIR / "last_run.json",
        {"ts_ms": now_ms, "portfolios": results},
    )
    if all(pid in results for pid in ARMS):
        try:
            write_json_atomic(data_root / PORTFOLIOS_DIR / "v3_lab.json", lab_report(data_root, now_ms))
        except Exception as exc:  # noqa: BLE001 - a missing research ledger must not interrupt other portfolios
            logger.warning("V3 lab summary failed: %s", safe_exc_summary(exc))
    for study, arms in STUDIES.items():
        if not all(pid in results for pid in arms):
            continue
        try:
            write_json_atomic(data_root / PORTFOLIOS_DIR / f"{study}.json", funding_report(data_root, now_ms, arms))
        except Exception as exc:  # noqa: BLE001 - independent research must never interrupt existing cohorts
            logger.warning("%s failed: %s", study, safe_exc_summary(exc))
    if cohort_arms(todo):
        try:
            write_trial_summary(data_root, todo)
        except Exception as exc:  # noqa: BLE001 - the summary is rebuilt from the ledgers on the next run
            logger.warning("forward trial summary failed: %s", safe_exc_summary(exc))
    if cohort_arms(todo, AI_ARENA_COHORT):
        try:
            write_ai_arena_summary(data_root, todo)
        except Exception as exc:  # noqa: BLE001 - the summary is rebuilt from the ledgers on the next run
            logger.warning("ai arena summary failed: %s", safe_exc_summary(exc))
        try:
            from hl_quant.autopilot.ai_council.packet import build_fund_state_packet, record_episode_snapshot

            arena_specs = list(cohort_arms(todo, AI_ARENA_COHORT).values())
            arena_policy = arena_specs[0].policy if arena_specs else None
            ep_cfg = arena_policy.configure(cfg) if arena_policy is not None else cfg
            primary_state = portfolio_store(data_root).read_state() or {}
            pkt = build_fund_state_packet(
                sleeves=sleeves,
                state=primary_state,
                cfg=ep_cfg,
                policy=arena_policy,
                ts_ms=now_ms,
                sleeve_exposures=exposures,
                btc_dvol=market.get("btc_dvol") if isinstance(market, dict) else None,
                daily_closes=(market.get("closes") or market.get("closes_map")) if isinstance(market, dict) else None,
                books=books,
            )
            # The :55 repeat of this snapshot reads the books later than the tick did, and by then the file may hold
            # the packet the models answered.
            record_episode_snapshot(data_root, pkt, ts_ms=now_ms, overwrite=False)
        except Exception as exc:  # noqa: BLE001 - episode archiving must never break portfolio ticks
            logger.warning("ai arena episode recording failed: %s", safe_exc_summary(exc))
    return results


def _tick_one(
    data_root: Path,
    frozen: Path,
    cfg: AutopilotConfig,
    market: dict[str, Any],
    sleeves: dict[str, dict[str, Any]] | None,
    costs: dict[str, float],
    spec: PortfolioSpec,
    now_ms: int,
) -> dict[str, Any]:
    store = portfolio_store(data_root, spec.id)
    own_cfg = replace(cfg, starting_capital_usd=spec.capital_usd or cfg.starting_capital_usd)
    started = time.monotonic()
    try:
        with arm_inputs(data_root, frozen, spec.id) as view:
            if spec.id in BOOKS:
                sleeves = prepare_sleeves(view, spec.id, now_ms, _read_tick_sleeves(view, own_cfg), store.read_state() or {})
                costs = child_costs(view)
            res = run_autopilot_tick(
                data_root=view,
                state_dir=store.root,
                cfg=own_cfg,
                now_ms=now_ms,
                # An empty snapshot makes the tick fetch fresh market data (the out-of-cycle path).
                market_snapshot=deepcopy(market),
                sleeve_snapshot=deepcopy(sleeves) if sleeves is not None else None,
                risk_policy=spec.policy,
            )
    except Exception as exc:  # noqa: BLE001 - a research portfolio must not break the fund job
        logger.warning("portfolio %s tick failed: %s", spec.id, safe_exc_summary(exc))
        return {"status": "failed", "error": type(exc).__name__}
    state = res.get("state") or {}
    if str(res.get("status") or "ok") != "duplicate_tick_skipped":
        try:
            record_cost_stress(store, costs)
        except Exception as exc:  # noqa: BLE001 - an unpriced interval only weakens the cost stress
            logger.warning("portfolio %s cost stress failed: %s", spec.id, safe_exc_summary(exc))
        try:
            # The compare page reads this snapshot instead of rebuilding the curve on every request.
            from hl_quant.hl_portfolio_compare import write_virtual_performance

            write_virtual_performance(data_root, spec)
        except Exception as exc:  # noqa: BLE001 - the API falls back to computing it on request
            logger.warning("portfolio %s performance snapshot failed: %s", spec.id, safe_exc_summary(exc))
    lost = dict_or_empty(state.get("risk_telemetry")).get("frozen_books")
    return {
        **({"frozen_books": sorted(lost)} if lost else {}),
        "status": str(res.get("status") or "ok"),
        "last_tick_ms": as_int(state.get("last_tick_ms")),
        "net_equity_usd": round(as_float(state.get("net_equity_usd")), 2),
        "seconds": round(time.monotonic() - started, 3),
    }


__all__ = [
    "FREEZE_ATTEMPTS",
    "TICK_SNAPSHOT_MAX_AGE_MS",
    "frozen_inputs",
    "read_tick_snapshot",
    "run_portfolio_tick_live",
    "run_portfolio_ticks",
    "write_tick_snapshot",
]
