"""The worker's side of the fund's portfolios: the minute risk watch, and when the portfolio job runs.

``hl_quant.scheduler`` owns the threads, locks and job registry; this module owns what the portfolios need
from them, so the scheduler module itself does not grow (``tests/invariants/test_root_module_ratchet.py``):

* :func:`watch_paper_risk_once` - one pass of the minute watch: the live fund and every watched virtual
  portfolio are marked on the same live mids. An urgent live fund gets its allocator run first; an urgent virtual
  portfolio gets an out-of-cycle tick of its own, on another thread, and never wakes the live fund's job.
* :func:`start_fund_portfolios` - the portfolio job right after a successful fund tick (trigger ``chained``).
* :func:`tick_urgent_portfolios` - the ``--only <id> --live`` run of the portfolio job, rate-limited.

The scheduler is passed in (duck-typed); the run-trigger vocabulary comes from ``common.run_triggers``, so
this package never imports the scheduler (``test_architecture_boundaries``).
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import sys
import threading
import time
from typing import Any

from hl_quant.common.portfolio_store import portfolio_store
from hl_quant.common.run_triggers import RUN_TRIGGER_CHAINED, RUN_TRIGGER_DEFERRED_RETRY, RUN_TRIGGER_RISK_WATCH

ALLOCATOR_JOB = "autopilot_allocator"
FUND_PORTFOLIOS_JOB = "fund_portfolios"
FUND_PORTFOLIOS_SCRIPT = "scripts/analytics/run_hl_fund_portfolios_tick.py"
# An urgent virtual portfolio is ticked at most this often (a failing tick must not retry every minute).
URGENT_PORTFOLIO_MIN_INTERVAL_S = 600.0
CHAIN_POLL_S = 0.5


def fund_portfolios_command(py: str, root: Path, data_dir: Path) -> list[str]:
    return [py, str(root / FUND_PORTFOLIOS_SCRIPT), "--data-root", str(data_dir / "paper")]


def _job(scheduler: Any) -> Any | None:
    return next((j for j in scheduler.jobs if j.name == FUND_PORTFOLIOS_JOB), None)


def start_fund_portfolios(scheduler: Any) -> None:
    """Tick the fund's portfolios on the snapshot the allocator just published, off the allocator's thread."""
    job = _job(scheduler)
    if job is None or scheduler._stop_event.is_set() or not job.is_enabled()[0]:
        return

    def _run() -> None:
        # One urgent portfolio may still be ticking; an overlapping run of the job would be skipped, not queued.
        lock = scheduler._job_locks.setdefault(job.name, threading.Lock())
        deadline = time.monotonic() + float(job.timeout_s)
        while lock.locked() and time.monotonic() < deadline and not scheduler._stop_event.wait(CHAIN_POLL_S):
            pass
        scheduler.__dict__["_fund_portfolios_due"] = False
        if not scheduler._stop_event.is_set():
            scheduler.run_job(job, quiet=True, trigger=RUN_TRIGGER_CHAINED)

    scheduler.__dict__["_fund_portfolios_due"] = True  # the urgent queue gives way
    threading.Thread(target=_run, name="hl-fund-portfolios", daemon=True).start()


def live_portfolio_job(job: Any, portfolio_id: str) -> Any:
    """The same job (name, lock, timeout) ticking one portfolio on fresh market data."""
    base_cmd = job.build_command

    def _cmd(root: Path, data_dir: Path, tg: bool) -> list[str]:
        return [*base_cmd(root, data_dir, tg), "--only", portfolio_id, "--live"]

    return replace(job, build_command=_cmd, retries=0, partial="urgent portfolio")


def tick_urgent_portfolios(scheduler: Any, portfolio_ids: list[str], now_ms: int) -> list[str]:
    """Start the out-of-cycle tick of each urgent portfolio not ticked this way within the interval."""
    job = _job(scheduler)
    if job is None or not portfolio_ids or scheduler._stop_event.is_set() or scheduler._is_job_running(job.name):
        return []
    last_by_id: dict[str, int] = scheduler.__dict__.setdefault("_urgent_portfolio_last_ms", {})
    started: list[str] = []
    for pid in portfolio_ids:
        if now_ms - last_by_id.get(pid, 0) < URGENT_PORTFOLIO_MIN_INTERVAL_S * 1000:
            continue
        fund_ticking = scheduler._is_job_running(ALLOCATOR_JOB) or scheduler.__dict__.get("_fund_portfolios_due")
        if scheduler._stop_event.is_set() or fund_ticking or scheduler._is_job_running(job.name):
            # Every portfolio follows on the fund's snapshot, and the next watch pass asks again.
            break
        last_by_id[pid] = now_ms
        print(f"[hl-worker] portfolio {pid} risk watch is urgent; ticking it on fresh prices", flush=True)
        scheduler.run_job(live_portfolio_job(job, pid), quiet=True, trigger=RUN_TRIGGER_RISK_WATCH)
        started.append(pid)
    return started


def start_urgent_portfolios(scheduler: Any, portfolio_ids: list[str], now_ms: int) -> threading.Thread | None:
    """:func:`tick_urgent_portfolios` on its own thread, one queue at a time.

    Dozens of portfolios become urgent together in a sharp move. Ticked on the watch thread they would keep the live
    fund, and every new risk reading, waiting for the whole queue.
    """
    running: threading.Thread | None = scheduler.__dict__.get("_urgent_portfolio_thread")
    if not portfolio_ids or (running is not None and running.is_alive()):
        return None
    thread = threading.Thread(
        target=tick_urgent_portfolios, args=(scheduler, portfolio_ids, now_ms), name="hl-urgent-portfolios", daemon=True
    )
    scheduler.__dict__["_urgent_portfolio_thread"] = thread
    thread.start()
    return thread


def watch_paper_risk_once(scheduler: Any, allocator: Any, client: Any) -> None:
    """One pass of the minute risk watch over the live fund and its watched virtual portfolios."""
    from hl_quant.autopilot.config import HL_INFO_URL
    from hl_quant.autopilot.market_data import builder_venues, fetch_mid_prices
    from hl_quant.autopilot.risk_budget import check_paper_book, held_cta_symbols
    from hl_quant.common.io import read_json_safe

    if not allocator.is_enabled()[0] or scheduler._is_job_running(allocator.name):
        return
    paper = scheduler.paper_dir
    now_ms = int(time.time() * 1000)
    virtual = scheduler._virtual_portfolio_specs()
    held: dict[str, float] = dict(held_cta_symbols(read_json_safe(portfolio_store(paper).state) or {}))
    for spec in virtual:
        held.update(held_cta_symbols(read_json_safe(portfolio_store(paper, spec.id).state) or {}))
    mids = fetch_mid_prices(client, HL_INFO_URL, builder_venues(held), max_attempts=1)
    urgent = check_paper_book(paper, now_ms=now_ms, mids=mids)
    # Each virtual portfolio's next tick reads its own watch (loss budget, defensive / freeze modes).
    urgent_virtual: list[str] = []
    for spec in virtual:
        try:
            if check_paper_book(paper, now_ms=now_ms, mids=mids, portfolio_id=spec.id, policy=spec.policy):
                urgent_virtual.append(spec.id)
        except Exception as exc:  # noqa: BLE001 - one portfolio's watch must not stop the fund's
            print(f"[hl-worker] risk watch of portfolio {spec.id} failed ({type(exc).__name__})", file=sys.stderr, flush=True)
    with scheduler._status_lock:
        entry = scheduler._state[allocator.name]
        deferred, runs_ok = bool(entry.get("deferred_for")), entry.get("runs_ok")
    if (urgent or deferred) and not scheduler._stop_event.is_set():
        # Keep sampling once per minute instead of blocking the watcher behind an active writer.
        deps, wait_s = scheduler._dependency_spec(allocator.name)
        if wait_s <= 0 or not any(scheduler._is_job_running(name) for name in deps):
            # An urgent risk budget wins over a deferred slot when both hold.
            run_trigger = RUN_TRIGGER_RISK_WATCH if urgent else RUN_TRIGGER_DEFERRED_RETRY
            scheduler.run_job(allocator, quiet=True, trigger=run_trigger)
    with scheduler._status_lock:
        fund_ticked = scheduler._state[allocator.name].get("runs_ok") != runs_ok
    if not fund_ticked:  # after a fund tick the chained job ticks every portfolio on its snapshot
        start_urgent_portfolios(scheduler, urgent_virtual, now_ms)


__all__ = [
    "FUND_PORTFOLIOS_JOB",
    "URGENT_PORTFOLIO_MIN_INTERVAL_S",
    "fund_portfolios_command",
    "live_portfolio_job",
    "start_fund_portfolios",
    "start_urgent_portfolios",
    "tick_urgent_portfolios",
    "watch_paper_risk_once",
]
