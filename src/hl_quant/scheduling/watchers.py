"""Background watchers: reserve peg quotes, the paper risk watch and the live stop watch."""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
import sys
import time
from typing import Any

from hl_quant.common.run_triggers import RUN_TRIGGER_LIVE_STOP
from hl_quant.scheduling.base import SchedulerBase
from hl_quant.scheduling.commands import xs_sleeve_exit_only_cmd
from hl_quant.scheduling.specs import _XS_INDIVIDUAL_JOB_NAMES, JobSpec

# A live-stop tick that failed or never ran executed no stop: try again after this instead of the full cooldown.
LIVE_STOP_RETRY_MS = 60_000
# How long after its slot a scheduled tick may still wait for the main loop, which polls every 15 s. An
# exit-only tick started in that window holds the job's run lock: the scheduled one would be skipped as
# overlapping, which costs the book its whole hour.
SLOT_PICKUP_MS = 60_000


class LiveStopScanError(RuntimeError):
    """Some books could not be checked; the others were. The message names each book and its error type."""


class WatchersMixin(SchedulerBase):
    """Daemon threads that act between cron slots (started by ``run_forever``)."""

    def _watch_reserve_peg(self, allocator: JobSpec) -> None:
        """Keep slow EVM RPC retries off the price watcher and allocator threads."""
        from hl_quant.autopilot.reserve_guard import sample_peg
        from hl_quant.common.http import make_client

        with make_client(timeout=5.0, retries=1) as client:
            while not self._stop_event.is_set():
                started = time.monotonic()
                try:
                    if allocator.is_enabled()[0]:
                        sample_peg(self.paper_dir, client)
                except Exception as exc:
                    print(f"[hl-worker] reserve quote failed ({type(exc).__name__})", file=sys.stderr, flush=True)
                self._stop_event.wait(max(1.0, 60.0 - (time.monotonic() - started)))

    def _watch_issuer_prices(self, allocator: JobSpec) -> None:
        """Read the stablecoins behind the held PTs every ten minutes; a broken one wakes the risk watch at once.

        Each round also refreshes the swap cost of one PT series, after the prices: a stop never waits for it.
        """
        from hl_quant.apps.issuer_watch import sample_issuer_prices
        from hl_quant.apps.pt_quotes import sample_pt_series
        from hl_quant.common.http import make_client
        from hl_quant.portfolio.issuer_peg import SAMPLE_INTERVAL_MS

        with make_client(timeout=20.0, retries=1) as client:
            while not self._stop_event.is_set():
                started = time.monotonic()
                try:
                    if allocator.is_enabled()[0] and (due := sample_issuer_prices(self.paper_dir, client)):
                        print(f"[hl-worker] depeg stop due for {','.join(due)}; ticking the fund", flush=True)
                        self._risk_wakeup.set()
                except Exception as exc:
                    print(f"[hl-worker] issuer prices failed ({type(exc).__name__})", file=sys.stderr, flush=True)
                try:
                    if allocator.is_enabled()[0]:
                        sample_pt_series(self.paper_dir, client)
                except Exception as exc:
                    print(f"[hl-worker] PT quotes failed ({type(exc).__name__})", file=sys.stderr, flush=True)
                self._stop_event.wait(max(1.0, SAMPLE_INTERVAL_MS / 1000.0 - (time.monotonic() - started)))

    def _virtual_portfolio_specs(self) -> list[Any]:
        from hl_quant.autopilot.portfolios.spec import watched_portfolio_specs

        return watched_portfolio_specs(self.root_dir / "config", self.paper_dir)

    def _watch_paper_risk(self, allocator: JobSpec) -> None:
        """Wake after a child ledger update or after one minute, whichever comes first."""
        from hl_quant.autopilot.portfolios.worker import watch_paper_risk_once
        from hl_quant.common.http import make_client

        with make_client(timeout=5.0, retries=1) as client:
            while not self._stop_event.is_set():
                self._risk_wakeup.clear()
                started = time.monotonic()
                try:
                    watch_paper_risk_once(self, allocator, client)
                except Exception as exc:
                    print(f"[hl-worker] paper risk watch failed ({type(exc).__name__})", file=sys.stderr, flush=True)
                self._risk_wakeup.wait(max(1.0, 60.0 - (time.monotonic() - started)))

    @staticmethod
    def _exit_only_job(job: JobSpec) -> JobSpec:
        """The same book job (name, locks, timeout) running its ``--exit-only`` tick."""
        base_cmd = job.build_command

        def _cmd(root: Path, data_dir: Path, tg: bool) -> list[str]:
            cmd = list(base_cmd(root, data_dir, tg))
            return cmd if "--exit-only" in cmd else [*cmd, "--exit-only"]

        return replace(job, build_command=_cmd, retries=0, partial="exit-only")

    @staticmethod
    def _combiner_exit_only_job(combiner: JobSpec, book: str) -> JobSpec:
        """The combiner job (its name and run lock) running the stops of one of its books only."""

        def _cmd(root: Path, data_dir: Path, _tg: bool) -> list[str]:
            return xs_sleeve_exit_only_cmd(root, data_dir, book)

        return replace(combiner, build_command=_cmd, retries=0, partial=f"exit-only {book}")

    def live_stop_jobs(self) -> dict[str, tuple[JobSpec, JobSpec]]:
        """Watched book -> (job whose cadence and run lock the book follows, its exit-only job).

        With ``HL_USE_XS_META_COMBINER`` the books have no job of their own: ``xs_meta_combiner`` ticks
        them all, so it stands in for each one.
        """
        from hl_quant.live_stop_watch import LIVE_STOP_BOOKS

        jobs = {j.name: j for j in self.jobs}
        out: dict[str, tuple[JobSpec, JobSpec]] = {}
        combiner = jobs.get("xs_meta_combiner")
        for book in LIVE_STOP_BOOKS:
            own = jobs.get(book)
            if own is not None:
                out[book] = (own, self._exit_only_job(own))
            elif combiner is not None and book in _XS_INDIVIDUAL_JOB_NAMES:
                out[book] = (combiner, self._combiner_exit_only_job(combiner, book))
        return out

    def _slot_waits_for_pickup(self, job: JobSpec, now_utc: datetime) -> bool:
        """The job's slot has just come and the main loop has not started it: that tick runs the stops itself."""
        slot = job.next_run_utc(now_utc - timedelta(milliseconds=SLOT_PICKUP_MS))
        started = self._last_started_dt.get(job.name)
        return slot <= now_utc and (started is None or started < slot)

    def _exchange_marks(self, now_ms: int) -> Any | None:
        """Mark prices as the exit-only tick reads them, or ``None`` when the exchange does not answer."""
        from hl_quant.apps.xsec.market import HL_INFO_URL, _parse_meta_and_asset_ctxs
        from hl_quant.common.http import make_client
        from hl_quant.hl_live_marks import LiveMarks

        try:
            with make_client(timeout=5.0, retries=1) as client:
                resp = client.post(HL_INFO_URL, json={"type": "metaAndAssetCtxs"})
                resp.raise_for_status()
                ctxs = _parse_meta_and_asset_ctxs(resp.json())
        except Exception as exc:
            print(f"[hl-worker] exchange marks failed ({type(exc).__name__})", file=sys.stderr, flush=True)
            return None
        mids = {coin: float(ctx["mark_px"]) for coin, ctx in ctxs.items()}
        if not mids:
            return None
        return LiveMarks(now_ms=now_ms, snapshot_ts_ms=now_ms, ws_connected=True, source="exchange_marks", mids=mids)

    def check_live_stops_once(self, now_ms: int | None = None) -> list[str]:
        """One pass of the live stop watch; returns the books it started an exit-only tick for.

        The live price is the middle of the order book, the tick acts on the exchange's mark price. A tick for a
        breach that the mark does not show yet closes nothing, but it moves ``last_tick_ms`` and starts the
        cooldown, so the book would go unwatched for 15 minutes. Such a breach is checked again on the next pass.

        Raises ``LiveStopScanError`` at the end if a book could not be checked; the others have been served by then.
        """
        from hl_quant.hl_live_marks import load_live_marks
        from hl_quant.live_stop_watch import TRIGGER_COOLDOWN_MS, scan_books

        now = int(time.time() * 1000) if now_ms is None else int(now_ms)
        jobs = {book: pair for book, pair in self.live_stop_jobs().items() if pair[0].is_enabled()[0]}
        if not jobs:
            return []
        marks = load_live_marks(self.paper_dir, now_ms=now)
        now_utc = datetime.fromtimestamp(now / 1000.0, tz=timezone.utc)

        def _next_slot_ms(name: str) -> int | None:
            try:
                return int(jobs[name][0].next_run_utc(now_utc).timestamp() * 1000)
            except Exception:
                return None

        failed: dict[str, str] = {}

        def _scan(prices: Any) -> list[tuple[str, Any]]:
            """One book at a time: a broken state must not take the stops of the other books with it."""
            found: list[tuple[str, Any]] = []
            for name in jobs:
                try:
                    found += scan_books(
                        self.paper_dir,
                        prices,
                        now_ms=now,
                        job_names=[name],
                        next_slot_ms=_next_slot_ms,
                        last_trigger_ms=self._live_stop_last_ms,
                        is_running=lambda book: self._is_job_running(jobs[book][0].name)
                        or self._slot_waits_for_pickup(jobs[book][0], now_utc),
                    )
                except Exception as exc:
                    failed[name] = type(exc).__name__
            return found

        breaches = _scan(marks)
        exchange_marks = self._exchange_marks(now) if breaches else None
        confirmed = {name for name, _ in (breaches if exchange_marks is None else _scan(exchange_marks))}
        started: list[str] = []
        for name, breach in breaches:
            if self._stop_event.is_set():
                break
            if name not in confirmed:
                print(f"[hl-worker] live stop breach in {name}: {breach.summary()}; mark price inside", flush=True)
                continue
            self._live_stop_last_ms[name] = now
            print(f"[hl-worker] live stop breach in {name}: {breach.summary()}; running exit-only tick", flush=True)
            job = jobs[name][1]
            last_start = self._last_started_dt.get(job.run_key)
            rc = self.run_job(job, quiet=True, trigger=RUN_TRIGGER_LIVE_STOP)
            if rc != 0 or self._last_started_dt.get(job.run_key) == last_start:
                # The tick failed, or a busy lock skipped it (rc 0): the stop is still open.
                self._live_stop_last_ms[name] = now - TRIGGER_COOLDOWN_MS + LIVE_STOP_RETRY_MS
            started.append(name)
        if failed:
            raise LiveStopScanError(", ".join(f"{name}: {error}" for name, error in sorted(failed.items())))
        return started

    def _note_live_stop_pass(self, error: str | None) -> None:
        """Keep the outcome of one pass for the status file (``live_stop_watch``), from where it is exported."""
        prev = self._live_stop_watch or {}
        now = datetime.now(tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        self._live_stop_watch = {
            "last_ok_utc": prev.get("last_ok_utc") if error else now,
            "failed_passes": int(prev.get("failed_passes", 0)) + 1 if error else 0,
            "last_error": error,
        }

    def _watch_live_stops(self) -> None:
        """Check paper-book stops against live prices between ticks (see ``hl_quant.live_stop_watch``)."""
        from hl_quant.live_stop_watch import POLL_SECONDS

        self._note_live_stop_pass(None)  # the age of the last good pass counts from the start of the watch
        while not self._stop_event.is_set():
            started = time.monotonic()
            error: str | None = None
            try:
                self.check_live_stops_once()
            except Exception as exc:
                error = str(exc) if isinstance(exc, LiveStopScanError) else type(exc).__name__
                print(f"[hl-worker] live stop watch failed ({error})", file=sys.stderr, flush=True)
            self._note_live_stop_pass(error)
            self._stop_event.wait(max(1.0, POLL_SECONDS - (time.monotonic() - started)))
