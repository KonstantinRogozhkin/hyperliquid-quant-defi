"""``WorkerScheduler``: slot collection, the job run itself and the main loop.

The class is assembled from mixins, one per concern (see the ``hl_quant.scheduling`` docstring);
this module owns construction, ``run_job``, ``collect_due_jobs``, ``tick_minute`` and ``run_forever``.
"""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
from typing import Any, Callable

from hl_quant.common.env import data_dir as env_data_dir, env_bool_strict, worker_plane
from hl_quant.apps.inprocess_worker import InProcessLoopRunner
from hl_quant.common.run_triggers import RUN_TRIGGER_CRON, RUN_TRIGGERS
from hl_quant.scheduling.alerts import AlertsMixin
from hl_quant.scheduling.bootstrap import BootstrapMixin
from hl_quant.scheduling.common import ROOT_DIR, _env_flag, _env_float, _redact_worker_error
from hl_quant.scheduling.dependencies import DependenciesMixin
from hl_quant.scheduling.env_check import env_status, report_env_status
from hl_quant.scheduling.locking import LockingMixin
from hl_quant.scheduling.processes import ProcessMixin
from hl_quant.scheduling.specs import (
    VALID_WORKER_PLANES,
    JobSpec,
    _apply_optional_v2_scheduler_jobs,
    _load_scheduler_env_profile,
    build_job_specs,
    filter_jobs_by_plane,
)
from hl_quant.scheduling.status import StatusMixin
from hl_quant.scheduling.watchers import WatchersMixin
from hl_quant.common.degradation import note_degraded, public_degradation_counts, warn_degraded


class WorkerScheduler(
    StatusMixin,
    DependenciesMixin,
    LockingMixin,
    ProcessMixin,
    AlertsMixin,
    BootstrapMixin,
    WatchersMixin,
):
    """UTC scheduler executing isolated subprocess ticks with non-overlapping per-job concurrency."""

    DEFAULT_JOB_DEPENDENCIES: dict[str, tuple[str | tuple[str, ...], float]] = {
        "testnet_executor": (("stat_arb_paper", "metamodel_paper"), 750.0),
        "hip3_paper": ("frontier_persistence", 510.0),
        # Ticks on the snapshot the allocator publishes; never alongside it.
        "fund_portfolios": ("autopilot_allocator", 900.0),
        "autopilot_allocator": (
            (
                "spot_perp_paper",
                "cross_dex_paper",
                "cex_dex_paper",
                "stat_arb_paper",
                "hip3_paper",
                "metamodel_paper",
                "xs_meta_combiner",
                "boros_paper",
                "frontier_persistence",
            ),
            750.0,
        ),
    }

    def __init__(
        self,
        *,
        root_dir: Path = ROOT_DIR,
        data_dir: Path | None = None,
        jobs: list[JobSpec] | None = None,
        telegram_enabled: bool | None = None,
        runner: Callable[[list[str], dict[str, str], float], int] | None = None,
        max_workers: int = 8,
        readonly_retries: int = 1,
        readonly_retry_delay_s: float = 15.0,
        alert_cooldown_s: float = 3600.0,
        alert_sender: Callable[[str], Any] | None = None,
        dependency_wait_s: dict[str, Any] | None = None,
        dependency_poll_s: float = 0.25,
        startup_catchup_minutes: int | None = None,
        single_job_mode: str | None = None,
        plane: str | None = None,
        inprocess_fast_jobs: bool | None = None,
        counterfactual_evaluator: Callable[[Path], dict[str, Any]] | None = None,
    ) -> None:
        self.root_dir = Path(root_dir)
        self.data_dir = Path(
            data_dir if data_dir is not None else (env_data_dir() or str(self.root_dir / "data"))
        )
        self.paper_dir = self.data_dir / "paper"
        self.status_path = self.paper_dir / "hl_worker_status.json"
        self.status_lock_path = self.paper_dir / "hl_worker_status.lock"
        # Append-only per-run ledger feeding the Live Desk "Activity Log" (`/api/v1/activity`).
        self.runs_log_path = self.paper_dir / "hl_worker_runs.jsonl"
        self.runs_log_lock_path = self.paper_dir / "hl_worker_runs.lock"
        env_cfg_root = self.root_dir / "config"
        self.env_profile_name, self.env_profile = _load_scheduler_env_profile(
            config_root=env_cfg_root if (env_cfg_root / "envs").is_dir() else None
        )
        env_plane = worker_plane()
        profile_plane = (
            str(self.env_profile.get("worker_plane") or "").strip().lower()
            if self.env_profile is not None
            else ""
        )
        eff_plane = (
            (plane.strip().lower() if plane is not None else "")
            or env_plane
            or profile_plane
            or "all"
        )
        if eff_plane not in VALID_WORKER_PLANES:
            raise ValueError(f"Invalid worker plane {eff_plane!r}; expected one of {VALID_WORKER_PLANES}")
        self.plane = eff_plane
        if jobs is not None:
            self.jobs = filter_jobs_by_plane(jobs, plane=eff_plane) if plane is not None else list(jobs)
        else:
            self.jobs = filter_jobs_by_plane(_apply_optional_v2_scheduler_jobs(build_job_specs()), plane=eff_plane)
        self.max_workers = max(1, int(max_workers))
        self.readonly_retries = max(0, int(readonly_retries))
        self.readonly_retry_delay_s = max(0.0, float(readonly_retry_delay_s))
        self.alert_cooldown_s = max(0.0, float(alert_cooldown_s))
        self._alert_sender = alert_sender
        self._job_dependencies = (
            dict(dependency_wait_s) if dependency_wait_s is not None else dict(self.DEFAULT_JOB_DEPENDENCIES)
        )
        if dependency_wait_s is None and "testnet_executor" in self._job_dependencies:
            eff_te_src = (
                os.environ.get("HL_TESTNET_SIGNAL_SOURCE", "xs_funding_shock+xs_funding_vr+micro_alpha").strip().lower()
                or "xs_funding_shock+xs_funding_vr+micro_alpha"
            )
            if "xs_funding" in eff_te_src or "micro_alpha" in eff_te_src or eff_te_src == "xs_core":
                base_deps, wait_budget = self._job_dependencies["testnet_executor"]
                dep_tuple = (base_deps,) if isinstance(base_deps, str) else tuple(base_deps)
                extra_deps = (
                    "xs_meta_combiner",
                    "xs_funding_shock_paper",
                    "xs_funding_vr_paper",
                    "micro_alpha_paper",
                )
                self._job_dependencies["testnet_executor"] = (
                    dep_tuple + tuple(d for d in extra_deps if d not in dep_tuple),
                    wait_budget,
                )
        self._dependency_poll_s = max(0.01, float(dependency_poll_s))
        self._single_job_mode = single_job_mode
        # On (re)start, run each job's latest slot from the last N minutes that it has not started
        # yet, so a deploy at e.g. :37 does not silently skip a 4-hourly paper/autopilot tick.
        self.startup_catchup_minutes = max(
            0,
            int(
                startup_catchup_minutes
                if startup_catchup_minutes is not None
                else _env_float("HL_WORKER_STARTUP_CATCHUP_MIN", 20.0)
            ),
        )
        self._last_started_dt: dict[str, datetime] = {}
        self._last_failure_alert_mono: dict[str, float] = {}
        self._last_failure_alert_dt: dict[str, datetime] = {}
        self._alerted_failed_jobs: set[str] = set()
        self._queued_or_running: dict[str, int] = {}
        # Last live-stop exit-only start per book (ms), so one breach starts at most one tick per cooldown.
        self._live_stop_last_ms: dict[str, int] = {}
        self._live_stop_watch: dict[str, Any] | None = None
        # Jobs the startup bootstrap still has to seed. Dependents keep waiting on them (so they
        # never run on a missing upstream artifact), but a reservation is dropped as soon as any
        # healthy run of that job finishes, so a pool run does not leave dependents stuck until
        # the sequential bootstrap reaches it.
        self._bootstrap_reserved: set[str] = set()
        self._thread_local = threading.local()
        has_tg_token = bool(
            os.environ.get("TELEGRAM_SIGNAL_BOT_TOKEN", "").strip()
            or os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
        )
        has_tg_chat = bool(
            os.environ.get("TELEGRAM_SIGNAL_CHAT_ID", "").strip()
            or os.environ.get("TELEGRAM_CHAT_ID", "").strip()
        )
        self.telegram_enabled = (
            telegram_enabled
            if telegram_enabled is not None
            else (env_bool_strict("HL_TELEGRAM_ENABLED", True) and has_tg_token and has_tg_chat)
        )
        self._runner = runner or self._subprocess_runner
        self.started_at_utc = datetime.now(tz=timezone.utc)
        self._env_status = env_status()
        self._stop_event = threading.Event()
        self._risk_wakeup = threading.Event()
        self._status_lock = threading.Lock()
        self._runs_log_lock = threading.Lock()
        self._procs_lock = threading.Lock()
        self._active_procs: set[subprocess.Popen[Any]] = set()
        self._job_locks: dict[str, threading.Lock] = {j.name: threading.Lock() for j in self.jobs}
        self._ledger_locks: dict[str, threading.Lock] = {
            j.ledger_lock_name: threading.Lock()
            for j in self.jobs
            if j.ledger_lock_name
        }
        self._state: dict[str, dict[str, Any]] = {}
        self._last_slot_run: dict[str, str] = {}
        self._last_checked_minute: datetime | None = None
        self._flock_skips_total: int = 0
        self._degradations_at_start = public_degradation_counts()
        self._counterfactual_lock = threading.Lock()
        self._counterfactual_evaluator = counterfactual_evaluator
        self.inprocess_fast_jobs_enabled = (
            bool(inprocess_fast_jobs)
            if inprocess_fast_jobs is not None
            else _env_flag("HL_SCHEDULER_INPROCESS_FAST_JOBS", False)
        )
        self._inprocess_runner: InProcessLoopRunner | None = (
            InProcessLoopRunner(
                data_dir=self.paper_dir,
                plane="execution" if self.plane == "execution" else self.plane,
                alert_sender=(self._dispatch_alert_html if self.telegram_enabled else None),
                alert_cooldown_s=self.alert_cooldown_s,
            )
            if (self.inprocess_fast_jobs_enabled and self.plane in {"execution", "all"})
            else None
        )
        self._load_existing_state()

    def _run_queued_job(self, job: JobSpec, not_after_utc: datetime | None = None) -> int:
        try:
            return self.run_job(job, not_after_utc=not_after_utc)
        finally:
            self._unmark_job_queued(job.name)

    def _slot_not_after_utc(self, job: JobSpec, slot_key: str) -> datetime | None:
        """Latest UTC start for a time-critical slot (``minute_max_catchup_lag_s``), else ``None``."""
        for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M"):
            try:
                trigger_dt = datetime.strptime(slot_key, fmt).replace(tzinfo=timezone.utc)
                break
            except ValueError:
                continue
        else:
            return None
        max_lag_s = job.max_catchup_lag_s_for_minute(trigger_dt.minute)
        if max_lag_s is None:
            return None
        return trigger_dt + timedelta(seconds=max_lag_s)

    def _skip_if_slot_stale(self, job: JobSpec, not_after_utc: datetime | None) -> bool:
        """Skip a time-critical slot whose start was delayed past its catch-up lag (e.g. pool queueing).

        ``collect_due_jobs`` only checks the lag at enqueue time; a job can then sit in the worker pool
        or behind locks. Like the other skips it writes no run record and keeps ``state`` unchanged;
        it is counted in the job's ``stale_slot_skips`` status field.
        """
        if not_after_utc is None:
            return False
        now = datetime.now(tz=timezone.utc)
        if now <= not_after_utc:
            return False
        late_s = (now - not_after_utc).total_seconds()
        with self._status_lock:
            entry = self._state.get(job.name)
            if isinstance(entry, dict):
                entry["stale_slot_skips"] = int(entry.get("stale_slot_skips", 0) or 0) + 1
                entry["last_stale_slot_skip_utc"] = now.strftime("%Y-%m-%d %H:%M:%S UTC")
        print(
            f"[hl-worker] skipping {job.name}: slot start is {late_s:.0f}s past its catch-up deadline "
            f"{not_after_utc.strftime('%H:%M:%S')} UTC",
            flush=True,
        )
        try:
            self.publish_status(now)
        except Exception as exc:
            warn_degraded(__name__, "publish_status", exc)
        return True

    def _maybe_run_batch_counterfactual_eval(self, job: JobSpec) -> dict[str, Any] | None:
        """Offload post-exit & gate counterfactual evaluation from ``execution`` to ``batch`` plane.

        Triggered after the 30-minute ``spot_perp_paper`` batch tick (``:27, :57``) so counterfactuals
        stay fresh right after all 4 carry sleeves complete without stalling ``carry_risk_monitor``.
        """
        if job.name != "spot_perp_paper" or job.plane != "batch":
            return None
        if self.plane not in {"batch", "all"} or self._stop_event.is_set():
            return None
        if not self._counterfactual_lock.acquire(blocking=False):
            return None
        cf_fd: int | None = None
        try:
            cf_fd = self._acquire_process_lock("counterfactual_eval")
            if cf_fd is None:
                return None
            eval_fn = self._counterfactual_evaluator
            if eval_fn is None:
                from hl_quant.hl_counterfactual import evaluate_counterfactuals as _eval_cf

                eval_fn = _eval_cf
            res = eval_fn(self.paper_dir)
            if isinstance(res, dict):
                print(
                    "[hl-worker] batch counterfactual_eval completed: "
                    f"post_exit={res.get('post_exit_trades_count', 0)} "
                    f"rejected_gates={res.get('rejected_gates_count', 0)}",
                    flush=True,
                )
            return res if isinstance(res, dict) else None
        except Exception as exc:  # noqa: BLE001
            print(
                f"[hl-worker] batch counterfactual_eval failed (non-fatal): {_redact_worker_error(str(exc))}",
                file=sys.stderr,
                flush=True,
            )
            return None
        finally:
            self._release_process_lock(cf_fd)
            self._counterfactual_lock.release()

    def run_job(
        self,
        job: JobSpec,
        *,
        force: bool = False,
        quiet: bool = False,
        not_after_utc: datetime | None = None,
        trigger: str = RUN_TRIGGER_CRON,
    ) -> int:
        """Run one job tick; ``not_after_utc`` skips a time-critical slot that would start too late.

        ``trigger`` (one of ``RUN_TRIGGERS``) is recorded as ``last_trigger`` so the cron phase SLA
        can tell an on-slot run from a run started on purpose outside the slot.
        """
        if trigger not in RUN_TRIGGERS:
            raise ValueError(f"unknown run trigger {trigger!r}")
        enabled, reason = job.is_enabled()
        if not enabled:
            if not force:
                with self._status_lock:
                    entry = self._state[job.name]
                    entry["enabled"] = False
                    entry["status_reason"] = reason
                    entry["state"] = "disabled"
                self.publish_status()
                return 0
            creds_ok, cred_reason = job.has_required_credentials()
            if not creds_ok:
                print(f"[hl-worker] refusing forced run of {job.name}: {cred_reason}", file=sys.stderr, flush=True)
                return 2

        if self._skip_if_slot_stale(job, not_after_utc):
            return 0
        lock = self._job_locks.setdefault(job.name, threading.Lock())
        if not lock.acquire(blocking=False):
            print(f"[hl-worker] skipping overlapping run of {job.name}", flush=True)
            return 0
        proc_lock_fd = self._acquire_process_lock(job.name)
        if proc_lock_fd is None:
            lock.release()
            self._record_flock_skip(job.name)
            print(f"[hl-worker] skipping {job.name}: another process holds its run lock", flush=True)
            return 0
        ledger_lock: threading.Lock | None = None
        ledger_proc_fd: int | None = None
        try:
            # Dependencies are awaited BEFORE the ledger lock is taken (see helper docstring).
            outcome, acquired = self._wait_dependencies_then_lock_ledger(job)
        except BaseException:
            self._release_process_lock(proc_lock_fd)
            lock.release()
            raise
        if outcome == "ledger_timeout":
            self._release_process_lock(proc_lock_fd)
            lock.release()
            if not self._stop_event.is_set():
                self._record_flock_skip(job.name)
            print(
                f"[hl-worker] skipping {job.name}: timed out or stopped waiting for ledger lock {job.ledger_lock_name}",
                flush=True,
            )
            return 0
        if acquired is not None:
            ledger_lock, ledger_proc_fd = acquired
        run_post_counterfactual = False
        try:
            if outcome == "deferred":
                return 0
            # Re-check right before spawning: queueing, locks and dependency waits all add delay.
            if self._skip_if_slot_stale(job, not_after_utc):
                return 0
            start_dt = datetime.now(tz=timezone.utc)
            t0 = time.monotonic()
            with self._status_lock:
                entry = self._run_entry(job)
                prev_failed = entry.get("state") == "failed"
                entry.pop("deferred_for", None)
                entry["state"] = "running"
                entry["last_started_at_utc"] = start_dt.strftime("%Y-%m-%d %H:%M:%S UTC")
                entry["last_trigger"] = trigger
                # A partial run has a key of its own: it must not pass for the scheduled tick of this slot.
                self._last_started_dt[job.run_key] = start_dt

            exit_code = 1
            attempts_used = 0
            last_err: str | None = None
            try:
                # Inside ``try``: whatever fails from here on, the job leaves the "running" state below.
                self.publish_status(start_dt)
                cmd = job.build_command(self.root_dir, self.data_dir, self.telegram_enabled and not quiet)
                env = dict(os.environ)
                src_path = str(self.root_dir / "src")
                env["PYTHONPATH"] = f"{src_path}:{env['PYTHONPATH']}" if env.get("PYTHONPATH") else src_path
                env["PYTHONUNBUFFERED"] = "1"

                print(f"[hl-worker] starting {job.name} ({job.cron_expr})", flush=True)
                job_retries = job.retries if job.retries is not None else (self.readonly_retries if job.readonly else 0)
                max_attempts = 1 + max(0, int(job_retries))
                for attempt in range(1, max_attempts + 1):
                    if attempt > 1 and self._stop_event.is_set():
                        break
                    attempts_used = attempt
                    self._thread_local.last_stderr = None
                    exit_code = self._runner(cmd, env, job.timeout_s)
                    last_err = getattr(self._thread_local, "last_stderr", None)
                    if exit_code == 0 or attempt >= max_attempts or self._stop_event.is_set():
                        break
                    # Exit code 2: the job has already done its part, a second run in the same slot must not repeat it.
                    if job.name in ("settlement_study", "metamodel_paper", "xs_meta_combiner") and exit_code == 2:
                        break
                    if not_after_utc is not None and datetime.now(tz=timezone.utc) + timedelta(seconds=self.readonly_retry_delay_s) > not_after_utc:
                        # The same rule as for the first attempt: a late run would act on a moment that has passed.
                        last_err = f"{last_err or f'exit_code={exit_code}'}; no retry: past the slot deadline {not_after_utc:%H:%M:%S} UTC"
                        print(f"[hl-worker] {job.name} failed (rc={exit_code}); {last_err.rsplit('; ', 1)[-1]}", flush=True)
                        break
                    print(
                        f"[hl-worker] readonly job {job.name} failed (rc={exit_code}); "
                        f"retrying in {self.readonly_retry_delay_s:.0f}s (attempt {attempt + 1}/{max_attempts})",
                        flush=True,
                    )
                    if self._stop_event.wait(timeout=self.readonly_retry_delay_s):
                        break
            except Exception as exc:
                attempts_used = max(1, attempts_used)
                exit_code = 1
                last_err = _redact_worker_error(f"{type(exc).__name__}: {exc}")[:240]
                print(f"[hl-worker] job {job.name} raised unexpected exception: {last_err}", flush=True)
            duration = round(time.monotonic() - t0, 2)
            end_dt = datetime.now(tz=timezone.utc)
            end_utc_str = end_dt.strftime("%Y-%m-%d %H:%M:%S UTC")

            # A child killed by our own shutdown (SIGTERM on deploy) did not fail: record it as
            # ``interrupted`` so HLWorkerJobFailed does not fire on every deploy.
            interrupted = exit_code != 0 and self._stop_event.is_set()
            # Exit code 2 from `settlement_study` means degraded coin collection (<80%, e.g. HTTP 429)
            # with prior `stats.parquet` preserved: surface WARNING `HLSettlementStudyDegraded`, not CRITICAL `HLWorkerJobFailed`.
            degraded_retained = job.name == "settlement_study" and exit_code == 2 and not interrupted
            healthy_finish = exit_code == 0 or degraded_retained
            with self._status_lock:
                entry = self._run_entry(job)
                was_failed = (job.run_key in self._alerted_failed_jobs) or prev_failed
                entry["state"] = "ok" if healthy_finish else ("interrupted" if interrupted else "failed")
                entry["last_finished_at_utc"] = end_utc_str
                entry["last_exit_code"] = exit_code
                entry["last_duration_s"] = duration
                if exit_code == 0:
                    entry["last_error"] = None
                elif degraded_retained:
                    entry["last_error"] = "degraded_retained_prev"
                elif interrupted:
                    entry["last_error"] = "interrupted_by_worker_shutdown"
                else:
                    entry["last_error"] = last_err or f"exit_code={exit_code}"
                if healthy_finish:
                    # A healthy run seeded the artifact: dependents need not wait for the bootstrap.
                    if not job.partial:
                        self._bootstrap_reserved.discard(job.name)
                    entry["runs_ok"] = int(entry["runs_ok"]) + 1
                    if not self.telegram_enabled:
                        self._alerted_failed_jobs.discard(job.run_key)
                        entry["alerted_failed"] = False
                else:
                    entry["runs_failed"] = int(entry["runs_failed"]) + (0 if interrupted else 1)
                    # Preserve prior failure-alert memory across a shutdown interruption.
                    entry["alerted_failed"] = job.run_key in self._alerted_failed_jobs
                degraded = self._record_degradations(entry, at_utc=end_utc_str, healthy=healthy_finish, interrupted=interrupted)
                final_err = entry["last_error"]
            print(f"[hl-worker] finished {job.name} rc={exit_code} in {duration:.1f}s", flush=True)
            self._append_run_record(
                {
                    "ts_ms": int(end_dt.timestamp() * 1000),
                    "finished_at_utc": end_utc_str,
                    "job": job.name,
                    **({"partial": job.partial} if job.partial else {}),
                    "state": "degraded" if degraded_retained else ("ok" if exit_code == 0 else ("interrupted" if interrupted else "failed")),
                    "exit_code": exit_code,
                    "duration_s": duration,
                    "attempts": attempts_used,
                    **({"degraded": degraded} if degraded else {}),
                    "last_error": final_err,
                }
            )
            if not interrupted:
                self._maybe_send_job_alert(
                    job=job,
                    exit_code=0 if healthy_finish else exit_code,
                    was_failed=was_failed,
                    duration_s=duration,
                    attempts=attempts_used,
                    last_error=final_err,
                    observed_at_utc=end_utc_str,
                    now_utc=end_dt,
                )
            self.publish_status(end_dt)
            run_post_counterfactual = exit_code == 0 and not interrupted
            rc_out = exit_code
        finally:
            if ledger_proc_fd is not None:
                self._release_process_lock(ledger_proc_fd)
            if ledger_lock is not None:
                ledger_lock.release()
            self._release_process_lock(proc_lock_fd)
            lock.release()
        if run_post_counterfactual:
            self._maybe_run_batch_counterfactual_eval(job)
        if rc_out == 0 and job.name == "autopilot_allocator":
            from hl_quant.autopilot.portfolios.worker import start_fund_portfolios

            start_fund_portfolios(self)
        if rc_out == 0 and (
            job.ledger_lock_name or job.name.endswith("_paper") or job.name in {"carry_risk_monitor", "xs_meta_combiner"}
        ):
            self._risk_wakeup.set()
        return rc_out

    def collect_due_jobs(self, now_utc: datetime, *, max_catchup_minutes: int = 60) -> list[tuple[JobSpec, str]]:
        """Return all ``(job, slot_key)`` pairs due between the last check and ``now_utc`` inclusive."""
        cur_min = now_utc.replace(second=0, microsecond=0)
        last_checked = self._last_checked_minute
        if last_checked is None:
            # First poll after (re)start: also look back ``startup_catchup_minutes`` for slots
            # missed while the worker was down. Jobs already started at/after a slot are skipped.
            minutes_to_scan = [cur_min - timedelta(minutes=k) for k in range(self.startup_catchup_minutes, -1, -1)]
        else:
            # Include ``_last_checked_minute`` so sub-minute scheduled jobs (e.g. :56:30) that were
            # not yet due at :56:00 fire cleanly once ``now_utc >= :56:30`` without re-running jobs
            # whose ``_last_slot_run`` is already stamped for that minute.
            start_min = max(last_checked, cur_min - timedelta(minutes=max_catchup_minutes))
            minutes_to_scan = []
            cursor = start_min
            while cursor <= cur_min:
                minutes_to_scan.append(cursor)
                cursor += timedelta(minutes=1)
        self._last_checked_minute = cur_min

        due: list[tuple[datetime, JobSpec, str]] = []
        seen_jobs_this_poll: set[str] = set()
        # Newest slot first, so a job that missed several slots runs once, for the latest one.
        for slot_dt in reversed(minutes_to_scan):
            minute_slot_key = slot_dt.strftime("%Y-%m-%d %H:%M")
            for job in self.jobs:
                if job.name in seen_jobs_this_poll:
                    continue
                if not job.matches_minute_slot(slot_dt):
                    continue
                target_sec = job.second_for_minute(slot_dt.minute)
                trigger_dt = slot_dt.replace(second=target_sec, microsecond=0)
                slot_key = (
                    trigger_dt.strftime("%Y-%m-%d %H:%M:%S")
                    if target_sec > 0
                    else minute_slot_key
                )
                if self._last_slot_run.get(job.name) == slot_key:
                    continue
                if trigger_dt > now_utc:
                    # Sub-minute trigger (e.g. :56:30) has not been reached yet.
                    continue
                max_lag_s = job.max_catchup_lag_s_for_minute(slot_dt.minute)
                if max_lag_s is not None and (now_utc - trigger_dt).total_seconds() > float(max_lag_s):
                    # Stale time-critical slot (e.g. pre-settlement :56:30 after :59:30 / :00:00):
                    # NEVER trigger late via startup catch-up or delayed poll!
                    continue
                started = self._last_started_dt.get(job.name)
                if last_checked is None and slot_dt < cur_min and started is None:
                    # Restart catch-up only for jobs with run history; a fresh worker relies on
                    # bootstrap seeding instead of replaying the last minutes.
                    continue
                if started is not None and started >= trigger_dt:
                    # Already started at/after this slot (e.g. delayed by a dependency wait).
                    seen_jobs_this_poll.add(job.name)
                    continue
                self._last_slot_run[job.name] = slot_key
                seen_jobs_this_poll.add(job.name)
                due.append((trigger_dt, job, slot_key))
        due.sort(key=lambda item: (item[0], self._dependency_depth(item[1].name)))
        return [(job, slot_key) for _, job, slot_key in due]

    def _next_poll_wait_seconds(self, now_utc: datetime, poll_seconds: float) -> float:
        wait_s = max(0.25, float(poll_seconds))
        for job in self.jobs:
            if not job.minute_seconds:
                continue
            enabled, _ = job.is_enabled()
            if not enabled:
                continue
            nxt = job.next_run_utc(now_utc)
            delta_s = (nxt - now_utc).total_seconds()
            if 0.0 < delta_s < wait_s:
                wait_s = max(0.25, delta_s + 0.05)
        return wait_s

    def tick_minute(self, now_utc: datetime) -> list[str]:
        """Synchronously execute any jobs due at or since the last checked minute (deterministic for tests)."""
        ran: list[str] = []
        for job, _slot_key in self.collect_due_jobs(now_utc):
            if self._stop_event.is_set():
                break
            self.run_job(job)
            ran.append(job.name)
        self.publish_status(now_utc)
        return ran

    def run_forever(self, *, bootstrap: bool = True, poll_seconds: float = 15.0) -> None:
        def _handle_stop(signum: int, _frame: Any) -> None:
            print(f"[hl-worker] received signal {signum}; forwarding SIGTERM to children...", flush=True)
            self._stop_event.set()

        signal.signal(signal.SIGTERM, _handle_stop)
        signal.signal(signal.SIGINT, _handle_stop)

        report_env_status(self._env_status)
        self.publish_status()
        allocator = next((job for job in self.jobs if job.name == "autopilot_allocator"), None)
        if allocator is not None:
            threading.Thread(
                target=self._watch_reserve_peg, args=(allocator,), name="hl-reserve-peg", daemon=True
            ).start()
            threading.Thread(
                target=self._watch_paper_risk, args=(allocator,), name="hl-paper-risk", daemon=True
            ).start()
            threading.Thread(
                target=self._watch_issuer_prices, args=(allocator,), name="hl-issuer-prices", daemon=True
            ).start()
        from hl_quant.live_stop_watch import live_stop_watch_enabled

        if live_stop_watch_enabled() and self.live_stop_jobs():
            threading.Thread(target=self._watch_live_stops, name="hl-live-stops", daemon=True).start()
        bootstrap_thread: threading.Thread | None = None
        if bootstrap:
            bootstrap_thread = threading.Thread(
                target=self.run_bootstrap_readonly,
                name="hl-bootstrap",
                daemon=True,
            )
            bootstrap_thread.start()

        if self._inprocess_runner is not None:
            self._inprocess_runner.start_background(stop_event=self._stop_event)
            print(
                f"[hl-worker] in-process fast jobs active (plane={self.plane}, jobs={len(self._inprocess_runner.jobs)})",
                flush=True,
            )

        print(
            f"[hl-worker] scheduler active (data_dir={self.data_dir}, jobs={len(self.jobs)}, workers={self.max_workers})",
            flush=True,
        )
        futures: set[Future[int]] = set()
        with ThreadPoolExecutor(max_workers=self.max_workers, thread_name_prefix="hl-job") as pool:
            try:
                while not self._stop_event.is_set():
                    now_utc = datetime.now(tz=timezone.utc)
                    due_pairs = self.collect_due_jobs(now_utc)
                    due_jobs = [job for job, _slot_key in due_pairs]
                    for job in due_jobs:
                        self._mark_job_queued(job.name)
                    for idx, (job, slot_key) in enumerate(due_pairs):
                        if self._stop_event.is_set():
                            for rem in due_jobs[idx:]:
                                self._unmark_job_queued(rem.name)
                            break
                        try:
                            fut = pool.submit(self._run_queued_job, job, self._slot_not_after_utc(job, slot_key))
                            futures.add(fut)
                        except Exception:
                            self._unmark_job_queued(job.name)
                            raise
                    still_running: set[Future[int]] = set()
                    for f in futures:
                        if not f.done():
                            still_running.add(f)
                            continue
                        try:
                            exc = f.exception()
                        except Exception as fut_exc:
                            exc = fut_exc
                        if exc is not None:
                            note_degraded(__name__, "worker_future_exception", exc)
                            print(
                                f"[hl-worker] unexpected exception in job future: "
                                f"{_redact_worker_error(f'{type(exc).__name__}: {exc}')[:240]}",
                                flush=True,
                            )
                    futures = still_running
                    self.publish_status(now_utc)
                    wait_s = self._next_poll_wait_seconds(datetime.now(tz=timezone.utc), poll_seconds)
                    self._stop_event.wait(timeout=wait_s)
            finally:
                if self._inprocess_runner is not None:
                    self._inprocess_runner.stop(timeout_s=5.0)
                self.terminate_active_children(grace_sec=15.0)
                if bootstrap_thread is not None and bootstrap_thread.is_alive():
                    bootstrap_thread.join(timeout=5.0)
                for fut in futures:
                    try:
                        fut.result(timeout=5.0)
                    except Exception as exc:
                        note_degraded(__name__, "shutdown_future", exc)
                self.publish_status()
