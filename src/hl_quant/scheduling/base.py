"""Shared state of ``WorkerScheduler``, declared once for the mixins that make up the class.

Every attribute below is assigned in ``runner.WorkerScheduler.__init__``. The methods under
``TYPE_CHECKING`` are the ones one mixin calls on another; at runtime they resolve through the MRO of
``WorkerScheduler`` to the mixin that defines them.
"""

from __future__ import annotations

from collections import Counter
from datetime import datetime
from pathlib import Path
import subprocess
import threading
from typing import TYPE_CHECKING, Any, Callable

if TYPE_CHECKING:
    from hl_quant.apps.inprocess_worker import InProcessLoopRunner
    from hl_quant.scheduling.specs import JobSpec


class SchedulerBase:
    """Attribute and cross-mixin method declarations of ``WorkerScheduler`` (no behaviour)."""

    root_dir: Path
    data_dir: Path
    paper_dir: Path
    status_path: Path
    status_lock_path: Path
    runs_log_path: Path
    runs_log_lock_path: Path
    env_profile_name: str | None
    env_profile: dict[str, Any] | None
    plane: str
    jobs: list[JobSpec]
    max_workers: int
    readonly_retries: int
    readonly_retry_delay_s: float
    alert_cooldown_s: float
    startup_catchup_minutes: int
    telegram_enabled: bool
    started_at_utc: datetime
    _env_status: dict[str, list[str]]
    inprocess_fast_jobs_enabled: bool

    _alert_sender: Callable[[str], Any] | None
    _job_dependencies: dict[str, Any]
    _dependency_poll_s: float
    _single_job_mode: str | None
    _last_started_dt: dict[str, datetime]
    _last_failure_alert_mono: dict[str, float]
    _last_failure_alert_dt: dict[str, datetime]
    _alerted_failed_jobs: set[str]
    _queued_or_running: dict[str, int]
    _live_stop_last_ms: dict[str, int]
    _live_stop_watch: dict[str, Any] | None
    _bootstrap_reserved: set[str]
    _thread_local: threading.local
    _runner: Callable[[list[str], dict[str, str], float], int]
    _stop_event: threading.Event
    _risk_wakeup: threading.Event
    _status_lock: threading.Lock
    _runs_log_lock: threading.Lock
    _procs_lock: threading.Lock
    _active_procs: set[subprocess.Popen[Any]]
    _job_locks: dict[str, threading.Lock]
    _ledger_locks: dict[str, threading.Lock]
    _state: dict[str, dict[str, Any]]
    _last_slot_run: dict[str, str]
    _last_checked_minute: datetime | None
    _flock_skips_total: int
    _degradations_at_start: Counter[tuple[str, str]]
    _counterfactual_lock: threading.Lock
    _counterfactual_evaluator: Callable[[Path], dict[str, Any]] | None
    _inprocess_runner: InProcessLoopRunner | None

    if TYPE_CHECKING:
        # runner.WorkerScheduler
        def run_job(
            self,
            job: JobSpec,
            *,
            force: bool = False,
            quiet: bool = False,
            not_after_utc: datetime | None = None,
            trigger: str = ...,
        ) -> int: ...

        # status.StatusMixin
        def publish_status(self, now_utc: datetime | None = None, *, only_job: str | None = None) -> dict[str, Any]: ...
        def _run_entry(self, job: JobSpec) -> dict[str, Any]: ...
        def _record_degradations(
            self, entry: dict[str, Any], *, at_utc: str, healthy: bool, interrupted: bool
        ) -> int: ...

        # watchers.WatchersMixin
        def live_stop_jobs(self) -> dict[str, tuple[JobSpec, JobSpec]]: ...

        # locking.LockingMixin
        def _acquire_status_file_lock(self) -> int: ...
        def _acquire_runs_log_file_lock(self) -> int: ...
        def _acquire_ledger_lock(
            self, ledger_name: str, *, timeout_s: float = 120.0
        ) -> tuple[threading.Lock, int] | None: ...
        def _is_process_lock_held(self, job_name: str) -> bool: ...
        @staticmethod
        def _release_process_lock(fd: int | None) -> None: ...

        # dependencies.DependenciesMixin
        def _is_job_running(self, dep_name: str) -> bool: ...
        def _dependency_depth(self, job_name: str, _visiting: frozenset[str] = frozenset()) -> int: ...
