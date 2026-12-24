"""Upstream dependencies between jobs: busy checks, waits, allocator deferral and the ledger hand-off."""

from __future__ import annotations

import threading
import time
from typing import Sequence

from hl_quant.scheduling.base import SchedulerBase
from hl_quant.scheduling.specs import JobSpec


class DependenciesMixin(SchedulerBase):
    """Wait for upstream jobs (``_job_dependencies``) before a dependent job takes its ledger lock."""

    def _is_job_running(self, dep_name: str) -> bool:
        dep_lock = self._job_locks.get(dep_name)
        if dep_lock is not None and dep_lock.locked():
            return True
        ledger_lock = self._ledger_locks.get(dep_name)
        if ledger_lock is not None and ledger_lock.locked():
            return True
        with self._status_lock:
            if self._queued_or_running.get(dep_name, 0) > 0:
                return True
            if dep_name in self._bootstrap_reserved:
                return True
            if dep_name in self._state:
                return str(self._state[dep_name].get("state") or "") == "running"
        # A job of another worker (split planes) is visible here only through its kernel run lock.
        return self._is_process_lock_held(dep_name)

    def _dependency_spec(self, job_name: str) -> tuple[tuple[str, ...], float]:
        dep = self._job_dependencies.get(job_name)
        if (
            isinstance(dep, tuple)
            and len(dep) == 2
            and isinstance(dep[1], (int, float))
            and not isinstance(dep[1], bool)
        ):
            raw_names = dep[0]
            names = (raw_names,) if isinstance(raw_names, str) else tuple(str(x) for x in raw_names)
            return names, float(dep[1])
        if isinstance(dep, (tuple, list)):
            return tuple(str(x) for x in dep), 750.0
        return (), 0.0

    def _dependency_names_for(self, job_name: str) -> tuple[str, ...]:
        return self._dependency_spec(job_name)[0]

    def _dependency_depth(self, job_name: str, _visiting: frozenset[str] = frozenset()) -> int:
        if job_name in _visiting:
            return 0
        deps = self._dependency_names_for(job_name)
        if not deps:
            return 0
        nxt = _visiting | {job_name}
        return 1 + max(self._dependency_depth(d, nxt) for d in deps)

    def _wait_for_dependency(self, job_name: str, *, deadline: float | None = None) -> bool:
        """Block until no upstream of ``job_name`` is running; ``True`` means "do not run now".

        ``deadline`` (``time.monotonic()``) lets ``run_job`` resume one shared wait budget after it
        had to release its ledger lock because an upstream started in the meantime.
        """
        dep_names, max_wait_s = self._dependency_spec(job_name)
        if max_wait_s <= 0 or not dep_names:
            return False
        running = [d for d in dep_names if self._is_job_running(d)]
        if not running:
            return False
        if deadline is None:
            deadline = time.monotonic() + float(max_wait_s)
        print(
            f"[hl-worker] {job_name} waiting up to {max(0.0, deadline - time.monotonic()):.0f}s "
            f"for upstream {', '.join(running)} to finish...",
            flush=True,
        )
        while time.monotonic() < deadline and not self._stop_event.is_set():
            if not any(self._is_job_running(d) for d in dep_names):
                return False
            self._stop_event.wait(timeout=min(self._dependency_poll_s, max(0.01, deadline - time.monotonic())))
        if self._stop_event.is_set():
            return True
        return self._defer_for_busy_dependencies(job_name, dep_names)

    def _defer_for_busy_dependencies(self, job_name: str, dep_names: Sequence[str]) -> bool:
        """After the wait budget ran out: defer the allocator if an upstream is still busy."""
        # Only the paper allocator has a minute watcher to retry a missed slot.
        if job_name == "autopilot_allocator":
            busy = [name for name in dep_names if self._is_job_running(name)]
            if busy:
                with self._status_lock:
                    self._state[job_name]["deferred_for"] = busy
                self.publish_status()
                print(f"[hl-worker] deferred {job_name} until {', '.join(busy)} finish", flush=True)
                return True
        return False

    def _wait_dependencies_then_lock_ledger(
        self, job: JobSpec
    ) -> tuple[str, tuple[threading.Lock, int] | None]:
        """Wait for upstream jobs WITHOUT holding the ledger lock, then take the ledger lock.

        Returns ``("run", ledger)``, ``("deferred", None)`` or ``("ledger_timeout", None)``.

        Waiting for dependencies while holding the ledger lock (up to 750 s for ``testnet_executor``)
        starved every other job sharing that ledger (``testnet_orphan_watchdog``,
        ``stat_arb_exit_monitor``), which gave up after its own ledger timeout. Because the ledger is
        now taken after the wait, an upstream may start again while we wait for the ledger; so the
        dependencies are re-checked while the ledger is held, exactly where the old code checked them.
        If one is busy, the ledger is released and the wait resumes on the same deadline, so the
        total dependency budget is unchanged. Mutual exclusion of the run itself is still provided by
        holding the ledger lock (thread + flock) for the whole run.
        """
        dep_names, max_wait_s = self._dependency_spec(job.name)
        has_deps = max_wait_s > 0 and bool(dep_names)
        deadline = time.monotonic() + float(max_wait_s) if has_deps else None
        while True:
            if self._wait_for_dependency(job.name, deadline=deadline):
                return "deferred", None
            if not job.ledger_lock_name:
                return "run", None
            acquired = self._acquire_ledger_lock(
                job.ledger_lock_name,
                timeout_s=float(max(30, min(job.timeout_s, 180))),
            )
            if acquired is None:
                return "ledger_timeout", None
            if deadline is None or not any(self._is_job_running(d) for d in dep_names):
                return "run", acquired
            t_lock, fd = acquired
            if time.monotonic() >= deadline and not self._stop_event.is_set():
                # Budget spent: same outcome as a timed-out wait (allocator defers, others run).
                if not self._defer_for_busy_dependencies(job.name, dep_names):
                    return "run", acquired
            # An upstream started while we waited for the ledger: never wait on it with the ledger held.
            self._release_process_lock(fd)
            t_lock.release()
            if self._stop_event.is_set() or time.monotonic() >= deadline:
                return "deferred", None
