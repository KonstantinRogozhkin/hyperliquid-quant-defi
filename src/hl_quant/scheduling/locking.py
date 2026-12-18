"""Cross-process ``flock`` locks under ``<paper>/locks``: per-job run locks, ledger locks, status/runs files.

The in-process ``threading.Lock`` maps (``_job_locks``, ``_ledger_locks``) guard threads of one worker;
the kernel ``flock`` files guard every process sharing the data dir (``--run-once``, both planes).
"""

from __future__ import annotations

import os
import threading
import time

from hl_quant.scheduling.base import SchedulerBase


class LockingMixin(SchedulerBase):
    """Run, ledger and file locks shared by every process using this data dir."""

    def _acquire_status_file_lock(self) -> int:
        try:
            import fcntl

            self.status_lock_path.parent.mkdir(parents=True, exist_ok=True)
            fd = os.open(self.status_lock_path, os.O_RDWR | os.O_CREAT, 0o644)
        except (ImportError, OSError):
            return -1
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            return fd
        except OSError:
            os.close(fd)
            return -1

    def _acquire_runs_log_file_lock(self) -> int:
        """Blocking cross-process ``flock`` guarding the runs ledger (``-1`` where flock is unavailable)."""
        try:
            import fcntl

            self.runs_log_lock_path.parent.mkdir(parents=True, exist_ok=True)
            fd = os.open(self.runs_log_lock_path, os.O_RDWR | os.O_CREAT, 0o644)
        except (ImportError, OSError):
            return -1
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            return fd
        except OSError:
            os.close(fd)
            return -1

    def _acquire_ledger_lock(self, ledger_name: str, *, timeout_s: float = 120.0) -> tuple[threading.Lock, int] | None:
        """Serialize distinct jobs that read/write the same paper ledger (in-process & cross-process)."""
        with self._status_lock:
            t_lock = self._ledger_locks.setdefault(ledger_name, threading.Lock())
        deadline = time.monotonic() + max(0.5, float(timeout_s))
        lock_key = f"ledger_{ledger_name}"
        while not self._stop_event.is_set():
            rem = deadline - time.monotonic()
            if rem <= 0.0:
                return None
            if not t_lock.acquire(timeout=min(0.1, rem)):
                continue
            fd = self._acquire_process_lock(lock_key)
            if fd is not None:
                return t_lock, fd
            t_lock.release()
            self._stop_event.wait(timeout=min(0.1, max(0.01, deadline - time.monotonic())))
        return None

    def _is_process_lock_held(self, job_name: str) -> bool:
        """Return True when another process currently holds ``locks/{job_name}.lock``."""
        lock_path = self.paper_dir / "locks" / f"{job_name}.lock"
        if not lock_path.is_file():
            return False
        try:
            import fcntl

            fd = os.open(lock_path, os.O_RDWR)
        except (ImportError, OSError):
            return False
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            os.close(fd)
            return True
        except OSError:
            os.close(fd)
            return False
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        except OSError:
            pass
        os.close(fd)
        return False

    def _acquire_process_lock(self, job_name: str) -> int | None:
        """Kernel ``flock`` per job shared by every process using this data dir.

        The in-process ``threading.Lock`` does not stop a ``--run-once`` (e.g. via ``docker exec``)
        from running the same job — including ``testnet_executor`` — concurrently with the worker.
        Returns the locked fd, or ``None`` when another process holds it. Falls back to no
        cross-process lock (returns -1) if the lock file cannot be created.
        """
        try:
            import fcntl

            lock_dir = self.paper_dir / "locks"
            lock_dir.mkdir(parents=True, exist_ok=True)
            fd = os.open(lock_dir / f"{job_name}.lock", os.O_RDWR | os.O_CREAT, 0o644)
        except (ImportError, OSError):
            return -1
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            os.close(fd)
            return None
        except OSError:
            os.close(fd)
            return -1
        return fd

    @staticmethod
    def _release_process_lock(fd: int | None) -> None:
        if fd is None or fd < 0:
            return
        try:
            os.close(fd)  # releases the flock
        except OSError:
            pass
