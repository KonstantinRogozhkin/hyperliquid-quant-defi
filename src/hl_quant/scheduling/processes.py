"""Child processes: spawn a job in its own session, enforce its timeout, forward SIGTERM on shutdown."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import tempfile
import time
from typing import Any

from hl_quant.common.degradation import REPORT_ENV
from hl_quant.scheduling.base import SchedulerBase
from hl_quant.scheduling.common import _extract_meaningful_stderr, _redact_worker_error
from hl_quant.scheduling.degradations import new_report_file, take_report

# From SIGTERM to SIGKILL, on a worker shutdown and on a job timeout alike: the Testnet MM session cancels its
# orders and closes its inventory in this time (``execution/mm_session.py``).
_TERM_GRACE_S = 15.0


class ProcessMixin(SchedulerBase):
    """The default job runner (``_subprocess_runner``) and child process-group signalling."""

    @staticmethod
    def _signal_process_group(proc: subprocess.Popen[Any], sig: int) -> None:
        """Signal the job and its children. The job may be gone: a group keeps its number while it has a member."""
        try:
            if hasattr(os, "killpg"):
                os.killpg(proc.pid, sig)
            else:
                proc.send_signal(sig)
        except ProcessLookupError:
            pass
        except OSError:
            try:
                proc.terminate() if sig == signal.SIGTERM else proc.kill()
            except OSError:
                pass

    @staticmethod
    def _group_has_members(proc: subprocess.Popen[Any]) -> bool:
        try:
            os.killpg(proc.pid, 0)
        except (AttributeError, OSError):
            return False
        return True

    def _end_process_group(self, proc: subprocess.Popen[Any], deadline: float) -> int:
        """After a SIGTERM: leave the job and its children until ``deadline``, then SIGKILL whoever is still there.

        A job can exit at once while its child ignores SIGTERM, so the exit of the job alone is not the end.
        """
        rc: int | None = None
        try:
            rc = int(proc.wait(timeout=max(0.0, deadline - time.monotonic())))
            while self._group_has_members(proc) and time.monotonic() < deadline:
                time.sleep(0.1)
        except subprocess.TimeoutExpired:
            pass
        self._signal_process_group(proc, signal.SIGKILL)
        if rc is None:
            try:
                rc = int(proc.wait(timeout=2.0))
            except subprocess.TimeoutExpired:
                rc = 137
        return rc

    def terminate_active_children(self, *, grace_sec: float = _TERM_GRACE_S) -> None:
        """Forward SIGTERM to every running child process group and wait cleanly before SIGKILL."""
        with self._procs_lock:
            procs = list(self._active_procs)
        if not procs:
            return
        for proc in procs:
            self._signal_process_group(proc, signal.SIGTERM)
        deadline = time.monotonic() + max(0.5, grace_sec)
        for proc in procs:
            self._end_process_group(proc, deadline)

    def _subprocess_runner(self, cmd: list[str], env: dict[str, str], timeout_s: float) -> int:
        self._thread_local.last_stderr = None
        err_file = tempfile.TemporaryFile(mode="w+b")
        report = new_report_file()
        try:
            job_env = {**env, REPORT_ENV: report} if report else env
            proc = subprocess.Popen(cmd, env=job_env, stderr=err_file, start_new_session=True)
        except Exception as exc:
            err_file.close()
            take_report(report)
            red = _redact_worker_error(str(exc))
            self._thread_local.last_stderr = f"spawn_failed: {red}"[:240]
            print(f"[hl-worker] job failed to spawn: {red}", flush=True)
            return 1
        with self._procs_lock:
            self._active_procs.add(proc)
        rc_final = 1
        try:
            deadline = time.monotonic() + float(timeout_s)
            while True:
                rc = proc.poll()
                if rc is not None:
                    rc_final = int(rc)
                    break
                if self._stop_event.is_set():
                    self._signal_process_group(proc, signal.SIGTERM)
                    rc_final = self._end_process_group(proc, time.monotonic() + _TERM_GRACE_S)
                    break
                if time.monotonic() >= deadline:
                    print(f"[hl-worker] job timed out after {timeout_s}s: {' '.join(cmd[:3])}", flush=True)
                    self._signal_process_group(proc, signal.SIGTERM)
                    self._end_process_group(proc, time.monotonic() + _TERM_GRACE_S)
                    rc_final = 124
                    self._thread_local.last_stderr = f"timed out after {timeout_s}s"
                    break
                time.sleep(0.25)
        finally:
            with self._procs_lock:
                self._active_procs.discard(proc)
            self._thread_local.last_degradations = take_report(report)
            try:
                err_file.seek(0)
                raw_err = err_file.read().decode("utf-8", errors="replace")
                if raw_err:
                    sys.stderr.write(_redact_worker_error(raw_err))
                    sys.stderr.flush()
                    if rc_final != 0:
                        extracted = _extract_meaningful_stderr(raw_err, max_len=240)
                        if extracted:
                            if rc_final == 124:
                                prefix = f"timed out after {timeout_s}s"
                                self._thread_local.last_stderr = f"{prefix}: {extracted}"[:240]
                            else:
                                self._thread_local.last_stderr = extracted
            finally:
                err_file.close()
        return rc_final
