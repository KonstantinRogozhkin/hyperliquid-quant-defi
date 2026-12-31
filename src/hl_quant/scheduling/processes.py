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
        if proc.poll() is not None:
            return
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
            remaining = max(0.0, deadline - time.monotonic())
            try:
                proc.wait(timeout=remaining)
            except subprocess.TimeoutExpired:
                self._signal_process_group(proc, signal.SIGKILL)
                try:
                    proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    pass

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
                    try:
                        rc_final = int(proc.wait(timeout=_TERM_GRACE_S))
                    except subprocess.TimeoutExpired:
                        self._signal_process_group(proc, signal.SIGKILL)
                        try:
                            rc_final = int(proc.wait(timeout=2.0))
                        except subprocess.TimeoutExpired:
                            rc_final = 137
                    break
                if time.monotonic() >= deadline:
                    print(f"[hl-worker] job timed out after {timeout_s}s: {' '.join(cmd[:3])}", flush=True)
                    self._signal_process_group(proc, signal.SIGTERM)
                    try:
                        proc.wait(timeout=_TERM_GRACE_S)
                    except subprocess.TimeoutExpired:
                        self._signal_process_group(proc, signal.SIGKILL)
                        try:
                            proc.wait(timeout=2.0)
                        except subprocess.TimeoutExpired:
                            pass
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
