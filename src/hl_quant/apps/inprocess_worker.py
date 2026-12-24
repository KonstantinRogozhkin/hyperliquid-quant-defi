"""In-process fast job runner for the ``worker-exec`` plane (zero subprocess overhead).

Executes lightweight health/watchdog loops directly inside the scheduler process without
forking Python or re-importing ``numpy``, while recording run telemetry into
``hl_worker_runs.jsonl`` and lock-merging status updates into ``hl_worker_status.json``
under the exact same ``flock`` discipline as :mod:`hl_quant.scheduler`.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import html
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import threading
import time
from typing import Any

from hl_quant.common.env import build_sha as env_build_sha
from hl_quant.common.io import write_json_atomic
from hl_quant.common.jsonl_log import has_torn_tail
from hl_quant.data.market_data_bus import default_market_snapshot_path, load_fresh_bus_snapshot

__all__ = [
    "InProcessJobSpec",
    "InProcessRunResult",
    "InProcessLoopRunner",
    "bus_health_probe",
    "worker_watchdog_fast",
    "default_inprocess_job_specs",
]

_BOT_TOKEN_RE = re.compile(r"bot\d+:[A-Za-z0-9_-]{20,}")
_HEX64_RE = re.compile(r"(?<![0-9a-fA-F])(?:0x)?[0-9a-fA-F]{64}(?![0-9a-fA-F])")
_EVM40_RE = re.compile(r"\b0x[0-9a-fA-F]{40}\b")


def _redact_error(raw: str, max_len: int = 240) -> str:
    s = _BOT_TOKEN_RE.sub("bot[REDACTED]", raw)
    s = _HEX64_RE.sub("0x[REDACTED_KEY]", s)
    return _EVM40_RE.sub(lambda m: f"{m.group(0)[:6]}...{m.group(0)[-4:]}", s)[:max_len]


def _acquire_file_lock(lock_path: Path) -> int:
    try:
        import fcntl

        lock_path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(lock_path, os.O_RDWR | os.O_CREAT, 0o644)
    except (ImportError, OSError):
        return -1
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        return fd
    except OSError:
        os.close(fd)
        return -1


def _release_file_lock(fd: int | None) -> None:
    if fd is not None and fd >= 0:
        try:
            os.close(fd)
        except OSError:
            pass


@dataclass(frozen=True, slots=True)
class InProcessJobSpec:
    """Declarative specification for a fast in-process job executed inside ``worker-exec``."""

    name: str
    interval_s: float
    handler: Callable[[Path], dict[str, Any]]
    timeout_s: float = 15.0
    plane: str = "execution"


@dataclass(frozen=True, slots=True)
class InProcessRunResult:
    """Outcome of a single in-process fast job execution."""

    job: str
    ok: bool
    duration_s: float
    detail: str
    error: str | None
    ts_ms: int


def bus_health_probe(data_dir: Path, *, max_age_s: float = 30.0) -> dict[str, Any]:
    """Verify freshness and integrity of the shared ``MarketDataBus`` snapshot."""
    now_ms = int(time.time() * 1000)
    snap = load_fresh_bus_snapshot(data_dir, max_age_s=max_age_s, now_ms=now_ms)
    exists = default_market_snapshot_path(data_dir).is_file() or default_market_snapshot_path(data_dir / "paper").is_file()
    if snap is None and exists:
        # Short single retry to absorb atomic rename/read races while market-data flushes snapshot.json
        time.sleep(0.05)
        now_ms = int(time.time() * 1000)
        snap = load_fresh_bus_snapshot(data_dir, max_age_s=max_age_s, now_ms=now_ms)
    if snap is not None:
        age_s = round(max(0.0, (now_ms - int(snap.get("ts_ms") or 0)) / 1000.0), 3)
        coins = len(snap.get("books_by_coin") or {}) or len(snap.get("oracle_by_coin") or {})
        seq = int(snap.get("seq") or 0)
        warn_threshold_s = max(10.0, 0.75 * max(0.0, float(max_age_s)))
        warn = age_s > warn_threshold_s
        detail = f"bus_fresh age_s={age_s:.2f} coins={coins} seq={seq}" + (" warn=high_age" if warn else "")
        return {
            "ok": True,
            "fresh": True,
            "warn": warn,
            "age_s": age_s,
            "ws_connected": bool(snap.get("ws_connected", False)),
            "coins": coins,
            "seq": seq,
            "detail": detail,
        }
    exists = exists or default_market_snapshot_path(data_dir).is_file() or default_market_snapshot_path(data_dir / "paper").is_file()
    reason = "bus_snapshot_stale_or_corrupt" if exists else "bus_snapshot_missing"
    return {"ok": False, "fresh": False, "exists": exists, "detail": reason, "error": reason}


def worker_watchdog_fast(data_dir: Path, *, stale_lock_age_s: float = 3600.0) -> dict[str, Any]:
    """Verify ``data_dir`` writability and prune unlocked stale ``locks/*.lock`` files."""
    root = Path(data_dir)
    try:
        root.mkdir(parents=True, exist_ok=True)
        probe = root / f".watchdog_probe.{os.getpid()}.{threading.get_ident()}.{time.time_ns()}.tmp"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink(missing_ok=True)
    except OSError as exc:
        err = _redact_error(f"data_dir_unwritable: {exc}")
        return {"ok": False, "writable": False, "cleaned_locks": 0, "checked_locks": 0, "detail": err, "error": err}

    locks_dir = root / "locks"
    checked = idle_locks = held_locks = 0
    if locks_dir.is_dir():
        try:
            import fcntl
        except ImportError:
            fcntl = None  # type: ignore[assignment]
        # Never unlink POSIX flock coordination files: unlinking while another process holds an
        # open fd on the old inode allows two schedulers to lock different inodes concurrently.
        for lock_file in sorted(locks_dir.glob("*.lock")):
            if not lock_file.is_file():
                continue
            checked += 1
            if fcntl is None:
                continue
            fd = -1
            try:
                fd = os.open(lock_file, os.O_RDWR)
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                idle_locks += 1
            except BlockingIOError:
                held_locks += 1
            except OSError:
                continue
            finally:
                _release_file_lock(fd)

    return {
        "ok": True,
        "writable": True,
        "cleaned_locks": 0,
        "checked_locks": checked,
        "idle_locks": idle_locks,
        "held_locks": held_locks,
        "detail": f"writable=true checked_locks={checked} held={held_locks} idle={idle_locks}",
    }


def default_inprocess_job_specs(*, plane: str = "execution") -> list[InProcessJobSpec]:
    """Return built-in lightweight in-process fast jobs for ``worker-exec``."""
    eff_plane = str(plane or "execution").strip().lower() or "execution"
    return [
        InProcessJobSpec(name="bus_health_probe", interval_s=20.0, handler=bus_health_probe, timeout_s=5.0, plane=eff_plane),
        InProcessJobSpec(
            name="worker_watchdog_fast", interval_s=60.0, handler=worker_watchdog_fast, timeout_s=10.0, plane=eff_plane
        ),
    ]


def _format_inprocess_alert_html(
    *,
    job: InProcessJobSpec,
    recovered: bool,
    result: InProcessRunResult,
    build_sha: str,
    observed_at_utc: str,
) -> str:
    icon = "🟢" if recovered else "🚨"
    title = f"hl-worker: восстановлен {job.name}" if recovered else f"hl-worker: сбой {job.name}"
    err_html = (
        f"<p><b>Ошибка:</b> <code>{html.escape(result.error[:240])}</code></p>"
        if (not recovered and result.error)
        else ""
    )
    return (
        f"<h1>{icon} {html.escape(title)}</h1>"
        f"<p><b>Время:</b> {html.escape(observed_at_utc)} · <b>SHA:</b> <code>{html.escape(build_sha[:12])}</code><br>"
        f"<b>Расписание:</b> <code>every {job.interval_s:g}s (in-process)</code> · "
        f"<b>Exit code:</b> <code>{0 if result.ok else 1}</code> · "
        f"<b>Время:</b> {result.duration_s:.2f}s</p>"
        f"{err_html}"
        "<footer>Автоматический watchdog hl_quant.apps.inprocess_worker</footer>"
    )


class InProcessLoopRunner:
    """Executes registered fast jobs in-process with scheduler-compatible telemetry and lock-merge."""

    RUNS_LOG_MAX_BYTES = 2_000_000
    RUNS_LOG_KEEP_LINES = 5_000
    OK_RUN_LOG_INTERVAL_S = 900.0

    def __init__(
        self,
        *,
        data_dir: Path,
        jobs: Sequence[InProcessJobSpec] | None = None,
        plane: str = "execution",
        build_sha: str | None = None,
        ok_run_log_interval_s: float = OK_RUN_LOG_INTERVAL_S,
        alert_sender: Callable[[str], Any] | None = None,
        alert_cooldown_s: float = 3600.0,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.plane = str(plane or "execution").strip().lower() or "execution"
        self.jobs: list[InProcessJobSpec] = (
            list(jobs) if jobs is not None else default_inprocess_job_specs(plane=self.plane)
        )
        self.status_path = self.data_dir / "hl_worker_status.json"
        self.status_lock_path = self.data_dir / "hl_worker_status.lock"
        self.runs_log_path = self.data_dir / "hl_worker_runs.jsonl"
        self.runs_log_lock_path = self.data_dir / "hl_worker_runs.lock"
        self.build_sha = build_sha or env_build_sha()
        self.ok_run_log_interval_s = max(0.0, float(ok_run_log_interval_s))
        self._alert_sender = alert_sender
        self.alert_cooldown_s = max(0.0, float(alert_cooldown_s))
        self.started_at_utc = datetime.now(tz=timezone.utc)
        self._last_run_mono: dict[str, float] = {}
        # A handler that outlived its timeout keeps running in its own thread (Python cannot kill it); the job
        # is not started again until that thread ends, so two runs of one job never overlap.
        self._stuck_runs: dict[str, threading.Thread] = {}
        self._last_job_ok: dict[str, bool] = {}
        self._last_ok_logged_ts: dict[str, float] = {}
        self._alerted_failed_jobs: set[str] = set()
        self._last_failure_alert_ts: dict[str, float] = {}
        self._last_failure_alert_utc: dict[str, str] = {}
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._runs_lock = threading.Lock()
        self._status_lock = threading.Lock()
        self._hydrate_alert_state()

    def _hydrate_alert_state(self) -> None:
        if not self.status_path.is_file():
            return
        try:
            parsed = json.loads(self.status_path.read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError):
            return
        if not isinstance(parsed, dict) or not isinstance(parsed.get("jobs"), list):
            return
        job_names = {j.name for j in self.jobs}
        for item in parsed["jobs"]:
            if not isinstance(item, dict):
                continue
            jname = str(item.get("name") or "")
            if jname not in job_names:
                continue
            if bool(item.get("alerted_failed")):
                self._alerted_failed_jobs.add(jname)
            prev_alert_utc = item.get("last_failure_alert_utc")
            if isinstance(prev_alert_utc, str) and prev_alert_utc.strip():
                self._last_failure_alert_utc[jname] = prev_alert_utc.strip()
                try:
                    dt = datetime.strptime(prev_alert_utc.strip(), "%Y-%m-%d %H:%M:%S UTC").replace(tzinfo=timezone.utc)
                    self._last_failure_alert_ts[jname] = dt.timestamp()
                except ValueError:
                    pass

    def _maybe_send_alert(self, job: InProcessJobSpec, result: InProcessRunResult, *, end_dt: datetime) -> None:
        end_str = end_dt.strftime("%Y-%m-%d %H:%M:%S UTC")
        end_ts = end_dt.timestamp()
        if self._alert_sender is None:
            if result.ok:
                self._alerted_failed_jobs.discard(job.name)
                self._last_failure_alert_ts.pop(job.name, None)
                self._last_failure_alert_utc.pop(job.name, None)
            return

        should_send = False
        recovered = False
        if not result.ok:
            last_ts = self._last_failure_alert_ts.get(job.name)
            if last_ts is None or (end_ts - last_ts) >= self.alert_cooldown_s:
                should_send = True
        elif job.name in self._alerted_failed_jobs:
            should_send = True
            recovered = True

        if not should_send:
            return
        try:
            rich = _format_inprocess_alert_html(
                job=job,
                recovered=recovered,
                result=result,
                build_sha=self.build_sha,
                observed_at_utc=end_str,
            )
            dispatched = self._alert_sender(rich)
        except Exception as exc:  # noqa: BLE001
            print(
                f"[hl-worker] failed to send in-process alert for {job.name}: {_redact_error(str(exc))}",
                file=sys.stderr,
                flush=True,
            )
            return
        if dispatched is False:
            return
        if not recovered:
            self._alerted_failed_jobs.add(job.name)
            self._last_failure_alert_ts[job.name] = end_ts
            self._last_failure_alert_utc[job.name] = end_str
        else:
            self._alerted_failed_jobs.discard(job.name)
            self._last_failure_alert_ts.pop(job.name, None)
            self._last_failure_alert_utc.pop(job.name, None)

    def register(self, job: InProcessJobSpec) -> None:
        """Register or replace an in-process job spec by name."""
        self.jobs = [j for j in self.jobs if j.name != job.name]
        self.jobs.append(job)

    def _append_run_record(self, record: dict[str, Any]) -> None:
        try:
            line = json.dumps(record, ensure_ascii=False, default=str)
        except (TypeError, ValueError):
            return
        with self._runs_lock:
            lock_fd = _acquire_file_lock(self.runs_log_lock_path)
            try:
                self.runs_log_path.parent.mkdir(parents=True, exist_ok=True)
                prefix = "\n" if has_torn_tail(self.runs_log_path) else ""
                with self.runs_log_path.open("a", encoding="utf-8") as fh:
                    fh.write(prefix + line + "\n")
                if self.runs_log_path.stat().st_size > self.RUNS_LOG_MAX_BYTES:
                    lines = self.runs_log_path.read_text(encoding="utf-8", errors="replace").splitlines()
                    keep = [ln for ln in lines if ln.strip()][-self.RUNS_LOG_KEEP_LINES :]
                    fd, tmp = tempfile.mkstemp(dir=str(self.runs_log_path.parent), prefix=".hl_worker_runs.", suffix=".tmp")
                    try:
                        with os.fdopen(fd, "w", encoding="utf-8") as out:
                            out.write("\n".join(keep) + "\n")
                        cur_umask = os.umask(0o077)
                        os.umask(cur_umask)
                        os.chmod(tmp, 0o644 & ~cur_umask)
                        os.replace(tmp, self.runs_log_path)
                    except OSError:
                        Path(tmp).unlink(missing_ok=True)
            except OSError:
                pass
            finally:
                _release_file_lock(lock_fd)

    def _merge_status_entry(
        self,
        job: InProcessJobSpec,
        result: InProcessRunResult,
        *,
        start_dt: datetime,
        end_dt: datetime,
    ) -> None:
        start_str = start_dt.strftime("%Y-%m-%d %H:%M:%S UTC")
        end_str = end_dt.strftime("%Y-%m-%d %H:%M:%S UTC")
        next_str = (end_dt + timedelta(seconds=max(0.0, float(job.interval_s)))).strftime("%Y-%m-%d %H:%M:%S UTC")

        with self._status_lock:
            lock_fd = _acquire_file_lock(self.status_lock_path)
            try:
                disk_doc: dict[str, Any] = {}
                if self.status_path.is_file():
                    try:
                        parsed = json.loads(self.status_path.read_text(encoding="utf-8"))
                        if isinstance(parsed, dict):
                            disk_doc = parsed
                    except (OSError, ValueError, TypeError):
                        disk_doc = {}

                raw_jobs = disk_doc.get("jobs")
                existing_jobs = (
                    [dict(it) for it in raw_jobs if isinstance(it, dict) and it.get("name")]
                    if isinstance(raw_jobs, list)
                    else []
                )
                prev = next((it for it in existing_jobs if str(it["name"]) == job.name), {})
                entry: dict[str, Any] = {
                    "name": job.name,
                    "description": f"In-process fast job ({job.interval_s:g}s): {job.name}",
                    "cron_expr": f"every {job.interval_s:g}s (in-process)",
                    "plane": job.plane,
                    "readonly": True,
                    "enabled": True,
                    "status_reason": "active",
                    "state": "ok" if result.ok else "failed",
                    "last_started_at_utc": start_str,
                    "last_finished_at_utc": end_str,
                    "last_exit_code": 0 if result.ok else 1,
                    "last_duration_s": result.duration_s,
                    "last_error": result.error,
                    "runs_ok": int(prev.get("runs_ok", 0)) + (1 if result.ok else 0),
                    "runs_failed": int(prev.get("runs_failed", 0)) + (0 if result.ok else 1),
                    "alerted_failed": job.name in self._alerted_failed_jobs,
                    "last_failure_alert_utc": self._last_failure_alert_utc.get(job.name),
                    "next_run_utc": next_str,
                    "in_process": True,
                    "detail": result.detail,
                }
                merged_jobs = [entry if str(it["name"]) == job.name else it for it in existing_jobs]
                if not any(str(it["name"]) == job.name for it in existing_jobs):
                    merged_jobs.append(entry)

                raw_planes = disk_doc.get("planes")
                planes_meta: dict[str, dict[str, Any]] = (
                    {str(pk): dict(pv) for pk, pv in raw_planes.items() if isinstance(pv, dict)}
                    if isinstance(raw_planes, dict)
                    else {}
                )
                cur_plane = dict(planes_meta.get(job.plane) or {})
                cur_plane.setdefault("started_at_utc", self.started_at_utc.strftime("%Y-%m-%d %H:%M UTC"))
                cur_plane.setdefault("heartbeat_utc", end_str)
                cur_plane.setdefault("build_sha", self.build_sha)
                cur_plane["in_process_heartbeat_utc"] = end_str
                planes_meta[job.plane] = cur_plane

                payload: dict[str, Any] = {
                    **disk_doc,
                    "service": str(disk_doc.get("service") or "hl-worker"),
                    "plane": "multi" if len(planes_meta) > 1 else str(disk_doc.get("plane") or self.plane),
                    "build_sha": str(disk_doc.get("build_sha") or self.build_sha),
                    "started_at_utc": str(
                        disk_doc.get("started_at_utc") or self.started_at_utc.strftime("%Y-%m-%d %H:%M UTC")
                    ),
                    "heartbeat_utc": str(disk_doc.get("heartbeat_utc") or end_str),
                    "jobs": merged_jobs,
                    "planes": planes_meta,
                }
                write_json_atomic(self.status_path, payload)
            finally:
                _release_file_lock(lock_fd)

    def _call_with_deadline(self, job: InProcessJobSpec) -> Any:
        """Run ``job.handler`` and wait at most ``job.timeout_s``; a slow handler fails the run, not the loop.

        ``timeout_s <= 0`` runs the handler inline with no deadline.
        """
        if job.timeout_s <= 0:
            return job.handler(self.data_dir)
        stuck = self._stuck_runs.get(job.name)
        if stuck is not None:
            if stuck.is_alive():
                raise TimeoutError("previous_run_still_running")
            del self._stuck_runs[job.name]
        box: dict[str, Any] = {}

        def _target() -> None:
            try:
                box["out"] = job.handler(self.data_dir)
            except BaseException as exc:  # noqa: BLE001 - re-raised in the caller's thread below
                box["exc"] = exc

        worker = threading.Thread(target=_target, name=f"hl-inprocess-job-{job.name}", daemon=True)
        worker.start()
        worker.join(timeout=job.timeout_s)
        if worker.is_alive():
            self._stuck_runs[job.name] = worker
            raise TimeoutError(f"timeout_after_{job.timeout_s:g}s")
        if "exc" in box:
            raise box["exc"]
        return box.get("out")

    def run_job(self, job: InProcessJobSpec, *, now_utc: datetime | None = None) -> InProcessRunResult:
        """Execute one registered job directly in-process and persist run/status telemetry."""
        start_dt = now_utc or datetime.now(tz=timezone.utc)
        t0 = time.monotonic()
        ok = True
        detail = ""
        error: str | None = None
        try:
            out = self._call_with_deadline(job)
            if isinstance(out, dict):
                ok = bool(out.get("ok", True))
                detail = str(out.get("detail") or "")
                if not ok:
                    error = _redact_error(str(out.get("error") or detail or "handler_returned_not_ok"))
            else:
                detail = str(out) if out is not None else "ok"
        except Exception as exc:  # noqa: BLE001
            ok = False
            error = _redact_error(f"{type(exc).__name__}: {exc}")
            detail = error

        duration_s = round(max(0.0, time.monotonic() - t0), 4)
        end_dt = now_utc or datetime.now(tz=timezone.utc)
        ts_ms = int(end_dt.timestamp() * 1000)
        result = InProcessRunResult(
            job=job.name, ok=ok, duration_s=duration_s, detail=detail, error=error, ts_ms=ts_ms
        )
        self._last_run_mono[job.name] = time.monotonic()
        self._maybe_send_alert(job, result, end_dt=end_dt)

        prev_ok = self._last_job_ok.get(job.name)
        end_ts_s = end_dt.timestamp()
        last_ok_ts = self._last_ok_logged_ts.get(job.name)
        state_changed = prev_ok is None or prev_ok != ok
        ok_log_due = last_ok_ts is None or (end_ts_s - last_ok_ts) >= self.ok_run_log_interval_s
        if (not ok) or state_changed or ok_log_due:
            self._append_run_record(
                {
                    "ts_ms": ts_ms,
                    "finished_at_utc": end_dt.strftime("%Y-%m-%d %H:%M:%S UTC"),
                    "job": job.name,
                    "state": "ok" if ok else "failed",
                    "exit_code": 0 if ok else 1,
                    "duration_s": duration_s,
                    "attempts": 1,
                    "last_error": error,
                    "in_process": True,
                    "detail": detail,
                }
            )
            if ok:
                self._last_ok_logged_ts[job.name] = end_ts_s
        self._last_job_ok[job.name] = ok

        self._merge_status_entry(job, result, start_dt=start_dt, end_dt=end_dt)
        return result

    def run_once(
        self,
        *,
        force: bool = False,
        now_mono: float | None = None,
        now_utc: datetime | None = None,
    ) -> list[InProcessRunResult]:
        """Run all due registered fast jobs synchronously in-process."""
        ref_mono = float(now_mono if now_mono is not None else time.monotonic())
        results: list[InProcessRunResult] = []
        for job in list(self.jobs):
            last_mono = self._last_run_mono.get(job.name)
            if force or last_mono is None or (ref_mono - last_mono) >= max(0.0, float(job.interval_s)):
                results.append(self.run_job(job, now_utc=now_utc))
        return results

    def start_background(self, *, stop_event: threading.Event | None = None, poll_s: float = 1.0) -> threading.Thread:
        """Start a daemon background loop executing due in-process fast jobs until stopped."""
        ev = stop_event if stop_event is not None else self._stop_event
        sleep_s = max(0.05, float(poll_s))

        def _loop() -> None:
            while not ev.is_set() and not self._stop_event.is_set():
                try:
                    self.run_once()
                except Exception:
                    pass
                if ev.wait(timeout=sleep_s):
                    break

        th = threading.Thread(target=_loop, name=f"hl-inprocess-{self.plane}", daemon=True)
        self._thread = th
        th.start()
        return th

    def stop(self, *, timeout_s: float = 5.0) -> None:
        """Signal the background loop to stop and wait up to ``timeout_s`` seconds."""
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=max(0.1, float(timeout_s)))
