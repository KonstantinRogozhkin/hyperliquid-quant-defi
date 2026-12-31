"""Worker status: ``hl_worker_status.json`` (restore, publish, plane merge) and ``hl_worker_runs.jsonl``."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import tempfile
import threading
from typing import Any

from hl_quant.common.env import build_sha as env_build_sha
from hl_quant.common.jsonl_log import has_torn_tail
from hl_quant.common.run_triggers import RUN_TRIGGERS
from hl_quant.scheduling.base import SchedulerBase
from hl_quant.scheduling.degradations import degradation_rows, merge_degradations, own_degradation_rows
from hl_quant.scheduling.specs import JobSpec, _canonical_job_order, _testnet_exec_enabled
from hl_quant.common.degradation import public_degradation_counts, warn_degraded

# What a ``--run-once`` process may have written about a finished run that this worker did not see.
_EXTERNAL_RUN_FIELDS = (
    "state",
    "last_started_at_utc",
    "last_finished_at_utc",
    "last_exit_code",
    "last_duration_s",
    "last_error",
    "last_trigger",
    "runs_ok",
    "runs_failed",
    "alerted_failed",
    "last_failure_alert_utc",
    "degradations",
)


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        tmp.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
        tmp.replace(path)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)


def _fmt_next_run_utc(dt: datetime) -> str:
    return dt.strftime("%Y-%m-%d %H:%M:%S UTC") if dt.second > 0 else dt.strftime("%Y-%m-%d %H:%M UTC")


def _parse_status_utc(raw: object) -> datetime | None:
    if not isinstance(raw, str) or not raw.strip():
        return None
    s = raw.strip()
    for fmt in ("%Y-%m-%d %H:%M:%S UTC", "%Y-%m-%d %H:%M UTC"):
        try:
            return datetime.strptime(s, fmt).replace(tzinfo=timezone.utc)
        except ValueError:
            continue
    try:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except ValueError:
        return None


class StatusMixin(SchedulerBase):
    """Per-job status entries, the shared status file and the append-only run ledger."""

    def _load_existing_state(self) -> None:
        existing: dict[str, dict[str, Any]] = {}
        if self.status_path.is_file():
            try:
                raw = json.loads(self.status_path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    raw_planes = raw.get("planes")
                    if self.plane != "all" and isinstance(raw_planes, dict) and isinstance(raw_planes.get(self.plane), dict):
                        self._flock_skips_total = max(0, int(raw_planes[self.plane].get("flock_skips_total", 0) or 0))
                    elif self.plane == "all":
                        self._flock_skips_total = max(0, int(raw.get("flock_skips_total", 0) or 0))
                    for item in raw.get("jobs") or []:
                        if isinstance(item, dict) and item.get("name"):
                            existing[str(item["name"])] = item
            except Exception as exc:
                warn_degraded(__name__, "load_existing_state", exc)
        now = datetime.now(tz=timezone.utc)
        for job in self.jobs:
            enabled, reason = job.is_enabled()
            prev = existing.get(job.name, {})
            prev_state = str(prev.get("state") or "")
            prev_rc = prev.get("last_exit_code")
            if not enabled:
                restored_state = "disabled"
            elif prev_state == "running":
                # A job persisted as "running" was SIGKILLed / crashed before finishing its slot:
                # restore as "interrupted" (never "ok") so startup catch-up re-runs read-only jobs.
                restored_state = "interrupted"
            elif prev_state in {"ok", "failed", "interrupted"}:
                restored_state = prev_state
            elif prev_rc == 0:
                restored_state = "ok"
            elif prev_rc is not None:
                restored_state = "failed"
            else:
                restored_state = "idle"
            last_started = prev.get("last_started_at_utc")
            if restored_state == "interrupted" and job.readonly:
                # A read-only/paper job killed mid-flight by worker shutdown never finished its slot:
                # leave ``_last_slot_run`` clear and mark run history earlier than any catch-up slot so
                # ``collect_due_jobs`` re-runs the interrupted slot on startup instead of stranding it.
                self._last_started_dt[job.name] = datetime.min.replace(tzinfo=timezone.utc)
            elif isinstance(last_started, str) and len(last_started) >= 16:
                # Hydrate in-memory slot guard so a container restart inside a scheduled UTC slot
                # never executes `testnet_executor` or already-completed paper ledgers a second time,
                # while preserving second-level precision for sub-minute slots (e.g. :56:30) so an
                # earlier manual/bootstrap run between :56:00 and :56:29 never suppresses :56:30.
                parsed_started: datetime | None = None
                if len(last_started) >= 19:
                    try:
                        parsed_started = datetime.strptime(
                            last_started[:19], "%Y-%m-%d %H:%M:%S"
                        ).replace(tzinfo=timezone.utc)
                        self._last_started_dt[job.name] = parsed_started
                    except ValueError:
                        parsed_started = None
                if parsed_started is not None:
                    target_sec = job.second_for_minute(parsed_started.minute)
                    if target_sec > 0:
                        if parsed_started.second >= target_sec:
                            self._last_slot_run[job.name] = parsed_started.replace(
                                second=target_sec, microsecond=0
                            ).strftime("%Y-%m-%d %H:%M:%S")
                    else:
                        self._last_slot_run[job.name] = parsed_started.strftime("%Y-%m-%d %H:%M")
                else:
                    self._last_slot_run[job.name] = last_started[:16]
            prior_alerted = bool(prev["alerted_failed"]) if "alerted_failed" in prev else (restored_state == "failed")
            if prior_alerted and enabled:
                self._alerted_failed_jobs.add(job.name)
            prev_alert_utc = prev.get("last_failure_alert_utc")
            parsed_alert_dt = _parse_status_utc(prev_alert_utc)
            if parsed_alert_dt is not None:
                self._last_failure_alert_dt[job.name] = parsed_alert_dt
            prev_trigger = prev.get("last_trigger")
            self._state[job.name] = {
                "name": job.name,
                "description": job.description,
                "cron_expr": job.cron_expr,
                "plane": job.plane,
                "readonly": job.readonly,
                "enabled": enabled,
                "status_reason": reason,
                "state": restored_state,
                "last_started_at_utc": prev.get("last_started_at_utc"),
                "last_finished_at_utc": prev.get("last_finished_at_utc"),
                "last_exit_code": prev.get("last_exit_code"),
                "last_duration_s": prev.get("last_duration_s"),
                "last_error": prev.get("last_error"),
                "last_trigger": prev_trigger if isinstance(prev_trigger, str) and prev_trigger in RUN_TRIGGERS else None,
                "runs_ok": int(prev.get("runs_ok", 0)),
                "runs_failed": int(prev.get("runs_failed", 0)),
                "alerted_failed": job.name in self._alerted_failed_jobs,
                "last_failure_alert_utc": prev_alert_utc if isinstance(prev_alert_utc, str) else None,
                "enabled_since_utc": prev.get("enabled_since_utc") if prev.get("enabled") else None,
                "next_run_utc": _fmt_next_run_utc(job.next_run_utc(now)),
            }
            self._note_gate(self._state[job.name], enabled, reason, now)
            if job.name == "autopilot_allocator" and prev.get("deferred_for"):
                self._state[job.name]["deferred_for"] = prev["deferred_for"]

            if degraded := degradation_rows(prev.get("degradations")):
                self._state[job.name]["degradations"] = degraded

            prev_partial = prev.get("partial_runs")
            if isinstance(prev_partial, dict):
                self._state[job.name]["partial_runs"] = prev_partial
                for label, run in prev_partial.items():
                    if isinstance(run, dict) and run.get("alerted_failed"):
                        self._alerted_failed_jobs.add(f"{job.name}:{label}")

    @staticmethod
    def _note_gate(entry: dict[str, Any], enabled: bool, reason: str, now: datetime) -> None:
        """Is the job on, why, and since when: a job that has never started is late counting from that moment."""
        entry["enabled"] = enabled
        entry["status_reason"] = reason
        since = entry.get("enabled_since_utc") or now.strftime("%Y-%m-%d %H:%M:%S UTC")
        entry["enabled_since_utc"] = since if enabled else None

    def _run_entry(self, job: JobSpec) -> dict[str, Any]:
        """Where a run of ``job`` is recorded (``_status_lock`` held): the job's entry, or its partial run's own."""
        entry = self._state[job.name]
        if not job.partial:
            return entry
        runs = entry.setdefault("partial_runs", {})
        return runs.setdefault(job.partial, {"runs_ok": 0, "runs_failed": 0, "alerted_failed": False})

    def _own_facts(self, disk_doc: dict[str, Any] | None) -> dict[str, Any]:
        """Top-level status fields about this worker process itself. Absent when there is nothing to say."""
        facts: dict[str, Any] = {}
        # Another plane writes the same file: keep what it said about itself.
        others = disk_doc.get("worker_degradations") if disk_doc is not None and self.plane != "all" else None
        degraded = {k: v for k, v in others.items() if k != self.plane} if isinstance(others, dict) else {}
        if own := own_degradation_rows(public_degradation_counts() - self._degradations_at_start):
            degraded[self.plane] = own
        if degraded:
            facts["worker_degradations"] = degraded
        watch = self._live_stop_watch
        if watch is None and disk_doc is not None and self.plane != "all" and not self.live_stop_jobs():
            watch = disk_doc.get("live_stop_watch")
        if watch:
            facts["live_stop_watch"] = watch
        try:
            facts["data_disk_free_bytes"] = shutil.disk_usage(self.paper_dir).free
        except OSError as exc:
            warn_degraded(__name__, "disk_usage", exc)
        return facts

    def _record_degradations(self, entry: dict[str, Any], *, at_utc: str, healthy: bool, interrupted: bool) -> int:
        """Keep what the job process just reported (``_status_lock`` held). Returns the number of fallbacks."""
        found = self._thread_local.__dict__.pop("last_degradations", {})
        if interrupted:
            return 0
        if rows := merge_degradations(entry.get("degradations"), found, at_utc=at_utc, healthy=healthy):
            entry["degradations"] = rows
        return sum(found.values())

    RUNS_LOG_MAX_BYTES = 2_000_000
    RUNS_LOG_KEEP_LINES = 5_000

    def _append_run_record(self, record: dict[str, Any]) -> None:
        """Append one finished-run record to ``hl_worker_runs.jsonl``; never raises into the job runner.

        The ledger is size-bounded: past ``RUNS_LOG_MAX_BYTES`` it is atomically rewritten to its newest
        ``RUNS_LOG_KEEP_LINES`` lines so the read-only API tail stays O(1) and disk use stays flat.
        The whole append/read/replace runs under an exclusive ``flock`` on ``hl_worker_runs.lock`` so a
        concurrent ``--run-once`` process can never append between another process's rotation snapshot
        and its ``os.replace`` (which would silently drop that run record).
        """
        try:
            line = json.dumps(record, ensure_ascii=False, default=str)
        except (TypeError, ValueError):
            return
        with self._runs_log_lock:
            lock_fd = self._acquire_runs_log_file_lock()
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
                        try:
                            os.unlink(tmp)
                        except OSError:
                            pass
            except OSError as exc:
                print(f"[hl-worker] could not append run record for {record.get('job')}: {exc}", flush=True)
            finally:
                self._release_process_lock(lock_fd)

    def publish_status(
        self,
        now_utc: datetime | None = None,
        *,
        only_job: str | None = None,
    ) -> dict[str, Any]:
        now = now_utc or datetime.now(tz=timezone.utc)
        target_only = only_job if only_job is not None else self._single_job_mode
        with self._status_lock:
            for job in self.jobs:
                enabled, reason = job.is_enabled()
                entry = self._state[job.name]
                self._note_gate(entry, enabled, reason, now)
                preserve_forced_once = (
                    target_only == job.name and entry.get("state") in ("running", "ok", "failed", "interrupted")
                )
                if not enabled and entry["state"] != "running" and not preserve_forced_once:
                    entry["state"] = "disabled"
                entry["next_run_utc"] = _fmt_next_run_utc(job.next_run_utc(now))

            lock_fd = self._acquire_status_file_lock()
            try:
                disk_doc: dict[str, Any] | None = None
                if self.status_path.is_file():
                    try:
                        parsed = json.loads(self.status_path.read_text(encoding="utf-8"))
                        if isinstance(parsed, dict):
                            disk_doc = parsed
                    except Exception:
                        disk_doc = None

                if target_only and disk_doc is not None:
                    # `--run-once` mode: merge ONLY `target_only`'s updated entry into the live status file
                    # without clobbering the other jobs' counters/states or the daemon's `heartbeat_utc`.
                    disk_jobs_raw = disk_doc.get("jobs")
                    disk_by_name = (
                        {str(it["name"]): dict(it) for it in disk_jobs_raw if isinstance(it, dict) and it.get("name")}
                        if isinstance(disk_jobs_raw, list)
                        else {}
                    )
                    merged_jobs: list[dict[str, Any]] = []
                    seen_names: set[str] = set()
                    for j in self.jobs:
                        seen_names.add(j.name)
                        if j.name == target_only or j.name not in disk_by_name:
                            merged_jobs.append(dict(self._state[j.name]))
                        else:
                            merged_jobs.append(disk_by_name[j.name])
                    for extra_name, extra_entry in disk_by_name.items():
                        if extra_name not in seen_names:
                            merged_jobs.append(extra_entry)
                    payload = {
                        **disk_doc,
                        "service": str(disk_doc.get("service") or "hl-worker"),
                        "build_sha": str(disk_doc.get("build_sha") or env_build_sha()),
                        "started_at_utc": str(
                            disk_doc.get("started_at_utc") or self.started_at_utc.strftime("%Y-%m-%d %H:%M UTC")
                        ),
                        "heartbeat_utc": str(disk_doc.get("heartbeat_utc") or now.strftime("%Y-%m-%d %H:%M:%S UTC")),
                        "flock_skips_total": max(
                            int(disk_doc.get("flock_skips_total", 0) or 0),
                            int(self._flock_skips_total),
                        ),
                        "jobs": merged_jobs,
                    }
                else:
                    ext_running_overrides: dict[str, dict[str, Any]] = {}
                    if disk_doc is not None and not target_only:
                        # Absorb newer external `--run-once` runs/completions for jobs not currently running in-process.
                        disk_jobs_raw = disk_doc.get("jobs")
                        if isinstance(disk_jobs_raw, list):
                            for ditem in disk_jobs_raw:
                                if not isinstance(ditem, dict) or not ditem.get("name"):
                                    continue
                                jn = str(ditem["name"])
                                if jn not in self._state:
                                    continue
                                j_lock = self._job_locks.get(jn)
                                if j_lock is not None and j_lock.locked():
                                    continue
                                mem_entry = self._state[jn]
                                if mem_entry.get("state") == "running":
                                    continue
                                if ditem.get("state") == "running":
                                    d_start = _parse_status_utc(ditem.get("last_started_at_utc"))
                                    lock_file = self.paper_dir / "locks" / f"{jn}.lock"
                                    ext_alive = (not lock_file.is_file()) or self._is_process_lock_held(jn)
                                    if ext_alive and d_start is not None and 0.0 <= (now - d_start).total_seconds() <= 1800.0:
                                        ext_running_overrides[jn] = dict(ditem)
                                        prev_st = self._last_started_dt.get(jn)
                                        if prev_st is None or d_start > prev_st:
                                            self._last_started_dt[jn] = d_start
                                        continue
                                    if not ext_alive and mem_entry.get("state") in ("idle", "running"):
                                        mem_entry["state"] = "interrupted"
                                disk_total = int(ditem.get("runs_ok", 0)) + int(ditem.get("runs_failed", 0))
                                mem_total = int(mem_entry.get("runs_ok", 0)) + int(mem_entry.get("runs_failed", 0))
                                if disk_total > mem_total:
                                    for k in _EXTERNAL_RUN_FIELDS:
                                        if k in ditem:
                                            mem_entry[k] = ditem[k]
                                    d_started = _parse_status_utc(ditem.get("last_started_at_utc"))
                                    if d_started is not None:
                                        prev_started = self._last_started_dt.get(jn)
                                        if prev_started is None or d_started > prev_started:
                                            self._last_started_dt[jn] = d_started
                                    if bool(ditem.get("alerted_failed")):
                                        self._alerted_failed_jobs.add(jn)
                                        alert_dt = _parse_status_utc(ditem.get("last_failure_alert_utc"))
                                        if alert_dt is not None:
                                            self._last_failure_alert_dt[jn] = alert_dt
                                    else:
                                        self._alerted_failed_jobs.discard(jn)
                                        self._last_failure_alert_dt.pop(jn, None)
                                        self._last_failure_alert_mono.pop(jn, None)
                    own_jobs_list = [
                        dict(ext_running_overrides.get(j.name) or self._state[j.name])
                        for j in self.jobs
                    ]
                    merged_jobs_out = list(own_jobs_list)
                    planes_meta: dict[str, dict[str, Any]] = {}
                    cur_build_sha = env_build_sha()
                    if self.plane != "all":
                        own_names = {j.name for j in self.jobs}
                        if isinstance(disk_doc, dict):
                            existing_planes = disk_doc.get("planes")
                            if isinstance(existing_planes, dict):
                                for pk, pv in existing_planes.items():
                                    if isinstance(pv, dict):
                                        planes_meta[str(pk)] = dict(pv)
                            disk_jobs_raw = disk_doc.get("jobs")
                            if isinstance(disk_jobs_raw, list):
                                other_plane_jobs = [
                                    dict(d)
                                    for d in disk_jobs_raw
                                    if isinstance(d, dict)
                                    and d.get("name")
                                    and str(d["name"]) not in own_names
                                    and (str(d.get("plane") or "") != self.plane or bool(d.get("in_process")))
                                ]
                                merged_jobs_out = own_jobs_list + other_plane_jobs
                        own_plane_inproc = sum(
                            1
                            for d in merged_jobs_out
                            if bool(d.get("in_process"))
                            and str(d.get("name") or "") not in own_names
                            and str(d.get("plane") or self.plane) == self.plane
                        )
                        prev_plane_meta = dict(planes_meta.get(self.plane) or {})
                        planes_meta[self.plane] = {
                            **prev_plane_meta,
                            "started_at_utc": self.started_at_utc.strftime("%Y-%m-%d %H:%M UTC"),
                            "heartbeat_utc": now.strftime("%Y-%m-%d %H:%M:%S UTC"),
                            "jobs_count": len(self.jobs) + own_plane_inproc,
                            "build_sha": cur_build_sha,
                            "flock_skips_total": int(self._flock_skips_total),
                        }
                    elif self._inprocess_runner is not None and isinstance(disk_doc, dict):
                        own_names = {j.name for j in self.jobs}
                        existing_planes = disk_doc.get("planes")
                        if isinstance(existing_planes, dict):
                            for pk, pv in existing_planes.items():
                                if isinstance(pv, dict):
                                    planes_meta[str(pk)] = dict(pv)
                        disk_jobs_raw = disk_doc.get("jobs")
                        inproc_jobs: list[dict[str, Any]] = []
                        if isinstance(disk_jobs_raw, list):
                            inproc_jobs = [
                                dict(d)
                                for d in disk_jobs_raw
                                if isinstance(d, dict)
                                and d.get("name")
                                and str(d["name"]) not in own_names
                                and bool(d.get("in_process"))
                            ]
                            merged_jobs_out = own_jobs_list + inproc_jobs
                        if self.plane in planes_meta:
                            prev_plane_meta = dict(planes_meta.get(self.plane) or {})
                            planes_meta[self.plane] = {
                                **prev_plane_meta,
                                "started_at_utc": self.started_at_utc.strftime("%Y-%m-%d %H:%M UTC"),
                                "heartbeat_utc": now.strftime("%Y-%m-%d %H:%M:%S UTC"),
                                "jobs_count": len(self.jobs) + len(inproc_jobs),
                                "build_sha": cur_build_sha,
                                "flock_skips_total": int(self._flock_skips_total),
                            }
                    if len(merged_jobs_out) > 1:
                        job_order = _canonical_job_order()
                        merged_jobs_out.sort(
                            key=lambda item: (
                                job_order.get(str(item.get("name") or ""), 10_000),
                                str(item.get("name") or ""),
                            )
                        )
                    total_flock_skips = (
                        max(
                            int(self._flock_skips_total),
                            sum(int(pm.get("flock_skips_total", 0) or 0) for pm in planes_meta.values()),
                        )
                        if planes_meta
                        else int(self._flock_skips_total)
                    )
                    payload = {
                        "service": "hl-worker",
                        "plane": "multi" if len(planes_meta) > 1 else self.plane,
                        "build_sha": cur_build_sha,
                        "started_at_utc": self.started_at_utc.strftime("%Y-%m-%d %H:%M UTC"),
                        "heartbeat_utc": now.strftime("%Y-%m-%d %H:%M:%S UTC"),
                        "telegram_enabled": self.telegram_enabled, **self._env_status,
                        "testnet_execution_enabled": _testnet_exec_enabled()[0],
                        "flock_skips_total": total_flock_skips,
                        "jobs": merged_jobs_out,
                    }
                    payload.update(self._own_facts(disk_doc))
                    if planes_meta:
                        payload["planes"] = planes_meta
                    if self.env_profile_name is not None:
                        payload["env_profile"] = self.env_profile_name
                try:
                    _write_json_atomic(self.status_path, payload)
                except OSError as exc:
                    # Telemetry only: a full disk must not stop the worker (and SIGTERM its children).
                    warn_degraded(__name__, "write_status", exc)
                if not target_only:
                    try:
                        from hl_quant.diagnostics.standards import ensure_deploy_epoch_file

                        ensure_deploy_epoch_file(
                            self.paper_dir,
                            build_sha=str(payload.get("build_sha") or "dev"),
                            now_ms=int(now.timestamp() * 1000.0),
                        )
                    except Exception as exc:
                        warn_degraded(__name__, "deploy_epoch_file", exc)
                return payload
            finally:
                self._release_process_lock(lock_fd)

    def _mark_job_queued(self, job_name: str) -> None:
        with self._status_lock:
            self._queued_or_running[job_name] = self._queued_or_running.get(job_name, 0) + 1

    def _unmark_job_queued(self, job_name: str) -> None:
        with self._status_lock:
            cur = self._queued_or_running.get(job_name, 0) - 1
            if cur > 0:
                self._queued_or_running[job_name] = cur
            else:
                self._queued_or_running.pop(job_name, None)

    def _record_flock_skip(self, job_name: str) -> None:
        """Increment cross-process flock skip counter and persist to ``hl_worker_status.json``."""
        with self._status_lock:
            self._flock_skips_total += 1
            entry = self._state.get(job_name)
            if isinstance(entry, dict):
                entry["flock_skips"] = int(entry.get("flock_skips", 0) or 0) + 1
        try:
            self.publish_status()
        except Exception as exc:
            warn_degraded(__name__, "publish_status", exc)
