"""Build metadata, worker-scheduler plane/job health and artifact-freshness collectors."""

from __future__ import annotations

from typing import Any

from hl_quant.telemetry.core import MetricsContext, _num, _parse_utc_timestamp, _PromBuilder


def collect_build_info(b: _PromBuilder, ctx: MetricsContext) -> None:
    """Emit ``hl_build_info`` from ``overview.build_info``."""
    overview = ctx.overview
    build = overview.get("build_info") or {}
    if isinstance(build, dict):
        b.emit(
            "hl_build_info",
            1.0,
            help_text="Build metadata for hl-backend",
            labels={
                "service": build.get("service", "hl-backend"),
                "sha": str(build.get("sha", "dev"))[:12],
            },
        )


def _emit_degradations(b: _PromBuilder, rows: Any, labels: dict[str, str], *, active_job: bool = False) -> None:
    """One table of ``hl_quant.scheduling.degradations``: totals and, for a job on a schedule, how long the series lasts."""
    for row in rows if isinstance(rows, list) else ():
        if not isinstance(row, dict) or not row.get("module") or not row.get("op"):
            continue
        lbl = {**labels, "module": str(row["module"]), "op": str(row["op"])}
        b.emit(
            "hl_degradations_total",
            row.get("total"),
            metric_type="counter",
            help_text="Best-effort reads that fell back to an empty or default value, per worker job, module and operation",
            labels=lbl,
        )
        if not active_job:
            continue
        since, last = _parse_utc_timestamp(row.get("since_utc")), _parse_utc_timestamp(row.get("last_utc"))
        b.emit(
            "hl_degradation_streak_seconds",
            max(0.0, (last - since).total_seconds()) if since is not None and last is not None else 0.0,
            help_text="Time between the first and the last run of an unbroken series of runs with this fallback (0 after a clean run)",
            labels=lbl,
        )


def _emit_live_stop_watch(b: _PromBuilder, ws: dict[str, Any]) -> None:
    """The thread that checks paper stops between ticks. No samples while it is switched off."""
    watch = ws.get("live_stop_watch")
    if not isinstance(watch, dict):
        return
    b.emit(
        "hl_live_stop_watch_failed_passes",
        watch.get("failed_passes"),
        help_text="Passes of the live stop watch in a row that could not check every book (one pass every 15 seconds)",
    )
    last_ok, heartbeat = _parse_utc_timestamp(watch.get("last_ok_utc")), _parse_utc_timestamp(ws.get("heartbeat_utc"))
    if last_ok is not None and heartbeat is not None:
        # Against the heartbeat, not the clock: a stopped worker has its own alert.
        b.emit(
            "hl_live_stop_watch_ok_age_seconds",
            max(0.0, (heartbeat - last_ok).total_seconds()),
            help_text="Seconds from the last pass of the live stop watch that checked every book to the worker heartbeat",
        )


def _emit_worker_process(b: _PromBuilder, ws: dict[str, Any]) -> None:
    """What the worker says about its own process, next to its jobs."""
    _emit_live_stop_watch(b, ws)
    b.emit(
        "hl_data_disk_free_bytes",
        ws.get("data_disk_free_bytes"),
        help_text="Free space on the disk of the paper ledgers, in bytes",
    )
    own = ws.get("worker_degradations")
    for plane, rows in sorted(own.items()) if isinstance(own, dict) else ():
        _emit_degradations(b, rows, {"worker_job": "hl-worker" if plane == "all" else f"hl-worker-{plane}"})


def collect_worker_scheduler(b: _PromBuilder, ctx: MetricsContext) -> None:
    """1. Worker scheduler health & jobs: plane heartbeats, job states, flock skips and cron phase lag."""
    overview = ctx.overview
    now = ctx.now
    ws = overview.get("worker_status")
    testnet_frozen_disabled = False
    job_enabled_map: dict[str, bool] = {}
    if isinstance(ws, dict):
        raw_planes = ws.get("planes")
        plane_items = (
            [(str(pk), pv) for pk, pv in sorted(raw_planes.items()) if isinstance(pv, dict)]
            if isinstance(raw_planes, dict)
            else []
        )
        if plane_items:
            plane_ages: list[float] = []
            any_plane_missing_hb = False
            for plane_name, pmeta in plane_items:
                p_hb_dt = _parse_utc_timestamp(pmeta.get("heartbeat_utc"))
                p_sha = str(pmeta.get("build_sha") or ws.get("build_sha") or "dev")[:12]
                b.emit(
                    "hl_worker_build_info",
                    1.0,
                    help_text="Build metadata for hl-worker plane",
                    labels={"plane": plane_name, "sha": p_sha},
                )
                if p_hb_dt is not None:
                    p_age = max(0.0, (now - p_hb_dt).total_seconds())
                    plane_ages.append(p_age)
                    b.emit(
                        "hl_worker_plane_heartbeat_age_seconds",
                        p_age,
                        help_text="Seconds since last hl-worker plane heartbeat",
                        labels={"plane": plane_name},
                    )
                    b.emit(
                        "hl_worker_plane_up",
                        1.0 if p_age <= 300.0 else 0.0,
                        help_text="1 if hl-worker plane heartbeat <= 300s",
                        labels={"plane": plane_name},
                    )
                else:
                    any_plane_missing_hb = True
                    b.emit(
                        "hl_worker_plane_up",
                        0.0,
                        help_text="1 if hl-worker plane heartbeat <= 300s",
                        labels={"plane": plane_name},
                    )
            if plane_ages:
                agg_hb_age = max(plane_ages)
                b.emit(
                    "hl_worker_heartbeat_age_seconds",
                    agg_hb_age,
                    help_text="Seconds since last hl-worker heartbeat (worst plane when multi-plane)",
                )
                b.emit(
                    "hl_worker_up",
                    0.0 if any_plane_missing_hb else (1.0 if agg_hb_age <= 300.0 else 0.0),
                    help_text="1 if hl-worker heartbeat <= 300s across all active planes",
                )
            else:
                b.emit("hl_worker_up", 0.0, help_text="1 if hl-worker heartbeat <= 300s across all active planes")
        else:
            eff_plane = str(ws.get("plane") or "all").strip().lower() or "all"
            w_sha = str(ws.get("build_sha") or "dev")[:12]
            b.emit(
                "hl_worker_build_info",
                1.0,
                help_text="Build metadata for hl-worker plane",
                labels={"plane": eff_plane, "sha": w_sha},
            )
            hb_dt = _parse_utc_timestamp(ws.get("heartbeat_utc"))
            if hb_dt is not None:
                hb_age = max(0.0, (now - hb_dt).total_seconds())
                b.emit("hl_worker_heartbeat_age_seconds", hb_age, help_text="Seconds since last hl-worker heartbeat")
                b.emit("hl_worker_up", 1.0 if hb_age <= 300.0 else 0.0, help_text="1 if hl-worker heartbeat <= 300s")
                b.emit(
                    "hl_worker_plane_heartbeat_age_seconds",
                    hb_age,
                    help_text="Seconds since last hl-worker plane heartbeat",
                    labels={"plane": eff_plane},
                )
                b.emit(
                    "hl_worker_plane_up",
                    1.0 if hb_age <= 300.0 else 0.0,
                    help_text="1 if hl-worker plane heartbeat <= 300s",
                    labels={"plane": eff_plane},
                )
            else:
                b.emit("hl_worker_up", 0.0, help_text="1 if hl-worker heartbeat <= 300s")
                b.emit(
                    "hl_worker_plane_up",
                    0.0,
                    help_text="1 if hl-worker plane heartbeat <= 300s",
                    labels={"plane": eff_plane},
                )
        b.emit("hl_worker_telegram_enabled", bool(ws.get("telegram_enabled")), help_text="1 if worker Telegram alerts enabled")
        testnet_exec_enabled = bool(ws.get("testnet_execution_enabled"))
        b.emit(
            "hl_worker_testnet_execution_enabled",
            testnet_exec_enabled,
            help_text="1 if live Testnet ALO execution enabled in worker",
        )
        jobs = [j for j in (ws.get("jobs") or []) if isinstance(j, dict) and j.get("name")]
        for j in jobs:
            jn = str(j["name"])
            job_enabled_map[jn] = bool(j.get("enabled", True)) and str(j.get("state") or "").strip().lower() != "disabled"
        if not testnet_exec_enabled:
            probe_job = next((j for j in jobs if str(j.get("name") or "") == "testnet_risk_probe"), None)
            if probe_job is None or not bool(probe_job.get("enabled")):
                testnet_frozen_disabled = True
        enabled_jobs = [j for j in jobs if bool(j.get("enabled"))]
        healthy_jobs = [
            j for j in enabled_jobs if str(j.get("state") or "idle") not in {"failed", "interrupted"}
        ]
        b.emit("hl_worker_jobs_configured", len(jobs), help_text="Configured scheduled worker jobs")
        raw_flock_skips = _num(ws.get("flock_skips_total"))
        if raw_flock_skips is None and plane_items:
            raw_flock_skips = sum(
                max(0.0, _num(pmeta.get("flock_skips_total")) or 0.0)
                for _, pmeta in plane_items
            )
        b.emit(
            "hl_scheduler_flock_skips_total",
            max(0.0, raw_flock_skips if raw_flock_skips is not None else 0.0),
            metric_type="counter",
            help_text="Cumulative scheduler job skips caused by busy cross-process flock locks",
        )
        if enabled_jobs:
            b.emit(
                "hl_worker_jobs_healthy_ratio",
                round(len(healthy_jobs) / len(enabled_jobs), 4),
                help_text="Fraction of enabled worker jobs not in failed or interrupted state",
            )
        for job in jobs:
            jname = str(job["name"])
            state = str(job.get("state") or "idle")
            # `job` is the Prometheus target label (renamed to `exported_job` on scrape); use `worker_job` only.
            lbl = {"worker_job": jname}
            b.emit("hl_worker_job_enabled", bool(job.get("enabled")), help_text="1 if job is enabled", labels=lbl)
            job_ok = state == "ok" or (
                state == "running" and int(job.get("runs_ok") or 0) > 0 and not job.get("last_error")
            )
            b.emit("hl_worker_job_ok", job_ok, help_text="1 if job last state is ok", labels=lbl)
            b.emit("hl_worker_job_failed", state == "failed", help_text="1 if job last state is failed", labels=lbl)
            b.emit("hl_worker_job_interrupted", state == "interrupted", help_text="1 if job last state is interrupted", labels=lbl)
            partial_runs = job.get("partial_runs")
            for partial, run in sorted(partial_runs.items()) if isinstance(partial_runs, dict) else ():
                if isinstance(run, dict):
                    b.emit(
                        "hl_worker_job_partial_failed",
                        run.get("state") == "failed",
                        help_text="1 if the last off-schedule run of one part of the job (a book's stops, one portfolio) failed",
                        labels={**lbl, "partial": str(partial)},
                    )
                    _emit_degradations(b, run.get("degradations"), {**lbl, "partial": str(partial)})
            _emit_degradations(b, job.get("degradations"), lbl, active_job=bool(job.get("enabled")))
            b.emit(
                "hl_worker_job_runs_ok_total",
                job.get("runs_ok"),
                metric_type="counter",
                help_text="Cumulative successful runs per job",
                labels=lbl,
            )
            b.emit(
                "hl_worker_job_runs_failed_total",
                job.get("runs_failed"),
                metric_type="counter",
                help_text="Cumulative failed runs per job",
                labels=lbl,
            )
            b.emit(
                "hl_worker_job_last_duration_seconds",
                job.get("last_duration_s"),
                help_text="Last run duration in seconds",
                labels=lbl,
            )
            from hl_quant.diagnostics.doctor import compute_job_phase_sla

            freshness_map = overview.get("artifact_freshness") if isinstance(overview.get("artifact_freshness"), dict) else None
            phase_sla = compute_job_phase_sla(job, freshness=freshness_map, now_utc=now)
            # Off-slot runs by design (risk watch, bootstrap, ...) would trip HLWorkerJobPhaseLagViolated.
            if phase_sla.get("phase_lag_sec") is not None and not phase_sla.get("phase_check_exempt"):
                b.emit(
                    "hl_worker_job_phase_lag_seconds",
                    phase_sla["phase_lag_sec"],
                    help_text="Worker job execution phase lag in seconds relative to its target market cron window",
                    labels=lbl,
                )
        _emit_worker_process(b, ws)
    ctx.ws = ws
    ctx.testnet_frozen_disabled = testnet_frozen_disabled
    ctx.job_enabled_map = job_enabled_map


def collect_artifact_freshness(b: _PromBuilder, ctx: MetricsContext) -> None:
    """2. Artifact freshness (exists / age / producer-job enabled)."""
    overview = ctx.overview
    job_enabled_map = ctx.job_enabled_map
    _artifact_producer_jobs: dict[str, tuple[str, ...]] = {
        "metamodel_paper": ("metamodel_paper",),
        "autopilot_watch": ("autopilot_allocator",),
        "reconciliation": ("testnet_reconciliation",),
        "circuit_breaker": ("testnet_risk_probe", "testnet_reconciliation"),
        "testnet_risk": ("testnet_risk_probe",),
        "testnet_attribution": ("testnet_attribution",),
        "testnet_audit": ("testnet_executor",),
    }
    freshness = overview.get("artifact_freshness")
    if isinstance(freshness, dict):
        for key, info in freshness.items():
            if not isinstance(info, dict):
                continue
            lbl = {"artifact": key}
            if bool(info.get("disabled")) or info.get("enabled") is False:
                art_enabled = False
            elif key in _artifact_producer_jobs:
                present_producers = [p for p in _artifact_producer_jobs[key] if p in job_enabled_map]
                art_enabled = any(job_enabled_map[p] for p in present_producers) if present_producers else True
            elif key in job_enabled_map:
                art_enabled = job_enabled_map[key]
            else:
                art_enabled = True
            b.emit("hl_artifact_exists", bool(info.get("exists")), help_text="1 if telemetry artifact exists", labels=lbl)
            b.emit("hl_artifact_age_minutes", info.get("age_minutes"), help_text="Artifact age in minutes", labels=lbl)
            b.emit(
                "hl_artifact_sla_minutes",
                info.get("expected_sla_minutes"),
                help_text="Age in minutes past which this artifact counts as stale",
                labels=lbl,
            )
            b.emit(
                "hl_artifact_enabled",
                1.0 if art_enabled else 0.0,
                help_text="1 if telemetry artifact producer job is enabled, 0 if disabled",
                labels=lbl,
            )
    ctx.freshness = freshness
