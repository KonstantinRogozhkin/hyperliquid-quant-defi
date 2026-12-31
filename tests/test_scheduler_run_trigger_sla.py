"""Run trigger in the worker status and its effect on the cron phase / Domain SLA.

Prod 2026-12-17: the paper-risk watcher started ``autopilot_allocator`` at 14:54:10 UTC (cron
``40 */4 * * *``) on purpose; the SLA reported ``violated`` with a -6350 s phase lag although the
run exited 0. Off-slot runs by design now carry ``last_trigger`` and are not phase violations.
"""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from hl_quant.api.app import create_app
from hl_quant.autopilot import market_data, risk_budget
from hl_quant.diagnostics.doctor import compute_job_phase_sla
from hl_quant.scheduler import (
    RUN_TRIGGER_BOOTSTRAP,
    RUN_TRIGGER_CHAINED,
    RUN_TRIGGER_CRON,
    RUN_TRIGGER_DEFERRED_RETRY,
    RUN_TRIGGER_LIVE_STOP,
    RUN_TRIGGER_MANUAL,
    RUN_TRIGGER_RISK_WATCH,
    RUN_TRIGGERS,
    JobSpec,
    WorkerScheduler,
    build_job_specs,
)

PROD_OFF_SLOT_START = "2026-12-17 14:54:10 UTC"


# Before the next 16:40 slot: later the job would also be overdue.
SOON_AFTER_START = datetime(2026, 12, 17, 15, 0, tzinfo=timezone.utc)


def _allocator_job(**overrides: object) -> dict[str, object]:
    job: dict[str, object] = {
        "name": "autopilot_allocator",
        "enabled": True,
        "state": "ok",
        "cron_expr": "40 */4 * * *",
        "last_started_at_utc": PROD_OFF_SLOT_START,
        "last_finished_at_utc": "2026-12-17 14:54:31 UTC",
        "last_exit_code": 0,
    }
    job.update(overrides)
    return job


def _allocator_scheduler(tmp_path: Path, calls: list[str]) -> WorkerScheduler:
    def runner(cmd: list[str], env: dict[str, str], timeout: float) -> int:
        calls.append(cmd[1])
        return 0

    allocator = next(j for j in build_job_specs() if j.name == "autopilot_allocator")
    return WorkerScheduler(
        data_dir=tmp_path, jobs=[allocator], runner=runner, telegram_enabled=False, dependency_wait_s={}
    )


# ---------------------------------------------------------------------------
# Scheduler: last_trigger in the job state
# ---------------------------------------------------------------------------


def test_run_job_records_trigger_and_restores_it_after_restart(tmp_path: Path) -> None:
    calls: list[str] = []
    worker = _allocator_scheduler(tmp_path, calls)
    allocator = worker.jobs[0]
    assert worker._state[allocator.name]["last_trigger"] is None

    assert worker.run_job(allocator) == 0
    assert worker._state[allocator.name]["last_trigger"] == RUN_TRIGGER_CRON

    assert worker.run_job(allocator, quiet=True, trigger=RUN_TRIGGER_RISK_WATCH) == 0
    assert len(calls) == 2
    assert worker._state[allocator.name]["last_trigger"] == RUN_TRIGGER_RISK_WATCH
    worker.publish_status()

    on_disk = json.loads(worker.status_path.read_text())
    disk_job = next(j for j in on_disk["jobs"] if j["name"] == allocator.name)
    assert disk_job["last_trigger"] == RUN_TRIGGER_RISK_WATCH

    resumed = _allocator_scheduler(tmp_path, calls)
    assert resumed._state[allocator.name]["last_trigger"] == RUN_TRIGGER_RISK_WATCH


def test_restore_drops_unknown_trigger_and_run_job_rejects_it(tmp_path: Path) -> None:
    calls: list[str] = []
    worker = _allocator_scheduler(tmp_path, calls)
    allocator = worker.jobs[0]
    status_path = worker.status_path
    worker.publish_status()
    doc = json.loads(status_path.read_text())
    for job in doc["jobs"]:
        job["last_trigger"] = "<script>"
    status_path.write_text(json.dumps(doc))

    assert _allocator_scheduler(tmp_path, calls)._state[allocator.name]["last_trigger"] is None
    with pytest.raises(ValueError, match="unknown run trigger"):
        worker.run_job(allocator, trigger="sometimes")
    assert calls == []


@pytest.mark.parametrize(
    ("urgent", "expected"),
    [(True, RUN_TRIGGER_RISK_WATCH), (False, RUN_TRIGGER_DEFERRED_RETRY)],
)
def test_paper_risk_watch_tags_its_off_slot_allocator_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, urgent: bool, expected: str
) -> None:
    calls: list[str] = []
    worker = _allocator_scheduler(tmp_path, calls)
    allocator = worker.jobs[0]
    if not urgent:
        worker._state[allocator.name]["deferred_for"] = ["xs_meta_combiner"]
    monkeypatch.setattr(market_data, "fetch_mid_prices", lambda *_a, **_kw: {})
    monkeypatch.setattr(risk_budget, "check_paper_book", lambda *_a, **_kw: urgent)
    monkeypatch.setattr(worker._risk_wakeup, "wait", lambda *_a, **_kw: worker._stop_event.set())

    worker._watch_paper_risk(allocator)

    assert len(calls) == 1
    assert worker._state[allocator.name]["last_trigger"] == expected
    assert worker._state[allocator.name]["state"] == "ok"


def test_bootstrap_seed_runs_are_tagged_bootstrap(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[tuple[str, str]] = []
    worker = WorkerScheduler(data_dir=tmp_path, plane="all", runner=lambda *_a: 0, telegram_enabled=False)
    monkeypatch.setattr(worker, "_bootstrap_sentinel_for", lambda _name: None)

    def record(job: JobSpec, **kwargs: object) -> int:
        seen.append((job.name, str(kwargs.get("trigger"))))
        return 0

    monkeypatch.setattr(worker, "run_job", record)
    worker.run_bootstrap_readonly()
    assert seen
    assert {trigger for _name, trigger in seen} == {RUN_TRIGGER_BOOTSTRAP}


def test_after_a_gap_a_job_runs_once_for_its_latest_slot_and_after_its_inputs(tmp_path: Path) -> None:
    specs = {j.name: j for j in build_job_specs()}
    hourly = [replace(specs[name], minutes=(40,), hours=None) for name in ("autopilot_allocator", "cex_dex_paper")]
    worker = WorkerScheduler(data_dir=tmp_path, jobs=hourly, runner=lambda *_a: 0, telegram_enabled=False)
    worker._last_checked_minute = datetime(2026, 12, 17, 12, 39, tzinfo=timezone.utc)
    due = worker.collect_due_jobs(datetime(2026, 12, 17, 14, 41, tzinfo=timezone.utc), max_catchup_minutes=180)
    # The fund reads the books, so of one minute's jobs it comes last.
    assert [(job.name, slot) for job, slot in due] == [("cex_dex_paper", "2026-12-17 14:40"), ("autopilot_allocator", "2026-12-17 14:40")]


def test_a_job_runs_under_its_own_timeout(tmp_path: Path) -> None:
    limits: list[float] = []

    def runner(_cmd: list[str], _env: dict[str, str], timeout: float) -> int:
        limits.append(timeout)
        return 0

    allocator = next(j for j in build_job_specs() if j.name == "autopilot_allocator")
    worker = WorkerScheduler(data_dir=tmp_path, jobs=[allocator], runner=runner, telegram_enabled=False, dependency_wait_s={})
    assert worker.run_job(worker.jobs[0]) == 0
    assert limits == [180.0]  # a hung tick must not hold the fund's lock until the next hour


def test_a_forced_run_still_needs_the_keys(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("HL_ENABLE_TESTNET_EXECUTION", "HL_TESTNET_PRIVATE_KEY", "HL_TESTNET_ACCOUNT_ADDRESS"):
        monkeypatch.delenv(name, raising=False)
    calls: list[str] = []
    executor = next(j for j in build_job_specs() if j.name == "testnet_executor")
    worker = WorkerScheduler(
        data_dir=tmp_path, jobs=[executor], runner=lambda cmd, _env, _t: calls.append(cmd[1]) or 0, telegram_enabled=False, dependency_wait_s={}
    )
    assert worker.run_job(executor, force=True) == 2 and calls == []


def test_trigger_vocabulary_is_stable() -> None:
    assert RUN_TRIGGERS == {
        RUN_TRIGGER_CRON,
        RUN_TRIGGER_RISK_WATCH,
        RUN_TRIGGER_DEFERRED_RETRY,
        RUN_TRIGGER_BOOTSTRAP,
        RUN_TRIGGER_MANUAL,
        RUN_TRIGGER_LIVE_STOP,
        RUN_TRIGGER_CHAINED,
    }
    assert RUN_TRIGGER_CRON == "cron"


# ---------------------------------------------------------------------------
# Domain SLA: event-triggered runs are not phase violations
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "trigger", [RUN_TRIGGER_RISK_WATCH, RUN_TRIGGER_DEFERRED_RETRY, RUN_TRIGGER_BOOTSTRAP, RUN_TRIGGER_MANUAL]
)
def test_event_triggered_off_slot_run_keeps_lag_but_is_not_violated(trigger: str) -> None:
    res = compute_job_phase_sla(_allocator_job(last_trigger=trigger), now_utc=SOON_AFTER_START)
    assert res["domain_sla_status"] == "ok"
    assert res["phase_check_exempt"] is True
    assert res["last_trigger"] == trigger
    # 14:54:10 is 4h14m10s after the 10:40 slot and 1h45m50s before 16:40.
    assert res["phase_lag_sec"] == pytest.approx(-6350.0, abs=0.1)


@pytest.mark.parametrize("trigger", [RUN_TRIGGER_CRON, None])
def test_cron_or_legacy_off_slot_run_is_still_violated(trigger: str | None) -> None:
    job = _allocator_job(last_trigger=trigger) if trigger else _allocator_job()
    res = compute_job_phase_sla(job, now_utc=SOON_AFTER_START)
    assert res["domain_sla_status"] == "violated"
    assert res["phase_check_exempt"] is False
    assert res["last_trigger"] == trigger
    assert res["phase_lag_sec"] == pytest.approx(-6350.0, abs=0.1)


def test_event_trigger_does_not_hide_failure_or_stale_artifact() -> None:
    # Right after the run: with today's clock the job is weeks overdue and "violated" whatever else holds.
    def status(*, state: str = "ok", stale: bool = False) -> str:
        job = _allocator_job(last_trigger=RUN_TRIGGER_RISK_WATCH, state=state)
        return compute_job_phase_sla(job, freshness={"autopilot": {"is_stale": stale}}, now_utc=SOON_AFTER_START)["domain_sla_status"]

    assert status() == "ok"
    assert status(state="failed") == "violated"
    assert status(state="interrupted") == "violated"
    assert status(stale=True) == "violated"


def test_scheduler_status_api_and_metrics_skip_exempt_phase_lag(tmp_path: Path) -> None:
    # Started a minute ago, half an hour away from the job's hourly slot.
    started = datetime.now(tz=timezone.utc) - timedelta(minutes=1)
    slot_minute = (started.minute + 30) % 60
    recent = {"last_started_at_utc": started.strftime("%Y-%m-%d %H:%M:%S UTC"), "last_finished_at_utc": None}
    (tmp_path / "hl_worker_status.json").write_text(
        json.dumps(
            {
                "jobs": [
                    _allocator_job(last_trigger=RUN_TRIGGER_RISK_WATCH, cron_expr=f"{slot_minute} * * * *", **recent),
                    {
                        "name": "micro_alpha_paper",
                        "enabled": True,
                        "state": "ok",
                        "cron_expr": "56 * * * *",
                        "last_started_at_utc": "2026-12-17 14:03:13 UTC",
                        "last_trigger": RUN_TRIGGER_CRON,
                    },
                ]
            }
        )
    )
    client = TestClient(create_app(data_root=tmp_path))

    jobs = {j["name"]: j for j in client.get("/api/v1/scheduler/status").json()["worker_status"]["jobs"]}
    alloc = jobs["autopilot_allocator"]
    assert alloc["last_trigger"] == RUN_TRIGGER_RISK_WATCH
    assert alloc["phase_check_exempt"] is True
    assert abs(alloc["phase_lag_sec"]) == pytest.approx(1_800.0, abs=60.0)
    assert alloc["last_exit_code"] == 0
    assert jobs["micro_alpha_paper"]["phase_check_exempt"] is False
    assert jobs["micro_alpha_paper"]["domain_sla_status"] == "violated"

    metrics = client.get("/api/v1/metrics").text
    assert 'hl_worker_job_phase_lag_seconds{worker_job="micro_alpha_paper"}' in metrics
    assert 'hl_worker_job_phase_lag_seconds{worker_job="autopilot_allocator"}' not in metrics
