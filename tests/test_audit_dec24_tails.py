"""Регрессии аудита 24 декабря: исправления на стыке областей (отчёт tails)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import re

import pytest
import yaml

from hl_quant.autopilot.portfolios.worker import tick_urgent_portfolios
from hl_quant.scheduler import WorkerScheduler
from tests.test_live_stop_watch import _write_breach

ROOT = Path(__file__).resolve().parents[1]

# ------------------------------------------------------------------------------------------- CI filter

MIRROR_TEST = "frontend/src/__tests__/strategyPolicyMirror.test.ts"
# Read by the mirror test, but a pull request that touches only them still skips the frontend job.
MIRROR_FILES_OUTSIDE_FILTER = {
    "scripts/analytics/run_hl_hip3_paper_tick.py",
    "scripts/analytics/run_hl_spot_perp_paper_tick.py",
}


def test_ci_runs_frontend_tests_for_the_files_the_mirror_test_reads() -> None:
    steps = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8"))["jobs"]["frontend"]["steps"]
    script = next(s["run"] for s in steps if s.get("id") == "changes")
    match = re.search(r"grep -Eq '([^']+)'; then\s+echo \"run_fe=true\"", script)
    assert match
    run_fe = re.compile(match.group(1))

    source = (ROOT / MIRROR_TEST).read_text(encoding="utf-8")
    listed = [path for block in re.findall(r"\[([^\[\]]*)\]\.map\(repoFile\)", source) for path in re.findall(r'"([^"]+)"', block)]
    assert source.count("repoFile)") == 2 and len(listed) == 11  # a new way to read a file must be parsed here too
    assert all((ROOT / path).is_file() for path in listed)
    assert {path for path in listed if not run_fe.search(path)} == MIRROR_FILES_OUTSIDE_FILTER
    assert run_fe.search("config/portfolios/evidence.yaml")
    assert not run_fe.search("src/hl_quant/scheduling/runner.py")
    assert not run_fe.search("config/envs/prod.yaml")


# ------------------------------------------------------------------------- partial ticks of a worker job


def _worker(tmp_path: Path, exit_codes: dict[str, list[int]], alerts: list[str] | None = None) -> WorkerScheduler:
    """Scripted runner: exit codes per script name, 0 once a script's list is exhausted."""

    def runner(cmd: list[str], env: dict[str, str], timeout: float) -> int:
        codes = exit_codes.get(Path(cmd[1]).name) or [0]
        return codes.pop(0)

    return WorkerScheduler(
        data_dir=tmp_path,
        runner=runner,
        telegram_enabled=alerts is not None,
        alert_sender=alerts.append if alerts is not None else None,
        dependency_wait_s={},
        readonly_retries=0,
    )


COMBINER_SCRIPT = "run_hl_xs_meta_combiner_tick.py"
EXIT_ONLY_SCRIPT = "run_hl_xs_sleeve_exit_only_tick.py"
SHOCK_RUN = "exit-only xs_funding_shock_paper"


def _stop_breach(worker: WorkerScheduler, at: datetime) -> list[str]:
    now_ms = int(at.timestamp() * 1000)
    _write_breach(worker, now_ms, ["hl_xs_funding_shock_paper"])
    return worker.check_live_stops_once(now_ms=now_ms)


@pytest.fixture
def combiner_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HL_USE_XS_META_COMBINER", "true")


T0 = datetime(2027, 1, 5, 10, 25, tzinfo=timezone.utc)


def test_exit_only_tick_does_not_heal_a_failed_combiner(tmp_path: Path, combiner_env: None) -> None:
    alerts: list[str] = []
    worker = _worker(tmp_path, {COMBINER_SCRIPT: [1]}, alerts)
    job = next(j for j in worker.jobs if j.name == "xs_meta_combiner")
    assert worker.run_job(job) == 1
    before = dict(worker._state[job.name])
    started = worker._last_started_dt[job.name]
    assert before["state"] == "failed" and len(alerts) == 1

    assert _stop_breach(worker, T0) == ["xs_funding_shock_paper"]
    after = dict(worker._state[job.name])
    runs = after.pop("partial_runs")
    assert {k: after[k] for k in before if k != "next_run_utc"} == {k: v for k, v in before.items() if k != "next_run_utc"}
    assert worker._last_started_dt[job.name] == started
    assert len(alerts) == 1  # no "recovered"
    assert (runs[SHOCK_RUN]["state"], runs[SHOCK_RUN]["runs_ok"]) == ("ok", 1)

    # The next full batch does recover it, and the record survives a restart of the worker.
    assert worker.run_job(job) == 0
    assert len(alerts) == 2 and "восстановлен xs_meta_combiner<" in alerts[1]
    restarted = _worker(tmp_path, {})
    assert restarted._state[job.name]["partial_runs"][SHOCK_RUN]["runs_ok"] == 1


def test_failed_exit_only_tick_alerts_on_its_own_and_leaves_the_combiner_ok(tmp_path: Path, combiner_env: None) -> None:
    alerts: list[str] = []
    worker = _worker(tmp_path, {EXIT_ONLY_SCRIPT: [1]}, alerts)
    job = next(j for j in worker.jobs if j.name == "xs_meta_combiner")
    assert worker.run_job(job) == 0
    _stop_breach(worker, T0)
    entry = worker._state[job.name]
    assert (entry["state"], entry["runs_failed"], entry["last_error"]) == ("ok", 0, None)
    assert entry["partial_runs"][SHOCK_RUN]["state"] == "failed"
    assert len(alerts) == 1 and f"сбой xs_meta_combiner ({SHOCK_RUN})" in alerts[0]
    last = json.loads(worker.runs_log_path.read_text(encoding="utf-8").splitlines()[-1])
    assert (last["job"], last["partial"], last["state"]) == ("xs_meta_combiner", SHOCK_RUN, "failed")

    _stop_breach(worker, T0 + timedelta(minutes=2))
    assert len(alerts) == 2 and f"восстановлен xs_meta_combiner ({SHOCK_RUN})" in alerts[1]


def test_exit_only_tick_does_not_count_as_the_scheduled_one(
    tmp_path: Path, combiner_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    worker = _worker(tmp_path, {})
    worker.jobs = [j for j in worker.jobs if j.name == "xs_meta_combiner"]
    monkeypatch.setattr(worker, "_slot_waits_for_pickup", lambda _job, _now: False)
    slot = (datetime.now(tz=timezone.utc) - timedelta(hours=2)).replace(minute=5, second=0, microsecond=0)
    worker.collect_due_jobs(slot - timedelta(minutes=1))
    _stop_breach(worker, slot + timedelta(seconds=5))
    assert [job.name for job, _ in worker.collect_due_jobs(slot + timedelta(seconds=10))] == ["xs_meta_combiner"]


def test_urgent_portfolio_tick_keeps_the_state_of_the_portfolio_job(tmp_path: Path) -> None:
    worker = _worker(tmp_path, {"run_hl_fund_portfolios_tick.py": [1, 0]})
    job = next(j for j in worker.jobs if j.name == "fund_portfolios")
    assert worker.run_job(job) == 1
    assert tick_urgent_portfolios(worker, ["evidence"], int(T0.timestamp() * 1000)) == ["evidence"]
    entry = worker._state["fund_portfolios"]
    assert (entry["state"], entry["runs_ok"], entry["last_trigger"]) == ("failed", 0, "cron")
    assert entry["partial_runs"]["urgent portfolio"]["last_trigger"] == "risk_watch"
