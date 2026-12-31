"""The declarative job table (``hl_quant.scheduling.jobs``): one schedule per job, safe gates, nothing forgotten."""

from __future__ import annotations

from pathlib import Path

import pytest

from hl_quant import scheduler as sched
from hl_quant.common.job_schedule import DEFAULT_JOB_SCHEDULES, OPT_IN_JOB_SCHEDULES
from hl_quant.common.cron import parse_cron_field, parse_cron_minutes_hours
from hl_quant.diagnostics.health_sla import _parse_cron_expr_minutes_hours
from hl_quant.scheduling.commands import JOB_MODULES
from hl_quant.scheduling.jobs import SCHEDULED_JOBS
from hl_quant.scheduling.jobs.definition import JobDef, schedule_from_cron
from hl_quant.scheduling.jobs.research import (
    CROWDCENT_RANKING_DAILY,
    DAILY_PORTFOLIO_DIGEST,
    FINZDATA_FEED_DAILY,
)
from hl_quant.scheduling.jobs.xs import XS_META_COMBINER

OPT_IN_JOBS = (XS_META_COMBINER, CROWDCENT_RANKING_DAILY, DAILY_PORTFOLIO_DIGEST, FINZDATA_FEED_DAILY)
ALL_JOBS = (*SCHEDULED_JOBS, *OPT_IN_JOBS)


@pytest.mark.parametrize(
    ("cron", "minutes", "hours"),
    [
        ("*/15 * * * *", (0, 15, 30, 45), None),
        ("11-59/15 * * * *", (11, 26, 41, 56), None),
        ("1,5,15,56 * * * *", (1, 5, 15, 56), None),
        ("50 */4 * * *", (50,), (0, 4, 8, 12, 16, 20)),
        ("5 0-23 * * *", (5,), None),
        ("7/20 22 * * *", (7, 27, 47), (22,)),
        ("60 * * * *", None, None),
        ("5 24 * * *", None, None),
        ("5-1 * * * *", None, None),
        ("*/0 * * * *", None, None),
        ("5, * * * *", None, None),
        ("-5 * * * *", None, None),
        ("5", None, None),
        ("", None, None),
    ],
)
def test_cron_minutes_and_hours(cron: str, minutes: tuple[int, ...] | None, hours: tuple[int, ...] | None) -> None:
    assert parse_cron_minutes_hours(cron) == (minutes, hours)
    # The status page parses ``cron_expr`` with its own copy: both must read a schedule the same way.
    assert _parse_cron_expr_minutes_hours(cron) == (minutes, hours)


def test_cron_field_bounds() -> None:
    assert parse_cron_field("*", 0, 23) == tuple(range(24))
    assert parse_cron_field("a", 0, 59) is None


@pytest.mark.parametrize("cron", ["5 4 1 * *", "5 4 * 1 *", "5 4 * * 1", "5 4 * *", "61 4 * * *", "daily"])
def test_a_schedule_the_worker_cannot_keep_is_rejected(cron: str) -> None:
    with pytest.raises(ValueError, match="unsupported_job_cron"):
        schedule_from_cron(cron)


@pytest.mark.parametrize("job", ALL_JOBS, ids=lambda job: job.name)
def test_per_minute_settings_name_minutes_of_the_schedule(job: JobDef) -> None:
    slots = job.schedule
    assert (job.hourly is None) == (slots.hourly_cron is None)
    for cron in (slots.cron_expr, *([slots.hourly_cron] if slots.hourly_cron else [])):
        minutes, _hours = schedule_from_cron(cron)
        assert {minute for minute, _ in (*slots.minute_seconds, *job.minute_max_catchup_lag_s)} <= set(minutes)


def test_every_defined_job_is_in_the_table() -> None:
    defined = {id(v): v.name for module in JOB_MODULES for v in vars(module).values() if isinstance(v, JobDef)}
    assert sorted(defined.values()) == sorted(job.name for job in ALL_JOBS)
    assert len({job.name for job in ALL_JOBS}) == len(ALL_JOBS)
    # The schedule table has the same jobs in the same order, and no slots without a job.
    assert [job.name for job in SCHEDULED_JOBS] == [slots.name for slots in DEFAULT_JOB_SCHEDULES]
    assert [job.name for job in OPT_IN_JOBS] == [slots.name for slots in OPT_IN_JOB_SCHEDULES]


@pytest.mark.parametrize("job", ALL_JOBS, ids=lambda job: job.name)
def test_every_job_runs_a_script_of_the_repository(job: JobDef, tmp_path: Path) -> None:
    params = sched.load_scheduler_param_defaults()
    argv = job.command_builder("python", params)(sched.ROOT_DIR, tmp_path, False)
    assert argv[0] == "python" and Path(argv[1]).is_file()
    assert all(isinstance(arg, str) for arg in argv)


@pytest.mark.parametrize("job", ALL_JOBS, ids=lambda job: job.name)
def test_only_gated_execution_jobs_may_send_orders(job: JobDef, tmp_path: Path) -> None:
    argv = job.command_builder("python", sched.load_scheduler_param_defaults())(sched.ROOT_DIR, tmp_path, False)
    sends_orders = "--execute-testnet" in argv
    assert sends_orders == (job.gate in {"testnet_execution", "mm_testnet_live"})
    if sends_orders:
        assert not job.readonly and not job.bootstrap and job.plane == "execution" and job.ledger_lock_name


def test_safety_fields_have_no_default() -> None:
    with pytest.raises(TypeError, match="gate"):
        JobDef(  # pyright: ignore[reportCallIssue]
            name="boros_paper", description="", timeout_s=1, readonly=True, bootstrap=False, script="s.py"
        )
    with pytest.raises(ValueError, match="either a script or a command"):
        JobDef(name="boros_paper", description="", timeout_s=1, readonly=True, bootstrap=False, gate="always")
    with pytest.raises(ValueError, match="has no slots"):
        JobDef(name="x", description="", timeout_s=1, readonly=True, bootstrap=False, gate="always", script="s.py")
