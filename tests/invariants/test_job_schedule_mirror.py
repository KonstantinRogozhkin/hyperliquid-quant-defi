"""The health/SLA view and the worker keep the same schedule.

Both read the cron slots from ``hl_quant.common.job_schedule``, but each resolves the ``*_HOURLY`` flags itself: the
view in ``diagnostics.health_sla``, the worker in ``scheduling.specs``. The view runs in the read-only API and the
metrics collector, which never load the scheduler.
"""

from __future__ import annotations

from collections.abc import Iterator
import os
from pathlib import Path
import subprocess
import sys

import pytest

import hl_quant
from hl_quant.common.degradation import degradation_counts, reset_degradations
from hl_quant.common.job_schedule import JobSchedule
from hl_quant.diagnostics import health_sla
from hl_quant.scheduler import build_job_specs

_FLAGS = ("HL_AUTOPILOT_HOURLY", "HL_STRESS_SCANNERS_HOURLY")


@pytest.fixture(autouse=True)
def _fresh_cache(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setattr(health_sla, "_JOB_SPECS_CACHE", None)
    reset_degradations()
    yield
    reset_degradations()


@pytest.mark.parametrize("stress", [None, "false", "true"])
@pytest.mark.parametrize("autopilot", [None, "false", "true"])
def test_slots_match_the_worker_job_table(
    monkeypatch: pytest.MonkeyPatch, autopilot: str | None, stress: str | None
) -> None:
    for flag, value in zip(_FLAGS, (autopilot, stress), strict=True):
        monkeypatch.delenv(flag, raising=False)
        if value is not None:
            monkeypatch.setenv(flag, value)

    def slots(job: object) -> tuple[object, ...]:
        seconds = tuple(job.second_for_minute(m) for m in range(60))  # type: ignore[attr-defined]
        return job.cron_expr, tuple(job.minutes), job.hours, seconds  # type: ignore[attr-defined]

    worker = {spec.name: slots(spec) for spec in build_job_specs()}
    mirror = {name: slots(job) for name, job in health_sla._get_job_specs_by_name().items()}
    hint = "hl_quant/common/job_schedule.py and hl_quant/scheduling/specs.py resolve a flag differently"
    assert list(mirror) == list(worker), f"job names or their order differ; {hint}"
    assert mirror == worker, hint


def test_a_failed_read_is_counted_and_not_cached(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(**_kw: bool) -> tuple[JobSchedule, ...]:
        raise RuntimeError("no schedule")

    with monkeypatch.context() as patch:
        patch.setattr(health_sla, "job_schedules", broken)
        assert health_sla._get_job_specs_by_name() == {}
        assert health_sla._JOB_SPECS_CACHE is None
    assert degradation_counts() == {("diagnostics.health_sla", "job_schedules"): 1}
    assert "autopilot_allocator" in health_sla._get_job_specs_by_name()


def test_health_view_does_not_load_the_scheduler() -> None:
    probe = (
        "import sys\n"
        "from hl_quant.diagnostics.health_sla import compute_job_phase_sla\n"
        "row = compute_job_phase_sla({'name': 'micro_alpha_paper', 'state': 'ok'})\n"
        "assert row['expected_cron_window'] == 'HH:56:00..HH:58:30 UTC', row\n"
        "print(sorted(m for m in sys.modules if m.startswith(('hl_quant.scheduler', 'hl_quant.scheduling'))))\n"
    )
    # The package is not installed in CI: a fresh interpreter finds it only through PYTHONPATH.
    env = {**os.environ, "PYTHONPATH": str(Path(hl_quant.__file__).resolve().parents[1])}
    proc = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, check=False, env=env)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "[]"
