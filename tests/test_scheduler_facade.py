"""``hl_quant.scheduler`` facade over ``hl_quant.scheduling``: re-exports, patch forwarding, ``-m`` entrypoint."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

import pytest

from hl_quant import scheduler as sched
from hl_quant.scheduling import cli, commands, common, runner, specs, status

# Every top-level name the monolithic ``scheduler.py`` defined before it became a facade.
LEGACY_NAMES = (
    "ROOT_DIR",
    "_redact_worker_error",
    "_extract_meaningful_stderr",
    "_env_float",
    "_env_flag",
    "CARRY_SLEEVE_NAMES",
    "build_carry_sleeve_cmd",
    "VALID_WORKER_PLANES",
    "_load_scheduler_env_profile",
    "JobSpec",
    "ScheduledJob",
    "filter_jobs_by_plane",
    "_default_enabled",
    "_metamodel_enabled",
    "_testnet_exec_creds",
    "_testnet_exec_enabled",
    "_mm_testnet_live_creds",
    "_mm_testnet_live_enabled",
    "_testnet_attr_enabled",
    "_env_toggle",
    "_env_optional",
    "build_job_specs",
    "_write_json_atomic",
    "_fmt_next_run_utc",
    "_parse_status_utc",
    "format_worker_alert_rich_html",
    "_xs_meta_combiner_cmd",
    "_XS_INDIVIDUAL_JOB_NAMES",
    "_canonical_job_order",
    "_apply_optional_v2_scheduler_jobs",
    "WorkerScheduler",
    "app",
    "main",
    "load_scheduler_param_defaults",
    "RUN_TRIGGERS",
    "RUN_TRIGGER_CRON",
    "RUN_TRIGGER_MANUAL",
)


def test_facade_re_exports_every_legacy_name() -> None:
    missing = [name for name in LEGACY_NAMES if not hasattr(sched, name)]
    assert not missing
    assert sched.ROOT_DIR == Path(__file__).resolve().parents[1]
    assert sched.WorkerScheduler is runner.WorkerScheduler
    assert sched.build_job_specs is specs.build_job_specs


def test_patching_the_facade_reaches_the_implementation_and_is_undone(monkeypatch: pytest.MonkeyPatch) -> None:
    original = specs.load_scheduler_param_defaults
    with monkeypatch.context() as mp:
        mp.setattr(sched, "load_scheduler_param_defaults", lambda: {})
        assert specs.load_scheduler_param_defaults is sched.load_scheduler_param_defaults
        with pytest.raises(KeyError, match="scheduler_param_default_missing"):
            sched.build_job_specs()
    assert specs.load_scheduler_param_defaults is original
    assert sched.load_scheduler_param_defaults is original

    # Shared helpers are rebound in every module that imported them (and only there).
    sentinel_flag = lambda _name, default=False: default  # noqa: E731
    with monkeypatch.context() as mp:
        mp.setattr(sched, "_env_flag", sentinel_flag)
        assert common._env_flag is commands._env_flag is specs._env_flag is runner._env_flag is cli._env_flag
        assert runner._env_flag is sentinel_flag
    assert runner._env_flag is common._env_flag is not sentinel_flag

    with monkeypatch.context() as mp:
        mp.setattr(sched, "_parse_status_utc", lambda _raw: None)
        assert status._parse_status_utc("2026-12-01 00:00 UTC") is None
    assert status._parse_status_utc("2026-12-01 00:00 UTC") is not None


def test_patching_an_unrelated_global_of_the_same_name_is_not_forwarded(monkeypatch: pytest.MonkeyPatch) -> None:
    own, other = object(), object()
    monkeypatch.setattr(specs, "_golden_probe", own, raising=False)
    monkeypatch.setattr(sched, "_golden_probe", other, raising=False)  # facade had no such name: nothing to forward
    assert specs._golden_probe is own  # type: ignore[attr-defined]
    monkeypatch.setattr(sched, "_golden_probe", object())  # facade's object is not specs' object
    assert specs._golden_probe is own  # type: ignore[attr-defined]
    monkeypatch.setattr(sched, "brand_new_name", 1, raising=False)
    assert not hasattr(specs, "brand_new_name")


def test_python_dash_m_entrypoint_lists_jobs(tmp_path: Path) -> None:
    env = {k: v for k, v in os.environ.items() if not k.startswith("HL_")}
    env["HL_DATA_DIR"] = str(tmp_path)
    env["PYTHONPATH"] = str(sched.ROOT_DIR / "src")
    proc = subprocess.run(
        [sys.executable, "-m", "hl_quant.scheduler", "--list"],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    names = [line.split("|")[0].strip() for line in proc.stdout.splitlines() if "|" in line]
    assert names == [job.name for job in sched.build_job_specs()]
