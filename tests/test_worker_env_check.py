"""The worker names the settings it cannot read when it starts, and starts anyway."""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import re
import sys
from typing import Any

from fastapi.testclient import TestClient
import pytest
import typer
import yaml

from hl_quant.api.app import create_app
from hl_quant.common.degradation import degradation_counts, reset_degradations
from hl_quant.common.env import TRUTHY, FALSY
from hl_quant.live_stop_watch import live_stop_watch_enabled
from hl_quant.scheduler import WorkerScheduler, build_job_specs
from hl_quant.scheduling import env_check

ROOT = Path(__file__).resolve().parents[1]
# Set by the compose file itself, not by the operator.
_FIXED = {"HL_DATA_DIR", "HL_DATA_ROOT", "HL_BUILD_SHA", "HL_BACKUP_DIR"}


def _compose_worker_env() -> dict[str, str]:
    doc = yaml.safe_load((ROOT / "docker-compose.dokploy.yml").read_text(encoding="utf-8"))
    return {str(k): str(v) for k, v in doc["services"]["worker"]["environment"].items()}


def _defaults() -> dict[str, str]:
    """The worker's environment when nothing is set in Dokploy."""
    found = {k: re.fullmatch(r"\$\{%s:-(.*)\}" % k, v) for k, v in _compose_worker_env().items()}
    return {k: m.group(1) for k, m in found.items() if m}


@pytest.fixture(autouse=True)
def _clean(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in [k for k in os.environ if k.startswith("HL_") and k != "HL_DISABLE_DOTENV"]:
        monkeypatch.delenv(key)
    reset_degradations()


def _start(tmp_path: Path) -> dict[str, object]:
    """Start the worker loop and stop it at once; the status document it leaves on disk."""
    worker = WorkerScheduler(data_dir=tmp_path, jobs=[], telegram_enabled=False)
    worker._stop_event.set()
    worker.run_forever(bootstrap=False)
    return json.loads((tmp_path / "paper" / "hl_worker_status.json").read_text(encoding="utf-8"))


def test_every_setting_of_the_production_worker_is_described_once() -> None:
    kinds = [env_check.FLAGS, env_check.INTEGERS.keys(), env_check.NUMBERS.keys(), env_check.CHOICES.keys(), env_check.FREE_TEXT]
    described = [name for kind in kinds for name in kind]
    assert len(described) == len(set(described))
    # The thread counts of the numeric libraries are constants of the compose file.
    names = {n for n in _compose_worker_env() if not n.endswith("_NUM_THREADS")} - _FIXED
    assert set(described) == names


def test_every_flag_of_the_compose_file_is_described_as_a_flag() -> None:
    flags = {k for k, v in _defaults().items() if v.lower() in {"true", "false"}}
    assert flags == set(env_check.FLAGS)


def test_the_production_defaults_are_all_readable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    for key, value in _defaults().items():
        monkeypatch.setenv(key, value)
    monkeypatch.setenv("HL_WORKER_STARTUP_CATCHUP_MIN", "0")
    assert env_check.unreadable_settings() == []
    assert "env_unreadable" not in _start(tmp_path)
    assert "cannot read" not in capsys.readouterr().err


def test_unreadable_values_are_named_in_the_log_the_status_and_the_counter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    bad = {
        "HL_LIVE_STOP_WATCH": "ture",
        "HL_PAPER_MAX_COINS": "35.5",
        "HL_BACKUP_MAX_TOTAL_GB": "10 GB",
        "HL_TESTNET_LIQUIDITY_CTX_SOURCE": "mainet",
        "HL_TESTNET_MAX_CHILD_USD": "nan",
        "HL_TESTNET_MAX_CAPITAL_LOSS_PCT": "1000",  # above its ceiling in code: not used as written either
    }
    for key, value in {**_defaults(), **bad}.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "never-printed")
    assert live_stop_watch_enabled() is False  # what the typo does: the opposite of the production default
    status = _start(tmp_path)  # the worker starts
    assert status["env_unreadable"] == sorted(bad)
    err = capsys.readouterr().err
    assert all(name in err for name in bad)
    assert not any(value in err for value in ("ture", "35.5", "10 GB", "mainet", "never-printed"))
    counted = {op: n for (module, op), n in degradation_counts().items() if module == "scheduling.env_check"}
    assert counted == {"unreadable_setting": len(bad)}  # it becomes a public metric: no names


def test_the_public_api_shows_how_many_settings_are_unreadable_and_never_which(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    names = ["HL_LIVE_STOP_WATCH", "HL_MM_TESTNET_MAX_DD_PCT", "HL_TESTNET_MAX_CAPITAL_LOSS_PCT"]
    for name in names:
        monkeypatch.setenv(name, "ture")
    assert _start(tmp_path)["env_unreadable"] == names  # the file on the server keeps them
    for name in names:
        monkeypatch.delenv(name)
    client = TestClient(create_app(data_root=tmp_path / "paper", warmup=False))
    assert client.get("/api/v1/scheduler/status").json()["worker_status"]["env_unreadable_count"] == 3
    assert client.get("/api/v1/overview").json()["worker_status"]["env_unreadable_count"] == 3
    # Every route that reads the status file.
    for path in ("scheduler/status", "overview", "updates", "activity", "diagnostics/doctor", "metrics"):
        response = client.get(f"/api/v1/{path}")
        assert response.status_code == 200, path
        assert '"env_unreadable"' not in response.text and not [n for n in names if n in response.text], path


# ----------------------------------------------------------------- what an unreadable number does to a job


def test_the_defaults_of_the_numbers_are_the_production_ones() -> None:
    assert {**env_check.INTEGERS, **env_check.NUMBERS} == {
        k: v for k, v in _defaults().items() if k in {*env_check.INTEGERS, *env_check.NUMBERS}
    }


def _parsed_jobs(names: set[str]) -> dict[str, dict[str, Any]]:
    """The parameters each job's own CLI makes of the argv and the environment the worker gives it."""
    out = {}
    for job in build_job_specs():
        if job.name in names:
            cmd = job.build_command(ROOT, Path("/data"), False)
            at = next(i for i, part in enumerate(cmd) if part.endswith(".py"))
            spec = importlib.util.spec_from_file_location(f"env_check_{Path(cmd[at]).stem}", cmd[at])
            assert spec is not None and spec.loader is not None
            mod = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = mod
            spec.loader.exec_module(mod)
            out[job.name] = typer.main.get_command(mod.app).make_context(job.name, cmd[at + 1 :]).params
    return out


_JOBS_WITH_NUMBERS = {
    "stat_arb_paper",
    "stat_arb_exit_monitor",
    "spot_perp_paper",
    "metamodel_paper",
    "liq_funding_alpha",
    "settlement_study",
    "mm_calibration",
}


def test_an_unreadable_number_runs_the_job_on_the_production_default(monkeypatch: pytest.MonkeyPatch) -> None:
    for key, value in _defaults().items():
        monkeypatch.setenv(key, value)
    clean = _parsed_jobs(_JOBS_WITH_NUMBERS)
    assert clean["stat_arb_exit_monitor"]["max_loss_spread_vol_mult"] == 1.8
    numbers = [n for n in (*env_check.INTEGERS, *env_check.NUMBERS) if "TESTNET" not in n]
    for value in ("1,8", "5%", "nan"):
        for name in numbers:
            monkeypatch.setenv(name, value)
        assert _parsed_jobs(_JOBS_WITH_NUMBERS) == clean


def test_a_testnet_number_reaches_its_job_as_written(monkeypatch: pytest.MonkeyPatch) -> None:
    """The executor and the market maker have to see it: they refuse to trade on it, the watchdog does not."""
    monkeypatch.setenv("HL_TESTNET_MIN_TOP5_DEPTH_USD", "500 USD")
    monkeypatch.setenv("HL_MM_TESTNET_MIN_BOOK_SPREAD_BPS", "5%")
    commands = {j.name: j.build_command(ROOT, Path("/data"), False) for j in build_job_specs()}
    assert "500 USD" in commands["testnet_executor"] and "500 USD" in commands["testnet_orphan_watchdog"]
    assert "5%" in commands["mm_testnet_live"]


def test_the_log_says_what_happens_instead(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    for name, value in {
        "HL_LIVE_STOP_WATCH": "ture",
        "HL_STAT_ARB_MAX_LOSS_VOL_MULT": "1,8",
        "HL_TESTNET_MIN_TOP5_DEPTH_USD": "500 USD",
        "HL_TESTNET_MAX_CHILD_USD": "25000",
        "HL_MM_TESTNET_MAX_DD_PCT": "5%",
    }.items():
        monkeypatch.setenv(name, value)
    env_check.report_env_status(env_check.env_status())
    lines = {n: line for line in capsys.readouterr().err.splitlines() for n in re.findall(r"HL_[A-Z0-9_]+", line)}
    assert "default in code" in lines["HL_LIVE_STOP_WATCH"]
    assert "production default" in lines["HL_STAT_ARB_MAX_LOSS_VOL_MULT"]
    assert "opens nothing" in lines["HL_TESTNET_MIN_TOP5_DEPTH_USD"]
    assert "ceiling" in lines["HL_TESTNET_MAX_CHILD_USD"]
    assert "does not quote" in lines["HL_MM_TESTNET_MAX_DD_PCT"]


@pytest.mark.parametrize("value", ["", "  ", *sorted(TRUTHY), *sorted(FALSY), " True ", "OFF"])
def test_every_value_the_flag_parser_reads_is_readable(monkeypatch: pytest.MonkeyPatch, value: str) -> None:
    monkeypatch.setenv("HL_AUTOPILOT_HOURLY", value)
    assert env_check.unreadable_settings() == []
