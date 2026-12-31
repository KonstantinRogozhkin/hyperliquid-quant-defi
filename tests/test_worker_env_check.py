"""The worker names the settings it cannot read when it starts, and starts anyway."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re

import pytest
import yaml

from hl_quant.common.degradation import degradation_counts, reset_degradations
from hl_quant.common.env import TRUTHY, FALSY
from hl_quant.live_stop_watch import live_stop_watch_enabled
from hl_quant.scheduler import WorkerScheduler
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
    kinds = [env_check.FLAGS, env_check.INTEGERS, env_check.NUMBERS, env_check.CHOICES.keys(), env_check.FREE_TEXT]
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
    assert "cannot be read" not in capsys.readouterr().err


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
    counted = {op for module, op in degradation_counts() if module == "scheduling.env_check"}
    assert counted == set(bad)


@pytest.mark.parametrize("value", ["", "  ", *sorted(TRUTHY), *sorted(FALSY), " True ", "OFF"])
def test_every_value_the_flag_parser_reads_is_readable(monkeypatch: pytest.MonkeyPatch, value: str) -> None:
    monkeypatch.setenv("HL_AUTOPILOT_HOURLY", value)
    assert env_check.unreadable_settings() == []
