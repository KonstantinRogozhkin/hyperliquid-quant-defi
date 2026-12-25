"""Регрессии аудита 25 декабря: планировщик, журналы, выкладка и чтение книг другим процессом."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import sys
import threading
import time

import pandas as pd
import pytest
import yaml

from hl_quant.api.sanitization import sanitize_json
from hl_quant.autopilot.sleeve_metrics import _read_sleeve_tick_track
from hl_quant.common.parquet import read_parquet_cached
from hl_quant.hl_activity_log import build_activity_log_payload
from hl_quant.log_safety import safe_exc_summary
from hl_quant.metrics import render_prometheus_metrics
from hl_quant.scheduler import WorkerScheduler, build_job_specs
from hl_quant.scheduling.common import _extract_meaningful_stderr, _redact_worker_error
from hl_quant.scheduling.specs import _apply_optional_v2_scheduler_jobs

ROOT = Path(__file__).resolve().parents[1]
BOOK = "xs_funding_shock_paper"


# --------------------------------------------------------------------------- partial runs (platform-2)


def test_failed_stop_of_one_book_is_named_in_the_log_and_in_the_metrics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HL_USE_XS_META_COMBINER", "true")
    combiner = next(j for j in _apply_optional_v2_scheduler_jobs(build_job_specs()) if j.name == "xs_meta_combiner")
    rc = [0]
    sched = WorkerScheduler(
        data_dir=tmp_path / "data", jobs=[combiner], runner=lambda _c, _e, _t: rc[0], telegram_enabled=False, readonly_retries=0
    )
    sched.run_job(combiner)
    rc[0] = 1
    sched.run_job(sched._combiner_exit_only_job(combiner, BOOK), trigger="live_stop")

    paper = tmp_path / "data" / "paper"
    log = build_activity_log_payload(paper, tail_fn=lambda p, n: p.read_text().splitlines()[-n:] if p.is_file() else [])
    failed, whole = sorted((e for e in log["events"] if e["category"] == "scheduler"), key=lambda e: e["level"] == "info")
    assert failed["title_en"] == f"Job xs_meta_combiner (exit-only {BOOK}): failed"
    assert failed["title_ru"].startswith(f"Job xs_meta_combiner (exit-only {BOOK}): ")
    assert (failed["context"]["job"], failed["context"]["partial"]) == ("xs_meta_combiner", f"exit-only {BOOK}")
    assert whole["title_en"] == "Job xs_meta_combiner: ok" and "partial" not in whole["context"]

    status = json.loads(sched.status_path.read_text())
    text = render_prometheus_metrics({"worker_status": status})
    assert re.search(r'hl_worker_job_failed\{[^}]*worker_job="xs_meta_combiner"[^}]*\} 0(\.0)?\n', text)
    line = next(ln for ln in text.splitlines() if ln.startswith("hl_worker_job_partial_failed{"))
    assert f'partial="exit-only {BOOK}"' in line and 'worker_job="xs_meta_combiner"' in line
    assert float(line.rsplit(" ", 1)[1]) == 1.0


# --------------------------------------------------------------------------- time to stop cleanly (platform-3)


def test_job_timeout_leaves_the_same_time_to_clean_up_as_a_worker_shutdown(tmp_path: Path) -> None:
    """The Testnet MM session cancels its orders and closes its inventory after SIGTERM; 5 s cut it short."""
    done = tmp_path / "done"
    child = (
        "import signal, sys, time, pathlib\n"
        "def stop(*_):\n"
        "    time.sleep(6.5)\n"
        f"    pathlib.Path({str(done)!r}).write_text('flat')\n"
        "    sys.exit(0)\n"
        "signal.signal(signal.SIGTERM, stop)\n"
        "sys.stderr.write('ready')\n"
        "time.sleep(60)\n"
    )
    sched = WorkerScheduler(data_dir=tmp_path, jobs=[], telegram_enabled=False)
    assert sched._subprocess_runner([sys.executable, "-c", child], dict(os.environ), 2.0) == 124
    assert done.read_text() == "flat"


# --------------------------------------------------------------------------- redaction (ext:P2-ops-7)

SECRETS = {
    "gemini": "AIza" + "Sy" + "x7" * 16,
    "openai": "sk-proj-" + "a1B2" * 8,
    "anthropic": "sk-ant-api03-" + "Zz9_" * 8,
    "bearer": "Bearer " + "tok3n." * 5,
    "readonly token": "hlro_" + "Ab1." * 6,
    "unusual whales": "UW_API_KEY=" + "0a1b2c3d" * 3,
    "telegram": "bot123456789:" + "AAE_x" * 7,
    "private key": "0x" + "ab12" * 16,
}


@pytest.mark.parametrize("name", SECRETS)
def test_logs_and_job_errors_hide_the_same_secrets_as_the_api(name: str) -> None:
    secret = SECRETS[name]
    body = secret.split(" ")[-1].split("=")[-1].removeprefix("0x")
    text = f"Error: 403 for https://example.com/v1?key={secret} (retry)"
    for shown in (
        safe_exc_summary(RuntimeError(text)),
        _redact_worker_error(text),
        _extract_meaningful_stderr(text),
        json.dumps(sanitize_json({"last_error": text})),
    ):
        assert body not in shown and "REDACTED" in shown, name
        assert "403 for https://example.com/v1" in shown


# --------------------------------------------------------------------------- settings of the worker (platform-5)


def test_every_worker_setting_of_the_runbook_reaches_the_container() -> None:
    runbook = (ROOT / "docs/wiki/Operations-Crons-and-Runbook.md").read_text(encoding="utf-8")
    compose = yaml.safe_load((ROOT / "docker-compose.dokploy.yml").read_text(encoding="utf-8"))
    env = compose["services"]["worker"]["environment"]
    local_shell_only = {"HL_FORCE_LOCAL_CRONS"}
    documented = set(re.findall(r"\bHL_[A-Z0-9_]+\b", runbook)) - local_shell_only
    assert documented - set(env) == set(), "documented for the worker, but docker-compose.dokploy.yml does not pass it"
    # What compose passes when Dokploy sets nothing equals the defaults of the code.
    defaults = {
        "HL_TESTNET_MIN_TOP5_DEPTH_USD": "500",
        "HL_TESTNET_LIQUIDITY_CTX_SOURCE": "mainnet",
        "HL_TESTNET_MIN_ENTRY_DAY_VOL_USD": "50000000",
        "HL_TESTNET_MIN_ENTRY_OI_USD": "15000000",
        "HL_ENABLE_METAMODEL_PAPER": "false",
    }
    assert {k: env[k] for k in defaults} == {k: f"${{{k}:-{v}}}" for k, v in defaults.items()}


# --------------------------------------------------------------------------- reading a book while it ticks (gap-storage-locks-1)


def test_ticks_are_readable_while_another_process_replaces_the_file(tmp_path: Path) -> None:
    """The fund took a failed read for a book without history and sold it in the same tick."""
    path = tmp_path / "ticks.parquet"
    versions = []
    for rows in (400, 900):
        frame = pd.DataFrame({"tick_ms": [k * 3_600_000 for k in range(rows)], "equity_usd": [100.0 + k for k in range(rows)]})
        frame.to_parquet(tmp_path / "v.parquet", index=False)
        versions.append((tmp_path / "v.parquet").read_bytes())
    path.write_bytes(versions[0])
    stop = threading.Event()

    def _writer() -> None:
        turn = 0
        while not stop.is_set():
            turn += 1
            (tmp_path / "next.tmp").write_bytes(versions[turn % 2])
            os.replace(tmp_path / "next.tmp", path)

    writer = threading.Thread(target=_writer)
    writer.start()
    lengths: set[int] = set()
    try:
        end = time.monotonic() + 1.5
        while time.monotonic() < end:
            lengths.add(len(_read_sleeve_tick_track(path, slice_epoch=False)[0]))
            frame = read_parquet_cached(path)
            lengths.add(-1 if frame is None else len(frame) - 1)
    finally:
        stop.set()
        writer.join()
    assert lengths <= {399, 899}
