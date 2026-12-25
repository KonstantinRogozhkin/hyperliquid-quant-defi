"""Daily backup of the paper ledgers: consistent copies, disk limits, rotation, verification and recovery."""

from __future__ import annotations

from collections import namedtuple
from datetime import datetime, timedelta, timezone
import fcntl
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
import tarfile
import threading
import time
from typing import Any

import pandas as pd
import pytest
import yaml

from hl_quant.api import app as api_app
from hl_quant.common.io import write_json_atomic
from hl_quant.diagnostics import health_sla
from hl_quant.diagnostics.data_backup import MAX_AGE_H, data_backup_checks
from hl_quant.scheduler import WorkerScheduler, build_job_specs
from hl_quant.storage import data_backup as db
from hl_quant.storage.fund_ledger import _FILES as FUND_FILES, fund_tick
from hl_quant.storage.paper_ledger import commit_paper_tick, read_paper_state
from hl_quant.storage.tick_commit import append_frame, recover_tick

ROOT = Path(__file__).resolve().parents[1]
NOW = datetime(2026, 12, 24, 10, 58, tzinfo=timezone.utc)
BOOK = "hl_cex_dex_paper"


@pytest.fixture(autouse=True)
def _fast(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(db, "QUIET_S", 0.0)
    monkeypatch.setattr(db, "LOCK_WAIT_S", 0.0)
    monkeypatch.setattr(db, "_SETTLE_PAUSE_S", 0.01)


def _fund_tick(data: Path, tick: int) -> None:
    with fund_tick(data / "hl_autopilot") as stage:
        append_frame(stage / "ticks.parquet", pd.DataFrame([{"tick_ms": tick, "equity_usd": 250_000.0 + tick}]))
        append_frame(stage / "rebalances.parquet", pd.DataFrame([{"tick_ms": tick, "cost_usd": 1.0}]))
        write_json_atomic(stage / "state.json", {"last_tick_ms": tick, "net_equity_usd": 250_000.0 + tick})


def _book_tick(data: Path, tick: int) -> None:
    commit_paper_tick(
        data / BOOK,
        {"equity_usd": 100_000.0 + tick, "positions": {}, "tick": tick},
        ticks=[{"tick_ms": tick}],
        trades=[],
    )


@pytest.fixture
def data(tmp_path: Path) -> Path:
    root = tmp_path / "volume" / "paper"
    root.mkdir(parents=True)
    for tick in (1, 2, 3):
        _fund_tick(root, tick)
        _book_tick(root, tick)
    (root / "hl_worker_runs.jsonl").write_text('{"job": "autopilot_allocator"}\n', encoding="utf-8")
    ledger = root / "hl_order_ledger" / "order_ledger.sqlite3"
    ledger.parent.mkdir()
    with sqlite3.connect(ledger) as conn:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("CREATE TABLE events (id INTEGER)")
        conn.execute("INSERT INTO events VALUES (7)")
    conn.close()
    return root


def _backup(data: Path, dest: Path, *, now: datetime = NOW, max_gb: float = 1.0, min_free_gb: float = 0.0) -> dict[str, Any]:
    return db.create_data_backup(
        data, dest, now_utc=now, max_total_bytes=int(max_gb * 1e9), min_free_bytes=int(min_free_gb * 1e9)
    )


def _names(archive: Path) -> set[str]:
    with tarfile.open(archive, "r:gz") as tar:
        return set(tar.getnames())


# --------------------------------------------------------------------------- copy and recovery


def test_backup_restores_the_fund_the_books_and_the_order_ledger(data: Path, tmp_path: Path) -> None:
    dest = tmp_path / "backups"
    report = _backup(data, dest)

    assert report["status"] == "ok", report["problems"]
    assert report["fund"] == {"equity_usd": 250_003.0, "last_tick_ms": 3, "ticks": 3}
    archive = db.newest_archive(dest)
    assert archive.name == "hl_data_20261224_105800.tar.gz"

    # The whole data volume is lost; only the backup directory is left.
    shutil.rmtree(data.parent)
    restored = tmp_path / "new-volume" / "paper"
    db.restore_archive(archive, restored)
    assert json.loads((restored / "hl_autopilot/state.json").read_text())["last_tick_ms"] == 3
    assert len(pd.read_parquet(restored / "hl_autopilot/ticks.parquet")) == 3
    state = read_paper_state(restored / BOOK / "state.json", strict=True)
    assert state is not None and state["tick"] == 3
    with sqlite3.connect(restored / "hl_order_ledger/order_ledger.sqlite3") as conn:
        assert conn.execute("SELECT id FROM events").fetchall() == [(7,)]
    conn.close()
    _fund_tick(restored, 4)  # the fund goes on from the restored state
    assert len(pd.read_parquet(restored / "hl_autopilot/ticks.parquet")) == 4


def test_restore_refuses_a_directory_with_files(data: Path, tmp_path: Path) -> None:
    _backup(data, tmp_path / "backups")
    with pytest.raises(db.BackupError, match="not empty"):
        db.restore_archive(db.newest_archive(tmp_path / "backups"), data)
    assert json.loads((data / "hl_autopilot/state.json").read_text())["last_tick_ms"] == 3


def test_backup_waits_for_a_book_in_the_middle_of_its_tick(
    data: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(db, "LOCK_WAIT_S", 20.0)
    half_done, finish = threading.Event(), threading.Event()

    def _slow_tick() -> None:
        with fund_tick(data / "hl_autopilot") as stage:
            append_frame(stage / "ticks.parquet", pd.DataFrame([{"tick_ms": 4, "equity_usd": 1.0}]))
            half_done.set()
            finish.wait(10)
            write_json_atomic(stage / "state.json", {"last_tick_ms": 4, "net_equity_usd": 1.0})

    writer = threading.Thread(target=_slow_tick)
    writer.start()
    assert half_done.wait(10)
    threading.Timer(0.3, finish.set).start()
    report = _backup(data, tmp_path / "backups")
    writer.join()
    assert report["status"] == "ok"
    assert (report["fund"]["last_tick_ms"], report["fund"]["ticks"]) == (4, 4)


def test_book_that_stays_locked_is_reported_and_the_rest_is_copied(data: Path, tmp_path: Path) -> None:
    fd = os.open(data / BOOK, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        report = _backup(data, tmp_path / "backups")
    finally:
        os.close(fd)
    assert report["status"] == "partial"
    assert report["problems"] == [f"not copied: {BOOK}/ (locked)"]
    names = _names(tmp_path / "backups" / report["archive"])
    assert "hl_autopilot/state.json" in names and f"{BOOK}/state.json" not in names


@pytest.mark.parametrize("ledger_open", [False, True])
def test_backup_does_not_block_or_change_the_books(data: Path, tmp_path: Path, ledger_open: bool) -> None:
    writer = sqlite3.connect(data / "hl_order_ledger" / "order_ledger.sqlite3")
    writer.execute("INSERT INTO events VALUES (8)")
    writer.commit()  # stays in the WAL while the connection is open
    if not ledger_open:
        writer.close()
    before = {p: (p.stat().st_mtime_ns, p.read_bytes()) for p in sorted(data.rglob("*")) if p.is_file()}
    _backup(data, tmp_path / "backups")
    after = {p: (p.stat().st_mtime_ns, p.read_bytes()) for p in sorted(data.rglob("*")) if p.is_file()}
    # Readers mark their place in the shared memory of an open WAL; nothing else may change.
    assert {p: v for p, v in after.items() if p.suffix != ".sqlite3-shm"} == {
        p: v for p, v in before.items() if p.suffix != ".sqlite3-shm"
    }
    assert after.keys() == before.keys()
    writer.close()
    _fund_tick(data, 4)  # every lock is released


def test_decided_but_unpublished_tick_is_part_of_the_copy(data: Path, tmp_path: Path) -> None:
    """A worker killed between the decision and the last rename leaves the tick in ``.pending-tick``."""
    fund = data / "hl_autopilot"
    real_replace = os.replace

    def _die_before_state(src: Any, dst: Any) -> None:
        if Path(dst) == fund / "state.json":
            raise KeyboardInterrupt
        real_replace(src, dst)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(os, "replace", _die_before_state)
        with pytest.raises(KeyboardInterrupt):
            _fund_tick(data, 4)
    assert json.loads((fund / "state.json").read_text())["last_tick_ms"] == 3  # torn: four ticks, state of the third
    assert len(pd.read_parquet(fund / "ticks.parquet")) == 4

    report = _backup(data, tmp_path / "backups")
    assert report["status"] == "ok" and report["fund"]["last_tick_ms"] == 4
    restored = tmp_path / "restored"
    db.restore_archive(db.newest_archive(tmp_path / "backups"), restored)
    recover_tick(restored / "hl_autopilot", FUND_FILES)
    assert json.loads((restored / "hl_autopilot/state.json").read_text())["last_tick_ms"] == 4


def test_unlocked_book_is_copied_again_when_it_changes_meanwhile(
    data: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    book = data / "hl_options_vrp_paper"
    book.mkdir()
    (book / "a.json").write_text('{"tick": 1}', encoding="utf-8")
    (book / "state.json").write_text('{"tick": 1}', encoding="utf-8")
    real_copy, writes = shutil.copy2, []

    def _copy(src: Any, dst: Any) -> Any:
        result = real_copy(src, dst)
        if Path(src) == book / "a.json" and not writes:
            writes.append(1)
            for name in ("a.json", "state.json"):
                (book / name).write_text('{"tick": 22}', encoding="utf-8")
        return result

    monkeypatch.setattr(db.shutil, "copy2", _copy)
    report = _backup(data, tmp_path / "backups")
    assert report["status"] == "ok" and report["unsettled"] == []
    restored = tmp_path / "restored"
    db.restore_archive(db.newest_archive(tmp_path / "backups"), restored)
    ticks = {json.loads((restored / "hl_options_vrp_paper" / n).read_text())["tick"] for n in ("a.json", "state.json")}
    assert ticks == {22}


# --------------------------------------------------------------------------- verification


@pytest.mark.parametrize("damage", ["flip", "truncate"])
def test_damaged_archive_is_not_restored(data: Path, tmp_path: Path, damage: str) -> None:
    _backup(data, tmp_path / "backups")
    archive = db.newest_archive(tmp_path / "backups")
    raw = bytearray(archive.read_bytes())
    if damage == "flip":
        raw[len(raw) // 2] ^= 0xFF
    else:
        del raw[len(raw) // 2 :]
    archive.chmod(0o600)
    archive.write_bytes(raw)
    with pytest.raises(db.BackupError):
        db.verify_archive(archive)
    with pytest.raises(db.BackupError):
        db.restore_archive(archive, tmp_path / "restored")
    assert not (tmp_path / "restored").exists()


def test_unreadable_ledgers_make_the_copy_partial(data: Path, tmp_path: Path) -> None:
    (data / BOOK / "ticks.parquet").write_bytes(b"PAR1 not really")
    (data / "hl_order_ledger" / "bad.db").write_bytes(b"not a database, just bytes" * 100)
    (data / "hl_stat_arb_paper").mkdir()
    (data / "hl_stat_arb_paper" / "state.json").write_text('{"equity_usd": 1', encoding="utf-8")
    report = _backup(data, tmp_path / "backups")
    assert report["status"] == "partial"
    text = "\n".join(report["problems"])
    for name in (f"{BOOK}/ticks.parquet", "hl_order_ledger/bad.db", "hl_stat_arb_paper/state.json"):
        assert name in text
    assert report["fund"]["ticks"] == 3


def test_reset_fund_is_reported_before_rotation_drops_the_good_copies(data: Path, tmp_path: Path) -> None:
    dest = tmp_path / "backups"
    _backup(data, dest)
    shutil.rmtree(data / "hl_autopilot")
    _fund_tick(data, 1)
    reset = _backup(data, dest, now=NOW + timedelta(days=1))
    assert reset["status"] == "partial" and "shrank from 3 to 1 ticks" in reset["problems"][0]
    shutil.rmtree(data / "hl_autopilot")
    gone = _backup(data, dest, now=NOW + timedelta(days=2))
    assert gone["status"] == "partial" and "the fund is gone" in gone["problems"][0]
    assert db.newest_archive(dest).name == "hl_data_20261224_105800.tar.gz"  # still the complete one


def _hour(day: datetime, n: int = 0) -> int:
    return int((day + timedelta(minutes=n)).timestamp() * 1000)


def _lost_history(data: Path, dest: Path) -> list[str]:
    """Four good daily copies, then the fund starts from zero. Returns the names of the good copies, oldest first."""
    shutil.rmtree(data / "hl_autopilot")
    good = []
    for day in range(4):
        for n in range(3):
            _fund_tick(data, _hour(NOW + timedelta(days=day), n))
        good.append(_backup(data, dest, now=NOW + timedelta(days=day, hours=1))["archive"])
    shutil.rmtree(data / "hl_autopilot")
    return good


def test_lost_history_is_reported_every_day_and_its_last_copy_is_never_rotated_out(data: Path, tmp_path: Path) -> None:
    dest = tmp_path / "backups"
    good = _lost_history(data, dest)
    # Two months later the new history (one tick a day more than ever before) is longer than the lost one.
    for day in range(4, 64, 3):
        _fund_tick(data, _hour(NOW + timedelta(days=day)))
        report = _backup(data, dest, now=NOW + timedelta(days=day, hours=1))
        assert report["status"] == "partial"
        assert report["problems"] == [f"the fund history shrank from 12 to 0 ticks since {good[-1]}"]
        assert db.newest_archive(dest).name == good[-1]
    assert report["fund"]["ticks"] == 20
    assert db.verify_archive(dest / good[-1])["fund"]["ticks"] == 12

    # Restored: the old ticks are back, together with whatever came after them.
    shutil.rmtree(data)
    db.restore_archive(db.newest_archive(dest), data)
    _fund_tick(data, _hour(NOW + timedelta(days=70)))
    restored = _backup(data, dest, now=NOW + timedelta(days=70, hours=1))
    assert (restored["status"], restored["fund"]["ticks"]) == ("ok", 13)


def test_missing_fund_is_reported_every_day(data: Path, tmp_path: Path) -> None:
    dest = tmp_path / "backups"
    good = _lost_history(data, dest)
    for day in range(4, 7):
        report = _backup(data, dest, now=NOW + timedelta(days=day))
        assert (report["status"], report["fund"]) == ("partial", None)
        assert report["problems"] == [f"the fund is gone from the data directory, {good[-1]} still has it"]


def test_longest_history_is_kept_even_when_its_copy_was_incomplete(data: Path, tmp_path: Path) -> None:
    dest = tmp_path / "backups"
    complete = _backup(data, dest)["archive"]
    _fund_tick(data, 4)
    (data / BOOK / "state.json").write_text("{", encoding="utf-8")
    longest = _backup(data, dest, now=NOW + timedelta(days=1))["archive"]
    shutil.rmtree(data / "hl_autopilot")
    for day in range(2, 62, 3):
        newest = _backup(data, dest, now=NOW + timedelta(days=day))["archive"]
    with db._writable(dest):
        db.prune_archives(dest, max_total_bytes=1)  # the size limit does not touch them either
    assert [a.name for a in db.list_archives(dest)] == [newest, longest, complete]


def test_second_loss_does_not_rotate_out_the_history_made_after_the_first_one(data: Path, tmp_path: Path) -> None:
    dest = tmp_path / "backups"
    first = _lost_history(data, dest)[-1]  # nobody restores or accepts it, and the fund goes on for ten days
    for day in range(4, 14):
        for n in range(3):
            _fund_tick(data, _hour(NOW + timedelta(days=day), n))
        second = _backup(data, dest, now=NOW + timedelta(days=day, hours=1))["archive"]
    shutil.rmtree(data / "hl_autopilot")
    for day in range(14, 74, 3):
        newest = _backup(data, dest, now=NOW + timedelta(days=day))["archive"]
    with db._writable(dest):
        db.prune_archives(dest, max_total_bytes=1)
    assert [a.name for a in db.list_archives(dest)] == [newest, second, first]
    assert db.verify_archive(dest / second)["fund"]["ticks"] == 30


def test_operator_accepts_a_reset_fund_and_the_old_copies_rotate_out(data: Path, tmp_path: Path) -> None:
    dest = tmp_path / "backups"
    env = {"HL_BACKUP_DIR": str(dest), "HL_BACKUP_MIN_FREE_GB": "0.5"}
    good = _lost_history(data, dest)
    _fund_tick(data, _hour(NOW + timedelta(days=4)))
    assert _backup(data, dest, now=NOW + timedelta(days=4, hours=1))["status"] == "partial"
    refused = _run_cli("--data-root", str(data), env=env)
    assert refused.returncode == 1 and "the fund history shrank from 12 to 0 ticks" in refused.stderr
    done = _run_cli("--data-root", str(data), "--accept-history-loss", env=env)
    assert done.returncode == 0, done.stderr
    assert json.loads((data / db.STATUS_FILE).read_text())["status"] == "ok"

    start = datetime.now(tz=timezone.utc)
    for day in range(1, 40):
        assert _backup(data, dest, now=start + timedelta(days=day))["status"] == "ok"
    assert not {a.name for a in db.list_archives(dest)} & set(good)
    shutil.rmtree(data / "hl_autopilot")  # a second loss is noticed again
    assert _backup(data, dest, now=start + timedelta(days=41))["status"] == "partial"


# --------------------------------------------------------------------------- disk


def _fake_disk(monkeypatch: pytest.MonkeyPatch, free: int) -> None:
    usage = namedtuple("usage", "total used free")
    monkeypatch.setattr(db.shutil, "disk_usage", lambda _p: usage(100 * 10**9, 0, free))


def test_backup_refuses_to_fill_the_disk(data: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    dest = tmp_path / "backups"
    _backup(data, dest)
    _fake_disk(monkeypatch, 5 * 10**9)
    with pytest.raises(db.BackupError, match=r"5\.0 GB free.*HL_BACKUP_MIN_FREE_GB"):
        _backup(data, dest, now=NOW + timedelta(days=1), min_free_gb=5.0)
    assert [p.name for p in sorted(dest.iterdir())] == ["hl_data_20261224_105800.json", "hl_data_20261224_105800.tar.gz"]


def test_one_copy_over_the_total_limit_is_refused(data: Path, tmp_path: Path) -> None:
    with pytest.raises(db.BackupError, match="HL_BACKUP_MAX_TOTAL_GB"):
        _backup(data, tmp_path / "backups", max_gb=1e-7)
    assert list((tmp_path / "backups").iterdir()) == []


def _archive(dest: Path, day: datetime, *, status: str = "ok", size: int = 10) -> str:
    dest.mkdir(exist_ok=True)
    name = f"hl_data_{day:%Y%m%d_%H%M%S}"
    (dest / f"{name}.tar.gz").write_bytes(b"x" * size)
    (dest / f"{name}.json").write_text(json.dumps({"status": status}), encoding="utf-8")
    return f"{name}.tar.gz"


def test_rotation_keeps_seven_days_and_four_weeks(tmp_path: Path) -> None:
    dest = tmp_path / "backups"
    for back in range(60):
        _archive(dest, NOW - timedelta(days=back))
    db.prune_archives(dest, max_total_bytes=10**9)
    kept = [db._stamp(a).date().isoformat() for a in db.list_archives(dest)]
    # 24 December 2026 is a Thursday; the last copy of each of the three earlier ISO weeks is a Sunday.
    assert kept == [
        *(f"2026-12-{d}" for d in range(24, 17, -1)),
        "2026-12-13",
        "2026-12-06",
    ]
    assert len(list(dest.iterdir())) == 2 * len(kept)  # no orphaned sidecar


def test_rotation_prefers_complete_copies_and_obeys_the_total_limit(tmp_path: Path) -> None:
    dest = tmp_path / "backups"
    good = _archive(dest, NOW)
    _archive(dest, NOW + timedelta(hours=1), status="partial")
    newest = _archive(dest, NOW + timedelta(days=1), status="partial")
    old = _archive(dest, NOW - timedelta(days=1))
    db.prune_archives(dest, max_total_bytes=30)
    assert [a.name for a in db.list_archives(dest)] == [newest, good, old]
    db.prune_archives(dest, max_total_bytes=1)  # the last complete copy outlives any limit
    assert [a.name for a in db.list_archives(dest)] == [newest, good]


def test_killed_run_leaves_nothing_behind_for_the_next_one(data: Path, tmp_path: Path) -> None:
    dest = tmp_path / "backups"
    (dest / ".tmp_dead" / "stage").mkdir(parents=True)
    (dest / ".tmp_dead" / "hl_data_20261223_105800.tar.gz").write_bytes(b"half")
    _backup(data, dest)
    assert sorted(p.suffix for p in dest.iterdir()) == [".gz", ".json"]


# --------------------------------------------------------------------------- isolation and secrets


@pytest.mark.parametrize("where", ["", "backups", ".."])
def test_backup_directory_must_be_outside_the_data(data: Path, where: str) -> None:
    with pytest.raises(db.BackupError, match="must be outside"):
        _backup(data, data / where)


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores directory modes")
def test_copies_are_read_only_between_runs(data: Path, tmp_path: Path) -> None:
    dest = tmp_path / "backups"
    _backup(data, dest)
    archive = db.newest_archive(dest)
    with pytest.raises(PermissionError):
        archive.unlink()
    with pytest.raises(PermissionError):
        archive.write_bytes(b"")
    assert _backup(data, dest, now=NOW + timedelta(days=1))["copies_kept"] == 2


def test_second_backup_at_the_same_time_is_refused(data: Path, tmp_path: Path) -> None:
    dest = tmp_path / "backups"
    with db._writable(dest), pytest.raises(db.BackupError, match="another backup"):
        _backup(data, dest)


def test_secrets_stay_out_of_the_archive_and_of_the_report(
    data: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    key = "0x" + "aB3d" * 16
    monkeypatch.setenv("HL_TESTNET_PRIVATE_KEY", key)
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "123456:placeholder-token-value")
    (data / ".env").write_text(f"HL_TESTNET_PRIVATE_KEY={key}", encoding="utf-8")
    (data / "prod.env").write_text("A=1", encoding="utf-8")
    (data / "wallet.key").write_text("A", encoding="utf-8")
    (data / "outside.json").symlink_to(tmp_path / "elsewhere.json")
    (tmp_path / "elsewhere.json").write_text("{}", encoding="utf-8")
    (data / "debug.jsonl").write_text("x" * (1 << 20) + key[2:].lower(), encoding="utf-8")  # across a chunk border
    report = _backup(data, tmp_path / "backups")
    names = _names(tmp_path / "backups" / report["archive"])
    assert not names & {".env", "prod.env", "wallet.key", "outside.json", "debug.jsonl"}
    assert report["withheld"] == ["prod.env", "wallet.key"]
    assert report["problems"] == ["kept out, contains a secret of the worker: debug.jsonl"]
    everything = json.dumps(report) + "".join(p.read_text() for p in (tmp_path / "backups").glob("*.json"))
    assert key[2:].lower() not in everything.lower() and "placeholder-token" not in everything


# --------------------------------------------------------------------------- job, status, deployment


def _run_cli(*args: str, env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    base = {k: v for k, v in os.environ.items() if not k.startswith("HL_")}
    return subprocess.run(
        [sys.executable, str(ROOT / "scripts/ops/backup_hl_data.py"), *args],
        capture_output=True, text=True, check=False, env={**base, **env},
    )


def test_job_writes_a_copy_and_its_status_and_the_runbook_commands_work(data: Path, tmp_path: Path) -> None:
    dest = tmp_path / "backups"
    env = {"HL_BACKUP_DIR": str(dest), "HL_BACKUP_MIN_FREE_GB": "0.5"}
    done = _run_cli("--data-root", str(data), env=env)
    assert done.returncode == 0, done.stderr
    status = json.loads((data / db.STATUS_FILE).read_text())
    assert status["status"] == "ok" and status["fund"]["ticks"] == 3 and status["copies_kept"] == 1

    assert _run_cli("--verify", env=env).returncode == 0
    restored = _run_cli("--restore-to", str(tmp_path / "restored"), env=env)
    assert restored.returncode == 0 and (tmp_path / "restored/hl_autopilot/state.json").is_file()

    # A failed run says why, and the last good status keeps its age.
    refused = _run_cli("--data-root", str(data), env={**env, "HL_BACKUP_MIN_FREE_GB": "100000000"})
    assert refused.returncode == 1 and "Error: not enough disk space" in refused.stderr
    assert json.loads((data / db.STATUS_FILE).read_text()) == status


def test_partial_copy_fails_the_job_and_keeps_the_old_status(data: Path, tmp_path: Path) -> None:
    (data / BOOK / "state.json").write_text("{", encoding="utf-8")
    done = _run_cli("--data-root", str(data), env={"HL_BACKUP_DIR": str(tmp_path / "b"), "HL_BACKUP_MIN_FREE_GB": "0.5"})
    assert done.returncode == 1 and f"Error: backup is incomplete: {BOOK}/state.json" in done.stderr
    assert not (data / db.STATUS_FILE).exists()


def _job() -> Any:
    return next(j for j in build_job_specs() if j.name == "data_backup")


def test_job_is_off_without_a_directory_and_far_from_the_fund_tick(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HL_BACKUP_DIR", raising=False)
    job = _job()
    assert job.is_enabled()[0] is False and "HL_BACKUP_DIR" in job.is_enabled()[1]
    monkeypatch.setenv("HL_BACKUP_DIR", "/app/backups")
    assert job.is_enabled() == (True, "active")
    assert job.readonly and job.retries == 0
    # Even a run that is killed at its time limit ends before the next fund tick at :40.
    start = NOW.replace(hour=job.hours[0], minute=job.minutes[0])
    fund = next(j for j in build_job_specs() if j.name == "autopilot_allocator")
    monkeypatch.setenv("HL_AUTOPILOT_HOURLY", "true")
    assert fund.minutes == (40,)
    assert start + timedelta(seconds=job.timeout_s) < (start + timedelta(hours=1)).replace(minute=40) - timedelta(minutes=20)
    argv = job.build_command(ROOT, Path("/app/data"), True)
    assert argv[1:] == [str(ROOT / "scripts/ops/backup_hl_data.py"), "--data-root", "/app/data/paper"]


def test_scheduler_runs_the_job_under_its_lock_and_reports_a_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HL_BACKUP_DIR", str(tmp_path / "backups"))
    calls: list[list[str]] = []

    def _runner(cmd: list[str], _env: dict[str, str], _timeout: float) -> int:
        calls.append(cmd)
        return 1

    sched = WorkerScheduler(data_dir=tmp_path / "data", jobs=[_job()], runner=_runner, telegram_enabled=False)
    held = sched._acquire_process_lock("data_backup")
    assert sched.run_job(sched.jobs[0]) == 0 and calls == []  # another process is already backing up
    sched._release_process_lock(held)
    assert sched.tick_minute(NOW) == ["data_backup"]
    assert len(calls) == 1  # no second attempt after a failure
    row = next(j for j in json.loads(sched.status_path.read_text())["jobs"] if j["name"] == "data_backup")
    assert row["state"] == "failed" and row["enabled"] is True


def test_first_copy_is_made_right_after_the_deployment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HL_BACKUP_DIR", str(tmp_path / "backups"))
    calls: list[list[str]] = []
    sched = WorkerScheduler(
        data_dir=tmp_path / "data", jobs=[_job()], runner=lambda cmd, _e, _t: calls.append(cmd) or 0, telegram_enabled=False
    )
    sched.run_bootstrap_readonly()
    assert len(calls) == 1
    write_json_atomic(tmp_path / "data/paper" / db.STATUS_FILE, {"status": "ok"})
    sched.run_bootstrap_readonly()
    assert len(calls) == 1


def test_stale_backup_violates_the_sla(tmp_path: Path) -> None:
    assert health_sla._JOB_ARTIFACT_KEY["data_backup"] == "data_backup"
    assert api_app.ARTIFACT_FILES["data_backup"] == db.STATUS_FILE
    assert api_app.ARTIFACT_SLA_MINUTES["data_backup"] == MAX_AGE_H * 60
    write_json_atomic(tmp_path / db.STATUS_FILE, {"status": "ok"})
    for hours, stale in ((25, False), (31, True)):
        now = datetime.now(tz=timezone.utc) + timedelta(hours=hours)
        assert api_app.collect_artifact_freshness(tmp_path, now_utc=now)["data_backup"]["is_stale"] is stale


def test_doctor_names_the_limit_of_a_copy_on_the_same_server(tmp_path: Path) -> None:
    now_ms = int(time.time() * 1000)
    assert data_backup_checks(tmp_path, now_ms=now_ms) == []

    def _check(enabled: bool, age_h: float | None) -> dict[str, Any]:
        write_json_atomic(tmp_path / "hl_worker_status.json", {"jobs": [{"name": "data_backup", "enabled": enabled}]})
        if age_h is not None:
            doc = {"created_at_ms": now_ms - int(age_h * 3_600_000), "copies_kept": 3, "copies_bytes": 5e6}
            write_json_atomic(tmp_path / db.STATUS_FILE, doc)
        (check,) = data_backup_checks(tmp_path, now_ms=now_ms)
        assert "do not survive the loss of the server" in check["summary"]
        assert check["evidence"]["offsite_copy"] is False
        return check

    assert _check(True, None)["status"] == "WARN"
    assert _check(True, 2.0)["status"] == "OK"
    assert _check(True, 40.0)["status"] == "WARN"
    assert _check(False, 2.0)["status"] == "WARN"


def test_only_the_worker_mounts_the_backup_volume() -> None:
    compose = yaml.safe_load((ROOT / "docker-compose.dokploy.yml").read_text(encoding="utf-8"))
    mounts = {
        name: [v for v in svc.get("volumes", []) if v.startswith("hl-backups:")] for name, svc in compose["services"].items()
    }
    assert mounts.pop("worker") == ["hl-backups:/app/backups:rw"]
    assert set(map(tuple, mounts.values())) == {()}
    assert "hl-backups" in compose["volumes"]
    assert compose["services"]["worker"]["environment"]["HL_BACKUP_DIR"] == "/app/backups"
    assert compose["services"]["backend"]["volumes"] == ["hl-data:/app/data:ro"]
    # A new named volume belongs to root unless the image has the directory with another owner.
    dockerfile = (ROOT / "docker/backend.Dockerfile").read_text(encoding="utf-8")
    assert "chown -R appuser:appuser /home/appuser/.gemini /app/backups" in dockerfile


def test_cli_import_has_no_side_effects() -> None:
    nice = os.nice(0)
    spec = importlib.util.spec_from_file_location("backup_cli", ROOT / "scripts/ops/backup_hl_data.py")
    assert spec and spec.loader
    spec.loader.exec_module(importlib.util.module_from_spec(spec))
    assert os.nice(0) == nice
