"""History that never changes is kept once for all daily copies, and every copy still checks and restores in full."""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timedelta, timezone
import json
import lzma
import os
from pathlib import Path
import random
import shutil
import tarfile
from typing import Any

import pandas as pd
import pytest

from hl_quant.storage import data_backup as db
from tests.test_data_backup import _run_cli

NOW = datetime(2026, 12, 24, 10, 58, tzinfo=timezone.utc)
EPISODE = "hl_ai_council/episodes/2026-12-{}/1798000000000.json.xz"
SNAPSHOT = "hl_allocation_archive/snapshots/2026-12-{}.jsonl.xz"
MARKET = "hl_allocation_archive/market/2026-12-{}/candles_1m.parquet"
VINTAGE = "hl_uw_feed/vintage/borrow/2026-12-{}.parquet"


@pytest.fixture(autouse=True)
def _fast(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(db, "QUIET_S", 0.0)
    monkeypatch.setattr(db, "LOCK_WAIT_S", 0.0)
    monkeypatch.setattr(db, "_SETTLE_PAUSE_S", 0.01)


def _noise(day: int, size: int) -> bytes:
    return random.Random(day).randbytes(size // 2).hex().encode()


def _add_day(data: Path, day: int) -> None:
    """What one closed day leaves behind, and the fund's tick of the day after."""
    for name in (EPISODE, SNAPSHOT):
        path = data / name.format(day)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(lzma.compress(name[:9].encode() + _noise(day, 40_000)))
    for name in (MARKET, VINTAGE):
        path = data / name.format(day)
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"px": [random.Random(f"{name}{day}{i}").random() for i in range(2_000)]}).to_parquet(path)
    fund = data / "hl_autopilot"
    fund.mkdir(exist_ok=True)
    ticks = [{"tick_ms": d, "equity_usd": 250_000.0 + d} for d in range(10, day + 1)]
    pd.DataFrame(ticks).to_parquet(fund / "ticks.parquet")
    (fund / "state.json").write_text(json.dumps({"last_tick_ms": day, "net_equity_usd": 250_000.0 + day}), encoding="utf-8")


@pytest.fixture
def data(tmp_path: Path) -> Path:
    root = tmp_path / "volume" / "paper"
    root.mkdir(parents=True)
    for day in (10, 11, 12):
        _add_day(root, day)
    (root / SNAPSHOT.format(24).removesuffix(".xz")).write_text('{"hour_ms": 1}\n', encoding="utf-8")  # today, still open
    return root


def _backup(data: Path, dest: Path, *, days: float = 0, max_total_bytes: int = 10**9) -> dict[str, Any]:
    now = NOW + timedelta(days=days)
    return db.create_data_backup(data, dest, now_utc=now, max_total_bytes=max_total_bytes, min_free_bytes=0)


def _tree(root: Path) -> dict[str, bytes]:
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def _stored(dest: Path) -> set[str]:
    return {p.name for p in (dest / db.HISTORY_DIR).iterdir()}


def _listed(archive: Path) -> dict[str, dict[str, Any]]:
    manifest = json.loads(db._sidecar(archive).read_text())
    return {name: manifest["files"][name] for name in manifest["shared"]}


def _packed(archive: Path) -> set[str]:
    with tarfile.open(archive, "r:gz") as tar:
        return set(tar.getnames())


def test_history_is_kept_once_and_every_copy_restores_byte_for_byte(data: Path, tmp_path: Path) -> None:
    dest = tmp_path / "backups"
    trees, sizes = {}, []
    for day in range(4):
        if day:
            _add_day(data, 12 + day)
        report = _backup(data, dest, days=day)
        assert report["status"] == "ok", report["problems"]
        trees[report["archive"]] = _tree(data)
        sizes.append(report["copies_bytes"])
        assert report["history_files"] == 4 * (3 + day) == len(_stored(dest))
        assert report["copies_bytes"] == sum(p.stat().st_size for p in dest.rglob("*") if p.is_file() and p.suffix != ".json")
    day_bytes = sum((data / name.format(15)).stat().st_size for name in (EPISODE, SNAPSHOT, MARKET, VINTAGE))
    # One more copy costs the day it adds and the small files that change, not the whole history again.
    assert sizes[3] - sizes[2] < 1.2 * day_bytes
    for name, tree in trees.items():
        assert not any(n.endswith(".xz") or "market" in n or "vintage" in n for n in _packed(dest / name))
        db.restore_archive(dest / name, tmp_path / "restored" / name)
        assert _tree(tmp_path / "restored" / name) == tree


def test_copies_made_before_the_store_still_check_restore_and_rotate(
    data: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dest = tmp_path / "backups"
    with monkeypatch.context() as patch:
        patch.setattr(db, "_WRITE_ONCE", db.re.compile("(?!)"))
        old = dest / _backup(data, dest)["archive"]
    sidecar = db._sidecar(old)
    manifest = json.loads(sidecar.read_text())
    assert manifest.pop("shared") == [] and MARKET.format(10) in _packed(old)
    for key in ("history_files", "history_bytes"):
        manifest.pop(key)
    dest.chmod(0o700)
    sidecar.chmod(0o600)
    sidecar.write_text(json.dumps(manifest), encoding="utf-8")
    tree = _tree(data)

    _add_day(data, 13)
    assert _backup(data, dest, days=1)["copies_kept"] == 2
    assert db.verify_archive(old)["problems"] == []
    db.restore_archive(old, tmp_path / "restored")
    assert _tree(tmp_path / "restored") == tree
    for day in range(2, 40):
        report = _backup(data, dest, days=day)
    assert not old.exists() and report["status"] == "ok"


def test_rotation_removes_only_history_no_copy_lists(data: Path, tmp_path: Path) -> None:
    dest = tmp_path / "backups"
    first = dest / _backup(data, dest)["archive"]
    gone = _listed(first)[EPISODE.format(10)]["sha256"]
    (data / EPISODE.format(10)).unlink()
    for day in range(1, 7):
        _backup(data, dest, days=day)
        assert gone in _stored(dest) and db.verify_archive(first)["problems"] == []
    for day in range(7, 40):
        _backup(data, dest, days=day)
    assert not first.exists() and gone not in _stored(dest)
    assert db.verify_archive(db.newest_archive(dest))["problems"] == []


def test_history_stays_while_a_copy_has_lost_its_list(data: Path, tmp_path: Path) -> None:
    dest = tmp_path / "backups"
    first = dest / _backup(data, dest)["archive"]
    gone = _listed(first)[EPISODE.format(10)]["sha256"]
    (data / EPISODE.format(10)).unlink()
    dest.chmod(0o700)
    db._sidecar(first).unlink()
    assert _backup(data, dest, days=1)["copies_kept"] == 2 and gone in _stored(dest)
    dest.chmod(0o700)
    first.unlink()  # now every copy has its list, and none of them lists this file
    assert _backup(data, dest, days=2)["copies_kept"] == 2 and gone not in _stored(dest)


@pytest.mark.parametrize("nth", range(1, 7))
def test_failed_read_of_a_list_does_not_cost_the_copy_its_history(
    data: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, nth: int
) -> None:
    dest = tmp_path / "backups"
    first = dest / _backup(data, dest)["archive"]
    (data / EPISODE.format(10)).unlink()  # from now on only the first copy needs it
    _backup(data, dest, days=1)
    real, reads = db.read_json_safe, []

    def _flaky(path: Path) -> Any:
        if path == db._sidecar(first):
            reads.append(path)
            if len(reads) == nth:
                return None
        return real(path)

    with monkeypatch.context() as patch:
        patch.setattr(db, "read_json_safe", _flaky)
        with db._writable(dest):
            db.prune_archives(dest, max_total_bytes=10**9)
    assert db.verify_archive(first)["problems"] == []


@pytest.mark.parametrize("unknown", ["name", "checksum", "shape"])
def test_copy_with_an_unknown_list_stays_whole_and_the_others_rotate(data: Path, tmp_path: Path, unknown: str) -> None:
    """A newer build may keep more kinds of files in the store: after a rollback this one meets its copies."""
    dest = tmp_path / "backups"
    first = dest / _backup(data, dest)["archive"]
    held = {info["sha256"] for info in _listed(first).values()}
    sidecar = db._sidecar(first)
    manifest = json.loads(sidecar.read_text())
    if unknown == "name":
        manifest["shared"].append("hl_autopilot/ticks.parquet")
    elif unknown == "checksum":
        manifest["files"][EPISODE.format(10)]["sha256"] = "blake3:00"
    else:
        manifest["shared"] = [{"name": name} for name in manifest["shared"]]
    dest.chmod(0o700)
    sidecar.chmod(0o600)
    sidecar.write_text(json.dumps(manifest), encoding="utf-8")
    (dest / db.HISTORY_DIR).chmod(0o700)
    (dest / db.HISTORY_DIR / "lost+found").mkdir()  # not ours: nobody touches it

    (data / EPISODE.format(10)).unlink()
    second = dest / _backup(data, dest, days=1)["archive"]
    (data / EPISODE.format(11)).unlink()
    for day in range(2, 40):
        report = _backup(data, dest, days=day)
        assert report["status"] == "ok" and first.exists() and held < _stored(dest)
    assert not second.exists() and report["copies_kept"] == 1 + 7 + 2  # it, seven days and two older weeks

    dest.chmod(0o700)
    first.unlink()  # gone by hand: nothing needs these any more
    sidecar.unlink()
    _backup(data, dest, days=40)
    assert _stored(dest) == {info["sha256"] for info in _listed(db.newest_archive(dest)).values()} | {"lost+found"}


def test_size_limit_counts_the_shared_history_once(data: Path, tmp_path: Path) -> None:
    dest = tmp_path / "backups"
    one = _backup(data, dest)["copies_bytes"]
    two = _backup(data, dest, days=1)["copies_bytes"]
    assert two < 1.5 * one
    assert _backup(data, dest, days=2, max_total_bytes=two)["copies_kept"] == 2
    with pytest.raises(db.BackupError, match="HL_BACKUP_MAX_TOTAL_GB"):
        _backup(data, dest, days=3, max_total_bytes=one // 2)
    assert db.verify_archive(db.newest_archive(dest))["problems"] == []


@pytest.mark.parametrize("copies", [0, 1])
def test_rejected_copy_leaves_nothing_in_the_store(data: Path, tmp_path: Path, copies: int) -> None:
    dest = tmp_path / "backups"
    limit = 1_000
    for day in range(copies):
        limit = _backup(data, dest, days=day)["copies_bytes"]  # no room for one more day
    before = _stored(dest) if copies else set()
    _add_day(data, 13)
    with pytest.raises(db.BackupError, match="HL_BACKUP_MAX_TOTAL_GB"):
        _backup(data, dest, days=1, max_total_bytes=limit)
    assert _stored(dest) == before
    for archive in db.list_archives(dest):
        assert db.verify_archive(archive)["problems"] == []
    assert _backup(data, dest, days=2)["status"] == "ok"


def test_size_limit_counts_equal_history_files_once(data: Path, tmp_path: Path) -> None:
    folder = data / "hl_uw_feed/vintage/calendar"
    folder.mkdir(parents=True)
    for day in range(10, 16):  # a feed that did not change
        (folder / f"2026-12-{day}.json").write_text(json.dumps({"noise": _noise(1, 100_000).hex()}), encoding="utf-8")
    size = _backup(data, tmp_path / "unlimited")["copies_bytes"]
    assert _backup(data, tmp_path / "tight", max_total_bytes=size + 10_000)["problems"] == []


@pytest.mark.parametrize("damage", ["flip", "remove", "store"])
def test_damaged_history_is_reported_and_replaced_by_the_next_copy(data: Path, tmp_path: Path, damage: str) -> None:
    dest = tmp_path / "backups"
    archive = dest / _backup(data, dest)["archive"]
    store, tree = dest / db.HISTORY_DIR, _tree(data)
    victim = store / _listed(archive)[SNAPSHOT.format(11)]["sha256"]
    for path in (dest, store):
        path.chmod(0o700)
    if damage == "flip":
        raw = bytearray(victim.read_bytes())
        raw[100] ^= 0xFF
        victim.chmod(0o600)
        victim.write_bytes(raw)
    elif damage == "remove":
        victim.unlink()
    else:
        shutil.rmtree(store)

    (problem,) = db.verify_archive(archive)["problems"]
    assert problem.startswith(f"{12 if damage == 'store' else 1} files missing or damaged in history/")
    with pytest.raises(db.BackupError, match="is incomplete.*history/"):
        db.restore_archive(archive, tmp_path / "refused")
    assert not (tmp_path / "refused").exists()
    db.restore_archive(archive, tmp_path / "partial", allow_partial=True)  # the books are worth more than the episodes
    lost = {n for n in tree if n.endswith((".xz", ".parquet")) and "autopilot" not in n} if damage == "store" else {SNAPSHOT.format(11)}
    assert _tree(tmp_path / "partial") == {n: raw for n, raw in tree.items() if n not in lost}

    assert _backup(data, dest, days=1)["status"] == "ok"
    assert db.verify_archive(archive)["problems"] == []  # the old copy is whole again too
    db.restore_archive(archive, tmp_path / "restored")
    assert _tree(tmp_path / "restored") == tree


@pytest.mark.parametrize("damage", ["flip", "remove"])
def test_damage_that_no_live_file_can_repair_is_reported_every_day(data: Path, tmp_path: Path, damage: str) -> None:
    dest = tmp_path / "backups"
    first = _backup(data, dest)["archive"]
    victim = dest / db.HISTORY_DIR / _listed(dest / first)[EPISODE.format(10)]["sha256"]
    (data / EPISODE.format(10)).unlink()
    assert _backup(data, dest, days=1)["problems"] == []  # gone from the data, whole in the store
    victim.parent.chmod(0o700)
    victim.chmod(0o600)
    if damage == "flip":
        victim.write_bytes(b"\0" * victim.stat().st_size)
    else:
        victim.unlink()

    for day in (2, 3):
        report = _backup(data, dest, days=day)
        (problem,) = report["problems"]
        assert f"1 older ones cannot be restored in full ({first})" in problem and EPISODE.format(10) in problem
        # The new copy has nothing to do with it: it can be restored, and it is the one to restore.
        assert report["status"] == "ok" and db.newest_archive(dest).name == report["archive"]
        assert db.verify_archive(dest / report["archive"])["problems"] == []
    env = {"HL_BACKUP_DIR": str(dest), "HL_BACKUP_MIN_FREE_GB": "0.5"}
    failed = _run_cli("--data-root", str(data), env=env)  # the job fails, so somebody hears of it
    assert failed.returncode == 1 and "Error: older copies are incomplete: the new copy is complete" in failed.stderr
    assert json.loads((data / db.STATUS_FILE).read_text())["status"] == "ok"
    for day in range(4, 40):
        report = _backup(data, dest, days=day)
    assert not (dest / first).exists() and report["problems"] == []


class _Killed(BaseException):
    """The process is gone: nothing below catches it."""


@pytest.mark.parametrize("nth", range(1, 9))
def test_killed_backup_leaves_every_copy_whole(data: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, nth: int) -> None:
    dest = tmp_path / "backups"
    first, tree = dest / _backup(data, dest)["archive"], _tree(data)
    _add_day(data, 13)
    calls, real = [], os.replace

    def _die(src: Any, dst: Any) -> None:
        calls.append(dst)
        if len(calls) == nth:
            raise _Killed
        real(src, dst)

    with monkeypatch.context() as patch:
        patch.setattr(db.os, "replace", _die)
        with pytest.raises(_Killed):
            _backup(data, dest, days=1)
    assert _tree(data) != tree and db.verify_archive(first)["problems"] == []
    assert db.list_archives(dest) == [first]
    assert all(db._digest(p) == p.name for p in (dest / db.HISTORY_DIR).iterdir())
    second = _backup(data, dest, days=1)
    assert second["status"] == "ok" and second["history_files"] == len(_stored(dest)) == 16
    db.restore_archive(dest / second["archive"], tmp_path / "restored")
    assert _tree(tmp_path / "restored") == _tree(data)


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores directory modes")
def test_history_is_read_only_between_runs(data: Path, tmp_path: Path) -> None:
    dest = tmp_path / "backups"
    _backup(data, dest)
    stored = next((dest / db.HISTORY_DIR).iterdir())
    for change in (stored.unlink, lambda: stored.write_bytes(b""), lambda: (stored.parent / "x").write_bytes(b"")):
        with pytest.raises(PermissionError):
            change()


def test_secret_inside_a_compressed_day_stays_out(data: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    key = "ab3d" * 16
    monkeypatch.setenv("HL_TESTNET_PRIVATE_KEY", f"0x{key}")
    (data / SNAPSHOT.format(13)).write_bytes(lzma.compress(b"x" * (1 << 20) + key.encode()))
    report = _backup(data, tmp_path / "backups")
    assert report["problems"] == [f"kept out, contains a secret of the worker: {SNAPSHOT.format(13)}"]
    assert report["history_files"] == 12


@pytest.mark.parametrize("name", [SNAPSHOT, VINTAGE])
def test_secret_this_process_learns_later_is_found_in_stored_history(
    data: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    dest, key = tmp_path / "backups", "ab3d" * 16
    if name == SNAPSHOT:
        (data / name.format(11)).write_bytes(lzma.compress(b"x" * 50_000 + key.encode()))
    else:
        pd.DataFrame({"note": [key]}).to_parquet(data / name.format(11), compression=None)
    first = _backup(data, dest)
    assert first["status"] == "ok" and first["history_files"] == 12  # nobody told the worker that this is a key
    held = _listed(dest / first["archive"])[name.format(11)]["sha256"]
    monkeypatch.setenv("HL_TESTNET_PRIVATE_KEY", f"0x{key}")
    for day in range(1, 40):
        report = _backup(data, dest, days=day)
        assert report["status"] == "partial" and report["history_files"] == 11
        assert report["problems"] == [f"kept out, contains a secret of the worker: {name.format(11)}"]
    # The complete copy of the first day is kept as the last good one, and so is what it lists.
    assert db.newest_archive(dest).name == first["archive"] and held in _stored(dest)
    monkeypatch.delenv("HL_TESTNET_PRIVATE_KEY")
    assert _backup(data, dest, days=40)["status"] == "ok"


@pytest.mark.parametrize("name", [EPISODE, MARKET])
def test_unreadable_live_file_is_reported_every_day_and_never_shared(data: Path, tmp_path: Path, name: str) -> None:
    dest = tmp_path / "backups"
    broken = data / name.format(12)
    broken.write_bytes(broken.read_bytes()[:-30])
    for day in range(2):
        report = _backup(data, dest, days=day)
        assert report["status"] == "partial" and [p.split(": ")[0] for p in report["problems"]] == [name.format(12)]
        assert report["history_files"] == 11 and name.format(12) in _packed(dest / report["archive"])


@pytest.mark.parametrize(
    "change",
    [
        lambda m: m["shared"].append("../../etc/passwd"),
        lambda m: m["files"][EPISODE.format(10)].update(sha256="../../../secret"),
    ],
)
def test_list_of_history_cannot_name_other_paths(data: Path, tmp_path: Path, change: Callable[[dict[str, Any]], Any]) -> None:
    dest = tmp_path / "backups"
    archive = dest / _backup(data, dest)["archive"]
    sidecar = db._sidecar(archive)
    manifest = json.loads(sidecar.read_text())
    change(manifest)
    dest.chmod(0o700)
    sidecar.chmod(0o600)
    sidecar.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(db.BackupError, match="unexpected history file"):
        db.restore_archive(archive, tmp_path / "restored")


def test_runbook_commands_see_the_history(data: Path, tmp_path: Path) -> None:
    dest = tmp_path / "backups"
    env = {"HL_BACKUP_DIR": str(dest), "HL_BACKUP_MIN_FREE_GB": "0.5"}
    assert _run_cli("--data-root", str(data), env=env).returncode == 0
    checked = _run_cli("--verify", env=env)
    assert checked.returncode == 0 and json.loads(checked.stdout)["shared"] == 12
    restored = _run_cli("--restore-to", str(tmp_path / "restored"), env=env)
    assert restored.returncode == 0
    tree = _tree(data)
    assert tree.pop(db.STATUS_FILE)  # written after the copy
    assert _tree(tmp_path / "restored") == tree
