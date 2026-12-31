"""Closed days of the two folders that grow by 15 MB a day are kept compressed, and nobody who reads them notices."""

from __future__ import annotations

from datetime import datetime, timezone
import fcntl
import importlib
import json
import lzma
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
from typing import Any

import pytest

from hl_quant import hl_allocation_archive as arc
from hl_quant.autopilot.ai_council import build_fund_state_packet, record_episode_snapshot
from hl_quant.autopilot.ai_council.arena_view import _count_episodes
from hl_quant.autopilot.ai_council.episodes import load_recorded_anonymized_packets
from hl_quant.autopilot.config import AutopilotConfig
from hl_quant.autopilot.risk_budget import NEUTRAL
from hl_quant.common import sealed_files
from hl_quant.common.io import write_json_atomic
from hl_quant.domain.strategy_registry import STRATEGY_REGISTRY
from hl_quant.storage import closed_days
from tests import test_hl_allocation_archive as archive_tests
from tests.test_ai_council_packet_and_tools import _sample_sleeves, _sample_state
from tests.test_yield_lot_pnl import TARGET, Fund

ROOT = Path(__file__).resolve().parents[1]
DAY = arc.DAY_MS
NOW = int(datetime(2026, 12, 20, 3, 46, tzinfo=timezone.utc).timestamp() * 1000)
SNAPSHOTS, EPISODES = closed_days.SNAPSHOTS_DIR, closed_days.EPISODES_DIR
OPEN_DAY = "2026-12-17"  # three days before ``NOW``


@pytest.fixture
def data(tmp_path: Path) -> Path:
    """Six days of both folders, written by the code that writes them: 15 to 20 December, the last one today."""
    root = tmp_path / "paper"
    write_json_atomic(root / "hl_autopilot/state.json", _sample_state())
    # The benchmark's own copy of the packet has no "unknown" for these.
    known = {"turnover_daily": 0.1, "cum_costs_usd": 90.0, "cum_funding_usd": 800.0}
    sleeves = {name: {**known, **sleeve} for name, sleeve in _sample_sleeves().items()}
    for ms in range(NOW - 5 * DAY, NOW + 1, DAY):
        for hour in range(3):
            assert arc.append_snapshot(root, arc.build_snapshot(root, now_ms=ms - hour * arc.HOUR_MS, info=None))
        packet = build_fund_state_packet(
            sleeves=sleeves, state=_sample_state(), cfg=AutopilotConfig(), policy=NEUTRAL, ts_ms=ms
        )
        record_episode_snapshot(root, packet, ts_ms=ms)
        record_episode_snapshot(root, packet, ts_ms=ms - 1)
    return root


def _history(root: Path) -> dict[str, bytes]:
    """Every file of the two folders under its plain name, unpacked by hand."""
    out: dict[str, bytes] = {}
    for folder in (SNAPSHOTS, EPISODES):
        for path in (root / folder).rglob("*.*"):
            raw = path.read_bytes()
            name = path.relative_to(root).as_posix()
            plain = lzma.decompress(raw) if name.endswith(".xz") else raw
            assert out.setdefault(name.removesuffix(".xz"), plain) == plain
    return out


def test_archive_and_compression_mean_the_same_folder() -> None:
    assert SNAPSHOTS == f"{arc.ARCHIVE_DIR}/snapshots"


def _names(root: Path) -> set[str]:
    return {p.relative_to(root).as_posix() for folder in (SNAPSHOTS, EPISODES) for p in (root / folder).rglob("*") if p.is_file()}


def _kaggle_bundle(root: Path, out: Path) -> list[str]:
    for path in (ROOT / "benchmarks/quant_alloc_bench", ROOT / "benchmarks/quant_alloc_bench/scripts"):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    importlib.import_module("prepare_kaggle_bundle").prepare_bundle(out, episodes_per_regime=1, sequential_episodes=1, live_episodes_dir=root / EPISODES)
    return (out / "live_recorded_packets.jsonl").read_text(encoding="utf-8").splitlines()


def test_hourly_job_compresses_closed_days_and_every_reader_gets_the_same(data: Path, tmp_path: Path) -> None:
    before, plain_bytes = _history(data), sum((data / n).stat().st_size for n in _names(data))
    packets, bundle = load_recorded_anonymized_packets(data / EPISODES), _kaggle_bundle(data, tmp_path / "a")
    assert len(packets) == len(bundle) == _count_episodes(data) == 12

    summary = arc.run_archive(data, now_ms=NOW, client=None)
    assert summary["sealed"] == {"files": 2 + 4, "errors": []}
    # The market data of the last three days is still being collected for the coins these snapshots name.
    closed, open_days = ("2026-12-15", "2026-12-16"), ("2026-12-17", "2026-12-18", "2026-12-19", "2026-12-20")
    for name in _names(data):
        assert name.endswith(".xz") == any(day in name for day in closed), name
        assert any(day in name for day in (*closed, *open_days))
    assert _history(data) == before
    assert sum((data / n).stat().st_size for n in _names(data)) < plain_bytes

    assert _count_episodes(data) == 12
    assert load_recorded_anonymized_packets(data / EPISODES) == packets
    assert _kaggle_bundle(data, tmp_path / "b") == bundle
    assert arc.run_archive(data, now_ms=NOW + arc.HOUR_MS, client=None)["sealed"] == {"files": 0, "errors": []}


def test_bundle_has_the_episodes_compressed_while_it_is_built(data: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    whole, scan, scans = _kaggle_bundle(data, tmp_path / "a"), Path.rglob, 0

    def _scan_then_compress(self: Path, pattern: str) -> Any:
        nonlocal scans
        found = list(scan(self, pattern))
        if self == data / EPISODES:
            scans += 1
            closed_days.seal_closed_days(data, first_open_day=OPEN_DAY)
        return iter(found)

    monkeypatch.setattr(Path, "rglob", _scan_then_compress)
    assert _kaggle_bundle(data, tmp_path / "b") == whole and scans == 1


def test_a_lot_is_rebuilt_from_compressed_days(tmp_path: Path) -> None:
    fund = Fund(tmp_path)
    for _hour in range(200):
        fund.tick(TARGET)
    seeded = fund.seed()
    assert all(entry["pnl"] is not None for entry in seeded.values())
    assert closed_days.seal_closed_days(tmp_path, first_open_day=arc._utc_day(fund.prev_ms - 3 * DAY))["files"] >= 4
    assert fund.seed() == seeded

    # A damaged day leaves the P&L unknown, it does not stop the tick.
    sealed = sorted((tmp_path / SNAPSHOTS).glob("*.xz"))[-1]
    sealed.write_bytes(sealed.read_bytes()[:-20])
    assert {entry["why"] for entry in fund.seed().values()} == {"error"}


class _Killed(BaseException):
    """The process is gone: nothing below catches it."""


@pytest.mark.parametrize("step", ["compress", "written", "synced", "rename", "unlink"])
def test_killed_run_loses_nothing_and_the_next_one_finishes(data: Path, monkeypatch: pytest.MonkeyPatch, step: str) -> None:
    before = _history(data)
    victim = data / SNAPSHOTS / "2026-12-15.jsonl"
    leftover = victim.with_name(f".{victim.name}.xz.tmp")
    real_replace, real_unlink, real_compress = os.replace, Path.unlink, lzma.compress

    def _die(*_args: object, **_kwargs: object) -> None:
        raise _Killed

    def _rename_then_die(src: Path, dst: Path) -> None:
        real_replace(src, dst)
        raise _Killed

    def _unlink(self: Path, missing_ok: bool = False) -> None:
        if self == victim:
            raise _Killed
        real_unlink(self, missing_ok=missing_ok)

    with monkeypatch.context() as patch:
        if step == "compress":
            patch.setattr(sealed_files.lzma, "compress", _die)
        elif step == "written":
            patch.setattr(sealed_files, "_fsync", _die)
        elif step == "synced":
            patch.setattr(sealed_files.os, "replace", _die)
        elif step == "rename":
            patch.setattr(sealed_files.os, "replace", _rename_then_die)
        else:
            patch.setattr(Path, "unlink", _unlink)
        with pytest.raises(_Killed):
            sealed_files.seal_file(victim)
    if step in {"written", "synced"}:  # a killed process does not clean up either
        leftover.write_bytes(real_compress(before[f"{SNAPSHOTS}/2026-12-15.jsonl"])[:50])
    assert _history_without_temp(data) == before
    assert sealed_files.read_file(victim) == before[f"{SNAPSHOTS}/2026-12-15.jsonl"]

    assert closed_days.seal_closed_days(data, first_open_day=OPEN_DAY)["errors"] == []
    assert _history(data) == before
    assert not victim.exists() and not leftover.exists()


def _history_without_temp(root: Path) -> dict[str, bytes]:
    for path in (root / SNAPSHOTS).glob(".*.tmp"):
        path.rename(root / path.name)
    found = _history(root)
    for path in root.glob(".*.tmp"):
        path.rename(root / SNAPSHOTS / path.name)
    return found


def _hours(root: Path, day: str) -> list[int]:
    return [json.loads(line)["hour_ms"] for line in sealed_files.read_file(root / SNAPSHOTS / f"{day}.jsonl").splitlines()]


def test_clock_that_went_back_to_a_closed_day_continues_it(data: Path) -> None:
    arc.run_archive(data, now_ms=NOW, client=None)
    before, closed = _history(data), "2026-12-15"
    assert not (data / SNAPSHOTS / f"{closed}.jsonl").exists() and len(_hours(data, closed)) == 3
    back = NOW - 5 * DAY + 2 * arc.HOUR_MS
    for hour in range(3):
        for _retry in range(2):
            summary = arc.run_archive(data, now_ms=back + hour * arc.HOUR_MS, client=None)
            assert summary["snapshot_written"] is (_retry == 0) and summary["sealed"]["errors"] == []
        hours = _hours(data, closed)
        assert len(hours) == len(set(hours)) == 4 + hour  # what every reader gets, at once
    assert sealed_files.read_file(data / SNAPSHOTS / f"{closed}.jsonl").startswith(before[f"{SNAPSHOTS}/{closed}.jsonl"])

    # The clock is right again: the day is compressed with its new lines, and nothing fails from then on.
    for hour in range(1, 4):
        summary = arc.run_archive(data, now_ms=NOW + hour * arc.HOUR_MS, client=None)
        assert summary["sealed"] == {"files": 1 if hour == 1 else 0, "errors": []}
    assert len(_hours(data, closed)) == 6 and not (data / SNAPSHOTS / f"{closed}.jsonl").exists()


def test_clock_that_went_ahead_and_came_back_loses_no_line_and_no_coin(tmp_path: Path) -> None:
    archive_tests._fund(tmp_path)  # holds BTC and ETH
    yesterday = archive_tests.NOW - DAY
    arc.run_archive(tmp_path, now_ms=yesterday, client=None)
    assert arc.run_archive(tmp_path, now_ms=yesterday + 30 * DAY, client=None)["sealed"]["files"] == 1
    shock = STRATEGY_REGISTRY.get("xs_funding_shock_paper")
    assert shock is not None and shock.state_file
    write_json_atomic(tmp_path / shock.state_file, {"equity_usd": 25_000.0, "positions": {"BTC": {"side": "long", "qty": 0.1}}})
    summary = arc.run_archive(tmp_path, now_ms=archive_tests.NOW, client=archive_tests._client(archive_tests._handler([])))
    [market] = summary["market_days"]
    assert market["status"] == "archived" and market["coins"] == ["BTC", "ETH"]  # held that day, not today


def test_killed_run_that_reopened_a_day_loses_nothing(data: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    closed_days.seal_closed_days(data, first_open_day=OPEN_DAY)
    before, plain = _history(data), data / SNAPSHOTS / "2026-12-15.jsonl"
    with monkeypatch.context() as patch:
        patch.setattr(sealed_files.os, "replace", _raise_killed)
        with pytest.raises(_Killed):
            sealed_files.unseal_file(plain)
    assert _history(data) == before and not plain.exists()
    sealed_files.unseal_file(plain)  # killed after this step: both files are there
    assert _history(data) == before and _count_episodes(data) == 12
    assert closed_days.seal_closed_days(data, first_open_day=OPEN_DAY) == {"files": 1, "errors": []}
    assert _history(data) == before and not plain.exists()


def _raise_killed(*_args: object) -> None:
    raise _Killed


@pytest.mark.parametrize(
    ("sealed", "plain", "joined"),
    [
        (b"1\n2\n", b"1\n2\n3\n", b"1\n2\n3\n"),
        (b"1\n2\n", b"3\n", b"1\n2\n3\n"),  # written by a build that cannot read the compressed day
        (b"1\n2\n", b"2\n3\n4", b"1\n2\n3\n4\n"),
        (b"1\n2", b"3\n", b"1\n2\n3\n"),
        (b"1\n2\n", b"2\n", b"1\n2\n"),
        (b"1\n1\n", b"1\n1\n", b"1\n1\n"),
        (b"1\n2\n", b"1\n2\n2\n3", b"1\n2\n2\n3"),  # a file that goes on from the compressed one stays byte for byte
        (b"1\n", b"", b"1\n"),
    ],
)
def test_two_files_of_one_day_are_joined(tmp_path: Path, sealed: bytes, plain: bytes, joined: bytes) -> None:
    path = tmp_path / "2026-12-15.jsonl"
    path.with_name(f"{path.name}.xz").write_bytes(lzma.compress(sealed))
    path.write_bytes(plain)
    sealed_files.seal_file(path)
    assert not path.exists() and sealed_files.read_file(path) == joined


def test_newer_episode_replaces_the_compressed_one_and_a_repeat_does_not(data: Path) -> None:
    closed_days.seal_closed_days(data, first_open_day=OPEN_DAY)
    ts_ms = NOW - 5 * DAY
    packet = build_fund_state_packet(
        sleeves=_sample_sleeves(), state=_sample_state(), cfg=AutopilotConfig(), policy=NEUTRAL, ts_ms=ts_ms
    )
    path = record_episode_snapshot(data, packet, ts_ms=ts_ms, overwrite=False)
    assert not path.exists()  # the packet the models answered stays
    record_episode_snapshot(data, packet, ts_ms=ts_ms)
    assert closed_days.seal_closed_days(data, first_open_day=OPEN_DAY) == {"files": 1, "errors": []}
    assert json.loads(sealed_files.read_file(path))["packet"] == packet.model_dump(mode="json")
    assert not path.exists() and _count_episodes(data) == 12


def test_episode_written_while_its_day_is_compressed_is_kept(data: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ts_ms = NOW - 5 * DAY
    packet = build_fund_state_packet(
        sleeves=_sample_sleeves(), state={**_sample_state(), "net_equity_usd": 123_456.0}, cfg=AutopilotConfig(), policy=NEUTRAL, ts_ms=ts_ms
    )
    writer = threading.Thread(target=record_episode_snapshot, args=(data, packet), kwargs={"ts_ms": ts_ms})
    publish = sealed_files._publish

    def _publish_while_someone_writes(target: Path, *args: Any) -> None:
        publish(target, *args)
        if target.name == f"{ts_ms}.json.xz":  # the plain file is read and about to go
            writer.start()
            writer.join(timeout=0.5)

    monkeypatch.setattr(sealed_files, "_publish", _publish_while_someone_writes)
    assert closed_days.seal_closed_days(data, first_open_day=OPEN_DAY)["errors"] == []
    writer.join(timeout=10)
    path = data / EPISODES / "2026-12-15" / f"{ts_ms}.json"
    assert json.loads(sealed_files.read_file(path))["packet"] == packet.model_dump(mode="json")


def test_damaged_compressed_day(data: Path) -> None:
    closed_days.seal_closed_days(data, first_open_day=OPEN_DAY)
    plain = data / SNAPSHOTS / "2026-12-15.jsonl"
    sealed = plain.with_name(f"{plain.name}.xz")
    whole = sealed.read_bytes()
    sealed.write_bytes(whole[:-20])
    with pytest.raises(ValueError, match="is damaged"):  # a new file here would hide what is left of it
        arc.run_archive(data, now_ms=NOW - 5 * DAY, client=None)
    assert not plain.exists() and sealed.read_bytes() == whole[:-20]
    plain.write_bytes(lzma.decompress(whole))  # next to a whole plain file it is written again
    assert closed_days.seal_closed_days(data, first_open_day=OPEN_DAY) == {"files": 1, "errors": []}
    assert lzma.decompress(sealed.read_bytes()) == lzma.decompress(whole) and not plain.exists()


def test_runbook_command_prepares_a_rollback_to_a_build_without_compression(tmp_path: Path) -> None:
    fund = Fund(tmp_path)
    for _hour in range(24 * 36):
        fund.tick(TARGET)
    before, days = _history(tmp_path), sorted(p.name for p in (tmp_path / SNAPSHOTS).iterdir())
    assert len(days) == 37
    closed_days.seal_closed_days(tmp_path, first_open_day=arc._utc_day(fund.prev_ms - 3 * DAY))
    sealed = _names(tmp_path)

    runbook = (ROOT / "docs/wiki/Operations-Crons-and-Runbook.md").read_text(encoding="utf-8")
    [command] = re.findall(r"python - <<'PY'\n(.*?)\nPY\n", runbook, flags=re.S)
    assert command.count("/app/data/paper") == 1
    for _again in range(2):
        done = subprocess.run(
            [sys.executable, "-"], input=command.replace("/app/data/paper", str(tmp_path)), text=True, check=False,
            env={**os.environ, "PYTHONPATH": str(ROOT / "src")},  # CI runs without the package installed
        )
        assert done.returncode == 0
    plain = {n for n in _names(tmp_path) if n.endswith(".jsonl")}
    assert plain == {f"{SNAPSHOTS}/{day}" for day in days[-31:]}  # as far back as any build reads
    assert {n: (tmp_path / n).read_bytes() for n in plain} == {n: before[n] for n in plain}

    closed_days.seal_closed_days(tmp_path, first_open_day=arc._utc_day(fund.prev_ms - 3 * DAY))  # the new build is back
    assert _names(tmp_path) == sealed and _history(tmp_path) == before


def test_full_disk_keeps_the_plain_files_and_fails_the_job(data: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from scripts.analytics import run_hl_allocation_archive as cli

    names = _names(data)

    def _full(_path: Path, _raw: bytes) -> int:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(Path, "write_bytes", _full)
    monkeypatch.setattr(cli, "default_now_ms", lambda: NOW)
    with pytest.raises(cli.typer.Exit):
        cli.main(data_root=data, offline=True)
    summary = json.loads((data / arc.ARCHIVE_DIR / "latest.json").read_text())
    assert summary["snapshot_errors"] == {}  # the compression alone fails the job
    assert summary["sealed"]["files"] == 0 and len(summary["sealed"]["errors"]) == 6
    assert _names(data) == names  # every plain file, and no half-written one next to it


def test_files_are_replaced_under_the_lock_the_backup_takes(data: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[str] = []

    def _probe(path: Path) -> None:
        fd = os.open(path.parent, os.O_RDONLY)
        try:
            with pytest.raises(BlockingIOError):
                fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
        finally:
            os.close(fd)
        seen.append(path.name)

    monkeypatch.setattr(closed_days, "seal_file", _probe)
    closed_days.seal_closed_days(data, first_open_day=OPEN_DAY)
    assert len(seen) == 6
