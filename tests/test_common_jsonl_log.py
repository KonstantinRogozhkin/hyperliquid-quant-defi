"""Bounded, flock-protected JSONL logs (``hl_quant.common.jsonl_log``) and the audit logs built on them."""

from __future__ import annotations

import json
import multiprocessing as mp
from pathlib import Path

import pytest

from hl_quant import hl_testnet_executor as ex
from hl_quant.common import jsonl_log as jl
from hl_quant.common.jsonl_log import (
    append_jsonl,
    env_mb_bytes,
    iter_jsonl_reverse,
    jsonl_generations,
    jsonl_lock,
    read_jsonl_tail,
)
from hl_quant.hl_gate_counterfactual import (
    append_signal_audit_record,
    append_signal_audit_records,
    load_signal_audit_records,
)


def _gen(path: Path, n: int) -> Path:
    return path.with_name(f"{path.name}.{n}")


def _all_lines(path: Path) -> list[str]:
    out: list[str] = []
    for gen in reversed(jsonl_generations(path)):  # oldest generation first
        out.extend(gen.read_text(encoding="utf-8").splitlines())
    return out


# --------------------------------------------------------------------------- rotation


def test_rotation_at_threshold_keeps_newest_in_live_file(tmp_path: Path) -> None:
    log = tmp_path / "a.jsonl"
    line_len = len(json.dumps({"i": 1000, "pad": "x" * 80}, default=str)) + 1
    max_bytes = line_len * 10  # exactly ten records fit
    for i in range(10):
        append_jsonl(log, [{"i": 1000 + i, "pad": "x" * 80}], max_bytes=max_bytes, keep=2)
    assert log.stat().st_size == max_bytes  # at the cap, not past it: no rotation yet
    assert not _gen(log, 1).exists()

    append_jsonl(log, [{"i": 1010, "pad": "x" * 80}], max_bytes=max_bytes, keep=2)
    assert _gen(log, 1).stat().st_size == max_bytes  # the full file moved to .1
    assert [json.loads(x)["i"] for x in log.read_text().splitlines()] == [1010]  # newest stays live

    for i in range(11, 40):
        append_jsonl(log, [{"i": 1000 + i, "pad": "x" * 80}], max_bytes=max_bytes, keep=2)
    assert not _gen(log, 3).exists()  # keep=2 -> live + .1 + .2 only
    for gen in jsonl_generations(log):
        assert gen.stat().st_size <= max_bytes
    kept = [json.loads(x)["i"] for x in _all_lines(log)]
    assert kept == list(range(1040 - len(kept), 1040))  # contiguous newest records, oldest dropped
    assert len(kept) == 30


def test_rotation_disabled_and_oversized_batch(tmp_path: Path) -> None:
    log = tmp_path / "a.jsonl"
    for i in range(50):
        append_jsonl(log, [{"i": i}], max_bytes=0)
    assert not _gen(log, 1).exists() and len(log.read_text().splitlines()) == 50

    small = tmp_path / "b.jsonl"
    assert append_jsonl(small, [{"i": i} for i in range(20)], max_bytes=16, keep=1) == 20
    assert len(small.read_text().splitlines()) == 20  # one batch is never split across files
    append_jsonl(small, [{"i": 99}], max_bytes=16, keep=1)
    assert len(_gen(small, 1).read_text().splitlines()) == 20


def test_append_accepts_preserialised_lines_and_rejects_multiline(tmp_path: Path) -> None:
    log = tmp_path / "a.jsonl"
    append_jsonl(log, ['{"b":1,"a":2}\n', {"c": 3}], max_bytes=1_000)
    assert log.read_text() == '{"b":1,"a":2}\n{"c": 3}\n'
    with pytest.raises(ValueError):
        append_jsonl(log, ['{"a":\n1}'], max_bytes=1_000)
    assert append_jsonl(log, [], max_bytes=1_000) == 0


# --------------------------------------------------------------------------- tail reading


def test_tail_reads_across_rotation_boundary(tmp_path: Path) -> None:
    log = tmp_path / "a.jsonl"
    for i in range(25):
        append_jsonl(log, [{"i": i}], max_bytes=100, keep=5)
    assert len(jsonl_generations(log)) >= 3

    assert [r["i"] for r in read_jsonl_tail(log, max_lines=12)] == list(range(13, 25))
    assert [r["i"] for r in read_jsonl_tail(log)] == list(range(25))  # every retained record
    assert [r["i"] for r in read_jsonl_tail(log, include_rotated=False)] == [
        json.loads(x)["i"] for x in log.read_text().splitlines()
    ]
    assert [r["i"] for r in iter_jsonl_reverse(log)] == list(range(24, -1, -1))


def test_tail_byte_budget_drops_cut_line_and_skips_garbage(tmp_path: Path) -> None:
    log = tmp_path / "a.jsonl"
    log.write_text('{"i": 0}\nnot json\n[1, 2]\n\n{"i": 1}\n{"i": 2}\n{"i": 3, "torn', encoding="utf-8")
    assert [r["i"] for r in read_jsonl_tail(log)] == [0, 1, 2]
    # 26 bytes from EOF reach into the middle of '{"i": 1}': that cut line must not be half-parsed.
    assert [r["i"] for r in read_jsonl_tail(log, max_bytes=26)] == [2]
    assert read_jsonl_tail(tmp_path / "missing.jsonl") == []
    assert list(iter_jsonl_reverse(None)) == []


def test_tail_handles_lines_longer_than_a_read_block(tmp_path: Path) -> None:
    log = tmp_path / "a.jsonl"
    big = "y" * (3 * 64 * 1024 + 17)
    append_jsonl(log, [{"i": 0, "big": big}, {"i": 1}, {"i": 2, "big": big}], max_bytes=0)
    recs = read_jsonl_tail(log)
    assert [r["i"] for r in recs] == [0, 1, 2] and recs[2]["big"] == big


# --------------------------------------------------------------------------- concurrency


def _writer(path: str, writer_id: int, n: int, max_bytes: int) -> None:
    pad = "z" * (200 + 37 * writer_id)
    for seq in range(n):
        append_jsonl(path, [{"w": writer_id, "seq": seq, "pad": pad}], max_bytes=max_bytes, keep=50)


def test_concurrent_append_from_two_processes_never_tears_lines(tmp_path: Path) -> None:
    log = tmp_path / "shared.jsonl"
    n = 400
    ctx = mp.get_context("spawn")
    procs = [ctx.Process(target=_writer, args=(str(log), w, n, 60_000)) for w in (1, 2)]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=120)
        assert p.exitcode == 0

    lines = _all_lines(log)
    assert len(jsonl_generations(log)) > 2  # rotation happened while both were writing
    assert len(lines) == 2 * n
    seqs: dict[int, list[int]] = {1: [], 2: []}
    for line in lines:
        rec = json.loads(line)  # a torn or interleaved line would fail to parse
        assert rec["pad"] == "z" * (200 + 37 * rec["w"])
        seqs[rec["w"]].append(rec["seq"])
    assert seqs[1] == list(range(n)) and seqs[2] == list(range(n))  # nothing lost, order kept


def _signal_writer(path: str, n: int) -> None:
    for i in range(n):
        append_signal_audit_record(path, _signal(i))


def test_concurrent_counterfactual_appends_dedupe_across_processes(tmp_path: Path) -> None:
    log = tmp_path / "signals.jsonl"
    ctx = mp.get_context("spawn")
    procs = [ctx.Process(target=_signal_writer, args=(str(log), 60)) for _ in range(2)]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=120)
        assert p.exitcode == 0
    uids = [json.loads(x)["signal_uid"] for x in log.read_text().splitlines()]
    assert len(uids) == 60 and len(set(uids)) == 60


def test_jsonl_lock_is_reentrant_within_a_thread(tmp_path: Path) -> None:
    log = tmp_path / "a.jsonl"
    with jsonl_lock(log):
        with jsonl_lock(log):
            append_jsonl(log, [{"i": 1}], max_bytes=0)
        append_jsonl(log, [{"i": 2}], max_bytes=0)
    assert [r["i"] for r in read_jsonl_tail(log)] == [1, 2]
    assert (tmp_path / "a.jsonl.lock").is_file()


# --------------------------------------------------------------------------- policies / env


def test_env_mb_bytes_and_policy_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HL_X_MAX_MB", raising=False)
    assert env_mb_bytes("HL_X_MAX_MB", 2) == 2 * 1024 * 1024
    for bad in ("abc", "-1", "nan", "inf"):
        monkeypatch.setenv("HL_X_MAX_MB", bad)
        assert env_mb_bytes("HL_X_MAX_MB", 2) == 2 * 1024 * 1024
    monkeypatch.setenv("HL_X_MAX_MB", "0.5")
    assert env_mb_bytes("HL_X_MAX_MB", 2) == 512 * 1024
    monkeypatch.setenv("HL_X_MAX_MB", "0")
    assert env_mb_bytes("HL_X_MAX_MB", 2) == 0

    for env in ("HL_EXECUTOR_AUDIT_MAX_MB", "HL_MM_AUDIT_MAX_MB", "HL_GATE_SIGNAL_AUDIT_MAX_MB", "HL_AUDIT_OID_SCAN_MB", "HL_GATE_SIGNAL_DEDUPE_MB"):
        monkeypatch.delenv(env, raising=False)
    assert jl.EXECUTOR_AUDIT_LOG.max_bytes() == 64 * 1024 * 1024 and jl.EXECUTOR_AUDIT_LOG.fsync
    assert jl.MM_AUDIT_LOG.max_bytes() == 32 * 1024 * 1024
    assert jl.MM_AUDIT_LOG.scan_bytes() == 16 * 1024 * 1024
    assert jl.GATE_SIGNAL_AUDIT_LOG.max_bytes() == 64 * 1024 * 1024
    assert jl.GATE_SIGNAL_AUDIT_LOG.scan_bytes() == 8 * 1024 * 1024
    assert jl.EXECUTOR_AUDIT_LOG.scan_bytes() is None
    monkeypatch.setenv("HL_AUDIT_OID_SCAN_MB", "0")
    assert jl.MM_AUDIT_LOG.scan_bytes() is None  # 0 -> whole retained history


# --------------------------------------------------------------------------- counterfactual dedupe


def _signal(i: int, *, passed: bool = True) -> dict[str, object]:
    return {
        "sleeve": "carry",
        "symbol": f"C{i}",
        "direction": "long",
        "ts_ms": 1_797_000_000_000 + i * 1000,
        "passed": passed,
        "rejected_by": [] if passed else ["edge"],
    }


def test_counterfactual_dedupe_holds_within_horizon_across_rotation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    log = tmp_path / "signals.jsonl"
    monkeypatch.setenv("HL_GATE_SIGNAL_AUDIT_MAX_MB", str(4096 / (1024 * 1024)))  # rotate every ~4 KiB
    assert append_signal_audit_records(log, [_signal(i) for i in range(60)]) == 60
    for i in range(60, 120):
        assert append_signal_audit_record(log, _signal(i)) is True
    assert _gen(log, 1).exists()  # history now spans rotated generations

    # Every record inside the (default 8 MiB) horizon is a duplicate, whichever generation holds it.
    assert append_signal_audit_record(log, _signal(119, passed=False)) is False
    oldest_retained = read_jsonl_tail(log, max_lines=1_000)[0]
    first_i = int(str(oldest_retained["symbol"])[1:])
    assert append_signal_audit_record(log, _signal(first_i)) is False
    assert append_signal_audit_records(log, [_signal(i) for i in range(first_i, 120)] + [_signal(500)]) == 1

    uids = [r["signal_uid"] for r in read_jsonl_tail(log)]
    assert len(uids) == len(set(uids))
    loaded = load_signal_audit_records(log)
    assert [r.symbol for r in loaded][-1] == "C500"
    assert len(loaded) == len(uids)


def test_counterfactual_dedupe_horizon_is_bounded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    log = tmp_path / "signals.jsonl"
    monkeypatch.setenv("HL_GATE_SIGNAL_AUDIT_MAX_MB", "0")
    monkeypatch.setenv("HL_GATE_SIGNAL_DEDUPE_MB", str(2048 / (1024 * 1024)))  # ~2 KiB horizon
    append_signal_audit_records(log, [_signal(i) for i in range(200)])
    assert append_signal_audit_record(log, _signal(199)) is False  # inside the horizon
    assert append_signal_audit_record(log, _signal(0)) is True  # far outside it: scan stays bounded


# --------------------------------------------------------------------------- executor readers


def test_executor_audit_write_is_bounded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    log = tmp_path / "hl_testnet_audit.jsonl"
    monkeypatch.setenv("HL_EXECUTOR_AUDIT_MAX_MB", str(1024 / (1024 * 1024)))
    for i in range(30):
        jl.EXECUTOR_AUDIT_LOG.append(log, [{"ts_ms": i, "status": "ok", "pad": "p" * 100}])
    assert _gen(log, 1).exists() and not _gen(log, 3).exists()
    assert log.stat().st_size <= 1024
    assert read_jsonl_tail(log, max_lines=1)[0]["ts_ms"] == 29


def test_logged_order_coins_window_spans_rotation_and_stops_at_cutoff(tmp_path: Path) -> None:
    log = tmp_path / "mm_audit.jsonl"
    now = 1_797_000_000_000
    hour = 3_600_000
    recs = [{"ts_ms": now - 30 * hour, "mode": "ws_bulk", "coin": "ANCIENT", "oid": 1}]
    recs += [{"ts_ms": now - 5 * hour + i, "mode": "ws_bulk", "coin": f"C{i}", "oid": 10 + i} for i in range(20)]
    recs += [{"ts_ms": now - hour, "mode": "dry_run", "coin": "DRY", "oid": 99}]
    for rec in recs:
        append_jsonl(log, [rec], max_bytes=300, keep=20)
    assert len(jsonl_generations(log)) > 3

    got = ex.load_logged_order_coins(log, min_ts_ms=now - 6 * hour)
    assert got == {f"C{i}" for i in range(20)}
    assert ex.load_logged_order_coins(log, max_age_ms=None, now_ms=now) == {"ANCIENT"} | got
    assert ex.load_logged_order_oids(log) == {1} | {10 + i for i in range(20)}


def test_logged_order_coins_slack_tolerates_out_of_order_ts(tmp_path: Path) -> None:
    log = tmp_path / "mm_audit.jsonl"
    now = 1_797_000_000_000
    cutoff = now - 6 * 3_600_000
    rows = [
        {"ts_ms": cutoff + 60_000, "mode": "rest_live", "coin": "EARLY_IN_WINDOW"},
        {"ts_ms": cutoff - 60_000, "mode": "rest_live", "coin": "LATE_WRITER_OUTSIDE"},  # within slack
        {"ts_ms": cutoff + 120_000, "mode": "rest_live", "coin": "IN_WINDOW"},
    ]
    append_jsonl(log, rows, max_bytes=0)
    assert ex.load_logged_order_coins(log, min_ts_ms=cutoff) == {"EARLY_IN_WINDOW", "IN_WINDOW"}


def test_logged_order_oids_honour_scan_budget(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    log = tmp_path / "mm_audit.jsonl"
    append_jsonl(log, [{"ts_ms": i, "mode": "ws_bulk", "coin": "BTC", "oid": 1000 + i} for i in range(400)], max_bytes=0)
    assert len(ex.load_logged_order_oids(log)) == 400  # default 16 MiB covers it all
    monkeypatch.setenv("HL_AUDIT_OID_SCAN_MB", str(1024 / (1024 * 1024)))
    newest = ex.load_logged_order_oids(log)
    assert 1399 in newest and 1000 not in newest and 0 < len(newest) < 400


def _cycle(ts: int, *, flatten: bool) -> dict[str, object]:
    if flatten:
        return {
            "ts_ms": ts,
            "status": "kill_switch_triggered",
            "derisk_mode": "flatten",
            "violations": ["drawdown_limit: 12% > 10%"],
            "placed_count": 0,
        }
    return {"ts_ms": ts, "status": "ok", "violations": [], "placed_count": 3}


def test_reanchor_streak_start_found_across_rotation(tmp_path: Path) -> None:
    log = tmp_path / "hl_testnet_audit.jsonl"
    hwm = tmp_path / "hl_testnet_hwm.json"
    ex.save_high_water_mark(hwm, 1000.0, net_external_flow_usd=1000.0)
    hour = 3_600_000
    t0 = 1_797_000_000_000
    append_jsonl(log, [_cycle(t0 - hour, flatten=False)], max_bytes=0)
    # A 5h flatten streak whose start sits in a rotated generation.
    for k in range(11):
        append_jsonl(log, [_cycle(t0 + k * 30 * 60_000, flatten=True)], max_bytes=400, keep=20)
        if k == 0:
            append_jsonl(log, [{"ts_ms": t0, "event": "spot_to_perp_collateral_transfer"}], max_bytes=400, keep=20)
    assert len(jsonl_generations(log)) > 3

    # 3.5h after the streak start: no re-anchor yet. At 4h it re-anchors, which needs the streak start
    # from the oldest generation (the newest generations alone would make the streak look younger).
    new_hwm, did = ex.reanchor_hwm_after_flatten(
        hwm, log, stored_hwm=1000.0, oracle_equity_usd=800.0, gross_notional_usd=0.0,
        now_ms=t0 + int(3.5 * hour), persist=False,
    )
    assert (new_hwm, did) == (1000.0, False)
    new_hwm, did = ex.reanchor_hwm_after_flatten(
        hwm, log, stored_hwm=1000.0, oracle_equity_usd=800.0, gross_notional_usd=0.0,
        now_ms=t0 + 4 * hour, persist=False,
    )
    assert did is True and new_hwm == pytest.approx(800.0)

    # A trailing non-flatten cycle ends the streak: the scan stops there and nothing re-anchors.
    append_jsonl(log, [_cycle(t0 + 6 * hour, flatten=False)], max_bytes=400, keep=20)
    assert ex.reanchor_hwm_after_flatten(
        hwm, log, stored_hwm=1000.0, oracle_equity_usd=800.0, gross_notional_usd=0.0,
        now_ms=t0 + 9 * hour, persist=False,
    ) == (1000.0, False)
