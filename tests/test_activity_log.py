"""Regression tests for the unified Activity Log (`/api/v1/activity`) and the scheduler runs ledger."""

from __future__ import annotations

import fcntl
import json
import os
from pathlib import Path
import threading
import time

from fastapi.testclient import TestClient
import pandas as pd

from hl_quant.api.app import _tail_jsonl_lines, create_app
from hl_quant.domain.strategy_registry import STRATEGY_REGISTRY
from hl_quant.hl_activity_log import MAX_LIMIT, MM_AUDIT_FILE, MM_LIVE_AUDIT_FILE, build_activity_log_payload
from hl_quant.scheduler import WorkerScheduler, build_job_specs

T0 = 1_796_400_000_000  # 2026-12-04 UTC


def _tail(path: Path, n: int) -> list[str]:
    return _tail_jsonl_lines(path, max_lines=n)


def _write_jsonl(path: Path, rows: list[object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(r if isinstance(r, str) else json.dumps(r) for r in rows) + "\n", encoding="utf-8")


def _seed(root: Path) -> None:
    _write_jsonl(
        root / "hl_testnet_audit.jsonl",
        [
            {"ts_ms": T0 + 1_000, "mode": "testnet_live", "status": "ok", "placed_count": 3, "cancelled_count": 1, "total_notional_usd": 120.0},
            {"ts_ms": T0 + 2_000, "mode": "testnet_live", "status": "ok", "placed_count": 0, "cancelled_count": 0},
            {"ts_ms": T0 + 3_000, "mode": "testnet_live", "status": "ok", "placed_count": 1, "thin_book_blocked_coins": ["kPEPE", "WIF"]},
            {"ts_ms": T0 + 4_000, "mode": "testnet_live", "status": "order_rejected", "rejected_count": 3, "rejection_reasons": {"insufficient_margin": 3}},
            {"ts_ms": T0 + 5_000, "mode": "testnet_live", "status": "kill_switch_triggered", "derisk_mode": "flatten", "violations": [{"code": "max_drawdown"}], "cancelled_count": 6},
            {"ts_ms": T0 + 6_000, "mode": "dry_run", "status": "ok", "placed_count": 2},
            {"ts_ms": T0 + 6_500, "mode": "testnet_live", "status": "ok", "placed_count": 1, "rejected_count": 1},
            "{not json",
        ],
    )
    _write_jsonl(
        root / "hl_mm_testnet" / "mm_audit.jsonl",
        [
            {"ts_ms": T0 + 1_500, "mode": "rest_live", "coin": "ETH", "status": "resting",
             "order": {"coin": "ETH", "side": "buy", "limit_px": 3700.5, "sz": 0.01, "reduce_only": False}},
            {"ts_ms": T0 + 1_600, "mode": "rest_live", "coin": "ETH",
             "status": "error:Cannot modify order for 0x1234567890abcdef1234567890abcdef12345678"},
            {"ts_ms": T0 + 1_700, "mode": "rest_live", "coin": "BTC", "status": "ambiguous_exception:TimeoutError"},
            {"ts_ms": T0 + 1_800, "mode": "rest_live", "coin": "BTC", "status": "invalid_response"},
        ],
    )
    (root / "circuit_breaker.json").write_text(
        json.dumps({"tripped": True, "severity": "halted", "manual_ack_required": True, "reasons": [{"code": "dd_breach"}], "tripped_at_ms": T0 + 7_000, "evaluated_at_ms": T0 + 9_000}),
        encoding="utf-8",
    )
    _write_jsonl(
        root / "hl_worker_runs.jsonl",
        [
            {"ts_ms": T0 + 8_000, "job": "autopilot", "state": "ok", "exit_code": 0, "duration_s": 4.2, "attempts": 1, "last_error": None},
            {"ts_ms": T0 + 8_500, "job": "onchain_events", "state": "failed", "exit_code": 1, "duration_s": 30.0, "attempts": 2,
             "last_error": "boom 0x" + "ab" * 32},
        ],
    )
    (root / "hl_cross_dex_paper").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [
            {"ts_ms": T0 + 500, "action": "OPEN", "coin": "HYPE", "leg_notional_usd": 5000.0, "final_net_pnl_usd": -3.9},
            {"ts_ms": T0 + 10_000, "action": "CLOSE", "coin": "HYPE", "leg_notional_usd": 5000.0, "final_net_pnl_usd": 18.4},
        ]
    ).to_parquet(root / "hl_cross_dex_paper" / "trades.parquet")


def _by_ts(payload: dict) -> dict[int, dict]:
    return {e["ts_ms"]: e for e in payload["events"]}


def test_activity_log_merges_sources_newest_first_with_levels(tmp_path: Path) -> None:
    _seed(tmp_path)
    payload = build_activity_log_payload(
        tmp_path, tail_fn=_tail, build_info={"sha": "abc1234", "built_at": "2026-12-04T00:00:00Z"}, now_ms=T0 + 20_000
    )
    ts = [e["ts_ms"] for e in payload["events"]]
    assert ts == sorted(ts, reverse=True)
    ev = _by_ts(payload)

    assert ev[T0 + 1_000]["level"] == "success" and ev[T0 + 1_000]["category"] == "execution"
    assert ev[T0 + 1_000]["mode"] == "testnet" and ev[T0 + 1_000]["strategy_id"] == "testnet_alo"
    assert ev[T0 + 2_000]["level"] == "info"
    assert ev[T0 + 3_000]["level"] == "warn"
    assert ev[T0 + 3_000]["context"]["thin_book_blocked_coins"] == ["kPEPE", "WIF"]
    assert ev[T0 + 4_000]["level"] == "error"
    assert ev[T0 + 5_000]["level"] == "error"
    assert ev[T0 + 5_000]["context"]["violations"] == ["max_drawdown"]
    assert ev[T0 + 6_000]["mode"] == "dry_run"

    cb = ev[T0 + 7_000]
    assert (cb["category"], cb["level"]) == ("risk", "error")
    assert cb["context"]["manual_ack_required"] is True

    assert ev[T0 + 8_000]["category"] == "scheduler" and ev[T0 + 8_000]["level"] == "success"
    assert ev[T0 + 8_000]["strategy_id"] == "autopilot"
    assert ev[T0 + 8_500]["level"] == "error"

    mm_ok = ev[T0 + 1_500]
    assert (mm_ok["category"], mm_ok["level"]) == ("mm", "success")
    assert "px 3700.5" in mm_ok["detail_en"] and "sz 0.01" in mm_ok["detail_en"]
    assert (mm_ok["context"]["side"], mm_ok["context"]["limit_px"], mm_ok["context"]["sz"]) == ("buy", 3700.5, 0.01)
    mm_err = ev[T0 + 1_600]
    assert mm_err["level"] == "error" and mm_err["title_en"] == "MM order error: ETH"
    assert mm_err["context"]["error"].startswith("Cannot modify order for 0x")

    assert ev[T0 + 1_700]["level"] == "warn" and ev[T0 + 1_700]["title_en"] == "MM order ambiguous_exception: BTC"
    assert ev[T0 + 1_800]["level"] == "warn"

    partial = ev[T0 + 6_500]
    assert partial["level"] == "warn" and partial["title_en"] == "Executor cycle with rejections"

    assert ev[T0 + 10_000]["category"] == "trade" and ev[T0 + 10_000]["level"] == "success"
    assert ev[T0 + 500]["level"] == "info"
    assert any(e["category"] == "deploy" for e in payload["events"])

    assert payload["counts"]["level"]["error"] == 5
    assert payload["counts"]["level"]["warn"] == 4
    # Trades (ledger id ``cross_dex``) and jobs share one canonical sleeve id.
    assert ev[T0 + 10_000]["strategy_id"] == "cross_dex_paper"
    assert payload["circuit_breaker"] == {
        "tripped": True, "severity": "halted", "manual_ack_required": True, "reasons": ["dd_breach"],
        "tripped_at_ms": T0 + 7_000, "evaluated_at_ms": T0 + 9_000,
    }
    assert {s["category"] for s in payload["sources"]} >= {"execution", "risk", "scheduler", "trade", "deploy"}
    assert all(s["ok"] for s in payload["sources"])
    for e in payload["events"]:
        assert {"id", "ts_ms", "observed_at_utc", "level", "category", "mode", "title_en", "title_ru", "source", "context"} <= set(e)


def test_activity_log_limit_truncates_and_ids_are_unique(tmp_path: Path) -> None:
    _seed(tmp_path)
    payload = build_activity_log_payload(tmp_path, tail_fn=_tail, limit=3)
    assert len(payload["events"]) == 3
    assert payload["truncated"] is True and payload["total_available"] > 3
    full = build_activity_log_payload(tmp_path, tail_fn=_tail, limit=10_000)
    assert full["limit"] == MAX_LIMIT
    ids = [e["id"] for e in full["events"]]
    assert len(ids) == len(set(ids))


def test_activity_log_ids_stay_stable_when_the_tail_window_slides(tmp_path: Path) -> None:
    audit = tmp_path / "hl_testnet_audit.jsonl"
    _write_jsonl(audit, [{"ts_ms": T0 + i, "status": "ok", "placed_count": i} for i in range(1, 5)])

    def short_tail(path: Path, n: int) -> list[str]:
        return _tail(path, 3)

    before = {e["ts_ms"]: e["id"] for e in build_activity_log_payload(tmp_path, tail_fn=short_tail)["events"]}
    with audit.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"ts_ms": T0 + 5, "status": "ok", "placed_count": 5}) + "\n")
    after = {e["ts_ms"]: e["id"] for e in build_activity_log_payload(tmp_path, tail_fn=short_tail)["events"]}
    shared = set(before) & set(after)
    assert shared == {T0 + 3, T0 + 4}
    assert all(before[ts] == after[ts] for ts in shared)


def test_activity_log_breaker_state_survives_history_truncation(tmp_path: Path) -> None:
    _seed(tmp_path)
    payload = build_activity_log_payload(tmp_path, tail_fn=_tail, limit=1)
    assert all(e["source"] != "circuit_breaker.json" for e in payload["events"])
    assert payload["circuit_breaker"]["tripped"] is True


def test_activity_log_isolates_a_broken_source(tmp_path: Path) -> None:
    _seed(tmp_path)
    (tmp_path / "hl_cross_dex_paper" / "trades.parquet").write_bytes(b"not a parquet file")

    def flaky_tail(path: Path, n: int) -> list[str]:
        if path.name == "hl_testnet_audit.jsonl":
            raise RuntimeError("disk gone")
        return _tail(path, n)

    payload = build_activity_log_payload(tmp_path, tail_fn=flaky_tail)
    src = {s["category"]: s for s in payload["sources"]}
    assert src["execution"]["ok"] is False and src["execution"]["events"] == 0
    assert src["scheduler"]["events"] == 2
    assert any(e["category"] == "risk" for e in payload["events"])


def test_activity_log_reads_the_live_mm_sub_account_audit(tmp_path: Path) -> None:
    # The scheduled live MM (``mm_testnet_live``) writes ``hl_mm_testnet_live/mm_audit.jsonl``; before this
    # the feed only read the shared-address ``hl_mm_testnet/`` log, so live MM orders never appeared.
    _write_jsonl(
        tmp_path / MM_LIVE_AUDIT_FILE,
        [
            {"ts_ms": T0 + 2_500, "mode": "ws_live", "coin": "BTC", "status": "resting",
             "order": {"coin": "BTC", "side": "sell", "limit_px": 101_000.0, "sz": 0.001, "reduce_only": False}},
            {"ts_ms": T0 + 2_600, "mode": "ws_live", "coin": "ETH", "status": "error:Order has invalid size"},
        ],
    )
    payload = build_activity_log_payload(tmp_path, tail_fn=_tail)
    ev = _by_ts(payload)
    live_ok, live_err = ev[T0 + 2_500], ev[T0 + 2_600]
    assert (live_ok["category"], live_ok["level"], live_ok["mode"]) == ("mm", "success", "testnet")
    assert live_ok["source"] == MM_LIVE_AUDIT_FILE and live_ok["strategy_id"] == "mm_as"
    assert live_ok["context"]["side"] == "sell" and live_ok["title_en"] == "MM order resting: BTC"
    assert live_err["level"] == "error" and live_err["context"]["error"] == "Order has invalid size"
    by_source = {s["source"]: s for s in payload["sources"]}
    assert by_source[MM_LIVE_AUDIT_FILE] == {"source": MM_LIVE_AUDIT_FILE, "category": "mm", "ok": True, "events": 2}
    assert by_source[MM_AUDIT_FILE]["events"] == 0  # the shared-address log is absent, not an error


def test_activity_log_falls_back_to_worker_status_without_runs_ledger(tmp_path: Path) -> None:
    (tmp_path / "hl_worker_status.json").write_text(
        json.dumps({"jobs": [{"name": "testnet_executor", "state": "failed", "last_finished_at_utc": "2026-12-04 10:00:05 UTC", "last_exit_code": 1, "last_error": "rc=1"}]}),
        encoding="utf-8",
    )
    payload = build_activity_log_payload(tmp_path, tail_fn=_tail)
    [ev] = payload["events"]
    assert ev["source"] == "hl_worker_status.json"
    assert ev["level"] == "error" and ev["strategy_id"] == "testnet_alo"
    assert ev["observed_at_utc"] == "2026-12-04 10:00:05 UTC"


def test_activity_api_returns_sanitized_feed_and_clamps_limit(tmp_path: Path) -> None:
    _seed(tmp_path)
    client = TestClient(create_app(data_root=tmp_path, build_sha="abc1234", built_at="2026-12-04T00:00:00Z"))
    resp = client.get("/api/v1/activity", params={"limit": 5})
    assert resp.status_code == 200
    assert resp.headers["cache-control"] == "no-store"
    body = resp.json()
    assert len(body["events"]) == 5 and body["limit"] == 5

    big = client.get("/api/v1/activity", params={"limit": 999_999}).json()
    assert big["limit"] == MAX_LIMIT
    failed = next(e for e in big["events"] if e["context"].get("job") == "onchain_events")
    assert "ab" * 32 not in json.dumps(failed)  # 64-hex secrets in error text are redacted
    mm_err = next(e for e in big["events"] if e["category"] == "mm" and e["level"] == "error")
    addr = "0x1234567890abcdef1234567890abcdef12345678"
    assert addr not in json.dumps(mm_err)  # EVM address masked in title/detail *and* context.error
    assert "Cannot modify order for 0x" in mm_err["detail_en"]

    empty = TestClient(create_app(data_root=tmp_path / "missing")).get("/api/v1/activity")
    assert empty.status_code == 200
    assert [e["category"] for e in empty.json()["events"]] in ([], ["deploy"])


def test_worker_appends_one_run_record_per_finished_job(tmp_path: Path) -> None:
    def runner(cmd: list[str], _env: dict[str, str], _timeout: int) -> int:
        return 1 if Path(cmd[1]).name == "run_hl_onchain_event_tick.py" else 0

    sched = WorkerScheduler(data_dir=tmp_path, telegram_enabled=False, runner=runner, readonly_retries=0)
    jobs = {j.name: j for j in sched.jobs}
    assert sched.run_job(jobs["frontier_persistence"]) == 0
    assert sched.run_job(jobs["onchain_events"]) == 1

    lines = (tmp_path / "paper" / "hl_worker_runs.jsonl").read_text(encoding="utf-8").splitlines()
    recs = [json.loads(ln) for ln in lines]
    assert [(r["job"], r["state"], r["exit_code"]) for r in recs] == [
        ("frontier_persistence", "ok", 0),
        ("onchain_events", "failed", 1),
    ]
    assert all(r["ts_ms"] > 0 and r["attempts"] == 1 for r in recs)
    assert recs[1]["last_error"] == "exit_code=1"


def test_worker_runs_ledger_is_size_bounded(tmp_path: Path, monkeypatch) -> None:
    sched = WorkerScheduler(data_dir=tmp_path, telegram_enabled=False, runner=lambda *_a: 0)
    monkeypatch.setattr(WorkerScheduler, "RUNS_LOG_MAX_BYTES", 2_000)
    monkeypatch.setattr(WorkerScheduler, "RUNS_LOG_KEEP_LINES", 10)
    for i in range(60):
        sched._append_run_record({"ts_ms": T0 + i, "job": f"job_{i}", "state": "ok"})
    lines = [ln for ln in sched.runs_log_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert 10 <= len(lines) < 60  # rotated at least once
    assert sched.runs_log_path.stat().st_size <= 2_000 + 100  # never far past the cap
    assert json.loads(lines[-1])["job"] == "job_59"
    assert not list(sched.runs_log_path.parent.glob(".hl_worker_runs.*.tmp"))


def test_worker_runs_ledger_is_serialized_by_a_cross_process_file_lock(tmp_path: Path) -> None:
    sched = WorkerScheduler(data_dir=tmp_path, telegram_enabled=False, runner=lambda *_a: 0)
    sched.runs_log_lock_path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(sched.runs_log_lock_path, os.O_RDWR | os.O_CREAT, 0o644)
    fcntl.flock(fd, fcntl.LOCK_EX)  # another process mid-rotation
    try:
        t = threading.Thread(target=sched._append_run_record, args=({"ts_ms": T0, "job": "blocked", "state": "ok"},))
        t.start()
        time.sleep(0.06)
        assert t.is_alive(), "append must wait for the shared ledger lock"
        assert not sched.runs_log_path.exists()
    finally:
        os.close(fd)
    t.join(timeout=5)
    assert not t.is_alive()
    assert json.loads(sched.runs_log_path.read_text(encoding="utf-8").strip())["job"] == "blocked"


def test_a_job_named_after_a_book_belongs_to_that_book(tmp_path: Path) -> None:
    books = {job.name: spec.id for job in build_job_specs() if (spec := STRATEGY_REGISTRY.resolve(job.name))}
    shadow = {spec.id for spec in STRATEGY_REGISTRY if spec.experimental and spec.engine == "mm"} - {"mm_as"}
    assert shadow <= set(books.values()) and len(shadow) == 6
    names = [*books, "onchain_events"]
    _write_jsonl(
        tmp_path / "hl_worker_runs.jsonl",
        [{"ts_ms": T0 + i, "job": name, "state": "ok", "exit_code": 0} for i, name in enumerate(names)],
    )
    events = build_activity_log_payload(tmp_path, tail_fn=_tail)["events"]
    assert {e["context"]["job"]: e["strategy_id"] for e in events} == {**books, "onchain_events": None}
