"""Tests for Track C Part 2:
- Shared MarketDataBus fresh snapshot reader & context extractor
- Bus-first / REST-fallback integration in hl_spot_perp_arb, hl_cross_dex_paper, hl_cex_dex_paper
- InProcessLoopRunner (zero-subprocess fast loop, exception handling, runs log schema,
  lock-merged status preserving sibling planes, built-in probes, scheduler opt-in hook)
- docker-compose.v2-dev.yml env flags & safety invariants
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import time
from typing import Any

import httpx
import pytest
import yaml

from hl_quant import cross_dex_scanner as cds
from hl_quant import hl_cex_dex_paper as cex_dex
from hl_quant import hl_cross_dex_paper as cross_dex
from hl_quant import hl_spot_perp_arb as spot_perp
from hl_quant.apps import (
    InProcessJobSpec,
    InProcessLoopRunner,
    InProcessRunResult,
    bus_health_probe,
    worker_watchdog_fast,
)
from hl_quant.data.market_data_bus import (
    default_market_snapshot_path,
    extract_mids_and_ctxs_from_bus,
    load_fresh_bus_snapshot,
)
from hl_quant.scheduler import WorkerScheduler

REPO_ROOT = Path(__file__).resolve().parents[1]


def _write_bus_snapshot(path: Path, payload: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _sample_enriched_bus_snapshot(ts_ms: int) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "seq": 42,
        "ts_ms": ts_ms,
        "ws_connected": True,
        "bbo_by_coin": {
            "BTC": [99_995.0, 100_005.0, ts_ms],
            "ETH": [3_499.0, 3_501.0, ts_ms],
        },
        "books_by_coin": {
            "BTC": {
                "coin": "BTC",
                "best_bid": 99_995.0,
                "best_ask": 100_005.0,
                "bid_sz1": 5.0,
                "ask_sz1": 5.0,
                "bid_usd1": 499_975.0,
                "ask_usd1": 500_025.0,
                "top5_depth_usd": 2_500_000.0,
                "mid_px": 100_000.0,
                "spread_bps": 1.0,
                "imbalance5": 0.02,
                "ts_ms": ts_ms,
            },
        },
        "oracle_by_coin": {"BTC": 99_998.0, "ETH": 3_500.0},
        "funding_by_coin": {"BTC": 0.00005, "ETH": 0.00008},
        "ctxs_by_coin": {
            "BTC": {
                "markPx": "100000.0",
                "oraclePx": "99998.0",
                "funding": "0.00005",
                "openInterest": "2500.0",
                "dayNtlVlm": "1200000000.0",
                "max_leverage": 40,
            },
            "ETH": {
                "mark_px": 3_500.0,
                "oracle_px": 3_499.5,
                "funding_rate_h": 0.00008,
                "oi_usd": 80_000_000.0,
                "day_vol_usd": 450_000_000.0,
                "max_leverage": 25,
            },
        },
    }


# --------------------------------------------------------------------------- 1. Bus Snapshot Reader & Extractor


def test_load_fresh_bus_snapshot_hit_stale_corrupt_missing_and_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    now_ms = 1_750_000_100_000
    monkeypatch.delenv("HL_DATA_ROOT", raising=False)
    monkeypatch.delenv("HL_DATA_DIR", raising=False)

    # Missing file -> None
    assert load_fresh_bus_snapshot(tmp_path, max_age_s=30.0, now_ms=now_ms) is None
    assert load_fresh_bus_snapshot(None, max_age_s=30.0, now_ms=now_ms) is None

    # Direct fresh hit under <data_root>/hl_market_data_bus/snapshot.json
    snap_path = default_market_snapshot_path(tmp_path)
    _write_bus_snapshot(snap_path, _sample_enriched_bus_snapshot(now_ms - 5_000))
    loaded = load_fresh_bus_snapshot(tmp_path, max_age_s=30.0, now_ms=now_ms)
    assert loaded is not None
    assert loaded["seq"] == 42

    # Stale miss when age_s > max_age_s
    assert load_fresh_bus_snapshot(tmp_path, max_age_s=4.0, now_ms=now_ms) is None

    # Corrupt JSON -> safe None
    snap_path.write_text("{corrupt-json", encoding="utf-8")
    assert load_fresh_bus_snapshot(tmp_path, max_age_s=30.0, now_ms=now_ms) is None

    # Corrupt schema (non-mapping books_by_coin) -> safe None
    snap_path.write_text(json.dumps({"ts_ms": now_ms, "books_by_coin": ["bad"]}), encoding="utf-8")
    assert load_fresh_bus_snapshot(tmp_path, max_age_s=30.0, now_ms=now_ms) is None

    # Nested <HL_DATA_DIR>/paper/hl_market_data_bus/snapshot.json via env fallback
    env_root = tmp_path / "env_data"
    nested_snap = default_market_snapshot_path(env_root / "paper")
    _write_bus_snapshot(nested_snap, _sample_enriched_bus_snapshot(now_ms - 2_000))
    monkeypatch.setenv("HL_DATA_DIR", str(env_root))
    env_loaded = load_fresh_bus_snapshot(None, max_age_s=30.0, now_ms=now_ms)
    assert env_loaded is not None
    assert env_loaded["ts_ms"] == now_ms - 2_000


def test_extract_mids_and_ctxs_from_bus_normalizes_all_fields():
    ts_ms = 1_750_000_000_000
    snap = _sample_enriched_bus_snapshot(ts_ms)
    mids, ctxs = extract_mids_and_ctxs_from_bus(snap)

    assert mids["BTC"] == pytest.approx(100_000.0)
    assert mids["ETH"] == pytest.approx(3_500.0)

    btc = ctxs["BTC"]
    assert btc["mark_px"] == pytest.approx(100_000.0)
    assert btc["oracle_px"] == pytest.approx(99_998.0)
    assert btc["funding"] == pytest.approx(0.00005)
    assert btc["funding_rate_h"] == pytest.approx(0.00005)
    assert btc["oi_usd"] == pytest.approx(250_000_000.0)  # 2500 * 100000
    assert btc["day_vol_usd"] == pytest.approx(1_200_000_000.0)
    assert btc["spread_bps"] == pytest.approx(1.0)
    assert btc["best_bid"] == pytest.approx(99_995.0)
    assert btc["best_ask"] == pytest.approx(100_005.0)
    assert btc["top5_depth_usd"] == pytest.approx(2_500_000.0)
    assert btc["max_leverage"] == 40

    eth = ctxs["ETH"]
    assert eth["mark_px"] == pytest.approx(3_500.0)
    assert eth["oracle_px"] == pytest.approx(3_500.0)  # oracle_by_coin takes precedence
    assert eth["oi_usd"] == pytest.approx(80_000_000.0)
    assert eth["day_vol_usd"] == pytest.approx(450_000_000.0)
    assert eth["spread_bps"] == pytest.approx((2.0 / 3_500.0) * 1e4)


# --------------------------------------------------------------------------- 2. Carry Scanners: Bus Hit vs REST Fallback


def _make_spot_meta_and_ctxs() -> list[Any]:
    return [
        {
            "tokens": [
                {"name": "USDC", "index": 0},
                {"name": "UBTC", "index": 1},
            ],
            "universe": [
                {"name": "UBTC/USDC", "tokens": [1, 0], "index": 0},
            ],
        },
        [
            {"coin": "UBTC/USDC", "midPx": "100010.0", "markPx": "100010.0", "dayNtlVlm": "5000000.0"},
        ],
    ]


def _make_perp_meta_and_ctxs() -> list[Any]:
    return [
        {"universe": [{"name": "BTC", "maxLeverage": 40}]},
        [
            {
                "markPx": "99000.0",
                "oraclePx": "99000.0",
                "funding": "0.00002",
                "dayNtlVlm": "900000000.0",
                "openInterest": "2000.0",
            }
        ],
    ]


def test_spot_perp_arb_uses_fresh_bus_and_falls_back_when_stale_or_incomplete(tmp_path: Path):
    now_ms = 1_750_000_000_000
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        req_type = json.loads(request.content.decode("utf-8"))["type"]
        calls.append(req_type)
        if req_type == "metaAndAssetCtxs":
            return httpx.Response(200, json=_make_perp_meta_and_ctxs())
        if req_type == "spotMetaAndAssetCtxs":
            return httpx.Response(200, json=_make_spot_meta_and_ctxs())
        raise AssertionError(f"Unexpected REST call: {req_type}")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    try:
        # 1) Fresh complete bus snapshot skips metaAndAssetCtxs completely
        _write_bus_snapshot(default_market_snapshot_path(tmp_path), _sample_enriched_bus_snapshot(now_ms - 2_000))
        rows = spot_perp.fetch_matched_spot_perp_markets(
            client, bus_data_root=tmp_path, now_ms=now_ms
        )
        assert calls == ["spotMetaAndAssetCtxs"]
        assert len(rows) == 1
        assert rows[0]["base_symbol"] == "BTC"
        assert rows[0]["perp_mark_px"] == pytest.approx(100_000.0)
        assert rows[0]["funding_rate_h"] == pytest.approx(0.00005)

        # 2) Bus snapshot with spot_meta_and_ctxs makes ZERO REST calls
        calls.clear()
        full_snap = {**_sample_enriched_bus_snapshot(now_ms - 1_000), "spot_meta_and_ctxs": _make_spot_meta_and_ctxs()}
        rows_zero = spot_perp.fetch_matched_spot_perp_markets(
            client, bus_snapshot=full_snap, now_ms=now_ms
        )
        assert calls == []
        assert len(rows_zero) == 1

        # 3) Stale bus snapshot falls back seamlessly to REST metaAndAssetCtxs
        calls.clear()
        rows_stale = spot_perp.fetch_matched_spot_perp_markets(
            client, bus_data_root=tmp_path, bus_max_age_s=1.0, now_ms=now_ms
        )
        assert calls == ["metaAndAssetCtxs", "spotMetaAndAssetCtxs"]
        assert rows_stale[0]["perp_mark_px"] == pytest.approx(99_000.0)

        # 4) Incomplete bus snapshot (missing OI/vol) falls back to REST
        calls.clear()
        incomplete = {"ts_ms": now_ms, "oracle_by_coin": {"BTC": 100_000.0}, "funding_by_coin": {"BTC": 0.00005}}
        rows_inc = spot_perp.fetch_matched_spot_perp_markets(
            client, bus_snapshot=incomplete, now_ms=now_ms
        )
        assert calls == ["metaAndAssetCtxs", "spotMetaAndAssetCtxs"]
        assert rows_inc[0]["perp_mark_px"] == pytest.approx(99_000.0)
    finally:
        client.close()


def test_cross_dex_and_cex_dex_use_fresh_bus_and_fallback_on_stale_or_incomplete(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    now_ms = 1_750_000_000_000
    rest_calls = 0

    def fake_fetch_hl(_client: Any, *, info_url: str = cds.HL_INFO_URL) -> dict[str, cds.DexMarketQuote]:
        nonlocal rest_calls
        rest_calls += 1
        return {
            "BTC": cds.DexMarketQuote(
                dex="hyperliquid",
                coin="BTC",
                raw_symbol="BTC",
                mark_px=99_000.0,
                funding_rate_h=0.00001,
                funding_apr_pct=0.00001 * cds.HOURS_PER_YEAR * 100.0,
                day_vol_usd=900_000_000.0,
                oi_usd=180_000_000.0,
                spread_bps=1.5,
                oracle_px=99_000.0,
            )
        }

    monkeypatch.setattr(cds, "fetch_hyperliquid_quotes", fake_fetch_hl)
    _write_bus_snapshot(default_market_snapshot_path(tmp_path), _sample_enriched_bus_snapshot(now_ms - 3_000))

    # Cross-DEX: fresh bus hit -> ZERO REST calls
    q_cross = cross_dex.fetch_hyperliquid_quotes_with_bus(None, bus_data_root=tmp_path, now_ms=now_ms)
    assert rest_calls == 0
    assert q_cross["BTC"].mark_px == pytest.approx(100_000.0)
    assert q_cross["BTC"].oi_usd == pytest.approx(250_000_000.0)
    assert q_cross["ETH"].funding_rate_h == pytest.approx(0.00008)

    # Cross-DEX: stale bus -> falls back to REST
    q_cross_stale = cross_dex.fetch_hyperliquid_quotes_with_bus(
        object(), bus_data_root=tmp_path, max_age_s=1.0, now_ms=now_ms
    )
    assert rest_calls == 1
    assert q_cross_stale["BTC"].mark_px == pytest.approx(99_000.0)

    # CEX-DEX: fresh bus hit via HL_MARKET_DATA_BUS_ENABLED + HL_DATA_ROOT -> ZERO REST calls
    monkeypatch.setenv("HL_MARKET_DATA_BUS_ENABLED", "true")
    monkeypatch.setenv("HL_DATA_ROOT", str(tmp_path))
    q_cex = cex_dex.fetch_hyperliquid_quotes_with_bus(None, now_ms=now_ms)
    assert rest_calls == 1  # unchanged!
    assert q_cex["BTC"].mark_px == pytest.approx(100_000.0)

    # CEX-DEX: incomplete bus snapshot (no oi_usd/day_vol_usd) -> falls back to REST
    incomplete = {"ts_ms": now_ms, "bbo_by_coin": {"BTC": [99_995.0, 100_005.0, now_ms]}}
    q_cex_fb = cex_dex.fetch_hyperliquid_quotes_with_bus(object(), bus_snapshot=incomplete, now_ms=now_ms)
    assert rest_calls == 2
    assert q_cex_fb["BTC"].mark_px == pytest.approx(99_000.0)

    # CEX-DEX full paper tick with client=None consumes bus with zero REST calls
    res = cex_dex.run_cex_dex_paper_tick(
        None,
        state_dir=tmp_path / "hl_cex_dex_paper",
        now_ms=now_ms,
        cex_quotes_by_venue={"okx": {}, "bybit": {}, "binance": {}},
        book_fetcher=lambda _v, _c: ([(99_990.0, 10.0)], [(100_010.0, 10.0)]),
        bus_data_root=tmp_path,
    )
    assert rest_calls == 2
    assert res["status"] == "ok"


# --------------------------------------------------------------------------- 3. InProcessLoopRunner & Scheduler Integration


def test_inprocess_loop_runner_zero_subprocess_exceptions_jsonl_and_plane_merge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    # Guard: fail immediately if anything attempts to spawn a subprocess
    def _forbid_subprocess(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("InProcessLoopRunner must never spawn a subprocess")

    monkeypatch.setattr(subprocess, "Popen", _forbid_subprocess)
    monkeypatch.setattr(subprocess, "run", _forbid_subprocess)

    # Seed an existing status file owned by sibling `batch` plane
    status_path = tmp_path / "hl_worker_status.json"
    sibling_doc = {
        "service": "hl-worker",
        "plane": "batch",
        "build_sha": "testsha",
        "started_at_utc": "2026-12-06 00:00 UTC",
        "heartbeat_utc": "2026-12-06 00:05:00 UTC",
        "jobs": [
            {
                "name": "autopilot_allocator",
                "plane": "batch",
                "state": "ok",
                "runs_ok": 7,
                "runs_failed": 0,
            }
        ],
        "planes": {
            "batch": {
                "started_at_utc": "2026-12-06 00:00 UTC",
                "heartbeat_utc": "2026-12-06 00:05:00 UTC",
                "jobs_count": 20,
            }
        },
    }
    status_path.write_text(json.dumps(sibling_doc), encoding="utf-8")

    # Seed fresh bus snapshot + one stale unlocked lock + one actively held lock
    _write_bus_snapshot(default_market_snapshot_path(tmp_path), _sample_enriched_bus_snapshot(int(time.time() * 1000)))
    locks_dir = tmp_path / "locks"
    locks_dir.mkdir(parents=True, exist_ok=True)
    stale_lock = locks_dir / "old_crashed.lock"
    stale_lock.write_text("", encoding="utf-8")
    old_mtime = time.time() - 7200.0
    os.utime(stale_lock, (old_mtime, old_mtime))

    active_lock = locks_dir / "active_job.lock"
    active_lock.write_text("", encoding="utf-8")
    os.utime(active_lock, (old_mtime, old_mtime))

    import fcntl

    active_fd = os.open(active_lock, os.O_RDWR)
    fcntl.flock(active_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    try:
        def _failing_handler(_data_dir: Path) -> dict[str, Any]:
            raise RuntimeError("boom secret=0x" + "a" * 64)

        runner = InProcessLoopRunner(
            data_dir=tmp_path,
            plane="execution",
            jobs=[
                InProcessJobSpec(name="bus_health_probe", interval_s=30.0, handler=bus_health_probe, plane="execution"),
                InProcessJobSpec(
                    name="worker_watchdog_fast", interval_s=60.0, handler=worker_watchdog_fast, plane="execution"
                ),
                InProcessJobSpec(name="failing_fast_job", interval_s=30.0, handler=_failing_handler, plane="execution"),
            ],
        )

        t_utc = datetime(2026, 12, 6, 12, 0, 0, tzinfo=timezone.utc)
        results = runner.run_once(now_utc=t_utc)
        assert len(results) == 3
        by_job = {r.job: r for r in results}
        assert isinstance(by_job["bus_health_probe"], InProcessRunResult)
        assert by_job["bus_health_probe"].ok is True
        assert "bus_fresh" in by_job["bus_health_probe"].detail

        assert by_job["worker_watchdog_fast"].ok is True
        assert stale_lock.exists()  # coordination lock files are preserved (never unlinked to prevent flock inode split-brain)
        assert active_lock.exists()  # actively held lock preserved

        assert by_job["failing_fast_job"].ok is False
        assert by_job["failing_fast_job"].error is not None
        assert "0x[REDACTED_KEY]" in by_job["failing_fast_job"].error
        assert ("a" * 64) not in by_job["failing_fast_job"].error

        # Immediate second run_once without force skips jobs within interval_s
        assert runner.run_once(now_utc=t_utc) == []

        # Check hl_worker_runs.jsonl schema matches scheduler.py + in_process=True
        runs_path = tmp_path / "hl_worker_runs.jsonl"
        assert runs_path.is_file()
        records = [json.loads(line) for line in runs_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        assert len(records) == 3
        for rec in records:
            for key in ("job", "state", "exit_code", "duration_s", "attempts", "last_error", "in_process"):
                assert key in rec
            assert rec["in_process"] is True
            assert rec["attempts"] == 1
        rec_by_job = {r["job"]: r for r in records}
        assert rec_by_job["bus_health_probe"]["state"] == "ok"
        assert rec_by_job["bus_health_probe"]["exit_code"] == 0
        assert rec_by_job["failing_fast_job"]["state"] == "failed"
        assert rec_by_job["failing_fast_job"]["exit_code"] == 1

        # Check hl_worker_status.json preserved sibling `batch` plane & merged execution in-process entries
        merged = json.loads(status_path.read_text(encoding="utf-8"))
        jobs_by_name = {j["name"]: j for j in merged["jobs"]}
        assert "autopilot_allocator" in jobs_by_name
        assert jobs_by_name["autopilot_allocator"]["plane"] == "batch"
        assert jobs_by_name["autopilot_allocator"]["runs_ok"] == 7
        assert jobs_by_name["bus_health_probe"]["in_process"] is True
        assert jobs_by_name["bus_health_probe"]["runs_ok"] == 1
        assert jobs_by_name["failing_fast_job"]["runs_failed"] == 1
        assert "batch" in merged["planes"]
        assert merged["planes"]["batch"]["jobs_count"] == 20
        assert "execution" in merged["planes"]
    finally:
        os.close(active_fd)


def test_scheduler_inprocess_opt_in_and_status_preservation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # Default: disabled
    monkeypatch.delenv("HL_SCHEDULER_INPROCESS_FAST_JOBS", raising=False)
    sched_default = WorkerScheduler(data_dir=tmp_path, plane="execution", telegram_enabled=False)
    assert sched_default.inprocess_fast_jobs_enabled is False
    assert sched_default._inprocess_runner is None

    # Opt-in via env flag on execution plane
    monkeypatch.setenv("HL_SCHEDULER_INPROCESS_FAST_JOBS", "true")
    sched_exec = WorkerScheduler(data_dir=tmp_path, plane="execution", telegram_enabled=False)
    assert sched_exec.inprocess_fast_jobs_enabled is True
    assert sched_exec._inprocess_runner is not None

    # Run in-process jobs, then publish scheduler status: in_process entries MUST NOT be clobbered!
    _write_bus_snapshot(default_market_snapshot_path(tmp_path / "paper"), _sample_enriched_bus_snapshot(int(time.time() * 1000)))
    sched_exec._inprocess_runner.run_once(force=True)
    pub = sched_exec.publish_status()
    names = {j["name"] for j in pub["jobs"]}
    assert "bus_health_probe" in names
    assert "worker_watchdog_fast" in names


def test_docker_compose_v2_dev_enables_bus_and_inprocess_with_safety_pins():
    compose = yaml.safe_load((REPO_ROOT / "docker-compose.v2-dev.yml").read_text(encoding="utf-8"))
    services = compose["services"]

    # Backend remains strictly read-only
    assert any(str(v).endswith(":ro") for v in services["backend"]["volumes"])

    exec_env = services["worker-exec"]["environment"]
    assert exec_env["HL_MARKET_DATA_BUS_ENABLED"] == "true"
    assert exec_env["HL_SCHEDULER_INPROCESS_FAST_JOBS"] == "true"
    assert exec_env["HL_ENABLE_TESTNET_EXECUTION"] == "false"
    assert exec_env["HL_TELEGRAM_ENABLED"] == "false"

    batch_env = services["worker-batch"]["environment"]
    assert batch_env["HL_MARKET_DATA_BUS_ENABLED"] == "true"
    assert batch_env["HL_ENABLE_TESTNET_EXECUTION"] == "false"
    assert batch_env["HL_TELEGRAM_ENABLED"] == "false"
