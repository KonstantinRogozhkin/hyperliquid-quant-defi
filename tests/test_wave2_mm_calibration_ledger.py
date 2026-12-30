"""Regression tests for Wave 1-3 MM, Calibration, Toxicity, Low-Latency Runner, and OrderLedger fixes.

Covers:
- H5: Forbid quoting uncalibrated fallback coins (``xyz:TSLA`` with ``calibration_ok=False``)
  and never bypass ``uncalibrated_kappa_fit`` when a failed calibration entry exists.
- H6: Schmitt-trigger + 12s cooldown for ``compressed_book_spread`` anti-chatter,
  non-zero ``HL_ORDER_LEDGER_MAX_MB=50.0`` default, ``.corrupt.*`` rotation & directory size cap,
  and strict isolation of ``wal_checkpoint``/compaction from ``signal_to_ack_ms``.
- M6: Active-only ``quote_lifetimes_ms`` median in ``horizon_calibration_audit`` (clean ``None``
  when all paused), reset of legacy ``350.0`` history on ``build_sha`` change, and removal of the
  hard ``2000.0 ms`` batch measurement clamp.
- M10 + #9 + #10: HIP-3 Growth ``max_spread_deficit_bps=1.0``, tightened ``max_adverse_fill_share<=0.62``,
  VPIN ``$500 / 60s`` defaults, ``normal_vol``/``weekend`` negative-EV guards, ``asia`` & ``tkan_ic>0.05``
  priority weighting, live BBO ``>= 1.4 bps`` pre-filter, and ``hl_market_data_bus/snapshot.json`` reuse.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time
from typing import Any

import pandas as pd
import pytest

from hl_quant import hl_mm_avellaneda_stoikov as mm
from hl_quant.alpha.mm.quoting import ASParams, L2BookSnapshot, compute_as_quotes
from hl_quant.alpha.mm.toxicity import (
    CalibrationToxicityConfig,
    OrderFlowToxicityEstimator,
    ToxicCoinEvictionConfig,
    evaluate_calibration_toxicity,
    evaluate_ev_session_vol_guard,
    evaluate_toxic_coin_eviction,
    is_calibration_entry_healthy,
)
from hl_quant.apps.low_latency_runner import LowLatencyExecutionRunner, LowLatencyRunnerConfig
from hl_quant.data.market_data_bus import (
    BookSnapshot,
    MarketDataSnapshot,
    SharedMarketSnapshotStore,
    default_market_snapshot_path,
)
from hl_quant.diagnostics.mm import build_mm_diagnostics_payload
from hl_quant.execution.adapters.paper_l2 import PaperL2QueueAdapter
from hl_quant.execution.core import ExecutionCore
from hl_quant.hl_testnet_executor import AssetSpec
from hl_quant.storage.ledger_sqlite import prune_ledger_backups
from hl_quant.storage.order_ledger import OrderLedger, default_order_ledger_path
from scripts.analytics import run_hl_mm_calibration as cal_cli
from scripts.ops import run_hl_low_latency_runner as ll_cli


def _make_book(coin: str, mid: float, ts_ms: int, *, spread_bps: float = 4.0) -> BookSnapshot:
    half = mid * (spread_bps * 0.5) / 1e4
    bb = round(mid - half, 6)
    ba = round(mid + half, 6)
    return BookSnapshot(
        coin=coin,
        best_bid=bb,
        best_ask=ba,
        bid_sz1=50.0,
        ask_sz1=50.0,
        bid_usd1=bb * 50.0,
        ask_usd1=ba * 50.0,
        top5_depth_usd=mid * 250.0,
        mid_px=mid,
        spread_bps=spread_bps,
        imbalance5=0.0,
        ts_ms=ts_ms,
    )


def _make_snap(books: dict[str, BookSnapshot], ts_ms: int, seq: int) -> MarketDataSnapshot:
    return MarketDataSnapshot(
        seq=seq,
        ts_ms=ts_ms,
        bbo_by_coin={c: (b.best_bid, b.best_ask, b.ts_ms) for c, b in books.items()},
        books_by_coin=books,
        recent_trades_by_coin={},
        oracle_by_coin={c: b.mid_px for c, b in books.items()},
        funding_by_coin={},
        stale_coins=(),
        ws_connected=True,
        reconnect_count=0,
        dropped_messages=0,
    )


# ===========================================================================
# 1. H5: Never quote uncalibrated fallback coins (xyz:TSLA -> INV-09 = 100%)
# ===========================================================================


def test_h5_forbids_uncalibrated_fallback_coin_and_never_bypasses_uncalibrated_kappa_fit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    t0 = 1_797_000_000_000
    monkeypatch.setenv("HL_MM_TOXIC_EVICTION_ENABLED", "true")

    # Seed calibration.json: xyz:TSLA failed calibration (calibration_ok=False, toxic_at_calibration=False),
    # xyz:NVDA is toxic, xyz:XYZ100 and xyz:SP500 are healthy calibrated fallbacks.
    cal_dir = tmp_path / "hl_mm_calibration"
    cal_dir.mkdir(parents=True, exist_ok=True)
    (cal_dir / "calibration.json").write_text(
        json.dumps(
            {
                "xyz:NVDA": {
                    "coin": "xyz:NVDA",
                    "observed_at_ms": t0 - 60_000,
                    "calibration_ok": False,
                    "toxic_at_calibration": True,
                    "calibration_reject_reason": "high_adverse_fill_share:0.84>0.62",
                    "r2_fit": 0.90,
                    "is_growth_mode": True,
                },
                "xyz:TSLA": {
                    "coin": "xyz:TSLA",
                    "observed_at_ms": t0 - 60_000,
                    "calibration_ok": False,
                    "toxic_at_calibration": False,
                    "calibration_reject_reason": "insufficient_fit_points:3<4",
                    "r2_fit": 0.41,
                    "is_growth_mode": True,
                },
                "xyz:SP500": {
                    "coin": "xyz:SP500",
                    "observed_at_ms": t0 - 60_000,
                    "calibration_ok": True,
                    "toxic_at_calibration": False,
                    "r2_fit": 0.91,
                    "kappa_per_bp": 0.40,
                    "implied_min_half_spread_bps": 1.4,
                    "median_book_spread_bps": 3.0,
                    "adverse_fill_share": 0.25,
                    "is_growth_mode": True,
                },
                "xyz:XYZ100": {
                    "coin": "xyz:XYZ100",
                    "observed_at_ms": t0 - 60_000,
                    "calibration_ok": True,
                    "toxic_at_calibration": False,
                    "r2_fit": 0.92,
                    "kappa_per_bp": 0.42,
                    "implied_min_half_spread_bps": 1.3,
                    "median_book_spread_bps": 3.0,
                    "adverse_fill_share": 0.22,
                    "is_growth_mode": True,
                },
            }
        ),
        encoding="utf-8",
    )

    # Primary coin io:OAI has toxic 60s markout so it gets evicted and triggers liquid fallback backfill
    pq_dir = tmp_path / "hl_mm_paper_queue"
    pq_dir.mkdir(parents=True, exist_ok=True)
    (pq_dir / "summary.json").write_text(
        json.dumps(
            {
                "observed_at_ms": t0 - 30_000,
                "active_universe": ["io:OAI"],
                "summaries": {
                    "io:OAI": {
                        "coin": "io:OAI",
                        "fills_count": 4,
                        "adverse_fills_count": 4,
                        "vw_markout_60s_bps": -35.0,
                        "last_mid_px": 25.0,
                        "inventory_usd": 0.0,
                        "observed_at_ms": t0 - 30_000,
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    snaps = {
        "io:OAI": ([(24.99, 50.0)], [(25.01, 50.0)]),
        "xyz:NVDA": ([(129.95, 50.0)], [(130.05, 50.0)]),
        "xyz:TSLA": ([(349.85, 50.0)], [(350.15, 50.0)]),  # healthy live spread, FAILED calibration!
        "xyz:SP500": ([(5998.5, 50.0)], [(6001.5, 50.0)]),  # 5 bps
        "xyz:XYZ100": ([(19995.0, 50.0)], [(20005.0, 50.0)]),  # 5 bps
    }
    params = ASParams(
        hip3_growth_mode=True,
        hip3_growth_only=True,
        require_fresh_calibration=True,
        min_edge_bps=1.0,
        min_half_spread_bps=2.0,
    )

    res = mm.run_mm_paper_queue_tick(
        tmp_path,
        coins=("io:OAI",),
        snapshots=snaps,
        params=params,
        now_ms=t0,
        out_subdir="hl_mm_paper_queue",
    )

    assert "xyz:TSLA" not in res["active_universe"]
    assert "xyz:NVDA" not in res["active_universe"]
    assert res["active_universe"] == ["xyz:SP500", "xyz:XYZ100"]
    assert res["summaries"]["xyz:SP500"]["paused"] is False
    assert res["summaries"]["xyz:XYZ100"]["paused"] is False

    # Direct evaluation of xyz:TSLA MUST pause with uncalibrated_kappa_fit (INV-09 = 100%)
    res_direct = mm.run_mm_paper_queue_tick(
        tmp_path,
        coins=("xyz:TSLA",),
        snapshots={"xyz:TSLA": snaps["xyz:TSLA"]},
        params=params,
        now_ms=t0 + 5_000,
        out_subdir="hl_mm_paper_queue",
    )
    tsla_sum = res_direct["summaries"]["xyz:TSLA"]
    assert tsla_sum["paused"] is True
    assert tsla_sum["halt_reason"] == "uncalibrated_kappa_fit"


# ===========================================================================
# 2. H6: Schmitt-trigger + cooldown, max_mb=50 default, .corrupt.* cap, ack isolation
# ===========================================================================


def test_h6_schmitt_trigger_and_cooldown_stop_compressed_book_spread_chatter(tmp_path: Path) -> None:
    coin = "xyz:META"
    specs = {coin: AssetSpec(coin=coin, sz_decimals=2, max_leverage=20, only_isolated=True, growth_mode=True)}
    ledger = OrderLedger(default_order_ledger_path(tmp_path), auto_checkpoint=False)
    adapter = PaperL2QueueAdapter(initial_equity_usd=50_000.0, meta=specs, ledger=ledger)
    core = ExecutionCore(adapter=adapter, ledger=ledger, strategy_id="ll_chatter")

    runner = LowLatencyExecutionRunner(
        config=LowLatencyRunnerConfig(
            max_quote_age_ms=15_000.0,
            max_feed_stale_ms=10_000.0,
            hip3_growth_only=True,
            dry_run=False,
            min_book_spread_bps=1.2,
            compressed_spread_cooldown_ms=12_000.0,
        ),
        execution_core=core,
        mm_coins=[coin],
    )
    try:
        t0 = 1_797_010_000_000
        # 1. Start quoting at healthy 1.50 bps spread
        snap0 = _make_snap({coin: _make_book(coin, 600.0, t0, spread_bps=1.50)}, t0, 1)
        adapter.update_books({coin: snap0.books_by_coin[coin].to_l2_top_book()})
        rep0 = runner.on_snapshot(snap0, now_ms=t0)
        assert rep0.mm_quotes_refreshed == 1
        assert coin in runner.active_quotes

        # 2. Spread dips below 1.10 bps (1.05 bps) -> pauses & cancels active quote, starts 12s cooldown
        t1 = t0 + 250
        snap1 = _make_snap({coin: _make_book(coin, 600.0, t1, spread_bps=1.05)}, t1, 2)
        adapter.update_books({coin: snap1.books_by_coin[coin].to_l2_top_book()})
        rep1 = runner.on_snapshot(snap1, now_ms=t1)
        assert rep1.stale_quotes_cancelled >= 1
        assert coin not in runner.active_quotes
        assert str(runner.last_decisions[coin].halt_reason).startswith("compressed_book_spread")

        # 3. 20 ticks oscillating 1.15 <-> 1.50 bps within the 12s cooldown MUST stay paused (zero churn!)
        events_after_pause = ledger.export_summary_json(tmp_path / "s1.json")["total_events"]
        for i in range(1, 21):
            ti = t1 + i * 500  # up to +10.0s (< 12.0s)
            sp = 1.25 if (i % 2 == 0) else 1.50
            snapi = _make_snap({coin: _make_book(coin, 600.0, ti, spread_bps=sp)}, ti, 2 + i)
            adapter.update_books({coin: snapi.books_by_coin[coin].to_l2_top_book()})
            repi = runner.on_snapshot(snapi, now_ms=ti)
            assert repi.mm_quotes_refreshed == 0
            assert repi.orders_submitted == 0
            assert coin not in runner.active_quotes
        events_after_osc = ledger.export_summary_json(tmp_path / "s2.json")["total_events"]
        assert events_after_osc == events_after_pause

        # 4. After cooldown (>= 12.0s) but spread still 1.25 bps (< 1.35 bps resume bound) -> STILL paused!
        t_after_cd_narrow = t1 + 12_500
        snap_narrow = _make_snap({coin: _make_book(coin, 600.0, t_after_cd_narrow, spread_bps=1.25)}, t_after_cd_narrow, 30)
        adapter.update_books({coin: snap_narrow.books_by_coin[coin].to_l2_top_book()})
        rep_narrow = runner.on_snapshot(snap_narrow, now_ms=t_after_cd_narrow)
        assert rep_narrow.mm_quotes_refreshed == 0
        assert "compressed_book_spread_hysteresis" in str(runner.last_decisions[coin].halt_reason)

        # 5. Cooldown elapsed AND spread >= 1.35 bps (1.40 bps) -> resumes quoting cleanly!
        t_resume = t1 + 13_000
        snap_resume = _make_snap({coin: _make_book(coin, 600.0, t_resume, spread_bps=1.40)}, t_resume, 31)
        adapter.update_books({coin: snap_resume.books_by_coin[coin].to_l2_top_book()})
        rep_resume = runner.on_snapshot(snap_resume, now_ms=t_resume)
        assert rep_resume.mm_quotes_refreshed == 1
        assert coin in runner.active_quotes
    finally:
        ledger.close()


def test_h6_order_ledger_default_50mb_corrupt_pruning_and_yaml_defaults(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("HL_ORDER_LEDGER_MAX_MB", raising=False)
    monkeypatch.delenv("HL_LEDGER_MAX_DB_MB", raising=False)
    monkeypatch.delenv("HL_LL_MIN_QUOTE_REPRICE_MS", raising=False)
    monkeypatch.delenv("HL_LL_MIN_REQUOTE_DEADBAND_BPS", raising=False)
    monkeypatch.delenv("HL_LL_COMPRESSED_SPREAD_COOLDOWN_MS", raising=False)

    # 1. Default max DB size is 50 MB (non-zero bounded), NOT 0 unbounded
    db_path = default_order_ledger_path(tmp_path)
    with OrderLedger(db_path) as led:
        assert led._max_db_bytes == 50 * 1024 * 1024

    # 2. load_low_latency_config_from_yaml sets safe anti-churn defaults (5000ms / 3.0 bps / 12000ms)
    yaml_cfg = ll_cli.load_low_latency_config_from_yaml()
    assert yaml_cfg.min_quote_reprice_interval_ms == pytest.approx(5_000.0)
    assert yaml_cfg.min_requote_deadband_bps == pytest.approx(3.0)
    assert yaml_cfg.compressed_spread_cooldown_ms == pytest.approx(12_000.0)

    # Explicit "0" in env still disables hysteresis when desired
    monkeypatch.setenv("HL_LL_MIN_QUOTE_REPRICE_MS", "0")
    monkeypatch.setenv("HL_LL_MIN_REQUOTE_DEADBAND_BPS", "0")
    yaml_zero = ll_cli.load_low_latency_config_from_yaml()
    assert yaml_zero.min_quote_reprice_interval_ms == 0.0
    assert yaml_zero.min_requote_deadband_bps == 0.0

    # 3. .corrupt.* rotation keeps at most 2 corrupt snapshots and enforces directory size cap on boot
    for idx in range(5):
        ts_tok = 1_700_000_000_000 + idx * 1_000
        cf = db_path.parent / f"{db_path.name}.corrupt.{ts_tok}"
        cf.write_bytes(b"X" * 4_096)
        os.utime(cf, (1_700_000_000 + idx, 1_700_000_000 + idx))
    # Opening OrderLedger prunes oldest 3 corrupt snapshots on startup, leaving only the 2 newest
    with OrderLedger(db_path):
        rem = sorted(p.name for p in db_path.parent.glob(f"{db_path.name}*.corrupt.*"))
        assert len(rem) == 2
        assert rem == [
            f"{db_path.name}.corrupt.1700000003000",
            f"{db_path.name}.corrupt.1700000004000",
        ]

    # Directory size cap prunes even remaining .corrupt.* backups when total size exceeds max_dir_bytes
    prune_ledger_backups(db_path, max_corrupt_snapshots=2, max_dir_bytes=1_024)
    assert list(db_path.parent.glob(f"{db_path.name}*.corrupt.*")) == []
    assert db_path.is_file()  # Active live DB is never touched


def test_h6_wal_checkpoint_isolated_from_signal_to_ack_latency(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    t0 = 1_797_020_000_000
    coin = "xyz:NVDA"
    # 1. CLI execution core uses auto_checkpoint=False so place_bulk_alo_orders never runs inline checkpoints
    reg, fs = ll_cli._load_registry_and_factors(tmp_path, now_ms=t0)
    core_cli = ll_cli._build_execution_core_for_cli(
        data_root=tmp_path,
        dry_run=True,
        execute_paper=False,
        execute_testnet=False,
        registry=reg,
        factor_store=fs,
        record_shadow_ledger=True,
    )
    assert core_cli is not None and core_cli.ledger is not None
    try:
        assert core_cli.ledger._auto_checkpoint is False
    finally:
        core_cli.ledger.close()

    # 2. Even with an explicit auto_checkpoint=True ledger and a slow wal_checkpoint, _ShadowLedgerRecorder
    #    subtracts the maintenance time, so signal_to_ack_ms is NOT inflated. The clock is the test's own: it moves
    #    only by the 150 ms of a checkpoint and the 7 ms of placing the orders, whatever the speed of the machine.
    clock_ns = 1_000_000_000
    monkeypatch.setattr(time, "perf_counter_ns", lambda: clock_ns)

    db_path = tmp_path / "slow_ckpt" / "order_ledger.sqlite3"
    ledger = OrderLedger(db_path, checkpoint_every_writes=1, auto_checkpoint=True)
    orig_ckpt = ledger.wal_checkpoint

    def _slow_ckpt(mode: str = "TRUNCATE") -> tuple[int, int, int] | None:
        nonlocal clock_ns
        clock_ns += 150_000_000
        return orig_ckpt(mode)

    monkeypatch.setattr(ledger, "wal_checkpoint", _slow_ckpt)

    specs = {coin: AssetSpec(coin=coin, sz_decimals=2, max_leverage=20, only_isolated=True, growth_mode=True)}
    adapter = PaperL2QueueAdapter(initial_equity_usd=50_000.0, meta=specs, ledger=ledger)
    core = ExecutionCore(adapter=adapter, ledger=ledger, strategy_id="ll_ack_test")
    place_orders = core.adapter.place_bulk_alo_orders

    def _timed_place(orders: Any) -> Any:
        nonlocal clock_ns
        clock_ns += 7_000_000
        return place_orders(orders)

    monkeypatch.setattr(core.adapter, "place_bulk_alo_orders", _timed_place)
    rec = ll_cli._ShadowLedgerRecorder(
        execution_core=core,
        summary_path=tmp_path / "slow_ckpt" / "summary.json",
        shadow_dry_run=True,
        owns_ledger=True,
    )
    try:
        store = SharedMarketSnapshotStore(default_market_snapshot_path(tmp_path), prefer_hot=True)
        snap = _make_snap({coin: _make_book(coin, 130.0, t0, spread_bps=4.0)}, t0, 1)
        store.publish(snap)
        (tmp_path / "hl_mm_universe.json").write_text(
            json.dumps({"active_coins": [coin, "xyz:SP500"]}),
            encoding="utf-8",
        )
        out = ll_cli.run_low_latency_once(
            tmp_path,
            coins=[coin],
            config=LowLatencyRunnerConfig(hip3_growth_only=True, dry_run=True),
            now_ms=t0,
            snapshot_store=store,
            record_shadow_ledger=True,
            shadow_recorder=rec,
        )
        assert out["universe_coins"] == [coin, "xyz:SP500"]
        assert out["missing_bus_coins"] == ["xyz:SP500"]
        assert ledger.total_maintenance_ns >= 150_000_000  # a slow checkpoint ran between the signal and the ack
        assert list(rec.latencies_ms) == [7.0]  # the orders count, the checkpoints do not
    finally:
        rec.close()


# ===========================================================================
# 3. M6: Unfreeze quote_lifetimes_ms & horizon_calibration_audit from 0.35s
# ===========================================================================


def test_m6_diagnostics_uses_active_only_lifetimes_and_none_when_all_paused(tmp_path: Path) -> None:
    cal_dir = tmp_path / "hl_mm_calibration"
    pq_dir = tmp_path / "hl_mm_paper_queue"
    cal_dir.mkdir(parents=True, exist_ok=True)
    pq_dir.mkdir(parents=True, exist_ok=True)

    # 10 paused coins stuck at legacy 350.0 ms + 2 active coins with real 4.2s and 5.8s lifetimes
    summaries: dict[str, Any] = {}
    cal_doc: dict[str, Any] = {}
    for i in range(10):
        c = f"xyz:PAUSED{i}"
        summaries[c] = {
            "coin": c,
            "paused": True,
            "halt_reason": "compressed_book_spread:0.60bps<1.10bps",
            "quote_lifetime_p50_ms": 350.0,
            "quote_lifetimes_ms": [350.0, 350.0],
        }
        cal_doc[c] = {"coin": c, "duration_sec": 299.0, "n_windows": 59, "calibration_ok": True}

    summaries["xyz:ACTIVE1"] = {
        "coin": "xyz:ACTIVE1",
        "paused": False,
        "quote_lifetime_p50_ms": 4_200.0,
        "quote_lifetimes_ms": [4_000.0, 4_200.0, 4_400.0],
    }
    summaries["xyz:ACTIVE2"] = {
        "coin": "xyz:ACTIVE2",
        "paused": False,
        "quote_lifetime_p50_ms": 5_800.0,
        "quote_lifetimes_ms": [5_600.0, 5_800.0, 6_000.0],
    }
    cal_doc["xyz:ACTIVE1"] = {"coin": "xyz:ACTIVE1", "duration_sec": 300.0, "n_windows": 60, "calibration_ok": True}
    cal_doc["xyz:ACTIVE2"] = {"coin": "xyz:ACTIVE2", "duration_sec": 300.0, "n_windows": 60, "calibration_ok": True}

    (pq_dir / "summary.json").write_text(json.dumps({"summaries": summaries}), encoding="utf-8")
    (cal_dir / "calibration.json").write_text(json.dumps(cal_doc), encoding="utf-8")

    diag = build_mm_diagnostics_payload(tmp_path)
    ha = diag["horizon_calibration_audit"]
    # Median across ONLY the 2 active coins (4.2s, 5.8s -> index 1 = 5.8s), NEVER contaminated by 10x 0.35s!
    assert ha["quote_lifetime_p50_sec"] == pytest.approx(5.8)
    assert ha["quote_lifetime_p50_sec"] != pytest.approx(0.35)

    # When ALL coins are paused -> falls back cleanly to None (not stale 0.35s)
    all_paused = {k: v for k, v in summaries.items() if v["paused"]}
    (pq_dir / "summary.json").write_text(json.dumps({"summaries": all_paused}), encoding="utf-8")
    diag_paused = build_mm_diagnostics_payload(tmp_path)
    assert diag_paused["horizon_calibration_audit"]["quote_lifetime_p50_sec"] is None
    assert diag_paused["horizon_calibration_audit"]["horizon_to_calib_ratio"] is None


def test_m6_resets_legacy_350_on_build_sha_change_and_records_uncapped_batch_lifetime(
    tmp_path: Path,
) -> None:
    coin = "xyz:NVDA"
    t0 = 1_797_030_000_000
    pq_dir = tmp_path / "hl_mm_paper_queue"
    pq_dir.mkdir(parents=True, exist_ok=True)

    # Seed summary.json with stale build_sha and legacy [350.0, 350.0] history
    (pq_dir / "summary.json").write_text(
        json.dumps(
            {
                "build_sha": "legacy_old_sha_0000",
                "observed_at_ms": t0 - 30_000,
                "summaries": {
                    coin: {
                        "coin": coin,
                        "paused": False,
                        "last_bid_px": 129.95,
                        "last_ask_px": 130.05,
                        "quote_placed_ms": t0 - 15_000,
                        "quote_lifetimes_ms": [350.0, 350.0, 350.0],
                        "quote_lifetime_p50_ms": 350.0,
                        "last_mid_px": 130.0,
                    },
                    "xyz:OLD_PAUSED": {
                        "coin": "xyz:OLD_PAUSED",
                        "paused": True,
                        "halt_reason": "compressed_book_spread",
                        "quote_lifetimes_ms": [350.0, 350.0],
                        "quote_lifetime_p50_ms": 350.0,
                    },
                },
            }
        ),
        encoding="utf-8",
    )

    # max_quote_age_sec=1.5 MUST NOT cap the real measured 15,000 ms batch elapsed duration to 2,000 ms!
    params = ASParams.retargeted_hip3_growth(hip3_growth_only=True, max_quote_age_sec=1.5)
    res = mm.run_mm_paper_queue_tick(
        tmp_path,
        coins=(coin,),
        params=params,
        snapshots={coin: ([(130.05, 20.0)], [(130.15, 20.0)])},
        now_ms=t0,
        out_subdir="hl_mm_paper_queue",
    )
    nvda_s = res["summaries"][coin]
    assert nvda_s["quote_lifetimes_ms"] == [15_000.0]
    assert nvda_s["quote_lifetime_p50_ms"] == pytest.approx(15_000.0)
    # Untouched paused coin also had its legacy 350.0 history reset on build_sha change
    assert res["summaries"]["xyz:OLD_PAUSED"]["quote_lifetimes_ms"] == []
    assert res["summaries"]["xyz:OLD_PAUSED"]["quote_lifetime_p50_ms"] == 0.0


# ===========================================================================
# 4. M10 + #9 + #10: Toxicity, EV guards, VPIN $500/60s, BBO pre-filter & Bus reuse
# ===========================================================================


def test_m10_hip3_growth_spread_deficit_1bps_and_adverse_share_062() -> None:
    # 1. HIP-3 Growth enforces max_spread_deficit_bps = 1.0 bps:
    #    implied=2.0, med_book=1.5 -> half_book=0.75 -> deficit=1.25 > 1.0 -> TOXIC!
    hip3_res = evaluate_calibration_toxicity(
        "xyz:NVDA",
        adverse_fill_share=0.25,
        r2_fit=0.92,
        implied_min_half_spread_bps=2.0,
        median_book_spread_bps=1.5,
        n_windows=60,
        fit_points=6,
    )
    assert hip3_res.toxic_at_calibration is True
    assert hip3_res.calibration_ok is False
    assert "adverse_exceeds_book_spread" in hip3_res.reason

    # Same deficit=1.25 on standard HyperCore (non-HIP-3 Growth, cap 2.0 bps) passes
    hc_res = evaluate_calibration_toxicity(
        "ETH",
        adverse_fill_share=0.25,
        r2_fit=0.92,
        implied_min_half_spread_bps=2.0,
        median_book_spread_bps=1.5,
        n_windows=60,
        fit_points=6,
        is_growth_mode=False,
    )
    assert hc_res.toxic_at_calibration is False
    assert hc_res.calibration_ok is True

    # is_calibration_entry_healthy respects HIP-3 Growth 1.0 bps deficit cap
    assert (
        is_calibration_entry_healthy(
            {
                "coin": "xyz:NVDA",
                "calibration_ok": True,
                "is_growth_mode": True,
                "implied_min_half_spread_bps": 2.0,
                "median_book_spread_bps": 1.5,
                "adverse_fill_share": 0.25,
            }
        )
        is False
    )

    # 2. Tightened default max_adverse_fill_share <= 0.62: 0.65 fails, 0.62 passes, explicit 0.75 still works
    assert CalibrationToxicityConfig().max_adverse_fill_share == pytest.approx(0.62)
    assert ToxicCoinEvictionConfig().max_adverse_fill_share == pytest.approx(0.62)
    assert (
        evaluate_calibration_toxicity("xyz:NVDA", adverse_fill_share=0.65, r2_fit=0.9, n_windows=60, fit_points=6).toxic_at_calibration
        is True
    )
    assert (
        evaluate_calibration_toxicity("xyz:NVDA", adverse_fill_share=0.62, r2_fit=0.9, n_windows=60, fit_points=6).toxic_at_calibration
        is False
    )
    assert (
        evaluate_calibration_toxicity(
            "xyz:NVDA",
            adverse_fill_share=0.65,
            r2_fit=0.9,
            n_windows=60,
            fit_points=6,
            config=CalibrationToxicityConfig(max_adverse_fill_share=0.75),
        ).toxic_at_calibration
        is False
    )
    evict_067 = evaluate_toxic_coin_eviction("xyz:CHOP", vw_markout_60s_bps=-2.0, fills=3, adverse_fills=2)
    assert evict_067.evicted is True


def test_opp9_vpin_500_60s_defaults_ev_guards_and_priority_weighting() -> None:
    # 1. VPIN defaults are 60s / $500 across ASParams and OrderFlowToxicityEstimator
    p_def = ASParams()
    assert p_def.vpin_window_sec == pytest.approx(60.0)
    assert p_def.vpin_min_volume_usd == pytest.approx(500.0)
    est = OrderFlowToxicityEstimator()
    assert est.window_ms == 60_000
    assert est.min_volume_usd == pytest.approx(500.0)
    t0 = 1_797_040_000_000
    est.update(t0, "B", 300.0)
    est.update(t0 + 45_000, "B", 300.0)  # 45s later (still inside 60s window, total $600 >= $500!)
    assert est.signed_vpin(t0 + 45_000) == pytest.approx(1.0)

    # 2. evaluate_ev_session_vol_guard & compute_as_quotes guards + priority sizing
    gd_wknd = evaluate_ev_session_vol_guard(session_bucket="weekend", sigma_tau_bps=4.0, pause_on_weekend=True)
    assert gd_wknd.should_pause is True and gd_wknd.pause_reason == "weekend_negative_ev_pause"
    gd_nvol = evaluate_ev_session_vol_guard(session_bucket="off_hours", sigma_tau_bps=10.0, pause_on_normal_vol=True)
    assert gd_nvol.should_pause is True and "normal_vol_negative_ev_pause" in str(gd_nvol.pause_reason)
    gd_asia_ic = evaluate_ev_session_vol_guard(session_bucket="asia", sigma_tau_bps=4.0, tkan_ic=0.08)
    assert gd_asia_ic.should_pause is False and gd_asia_ic.priority_weight == pytest.approx(1.5625)

    book = L2BookSnapshot(
        coin="xyz:NVDA",
        observed_ms=t0,
        best_bid=99.96,
        best_ask=100.04,
        bid_sz1=50.0,
        ask_sz1=50.0,
        imbalance5=0.0,
        mid_px=100.0,
        microprice=100.0,
        book_spread_bps=8.0,
    )
    spec = AssetSpec(coin="xyz:NVDA", sz_decimals=2, max_leverage=20, growth_mode=True)
    p_ev = ASParams(
        hip3_growth_mode=True,
        base_order_usd=30.0,
        max_inventory_usd=100.0,
        pause_on_weekend=True,
        pause_on_normal_vol=True,
        asia_size_mult=1.25,
        tkan_ic_priority_threshold=0.05,
        tkan_ic_priority_size_mult=1.25,
    )
    d_wknd = compute_as_quotes(book, spec, inventory_sz=0.0, sigma_tau_bps=4.0, params=p_ev, session_bucket="weekend")
    assert d_wknd.halt_reason == "weekend_negative_ev_pause"
    d_nvol = compute_as_quotes(book, spec, inventory_sz=0.0, sigma_tau_bps=10.0, params=p_ev, session_bucket="off_hours")
    assert d_nvol.halt_reason is not None and d_nvol.halt_reason.startswith("normal_vol_negative_ev_pause:")

    d_base = compute_as_quotes(book, spec, inventory_sz=0.0, sigma_tau_bps=4.0, params=p_ev, session_bucket="off_hours", tkan_alpha_ic=0.01)
    d_boost = compute_as_quotes(book, spec, inventory_sz=0.0, sigma_tau_bps=4.0, params=p_ev, session_bucket="asia", tkan_alpha_ic=0.08)
    assert d_base.bid_sz > 0.0 and d_boost.bid_sz > d_base.bid_sz * 1.4

    # _resolve_session_vol_throttle also enforces pause_on_weekend and pause_on_normal_vol
    sat_ms = int(datetime(2026, 12, 5, 12, 0, tzinfo=timezone.utc).timestamp() * 1000)
    wed_ms = int(datetime(2026, 12, 2, 18, 0, tzinfo=timezone.utc).timestamp() * 1000)
    _, p_sat = mm._resolve_session_vol_throttle(sat_ms, 4.0, p_ev, coin="xyz:NVDA")
    _, p_nv = mm._resolve_session_vol_throttle(wed_ms, 10.0, p_ev, coin="xyz:NVDA")
    assert p_sat == "weekend_negative_ev_pause"
    assert p_nv is not None and p_nv.startswith("normal_vol_negative_ev_pause:")

    # _mm_universe_score_key gives top priority tier to tkan_ic > 0.05
    k_hi = mm._mm_universe_score_key("xyz:NVDA", book_spread_bps=4.0, day_vol_usd=1e7, tkan_ic_by_coin={"xyz:NVDA": 0.07})
    k_mid = mm._mm_universe_score_key("xyz:TSLA", book_spread_bps=4.0, day_vol_usd=5e7, tkan_ic_by_coin={"xyz:TSLA": 0.04})
    assert k_hi[0] == 2 and k_mid[0] == 1 and k_hi > k_mid


def test_opp9_and_opp10_calibration_live_bbo_prefilter_and_bus_snapshot_reuse(tmp_path: Path) -> None:
    now_ms = int(time.time() * 1000)
    bus_dir = tmp_path / "hl_market_data_bus"
    bus_dir.mkdir(parents=True, exist_ok=True)
    snap_doc = {
        "seq": 42,
        "ts_ms": now_ms,
        "ws_connected": True,
        "books_by_coin": {
            "xyz:CL": _make_book("xyz:CL", 70.0, now_ms, spread_bps=0.80).to_dict(),
            "xyz:SILVER": _make_book("xyz:SILVER", 32.0, now_ms, spread_bps=0.95).to_dict(),
            "xyz:GOOGL": _make_book("xyz:GOOGL", 190.0, now_ms, spread_bps=1.10).to_dict(),
            "io:SKHX": _make_book("io:SKHX", 150.0, now_ms, spread_bps=1.20).to_dict(),
            "xyz:NVDA": _make_book("xyz:NVDA", 130.0, now_ms, spread_bps=2.40).to_dict(),
            "io:OAI": _make_book("io:OAI", 45.0, now_ms, spread_bps=3.10).to_dict(),
        },
        "recent_trades_by_coin": {
            "xyz:NVDA": [{"px": 130.01, "sz": 2.0, "side": "B", "time": now_ms, "tid": "t1"}],
            "io:OAI": [{"px": 45.00, "sz": 5.0, "side": "A", "time": now_ms, "tid": "t2"}],
        },
    }
    (bus_dir / "snapshot.json").write_text(json.dumps(snap_doc), encoding="utf-8")

    # 1. load_fresh_bus_books loads fresh books and rejects stale snapshots
    books = cal_cli.load_fresh_bus_books(tmp_path, max_age_sec=30.0, now_ms=now_ms)
    assert set(books.keys()) == {"xyz:CL", "xyz:SILVER", "xyz:GOOGL", "io:SKHX", "xyz:NVDA", "io:OAI"}
    assert cal_cli.load_fresh_bus_books(tmp_path, max_age_sec=30.0, now_ms=now_ms + 60_000) == {}

    # 2. prefilter_candidates_by_live_bbo filters out compressed coins (< 1.4 bps) with ZERO HTTP calls
    candidates = ["xyz:CL", "xyz:SILVER", "xyz:GOOGL", "io:SKHX", "xyz:NVDA", "io:OAI"]
    kept, skipped = cal_cli.prefilter_candidates_by_live_bbo(
        candidates,
        min_bbo_bps=1.4,
        bus_books=books,
        client=None,
    )
    assert kept == ["xyz:NVDA", "io:OAI"]
    assert set(skipped.keys()) == {"xyz:CL", "xyz:SILVER", "xyz:GOOGL", "io:SKHX"}

    # 3. record_from_bus_snapshots reuses fresh bus snapshots directly into calibration parquets
    out_dir = tmp_path / "hl_mm_calibration"
    meta = cal_cli.record_from_bus_snapshots(
        kept,
        data_root=tmp_path,
        duration_sec=0.1,
        output_dir=out_dir,
        poll_interval_sec=0.05,
        max_stale_sec=30.0,
    )
    assert meta is not None
    assert meta["source"] == "market_data_bus"
    assert meta["l2_rows"] >= 2
    assert meta["trade_rows"] == 2
    l2_df = pd.read_parquet(out_dir / "l2_ticks.parquet")
    tr_df = pd.read_parquet(out_dir / "trades.parquet")
    assert set(l2_df["coin"].unique()) == {"xyz:NVDA", "io:OAI"}
    assert len(tr_df) == 2

    # Missing coin in bus returns None so caller falls back to direct WS
    assert (
        cal_cli.record_from_bus_snapshots(
            ["xyz:NVDA", "xyz:NOT_ON_BUS"],
            data_root=tmp_path,
            duration_sec=0.05,
            output_dir=out_dir,
        )
        is None
    )
