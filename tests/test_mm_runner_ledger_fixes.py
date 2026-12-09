"""Targeted regression tests for H4, H5, H6, and M2 (MM runner, OrderLedger, calibration, toxicity, attribution)."""

from __future__ import annotations

import asyncio
from dataclasses import replace
import json
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from hl_quant import hl_lob_tkan as tkan
from hl_quant import hl_mm_avellaneda_stoikov as mm
from hl_quant import hl_post_trade_attribution as pta
from hl_quant.alpha.mm.toxicity import (
    CalibrationToxicityConfig,
    evaluate_calibration_toxicity,
    is_calibration_entry_healthy,
)
from hl_quant.apps.low_latency_runner import (
    LowLatencyExecutionRunner,
    LowLatencyRunnerConfig,
)
from hl_quant.data.market_data_bus import BookSnapshot, MarketDataSnapshot
from hl_quant.execution_core import ExecutionCore, PaperL2QueueAdapter
from hl_quant.hl_testnet_executor import AssetSpec
from hl_quant.instrument_registry import InstrumentRegistry
from hl_quant.order_ledger import OrderEventType, OrderLedger, default_order_ledger_path
import scripts.analytics.run_hl_mm_calibration as cal_cli
import scripts.analytics.run_hl_testnet_attribution as attr_cli
import scripts.ops.run_hl_low_latency_runner as ll_cli


def _make_book(coin: str, mid: float, ts_ms: int, *, spread_bps: float = 8.0) -> BookSnapshot:
    half = mid * (spread_bps / 2.0) / 1e4
    bid = round(mid - half, 6)
    ask = round(mid + half, 6)
    return BookSnapshot(
        coin=coin,
        best_bid=bid,
        best_ask=ask,
        bid_sz1=50.0,
        ask_sz1=50.0,
        bid_usd1=bid * 50.0,
        ask_usd1=ask * 50.0,
        top5_depth_usd=mid * 500.0,
        imbalance5=0.0,
        mid_px=mid,
        spread_bps=spread_bps,
        ts_ms=ts_ms,
    )


def _make_snap(books: dict[str, BookSnapshot], ts_ms: int, seq: int) -> MarketDataSnapshot:
    return MarketDataSnapshot(
        ts_ms=ts_ms,
        seq=seq,
        ws_connected=True,
        books_by_coin=books,
        bbo_by_coin={c: (b.best_bid, b.best_ask, b.ts_ms) for c, b in books.items()},
        recent_trades_by_coin={c: [] for c in books},
        oracle_by_coin={c: b.mid_px for c, b in books.items()},
        funding_by_coin={c: 0.0 for c in books},
        stale_coins=(),
        reconnect_count=0,
        dropped_messages=0,
    )


def _fit_simple_tkan_model(positive_slope: bool = True) -> tkan.TemporalKANSplineForecaster:
    rng = np.random.default_rng(7)
    n = 160
    imb1 = rng.uniform(-1.0, 1.0, size=n)
    imb5 = rng.uniform(-1.0, 1.0, size=n)
    disp = rng.normal(0.0, 1.0, size=n)
    sp = np.full(n, 4.0)
    sign = 1.0 if positive_slope else -1.0
    y = sign * (3.5 * imb1 + 2.0 * imb5) + rng.normal(0.0, 0.1, size=n)
    df = pd.DataFrame(
        {
            "imbalance1": imb1,
            "imbalance5": imb5,
            "micro_disp_bps": disp,
            "spread_bps": sp,
        }
    )
    fc = tkan.TemporalKANSplineForecaster(n_knots=5, lags=(0, 2), ridge_alpha=2.0, max_pred_bps=5.0)
    X, names = fc.build_lagged_matrix(df)
    fc.fit(X, y, feature_names=names)
    return fc


# ===========================================================================
# H4: Hysteresis last_decisions, _ShadowLedgerRecorder churn & dust-guard,
#     separate alo_reject_ratio / mm_quote_cancel_ratio, HL_ORDER_LEDGER_MAX_MB
# ===========================================================================


def test_h4_hysteresis_shadow_recorder_updates_only_changed_coin_dust_guard_and_ratios(
    tmp_path: Path,
) -> None:
    coins = ("xyz:NVDA", "xyz:TSLA", "xyz:PLTR", "xyz:CL", "xyz:SILVER")
    mids_t0 = {
        "xyz:NVDA": 130.0,
        "xyz:TSLA": 360.0,
        "xyz:PLTR": 180.0,
        "xyz:CL": 70.0,
        "xyz:SILVER": 32.0,
    }
    specs = {
        c: AssetSpec(coin=c, sz_decimals=2, max_leverage=20, only_isolated=True, growth_mode=True)
        for c in coins
    }
    ledger = OrderLedger(default_order_ledger_path(tmp_path))
    adapter = PaperL2QueueAdapter(initial_equity_usd=50_000.0, meta=specs, ledger=ledger)
    core = ExecutionCore(adapter=adapter, ledger=ledger, strategy_id="ll_shadow")
    cfg = LowLatencyRunnerConfig(
        max_quote_age_ms=15_000.0,
        max_feed_stale_ms=10_000.0,
        hip3_growth_only=True,
        dry_run=True,
        min_quote_reprice_interval_ms=5_000.0,
        min_requote_deadband_bps=3.0,
        emergency_reprice_bps=12.0,
    )
    runner = LowLatencyExecutionRunner(
        config=cfg,
        execution_core=core,
        mm_coins=coins,
        as_params=mm.ASParams.retargeted_hip3_growth(
            hip3_growth_only=True,
            min_half_spread_bps=35.0,
            min_edge_bps=35.0,
            max_quoting_half_spread_bps=0.0,
        ),
    )
    rec = ll_cli._ShadowLedgerRecorder(
        execution_core=core,
        summary_path=tmp_path / "hl_order_ledger" / "summary.json",
        shadow_dry_run=True,
        owns_ledger=True,
    )
    try:
        t0 = 1_796_700_000_000
        books_t0 = {c: _make_book(c, mids_t0[c], t0) for c in coins}
        snap0 = _make_snap(books_t0, t0, 1)
        ll_cli._sync_paper_adapter_from_snapshot(adapter, snap0, InstrumentRegistry())

        rep0 = runner.on_snapshot(snap0, now_ms=t0)
        assert rep0.mm_quotes_refreshed == 5
        rec.record_tick(runner=runner, report=rep0, prev_quotes={}, t0_ns=time.perf_counter_ns(), ts_ms=t0)
        s0 = rec.export_summary(now_ms=t0)
        assert s0["open_orders_count"] == 10
        assert s0["alo_submitted_count"] == 10
        assert s0["alo_cancelled_count"] == 0
        assert s0["alo_rejected_count"] == 0
        assert s0["alo_reject_ratio"] == 0.0
        assert s0["mm_quote_cancel_ratio"] == 0.0

        # Active quotes expose bid_reduce_only / ask_reduce_only / reduce_only as SSOT
        for c in coins:
            aq = runner.active_quotes[c]
            assert {"bid_px", "ask_px", "bid_sz", "ask_sz", "bid_reduce_only", "ask_reduce_only", "reduce_only"} <= set(aq)

        initial_decisions = {c: runner.last_decisions[c] for c in coins}
        initial_resting = {c: list(rec.resting_by_coin[c]) for c in coins}

        # Tick 2 (+1s): 4 coins jitter by +1.5 bps (inside hysteresis), ONLY xyz:NVDA jumps +25 bps (emergency!)
        t1 = t0 + 1_000
        books_t1 = {
            c: _make_book(c, mids_t0[c] * (1.0025 if c == "xyz:NVDA" else 1.00015), t1)
            for c in coins
        }
        snap1 = _make_snap(books_t1, t1, 2)
        ll_cli._sync_paper_adapter_from_snapshot(adapter, snap1, InstrumentRegistry())
        prev1 = runner.active_quotes
        rep1 = runner.on_snapshot(snap1, now_ms=t1)
        assert rep1.mm_quotes_refreshed == 1

        # 4 untouched coins MUST NOT overwrite last_decisions before passing hysteresis!
        for c in coins[1:]:
            assert runner.last_decisions[c] == initial_decisions[c]
        assert runner.last_decisions["xyz:NVDA"].bid_px != initial_decisions["xyz:NVDA"].bid_px

        rec.record_tick(runner=runner, report=rep1, prev_quotes=prev1, t0_ns=time.perf_counter_ns(), ts_ms=t1)
        # ONLY xyz:NVDA was cancelled & resubmitted; the other 4 coins kept their exact OIDs!
        assert rec.resting_by_coin["xyz:NVDA"] != initial_resting["xyz:NVDA"]
        for c in coins[1:]:
            assert rec.resting_by_coin[c] == initial_resting[c]

        s1 = rec.export_summary(now_ms=t1)
        assert s1["alo_submitted_count"] == 12  # 10 initial + 2 for xyz:NVDA ONLY (not +10!)
        assert s1["alo_cancelled_count"] == 2   # 2 cancels for xyz:NVDA ONLY
        assert s1["alo_rejected_count"] == 0
        # Real ALO reject ratio is strictly 0.0 (not polluted by planned MM requote cancels!)
        assert s1["alo_reject_ratio"] == 0.0
        assert s1["mm_quote_cancel_ratio"] == pytest.approx(2 / 12, abs=1e-6)
        assert s1["alo_reject_cancel_ratio"] == pytest.approx(2 / 12, abs=1e-6)

        # Record a real ORDER_REJECTED event and verify alo_reject_ratio tracks it separately
        ledger.append_event(
            OrderEventType.ORDER_REJECTED,
            cloid="0xrej1",
            venue="paper_l2",
            strategy_id="ll_shadow",
            coin="xyz:NVDA",
            side="buy",
            tif="Alo",
            limit_px=130.0,
            order_sz=0.25,
            ts_ms=t1 + 50,
        )
        s2 = rec.export_summary(now_ms=t1 + 50)
        assert s2["alo_rejected_count"] == 1
        assert s2["alo_reject_ratio"] == pytest.approx(1 / 12, abs=1e-6)
        assert s2["mm_quote_cancel_ratio"] == pytest.approx(2 / 12, abs=1e-6)

        # Dust-guard in _ShadowLedgerRecorder: non-reduceOnly < $10 skipped, reduceOnly < $10 allowed
        class _FakeRunner:
            active_quotes = {
                "xyz:NVDA": {
                    "coin": "xyz:NVDA",
                    "quoted_ts_ms": t1 + 100,
                    "bid_px": 130.0,
                    "bid_sz": 0.05,  # $6.50 non-reduceOnly -> MUST be skipped
                    "bid_reduce_only": False,
                    "ask_px": 131.0,
                    "ask_sz": 0.05,  # $6.55 reduceOnly -> MUST be allowed
                    "ask_reduce_only": True,
                }
            }
            last_decisions = {}

        fake_rep = replace(rep1, seq=99, mm_quotes_refreshed=1, stale_quotes_cancelled=0)
        rec.record_tick(
            runner=_FakeRunner(),  # type: ignore[arg-type]
            report=fake_rep,
            prev_quotes={},
            t0_ns=time.perf_counter_ns(),
            ts_ms=t1 + 100,
        )
        assert len(rec.resting_by_coin["xyz:NVDA"]) == 1
        assert rec.last_quote_by_coin["xyz:NVDA"] == (None, 0.0, False, 131.0, 0.05, True)
    finally:
        rec.close()


def test_h4_order_ledger_canonical_max_mb_env_with_legacy_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db = tmp_path / "order_ledger.sqlite3"

    # 1. Canonical HL_ORDER_LEDGER_MAX_MB takes precedence over legacy HL_LEDGER_MAX_DB_MB
    monkeypatch.setenv("HL_ORDER_LEDGER_MAX_MB", "25")
    monkeypatch.setenv("HL_LEDGER_MAX_DB_MB", "99")
    with OrderLedger(db) as led1:
        assert led1._max_db_bytes == 25 * 1024 * 1024

    # 2. Explicit canonical 0 disables rotation even if legacy env is set
    monkeypatch.setenv("HL_ORDER_LEDGER_MAX_MB", "0")
    monkeypatch.setenv("HL_LEDGER_MAX_DB_MB", "25")
    with OrderLedger(db) as led2:
        assert led2._max_db_bytes == 0

    # 3. Fallback to legacy HL_LEDGER_MAX_DB_MB when canonical is absent
    monkeypatch.delenv("HL_ORDER_LEDGER_MAX_MB", raising=False)
    monkeypatch.setenv("HL_LEDGER_MAX_DB_MB", "18")
    with OrderLedger(db) as led3:
        assert led3._max_db_bytes == 18 * 1024 * 1024


# ===========================================================================
# H5: LowLatencyExecutionRunner parity with mm_paper_queue
#     (HL_MM_MIN_BOOK_SPREAD_BPS, cached calibration.json, toxicity skip/cancel, T-KAN)
# ===========================================================================


def test_h5_low_latency_runner_min_book_spread_calibration_toxicity_and_tkan(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("HL_MM_MIN_BOOK_SPREAD_BPS", raising=False)

    # 1. Default HL_MM_MIN_BOOK_SPREAD_BPS=1.2 (scaled to 1.10 bps for HIP-3 Growth Mode)
    yaml_cfg = ll_cli.load_low_latency_config_from_yaml()
    assert yaml_cfg.min_book_spread_bps == pytest.approx(1.2)

    t0 = 1_796_710_000_000
    runner_default = LowLatencyExecutionRunner(
        config=LowLatencyRunnerConfig(hip3_growth_only=True, dry_run=True),
        mm_coins=["xyz:NVDA"],
    )
    snap_tight = _make_snap({"xyz:NVDA": _make_book("xyz:NVDA", 130.0, t0, spread_bps=0.70)}, t0, 1)
    rep_tight = runner_default.on_snapshot(snap_tight, now_ms=t0)
    assert rep_tight.mm_quotes_refreshed == 0
    assert "xyz:NVDA" not in runner_default.active_quotes
    assert "compressed_book_spread" in str(runner_default.last_decisions["xyz:NVDA"].halt_reason)

    # Wide book (>= 1.10 bps) quotes cleanly
    snap_wide = _make_snap({"xyz:NVDA": _make_book("xyz:NVDA", 130.0, t0 + 100, spread_bps=2.5)}, t0 + 100, 2)
    rep_wide = runner_default.on_snapshot(snap_wide, now_ms=t0 + 100)
    assert rep_wide.mm_quotes_refreshed == 1
    assert "xyz:NVDA" in runner_default.active_quotes

    # 2. Cached calibration.json: applies kappa, implied_min_half_spread_bps, depth_toxicity_bps;
    #    skips toxic_at_calibration==True and calibration_ok==False; cancels on live update!
    cal_dir = tmp_path / "hl_mm_calibration"
    cal_dir.mkdir(parents=True, exist_ok=True)
    cal_path = cal_dir / "calibration.json"
    cal_path.write_text(
        json.dumps(
            {
                "xyz:NVDA": {
                    "coin": "xyz:NVDA",
                    "calibration_ok": True,
                    "toxic_at_calibration": False,
                    "r2_fit": 0.94,
                    "kappa_per_bp": 0.20,
                    "implied_min_half_spread_bps": 4.8,
                    "maker_fee_bps": 0.30,
                    "toxicity_by_depth_bps": {"2": 6.0, "5": 5.5, "10": 4.0},
                },
                "io:TOX": {
                    "coin": "io:TOX",
                    "calibration_ok": False,
                    "toxic_at_calibration": True,
                    "calibration_reject_reason": "high_adverse_fill_share:0.86>=0.75",
                    "r2_fit": 0.91,
                },
                "io:UNCAL": {
                    "coin": "io:UNCAL",
                    "calibration_ok": False,
                    "toxic_at_calibration": False,
                    "calibration_reject_reason": "insufficient_windows:20<50",
                    "r2_fit": 0.40,
                },
            }
        ),
        encoding="utf-8",
    )

    runner_cal = LowLatencyExecutionRunner(
        config=LowLatencyRunnerConfig(hip3_growth_only=True, dry_run=True),
        data_root=tmp_path,
        mm_coins=["xyz:NVDA", "io:TOX", "io:UNCAL"],
    )
    runner_uncal = LowLatencyExecutionRunner(
        config=LowLatencyRunnerConfig(hip3_growth_only=True, dry_run=True),
        mm_coins=["xyz:NVDA"],
    )

    books = {
        "xyz:NVDA": _make_book("xyz:NVDA", 130.0, t0, spread_bps=4.0),
        "io:TOX": _make_book("io:TOX", 50.0, t0, spread_bps=4.0),
        "io:UNCAL": _make_book("io:UNCAL", 40.0, t0, spread_bps=4.0),
    }
    snap_cal = _make_snap(books, t0, 1)
    runner_cal.on_snapshot(snap_cal, now_ms=t0)
    runner_uncal.on_snapshot(snap_cal, now_ms=t0)

    assert list(runner_cal.active_quotes.keys()) == ["xyz:NVDA"]
    assert "toxic_at_calibration" in str(runner_cal.last_decisions["io:TOX"].halt_reason)
    assert "uncalibrated_kappa_fit" in str(runner_cal.last_decisions["io:UNCAL"].halt_reason)
    # Calibrated kappa (0.20), implied_min_half_spread_bps (4.8), and depth_toxicity_bps (~5.5) widen half-spread!
    assert runner_cal.last_decisions["xyz:NVDA"].half_spread_bps > runner_uncal.last_decisions["xyz:NVDA"].half_spread_bps + 2.0

    # Live calibration update marking xyz:NVDA toxic MUST cancel its resting quote on the next tick
    time.sleep(0.01)
    cal_path.write_text(
        json.dumps(
            {
                "xyz:NVDA": {
                    "coin": "xyz:NVDA",
                    "calibration_ok": False,
                    "toxic_at_calibration": True,
                    "calibration_reject_reason": "high_adverse_fill_share:0.88>=0.75",
                    "r2_fit": 0.90,
                }
            }
        ),
        encoding="utf-8",
    )
    snap_after = _make_snap({"xyz:NVDA": _make_book("xyz:NVDA", 130.0, t0 + 200, spread_bps=4.0)}, t0 + 200, 2)
    rep_after = runner_cal.on_snapshot(snap_after, now_ms=t0 + 200)
    assert rep_after.stale_quotes_cancelled >= 1
    assert "xyz:NVDA" not in runner_cal.active_quotes
    assert "toxic_at_calibration" in str(runner_cal.last_decisions["xyz:NVDA"].halt_reason)

    # 3. T-KAN tilt & decay integration in LowLatencyExecutionRunner
    fc = _fit_simple_tkan_model(positive_slope=True)
    tkan_doc = fc.to_dict()
    tkan_doc["warmup_ic_pairs"] = [[float(i) * 0.1, float(i) * 0.1] for i in range(-15, 16) if i != 0]
    tkan_root = tmp_path / "tkan_test"
    (tkan_root / "hl_mm_calibration").mkdir(parents=True, exist_ok=True)
    (tkan_root / "hl_mm_calibration" / "tkan_models.json").write_text(
        json.dumps({"xyz:NVDA": tkan_doc}),
        encoding="utf-8",
    )
    runner_tkan = LowLatencyExecutionRunner(
        config=LowLatencyRunnerConfig(hip3_growth_only=True, dry_run=True),
        data_root=tkan_root,
        mm_coins=["xyz:NVDA"],
    )
    runner_plain = LowLatencyExecutionRunner(
        config=LowLatencyRunnerConfig(hip3_growth_only=True, dry_run=True),
        mm_coins=["xyz:NVDA"],
    )
    imb_book = replace(_make_book("xyz:NVDA", 130.0, t0, spread_bps=4.0), bid_sz1=90.0, ask_sz1=10.0, imbalance5=0.8)
    snap_imb = _make_snap({"xyz:NVDA": imb_book}, t0, 1)
    runner_tkan.on_snapshot(snap_imb, now_ms=t0)
    runner_plain.on_snapshot(snap_imb, now_ms=t0)
    assert runner_tkan.last_decisions["xyz:NVDA"].fair_px > runner_plain.last_decisions["xyz:NVDA"].fair_px

    # Decayed T-KAN monitor with tkan_halt_on_decay=True halts quoting
    decayed_mon = tkan.RollingAlphaDecayMonitor(window_size=50, min_samples=15)
    for k in range(20):
        decayed_mon.update(float(k + 1), -float(k + 1))
    assert decayed_mon.snapshot().decayed is True
    runner_decayed = LowLatencyExecutionRunner(
        config=LowLatencyRunnerConfig(hip3_growth_only=True, dry_run=True),
        mm_coins=["xyz:NVDA"],
        as_params=mm.ASParams.retargeted_hip3_growth(hip3_growth_only=True, tkan_halt_on_decay=True),
        tkan_forecasters={"xyz:NVDA": fc},
        alpha_decay_monitors={"xyz:NVDA": decayed_mon},
    )
    runner_decayed.on_snapshot(snap_imb, now_ms=t0)
    assert "xyz:NVDA" not in runner_decayed.active_quotes
    assert runner_decayed.last_decisions["xyz:NVDA"].halt_reason == "tkan_alpha_decayed"


# ===========================================================================
# H6: Lookahead bug fix in 60s realized markout of mm_paper_queue
# ===========================================================================


def test_h6_mm_paper_queue_60s_markout_uses_previous_resting_last_bid_px(tmp_path: Path) -> None:
    coin = "xyz:NVDA"
    t0 = 1_796_720_000_000
    params = mm.ASParams.retargeted_hip3_growth(
        hip3_growth_only=True,
        min_half_spread_bps=3.0,
        max_quoting_half_spread_bps=25.0,
    )

    # Tick 1: establish resting quote around mid = 100.00 -> saves last_bid_px (~99.96)
    res1 = mm.run_mm_paper_queue_tick(
        tmp_path,
        coins=(coin,),
        params=params,
        snapshots={coin: ([(99.97, 20.0)], [(100.03, 20.0)])},
        now_ms=t0,
        out_subdir="hl_mm_paper_queue",
    )
    resting_bid_t1 = float(res1["summaries"][coin]["last_bid_px"])
    assert 99.80 < resting_bid_t1 < 100.0

    # Tick 2 (+10s): -15 bps downward sweep to mid = 99.85 triggers bid fill without vol-pausing
    res2 = mm.run_mm_paper_queue_tick(
        tmp_path,
        coins=(coin,),
        params=params,
        snapshots={coin: ([(99.82, 20.0)], [(99.88, 20.0)])},
        now_ms=t0 + 10_000,
        out_subdir="hl_mm_paper_queue",
    )
    s2 = res2["summaries"][coin]
    assert s2["fills_count"] >= 1
    pending = s2["pending_60s_markouts"]
    assert len(pending) >= 1
    # Must record Tick 1's resting last_bid_px (~99.96), NOT Tick 2's post-move dec.bid_px (~99.81)!
    assert pending[-1]["side"] == "bid"
    assert float(pending[-1]["fill_px"]) == pytest.approx(resting_bid_t1, abs=1e-6)
    assert float(pending[-1]["fill_px"]) > float(s2["last_bid_px"]) + 0.05

    # Tick 3 (+70s from Tick 2): mid stays 99.85 -> matured 60s realized markout must be negative (~-11 bps),
    # whereas the old lookahead bug (using dec.bid_px ~99.81) would falsely report a positive +3..+4 bps markout!
    res3 = mm.run_mm_paper_queue_tick(
        tmp_path,
        coins=(coin,),
        params=params,
        snapshots={coin: ([(99.82, 20.0)], [(99.88, 20.0)])},
        now_ms=t0 + 80_000,
        out_subdir="hl_mm_paper_queue",
    )
    s3 = res3["summaries"][coin]
    assert s3["realized_60s_fills_count"] >= 1
    assert float(s3["realized_vw_markout_60s_bps"]) < -8.0


# ===========================================================================
# M2.1: quote_lifetimes_ms & quote_placed_ms (no fake 350.0 on paused coins)
# ===========================================================================


def test_m2_quote_lifetimes_ms_excludes_paused_coins_and_records_real_elapsed(tmp_path: Path) -> None:
    coin_paused = "xyz:TSLA"
    coin_active = "xyz:NVDA"
    t0 = 1_796_730_000_000

    # 1. Paused coin (require_fresh_calibration=True, no calibration.json) with quote_refresh_ms=350.0
    paused_dir = tmp_path / "paused"
    params_paused = mm.ASParams.retargeted_hip3_growth(
        hip3_growth_only=True,
        require_fresh_calibration=True,
    )
    for step in range(3):
        res_p = mm.run_mm_paper_queue_tick(
            paused_dir,
            coins=(coin_paused,),
            params=params_paused,
            snapshots={coin_paused: ([(359.90, 20.0)], [(360.10, 20.0)])},
            now_ms=t0 + step * 5_000,
            quote_refresh_ms=350.0,
            out_subdir="hl_mm_paper_queue",
        )
        sp = res_p["summaries"][coin_paused]
        assert sp["paused"] is True
        assert sp["quote_lifetimes_ms"] == []
        assert sp["quote_placed_ms"] is None
        assert sp["quote_lifetime_p50_ms"] == 0.0

    # 2. Active coin with quote_refresh_ms=350.0: records real elapsed ms ONLY on actual cancel/requote/fill/age
    active_dir = tmp_path / "active"
    params_active = mm.ASParams.retargeted_hip3_growth(hip3_growth_only=True)
    r1 = mm.run_mm_paper_queue_tick(
        active_dir,
        coins=(coin_active,),
        params=params_active,
        snapshots={coin_active: ([(129.96, 20.0)], [(130.04, 20.0)])},
        now_ms=t0,
        quote_refresh_ms=350.0,
        out_subdir="hl_mm_paper_queue",
    )
    s1 = r1["summaries"][coin_active]
    assert s1["quote_placed_ms"] == t0
    assert s1["quote_lifetimes_ms"] == []

    # Tick 2 (+100ms < 350ms, unchanged price): quote stays resting, no fake lifetime appended
    r2 = mm.run_mm_paper_queue_tick(
        active_dir,
        coins=(coin_active,),
        params=params_active,
        snapshots={coin_active: ([(129.96, 20.0)], [(130.04, 20.0)])},
        now_ms=t0 + 100,
        quote_refresh_ms=350.0,
        out_subdir="hl_mm_paper_queue",
    )
    s2 = r2["summaries"][coin_active]
    assert s2["quote_placed_ms"] == t0
    assert s2["quote_lifetimes_ms"] == []

    # Tick 3 (+4,500ms, +5 bps mid move -> requoted without pausing): real elapsed 4,500.0 ms recorded (NOT clamped to fake 350.0!)
    r3 = mm.run_mm_paper_queue_tick(
        active_dir,
        coins=(coin_active,),
        params=params_active,
        snapshots={coin_active: ([(130.025, 20.0)], [(130.105, 20.0)])},
        now_ms=t0 + 4_500,
        quote_refresh_ms=350.0,
        out_subdir="hl_mm_paper_queue",
    )
    s3 = r3["summaries"][coin_active]
    assert s3["paused"] is False
    assert s3["quote_lifetimes_ms"] == [4_500.0]
    assert s3["quote_lifetime_p50_ms"] == pytest.approx(4_500.0)
    assert s3["quote_placed_ms"] == t0 + 4_500


# ===========================================================================
# M2.2: bid_half_spread_bps & ask_half_spread_bps (WS + non-WS) + non-WS signed_vpin
# ===========================================================================


def test_m2_asymmetric_half_spreads_persisted_in_ws_and_non_ws_with_vpin(tmp_path: Path) -> None:
    coin = "xyz:NVDA"
    t0 = 1_796_740_000_000
    params = mm.ASParams.retargeted_hip3_growth(
        hip3_growth_only=True,
        max_quoting_half_spread_bps=30.0,
        vpin_min_volume_usd=1_000.0,
    )

    # 1a. Non-WS explicit signed_vpin (+0.85 toxic buy flow -> ask half-spread widens over bid)
    d_explicit = tmp_path / "non_ws_explicit"
    res_buy_tox = mm.run_mm_paper_queue_tick(
        d_explicit,
        coins=(coin,),
        params=params,
        snapshots={coin: ([(129.96, 20.0)], [(130.04, 20.0)])},
        now_ms=t0,
        signed_vpin_by_coin={coin: 0.85},
        out_subdir="hl_mm_paper_queue",
    )
    sb = res_buy_tox["summaries"][coin]
    assert "bid_half_spread_bps" in sb and "ask_half_spread_bps" in sb
    assert sb["ask_half_spread_bps"] > sb["bid_half_spread_bps"] + 1.0

    # 1b. Non-WS automatic signed_vpin from local hl_market_data_bus/snapshot.json recent trades
    d_bus = tmp_path / "non_ws_bus"
    bus_dir = d_bus / "hl_market_data_bus"
    bus_dir.mkdir(parents=True, exist_ok=True)
    (bus_dir / "snapshot.json").write_text(
        json.dumps(
            {
                "recent_trades_by_coin": {
                    coin: [
                        {"time": t0 - 2_000, "side": "A", "px": "130.0", "sz": "30.0"},
                        {"time": t0 - 1_000, "side": "A", "px": "130.0", "sz": "30.0"},
                    ]
                }
            }
        ),
        encoding="utf-8",
    )
    res_sell_tox = mm.run_mm_paper_queue_tick(
        d_bus,
        coins=(coin,),
        params=params,
        snapshots={coin: ([(129.96, 20.0)], [(130.04, 20.0)])},
        now_ms=t0,
        out_subdir="hl_mm_paper_queue",
    )
    ss = res_sell_tox["summaries"][coin]
    assert ss["signed_vpin"] == pytest.approx(-1.0)
    assert ss["bid_half_spread_bps"] > ss["ask_half_spread_bps"] + 1.0

    # 2. WS branch persists bid_half_spread_bps and ask_half_spread_bps asymmetrically
    d_ws = tmp_path / "ws_branch"
    ws_msgs = [
        {
            "channel": "trades",
            "data": [
                {"coin": coin, "side": "B", "px": "130.04", "sz": "40.0", "time": t0},
            ],
        },
        {
            "channel": "l2Book",
            "data": {
                "coin": coin,
                "time": t0 + 200,
                "levels": [
                    [{"px": "129.96", "sz": "20.0"}],
                    [{"px": "130.04", "sz": "20.0"}],
                ],
            },
        },
    ]
    ws_res = asyncio.run(
        mm.run_mm_paper_ws_loop(
            d_ws,
            coins=(coin,),
            params=params,
            ws_messages=ws_msgs,
        )
    )
    sw = ws_res["summaries"][coin]
    assert "bid_half_spread_bps" in sw and "ask_half_spread_bps" in sw
    assert sw["ask_half_spread_bps"] > sw["bid_half_spread_bps"] + 1.0


# ===========================================================================
# M2.3 & M2.4: CalibrationToxicityConfig min_book_spread_bps & legacy <48h backfill
# ===========================================================================


def test_m2_toxicity_min_book_spread_and_calibration_legacy_backfill(tmp_path: Path) -> None:
    cfg = CalibrationToxicityConfig(min_book_spread_bps=1.10)
    tight = evaluate_calibration_toxicity(
        "xyz:TIGHT",
        adverse_fill_share=0.25,
        r2_fit=0.92,
        implied_min_half_spread_bps=1.20,
        median_book_spread_bps=0.75,
        n_windows=60,
        fit_points=6,
        config=cfg,
    )
    assert tight.toxic_at_calibration is True
    assert tight.calibration_ok is False
    assert "compressed_book_spread" in tight.reason

    healthy = evaluate_calibration_toxicity(
        "xyz:NVDA",
        adverse_fill_share=0.25,
        r2_fit=0.92,
        implied_min_half_spread_bps=1.20,
        median_book_spread_bps=1.50,
        n_windows=60,
        fit_points=6,
        config=cfg,
    )
    assert healthy.toxic_at_calibration is False
    assert healthy.calibration_ok is True

    assert is_calibration_entry_healthy({"calibration_ok": True, "median_book_spread_bps": 0.75}, config=cfg) is False
    assert is_calibration_entry_healthy({"calibration_ok": True, "median_book_spread_bps": 1.50}, config=cfg) is True

    # Legacy <48h carry-forward in run_hl_mm_calibration.py must call evaluate_calibration_toxicity when toxic_at_calibration is None
    cap_dir = tmp_path / "hl_mm_calibration"
    cap_dir.mkdir(parents=True, exist_ok=True)
    obs_ms = int(time.time() * 1000) - 3_600_000
    prior_doc = {
        "io:LEGACY_TOX": {
            "coin": "io:LEGACY_TOX",
            "l2_ticks": 300,
            "observed_at_ms": obs_ms,
            "n_windows": 60,
            "fit_points": 6,
            "r2_fit": 0.90,
            "adverse_fill_share": 0.85,
            "implied_min_half_spread_bps": 3.0,
            "median_book_spread_bps": 3.5,
            "is_growth_mode": True,
        },
        "xyz:LEGACY_TIGHT": {
            "coin": "xyz:LEGACY_TIGHT",
            "l2_ticks": 300,
            "observed_at_ms": obs_ms,
            "n_windows": 60,
            "fit_points": 6,
            "r2_fit": 0.92,
            "adverse_fill_share": 0.20,
            "implied_min_half_spread_bps": 1.1,
            "median_book_spread_bps": 0.70,
            "is_growth_mode": True,
        },
        "xyz:LEGACY_OK": {
            "coin": "xyz:LEGACY_OK",
            "l2_ticks": 300,
            "observed_at_ms": obs_ms,
            "n_windows": 60,
            "fit_points": 6,
            "r2_fit": 0.92,
            "adverse_fill_share": 0.20,
            "implied_min_half_spread_bps": 1.4,
            "median_book_spread_bps": 2.8,
            "is_growth_mode": True,
        },
    }
    (cap_dir / "calibration.json").write_text(json.dumps(prior_doc), encoding="utf-8")
    pd.DataFrame(columns=["coin", "best_bid", "best_ask"]).to_parquet(cap_dir / "l2_ticks.parquet", index=False)

    cli_runner = CliRunner()
    res = cli_runner.invoke(
        cal_cli.app,
        [
            "--coins",
            "BTC",
            "--capture-dir",
            str(cap_dir),
            "--reuse-existing",
            "--no-sync-paper-universe",
            "--min-book-spread-bps",
            "1.2",
        ],
    )
    assert res.exit_code == 0, res.output
    saved = json.loads((cap_dir / "calibration.json").read_text(encoding="utf-8"))
    assert saved["io:LEGACY_TOX"]["toxic_at_calibration"] is True
    assert saved["io:LEGACY_TOX"]["calibration_ok"] is False
    assert saved["xyz:LEGACY_TIGHT"]["toxic_at_calibration"] is True
    assert saved["xyz:LEGACY_TIGHT"]["calibration_ok"] is False
    assert "compressed_book_spread" in str(saved["xyz:LEGACY_TIGHT"]["calibration_reject_reason"])
    assert saved["xyz:LEGACY_OK"]["toxic_at_calibration"] is False
    assert saved["xyz:LEGACY_OK"]["calibration_ok"] is True


# ===========================================================================
# M2.5: Post-trade attribution per-fill/per-coin HIP-3 Growth Mode & CLI flag
# ===========================================================================


def test_m2_post_trade_attribution_per_fill_growth_mode_and_cli_flag(tmp_path: Path) -> None:
    audit_path = tmp_path / "audit.jsonl"
    orders = [{"response": {"response": {"data": {"statuses": [{"resting": {"oid": 800 + i}}]}}}} for i in range(25)]
    audit_path.write_text(json.dumps({"orders": orders}) + "\n", encoding="utf-8")

    def _base_snap(fills: list[dict[str, object]]) -> dict[str, object]:
        return {
            "account_address": "0x" + "b" * 40,
            "observed_at_ms": 1_796_750_000_000,
            "fills": fills,
            "funding": [],
            "clearinghouse": {"marginSummary": {"accountValue": "1000.0"}, "assetPositions": []},
            "spot": {"balances": []},
            "open_orders": [],
            "all_mids": {"BTC": 100_000.0, "xyz:NVDA": 100.0, "xyz:GOLD": 2500.0},
        }

    # 1. Auto-detected HIP-3 Growth Mode fill (xyz:NVDA $100 -> 0.1x = $10 eff vol -> 25/10 = 2.5 req/$)
    attr_hip3 = pta.compute_post_trade_attribution(
        _base_snap(
            [{"coin": "xyz:NVDA", "px": "100", "sz": "1.0", "side": "A", "oid": 800, "crossed": False, "fee": "0.003", "closedPnl": "0"}]
        ),
        audit_log_path=audit_path,
        is_growth_mode=False,
    )
    assert attr_hip3.api_reqs_per_usd_vol == pytest.approx(2.5)
    assert "THROTTLE_RISK" in attr_hip3.api_quota_health and "Growth 0.1x" in attr_hip3.api_quota_health

    # 2. Known Standard-fee HIP-3 market (xyz:GOLD $100 -> 1.0x = $100 eff vol -> 0.25 req/$ -> OK)
    attr_std_hip3 = pta.compute_post_trade_attribution(
        _base_snap(
            [{"coin": "xyz:GOLD", "px": "100", "sz": "1.0", "side": "A", "oid": 800, "crossed": False, "fee": "0.03", "closedPnl": "0"}]
        ),
        audit_log_path=audit_path,
        is_growth_mode=False,
    )
    assert attr_std_hip3.api_reqs_per_usd_vol == pytest.approx(0.25)
    assert attr_std_hip3.api_quota_health == "OK"

    # 3. Mixed fills: BTC ($100 * 1.0) + xyz:NVDA ($100 * 0.1) = $110 eff vol -> 25 / 110 = 0.2273 req/$
    attr_mixed = pta.compute_post_trade_attribution(
        _base_snap(
            [
                {"coin": "BTC", "px": "100", "sz": "1.0", "side": "B", "oid": 800, "crossed": False, "fee": "0.015", "closedPnl": "0"},
                {"coin": "xyz:NVDA", "px": "100", "sz": "1.0", "side": "A", "oid": 801, "crossed": False, "fee": "0.003", "closedPnl": "0"},
            ]
        ),
        audit_log_path=audit_path,
        is_growth_mode=False,
    )
    assert attr_mixed.api_reqs_per_usd_vol == pytest.approx(25.0 / 110.0, abs=1e-4)

    # 4. CLI --is-growth-mode wires into compute_post_trade_attribution
    out_dir = tmp_path / "attr_out"
    mock_snap = _base_snap(
        [{"coin": "BTC", "px": "100", "sz": "1.0", "side": "B", "oid": 800, "crossed": False, "fee": "0.015", "closedPnl": "0"}]
    )
    cli_runner = CliRunner()
    with patch.object(attr_cli.pta, "fetch_post_trade_snapshot", return_value=mock_snap):
        res = cli_runner.invoke(
            attr_cli.app,
            [
                "--account-address",
                "0x" + "b" * 40,
                "--audit-log",
                str(audit_path),
                "--output-dir",
                str(out_dir),
                "--is-growth-mode",
            ],
        )
    assert res.exit_code == 0, res.output
    saved_attr = json.loads((out_dir / "attribution.json").read_text(encoding="utf-8"))
    assert saved_attr["api_reqs_per_usd_vol"] == pytest.approx(2.5)
    assert "Growth 0.1x" in saved_attr["api_quota_health"]
