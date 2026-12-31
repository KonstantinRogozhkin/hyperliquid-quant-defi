from __future__ import annotations

from datetime import datetime, timezone
import os
from pathlib import Path
import time
from typing import Any

import numpy as np
import pytest

from hl_quant import hl_mm_avellaneda_stoikov as mm
from hl_quant import hl_mm_ev_model as evm
from hl_quant import hl_spot_perp_arb as spa
from hl_quant import hl_wick_ladder_sandbox as wick
from hl_quant.hl_testnet_executor import AssetSpec


# --------------------------------------------------------------------------- Helpers


def _ts_utc(year: int, month: int, day: int, hour: int, minute: int = 0) -> int:
    return int(datetime(year, month, day, hour, minute, tzinfo=timezone.utc).timestamp() * 1000)


def _flat_book(
    mid: float,
    spread_bps: float = 2.0,
    depth_usd: float = 250_000.0,
) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    half = mid * (spread_bps / 2.0) / 1e4
    bid_px = mid - half
    ask_px = mid + half
    sz = depth_usd / mid
    return [(bid_px, sz)], [(ask_px, sz)]


# --------------------------------------------------------------------------- Wave 7 P1: Conditional MM Quote-EV


def test_session_bucket_and_vol_regime_classification():
    # Summer EDT (UTC-4): 13:45 UTC = 09:45 ET -> us_open
    assert evm.classify_session_bucket(_ts_utc(2026, 7, 8, 13, 45)) == "us_open"
    # Summer EDT: 16:00 UTC = 12:00 ET -> us_regular
    assert evm.classify_session_bucket(_ts_utc(2026, 7, 8, 16, 0)) == "us_regular"
    # UTC 03:00 Wednesday -> asia
    assert evm.classify_session_bucket(_ts_utc(2026, 7, 8, 3, 0)) == "asia"
    # Summer EDT: 21:30 UTC = 17:30 ET -> off_hours
    assert evm.classify_session_bucket(_ts_utc(2026, 7, 8, 21, 30)) == "off_hours"
    # Saturday 15:00 UTC -> weekend
    assert evm.classify_session_bucket(_ts_utc(2026, 7, 11, 15, 0)) == "weekend"

    assert evm.classify_vol_regime(4.5) == "low_vol"
    assert evm.classify_vol_regime(8.0) == "normal_vol"
    assert evm.classify_vol_regime(19.9) == "normal_vol"
    assert evm.classify_vol_regime(20.0) == "high_vol"
    assert evm.classify_vol_regime(float("nan")) == "low_vol"


def test_conditional_calibration_lookup_hierarchy_and_roundtrip() -> None:
    """``resolve``: context cell, then coin prior, then global prior; the JSON form keeps all three."""
    cell = evm.ConditionalMMCellParams(
        a_fill=0.6, k_fill=0.25, as_base_bps=2.4, as_decay_per_bp=0.12, sample_count=180, shrinkage_weight=1.0, source="context"
    )
    coin_prior = evm.ConditionalMMCellParams(as_base_bps=3.0, sample_count=186, source="coin_prior")
    cal = evm.ConditionalMMCalibration(
        cells={("PENDLE", "bid", "off_hours", "low_vol"): cell},
        coin_priors={"PENDLE": coin_prior},
        min_context_samples=25,
        total_samples=186,
    )
    restored = evm.ConditionalMMCalibration.from_dict(cal.to_dict())
    assert restored == cal
    for c in (cal, restored):
        assert c.resolve(evm.ConditionalMMContext("PENDLE", "bid", "off_hours", "low_vol")) == cell
        # side aliases and the case of the coin do not matter
        assert c.resolve(evm.ConditionalMMContext(" pendle", "Buy", "off_hours", "low_vol")) == cell
        assert c.resolve(evm.ConditionalMMContext("PENDLE", "ask", "asia", "normal_vol")) == coin_prior
        assert c.resolve(evm.ConditionalMMContext("WIF", "bid", "asia", "normal_vol")).source == "global_prior"
    with pytest.raises(ValueError):
        evm.ConditionalMMContext("PENDLE", "hold", "off_hours", "low_vol")


def test_optimize_quote_ev_behavior_refusal_tkan_tilt_and_latency():
    benign_cell = evm.ConditionalMMCellParams(
        a_fill=0.80,
        k_fill=0.22,
        as_base_bps=1.50,
        as_decay_per_bp=0.15,
        sample_count=100,
        shrinkage_weight=1.0,
        source="context",
    )
    toxic_cell = evm.ConditionalMMCellParams(
        a_fill=0.80,
        k_fill=0.22,
        as_base_bps=22.0,
        as_decay_per_bp=0.01,
        sample_count=100,
        shrinkage_weight=1.0,
        source="context",
    )
    cal = evm.ConditionalMMCalibration(
        cells={
            ("PENDLE", "bid", "off_hours", "low_vol"): benign_cell,
            ("PENDLE", "ask", "off_hours", "low_vol"): benign_cell,
            ("PENDLE", "bid", "us_open", "high_vol"): toxic_cell,
            ("PENDLE", "ask", "us_open", "high_vol"): benign_cell,
        },
        min_context_samples=30,
    )

    benign_ctx = evm.ConditionalMMContext("PENDLE", "bid", "off_hours", "low_vol")
    toxic_ctx = evm.ConditionalMMContext("PENDLE", "bid", "us_open", "high_vol")

    dec_ok = evm.optimize_quote_ev_half_spread(
        cal,
        benign_ctx,
        maker_fee_bps=0.30,
        sigma_tau_bps=6.0,
        inventory_frac=0.0,
        gamma=0.03,
        horizon_sec=10.0,
        min_half_spread_bps=1.5,
        max_half_spread_bps=20.0,
    )
    assert dec_ok.should_quote is True
    assert dec_ok.expected_ev_bps > 0.0
    assert 1.5 <= dec_ok.optimal_half_spread_bps <= 20.0
    assert 0.0 < dec_ok.fill_prob <= 1.0

    # Toxic adverse selection overwhelms max_half_spread -> strict EV refusal
    dec_refuse = evm.optimize_quote_ev_half_spread(
        cal,
        toxic_ctx,
        maker_fee_bps=1.5,
        sigma_tau_bps=24.0,
        inventory_frac=0.0,
        gamma=0.05,
        horizon_sec=10.0,
        min_half_spread_bps=2.5,
        max_half_spread_bps=12.0,
    )
    assert dec_refuse.expected_ev_bps <= 0.0
    assert dec_refuse.should_quote is False

    # Bullish T-KAN tilt boosts BID EV and reduces ASK EV
    dec_bid_bull = evm.optimize_quote_ev_half_spread(
        cal,
        benign_ctx,
        maker_fee_bps=0.30,
        sigma_tau_bps=6.0,
        inventory_frac=0.0,
        gamma=0.03,
        horizon_sec=10.0,
        min_half_spread_bps=1.5,
        max_half_spread_bps=20.0,
        tkan_tilt_bps=2.0,
    )
    dec_ask_bull = evm.optimize_quote_ev_half_spread(
        cal,
        evm.ConditionalMMContext("PENDLE", "ask", "off_hours", "low_vol"),
        maker_fee_bps=0.30,
        sigma_tau_bps=6.0,
        inventory_frac=0.0,
        gamma=0.03,
        horizon_sec=10.0,
        min_half_spread_bps=1.5,
        max_half_spread_bps=20.0,
        tkan_tilt_bps=2.0,
    )
    assert dec_bid_bull.expected_ev_bps > dec_ok.expected_ev_bps > dec_ask_bull.expected_ev_bps

    # Asymmetric inventory risk: heavy long penalizes BID (accumulating) but leaves ASK (unloading) risk_cost=0
    dec_long_bid = evm.optimize_quote_ev_half_spread(
        cal,
        benign_ctx,
        maker_fee_bps=0.30,
        sigma_tau_bps=12.0,
        inventory_frac=0.9,
        gamma=0.04,
        horizon_sec=10.0,
        min_half_spread_bps=1.5,
        max_half_spread_bps=20.0,
    )
    dec_long_ask = evm.optimize_quote_ev_half_spread(
        cal,
        evm.ConditionalMMContext("PENDLE", "ask", "off_hours", "low_vol"),
        maker_fee_bps=0.30,
        sigma_tau_bps=12.0,
        inventory_frac=0.9,
        gamma=0.04,
        horizon_sec=10.0,
        min_half_spread_bps=1.5,
        max_half_spread_bps=20.0,
    )
    assert dec_long_bid.risk_cost_bps > 1.0
    assert dec_long_ask.risk_cost_bps == 0.0

    # Latency gate: single call < 10 us p50
    lat_ns: list[int] = []
    for _ in range(3_000):
        t0 = time.perf_counter_ns()
        evm.optimize_quote_ev_half_spread(
            cal,
            benign_ctx,
            maker_fee_bps=0.30,
            sigma_tau_bps=6.0,
            inventory_frac=0.2,
            gamma=0.03,
            horizon_sec=10.0,
            min_half_spread_bps=1.5,
            max_half_spread_bps=20.0,
            grid_points=9,
        )
        lat_ns.append(time.perf_counter_ns() - t0)
    p50_us = float(np.percentile(np.asarray(lat_ns, dtype=np.float64) / 1000.0, 50))
    gate_us = 20.0 if os.environ.get("CI") else 10.0
    assert p50_us < gate_us, f"optimize_quote_ev_half_spread p50={p50_us:.2f} us exceeded {gate_us:.0f} us gate"


def test_compute_as_quotes_opt_in_conditional_ev_hook_and_latency_gate():
    spec = AssetSpec("PENDLE", sz_decimals=0, max_leverage=10)
    params = mm.ASParams(
        maker_fee_bps=1.5,
        min_half_spread_bps=2.5,
        max_half_spread_bps=12.0,
        base_order_usd=30.0,
        max_inventory_usd=100.0,
    )
    ts_us_open = _ts_utc(2026, 7, 9, 13, 45)
    book = mm.L2BookSnapshot(
        coin="PENDLE",
        observed_ms=ts_us_open,
        best_bid=4.997,
        best_ask=5.003,
        bid_sz1=100.0,
        ask_sz1=100.0,
        imbalance5=0.0,
        mid_px=5.0,
        microprice=5.0,
        book_spread_bps=12.0,
    )

    # Default path (conditional_ev_cal=None) produces active quotes
    dec_default = mm.compute_as_quotes(book, spec, inventory_sz=0.0, sigma_tau_bps=22.0, params=params)
    assert dec_default.halt_reason is None
    assert dec_default.bid_px is not None and dec_default.ask_px is not None

    # One-sided toxic calibration blocks bid only, keeps ask active
    toxic_bid_cal = evm.ConditionalMMCalibration(
        cells={
            ("PENDLE", "bid", "us_open", "high_vol"): evm.ConditionalMMCellParams(
                a_fill=0.8, k_fill=0.25, as_base_bps=25.0, as_decay_per_bp=0.01, sample_count=80, source="context"
            ),
            ("PENDLE", "ask", "us_open", "high_vol"): evm.ConditionalMMCellParams(
                a_fill=0.8, k_fill=0.25, as_base_bps=0.5, as_decay_per_bp=0.15, sample_count=80, source="context"
            ),
        }
    )
    dec_one_sided = mm.compute_as_quotes(
        book,
        spec,
        inventory_sz=0.0,
        sigma_tau_bps=22.0,
        params=params,
        conditional_ev_cal=toxic_bid_cal,
    )
    assert dec_one_sided.halt_reason is None
    assert dec_one_sided.bid_px is None and dec_one_sided.bid_sz == 0.0
    assert dec_one_sided.ask_px is not None and dec_one_sided.ask_sz > 0.0

    # Two-sided toxic calibration halts quoting with explicit reason
    both_toxic_cal = evm.ConditionalMMCalibration(
        global_prior=evm.ConditionalMMCellParams(
            a_fill=0.8, k_fill=0.25, as_base_bps=30.0, as_decay_per_bp=0.01, sample_count=80, source="global_prior"
        )
    )
    dec_halt = mm.compute_as_quotes(
        book,
        spec,
        inventory_sz=0.0,
        sigma_tau_bps=22.0,
        params=params,
        conditional_ev_cal=both_toxic_cal,
    )
    assert dec_halt.halt_reason == "negative_conditional_ev"
    assert dec_halt.bid_px is None and dec_halt.ask_px is None

    # Hot-path latency gate must stay strictly < 20 us p50 locally (40 us on shared CI runners)
    bench = mm.benchmark_tick_to_quote_latency(2_000)
    gate_us = 40.0 if os.environ.get("CI") else 20.0
    assert bench["p50_us"] < gate_us, f"Default MM p50 latency regressed: {bench}"


# --------------------------------------------------------------------------- Wave 7 P2: Wick Ladder Sandbox


def test_wick_ladder_sandbox_isolation_and_geometric_rungs():
    assert wick.SANDBOX_ONLY is True
    assert wick.AUTOPILOT_ELIGIBLE is False
    assert wick.autopilot_eligible is False

    with pytest.raises(ValueError):
        wick.WickLadderConfig(autopilot_eligible=True)
    with pytest.raises(ValueError):
        wick.WickLadderConfig(sandbox_only=False)

    cfg = wick.WickLadderConfig()
    assert cfg.rungs_pct == (2.5, 4.0, 6.0)
    rungs = wick.build_wick_ladder_rungs(100.0, side="buy", cfg=cfg)
    assert len(rungs) == 3
    assert [r.limit_px for r in rungs] == [97.5, 96.0, 94.0]
    assert all(r.order_type == "Alo" for r in rungs)
    assert sum(r.weight for r in rungs) == pytest.approx(1.0, abs=1e-5)
    assert sum(r.notional_usd for r in rungs) == pytest.approx(cfg.total_ladder_notional_usd, abs=1e-2)
    # Geometric weights strictly increase for deeper wicks
    assert rungs[0].notional_usd < rungs[1].notional_usd < rungs[2].notional_usd


def test_wick_ladder_event_simulation_bounce_stop_and_time_stop():
    cfg = wick.WickLadderConfig(
        rungs_pct=(2.5, 4.0, 6.0),
        total_ladder_notional_usd=1_000.0,
        stop_loss_pct=2.0,
        take_profit_pct=1.8,
        time_stop_sec=300.0,
    )
    t0 = _ts_utc(2026, 7, 10, 12, 0)

    # 1. Clean bounce filling rungs 0 & 1 (-2.5% and -4.0%), then rebounding to take-profit
    res_tp = wick.simulate_wick_ladder_event(
        event_id="ev_tp",
        coin="SOL",
        ts_ms=t0,
        anchor_px=100.0,
        price_path=[
            (10.0, 97.4, 99.5, 97.5),  # fills rung 0 at 97.5
            (25.0, 95.8, 97.5, 96.2),  # fills rung 1 at 96.0 (avg ~ 96.57, stop ~ 94.64, tp ~ 98.31)
            (90.0, 96.3, 98.6, 98.4),  # hits TP
        ],
        cfg=cfg,
    )
    assert res_tp.rungs_filled == 2
    assert res_tp.exit_reason == "take_profit"
    assert res_tp.entry_order_type == "Alo"
    assert res_tp.exit_order_type == "Alo"
    assert res_tp.stopped_out is False
    assert res_tp.net_pnl_usd > 0.0
    assert res_tp.sandbox_only is True and res_tp.autopilot_eligible is False

    # 2. Multi-wave crash breaching stop-loss (exits via taker IOC with taker fee + stop slippage).
    # In conservative price-path order, rungs 0 (97.5) & 1 (96.0) fill (avg ~96.59, stop ~94.66),
    # which triggers BEFORE the deeper rung 2 (94.0) can fill during the drop to 93.8.
    res_sl = wick.simulate_wick_ladder_event(
        event_id="ev_sl",
        coin="SOL",
        ts_ms=t0 + 60_000,
        anchor_px=100.0,
        price_path=[
            (10.0, 93.8, 98.0, 94.0),  # fills rungs 0 & 1 then crosses stop ~94.66 before rung 2 (94.0)
            (30.0, 91.5, 94.2, 92.0),
        ],
        cfg=cfg,
    )
    assert res_sl.rungs_filled == 2
    assert res_sl.filled_rung_indices == (0, 1)
    assert res_sl.exit_reason == "stop_loss"
    assert res_sl.exit_order_type == "Ioc"
    assert res_sl.stopped_out is True
    assert res_sl.net_pnl_usd < 0.0
    # Fees include maker entry (1.5 bps) + taker exit (4.5 bps) + stop slippage (8.0 bps) on rungs 0 & 1
    assert res_sl.fees_and_slippage_usd > 0.5

    # 3. Stagnant wick hitting strict time-stop
    res_ts = wick.simulate_wick_ladder_event(
        event_id="ev_ts",
        coin="ETH",
        ts_ms=t0 + 120_000,
        anchor_px=100.0,
        price_path=[
            (10.0, 97.4, 99.0, 97.6),  # fills rung 0 at 97.5
            (200.0, 97.0, 98.0, 97.5),
            (315.0, 97.1, 97.9, 97.4),  # elapsed 305s >= 300s time-stop
        ],
        cfg=cfg,
    )
    assert res_ts.rungs_filled == 1
    assert res_ts.exit_reason == "time_stop"
    assert res_ts.exit_order_type == "Ioc"
    assert res_ts.hold_sec >= 300.0

    # 4. Conservative intra-bar ordering: both stop and TP breached in same bar -> stop_loss wins
    res_conflict = wick.simulate_wick_ladder_event(
        event_id="ev_conflict",
        coin="BTC",
        ts_ms=t0 + 180_000,
        anchor_px=100.0,
        price_path=[
            (10.0, 97.4, 97.6, 97.5),  # fills rung 0 at 97.5
            (20.0, 92.0, 99.8, 99.5),  # fills rungs 1 & 2 (avg~95.30, stop~93.39, tp~97.02) and breaches BOTH!
        ],
        cfg=cfg,
    )
    assert res_conflict.exit_reason == "stop_loss"
    assert res_conflict.stopped_out is True


def test_wick_ladder_three_mandatory_stress_diagnostics():
    # Diagnostic 1: Ex-Top-5 Cascade PnL (concentration artifact vs genuine broad edge)
    artifact_trades = [
        {"event_id": f"jackpot_{i}", "net_pnl_usd": 400.0, "rungs_filled": 3} for i in range(5)
    ] + [
        {"event_id": f"bleed_{i}", "net_pnl_usd": -40.0, "rungs_filled": 1} for i in range(15)
    ]
    rep_artifact = wick.compute_ex_top_k_cascade_pnl(artifact_trades, k=5)
    assert rep_artifact.total_net_pnl_usd == pytest.approx(1400.0)
    assert rep_artifact.top_k_pnl_usd == pytest.approx(2000.0)
    assert rep_artifact.ex_top_k_net_pnl_usd == pytest.approx(-600.0)
    assert rep_artifact.is_concentrated_artifact is True
    assert rep_artifact.passes_gate is False

    broad_trades = [
        {"event_id": f"steady_{i}", "net_pnl_usd": 35.0, "rungs_filled": 2} for i in range(25)
    ]
    rep_broad = wick.compute_ex_top_k_cascade_pnl(broad_trades, k=5)
    assert rep_broad.total_net_pnl_usd == pytest.approx(875.0)
    assert rep_broad.ex_top_k_net_pnl_usd == pytest.approx(700.0)
    assert rep_broad.top_k_profit_share == pytest.approx(0.2)
    assert rep_broad.is_concentrated_artifact is False
    assert rep_broad.passes_gate is True

    # Diagnostic 2: Cascade clustering within 24h window detecting multi-wave simultaneous stops
    t_base = _ts_utc(2026, 7, 1, 0, 0)
    clustered_events = [
        {"event_id": "w1", "coin": "BTC", "ts_ms": t_base, "stopped_out": True, "rungs_filled": 3, "net_pnl_usd": -25.0},
        {"event_id": "w2", "coin": "ETH", "ts_ms": t_base + 2 * 3_600_000, "stopped_out": True, "rungs_filled": 3, "net_pnl_usd": -30.0},
        {"event_id": "w3", "coin": "SOL", "ts_ms": t_base + 5 * 3_600_000, "stopped_out": True, "rungs_filled": 2, "net_pnl_usd": -22.0},
        # Isolated bounce 5 days later
        {"event_id": "w4", "coin": "BTC", "ts_ms": t_base + 120 * 3_600_000, "stopped_out": False, "rungs_filled": 1, "net_pnl_usd": 18.0},
    ]
    rep_cluster = wick.analyze_cascade_clustering(clustered_events, window_hours=24.0)
    assert rep_cluster.cluster_count == 1
    assert rep_cluster.max_cluster_events == 3
    assert rep_cluster.max_simultaneous_stops == 3
    assert rep_cluster.max_coins_stopped_in_window == 3
    assert rep_cluster.max_rungs_stopped_in_window == 8
    assert rep_cluster.worst_cluster_pnl_usd == pytest.approx(-77.0)
    assert rep_cluster.multi_wave_stop_risk_flagged is True

    # Diagnostic 3: Cross-coin reversal correlation matrix & exposure cap
    base_vec = np.array([0.025, -0.030, 0.018, -0.022, 0.035, -0.015, 0.020, -0.028])
    lockstep_returns = {
        "BTC": base_vec,
        "ETH": base_vec * 1.15 + 0.0005,
        "SOL": base_vec * 1.40 - 0.0004,
        "HYPE": base_vec * 1.30 + 0.0002,
    }
    rep_corr_high = wick.compute_reversal_correlation_matrix(lockstep_returns, max_pairwise_corr=0.70)
    assert rep_corr_high.avg_off_diagonal_corr > 0.98
    assert len(rep_corr_high.high_corr_pairs) == 6
    assert rep_corr_high.effective_independent_bets < 1.1
    assert rep_corr_high.recommended_max_concurrent_coins == 1
    assert rep_corr_high.recommended_exposure_scale < 0.30

    # Orthogonal / uncorrelated reversal returns allow full concurrent ladder slots
    orth_returns = [
        {"BTC": 1.0, "ETH": 0.0, "SOL": 0.0},
        {"BTC": -1.0, "ETH": 0.0, "SOL": 0.0},
        {"BTC": 0.0, "ETH": 1.0, "SOL": 0.0},
        {"BTC": 0.0, "ETH": -1.0, "SOL": 0.0},
        {"BTC": 0.0, "ETH": 0.0, "SOL": 1.0},
        {"BTC": 0.0, "ETH": 0.0, "SOL": -1.0},
    ]
    rep_corr_low = wick.compute_reversal_correlation_matrix(orth_returns, max_pairwise_corr=0.70)
    assert rep_corr_low.high_corr_pairs == []
    assert rep_corr_low.effective_independent_bets == pytest.approx(3.0, abs=0.05)
    assert rep_corr_low.recommended_max_concurrent_coins == 3
    assert rep_corr_low.recommended_exposure_scale == pytest.approx(1.0)

    # Composite sandbox evaluator enforces strict isolation even when all 3 gates fail or pass
    eval_fail = wick.evaluate_wick_ladder_sandbox(clustered_events, coin_returns_by_event=lockstep_returns)
    assert eval_fail["sandbox_only"] is True
    assert eval_fail["autopilot_eligible"] is False
    assert eval_fail["oos_stress_gates_passed"] is False
    assert "multi_wave_cascade_stop_clustering" in eval_fail["blocking_reasons"]
    assert "high_cross_coin_reversal_correlation" in eval_fail["blocking_reasons"]


# --------------------------------------------------------------------------- Wave 7 P2: Live Borrow Verification Gate


def test_verify_live_borrow_availability_selection_and_failure_modes():
    now_ms = _ts_utc(2026, 7, 10, 14, 0)
    quotes = [
        spa.BorrowQuote(
            asset="BTC",
            venue="hyperlend",
            borrow_apr_pct=14.0,
            available_liquidity_usd=250_000.0,
            observed_at_ms=now_ms - 10_000,
            utilization_pct=72.0,
        ),
        spa.BorrowQuote(
            asset="BTC",
            venue="felix",
            borrow_apr_pct=9.25,
            available_liquidity_usd=180_000.0,
            observed_at_ms=now_ms - 20_000,
            utilization_pct=65.0,
        ),
        spa.BorrowQuote(
            asset="ETH",
            venue="hyperlend",
            borrow_apr_pct=6.0,
            available_liquidity_usd=100_000.0,
            observed_at_ms=now_ms - 600_000,  # stale (> 300s)
        ),
        spa.BorrowQuote(
            asset="SOL",
            venue="hyperlend",
            borrow_apr_pct=8.0,
            available_liquidity_usd=5_000.0,  # too thin for 20k
            observed_at_ms=now_ms - 5_000,
        ),
        spa.BorrowQuote(
            asset="HYPE",
            venue="hyperlend",
            borrow_apr_pct=11.0,
            available_liquidity_usd=100_000.0,
            observed_at_ms=now_ms - 5_000,
            utilization_pct=97.5,  # near kink
        ),
        spa.BorrowQuote(
            asset="PAXG",
            venue="hyperlend",
            borrow_apr_pct=4.0,
            available_liquidity_usd=100_000.0,
            observed_at_ms=now_ms - 5_000,
            is_borrowable=False,
        ),
    ]

    # Picks cheapest qualifying venue (felix 9.25% < hyperlend 14.0%) and resolves Unit alias UBTC -> BTC
    res_btc = spa.verify_live_borrow_availability(
        "UBTC",
        required_notional_usd=25_000.0,
        borrow_quotes=quotes,
        max_quote_age_ms=300_000,
        now_ms=now_ms,
    )
    assert res_btc.verified is True
    assert res_btc.borrow_apr_pct == pytest.approx(9.25)
    assert res_btc.venue == "felix"
    assert res_btc.reason == "ok"

    # Stale quote rejected
    res_eth = spa.verify_live_borrow_availability(
        "ETH",
        required_notional_usd=10_000.0,
        borrow_quotes=quotes,
        max_quote_age_ms=300_000,
        now_ms=now_ms,
    )
    assert res_eth.verified is False
    assert res_eth.reason == "stale_borrow_quote"

    # Thin liquidity rejected
    res_sol = spa.verify_live_borrow_availability(
        "SOL",
        required_notional_usd=20_000.0,
        borrow_quotes=quotes,
        now_ms=now_ms,
    )
    assert res_sol.verified is False
    assert res_sol.reason == "insufficient_borrow_liquidity"

    # Over-utilized kink pool rejected
    res_hype = spa.verify_live_borrow_availability(
        "HYPE",
        required_notional_usd=10_000.0,
        borrow_quotes=quotes,
        now_ms=now_ms,
    )
    assert res_hype.verified is False
    assert res_hype.reason == "borrow_utilization_too_high"

    # Frozen / non-borrowable pool rejected
    res_paxg = spa.verify_live_borrow_availability(
        "PAXG",
        required_notional_usd=10_000.0,
        borrow_quotes=quotes,
        now_ms=now_ms,
    )
    assert res_paxg.verified is False
    assert res_paxg.reason == "borrow_disabled"

    # Missing asset rejected
    res_missing = spa.verify_live_borrow_availability(
        "DOGE",
        required_notional_usd=10_000.0,
        borrow_quotes=quotes,
        now_ms=now_ms,
    )
    assert res_missing.verified is False
    assert res_missing.reason == "no_borrow_quotes"


def test_reverse_carry_scan_and_paper_tick_strict_live_borrow_gate(tmp_path: Path):
    now_ms = _ts_utc(2026, 7, 10, 14, 30)

    def make_rev_markets(fund_apr_pct: float = -36.0) -> list[dict[str, Any]]:
        return [
            {
                "base_symbol": "BTC",
                "spot_pair": "@142",
                "spot_token": "UBTC",
                "quote_token": "USDC",
                "is_proxy_hedge": False,
                "spot_mid_px": 60_000.0,
                "spot_day_vol_usd": 30_000_000.0,
                "perp_mark_px": 59_990.0,
                "perp_oracle_px": 60_000.0,
                "funding_rate_h": fund_apr_pct / 100.0 / spa.HOURS_PER_YEAR,
                "perp_day_vol_usd": 2_000_000_000.0,
                "perp_oi_usd": 500_000_000.0,
                "only_isolated": False,
                "max_leverage": 40,
            }
        ]

    def book_fetcher(_coin: str) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
        return _flat_book(60_000.0, spread_bps=2.0, depth_usd=500_000.0)

    # 1. Legacy default (require_verified_live_borrow=False) stays 100% backward-compatible with flat 5%
    cfg_legacy = spa.SpotPerpPaperConfig(
        enable_reverse_carry=True,
        default_spot_borrow_apr_pct=5.0,
        entry_apr_pct=8.0,
        enforce_half_life_gate=False,
    )
    assert cfg_legacy.require_verified_live_borrow is False
    snap_legacy = spa.scan_spot_perp_opportunities(
        cfg=cfg_legacy,
        markets=make_rev_markets(-36.0),
        book_fetcher=book_fetcher,
        hlp_summary=(8.0, 100_000_000.0),
        now_ms=now_ms,
    )
    assert snap_legacy.opportunities[0].eligible is True
    assert snap_legacy.opportunities[0].direction == "reverse"
    assert snap_legacy.opportunities[0].borrow_apr_pct == pytest.approx(5.0)

    # 2. Strict mode WITHOUT borrow quotes rejects reverse carry (refuses to assume flat 5%)
    cfg_strict = spa.SpotPerpPaperConfig(
        enable_reverse_carry=True,
        require_verified_live_borrow=True,
        default_spot_borrow_apr_pct=5.0,
        entry_apr_pct=8.0,
        min_clean_streak=1,
        enforce_half_life_gate=False,
        enforce_settlement_window=False,
        require_hlp_hurdle=False,
        require_capital_adjusted_hurdle=False,
    )
    snap_blocked = spa.scan_spot_perp_opportunities(
        cfg=cfg_strict,
        markets=make_rev_markets(-36.0),
        book_fetcher=book_fetcher,
        hlp_summary=(8.0, 100_000_000.0),
        now_ms=now_ms,
        borrow_quotes=None,
    )
    opp_blocked = snap_blocked.opportunities[0]
    assert opp_blocked.eligible is False
    assert opp_blocked.borrow_verified is False
    assert "unverified_live_borrow:no_borrow_quotes" in opp_blocked.reject_reason

    res_blocked = spa.run_spot_perp_paper_tick(
        state_dir=tmp_path / "strict_blocked",
        cfg=cfg_strict,
        now_ms=now_ms,
        markets=make_rev_markets(-36.0),
        book_fetcher=book_fetcher,
        hlp_summary=(8.0, 100_000_000.0),
        borrow_quotes=None,
    )
    assert res_blocked["state"]["positions"] == {}

    # 3. Strict mode WITH high live borrow APR (30% on -36% funding -> net 6% < 8% entry) rejects on APR!
    high_borrow = [
        spa.BorrowQuote(
            asset="BTC",
            venue="hyperlend",
            borrow_apr_pct=30.0,
            available_liquidity_usd=200_000.0,
            observed_at_ms=now_ms - 5_000,
        )
    ]
    snap_high_b = spa.scan_spot_perp_opportunities(
        cfg=cfg_strict,
        markets=make_rev_markets(-36.0),
        book_fetcher=book_fetcher,
        hlp_summary=(8.0, 100_000_000.0),
        now_ms=now_ms,
        borrow_quotes=high_borrow,
    )
    assert snap_high_b.opportunities[0].borrow_verified is True
    assert snap_high_b.opportunities[0].borrow_apr_pct == pytest.approx(30.0)
    assert snap_high_b.opportunities[0].eligible is False
    assert "apr<8.0%" in snap_high_b.opportunities[0].reject_reason

    # 4. Strict mode WITH verified live 12.5% borrow quote opens reverse position and accrues at live rate
    live_borrow_t0 = [
        spa.BorrowQuote(
            asset="BTC",
            venue="hyperlend",
            borrow_apr_pct=12.5,
            available_liquidity_usd=200_000.0,
            observed_at_ms=now_ms - 15_000,
            utilization_pct=70.0,
        )
    ]
    state_dir = tmp_path / "strict_live"
    res_open = spa.run_spot_perp_paper_tick(
        state_dir=state_dir,
        cfg=cfg_strict,
        now_ms=now_ms,
        markets=make_rev_markets(-36.0),
        book_fetcher=book_fetcher,
        hlp_summary=(8.0, 100_000_000.0),
        borrow_quotes=live_borrow_t0,
    )
    assert "BTC" in res_open["state"]["positions"]
    pos0 = res_open["state"]["positions"]["BTC"]
    assert pos0["direction"] == "reverse"
    assert pos0["borrow_apr_pct"] == pytest.approx(12.5)
    assert pos0["borrow_verified"] is True
    assert pos0["borrow_venue"] == "hyperlend"

    # Next tick 4 hours later with updated live borrow APR 18.0% accrues at 18.0%
    t1_ms = now_ms + 4 * 3_600_000
    live_borrow_t1 = [
        spa.BorrowQuote(
            asset="BTC",
            venue="hyperlend",
            borrow_apr_pct=18.0,
            available_liquidity_usd=200_000.0,
            observed_at_ms=t1_ms - 5_000,
            utilization_pct=78.0,
        )
    ]
    res_t1 = spa.run_spot_perp_paper_tick(
        state_dir=state_dir,
        cfg=cfg_strict,
        now_ms=t1_ms,
        markets=make_rev_markets(-36.0),
        book_fetcher=book_fetcher,
        hlp_summary=(8.0, 100_000_000.0),
        borrow_quotes=live_borrow_t1,
    )
    pos1 = res_t1["state"]["positions"]["BTC"]
    assert pos1["borrow_apr_pct"] == pytest.approx(18.0)
    expected_4h_borrow = pos1["spot_notional_usd"] * (18.0 / 100.0 / spa.HOURS_PER_YEAR) * 4.0
    assert pos1["cum_borrow_usd"] == pytest.approx(expected_4h_borrow, rel=0.02)


# --------------------------------------------------------------------------- Codex PR #151 Regression Tests


def test_codex_compute_as_quotes_rechecks_conditional_ev_at_emitted_price() -> None:
    """Recheck conditional EV after inventory skew, BBO clamping, and tick rounding (exact Codex scenario)."""
    const_as_cell = evm.ConditionalMMCellParams(
        a_fill=0.80,
        k_fill=0.20,
        as_base_bps=5.0,
        as_decay_per_bp=0.0,  # constant 5 bps adverse selection
        sample_count=100,
        shrinkage_weight=1.0,
        source="context",
    )
    cal = evm.ConditionalMMCalibration(
        cells={},
        coin_priors={},
        global_prior=const_as_cell,
        min_context_samples=30,
        total_samples=100,
    )
    spec = AssetSpec("HYPE", sz_decimals=2, max_leverage=10)
    book = mm.L2BookSnapshot(
        coin="HYPE",
        observed_ms=_ts_utc(2026, 7, 8, 21, 0),
        best_bid=99.99,
        best_ask=100.01,
        bid_sz1=100.0,
        ask_sz1=100.0,
        imbalance5=0.0,
        mid_px=100.0,
        microprice=100.0,
        book_spread_bps=2.0,
    )
    params = mm.ASParams()
    # inventory_frac = +0.8 -> inventory_sz = 0.8 * max_inventory_usd / 100.0
    inv_sz = 0.8 * params.max_inventory_usd / 100.0
    dec = mm.compute_as_quotes(
        book,
        spec,
        inventory_sz=inv_sz,
        sigma_tau_bps=20.0,
        params=params,
        conditional_ev_cal=cal,
        conditional_ev_use_adverse=True,
    )
    # Ask clamped to 100.01 (1 bp from mid 100.0) has EV = P_fill*(1 - 1.5 - 5) < 0 -> MUST NOT be emitted!
    assert dec.ask_px is None and dec.ask_sz == 0.0
    # Any emitted bid must ALSO have strictly positive conditional EV at its actual mid-relative distance!
    if dec.bid_px is not None:
        actual_bid_delta = (100.0 - dec.bid_px) / 100.0 * 1e4
        ev_chk = evm.optimize_quote_ev_half_spread(
            cal,
            evm.ConditionalMMContext("HYPE", "bid", "off_hours", "high_vol"),
            maker_fee_bps=params.effective_maker_fee_bps(),
            sigma_tau_bps=20.0,
            inventory_frac=dec.q_norm,
            gamma=params.gamma,
            horizon_sec=params.horizon_sec,
            min_half_spread_bps=actual_bid_delta,
            max_half_spread_bps=actual_bid_delta,
            grid_points=1,
            use_conditional_adverse=True,
        )
        assert ev_chk.should_quote is True


def test_codex_wick_ladder_evaluates_stop_before_filling_deeper_rungs() -> None:
    """Exact Codex path [(0, 97.5), (1, 94.0), (2, 96.0)] must stop out before filling the 94 rung."""
    cfg = wick.WickLadderConfig()
    res = wick.simulate_wick_ladder_event(
        event_id="codex-stop-order-buy",
        coin="SOL",
        ts_ms=_ts_utc(2026, 7, 8, 12, 0),
        anchor_px=100.0,
        price_path=[(0.0, 97.5), (1.0, 94.0), (2.0, 96.0)],
        side="buy",
        cfg=cfg,
    )
    assert res.exit_reason == "stop_loss"
    assert res.stopped_out is True
    assert res.filled_rung_indices == (0, 1)  # rung 2 at 94.0 NEVER fills after stop ~94.64 is crossed!
    assert res.net_pnl_usd < 0.0

    # Symmetric sell-side cascade: [(0, 102.5), (1, 106.0), (2, 104.0)] must stop before 106 rung fills!
    res_sell = wick.simulate_wick_ladder_event(
        event_id="codex-stop-order-sell",
        coin="SOL",
        ts_ms=_ts_utc(2026, 7, 8, 12, 0),
        anchor_px=100.0,
        price_path=[(0.0, 102.5), (1.0, 106.0), (2.0, 104.0)],
        side="sell",
        cfg=cfg,
    )
    assert res_sell.exit_reason == "stop_loss"
    assert res_sell.stopped_out is True
    assert res_sell.filled_rung_indices == (0, 1)
    assert res_sell.net_pnl_usd < 0.0


def test_codex_proxy_borrow_exclusion_and_size_qualified_borrow_quote_recheck(tmp_path: Path) -> None:
    """1) Cross-issuer proxies (XAUT0->PAXG) never satisfy borrow equivalence; 2) Opening applies size-qualified borrow quote & rechecks hurdles."""
    now_ms = _ts_utc(2026, 7, 10, 12, 0)

    # 1. Proxy asset XAUT0 MUST NOT verify against a PAXG borrow quote (whereas UBTC <-> BTC still verifies!)
    paxg_only = [
        spa.BorrowQuote(
            asset="PAXG",
            venue="hyperlend",
            borrow_apr_pct=4.0,
            available_liquidity_usd=500_000.0,
            observed_at_ms=now_ms - 5_000,
        )
    ]
    v_proxy = spa.verify_live_borrow_availability(
        "XAUT0",
        required_notional_usd=10_000.0,
        borrow_quotes=paxg_only,
        now_ms=now_ms,
    )
    assert v_proxy.verified is False
    assert v_proxy.reason == "no_borrow_quotes"

    # Also verify scanner does NOT fall back from XAUT0 to base_symbol=PAXG!
    proxy_markets = [
        {
            "base_symbol": "PAXG",
            "spot_pair": "XAUT0/USDC",
            "spot_token": "XAUT0",
            "is_proxy_hedge": True,
            "only_isolated": False,
            "max_leverage": 10,
            "spot_mid_px": 2500.0,
            "perp_mark_px": 2500.0,
            "perp_oracle_px": 2500.0,
            "funding_rate_h": -36.0 / (spa.HOURS_PER_YEAR * 100.0),
            "spot_day_vol_usd": 5_000_000.0,
            "perp_day_vol_usd": 20_000_000.0,
            "perp_oi_usd": 15_000_000.0,
        }
    ]
    cfg_proxy = spa.SpotPerpPaperConfig(
        starting_capital_usd=100_000.0,
        slot_equity_usd=10_000.0,
        enable_reverse_carry=True,
        allow_proxy_hedges=True,
        require_verified_live_borrow=True,
        entry_apr_pct=8.0,
        min_clean_streak=1,
        enforce_settlement_window=False,
        use_24h_ewma_roe_hurdle=False,
        require_hlp_hurdle=False,
        require_capital_adjusted_hurdle=False,
        require_7d_funding_stability=False,
        enforce_half_life_gate=False,
        use_alo_maker_execution=False,
        use_maker_fees=False,
    )
    snap_proxy = spa.scan_spot_perp_opportunities(
        cfg=cfg_proxy,
        markets=proxy_markets,
        book_fetcher=lambda _s: _flat_book(2500.0, spread_bps=2.0, depth_usd=500_000.0),
        hlp_summary=(8.0, 100_000_000.0),
        now_ms=now_ms,
        borrow_quotes=paxg_only,
    )
    assert snap_proxy.opportunities[0].borrow_verified is False
    assert snap_proxy.opportunities[0].eligible is False
    assert "unverified_live_borrow:no_borrow_quotes" in snap_proxy.opportunities[0].reject_reason

    # 2. Size-qualified borrow quote re-check at opening (exact Codex scenario):
    # Slot = $14,000 scanned at default 2x (clip=$9,333) accepts cheap 5% quote ($10,000 liquidity),
    # while opening at 3.75x tier leverage requires ~$11,053 notional -> falls through to expensive 45% quote!
    btc_rev_markets = [
        {
            "base_symbol": "BTC",
            "spot_pair": "UBTC/USDC",
            "spot_token": "UBTC",
            "is_proxy_hedge": False,
            "only_isolated": False,
            "max_leverage": 40,
            "spot_mid_px": 100_000.0,
            "perp_mark_px": 100_000.0,
            "perp_oracle_px": 100_000.0,
            "funding_rate_h": -36.0 / (spa.HOURS_PER_YEAR * 100.0),
            "spot_day_vol_usd": 50_000_000.0,
            "perp_day_vol_usd": 200_000_000.0,
            "perp_oi_usd": 100_000_000.0,
        }
    ]
    cfg_size = spa.SpotPerpPaperConfig(
        starting_capital_usd=100_000.0,
        slot_equity_usd=14_000.0,
        target_perp_leverage=2.0,
        use_tier_based_leverage=True,
        enable_reverse_carry=True,
        require_verified_live_borrow=True,
        entry_apr_pct=8.0,
        min_clean_streak=1,
        enforce_settlement_window=False,
        use_24h_ewma_roe_hurdle=False,
        require_hlp_hurdle=False,
        require_capital_adjusted_hurdle=False,
        require_7d_funding_stability=False,
        enforce_half_life_gate=False,
        use_alo_maker_execution=False,
        use_maker_fees=False,
        min_roe_excess_over_reserve_apr_pct=0.0,
    )
    # Case 2A: Larger size forces 45% borrow APR (> 36% funding) -> MUST reject instead of opening at 5%!
    expensive_quotes = [
        spa.BorrowQuote(
            asset="BTC",
            venue="cheap_small",
            borrow_apr_pct=5.0,
            available_liquidity_usd=10_000.0,
            observed_at_ms=now_ms - 5_000,
        ),
        spa.BorrowQuote(
            asset="BTC",
            venue="expensive_deep",
            borrow_apr_pct=45.0,
            available_liquidity_usd=500_000.0,
            observed_at_ms=now_ms - 5_000,
        ),
    ]
    res_rej = spa.run_spot_perp_paper_tick(
        state_dir=tmp_path / "size_rej",
        cfg=cfg_size,
        now_ms=now_ms,
        markets=btc_rev_markets,
        book_fetcher=lambda _s: _flat_book(100_000.0, spread_bps=2.0, depth_usd=500_000.0),
        hlp_summary=(8.0, 100_000_000.0),
        borrow_quotes=expensive_quotes,
    )
    assert "BTC" not in res_rej["state"]["positions"]
    assert any("size_borrow_apr=45.00%" in str(r.get("detail") or "") for r in res_rej["state"]["recent_gate_rejections"])

    # Case 2B: Larger size selects an 18% quote that still passes hurdles -> MUST persist 18% & deep venue (NOT 5%)!
    moderate_quotes = [
        spa.BorrowQuote(
            asset="BTC",
            venue="cheap_small",
            borrow_apr_pct=5.0,
            available_liquidity_usd=10_000.0,
            observed_at_ms=now_ms - 5_000,
        ),
        spa.BorrowQuote(
            asset="BTC",
            venue="moderate_deep",
            borrow_apr_pct=18.0,
            available_liquidity_usd=500_000.0,
            observed_at_ms=now_ms - 5_000,
        ),
    ]
    res_ok = spa.run_spot_perp_paper_tick(
        state_dir=tmp_path / "size_ok",
        cfg=cfg_size,
        now_ms=now_ms,
        markets=btc_rev_markets,
        book_fetcher=lambda _s: _flat_book(100_000.0, spread_bps=2.0, depth_usd=500_000.0),
        hlp_summary=(8.0, 100_000_000.0),
        borrow_quotes=moderate_quotes,
    )
    assert "BTC" in res_ok["state"]["positions"]
    pos_ok = res_ok["state"]["positions"]["BTC"]
    assert pos_ok["borrow_apr_pct"] == pytest.approx(18.0)
    assert pos_ok["borrow_venue"] == "moderate_deep"
    assert res_ok["trades_this_tick"][0]["borrow_apr_pct"] == pytest.approx(18.0)


def test_codex_ex_top_k_aggregates_by_event_and_missing_correlation_blocks_stress_gate() -> None:
    """Codex P2: (1) ex-top-k aggregates multi-coin trades by event_id before stripping top K; (2) missing correlation blocks oos_stress_gates_passed."""
    # Exact Codex concentration example: 4 profitable cascades with 3x $100 trades each + 10 separate -$10 losing cascades
    multi_coin_trades: list[dict[str, Any]] = []
    t_base = _ts_utc(2026, 7, 1, 0, 0)
    for c_idx in range(4):
        for coin in ("BTC", "ETH", "SOL"):
            multi_coin_trades.append(
                {
                    "event_id": f"cascade_{c_idx}",
                    "coin": coin,
                    "ts_ms": t_base + c_idx * 48 * 3_600_000,
                    "rungs_filled": 2,
                    "net_pnl_usd": 100.0,
                    "stopped_out": False,
                }
            )
    for l_idx in range(10):
        multi_coin_trades.append(
            {
                "event_id": f"loss_{l_idx}",
                "coin": "BTC",
                "ts_ms": t_base + (5 + l_idx) * 48 * 3_600_000,
                "rungs_filled": 1,
                "net_pnl_usd": -10.0,
                "stopped_out": True,
            }
        )
    rep = wick.compute_ex_top_k_cascade_pnl(multi_coin_trades, k=5)
    assert rep.total_net_pnl_usd == pytest.approx(1_100.0)
    # Stripping the top 5 cascade EVENTS removes all 4 profitable cascades ($1,200) + 1 loss (-$10) -> remaining = -$90 <= 0!
    assert rep.ex_top_k_net_pnl_usd == pytest.approx(-90.0)
    assert rep.passes_gate is False
    assert rep.is_concentrated_artifact is True

    # Exact Codex missing-correlation example: 12 profitable BTC/ETH events spaced 2 days apart, coin_returns_by_event=None
    clean_multi_coin = [
        {
            "event_id": f"ev_{i}",
            "coin": "BTC" if i % 2 == 0 else "ETH",
            "ts_ms": t_base + i * 48 * 3_600_000,
            "rungs_filled": 2,
            "net_pnl_usd": 50.0,
            "stopped_out": False,
        }
        for i in range(12)
    ]
    eval_missing = wick.evaluate_wick_ladder_sandbox(clean_multi_coin, coin_returns_by_event=None)
    assert eval_missing["reversal_correlation_report"] is None
    assert eval_missing["oos_stress_gates_passed"] is False
    assert "missing_cross_coin_reversal_correlation" in eval_missing["blocking_reasons"]

    # Providing orthogonal BTC/ETH returns allows all 3 mandatory stress gates to pass!
    orth_2coin = [{"BTC": 1.0, "ETH": 0.0}, {"BTC": -1.0, "ETH": 0.0}, {"BTC": 0.0, "ETH": 1.0}, {"BTC": 0.0, "ETH": -1.0}]
    eval_complete = wick.evaluate_wick_ladder_sandbox(clean_multi_coin, coin_returns_by_event=orth_2coin)
    assert eval_complete["oos_stress_gates_passed"] is True
    assert eval_complete["blocking_reasons"] == []


def test_verify_live_borrow_falls_back_to_equivalent_alias_when_exact_quote_stale() -> None:
    """Codex P2: stale exact-asset UBTC quote must fall back to fresh qualifying BTC alias quote."""
    now_ms = 1_760_000_000_000
    quotes = [
        spa.BorrowQuote(
            asset="UBTC",
            venue="stale_venue",
            borrow_apr_pct=8.0,
            available_liquidity_usd=250_000.0,
            observed_at_ms=now_ms - 3_600_000,  # stale (1h old)
            utilization_pct=45.0,
        ),
        spa.BorrowQuote(
            asset="BTC",
            venue="fresh_hyperlend",
            borrow_apr_pct=9.5,
            available_liquidity_usd=300_000.0,
            observed_at_ms=now_ms - 10_000,  # fresh (10s old)
            utilization_pct=50.0,
        ),
    ]
    res = spa.verify_live_borrow_availability(
        "UBTC",
        required_notional_usd=50_000.0,
        borrow_quotes=quotes,
        now_ms=now_ms,
        max_quote_age_ms=300_000,
    )
    assert res.verified is True
    assert res.venue == "fresh_hyperlend"
    assert res.reason == "ok"
    assert res.borrow_apr_pct == pytest.approx(9.5)


def test_wick_ladder_enforces_time_stop_before_post_deadline_fills_and_take_profit() -> None:
    """Codex P2: observations arriving after time_stop_sec must close via time_stop before post-deadline fills or TP."""
    cfg = wick.WickLadderConfig(
        rungs_pct=(2.0, 4.0),
        take_profit_pct=1.0,
        stop_loss_pct=5.0,
        time_stop_sec=900.0,
    )
    res_tp = wick.simulate_wick_ladder_event(
        event_id="ev_tp_after_expiry",
        coin="BTC",
        ts_ms=1_760_000_000_000,
        anchor_px=100.0,
        price_path=[(0.0, 97.5), (901.0, 99.5)],
        cfg=cfg,
    )
    assert res_tp.exit_reason == "time_stop"
    assert res_tp.rungs_filled == 1
    assert res_tp.hold_sec == pytest.approx(901.0)

    res_fill = wick.simulate_wick_ladder_event(
        event_id="ev_fill_after_expiry",
        coin="BTC",
        ts_ms=1_760_000_000_000,
        anchor_px=100.0,
        price_path=[(0.0, 97.5), (901.0, 96.0)],
        cfg=cfg,
    )
    assert res_fill.exit_reason == "time_stop"
    assert res_fill.rungs_filled == 1  # Rung 2 at 96.0 must NOT fill after expiry!


def test_wick_ladder_sandbox_blocks_empty_or_single_obs_correlation_vectors() -> None:
    """Codex P2: empty/single-obs coin vectors must be flagged as incomplete evidence, not zero correlation."""
    t_base = 1_760_000_000_000
    clean_multi_coin = [
        {
            "event_id": f"ev_{i}",
            "coin": "BTC" if i % 2 == 0 else "ETH",
            "ts_ms": t_base + i * 48 * 3_600_000,
            "rungs_filled": 2,
            "net_pnl_usd": 50.0,
            "stopped_out": False,
        }
        for i in range(12)
    ]
    eval_empty = wick.evaluate_wick_ladder_sandbox(
        clean_multi_coin,
        coin_returns_by_event={"BTC": [], "ETH": []},
    )
    assert eval_empty["oos_stress_gates_passed"] is False
    assert "insufficient_cross_coin_reversal_correlation" in eval_empty["blocking_reasons"]
    assert eval_empty["reversal_correlation_report"]["has_incomplete_evidence"] is True


def test_conditional_ev_reapplies_wide_spread_adverse_pause() -> None:
    """Codex P1: conditional EV spread replacement must not bypass max_quoting_half_spread_bps pause."""
    params = mm.ASParams(
        horizon_sec=5.0,
        default_sigma_bps=10.0,
        max_quoting_half_spread_bps=8.0,
    )
    book = mm.L2BookSnapshot(
        coin="ETH",
        observed_ms=1_760_000_000_000,
        best_bid=2_000.0,
        best_ask=2_000.2,
        bid_sz1=10.0,
        ask_sz1=10.0,
        imbalance5=0.0,
        mid_px=2_000.1,
        microprice=2_000.1,
        book_spread_bps=1.0,
    )
    cal = evm.ConditionalMMCalibration(
        global_prior=evm.ConditionalMMCellParams(
            a_fill=0.4,
            k_fill=0.05,
            as_base_bps=10.0,
            as_decay_per_bp=0.0,
            sample_count=100,
        ),
    )
    dec = mm.compute_as_quotes(
        book=book,
        spec=AssetSpec("ETH", sz_decimals=3, max_leverage=20),
        params=params,
        inventory_sz=0.0,
        sigma_tau_bps=10.0,
        conditional_ev_cal=cal,
        conditional_ev_use_adverse=True,
    )
    assert dec.halt_reason == "wide_spread_adverse_pause"
    assert dec.bid_px is None
    assert dec.ask_px is None


def test_wick_ladder_sandbox_requires_correlation_coverage_for_every_traded_coin() -> None:
    """Codex P2: BTC/ETH trades with SOL/AVAX correlation vectors must be rejected for missing traded-coin coverage."""
    t_base = 1_760_000_000_000
    clean_multi_coin = [
        {
            "event_id": f"ev_{i}",
            "coin": "BTC" if i % 2 == 0 else "ETH",
            "ts_ms": t_base + i * 48 * 3_600_000,
            "rungs_filled": 2,
            "net_pnl_usd": 50.0,
            "stopped_out": False,
        }
        for i in range(12)
    ]
    eval_mismatch = wick.evaluate_wick_ladder_sandbox(
        clean_multi_coin,
        coin_returns_by_event={"SOL": [1.0, -1.0, 0.5, -0.5], "AVAX": [0.5, 0.5, -0.5, -0.5]},
    )
    assert eval_mismatch["oos_stress_gates_passed"] is False
    assert "insufficient_cross_coin_reversal_correlation" in eval_mismatch["blocking_reasons"]


def test_conditional_ev_preserves_stress_widening_overlays() -> None:
    """Codex P1: session_vol_mult and toxicity_mult must widen conditional EV quotes just like baseline AS."""
    params = mm.ASParams(horizon_sec=5.0, default_sigma_bps=10.0, max_half_spread_bps=50.0)
    book = mm.L2BookSnapshot(
        coin="ETH",
        observed_ms=1_760_000_000_000,
        best_bid=2_000.0,
        best_ask=2_000.2,
        bid_sz1=10.0,
        ask_sz1=10.0,
        imbalance5=0.0,
        mid_px=2_000.1,
        microprice=2_000.1,
        book_spread_bps=1.0,
    )
    cal = evm.ConditionalMMCalibration(
        global_prior=evm.ConditionalMMCellParams(
            a_fill=0.4,
            k_fill=0.10,
            as_base_bps=2.5,
            as_decay_per_bp=0.08,
            sample_count=100,
        ),
    )
    dec_base = mm.compute_as_quotes(
        book=book,
        spec=AssetSpec("ETH", sz_decimals=3, max_leverage=20),
        params=params,
        inventory_sz=0.0,
        sigma_tau_bps=10.0,
        conditional_ev_cal=cal,
        conditional_ev_use_adverse=True,
    )
    dec_stress = mm.compute_as_quotes(
        book=book,
        spec=AssetSpec("ETH", sz_decimals=3, max_leverage=20),
        params=params,
        inventory_sz=0.0,
        sigma_tau_bps=10.0,
        session_vol_mult=2.0,
        toxicity_mult=1.25,
        conditional_ev_cal=cal,
        conditional_ev_use_adverse=True,
    )
    assert dec_stress.bid_px is not None and dec_stress.ask_px is not None
    assert dec_stress.half_spread_bps > dec_base.half_spread_bps * 2.0


def test_wick_ladder_prices_stop_exit_within_gap_bar_range() -> None:
    """Codex P2: when an OHLC bar gaps past stop_px (e.g. 94.64 -> bar [80, 80, 80]), stop exit must be bounded by bar range."""
    cfg = wick.WickLadderConfig(
        rungs_pct=(2.0, 4.0),
        take_profit_pct=1.8,
        stop_loss_pct=3.0,
        time_stop_sec=900.0,
    )
    res_gap = wick.simulate_wick_ladder_event(
        event_id="ev_gap_stop",
        coin="BTC",
        ts_ms=1_760_000_000_000,
        anchor_px=100.0,
        price_path=[(0.0, 97.5), (1.0, 80.0, 80.0, 80.0)],
        cfg=cfg,
    )
    assert res_gap.exit_reason == "stop_loss"
    assert res_gap.exit_px == pytest.approx(80.0)
    assert res_gap.return_bps < -1_500.0


def test_wick_ladder_sandbox_blocks_zero_variance_correlation_vectors() -> None:
    """Codex P2: constant zero-variance coin vectors have undefined Pearson correlation and must block the composite gate."""
    t_base = 1_760_000_000_000
    clean_multi_coin = [
        {
            "event_id": f"ev_{i}",
            "coin": "BTC" if i % 2 == 0 else "ETH",
            "ts_ms": t_base + i * 48 * 3_600_000,
            "rungs_filled": 2,
            "net_pnl_usd": 50.0,
            "stopped_out": False,
        }
        for i in range(12)
    ]
    eval_const = wick.evaluate_wick_ladder_sandbox(
        clean_multi_coin,
        coin_returns_by_event={"BTC": [0.0] * 12, "ETH": [0.0] * 12},
    )
    assert eval_const["oos_stress_gates_passed"] is False
    assert "insufficient_cross_coin_reversal_correlation" in eval_const["blocking_reasons"]
    assert eval_const["reversal_correlation_report"]["has_incomplete_evidence"] is True
    assert ("BTC", "ETH") in [tuple(p) for p in eval_const["reversal_correlation_report"]["insufficient_pairs"]]
