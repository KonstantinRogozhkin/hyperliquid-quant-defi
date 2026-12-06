from __future__ import annotations

from datetime import datetime, timezone
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import pandas as pd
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


def _make_two_regime_l2_and_trades() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Synthetic L2 + trades stream with a quiet mean-reverting off_hours block and a toxic us_open cascade."""
    rows: list[dict[str, Any]] = []
    trades: list[dict[str, Any]] = []
    rng = np.random.default_rng(42)

    # Regime 1: off_hours benign oscillations (2026-07-08 21:00 UTC -> 17:00 EDT = off_hours)
    t_off = _ts_utc(2026, 7, 8, 21, 0)
    mid = 100.0
    for i in range(180):
        ts = t_off + i * 500
        # Mean-reverting oscillation around 100.0
        osc = 0.04 * math.sin(i * 0.65) + float(rng.normal(0.0, 0.008))
        mid = 100.0 + osc
        half = mid * 3.0 * 1e-4  # 6 bps full spread
        bb = mid - half
        ba = mid + half
        imb = float(np.clip(-osc * 8.0, -0.9, 0.9))
        bsz = 5.0 * (1.0 + 0.5 * imb)
        asz = 5.0 * (1.0 - 0.5 * imb)
        rows.append(
            {
                "recv_ms": ts,
                "best_bid": bb,
                "best_ask": ba,
                "bid_sz1": max(0.5, bsz),
                "ask_sz1": max(0.5, asz),
                "imbalance5": imb,
                "mid_px": mid,
            }
        )
        # Non-adverse two-sided queue touches at BBO
        if i % 3 == 0:
            trades.append({"recv_ms": ts + 100, "side": "sell", "px": bb, "sz": 15.0})
        elif i % 3 == 1:
            trades.append({"recv_ms": ts + 100, "side": "buy", "px": ba, "sz": 15.0})

    # Regime 2: us_open toxic directional sell-off sweeps (2026-07-09 13:45 UTC -> 09:45 EDT = us_open)
    t_open = _ts_utc(2026, 7, 9, 13, 45)
    mid = 100.0
    for i in range(180):
        ts = t_open + i * 500
        # Persistent toxic downward drift punctuated by sharp sweeps
        drift = -0.025 if (i % 4 != 0) else -0.075
        mid = max(50.0, mid + drift)
        half = mid * 3.5 * 1e-4
        bb = mid - half
        ba = mid + half
        rows.append(
            {
                "recv_ms": ts,
                "best_bid": bb,
                "best_ask": ba,
                "bid_sz1": 1.5,
                "ask_sz1": 8.0,
                "imbalance5": -0.75,
                "mid_px": mid,
            }
        )
        # Aggressive sell sweeps crossing below resting bids
        trades.append({"recv_ms": ts + 100, "side": "sell", "px": bb * 0.9992, "sz": 20.0})

    return pd.DataFrame(rows), pd.DataFrame(trades)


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


def test_fit_conditional_mm_calibration_empirical_bayes_shrinkage_and_roundtrip():
    rng = np.random.default_rng(123)
    records: list[dict[str, Any]] = []

    # Well-sampled benign cell (n = 180 >= 30) on PENDLE bid off_hours low_vol
    true_a = 0.60
    true_k = 0.25
    true_as_base = 2.4
    true_as_decay = 0.12
    tau = 5.0
    for delta in (2.0, 4.0, 6.0, 8.0, 10.0, 12.0):
        p_fill = 1.0 - math.exp(-true_a * math.exp(-true_k * delta) * tau)
        as_mean = true_as_base * math.exp(-true_as_decay * delta)
        for _ in range(30):
            is_filled = bool(rng.random() < p_fill)
            records.append(
                {
                    "coin": "PENDLE",
                    "side": "bid",
                    "session_bucket": "off_hours",
                    "vol_regime": "low_vol",
                    "half_spread_bps": delta,
                    "filled": is_filled,
                    "adverse_bps": max(0.0, as_mean + float(rng.normal(0.0, 0.15))) if is_filled else None,
                    "horizon_sec": tau,
                }
            )

    # Sparse extreme cell (n = 6 < 30) on PENDLE bid us_open high_vol
    for delta in (2.0, 4.0, 6.0):
        for _ in range(2):
            records.append(
                {
                    "coin": "PENDLE",
                    "side": "bid",
                    "session_bucket": "us_open",
                    "vol_regime": "high_vol",
                    "half_spread_bps": delta,
                    "filled": True,
                    "adverse_bps": 20.0,
                    "horizon_sec": tau,
                }
            )

    cal = evm.fit_conditional_mm_calibration(records, min_context_samples=30, default_horizon_sec=tau)
    benign_ctx = evm.ConditionalMMContext("PENDLE", "bid", "off_hours", "low_vol")
    sparse_ctx = evm.ConditionalMMContext("PENDLE", "bid", "us_open", "high_vol")
    unseen_same_coin = evm.ConditionalMMContext("PENDLE", "ask", "asia", "normal_vol")
    unseen_other_coin = evm.ConditionalMMContext("WIF", "bid", "asia", "normal_vol")

    benign_cell = cal.resolve(benign_ctx)
    sparse_cell = cal.resolve(sparse_ctx)
    raw_sparse = cal.raw_cells[sparse_ctx.canonical_key()]
    coin_prior = cal.coin_priors["PENDLE"]

    assert benign_cell.source == "context"
    assert benign_cell.shrinkage_weight == pytest.approx(1.0)
    assert benign_cell.sample_count == 180
    assert benign_cell.as_base_bps == pytest.approx(true_as_base, abs=0.7)
    assert benign_cell.k_fill == pytest.approx(true_k, abs=0.12)

    # Sparse cell (n=6 < 30 -> w=0.2) must be strictly shrunk toward PENDLE coin prior
    assert sparse_cell.source == "shrunk_to_coin"
    assert sparse_cell.shrinkage_weight == pytest.approx(6.0 / 30.0)
    assert coin_prior.as_base_bps < sparse_cell.as_base_bps < raw_sparse.as_base_bps

    # Unseen contexts fall back cleanly to coin prior / global prior
    assert cal.resolve(unseen_same_coin).source == "coin_prior"
    assert cal.resolve(unseen_other_coin).source == "global_prior"

    # Serialization round-trip
    restored = evm.ConditionalMMCalibration.from_dict(cal.to_dict())
    assert restored.resolve(benign_ctx) == benign_cell
    assert restored.resolve(sparse_ctx) == sparse_cell


def test_fit_conditional_mm_calibration_from_fills_only_markout_records():
    t0 = _ts_utc(2026, 7, 8, 21, 0)
    fills_only = [
        {
            "coin": "ENA",
            "side": "buy",  # alias for "bid"
            "ts_ms": t0 + i * 2_000,
            "sigma_tau_bps": 6.0,
            "half_spread_bps": 4.0 if i % 2 == 0 else 8.0,
            # markout_5s_bps = delta - AS -> AS = 4 - 1 = 3.0 at d=4; AS = 8 - 6.5 = 1.5 at d=8
            "markout_5s_bps": 1.0 if i % 2 == 0 else 6.5,
        }
        for i in range(40)
    ]
    cal = evm.fit_conditional_mm_calibration(fills_only, min_context_samples=30)
    cell = cal.resolve(evm.ConditionalMMContext("ENA", "bid", "off_hours", "low_vol"))
    assert cell.sample_count == 40
    assert cell.source == "context"
    # Adverse selection decreases with spread (3.0 bps at d=4 vs 1.5 bps at d=8)
    assert cell.as_decay_per_bp > 0.05
    as_at_4 = cell.as_base_bps * math.exp(-cell.as_decay_per_bp * 4.0)
    as_at_8 = cell.as_base_bps * math.exp(-cell.as_decay_per_bp * 8.0)
    assert as_at_4 > as_at_8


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
    assert p50_us < 10.0, f"optimize_quote_ev_half_spread p50={p50_us:.2f} us exceeded 10 us gate"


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

    # Hot-path latency gate must stay strictly < 20 us p50
    bench = mm.benchmark_tick_to_quote_latency(2_000)
    assert bench["p50_us"] < 20.0, f"Default MM p50 latency regressed: {bench}"


def test_compare_mm_model_variants_four_way_harness():
    l2_df, trades_df = _make_two_regime_l2_and_trades()
    spec = AssetSpec("PENDLE", sz_decimals=2, max_leverage=10)
    params = mm.ASParams(
        gamma=0.03,
        kappa=0.35,
        horizon_sec=5.0,
        maker_fee_bps=0.5,
        min_edge_bps=0.5,
        min_half_spread_bps=1.5,
        max_half_spread_bps=12.0,
        base_order_usd=30.0,
        max_inventory_usd=120.0,
        max_session_drawdown_usd=500.0,
        requote_threshold_bps=0.5,
    )

    # Explicit regime calibration: benign off_hours vs toxic us_open sell-off on bids
    benign = evm.ConditionalMMCellParams(
        a_fill=0.85, k_fill=0.22, as_base_bps=0.8, as_decay_per_bp=0.15, sample_count=100, source="context"
    )
    toxic_bid = evm.ConditionalMMCellParams(
        a_fill=0.85, k_fill=0.22, as_base_bps=25.0, as_decay_per_bp=0.01, sample_count=100, source="context"
    )
    cal = evm.ConditionalMMCalibration(
        cells={
            ("PENDLE", "bid", "off_hours", "low_vol"): benign,
            ("PENDLE", "ask", "off_hours", "low_vol"): benign,
            ("PENDLE", "bid", "off_hours", "normal_vol"): benign,
            ("PENDLE", "ask", "off_hours", "normal_vol"): benign,
            ("PENDLE", "bid", "us_open", "low_vol"): toxic_bid,
            ("PENDLE", "bid", "us_open", "normal_vol"): toxic_bid,
            ("PENDLE", "bid", "us_open", "high_vol"): toxic_bid,
            ("PENDLE", "ask", "us_open", "low_vol"): benign,
            ("PENDLE", "ask", "us_open", "normal_vol"): benign,
            ("PENDLE", "ask", "us_open", "high_vol"): benign,
        },
        global_prior=benign,
        min_context_samples=30,
    )

    report = evm.compare_mm_model_variants(
        l2_df,
        spec,
        trades_df=trades_df,
        params=params,
        calibration=cal,
        queue_aware_adverse_fills=True,
    )

    assert set(report["variants"].keys()) == set(evm.MM_COMPARISON_VARIANTS)
    assert report["winner"] in evm.MM_COMPARISON_VARIANTS
    required_metrics = {
        "net_pnl_usd",
        "fills",
        "vw_markout_5s_bps",
        "positive_ev_quote_share",
        "max_abs_inv_usd",
        "sharpe_proxy",
        "p50_latency_us",
    }
    for v_name, m_row in report["variants"].items():
        assert required_metrics.issubset(m_row.keys()), f"Missing keys for {v_name}"
        assert 0.0 <= m_row["positive_ev_quote_share"] <= 1.0
        assert m_row["p50_latency_us"] >= 0.0

    # Conditional markout EV gating skips toxic us_open bids -> strictly higher PnL & positive-EV quote share
    base_m = report["variants"]["as_baseline"]
    cond_m = report["variants"]["as_plus_conditional_markout"]
    assert cond_m["net_pnl_usd"] > base_m["net_pnl_usd"]
    assert cond_m["positive_ev_quote_share"] >= base_m["positive_ev_quote_share"]
    assert cond_m["positive_ev_quote_share"] > 0.90

    # Also verify causal auto-calibration mode (calibration=None, tkan_forecaster=None) runs cleanly end-to-end
    auto_report = evm.compare_mm_model_variants(
        l2_df,
        spec,
        trades_df=trades_df,
        params=params,
        calibration=None,
        tkan_forecaster=None,
        train_split_frac=0.4,
    )
    assert auto_report["causal_split_applied"] is True
    assert set(auto_report["variants"].keys()) == set(evm.MM_COMPARISON_VARIANTS)
    assert auto_report["winner"] in evm.MM_COMPARISON_VARIANTS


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

    # 2. Multi-wave crash breaching stop-loss (exits via taker IOC with taker fee + stop slippage)
    res_sl = wick.simulate_wick_ladder_event(
        event_id="ev_sl",
        coin="SOL",
        ts_ms=t0 + 60_000,
        anchor_px=100.0,
        price_path=[
            (10.0, 93.8, 98.0, 94.0),  # fills all 3 rungs (avg ~ 95.30, stop ~ 93.39)
            (30.0, 91.5, 94.2, 92.0),  # blows through stop-loss
        ],
        cfg=cfg,
    )
    assert res_sl.rungs_filled == 3
    assert res_sl.exit_reason == "stop_loss"
    assert res_sl.exit_order_type == "Ioc"
    assert res_sl.stopped_out is True
    assert res_sl.net_pnl_usd < 0.0
    # Fees include maker entry (1.5 bps) + taker exit (4.5 bps) + stop slippage (8.0 bps)
    assert res_sl.fees_and_slippage_usd > 1.0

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
