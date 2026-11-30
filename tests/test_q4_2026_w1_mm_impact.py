"""Wave 1 tests: MM adverse vs non-adverse fills, asymmetric Broker-Trader toxicity, and concave impact."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from hl_quant import hl_microstructure as ms
from hl_quant import hl_mm_avellaneda_stoikov as mm
from hl_quant import hl_payback as pb
from hl_quant import hl_testnet_executor as ex


def test_mm_calibration_separates_adverse_and_non_adverse_fills() -> None:
    t0 = 1_796_000_000_000
    rows: list[dict[str, float | int]] = []
    # 60 non-overlapping 5s windows (300s at 4Hz = 1200 ticks)
    # Half of windows have directional jumps (adverse), half oscillate (non-adverse)
    mid = 2_000.0
    for w_idx in range(60):
        is_jump = (w_idx % 2) == 1
        drift_per_step = 0.25 if is_jump else 0.0  # +5.0 bps over 20 steps on jump windows
        for sub in range(20):
            ts = t0 + (w_idx * 20 + sub) * 250
            osc = 0.6 * np.sin(sub * 0.9) if not is_jump else 0.0
            cur_mid = mid + sub * drift_per_step + osc
            rows.append({"recv_ms": ts, "best_bid": cur_mid - 0.10, "best_ask": cur_mid + 0.10})
        if is_jump:
            mid += 20 * drift_per_step
    l2_df = pd.DataFrame(rows)

    cal_sep = mm.calibrate_as_arrival_intensity(
        l2_df,
        None,
        coin="ETH",
        window_sec=5.0,
        maker_fee_bps=1.5,
        separate_adverse_fills=True,
        adverse_drift_threshold_bps=1.5,
    )
    cal_raw = mm.calibrate_as_arrival_intensity(
        l2_df,
        None,
        coin="ETH",
        window_sec=5.0,
        maker_fee_bps=1.5,
        separate_adverse_fills=False,
    )
    assert cal_sep.adverse_fill_share > 0.05
    assert cal_sep.kappa_non_adverse_per_bp > 0.0
    assert cal_sep.adverse_term_bps >= cal_raw.adverse_term_bps
    assert cal_sep.implied_min_half_spread_bps == pytest.approx(cal_sep.adverse_term_bps + 1.5, abs=0.011)


def test_mm_paper_queue_tick_avoids_double_fill_on_directional_sweep(tmp_path: Path) -> None:
    cal_dir = tmp_path / "hl_mm_calibration"
    cal_dir.mkdir(parents=True)
    (cal_dir / "calibration.json").write_text(
        json.dumps(
            {
                "ETH": {
                    "calibration_ok": True,
                    "adverse_term_bps": 3.0,
                    "implied_min_half_spread_bps": 4.5,
                    "kappa_non_adverse_per_bp": 0.35,
                    "arrival_a_non_adverse_per_sec": 0.40,
                }
            }
        ),
        encoding="utf-8",
    )
    t0 = 1_796_000_000_000
    snap1 = {"ETH": ([(2_499.5, 5.0)], [(2_500.5, 5.0)])}
    # +20 bps directional upward sweep over 30s -> only resting ask is swept (1 adverse fill, not 2!)
    snap2 = {"ETH": ([(2_504.5, 5.0)], [(2_505.5, 5.0)])}

    r1 = mm.run_mm_paper_queue_tick(tmp_path, coins=("ETH",), snapshots=snap1, now_ms=t0)
    assert r1["summaries"]["ETH"]["fills_count"] >= 1
    assert r1["summaries"]["ETH"]["adverse_fills_count"] == 0

    f_before = r1["summaries"]["ETH"]["fills_count"]
    r2 = mm.run_mm_paper_queue_tick(tmp_path, coins=("ETH",), snapshots=snap2, now_ms=t0 + 30_000)
    eth2 = r2["summaries"]["ETH"]
    assert eth2["fills_count"] - f_before == 1
    assert eth2["adverse_fills_count"] == 1
    assert eth2["inventory_usd"] < 0.0  # short inventory accumulated against upward sweep


def test_l2_replay_queue_aware_adverse_vs_non_adverse_fills() -> None:
    spec = ex.AssetSpec("ETH", sz_decimals=3, max_leverage=25)
    params = mm.ASParams(
        gamma=0.0,
        kappa=1.0,
        base_order_usd=25.0,
        min_order_usd=15.0,
        min_half_spread_bps=2.0,
        maker_fee_bps=1.5,
        min_edge_bps=0.5,
        requote_threshold_bps=5.0,
    )
    t0 = 1_796_000_000_000
    # Spread is 4 bps (half-spread 2 bps) so quotes sit right on BBO (2499.5 / 2500.5) with 10 ETH queue ahead
    l2_df = pd.DataFrame(
        [
            {"recv_ms": t0, "best_bid": 2499.5, "best_ask": 2500.5, "bid_sz1": 10.0, "ask_sz1": 10.0, "imbalance5": 0.0},
            {"recv_ms": t0 + 1_000, "best_bid": 2499.5, "best_ask": 2500.5, "bid_sz1": 10.0, "ask_sz1": 10.0, "imbalance5": 0.0},
            {"recv_ms": t0 + 2_000, "best_bid": 2499.5, "best_ask": 2500.5, "bid_sz1": 10.0, "ask_sz1": 10.0, "imbalance5": 0.0},
            {"recv_ms": t0 + 3_000, "best_bid": 2497.0, "best_ask": 2498.0, "bid_sz1": 10.0, "ask_sz1": 10.0, "imbalance5": 0.0},
        ]
    )
    # Small 0.5 ETH sell at touch (t0+900) does NOT deplete 10 ETH queue; adverse drop at t0+3000 fills p=1.0
    trades_df = pd.DataFrame(
        [
            {"recv_ms": t0 + 900, "side": "sell", "px": 2499.5, "sz": 0.5},
        ]
    )
    sim_legacy, _, _ = mm.simulate_avellaneda_stoikov_on_l2(
        l2_df, spec, trades_df=trades_df, params=params, queue_aware_adverse_fills=False
    )
    sim_strict, fills_strict, _ = mm.simulate_avellaneda_stoikov_on_l2(
        l2_df, spec, trades_df=trades_df, params=params, queue_aware_adverse_fills=True
    )
    assert sim_legacy.buy_fills >= 2  # fills on tiny touch trade AND again after requote
    assert sim_strict.buy_fills == 1  # only fills when price actually sweeps through at t0+3000
    assert fills_strict.iloc[0]["fill_regime"] == "adverse"

    # Conversely, a 12 ETH sell at touch depletes the 10 ETH queue and records a non_adverse fill
    trades_deplete = pd.DataFrame(
        [
            {"recv_ms": t0 + 900, "side": "sell", "px": 2499.5, "sz": 12.0},
        ]
    )
    _, fills_deplete, _ = mm.simulate_avellaneda_stoikov_on_l2(
        l2_df.iloc[:3].copy(), spec, trades_df=trades_deplete, params=params, queue_aware_adverse_fills=True
    )
    assert len(fills_deplete) == 1
    assert fills_deplete.iloc[0]["fill_regime"] == "non_adverse"


def test_broker_trader_asymmetric_informed_flow_surcharge() -> None:
    spec = ex.AssetSpec("ETH", sz_decimals=4, max_leverage=25)
    book = mm.L2BookSnapshot(
        coin="ETH",
        observed_ms=1_796_000_000_000,
        best_bid=2499.8,
        best_ask=2500.2,
        bid_sz1=5.0,
        ask_sz1=5.0,
        imbalance5=0.0,
        mid_px=2500.0,
        microprice=2500.0,
        book_spread_bps=1.6,
    )
    dec_neutral = mm.compute_as_quotes(book, spec, inventory_sz=0.0, sigma_tau_bps=8.0)
    assert dec_neutral.alpha_tox == 0.0
    assert dec_neutral.bid_half_spread_bps == pytest.approx(dec_neutral.ask_half_spread_bps)

    # Strong toxic buy flow (signed_vpin = +0.85) widens ASK much more than BID
    dec_buy_tox = mm.compute_as_quotes(
        book,
        spec,
        inventory_sz=0.0,
        sigma_tau_bps=8.0,
        signed_vpin=0.85,
        rolling_markout_5s_bps=-6.0,
    )
    assert dec_buy_tox.alpha_tox > 0.4
    assert dec_buy_tox.ask_half_spread_bps > dec_buy_tox.bid_half_spread_bps + 2.0
    assert dec_buy_tox.ask_px is not None and dec_neutral.ask_px is not None
    assert dec_buy_tox.ask_px > dec_neutral.ask_px

    # Strong toxic sell flow (signed_vpin = -0.85) widens BID much more than ASK
    dec_sell_tox = mm.compute_as_quotes(
        book,
        spec,
        inventory_sz=0.0,
        sigma_tau_bps=8.0,
        signed_vpin=-0.85,
        rolling_markout_5s_bps=-6.0,
    )
    assert dec_sell_tox.bid_half_spread_bps > dec_sell_tox.ask_half_spread_bps + 2.0


def test_book_replenishment_concave_impact_and_resilience_slicing() -> None:
    t0 = 1_796_000_000_000
    l2_rows = []
    for k in range(80):
        ts = t0 + k * 500
        # Depth drops sharply right after t0+5000 and t0+20000 and recovers 50% in ~2.0s (4 steps)
        d5 = 50_000.0
        for shock_ms in (t0 + 5_000, t0 + 20_000):
            dt = ts - shock_ms
            if 0 <= dt <= 6_000:
                d5 = 20_000.0 + 30_000.0 * (1.0 - np.exp(-dt / 2_800.0))
        mid = 100.0 * (1.0 + 0.0005 * (k / 80.0))
        l2_rows.append(
            {
                "recv_ms": ts,
                "coin": "HYPE",
                "best_bid": mid - 0.02,
                "best_ask": mid + 0.02,
                "mid_px": mid,
                "spread_bps": 4.0,
                "bid_usd1": d5 * 0.3,
                "ask_usd1": d5 * 0.3,
                "bid_usd5": d5,
                "ask_usd5": d5,
                "imbalance5": 0.0,
            }
        )
    tr_rows = []
    for j in range(12):
        ts_tr = t0 + 2_000 + j * 2_500
        q = 15_000.0 if ts_tr in (t0 + 4_500, t0 + 19_500) else (500.0 + j * 250.0)
        tr_rows.append({"recv_ms": ts_tr, "coin": "HYPE", "side": "buy", "px": 100.02, "sz": q / 100.0, "notional_usd": q})
    # Exact impulse timestamps at shock_ms
    tr_rows.append({"recv_ms": t0 + 5_000, "coin": "HYPE", "side": "buy", "px": 100.02, "sz": 200.0, "notional_usd": 20_000.0})
    tr_rows.append({"recv_ms": t0 + 20_000, "coin": "HYPE", "side": "buy", "px": 100.04, "sz": 200.0, "notional_usd": 20_000.0})

    res = ms.estimate_book_replenishment_and_concave_impact(pd.DataFrame(l2_rows), pd.DataFrame(tr_rows))
    assert 0.5 <= res["replenishment_half_life_sec"] <= 4.0
    assert 0.35 <= res["concave_impact_eta"] <= 0.85

    # Concave impact is sublinear: 4x order size produces ~2x impact at eta=0.5
    imp_1k = pb.estimate_concave_impact_bps(1_000.0, 10_000.0, sigma_bps=20.0, eta=0.5)
    imp_4k = pb.estimate_concave_impact_bps(4_000.0, 10_000.0, sigma_bps=20.0, eta=0.5)
    assert imp_4k == pytest.approx(2.0 * imp_1k, rel=1e-2)

    # Resilience child slicing shrinks slice cap on thin books and paces child orders
    orders = ex._emit_sliced_alo_leg(
        "HYPE",
        "buy",
        10.0,
        100.0,
        2,
        reduce_only=False,
        is_full_close=False,
        max_child_usd=1_000.0,
        min_order_usd=15.0,
        top5_depth_usd=1_000.0,  # 20% depth cap -> $200/slice -> 5 slices!
        replenishment_half_life_sec=2.0,
    )
    assert len(orders) == 5
    assert orders[0].recommended_pause_sec == 0.0
    assert orders[1].recommended_pause_sec == pytest.approx(1.5)
    assert orders[1].est_concave_impact_bps > 0.0
