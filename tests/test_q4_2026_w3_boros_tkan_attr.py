"""Wave 3 tests: Boros TTM bounded-payoff hurdle, logit outcome MM, pure-NumPy T-KAN & de-confounded markout."""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
import pytest

from hl_quant import hl_boros_fixed_funding as boros
from hl_quant import hl_lob_tkan as tkan
from hl_quant import hl_mm_avellaneda_stoikov as mm
from hl_quant import hl_post_trade_attribution as pta
from hl_quant import hl_testnet_executor as ex


def test_boros_dynamic_ttm_hurdle_increases_near_expiry() -> None:
    h_28d = boros.compute_boros_ttm_lock_hurdle_apr(28.0, base_edge_apr_pct=2.0, perp_rt_cost_bps=9.0, boros_fee_bps=10.0)
    h_7d = boros.compute_boros_ttm_lock_hurdle_apr(7.0, base_edge_apr_pct=2.0, perp_rt_cost_bps=9.0, boros_fee_bps=10.0)
    h_2d = boros.compute_boros_ttm_lock_hurdle_apr(2.0, base_edge_apr_pct=2.0, perp_rt_cost_bps=9.0, boros_fee_bps=10.0)
    assert h_2d > h_7d > h_28d >= 2.0


def test_logit_outcome_mm_quotes_respect_bounds_jacobian_and_expiry_jump() -> None:
    # 1. Near 50% probability vs near 97% boundary -> Jacobian p*(1-p) compresses probability spread at extremes
    q_mid = mm.compute_logit_outcome_quotes(0.49, 0.51, inventory_contracts=0.0, time_to_expiry_sec=7_200.0)
    q_edge = mm.compute_logit_outcome_quotes(0.96, 0.98, inventory_contracts=0.0, time_to_expiry_sec=7_200.0)
    assert 0.001 <= q_mid.prob_bid < q_mid.prob_ask <= 0.999
    assert 0.001 <= q_edge.prob_bid < q_edge.prob_ask <= 0.999
    assert q_edge.prob_spread < q_mid.prob_spread * 0.35

    # 2. Holding long binary inventory near resolution (60s left) skews reservation down much harder than 4h out
    q_far = mm.compute_logit_outcome_quotes(0.49, 0.51, inventory_contracts=80.0, time_to_expiry_sec=14_400.0)
    q_near = mm.compute_logit_outcome_quotes(0.49, 0.51, inventory_contracts=80.0, time_to_expiry_sec=60.0)
    assert q_near.prob_reservation < q_far.prob_reservation < 0.50


def test_tkan_spline_forecaster_nonlinear_fit_latency_and_alpha_decay_gate() -> None:
    rng = np.random.default_rng(42)
    n = 400
    imb1 = rng.uniform(-1.0, 1.0, size=n)
    imb5 = rng.uniform(-1.0, 1.0, size=n)
    disp = rng.normal(0.0, 1.5, size=n)
    sp = rng.uniform(1.0, 6.0, size=n)
    # Nonlinear saturating LOB relationship + lagged echo
    y_true = 4.0 * np.sign(imb1) * (np.abs(imb1) ** 0.5) + 2.0 * np.tanh(2.5 * imb5) + rng.normal(0.0, 0.4, size=n)

    df = pd.DataFrame(
        {
            "imbalance1": imb1,
            "imbalance5": imb5,
            "micro_disp_bps": disp,
            "spread_bps": sp,
        }
    )
    model = tkan.TemporalKANSplineForecaster(n_knots=7, lags=(0, 1, 3), ridge_alpha=2.0, max_pred_bps=10.0)
    X, names = model.build_lagged_matrix(df)
    meta = model.fit(X[:300], y_true[:300], feature_names=names)
    assert meta["train_ic"] > 0.80

    oos_preds = model.predict_batch(X[300:])
    oos_ic = float(np.corrcoef(oos_preds, y_true[300:])[0, 1])
    assert oos_ic > 0.75

    # Single-tick predict_one matches batch and runs well under 100 us (target < 20 us)
    row0 = X[305]
    assert model.predict_one(row0) == pytest.approx(float(oos_preds[5]), abs=1e-6)
    _ = model.predict_one(row0)  # warm up
    lat_ns: list[int] = []
    for _ in range(500):
        t_start = time.perf_counter_ns()
        _ = model.predict_one(row0)
        lat_ns.append(time.perf_counter_ns() - t_start)
    # The median: one 40 ms pause of the runner alone moves the mean of 500 calls by 80 us.
    assert float(np.median(lat_ns)) / 1_000.0 < 80.0

    imp = model.feature_importance()
    assert sum(imp.values()) == pytest.approx(1.0, abs=1e-3)
    assert imp["imbalance1_lag0"] > imp["spread_bps_lag0"]

    # Alpha-decay monitor scales confidence to 1.0 on strong IC and 0.0 when IC collapses
    mon = tkan.RollingAlphaDecayMonitor(window_size=50, min_samples=15, full_ic_threshold=0.10, zero_ic_threshold=0.0)
    for p_val, r_val in zip(oos_preds[:30], y_true[300:330], strict=False):
        snap = mon.update(float(p_val), float(r_val))
    assert snap.confidence_scale == pytest.approx(1.0)
    assert snap.decayed is False

    # Feed anti-correlated / inverted regime -> confidence decays to 0.0
    for p_val, r_val in zip(oos_preds[:50], -y_true[300:350], strict=False):
        snap = mon.update(float(p_val), float(r_val))
    assert snap.confidence_scale == 0.0
    assert snap.decayed is True

    # Verify compute_as_quotes accepts tkan_tilt_bps cleanly
    spec = ex.AssetSpec("ETH", sz_decimals=4, max_leverage=25)
    bk = mm.L2BookSnapshot("ETH", 1_796_000_000_000, 2499.8, 2500.2, 5.0, 5.0, 0.0, 2500.0, 2500.0, 1.6)
    d0 = mm.compute_as_quotes(bk, spec, inventory_sz=0.0, sigma_tau_bps=8.0, tkan_tilt_bps=0.0)
    d_pos = mm.compute_as_quotes(bk, spec, inventory_sz=0.0, sigma_tau_bps=8.0, tkan_tilt_bps=4.0)
    assert d_pos.fair_px > d0.fair_px


def test_post_trade_attribution_deconfounds_btc_market_drift() -> None:
    t0 = 1_796_000_000_000
    # Build 10 synchronous 1m bars where ETH moves with beta ~ 1.5x BTC, then at fill time BTC drops -20 bps
    # while ETH drops -32 bps -> raw ETH buy markout is -32 bps, but -30 bps is BTC market confounding,
    # leaving only -2 bps true coin-specific adverse selection!
    btc_bars: list[tuple[int, float]] = []
    eth_bars: list[tuple[int, float]] = []
    b_px = 100_000.0
    e_px = 2_500.0
    shocks = [0.001, -0.0015, 0.002, -0.001, 0.0012, -0.0008, 0.0005, -0.0020]
    btc_bars.append((t0, b_px))
    eth_bars.append((t0, e_px))
    for idx, r_b in enumerate(shocks, start=1):
        ts = t0 + idx * 60_000
        b_px = b_px * (1.0 + r_b)
        if idx < len(shocks):
            e_px = e_px * (1.0 + 1.5 * r_b)
        else:
            # Final bar (fill_ms = t0 + 7*60s -> target = t0 + 8*60s): BTC -20 bps, ETH -32 bps
            e_px = e_px * (1.0 - 0.0032)
        btc_bars.append((ts, b_px))
        eth_bars.append((ts, e_px))

    fill_ms = t0 + 7 * 60_000
    fill_eth_px = eth_bars[-2][1]
    snapshot = {
        "account_address": "0x" + "a" * 40,
        "observed_at_ms": t0 + 10 * 60_000,
        "markout_series": {"ETH": eth_bars, "BTC": btc_bars},
        "fills": [
            {
                "coin": "ETH",
                "px": str(fill_eth_px),
                "sz": "1.0",
                "side": "B",
                "oid": 101,
                "time": fill_ms,
                "fee": "0.375",
            }
        ],
        "fills_complete": True,
        "funding": [],
        "clearinghouse": {"marginSummary": {"accountValue": "5000", "totalMarginUsed": "0"}, "withdrawable": "5000"},
        "spot": {},
        "open_orders": [],
        "all_mids": {"ETH": eth_bars[-1][1], "BTC": btc_bars[-1][1]},
        "mark_prices": {"ETH": eth_bars[-1][1], "BTC": btc_bars[-1][1]},
    }
    attr = pta.compute_post_trade_attribution(snapshot)
    assert attr.vw_markout_bps == pytest.approx(-32.0, abs=0.2)
    assert attr.vw_market_confounding_bps == pytest.approx(-30.0, abs=1.0)
    assert attr.vw_deconfounded_markout_bps == pytest.approx(-2.0, abs=1.0)

    md = pta.format_attribution_markdown(attr)
    tg = pta.format_attribution_telegram_rich_html(attr)
    assert "очищ. от BTC" in md
    assert "ex-BTC" in tg
