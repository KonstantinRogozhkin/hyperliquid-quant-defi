from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from hl_quant import hl_lob_tkan as tkan
from hl_quant import hl_mm_avellaneda_stoikov as mm
from hl_quant import hl_testnet_executor as ex


def _make_book(coin: str, *, mid: float = 100.0, spread_bps: float = 4.0, ts_ms: int = 1_700_000_000_000) -> mm.L2BookSnapshot:
    half = mid * (spread_bps * 0.5 * 1e-4)
    return mm.L2BookSnapshot(
        coin=coin,
        observed_ms=ts_ms,
        best_bid=mid - half,
        best_ask=mid + half,
        bid_sz1=50.0,
        ask_sz1=50.0,
        imbalance5=0.0,
        mid_px=mid,
        microprice=mid,
        book_spread_bps=spread_bps,
    )


def test_lever9a_dynamic_quoting_floor_and_no_bbo_clamp_below_calibrated() -> None:
    """Dynamic median_book_half_spread >= calibrated_min_half_spread replaces flat 1.10 bps and prevents clamping."""
    params = mm.ASParams.mm_v31_hip3_growth(
        require_book_half_spread_ge_calibrated=True,
        tighten_unloading_quote_on_inventory=True,
        clamp_to_bbo=True,
    )
    spec = mm.AssetSpec(coin="xyz:NVDA", sz_decimals=2, max_leverage=25, growth_mode=True)

    # 1. Book spread is 2.0 bps (> 1.10 flat), half = 1.0 bps < calibrated 2.5 bps -> must halt!
    tight_book = _make_book("xyz:NVDA", mid=100.0, spread_bps=2.0)
    dec_halt = mm.compute_as_quotes(
        tight_book,
        spec,
        inventory_sz=0.0,
        sigma_tau_bps=5.0,
        params=params,
        calibrated_min_half_spread_bps=2.5,
        rolling_median_half_spread_bps=1.0,
    )
    assert dec_halt.halt_reason is not None
    assert dec_halt.halt_reason.startswith("compressed_book_spread:")

    # 2. Book spread is 1.0 bps (< 1.10 flat), half = 0.50 bps >= calibrated 0.40 bps -> allowed!
    ultra_tight_ok = _make_book("xyz:NVDA", mid=100.0, spread_bps=1.0)
    dec_ok = mm.compute_as_quotes(
        ultra_tight_ok,
        spec,
        inventory_sz=0.0,
        sigma_tau_bps=5.0,
        params=params,
        calibrated_min_half_spread_bps=0.40,
        rolling_median_half_spread_bps=0.50,
    )
    assert dec_ok.halt_reason is None
    assert dec_ok.bid_px is not None and dec_ok.ask_px is not None

    # 3. Even with positive inventory + unload tightening + BBO clamping, quotes never clamp below calibrated_min_half
    wide_book = _make_book("xyz:NVDA", mid=100.0, spread_bps=8.0)
    cal_min = 4.0
    dec_inv = mm.compute_as_quotes(
        wide_book,
        spec,
        inventory_sz=0.5,  # 50 USD = 1.67 lots -> triggers unloading side tightening
        sigma_tau_bps=5.0,
        params=params,
        toxicity_mult=1.5,
        calibrated_min_half_spread_bps=cal_min,
        rolling_median_half_spread_bps=4.0,
    )
    assert dec_inv.halt_reason is None
    assert dec_inv.bid_px is not None and dec_inv.ask_px is not None
    bid_dist_bps = (wide_book.mid_px - dec_inv.bid_px) / wide_book.mid_px * 1e4
    ask_dist_bps = (dec_inv.ask_px - wide_book.mid_px) / wide_book.mid_px * 1e4
    assert bid_dist_bps >= cal_min - 1e-6
    assert ask_dist_bps >= cal_min - 1e-6


def test_lever9a_tkan_ic_gating_zeroes_below_0_03_and_universe_scoring() -> None:
    """RollingAlphaDecayMonitor zeroes tkan_tilt_bps when IC < +0.05 (T-KAN v4); universe scoring prefers +IC/+margin."""
    mon = tkan.RollingAlphaDecayMonitor(window_size=30, min_samples=10)
    assert mon.zero_ic_threshold == pytest.approx(0.05)

    # Feed weakly/negatively correlated predictions so IC < 0.03
    rng = np.random.default_rng(7)
    preds = rng.normal(0.0, 1.0, size=20)
    reals = -0.5 * preds + rng.normal(0.0, 0.2, size=20)
    for p, r in zip(preds, reals, strict=True):
        snap = mon.update(float(p), float(r))
    assert snap.rolling_ic < 0.03
    assert snap.confidence_scale == 0.0
    assert snap.decayed is True

    # Verify OnlineTKANEngine zeroes out tilt when monitor is decayed (IC < 0.03)
    fc = tkan.TemporalKANSplineForecaster(lags=(0,))
    df_lob = pd.DataFrame(rng.normal(0.0, 1.0, size=(30, 4)), columns=list(tkan.DEFAULT_LOB_FEATURES))
    X_lag, feat_names = fc.build_lagged_matrix(df_lob)
    fc.fit(X_lag, rng.normal(0.0, 1.0, size=len(X_lag)), feature_names=feat_names)
    eng = tkan.OnlineTKANEngine(forecaster=fc, monitor=mon)
    tilt, d_snap = eng.on_tick(_make_book("xyz:NVDA"), ts_ms=1_700_000_000_000, mid_px=100.0)
    assert d_snap.decayed is True
    assert tilt == 0.0

    # Universe selection: positive-IC + positive-margin coin beats negative-IC coin
    selected = mm.discover_mm_target_coins(
        None,
        include_hip3_growth=True,
        include_mid_liq_alts=True,
        max_coins=2,
        tkan_ic_by_coin={
            "xyz:NVDA": -0.05,
            "xyz:TSLA": 0.09,
            "xyz:AAPL": 0.05,
        },
        as_min_half_spread_by_coin={
            "xyz:NVDA": 2.0,
            "xyz:TSLA": 1.5,
            "xyz:AAPL": 3.0,
        },
        book_spread_by_coin={
            "xyz:NVDA": 6.0,
            "xyz:TSLA": 6.0,
            "xyz:AAPL": 4.0,
        },
    )
    assert selected[0] == "xyz:TSLA"
    assert "xyz:NVDA" not in selected


def test_lever9a_session_vol_throttling_and_horizon_gamma_recalibration() -> None:
    """Retargeted preset uses 5s horizon, gamma=0.08, 1.8x widening in us_open/normal_vol, pause in high_vol."""
    params = mm.ASParams.mm_v31_hip3_growth()
    assert 3.0 <= params.horizon_sec <= 5.0
    assert params.gamma >= 0.08
    assert params.us_open_toxicity_mult == pytest.approx(1.8)
    assert params.normal_vol_toxicity_mult == pytest.approx(1.8)
    assert params.pause_on_high_vol is True

    # Off-hours (22:00 UTC) + low_vol (5 bps): 1.0x, no pause
    ts_off = int(datetime(2026, 12, 3, 22, 0, tzinfo=timezone.utc).timestamp() * 1000)
    m_off, p_off = mm._resolve_session_vol_throttle(ts_off, 5.0, params)
    assert m_off == pytest.approx(1.0)
    assert p_off is None

    # US open (14:45 UTC = 09:45 EST weekday) + low_vol (5 bps): 1.8x
    ts_us = int(datetime(2026, 12, 3, 14, 45, tzinfo=timezone.utc).timestamp() * 1000)
    m_us, p_us = mm._resolve_session_vol_throttle(ts_us, 5.0, params)
    assert m_us == pytest.approx(1.8)
    assert p_us is None

    # Off-hours + normal_vol (12 bps): 1.8x
    m_norm, p_norm = mm._resolve_session_vol_throttle(ts_off, 12.0, params)
    assert m_norm == pytest.approx(1.8)
    assert p_norm is None

    # High_vol (25 bps): paused
    _, p_high = mm._resolve_session_vol_throttle(ts_off, 25.0, params)
    assert p_high is not None and p_high.startswith("high_vol_regime_pause:")


def test_lever9b_universe_parity_oracle_depth_guards_and_ioc_hedge() -> None:
    """Testnet hard-pin, 100% paper/live parity, |mid-oracle|<15bps + L2 depth on both legs, and IOC hedge."""
    assert ex.TESTNET_API_URL == "https://api.hyperliquid-testnet.xyz"

    strict = ex.RiskLimits.strict_testnet_alo()
    assert strict.max_entry_oracle_dev_pct == pytest.approx(0.15)
    assert strict.min_entry_top5_depth_usd >= 5_000.0
    assert strict.enforce_paper_universe_parity is True

    acct = ex.AccountSnapshot(
        equity_usd=1_000.0,
        free_margin_usd=900.0,
        positions_sz={},
        position_notional_usd={},
        open_orders=[],
        observed_at_ms=1_700_000_000_000,
    )
    meta = {
        "BTC": ex.AssetSpec("BTC", sz_decimals=4, max_leverage=25),
        "ETH": ex.AssetSpec("ETH", sz_decimals=3, max_leverage=25),
        "WLFI": ex.AssetSpec("WLFI", sz_decimals=1, max_leverage=10),
        "DOGE": ex.AssetSpec("DOGE", sz_decimals=0, max_leverage=10),
    }
    # WLFI has oracle deviation 25 bps (> 15 bps) & shallow depth ($500 < $5k), so pair (WLFI, DOGE) is blocked.
    bbo = {
        "BTC": (99_990.0, 100_010.0, 1_700_000_000_000),
        "ETH": (2_999.0, 3_001.0, 1_700_000_000_000),
        "WLFI": (1.0025, 1.0026, 1_700_000_000_000),
        "DOGE": (0.2000, 0.2001, 1_700_000_000_000),
    }
    ref_px = {"BTC": 100_000.0, "ETH": 3_000.0, "WLFI": 1.0000, "DOGE": 0.2000}
    depth = {
        "BTC": (50_000.0, 50_000.0),
        "ETH": (50_000.0, 50_000.0),
        "WLFI": (500.0, 500.0),
        "DOGE": (20_000.0, 20_000.0),
    }
    adapter = ex.DryRunAdapter()

    # Non-paper coin "ETH" is excluded by paper_universe=["BTC", "WLFI", "DOGE"], and (WLFI, DOGE) is blocked by guards
    res = ex.execute_rebalance_cycle(
        acct,
        {"BTC": 0.2, "ETH": -0.2, "WLFI": 0.1, "DOGE": -0.1},
        meta,
        bbo,
        adapter,
        limits=strict,
        now_ms=1_700_000_000_000,
        reference_px=ref_px,
        book_depth_usd=depth,
        pair_groups=[{"WLFI": 0.1, "DOGE": -0.1}],
        paper_universe=["BTC", "WLFI", "DOGE"],
    )
    assert res["universe_mismatch_coins"] == ["ETH"]
    assert res["universe_parity_ok"] is False
    assert "WLFI" in res["oracle_band_blocked_coins"]
    assert "WLFI" in res["thin_book_blocked_coins"]
    placed_coins = {o["coin"] for o in res.get("orders", [])}
    assert "ETH" not in placed_coins
    assert "WLFI" not in placed_coins
    assert "DOGE" not in placed_coins

    # Unhedged ALO leg IOC completion: leg 1 (BTC) filled, leg 2 (ETH) unfilled after timeout -> separate IOC chase
    # Ensure place_bulk_alo_orders never accepts IOC
    with pytest.raises(ValueError):
        adapter.place_bulk_alo_orders(
            [ex.PlannedOrder("ETH", "sell", 3000.0, 0.05, 150.0, tif="Ioc", reduce_only=False)]
        )

    unhedged_acct = ex.AccountSnapshot(
        equity_usd=1_000.0,
        free_margin_usd=800.0,
        positions_sz={"BTC": 0.002},  # +$200 long BTC filled via ALO; ETH unfilled -> net_delta = 20% > 1%
        position_notional_usd={"BTC": 200.0},
        open_orders=[{"coin": "ETH", "oid": 123}],
        observed_at_ms=1_700_000_000_000,
    )
    t_now = [0.0]

    def _mono() -> float:
        return t_now[0]

    def _sleep(sec: float) -> None:
        t_now[0] += sec

    ioc_adapter = ex.DryRunAdapter()
    rec = ex.reconcile_unhedged_leg_imbalance(
        ioc_adapter,
        meta,
        {"BTC": 0.2, "ETH": -0.2},
        fetch_account_fn=lambda: ex.AccountSnapshot(
            equity_usd=unhedged_acct.equity_usd,
            free_margin_usd=unhedged_acct.free_margin_usd,
            positions_sz=dict(unhedged_acct.positions_sz),
            position_notional_usd=dict(unhedged_acct.position_notional_usd),
            open_orders=[] if ioc_adapter.cancelled else list(unhedged_acct.open_orders),
            observed_at_ms=unhedged_acct.observed_at_ms,
        ),
        fetch_bbo_fn=lambda _coins: bbo,
        fetch_reference_px_fn=lambda: ref_px,
        fetch_book_depth_fn=lambda _coins: depth,
        limits=strict,
        leg_chase_timeout_s=20.0,
        max_residual_delta_pct_nav=1.0,
        sleep_fn=_sleep,
        monotonic_fn=_mono,
    )
    assert rec["status"] == "chased_ioc"
    assert any(a["action"] == "chase_ioc" and a["order"]["coin"] == "ETH" and a["order"]["tif"] == "Ioc" for a in rec["actions"])


def test_lever9b_universe_parity_subtracts_only_excluded_pair_on_shared_coin() -> None:
    """Excluding BTC/ETH via paper_universe subtracts only BTC/ETH's weights, preserving valid BTC/SOL."""
    targets = {"BTC": 0.2, "ETH": -0.1, "SOL": -0.1}
    pairs = [{"BTC": 0.1, "ETH": -0.1}, {"BTC": 0.1, "SOL": -0.1}]
    adj, mismatch = ex.enforce_paper_live_universe_parity(
        targets,
        paper_universe={"BTC", "SOL"},
        pair_groups=pairs,
    )
    assert mismatch == ["ETH"]
    assert adj["ETH"] == pytest.approx(0.0)
    assert adj["BTC"] == pytest.approx(0.1)
    assert adj["SOL"] == pytest.approx(-0.1)


def test_lever9a_ws_loop_post_fill_replacement_preserves_session_vol_mult(tmp_path: Path) -> None:
    """Post-fill replacement quotes in run_mm_paper_ws_loop preserve session_vol_mult during us_open."""
    import asyncio
    import json
    # Thursday 2026-12-03 14:45 UTC = 09:45 EST (us_open)
    t_open = 1_796_309_100_000
    coin = "xyz:NET"
    cal_dir = tmp_path / "hl_mm_calibration"
    cal_dir.mkdir(parents=True, exist_ok=True)
    (cal_dir / "calibration.json").write_text(
        json.dumps(
            {
                coin: {
                    "coin": coin,
                    "calibration_ok": True,
                    "observed_at_ms": t_open - 60_000,
                    "adverse_term_bps": 4.0,
                    "maker_fee_bps": 0.3,
                    "implied_min_half_spread_bps": 4.3,
                    "empirical_sigma_tau_bps": 5.0,  # low_vol so only us_open 1.8x applies -> >= 7.74 bps
                    "kappa_per_bp": 0.5,
                    "is_growth_mode": True,
                }
            }
        ),
        encoding="utf-8",
    )
    params = mm.ASParams.mm_v31_hip3_growth(
        hip3_growth_only=True,
        min_half_spread_bps=3.0,
        max_quoting_half_spread_bps=25.0,
        base_order_usd=100.0,
        max_inventory_usd=500.0,
        require_book_half_spread_ge_calibrated=False,
    )

    def _book(ts: int, mid: float) -> dict:
        return {
            "channel": "l2Book",
            "data": {
                "coin": coin,
                "time": ts,
                "levels": [[{"px": f"{mid - 0.05:.4f}", "sz": "50"}], [{"px": f"{mid + 0.05:.4f}", "sz": "50"}]],
            },
        }

    # Tick 0 places resting bid at ~99.92 (1.8x * 4.3 = 7.74 bps); Tick 1 sweeps -15 bps to 99.85 -> fills!
    # Post-fill replacement quote MUST preserve 1.8x us_open widening (>= 7.5 bps half-spread from 99.85).
    res = asyncio.run(
        mm.run_mm_paper_ws_loop(
            tmp_path,
            coins=(coin,),
            params=params,
            quote_refresh_ms=500.0,
            ws_messages=[_book(t_open, 100.0), _book(t_open + 150, 99.85)],
        )
    )
    s = res["summaries"][coin]
    assert s["fills_count"] == 1
    repl_half_bps = (s["last_ask_px"] - s["last_bid_px"]) / (2.0 * s["last_mid_px"]) * 1e4
    assert repl_half_bps >= 7.5


def test_lever9b_universe_parity_plus_sl_cooldown_no_double_subtraction(tmp_path: Path) -> None:
    """A pair excluded by paper_universe AND stop-loss/cooldown must be subtracted only once (no naked flip)."""
    meta = {
        "BTC": ex.AssetSpec("BTC", 4, 25),
        "ETH": ex.AssetSpec("ETH", 4, 25),
    }
    bbo = {
        "BTC": (99_990.0, 100_010.0, 1_700_000_000_000),
        "ETH": (2_999.0, 3_001.0, 1_700_000_000_000),
    }
    acct = ex.AccountSnapshot(
        equity_usd=10_000.0,
        free_margin_usd=9_000.0,
        positions_sz={},
        position_notional_usd={},
        position_unrealized_pnl_usd={},
        open_orders=[],
        observed_at_ms=1_700_000_000_000,
    )
    cd_path = tmp_path / "sl_cd.json"
    cd_path.write_text('{"ETH": 1700003600000}', encoding="utf-8")
    res = ex.execute_rebalance_cycle(
        acct,
        {"BTC": 0.1, "ETH": -0.1},
        meta,
        bbo,
        ex.DryRunAdapter(),
        limits=ex.RiskLimits(min_entry_top5_depth_usd=0.0, coin_stop_loss_cooldown_hours=24.0),
        now_ms=1_700_000_000_000,
        stop_loss_cooldowns_path=cd_path,
        pair_groups=[{"BTC": 0.1, "ETH": -0.1}],
        paper_universe={"BTC"},
    )
    assert res["target_weights"].get("BTC", 0.0) == pytest.approx(0.0)
    assert res["target_weights"].get("ETH", 0.0) == pytest.approx(0.0)
