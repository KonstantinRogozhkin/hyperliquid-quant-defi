"""Regression tests proving all 5 audit bugs are fixed by construction in ``hl_quant.apps.nmr_hedge``."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from hl_quant.apps.nmr_hedge import (
    ALL_ASSETS,
    BYBIT_RISK_SPECS,
    MarketPanel,
    NmrHedgeConfig,
    VenueAccountState,
    compute_live_target_positions,
    compute_window_pnl,
    estimate_short_liquidation_price,
    load_paper_status,
    mark_venue_bar_4h,
    max_safe_short_qty,
    run_backtest,
    run_paper_tick,
    step_venue_bar_4h,
)


def _make_panel(
    n_bars: int,
    *,
    nmr_prices: np.ndarray | None = None,
    nmr_highs: np.ndarray | None = None,
    nmr_lows: np.ndarray | None = None,
    maj_prices: dict[str, np.ndarray] | None = None,
    funding: dict[str, np.ndarray] | None = None,
    start: str = "2026-01-01",
) -> MarketPanel:
    idx = pd.date_range(start, periods=n_bars, freq="4h", tz="UTC")
    base_nmr = np.full(n_bars, 10.0) if nmr_prices is None else np.asarray(nmr_prices, dtype=float)
    nmr_h = base_nmr if nmr_highs is None else np.asarray(nmr_highs, dtype=float)
    nmr_l = base_nmr if nmr_lows is None else np.asarray(nmr_lows, dtype=float)

    close_data: dict[str, np.ndarray] = {"NMR": base_nmr}
    high_data: dict[str, np.ndarray] = {"NMR": nmr_h}
    low_data: dict[str, np.ndarray] = {"NMR": nmr_l}
    defaults = {"BTC": 50_000.0, "ETH": 2_000.0, "SOL": 100.0}
    for c, d_px in defaults.items():
        arr = np.full(n_bars, d_px) if not maj_prices or c not in maj_prices else np.asarray(maj_prices[c], dtype=float)
        close_data[c] = arr
        high_data[c] = arr
        low_data[c] = arr

    fund_data = {
        c: np.zeros(n_bars) if not funding or c not in funding else np.asarray(funding[c], dtype=float)
        for c in ALL_ASSETS
    }
    return MarketPanel(
        dataset_name="synthetic",
        open_4h=pd.DataFrame(close_data, index=idx),
        high_4h=pd.DataFrame(high_data, index=idx),
        low_4h=pd.DataFrame(low_data, index=idx),
        close_4h=pd.DataFrame(close_data, index=idx),
        funding_4h=pd.DataFrame(fund_data, index=idx),
    )


def test_window_pnl_excludes_start_day_return() -> None:
    """Audit Bug #1: W30/W60 window PnL must NEVER include the giant pre-crash jump on start_ts."""
    idx = pd.date_range("2026-10-01", periods=10, freq="1D", tz="UTC")
    # Day index 5 (Oct 6) jumps +$333 right before a crash to -$506 loss from Oct 6 close -> Oct 10 close.
    eq = pd.Series([3000.0, 3000.0, 3000.0, 3000.0, 3000.0, 3333.0, 3200.0, 3050.0, 2900.0, 2827.0], index=idx)
    t0 = pd.Timestamp("2026-10-06", tz="UTC")
    t1 = pd.Timestamp("2026-10-10", tz="UTC")

    win_pnl = compute_window_pnl(eq, t0, t1)
    assert math.isclose(win_pnl, -506.0, abs_tol=1e-9)
    # Must match strictly (idx > t0) & (idx <= t1) diff sum, NOT >= t0.
    exact_diff_sum = float(eq.diff().loc[(eq.index > t0) & (eq.index <= t1)].sum())
    assert math.isclose(win_pnl, exact_diff_sum, abs_tol=1e-9)
    buggy_inclusive_sum = float(eq.diff().loc[(eq.index >= t0) & (eq.index <= t1)].sum())
    assert math.isclose(buggy_inclusive_sum, -173.0, abs_tol=1e-9)


def test_live_advisor_matches_backtest_last_bar_exactly() -> None:
    """Audit Bug #2: Live advisor must return bit-for-bit identical sizing/targets as the backtest."""
    rng = np.random.default_rng(7)
    n = 360  # 60 days of 4h bars
    nmr = 12.0 * np.exp(np.cumsum(rng.normal(-0.001, 0.02, n)))
    maj = {
        "BTC": 60_000.0 * np.exp(np.cumsum(rng.normal(-0.002, 0.015, n))),
        "ETH": 2_500.0 * np.exp(np.cumsum(rng.normal(-0.002, 0.018, n))),
        "SOL": 120.0 * np.exp(np.cumsum(rng.normal(-0.002, 0.025, n))),
    }
    funding = {"NMR": np.full(n, 0.0001), "BTC": np.full(n, 0.0001), "ETH": np.full(n, 0.0001), "SOL": np.full(n, 0.0001)}
    panel = _make_panel(n, nmr_prices=nmr, maj_prices=maj, funding=funding)

    cfg = NmrHedgeConfig(
        nmr_total_tokens=112.16,
        bybit_usdt_capital=2_000.0,
        hl_usdt_capital=1_000.0,
        nmr_hedge_mode="squeeze_graduated",
        nmr_base_hedge_ratio=0.75,
        bear_cta_mode="structural_crisis",
        bear_cta_venue="hyperliquid",
    )
    res = run_backtest(panel, cfg, name="parity_check")
    live = compute_live_target_positions(
        panel,
        cfg,
        bybit_equity_usd=float(res.summary["bybit"]["final_equity_usd"]),
        hl_equity_usd=float(res.summary["hyperliquid"]["final_equity_usd"]),
        current_nmr_short_qty=res.last_decision.nmr_target_short_qty,
    )
    assert live.nmr_target_short_qty == res.last_decision.nmr_target_short_qty
    assert live.bear_targets_short_qty == res.last_decision.bear_targets_short_qty
    assert math.isclose(live.bear_rv30, res.last_decision.bear_rv30, rel_tol=1e-6)
    assert live.bear_regime == res.last_decision.bear_regime


def test_exact_token_quantity_hedge_has_zero_price_drift_and_no_daily_churn() -> None:
    """Audit Bug #3: Token-matched 1:1 short has ~0 price PnL across a -65% crash and +120% rally."""
    n = 120
    # Start $10 -> crash to $3.5 -> rally to $22 -> return to $10
    nmr = np.concatenate([
        np.linspace(10.0, 3.5, 40),
        np.linspace(3.5, 22.0, 40),
        np.linspace(22.0, 10.0, 40),
    ])
    panel = _make_panel(n, nmr_prices=nmr)
    cfg = NmrHedgeConfig(
        nmr_total_tokens=112.16,
        bybit_usdt_capital=10_000.0,  # large margin so headroom cap never clips 100% even at $22 peak
        hl_usdt_capital=0.0,
        nmr_hedge_mode="static",
        nmr_base_hedge_ratio=1.0,
        fee_rt_bps=10.0,
    )
    res = run_backtest(panel, cfg, name="token_match")
    # 112.16 long vs 112.1 short => only 0.06 NMR residual exposure
    assert abs(res.summary["total_price_pnl_usd"] if "total_price_pnl_usd" in res.summary else res.summary["total_pnl_usd"]) < 2.0
    # Only 1 initial entry fee (~$0.56), zero daily churn!
    assert res.summary["bybit"]["total_fees_usd"] < 1.0
    assert res.summary["bybit"]["deleverage_events"] == 0
    assert res.summary["bybit"]["liquidated_bars"] == 0


def test_per_venue_intraday_high_triggers_bybit_liquidation_even_when_total_equity_is_positive() -> None:
    """Audit Bug #4: 3.5x intraday high spike liquidates under-margined Bybit UTA despite flat total equity."""
    spec = BYBIT_RISK_SPECS["NMR"]
    # Undermargined: short 100 NMR at $10 ($1,000 notional) with only $500 Bybit equity => liq ~ $14.78
    liq_px = estimate_short_liquidation_price(500.0, 100.0, 10.0, spec.mmr)
    assert liq_px is not None and 14.0 < liq_px < 15.0

    acc = VenueAccountState(venue="bybit", equity_usd=500.0, positions_qty={"NMR": -100.0})
    step = step_venue_bar_4h(
        acc,
        prev_close={"NMR": 10.0},
        bar_high={"NMR": 35.0},  # 3.5x intraday wick!
        bar_low={"NMR": 9.8},
        bar_close={"NMR": 10.0},  # closes back flat — total Numerai+Bybit would look fine on close-only!
        bar_funding={"NMR": 0.0},
        target_qty={"NMR": -100.0},
        risk_specs=BYBIT_RISK_SPECS,
        fee_rt_bps=10.0,
        max_mmr_util=0.50,
    )
    assert step.liquidated is True
    assert acc.liquidated_bars == 1
    assert acc.positions_qty["NMR"] == 0.0

    # With 3.0x headroom cap applied, short is sized safely and survives a 2.8x wick cleanly.
    safe_q = max_safe_short_qty(1_500.0, 10.0, spec.mmr, 3.0, spec.qty_step, spec.min_qty)
    safe_liq = estimate_short_liquidation_price(1_500.0, safe_q, 10.0, spec.mmr)
    assert safe_liq is not None and safe_liq >= 30.0
    safe_acc = VenueAccountState(venue="bybit", equity_usd=1_500.0, positions_qty={"NMR": -safe_q})
    safe_step = step_venue_bar_4h(
        safe_acc,
        prev_close={"NMR": 10.0},
        bar_high={"NMR": 28.0},
        bar_low={"NMR": 9.8},
        bar_close={"NMR": 10.0},
        bar_funding={"NMR": 0.0},
        target_qty={"NMR": -safe_q},
        risk_specs=BYBIT_RISK_SPECS,
        fee_rt_bps=10.0,
        max_mmr_util=0.50,
    )
    assert safe_step.liquidated is False
    assert safe_acc.liquidated_bars == 0


def test_numerai_yield_not_counted_in_backtest_and_staked_only_in_sensitivity() -> None:
    """Audit Bug #5: Numerai stake yield is NEVER added to backtest PnL and scales strictly with staked NMR."""
    nmr = np.linspace(10.0, 7.0, 60)
    panel = _make_panel(60, nmr_prices=nmr)
    cfg_staked = NmrHedgeConfig(nmr_total_tokens=112.16, nmr_staked_tokens=31.20, nmr_hedge_mode="static", nmr_base_hedge_ratio=0.75)
    cfg_zero = NmrHedgeConfig(nmr_total_tokens=112.16, nmr_staked_tokens=0.0, nmr_hedge_mode="static", nmr_base_hedge_ratio=0.75)

    r1 = run_backtest(panel, cfg_staked, name="s31")
    r2 = run_backtest(panel, cfg_zero, name="s0")
    assert r1.summary["total_pnl_usd"] == r2.summary["total_pnl_usd"]
    assert r1.summary["total_sharpe"] == r2.summary["total_sharpe"]
    sens1 = {row["annual_stake_return_pct"]: row["annual_nmr_delta"] for row in r1.summary["numerai_stake_sensitivity_separate"]}
    assert math.isclose(sens1[25.0], 31.20 * 0.25, abs_tol=1e-2)
    assert math.isclose(sens1[-20.0], -31.20 * 0.20, abs_tol=1e-2)


def test_structural_crisis_bear_cta_stays_flat_in_bull_pullback() -> None:
    """Structural Bear CTA must stay $0 during a healthy bull-market pullback."""
    n = 720  # 120 days of 4h bars
    # Strong bull trend (+150%) followed by a modest -6% pullback over the last 3 days
    bull = np.linspace(40_000.0, 100_000.0, n - 18)
    dip = np.linspace(100_000.0, 94_000.0, 18)
    btc = np.concatenate([bull, dip])
    panel = _make_panel(
        n,
        maj_prices={"BTC": btc, "ETH": btc / 25.0, "SOL": btc / 500.0},
    )
    cfg = NmrHedgeConfig(nmr_hedge_mode="none", bear_cta_mode="structural_crisis")
    live = compute_live_target_positions(panel, cfg, bybit_equity_usd=1_500.0, hl_equity_usd=1_000.0)
    assert live.bear_regime == "FLAT"
    assert all(q == 0.0 for q in live.bear_targets_short_qty.values())


def test_paper_ledger_tick_and_status_roundtrip(tmp_path: Path) -> None:
    """Forward-paper ledger initializes, steps newly closed 4h bars, and tracks the 30-day gate."""
    n = 200
    nmr = np.linspace(10.0, 9.0, n)
    p1 = _make_panel(n - 6, nmr_prices=nmr[:-6])
    p2 = _make_panel(n, nmr_prices=nmr)
    cfg = NmrHedgeConfig(
        nmr_total_tokens=112.16,
        bybit_usdt_capital=1_500.0,
        hl_usdt_capital=709.0,
        nmr_hedge_mode="static",
        nmr_base_hedge_ratio=0.75,
        cache_dir=tmp_path / "hl_nmr_hedge",
    )
    assert load_paper_status(cfg)["initialized"] is False

    t1 = run_paper_tick(cfg, panel=p1)
    assert t1["bars_processed"] == 1
    assert t1["gate_ready"] is False
    assert (cfg.cache_dir / "ledger.jsonl").is_file()

    t2 = run_paper_tick(cfg, panel=p2)
    assert t2["bars_processed"] == 6
    assert math.isclose(t2["days_tracked"], 1.0, abs_tol=0.05)

    st = load_paper_status(cfg)
    assert st["initialized"] is True
    assert st["bybit"]["liquidated_bars"] == 0
    # 75% of 112.16 = 84.1 NMR, capped by 3.0x squeeze headroom cap on $1,500 Bybit equity at $9.0 -> 81.5 NMR
    assert st["last_decision"]["nmr_capped_by_headroom"] is True
    assert st["last_decision"]["nmr_target_short_qty"] == pytest.approx(81.5, abs=0.2)


def test_hard_equity_floor_stop_prevents_liquidation_on_parabolic_spike() -> None:
    """Equity-floor stop protects $450 instead of liquidating to $0 on a 3.86x spike."""
    spec = BYBIT_RISK_SPECS["NMR"]
    # Short 56.1 NMR at $14 ($785 notional) on $1,500 Bybit equity; NMR spikes 3.86x to $54.04 intraday.
    acc_floor = VenueAccountState(venue="bybit", equity_usd=1_500.0, positions_qty={"NMR": -56.1})
    step_floor = step_venue_bar_4h(
        acc_floor,
        prev_close={"NMR": 14.0},
        bar_high={"NMR": 54.04},
        bar_low={"NMR": 13.8},
        bar_close={"NMR": 50.0},
        bar_funding={"NMR": 0.0},
        target_qty={"NMR": -56.1},
        risk_specs=BYBIT_RISK_SPECS,
        fee_rt_bps=10.0,
        max_mmr_util=0.50,
        min_equity_floor_usd=450.0,
    )
    assert step_floor.liquidated is False
    assert step_floor.deleveraged is True
    assert acc_floor.liquidated_bars == 0
    assert acc_floor.deleverage_events == 1
    assert acc_floor.positions_qty["NMR"] == 0.0
    assert 445.0 <= acc_floor.equity_usd <= 450.0

    # Without the equity-floor stop, the same 3.86x spike liquidates the account.
    acc_no_floor = VenueAccountState(venue="bybit", equity_usd=1_500.0, positions_qty={"NMR": -56.1})
    step_liq = step_venue_bar_4h(
        acc_no_floor,
        prev_close={"NMR": 14.0},
        bar_high={"NMR": 54.04},
        bar_low={"NMR": 13.8},
        bar_close={"NMR": 50.0},
        bar_funding={"NMR": 0.0},
        target_qty={"NMR": -56.1},
        risk_specs=BYBIT_RISK_SPECS,
        fee_rt_bps=10.0,
        max_mmr_util=0.50,
        min_equity_floor_usd=0.0,
    )
    assert step_liq.liquidated is True
    assert acc_no_floor.liquidated_bars == 1
    assert spec.mmr == 0.015


def test_close_rebalance_does_not_undo_intraday_deleveraging() -> None:
    """Codex P1: when intraday MMR deleverage fires, Step C must not restore the full target on the same bar."""
    acc = VenueAccountState(venue="bybit", equity_usd=500.0, positions_qty={"NMR": -100.0})
    step = step_venue_bar_4h(
        acc,
        prev_close={"NMR": 10.0},
        bar_high={"NMR": 14.70},
        bar_low={"NMR": 9.9},
        bar_close={"NMR": 14.70},
        bar_funding={"NMR": 0.0},
        target_qty={"NMR": -100.0},
        risk_specs=BYBIT_RISK_SPECS,
        fee_rt_bps=0.0,
        max_mmr_util=0.50,
    )
    assert step.deleveraged is True
    assert acc.deleverage_events == 1
    assert abs(acc.positions_qty["NMR"]) < 100.0


def test_paper_ledger_config_fingerprint_mismatch_and_hold_qty(tmp_path: Path) -> None:
    """Codex P2: changed config must reject stale gate; unchanged-bar tick preserves held short qty."""
    n = 120
    nmr = np.full(n, 12.0)
    panel = _make_panel(n, nmr_prices=nmr)
    cfg1 = NmrHedgeConfig(
        nmr_total_tokens=112.16,
        bybit_usdt_capital=1_500.0,
        hl_usdt_capital=709.0,
        nmr_hedge_mode="static",
        nmr_base_hedge_ratio=0.75,
        cache_dir=tmp_path / "hl_nmr_hedge",
    )
    first = run_paper_tick(cfg1, panel=panel)
    held_qty = abs(first["bybit"]["positions_qty"]["NMR"])
    # Repeat tick on the exact same bar -> preserves held quantity in last_decision
    again = run_paper_tick(cfg1, panel=panel)
    assert again["bars_processed"] == 0
    assert again["last_decision"]["nmr_target_short_qty"] == pytest.approx(held_qty, abs=0.1)

    cfg2 = NmrHedgeConfig(
        nmr_total_tokens=112.16,
        bybit_usdt_capital=1_500.0,
        hl_usdt_capital=709.0,
        nmr_hedge_mode="none",
        cache_dir=tmp_path / "hl_nmr_hedge",
    )
    with pytest.raises(ValueError, match="config mismatch"):
        run_paper_tick(cfg2, panel=panel)

    # Gap guard: if saved last_bar_ms precedes the fetched panel start, fail closed instead of skipping PnL.
    later_panel = _make_panel(60, nmr_prices=np.full(60, 12.0), start="2026-06-01")
    with pytest.raises(ValueError, match="ledger gap"):
        run_paper_tick(cfg1, panel=later_panel)

    # Internal 4h gap guard: reject missing intermediate candles inside the panel.
    gap_idx = list(panel.close_4h.index) + [panel.close_4h.index[-1] + pd.Timedelta(hours=12)]
    gap_panel = MarketPanel(
        dataset_name="gap",
        open_4h=panel.open_4h.reindex(gap_idx).ffill(),
        high_4h=panel.high_4h.reindex(gap_idx).ffill(),
        low_4h=panel.low_4h.reindex(gap_idx).ffill(),
        close_4h=panel.close_4h.reindex(gap_idx).ffill(),
        funding_4h=panel.funding_4h.reindex(gap_idx).fillna(0.0),
    )
    with pytest.raises(ValueError, match="internal gap"):
        run_paper_tick(cfg1, panel=gap_panel)

    # Accounting/risk setting change must also invalidate the fingerprint.
    cfg_fee = NmrHedgeConfig(
        nmr_total_tokens=112.16,
        bybit_usdt_capital=1_500.0,
        hl_usdt_capital=709.0,
        nmr_hedge_mode="static",
        nmr_base_hedge_ratio=0.75,
        fee_rt_bps=20.0,
        cache_dir=tmp_path / "hl_nmr_hedge",
    )
    with pytest.raises(ValueError, match="config mismatch"):
        run_paper_tick(cfg_fee, panel=panel)


def test_boundary_funding_settles_before_intrabar_liquidation_and_entry_fee_included() -> None:
    """Codex P2: funding is credited before stop/liq, and pre-entry capital includes Day-0 entry fee."""
    acc = VenueAccountState(venue="bybit", equity_usd=500.0, positions_qty={"NMR": -100.0})
    step = step_venue_bar_4h(
        acc,
        prev_close={"NMR": 10.0},
        bar_high={"NMR": 35.0},
        bar_low={"NMR": 9.8},
        bar_close={"NMR": 10.0},
        bar_funding={"NMR": 0.01},  # +1% boundary settlement pays short +$10 before spike!
        target_qty={"NMR": -100.0},
        risk_specs=BYBIT_RISK_SPECS,
        fee_rt_bps=10.0,
        max_mmr_util=0.50,
    )
    assert step.liquidated is True
    assert math.isclose(step.funding_pnl_usd, 10.0, abs_tol=1e-9)
    assert math.isclose(acc.total_funding_usd, 10.0, abs_tol=1e-9)

    # Conservative intrabar funding (summed hourly HL): positive credit must NOT rescue liquidation or accrue on liq bar.
    acc_cons = VenueAccountState(venue="bybit", equity_usd=500.0, positions_qty={"NMR": -100.0})
    step_cons = mark_venue_bar_4h(
        acc_cons,
        prev_close={"NMR": 10.0},
        bar_high={"NMR": 14.85},  # would liquidate at $500 eq (liq ~ $14.78), would survive with +$50 funding
        bar_low={"NMR": 9.8},
        bar_close={"NMR": 10.0},
        bar_funding={"NMR": 0.05},
        risk_specs=BYBIT_RISK_SPECS,
        fee_rt_bps=10.0,
        max_mmr_util=0.50,
        conservative_intrabar_funding=True,
    )
    assert step_cons.liquidated is True
    assert math.isclose(step_cons.funding_pnl_usd, 0.0, abs_tol=1e-9)
    assert math.isclose(acc_cons.total_funding_usd, 0.0, abs_tol=1e-9)

    # Flat prices across 24 bars -> total_pnl_usd & day-0 return MUST reflect the entry fee (~-$0.42).
    flat = _make_panel(24, nmr_prices=np.full(24, 10.0))
    cfg = NmrHedgeConfig(
        nmr_total_tokens=112.16,
        bybit_usdt_capital=1_500.0,
        hl_usdt_capital=0.0,
        nmr_hedge_mode="static",
        nmr_base_hedge_ratio=0.75,
        bear_cta_mode="none",
        fee_rt_bps=10.0,
    )
    res = run_backtest(flat, cfg, name="entry_fee")
    assert res.summary["total_pnl_usd"] < -0.35
    assert res.summary["hedge_pnl_usd"] < -0.35
    assert float(res.daily_returns["ret"].iloc[0]) < 0.0


def test_funding_gated_proxy_rotates_on_negative_funding_and_keeps_margin_safe() -> None:
    """Layer 1 shorts NMR when f24 >= 0% and rotates to positive-funding majors when NMR f24 < 0%."""
    n = 120
    # First 60 bars: NMR funding positive (+10.95% APR). Next 60 bars: NMR funding deeply negative (-36.5% APR).
    # ETH funding stays negative in the second half so proxy must ONLY select BTC & SOL.
    nmr_f = np.concatenate([np.full(60, 0.00005), np.full(60, -0.00020)])
    btc_f = np.full(n, 0.00005)
    eth_f = np.concatenate([np.full(60, 0.00005), np.full(60, -0.00010)])
    sol_f = np.full(n, 0.00005)
    panel = _make_panel(
        n,
        nmr_prices=np.full(n, 10.0),
        funding={"NMR": nmr_f, "BTC": btc_f, "ETH": eth_f, "SOL": sol_f},
    )
    cfg = NmrHedgeConfig(
        nmr_total_tokens=112.16,
        bybit_usdt_capital=1_500.0,
        hl_usdt_capital=709.0,
        nmr_hedge_mode="funding_gated_proxy",
        nmr_base_hedge_ratio=0.75,
        bear_cta_mode="none",
        nmr_proxy_rebalance_band_usd=15.0,
    )
    res = run_backtest(panel, cfg, name="fg_proxy")
    assert res.last_decision.nmr_proxy_active is True
    assert res.last_decision.nmr_target_short_qty == 0.0
    assert res.last_decision.nmr_proxy_targets_short_qty["BTC"] > 0.0
    assert res.last_decision.nmr_proxy_targets_short_qty["ETH"] == 0.0  # skipped negative funding
    assert res.last_decision.nmr_proxy_targets_short_qty["SOL"] > 0.0
    assert res.summary["bybit"]["liquidated_bars"] == 0

    # Bit-for-bit parity with live advisor.
    live = compute_live_target_positions(
        panel,
        cfg,
        bybit_equity_usd=float(res.summary["bybit"]["final_equity_usd"]),
        hl_equity_usd=float(res.summary["hyperliquid"]["final_equity_usd"]),
    )
    assert live.nmr_proxy_active == res.last_decision.nmr_proxy_active
    assert live.nmr_proxy_targets_short_qty == res.last_decision.nmr_proxy_targets_short_qty


def test_structural_bear_cta_breadth_and_atr_trailing_exit() -> None:
    """Breadth>=2 blocks single-coin crisis; 3.0 ATR rebound cleanly exits trailed coins."""
    n = 780  # 130 days of 4h bars
    # BTC & ETH crash steadily, SOL stays flat/bull => breadth == 2 enters CRISIS_SHORT.
    btc_down = np.concatenate([np.full(600, 60_000.0), np.linspace(60_000.0, 42_000.0, 180)])
    eth_down = np.concatenate([np.full(600, 3_000.0), np.linspace(3_000.0, 2_100.0, 180)])
    sol_flat = np.full(n, 150.0)

    # Single-coin crash (only BTC down) stays FLAT when bear_cta_min_breadth=2.
    p_one = _make_panel(n, maj_prices={"BTC": btc_down, "ETH": np.full(n, 3_000.0), "SOL": sol_flat})
    cfg = NmrHedgeConfig(
        nmr_hedge_mode="none",
        bear_cta_mode="structural_crisis",
        bear_cta_min_breadth=2,
        bear_cta_atr_trail_mult=3.0,
    )
    d_one = compute_live_target_positions(p_one, cfg, bybit_equity_usd=1_500.0, hl_equity_usd=709.0)
    assert d_one.bear_breadth_count == 1
    assert d_one.bear_regime == "FLAT"

    # Two-coin crash (BTC & ETH down) enters CRISIS_SHORT.
    p_two = _make_panel(n, maj_prices={"BTC": btc_down, "ETH": eth_down, "SOL": sol_flat})
    d_two = compute_live_target_positions(p_two, cfg, bybit_equity_usd=1_500.0, hl_equity_usd=709.0)
    assert d_two.bear_breadth_count == 2
    assert d_two.bear_regime == "CRISIS_SHORT"
    assert d_two.bear_targets_short_qty["BTC"] > 0.0
    assert d_two.bear_targets_short_qty["ETH"] > 0.0
    assert d_two.bear_targets_short_qty["SOL"] == 0.0

    # Sharp V-rebound (> 3.0 ATR) on BTC/ETH exits trailed crisis on the stop-out bar even while EMA50 < EMA100.
    btc_reb = btc_down.copy()
    eth_reb = eth_down.copy()
    btc_reb[-12:] = np.linspace(42_000.0, 50_000.0, 12)
    eth_reb[-12:] = np.linspace(2_100.0, 2_550.0, 12)
    p_reb_full = _make_panel(n, maj_prices={"BTC": btc_reb, "ETH": eth_reb, "SOL": sol_flat})
    saw_exit = False
    for cut in range(n - 11, n + 1):
        sub_reb = MarketPanel(
            dataset_name="synthetic",
            open_4h=p_reb_full.open_4h.iloc[:cut],
            high_4h=p_reb_full.high_4h.iloc[:cut],
            low_4h=p_reb_full.low_4h.iloc[:cut],
            close_4h=p_reb_full.close_4h.iloc[:cut],
            funding_4h=p_reb_full.funding_4h.iloc[:cut],
        )
        d_cut = compute_live_target_positions(sub_reb, cfg, bybit_equity_usd=1_500.0, hl_equity_usd=709.0)
        if d_cut.bear_regime == "FLAT" and all(q == 0.0 for q in d_cut.bear_targets_short_qty.values()):
            saw_exit = True
            break
    assert saw_exit is True


def test_hyperliquid_actual_funding_pagination_and_settlement() -> None:
    """Paginated HL fundingHistory buckets into 4h sums and settles inside HyperliquidAccount."""
    import httpx
    from hl_quant.apps.nmr_hedge.data import FOUR_HOURS_MS, _fetch_hyperliquid_funding_4h, _pivot_hl_funding_4h

    base_ms = 1_700_000_000_000 - (1_700_000_000_000 % FOUR_HOURS_MS)
    # Page 1: 500 hourly entries of 0.0001 each; Page 2: 2 hourly entries of 0.0002 each.
    page1 = [{"coin": "BTC", "fundingRate": "0.0001", "time": base_ms + i * 3_600_000} for i in range(500)]
    page2 = [{"coin": "BTC", "fundingRate": "0.0002", "time": base_ms + (500 + i) * 3_600_000} for i in range(2)]
    calls = {"n": 0}

    def _handler(_req: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(200, json=page1 if calls["n"] == 1 else page2)

    with httpx.Client(transport=httpx.MockTransport(_handler)) as client:
        df = _fetch_hyperliquid_funding_4h(client, "BTC", base_ms, base_ms + 600 * 3_600_000)

    assert calls["n"] == 2
    assert len(df) > 100
    assert math.isclose(float(df.iloc[0]["funding_rate"]), 0.0004, abs_tol=1e-12)
    assert math.isclose(float(df.iloc[-1]["funding_rate"]), 0.0004, abs_tol=1e-12)

    # Verify backtest labels funding_source correctly with full vs partial HL funding.
    n = 780
    btc_down = np.concatenate([np.full(600, 60_000.0), np.linspace(60_000.0, 42_000.0, 180)])
    eth_down = np.concatenate([np.full(600, 3_000.0), np.linspace(3_000.0, 2_100.0, 180)])
    base_panel = _make_panel(n, maj_prices={"BTC": btc_down, "ETH": eth_down, "SOL": np.full(n, 150.0)})
    idx = base_panel.close_4h.index
    hl_full = pd.DataFrame(0.0005, index=idx, columns=["BTC", "ETH", "SOL"])
    panel_full = MarketPanel(
        dataset_name="bybit_3y",
        open_4h=base_panel.open_4h,
        high_4h=base_panel.high_4h,
        low_4h=base_panel.low_4h,
        close_4h=base_panel.close_4h,
        funding_4h=base_panel.funding_4h,
        hl_funding_4h=hl_full,
    )
    cfg = NmrHedgeConfig(nmr_hedge_mode="none", bear_cta_mode="structural_crisis", bear_cta_venue="hyperliquid")
    res_full = run_backtest(panel_full, cfg, name="hl_actual")
    assert res_full.summary["hyperliquid"]["funding_source"] == "hyperliquid_actual"
    assert res_full.summary["hyperliquid"]["total_funding_usd"] > 0.0

    # Partial pre-listing and trailing gaps leave NaN outside observed [first_ts, last_ts]; interior gap fills 0.0.
    hl_part_df = pd.DataFrame(
        [
            {"open_ms": int(idx[400].timestamp() * 1000), "asset": "BTC", "funding_rate": 0.0002},
            {"open_ms": int(idx[402].timestamp() * 1000), "asset": "BTC", "funding_rate": 0.0003},
        ]
    )
    piv_part = _pivot_hl_funding_4h(hl_part_df, pd.DatetimeIndex(idx))
    assert pd.isna(piv_part["BTC"].iloc[100])
    assert piv_part["BTC"].iloc[400] == pytest.approx(0.0002)
    assert piv_part["BTC"].iloc[401] == pytest.approx(0.0)
    assert piv_part["BTC"].iloc[402] == pytest.approx(0.0003)
    assert pd.isna(piv_part["BTC"].iloc[403])


def test_paper_tick_telegram_alert_triggers_and_cooldown(tmp_path: Path) -> None:
    """Telegram alerts fire ONLY on transitions (proxy switch / f<-20% / near floor) without spamming."""
    # Bars 0..107: positive NMR funding. Bars 108..119: NMR funding drops to -36.5% APR (triggers switch + f<-20%).
    nmr_f = np.concatenate([np.full(108, 0.00005), np.full(12, -0.00020)])
    panel_1 = _make_panel(108, nmr_prices=np.full(108, 10.0), funding={"NMR": nmr_f[:108]})
    panel_2 = _make_panel(114, nmr_prices=np.full(114, 10.0), funding={"NMR": nmr_f[:114]})
    panel_3 = _make_panel(120, nmr_prices=np.full(120, 10.0), funding={"NMR": nmr_f})

    sent: list[str] = []
    cfg = NmrHedgeConfig(
        nmr_total_tokens=112.16,
        bybit_usdt_capital=1_500.0,
        hl_usdt_capital=709.0,
        nmr_hedge_mode="funding_gated_proxy",
        bear_cta_mode="none",
        cache_dir=tmp_path / "alerts_ledger",
    )
    # Day 1 init with positive funding -> no transition alert.
    r1 = run_paper_tick(cfg, panel=panel_1, notify=True, alert_sender=sent.append)
    assert r1["alert_sent"] is False
    assert sent == []

    # Transition to negative funding -> triggers proxy switch + f24 < -20% alert.
    r2 = run_paper_tick(cfg, panel=panel_2, notify=True, alert_sender=sent.append)
    assert r2["alert_sent"] is True
    assert len(sent) == 1
    assert any("прокси" in s for s in r2["alerts_triggered"])
    assert any("-20%" in s for s in r2["alerts_triggered"])

    # Still negative funding on next bars -> NO duplicate alert spam.
    r3 = run_paper_tick(cfg, panel=panel_3, notify=True, alert_sender=sent.append)
    assert r3["alert_sent"] is False
    assert len(sent) == 1

    # Catch-up replay across multiple bars captures intermediate transitions even if final bar recovers.
    rec_f = np.concatenate([np.full(108, 0.00005), np.full(6, -0.00020), np.full(6, 0.00005)])
    p_rec_1 = _make_panel(108, nmr_prices=np.full(108, 10.0), funding={"NMR": rec_f[:108]})
    p_rec_2 = _make_panel(120, nmr_prices=np.full(120, 10.0), funding={"NMR": rec_f})
    rec_sent: list[str] = []
    cfg_rec = NmrHedgeConfig(
        nmr_total_tokens=112.16,
        bybit_usdt_capital=1_500.0,
        hl_usdt_capital=709.0,
        nmr_hedge_mode="funding_gated_proxy",
        bear_cta_mode="none",
        cache_dir=tmp_path / "catchup_ledger",
    )
    run_paper_tick(cfg_rec, panel=p_rec_1, notify=True, alert_sender=rec_sent.append)
    r_catch = run_paper_tick(cfg_rec, panel=p_rec_2, notify=True, alert_sender=rec_sent.append)
    assert r_catch["alert_sent"] is True
    assert any("-20%" in s for s in r_catch["alerts_triggered"])
    assert any("прокси" in s for s in r_catch["alerts_triggered"])


def test_default_config_fingerprint_is_preserved_for_live_dokploy_ledger() -> None:
    """Default NmrHedgeConfig fingerprint must stay identical to live Dokploy hl_nmr_hedge."""
    from hl_quant.apps.nmr_hedge.paper_ledger import _config_fingerprint

    assert _config_fingerprint(NmrHedgeConfig()) == "48e7938956339ee5"

    # Switching to funding_gated_reserve or changing reserve params produces distinct fingerprints.
    fp_res_2x = _config_fingerprint(NmrHedgeConfig(nmr_hedge_mode="funding_gated_reserve"))
    fp_res_3x = _config_fingerprint(
        NmrHedgeConfig(nmr_hedge_mode="funding_gated_reserve", bybit_floor_headroom_mult=3.0)
    )
    assert fp_res_2x != "48e7938956339ee5"
    assert fp_res_3x != fp_res_2x


def test_funding_gated_reserve_caps_both_legs_and_survives_parabolic_squeeze_without_floor_death() -> None:
    """Dual-constraint reserve protects both direct NMR & proxy legs and avoids permanent $450 latch."""
    # Parabolic 3.86x squeeze ($14 -> $54) followed by crash back to $7 (mirrors Sep 2023 - Dec 2026).
    n = 360
    nmr = np.concatenate([
        np.linspace(14.0, 54.0, 120),
        np.linspace(54.0, 7.0, 240),
    ])
    nmr_f = np.full(n, 0.00005)
    # Insert a negative-funding block near drawdown equity to test reserve cap on the proxy leg too.
    nmr_f[100:112] = -0.00020
    maj_f = np.full(n, 0.00005)
    panel = _make_panel(
        n,
        nmr_prices=nmr,
        nmr_highs=nmr * 1.03,
        nmr_lows=nmr * 0.97,
        funding={"NMR": nmr_f, "BTC": maj_f, "ETH": maj_f, "SOL": maj_f},
    )

    cfg_h5 = NmrHedgeConfig(
        nmr_hedge_mode="funding_gated_proxy",
        bear_cta_mode="none",
        bybit_min_equity_floor_usd=450.0,
    )
    res_h5 = run_backtest(panel, cfg_h5, name="h5_control")
    # Control H5 hits the $450 floor and stays disabled on the way down.
    assert res_h5.summary["bybit"]["deleverage_events"] >= 1
    assert res_h5.summary["disabled_floor_bars"] > 0

    cfg_res = NmrHedgeConfig(
        nmr_hedge_mode="funding_gated_reserve",
        bear_cta_mode="none",
        bybit_min_equity_floor_usd=450.0,
        bybit_floor_headroom_mult=2.0,
        bybit_reserve_proxy_surplus_mult=1.25,
        nmr_proxy_rebalance_band_usd=75.0,
    )
    res_dyn = run_backtest(panel, cfg_res, name="h5b_dual_reserve")
    assert res_dyn.summary["bybit"]["liquidated_bars"] == 0
    assert res_dyn.summary["bybit"]["deleverage_events"] == 0
    assert res_dyn.summary["bybit"]["min_equity_usd"] > 450.0
    assert res_dyn.summary["disabled_floor_bars"] == 0
    assert res_dyn.summary["active_hedge_pct"] == 100.0

    # Verify reserve cap also restricts proxy basket when Bybit equity is near the $450 floor.
    live_near_floor = compute_live_target_positions(
        _make_panel(
            20,
            nmr_prices=np.full(20, 20.0),
            funding={"NMR": np.full(20, -0.0002), "BTC": np.full(20, 0.00005), "ETH": np.full(20, 0.00005), "SOL": np.full(20, 0.00005)},
        ),
        cfg_res,
        bybit_equity_usd=550.0,  # surplus = $100 -> proxy cap <= $125 (vs $412.50 without reserve!)
        hl_equity_usd=709.0,
    )
    assert live_near_floor.nmr_proxy_active is True
    assert sum(live_near_floor.nmr_proxy_targets_notional_usd.values()) <= 125.0 + 1e-6

    # Bit-for-bit backtest <-> live advisor parity on the final bar.
    live_end = compute_live_target_positions(
        panel,
        cfg_res,
        bybit_equity_usd=float(res_dyn.summary["bybit"]["final_equity_usd"]),
        hl_equity_usd=float(res_dyn.summary["hyperliquid"]["final_equity_usd"]),
        current_nmr_short_qty=res_dyn.last_decision.nmr_target_short_qty,
    )
    assert live_end.nmr_target_short_qty == res_dyn.last_decision.nmr_target_short_qty
    assert live_end.nmr_proxy_active == res_dyn.last_decision.nmr_proxy_active


def test_forward_gate_blocks_floor_disabled_or_deleveraged_hedge_and_upgrades_legacy_state(tmp_path: Path) -> None:
    """30-day forward gate MUST fail closed if Bybit hit the floor / deleveraged, even with 0 liquidations."""
    import json

    # 31 days of 4h bars = 186 bars; rally over bars 10..20 hits the $450 floor stop with 0 liquidations, then stays flat.
    n = 190
    nmr = np.full(n, 14.0)
    nmr[10:21] = np.linspace(14.0, 44.0, 11)
    nmr[21:] = 44.0
    nmr_high = nmr * 1.02
    nmr_low = nmr * 0.98
    panel = _make_panel(
        n,
        nmr_prices=nmr,
        nmr_highs=nmr_high,
        nmr_lows=nmr_low,
        funding={"NMR": np.full(n, 0.00005)},
    )

    cfg_dead = NmrHedgeConfig(
        nmr_hedge_mode="funding_gated_proxy",
        bear_cta_mode="none",
        forward_gate_days=30,
        cache_dir=tmp_path / "dead_gate",
    )
    run_paper_tick(cfg_dead, panel=MarketPanel(
        dataset_name="synthetic",
        open_4h=panel.open_4h.iloc[:10],
        high_4h=panel.high_4h.iloc[:10],
        low_4h=panel.low_4h.iloc[:10],
        close_4h=panel.close_4h.iloc[:10],
        funding_4h=panel.funding_4h.iloc[:10],
    ))
    sent_alerts: list[str] = []
    res_dead = run_paper_tick(cfg_dead, panel=panel, notify=True, alert_sender=sent_alerts.append)
    assert res_dead["days_tracked"] >= 30.0
    assert res_dead["bybit"]["liquidated_bars"] == 0
    assert res_dead["bybit"]["deleverage_events"] >= 1
    assert res_dead["disabled_floor_bars"] > 0
    assert res_dead["active_hedge_pct"] < 80.0
    assert res_dead["gate_ready"] is False
    assert any("отключён" in r for r in res_dead["alerts_triggered"])

    # Healthy 31-day run with continuous active hedge -> gate_ready MUST pass.
    healthy_panel = _make_panel(n, nmr_prices=np.linspace(10.0, 8.5, n), funding={"NMR": np.full(n, 0.00005)})
    cfg_ok = NmrHedgeConfig(
        nmr_hedge_mode="funding_gated_reserve",
        bear_cta_mode="none",
        forward_gate_days=30,
        cache_dir=tmp_path / "ok_gate",
    )
    run_paper_tick(cfg_ok, panel=MarketPanel(
        dataset_name="synthetic",
        open_4h=healthy_panel.open_4h.iloc[:10],
        high_4h=healthy_panel.high_4h.iloc[:10],
        low_4h=healthy_panel.low_4h.iloc[:10],
        close_4h=healthy_panel.close_4h.iloc[:10],
        funding_4h=healthy_panel.funding_4h.iloc[:10],
    ))
    res_ok = run_paper_tick(cfg_ok, panel=healthy_panel)
    assert res_ok["days_tracked"] >= 30.0
    assert res_ok["disabled_floor_bars"] == 0
    assert res_ok["active_hedge_pct"] == 100.0
    assert res_ok["gate_ready"] is True

    # Legacy checkpoint upgrade (state.json written before bars_tracked_total/active_hedge_bars existed).
    cfg_leg = NmrHedgeConfig(
        nmr_hedge_mode="funding_gated_proxy",
        bear_cta_mode="none",
        forward_gate_days=30,
        cache_dir=tmp_path / "legacy_upgrade",
    )
    run_paper_tick(cfg_leg, panel=MarketPanel(
        dataset_name="synthetic",
        open_4h=healthy_panel.open_4h.iloc[:10],
        high_4h=healthy_panel.high_4h.iloc[:10],
        low_4h=healthy_panel.low_4h.iloc[:10],
        close_4h=healthy_panel.close_4h.iloc[:10],
        funding_4h=healthy_panel.funding_4h.iloc[:10],
    ))
    st_path = cfg_leg.cache_dir / "state.json"
    st_doc = json.loads(st_path.read_text(encoding="utf-8"))
    for k in ("bars_tracked_total", "active_hedge_bars", "active_hedge_pct", "disabled_floor_bars"):
        st_doc.pop(k, None)
    st_path.write_text(json.dumps(st_doc), encoding="utf-8")

    res_up = run_paper_tick(cfg_leg, panel=MarketPanel(
        dataset_name="synthetic",
        open_4h=healthy_panel.open_4h.iloc[:16],
        high_4h=healthy_panel.high_4h.iloc[:16],
        low_4h=healthy_panel.low_4h.iloc[:16],
        close_4h=healthy_panel.close_4h.iloc[:16],
        funding_4h=healthy_panel.funding_4h.iloc[:16],
    ))
    assert res_up["bars_tracked_total"] == 7
    assert res_up["active_hedge_bars"] == 7
    assert res_up["active_hedge_pct"] == 100.0
    assert res_up["disabled_floor_bars"] == 0


def test_legacy_proxy_mode_without_positions_cannot_pass_gate(tmp_path: Path) -> None:
    import json

    # Every contract has negative funding. Neither the direct short nor a proxy is available.
    n = 182
    cfg = NmrHedgeConfig(cache_dir=tmp_path)
    panel = _make_panel(n, funding={c: np.full(n, -0.0001) for c in ALL_ASSETS})
    run_paper_tick(cfg, panel=panel)
    state_path = tmp_path / "state.json"
    state = json.loads(state_path.read_text())
    for key in ("bars_tracked_total", "active_hedge_bars", "active_hedge_pct", "disabled_floor_bars"):
        state.pop(key)
    state["started_at_ms"] = int(panel.close_4h.index[1].timestamp() * 1000)
    state_path.write_text(json.dumps(state))
    rows = [
        json.dumps({"bar_utc": ts.strftime("%Y-%m-%dT%H:%M:%SZ"), "bybit_eq_usd": 1500, "nmr_short_qty": 0})
        for ts in panel.close_4h.index[1:]
    ]
    (tmp_path / "ledger.jsonl").write_text("\n".join(rows) + "\n")
    upgraded = run_paper_tick(cfg, panel=panel)
    assert upgraded["days_tracked"] == 30
    assert upgraded["bars_tracked_total"] == 181
    assert upgraded["gate_ready"] is False
    assert upgraded["active_hedge_bars"] == 0
    assert run_paper_tick(cfg, panel=panel)["active_hedge_pct"] == 0


def test_legacy_migration_only_counts_confirmed_bar_closes(tmp_path: Path) -> None:
    import json

    from hl_quant.apps.nmr_hedge.paper_ledger import _load_continuity_counts

    cfg = NmrHedgeConfig(cache_dir=tmp_path)
    idx = pd.date_range("2026-01-01", periods=10, freq="4h", tz="UTC")
    state = {"started_at_ms": int(idx[0].timestamp() * 1000)}
    last_ms = int(idx[-1].timestamp() * 1000)
    bybit = VenueAccountState(venue="bybit", equity_usd=1500, positions_qty={"BTC": -0.001})
    # A missing ledger leaves only the checkpoint's final position confirmed.
    assert _load_continuity_counts(state, last_ms, cfg, bybit) == [10, 1, 0]

    def row(i: int, **fields: object) -> str:
        return json.dumps({"bar_utc": idx[i].strftime("%Y-%m-%dT%H:%M:%SZ"), "bybit_eq_usd": 1500, **fields})

    (tmp_path / "ledger.jsonl").write_text("\n".join([
        row(0, nmr_short_qty=84.1), row(0, nmr_short_qty=84.1),
        row(1, nmr_short_qty=0), row(2, nmr_short_qty="invalid"),
        row(3, active_hedge=True), row(4, bybit_eq_usd=449.57, nmr_short_qty=0),
        row(8, bars_processed=4, nmr_short_qty=84.1), row(9, nmr_short_qty=0),
    ]))
    assert _load_continuity_counts(state, last_ms, cfg, bybit) == [10, 4, 1]


def test_forward_gate_uses_exact_coverage_before_display_rounding() -> None:
    from hl_quant.apps.nmr_hedge.paper_ledger import _evaluate_forward_gate

    bybit = VenueAccountState(venue="bybit", equity_usd=1500)
    hl = VenueAccountState(venue="hyperliquid", equity_usd=709)
    cfg = NmrHedgeConfig()
    assert _evaluate_forward_gate(833, bybit, hl, cfg, [4999, 3999, 0]) == (80.0, False)
    assert _evaluate_forward_gate(833, bybit, hl, cfg, [5000, 4000, 0]) == (80.0, True)
