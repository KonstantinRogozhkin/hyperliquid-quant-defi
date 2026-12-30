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
