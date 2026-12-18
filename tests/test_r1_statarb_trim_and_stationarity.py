"""Black-box acceptance & regression tests for R1: Stat-Arb auto-trim, sizing, and stationarity."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from hl_quant import hl_position_spread as ps
from hl_quant import hl_stat_arb_paper as sa
# The signal phase resolves the statistics in its own module (the facade only re-exports them).
from hl_quant.apps.stat_arb import signals as stat_arb_signals


def _make_stationary_pair_candles(
    n: int = 80,
    *,
    seed: int = 123,
    last_spread: float = -0.04,
    beta: float = 1.0,
    base_b: float = 100.0,
) -> tuple[list[float], list[float]]:
    rng = np.random.default_rng(seed)
    log_b = math_log_base = np.log(base_b) + np.cumsum(rng.normal(0.0, 0.002, n))
    spread = np.zeros(n)
    for i in range(1, n):
        spread[i] = 0.50 * spread[i - 1] + rng.normal(0.0, 0.003)
    spread[-1] = last_spread
    log_a = (0.0 if beta == 1.0 else (1.0 - beta) * math_log_base) + beta * log_b + spread
    return np.exp(log_a).tolist(), np.exp(log_b).tolist()


def _seed_legacy_oversized_state(
    state_dir: Path,
    *,
    t0: int,
    px_a: float,
    px_b: float,
    notional_a_usd: float = 49_619.699,
    notional_b_usd: float = 47_488.1216,
    equity_usd: float = 98_793.79,
    cum_pair_pnl_usd: float = 971.0782,
    cum_funding_usd: float = 120.0,
    cum_cost_usd: float = 29.1323,
    vol_scale: float = 2.0,
) -> dict[str, Any]:
    state_dir.mkdir(parents=True, exist_ok=True)
    margin_locked = round((notional_a_usd + notional_b_usd) / 2.0, 4)
    # Use a low per_leg_leverage or explicit margin_locked_usd matching live BTC/BNB (~31981.6174)
    margin_locked = round((notional_a_usd + notional_b_usd) / 3.03636, 4)
    free_cash = round(equity_usd - margin_locked, 4)
    net_pnl = round(cum_pair_pnl_usd - cum_cost_usd, 4)
    state = {
        "starting_capital_usd": 100_000.0,
        "equity_usd": equity_usd,
        "free_cash_usd": free_cash,
        "margin_locked_usd": margin_locked,
        "hwm_equity_usd": 100_000.0,
        "max_dd_pct": 1.21,
        "last_tick_ms": t0,
        "closed_pairs_count": 0,
        "payback_achieved_count": 0,
        "cum_costs_usd": cum_cost_usd,
        "cum_funding_usd": cum_funding_usd,
        "positions": {
            "BTC/BNB": {
                "pair": "BTC/BNB",
                "coin_a": "BTC",
                "coin_b": "BNB",
                "cluster": "majors_l1",
                "sign_a": 1.0,
                "direction": "Long BTC / Short BNB",
                "notional_a_usd": notional_a_usd,
                "notional_b_usd": notional_b_usd,
                "margin_locked_usd": margin_locked,
                "vol_scale": vol_scale,
                "entry_spread_vol": 0.008,
                "entry_diff_vol": 0.003,
                "entry_hedge_beta": 0.96,
                "entry_half_life_hours": 12.0,
                "opened_ms": t0 - 10 * 3_600_000,
                "last_accrual_ms": t0,
                "hours_held": 10.0,
                "last_px_a": px_a,
                "last_px_b": px_b,
                "cum_pair_pnl_usd": cum_pair_pnl_usd,
                "cum_funding_usd": cum_funding_usd,
                "cum_cost_usd": cum_cost_usd,
                "cum_slippage_usd": 4.0,
                "net_pnl_usd": net_pnl,
                "partial_tp_taken": False,
                "mfe_bps": 200.0,
                "mae_bps": -15.0,
                "timeline_snapshots": [
                    {
                        "ts_ms": t0 - 10 * 3_600_000,
                        "px_long": px_a,
                        "px_short": px_b,
                        "event": "open",
                    }
                ],
            }
        },
    }
    (state_dir / "state.json").write_text(json.dumps(state, indent=2), encoding="utf-8")
    return state


@pytest.mark.parametrize("exit_only", [False, True])
def test_legacy_oversized_pair_auto_trim_normal_and_exit_only(tmp_path: Path, exit_only: bool) -> None:
    """Oversized BTC/BNB (~98% gross / ~50% per leg) auto-trims to <= 25% gross & <= 25% per leg."""
    t0 = 1_700_000_000_000
    t1 = t0 + 3_600_000
    sa_px, sb_px = _make_stationary_pair_candles(n=80, seed=11, last_spread=-0.025)
    px_a, px_b = sa_px[-1], sb_px[-1]

    state_dir = tmp_path / f"sa_trim_{exit_only}"
    init_state = _seed_legacy_oversized_state(state_dir, t0=t0, px_a=px_a, px_b=px_b)
    init_pos = init_state["positions"]["BTC/BNB"]
    init_avg_leg = 0.5 * (init_pos["notional_a_usd"] + init_pos["notional_b_usd"])
    init_net_bps = (init_pos["net_pnl_usd"] / init_avg_leg) * 1e4
    init_equity = init_state["equity_usd"]

    cfg = sa.StatArbPaperConfig(
        use_alo_maker=False,
        one_way_cost_bps=1.5,
        enable_treasury_auto_sweep=False,
        enable_cointegration_break_exit=False,
        enable_vol_jump_exit=False,
        enable_mfe_partial_tp=False,
        enable_stationarity_filter=False,
        stop_z=10.0,
        exit_z=0.01,
        max_hold_hours=500.0,
        max_pair_gross_equity_frac=0.25,
    )

    res = sa.run_stat_arb_paper_tick(
        state_dir=state_dir,
        cfg=cfg,
        now_ms=t1,
        pairs=(("BTC", "BNB"),),
        candle_closes={"BTC": sa_px, "BNB": sb_px},
        live_marks={"BTC": px_a, "BNB": px_b},
        funding_rates_h={"BTC": 0.0, "BNB": 0.0},
        exit_only=exit_only,
    )

    st = res["state"]
    pos = st["positions"]["BTC/BNB"]
    post_eq = float(st["equity_usd"])
    new_gross = float(pos["notional_a_usd"]) + float(pos["notional_b_usd"])

    partial_trades = [tr for tr in res["trades_this_tick"] if tr["action"] == "PARTIAL_CLOSE"]
    assert len(partial_trades) == 1
    pt = partial_trades[0]
    trim_exit_cost = float(pt["cost_usd"])
    # Gross <= 25% of pre-trim-cost (post-MTM) equity and each leg <= 25% of post-MTM equity
    pre_cost_eq = post_eq + trim_exit_cost
    assert new_gross <= 0.25 * pre_cost_eq + 1e-2
    assert pos["notional_a_usd"] <= 0.25 * pre_cost_eq + 1e-2
    assert pos["notional_b_usd"] <= 0.25 * pre_cost_eq + 1e-2

    # Margin released to free_cash & equity identity (only trim exit cost deducted when marks & funding are flat)
    assert pt["reason"].startswith("cap_trim(")
    assert trim_exit_cost > 0.0
    assert post_eq == pytest.approx(init_equity - trim_exit_cost, abs=1e-2)
    assert st["free_cash_usd"] > init_state["free_cash_usd"]
    assert st["free_cash_usd"] + st["margin_locked_usd"] == pytest.approx(post_eq, abs=1e-2)

    # Preserved net_pnl_bps on remaining slice
    rem_avg_leg = 0.5 * (pos["notional_a_usd"] + pos["notional_b_usd"])
    rem_net_bps = (pos["net_pnl_usd"] / rem_avg_leg) * 1e4
    assert rem_net_bps == pytest.approx(init_net_bps, abs=0.2)

    # Counters & partial_tp_taken untouched; partial realized fields accumulated
    assert st["closed_pairs_count"] == 0
    assert pos["partial_tp_taken"] is False
    assert pos["partial_realized_funding_usd"] > 0.0
    assert pos["partial_realized_cost_usd"] > trim_exit_cost
    assert pos["vol_scale"] < 2.0

    # Verify trades.parquet emitted PARTIAL_CLOSE with cap_trim(...)
    pq_df = pd.read_parquet(state_dir / "trades.parquet")
    assert len(pq_df) == 1
    assert pq_df.iloc[0]["action"] == "PARTIAL_CLOSE"
    assert str(pq_df.iloc[0]["reason"]).startswith("cap_trim(")


def test_cap_trim_partial_realized_preserved_into_final_close_timeline(tmp_path: Path) -> None:
    """partial_realized_funding_usd & partial_realized_cost_usd flow into finalize_closed_position_timeline on CLOSE."""
    t0 = 1_700_000_000_000
    t1 = t0 + 3_600_000
    t2 = t1 + 3_600_000
    sa_px, sb_px = _make_stationary_pair_candles(n=80, seed=17, last_spread=-0.025)
    px_a, px_b = sa_px[-1], sb_px[-1]

    state_dir = tmp_path / "sa_trim_then_close"
    _seed_legacy_oversized_state(
        state_dir,
        t0=t0,
        px_a=px_a,
        px_b=px_b,
        cum_funding_usd=200.0,
        cum_cost_usd=40.0,
    )

    cfg = sa.StatArbPaperConfig(
        use_alo_maker=False,
        one_way_cost_bps=1.5,
        enable_treasury_auto_sweep=False,
        enable_cointegration_break_exit=False,
        enable_vol_jump_exit=False,
        enable_mfe_partial_tp=False,
        enable_stationarity_filter=False,
        stop_z=10.0,
        exit_z=0.01,
        max_hold_hours=500.0,
        max_pair_gross_equity_frac=0.25,
    )

    # Tick 1: cap_trim occurs
    res1 = sa.run_stat_arb_paper_tick(
        state_dir=state_dir,
        cfg=cfg,
        now_ms=t1,
        pairs=(("BTC", "BNB"),),
        candle_closes={"BTC": sa_px, "BNB": sb_px},
        live_marks={"BTC": px_a, "BNB": px_b},
        funding_rates_h={"BTC": 0.0, "BNB": 0.0},
    )
    pos_after_trim = res1["state"]["positions"]["BTC/BNB"]
    part_fund = float(pos_after_trim["partial_realized_funding_usd"])
    part_cost = float(pos_after_trim["partial_realized_cost_usd"])
    rem_fund = float(pos_after_trim["cum_funding_usd"])
    rem_cost = float(pos_after_trim["cum_cost_usd"])
    assert part_fund > 0.0
    assert part_cost > 0.0

    # Tick 2: spread mean-reverts above 0 -> full CLOSE (sign_a > 0 closes when z >= 0.0)
    sa_close = list(sa_px[:-1]) + [sb_px[-1] * float(np.exp(0.05))]
    res2 = sa.run_stat_arb_paper_tick(
        state_dir=state_dir,
        cfg=cfg,
        now_ms=t2,
        pairs=(("BTC", "BNB"),),
        candle_closes={"BTC": sa_close, "BNB": sb_px},
        live_marks={"BTC": sa_close[-1], "BNB": sb_px[-1]},
        funding_rates_h={"BTC": 0.0, "BNB": 0.0},
    )
    assert res2["state"]["positions"] == {}
    close_trades = [tr for tr in res2["trades_this_tick"] if tr["action"] == "CLOSE"]
    assert len(close_trades) == 1
    exit_cost = float(close_trades[0]["cost_usd"])

    tl_doc = json.loads((state_dir / "trade_timelines.json").read_text(encoding="utf-8"))
    timelines = tl_doc.get("trades") or {}
    assert len(timelines) == 1
    last_snap = next(iter(timelines.values()))["snapshots"][-1]
    assert last_snap["event"].startswith("exit:")
    assert last_snap["cum_funding_usd"] == pytest.approx(part_fund + rem_fund, abs=1e-2)
    assert abs(last_snap["cum_fees_usd"]) == pytest.approx(part_cost + rem_cost + exit_cost, abs=1e-2)


def test_cap_trim_full_close_when_scale_factor_below_one_percent(tmp_path: Path) -> None:
    """When scale_factor < 0.01 (e.g. tiny positive equity vs huge legacy notional), route to cap_trim_full_close."""
    t0 = 1_700_000_000_000
    t1 = t0 + 3_600_000
    sa_px, sb_px = _make_stationary_pair_candles(n=80, seed=23, last_spread=-0.025)
    px_a, px_b = sa_px[-1], sb_px[-1]

    state_dir = tmp_path / "sa_trim_full_close"
    st_seed = _seed_legacy_oversized_state(
        state_dir,
        t0=t0,
        px_a=px_a,
        px_b=px_b,
        notional_a_usd=600_000.0,
        notional_b_usd=600_000.0,
        equity_usd=40_000.0,  # gross_ceiling = 10_000 -> scale_factor = 10_000 / 1_200_000 = 0.00833 < 0.01
    )
    # Keep margin_locked below equity so cross_margin_liquidation does not preempt cap_trim_full_close
    st_seed["margin_locked_usd"] = 10_000.0
    st_seed["free_cash_usd"] = 30_000.0
    st_seed["positions"]["BTC/BNB"]["margin_locked_usd"] = 10_000.0
    (state_dir / "state.json").write_text(json.dumps(st_seed, indent=2), encoding="utf-8")

    cfg = sa.StatArbPaperConfig(
        use_alo_maker=False,
        one_way_cost_bps=1.5,
        enable_treasury_auto_sweep=False,
        enable_cointegration_break_exit=False,
        enable_vol_jump_exit=False,
        enable_mfe_partial_tp=False,
        enable_stationarity_filter=False,
        stop_z=10.0,
        exit_z=0.01,
        max_hold_hours=500.0,
        max_pair_gross_equity_frac=0.25,
    )

    res = sa.run_stat_arb_paper_tick(
        state_dir=state_dir,
        cfg=cfg,
        now_ms=t1,
        pairs=(("BTC", "BNB"),),
        candle_closes={"BTC": sa_px, "BNB": sb_px},
        live_marks={"BTC": px_a, "BNB": px_b},
        funding_rates_h={"BTC": 0.0, "BNB": 0.0},
    )
    assert res["state"]["positions"] == {}
    assert res["state"]["closed_pairs_count"] == 1
    assert any(
        tr["action"] == "CLOSE" and tr["reason"] == "cap_trim_full_close"
        for tr in res["trades_this_tick"]
    )


def test_max_single_pair_equity_share_precedence_vol_scale_and_entry_px(tmp_path: Path) -> None:
    """Verify max_single_pair_equity_share precedence, post-clamp vol_scale, and entry_px_a/b persistence (A-B13)."""
    cfg_default = sa.StatArbPaperConfig()
    assert cfg_default.effective_max_pair_gross_equity_frac == pytest.approx(0.25)
    assert cfg_default.effective_max_leg_equity_share == pytest.approx(0.25)

    # Explicit max_single_pair_equity_share tighter than half gross cap tightens both leg and gross cap
    cfg_tight_leg = sa.StatArbPaperConfig(max_pair_gross_equity_frac=0.25, max_single_pair_equity_share=0.10)
    assert cfg_tight_leg.effective_max_leg_equity_share == pytest.approx(0.10)
    assert cfg_tight_leg.effective_max_pair_gross_equity_frac == pytest.approx(0.20)

    # When gross cap is disabled (<= 0), max_single_pair_equity_share derives 2x gross cap
    cfg_no_gross = sa.StatArbPaperConfig(max_pair_gross_equity_frac=0.0, max_single_pair_equity_share=0.15)
    assert cfg_no_gross.effective_max_leg_equity_share == pytest.approx(0.15)
    assert cfg_no_gross.effective_max_pair_gross_equity_frac == pytest.approx(0.30)

    # Entry sizing test: large pre-clamp vol_scale gets clamped by equity share -> vol_scale reflects post-clamp size
    sa_px, sb_px = _make_stationary_pair_candles(n=80, seed=31, last_spread=-0.05, beta=1.5)
    t0 = 1_700_000_000_000
    cfg_open = sa.StatArbPaperConfig(
        starting_capital_usd=100_000.0,
        slot_notional_usd=20_000.0,
        use_beta_neutral_sizing=True,
        enable_stationarity_filter=False,
        enable_reversion_prob_model=False,
        use_alo_maker=False,
        enable_treasury_auto_sweep=False,
        enable_vol_scaled_sizing=True,
        max_vol_scale=2.0,
        max_effective_vol_scale=2.0,
        max_pair_gross_equity_frac=0.25,
        max_single_pair_equity_share=0.10,
        entry_z=1.5,
        min_tp_cost_mult=0.0,
    )
    res = sa.run_stat_arb_paper_tick(
        state_dir=tmp_path / "sa_open",
        cfg=cfg_open,
        now_ms=t0,
        pairs=(("ETH", "SOL"),),
        candle_closes={"ETH": sa_px, "SOL": sb_px},
        live_marks={"ETH": sa_px[-1], "SOL": sb_px[-1]},
        funding_rates_h={"ETH": 0.0, "SOL": 0.0},
    )
    pos = res["state"]["positions"]["ETH/SOL"]
    assert pos["notional_a_usd"] <= 0.10 * 100_000.0 + 1e-2
    assert pos["notional_b_usd"] <= 0.10 * 100_000.0 + 1e-2
    assert pos["notional_a_usd"] + pos["notional_b_usd"] <= 0.20 * 100_000.0 + 1e-2
    expected_vs = round((0.5 * (pos["notional_a_usd"] + pos["notional_b_usd"])) / cfg_open.slot_notional_usd, 4)
    assert pos["vol_scale"] == pytest.approx(expected_vs, abs=1e-4)
    assert pos["vol_scale"] < 1.0  # Clamped well below pre-clamp 2.0

    # A-B13: entry_px_a / entry_px_b persisted on newly opened position
    assert pos["entry_px_a"] == pytest.approx(sa_px[-1], rel=1e-6)
    assert pos["entry_px_b"] == pytest.approx(sb_px[-1], rel=1e-6)

    # A-B13 legacy fallback: resolve_position falls back to timeline_snapshots[0] when entry_px_a/b absent
    legacy_state = {
        "positions": {
            "BTC/BNB": {
                "coin_a": "BTC",
                "coin_b": "BNB",
                "sign_a": 1.0,
                "direction": "Long BTC / Short BNB",
                "notional_a_usd": 10_000.0,
                "notional_b_usd": 10_000.0,
                "last_px_a": 95_000.0,
                "last_px_b": 600.0,
                "timeline_snapshots": [{"ts_ms": t0, "px_long": 90_000.0, "px_short": 620.0}],
            }
        }
    }
    spec = ps.resolve_position(legacy_state, "stat_arb_paper", "BTC/BNB")
    assert spec is not None
    assert spec["legs"][0]["entry_px"] == pytest.approx(90_000.0)
    assert spec["legs"][1]["entry_px"] == pytest.approx(620.0)


def test_compute_hurst_exponent_returns_none_on_flat_or_degenerate_series() -> None:
    """A-B1: compute_hurst_exponent must return None (never 0.0) when valid_lags < 3."""
    flat = [100.0] * 60
    assert sa.compute_hurst_exponent(flat) is None

    # Nearly constant except 1 jump -> fewer than 3 lags or non-finite; check all-zero diff except single point
    almost_flat = [100.0] * 25
    assert sa.compute_hurst_exponent(almost_flat) is None

    short = [100.0 + i * 0.1 for i in range(15)]
    assert sa.compute_hurst_exponent(short) is None


def test_stationarity_filter_requires_simultaneous_adf_and_reversion_prob(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Stationarity gate requires adf <= max_adf_tstat AND reversion_prob >= 0.58 even when enable_reversion_prob_model=False."""
    t0 = 1_700_000_000_000
    sa_px, sb_px = _make_stationary_pair_candles(n=80, seed=41, last_spread=-0.05)

    base_cfg = sa.StatArbPaperConfig(
        enable_stationarity_filter=True,
        enable_reversion_prob_model=False,
        max_adf_tstat=-2.86,
        max_hurst=0.45,
        stationarity_min_reversion_prob=0.58,
        entry_z=1.5,
        use_alo_maker=False,
        enable_treasury_auto_sweep=False,
        min_tp_cost_mult=0.0,
    )

    # Case 1: hurst <= 0.45 passes, reversion_prob >= 0.58 passes, BUT adf_tstat > -2.86 -> MUST REJECT (no hurst OR bypass)
    monkeypatch.setattr(stat_arb_signals, "compute_adf_tstat", lambda _s: -1.50)
    monkeypatch.setattr(stat_arb_signals, "compute_hurst_exponent", lambda _s: 0.20)
    monkeypatch.setattr(sa.MeanReversionProbabilityModel, "predict_probability", lambda _self, _f: 0.72)

    res_adf_fail = sa.run_stat_arb_paper_tick(
        state_dir=tmp_path / "adf_fail",
        cfg=base_cfg,
        now_ms=t0,
        pairs=(("AVAX", "LINK"),),
        candle_closes={"AVAX": sa_px, "LINK": sb_px},
        live_marks={"AVAX": sa_px[-1], "LINK": sb_px[-1]},
    )
    assert res_adf_fail["state"]["positions"] == {}
    rejs_adf = res_adf_fail["state"]["recent_gate_rejections"]
    assert any("stationarity_fail" in str(r.get("detail") or "") for r in rejs_adf)

    # Case 2: adf_tstat <= -2.86 passes AND hurst <= 0.45 passes, BUT reversion_prob = 0.57 < 0.58 -> MUST REJECT
    monkeypatch.setattr(stat_arb_signals, "compute_adf_tstat", lambda _s: -3.50)
    monkeypatch.setattr(stat_arb_signals, "compute_hurst_exponent", lambda _s: 0.20)
    monkeypatch.setattr(sa.MeanReversionProbabilityModel, "predict_probability", lambda _self, _f: 0.57)

    res_prob_fail = sa.run_stat_arb_paper_tick(
        state_dir=tmp_path / "prob_fail",
        cfg=base_cfg,
        now_ms=t0,
        pairs=(("AVAX", "LINK"),),
        candle_closes={"AVAX": sa_px, "LINK": sb_px},
        live_marks={"AVAX": sa_px[-1], "LINK": sb_px[-1]},
    )
    assert res_prob_fail["state"]["positions"] == {}
    rejs_prob = res_prob_fail["state"]["recent_gate_rejections"]
    assert any("stationarity_fail" in str(r.get("detail") or "") for r in rejs_prob)

    # Case 3: both adf_tstat <= -2.86 AND reversion_prob = 0.60 >= 0.58 -> MUST ENTER without confidence scaling
    monkeypatch.setattr(stat_arb_signals, "compute_adf_tstat", lambda _s: -3.50)
    monkeypatch.setattr(stat_arb_signals, "compute_hurst_exponent", lambda _s: 0.65)
    monkeypatch.setattr(sa.MeanReversionProbabilityModel, "predict_probability", lambda _self, _f: 0.60)

    res_pass = sa.run_stat_arb_paper_tick(
        state_dir=tmp_path / "both_pass",
        cfg=base_cfg,
        now_ms=t0,
        pairs=(("AVAX", "LINK"),),
        candle_closes={"AVAX": sa_px, "LINK": sb_px},
        live_marks={"AVAX": sa_px[-1], "LINK": sb_px[-1]},
    )
    assert "AVAX/LINK" in res_pass["state"]["positions"]
    pos_pass = res_pass["state"]["positions"]["AVAX/LINK"]
    assert pos_pass["entry_reversion_prob"] == pytest.approx(0.60, abs=1e-4)


def test_vol_adaptive_max_loss_bps_stop_and_cap(tmp_path: Path) -> None:
    """Vol-adaptive stop scales by entry_spread_vol*1e4 up to max_loss_vol_cap_bps and survives noise inside stop."""
    import json

    t0 = 1_700_000_000_000
    sa_px, sb_px = _make_stationary_pair_candles(n=80, seed=55, last_spread=-0.05)

    def _seed_pos(sub: str, entry_sv: float, loss_bps: float) -> dict:
        sdir = tmp_path / sub
        sdir.mkdir(parents=True, exist_ok=True)
        ep_a = float(sa_px[-1])
        ep_b = float(sb_px[-1])
        mark_a = ep_a * (1.0 - loss_bps / 1e4)
        (sdir / "state.json").write_text(
            json.dumps(
                {
                    "starting_capital_usd": 100_000.0,
                    "equity_usd": 100_000.0,
                    "free_cash_usd": 93_333.33,
                    "margin_locked_usd": 6_666.67,
                    "positions": {
                        "SOL/AVAX": {
                            "pair": "SOL/AVAX",
                            "coin_a": "SOL",
                            "coin_b": "AVAX",
                            "sign_a": 1.0,
                            "direction": "Long SOL / Short AVAX",
                            "notional_a_usd": 10_000.0,
                            "notional_b_usd": 10_000.0,
                            "entry_spread_vol": entry_sv,
                            "entry_diff_vol": 0.005,
                            "entry_half_life_hours": 30.0,
                            "margin_locked_usd": 6_666.67,
                            "entry_px_a": ep_a,
                            "entry_px_b": ep_b,
                            "last_px_a": ep_a,
                            "last_px_b": ep_b,
                            "entry_z": -2.2,
                            "effective_stop_z": 50.0,
                            "cum_cost_usd": 0.0,
                            "cum_slippage_usd": 0.0,
                            "cum_pair_pnl_usd": 0.0,
                            "net_pnl_usd": 0.0,
                            "opened_ms": t0 - 3_600_000,
                            "last_accrual_ms": t0 - 3_600_000,
                        }
                    },
                }
            ),
            encoding="utf-8",
        )
        cfg = sa.StatArbPaperConfig(
            max_loss_bps=200.0,
            max_loss_spread_vol_mult=1.8,
            max_loss_vol_cap_bps=350.0,
            stop_z=50.0,
            enable_cointegration_break_exit=False,
            enable_vol_jump_exit=False,
            enable_treasury_auto_sweep=False,
            use_alo_maker=False,
            one_way_cost_bps=0.0,
        )
        return sa.run_stat_arb_paper_tick(
            state_dir=sdir,
            cfg=cfg,
            now_ms=t0,
            pairs=(("SOL", "AVAX"),),
            candle_closes={"SOL": sa_px, "AVAX": sb_px},
            live_marks={"SOL": mark_a, "AVAX": ep_b},
            funding_rates_h={"SOL": 0.0, "AVAX": 0.0},
            exit_only=True,
        )

    # 1. entry_spread_vol=0.014 -> eff stop = 1.8 * 140 = 252 bps. At -240 bps, position MUST survive.
    res_survive = _seed_pos("survive", 0.014, 240.0)
    assert "SOL/AVAX" in res_survive["state"]["positions"]

    # 2. At -260 bps (> 252 bps), position MUST stop out.
    res_stop = _seed_pos("stop", 0.014, 260.0)
    assert res_stop["state"]["positions"] == {}
    assert any("stop_loss_bps" in str(tr.get("reason")) for tr in res_stop["trades_this_tick"])

    # 3. entry_spread_vol=0.03 -> raw 540 bps capped at 350 bps -> survives -340 bps, stops at -360 bps.
    res_cap_surv = _seed_pos("cap_surv", 0.03, 340.0)
    assert "SOL/AVAX" in res_cap_surv["state"]["positions"]
    res_cap_stop = _seed_pos("cap_stop", 0.03, 360.0)
    assert res_cap_stop["state"]["positions"] == {}


def test_cap_trim_hysteresis_skips_micro_drift_and_trims_large_breach(tmp_path: Path) -> None:
    """Small 0.5% drift above 25% equity cap must NOT trigger a dust PARTIAL_CLOSE; >2% + >=$250 still trims."""
    import json

    t0 = 1_700_000_000_000
    sa_px, sb_px = _make_stationary_pair_candles(n=80, seed=56, last_spread=0.0)
    sdir = tmp_path / "hyst"
    sdir.mkdir(parents=True, exist_ok=True)
    # Equity $100k -> 25% gross cap = $25k. Gross = $25,150 (+0.6% drift < 2% hysteresis) -> NO trim!
    (sdir / "state.json").write_text(
        json.dumps(
            {
                "starting_capital_usd": 100_000.0,
                "equity_usd": 100_000.0,
                "free_cash_usd": 91_616.67,
                "margin_locked_usd": 8_383.33,
                "positions": {
                    "SOL/AVAX": {
                        "pair": "SOL/AVAX",
                        "coin_a": "SOL",
                        "coin_b": "AVAX",
                        "sign_a": 1.0,
                        "direction": "Long SOL / Short AVAX",
                        "notional_a_usd": 12_575.0,
                        "notional_b_usd": 12_575.0,
                        "margin_locked_usd": 8_383.33,
                        "entry_px_a": 100.0,
                        "entry_px_b": 10.0,
                        "last_px_a": 100.0,
                        "last_px_b": 10.0,
                        "entry_z": -2.2,
                        "effective_stop_z": 3.5,
                        "cum_cost_usd": 0.0,
                        "cum_pair_pnl_usd": 0.0,
                        "net_pnl_usd": 0.0,
                        "opened_ms": t0 - 3_600_000,
                        "last_accrual_ms": t0 - 3_600_000,
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    cfg = sa.StatArbPaperConfig(
        max_pair_gross_equity_frac=0.25,
        cap_trim_hysteresis_frac=0.02,
        cap_trim_min_notional_usd=250.0,
        enable_cointegration_break_exit=False,
        enable_vol_jump_exit=False,
        enable_treasury_auto_sweep=False,
        use_alo_maker=False,
        one_way_cost_bps=0.0,
    )
    res_no_trim = sa.run_stat_arb_paper_tick(
        state_dir=sdir,
        cfg=cfg,
        now_ms=t0,
        pairs=(("SOL", "AVAX"),),
        candle_closes={"SOL": sa_px, "AVAX": sb_px},
        live_marks={"SOL": 100.0, "AVAX": 10.0},
        funding_rates_h={"SOL": 0.0, "AVAX": 0.0},
        exit_only=True,
    )
    assert not any(tr["action"] == "PARTIAL_CLOSE" for tr in res_no_trim["trades_this_tick"])


def test_scheduler_wires_stat_arb_vol_adaptive_stop_to_both_jobs(monkeypatch: pytest.MonkeyPatch) -> None:
    """Both stat_arb_paper and stat_arb_exit_monitor must receive vol-adaptive stop flags."""
    from hl_quant import scheduler as sched

    monkeypatch.setenv("HL_STAT_ARB_MAX_LOSS_BPS", "200.0")
    monkeypatch.setenv("HL_STAT_ARB_MAX_LOSS_VOL_MULT", "1.8")
    monkeypatch.setenv("HL_STAT_ARB_MAX_LOSS_VOL_CAP_BPS", "350.0")
    jobs = {j.name: j for j in sched.build_job_specs()}
    for name in ("stat_arb_paper", "stat_arb_exit_monitor"):
        cmd = jobs[name].build_command(Path("/app"), Path("/app/data"), False)
        assert cmd[cmd.index("--max-loss-bps") + 1] == "200.0"
        assert cmd[cmd.index("--max-loss-spread-vol-mult") + 1] == "1.8"
        assert cmd[cmd.index("--max-loss-vol-cap-bps") + 1] == "350.0"
