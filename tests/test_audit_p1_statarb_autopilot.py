"""Regression tests for P1 #5 (Stat-Arb Zero-Beta/Stationarity/Carry/Time-Stop) & P1 #6 (Autopilot Optimization)."""

from __future__ import annotations

import inspect
import json
from pathlib import Path

import numpy as np
import pytest

from hl_quant import hl_autopilot as ap
from hl_quant import hl_stat_arb_paper as sa


def test_stat_arb_kalman_beta_and_leg_sizing(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    n = 60
    log_b = np.linspace(4.0, 4.3, n) + rng.normal(0.0, 0.01, n)
    # True beta ~ 1.5, plus a mean-reverting spread shock at the end
    spread = np.zeros(n)
    for i in range(1, n):
        spread[i] = 0.65 * spread[i - 1] + rng.normal(0.0, 0.005)
    spread[-1] = -0.06  # A cheap vs B -> Long A / Short B
    log_a = 0.5 + 1.5 * log_b + spread
    sa_px = np.exp(log_a).tolist()
    sb_px = np.exp(log_b).tolist()

    beta = sa.compute_kalman_hedge_ratio(sa_px, sb_px, lookback=60)
    assert 1.2 <= beta <= 1.8

    # Clamping check
    beta_hi = sa.compute_kalman_hedge_ratio(np.exp(3.0 * log_b).tolist(), sb_px, lookback=60)
    assert beta_hi == pytest.approx(2.0)
    beta_lo = sa.compute_kalman_hedge_ratio(np.exp(0.1 * log_b).tolist(), sb_px, lookback=60)
    assert beta_lo == pytest.approx(0.5)

    cfg = sa.StatArbPaperConfig(
        use_beta_neutral_sizing=True,
        enable_stationarity_filter=False,
        min_half_life_hours=1.0,
        max_half_life_hours=72.0,
        entry_z=1.5,
    )
    t0 = 1_700_000_000_000
    res = sa.run_stat_arb_paper_tick(
        state_dir=tmp_path / "sa",
        cfg=cfg,
        now_ms=t0,
        pairs=(("HYPE", "SOL"),),
        candle_closes={"HYPE": sa_px, "SOL": sb_px},
        live_marks={"HYPE": sa_px[-1], "SOL": sb_px[-1]},
        funding_rates_h={"HYPE": 0.0, "SOL": 0.0},
    )
    pos = res["state"]["positions"]["HYPE/SOL"]
    assert pos["notional_b_usd"] == pytest.approx(pos["entry_hedge_beta"] * pos["notional_a_usd"], rel=1e-3)
    assert pos["notional_a_usd"] + pos["notional_b_usd"] == pytest.approx(2.0 * cfg.slot_notional_usd, rel=1e-3)
    assert pos["entry_hedge_beta"] == pytest.approx(beta, rel=1e-3)
    assert pos["entry_adf_tstat"] is not None
    assert pos["entry_hurst"] is not None


def test_stat_arb_stationarity_filter_blocks_random_walk(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    n = 60
    # Pure trending/random-walk divergence (non-stationary)
    sb_px = np.exp(4.0 + np.cumsum(rng.normal(0.0, 0.005, n))).tolist()
    trend = np.linspace(0.0, 0.35, n)
    sa_px = np.exp(4.0 + trend + np.cumsum(rng.normal(0.0, 0.002, n))).tolist()

    spread = np.log(np.asarray(sa_px)) - np.log(np.asarray(sb_px))
    adf = sa.compute_adf_tstat(spread)
    hurst = sa.compute_hurst_exponent(spread)
    assert adf is None or adf > -2.86
    assert hurst is None or hurst > 0.45

    cfg = sa.StatArbPaperConfig(
        enable_stationarity_filter=True,
        max_adf_tstat=-2.86,
        max_hurst=0.45,
        entry_z=1.5,
    )
    res = sa.run_stat_arb_paper_tick(
        state_dir=tmp_path / "sa_rw",
        cfg=cfg,
        now_ms=1_700_000_000_000,
        pairs=(("AVAX", "LINK"),),
        candle_closes={"AVAX": sa_px, "LINK": sb_px},
        live_marks={"AVAX": sa_px[-1], "LINK": sb_px[-1]},
    )
    assert res["state"]["positions"] == {}


def test_stat_arb_carry_hurdle_and_time_stop(tmp_path: Path) -> None:
    rng = np.random.default_rng(99)
    n = 60
    sb_px = [100.0] * n
    spread = np.zeros(n)
    for i in range(1, n):
        spread[i] = 0.70 * spread[i - 1] + rng.normal(0.0, 0.004)
    spread[-1] = -0.05  # z < -entry_z -> Long HYPE / Short SOL
    sa_px = (100.0 * np.exp(spread)).tolist()

    # Long HYPE (+26% APR) / Short SOL (+11% APR) -> net funding = -15% APR -> blocked by 10% APR hurdle
    h_26 = 0.26 / 8760.0
    h_11 = 0.11 / 8760.0
    cfg_block = sa.StatArbPaperConfig(
        max_adverse_funding_apr_pct=10.0,
        entry_z=1.5,
    )
    res_blk = sa.run_stat_arb_paper_tick(
        state_dir=tmp_path / "sa_fund",
        cfg=cfg_block,
        now_ms=1_700_000_000_000,
        pairs=(("HYPE", "SOL"),),
        candle_closes={"HYPE": sa_px, "SOL": sb_px},
        live_marks={"HYPE": sa_px[-1], "SOL": sb_px[-1]},
        funding_rates_h={"HYPE": h_26, "SOL": h_11},
    )
    assert res_blk["state"]["positions"] == {}

    # Now allow entry (0 funding) with time_stop_half_life_mult=2.5, then advance hours_held past 2.5x half-life
    cfg_ts = sa.StatArbPaperConfig(
        entry_z=1.5,
        stop_z=5.0,
        exit_z=0.1,
        time_stop_half_life_mult=2.5,
        stop_cooldown_hours=48.0,
    )
    t0 = 1_700_000_000_000
    res_open = sa.run_stat_arb_paper_tick(
        state_dir=tmp_path / "sa_ts",
        cfg=cfg_ts,
        now_ms=t0,
        pairs=(("HYPE", "SOL"),),
        candle_closes={"HYPE": sa_px, "SOL": sb_px},
        live_marks={"HYPE": sa_px[-1], "SOL": sb_px[-1]},
        funding_rates_h={"HYPE": 0.0, "SOL": 0.0},
    )
    assert "HYPE/SOL" in res_open["state"]["positions"]
    # Force entry_half_life_hours = 4.0 and advance 11 hours (> 2.5 * 4.0 = 10h)
    st_path = tmp_path / "sa_ts" / "state.json"
    st = json.loads(st_path.read_text(encoding="utf-8"))
    st["positions"]["HYPE/SOL"]["entry_half_life_hours"] = 4.0
    st["positions"]["HYPE/SOL"]["hours_held"] = 10.5
    st_path.write_text(json.dumps(st), encoding="utf-8")

    # Keep spread still open (z ~ -2.0 so mean_reverted doesn't fire first)
    res_close = sa.run_stat_arb_paper_tick(
        state_dir=tmp_path / "sa_ts",
        cfg=cfg_ts,
        now_ms=t0 + 3_600_000,
        pairs=(("HYPE", "SOL"),),
        candle_closes={"HYPE": sa_px, "SOL": sb_px},
        live_marks={"HYPE": sa_px[-1], "SOL": sb_px[-1]},
        funding_rates_h={"HYPE": 0.0, "SOL": 0.0},
    )
    assert res_close["state"]["positions"] == {}
    assert any(tr["reason"].startswith("time_stop(") for tr in res_close["trades_this_tick"])
    assert res_close["state"]["pair_cooldowns_ms"]["HYPE/SOL"] == t0 + 49 * 3_600_000


def test_autopilot_min_risk_parity_days_and_lookthrough_hlp_cap() -> None:
    # 4 days of 4h ticks (24 ticks, dt=4h -> 4.0 days < 30 days)
    sleeves = {
        "spot_perp_paper": {
            "active": True,
            "positions_count": 3,
            "deployed_frac": 0.9,
            "internal_hlp_share": 0.10,
            "returns": [0.0005, -0.0001] * 12,
            "returns_dt_hours": [4.0] * 24,
        },
        "cross_dex_paper": {
            "active": True,
            "positions_count": 2,
            "deployed_frac": 0.2,  # idle cash triggers idle sweep
            "returns": [0.002, -0.001] * 12,
            "returns_dt_hours": [4.0] * 24,
        },
        "hip3_paper": {
            "active": True,
            "positions_count": 2,
            "deployed_frac": 0.9,
            "returns": [0.003, -0.002] * 12,
            "returns_dt_hours": [4.0] * 24,
        },
        "tier0_lending_reserve": {"active": True, "apr_pct": 5.5},
        "hlp_savings_reserve": {"active": True, "apr_pct": 12.0},
    }
    cfg_30d = ap.AutopilotConfig(
        min_risk_parity_days=30.0,
        enable_idle_sleeve_hlp_sweep=True,
        enable_idle_sleeve_lending_sweep=True,
        max_hlp_reserve_weight=0.10,
    )
    w_4d = ap.compute_autopilot_target_weights(sleeves, cta_active=False, cfg=cfg_30d)
    # With 4d < 30d, risk-parity is bypassed and stable DEFAULT_BASE_WEIGHTS prior (0.30 vs 0.20 -> 3:2) is used
    # Look-through HLP = direct HLP + spot_perp_w * 0.10 <= 0.10
    look_through_hlp = w_4d["hlp_savings_reserve"] + w_4d["spot_perp_paper"] * 0.10
    assert look_through_hlp <= 0.10 + 1e-4
    assert sum(w_4d.values()) == pytest.approx(1.0, abs=1e-4)

    # Compare against cfg with min_risk_parity_days=0.0 (same 4d data would tilt differently)
    cfg_0d = ap.AutopilotConfig(min_risk_parity_days=0.0, enable_idle_sleeve_hlp_sweep=False)
    w_prior = ap.compute_autopilot_target_weights(sleeves, cta_active=False, cfg=ap.AutopilotConfig(min_risk_parity_days=30.0, enable_idle_sleeve_hlp_sweep=False))
    w_rp = ap.compute_autopilot_target_weights(sleeves, cta_active=False, cfg=cfg_0d)
    assert w_prior != w_rp
    assert w_prior["cross_dex_paper"] != w_rp["cross_dex_paper"]


def test_autopilot_hyperevm_yield_stack_gated_and_bounded(tmp_path: Path) -> None:
    data_root = tmp_path / "paper"
    (data_root / "hl_spot_perp_paper").mkdir(parents=True)
    (data_root / "hl_spot_perp_paper" / "state.json").write_text(
        json.dumps({"equity_usd": 100_000.0, "free_cash_usd": 50_000.0, "hlp_reserve_usd": 10_000.0, "positions": {"BTC": {}}}),
        encoding="utf-8",
    )
    (data_root / "hl_hyperevm_yield_stack").mkdir(parents=True)
    (data_root / "hl_hyperevm_yield_stack" / "snapshot.json").write_text(
        json.dumps(
            {
                "inputs": {"hlp_apr_pct": 12.0, "morpho_feusd_apy_pct": 5.5},
                "strategies": [
                    {"name": "kHYPE + Core Short", "rate_type": "Floating", "net_deposit_apr_pct": 14.2, "liq_buffer_pct": 35.0}
                ],
            }
        ),
        encoding="utf-8",
    )
    (data_root / "hl_hyperevm_defi").mkdir(parents=True)
    (data_root / "hl_hyperevm_defi" / "snapshot.json").write_text(
        json.dumps({"chain": {"usdt0_peg_discount_bps": -8.0}}),
        encoding="utf-8",
    )

    cfg = ap.AutopilotConfig(
        max_yield_stack_weight=0.12,
        enable_idle_sleeve_lending_sweep=True,
        enable_idle_sleeve_hlp_sweep=True,
    )
    res = ap.run_autopilot_tick(
        data_root=data_root,
        cfg=cfg,
        now_ms=1_700_000_000_000,
        daily_closes={"BTC": [100.0 + i * 0.5 for i in range(45)]},
    )
    st = res["state"]
    assert 0.0 < st["yield_stack_weight"] <= 0.12
    assert st["yield_stack_apr_pct"] == pytest.approx(14.2)
    assert st["look_through_hlp_weight_pct"] <= 10.0 + 1e-2
    assert sum(st["actual_weights"].values()) == pytest.approx(1.0, abs=1e-3)

    # Now simulate USDT0 depeg (> 50 bps) -> Yield Stack must be gated to 0.0
    (data_root / "hl_hyperevm_defi" / "snapshot.json").write_text(
        json.dumps({"chain": {"usdt0_peg_discount_bps": -120.0}}),
        encoding="utf-8",
    )
    sleeves = ap.collect_desk_sleeve_metrics(data_root)
    assert sleeves["tier0_lending_reserve"]["yield_stack_healthy"] is False
    w_depeg = ap.compute_autopilot_target_weights(sleeves, cta_active=False, cfg=cfg)
    assert w_depeg.get("hyperevm_yield_stack", 0.0) == 0.0


def test_autopilot_cta_oversold_and_rebound_whipsaw_guards() -> None:
    # Steady downtrend > 20% over 30d -> oversold guard scales short by 0.5x
    down_closes = [100.0 * (0.99 ** i) for i in range(45)]
    assert (down_closes[-1] / down_closes[-31]) - 1.0 < -0.20

    cfg_base = ap.AutopilotConfig(cta_oversold_30d_ret_threshold=-1.0, cta_rebound_vol_mult=100.0)
    cfg_guard = ap.AutopilotConfig(cta_oversold_30d_ret_threshold=-0.20, cta_oversold_short_scale=0.50, cta_rebound_vol_mult=1.5)

    w_base = ap.compute_crisis_cta_weights({"BTC": down_closes}, cfg=cfg_base)
    w_oversold = ap.compute_crisis_cta_weights({"BTC": down_closes}, cfg=cfg_guard)
    assert w_base["weights"]["BTC"] < 0.0
    assert w_oversold["assets"]["BTC"]["oversold_guard_active"] is True
    assert abs(w_oversold["weights"]["BTC"]) < abs(w_base["weights"]["BTC"])

    # Now add a sharp 3-day rebound (> 1.5 * daily_vol * sqrt(3)) while 10/20/40d TSMOM is still negative
    rebound_closes = list(down_closes[:-3]) + [down_closes[-4] * 1.04, down_closes[-4] * 1.08, down_closes[-4] * 1.12]
    w_rebound = ap.compute_crisis_cta_weights({"BTC": rebound_closes}, cfg=cfg_guard)
    assert w_rebound["assets"]["BTC"]["rebound_guard_active"] is True
    assert w_rebound["weights"].get("BTC", 0.0) == 0.0

    # Portfolio-level crisis_cta cap remains <= 5.0%
    tw = ap.compute_autopilot_target_weights(
        {"spot_perp_paper": {"active": True, "positions_count": 1, "deployed_frac": 1.0}},
        cta_active=True,
        cfg=cfg_guard,
    )
    assert tw["crisis_cta"] <= 0.05 + 1e-9


def test_live_runner_defaults_wired() -> None:
    import scripts.analytics.run_hl_autopilot_tick as ap_cli
    import scripts.analytics.run_hl_stat_arb_paper_tick as sa_cli

    sa_sig = inspect.signature(sa_cli.main)
    assert sa_sig.parameters["use_beta_neutral_sizing"].default.default is True
    assert sa_sig.parameters["enable_stationarity_filter"].default.default is True
    assert sa_sig.parameters["min_half_life_hours"].default.default == 3.5
    assert sa_sig.parameters["max_half_life_hours"].default.default == 72.0
    assert sa_sig.parameters["max_funding_drag_share"].default.default == 0.25
    assert sa_sig.parameters["max_adverse_funding_apr_pct"].default.default == 10.0
    assert sa_sig.parameters["time_stop_half_life_mult"].default.default == 2.5
    assert sa_sig.parameters["stop_z"].default.default == 3.1
    assert sa_sig.parameters["exit_z"].default.default == 0.10
    assert sa_sig.parameters["use_alo_maker"].default.default is True
    assert sa_sig.parameters["idle_cash_lending_apr_pct"].default.default is None

    ap_sig = inspect.signature(ap_cli.main)
    assert ap_sig.parameters["rebalance_deadband_pct"].default.default == 10.0
    assert ap_sig.parameters["min_rebalance_interval_hours"].default.default == 24.0
    assert ap_sig.parameters["min_risk_parity_days"].default.default == 30.0
    assert ap_sig.parameters["max_yield_stack_weight"].default.default == 0.0
