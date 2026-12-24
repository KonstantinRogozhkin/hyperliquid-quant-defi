"""Regression tests for Cboe SKEW tail-risk filter and Multi-Class Alpha Hunt signal kernels."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from hl_quant.alpha.multi_class_signals import (
    compute_c2_inst_vs_upbit_scores,
    compute_c3_btc_resid_mr_scores,
    compute_d2_uw_callimb_fade_position,
    compute_e2_hip3_opt_cp_scores,
    normalize_dollar_neutral_weights,
)
from hl_quant.autopilot.portfolios.allocators import VolTargetSharpePolicy
from hl_quant.autopilot.portfolios.spec import PortfolioConfigError, load_portfolio_specs, parse_portfolio
from hl_quant.portfolio.cboe_skew_filter import evaluate_cboe_skew_scale, read_latest_cboe_skew


def test_cboe_skew_filter_fail_open_and_thresholds() -> None:
    assert evaluate_cboe_skew_scale(cboe_skew=None)["scale"] == 1.0
    assert evaluate_cboe_skew_scale(cboe_skew=float("nan"))["triggered"] is False
    assert evaluate_cboe_skew_scale(cboe_skew=-10.0)["reason"] == "missing_cboe_skew"

    normal = evaluate_cboe_skew_scale(cboe_skew=138.0, skew_threshold=145.0, high_skew_scale=0.60)
    assert normal["triggered"] is False
    assert normal["scale"] == 1.0

    boundary = evaluate_cboe_skew_scale(cboe_skew=145.0, skew_threshold=145.0, high_skew_scale=0.60)
    assert boundary["triggered"] is False

    high = evaluate_cboe_skew_scale(cboe_skew=152.5, skew_threshold=145.0, high_skew_scale=0.60)
    assert high["triggered"] is True
    assert high["scale"] == pytest.approx(0.60)
    assert high["reason"] == "high_skew_derisk"


def test_read_latest_cboe_skew_fail_open_csv_and_json(tmp_path: Path) -> None:
    assert read_latest_cboe_skew(None) is None
    assert read_latest_cboe_skew(tmp_path) is None

    cboe_dir = tmp_path / "cboe"
    cboe_dir.mkdir()
    (cboe_dir / "SKEW_History.csv").write_text(
        "DATE,CLOSE\n2026-12-20,141.2\n2026-12-21,bad\n2026-12-22,149.8\n",
        encoding="utf-8",
    )
    assert read_latest_cboe_skew(tmp_path) == pytest.approx(149.8)

    (tmp_path / "cboe_skew.json").write_text('{"cboe_skew": 153.4}', encoding="utf-8")
    assert read_latest_cboe_skew(tmp_path) == pytest.approx(153.4)


def test_lab_v5_cboe_skew_portfolio_loads_and_scales_active_risk() -> None:
    portfolios = {p.id: p for p in load_portfolio_specs(Path("config"))}
    assert "lab_v5_cboe_skew" in portfolios
    lab = portfolios["lab_v5_cboe_skew"]
    assert isinstance(lab.policy, VolTargetSharpePolicy)
    assert lab.policy.enable_cboe_skew_filter is True
    assert lab.policy.cboe_skew_threshold == pytest.approx(145.0)
    assert lab.policy.cboe_skew_high_scale == pytest.approx(0.60)

    sleeves = {
        "hyperevm_yield_stack": {"active": True},
        "tier0_lending_reserve": {"active": True},
        "cex_dex_paper": {"active": True},
        "micro_alpha_paper": {"active": True},
        "xs_funding_shock_paper": {"active": True},
        "xs_funding_vr_paper": {"active": True},
        "xs_clv_pressure_paper": {"active": True},
    }
    base = {k: 0.0 for k in sleeves}

    w_norm, rec_norm = lab.policy.allocate(sleeves, base, tier0_apr_pct=7.0, min_tier0_weight=0.05, cboe_skew=135.0)
    w_high, rec_high = lab.policy.allocate(sleeves, base, tier0_apr_pct=7.0, min_tier0_weight=0.05, cboe_skew=155.0)

    assert rec_norm["cboe_skew_filter"]["triggered"] is False
    assert rec_high["cboe_skew_filter"]["triggered"] is True
    active_keys = ("cex_dex_paper", "micro_alpha_paper", "xs_funding_shock_paper", "xs_funding_vr_paper", "xs_clv_pressure_paper")
    for k in active_keys:
        assert w_high[k] == pytest.approx(w_norm[k] * 0.60, abs=1e-6)
    assert w_high["tier0_lending_reserve"] > w_norm["tier0_lending_reserve"]


def test_lab_v5_cboe_skew_rejects_invalid_scale() -> None:
    bad_doc = {
        "id": "bad_skew",
        "runner": "virtual",
        "risk_profile": "neutral",
        "allocator": {
            "type": "vol_target_sharpe",
            "params": {"enable_cboe_skew_filter": True, "cboe_skew_high_scale": 1.5},
        },
        "selection": {"allowed": ["cex_dex_paper"]},
    }
    with pytest.raises(PortfolioConfigError, match="cboe_skew_high_scale"):
        parse_portfolio(bad_doc, "bad_skew.yaml")


def test_c3_btc_resid_mr_causality_and_liquidity_mask() -> None:
    idx = pd.date_range("2026-01-01", periods=240, freq="1h", tz="UTC")
    rng = np.random.default_rng(7)
    btc = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.005, len(idx))))
    sol = 10.0 * np.exp(np.cumsum(rng.normal(0.0, 0.01, len(idx))))
    illq = 1.0 * np.exp(np.cumsum(rng.normal(0.0, 0.01, len(idx))))

    close = pd.DataFrame({"BTC": btc, "SOL": sol, "ILLQ": illq}, index=idx)
    dvol = pd.DataFrame({"BTC": 5e6, "SOL": 2e6, "ILLQ": 1e3}, index=idx)

    sc_full = compute_c3_btc_resid_mr_scores(close, dvol, min_daily_vol_usd=1_000_000.0)
    sc_trunc = compute_c3_btc_resid_mr_scores(close.iloc[:200], dvol.iloc[:200], min_daily_vol_usd=1_000_000.0)

    assert sc_full["ILLQ"].isna().all()
    assert pd.Series(sc_full["SOL"].iloc[:200]).equals(sc_trunc["SOL"])


def test_c2_inst_vs_upbit_causality_and_direction() -> None:
    idx = pd.date_range("2025-01-01", periods=60, freq="1D", tz="UTC")
    wiggle = np.sin(np.arange(60)) * 0.5
    cb = pd.DataFrame({"ETH": np.linspace(100, 140, 60), "SOL": 100.0 + wiggle}, index=idx)
    kr = pd.DataFrame({"ETH": np.linspace(50, 70, 60), "SOL": 50.0 + wiggle * 0.5}, index=idx)
    up = pd.DataFrame({"ETH": 80.0 + wiggle, "SOL": np.linspace(80, 160, 60)}, index=idx)

    sc = compute_c2_inst_vs_upbit_scores(cb, kr, up, z_window_days=20)
    assert sc.iloc[-1]["ETH"] > sc.iloc[-1]["SOL"]


def test_d2_uw_callimb_fade_is_strictly_lagged() -> None:
    idx = pd.date_range("2025-01-01", periods=60, freq="1D", tz="UTC")
    call_v = pd.Series(np.full(60, 100.0), index=idx)
    put_v = pd.Series(np.full(60, 100.0), index=idx)
    call_v.iloc[40:] = 500.0  # sudden call euphoria

    p_before = compute_d2_uw_callimb_fade_position(call_v.iloc[:41], put_v.iloc[:41])
    p_full = compute_d2_uw_callimb_fade_position(call_v, put_v)
    # Day 40 itself must NOT see day 40's shock (strict +1d shift)
    assert p_full.iloc[40] == pytest.approx(p_before.iloc[40])
    assert abs(p_full.iloc[-1]) <= 0.50 + 1e-12


def test_e2_hip3_opt_cp_lag_and_dollar_neutral_weights() -> None:
    idx = pd.date_range("2025-01-01", periods=50, freq="1D", tz="UTC")
    rng = np.random.default_rng(11)
    cv = pd.DataFrame(rng.uniform(100, 300, (50, 6)), index=idx, columns=list("ABCDEF"))
    pv = pd.DataFrame(rng.uniform(100, 300, (50, 6)), index=idx, columns=list("ABCDEF"))

    sc = compute_e2_hip3_opt_cp_scores(cv, pv, z_window_days=20)
    # Perturb last day -> last row score must NOT change due to +1d lag
    cv2 = cv.copy()
    cv2.iloc[-1] = 1e6
    sc2 = compute_e2_hip3_opt_cp_scores(cv2, pv, z_window_days=20)
    assert sc.iloc[-1].equals(sc2.iloc[-1])

    w = normalize_dollar_neutral_weights(sc.iloc[-1], top_k=2, max_weight=0.30, target_gross=1.0)
    assert w.sum() == pytest.approx(0.0, abs=1e-9)
    assert w.abs().sum() == pytest.approx(1.0, abs=1e-9)
    assert w.abs().max() <= 0.30 + 1e-9
