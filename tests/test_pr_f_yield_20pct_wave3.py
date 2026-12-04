from __future__ import annotations

from typing import Any

import pytest

from hl_quant import hl_autopilot as ap
from hl_quant.hl_diagnostics_doctor import extract_position_nominal_apr


def test_min_healthy_cex_dex_weight_retains_floor_and_drops_when_unhealthy() -> None:
    base_sleeves: dict[str, dict[str, Any]] = {
        "tier0_lending_reserve": {"active": True, "apr_pct": 9.45},
        "hlp_savings_reserve": {"active": True, "apr_pct": 12.21},
        "stat_arb_paper": {"active": True, "equity_usd": 100_500.0, "starting_capital_usd": 100_000.0, "positions_count": 0, "deployed_frac": 0.0, "returns": [0.002] * 12, "returns_dt_hours": [4.0] * 12},
        "micro_alpha_paper": {"active": True, "equity_usd": 25_150.0, "starting_capital_usd": 25_000.0, "positions_count": 0, "deployed_frac": 0.0, "returns": [0.002] * 12, "returns_dt_hours": [4.0] * 12},
        "cex_dex_paper": {"active": True, "equity_usd": 100_030.0, "starting_capital_usd": 100_000.0, "positions_count": 0, "deployed_frac": 0.0, "trailing_dd_pct": 0.03, "readiness_tier": "Sandbox", "readiness_cap_weight": 0.10},
    }
    cfg = ap.AutopilotConfig(
        min_stat_arb_weight=0.34,
        stat_arb_pre_gate_cap_weight=0.38,
        min_micro_alpha_weight=0.14,
        micro_alpha_pre_gate_cap_weight=0.16,
        min_healthy_cex_dex_weight=0.08,
        max_tier0_reserve_weight=0.15,
        target_hlp_reserve_weight=0.19,
        max_hlp_reserve_weight=0.20,
        unhedged_hlp_reserve_cap=0.20,
        enable_idle_sleeve_hlp_sweep=True,
        enable_idle_sleeve_lending_sweep=True,
        sweep_all_idle_cash=True,
        enforce_readiness_caps=True,
    )
    w_ok = ap.compute_autopilot_target_weights(base_sleeves, cta_active=True, cfg=cfg)
    assert w_ok["cex_dex_paper"] >= 0.08
    assert w_ok["stat_arb_paper"] >= 0.34
    assert w_ok["micro_alpha_paper"] >= 0.14
    assert w_ok["hlp_savings_reserve"] <= 0.20
    assert w_ok["crisis_cta"] <= 0.05
    assert w_ok["tier0_lending_reserve"] >= 0.10
    assert sum(w_ok.values()) == pytest.approx(1.0, abs=1e-3)

    # Underwater cex_dex_paper (< 99% starting capital) must NOT be protected by min_healthy_cex_dex_weight
    unhealthy_sleeves = {
        **base_sleeves,
        "cex_dex_paper": {"active": True, "equity_usd": 98_500.0, "starting_capital_usd": 100_000.0, "positions_count": 0, "deployed_frac": 0.0, "trailing_dd_pct": 1.5, "readiness_tier": "Sandbox", "readiness_cap_weight": 0.10},
    }
    w_bad = ap.compute_autopilot_target_weights(unhealthy_sleeves, cta_active=True, cfg=cfg)
    assert w_bad["cex_dex_paper"] < 0.08


def test_wave3_autopilot_projects_20pct_net_apy_on_live_sleeve_profile() -> None:
    sleeves: dict[str, dict[str, Any]] = {
        "tier0_lending_reserve": {"active": True, "apr_pct": 9.45},
        "hlp_savings_reserve": {"active": True, "apr_pct": 12.21},
        "stat_arb_paper": {"active": True, "equity_usd": 100_527.0, "starting_capital_usd": 100_000.0, "positions_count": 0, "deployed_frac": 0.0, "returns": [0.00527 / 30] * 30, "returns_dt_hours": [4.0] * 30},
        "micro_alpha_paper": {"active": True, "equity_usd": 25_108.0, "starting_capital_usd": 25_000.0, "positions_count": 0, "deployed_frac": 0.0, "returns": [0.00431 / 18] * 18, "returns_dt_hours": [4.0] * 18},
        "cex_dex_paper": {"active": True, "equity_usd": 100_028.0, "starting_capital_usd": 100_000.0, "positions_count": 0, "deployed_frac": 0.0, "trailing_dd_pct": 0.03},
    }
    cfg = ap.AutopilotConfig(
        min_stat_arb_weight=0.34,
        stat_arb_pre_gate_cap_weight=0.38,
        min_micro_alpha_weight=0.14,
        micro_alpha_pre_gate_cap_weight=0.16,
        min_healthy_cex_dex_weight=0.08,
        max_tier0_reserve_weight=0.15,
        target_hlp_reserve_weight=0.19,
        max_hlp_reserve_weight=0.20,
        unhedged_hlp_reserve_cap=0.20,
        carry_tilt_strength=1.0,
        enable_idle_sleeve_hlp_sweep=True,
        enable_idle_sleeve_lending_sweep=True,
        sweep_all_idle_cash=True,
        enforce_readiness_caps=True,
    )
    w = ap.compute_autopilot_target_weights(sleeves, cta_active=True, cfg=cfg)
    realized_sleeve_net_apr = {
        "stat_arb_paper": 29.93,
        "micro_alpha_paper": 41.37,
        "cex_dex_paper": 9.45,
        "hlp_savings_reserve": 12.21,
        "tier0_lending_reserve": 9.45,
        "crisis_cta": 54.23,
    }
    projected_net_apy = sum(w[k] * realized_sleeve_net_apr.get(k, 0.0) for k in w)
    assert projected_net_apy >= 20.0


def test_extract_position_nominal_apr_falls_back_to_ewma_when_live_missing_or_zero() -> None:
    assert extract_position_nominal_apr({"live_spread_apr_pct": None, "ewma_spread_apr_pct": 4.48, "entry_spread_apr_pct": 25.8}) == pytest.approx(4.48)
    assert extract_position_nominal_apr({"live_spread_apr_pct": 0.0, "ewma_spread_apr_pct": 4.48, "entry_spread_apr_pct": 25.8}) == pytest.approx(4.48)
    assert extract_position_nominal_apr({"live_spread_apr_pct": 12.5, "ewma_spread_apr_pct": 4.48}) == pytest.approx(12.5)
