"""Focused regression tests for PR-A: capital efficiency, Portable Alpha, and PAP execution."""

from __future__ import annotations

from hl_quant import hl_capital_efficiency as ce
from hl_quant import hl_promoted_alpha_pool_paper as pap
from hl_quant.autopilot.config import AutopilotConfig
from hl_quant.autopilot.portable_alpha import compute_portable_alpha_overlay


def test_promoted_alpha_pool_included_in_hypercore_margin_sleeves() -> None:
    assert "promoted_alpha_pool_paper" in ce.HYPERCORE_MARGIN_SLEEVES


def test_promoted_alpha_pool_defaults_aligned_with_6h_alo() -> None:
    cfg = pap.default_promoted_alpha_pool_config()
    assert cfg.rebalance_interval_hours == 6.0
    assert cfg.weight_ema_alpha == 0.45
    assert cfg.max_impact_spread_bps == 10.0
    assert cfg.enable_dvol_spike_guard is True


def test_portable_alpha_allows_fixed_approved_observation_sleeve_on_epoch_baseline() -> None:
    cfg = AutopilotConfig(
        enable_portable_alpha_overlay=True,
        max_portable_alpha_overlay_weight=0.15,
        portable_alpha_max_single_sleeve_weight=0.12,
        fixed_sleeve_caps=(("promoted_alpha_pool_paper", 0.35),),
    )
    alloc_usd = {
        "hyperevm_yield_stack": 40_000.0,
        "tier0_lending_reserve": 25_000.0,
        "promoted_alpha_pool_paper": 35_000.0,
    }
    sleeves = {
        "promoted_alpha_pool_paper": {
            "active": True,
            "equity_usd": 50_100.0,
            "starting_capital_usd": 50_500.0,  # underwater lifetime
            "epoch_start_equity_usd": 50_000.0,  # profitable in current epoch
            "trailing_dd_pct": 0.5,
            "readiness_tier": "Observation",
            "reserve_apr_pct": 4.5,
            "returns": [0.0015] * 14,
            "returns_dt_hours": [24.0] * 14,
            "obs_days": 14.0,
            "annualized_vol_pct": 8.0,
            "leverage": 1.0,
            "deployed_frac": 0.8,
        }
    }
    res = compute_portable_alpha_overlay(
        alloc_usd,
        sleeves,
        portfolio_nav_usd=100_000.0,
        portfolio_dd_pct=0.2,
        portfolio_ann_vol_pct=4.0,
        cfg=cfg,
        yield_collat_cfg=ce.YieldCollateralConfig(),
        tier0_apr_pct=4.5,
    )
    assert res["active"] is True
    assert res["overlay_usd"].get("promoted_alpha_pool_paper", 0.0) > 0.0
