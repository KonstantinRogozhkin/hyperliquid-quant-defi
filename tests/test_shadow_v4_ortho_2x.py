"""Focused tests for Shadow V4 (Orthogonal 2x) and VolTargetSharpePolicy."""

from __future__ import annotations

from pathlib import Path

import pytest

from hl_quant.autopilot.portfolios.allocators import VolTargetSharpePolicy
from hl_quant.autopilot.portfolios.spec import PortfolioConfigError, load_portfolio_specs, parse_portfolio
from hl_quant.autopilot.risk_budget import QUARANTINE
from hl_quant.portfolio.shadow_sleeve_exposures import SHADOW_ORTHOGONAL_SLEEVES


def test_v4_ortho_2x_yaml_loads_and_preserves_quarantine_boundaries() -> None:
    specs = {s.id: s for s in load_portfolio_specs(Path("config"))}
    assert "v4_ortho_2x" in specs
    v4 = specs["v4_ortho_2x"]
    assert not v4.is_primary
    assert isinstance(v4.policy, VolTargetSharpePolicy)
    assert v4.policy.allow_shadow_sleeves is True
    assert SHADOW_ORTHOGONAL_SLEEVES.issubset(set(v4.policy.selection.allowed))
    # Legacy toxic sleeves remain strictly quarantined even for shadow V4
    q_v4 = v4.policy.quarantined_sleeves()
    for blocked in ("stat_arb_paper", "mm_as_sleeve", "metamodel_paper", "xsec_alpha_paper"):
        assert blocked in q_v4
    # Primary fund quarantine is untouched
    assert SHADOW_ORTHOGONAL_SLEEVES.issubset(QUARANTINE)


def test_primary_portfolio_rejects_allow_shadow_sleeves() -> None:
    doc = {
        "id": "autopilot",
        "name": "Autopilot",
        "runner": "primary",
        "limits": {
            "xs_cap": 0.45,
            "cta_cap": 0.02,
            "coin_cap": 0.035,
            "coin_cap_headroom": 0.95,
            "coin_risk_cap": 0.0015,
            "net_delta_cap": 0.03,
            "freeze_loss": 0.003,
            "defensive_loss": 0.006,
            "defensive_drawdown": 0.02,
            "sleeve_dd_scale": 2.5,
            "override_config_caps": True,
            "cta_below_reserve_exit": True,
            "portable_alpha_overlay_cap": 0.15,
        },
        "allocator": {
            "type": "vol_target_sharpe",
            "name": "bad_primary",
            "params": {"allow_shadow_sleeves": True},
        },
    }
    with pytest.raises(PortfolioConfigError, match="allow_shadow_sleeves"):
        parse_portfolio(doc, "test")


def test_vol_target_sharpe_cold_start_priors_and_mature_allocation() -> None:
    policy = VolTargetSharpePolicy(
        name="v4_test",
        core=(("hyperevm_yield_stack", 0.35),),
        reserve_floor=0.05,
        active_budget=0.60,
        max_sleeve_weight=0.25,
        target_ann_vol_pct=6.0,
        allow_shadow_sleeves=True,
        prior_weights=(("options_vrp_paper", 0.10), ("cex_dex_paper", 0.15)),
    )
    base = {"hyperevm_yield_stack": 0.0, "tier0_lending_reserve": 0.0, "options_vrp_paper": 0.0, "cex_dex_paper": 0.0}
    sleeves = {
        "options_vrp_paper": {"active": True, "daily_returns": []},
        "cex_dex_paper": {"active": True, "daily_returns": [0.001, 0.0008, 0.0012, 0.0009, 0.0011, 0.001, 0.001, 0.0009]},
    }
    w, rec = policy.allocate(sleeves, base, tier0_apr_pct=4.5, min_tier0_weight=0.05)
    assert w["hyperevm_yield_stack"] == pytest.approx(0.35, abs=1e-6)
    assert w["options_vrp_paper"] == pytest.approx(0.10, abs=1e-6)
    assert w["cex_dex_paper"] > 0.0
    assert w["tier0_lending_reserve"] >= 0.05 - 1e-6
    assert sum(w.values()) == pytest.approx(1.0, abs=1e-6)
    assert rec["allocator"] == "vol_target_sharpe"


@pytest.mark.parametrize("blend", [0.0, 0.5, 1.0])
def test_vol_floor_applies_before_scoring_flat_and_low_vol_sleeves(blend: float) -> None:
    policy = VolTargetSharpePolicy(sharpe_blend=blend, vol_floor_pct=2, active_budget=0.4, max_sleeve_weight=0.4)
    sleeves = {
        "cex_dex_paper": {"active": True, "full_returns": [0.001] * 8, "full_returns_dt_hours": [24] * 8},
        "micro_alpha_paper": {"active": True, "full_returns": [0.0005, 0.0015] * 4, "full_returns_dt_hours": [24] * 8},
    }
    w, rec = policy.allocate(sleeves, dict.fromkeys(sleeves, 0.0), tier0_apr_pct=7.16)
    assert w["micro_alpha_paper"] == pytest.approx(0.2)
    assert w["cex_dex_paper"] == pytest.approx(0.2)
    assert rec["observed_sleeve_vol_pct"]["cex_dex_paper"] == 0
    assert 0 < rec["observed_sleeve_vol_pct"]["micro_alpha_paper"] < rec["vol_floor_pct"]


@pytest.mark.parametrize("portfolio", ["v4_ortho_2x", "v5_target_30"])
def test_shadow_mature_scores_keep_risk_differentiation_and_caps(portfolio: str) -> None:
    policy = next(s.policy for s in load_portfolio_specs(Path("config")) if s.id == portfolio)
    assert isinstance(policy, VolTargetSharpePolicy)
    pap = "promoted_alpha_pool_paper"
    sleeves = {k: {"active": True} for k in policy.selection.allowed}
    for k, amplitude in (("cex_dex_paper", 0), ("micro_alpha_paper", 0.00001), (pap, 0.01)):
        sleeves[k].update(full_returns=[amplitude, -amplitude] * 5, full_returns_dt_hours=[24] * 10)
    w, rec = policy.allocate(sleeves, dict.fromkeys(sleeves, 0.0), tier0_apr_pct=7.16, min_tier0_weight=0.05)
    assert pap not in rec["incubating"]
    assert 0.005 < w[pap] < w["micro_alpha_paper"] <= policy.max_sleeve_weight
    assert w["tier0_lending_reserve"] >= policy.reserve_floor - 1e-9
    assert sum(w.values()) == pytest.approx(1)
