"""Focused regression tests for V5 Graduated, XS core pre-rounding netting, ALO flow bps, and DVOL-VRP filter."""

from __future__ import annotations

from dataclasses import replace
import json
import math
from pathlib import Path

import pytest

from hl_quant.autopilot.config import AutopilotConfig
from hl_quant.autopilot.portable_alpha import compute_portable_alpha_overlay
from hl_quant.autopilot.portfolios.allocators import VolTargetSharpePolicy
from hl_quant.autopilot.portfolios.spec import PortfolioConfigError, load_portfolio_specs, parse_portfolio, primary_policy
from hl_quant.autopilot.rebalance_costs import RebalanceCosts
from hl_quant.autopilot.risk_budget import SAFETY_CEILINGS
from hl_quant.hl_portfolio_netting import SleeveOrderIntent
from hl_quant.portfolio.dvol_vrp_filter import compute_btc_rv21_ann_pct, evaluate_dvol_vrp_scale
from hl_quant.portfolio.xs_netting import (
    ACTIVE_V5_CORE_XS_SLEEVES,
    build_xs_combiner_target_vectors,
    compute_v5_core_pre_rounding_netting,
)

REPO_CONFIG = Path(__file__).resolve().parents[1] / "config"


def _synthetic_btc_closes(daily_vol_pct: float, days: int = 30) -> list[float]:
    step = daily_vol_pct / 100.0
    px = 90_000.0
    out = [px]
    for i in range(days):
        px *= math.exp(step if i % 2 == 0 else -step)
        out.append(px)
    return out


def test_v5_graduated_limits_and_overlay_governors() -> None:
    policy = primary_policy(REPO_CONFIG)
    assert isinstance(policy, VolTargetSharpePolicy)
    assert policy.name == "v5_live_graduated"
    assert policy.allow_shadow_sleeves is False
    assert policy.xs_cap <= SAFETY_CEILINGS["xs_cap"]
    assert policy.portable_alpha_overlay_cap <= SAFETY_CEILINGS["portable_alpha_overlay_cap"]
    assert policy.freeze_loss <= SAFETY_CEILINGS["freeze_loss"]
    assert policy.defensive_loss <= SAFETY_CEILINGS["defensive_loss"]
    assert policy.defensive_drawdown <= SAFETY_CEILINGS["defensive_drawdown"]
    assert policy.sleeve_dd_scale <= SAFETY_CEILINGS["sleeve_dd_scale"]
    assert "spot_perp_paper" not in policy.selection.allowed

    # The live fund runs without the overlay.
    live_cfg = policy.configure(AutopilotConfig(max_portable_alpha_overlay_weight=0.15))
    assert live_cfg.enable_portable_alpha_overlay is False
    assert live_cfg.max_portable_alpha_overlay_weight == 0.0

    # The governors a non-zero cap would switch on, at the volatility target the overlay was run with.
    cfg = replace(policy, portable_alpha_overlay_cap=0.25, target_ann_vol_pct=9.5).configure(
        AutopilotConfig(max_portable_alpha_overlay_weight=0.15)
    )
    assert cfg.enable_portable_alpha_overlay is True
    assert cfg.max_portable_alpha_overlay_weight == pytest.approx(0.25)
    assert cfg.portable_alpha_target_port_vol_pct == pytest.approx(9.5)
    assert cfg.portable_alpha_max_single_sleeve_weight == pytest.approx(0.12)
    assert cfg.portable_alpha_zero_netting_margin_cap == pytest.approx(0.55)

    sleeves = {
        "hyperevm_yield_stack": {"active": True},
        "tier0_lending_reserve": {"active": True},
        "xs_funding_shock_paper": {
            "active": True,
            "equity_usd": 55_000.0,
            "starting_capital_usd": 50_000.0,
            "deployed_frac": 0.45,
            "swept_share": 0.55,
            "obs_days": 17.0,
            "returns": [0.002] * 17,
            "returns_dt_hours": [24.0] * 17,
        },
        "xs_funding_vr_paper": {
            "active": True,
            "equity_usd": 54_000.0,
            "starting_capital_usd": 50_000.0,
            "deployed_frac": 0.45,
            "swept_share": 0.55,
            "obs_days": 17.0,
            "returns": [0.0018] * 17,
            "returns_dt_hours": [24.0] * 17,
        },
        "xs_clv_pressure_paper": {
            "active": True,
            "equity_usd": 52_500.0,
            "starting_capital_usd": 50_000.0,
            "deployed_frac": 0.45,
            "swept_share": 0.55,
            "obs_days": 17.0,
            "returns": [0.0015] * 17,
            "returns_dt_hours": [24.0] * 17,
        },
    }
    alloc_usd = {
        "hyperevm_yield_stack": 100_000.0,
        "tier0_lending_reserve": 12_500.0,
        "xs_funding_shock_paper": 50_000.0,
        "xs_funding_vr_paper": 45_000.0,
        "xs_clv_pressure_paper": 42_500.0,
    }
    ov = compute_portable_alpha_overlay(alloc_usd, sleeves, portfolio_nav_usd=250_000.0, cfg=cfg, tier0_apr_pct=4.5)
    assert ov["active"] is True
    assert ov["overlay_total_weight_pct"] > 15.0
    assert ov["overlay_total_weight_pct"] <= 25.0


def test_v5_core_pre_rounding_netting_excludes_non_core_and_separates_alo_savings() -> None:
    intents = [
        SleeveOrderIntent("1", "xs_clv_pressure_paper", "hypercore", "ETH", 1000.0, 0.0, 1000.0),
        SleeveOrderIntent("2", "xs_funding_vr_paper", "hypercore", "ETH", -600.0, 0.0, -600.0),
        SleeveOrderIntent("3", "xs_clv_pressure_paper", "hypercore", "SOL", 400.0, 0.0, 400.0),
        # Non-core/quarantined sleeves must be ignored completely (zero phantom crossing credit).
        SleeveOrderIntent("4", "xsec_alpha_paper", "hypercore", "SOL", -400.0, 0.0, -400.0),
        SleeveOrderIntent("5", "promoted_alpha_pool_paper", "hypercore", "ETH", -400.0, 0.0, -400.0),
        SleeveOrderIntent("6", "xs_funding_shock_paper", "hypercore", "ETH", -400.0, 0.0, -400.0),
    ]
    res = compute_v5_core_pre_rounding_netting(intents, taker_fee_bps=6.0, maker_alo_fee_bps=4.1)
    assert res["core_sleeves"] == sorted(ACTIVE_V5_CORE_XS_SLEEVES)
    assert res["participating_sleeves"] == sorted(ACTIVE_V5_CORE_XS_SLEEVES)
    assert res["gross_intent_volume_usd"] == pytest.approx(2000.0)
    assert res["internal_matched_one_way_usd"] == pytest.approx(600.0)
    assert res["internal_cancelled_volume_usd"] == pytest.approx(1200.0)
    assert res["external_net_volume_usd"] == pytest.approx(800.0)
    assert res["netting_efficiency_pct"] == pytest.approx(60.0)
    assert res["taker_unnetted_cost_usd"] == pytest.approx(1.2)
    assert res["alo_netted_cost_usd"] == pytest.approx(0.328)
    assert res["netting_savings_usd"] == pytest.approx(0.72)
    assert res["alo_maker_savings_usd"] == pytest.approx(0.152)
    assert res["total_cost_savings_usd"] == pytest.approx(0.872)


def test_build_xs_combiner_target_vectors_keeps_funding_core_and_adds_v5_core() -> None:
    specs = [
        ("xsec_alpha_paper", "hl_xsec_alpha_paper", None),
        ("xs_funding_shock_paper", "hl_xs_funding_shock_paper", None),
        ("xs_funding_vr_paper", "hl_xs_funding_vr_paper", None),
        ("xs_clv_pressure_paper", "hl_xs_clv_pressure_paper", None),
    ]
    states = {
        "xsec_alpha_paper": {"equity_usd": 50_000.0, "positions": {"BTC": {"signed_notional_usd": 10_000.0}}},
        "xs_funding_shock_paper": {"equity_usd": 50_000.0, "positions": {"ETH": {"signed_notional_usd": 10_000.0}}},
        "xs_funding_vr_paper": {"equity_usd": 50_000.0, "positions": {"ETH": {"signed_notional_usd": -5_000.0}}},
        "xs_clv_pressure_paper": {"equity_usd": 50_000.0, "positions": {"SOL": {"signed_notional_usd": 15_000.0}}},
    }
    vecs = build_xs_combiner_target_vectors(
        specs,
        states,
        {},
        funding_core_sleeves=frozenset({"xs_funding_shock_paper", "xs_funding_vr_paper"}),
    )
    assert "SOL" not in vecs["active_core_target_weights"]
    assert vecs["active_core_target_weights"]["ETH"] == pytest.approx(0.05)
    # The fund holds Funding VR and CLV Pressure. Funding Shock is only a part of the Testnet signal.
    assert vecs["v5_core_target_weights"]["ETH"] == pytest.approx(-5_000.0 / 100_000.0)
    assert vecs["v5_core_target_weights"]["SOL"] == pytest.approx(0.15)


def test_effective_flow_bps_respects_maker_cost_flag() -> None:
    legacy_costs = RebalanceCosts(AutopilotConfig(rebalance_cost_bps=5.0, use_sleeve_maker_rebalance_costs=False), {}, 100_000.0)
    maker_costs = RebalanceCosts(AutopilotConfig(rebalance_cost_bps=5.0, use_sleeve_maker_rebalance_costs=True), {}, 100_000.0)
    tgt = {"xs_funding_shock_paper": 0.20, "hip3_paper": 0.20, "tier0_lending_reserve": 0.60}
    act = {"xs_funding_shock_paper": 0.0, "hip3_paper": 0.0, "tier0_lending_reserve": 1.0}
    assert legacy_costs.effective_flow_bps(tgt, act) == pytest.approx(5.0)
    assert maker_costs.effective_flow_bps(tgt, act) == pytest.approx(1.5)


def test_dvol_vrp_filter_math_and_fail_open() -> None:
    assert compute_btc_rv21_ann_pct({"BTC": [100.0] * 10}) is None
    closes = _synthetic_btc_closes(daily_vol_pct=2.0, days=30)
    rv21 = compute_btc_rv21_ann_pct({"BTC": closes})
    assert rv21 is not None and rv21 > 30.0

    missing = evaluate_dvol_vrp_scale(btc_dvol=None, daily_closes={"BTC": closes})
    assert missing["scale"] == 1.0 and missing["triggered"] is False and missing["reason"] == "missing_dvol_or_rv"

    neg = evaluate_dvol_vrp_scale(btc_dvol=rv21 - 5.0, daily_closes={"BTC": closes}, negative_vrp_scale=0.50)
    assert neg["triggered"] is True and neg["scale"] == pytest.approx(0.50) and neg["vrp_pct"] < 0.0

    pos = evaluate_dvol_vrp_scale(btc_dvol=rv21 + 5.0, daily_closes={"BTC": closes}, negative_vrp_scale=0.50)
    assert pos["triggered"] is False and pos["scale"] == pytest.approx(1.0) and pos["vrp_pct"] > 0.0


def test_lab_v5_dvol_vrp_halves_active_sleeves_and_validates_params() -> None:
    specs = {s.id: s for s in load_portfolio_specs(REPO_CONFIG)}
    lab = specs["lab_v5_dvol_vrp"]
    assert isinstance(lab.policy, VolTargetSharpePolicy)
    assert lab.policy.enable_dvol_vrp_filter is True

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
    closes = _synthetic_btc_closes(daily_vol_pct=2.0, days=30)
    rv21 = compute_btc_rv21_ann_pct({"BTC": closes})
    assert rv21 is not None

    w_norm, rec_norm = lab.policy.allocate(sleeves, base, tier0_apr_pct=4.5, min_tier0_weight=0.05, btc_dvol=rv21 + 10.0, daily_closes={"BTC": closes})
    w_derisk, rec_derisk = lab.policy.allocate(sleeves, base, tier0_apr_pct=4.5, min_tier0_weight=0.05, btc_dvol=rv21 - 10.0, daily_closes={"BTC": closes})

    assert rec_norm["dvol_vrp_filter"]["triggered"] is False
    assert rec_derisk["dvol_vrp_filter"]["triggered"] is True
    assert w_derisk["hyperevm_yield_stack"] == pytest.approx(0.40)
    assert w_norm["hyperevm_yield_stack"] == pytest.approx(0.40)
    for k in ("cex_dex_paper", "micro_alpha_paper", "xs_funding_shock_paper", "xs_funding_vr_paper", "xs_clv_pressure_paper"):
        assert w_derisk[k] == pytest.approx(w_norm[k] * 0.5, abs=1e-6)
    assert w_derisk["tier0_lending_reserve"] > w_norm["tier0_lending_reserve"]

    bad_doc = {
        "id": "bad_vrp",
        "runner": "virtual",
        "risk_profile": "neutral",
        "allocator": {
            "type": "vol_target_sharpe",
            "params": {"enable_dvol_vrp_filter": True, "dvol_vrp_negative_scale": 1.5},
        },
        "selection": {"allowed": ["cex_dex_paper"]},
    }
    with pytest.raises(PortfolioConfigError, match="dvol_vrp_negative_scale"):
        parse_portfolio(bad_doc, "bad_vrp.yaml")


def test_v5_vol_target_sharpe_floor_does_not_cap_below_target_and_configs_use_8pct() -> None:
    specs = {s.id: s for s in load_portfolio_specs(REPO_CONFIG)}
    for pid in ("autopilot", "lab_v5_dvol_vrp"):
        pol = specs[pid].policy
        assert isinstance(pol, VolTargetSharpePolicy)
        assert pol.vol_floor_pct == pytest.approx(8.0)

    # Single-sleeve vol_floor_pct=12.0 > target_ann_vol_pct=9.5 must NOT shrink vol_scale when est_port_vol_pct < 9.5
    pol = VolTargetSharpePolicy(
        name="test_vf",
        core=(("hyperevm_yield_stack", 0.40),),
        reserve_floor=0.05,
        active_budget=0.55,
        max_sleeve_weight=0.35,
        target_ann_vol_pct=9.5,
        vol_floor_pct=12.0,
        min_vol_scale=0.25,
        sharpe_blend=0.0,
        min_history_days=7,
        lookback_days=30,
        selection=specs["autopilot"].policy.selection,  # type: ignore[attr-defined]
    )
    sleeves = {
        "hyperevm_yield_stack": {"active": True},
        "tier0_lending_reserve": {"active": True},
        "cex_dex_paper": {"active": True, "returns": [0.0005, -0.0002] * 10, "returns_dt_hours": [24.0] * 20},
        "micro_alpha_paper": {"active": True, "returns": [0.0001, -0.0001] * 10, "returns_dt_hours": [24.0] * 20},
        "xs_funding_shock_paper": {"active": True, "returns": [0.002, -0.001] * 10, "returns_dt_hours": [24.0] * 20},
    }
    base = {k: 0.0 for k in sleeves}
    _w, rec = pol.allocate(sleeves, base, tier0_apr_pct=7.0, min_tier0_weight=0.05)
    assert rec["est_port_vol_pct"] < 9.5
    assert rec["vol_scale"] == pytest.approx(1.0)


def test_xs_meta_combiner_persists_v5_core_netting_fields(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from hl_quant import hl_xs_meta_combiner as xsmc

    monkeypatch.setattr(xsmc.xsec, "plan_xsec_alpha_tick_intents", lambda *a, **kw: {"skipped": True, "intents": []})
    monkeypatch.setattr(
        xsmc.xsec,
        "apply_xsec_alpha_fills",
        lambda *a, **kw: {"skipped": True, "state": {"equity_usd": 50_000.0, "positions": {}}, "trades": [], "tick": {}},
    )
    res = xsmc.run_xs_meta_combiner_tick(
        None,
        data_root=tmp_path,
        now_ms=1_797_700_000_000,
        live_ctxs={"BTC": {"mark_px": 90_000.0, "impact_spread_bps": 2.0}},
        candles_by_coin={"BTC": []},
        funding_by_coin={},
        record_order_ledger=False,
    )
    saved = json.loads((tmp_path / "hl_xs_meta_combiner" / "state.json").read_text(encoding="utf-8"))
    assert "v5_core_target_weights" in saved
    assert "v5_core_pre_rounding_netting" in saved
    assert saved["v5_core_pre_rounding_netting"]["core_sleeves"] == sorted(ACTIVE_V5_CORE_XS_SLEEVES)
    assert res["state"]["v5_core_pre_rounding_netting"] == saved["v5_core_pre_rounding_netting"]
