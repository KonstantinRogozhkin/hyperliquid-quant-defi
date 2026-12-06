"""Wave 8 regression tests for Autopilot 20% APY architecture fixes."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from hl_quant import hl_autopilot as ap


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _seed_sleeve(
    root: Path,
    dir_name: str,
    *,
    equity_usd: float,
    starting_capital_usd: float,
    deployed_frac: float = 0.50,
    positions_count: int = 2,
    apr_pct: float = 12.0,
    trailing_dd_pct: float = 0.2,
    returns: list[float] | None = None,
) -> None:
    _write_json(
        root / dir_name / "state.json",
        {
            "equity_usd": equity_usd,
            "starting_capital_usd": starting_capital_usd,
            "deployed_frac": deployed_frac,
            "positions_count": positions_count,
            "apr_pct": apr_pct,
            "trailing_dd_pct": trailing_dd_pct,
            "returns": returns if returns is not None else [0.0012] * 16,
            "returns_dt_hours": [4.0] * len(returns if returns is not None else [0.0012] * 16),
        },
    )


def test_hlp_inflow_capped_at_target_and_lockup_constrains_target_weights() -> None:
    """Excess Tier-0 / idle cash never pushes HLP above target_hlp_reserve_weight, and active lockup constrains targets."""
    sleeves = {
        "spot_perp_paper": {"active": True, "positions_count": 2, "deployed_frac": 0.20, "swept_share": 0.70, "returns": [0.001] * 12},
        "stat_arb_paper": {"active": True, "positions_count": 2, "deployed_frac": 0.20, "swept_share": 0.70, "returns": [0.0015] * 12},
        "tier0_lending_reserve": {"active": True, "apr_pct": 4.0},
        "hlp_savings_reserve": {"active": True, "apr_pct": 12.0},
    }
    cfg = ap.AutopilotConfig(
        target_hlp_reserve_weight=0.09,
        max_hlp_reserve_weight=0.10,
        max_tier0_reserve_weight=0.15,
        min_tier0_reserve_weight=0.10,
        enable_idle_sleeve_hlp_sweep=True,
        idle_sleeve_max_deployed_frac=0.50,
    )
    w_no_lock = ap.compute_autopilot_target_weights(sleeves, cta_active=False, cfg=cfg)
    assert w_no_lock["hlp_savings_reserve"] <= cfg.max_hlp_reserve_weight + 1e-4

    # When HLP is locked at 14% and Tier-0 out-yields HLP, lookthrough Tier-0 shortfall does not raid locked HLP
    sleeves_t0_higher = {
        **sleeves,
        "tier0_lending_reserve": {"active": True, "apr_pct": 14.0},
        "hlp_savings_reserve": {"active": True, "apr_pct": 8.0},
    }
    w_locked = ap.compute_autopilot_target_weights(
        sleeves_t0_higher,
        cta_active=False,
        cfg=cfg,
        hlp_lockup_active=True,
        locked_hlp_weight=0.14,
    )
    assert w_locked["hlp_savings_reserve"] <= cfg.max_hlp_reserve_weight + 1e-4
    assert sum(w_locked.values()) == pytest.approx(1.0, abs=1e-3)


def test_readiness_recommended_cap_weight_pct_zero_blocks_underwater_observation_sleeve() -> None:
    """Sleeves in Observation tier or with readiness.recommended_cap_weight_pct <= 0.0 are capped to 0.0."""
    sleeves = {
        "stat_arb_paper": {
            "active": True,
            "positions_count": 2,
            "deployed_frac": 0.50,
            "equity_usd": 102_000.0,
            "starting_capital_usd": 100_000.0,
            "days_tracked": 16,
            "go_live_gate_passed": True,
            "returns": [0.0015] * 16,
            "readiness": {"tier": "Sandbox", "recommended_cap_weight_pct": 20.0},
        },
        "xs_funding_vr_paper": {
            "active": True,
            "positions_count": 3,
            "deployed_frac": 0.60,
            "equity_usd": 97_500.0,
            "starting_capital_usd": 100_000.0,
            "trailing_dd_pct": 2.5,
            "returns": [0.001] * 16,
            "readiness": {"tier": "Observation", "recommended_cap_weight_pct": 0.0},
        },
        "tier0_lending_reserve": {"active": True, "apr_pct": 5.0},
        "hlp_savings_reserve": {"active": True, "apr_pct": 9.0},
    }
    # Even when enforce_readiness_caps=False and min_xs_funding_vr_weight > 0, readiness metadata caps it to 0.0
    cfg = ap.AutopilotConfig(
        enforce_readiness_caps=False,
        min_xs_funding_vr_weight=0.05,
    )
    w = ap.compute_autopilot_target_weights(sleeves, cta_active=False, cfg=cfg)
    assert w.get("xs_funding_vr_paper", 0.0) == 0.0
    assert w["stat_arb_paper"] <= 0.20 + 1e-4


def test_step_clamp_prevents_procyclical_spike_even_on_hard_breach(tmp_path: Path) -> None:
    """Single-rebalance step clamping (max_rebalance_step_weight) holds even when a hard_breach triggers."""
    t0 = 1_796_400_000_000
    t1 = t0 + 24 * 3_600_000
    _seed_sleeve(tmp_path, "hl_stat_arb_paper", equity_usd=105_000.0, starting_capital_usd=100_000.0, deployed_frac=0.50, apr_pct=45.0, returns=[0.004] * 20)
    _seed_sleeve(tmp_path, "hl_xsec_alpha_paper", equity_usd=101_000.0, starting_capital_usd=100_000.0, deployed_frac=0.40, apr_pct=18.0, returns=[0.0015] * 20)

    state_dir = tmp_path / "autopilot"
    # Seed prior state with stat_arb at 2%, crisis_cta breaching cap at 8% (triggers hard_breach)
    _write_json(
        state_dir / "state.json",
        {
            "last_tick_ms": t0,
            "last_rebalance_ms": t0 - 80 * 3_600_000,
            "starting_capital_usd": 100_000.0,
            "gross_equity_usd": 100_000.0,
            "net_equity_usd": 100_000.0,
            "hwm_gross_share_price": 1.0,
            "hwm_net_share_price": 1.0,
            "sleeve_allocations_usd": {
                "stat_arb_paper": 2_000.0,
                "xsec_alpha_paper": 20_000.0,
                "crisis_cta": 8_000.0,
                "tier0_lending_reserve": 61_000.0,
                "hlp_savings_reserve": 9_000.0,
            },
            "actual_weights": {
                "stat_arb_paper": 0.02,
                "xsec_alpha_paper": 0.20,
                "crisis_cta": 0.08,
                "tier0_lending_reserve": 0.61,
                "hlp_savings_reserve": 0.09,
            },
            "last_target_weights": {
                "stat_arb_paper": 0.02,
                "xsec_alpha_paper": 0.20,
                "crisis_cta": 0.05,
                "tier0_lending_reserve": 0.64,
                "hlp_savings_reserve": 0.09,
            },
            "last_sleeve_equities": {
                "stat_arb_paper": 105_000.0,
                "xsec_alpha_paper": 101_000.0,
            },
        },
    )
    cfg = ap.AutopilotConfig(
        starting_capital_usd=100_000.0,
        max_directional_weight=0.05,
        max_single_sleeve_weight=0.40,
        max_rebalance_step_weight=0.06,
        enable_go_live_gate_scaling=False,
        enforce_readiness_caps=False,
    )
    res = ap.run_autopilot_tick(
        data_root=tmp_path,
        state_dir=state_dir,
        cfg=cfg,
        now_ms=t1,
        daily_closes={"BTC": [60_000.0] * 30},
    )
    post_w = res["state"]["actual_weights"]
    assert post_w["stat_arb_paper"] <= 0.08 + 1e-3


def test_portable_alpha_overlay_activates_on_low_deployed_healthy_sleeves() -> None:
    """Healthy HyperCore cross-margin sleeves with low physical deployed_frac receive overlay while preserving governors."""
    nav = 250_000.0
    alloc = {
        "tier0_lending_reserve": 25_000.0,
        "hlp_savings_reserve": 22_500.0,
        "hyperevm_yield_stack": 25_000.0,
        "stat_arb_paper": 37_500.0,
        "xsec_alpha_paper": 30_000.0,
        "xs_funding_shock_paper": 30_000.0,
        "xs_session_vol_paper": 25_000.0,
        "cex_dex_paper": 42_500.0,
        "crisis_cta": 12_500.0,
    }
    sleeves = {
        "stat_arb_paper": {"active": True, "equity_usd": 102_000.0, "starting_capital_usd": 100_000.0, "deployed_frac": 0.15, "swept_share": 0.80, "leverage": 1.0, "trailing_dd_pct": 0.2},
        "xsec_alpha_paper": {"active": True, "equity_usd": 51_000.0, "starting_capital_usd": 50_000.0, "deployed_frac": 0.20, "swept_share": 0.75, "leverage": 1.0, "trailing_dd_pct": 0.3},
        "xs_funding_shock_paper": {"active": True, "equity_usd": 51_000.0, "starting_capital_usd": 50_000.0, "deployed_frac": 0.20, "swept_share": 0.75, "leverage": 1.0, "trailing_dd_pct": 0.2},
        "xs_session_vol_paper": {"active": True, "equity_usd": 50_500.0, "starting_capital_usd": 50_000.0, "deployed_frac": 0.20, "swept_share": 0.75, "leverage": 1.0, "trailing_dd_pct": 0.1},
        "cex_dex_paper": {"active": True, "equity_usd": 50_500.0, "starting_capital_usd": 50_000.0, "deployed_frac": 0.80, "swept_share": 0.18, "leverage": 1.6, "trailing_dd_pct": 0.1},
    }
    cfg = ap.AutopilotConfig(
        enable_portable_alpha_overlay=True,
        max_portable_alpha_overlay_weight=0.22,
        portable_alpha_target_port_vol_pct=4.5,
        portable_alpha_dd_brake_start_pct=1.5,
        portable_alpha_dd_brake_zero_pct=2.5,
        portable_alpha_min_stressed_mmr_x=8.0,
        portable_alpha_zero_netting_margin_cap=0.45,
    )
    pa = ap.compute_portable_alpha_overlay(
        alloc,
        sleeves,
        portfolio_nav_usd=nav,
        portfolio_dd_pct=0.1,
        cfg=cfg,
        cta_idle_collateral_share=0.80,
        cta_gross_leverage=0.50,
    )
    assert pa["active"] is True
    assert pa["overlay_total_usd"] > 0.0
    assert pa["zero_netting_margin_util_pct"] <= 45.01
    assert pa["zero_netting_stressed_mmr_x"] >= 8.0
    assert pa["ex_ante_port_vol_pct"] <= 4.55
    assert pa["partition_check_sum_pct"] == pytest.approx(100.0, abs=1e-3)


def test_rebalance_cost_enforces_min_deployed_frac_floor(tmp_path: Path) -> None:
    """Active trading sleeves with tiny deployed_frac still pay min_rebalance_cost_deployed_frac * SLEEVE_REBALANCE_COST_BPS."""
    t0 = 1_796_400_000_000
    t1 = t0 + 24 * 3_600_000
    _seed_sleeve(tmp_path, "hl_stat_arb_paper", equity_usd=101_000.0, starting_capital_usd=100_000.0, deployed_frac=0.02, apr_pct=25.0, returns=[0.002] * 20)
    state_dir = tmp_path / "autopilot"
    _write_json(
        state_dir / "state.json",
        {
            "last_tick_ms": t0,
            "last_rebalance_ms": t0 - 80 * 3_600_000,
            "starting_capital_usd": 100_000.0,
            "gross_equity_usd": 100_000.0,
            "net_equity_usd": 100_000.0,
            "hwm_gross_share_price": 1.0,
            "hwm_net_share_price": 1.0,
            "sleeve_allocations_usd": {
                "stat_arb_paper": 2_000.0,
                "tier0_lending_reserve": 89_000.0,
                "hlp_savings_reserve": 9_000.0,
            },
            "actual_weights": {
                "stat_arb_paper": 0.02,
                "tier0_lending_reserve": 0.89,
                "hlp_savings_reserve": 0.09,
            },
            "last_target_weights": {
                "stat_arb_paper": 0.02,
                "tier0_lending_reserve": 0.89,
                "hlp_savings_reserve": 0.09,
            },
            "last_sleeve_equities": {"stat_arb_paper": 101_000.0},
        },
    )
    cfg = ap.AutopilotConfig(
        starting_capital_usd=100_000.0,
        use_sleeve_maker_rebalance_costs=True,
        min_rebalance_cost_deployed_frac=0.25,
        rebalance_deadband_pct=1.0,
        min_rebalance_interval_hours=1.0,
    )
    res = ap.run_autopilot_tick(
        data_root=tmp_path,
        state_dir=state_dir,
        cfg=cfg,
        now_ms=t1,
        daily_closes={"BTC": [60_000.0] * 30},
    )
    # stat_arb_paper has SLEEVE_REBALANCE_COST_BPS = 1.5 bps; 0.5 * $8k * 0.25 * 1.5e-4 = $0.15
    # (vs $0.012 phantom cost at deployed_frac=0.02)
    assert res["state"]["last_rebalance_ms"] == t1
    assert res["state"]["cum_rebalance_cost_usd"] >= 0.14


def test_perf_fee_hurdle_tier0_accrues_only_above_live_tier0_benchmark(tmp_path: Path) -> None:
    """When perf_fee_hurdle_tier0=True, performance fee accrues strictly on excess return above Tier-0 APR."""
    t0 = 1_796_400_000_000
    t1 = t0 + 30 * 24 * 3_600_000  # 30 days
    _seed_sleeve(tmp_path, "hl_stat_arb_paper", equity_usd=100_000.0, starting_capital_usd=100_000.0, deployed_frac=0.50, apr_pct=5.0)
    _write_json(tmp_path / "hl_tier0_lending" / "snapshot.json", {"best_apr_pct": 10.0, "best_tvl_usd": 5_000_000.0})

    state_dir = tmp_path / "autopilot"
    _write_json(
        state_dir / "state.json",
        {
            "last_tick_ms": t0,
            "last_rebalance_ms": t0,
            "starting_capital_usd": 100_000.0,
            "gross_equity_usd": 100_000.0,
            "net_equity_usd": 100_000.0,
            "hwm_gross_share_price": 1.0,
            "hwm_net_share_price": 1.0,
            "hwm_hurdle_share_price": 1.0,
            "sleeve_allocations_usd": {
                "stat_arb_paper": 20_000.0,
                "tier0_lending_reserve": 80_000.0,
            },
            "actual_weights": {
                "stat_arb_paper": 0.20,
                "tier0_lending_reserve": 0.80,
            },
            "last_sleeve_equities": {"stat_arb_paper": 100_000.0},
        },
    )
    cfg = ap.AutopilotConfig(
        starting_capital_usd=100_000.0,
        perf_fee_pct=10.0,
        perf_fee_hurdle_tier0=True,
        mgmt_fee_annual_pct=0.0,
        max_accrual_hours=720.0,
    )
    # Stat-arb flat (0% return), Tier-0 earns 10% APR on 80% => portfolio return ~0.66% < 0.82% Tier-0 hurdle
    res_below = ap.run_autopilot_tick(
        data_root=tmp_path,
        state_dir=state_dir,
        cfg=cfg,
        now_ms=t1,
        daily_closes={"BTC": [60_000.0] * 30},
    )
    assert res_below["state"]["accrued_perf_fee_usd"] == 0.0
    assert res_below["state"]["hwm_hurdle_share_price"] > 1.0
