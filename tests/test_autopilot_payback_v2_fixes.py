"""Focused regression tests for C3, C4, H10 (Autopilot & Payback), L2 (Payback), and M3 (UnifiedPortfolio & ShadowRunner)."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from hl_quant import hl_autopilot as ap
from tests.autopilot_patching import patch_autopilot
from hl_quant import hl_payback as pb
from hl_quant.data.market_data_bus import BookSnapshot, MarketDataSnapshot
from hl_quant.execution_core import L2TopBook
from hl_quant.hl_testnet_executor import AssetSpec, RiskLimits
from hl_quant.market_data_bus import SharedMarketSnapshotStore, default_market_snapshot_path
from hl_quant.portfolio.regimes import RegimeFeatures, classify_market_regime
from hl_quant.shadow.runner import CONTROL_VARIANT_ID, ParameterBundle, ShadowRunner
from scripts.analytics import run_hl_shadow_tick as shadow_cli
from scripts.analytics import run_hl_unified_portfolio_tick as unified_cli


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def _flat_closes(n: int = 50, price: float = 100.0) -> dict[str, list[float]]:
    return {c: [price] * n for c in ap.CTA_UNIVERSE}


# =========================================================================== C3: Portable Alpha, Epoch Slicing & Deadband


def test_c3_portable_alpha_reads_closed_pairs_count_est_obs_days_and_blocks_underwater_new_epoch() -> None:
    cfg = ap.AutopilotConfig(
        enable_portable_alpha_overlay=True,
        max_portable_alpha_overlay_weight=0.25,
        portable_alpha_target_port_vol_pct=10.0,
    )
    alloc_usd = {
        "xs_funding_shock_paper": 30_000.0,
        "xs_clv_pressure_paper": 30_000.0,
        "xs_funding_vr_paper": 30_000.0,
        "xsec_alpha_paper": 30_000.0,
        "tier0_lending_reserve": 130_000.0,
    }
    sleeves = {
        # Healthy mature sleeve using canonical closed_pairs_count + elapsed_days (no closed_trades_count / obs_days)
        "xs_funding_shock_paper": {
            "active": True,
            "equity_usd": 51_500.0,
            "starting_capital_usd": 50_000.0,
            "trailing_dd_pct": 0.2,
            "apr_pct": 24.0,
            "deployed_frac": 0.45,
            "swept_share": 0.50,
            "closed_pairs_count": 12,
            "elapsed_days": 3.0,
        },
        # Sub-Tier-0 sleeve using ONLY closed_pairs_count + elapsed_days -> MUST be blocked (PR #165 regression)
        "xs_clv_pressure_paper": {
            "active": True,
            "equity_usd": 49_800.0,
            "starting_capital_usd": 50_000.0,
            "trailing_dd_pct": 0.3,
            "apr_pct": 2.5,
            "deployed_frac": 0.45,
            "swept_share": 0.50,
            "closed_pairs_count": 9,
            "elapsed_days": 2.5,
        },
        # Brand-new epoch (<1 obs day, <5 closed trades) already >1% below starting_capital -> MUST be blocked
        "xs_funding_vr_paper": {
            "active": True,
            "equity_usd": 49_200.0,
            "starting_capital_usd": 50_000.0,
            "trailing_dd_pct": 0.0,
            "apr_pct": 22.0,
            "deployed_frac": 0.45,
            "swept_share": 0.50,
            "closed_pairs_count": 0,
            "elapsed_days": 0.2,
        },
        # Upgraded epoch (epoch_start_equity_usd set, <1 obs day) underwater >1% vs starting_capital -> MUST be blocked
        "xsec_alpha_paper": {
            "active": True,
            "equity_usd": 49_300.0,
            "starting_capital_usd": 50_000.0,
            "epoch_start_equity_usd": 49_300.0,
            "trailing_dd_pct": 0.0,
            "apr_pct": 22.0,
            "deployed_frac": 0.45,
            "swept_share": 0.50,
            "closed_pairs_count": 15,
            "elapsed_days": 0.25,
        },
    }
    pa = ap.compute_portable_alpha_overlay(
        alloc_usd,
        sleeves,
        portfolio_nav_usd=250_000.0,
        cfg=cfg,
        tier0_apr_pct=7.0,
    )
    ov = pa["overlay_usd"]
    assert ov.get("xs_funding_shock_paper", 0.0) > 0.0
    assert ov.get("xs_clv_pressure_paper", 0.0) == 0.0
    assert ov.get("xs_funding_vr_paper", 0.0) == 0.0
    assert ov.get("xsec_alpha_paper", 0.0) == 0.0


def test_c3_short_config_epoch_falls_back_for_cusum_and_dd_until_four_ticks(tmp_path: Path) -> None:
    sleeve_dir = tmp_path / "hl_xsec_alpha_paper"
    sleeve_dir.mkdir(parents=True)
    base_ms = 1_796_600_000_000

    # 10 bleeding ticks in old_hash + 1 tick in new_hash -> MUST NOT zero CUSUM or trailing DD
    old_rows = [
        {"ts_ms": base_ms + i * 3_600_000, "equity_usd": 50_000.0 - i * 200.0, "config_hash": "old_h"}
        for i in range(10)
    ]
    rows_1 = old_rows + [
        {"ts_ms": base_ms + 10 * 3_600_000, "equity_usd": 48_200.0, "config_hash": "new_h"}
    ]
    pd.DataFrame(rows_1).to_parquet(sleeve_dir / "ticks.parquet", index=False)
    _write_json(
        sleeve_dir / "state.json",
        {"starting_capital_usd": 50_000.0, "equity_usd": 48_200.0, "config_hash": "new_h"},
    )
    z_1 = ap.extract_ticks_parquet_z_returns(sleeve_dir / "ticks.parquet")
    dd_1 = ap._read_sleeve_trailing_dd_pct(sleeve_dir / "ticks.parquet")
    assert len(z_1) == 10  # Fell back to full 11 ticks (10 returns)
    assert dd_1 == pytest.approx((50_000.0 - 48_200.0) / 50_000.0 * 100.0, abs=0.05)

    # 3 ticks in new_hash (<4) -> STILL falls back to full history
    rows_3 = old_rows + [
        {"ts_ms": base_ms + (10 + j) * 3_600_000, "equity_usd": 48_200.0 + j * 40.0, "config_hash": "new_h"}
        for j in range(3)
    ]
    pd.DataFrame(rows_3).to_parquet(sleeve_dir / "ticks.parquet", index=False)
    z_3 = ap.extract_ticks_parquet_z_returns(sleeve_dir / "ticks.parquet")
    dd_3 = ap._read_sleeve_trailing_dd_pct(sleeve_dir / "ticks.parquet")
    assert len(z_3) == 12
    assert dd_3 > 3.0

    # 4 ticks in new_hash (>=4, steady gains) -> cleanly isolates new epoch!
    rows_4 = old_rows + [
        {"ts_ms": base_ms + (10 + j) * 3_600_000, "equity_usd": 48_200.0 + j * 80.0, "config_hash": "new_h"}
        for j in range(4)
    ]
    pd.DataFrame(rows_4).to_parquet(sleeve_dir / "ticks.parquet", index=False)
    z_4 = ap.extract_ticks_parquet_z_returns(sleeve_dir / "ticks.parquet")
    dd_4 = ap._read_sleeve_trailing_dd_pct(sleeve_dir / "ticks.parquet")
    assert len(z_4) == 3
    assert all(z > 0.0 for z in z_4)
    assert dd_4 == 0.0


def test_c3_deadband_held_recomputes_portable_alpha_telemetry_for_held_overlay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_root = tmp_path / "paper"
    state_dir = data_root / "hl_autopilot"
    t_now = 1_796_700_000_000

    for folder, eq, locked in (
        ("hl_stat_arb_paper", 100_000.0, 40_000.0),
        ("hl_xs_funding_shock_paper", 50_000.0, 25_000.0),
    ):
        _write_json(
            data_root / folder / "state.json",
            {
                "starting_capital_usd": eq,
                "equity_usd": eq,
                "margin_locked_usd": locked,
                "swept_treasury_usd": eq - locked,
                "gross_notional_usd": locked * 2.0,
                "positions": {"BTC": {"notional_usd": locked, "margin_locked_usd": locked}},
            },
        )

    prev_ov = {"stat_arb_paper": 5_000.0, "xs_funding_shock_paper": 4_000.0}
    _write_json(
        state_dir / "state.json",
        {
            "starting_capital_usd": 250_000.0,
            "gross_equity_usd": 250_000.0,
            "net_equity_usd": 250_000.0,
            "pre_perf_net_equity_usd": 250_000.0,
            "hwm_net_share_price": 1.0,
            "hwm_gross_share_price": 1.0,
            "last_tick_ms": t_now - 3_600_000,
            "last_rebalance_ms": t_now - 3_600_000,
            "rebalances_count": 1,
            "portable_alpha_overlay_usd": prev_ov,
            "sleeve_allocations_usd": {
                "stat_arb_paper": 60_000.0,
                "xs_funding_shock_paper": 50_000.0,
                "tier0_lending_reserve": 140_000.0,
            },
            "actual_weights": {
                "stat_arb_paper": 0.24,
                "xs_funding_shock_paper": 0.20,
                "tier0_lending_reserve": 0.56,
            },
            "target_weights": {
                "stat_arb_paper": 0.24,
                "xs_funding_shock_paper": 0.20,
                "tier0_lending_reserve": 0.56,
            },
            "cta_state": {},
        },
    )

    # Candidate proposes a small L1 drift (<2.0% deadband) with an extra third sleeve key
    # and deliberately stale/mismatched telemetry numbers to verify deadband_held recomputes them!
    patch_autopilot(
        monkeypatch,
        "compute_portable_alpha_overlay",
        lambda *_a, **_kw: {
            "enabled": True,
            "active": True,
            "reason": "active",
            "overlay_total_weight_pct": 4.2,
            "overlay_total_usd": 10_500.0,
            "overlay_weights": {
                "stat_arb_paper": 0.022,
                "xs_funding_shock_paper": 0.016,
                "xsec_alpha_paper": 0.004,
            },
            "overlay_usd": {
                "stat_arb_paper": 5_500.0,
                "xs_funding_shock_paper": 4_000.0,
                "xsec_alpha_paper": 1_000.0,
            },
            "per_sleeve_overlay_margin_usd": {
                "stat_arb_paper": 9999.0,
                "xs_funding_shock_paper": 9999.0,
                "xsec_alpha_paper": 9999.0,
            },
            "governor_mult": 1.0,
            "vol_governor_mult": 1.0,
            "dd_brake_mult": 1.0,
            "zero_netting_margin_mult": 1.0,
            "mmr_guard_mult": 1.0,
            "portfolio_dd_pct": 0.0,
            "ex_ante_port_vol_pct": 99.9,
            "target_port_vol_pct": 8.0,
            "zero_netting_margin_util_pct": 99.9,
            "zero_netting_stressed_mmr_x": 0.1,
            "partition_check_sum_pct": 50.0,
            "liquid_tier0_share_pct": 1.0,
        },
    )
    cfg = ap.AutopilotConfig(
        enable_portable_alpha_overlay=True,
        max_portable_alpha_overlay_weight=0.25,
        portable_alpha_rebal_deadband_pct=2.0,
        rebalance_deadband_pct=25.0,
        min_rebalance_interval_hours=48.0,
        max_directional_weight=0.0,
        min_tick_spacing_min=0.0,
    )
    res = ap.run_autopilot_tick(
        data_root=data_root,
        state_dir=state_dir,
        cfg=cfg,
        now_ms=t_now,
        daily_closes=_flat_closes(),
    )
    pa = res["state"]["risk_telemetry"]["portable_alpha"]
    assert pa.get("deadband_held") is True
    assert set(pa["overlay_usd"]) == {"stat_arb_paper", "xs_funding_shock_paper"}
    assert set(pa["per_sleeve_overlay_margin_usd"]) == set(pa["overlay_usd"])
    assert pa["per_sleeve_overlay_margin_usd"]["stat_arb_paper"] == pytest.approx(2_000.0, abs=10.0)
    assert pa["per_sleeve_overlay_margin_usd"]["xs_funding_shock_paper"] == pytest.approx(2_000.0, abs=10.0)
    assert pa["ex_ante_port_vol_pct"] < 50.0
    assert pa["zero_netting_margin_util_pct"] < 50.0
    assert pa["zero_netting_stressed_mmr_x"] > 5.0
    assert pa["liquid_tier0_share_pct"] > 50.0
    assert pa["partition_check_sum_pct"] == pytest.approx(100.0, abs=0.1)


# =========================================================================== C4: cross_dex_paper Reallocation Deadlock


def test_c4_cross_dex_policy_floor_deficit_breaks_reallocation_deadlock(tmp_path: Path) -> None:
    now_ms = 1_796_700_000_000
    data_root = tmp_path / "paper"
    ap_dir = data_root / "hl_autopilot"

    _write_json(
        data_root / "hl_hyperevm_yield_stack" / "snapshot.json",
        {
            "peg_healthy": True,
            "inputs": {"hyperlend_usdc_apy_pct": 6.5, "hyperlend_usdc_tvl_usd": 20_000_000.0},
            "strategies": [
                {
                    "name": "Liminal Basis (LIMUSD, Unlevered)",
                    "rate_type": "Floating",
                    "net_deposit_apr_pct": 12.0,
                    "liq_buffer_pct": 100.0,
                    "allocatable": True,
                },
                {
                    "name": "Felix feUSD Stability",
                    "rate_type": "Floating",
                    "net_deposit_apr_pct": 12.0,
                    "liq_buffer_pct": 100.0,
                    "allocatable": True,
                },
            ],
        },
    )
    # Healthy young cross_dex_paper (obs_days ~ 0.25 -> uncertainty LCB collapses below Yield Stack 12%,
    # while point carry is 40% APR). Stuck at 4.0% actual (> 0.5% old threshold, < 50% of 14% floor)!
    (data_root / "hl_cross_dex_paper").mkdir(parents=True)
    pd.DataFrame(
        [
            {"tick_ms": now_ms - 6 * 3_600_000, "equity_usd": 100_000.0},
            {"tick_ms": now_ms - 600_000, "equity_usd": 100_120.0},
        ]
    ).to_parquet(data_root / "hl_cross_dex_paper" / "ticks.parquet", index=False)
    _write_json(
        data_root / "hl_cross_dex_paper" / "state.json",
        {
            "starting_capital_usd": 100_000.0,
            "equity_usd": 100_120.0,
            "margin_locked_usd": 60_000.0,
            "swept_treasury_usd": 40_120.0,
            "positions": {
                "ETH": {"leg_notional_usd": 60_000.0, "margin_locked_usd": 60_000.0, "live_spread_apr_pct": 45.0}
            },
            "closed_pairs_count": 8,
            "payback_achieved_count": 7,
        },
    )

    _write_json(
        ap_dir / "state.json",
        {
            "starting_capital_usd": 250_000.0,
            "gross_equity_usd": 250_000.0,
            "net_equity_usd": 250_000.0,
            "last_tick_ms": now_ms - 3_600_000,
            "last_rebalance_ms": now_ms - 10 * 3_600_000,
            "last_rebalance_ts_ms": now_ms - 10 * 3_600_000,
            "rebalances_count": 1,
            "actual_weights": {
                "cross_dex_paper": 0.04,
                "hyperevm_yield_stack": 0.45,
                "tier0_lending_reserve": 0.51,
            },
            "target_weights": {
                "cross_dex_paper": 0.14,
                "hyperevm_yield_stack": 0.45,
                "tier0_lending_reserve": 0.41,
            },
            "sleeve_allocations_usd": {
                "cross_dex_paper": 10_000.0,
                "hyperevm_yield_stack": 112_500.0,
                "tier0_lending_reserve": 127_500.0,
            },
            "cta_state": {"weights": {}, "last_closes": {}},
        },
    )

    cfg = ap.AutopilotConfig(
        max_directional_weight=0.0,
        min_rebalance_interval_hours=6.0,
        max_rebalance_step_weight=0.10,
        rebalance_deadband_pct=5.0,
        rebalance_l1_deadband_pct=10.0,
        target_weight_ewma_alpha=0.50,
        min_healthy_cross_dex_weight=0.14,
        max_yield_stack_weight=0.50,
        max_single_protocol_yield_stack_weight=0.25,
        max_tier0_reserve_weight=0.35,
        min_lookthrough_tier0_weight=0.15,
        min_tier0_lockup_floor_weight=0.05,
        enable_uncertainty_adjusted_payback=True,
        enable_policy_floor_fast_path=True,
        use_sleeve_maker_rebalance_costs=True,
        min_rebalance_gain_to_cost_ratio=3.0,
    )
    res = ap.run_autopilot_tick(
        client=None,
        data_root=data_root,
        state_dir=ap_dir,
        cfg=cfg,
        now_ms=now_ms,
        daily_closes={},
    )
    st = res["state"]
    rt = st["risk_telemetry"]
    assert rt["rebalanced_this_tick"] is True
    assert rt["rebalance_payback_ok"] is True
    assert st["actual_weights"]["cross_dex_paper"] >= 0.10

    # Safety guard: if cross_dex_paper breaches sleeve_dd_stop_pct, override MUST NOT deploy into it!
    ap_dir_dd = data_root / "hl_autopilot_dd"
    _write_json(
        data_root / "hl_cross_dex_paper" / "state.json",
        {
            "starting_capital_usd": 100_000.0,
            "equity_usd": 95_000.0,
            "trailing_dd_pct": 5.0,
            "margin_locked_usd": 60_000.0,
            "swept_treasury_usd": 35_000.0,
            "positions": {
                "ETH": {"leg_notional_usd": 60_000.0, "margin_locked_usd": 60_000.0, "live_spread_apr_pct": 45.0}
            },
            "closed_pairs_count": 8,
            "payback_achieved_count": 7,
        },
    )
    _write_json(
        ap_dir_dd / "state.json",
        {
            "starting_capital_usd": 250_000.0,
            "gross_equity_usd": 250_000.0,
            "net_equity_usd": 250_000.0,
            "last_tick_ms": now_ms - 3_600_000,
            "last_rebalance_ms": now_ms - 10 * 3_600_000,
            "last_rebalance_ts_ms": now_ms - 10 * 3_600_000,
            "rebalances_count": 1,
            "actual_weights": {
                "cross_dex_paper": 0.04,
                "hyperevm_yield_stack": 0.45,
                "tier0_lending_reserve": 0.51,
            },
            "target_weights": {
                "cross_dex_paper": 0.14,
                "hyperevm_yield_stack": 0.45,
                "tier0_lending_reserve": 0.41,
            },
            "sleeve_allocations_usd": {
                "cross_dex_paper": 10_000.0,
                "hyperevm_yield_stack": 112_500.0,
                "tier0_lending_reserve": 127_500.0,
            },
            "cta_state": {"weights": {}, "last_closes": {}},
        },
    )
    res_dd = ap.run_autopilot_tick(
        client=None,
        data_root=data_root,
        state_dir=ap_dir_dd,
        cfg=cfg,
        now_ms=now_ms,
        daily_closes={},
    )
    assert res_dd["state"]["actual_weights"]["cross_dex_paper"] <= 0.04 + 1e-4


# =========================================================================== H10 (Autopilot): Venue Cash/Tier-0, Treasury Pool & Bootstrap/Overlay Identity


def test_h10_autopilot_venue_breakdown_treasury_pool_and_bootstrap_overlay_identity(tmp_path: Path) -> None:
    data_root = tmp_path / "paper"
    state_dir = data_root / "hl_autopilot"
    t0 = 1_796_700_000_000

    # Two sleeves with large standalone equities ($100k each) and 60% swept_treasury_usd
    _write_json(
        data_root / "hl_stat_arb_paper" / "state.json",
        {
            "starting_capital_usd": 100_000.0,
            "equity_usd": 101_000.0,
            "margin_locked_usd": 35_000.0,
            "swept_treasury_usd": 60_000.0,
            "in_centralized_treasury": True,
            "gross_notional_usd": 70_000.0,
            "positions": {"BTC/ETH": {"notional_a_usd": 35_000.0, "notional_b_usd": 35_000.0, "margin_locked_usd": 35_000.0}},
        },
    )
    _write_json(
        data_root / "hl_xs_funding_shock_paper" / "state.json",
        {
            "starting_capital_usd": 100_000.0,
            "equity_usd": 101_000.0,
            "margin_locked_usd": 40_000.0,
            "swept_treasury_usd": 55_000.0,
            "in_centralized_treasury": True,
            "gross_notional_usd": 80_000.0,
            "positions": {"ETH": {"notional_usd": 40_000.0}, "SOL": {"notional_usd": 40_000.0}},
        },
    )

    cfg = ap.AutopilotConfig(
        starting_capital_usd=250_000.0,
        enable_portable_alpha_overlay=True,
        max_portable_alpha_overlay_weight=0.20,
        portable_alpha_target_port_vol_pct=10.0,
        enable_cta_collateral_yield=True,
        max_directional_weight=0.05,
        min_crisis_cta_floor_weight=0.05,
        min_stat_arb_weight=0.20,
        min_xs_funding_shock_weight=0.20,
        rebalance_cost_bps=10.0,
        use_sleeve_maker_rebalance_costs=False,
        min_tick_spacing_min=0.0,
        min_rebalance_interval_hours=0.0,
        rebalance_deadband_pct=1.0,
    )
    down_closes = {c: [100.0 * (0.99 ** i) for i in range(50)] for c in ap.CTA_UNIVERSE}
    r0 = ap.run_autopilot_tick(data_root=data_root, state_dir=state_dir, cfg=cfg, now_ms=t0, daily_closes=down_closes)
    st0 = r0["state"]

    # 1. Venue breakdown splits undeployed remainder by swept_share into Tier-0 Lending vs Cash / USDC
    vb = st0["risk_telemetry"]["venue_breakdown_usd"]
    assert sum(vb.values()) == pytest.approx(st0["gross_equity_usd"], abs=1.0)
    # Most undeployed cash in stat_arb/xs/CTA is swept to Tier-0 Lending, NOT dumped into Cash / USDC
    assert vb.get("Cash / USDC", 0.0) < 25_000.0
    lending_total = sum(v for k, v in vb.items() if "lending" in k.lower())
    assert lending_total > st0["sleeve_allocations_usd"]["tier0_lending_reserve"]

    # 2. treasury_pool.sleeve_swept_treasury_usd is Autopilot-allocation-scaled; standalone raw sum preserved separately
    tp = st0["treasury_pool"]
    assert tp["standalone_sleeves_swept_usd"] == pytest.approx(115_000.0, abs=1.0)
    assert 0.0 < tp["sleeve_swept_treasury_usd"] < tp["standalone_sleeves_swept_usd"]
    assert tp["sleeve_swept_treasury_usd"] <= st0["gross_equity_usd"]

    # 3. Tick-0 bootstrap_cost_usd excludes overlay_rebal_cost_usd & exact identity holds
    ticks_df = pd.read_parquet(state_dir / "ticks.parquet")
    assert "overlay_rebal_cost_usd" in ticks_df.columns
    ov_cost_0 = float(ticks_df.iloc[0]["overlay_rebal_cost_usd"])
    assert ov_cost_0 > 0.0
    assert st0["cum_portable_alpha_rebal_cost_usd"] == pytest.approx(ov_cost_0, abs=1e-4)
    assert st0["bootstrap_cost_usd"] == pytest.approx(
        float(ticks_df.iloc[0]["rebalance_cost_usd"]) - ov_cost_0, abs=1e-4
    )
    assert st0["bootstrap_cost_usd"] + st0["cum_portable_alpha_rebal_cost_usd"] == pytest.approx(
        st0["cum_rebalance_cost_usd"], abs=1e-4
    )

    # Tick 1 (with no physical rebalance) preserves exact identity & never re-detects overlay cost as bootstrap
    r1 = ap.run_autopilot_tick(
        data_root=data_root,
        state_dir=state_dir,
        cfg=cfg,
        now_ms=t0 + 4 * 3_600_000,
        daily_closes=down_closes,
    )
    st1 = r1["state"]
    reb_sum = 0.0
    if (state_dir / "rebalances.parquet").is_file():
        reb_df = pd.read_parquet(state_dir / "rebalances.parquet")
        reb_sum = float(reb_df["cost_usd"].fillna(0.0).abs().sum())
    assert st1["bootstrap_cost_usd"] + reb_sum + st1["cum_portable_alpha_rebal_cost_usd"] == pytest.approx(
        st1["cum_rebalance_cost_usd"], abs=1e-3
    )


# =========================================================================== H10 & L2 (Payback)


def test_h10_l2_payback_carry_separation_span_churn_equities_dd_cta_and_statarb(tmp_path: Path) -> None:
    now = datetime(2026, 12, 8, 12, 0, tzinfo=timezone.utc)
    now_ms = int(now.timestamp() * 1000)

    # Seed XS sleeves: one winner (+1000 price MTM, +50 funding, +20 idle) and one loser (-600 price MTM, +10 funding, +15 idle)
    _write_json(
        tmp_path / "hl_xs_funding_shock_paper" / "state.json",
        {
            "starting_capital_usd": 50_000.0,
            "equity_usd": 51_070.0,
            "cum_price_pnl_usd": 1_000.0,
            "cum_funding_usd": 50.0,
            "cum_idle_yield_usd": 20.0,
            "swept_treasury_usd": 25_000.0,
            "positions": {},
        },
    )
    _write_json(
        tmp_path / "hl_xs_clv_pressure_paper" / "state.json",
        {
            "starting_capital_usd": 50_000.0,
            "equity_usd": 49_425.0,
            "cum_price_pnl_usd": -600.0,
            "cum_funding_usd": 10.0,
            "cum_idle_yield_usd": 15.0,
            "swept_treasury_usd": 25_000.0,
            "positions": {},
        },
    )

    # Seed Autopilot ticks spanning 1.7 days (40.8h) with $34 post-tick-0 rebalance costs and $250k -> $247,975 trough (-0.81% from start)
    (tmp_path / "hl_autopilot").mkdir(parents=True)
    ap_ticks = pd.DataFrame(
        [
            {"tick_ms": now_ms - int(40.8 * 3_600_000), "net_equity_usd": 249_500.0, "rebalance_cost_usd": 50.0},
            {"tick_ms": now_ms - int(20.4 * 3_600_000), "net_equity_usd": 247_975.0, "rebalance_cost_usd": 17.0},
            {"tick_ms": now_ms, "net_equity_usd": 249_800.0, "rebalance_cost_usd": 17.0},
        ]
    )
    ap_ticks.to_parquet(tmp_path / "hl_autopilot" / "ticks.parquet", index=False)

    # Spot+Perp ticks WITHOUT tick_costs_usd column (tests no double subtraction of open_entry_costs on fallback)
    (tmp_path / "hl_spot_perp_paper").mkdir(parents=True)
    pd.DataFrame(
        [
            {"tick_ms": now_ms - 48 * 3_600_000, "equity_usd": 100_000.0},
            {"tick_ms": now_ms, "equity_usd": 100_050.0},
        ]
    ).to_parquet(tmp_path / "hl_spot_perp_paper" / "ticks.parquet", index=False)

    # Cross-DEX ticks WITH tick_costs_usd: tick-0 opened Pos A ($40), tick-1 churn ($25), tick-2 opened Pos B ($15)
    t_cd0 = now_ms - 48 * 3_600_000
    t_cd1 = now_ms - 24 * 3_600_000
    t_cd2 = now_ms
    (tmp_path / "hl_cross_dex_paper").mkdir(parents=True)
    pd.DataFrame(
        [
            {"tick_ms": t_cd0, "equity_usd": 100_000.0, "tick_costs_usd": 40.0},
            {"tick_ms": t_cd1, "equity_usd": 100_020.0, "tick_costs_usd": 25.0},
            {"tick_ms": t_cd2, "equity_usd": 100_040.0, "tick_costs_usd": 15.0},
        ]
    ).to_parquet(tmp_path / "hl_cross_dex_paper" / "ticks.parquet", index=False)

    # Stat-Arb ticks WITH tick_costs_usd: tick-0 bootstrap ($30), tick-1 churn ($10)
    (tmp_path / "hl_stat_arb_paper").mkdir(parents=True)
    pd.DataFrame(
        [
            {"tick_ms": t_cd0, "equity_usd": 100_000.0, "tick_costs_usd": 30.0},
            {"tick_ms": t_cd2, "equity_usd": 100_080.0, "tick_costs_usd": 10.0},
        ]
    ).to_parquet(tmp_path / "hl_stat_arb_paper" / "ticks.parquet", index=False)

    ov: dict[str, Any] = {
        "autopilot": {
            "starting_capital_usd": 250_000.0,
            "gross_equity_usd": 250_400.0,
            "net_equity_usd": 249_800.0,
            "yield_stack_apr_pct": 12.0,
            "sleeve_cum_pnl_usd": {"hyperevm_yield_stack": 320.0},
            "risk_telemetry": {"tier0_lending_apr_pct": 6.0, "mgmt_fee_base_mult": 0.5},
            "sleeves": [
                {"name": "xs_funding_shock_paper", "allocation_usd": 51_070.0, "actual_weight_pct": 20.4},
                {"name": "xs_clv_pressure_paper", "allocation_usd": 49_425.0, "actual_weight_pct": 19.8},
                {"name": "hyperevm_yield_stack", "allocation_usd": 100_000.0, "actual_weight_pct": 40.0},
                {"name": "crisis_cta", "allocation_usd": 25_000.0, "actual_weight_pct": 10.0},
            ],
            "cta_state": {
                "gross_leverage": 0.60,
                "collateral_yield_enabled": True,
                "idle_collateral_swept_share": 0.88,  # exceeds conservative 1 - 0.60 = 0.40 cap
                "weights": {"BTC": -0.60},
                "funding_apr_by_coin": {"BTC": 10.0},
            },
        },
        "spot_perp_paper": {
            "starting_capital_usd": 100_000.0,
            "equity_usd": 100_050.0,
            "cum_costs_usd": 100.0,
            "positions": {
                "BTC": {"base_symbol": "BTC", "perp_notional_usd": 20_000.0, "cum_cost_usd": 40.0, "opened_ms": t_cd0}
            },
        },
        "cross_dex_paper": {
            "starting_capital_usd": 100_000.0,
            "equity_usd": 100_040.0,
            "cum_costs_usd": 80.0,
            "positions": {
                "POS_A": {"leg_notional_usd": 15_000.0, "cum_cost_usd": 40.0, "opened_ms": t_cd0},
                "POS_B": {"leg_notional_usd": 10_000.0, "cum_cost_usd": 15.0, "opened_ms": t_cd2},
            },
        },
        "stat_arb_paper": {
            "starting_capital_usd": 100_000.0,
            "equity_usd": 100_080.0,
            "cum_pair_pnl_usd": 120.0,
            "cum_costs_usd": 40.0,
            "swept_treasury_usd": 73_000.0,
            "reserve_apr_pct": 5.0,
            "positions": {
                "HYPE/SOL": {
                    "pair": "HYPE/SOL",
                    "direction": "Short HYPE / Long SOL",
                    "notional_a_usd": 10_000.0,
                    "notional_b_usd": 10_000.0,
                    "cum_cost_usd": 8.0,
                    "cum_pair_pnl_usd": 90.0,
                    "net_pnl_usd": 82.0,
                    "opened_ms": now_ms - int(8.0 * 3_600_000),
                }
            },
        },
    }
    payload = pb.build_payback_payload(tmp_path, overview=ov, now_utc=now)
    ap_row = next(s for s in payload["strategies"] if s["strategy_id"] == "autopilot")
    ap_churn = next(c for c in payload["churn_detectors"] if c["strategy_id"] == "autopilot")
    sp_churn = next(c for c in payload["churn_detectors"] if c["strategy_id"] == "spot_perp_paper")
    cd_churn = next(c for c in payload["churn_detectors"] if c["strategy_id"] == "cross_dex_paper")
    sa_churn = next(c for c in payload["churn_detectors"] if c["strategy_id"] == "stat_arb_paper")

    # 1. Explicit gross_equity_usd and net_equity_usd preserved alongside current_equity_usd
    assert ap_row["gross_equity_usd"] == pytest.approx(250_400.0, abs=0.01)
    assert ap_row["net_equity_usd"] == pytest.approx(249_800.0, abs=0.01)
    assert ap_row["current_equity_usd"] == pytest.approx(249_800.0, abs=0.01)

    # 2. Pure carry (funding + Tier-0 + hyperevm_yield_stack 320.0) separated from signed alpha_price_pnl_usd (+1000 - 600 = +400)
    # Note: XS funding + idle = (50+20) + (10+15) = 95, plus hyperevm_yield_stack 320.0 = 415.0
    assert ap_row["earned_carry_usd"] == pytest.approx(415.0, abs=2.0)
    assert ap_row["alpha_price_pnl_usd"] == pytest.approx(400.0, abs=2.0)

    # 3. Short-window (1.7d) rebalance drag uses max(ap_days, 1.0)=1.7 (NOT 7.0 -> $34/1.7 = $20/d!) and deducted in ap_net_daily
    assert ap_churn["daily_fee_burn_usd"] == pytest.approx(ap_row["mgmt_fee_per_day_usd"] + 20.0, abs=0.25)
    assert ap_row["net_carry_per_day_usd"] == pytest.approx(
        ap_row["gross_carry_per_day_usd"] - ap_churn["daily_fee_burn_usd"], abs=0.05
    )

    # 4. No double subtraction on fallback (spot_perp: 100 - 40 = 60 / 2d = 30/d, NOT 100 - 80 = 20 / 2d = 10/d)
    assert sp_churn["daily_fee_burn_usd"] == pytest.approx(30.0, abs=0.1)

    # 5. Post-tick-0 open entry subtraction only (cross_dex: post_costs = 25+15 = 40, minus Pos B 15 = 25 / 2d = 12.5/d)
    assert cd_churn["daily_fee_burn_usd"] == pytest.approx(12.5, abs=0.1)

    # 6. Stat-Arb churn_detector includes sa_res_daily ($73k * 5% / 365 = $10/d) and _post_bootstrap_cost_usd ($10 - $8 = $2 / 2d = $1/d)
    assert sa_churn["daily_carry_usd"] == pytest.approx(10.0)
    assert sa_churn["daily_fee_burn_usd"] == pytest.approx(1.0, abs=0.1)

    # 7. ap_dd_pct includes starting_capital_usd ($250k -> $247,975 = 0.81% parity with /analytics)
    dd_crit = next(c for c in payload["go_live_gate"]["criteria"] if c["id"] == "autopilot_surplus_dd")
    assert dd_crit["max_drawdown_pct"] == pytest.approx(0.81, abs=0.01)

    # 8. CTA idle-sweep conservatively capped at max(0, 1 - gross_lev=0.60) = 0.40 ($25k * 0.40 = $10k)
    # Reserve notional = 25k + 25k + 100k (YS) + 10k (CTA) = 160k (NOT 172k from 0.88!)
    assert ap_row["reserve_notional_usd"] == pytest.approx(160_000.0, abs=200.0)

    # 9. L2: Stat-Arb open position does NOT extrapolate 8h price MTM into carry_per_day_usd / carry_payback_pct
    sa_pos = next(p for p in payload["open_positions"] if p["strategy_id"] == "stat_arb_paper")
    assert sa_pos["carry_per_day_usd"] == 0.0
    assert sa_pos["carry_payback_pct"] == 0.0
    assert sa_pos["payback_pct"] == 100.0

    # 10. L2: CTA position with net_pnl_usd == 0.0 is NOT marked status_code="in_profit"
    cta_pos = next(p for p in payload["open_positions"] if p["symbol"] == "BTC (CTA)")
    assert cta_pos["net_pnl_usd"] == 0.0
    assert cta_pos["status_code"] != "in_profit"
    assert cta_pos["status_code"] == "flat"


# =========================================================================== M3: UnifiedPortfolio & ShadowRunner


def test_m3_regimes_calm_crypto_major_vol_and_default_equity_from_autopilot(tmp_path: Path) -> None:
    # 1. Calm crypto market with high altcoin cross-sectional vol (120%) & liq_z=0 MUST NOT hit 98% vol_shock
    calm_alt = classify_market_regime(
        RegimeFeatures(
            btc_dvol=52.0,
            median_funding_apr_pct=10.0,
            funding_dispersion_apr_pct=12.0,
            cross_sectional_vol_pct=120.0,
            liquidation_impulse_z=0.0,
        )
    )
    assert calm_alt.dominant_regime == "calm_positive_carry"
    assert calm_alt.probabilities["vol_shock_deleveraging"] < 0.45

    # 2. _extract_regime_features anchors on BTC/ETH/SOL majors over high-beta alts
    _write_json(
        tmp_path / "hl_autopilot" / "state.json",
        {
            "gross_equity_usd": 263_450.0,
            "cta_state": {
                "assets": {
                    "BTC": {"ann_vol_pct": 46.0},
                    "ETH": {"ann_vol_pct": 52.0},
                    "SOL": {"ann_vol_pct": 58.0},
                    "HYPE": {"ann_vol_pct": 145.0},
                    "DOGE": {"ann_vol_pct": 160.0},
                    "SUI": {"ann_vol_pct": 155.0},
                    "TAO": {"ann_vol_pct": 170.0},
                }
            },
        },
    )
    feats = unified_cli._extract_regime_features(tmp_path, snap=None)
    assert feats.cross_sectional_vol_pct == pytest.approx(52.0, abs=0.1)

    # 3. Default equity_usd reads hl_autopilot/state.json -> gross_equity_usd (fallback 250_000.0)
    assert unified_cli._resolve_default_equity_usd(tmp_path) == pytest.approx(263_450.0)
    assert unified_cli._resolve_default_equity_usd(tmp_path / "missing") == pytest.approx(250_000.0)
    res_up = unified_cli.run_unified_portfolio_tick(tmp_path, now_ms=1_796_700_000_000)
    assert res_up["equity_usd"] == pytest.approx(263_450.0, abs=0.01)


def test_m3_shadow_tick_real_baseline_oracle_fallback_and_runner_sharpe_guards(tmp_path: Path) -> None:
    data_root = tmp_path / "paper"
    t0 = 1_796_700_000_000

    # Publish snapshot with ONLY BTC in live WS books, while AVAX and LINK are only in oracle_by_coin
    snap = MarketDataSnapshot(
        seq=1,
        ts_ms=t0,
        bbo_by_coin={"BTC": (95_000.0, 95_010.0, t0)},
        books_by_coin={
            "BTC": BookSnapshot("BTC", 95_000.0, 95_010.0, 10.0, 10.0, 950_000.0, 950_000.0, 2_000_000.0, 95_005.0, 1.05, 0.0, t0),
        },
        recent_trades_by_coin={},
        oracle_by_coin={"BTC": 95_005.0, "AVAX": 32.0, "LINK": 18.5},
        funding_by_coin={"BTC": 0.0, "AVAX": 0.0, "LINK": 0.0},
        stale_coins=(),
        ws_connected=True,
        reconnect_count=0,
        dropped_messages=0,
    )
    SharedMarketSnapshotStore(default_market_snapshot_path(data_root)).publish(snap)

    # Real Autopilot baseline + Unified Portfolio candidate both reference non-WS coins AVAX & LINK
    _write_json(
        data_root / "hl_unified_portfolio" / "state.json",
        {
            "observed_at_ms": t0,
            "equity_usd": 250_000.0,
            "target_weights": {"BTC": 0.06, "AVAX": -0.06, "LINK": 0.04},
            "autopilot_weights": {"AVAX": 0.05, "LINK": -0.05},
        },
    )

    rep = shadow_cli.run_shadow_evaluation_tick(data_root, strategy_id="xs_meta", now_ms=t0)
    assert rep["control_baseline_source"] == "autopilot_weights"
    assert rep["fallback_marked_coins_count"] == 2
    assert rep["snapshot_used"] is True

    # Verify control placed orders on its real autopilot_weights (AVAX/LINK), NOT alphabetical dummy on BTC!
    cp_doc = json.loads((data_root / "hl_shadow" / "runner_state.json").read_text(encoding="utf-8"))
    ctrl_resting = {ro["coin"]: ro["side"] for ro in cp_doc["variants"]["control"]["adapter"]["resting_orders"]}
    assert ctrl_resting == {"AVAX": "buy", "LINK": "sell"}
    assert "BTC" not in ctrl_resting

    # ShadowRunner Sharpe guards:
    # A. <10 non-zero returns -> sharpe == 0.0 (no -18.88 explosion)
    meta = {
        "BTC": AssetSpec("BTC", sz_decimals=4, max_leverage=20),
        "ETH": AssetSpec("ETH", sz_decimals=3, max_leverage=20),
    }
    ctrl_b = ParameterBundle("xs_meta", "v1", {"w": 0.10})
    cand_b = ParameterBundle("xs_meta", "v2", {"w": 0.15})

    def _sig(b: ParameterBundle, _bk: dict[str, L2TopBook], _pos: dict[str, float], _t: int) -> dict[str, float]:
        w = float(b.params["w"])
        return {"BTC": w, "ETH": -w}

    runner = ShadowRunner(
        control_bundle=ctrl_b,
        candidate_bundles=[cand_b],
        signal_fn=_sig,
        meta=meta,
        initial_equity_usd=100_000.0,
        risk_limits=RiskLimits(max_child_usd=50_000.0),
    )
    # 5 steps at 30-min cadence (2.0 clean_hours, only 4 returns < 10) -> Sharpe MUST stay 0.0
    btc_px = 100_000.0
    eth_px = 3_000.0
    for i in range(5):
        ts_i = t0 + i * 1_800_000  # 30m step
        bks = {
            "BTC": L2TopBook("BTC", btc_px - 1.0, btc_px + 1.0, 500.0, 500.0, 200_000.0, ts_i),
            "ETH": L2TopBook("ETH", eth_px - 0.1, eth_px + 0.1, 500.0, 500.0, 200_000.0, ts_i),
        }
        trs = (
            {
                "BTC": [{"px": btc_px - 2.0, "sz": 10.0, "side": "A", "time": ts_i}],
                "ETH": [{"px": eth_px + 0.2, "sz": 100.0, "side": "B", "time": ts_i}],
            }
            if i == 1
            else None
        )
        runner.step(bks, trades_by_coin=trs, ts_ms=ts_i)
        btc_px *= 0.998
        eth_px *= 1.002

    m_short = runner.get_metrics(CONTROL_VARIANT_ID)
    assert m_short.clean_hours == pytest.approx(2.0)
    assert m_short.sharpe == 0.0
    assert m_short.sortino == 0.0

    # B. >=10 non-zero returns at 30-min cadence (avg_step_hours=0.5, NOT clamped to 1.0!)
    deltas = [0.004, 0.002, 0.005, -0.001, 0.003, 0.004, -0.0005, 0.003, 0.002, 0.005, 0.003]
    for idx, d in enumerate(deltas, start=5):
        ts_i = t0 + idx * 1_800_000
        btc_px *= 1.0 + d
        eth_px *= 1.0 - d * 0.5
        bks = {
            "BTC": L2TopBook("BTC", btc_px - 1.0, btc_px + 1.0, 500.0, 500.0, 200_000.0, ts_i),
            "ETH": L2TopBook("ETH", eth_px - 0.1, eth_px + 0.1, 500.0, 500.0, 200_000.0, ts_i),
        }
        runner.step(bks, ts_ms=ts_i)

    m_long = runner.get_metrics(CONTROL_VARIANT_ID)
    rets = [r for _, r in runner._variants[CONTROL_VARIANT_ID].returns]  # type: ignore[union-attr]
    arr = np.asarray(rets, dtype=np.float64)
    avg_step_h = max(0.25, m_long.clean_hours / len(rets))
    assert avg_step_h == pytest.approx(0.5, abs=1e-6)
    expected_sharpe = (float(np.mean(arr)) / float(np.std(arr, ddof=1))) * math.sqrt(8_760.0 / 0.5)
    assert m_long.sharpe == pytest.approx(expected_sharpe, rel=1e-6)
