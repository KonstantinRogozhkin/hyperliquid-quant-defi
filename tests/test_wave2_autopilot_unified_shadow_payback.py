"""Wave 1-3 regression tests for Autopilot, UnifiedPortfolio, ShadowRunner, Regimes, Capacity Shortfall, Optimizer, Promotion Gate, and Payback."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd
import pytest

from hl_quant import hl_autopilot as ap
from hl_quant import hl_payback as pb
from hl_quant.common.config_loader import (
    build_autopilot_cli_args_from_config,
    load_strategy_config,
)
from hl_quant.portfolio.capacity_shortfall import (
    CapacityShortfallConfig,
    compute_dynamic_idle_floor_release,
)
from hl_quant.portfolio.regimes import (
    RegimeFeatures,
    classify_market_regime,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "scripts" / "analytics") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts" / "analytics"))


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


# ===========================================================================
# 1. H3: Legacy synthetic v1 ShadowRunner auto-migration & guarded sharpe_delta
# ===========================================================================


# ===========================================================================
# 2. H4 + #3: min_epoch_ticks=4 propagation & portable alpha overlay guard
# ===========================================================================


def test_h4_min_epoch_ticks_4_propagated_across_all_sleeve_readers(tmp_path: Path) -> None:
    """Short <4-tick config epochs must not isolate and trigger cold-start 16% APR fallback."""
    sleeve_dir = tmp_path / "hl_spot_perp_paper"
    sleeve_dir.mkdir(parents=True)
    _write_json(sleeve_dir / "state.json", {"config_hash": "epoch_new", "equity_usd": 99_520.0})

    base_ts = datetime(2026, 5, 1, 0, 0, tzinfo=timezone.utc)
    ticks_path = sleeve_dir / "ticks.parquet"

    def _write_ticks(n_new: int) -> None:
        rows: list[dict[str, Any]] = []
        # 20 old ticks spanning 5 days (6h apart) with gradual decline
        for i in range(20):
            ts = base_ts + timedelta(hours=6 * i)
            rows.append(
                {
                    "ts_ms": int(ts.timestamp() * 1000),
                    "ts_utc": ts.isoformat(),
                    "equity_usd": 100_000.0 - 25.0 * i,
                    "config_hash": "epoch_old",
                }
            )
        # n_new trailing ticks in epoch_new
        for j in range(n_new):
            ts = base_ts + timedelta(hours=6 * (20 + j))
            rows.append(
                {
                    "ts_ms": int(ts.timestamp() * 1000),
                    "ts_utc": ts.isoformat(),
                    "equity_usd": 99_500.0 + 10.0 * j,
                    "config_hash": "epoch_new",
                }
            )
        pd.DataFrame(rows).to_parquet(ticks_path, index=False)

    # With only 3 ticks in epoch_new (< 4): all 3 readers fall back to full history / None baseline.
    _write_ticks(3)
    assert ap._read_sleeve_epoch_start_equity_usd(ticks_path) is None
    rets_3, _dt_3 = ap._read_sleeve_tick_returns_with_dt(ticks_path)
    assert len(rets_3) == 22  # all 23 rows -> 22 returns (not isolated to 2)
    daily_3, n_days_3, span_3 = ap._read_sleeve_daily_returns_and_days(ticks_path)
    assert span_3 >= 4.0
    assert n_days_3 >= 4
    assert len(daily_3) >= 4

    # With 4 ticks in epoch_new (>= 4): all 3 readers isolate epoch_new cleanly.
    _write_ticks(4)
    assert ap._read_sleeve_epoch_start_equity_usd(ticks_path) == pytest.approx(99_500.0, abs=1e-6)
    rets_4, _dt_4 = ap._read_sleeve_tick_returns_with_dt(ticks_path)
    assert len(rets_4) == 3  # 4 rows -> 3 returns
    _daily_4, _n_days_4, span_4 = ap._read_sleeve_daily_returns_and_days(ticks_path)
    assert span_4 < 1.5


def test_h4_portable_alpha_overlay_blocks_negative_itd_and_observation_sleeves() -> None:
    """Portable alpha overlay must allocate 0 to negative-ITD or Observation-tier sleeves."""
    cfg = ap.AutopilotConfig(
        enable_portable_alpha_overlay=True,
        max_portable_alpha_overlay_weight=0.20,
        portable_alpha_target_port_vol_pct=6.0,
    )
    alloc_usd = {
        "xsec_alpha_paper": 40_000.0,
        "xs_funding_shock_paper": 40_000.0,
        "xs_session_vol_paper": 40_000.0,
        "stat_arb_paper": 40_000.0,
        "tier0_lending_reserve": 90_000.0,
    }
    sleeves = {
        "xsec_alpha_paper": {
            "active": True,
            "equity_usd": 103_000.0,
            "starting_capital_usd": 100_000.0,
            "trailing_dd_pct": 0.2,
            "apr_pct": 18.0,
            "ann_vol_pct": 4.0,
            "sharpe": 2.4,
            "deployed_frac": 0.65,
            "readiness_tier": "Production",
        },
        "xs_funding_shock_paper": {
            # Negative ITD despite strong headline APR/Sharpe -> MUST be blocked
            "active": True,
            "equity_usd": 99_400.0,
            "starting_capital_usd": 100_000.0,
            "trailing_dd_pct": 0.6,
            "apr_pct": 25.0,
            "ann_vol_pct": 4.0,
            "sharpe": 3.0,
            "deployed_frac": 0.60,
            "readiness_tier": "Production",
        },
        "xs_session_vol_paper": {
            # Observation tier (capitalized) despite positive ITD -> MUST be blocked
            "active": True,
            "equity_usd": 102_000.0,
            "starting_capital_usd": 100_000.0,
            "trailing_dd_pct": 0.1,
            "apr_pct": 24.0,
            "ann_vol_pct": 4.0,
            "sharpe": 2.8,
            "deployed_frac": 0.60,
            "readiness_tier": "Observation",
        },
        "stat_arb_paper": {
            # observation tier (lowercase) -> MUST be blocked
            "active": True,
            "equity_usd": 101_500.0,
            "starting_capital_usd": 100_000.0,
            "trailing_dd_pct": 0.2,
            "apr_pct": 22.0,
            "ann_vol_pct": 5.0,
            "sharpe": 2.2,
            "deployed_frac": 0.50,
            "readiness_tier": "observation",
        },
    }

    res = ap.compute_portable_alpha_overlay(
        alloc_usd,
        sleeves,
        portfolio_nav_usd=250_000.0,
        portfolio_dd_pct=0.0,
        cfg=cfg,
    )
    ov = res["overlay_weights"]
    assert ov.get("xs_funding_shock_paper", 0.0) == 0.0
    assert ov.get("xs_session_vol_paper", 0.0) == 0.0
    assert ov.get("stat_arb_paper", 0.0) == 0.0
    assert ov.get("xsec_alpha_paper", 0.0) > 0.0


# ===========================================================================
# 3. M2: Crisis-CTA swept collateral reconciliation & rebalance cost non-inflation
# ===========================================================================


def test_m2_crisis_cta_swept_collateral_reconciles_treasury_pool(tmp_path: Path) -> None:
    """treasury_pool.sleeve_swept_treasury_usd includes crisis_cta swept collateral and matches venue breakdown."""
    t0 = 1_760_000_000_000
    state_dir = tmp_path / "hl_autopilot"
    cfg = ap.AutopilotConfig(
        starting_capital_usd=250_000.0,
        enable_cta_collateral_yield=True,
        max_directional_weight=0.05,
        min_crisis_cta_floor_weight=0.05,
        cta_max_idle_collateral_share=0.90,
        min_tick_spacing_min=0.0,
        min_rebalance_interval_hours=0.0,
    )
    # Volatile downtrend produces active CTA short with vol-targeted leverage < 1.0 so idle collateral is swept.
    down_closes = {
        c: [100.0 * (0.996 ** i) * (1.0 + 0.03 * np.sin(i * 1.1)) for i in range(60)]
        for c in ap.CTA_UNIVERSE
    }
    res = ap.run_autopilot_tick(
        data_root=tmp_path,
        state_dir=state_dir,
        cfg=cfg,
        now_ms=t0,
        daily_closes=down_closes,
    )
    st = res["state"]
    tp = st["treasury_pool"]
    vb = st["risk_telemetry"]["venue_breakdown_usd"]
    cta_alloc = float(st["sleeve_allocations_usd"].get("crisis_cta", 0.0))
    cta_obj = st.get("cta_state") or {}
    cta_lev = abs(float(cta_obj.get("gross_leverage", 0.0)))
    cta_swept_share = float(cta_obj.get("idle_collateral_swept_share", 0.0))
    expected_cta_swept = cta_alloc * min(max(0.0, 1.0 - min(1.0, cta_lev)), max(0.0, cta_swept_share))

    assert cta_alloc > 0.0
    assert expected_cta_swept > 1_000.0
    assert tp["sleeve_swept_treasury_usd"] >= expected_cta_swept - 1.0

    # Master Tier-0 + sleeve-swept treasury must reconcile cleanly with Tier-0 Lending venue breakdown.
    lending_venue_usd = sum(v for k, v in vb.items() if "lending" in k.lower())
    assert tp["master_tier0_reserve_usd"] + tp["sleeve_swept_treasury_usd"] == pytest.approx(
        lending_venue_usd, abs=2.0
    )


def test_m2_cum_rebalance_cost_not_inflated_above_nav_deducted_cost(tmp_path: Path) -> None:
    """Reconstructed rebalance cost exceeding NAV-deducted cost is recorded separately without inflating cum_rebalance_cost_usd."""
    t0 = 1_760_000_000_000
    state_dir = tmp_path / "hl_autopilot"
    cfg = ap.AutopilotConfig(
        starting_capital_usd=250_000.0,
        min_tick_spacing_min=0.0,
        min_rebalance_interval_hours=72.0,
        rebalance_deadband_pct=25.0,
    )
    flat_closes = {c: [100.0] * 60 for c in ap.CTA_UNIVERSE}

    # Bootstrap tick
    r0 = ap.run_autopilot_tick(data_root=tmp_path, state_dir=state_dir, cfg=cfg, now_ms=t0, daily_closes=flat_closes)
    st0 = dict(r0["state"])
    st0["cum_rebalance_cost_usd"] = 10.0
    st0["bootstrap_cost_usd"] = 0.0
    _write_json(state_dir / "state.json", st0)

    # Plant rebalances.parquet whose sum ($14.66) exceeds NAV-deducted cost ($10.00) by $4.66.
    reb_df = pd.DataFrame(
        [
            {
                "ts_utc": datetime.fromtimestamp(t0 / 1000.0, tz=timezone.utc).isoformat(),
                "trigger": "scheduled",
                "cost_usd": 14.66,
            }
        ]
    )
    reb_df.to_parquet(state_dir / "rebalances.parquet", index=False)

    # Run a no-rebalance tick 1h later
    r1 = ap.run_autopilot_tick(
        data_root=tmp_path,
        state_dir=state_dir,
        cfg=cfg,
        now_ms=t0 + 3_600_000,
        daily_closes=flat_closes,
    )
    st1 = r1["state"]
    assert st1["cum_rebalance_cost_usd"] == pytest.approx(10.0, abs=0.01)
    assert st1["reconstructed_cum_rebalance_cost_usd"] == pytest.approx(14.66, abs=0.01)
    assert st1["rebalance_cost_reconciliation_adj_usd"] == pytest.approx(4.66, abs=0.01)


# ===========================================================================
# 4. M4 + #4: Partial idle floor release & negative-ITD Observation floor block
# ===========================================================================


def test_m4_dynamic_idle_floor_releases_partial_slack_when_positions_ge_1() -> None:
    """Sleeves with positions >= 1 and deployed_frac < 0.35 release unused floor slack with +0.15 safety buffer."""
    cfg = CapacityShortfallConfig(
        idle_floor_release_threshold_deployed_frac=0.05,
        min_retained_floor_frac=0.15,
        partial_idle_release_threshold_deployed_frac=0.35,
        partial_idle_safety_buffer_frac=0.15,
    )
    res = compute_dynamic_idle_floor_release(
        base_floors={
            "partial_low": 0.20,
            "partial_zero_dep": 0.20,
            "well_deployed": 0.20,
            "empty_half_ramp": 0.20,
        },
        deployed_frac_by_sleeve={
            "partial_low": 0.10,       # < 0.35 with 2 positions -> keep 0.10 + 0.15 = 0.25 of floor
            "partial_zero_dep": 0.00,  # < 0.35 with 1 position  -> keep max(0.15, 0.15) = 0.15 of floor
            "well_deployed": 0.35,     # >= 0.35 -> keep 100%
            "empty_half_ramp": 0.025,  # positions=0, half of 0.05 threshold -> 0.15 + 0.5*0.85 = 0.575
        },
        open_positions_by_sleeve={
            "partial_low": 2,
            "partial_zero_dep": 1,
            "well_deployed": 3,
            "empty_half_ramp": 0,
        },
        config=cfg,
    )
    eff = res["adjusted_floors"]
    rel = res["released_by_sleeve"]
    assert eff["partial_low"] == pytest.approx(0.20 * 0.25, abs=1e-6)
    assert rel["partial_low"] == pytest.approx(0.20 * 0.75, abs=1e-6)
    assert eff["partial_zero_dep"] == pytest.approx(0.20 * 0.15, abs=1e-6)
    assert eff["well_deployed"] == pytest.approx(0.20, abs=1e-6)
    assert rel["well_deployed"] == pytest.approx(0.0, abs=1e-9)
    assert eff["empty_half_ramp"] == pytest.approx(0.20 * 0.575, abs=1e-6)
    assert res["released_total_weight"] == pytest.approx(sum(rel.values()), abs=1e-9)


def test_m4_negative_itd_observation_stat_arb_blocked_from_floor_increase() -> None:
    """Negative-ITD Observation stat_arb_paper must not receive floor allocation increase (0.0 instead of 4.20%)."""
    sleeves = {
        "tier0_lending_reserve": {"apr_pct": 5.0, "ann_vol_pct": 0.5},
        "hlp_savings_reserve": {"apr_pct": 10.0, "ann_vol_pct": 1.5},
        "spot_perp_paper": {
            "active": True,
            "apr_pct": 14.0,
            "ann_vol_pct": 3.5,
            "sharpe": 2.2,
            "trailing_dd_pct": 0.2,
            "equity_usd": 102_000.0,
            "starting_capital_usd": 100_000.0,
            "positions_count": 3,
            "deployed_frac": 0.70,
            "readiness_tier": "Production",
            "readiness_cap_weight": 0.40,
        },
        "stat_arb_paper": {
            "active": True,
            "apr_pct": 12.0,
            "ann_vol_pct": 4.0,
            "sharpe": 1.1,
            "trailing_dd_pct": 0.8,
            "equity_usd": 99_200.0,  # Negative ITD!
            "starting_capital_usd": 100_000.0,
            "positions_count": 2,
            "deployed_frac": 0.55,
            "readiness_tier": "Observation",
            "readiness_cap_weight": 0.0,
        },
    }
    for enforce_caps in (True, False):
        cfg = ap.AutopilotConfig(
            enforce_readiness_caps=enforce_caps,
            min_stat_arb_weight=0.042,
            stat_arb_pre_gate_cap_weight=0.08,
            max_single_sleeve_weight=0.40,
        )
        w = ap.compute_autopilot_target_weights(
            sleeves,
            cta_active=False,
            cfg=cfg,
        )
        assert w.get("stat_arb_paper", 0.0) == 0.0


# ===========================================================================
# 5. #7: Boros intermediate sandbox allocation (3%-5%) & autopilot.yaml wiring
# ===========================================================================


def test_7_boros_sandbox_yaml_loads_and_preserves_cli_args(tmp_path: Path) -> None:
    """autopilot.yaml exposes boros_sandbox defaults, AutopilotConfig reads them, and CLI arg builder stays valid."""
    doc = load_strategy_config("autopilot")
    sec = doc.get("boros_sandbox")
    assert isinstance(sec, dict)
    assert sec["boros_sandbox_weight_cap"] == pytest.approx(0.05)
    assert sec["boros_sandbox_min_open_positions"] == 2

    cfg = ap.AutopilotConfig()
    assert cfg.boros_sandbox_weight_cap == pytest.approx(0.05)
    assert cfg.boros_sandbox_min_open_positions == 2

    # Verify custom YAML values are genuinely parsed (not silently falling back)
    custom_cfg_root = tmp_path / "config"
    (custom_cfg_root / "strategies").mkdir(parents=True)
    (custom_cfg_root / "strategies" / "autopilot.yaml").write_text(
        "boros_sandbox:\n  boros_sandbox_weight_cap: 0.04\n  boros_sandbox_min_open_positions: 3\n",
        encoding="utf-8",
    )
    assert ap._load_boros_sandbox_yaml_defaults(config_root=custom_cfg_root) == (pytest.approx(0.04), 3)

    cli_args = build_autopilot_cli_args_from_config()
    assert all("boros-sandbox" not in tok for tok in cli_args)


def test_7_boros_intermediate_sandbox_allocation_and_full_scale_gate(tmp_path: Path) -> None:
    """Boros gets bounded <=5% sandbox weight with >=2 locked-ROE active positions and unlocks full 10% at >=15 closed trades."""
    # Verify collect_desk_sleeve_metrics parses locked_roe_positions_count & expected_roe_pct from hl_boros_paper/state.json.
    _write_json(
        tmp_path / "hl_boros_paper" / "state.json",
        {
            "starting_capital_usd": 50_000.0,
            "equity_usd": 50_120.0,
            "closed_trades": 0,
            "deployed_notional_usd": 30_000.0,
            "positions": {
                "ETH-HL-17D": {"notional_usd": 15_000.0, "gross_locked_roe_apr_pct": 14.5, "live_spread_apr_pct": 14.5},
                "BTC-HL-51D": {"notional_usd": 15_000.0, "gross_locked_roe_apr_pct": 19.5, "live_spread_apr_pct": 19.5},
            },
        },
    )
    desk = ap.collect_desk_sleeve_metrics(tmp_path)
    boros_m = desk["boros_paper"]
    assert boros_m["locked_roe_positions_count"] == 2
    assert boros_m["expected_roe_pct"] == pytest.approx(17.0, abs=0.1)

    base_sleeves = {
        "tier0_lending_reserve": {"apr_pct": 5.0, "ann_vol_pct": 0.5},
        "hlp_savings_reserve": {"apr_pct": 10.0, "ann_vol_pct": 1.5},
        "spot_perp_paper": {
            "active": True,
            "apr_pct": 12.0,
            "ann_vol_pct": 4.0,
            "sharpe": 2.0,
            "trailing_dd_pct": 0.2,
            "equity_usd": 102_000.0,
            "starting_capital_usd": 100_000.0,
            "positions_count": 3,
            "deployed_frac": 0.70,
            "readiness_tier": "Production",
            "readiness_cap_weight": 0.40,
        },
    }
    cfg = ap.AutopilotConfig(
        enforce_readiness_caps=True,
        boros_min_closed_trades=15,
        boros_sandbox_weight_cap=0.05,
        boros_sandbox_min_open_positions=2,
        max_single_sleeve_weight=0.40,
    )

    # 1. Active locked-ROE sandbox eligible (0 closed < 15, 2 locked-ROE positions, +expected ROE, non-negative ITD)
    boros_sandbox_ok = {
        "active": True,
        "apr_pct": 16.0,
        "ann_vol_pct": 3.0,
        "sharpe": 1.8,
        "trailing_dd_pct": 0.1,
        "equity_usd": 50_120.0,
        "starting_capital_usd": 50_000.0,
        "positions_count": 2,
        "locked_roe_positions_count": 2,
        "expected_roe_pct": 17.0,
        "closed_pairs_count": 0,
        "deployed_frac": 0.60,
        "readiness_tier": "Observation",
        "readiness_cap_weight": 0.0,
    }
    w_sb = ap.compute_autopilot_target_weights(
        {**base_sleeves, "boros_paper": boros_sandbox_ok},
        cta_active=False,
        cfg=cfg,
    )
    assert 0.0 < w_sb["boros_paper"] <= 0.05 + 1e-9

    # 2. Fewer than 2 locked-ROE positions -> blocked (0%)
    boros_1pos = dict(boros_sandbox_ok, positions_count=1, locked_roe_positions_count=1)
    w_1pos = ap.compute_autopilot_target_weights(
        {**base_sleeves, "boros_paper": boros_1pos},
        cta_active=False,
        cfg=cfg,
    )
    assert w_1pos.get("boros_paper", 0.0) == 0.0

    # 3. Underwater ITD -> blocked (0%)
    boros_uw = dict(boros_sandbox_ok, equity_usd=49_700.0)
    w_uw = ap.compute_autopilot_target_weights(
        {**base_sleeves, "boros_paper": boros_uw},
        cta_active=False,
        cfg=cfg,
    )
    assert w_uw.get("boros_paper", 0.0) == 0.0

    # 4. >= 15 closed trades + positive ITD + Production readiness -> unlocks full 10% cap (> 5%)
    boros_full = dict(
        boros_sandbox_ok,
        closed_pairs_count=15,
        equity_usd=51_500.0,
        readiness_tier="Production",
        readiness_cap_weight=0.10,
    )
    w_full = ap.compute_autopilot_target_weights(
        {**base_sleeves, "boros_paper": boros_full},
        cta_active=False,
        cfg=cfg,
    )
    assert w_full["boros_paper"] > 0.05
    assert w_full["boros_paper"] <= 0.10 + 1e-9


# ===========================================================================
# 6. L2: policy_floor_cold_start_payback_override audit flag & dynamic Yield Stack label
# ===========================================================================


def test_l2_policy_floor_override_logged_and_yield_stack_label_dynamic(tmp_path: Path) -> None:
    """Audit flag policy_floor_cold_start_payback_override is logged and Yield Stack label reflects live cap."""
    assert ap.SLEEVE_CATEGORY["hyperevm_yield_stack"] == "HyperEVM Yield Stack"

    t0 = 1_760_000_000_000
    state_dir = tmp_path / "hl_autopilot"
    _write_json(
        tmp_path / "hl_hyperevm_yield_stack" / "snapshot.json",
        {
            "strategies": [
                {
                    "name": "Liminal xHYPE",
                    "issuer_group": "liminal",
                    "allocatable": True,
                    "status": "live",
                    "net_deposit_apr_pct": 10.2,
                    "liq_buffer_pct": 35.0,
                }
            ]
        },
    )
    cfg = ap.AutopilotConfig(
        starting_capital_usd=250_000.0,
        max_yield_stack_weight=0.35,
        yield_stack_min_apr_pct=5.8,
        max_rebalance_payback_days=90.0,
        min_tick_spacing_min=0.0,
    )
    flat_closes = {c: [100.0] * 60 for c in ap.CTA_UNIVERSE}
    res = ap.run_autopilot_tick(
        data_root=tmp_path,
        state_dir=state_dir,
        cfg=cfg,
        now_ms=t0,
        daily_closes=flat_closes,
    )
    st = res["state"]
    rt = st["risk_telemetry"]
    assert "policy_floor_cold_start_payback_override" in rt
    assert isinstance(rt["policy_floor_cold_start_payback_override"], bool)

    sleeves_by_id = {s["name"]: s for s in st["sleeves"] if isinstance(s, dict)}
    ys_summary = sleeves_by_id["hyperevm_yield_stack"]
    assert ys_summary["category"] == "HyperEVM Yield Stack (<=35%)"

    reb_path = state_dir / "rebalances.parquet"
    if reb_path.is_file():
        reb_df = pd.read_parquet(reb_path)
        assert "policy_floor_cold_start_payback_override" in reb_df.columns


# ===========================================================================
# 7. H11: UnifiedPortfolio single-leg weight & non-double-counted yield_target APY
# ===========================================================================


# ===========================================================================
# 8. M3 + #5: Canonical regime features, calibrated vol_shock, <2.5ms optimizer, rolling latency gate
# ===========================================================================


def test_m3_vol_shock_calibration_preserves_healthy_carry() -> None:
    """Elevated DVOL with healthy positive funding (> +5%) must NOT crush carry to 0.35x."""
    f_healthy_vol = RegimeFeatures(
        btc_dvol=78.0,
        median_funding_apr_pct=12.0,
        funding_dispersion_apr_pct=18.0,
        cross_sectional_vol_pct=55.0,
    )
    post_healthy = classify_market_regime(f_healthy_vol)
    assert post_healthy.sleeve_alpha_multipliers["carry"] >= 0.70

    # A cascade (high DVOL, wide dispersion, negative funding) MUST still throttle carry aggressively.
    f_cascade = RegimeFeatures(
        btc_dvol=88.0,
        median_funding_apr_pct=-18.0,
        funding_dispersion_apr_pct=45.0,
        cross_sectional_vol_pct=90.0,
    )
    post_cascade = classify_market_regime(f_cascade)
    # Deeply negative funding reads as a squeeze first; both stress regimes cut carry the same way.
    assert post_cascade.dominant_regime in ("negative_funding_squeeze", "vol_shock_deleveraging")
    assert post_cascade.sleeve_alpha_multipliers["carry"] <= 0.45


# ===========================================================================
# 9. M7 (payback side) + L3: Non-carry stat_arb, watch_carry/non_carry labels, no alpha/basis overlap
# ===========================================================================


def test_m7_l3_payback_stat_arb_non_carry_churn_and_no_alpha_basis_overlap(tmp_path: Path) -> None:
    """stat_arb_paper emits fee_to_carry_ratio=None & non_carry_sleeve; 0.56 ratio emits watch_carry; alpha/basis never overlap."""
    now = datetime(2026, 5, 10, 12, 0, tzinfo=timezone.utc)
    start_ts = now - timedelta(days=10)

    def _write_ticks(folder: str, start_eq: float, end_eq: float) -> None:
        rows = [
            {
                "ts_ms": int((start_ts + timedelta(days=d)).timestamp() * 1000),
                "ts_utc": (start_ts + timedelta(days=d)).isoformat(),
                "equity_usd": start_eq + (end_eq - start_eq) * (d / 10.0),
            }
            for d in range(11)
        ]
        p = tmp_path / folder / "ticks.parquet"
        p.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_parquet(p, index=False)

    # 1. spot_perp_paper: fee_to_carry_ratio ~= 0.56 -> MUST emit "watch_carry" (not "healthy_carry")
    _write_json(
        tmp_path / "hl_spot_perp_paper" / "state.json",
        {
            "starting_capital_usd": 100_000.0,
            "equity_usd": 100_440.0,
            "cum_funding_usd": 1_000.0,
            "cum_costs_usd": 560.0,
            "positions": {
                "ETH": {
                    "perp_notional_usd": 40_000.0,
                    "spot_notional_usd": 40_000.0,
                    "cum_funding_usd": 1_000.0,
                    "cum_cost_usd": 0.0,
                    "live_funding_apr_pct": 91.25,
                },
            },
        },
    )
    _write_ticks("hl_spot_perp_paper", 100_000.0, 100_440.0)

    # 2. cross_dex_paper: low fee_to_carry_ratio (~0.20) -> MUST emit "healthy_carry"
    _write_json(
        tmp_path / "hl_cross_dex_paper" / "state.json",
        {
            "starting_capital_usd": 100_000.0,
            "equity_usd": 100_800.0,
            "cum_funding_usd": 1_000.0,
            "cum_costs_usd": 200.0,
            "positions": {
                "BTC": {
                    "leg_notional_usd": 50_000.0,
                    "cum_funding_usd": 1_000.0,
                    "cum_cost_usd": 0.0,
                    "live_spread_apr_pct": 73.0,
                },
            },
        },
    )
    _write_ticks("hl_cross_dex_paper", 100_000.0, 100_800.0)

    # 3. stat_arb_paper: active non-carry pairs with negative pair PnL & fees -> fee_to_carry_ratio=None, verdict="non_carry_sleeve"
    _write_json(
        tmp_path / "hl_stat_arb_paper" / "state.json",
        {
            "starting_capital_usd": 100_000.0,
            "equity_usd": 99_650.0,
            "cum_pair_pnl_usd": -250.0,
            "cum_idle_yield_usd": 50.0,
            "cum_costs_usd": 150.0,
            "swept_treasury_usd": 40_000.0,
            "reserve_apr_pct": 5.0,
            "positions": {
                "ETH/SOL": {"notional_a_usd": 15_000.0, "notional_b_usd": 15_000.0, "cum_pair_pnl_usd": -250.0, "cum_cost_usd": 150.0},
            },
        },
    )
    _write_ticks("hl_stat_arb_paper", 100_000.0, 99_650.0)

    # 4. mm_paper_queue: non-carry with positive 5s markout and $0 carry -> verdict="non_carry_sleeve" (not "healthy_carry")
    _write_json(
        tmp_path / "hl_mm_paper_queue" / "summary.json",
        {
            "starting_capital_usd": 50_000.0,
            "equity_usd": 50_040.0,
            "summaries": {
                "BTC": {
                    "inventory_usd": 2_500.0,
                    "fills_count": 25,
                    "vw_markout_5s_bps": 1.4,
                    "net_pnl_usd": 40.0,
                }
            },
        },
    )
    _write_ticks("hl_mm_paper_queue", 50_000.0, 50_040.0)

    # 5. Autopilot allocating to spot_perp, cross_dex, and stat_arb
    _write_json(
        tmp_path / "hl_autopilot" / "state.json",
        {
            "starting_capital_usd": 250_000.0,
            "equity_usd": 250_500.0,
            "gross_equity_usd": 250_550.0,
            "cum_mgmt_fee_usd": 50.0,
            "cum_rebalance_cost_usd": 20.0,
            "sleeve_weights": {
                "spot_perp_paper": 0.40,
                "cross_dex_paper": 0.40,
                "stat_arb_paper": 0.20,
            },
            "sleeve_allocations_usd": {
                "spot_perp_paper": 100_000.0,
                "cross_dex_paper": 100_000.0,
                "stat_arb_paper": 50_000.0,
            },
            "sleeves": [
                {"name": "spot_perp_paper", "allocation_usd": 100_000.0, "actual_weight_pct": 40.0},
                {"name": "cross_dex_paper", "allocation_usd": 100_000.0, "actual_weight_pct": 40.0},
                {"name": "stat_arb_paper", "allocation_usd": 50_000.0, "actual_weight_pct": 20.0},
            ],
        },
    )
    _write_ticks("hl_autopilot", 250_000.0, 250_500.0)

    payload = pb.build_payback_payload(tmp_path, now_utc=now)
    churn_by_id = {c["strategy_id"]: c for c in payload["churn_detectors"]}
    strat_by_id = {s["strategy_id"]: s for s in payload["strategies"]}

    # stat_arb_paper churn detector
    assert churn_by_id["stat_arb_paper"]["fee_to_carry_ratio"] is None
    assert churn_by_id["stat_arb_paper"]["verdict"] == "non_carry_sleeve"

    # mm_paper_queue churn detector
    assert churn_by_id["mm_paper_queue"]["fee_to_carry_ratio"] is None
    assert churn_by_id["mm_paper_queue"]["verdict"] == "non_carry_sleeve"

    # spot_perp_paper (ratio ~ 0.56) -> watch_carry; cross_dex_paper (ratio ~ 0.20) -> healthy_carry
    sp_churn = churn_by_id["spot_perp_paper"]
    assert 0.50 <= float(sp_churn["fee_to_carry_ratio"]) <= 0.70
    assert sp_churn["verdict"] == "watch_carry"
    assert churn_by_id["cross_dex_paper"]["verdict"] == "healthy_carry"

    # stat_arb_paper row: pair PnL recorded cleanly as alpha_price_pnl_usd without overlapping basis_mtm_usd
    sa_row = strat_by_id["stat_arb_paper"]
    assert sa_row["alpha_price_pnl_usd"] == pytest.approx(-250.0, abs=0.05)
    assert sa_row["basis_mtm_usd"] == pytest.approx(0.0, abs=0.05)
    assert sa_row["earned_carry_usd"] == pytest.approx(50.0, abs=0.05)

    # Autopilot row: stat_arb_paper included in alpha_price_pnl_by_sleeve_usd and ZERO overlap with basis_mtm_usd
    ap_row = strat_by_id["autopilot"]
    assert "stat_arb_paper" in ap_row["alpha_price_pnl_by_sleeve_usd"]
    assert ap_row["alpha_price_pnl_by_sleeve_usd"]["stat_arb_paper"] < 0.0
    reconciled_net = (
        ap_row["earned_carry_usd"]
        + ap_row["alpha_price_pnl_usd"]
        + ap_row["basis_mtm_usd"]
        - ap_row["sunk_entry_fees_usd"]
    )
    assert reconciled_net == pytest.approx(ap_row["net_delta_usd"], abs=0.10)
