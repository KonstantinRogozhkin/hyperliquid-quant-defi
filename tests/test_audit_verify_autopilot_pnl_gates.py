from __future__ import annotations

import json
from pathlib import Path

import pytest

from hl_quant import hl_analytics_risk as ar
from hl_quant import hl_autopilot as ap
from hl_quant import hl_telemetry_diagnostics as td


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _flat_closes() -> dict[str, list[float]]:
    return {c: [100.0 + 0.05 * i for i in range(60)] for c in ("BTC", "ETH", "SOL")}


def _seed_base_sleeves(data_root: Path) -> None:
    for folder, apr in (
        ("hl_spot_perp_paper", 14.0),
        ("hl_stat_arb_paper", 16.0),
        ("hl_micro_alpha_paper", 18.0),
        ("hl_cross_dex_paper", 0.0),
        ("hl_cex_dex_paper", 0.0),
        ("hl_hip3_paper", 0.0),
        ("hl_boros_paper", 0.0),
    ):
        _write_json(
            data_root / folder / "state.json",
            {
                "starting_capital_usd": 100_000.0,
                "equity_usd": 100_000.0,
                "margin_locked_usd": 100_000.0 if apr > 0 else 0.0,
                "deployed_frac": 1.0 if apr > 0 else 0.0,
                "trailing_dd_pct": 0.0,
                "nominal_apr_pct": apr,
                "apr_pct": apr,
                "readiness_tier": "production" if apr > 0 else "observation",
                "readiness_cap_weight": 0.35 if apr > 0 else 0.0,
                "ticks": 200,
                "closed_trades": 20 if apr > 0 else 0,
            },
        )
    _write_json(
        data_root / "hl_lending_yield" / "snapshot.json",
        {
            "tier0_lending_apr_pct": 5.0,
            "hlp_apr_pct": 12.0,
            "yield_stack_healthy": True,
            "yield_stack_apr_pct": 9.0,
        },
    )


def test_pnl_bridge_micro_alpha_and_stat_arb_no_double_counting(tmp_path: Path) -> None:
    data_root = tmp_path / "paper"
    # micro_alpha_paper: cum_funding_usd (150) already includes cum_settlement_capture_usd (100) + cum_hedge_pnl_usd (50)
    _write_json(
        data_root / "hl_micro_alpha_paper" / "state.json",
        {
            "starting_capital_usd": 10_000.0,
            "equity_usd": 10_180.0,
            "cum_funding_usd": 150.0,
            "cum_settlement_capture_usd": 100.0,
            "cum_hedge_pnl_usd": 50.0,
            "cum_bounce_pnl_usd": 50.0,
            "cum_costs_usd": 20.0,
        },
    )
    ma_bridge = ar._compute_row_pnl_bridge(
        data_root,
        "micro_alpha_paper",
        {"equity_usd": 10_180.0},
        tier0_apr=0.0,
        parquet_cache={},
    )
    assert ma_bridge["gross_funding_usd"] == pytest.approx(100.0)
    assert ma_bridge["gross_basis_or_pair_mtm_usd"] == pytest.approx(100.0)
    assert ma_bridge["total_gross_income_usd"] == pytest.approx(200.0)
    assert ma_bridge["net_total_pnl_usd"] == pytest.approx(180.0)
    assert ma_bridge["total_execution_costs_usd"] == pytest.approx(-20.0)
    assert ma_bridge["total_gross_income_usd"] + ma_bridge["total_execution_costs_usd"] == pytest.approx(
        ma_bridge["net_total_pnl_usd"]
    )

    # stat_arb_paper: cum_pair_pnl_usd (300) already includes cum_funding_usd (80)
    _write_json(
        data_root / "hl_stat_arb_paper" / "state.json",
        {
            "starting_capital_usd": 20_000.0,
            "equity_usd": 20_270.0,
            "cum_funding_usd": 80.0,
            "cum_pair_pnl_usd": 300.0,
            "cum_costs_usd": 30.0,
        },
    )
    sa_bridge = ar._compute_row_pnl_bridge(
        data_root,
        "stat_arb_paper",
        {"equity_usd": 20_270.0},
        tier0_apr=0.0,
        parquet_cache={},
    )
    assert sa_bridge["gross_funding_usd"] == pytest.approx(80.0)
    assert sa_bridge["gross_basis_or_pair_mtm_usd"] == pytest.approx(220.0)
    assert sa_bridge["gross_funding_usd"] + sa_bridge["gross_basis_or_pair_mtm_usd"] == pytest.approx(300.0)
    assert sa_bridge["net_total_pnl_usd"] == pytest.approx(270.0)
    assert ar._SLEEVE_TIER_LABEL["micro_alpha_paper"] == "Crypto - Event-Driven / Directional-Tilted"


def test_autopilot_category_and_horizon_defaults() -> None:
    assert ap.SLEEVE_CATEGORY["micro_alpha_paper"] == "ED"
    assert ap.AutopilotConfig().rebalance_gain_horizon_days == pytest.approx(7.0)


def test_treasury_proportional_split_between_hlp_and_yield_stack() -> None:
    sleeves = {
        "spot_perp_paper": {"apr_pct": 12.0, "deployed_frac": 1.0, "readiness_tier": "production", "readiness_cap_weight": 0.35},
        "tier0_lending_reserve": {"apr_pct": 4.5, "yield_stack_healthy": True, "yield_stack_apr_pct": 9.5},
        "hlp_savings_reserve": {"apr_pct": 11.0},
    }
    cfg = ap.AutopilotConfig(
        target_reserve_weight=0.25,
        min_tier0_reserve_weight=0.05,
        target_hlp_reserve_weight=0.19,
        max_hlp_reserve_weight=0.20,
        max_yield_stack_weight=0.12,
        yield_stack_min_apr_pct=5.8,
        enable_dynamic_reserve_yield_floor=True,
    )
    weights = ap.compute_autopilot_target_weights(
        sleeves,
        daily_returns={"spot_perp_paper": [0.0005, -0.0002, 0.0004] * 10},
        cfg=cfg,
        cta_active=False,
    )
    assert weights["hlp_savings_reserve"] > 0.0
    assert weights.get("hyperevm_yield_stack", 0.0) > 0.0
    assert sum(weights.values()) == pytest.approx(1.0, abs=1e-3)


def test_hlp_lockup_protects_crisis_cta_floor() -> None:
    target = {
        "spot_perp_paper": 0.30,
        "stat_arb_paper": 0.30,
        "tier0_lending_reserve": 0.02,
        "hlp_savings_reserve": 0.05,
        "crisis_cta": 0.05,
    }
    # Normalize target to 1.0
    tot = sum(target.values())
    target = {k: v / tot for k, v in target.items()}
    actual = {
        "spot_perp_paper": 0.28,
        "stat_arb_paper": 0.27,
        "tier0_lending_reserve": 0.15,
        "hlp_savings_reserve": 0.25,
        "crisis_cta": 0.05,
    }
    constrained, blocked = ap._apply_hlp_lockup_constraint(
        target,
        actual,
        hlp_lockup_active=True,
        min_crisis_cta_floor_weight=0.05,
        cta_active=True,
    )
    assert blocked > 0.0
    assert constrained["crisis_cta"] >= 0.05 - 1e-4
    assert sum(constrained.values()) == pytest.approx(1.0, abs=1e-3)


def test_asymmetric_cooldown_allows_t0_to_reserve_and_ed_cap_shrink(tmp_path: Path) -> None:
    data_root = tmp_path / "paper"
    _seed_base_sleeves(data_root)
    t0 = 1_796_200_000_000
    state_dir = data_root / "hl_autopilot_asymm"
    _write_json(
        state_dir / "state.json",
        {
            "starting_capital_usd": 250_000.0,
            "gross_equity_usd": 250_000.0,
            "net_equity_usd": 250_000.0,
            "pre_perf_net_equity_usd": 250_000.0,
            "hwm_net_share_price": 1.0,
            "last_tick_ms": t0,
            "last_rebalance_ms": t0,
            "last_rebalance_ts_ms": t0,
            "rebalances_count": 1,
            "sleeve_allocations_usd": {
                "spot_perp_paper": 37_500.0,
                "stat_arb_paper": 45_000.0,
                "micro_alpha_paper": 12_500.0,  # 5% -> will shrink to 2% cap
                "tier0_lending_reserve": 155_000.0,  # 62% -> will deploy to HLP/Yield Stack
            },
            "actual_weights": {
                "spot_perp_paper": 0.15,
                "stat_arb_paper": 0.18,
                "micro_alpha_paper": 0.05,
                "tier0_lending_reserve": 0.62,
            },
            "target_weights": {
                "spot_perp_paper": 0.15,
                "stat_arb_paper": 0.18,
                "micro_alpha_paper": 0.05,
                "tier0_lending_reserve": 0.62,
            },
            "cta_state": {},
        },
    )
    cfg = ap.AutopilotConfig(
        min_rebalance_interval_hours=72.0,
        reserve_to_alpha_cooldown_hours=4.0,
        reserve_to_alpha_deadband_pct=3.0,
        rebalance_deadband_pct=25.0,
        rebalance_l1_deadband_pct=0.0,
        target_hlp_reserve_weight=0.19,
        max_hlp_reserve_weight=0.20,
        max_yield_stack_weight=0.12,
        min_stat_arb_weight=0.18,
        micro_alpha_unproven_cap_weight=0.02,
        target_weight_ewma_alpha=1.0,
        min_rebalance_gain_to_cost_ratio=0.0,
        min_tick_spacing_min=0.0,
    )
    res = ap.run_autopilot_tick(
        data_root=data_root,
        state_dir=state_dir,
        cfg=cfg,
        now_ms=t0 + 5 * 3_600_000,
        daily_closes=_flat_closes(),
    )
    assert res["state"]["risk_telemetry"]["rebalanced_this_tick"] is True
    assert res["state"]["actual_weights"]["hlp_savings_reserve"] > 0.0


def test_hlp_tranches_do_not_relock_unlocked_tranche(tmp_path: Path) -> None:
    data_root = tmp_path / "paper"
    _seed_base_sleeves(data_root)
    # Force Tier-0 APR > HLP APR so Autopilot wants to withdraw HLP
    _write_json(
        data_root / "hl_lending_yield" / "snapshot.json",
        {"tier0_lending_apr_pct": 12.0, "hlp_apr_pct": 4.0},
    )
    t_old = 1_796_000_000_000
    t_new = t_old + 90 * 3_600_000  # 90h later
    t_now = t_old + 100 * 3_600_000  # old tranche is 100h (>96h, unlocked); new tranche is 10h (<96h, locked)
    state_dir = data_root / "hl_autopilot_tranches"
    _write_json(
        state_dir / "state.json",
        {
            "starting_capital_usd": 100_000.0,
            "gross_equity_usd": 100_000.0,
            "net_equity_usd": 100_000.0,
            "pre_perf_net_equity_usd": 100_000.0,
            "hwm_net_share_price": 1.0,
            "last_tick_ms": t_new,
            "last_rebalance_ms": t_old,
            "last_rebalance_ts_ms": t_old,
            "hlp_last_deposit_ts_ms": t_new,
            "hlp_tranches": [
                {"ts_ms": t_old, "amount_usd": 15_000.0},
                {"ts_ms": t_new, "amount_usd": 5_000.0},
            ],
            "rebalances_count": 2,
            "sleeve_allocations_usd": {
                "spot_perp_paper": 30_000.0,
                "stat_arb_paper": 30_000.0,
                "tier0_lending_reserve": 20_000.0,
                "hlp_savings_reserve": 20_000.0,
            },
            "actual_weights": {
                "spot_perp_paper": 0.30,
                "stat_arb_paper": 0.30,
                "tier0_lending_reserve": 0.20,
                "hlp_savings_reserve": 0.20,
            },
            "target_weights": {
                "spot_perp_paper": 0.30,
                "stat_arb_paper": 0.30,
                "tier0_lending_reserve": 0.20,
                "hlp_savings_reserve": 0.20,
            },
            "cta_state": {},
        },
    )
    cfg = ap.AutopilotConfig(
        hlp_lockup_hours=96.0,
        rebalance_deadband_pct=5.0,
        min_rebalance_interval_hours=1.0,
        target_hlp_reserve_weight=0.0,
        target_weight_ewma_alpha=1.0,
        min_rebalance_gain_to_cost_ratio=0.0,
        min_tick_spacing_min=0.0,
    )
    res = ap.run_autopilot_tick(
        data_root=data_root,
        state_dir=state_dir,
        cfg=cfg,
        now_ms=t_now,
        daily_closes=_flat_closes(),
    )
    # Unlocked 15k tranche is withdrawn; locked 5k tranche (5% weight) remains!
    assert res["state"]["actual_weights"]["hlp_savings_reserve"] == pytest.approx(0.05, abs=0.01)
    assert len(res["state"]["hlp_tranches"]) == 1
    assert res["state"]["hlp_tranches"][0]["ts_ms"] == t_new


def test_est_traded_turn_excludes_fee_free_reserve_transfers(tmp_path: Path) -> None:
    data_root = tmp_path / "paper"
    _seed_base_sleeves(data_root)
    # Force Tier-0 -> HLP reserve-only transfer (no active trading sleeve changes)
    _write_json(
        data_root / "hl_lending_yield" / "snapshot.json",
        {"tier0_lending_apr_pct": 4.0, "hlp_apr_pct": 14.0},
    )
    t0 = 1_796_200_000_000
    state_dir = data_root / "hl_autopilot_turn"
    _write_json(
        state_dir / "state.json",
        {
            "starting_capital_usd": 100_000.0,
            "gross_equity_usd": 100_000.0,
            "net_equity_usd": 100_000.0,
            "pre_perf_net_equity_usd": 100_000.0,
            "hwm_net_share_price": 1.0,
            "last_tick_ms": t0,
            "last_rebalance_ms": t0,
            "last_rebalance_ts_ms": t0,
            "rebalances_count": 1,
            "sleeve_allocations_usd": {
                "spot_perp_paper": 30_000.0,
                "stat_arb_paper": 30_000.0,
                "tier0_lending_reserve": 40_000.0,
                "hlp_savings_reserve": 0.0,
            },
            "actual_weights": {
                "spot_perp_paper": 0.30,
                "stat_arb_paper": 0.30,
                "tier0_lending_reserve": 0.40,
                "hlp_savings_reserve": 0.0,
            },
            "target_weights": {
                "spot_perp_paper": 0.30,
                "stat_arb_paper": 0.30,
                "tier0_lending_reserve": 0.40,
                "hlp_savings_reserve": 0.0,
            },
            "cta_state": {},
        },
    )
    cfg = ap.AutopilotConfig(
        min_rebalance_interval_hours=1.0,
        rebalance_deadband_pct=5.0,
        target_weight_ewma_alpha=1.0,
        rebalance_cost_bps=20.0,
        default_tier0_lending_apr_pct=4.0,
        default_hlp_apr_pct=14.0,
        target_hlp_reserve_weight=0.30,
        max_hlp_reserve_weight=0.30,
        max_directional_weight=0.0,
        max_single_sleeve_weight=0.30,
        enforce_readiness_caps=True,
        min_rebalance_gain_to_cost_ratio=3.0,
        min_tick_spacing_min=0.0,
    )
    res = ap.run_autopilot_tick(
        data_root=data_root,
        state_dir=state_dir,
        cfg=cfg,
        now_ms=t0 + 2 * 3_600_000,
        daily_closes=_flat_closes(),
    )
    rt = res["state"]["risk_telemetry"]
    assert rt["rebalanced_this_tick"] is True
    # Reserve-only transfers carry 0.0 estimated and realized trading fee
    assert rt["est_rebalance_cost_usd"] == pytest.approx(0.0)
    assert res["state"]["cum_rebalance_cost_usd"] == pytest.approx(0.0)


def test_hlp_partial_withdrawal_preserves_locked_usd_floor(tmp_path: Path) -> None:
    data_root = tmp_path / "paper"
    _seed_base_sleeves(data_root)
    _write_json(
        data_root / "hl_lending_yield" / "snapshot.json",
        {"tier0_lending_apr_pct": 12.0, "hlp_apr_pct": 4.0},
    )
    t_old = 1_796_000_000_000
    t_new = t_old + 90 * 3_600_000
    t_now = t_old + 100 * 3_600_000
    state_dir = data_root / "hl_autopilot_locked_floor"
    _write_json(
        state_dir / "state.json",
        {
            "starting_capital_usd": 100_000.0,
            "gross_equity_usd": 100_000.0,
            "net_equity_usd": 100_000.0,
            "pre_perf_net_equity_usd": 100_000.0,
            "hwm_net_share_price": 1.0,
            "last_tick_ms": t_new,
            "last_rebalance_ms": t_old,
            "last_rebalance_ts_ms": t_old,
            "hlp_last_deposit_ts_ms": t_new,
            "hlp_tranches": [
                {"ts_ms": t_old, "amount_usd": 15_000.0},
                {"ts_ms": t_new, "amount_usd": 5_000.0},
            ],
            "rebalances_count": 2,
            "sleeve_allocations_usd": {
                "spot_perp_paper": 20_000.0,
                "stat_arb_paper": 20_000.0,
                "tier0_lending_reserve": 40_000.0,
                "hlp_savings_reserve": 20_000.0,
            },
            "actual_weights": {
                "spot_perp_paper": 0.20,
                "stat_arb_paper": 0.20,
                "tier0_lending_reserve": 0.40,
                "hlp_savings_reserve": 0.20,
            },
            "target_weights": {
                "spot_perp_paper": 0.20,
                "stat_arb_paper": 0.20,
                "tier0_lending_reserve": 0.40,
                "hlp_savings_reserve": 0.20,
            },
            "cta_state": {},
        },
    )
    cfg = ap.AutopilotConfig(
        hlp_lockup_hours=96.0,
        rebalance_deadband_pct=5.0,
        min_rebalance_interval_hours=1.0,
        target_hlp_reserve_weight=0.0,
        target_weight_ewma_alpha=1.0,
        rebalance_cost_bps=25.0,
        min_rebalance_gain_to_cost_ratio=0.0,
        min_tick_spacing_min=0.0,
    )
    res = ap.run_autopilot_tick(
        data_root=data_root,
        state_dir=state_dir,
        cfg=cfg,
        now_ms=t_now,
        daily_closes=_flat_closes(),
    )
    # Locked $5,000 tranche must never dip below $5,000 due to rebalance fees
    assert res["state"]["sleeve_allocations_usd"]["hlp_savings_reserve"] >= 5_000.0
    assert len(res["state"]["hlp_tranches"]) == 1
    assert res["state"]["hlp_tranches"][0]["amount_usd"] >= 5_000.0


def test_normalize_gate_reason_maps_all_16_reasons_away_from_other() -> None:
    reasons = [
        "growth_mode",
        "min_oi",
        "off_hours",
        "hip3_off_hours",
        "oracle_div",
        "oracle_div_median",
        "alo_safety",
        "alo_post_only_unsafe",
        "half_life_gate",
        "drift_divergence",
        "momentum_breakout",
        "blacklisted_pair",
        "blocked_coin",
        "stale_snapshot",
        "min_funding_net_cost",
        "coin_loss_cooldown",
    ]
    for r in reasons:
        mapped = td.normalize_gate_reason(r)
        assert mapped in td.CANONICAL_GATE_REASONS, f"{r} -> {mapped} not in CANONICAL_GATE_REASONS"
        assert mapped != "other", f"{r} unexpectedly fell back to 'other'"
