"""Regression tests for Track A & Track B alpha-lab guardrails."""

from __future__ import annotations

import pytest

from hl_quant.alpha.carry.spot_perp.sizing import check_lst_loop_safety
from hl_quant.autopilot.regime_shift_guard import evaluate_non_protective_regime_shift_gate


def test_regime_shift_guard_blocks_dec18_19_churn_cluster() -> None:
    # 2026-12-18 23:43 UTC: -$4.75/d carry, $152.37 cost on $100,164 turnover
    r1 = evaluate_non_protective_regime_shift_gate(
        trigger_reason="regime_shift",
        est_cost_usd=152.37,
        turnover_usd=100_164.0,
        delta_expected_daily_net_carry_usd=-4.75,
        hours_since_last_regime_flip=None,
    )
    assert not r1.allowed
    assert r1.reason == "non_positive_carry_uplift"

    # 2026-12-19 05:43 UTC: 4.73d payback, only 6h since prior flip -> cooldown blocks
    r2 = evaluate_non_protective_regime_shift_gate(
        trigger_reason="regime_shift",
        est_cost_usd=150.77,
        turnover_usd=120_582.0,
        delta_expected_daily_net_carry_usd=31.89,
        hours_since_last_regime_flip=6.0,
    )
    assert not r2.allowed
    assert r2.reason == "regime_flip_cooldown_active"
    assert r2.payback_days_est == pytest.approx(4.73, abs=0.01)

    # 2026-12-19 14:15 UTC: 399d payback -> payback limit blocks
    r3 = evaluate_non_protective_regime_shift_gate(
        trigger_reason="regime_shift",
        est_cost_usd=150.02,
        turnover_usd=99_974.0,
        delta_expected_daily_net_carry_usd=0.38,
        hours_since_last_regime_flip=48.0,
    )
    assert not r3.allowed
    assert r3.reason == "payback_exceeds_limit"
    assert r3.payback_days_est is not None and r3.payback_days_est > 14.0

    # Clean, high-carry rotation after >= 24h cooldown passes
    r4 = evaluate_non_protective_regime_shift_gate(
        trigger_reason="regime_shift",
        est_cost_usd=150.16,
        turnover_usd=100_156.0,
        delta_expected_daily_net_carry_usd=46.39,
        hours_since_last_regime_flip=30.0,
    )
    assert r4.allowed
    assert r4.reason == "payback_and_cooldown_ok"


@pytest.mark.parametrize(
    ("trigger", "is_initial", "cb_halted"),
    [
        ("hard_limit_breach", False, False),
        ("paper_risk_budget", False, False),
        ("circuit_breaker_halted", False, False),
        ("regime_shift", True, False),
        ("regime_shift", False, True),
    ],
)
def test_regime_shift_guard_never_blocks_protective_exits(
    trigger: str,
    is_initial: bool,
    cb_halted: bool,
) -> None:
    res = evaluate_non_protective_regime_shift_gate(
        trigger_reason=trigger,
        est_cost_usd=500.0,
        turnover_usd=100_000.0,
        delta_expected_daily_net_carry_usd=-100.0,
        hours_since_last_regime_flip=0.1,
        is_initial=is_initial,
        cb_halted=cb_halted,
    )
    assert res.allowed
    assert res.reason == "protective_or_initial_bypass"


def test_regime_shift_guard_ignores_low_cost_and_drift_rebalances() -> None:
    low_cost = evaluate_non_protective_regime_shift_gate(
        trigger_reason="regime_shift",
        est_cost_usd=2.0,
        turnover_usd=10_000.0,  # 2 bps < 8 bps threshold
        delta_expected_daily_net_carry_usd=-1.0,
        hours_since_last_regime_flip=1.0,
    )
    assert low_cost.allowed
    assert low_cost.reason == "low_cost_rotation"

    drift = evaluate_non_protective_regime_shift_gate(
        trigger_reason="drift_band_breach",
        est_cost_usd=150.0,
        turnover_usd=100_000.0,
        delta_expected_daily_net_carry_usd=-5.0,
    )
    assert drift.allowed
    assert drift.reason == "not_regime_shift"


def test_lst_loop_safety_enforces_borrow_cap_and_hyperevm_liquidity() -> None:
    # Real observed HyperCore spot volumes (@336 KHYPE/USDC = $2,268/24h, @297 STHYPE/USDH = $0/24h)
    ok, reason = check_lst_loop_safety(
        borrow_apr_pct=4.5,
        spot_volume_24h_usd=2_268.0,
        hyperevm_native_mint_available=False,
    )
    assert not ok
    assert reason == "thin_hypercore_lst_book_requires_hyperevm_mint"

    # High borrow APR above 7.5% breakeven fails closed even with native HyperEVM mint
    ok, reason = check_lst_loop_safety(
        borrow_apr_pct=9.0,
        spot_volume_24h_usd=500_000.0,
        hyperevm_native_mint_available=True,
    )
    assert not ok
    assert reason == "borrow_apr_above_breakeven"

    # Native HyperEVM mint + healthy borrow rate passes
    ok, reason = check_lst_loop_safety(
        borrow_apr_pct=4.5,
        spot_volume_24h_usd=0.0,
        hyperevm_native_mint_available=True,
    )
    assert ok
    assert reason == "ok"


def test_primary_autopilot_yaml_enables_anti_churn_payback_and_regime_shift_guard() -> None:
    from hl_quant.autopilot.config import AutopilotConfig
    from hl_quant.autopilot.portfolios.spec import primary_policy

    policy = primary_policy()
    configured = policy.configure(AutopilotConfig())
    assert configured.max_rebalance_payback_days == pytest.approx(14.0)
    assert configured.enable_regime_shift_guard is True
    assert configured.regime_shift_guard_cooldown_hours == pytest.approx(24.0)
    assert configured.regime_shift_guard_min_cost_bps == pytest.approx(8.0)

    # Defaults for other AutopilotConfig callers remain unchanged (opt-in only).
    default_cfg = AutopilotConfig()
    assert default_cfg.enable_regime_shift_guard is False
    assert default_cfg.max_rebalance_payback_days == 0.0
    assert "enable_regime_shift_guard" not in default_cfg.to_dict()
