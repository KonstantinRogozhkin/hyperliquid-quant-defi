"""Regression tests for the 3rd prod audit fixes:
1. Unverified Pendle PT loops blocked & auto-delevered to 1x plain PT at zero churn cost.
2. Hardcoded 3.5-day payback override removed so max_rebalance_payback_days governs rebalances.
3. XS<->XS rotations compare uncapped shrunk APRs while Tier-0 -> XS stays capped at 45%.
4. Uniform rebalance rules across all 12 AI Arena arms + clean cohort reset boundary.
5. Strategy vault eth_fluid_lite_usdc excluded from Tier-0 lending benchmark.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pandas as pd
import pytest

from hl_quant.autopilot.ai_council.arena_view import build_ai_arena_payload
from hl_quant.autopilot.config import AutopilotConfig
from hl_quant.autopilot.expected_returns import compute_rebalance_expected_daily_carry_usd
from hl_quant.autopilot.portfolios.cohort import AI_ARENA_COHORT, trial_summary
from hl_quant.autopilot.portfolios.spec import load_portfolio_specs
from hl_quant.common.config_loader import default_config_root
from hl_quant.autopilot import rebalance_costs
from hl_quant.autopilot.rebalance_costs import RebalanceCosts, RotationQuote, _price_rotation
from hl_quant.autopilot.sleeve_metrics import collect_desk_sleeve_metrics
from hl_quant.common.portfolio_store import portfolio_store
from hl_quant.hl_payback import compute_tier0_lending_apr_from_snapshots
from hl_quant.portfolio.pt_loop import build_pendle_pt_loop_row_kwargs
from hl_quant.portfolio.xs_payback import xs_internal_flow_shares
from hl_quant.portfolio.yield_stack_mix import (
    YieldStackSwitchPolicy,
    loop_depeg_scenarios,
    parse_instrument_quote,
    resolve_held_mix,
)

H_MS = 3_600_000
T0 = 1_797_956_400_000
MATURITY = T0 + 90 * 86_400_000
PT = "Pendle PT-sUSDx (Ethereum)"


def test_pt_loop_blocked_when_borrow_unverified_or_thin_liquidity() -> None:
    unverified = build_pendle_pt_loop_row_kwargs(
        pt_sym="PT-sUSDx",
        pt_chain="Ethereum",
        pt_group="axis",
        pt_days=90.0,
        pt_liq=2_500_000.0,
        pt_implied=13.02,
        pt_drag=0.40,
        hyperlend_usdc_apy_pct=4.8,
        morpho_feusd_apy_pct=5.91,
        hyperlend_usdc_utilization_pct=90.52,
        hlp_apr_pct=8.31,
        eth_fluid_lite_usdc_apy_pct=8.38,
    )
    assert unverified is not None
    assert unverified["allocatable"] is False
    assert unverified["rate_type"] == "Blocked (Unverified PT Borrow)"
    q = parse_instrument_quote(unverified, "axis")
    assert q.tradable is False and q.unverified_borrow is True

    thin_borrow = build_pendle_pt_loop_row_kwargs(
        pt_sym="PT-strUSD",
        pt_chain="Monad",
        pt_group="tori",
        pt_days=45.0,
        pt_liq=2_200_000.0,
        pt_implied=11.55,
        pt_drag=0.40,
        hyperlend_usdc_apy_pct=4.8,
        morpho_feusd_apy_pct=5.91,
        hyperlend_usdc_utilization_pct=90.52,
        hlp_apr_pct=8.31,
        verified_borrow_apr_pct=6.5,
        verified_borrow_available_usd=25_000.0,
    )
    assert thin_borrow is not None
    assert thin_borrow["allocatable"] is False
    assert thin_borrow["rate_type"] == "Blocked (Unverified PT Borrow)"


def test_held_unverified_pt_loop_delevers_to_plain_pt_without_fake_churn_or_stress_leverage() -> None:
    plain_row = {
        "name": "Pendle PT-sUSDx (Ethereum, 90d)",
        "rate_type": "Fixed (Pendle PT)",
        "net_deposit_apr_pct": 12.62,
        "chain": "Ethereum",
        "allocatable": True,
    }
    loop_row = build_pendle_pt_loop_row_kwargs(
        pt_sym="PT-sUSDx",
        pt_chain="Ethereum",
        pt_group="axis",
        pt_days=90.0,
        pt_liq=2_500_000.0,
        pt_implied=13.02,
        pt_drag=0.40,
        hyperlend_usdc_apy_pct=4.8,
        morpho_feusd_apy_pct=5.91,
        hyperlend_usdc_utilization_pct=90.52,
        hlp_apr_pct=8.31,
        eth_fluid_lite_usdc_apy_pct=8.38,
    )
    assert loop_row is not None
    quotes = {
        q.instrument_id: q
        for q in (parse_instrument_quote(plain_row, "axis"), parse_instrument_quote(loop_row, "axis"))
    }
    held_lot = {
        "instrument": "Pendle PT-sUSDx Loop 2x (Ethereum)",
        "fixed": True,
        "chain": "Ethereum",
        "maturity_ms": MATURITY,
        "entry_apr_pct": 15.0,
        "mark_apr_pct": 15.0,
        "pt_yield_pct": 12.62,
        "borrow_apr_pct": 9.86,
    }
    mix = resolve_held_mix(
        target_fractions={"axis": 1.0},
        target_apr_pct=12.62,
        protocol_aprs={"axis": 12.62},
        tier0_apr_pct=5.91,
        protocol_cap=lambda _p: 1.0,
        alloc_weight=0.40,
        alloc_usd=100_000.0,
        held_fractions={"axis": 1.0},
        policy=YieldStackSwitchPolicy(),
        quotes=quotes,
        held_lots={"axis": held_lot},
        now_ms=T0 + H_MS,
        prev_ms=T0,
        accrual_hours=1.0,
    )
    assert mix.lots["axis"]["instrument"] == PT
    assert "borrow_apr_pct" not in mix.lots["axis"]
    assert mix.switch_cost_usd == 0.0
    assert mix.reason == "delevered_unverified_pt_loop(axis)"
    assert mix.apr_pct == pytest.approx(12.62, abs=1e-3)
    assert loop_depeg_scenarios({"axis": 1.0}, mix.lots, 100_000.0) == []


def _price(
    tmp_path: Path, actual: dict[str, float], planned: dict[str, float], *, stack_apr: float = 14.50, sleeves: dict[str, Any] | None = None,
    floors: dict[str, float] | None = None, quarantined: set[str] | None = None, emergency: bool = False, **cfg_kw: Any,
) -> RotationQuote:
    """Price one rotation of a $250k fund whose Tier-0 pays 7.15%."""
    all_sleeves: dict[str, Any] = {
        "tier0_lending_reserve": {
            "apr_pct": 7.15, "yield_stack_healthy": True, "yield_stack_apr_pct": stack_apr, "yield_stack_protocols": {"axis": stack_apr},
        },
        "hyperevm_yield_stack": {"apr_pct": stack_apr, "observed_at_ms": T0},
        **(sleeves or {}),
    }  # fmt: skip
    cfg = AutopilotConfig(**{
        "max_rebalance_payback_days": 14.0, "min_rebalance_gain_to_cost_ratio": 0.0, "enable_uncertainty_adjusted_payback": False,
        "yield_stack_rebalance_cost_bps": 15.0, "enable_policy_floor_fast_path": False, **cfg_kw,
    })  # fmt: skip
    allocation = SimpleNamespace(
        cta=SimpleNamespace(tier0_apr_cta=7.15, cta_snap={"weights": {}}, cta_state={}),
        model=SimpleNamespace(post_ewma_floors=floors or {}),
        breaches=SimpleNamespace(
            risk_emergency_breach=emergency, hard_breach=emergency, quarantined_sleeves_set=quarantined or set(), cusum_budget_scales_tick={},
        ),
        book=SimpleNamespace(is_initial=False, alloc_usd={k: 250_000.0 * w for k, w in actual.items()}),
        holdings=SimpleNamespace(gross_before_rebal=250_000.0, cta_active_now=False),
        limits=SimpleNamespace(actual_weights=actual),
    )  # fmt: skip
    bands = SimpleNamespace(
        deadband_triggered=True, is_reserve_to_alpha=False, rebal_cooldown_ok=True, effective_deadband_pct=2.0,
        eff_jitter_h=0.0, last_rebal_ms=0, max_drift_pct=10.0,
    )  # fmt: skip
    ctx = SimpleNamespace(cfg=cfg, sleeves=all_sleeves, data_root=tmp_path, ts_ms=T0)
    costs = RebalanceCosts(cfg=cfg, sleeves=all_sleeves, gross_before_rebal=250_000.0)
    return _price_rotation(ctx, allocation, bands, SimpleNamespace(planned_exec_weights=planned), costs)  # type: ignore[arg-type]


def test_payback_gate_respects_config_without_hardcoded_3_5_day_override(tmp_path: Path) -> None:
    # Tier-0 (7.15%) -> Yield Stack (14.50%): 10% move on $250k = $25k at 15 bps cost ($37.50)
    # Daily uplift = $25k * 7.35% / 365 = $5.03/d -> payback = 7.45 days (> 3.5d, < 14d).
    actual = {"tier0_lending_reserve": 0.50, "hyperevm_yield_stack": 0.50}
    planned = {"tier0_lending_reserve": 0.40, "hyperevm_yield_stack": 0.60}
    res_14 = _price(tmp_path, actual, planned)
    assert res_14.rebalance_payback_days_est is not None and 7.0 < res_14.rebalance_payback_days_est < 8.0
    assert res_14.rebal_payback_ok is True
    assert _price(tmp_path, actual, planned, max_rebalance_payback_days=7.0).rebal_payback_ok is False
    # A sale the risk limits force is not asked to pay back.
    assert _price(tmp_path, planned, actual).rebal_payback_ok is False
    assert _price(tmp_path, planned, actual, emergency=True).rebal_payback_ok is True


@pytest.mark.parametrize(("stack_apr", "days", "allowed"), [(4.0, 17.4, True), (6.0, 47.6, False)])
def test_a_paid_exit_from_the_stack_repays_within_28_days(tmp_path: Path, stack_apr: float, days: float, allowed: bool) -> None:
    """A fixed-weight portfolio turns the general gate off; leaving the stack for a slightly better rate still has to pay."""
    actual = {"tier0_lending_reserve": 0.50, "hyperevm_yield_stack": 0.50}
    planned = {"tier0_lending_reserve": 0.60, "hyperevm_yield_stack": 0.40}
    quote = _price(tmp_path, actual, planned, stack_apr=stack_apr, max_rebalance_payback_days=0.0, max_yield_stack_weight=0.55)
    assert quote.rebalance_payback_days_est == pytest.approx(days, abs=0.1)
    assert quote.rebal_payback_ok is allowed


def test_a_free_move_may_not_lower_the_carry(tmp_path: Path) -> None:
    more_cash = _price(tmp_path, {"tier0_lending_reserve": 1.0}, {"tier0_lending_reserve": 0.9, "uninvested_cash": 0.1})
    assert more_cash.est_rebal_cost_usd == 0.0 and more_cash.delta_expected_daily_net_carry_usd < 0.0
    assert more_cash.rebal_payback_ok is False
    assert _price(tmp_path, {"tier0_lending_reserve": 0.9, "uninvested_cash": 0.1}, {"tier0_lending_reserve": 1.0}).rebal_payback_ok is True


@pytest.mark.parametrize("quarantined", [False, True])
def test_a_quarantined_sleeve_gets_no_cold_start(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, quarantined: bool) -> None:
    """A sleeve under its policy floor may enter on the point estimate alone, unless it was closed on purpose."""
    vr = "xs_funding_vr_paper"
    monkeypatch.setattr(rebalance_costs, "compute_rebalance_expected_daily_carry_usd", lambda *_a, **_k: (-1.0, {"point_delta_daily_usd": 10.0}))
    book = {"active": True, "equity_usd": 100_000.0, "starting_capital_usd": 100_000.0, "positions_count": 5, "trailing_dd_pct": 0.0}
    quote = _price(
        tmp_path, {"tier0_lending_reserve": 1.0}, {"tier0_lending_reserve": 0.94, vr: 0.06}, sleeves={vr: book}, floors={vr: 0.06},
        quarantined={vr} if quarantined else set(), enable_policy_floor_fast_path=True, enable_uncertainty_adjusted_payback=True,
    )  # fmt: skip
    assert quote.est_rebal_cost_usd > 0.01
    assert quote.policy_floor_cold_start_payback_override is quote.rebal_payback_ok is not quarantined


def test_xs_rotation_uses_uncapped_shrunk_apr_while_tier0_entry_stays_capped() -> None:
    # Two strong XS sleeves both well above 45% shrunk APR.
    # Daily return ~0.0035 => ~128% APR; ~0.0018 => ~66% APR.
    strong = [0.0035] * 30
    medium = [0.0018] * 30
    sleeves = {
        "tier0_lending_reserve": {"apr_pct": 6.0},
        "xs_funding_shock_paper": {"full_returns": strong, "full_returns_dt_hours": [24.0] * 30, "elapsed_days": 30.0},
        "xs_clv_pressure_paper": {"full_returns": medium, "full_returns_dt_hours": [24.0] * 30, "elapsed_days": 30.0},
    }
    cfg = AutopilotConfig(
        payback_mean_shrink_days=21.0,
        payback_xs_lookback_days=45,
        enable_uncertainty_adjusted_payback=False,
    )

    assert xs_internal_flow_shares(
        {"xs_clv_pressure_paper": 0.10, "xs_funding_shock_paper": 0.05},
        {"xs_clv_pressure_paper": 0.05, "xs_funding_shock_paper": 0.10},
        {"xs_clv_pressure_paper", "xs_funding_shock_paper"},
    ) == {"xs_clv_pressure_paper": 1.0, "xs_funding_shock_paper": 1.0}

    assert xs_internal_flow_shares(
        {"tier0_lending_reserve": 0.10, "xs_funding_shock_paper": 0.0},
        {"tier0_lending_reserve": 0.05, "xs_funding_shock_paper": 0.05},
        {"xs_clv_pressure_paper", "xs_funding_shock_paper"},
    ) == {}

    rot_daily, _ = compute_rebalance_expected_daily_carry_usd(
        {"xs_clv_pressure_paper": 0.10, "xs_funding_shock_paper": 0.05},
        {"xs_clv_pressure_paper": 0.05, "xs_funding_shock_paper": 0.10},
        sleeves,
        gross_equity_usd=100_000.0,
        cfg=cfg,
        tier0_apr_pct=6.0,
    )
    # Uncapped rotation MUST show significant positive uplift instead of 0 at the 45% tie.
    assert rot_daily > 3.0

    entry_daily, entry_diag = compute_rebalance_expected_daily_carry_usd(
        {"tier0_lending_reserve": 0.10, "xs_funding_shock_paper": 0.0},
        {"tier0_lending_reserve": 0.05, "xs_funding_shock_paper": 0.05},
        sleeves,
        gross_equity_usd=100_000.0,
        cfg=cfg,
        tier0_apr_pct=6.0,
    )
    assert entry_diag["contributions"]["xs_funding_shock_paper"]["net_apr_pct"] == pytest.approx(45.0)
    # ($100k * 0.05 * (45% - 6%) / 365) = ~$5.34/d
    assert entry_daily == pytest.approx(100_000.0 * 0.05 * (45.0 - 6.0) / 36_500.0, abs=0.05)


def test_all_ai_arena_arms_share_payback_disabled_rebalance_rules() -> None:
    specs = load_portfolio_specs(default_config_root())
    arena = [s for s in specs if s.cohort == AI_ARENA_COHORT and not s.is_primary]
    assert len(arena) == 12
    base_cfg = AutopilotConfig()
    for spec in arena:
        assert spec.policy is not None
        configured = spec.policy.configure(base_cfg)
        assert configured.max_rebalance_payback_days == 0.0, spec.id
        assert configured.min_rebalance_gain_to_cost_ratio == 0.0, spec.id
        assert configured.target_weight_ewma_alpha == 1.0, spec.id

    primary = next(s for s in specs if s.is_primary)
    assert primary.policy is not None
    assert primary.policy.configure(base_cfg).max_rebalance_payback_days == pytest.approx(14.0)


def test_cohort_reset_slices_ticks_rebaselines_costs_and_filters_audit(tmp_path: Path) -> None:
    specs = [s for s in load_portfolio_specs(default_config_root()) if s.cohort == AI_ARENA_COHORT and not s.is_primary]
    arm_spec = next(s for s in specs if s.id == "arena_llm_claude")
    reset_ms = 1_797_962_400_000
    pre_ms = reset_ms - 86_400_000
    post_ms = reset_ms + 3_600_000

    store = portfolio_store(tmp_path, arm_spec.id)
    store.state.parent.mkdir(parents=True, exist_ok=True)
    store.state.write_text(json.dumps({"starting_capital_usd": 250_000.0, "accrued_perf_fee_usd": 0.0}))
    store.cost_stress.write_text(json.dumps({"rotation_usd": 120.0, "unpriced_ticks": 0}))
    pd.DataFrame(
        [
            {
                "tick_ms": pre_ms,
                "net_equity_usd": 248_000.0,
                "gross_equity_usd": 248_000.0,
                "net_share_price": 0.992,
                "tier0_lending_apr_pct": 6.0,
                "rebalance_cost_usd": 5.0,
                "mgmt_fee_usd": 0.0,
                "perf_fee_usd": 0.0,
                "cta_rebalance_cost_usd": 0.0,
                "config_hash": "old",
            },
            {
                "tick_ms": reset_ms,
                "net_equity_usd": 249_000.0,
                "gross_equity_usd": 249_000.0,
                "net_share_price": 0.996,
                "tier0_lending_apr_pct": 6.0,
                "rebalance_cost_usd": 0.0,
                "mgmt_fee_usd": 0.0,
                "perf_fee_usd": 0.0,
                "cta_rebalance_cost_usd": 0.0,
                "config_hash": "new",
            },
            {
                "tick_ms": post_ms,
                "net_equity_usd": 249_250.0,
                "gross_equity_usd": 249_250.0,
                "net_share_price": 0.997,
                "tier0_lending_apr_pct": 6.0,
                "rebalance_cost_usd": 0.0,
                "mgmt_fee_usd": 0.0,
                "perf_fee_usd": 0.0,
                "cta_rebalance_cost_usd": 0.0,
                "config_hash": "new",
            },
        ]
    ).to_parquet(store.ticks)

    # Pre-cutoff only -> reset stays inactive for historical synthetic test suites.
    assert trial_summary(tmp_path, {arm_spec.arm or "F": arm_spec}, min_ts_ms=post_ms + 86_400_000) is not None
    inactive = trial_summary(tmp_path, {arm_spec.arm or "F": arm_spec}, min_ts_ms=post_ms + 86_400_000)
    assert inactive is not None and "cohort_reset_ms" not in inactive

    # Active reset -> re-baselines equity from 249_000 -> +250 PnL and rotation_usd -> 0.
    s1 = trial_summary(tmp_path, {arm_spec.arm or "F": arm_spec}, cohort_id=AI_ARENA_COHORT, min_ts_ms=reset_ms)
    assert s1 is not None
    assert s1["cohort_reset_ms"] == reset_ms
    assert s1["start_ms"] == reset_ms
    prof = s1["profiles"][arm_spec.arm or "F"]
    assert prof["net_pnl_usd"] == pytest.approx(250.0)
    assert prof["rotation_usd"] == pytest.approx(0.0)

    # Subsequent child cost growth counts strictly post-reset delta.
    store.cost_stress.write_text(json.dumps({"rotation_usd": 135.0, "unpriced_ticks": 0}))
    s2 = trial_summary(
        tmp_path, {arm_spec.arm or "F": arm_spec}, previous=s1, cohort_id=AI_ARENA_COHORT, min_ts_ms=reset_ms
    )
    assert s2 is not None
    assert s2["profiles"][arm_spec.arm or "F"]["rotation_usd"] == pytest.approx(15.0)

    # arena_view filters pre-reset audit.jsonl decisions.
    dec_dir = tmp_path / "hl_ai_council" / "decisions" / arm_spec.id
    dec_dir.mkdir(parents=True, exist_ok=True)
    (dec_dir / "audit.jsonl").write_text(
        "\n".join(
            [
                json.dumps({"generated_at_ms": pre_ms, "action": "REBALANCE", "safety_passed": True}),
                json.dumps({"generated_at_ms": post_ms, "action": "HOLD", "safety_passed": True}),
            ]
        )
        + "\n"
    )
    summary_path = tmp_path / "hl_portfolios" / "ai_arena.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(s2))
    payload = build_ai_arena_payload(tmp_path, [], specs)
    assert payload is not None
    assert payload["cohort_reset_ms"] == reset_ms
    claude = next(p for p in payload["participants"] if p["id"] == arm_spec.id)
    assert claude["decisions_count"] == 1


def test_tier0_benchmark_excludes_fluid_lite_strategy_vault(tmp_path: Path) -> None:
    ys_dir = tmp_path / "hl_hyperevm_yield_stack"
    ys_dir.mkdir(parents=True)
    snap = {
        "inputs": {
            "morpho_feusd_apy_pct": 5.91,
            "morpho_feusd_tvl_usd": 14_000_000.0,
            "eth_fluid_lite_usdc_apy_pct": 8.38,
            "eth_fluid_lite_usdc_tvl_usd": 35_000_000.0,
            "arb_morpho_gtusdgp_apy_pct": 0.0,
            "arb_morpho_gtusdgp_tvl_usd": 0.0,
        },
        "strategies": [],
    }
    (ys_dir / "snapshot.json").write_text(json.dumps(snap))
    assert compute_tier0_lending_apr_from_snapshots(snap, default_tier0_apr_pct=3.0) == pytest.approx(5.91)
    sleeves = collect_desk_sleeve_metrics(tmp_path, default_tier0_lending_apr_pct=3.0)
    assert sleeves["tier0_lending_reserve"]["apr_pct"] == pytest.approx(5.91)
