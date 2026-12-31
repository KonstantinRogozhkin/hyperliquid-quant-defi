"""Regression tests for autopilot accounting, allocator alignment, overlay risk watch, and cohort fixes."""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from hl_quant.autopilot.ai_council.worker import _append_audit
from hl_quant.autopilot.config import AutopilotConfig
from hl_quant.autopilot.execution_targets import _execution_targets
from hl_quant.autopilot.fee_accounting import _reconcile_costs
from hl_quant.autopilot.fund_valuation import _mark_portfolio
from hl_quant.autopilot.portfolios.allocators import (
    VolTargetSharpePolicy,
    _aligned_return_matrix,
    _dated_daily_returns,
)
from hl_quant.autopilot.portfolios.cohort import _arm_row
from hl_quant.autopilot.portfolios.excess import _tier0_apr, clean_ledger, track_totals
from hl_quant.autopilot.portfolios.spec import PortfolioConfigError, PortfolioSpec, build_policy
from hl_quant.autopilot.regime_shift_guard import evaluate_non_protective_regime_shift_gate
from hl_quant.autopilot.risk_budget import DAY_MS, RESERVE, XS, PaperRiskPolicy, check_paper_book
from hl_quant.autopilot.sleeve_metrics import collect_desk_sleeve_metrics
from hl_quant.autopilot.sleeve_quality import _compute_shrunk_sleeve_quality_scores
from hl_quant.common.io import write_json_atomic
from hl_quant.portfolio.yield_stack_mix import (
    HOURS_PER_YEAR,
    MS_PER_DAY,
    InstrumentQuote,
    YieldStackSwitchPolicy,
    pt_price,
    resolve_held_mix,
)


# ---------------------------------------------------------------------------
# 1. UTC calendar-day alignment for covariance
# ---------------------------------------------------------------------------
def test_aligned_return_matrix_inner_joins_utc_daily_returns() -> None:
    # Sleeve A covers days 1..10, Sleeve B covers days 5..14 -> common days are 5..10 (6 rows).
    dates_a = {f"2026-01-{d:02d}": 0.001 * d for d in range(1, 11)}
    dates_b = {f"2026-01-{d:02d}": -0.002 * d for d in range(5, 15)}
    dated = {"a": dates_a, "b": dates_b}
    tracks = {
        "a": np.array(list(dates_a.values())),
        "b": np.array(list(dates_b.values())),
    }
    mat, n = _aligned_return_matrix(["a", "b"], tracks, dated, lookback_days=60)
    assert n == 6
    assert mat.shape == (6, 2)
    # Row 0 must be 2026-01-05 for both sleeves.
    assert mat[0, 0] == pytest.approx(0.005)
    assert mat[0, 1] == pytest.approx(-0.010)
    # Row -1 must be 2026-01-10 for both sleeves.
    assert mat[-1, 0] == pytest.approx(0.010)
    assert mat[-1, 1] == pytest.approx(-0.020)


def test_dated_daily_returns_buckets_full_returns_end_ms() -> None:
    base_ms = 20_500 * DAY_MS
    # Two complete UTC days, each made of four 6h ticks.
    rets = [0.001] * 4 + [0.002] * 4
    dts = [6.0] * 8
    ends = [float(base_ms + (i + 1) * 6 * 3_600_000) for i in range(8)]
    info = {"full_returns": rets, "full_returns_dt_hours": dts, "full_returns_end_ms": ends}
    bucketed = _dated_daily_returns(info)
    assert len(bucketed) == 2
    vals = list(bucketed.values())
    assert vals[0] == pytest.approx((1.001**4) - 1.0, rel=1e-9)
    assert vals[1] == pytest.approx((1.002**4) - 1.0, rel=1e-9)


def test_aligned_return_matrix_falls_back_when_no_dates() -> None:
    tracks = {
        "a": np.array([0.01, 0.02, 0.03, 0.04]),
        "b": np.array([0.1, 0.2]),
    }
    mat, n = _aligned_return_matrix(["a", "b"], tracks, {"a": {}, "b": {}}, lookback_days=60)
    assert n == 2
    assert mat.shape == (2, 2)
    assert mat[:, 0].tolist() == [0.03, 0.04]
    assert mat[:, 1].tolist() == [0.1, 0.2]


# ---------------------------------------------------------------------------
# 2. VolTargetSharpePolicy.configure() EWMA alpha + spec validation
# ---------------------------------------------------------------------------
def test_vol_target_sharpe_configure_honors_ewma_alpha() -> None:
    base_cfg = AutopilotConfig()
    pol_default = VolTargetSharpePolicy(name="vts_def")
    assert pol_default.configure(base_cfg).target_weight_ewma_alpha == pytest.approx(0.5)

    pol_custom = VolTargetSharpePolicy(name="vts_custom", target_weight_ewma_alpha=0.25)
    assert pol_custom.configure(base_cfg).target_weight_ewma_alpha == pytest.approx(0.25)


@pytest.mark.parametrize("kind", ["risk_parity", "max_sharpe", "vol_target_sharpe"])
def test_spec_rejects_min_history_days_below_2_and_bad_budget(kind: str) -> None:
    bad_hist = {
        "id": "test_stat",
        "risk_profile": "paper",
        "allocator": {"type": kind, "params": {"min_history_days": 1}},
    }
    with pytest.raises(PortfolioConfigError, match="min_history_days"):
        build_policy(bad_hist, "test.yaml")

    bad_budget = {
        "id": "test_stat",
        "risk_profile": "paper",
        "allocator": {
            "type": kind,
            "params": {"core": {"hyperevm_yield_stack": 0.6}, "active_budget": 0.5},
        },
    }
    with pytest.raises(PortfolioConfigError, match="exceed 100%"):
        build_policy(bad_budget, "test.yaml")

    if kind == "vol_target_sharpe":
        bad_alpha = {
            "id": "test_stat",
            "risk_profile": "paper",
            "allocator": {"type": kind, "params": {"target_weight_ewma_alpha": 1.5}},
        }
        with pytest.raises(PortfolioConfigError, match="target_weight_ewma_alpha"):
            build_policy(bad_alpha, "test.yaml")


# ---------------------------------------------------------------------------
# 3. Minute Risk Watcher marks overlay legs & checks overlay_scale
# ---------------------------------------------------------------------------
def test_check_paper_book_marks_overlay_and_flags_scale_breach(tmp_path: Path) -> None:
    start_ms = 20_500 * DAY_MS
    now_ms = start_ms + 60_000
    sleeve = XS[0]
    # Child equity dropped 10% (from 100k to 90k).
    write_json_atomic(tmp_path / f"hl_{sleeve}" / "state.json", {"equity_usd": 90_000.0, "last_tick_ms": start_ms})
    # Physical allocation is 0, overlay holds $50k on $100k gross NAV -> -$5k intraday loss.
    write_json_atomic(
        tmp_path / "hl_autopilot" / "state.json",
        {
            "last_tick_ms": start_ms,
            "net_equity_usd": 100_000.0,
            "gross_equity_usd": 100_000.0,
            "sleeve_allocations_usd": {RESERVE: 100_000.0},
            "portable_alpha_overlay_usd": {sleeve: 50_000.0},
            "last_sleeve_equities": {sleeve: 100_000.0},
            "risk_telemetry": {
                "loss_budget": {
                    "day": start_ms // DAY_MS,
                    "day_open_usd": 100_000.0,
                    "peak_usd": 100_000.0,
                    "mode": "normal",
                }
            },
        },
    )
    policy = PaperRiskPolicy(portable_alpha_overlay_cap=0.60, xs_cap=0.20)
    urgent = check_paper_book(tmp_path, now_ms=now_ms, mids={}, policy=policy)
    assert urgent is True
    watch = json.loads((tmp_path / "hl_autopilot" / "risk_watch.json").read_text(encoding="utf-8"))
    # Overlay -$5,000 loss must be reflected in the intraday NAV estimate ($95,000).
    assert watch["estimated_net_usd"] == pytest.approx(95_000.0, abs=1.0)
    assert watch["since_tick_usd"][sleeve] == pytest.approx(-5_000.0, abs=1.0)


def test_check_paper_book_overlay_scale_triggers_urgent_without_cap_breach(tmp_path: Path) -> None:
    start_ms = 20_500 * DAY_MS
    now_ms = start_ms + 60_000
    sleeve = XS[0]
    write_json_atomic(
        tmp_path / f"hl_{sleeve}" / "state.json",
        {
            "equity_usd": 100_000.0,
            "last_tick_ms": start_ms,
            "positions": {"BTC": {"coin": "BTC", "side": "long", "signed_notional_usd": 100_000.0}},
        },
    )
    # Physical weight = 0.05 (under xs_cap=0.20), overlay weight = 0.25 (under overlay_cap=0.30),
    # combined XS weight = 0.30 > xs_cap=0.20 -> overlay_scale < 1.0 -> urgent!
    write_json_atomic(
        tmp_path / "hl_autopilot" / "state.json",
        {
            "last_tick_ms": start_ms,
            "net_equity_usd": 100_000.0,
            "gross_equity_usd": 100_000.0,
            "sleeve_allocations_usd": {RESERVE: 95_000.0, sleeve: 5_000.0},
            "portable_alpha_overlay_usd": {sleeve: 25_000.0},
            "last_sleeve_equities": {sleeve: 100_000.0},
            "risk_telemetry": {
                "loss_budget": {
                    "day": start_ms // DAY_MS,
                    "day_open_usd": 100_000.0,
                    "peak_usd": 100_000.0,
                    "mode": "normal",
                }
            },
        },
    )
    policy = PaperRiskPolicy(portable_alpha_overlay_cap=0.30, xs_cap=0.20, net_delta_cap=1.0)
    urgent = check_paper_book(tmp_path, now_ms=now_ms, mids={"BTC": 100.0}, policy=policy)
    assert urgent is True


# ---------------------------------------------------------------------------
# 4. Pendle PT pull-to-par honors deferred accrual_hours
# ---------------------------------------------------------------------------
def test_yield_stack_pt_pull_to_par_spans_deferred_accrual_hours() -> None:
    now_ms = 20_500 * DAY_MS
    prev_ms = now_ms - 3_600_000  # 1h wall clock
    accrual_hours = 10.0  # 1h wall + 9h deferred from NAV guard clamp
    maturity_ms = now_ms + 100 * MS_PER_DAY
    pt_id = "Pendle PT-sUSDe (Ethereum)"
    quote = InstrumentQuote(
        instrument_id=pt_id,
        group="ethena",
        apr_pct=12.0,
        fixed=True,
        chain="Ethereum",
        days_to_maturity=100.0,
    )
    mix = resolve_held_mix(
        target_fractions={"ethena": 1.0},
        target_apr_pct=12.0,
        protocol_aprs={"ethena": 12.0},
        tier0_apr_pct=5.0,
        protocol_cap=lambda _p: 1.0,
        alloc_weight=0.25,
        alloc_usd=100_000.0,
        held_fractions={"ethena": 1.0},
        policy=YieldStackSwitchPolicy(),
        quotes={pt_id: quote},
        held_lots={
            "ethena": {
                "instrument": pt_id,
                "fixed": True,
                "chain": "Ethereum",
                "maturity_ms": maturity_ms,
                "entry_apr_pct": 12.0,
                "mark_apr_pct": 12.0,
            }
        },
        now_ms=now_ms,
        prev_ms=prev_ms,
        accrual_hours=accrual_hours,
    )
    tau_now = (maturity_ms - now_ms) / (365.0 * MS_PER_DAY)
    tau_prev = tau_now + accrual_hours / HOURS_PER_YEAR
    expected = pt_price(12.0, tau_now) / pt_price(12.0, tau_prev) - 1.0
    assert mix.period_return == pytest.approx(expected, rel=1e-9)


# ---------------------------------------------------------------------------
# 5. fee_accounting: no double-count of overlay_rebal_cost_usd
# ---------------------------------------------------------------------------
def test_reconcile_costs_does_not_double_count_overlay_on_non_rebal_tick(tmp_path: Path) -> None:
    ctx = SimpleNamespace(
        ticks_path=tmp_path / "ticks.parquet",
        rebal_path=tmp_path / "rebalances.parquet",
        state={
            "bootstrap_cost_usd": 100.0,
            "cum_portable_alpha_rebal_cost_usd": 0.0,
            "cum_rebalance_cost_usd": 100.0,
        },
        start_cap=100_000.0,
    )
    book = SimpleNamespace(is_initial=False, nav_guard_triggered=False)
    decision = SimpleNamespace(should_rebalance=False)
    gross = SimpleNamespace(
        physical_rebal_cost_usd=2.0,
        overlay_rebal_cost_usd=15.0,
        rebal_cost_usd=17.0,
    )
    rec = _reconcile_costs(ctx, book, decision, gross)  # type: ignore[arg-type]
    # reconstructed = bootstrap (100) + pa_overlay (15) + phys_tail_sweep (2) = 117
    assert rec.reconstructed_cum_rebal_cost == pytest.approx(117.0)
    assert rec.eff_cum_rebal_cost == pytest.approx(117.0)
    assert rec.rebal_cost_reconciliation_adj_usd == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# 6. sleeve_quality reads returns_dt_hours fallback
# ---------------------------------------------------------------------------
def test_shrunk_sleeve_quality_scores_reads_returns_dt_hours() -> None:
    base_info = {
        "equity_usd": 105_000.0,
        "starting_capital_usd": 100_000.0,
        "returns": [0.002] * 30,
        "returns_dt_hours": [24.0] * 30,
    }
    alt_info = {**base_info, "dt_hours": [24.0] * 30}
    s_returns_dt = _compute_shrunk_sleeve_quality_scores({"x": base_info})["x"]
    s_dt = _compute_shrunk_sleeve_quality_scores({"x": alt_info})["x"]
    assert s_returns_dt == pytest.approx(s_dt)


# ---------------------------------------------------------------------------
# 7. excess._tier0_apr pauses benchmark when reserve_accrual_paused=True
# ---------------------------------------------------------------------------
def test_tier0_apr_zero_when_reserve_accrual_paused() -> None:
    t0 = 20_500 * DAY_MS
    df = pd.DataFrame(
        {
            "tick_ms": [t0, t0 + 3_600_000, t0 + 7_200_000, t0 + 10_800_000],
            "net_equity_usd": [100_000.0, 100_010.0, 100_010.0, 100_020.0],
            "tier0_lending_apr_pct": [8.0, 8.0, 8.0, 0.0],
            "reserve_accrual_paused": [False, True, True, False],
        }
    )
    cleaned = clean_ledger(df)
    apr = _tier0_apr(cleaned)
    assert apr.tolist() == [8.0, 0.0, 0.0, 8.0]
    totals = track_totals(df, 100_000.0)
    assert totals is not None
    # Only tick 3 (3_600_000 ms at 8%) accrues benchmark interest.
    expected_growth = 1.0 + 0.08 * 3_600_000 / (365.0 * DAY_MS)
    assert totals["excess_usd"] == pytest.approx(100_020.0 - 100_000.0 * expected_growth, abs=1e-6)


# ---------------------------------------------------------------------------
# 8. cohort._arm_row skips iloc[0] costs and honors accrued_perf_fee_baseline
# ---------------------------------------------------------------------------
def test_cohort_arm_row_rebaseline_excludes_first_row_costs_and_baseline_perf_fee() -> None:
    t0 = 20_500 * DAY_MS
    spec = PortfolioSpec(id="arm_a", name="Arm A", runner="virtual", allocator="model", policy=None)
    ticks = pd.DataFrame(
        {
            "tick_ms": [t0, t0 + 3_600_000],
            "net_equity_usd": [105_000.0, 105_100.0],
            "tier0_lending_apr_pct": [5.0, 5.0],
            "rebalance_cost_usd": [200.0, 15.0],
            "fund_mgmt_fee_usd": [50.0, 5.0],
            "fund_crystallized_fee_usd": [0.0, 0.0],
            "fund_cta_turnover_usd": [0.0, 0.0],
        }
    )
    state = {"starting_capital_usd": 100_000.0, "accrued_perf_fee_usd": 120.0}
    res = _arm_row(
        spec,
        state,
        ticks,
        {"rotation_usd": 0.0},
        rebaseline_capital=True,
        accrued_perf_fee_baseline_usd=100.0,
    )
    assert res is not None
    row, _days, _totals = res
    # Only row 1 costs (15 + 5 = 20) + incremental accrued perf fee (120 - 100 = 20) = 40.
    assert row["fund_costs_usd"] == pytest.approx(40.0)


# ---------------------------------------------------------------------------
# 9. regime_shift_guard fails closed on non-finite cost/turnover inputs
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("cost", "turnover"),
    [(math.nan, 1000.0), (math.inf, 1000.0), (10.0, math.nan), (10.0, math.inf)],
)
def test_regime_shift_guard_fails_closed_on_non_finite_inputs(cost: float, turnover: float) -> None:
    res = evaluate_non_protective_regime_shift_gate(
        trigger_reason="regime_shift",
        est_cost_usd=cost,
        turnover_usd=turnover,
        delta_expected_daily_net_carry_usd=100.0,
    )
    assert res.allowed is False
    assert res.reason == "non_finite_cost_input"


# ---------------------------------------------------------------------------
# 10. ai_council._append_audit writes valid JSONL via locked append_jsonl
# ---------------------------------------------------------------------------
def test_ai_council_append_audit_writes_jsonl(tmp_path: Path) -> None:
    audit_path = tmp_path / "audit.jsonl"
    _append_audit(audit_path, {"seq": 1, "action": "hold"})
    _append_audit(audit_path, {"seq": 2, "action": "tilt"})
    lines = [json.loads(line) for line in audit_path.read_text(encoding="utf-8").splitlines()]
    assert lines == [{"seq": 1, "action": "hold"}, {"seq": 2, "action": "tilt"}]


# ---------------------------------------------------------------------------
# 11. sleeve_metrics populates returns & returns_dt_hours for shadow sleeves
# ---------------------------------------------------------------------------
def test_shadow_sleeve_populates_returns_and_dt_from_ticks(tmp_path: Path) -> None:
    t0 = 20_500 * DAY_MS
    folder = tmp_path / "hl_options_vrp_paper"
    folder.mkdir(parents=True)
    write_json_atomic(folder / "state.json", {"equity_usd": 51_000.0, "starting_capital_usd": 50_000.0})
    pd.DataFrame(
        {
            "tick_ms": [t0, t0 + 3_600_000, t0 + 7_200_000],
            "equity_usd": [50_000.0, 50_500.0, 51_000.0],
        }
    ).to_parquet(folder / "ticks.parquet", index=False)
    sleeves = collect_desk_sleeve_metrics(tmp_path)
    info = sleeves["options_vrp_paper"]
    assert len(info["returns"]) == 2
    assert len(info["returns_dt_hours"]) == 2
    assert info["returns"][0] == pytest.approx(0.01)
    assert info["returns_dt_hours"] == pytest.approx([1.0, 1.0])


# ---------------------------------------------------------------------------
# 12. fund_valuation: overlay deficit debits reserve & NAV guard runs before CTA mutation
# ---------------------------------------------------------------------------
def test_fund_valuation_overlay_deficit_debits_reserve(tmp_path: Path) -> None:
    cfg = AutopilotConfig(max_tick_nav_jump_pct=50.0, enable_yield_bearing_margin_collateral=False)
    ts_ms = 20_500 * DAY_MS + 3_600_000
    sleeve = XS[0]
    sleeves = {
        RESERVE: {"active": True, "apr_pct": 0.0},
        "hlp_savings_reserve": {"active": True, "apr_pct": 0.0},
        "crisis_cta": {"active": False},
        sleeve: {"active": True, "equity_usd": 90_000.0, "deployed_frac": 0.5, "cum_idle_yield_usd": 0.0},
    }
    state = {
        "sleeve_allocations_usd": {RESERVE: 100_000.0, sleeve: 0.0},
        "last_sleeve_equities": {sleeve: 100_000.0},
        "last_sleeve_deployed_fracs": {sleeve: 0.5},
        "last_sleeve_idle_yield_usd": {sleeve: 0.0},
        "portable_alpha_overlay_usd": {sleeve: 20_000.0},
    }
    ctx = SimpleNamespace(
        cfg=cfg,
        ts_ms=ts_ms,
        prev_ms=ts_ms - 3_600_000,
        state=state,
        sleeves=sleeves, frozen_books={}, unfrozen_hours={},
        accrual_hours=1.0,
        prev_gross=100_000.0,
        prev_net=100_000.0,
        pause_reserve_accrual=False,
        risk_policy=None,
        previous_budget={},
        data_root=tmp_path,
        reserve_blocked=False,
        cb_halted=False,
    )
    cta = SimpleNamespace(
        cta_cost_ret=0.0,
        cta_net_ret=0.0,
        cta_reduce_only=False,
        cta_turnover_cost_ret=0.0,
        cta_state={},
        signed_prev_w={},
        cta_idle_share_live=1.0,
        tier0_apr_cta=0.0,
        cta_alloc_prev=0.0,
        cta_tick_ret=0.0,
        cta_funding_ret=0.0,
        cta_collateral_yield_ret=0.0,
        cta_snap={"weights": {}},
        cta_prev_ref={},
        cta_regime_active=False,
        cta_hist_rets=[],
        cta_hist_dts=[],
    )
    model = SimpleNamespace(target_weights={RESERVE: 1.0, sleeve: 0.0}, eff_cfg=cfg)
    market = SimpleNamespace(xs_exposures={})
    book = _mark_portfolio(market, ctx, cta, model)  # type: ignore[arg-type]
    # Overlay dropped 10% on $20k -> -$2,000 deficit must come out of Tier-0 reserve ($98,000 left).
    assert not book.nav_guard_triggered
    assert book.alloc_usd[sleeve] == pytest.approx(0.0)
    assert book.alloc_usd[RESERVE] == pytest.approx(98_000.0)
    assert sum(book.alloc_usd.values()) == pytest.approx(98_000.0)


def test_fund_valuation_nav_guard_does_not_mutate_cta_on_clamped_spike(tmp_path: Path) -> None:
    cfg = AutopilotConfig(max_tick_nav_jump_pct=5.0, enable_yield_bearing_margin_collateral=False)
    ts_ms = 20_500 * DAY_MS + 3_600_000
    sleeve = XS[0]
    sleeves = {
        RESERVE: {"active": True, "apr_pct": 0.0},
        "crisis_cta": {"active": True},
        sleeve: {"active": True, "equity_usd": 80_000.0, "deployed_frac": 0.5, "cum_idle_yield_usd": 0.0},
    }
    state = {
        "sleeve_allocations_usd": {RESERVE: 40_000.0, "crisis_cta": 10_000.0, sleeve: 50_000.0},
        "last_sleeve_equities": {sleeve: 100_000.0},
    }
    policy = PaperRiskPolicy(freeze_loss=0.01, defensive_loss=0.02, defensive_drawdown=0.03)
    ctx = SimpleNamespace(
        cfg=cfg,
        ts_ms=ts_ms,
        prev_ms=ts_ms - 3_600_000,
        state=state,
        sleeves=sleeves,
        accrual_hours=1.0,
        prev_gross=100_000.0,
        prev_net=100_000.0,
        pause_reserve_accrual=False,
        risk_policy=policy,
        previous_budget={"day": ts_ms // DAY_MS, "day_open_usd": 100_000.0, "peak_usd": 100_000.0, "mode": "normal"},
        data_root=tmp_path,
        reserve_blocked=False,
        cb_halted=False,
    )
    cta_snap = {"weights": {"BTC": 0.5}, "target_turnover_frac": 0.5}
    cta = SimpleNamespace(
        cta_cost_ret=0.0,
        cta_net_ret=0.0,
        cta_reduce_only=False,
        cta_turnover_cost_ret=0.0,
        cta_state={},
        signed_prev_w={"BTC": 0.0},
        cta_idle_share_live=1.0,
        tier0_apr_cta=0.0,
        cta_alloc_prev=10_000.0,
        cta_tick_ret=0.0,
        cta_funding_ret=0.0,
        cta_collateral_yield_ret=0.0,
        cta_snap=cta_snap,
        cta_prev_ref={"BTC": 0.0},
        cta_regime_active=True,
        cta_hist_rets=[],
        cta_hist_dts=[],
    )
    model = SimpleNamespace(target_weights={RESERVE: 0.4, "crisis_cta": 0.1, sleeve: 0.5}, eff_cfg=cfg)
    market = SimpleNamespace(xs_exposures={})
    book = _mark_portfolio(market, ctx, cta, model)  # type: ignore[arg-type]
    assert book.nav_guard_triggered is True
    assert book.cta_reduce_only is False
    assert cta_snap["weights"] == {"BTC": 0.5}
    assert sleeves["crisis_cta"]["active"] is True


# ---------------------------------------------------------------------------
# 13. execution_targets exempts promoted_alpha_pool_paper on cap breach
# ---------------------------------------------------------------------------
def test_execution_targets_exempts_promoted_pool_cap_breach() -> None:
    cfg = AutopilotConfig(max_rebalance_step_weight=0.05)
    ctx = SimpleNamespace(
        cfg=cfg,
        cb_halted=False,
        sleeves={"promoted_alpha_pool_paper": {"trailing_dd_pct": 0.0}},
        ts_ms=20_500 * DAY_MS,
    )
    book = SimpleNamespace(is_initial=False)
    holdings = SimpleNamespace(
        internal_hlp_share=0.0,
        hlp_lockup_active=False,
        locked_hlp_weight=0.0,
        cta_active_now=False,
        cta_cap_breach=False,
        gross_before_rebal=100_000.0,
        hlp_tranches=[],
    )
    breaches = SimpleNamespace(
        soft_cap_breach=False,
        hard_breach=True,
        reserve_floor_breach=False,
        hlp_cap_breach=False,
        promoted_pool_cap_breach=True,
        xs_cluster_cap_breach=False,
        cusum_quarantine_breach=False,
        quarantined_sleeves_set=set(),
        readiness_zero_cap_breach=False,
        zero_cap_breach_sleeves=set(),
        yield_stack_cap_breach=False,
    )
    actual_w = {RESERVE: 0.70, "promoted_alpha_pool_paper": 0.30}
    target_w = {RESERVE: 0.90, "promoted_alpha_pool_paper": 0.10}
    limits = SimpleNamespace(actual_weights=actual_w, budget=None, budget_breach=False, held=actual_w, clip=lambda w: w)
    allocation = SimpleNamespace(
        book=book,
        holdings=holdings,
        breaches=breaches,
        limits=limits,
        model=SimpleNamespace(eff_cfg=cfg, target_weights=target_w),
    )
    rotation = SimpleNamespace(
        plan=SimpleNamespace(planned_exec_weights=target_w, planned_dust_unwinds=[], eff_dust_unwind_threshold=0.0),
        decision=SimpleNamespace(normal_rebal_due=False, derisk_blocked_payback_only=False),
        bands=SimpleNamespace(exec_target_weights=target_w),
    )
    out = _execution_targets(ctx, allocation, rotation)  # type: ignore[arg-type]
    # Step clamp is 0.05, so without exemption 0.30 -> 0.25; with exemption full breach cut 0.30 -> 0.10 runs.
    assert out.eff_target_weights["promoted_alpha_pool_paper"] == pytest.approx(0.10)
