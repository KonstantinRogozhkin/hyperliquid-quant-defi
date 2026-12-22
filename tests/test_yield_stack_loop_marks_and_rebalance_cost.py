"""PT loop lots are marked from their own parts, and rebalance fees are charged on traded notional.

Prod, 2026-12-21: loops opened as ``Loop 2x`` kept a 17.05% stack APR for days because the quotes had moved to
``Loop 2.5x`` (and sUSDx was blocked), and unwinding a 35% NAV XS book cost the fund $3.07.
"""

from __future__ import annotations

from dataclasses import asdict, replace

import pytest

from hl_quant.autopilot.config import AutopilotConfig
from hl_quant.autopilot.rebalance_costs import RebalanceCosts
from hl_quant.portfolio.pt_loop import build_pendle_pt_loop_row_kwargs
from hl_quant.portfolio.yield_stack_mix import (
    InstrumentQuote,
    YieldStackMix,
    YieldStackSwitchPolicy,
    mark_only_quotes,
    parse_instrument_quote,
    pt_loop_apr_pct,
    resolve_held_mix,
    split_pt_loop,
)

H_MS = 3_600_000
T0 = 1_797_892_804_676
PT = "Pendle PT-sUSDx (Ethereum)"
MATURITY = T0 + 93 * 86_400_000
LEGACY_LOT = {
    "instrument": "Pendle PT-sUSDx Loop 2x (Ethereum)", "fixed": True, "chain": "Ethereum",
    "maturity_ms": MATURITY, "entry_apr_pct": 19.8, "mark_apr_pct": 19.8,
}


def _loop_row(*, fluid_supply_apy: float, implied: float = 13.27) -> dict:
    row = build_pendle_pt_loop_row_kwargs(
        pt_sym="PT-sUSDx", pt_chain="Ethereum", pt_group="axis", pt_days=93.0, pt_liq=2_300_000.0,
        pt_implied=implied, pt_drag=0.4, hyperlend_usdc_apy_pct=5.0, morpho_feusd_apy_pct=5.0,
        hyperlend_usdc_utilization_pct=80.0, hlp_apr_pct=8.0, eth_fluid_lite_usdc_apy_pct=fluid_supply_apy,
        verified_borrow_apr_pct=fluid_supply_apy / 0.85,
        verified_borrow_available_usd=500_000.0,
    )
    assert row is not None
    return row


def _quotes(*, fluid_supply_apy: float = 8.381, implied: float = 13.27) -> dict[str, InstrumentQuote]:
    plain = {"name": "Pendle PT-sUSDx (Ethereum, 93d)", "rate_type": "Fixed (Pendle PT)",
             "net_deposit_apr_pct": round(implied - 0.4, 2), "chain": "Ethereum", "allocatable": True}
    loop = _loop_row(fluid_supply_apy=fluid_supply_apy, implied=implied)
    quotes = [parse_instrument_quote(plain, "axis"), parse_instrument_quote(loop, "axis")]
    return {q.instrument_id: q for q in quotes}


def _step(lot: dict, quotes: dict[str, InstrumentQuote], *, hour: int = 1, aprs: dict | None = None) -> YieldStackMix:
    return resolve_held_mix(
        target_fractions={"axis": 1.0}, target_apr_pct=12.87, protocol_aprs=aprs or {"axis": 12.87},
        tier0_apr_pct=7.0, protocol_cap=lambda _p: 1.0, alloc_weight=0.15, alloc_usd=40_000.0,
        held_fractions={"axis": 1.0}, policy=YieldStackSwitchPolicy(), quotes=quotes, held_lots={"axis": lot},
        now_ms=T0 + hour * H_MS, prev_ms=T0 + (hour - 1) * H_MS, accrual_hours=1.0,
    )


def test_blocked_loop_quote_only_marks_and_is_never_bought() -> None:
    row = _loop_row(fluid_supply_apy=8.381)
    assert row["allocatable"] is False and row["borrow_apr_pct"] == pytest.approx(9.86)
    (quote,) = mark_only_quotes([row, {"name": "Benchmark: HLP", "allocatable": False}, "junk"])
    assert quote.tradable is False and quote.fixed is True and quote.borrow_apr_pct == pytest.approx(9.86)
    # The mix sees an empty lot: it must open the plain PT although the blocked loop quotes more.
    mix = resolve_held_mix(
        target_fractions={"axis": 1.0}, target_apr_pct=12.87, protocol_aprs={"axis": 12.87}, tier0_apr_pct=7.0,
        protocol_cap=lambda _p: 1.0, alloc_weight=0.15, alloc_usd=40_000.0, held_fractions={},
        policy=YieldStackSwitchPolicy(), quotes=_quotes(), now_ms=T0,
    )
    assert mix.lots["axis"]["instrument"] == PT


def test_quote_survives_the_snapshot_round_trip() -> None:
    quote = _quotes()["Pendle PT-sUSDx Loop 2.5x (Ethereum)"]
    assert set(asdict(quote)) == set(InstrumentQuote.__slots__)  # what fund_valuation accepts
    assert split_pt_loop(quote.instrument_id) == (PT, 2.5)
    assert split_pt_loop("Liminal Basis (LIMUSD) Loop 2x (HyperEVM)")[1] == 1.0


def test_lot_at_an_old_leverage_is_marked_at_its_own_leverage_without_a_jump() -> None:
    mix = _step(LEGACY_LOT, _quotes())
    lot = mix.lots["axis"]
    assert mix.reason == "held"
    assert lot["mark_apr_pct"] == pytest.approx(pt_loop_apr_pct(12.87, 9.86, 2.0), abs=1e-3)
    assert mix.apr_pct == pytest.approx(15.48, abs=0.01)  # not the frozen 19.8
    assert lot["entry_apr_pct"] == 19.8
    # One hour of carry, no catch-up gain or loss for the wrong mark.
    assert mix.period_return * 40_000.0 == pytest.approx(0.67, abs=0.05)


def test_dearer_borrow_costs_money_and_never_books_a_gain() -> None:
    first = _step(LEGACY_LOT, _quotes())
    dear = _quotes(fluid_supply_apy=12.0)
    second = _step(first.lots["axis"], dear, hour=2)
    third = _step(second.lots["axis"], dear, hour=3)
    assert second.period_return == pytest.approx(first.period_return, rel=1e-3)  # the past hour's loan rate
    assert 0.0 < third.period_return < second.period_return
    assert third.apr_pct < first.apr_pct


def test_pt_yield_move_is_marked_with_leverage() -> None:
    flat = _step(LEGACY_LOT, _quotes()).lots["axis"]
    up = _step(flat, _quotes(implied=14.27), hour=2).period_return
    held = _step(flat, _quotes(), hour=2).period_return
    # One point on a 93-day PT at 2x: about -2 * 0.255 / 1.13 percent.
    assert up - held == pytest.approx(-2.0 * 0.01 * (93 / 365) / 1.1287, rel=0.03)


def test_loop_too_short_to_open_keeps_marking_from_the_plain_pt() -> None:
    lot = _step(LEGACY_LOT, _quotes()).lots["axis"]
    plain_only = {PT: replace(_quotes()[PT], apr_pct=11.0)}
    after = _step(lot, plain_only, hour=2).lots["axis"]
    assert after["pt_yield_pct"] == 11.0 and after["borrow_apr_pct"] == lot["borrow_apr_pct"]
    assert after["mark_apr_pct"] == pytest.approx(pt_loop_apr_pct(11.0, 9.86, 2.0), abs=1e-3)


def test_floating_lot_without_a_quote_earns_no_more_than_the_issuer_pays() -> None:
    lot = {"instrument": "Liminal Basis (LIMUSD) Loop 2x (HyperEVM)", "fixed": False, "chain": "HyperEVM",
           "maturity_ms": None, "entry_apr_pct": 14.0, "mark_apr_pct": 14.0}
    mix = _step(lot, {}, aprs={"axis": 10.0})
    assert mix.lots["axis"]["mark_apr_pct"] == 10.0


def _costs(info: dict) -> RebalanceCosts:
    cfg = AutopilotConfig(use_sleeve_maker_rebalance_costs=True, sweep_all_idle_cash=True, min_rebalance_cost_deployed_frac=0.25)
    return RebalanceCosts(cfg, {"promoted_alpha_pool_paper": info}, 250_000.0)


def test_exit_of_an_xs_book_pays_on_its_gross_notional() -> None:
    pool = "promoted_alpha_pool_paper"
    costs = _costs({"deployed_frac": 0.2947, "leverage": 1.1788})
    act = {pool: 0.3509, "tier0_lending_reserve": 0.6491}
    cost = costs.trading_cost_usd({pool: 0.0, "tier0_lending_reserve": 1.0}, act, 250_616.9)
    assert cost == pytest.approx(250_616.9 * 0.3509 * 1.1788 * 2.5 / 1e4)
    assert cost == pytest.approx(25.9, abs=0.1)
    # The opposite move trades the same notional; reserves add nothing.
    assert costs.trading_cost_usd(act, {pool: 0.0, "tier0_lending_reserve": 1.0}, 250_616.9) == pytest.approx(cost)


def test_flat_book_exits_free_and_enters_at_the_floor() -> None:
    pool = "promoted_alpha_pool_paper"
    costs = _costs({"deployed_frac": 0.0, "leverage": 1.0})
    assert costs.trading_cost_usd({pool: 0.0}, {pool: 0.3}, 100_000.0) == 0.0
    assert costs.trading_cost_usd({pool: 0.3}, {pool: 0.0}, 100_000.0) == pytest.approx(30_000.0 * 0.25 * 2.5 / 1e4)


def test_fully_crossed_rotation_is_free() -> None:
    cfg = AutopilotConfig(use_sleeve_maker_rebalance_costs=False, rebalance_cost_bps=5.0)
    info = {"deployed_frac": 0.4, "leverage": 1.2}
    costs = RebalanceCosts(cfg, {"a": info, "b": info}, 100_000.0)
    tgt, act = {"a": 0.0, "b": 0.2}, {"a": 0.2, "b": 0.0}
    naive = costs.trading_cost_usd(tgt, act, 100_000.0)
    gross = 2 * 20_000.0 * 1.2
    doc = {"gross_flow_notional_usd": gross, "netted_offset_usd": gross, "participating_sleeves": ["a", "b"],
           "estimated_fee_savings_usd": 0.5 * gross * 5 / 1e4, "gross_fee_savings_usd": gross * 5 / 1e4}
    assert naive == pytest.approx(gross * 5 / 1e4)
    assert costs.netting_savings(naive_cost_usd=naive, tgt_w=tgt, act_w=act, netting_doc=doc) == pytest.approx(naive)


def test_before_netting_cost_includes_yield_stack_flow_cost() -> None:
    from hl_quant.autopilot.rebalance_costs import RotationQuote

    cfg = AutopilotConfig(use_sleeve_maker_rebalance_costs=True, yield_stack_rebalance_cost_bps=15.0)
    costs = RebalanceCosts(cfg, {"xs": {"deployed_frac": 0.4, "leverage": 1.2}}, 100_000.0)
    tgt, act = {"hyperevm_yield_stack": 0.4, "xs": 0.1}, {"hyperevm_yield_stack": 0.3, "xs": 0.2}
    ys_cost = costs.yield_stack_flow_cost_usd(tgt, act, 100_000.0)
    naive = costs.trading_cost_usd(tgt, act, 100_000.0)
    netted = naive * 0.5
    quote = RotationQuote(
        flow_netting={},
        est_naive_cost_usd=naive,
        est_flow_netting_savings_usd=netted,
        est_rebal_cost_usd=max(0.0, naive - netted) + ys_cost,
        payback_uncertainty_diag={},
        delta_expected_daily_net_carry_usd=0.0,
        expected_7d_yield_uplift_usd=0.0,
        rebalance_payback_days_est=None,
        rebal_payback_ok=True,
        policy_floor_cold_start_payback_override=False,
        point_delta_expected_daily_net_carry_usd=0.0,
        eff_deadband_pct=5.0,
        eff_deadband_triggered=False,
        eff_rebal_cooldown_ok=True,
        est_yield_stack_cost_usd=ys_cost,
    )
    assert ys_cost == pytest.approx(15.0)
    assert quote.est_naive_cost_usd + quote.est_yield_stack_cost_usd >= quote.est_rebal_cost_usd


def test_blocked_pt_loop_holds_above_unlevered_spread_and_exits_below() -> None:
    from hl_quant.portfolio.yield_stack_mix import YieldStackSwitchPolicy, loop_depeg_scenarios, resolve_held_mix

    # 1. Spread = +2.37% >= 1.0% -> hold blocked loop without churn
    held_lot = {
        "instrument": LEGACY_LOT["instrument"],
        "fixed": True,
        "chain": "Ethereum",
        "maturity_ms": T0 + 90 * 86_400_000,
        "entry_apr_pct": 19.8,
        "mark_apr_pct": 14.99,
        "pt_yield_pct": 12.62,
        "borrow_apr_pct": 9.85,
    }
    blocked_q = _quotes(fluid_supply_apy=8.381, implied=13.02)
    mix_hold = resolve_held_mix(
        target_fractions={"axis": 1.0},
        target_apr_pct=12.62,
        protocol_aprs={"axis": 12.62},
        tier0_apr_pct=7.0,
        protocol_cap=lambda _p: 1.0,
        alloc_weight=0.40,
        alloc_usd=100_000.0,
        held_fractions={"axis": 1.0},
        policy=YieldStackSwitchPolicy(blocked_loop_min_spread_over_unlevered_pct=1.0),
        quotes=blocked_q,
        held_lots={"axis": dict(held_lot)},
        now_ms=T0 + H_MS,
        prev_ms=T0,
        accrual_hours=1.0,
    )
    assert mix_hold.reason == "held"
    assert mix_hold.switched is False

    # 2. Borrow spikes -> net loop APR < unlevered (12.62%) + 1.0% = 13.62% -> forced exit
    spike_q = _quotes(fluid_supply_apy=11.0, implied=13.02)
    mix_exit = resolve_held_mix(
        target_fractions={"axis": 0.0},
        target_apr_pct=7.0,
        protocol_aprs={"axis": 12.62},
        tier0_apr_pct=7.0,
        protocol_cap=lambda _p: 1.0,
        alloc_weight=0.40,
        alloc_usd=100_000.0,
        held_fractions={"axis": 1.0},
        policy=YieldStackSwitchPolicy(blocked_loop_min_spread_over_unlevered_pct=1.0),
        quotes=spike_q,
        held_lots={"axis": dict(held_lot)},
        now_ms=T0 + H_MS,
        prev_ms=T0,
        accrual_hours=1.0,
    )
    assert mix_exit.reason == "forced_blocked_loop(axis)"
    assert mix_exit.switched is True

    # 3. Stress scenarios for held 2x loop
    scs = loop_depeg_scenarios(
        {"axis": 0.5, "liminal": 0.5},
        {"axis": held_lot, "liminal": {"instrument": "Liminal Basis (LIMUSD, Unlevered)"}},
        100_000.0,
    )
    assert [s["scenario"] for s in scs] == ["pt_loop_depeg_neg5", "pt_loop_depeg_neg10"]
    assert scs[0]["loop_equity_usd"] == pytest.approx(50_000.0)
    assert scs[0]["loop_collateral_usd"] == pytest.approx(100_000.0)
    assert scs[0]["portfolio_pnl_usd"] == pytest.approx(-5_000.0)
    assert scs[1]["portfolio_pnl_usd"] == pytest.approx(-10_000.0)
    assert scs[0]["largest_issuer"] == "axis"


def test_forced_blocked_loop_exits_only_breached_issuer_and_stress_counts_limusd_loop() -> None:
    from hl_quant.portfolio.yield_stack_mix import (
        YieldStackSwitchPolicy,
        instrument_leverage,
        loop_depeg_scenarios,
        resolve_held_mix,
    )

    axis_lot = {
        "instrument": LEGACY_LOT["instrument"],
        "fixed": True,
        "chain": "Ethereum",
        "maturity_ms": T0 + 90 * 86_400_000,
        "entry_apr_pct": 19.8,
        "mark_apr_pct": 14.99,
        "pt_yield_pct": 12.62,
        "borrow_apr_pct": 9.85,
    }
    tori_lot = {
        "instrument": "Pendle PT-strUSD Loop 2x (Monad)",
        "fixed": True,
        "chain": "Monad",
        "maturity_ms": T0 + 40 * 86_400_000,
        "entry_apr_pct": 16.0,
        "mark_apr_pct": 15.5,
        "pt_yield_pct": 11.0,
        "borrow_apr_pct": 6.5,
    }
    # Only axis breaches (borrow spikes); tori is healthy and MUST stay untouched.
    spike_q = _quotes(fluid_supply_apy=11.0, implied=13.02)
    mix = resolve_held_mix(
        target_fractions={"tori": 0.5, "liminal": 0.5},
        target_apr_pct=13.0,
        protocol_aprs={"axis": 12.62, "tori": 15.5, "liminal": 10.1},
        tier0_apr_pct=7.0,
        protocol_cap=lambda _p: 1.0,
        alloc_weight=0.40,
        alloc_usd=100_000.0,
        held_fractions={"axis": 0.4, "tori": 0.6},
        policy=YieldStackSwitchPolicy(blocked_loop_min_spread_over_unlevered_pct=1.0),
        quotes=spike_q,
        held_lots={"axis": dict(axis_lot), "tori": dict(tori_lot)},
        now_ms=T0 + H_MS,
        prev_ms=T0,
        accrual_hours=1.0,
    )
    assert mix.reason == "forced_blocked_loop(axis)"
    assert mix.switched is True
    assert "axis" not in mix.fractions
    assert "tori" in mix.fractions
    assert mix.lots["tori"]["instrument"] == tori_lot["instrument"]
    # Exit cost covers ONLY axis (0.4 * $100k * 25 bps = $100), not tori!
    assert mix.switch_cost_usd == pytest.approx(100.0, abs=0.5)

    # Non-PT LIMUSD Loop 2x is now recognized by instrument_leverage and loop_depeg_scenarios.
    limusd_name = "Liminal Basis (LIMUSD) Loop 2x (HyperEVM)"
    assert instrument_leverage(limusd_name) == 2.0
    scs = loop_depeg_scenarios(
        {"liminal": 0.5},
        {"liminal": {"instrument": limusd_name}},
        100_000.0,
    )
    assert [s["scenario"] for s in scs] == ["pt_loop_depeg_neg5", "pt_loop_depeg_neg10"]
    assert scs[0]["loop_collateral_usd"] == pytest.approx(100_000.0)
    assert scs[0]["portfolio_pnl_usd"] == pytest.approx(-5_000.0)
