"""Yield Stack accrual on the protocol mix it actually holds, with switching and entry/exit costs.

Before this, the stack was re-optimized across issuers every hour at zero cost and counted as a free
reserve at rebalance, so its paper APR was an upper bound no real book could earn.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from hl_quant import hl_autopilot as ap
from hl_quant.autopilot.rebalance_costs import RebalanceCosts
from hl_quant.portfolio.yield_stack_mix import (
    InstrumentQuote,
    PtMark,
    YieldStackMix,
    YieldStackSwitchPolicy,
    parse_instrument_quote,
    pt_loop_apr_pct,
    pt_price,
    resolve_held_mix,
    series_mark,
    target_mix,
)
from tests.test_audit_dec24_allocator import DAY_MS, T0, _lot, _mix
from tests.test_pt_costs_and_cash_entry import LIMUSD, SUSDX, _quote

T0_INFO = {
    "apr_pct": 7.0,
    "yield_stack_protocol_aprs": {"axis": 12.0, "tori": 10.0, "liminal": 11.0},
}
HELD = {"axis": 0.375, "tori": 0.3125, "liminal": 0.3125}


def _cfg(**kw: object) -> ap.AutopilotConfig:
    base: dict[str, object] = {
        "max_yield_stack_weight": 0.40,
        "max_single_protocol_yield_stack_weight": 0.15,
        "yield_stack_min_apr_pct": 5.8,
        "hold_yield_stack_mix": True,
        "yield_stack_switch_cost_bps": 15.0,
        "yield_stack_switch_payback_days": 14.0,
    }
    base.update(kw)
    return ap.AutopilotConfig(**base)  # type: ignore[arg-type]


def resolve_yield_stack_mix(
    cfg: ap.AutopilotConfig,
    t0_info: dict,
    *,
    alloc_weight: float,
    alloc_usd: float,
    held_fractions: dict[str, float],
) -> YieldStackMix:
    """The Autopilot's call (autopilot/fund_valuation.py) with the target from its own allocator."""
    apr, weights = ap._compute_yield_stack_blended_apr(cfg, t0_info, alloc_weight)
    frac = {p: w / alloc_weight for p, w in weights.items()}
    if not cfg.hold_yield_stack_mix:
        return target_mix(apr, frac, "disabled")
    single_cap = min(cfg.max_yield_stack_weight, cfg.max_single_protocol_yield_stack_weight)
    return resolve_held_mix(
        target_fractions=frac,
        target_apr_pct=apr,
        protocol_aprs=t0_info["yield_stack_protocol_aprs"],
        tier0_apr_pct=t0_info["apr_pct"],
        protocol_cap=lambda p: ap._protocol_cap(p, single_cap),
        alloc_weight=alloc_weight,
        alloc_usd=alloc_usd,
        held_fractions=held_fractions,
        policy=YieldStackSwitchPolicy(
            cost_bps=cfg.yield_stack_switch_cost_bps,
            payback_days=cfg.yield_stack_switch_payback_days,
            cap_tolerance=cfg.yield_stack_cap_tolerance,
        ),
    )


def test_disabled_keeps_legacy_target_mix_at_zero_cost() -> None:
    mix = resolve_yield_stack_mix(
        _cfg(hold_yield_stack_mix=False), T0_INFO, alloc_weight=0.40, alloc_usd=40_000.0, held_fractions=HELD
    )
    apr, weights = ap._compute_yield_stack_blended_apr(_cfg(), T0_INFO, 0.40)
    assert mix.reason == "disabled"
    assert mix.apr_pct == apr
    assert mix.switch_cost_usd == 0.0
    assert mix.fractions == pytest.approx({p: w / 0.40 for p, w in weights.items()})


def test_first_tick_adopts_target_without_charge() -> None:
    mix = resolve_yield_stack_mix(_cfg(), T0_INFO, alloc_weight=0.40, alloc_usd=40_000.0, held_fractions={})
    assert mix.reason == "initial"
    assert mix.switch_cost_usd == 0.0
    assert mix.fractions == mix.target_fractions


def test_small_uplift_keeps_held_mix_and_accrues_its_own_apr() -> None:
    mix = resolve_yield_stack_mix(_cfg(), T0_INFO, alloc_weight=0.40, alloc_usd=40_000.0, held_fractions=HELD)
    assert mix.reason == "held"
    assert mix.switched is False
    assert mix.switch_cost_usd == 0.0
    assert mix.fractions == HELD
    assert mix.apr_pct == pytest.approx(0.375 * 12.0 + 0.3125 * 10.0 + 0.3125 * 11.0)
    # The target is better, but not by enough to repay ~$5 of switching within 14 days.
    assert mix.target_apr_pct > mix.apr_pct


def test_switch_when_uplift_repays_cost_within_payback_window() -> None:
    held = {"tori": 0.25}  # 10% tori plus 75% of the stack idle at Tier-0: far below the 11.1% target
    mix = resolve_yield_stack_mix(_cfg(), T0_INFO, alloc_weight=0.40, alloc_usd=40_000.0, held_fractions=held)
    assert mix.reason == "switch_payback"
    assert mix.switched is True
    assert mix.fractions == mix.target_fractions
    turnover = sum(abs(mix.target_fractions.get(p, 0.0) - held.get(p, 0.0)) for p in {"axis", "tori", "liminal"})
    assert mix.switch_cost_usd == pytest.approx(40_000.0 * turnover * 15.0 / 1e4)


def test_held_protocol_missing_from_snapshot_sells_only_that_issuer() -> None:
    t0 = {"apr_pct": 7.0, "yield_stack_protocol_aprs": {"axis": 12.0, "tori": 10.0}}
    mix = resolve_yield_stack_mix(_cfg(), t0, alloc_weight=0.40, alloc_usd=40_000.0, held_fractions=HELD)
    assert mix.reason == "forced_missing(liminal)"
    assert "liminal" not in mix.fractions
    # Only liminal is sold; its share waits in Tier-0 until moving to the target pays.
    assert mix.fractions == pytest.approx({"axis": 0.375, "tori": 0.3125})
    assert mix.switch_cost_usd == pytest.approx(40_000.0 * 0.3125 * 15.0 / 1e4)
    assert mix.apr_pct == pytest.approx(0.375 * 12.0 + 0.3125 * 10.0 + 0.3125 * 7.0)


def test_issuer_cap_breach_forces_switch_only_beyond_tolerance() -> None:
    # Stack weight drifted to 0.405: axis 0.375 * 0.405 = 0.1519 NAV, inside 0.15 * 1.05.
    drift = resolve_yield_stack_mix(_cfg(), T0_INFO, alloc_weight=0.405, alloc_usd=40_500.0, held_fractions=HELD)
    assert not drift.reason.startswith("forced")
    # Stack grown to 0.45 (cap 0.45 here): axis 0.375 * 0.45 = 0.169 NAV breaches the 15% issuer cap.
    grown = resolve_yield_stack_mix(
        _cfg(max_yield_stack_weight=0.45), T0_INFO, alloc_weight=0.45, alloc_usd=45_000.0, held_fractions=HELD
    )
    assert grown.reason.startswith("forced_cap(")
    assert "axis" in grown.reason
    assert all(f * 0.45 <= 0.15 + 1e-6 for f in grown.fractions.values())


def test_rebalance_charges_yield_stack_leg_only_when_configured() -> None:
    tgt = {"hyperevm_yield_stack": 0.45, "tier0_lending_reserve": 0.55}
    act = {"hyperevm_yield_stack": 0.50, "tier0_lending_reserve": 0.50}
    legacy = RebalanceCosts(ap.AutopilotConfig(yield_stack_rebalance_cost_bps=0.0), {}, 250_000.0)
    assert legacy.yield_stack_flow_cost_usd(tgt, act, 250_000.0) == 0.0
    priced = RebalanceCosts(ap.AutopilotConfig(), {}, 250_000.0)
    assert priced.yield_stack_flow_cost_usd(tgt, act, 250_000.0) == pytest.approx(12_500.0 * 15.0 / 1e4)


def _write_json(path: Path, doc: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc), encoding="utf-8")


def _seed_fund(data_root: Path, t_now: int, *, with_liminal: bool) -> Path:
    strategies = [
        {"name": "Axis sUSDx", "rate_type": "Floating", "net_deposit_apr_pct": 12.0, "liq_buffer_pct": 100.0, "allocatable": True, "issuer_group": "axis"},
        {"name": "Tori strUSD", "rate_type": "Floating", "net_deposit_apr_pct": 10.0, "liq_buffer_pct": 100.0, "allocatable": True, "issuer_group": "tori"},
    ]
    if with_liminal:
        strategies.append(
            {"name": "Liminal Basis", "rate_type": "Floating", "net_deposit_apr_pct": 11.0, "liq_buffer_pct": 100.0, "allocatable": True, "issuer_group": "liminal"}
        )
    _write_json(
        data_root / "hl_hyperevm_yield_stack" / "snapshot.json",
        {
            "peg_healthy": True,
            "inputs": {"morpho_feusd_apy_pct": 7.0, "morpho_feusd_tvl_usd": 10e6, "hlp_apr_pct": 3.0},
            "strategies": strategies,
        },
    )
    state_dir = data_root / "hl_autopilot"
    _write_json(
        state_dir / "state.json",
        {
            "starting_capital_usd": 100_000.0,
            "gross_equity_usd": 100_000.0,
            "net_equity_usd": 100_000.0,
            "pre_perf_net_equity_usd": 100_000.0,
            "hwm_net_share_price": 1.0,
            "last_tick_ms": t_now - 3_600_000,
            "last_rebalance_ms": t_now - 3_600_000,
            "rebalances_count": 1,
            "hlp_tranches": [],
            "sleeve_allocations_usd": {"hyperevm_yield_stack": 40_000.0, "tier0_lending_reserve": 60_000.0},
            "actual_weights": {"hyperevm_yield_stack": 0.40, "tier0_lending_reserve": 0.60},
            "target_weights": {"hyperevm_yield_stack": 0.40, "tier0_lending_reserve": 0.60},
            "yield_stack_held_mix": HELD,
            "cta_state": {},
        },
    )
    return state_dir


def _run(data_root: Path, state_dir: Path, t_now: int) -> dict:
    cfg = _cfg(
        rebalance_deadband_pct=50.0,
        rebalance_l1_deadband_pct=90.0,
        min_rebalance_interval_hours=48.0,
        min_tick_spacing_min=0.0,
        max_tier0_reserve_weight=1.0,
    )
    return ap.run_autopilot_tick(data_root=data_root, state_dir=state_dir, cfg=cfg, now_ms=t_now, daily_closes={})["state"]


def test_tick_accrues_on_held_mix_and_persists_it(tmp_path: Path) -> None:
    t_now = 1_796_650_000_000
    data_root = tmp_path / "paper"
    st = _run(data_root, _seed_fund(data_root, t_now, with_liminal=True), t_now)

    diag = st["risk_telemetry"]["yield_stack_mix"]
    assert diag["reason"] == "held"
    # Weights drift with each lot's own return (axis 12% grows faster than tori 10%).
    assert st["yield_stack_held_mix"] == pytest.approx(HELD, abs=1e-5)
    assert st["yield_stack_held_mix"]["axis"] > HELD["axis"]
    assert st["yield_stack_held_lots"]["axis"]["instrument"] == "Axis sUSDx"
    assert st["cum_yield_stack_switch_cost_usd"] == 0.0
    held_apr = 0.375 * 12.0 + 0.3125 * 10.0 + 0.3125 * 11.0
    assert st["yield_stack_apr_pct"] == round(held_apr, 2)
    # DefiLlama's yields are compounded over a year, so an hour earns a little less than 1/8760 of them.
    hour = sum(f * ((1.0 + apy / 100.0) ** (1.0 / 8760.0) - 1.0) for f, apy in ((0.375, 12.0), (0.3125, 10.0), (0.3125, 11.0)))
    assert st["sleeve_cum_pnl_usd"]["hyperevm_yield_stack"] == pytest.approx(40_000.0 * hour, abs=1e-3)


def test_tick_pays_forced_switch_out_of_the_stack(tmp_path: Path) -> None:
    t_now = 1_796_650_000_000
    data_root = tmp_path / "paper"
    st = _run(data_root, _seed_fund(data_root, t_now, with_liminal=False), t_now)

    diag = st["risk_telemetry"]["yield_stack_mix"]
    assert diag["reason"] == "forced_missing(liminal)"
    cost = diag["switch_cost_usd"]
    # liminal's lot predates instrument tracking and its quote is gone, so its exit is priced at the
    # unknown-instrument 15 bps. The other lots do not move.
    assert cost == pytest.approx(40_000.0 * 0.3125 * 15.0 / 1e4, rel=1e-3)
    assert st["cum_yield_stack_switch_cost_usd"] == pytest.approx(cost)
    assert "liminal" not in st["yield_stack_held_mix"]
    accrual = 40_000.0 * diag["period_return_pct"] / 100.0
    assert st["sleeve_cum_pnl_usd"]["hyperevm_yield_stack"] == pytest.approx(accrual - cost, abs=1e-3)


def test_no_issuer_above_tier0_keeps_held_mix_until_exit_pays() -> None:
    t0 = {"apr_pct": 7.0, "yield_stack_protocol_aprs": {"axis": 6.9, "tori": 6.5, "liminal": 6.8}}
    mix = resolve_yield_stack_mix(_cfg(), t0, alloc_weight=0.40, alloc_usd=40_000.0, held_fractions=HELD)
    assert mix.target_fractions == {}
    # Exiting everything costs $60 for ~$0.25/day of uplift: stay and earn the held mix's own rate.
    assert mix.reason == "held"
    assert mix.apr_pct == pytest.approx(0.375 * 6.9 + 0.3125 * 6.5 + 0.3125 * 6.8, abs=1e-4)


# --- Pendle PT lots: locked rate, mark-to-market, redemption at maturity ---------------------------------

H_MS = 3_600_000
PT_ROW = {"name": "Pendle PT-sUSDx (Ethereum, 30d)", "rate_type": "Fixed (Pendle PT)", "net_deposit_apr_pct": 12.0, "chain": "Ethereum"}


def test_parse_instrument_quote_keeps_one_identity_for_a_pt_as_maturity_nears() -> None:
    q30 = parse_instrument_quote(PT_ROW, "axis")
    q29 = parse_instrument_quote({**PT_ROW, "name": "Pendle PT-sUSDx (Ethereum, 29d)"}, "axis")
    assert q30.instrument_id == q29.instrument_id == "Pendle PT-sUSDx (Ethereum)"
    assert q30.fixed is True and q30.days_to_maturity == 30.0
    hedged = parse_instrument_quote(
        {"name": "Pendle PT-kHYPE (96d) + Short HYPE Perp", "rate_type": "Fixed (Pendle PT)", "net_deposit_apr_pct": 6.8}, "kinetiq"
    )
    assert hedged.fixed is False
    floating = parse_instrument_quote({"name": "Axis sUSDx", "rate_type": "Floating", "net_deposit_apr_pct": 11.6}, "axis")
    assert floating.fixed is False and floating.days_to_maturity is None


def test_leg_cost_depends_on_instrument_type_and_chain() -> None:
    pol = YieldStackSwitchPolicy()
    assert pol.leg_cost_bps({"instrument": "Liminal", "fixed": False, "chain": "HyperEVM"}) == 5.0
    assert pol.leg_cost_bps({"instrument": "Axis sUSDx", "fixed": False, "chain": "Ethereum"}) == 15.0
    assert pol.leg_cost_bps({"instrument": "PT", "fixed": True, "chain": "Ethereum"}) == 25.0
    assert pol.leg_cost_bps({"instrument": "PT", "fixed": True, "chain": "HyperEVM"}) == 15.0
    assert pol.leg_cost_bps({"instrument": "", "fixed": False}) == 15.0
    assert pol.leg_cost_bps(None) == 15.0


def _pt_step(held: dict, lots: dict, market_apr: float, now_ms: int, prev_ms: int) -> YieldStackMix:
    quote = InstrumentQuote("Pendle PT-sUSDx (Ethereum)", "axis", market_apr, True, "Ethereum", 30.0)
    return resolve_held_mix(
        target_fractions={"axis": 1.0},
        target_apr_pct=market_apr,
        protocol_aprs={"axis": market_apr},
        tier0_apr_pct=7.0,
        protocol_cap=lambda p: 1.0,
        alloc_weight=0.15,
        alloc_usd=37_500.0,
        held_fractions=held,
        policy=YieldStackSwitchPolicy(),
        quotes={quote.instrument_id: quote},
        held_lots=lots,
        now_ms=now_ms,
        prev_ms=prev_ms,
        accrual_hours=(now_ms - prev_ms) / H_MS,
    )


def test_pt_held_to_maturity_earns_the_locked_rate_whatever_the_market_does() -> None:
    t0 = 1_797_000_000_000
    maturity = t0 + 30 * 86_400_000
    lots = {"axis": {"instrument": "Pendle PT-sUSDx (Ethereum)", "fixed": True, "chain": "Ethereum",
                     "maturity_ms": maturity, "entry_apr_pct": 12.0, "mark_apr_pct": 12.0}}
    held = {"axis": 1.0}
    growth = 1.0
    path = [12.0, 14.0, 9.0, 16.0, 11.0]
    prev = t0
    for i in range(1, 31):
        now = t0 + i * 86_400_000
        mix = _pt_step(held, lots, path[i % len(path)], now, prev)
        growth *= 1.0 + mix.period_return
        held, lots, prev = mix.fractions, mix.lots, now
    assert growth == pytest.approx(1.12 ** (30.0 / 365.0), rel=1e-9)
    assert mix.matured == ("axis",)
    assert "axis" not in mix.lots or mix.lots["axis"]["maturity_ms"] != maturity  # redeemed, not still held


def test_pt_mark_to_market_on_a_yield_move() -> None:
    t0 = 1_797_000_000_000
    maturity = t0 + 30 * 86_400_000
    lots = {"axis": {"instrument": "Pendle PT-sUSDx (Ethereum)", "fixed": True, "chain": "Ethereum",
                     "maturity_ms": maturity, "entry_apr_pct": 12.0, "mark_apr_pct": 12.0}}
    mix = _pt_step({"axis": 1.0}, lots, 14.0, t0 + H_MS, t0)
    tau_prev, tau_now = 30.0 / 365.0, (30 * 86_400_000 - H_MS) / (365.0 * 86_400_000)
    assert mix.period_return == pytest.approx(pt_price(14.0, tau_now) / pt_price(12.0, tau_prev) - 1.0)
    assert mix.period_return < 0.0  # yield up 2 points on a ~1-month PT: about -0.16%
    assert mix.lots["axis"]["entry_apr_pct"] == 12.0 and mix.lots["axis"]["mark_apr_pct"] == 14.0
    assert mix.lots["axis"]["maturity_ms"] == maturity


def test_changing_instrument_inside_a_group_pays_both_legs() -> None:
    t0 = 1_797_000_000_000
    pt = InstrumentQuote("Pendle PT-sUSDx (Ethereum)", "axis", 9.0, True, "Ethereum", 30.0)
    floating = InstrumentQuote("Axis sUSDx", "axis", 13.0, False, "HyperEVM", None)
    lots = {"axis": {"instrument": pt.instrument_id, "fixed": True, "chain": "Ethereum",
                     "maturity_ms": t0 + 30 * 86_400_000, "entry_apr_pct": 9.0, "mark_apr_pct": 9.0}}
    mix = resolve_held_mix(
        target_fractions={"axis": 0.3},
        target_apr_pct=0.3 * 13.0 + 0.7 * 7.0,
        protocol_aprs={"axis": 13.0},
        tier0_apr_pct=7.0,
        protocol_cap=lambda p: 1.0,
        alloc_weight=0.5,
        alloc_usd=100_000.0,
        held_fractions={"axis": 0.3},
        policy=YieldStackSwitchPolicy(payback_days=365.0),
        quotes={pt.instrument_id: pt, floating.instrument_id: floating},
        held_lots=lots,
        now_ms=t0,
        prev_ms=t0,
    )
    assert mix.reason == "switch_payback"
    assert mix.switch_cost_usd == pytest.approx(100_000.0 * (0.3 * 25.0 + 0.3 * 5.0) / 1e4)
    assert mix.lots["axis"]["instrument"] == "Axis sUSDx"


def test_tick_marks_a_held_pt_lot_and_keeps_its_locked_rate(tmp_path: Path) -> None:
    t_now = 1_796_650_000_000
    data_root = tmp_path / "paper"
    state_dir = _seed_fund(data_root, t_now, with_liminal=True)
    snap_path = data_root / "hl_hyperevm_yield_stack" / "snapshot.json"
    snap = json.loads(snap_path.read_text(encoding="utf-8"))
    snap["strategies"].append({**PT_ROW, "net_deposit_apr_pct": 12.5, "liq_buffer_pct": 100.0, "allocatable": True, "issuer_group": "axis"})
    _write_json(snap_path, snap)
    st0 = json.loads((state_dir / "state.json").read_text(encoding="utf-8"))
    maturity = t_now + 20 * 86_400_000
    st0["yield_stack_held_lots"] = {
        "axis": {"instrument": "Pendle PT-sUSDx (Ethereum)", "fixed": True, "chain": "Ethereum",
                 "maturity_ms": maturity, "entry_apr_pct": 13.0, "mark_apr_pct": 13.0},
    }
    _write_json(state_dir / "state.json", st0)

    st = _run(data_root, state_dir, t_now)
    lot = st["yield_stack_held_lots"]["axis"]
    assert lot["entry_apr_pct"] == 13.0 and lot["mark_apr_pct"] == 12.5 and lot["maturity_ms"] == maturity
    yr = 365.0 * 86_400_000
    pt_ret = pt_price(12.5, (maturity - t_now) / yr) / pt_price(13.0, (maturity - t_now + H_MS) / yr) - 1.0
    hourly = lambda apy: (1.0 + apy / 100.0) ** (1.0 / 8760.0) - 1.0  # noqa: E731
    expected = 40_000.0 * (0.375 * pt_ret + 0.3125 * hourly(10.0) + 0.3125 * hourly(11.0))
    assert st["sleeve_cum_pnl_usd"]["hyperevm_yield_stack"] == pytest.approx(expected, abs=1e-3)


def test_forced_cap_trims_only_breaching_issuer_without_rebuilding_stack() -> None:
    from hl_quant.portfolio.yield_stack_mix import InstrumentQuote, YieldStackSwitchPolicy, resolve_held_mix

    # Mirror Gemini Neon (E): 51.3% stack where usdai (5% cap) drifted to 5.7% NAV while 2.5x loops are quoted.
    held_fracs = {"axis": 0.40, "tori": 0.35, "usdai": 0.1111}
    held_lots = {
        "axis": {"instrument": "Pendle PT-sUSDx Loop 2x (Ethereum)", "fixed": True, "chain": "Ethereum",
                 "maturity_ms": 1_805_000_000_000, "entry_apr_pct": 18.8, "mark_apr_pct": 15.0},
        "tori": {"instrument": "Pendle PT-strUSD Loop 2x (Monad)", "fixed": True, "chain": "Monad",
                 "maturity_ms": 1_802_000_000_000, "entry_apr_pct": 15.4, "mark_apr_pct": 15.4},
        "usdai": {"instrument": "Pendle PT-sUSDai Loop 2x (Arbitrum)", "fixed": True, "chain": "Arbitrum",
                  "maturity_ms": 1_803_000_000_000, "entry_apr_pct": 15.2, "mark_apr_pct": 14.9},
    }
    quotes = {
        "Pendle PT-sUSDx (Ethereum)": InstrumentQuote("Pendle PT-sUSDx (Ethereum)", "axis", 12.6, True, "Ethereum", 90.0),
        "Pendle PT-strUSD Loop 2.5x (Monad)": InstrumentQuote("Pendle PT-strUSD Loop 2.5x (Monad)", "tori", 17.7, True, "Monad", 60.0),
        "Pendle PT-sUSDai Loop 2.5x (Arbitrum)": InstrumentQuote("Pendle PT-sUSDai Loop 2.5x (Arbitrum)", "usdai", 17.1, True, "Arbitrum", 70.0),
    }
    alloc_w = 0.513
    alloc_usd = 128_000.0
    caps = {"axis": 0.25, "tori": 0.25, "usdai": 0.05}
    mix = resolve_held_mix(
        target_fractions={"axis": 0.33, "tori": 0.39, "usdai": 0.097},
        target_apr_pct=15.0,
        protocol_aprs={"axis": 12.6, "tori": 17.7, "usdai": 17.1},
        tier0_apr_pct=7.14,
        protocol_cap=lambda p: caps[p],
        alloc_weight=alloc_w,
        alloc_usd=alloc_usd,
        held_fractions=held_fracs,
        policy=YieldStackSwitchPolicy(),
        quotes=quotes,
        held_lots=held_lots,
        now_ms=1_797_900_000_000,
        prev_ms=1_797_896_400_000,
        accrual_hours=0.0,
    )
    assert mix.reason == "forced_cap(usdai)"
    assert mix.switched is True
    # Only usdai trimmed to cap; healthy axis & tori lots remain untouched.
    assert mix.fractions["usdai"] == pytest.approx(0.05 / alloc_w, abs=1e-6)
    assert mix.fractions["axis"] == pytest.approx(0.40, abs=1e-6)
    assert mix.fractions["tori"] == pytest.approx(0.35, abs=1e-6)
    assert mix.lots["axis"]["instrument"] == held_lots["axis"]["instrument"]
    assert mix.lots["tori"]["instrument"] == held_lots["tori"]["instrument"]
    assert mix.lots["usdai"]["instrument"] == held_lots["usdai"]["instrument"]
    expected_trim = 0.1111 - (0.05 / alloc_w)
    # 25 bps exit leg cost on the trimmed excess only (~$4 vs ~$540 full rebuild).
    assert mix.switch_cost_usd == pytest.approx(alloc_usd * expected_trim * 25.0 / 1e4, abs=0.05)
    assert mix.switch_cost_usd < 15.0


# --------------------------------------------------------------------------- what a lot earns and what may replace it

LOOP = "Pendle PT-sUSDx Loop 2x (Ethereum)"
FLOATING = {**_lot(LIMUSD, 10.0, None), "chain": "HyperEVM"}


def _limusd(apr: float) -> InstrumentQuote:
    return _quote(LIMUSD, "liminal", apr, None, "HyperEVM")


def test_cash_inside_the_stack_earns_the_tier0_rate() -> None:
    def earned(tier0: float) -> float:
        mix = _mix({"liminal": 0.4}, {"liminal": FLOATING}, {"liminal": 10.0}, [_limusd(10.0)], tier0_apr_pct=tier0, entries_open=False)
        return mix.period_return

    assert earned(8.76) - earned(0.0) == pytest.approx(0.6 * 0.0876 / 8760.0, rel=1e-6)


def test_no_switch_while_the_price_of_an_issuer_is_unknown() -> None:
    quotes = [_quote(SUSDX, "axis", 25.0, 90.0), _limusd(6.0)]
    better: dict[str, Any] = {"target_fractions": {"axis": 1.0}, "target_apr_pct": 25.0}
    args = ({"liminal": 1.0}, {"liminal": FLOATING}, {"axis": 25.0, "liminal": 6.0}, quotes)
    assert _mix(*args, **better).reason == "switch_payback"
    waiting = _mix(*args, unquoted=["usdai"], **better)
    assert waiting.reason == "held_unquoted(usdai)" and waiting.switch_cost_usd == 0.0


@pytest.mark.parametrize(("issuer_pays", "earns"), [(14.0, 10.0), (6.0, 6.0)])
def test_a_floating_lot_without_a_quote_earns_no_more_than_it_did(issuer_pays: float, earns: float) -> None:
    mix = _mix({"liminal": 1.0}, {"liminal": FLOATING}, {"liminal": issuer_pays}, [], entries_open=False)
    assert mix.lots["liminal"]["mark_apr_pct"] == earns


def test_a_lot_is_priced_by_its_own_series_only() -> None:
    lot = _lot(SUSDX, 12.0, 30.0)
    other, own = PtMark(SUSDX, 25.0, int(T0 + 90 * DAY_MS)), PtMark(SUSDX, 13.0, int(T0 + 31 * DAY_MS))
    assert series_mark([other], lot) is None
    assert series_mark([other, own], lot) is own


def test_a_switch_keeps_the_rate_and_maturity_of_a_lot_it_does_not_trade() -> None:
    lots = {"axis": {**_lot(SUSDX, 12.0, 90.4), "entry_apr_pct": 14.0}, "liminal": FLOATING}
    quotes = [_quote(SUSDX, "axis", 12.0, 90.0), _limusd(3.0)]
    mix = _mix(
        {"axis": 0.5, "liminal": 0.5}, lots, {"axis": 12.0, "liminal": 3.0}, quotes, target_fractions={"axis": 1.0}, target_apr_pct=12.0,
    )  # fmt: skip
    assert mix.reason == "switch_payback" and set(mix.lots) == {"axis"}
    assert mix.lots["axis"]["entry_apr_pct"] == 14.0 and mix.lots["axis"]["maturity_ms"] == lots["axis"]["maturity_ms"]


@pytest.mark.parametrize(("over_plain", "kept"), [(0.5, False), (1.5, True)])
def test_a_blocked_loop_must_beat_the_plain_pt_by_a_point(over_plain: float, kept: bool) -> None:
    """Leverage and a loan that can no longer be reopened are paid for with at least 1% a year."""
    plain = 12.0
    borrow = next(b / 100 for b in range(2_000) if pt_loop_apr_pct(plain, b / 100, 2.0) <= plain + over_plain)
    lot = {**_lot(LOOP, plain + over_plain, 90.0), "pt_yield_pct": plain, "borrow_apr_pct": borrow}
    blocked = InstrumentQuote(LOOP, "axis", plain + over_plain, True, "Ethereum", 90.0, borrow, False)
    held: dict[str, Any] = {"target_fractions": {"axis": 1.0}, "target_apr_pct": plain}
    args = ({"axis": 1.0}, {"axis": lot}, {"axis": plain}, [_quote(SUSDX, "axis", plain, 90.0), blocked])
    assert (_mix(*args, **held).lots["axis"]["instrument"] == LOOP) is kept
    if not kept:
        # Under a halt it still leaves, and nothing is opened in its place.
        halted = _mix(*args, entries_open=False, **held)
        assert halted.reason == "forced_blocked_loop(axis)" and halted.fractions == {}


def test_a_loop_pays_the_swap_on_all_its_collateral() -> None:
    lot = {**_lot(LOOP, 15.0, 90.0), "pt_yield_pct": 12.0, "borrow_apr_pct": 8.0}
    mark = PtMark(SUSDX, 12.0, int(T0 + 90 * DAY_MS), swap_bps=20.0)
    mix = _mix({"axis": 1.0}, {"axis": lot}, {"axis": 12.0}, [_quote(SUSDX, "axis", 12.0, 90.0)], marks=[mark], entries_open=False)
    assert mix.lots["axis"]["instrument"] == LOOP and mix.lots["axis"]["swap_bps"] == 40.0
