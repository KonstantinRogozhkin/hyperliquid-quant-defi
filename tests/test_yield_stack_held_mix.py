"""Yield Stack accrual on the protocol mix it actually holds, with switching and entry/exit costs.

Before this, the stack was re-optimized across issuers every hour at zero cost and counted as a free
reserve at rebalance, so its paper APR was an upper bound no real book could earn.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from hl_quant import hl_autopilot as ap
from hl_quant.autopilot.rebalance_costs import RebalanceCosts
from hl_quant.portfolio.yield_stack_mix import YieldStackMix, YieldStackSwitchPolicy, resolve_held_mix, target_mix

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


def test_held_protocol_missing_from_snapshot_forces_a_paid_switch() -> None:
    t0 = {"apr_pct": 7.0, "yield_stack_protocol_aprs": {"axis": 12.0, "tori": 10.0}}
    mix = resolve_yield_stack_mix(_cfg(), t0, alloc_weight=0.40, alloc_usd=40_000.0, held_fractions=HELD)
    assert mix.reason == "forced_missing(liminal)"
    assert "liminal" not in mix.fractions
    # axis unchanged, tori 0.3125 -> 0.375, liminal 0.3125 -> 0
    assert mix.switch_cost_usd == pytest.approx(40_000.0 * (0.0625 + 0.3125) * 15.0 / 1e4)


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
    legacy = RebalanceCosts(ap.AutopilotConfig(), {}, 250_000.0)
    assert legacy.yield_stack_flow_cost_usd(tgt, act, 250_000.0) == 0.0
    priced = RebalanceCosts(ap.AutopilotConfig(yield_stack_rebalance_cost_bps=15.0), {}, 250_000.0)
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
    assert st["yield_stack_held_mix"] == HELD
    assert st["cum_yield_stack_switch_cost_usd"] == 0.0
    held_apr = 0.375 * 12.0 + 0.3125 * 10.0 + 0.3125 * 11.0
    assert st["yield_stack_apr_pct"] == round(held_apr, 2)
    assert st["sleeve_cum_pnl_usd"]["hyperevm_yield_stack"] == pytest.approx(40_000.0 * held_apr / 100.0 / 8760.0, abs=1e-3)


def test_tick_pays_forced_switch_out_of_the_stack(tmp_path: Path) -> None:
    t_now = 1_796_650_000_000
    data_root = tmp_path / "paper"
    st = _run(data_root, _seed_fund(data_root, t_now, with_liminal=False), t_now)

    diag = st["risk_telemetry"]["yield_stack_mix"]
    assert diag["reason"] == "forced_missing(liminal)"
    cost = diag["switch_cost_usd"]
    assert cost == pytest.approx(40_000.0 * (0.0625 + 0.3125) * 15.0 / 1e4)
    assert st["cum_yield_stack_switch_cost_usd"] == pytest.approx(cost)
    assert "liminal" not in st["yield_stack_held_mix"]
    accrual = 40_000.0 * diag["target_apr_pct"] / 100.0 / 8760.0
    assert st["sleeve_cum_pnl_usd"]["hyperevm_yield_stack"] == pytest.approx(accrual - cost, abs=1e-3)


def test_no_issuer_above_tier0_keeps_held_mix_until_exit_pays() -> None:
    t0 = {"apr_pct": 7.0, "yield_stack_protocol_aprs": {"axis": 6.9, "tori": 6.5, "liminal": 6.8}}
    mix = resolve_yield_stack_mix(_cfg(), t0, alloc_weight=0.40, alloc_usd=40_000.0, held_fractions=HELD)
    assert mix.target_fractions == {}
    # Exiting everything costs $60 for ~$0.25/day of uplift: stay and earn the held mix's own rate.
    assert mix.reason == "held"
    assert mix.apr_pct == pytest.approx(0.375 * 6.9 + 0.3125 * 6.5 + 0.3125 * 6.8, abs=1e-4)
