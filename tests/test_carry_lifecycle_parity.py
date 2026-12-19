"""Parity of the shared carry exit rules (``hl_quant.alpha.carry.lifecycle``) across the four sleeves.

* Every sleeve runs its exit block through ``lifecycle`` with its own ``CarryExitProfile``.
* Same inputs give the same decision in every sleeve whose profile agrees on the flags the rule
  reads; the remaining differences are exactly the documented divergence table below, so changing
  a sleeve's behaviour is a deliberate edit of that table.
"""

from __future__ import annotations

from dataclasses import fields, replace
import itertools
import random

import pytest

from hl_quant import hl_cex_dex_paper, hl_cross_dex_paper, hl_hip3_paper, hl_spot_perp_arb
from hl_quant.alpha.carry import lifecycle as lc

NOW = 1_800_000_000_000
H = 3_600_000
CLOCK = lc.StreakClock(now_ms=NOW, min_spacing_hours=3.5)
PROFILES = (lc.CEX_DEX_EXIT, lc.CROSS_DEX_EXIT, lc.HIP3_EXIT, lc.SPOT_PERP_EXIT)

# Documented divergences between the sleeves (see the PR description and lifecycle.CarryExitProfile).
EXPECTED_DIVERGENCES = {
    "ewma_decay_requires_payback_lock": {"cex_dex": False, "cross_dex": True, "hip3": True, "spot_perp": True},
    "negative_apr_skips_min_hold": {"cex_dex": False, "cross_dex": True, "hip3": True, "spot_perp": False},
    "hysteresis_requires_payback": {"cex_dex": False, "cross_dex": True, "hip3": True, "spot_perp": False},
    "hysteresis_ewma_needs_cost_or_decay": {"cex_dex": False, "cross_dex": True, "hip3": False, "spot_perp": False},
    "soft_min_hold_includes_payback": {"cex_dex": False, "cross_dex": True, "hip3": False, "spot_perp": True},
    "underwater_basis": {
        "cex_dex": "min_ewma_live_after_hold",
        "cross_dex": "max_ewma_live",
        "hip3": "min_ewma_live_after_hold",
        "spot_perp": "ewma_12h",
    },
    "tier0_mode": {"cex_dex": "reserve_first", "cross_dex": "reserve_first", "hip3": "max_reserve_idle", "spot_perp": "reserve_first"},
    "paid_back_waives_underwater_cost": {"cex_dex": True, "cross_dex": True, "hip3": True, "spot_perp": False},
    "underwater_requires_paid_back": {"cex_dex": False, "cross_dex": False, "hip3": False, "spot_perp": False},
    "underwater_horizon_days": {"cex_dex": 14.0, "cross_dex": 14.0, "hip3": None, "spot_perp": 14.0},
    "underwater_cost_gate": {"cex_dex": True, "cross_dex": True, "hip3": True, "spot_perp": False},
    "step_from_open_inclusive": {"cex_dex": True, "cross_dex": True, "hip3": False, "spot_perp": True},
    "step_uncapped_fallback": {"cex_dex": False, "cross_dex": False, "hip3": True, "spot_perp": False},
}


def test_each_sleeve_uses_its_exit_profile() -> None:
    assert hl_cex_dex_paper.EXIT_PROFILE is lc.CEX_DEX_EXIT
    assert hl_cross_dex_paper.EXIT_PROFILE is lc.CROSS_DEX_EXIT
    assert hl_hip3_paper.EXIT_PROFILE is lc.HIP3_EXIT
    assert hl_spot_perp_arb.EXIT_PROFILE is lc.SPOT_PERP_EXIT
    assert set(lc.EXIT_PROFILES) == {"cex_dex", "cross_dex", "hip3", "spot_perp"}


def test_divergence_table_is_documented() -> None:
    actual = {
        f.name: {p.name: getattr(p, f.name) for p in PROFILES}
        for f in fields(lc.CarryExitProfile)
        if f.name != "name"
    }
    assert actual == EXPECTED_DIVERGENCES


def _econ(live: float, *, paid_back: bool, ratio: float = 0.5, est: float = 2.0) -> lc.SoftExitEconomics:
    return lc.soft_exit_economics(
        notional_usd=10_000.0,
        live_apr_pct=live,
        est_exit_cost_usd=est,
        paid_back=paid_back,
        exit_review_window_hours=24.0,
        exit_cost_bleed_ratio=1.0,
        payback_bleed_exit_cost_ratio=ratio,
    )


def _profiles_agreeing_on(*flags: str) -> list[list[lc.CarryExitProfile]]:
    groups: dict[tuple[object, ...], list[lc.CarryExitProfile]] = {}
    for p in PROFILES:
        groups.setdefault(tuple(getattr(p, f) for f in flags), []).append(p)
    return list(groups.values())


def test_hard_flip_and_emergency_identical_in_every_sleeve() -> None:
    for live, n, confirm in itertools.product([-80.0, -12.0, -5.0, 0.0, 9.0], [0, 1, 2], [1, 2, 3]):
        prev = {"n": n, "first_ms": NOW - 30 * H, "last_inc_ms": NOW - 5 * H}
        decisions = {
            p.name: lc.evaluate_hard_flip(
                live, prev, hard_flip_apr_pct=-5.0, confirm_ticks=confirm, clock=CLOCK, reason=f"hard_flip({live:+.1f}%)"
            )
            for p in PROFILES
        }
        assert len({(d.exit, d.reason, repr(d.streaks)) for d in decisions.values()}) == 1
        assert decisions["cex_dex"].exit == (live <= -5.0 and n + 1 >= max(1, confirm))
        assert lc.is_emergency_flip(live, -50.0) == (live <= -50.0)


def test_soft_exit_economics_and_payback_hold_are_shared() -> None:
    econ = _econ(-20.0, paid_back=False)
    assert econ.bleed_8h_usd == pytest.approx(10_000 * 0.2 * 8 / 8760)
    assert econ.bleed_override is (econ.bleed_8h_usd > 0.5 * 2.0)
    assert not econ.payback_lock_ok
    assert _econ(-20.0, paid_back=False, ratio=0.0).payback_lock_ok
    assert lc.payback_min_hold_hours(100.0, mult=1.5) == 72.0
    assert lc.payback_min_hold_hours(10.0, mult=1.5) == 15.0
    assert lc.payback_min_hold_hours(10.0, mult=0.0) == 0.0
    assert lc.estimate_payback_hours(round_trip_cost_usd=10.0, notional_usd=10_000.0, carry_apr_pct=0.0) is None
    assert lc.estimate_payback_hours(round_trip_cost_usd=10.0, notional_usd=8_760.0, carry_apr_pct=10.0) == pytest.approx(100.0)


def _soft_inputs(rng: random.Random) -> tuple[lc.SoftDecayInputs, object, object]:
    live = rng.choice([-30.0, -3.0, 0.0, 2.0, 8.0])
    econ = _econ(live, paid_back=rng.random() < 0.5, ratio=rng.choice([0.0, 0.5]))
    inp = lc.SoftDecayInputs(
        live_apr_pct=live,
        ewma_apr_pct=rng.choice([-10.0, 1.0, 4.0, 12.0]),
        hours_held=rng.choice([1.0, 6.0, 30.0]),
        min_hold_hours=rng.choice([0.0, 12.0]),
        ewma_exit_apr_pct=2.0,
        exit_apr_pct=rng.choice([0.0, 5.0]),
        exit_confirm_ticks=rng.choice([1, 2]),
        min_negative_exit_ticks=rng.choice([1, 3]),
        require_cost_or_ewma=rng.random() < 0.5,
        payback_bleed_exit_cost_ratio=0.5,
        economics=econ,
    )
    prev = lambda: {"n": rng.choice([0, 1, 2]), "first_ms": NOW - 30 * H, "last_inc_ms": NOW - 5 * H}  # noqa: E731
    return inp, prev(), prev()


@pytest.mark.parametrize("seed", range(40))
def test_soft_decay_same_decision_where_profiles_agree(seed: int) -> None:
    rng = random.Random(seed)
    inp, prev_ewma, prev_low = _soft_inputs(rng)
    for group in _profiles_agreeing_on("ewma_decay_requires_payback_lock", "negative_apr_skips_min_hold"):
        decisions = {
            (
                d.exit,
                d.reason,
                repr(d.streaks),
            )
            for d in (
                lc.evaluate_soft_decay(
                    inp, prev_ewma_streak=prev_ewma, prev_low_streak=prev_low, clock=CLOCK, profile=p, reason="decay"
                )
                for p in group
            )
        }
        assert len(decisions) == 1, [p.name for p in group]


def test_soft_decay_divergence_ewma_lock() -> None:
    """cex_dex exits on EWMA decay before payback; the other sleeves wait for payback or bleed."""
    inp = lc.SoftDecayInputs(
        live_apr_pct=1.0,
        ewma_apr_pct=1.0,
        hours_held=48.0,
        min_hold_hours=12.0,
        ewma_exit_apr_pct=2.0,
        exit_apr_pct=5.0,
        exit_confirm_ticks=1,
        min_negative_exit_ticks=1,
        require_cost_or_ewma=False,
        payback_bleed_exit_cost_ratio=0.5,
        economics=_econ(1.0, paid_back=False),
    )
    by_sleeve = {
        p.name: lc.evaluate_soft_decay(inp, prev_ewma_streak=None, prev_low_streak=None, clock=CLOCK, profile=p, reason="x").exit
        for p in PROFILES
    }
    assert by_sleeve == {"cex_dex": True, "cross_dex": False, "hip3": False, "spot_perp": False}


def test_soft_decay_deferral_keeps_streaks() -> None:
    inp, prev_ewma, prev_low = _soft_inputs(random.Random(3))
    inp = replace(inp, ewma_apr_pct=-50.0)
    d = lc.evaluate_soft_decay(
        inp, prev_ewma_streak=prev_ewma, prev_low_streak=prev_low, clock=CLOCK, profile=lc.HIP3_EXIT, reason="x", defer=True
    )
    assert not d.exit and d.streaks == {"ewma_exit_streak": lc.KEEP}


@pytest.mark.parametrize("seed", range(40))
def test_two_tier_hysteresis_same_decision_where_profiles_agree(seed: int) -> None:
    rng = random.Random(seed)
    live = rng.choice([-25.0, -4.0, 0.0])
    inp = lc.HysteresisInputs(
        live_apr_pct=live,
        ewma_12h_apr_pct=rng.choice([-8.0, 0.5, 6.0]),
        hours_held=rng.choice([2.0, 30.0]),
        cfg_min_hold_hours=rng.choice([6.0, 24.0]),
        soft_min_hold_hours=rng.choice([6.0, 24.0, 48.0]),
        exit_ewma_half_life_hours=12.0,
        exit_ewma_apr_threshold=0.0,
        neg_carry_hours=rng.choice([0.0, 8.0]),
        neg_carry_bleed_usd=rng.choice([0.0, 5.0]),
        hysteresis_min_neg_hours=6.0,
        hysteresis_bleed_exit_cost_ratio=1.0,
        est_exit_cost_usd=2.0,
        paid_back=rng.random() < 0.5,
        economics=_econ(live, paid_back=False),
        payback_bleed_exit_cost_ratio=rng.choice([0.0, 0.5]),
        require_cost_or_ewma=rng.random() < 0.5,
        ewma_exit_apr_pct=2.0,
        exit_apr_pct=5.0,
    )
    for group in _profiles_agreeing_on("hysteresis_requires_payback", "hysteresis_ewma_needs_cost_or_decay"):
        assert len({lc.two_tier_hysteresis_hit(inp, profile=p) for p in group}) == 1, [p.name for p in group]


def test_underwater_roe_divergences_on_same_position() -> None:
    """INV-04: one position held at ROE below Tier-0, judged by each sleeve's underwater rule."""
    ewma, live, ewma_12h = 3.0, 12.0, 2.0
    hours, locked, notional = 60.0, 2_000.0, 1_000.0
    out: dict[str, bool] = {}
    for p in (lc.CEX_DEX_EXIT, lc.CROSS_DEX_EXIT, lc.HIP3_EXIT):
        apr = lc.underwater_carry_apr_pct(
            profile=p, ewma_apr_pct=ewma, live_apr_pct=live, ewma_12h_apr_pct=ewma_12h, hours_held=hours, min_hold_hours=12.0
        )
        roe = lc.locked_roe_apr_pct(apr, notional_usd=notional, locked_capital_usd=locked)
        tier0 = lc.tier0_benchmark_apr_pct(profile=p, reserve_benchmark_apr_pct=0.0, idle_cash_apr_pct=10.42)
        shortfall = lc.underwater_shortfall_usd(
            tier0_apr_pct=tier0, roe_apr_pct=roe, locked_capital_usd=locked, horizon_days=p.underwater_horizon_days or 14.0
        )
        out[p.name] = lc.underwater_roe_qualifies(
            roe_apr_pct=roe,
            tier0_apr_pct=tier0,
            gap_apr_pct=0.0,
            hours_held=hours,
            min_hold_hours=12.0,
            shortfall_usd=shortfall,
            est_exit_cost_usd=1.0,
            cost_mult=1.5,
            paid_back=False,
            profile=p,
        )
    # cross_dex judges max(EWMA, live) = 12% -> ROE 6% < 10.42%, cex_dex min(EWMA, live) = 3% -> 1.5%:
    # both underwater. hip3 (EWMA-12h 2% -> 1%) too, but only exits after payback (gated by the caller).
    assert out == {"cex_dex": True, "cross_dex": True, "hip3": True}
    assert lc.tier0_benchmark_apr_pct(profile=lc.HIP3_EXIT, reserve_benchmark_apr_pct=0.0, idle_cash_apr_pct=None) == 0.0
    assert lc.tier0_benchmark_apr_pct(profile=lc.CEX_DEX_EXIT, reserve_benchmark_apr_pct=0.0, idle_cash_apr_pct=None) == 10.42


@pytest.mark.parametrize("seed", range(30))
def test_underwater_qualifies_same_where_profiles_agree(seed: int) -> None:
    rng = random.Random(seed)
    kwargs = dict(
        roe_apr_pct=rng.choice([-5.0, 4.0, 9.0, 15.0]),
        tier0_apr_pct=10.0,
        gap_apr_pct=rng.choice([0.0, 2.0]),
        hours_held=rng.choice([2.0, 30.0]),
        min_hold_hours=12.0,
        shortfall_usd=rng.choice([0.5, 5.0]),
        est_exit_cost_usd=2.0,
        cost_mult=1.0,
        paid_back=rng.random() < 0.5,
    )
    for group in _profiles_agreeing_on("paid_back_waives_underwater_cost", "underwater_cost_gate"):
        assert len({lc.underwater_roe_qualifies(profile=p, **kwargs) for p in group}) == 1


def test_step_hours_divergence() -> None:
    kw = dict(now_ms=NOW, last_step_ms=0, opened_ms=NOW, dt_hours=30.0, dt_cap_hours=12.0)
    # Opened on this very tick: cex/cross/spot count 0h from the open; hip3 falls back to the raw tick dt.
    assert {p.name: lc.hysteresis_step_hours(profile=p, **kw) for p in PROFILES} == {
        "cex_dex": 0.0,
        "cross_dex": 0.0,
        "hip3": 30.0,
        "spot_perp": 0.0,
    }
    kw2 = dict(now_ms=NOW, last_step_ms=NOW - 3 * H, opened_ms=NOW - 50 * H, dt_hours=1.0, dt_cap_hours=12.0)
    assert {lc.hysteresis_step_hours(profile=p, **kw2) for p in PROFILES} == {3.0}


def test_negative_carry_accumulates_and_resets() -> None:
    h, bleed = lc.accumulate_negative_carry(
        streak_hours=2.0, cum_bleed_usd=1.0, live_apr_pct=-8.76, notional_usd=10_000.0, step_hours=10.0
    )
    assert h == 12.0 and bleed == pytest.approx(1.0 + 10_000 * 0.0876 * 10 / 8760)
    assert lc.accumulate_negative_carry(
        streak_hours=2.0, cum_bleed_usd=1.0, live_apr_pct=0.0, notional_usd=1.0, step_hours=1.0
    ) == (0.0, 0.0)


def test_apply_streaks_semantics() -> None:
    pos = {"a": 1, "b": 2, "c": 3}
    lc.apply_streaks(pos, {"a": None, "b": lc.KEEP, "d": {"n": 1}})
    assert pos == {"b": 2, "c": 3, "d": {"n": 1}}


def test_settlement_overlay_exemptions() -> None:
    assert not lc.settlement_overlay_may_defer("hard_flip(-9.0%)")
    assert not lc.settlement_overlay_may_defer("basis_stop_guard", extra_exempt_prefixes=("basis_stop_guard",))
    assert lc.settlement_overlay_may_defer("carry_decay(+1.0%)")


def test_combo_soft_decay_exits_on_convergence_or_max_hold() -> None:
    """cross_dex basis-carry combo: low APR closes on basis convergence (<= 1bp) or after its max hold."""
    base = lc.soft_decay_inputs(
        type("Cfg", (), {
            "ewma_exit_apr_pct": -50.0,
            "exit_apr_pct": 5.0,
            "exit_confirm_ticks": 1,
            "min_negative_exit_ticks": 1,
            "require_cost_or_ewma_for_soft_exit": False,
            "payback_bleed_exit_cost_ratio": 0.5,
        })(),
        live_apr_pct=1.0,
        ewma_apr_pct=3.0,
        hours_held=10.0,
        min_hold_hours=0.0,
        economics=_econ(1.0, paid_back=True),
    )

    def run(basis: float, hours: float, require: bool) -> lc.ExitDecision:
        return lc.evaluate_soft_decay(
            replace(base, hours_held=hours, require_cost_or_ewma=require),
            prev_ewma_streak=None,
            prev_low_streak=None,
            clock=CLOCK,
            profile=lc.CROSS_DEX_EXIT,
            reason="apr_decay",
            combo_basis_bps=basis,
            combo_max_hold_hours=48.0,
        )

    assert run(0.5, 10.0, False).reason == "combo_converged(+0.5bps)"
    assert not run(5.0, 10.0, False).exit
    assert run(5.0, 60.0, False).reason == "combo_max_hold(60.0h)"
    # With require_cost_or_ewma a converged combo also needs the holding loss to justify the exit cost.
    assert not run(0.5, 10.0, True).exit
    assert run(5.0, 60.0, True).exit


def test_opportunity_switch_primitives() -> None:
    assert lc.switch_payback_hours(switch_cost_usd=10.0, net_annual_uplift_usd=8_760.0) == pytest.approx(10.0)
    assert lc.switch_payback_hours(switch_cost_usd=10.0, net_annual_uplift_usd=0.0) == float("inf")
    assert lc.rotation_excess_carry_usd(
        notional_usd=1_000.0, carry_apr_pct=20.0, carry_discount=0.5, locked_capital_usd=400.0, idle_apr_frac=0.1
    ) == pytest.approx(1_000 * 0.1 - 40.0)
    # ROE on locked capital below Tier-0 even though the raw APR is above it.
    assert lc.slot_underwater_vs_tier0(carry_apr_pct=12.0, notional_usd=1_000.0, locked_capital_usd=2_000.0, tier0_apr_pct=10.0)
    assert not lc.slot_underwater_vs_tier0(carry_apr_pct=30.0, notional_usd=1_000.0, locked_capital_usd=2_000.0, tier0_apr_pct=10.0)


def test_spot_perp_underwater_has_no_cost_gate() -> None:
    kwargs = dict(
        roe_apr_pct=4.0, tier0_apr_pct=10.0, gap_apr_pct=0.0, hours_held=30.0, min_hold_hours=24.0,
        shortfall_usd=0.0, est_exit_cost_usd=5.0, cost_mult=1.0, paid_back=False,
    )
    assert lc.underwater_roe_qualifies(profile=lc.SPOT_PERP_EXIT, **kwargs)
    assert not lc.underwater_roe_qualifies(profile=lc.CEX_DEX_EXIT, **kwargs)
