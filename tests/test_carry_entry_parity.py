"""Parity of the shared carry entry gates (``hl_quant.alpha.carry.entry_gates``) across the sleeves.

* Every sleeve exposes its ``CarryEntryProfile`` as ``ENTRY_PROFILE``; the divergence table below is
  pinned, so changing a sleeve's entry behaviour is a deliberate edit of it.
* The shared payback / half-life primitives reproduce, bit for bit, the inline formulas each sleeve
  used before they were extracted (kept below as reference implementations).
"""

from __future__ import annotations

from dataclasses import fields
import math
import random

import pytest

from hl_quant import hl_cex_dex_paper, hl_cross_dex_paper, hl_hip3_paper, hl_spot_perp_arb
from hl_quant.alpha.carry import entry_gates as eg
from hl_quant.alpha.carry.cex_dex.models import CexDexPaperConfig
from hl_quant.apps.cross_dex.config import CrossDexPaperConfig
from hl_quant.apps.hip3.config import Hip3PaperConfig

PROFILES = (eg.CEX_DEX_ENTRY, eg.CROSS_DEX_ENTRY, eg.HIP3_ENTRY, eg.SPOT_PERP_ENTRY)

# Documented divergences between the sleeves (see the PR description and entry_gates.CarryEntryProfile).
EXPECTED_DIVERGENCES = {
    "streak_qualifier": {
        "cex_dex": "live_ge_venue_entry",
        "cross_dex": "live_ge_entry",
        "hip3": "clean_key",
        "spot_perp": "scanner_eligible",
    },
    "streak_decay": {"cex_dex": "config", "cross_dex": "none", "hip3": "none", "spot_perp": "always"},
    "streak_keeps_non_qualifying": {"cex_dex": False, "cross_dex": False, "hip3": False, "spot_perp": True},
    "history_spacing": {"cex_dex": "effective_jitter", "cross_dex": "effective_jitter", "hip3": "raw", "spot_perp": "none"},
    "half_life_estimator": {
        "cex_dex": "ar1_zero_origin",
        "cross_dex": "ar1_zero_origin",
        "hip3": "ar1_zero_origin_shelf",
        "spot_perp": "funding_ar1",
    },
    "half_life_gate_bypassed_by_fast_track": {"cex_dex": True, "cross_dex": False, "hip3": False, "spot_perp": True},
    "soft_starter_tier0_floor": {"cex_dex": True, "cross_dex": True, "hip3": False, "spot_perp": False},
    "payback_cap": {"cex_dex": "auto", "cross_dex": "auto", "hip3": "fixed", "spot_perp": "fixed"},
    "taker_cap_maker_legs": {"cex_dex": "hyperliquid", "cross_dex": "either", "hip3": "none", "spot_perp": "none"},
    "credit_taker_extra_bps": {"cex_dex": 2.0, "cross_dex": 0.0, "hip3": 0.0, "spot_perp": 0.0},
    "breakeven_apr": {
        "cex_dex": "spread",
        "cross_dex": "spread",
        "hip3": "min_spread_ewma_if_guard",
        "spot_perp": "directional_funding",
    },
    "net_roe_positive_gate": {"cex_dex": False, "cross_dex": True, "hip3": False, "spot_perp": False},
    "default_discount": {"cex_dex": 0.35, "cross_dex": 0.0, "hip3": 0.0, "spot_perp": None},
    "default_credit_basis": {"cex_dex": False, "cross_dex": True, "hip3": True, "spot_perp": None},
}


def test_each_sleeve_uses_its_entry_profile() -> None:
    assert hl_cex_dex_paper.ENTRY_PROFILE is eg.CEX_DEX_ENTRY
    assert hl_cross_dex_paper.ENTRY_PROFILE is eg.CROSS_DEX_ENTRY
    assert hl_hip3_paper.ENTRY_PROFILE is eg.HIP3_ENTRY
    assert hl_spot_perp_arb.ENTRY_PROFILE is eg.SPOT_PERP_ENTRY
    assert set(eg.ENTRY_PROFILES) == {"cex_dex", "cross_dex", "hip3", "spot_perp"}


def test_divergence_table_is_documented() -> None:
    actual = {
        f.name: {p.name: getattr(p, f.name) for p in PROFILES}
        for f in fields(eg.CarryEntryProfile)
        if f.name != "name"
    }
    assert actual == EXPECTED_DIVERGENCES


@pytest.mark.parametrize(
    ("profile", "cfg"),
    [(eg.CEX_DEX_ENTRY, CexDexPaperConfig()), (eg.CROSS_DEX_ENTRY, CrossDexPaperConfig()), (eg.HIP3_ENTRY, Hip3PaperConfig())],
)
def test_profile_defaults_match_the_sleeve_config(profile: eg.CarryEntryProfile, cfg: object) -> None:
    assert cfg.funding_mean_reversion_discount == profile.default_discount
    assert cfg.credit_entry_basis_in_breakeven is profile.default_credit_basis


# --------------------------------------------------------------------------- reference formulas (pre-extraction)


def _ref_cross_dex_rt(credit: bool, venue_rt_fee_bps, exec_slip_bps, extra_bm_div_cost_bps, credited_basis, one_way_fee):
    if credit:
        eff_exec_basis = (0.5 * credited_basis) if credited_basis > 0 else credited_basis
        basis_credit_bps = min(max(float(eff_exec_basis), -50.0), one_way_fee)
        return max(1.0, venue_rt_fee_bps + 1.0 * exec_slip_bps + extra_bm_div_cost_bps - basis_credit_bps)
    adverse_basis_bps = min(0.0, float(credited_basis))
    return max(1.0, venue_rt_fee_bps + 2.0 * exec_slip_bps + extra_bm_div_cost_bps - max(-50.0, adverse_basis_bps))


def _ref_hip3_rt(credit: bool, entry_fee_bps, exec_slip_bps, credited_basis):
    rt_fee_bps = 2.0 * entry_fee_bps
    if credit:
        eff_exec_basis = (0.5 * credited_basis) if credited_basis > 0 else credited_basis
        basis_credit = min(max(float(eff_exec_basis), -50.0), entry_fee_bps)
        return max(1.0, rt_fee_bps + 1.0 * exec_slip_bps - basis_credit)
    adverse_basis = min(0.0, float(credited_basis))
    return max(1.0, rt_fee_bps + 2.0 * exec_slip_bps - max(-50.0, adverse_basis))


def _ref_cex_dex_rt(credit: bool, fee, slip, extra, exec_basis, mark_basis, both_alo: bool, dyn_slip: bool):
    if credit:
        rt_cost_bps = 2.0 * fee + slip + extra + (0.0 if both_alo else 2.0)
        eff_basis_credit = min(
            max(0.5 * float(exec_basis or 0.0) if (exec_basis or 0.0) > 0 else float(exec_basis or 0.0), -50.0),
            fee,
        )
        return max(1.0, rt_cost_bps - eff_basis_credit)
    basis_ref_for_be = mark_basis if dyn_slip else (exec_basis or 0.0)
    adverse_basis = min(0.0, float(basis_ref_for_be))
    return max(1.0, 2.0 * fee + 2.0 * slip + extra - max(-50.0, adverse_basis))


def _ref_breakeven(rt, apr, raw_disc, hours_per_year=8760.0):
    disc = max(0.0, min(0.9, float(raw_disc)))
    eff = max(0.0, apr * (1.0 - disc))
    hourly = eff / (hours_per_year * 100.0) * 1e4
    return ((rt / hourly) if hourly > 1e-9 else float("inf")), eff


def _ref_cap(explicit, taker, auto, taker_leg, streak, starter, relaxed):
    cap = float(explicit) if explicit is not None else (float(taker) if taker_leg else auto)
    if explicit is None and cap > 0.0 and streak >= 2 and (not starter) and float(relaxed) > cap:
        cap = float(relaxed)
    return cap


def _same(a: float, b: float) -> bool:
    return (math.isnan(a) and math.isnan(b)) or (a == b and math.copysign(1.0, a) == math.copysign(1.0, b))


def _rng_bps(rng: random.Random) -> float:
    return rng.choice([0.0, -0.0, 0.3, 1.0, 2.7, 5.0, 12.5, 80.0, -3.0, -12.0, -60.0, rng.uniform(-100, 100)])


@pytest.mark.parametrize("seed", range(6))
def test_breakeven_rt_cost_matches_each_sleeve_bit_for_bit(seed: int) -> None:
    rng = random.Random(seed)
    for _ in range(2000):
        credit = rng.random() < 0.5
        fee, slip, extra, basis = abs(_rng_bps(rng)), abs(_rng_bps(rng)), abs(_rng_bps(rng)) * (rng.random() < 0.5), _rng_bps(rng)
        got = eg.breakeven_rt_cost_bps(
            credit_basis=credit, rt_fee_bps=2.0 * fee, slip_bps=slip, basis_bps=basis, credit_cap_bps=fee, extra_bps=extra
        )
        assert _same(got, _ref_cross_dex_rt(credit, 2.0 * fee, slip, extra, basis, fee))
        got = eg.breakeven_rt_cost_bps(credit_basis=credit, rt_fee_bps=2.0 * fee, slip_bps=slip, basis_bps=basis, credit_cap_bps=fee)
        assert _same(got, _ref_hip3_rt(credit, fee, slip, basis))
        mark, both_alo, dyn = _rng_bps(rng), rng.random() < 0.5, rng.random() < 0.5
        exec_basis = None if rng.random() < 0.1 else basis
        got = eg.breakeven_rt_cost_bps(
            credit_basis=credit,
            rt_fee_bps=2.0 * fee,
            slip_bps=slip,
            basis_bps=float((exec_basis or 0.0) if credit or not dyn else mark),
            credit_cap_bps=fee,
            extra_bps=extra,
            credit_extra_bps=0.0 if both_alo else eg.CEX_DEX_ENTRY.credit_taker_extra_bps,
        )
        assert _same(got, _ref_cex_dex_rt(credit, fee, slip, extra, exec_basis, mark, both_alo, dyn))


@pytest.mark.parametrize("seed", range(4))
def test_breakeven_hours_and_cap_match_bit_for_bit(seed: int) -> None:
    rng = random.Random(100 + seed)
    for _ in range(3000):
        rt = rng.choice([1.0, 3.3, 12.0, rng.uniform(1, 200)])
        apr = rng.choice([0.0, -5.0, 1e-9, 0.4, 12.0, 37.5, rng.uniform(-50, 300)])
        raw_disc = rng.choice([0.0, 0.35, -1.0, 2.0, rng.uniform(0, 1)])
        be, eff = eg.breakeven_hours(rt, apr, eg.mean_reversion_discount(raw_disc))
        ref_be, ref_eff = _ref_breakeven(rt, apr, raw_disc)
        assert _same(be, ref_be) and _same(eff, ref_eff)
        args = (
            rng.choice([None, None, 0.0, 12.0, 48.0]),
            rng.choice([0.0, 24.0, 36.0]),
            rng.choice([0.0, 24.0, 36.0]),
            rng.random() < 0.5,
            rng.choice([0, 1, 2, 5]),
            rng.random() < 0.3,
            rng.choice([0.0, 24.0, 36.0, 72.0]),
        )
        got = eg.payback_cap_hours(
            explicit_hours=args[0],
            taker_hours=args[1],
            auto_hours=args[2],
            taker_leg_is_maker_first=args[3],
            streak=args[4],
            starter_used=args[5],
            streak_relaxed_hours=args[6],
        )
        assert _same(got, _ref_cap(*args))


def test_half_life_ratio_gate() -> None:
    assert eg.half_life_to_breakeven_ratio(36.0, 12.0) == 3.0
    assert eg.half_life_to_breakeven_ratio(36.0, 0.0) == 36.0 / 1e-6
    assert eg.half_life_gate_rejects(2.0, 2.5) and not eg.half_life_gate_rejects(2.5, 2.5)
    assert not eg.half_life_gate_rejects(0.1, 0.0)


def test_soft_persistence_resolution_reads_env_only_without_overrides() -> None:
    calls: list[int] = []

    def env() -> bool:
        calls.append(1)
        return True

    base = dict(scale_override=None, hurdle_mult_override=None, cfg_scale=0.5, cfg_hurdle_mult=1.5, env_enabled=env)
    assert eg.resolve_soft_persistence(enable_override=False, cfg_enabled=True, **base).enabled is False
    assert eg.resolve_soft_persistence(enable_override=None, cfg_enabled=False, **base).enabled is False
    assert not calls
    got = eg.resolve_soft_persistence(enable_override=None, cfg_enabled=None, **base)
    assert got.enabled is True and calls == [1]
    clamped = eg.resolve_soft_persistence(
        enable_override=None, cfg_enabled=False, scale_override=3.0, hurdle_mult_override=0.2,
        cfg_scale=0.5, cfg_hurdle_mult=1.5, env_enabled=env,
    )
    assert (clamped.starter_scale, clamped.hurdle_mult) == (1.0, 1.0)
    assert eg.resolve_soft_persistence(enable_override=None, cfg_enabled=False, scale_override=0.0, **{
        k: v for k, v in base.items() if k != "scale_override"
    }).starter_scale == 0.05


def test_sleeves_share_one_half_life_estimator_per_variant() -> None:
    from hl_quant.alpha.carry.cex_dex import spreads
    from hl_quant.apps.cross_dex import pricing as cross_pricing
    from hl_quant.apps.hip3 import pricing as hip3_pricing

    assert spreads.estimate_carry_half_life_hours is eg.estimate_carry_half_life_hours
    assert cross_pricing.estimate_carry_half_life_hours is eg.estimate_carry_half_life_hours
    assert hip3_pricing.estimate_carry_half_life_hours is eg.estimate_carry_half_life_hours_shelf


def test_half_life_variants_diverge_on_a_high_mean_shelf() -> None:
    # 14 hourly samples holding ~2x the entry APR with mild noise: hip3's shelf floor lifts the
    # estimate to max(24, 2 * span), the plain estimator only to max(24, span).
    samples = [[float(i * 3_600_000), 40.0 + (1.0 if i % 2 else -1.0)] for i in range(14)]
    kw = dict(spread_apr=40.0, ewma_apr=40.0, default_half_life_hours=72.0, entry_apr_pct=20.0)
    plain = eg.estimate_carry_half_life_hours(samples, **kw)
    shelf = eg.estimate_carry_half_life_hours_shelf(samples, **kw)
    assert shelf >= plain > 0.0


def test_sanitize_streak_val() -> None:
    assert eg.sanitize_streak_val({"n": "3", "first_ms": -5, "last_inc_ms": 7}) == {"n": 3, "first_ms": 0, "last_inc_ms": 7}
    assert eg.sanitize_streak_val(-2) == 0 and eg.sanitize_streak_val("4") == 4
