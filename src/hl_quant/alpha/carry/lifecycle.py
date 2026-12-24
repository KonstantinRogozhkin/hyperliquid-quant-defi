"""Exit rules shared by the four carry paper sleeves (cex_dex, spot_perp, cross_dex, hip3).

Every function here is pure: it reads explicit inputs (APR / ROE on locked capital, the Tier-0
benchmark, EWMAs, hours in position, persisted streak values) and returns a decision with its
reason plus the streak values the caller should persist. Nothing touches a position dict, the
filesystem or the clock; the sleeves read their position fields, call these rules and write the
returned streaks back with :func:`apply_streaks`.

The sleeves historically grew four diverging copies of the same lifecycle. Where they still
disagree, the difference is a field of :class:`CarryExitProfile` (one frozen preset per sleeve:
``CEX_DEX_EXIT``, ``CROSS_DEX_EXIT``, ``HIP3_EXIT``, ``SPOT_PERP_EXIT``) or an explicit argument,
so a rule change lands here once and the divergences stay visible and tested
(``tests/test_carry_lifecycle_parity.py``).
"""

from __future__ import annotations

from collections.abc import Mapping, MutableMapping
from dataclasses import dataclass, field
import math
from typing import Any, Literal, Protocol

from hl_quant.persistence_clock import advance_streak, streak_count

HOURS_PER_YEAR = 8760.0
MS_PER_HOUR = 3_600_000.0
# Tier-0 (idle USDC lending) fallback when neither a reserve benchmark nor a live idle APR is known.
DEFAULT_TIER0_APR_PCT = 10.42
# Soft exit / passive ROE rules may not spend more than this on the exit leg before it is "worth it".
MIN_EXIT_COST_USD = 0.01

UnderwaterBasis = Literal["min_ewma_live_after_hold", "max_ewma_live", "ewma_12h"]
Tier0Mode = Literal["reserve_first", "max_reserve_idle"]
KEEP: Any = object()
"""Streak update meaning "leave the persisted value untouched" (a deferred tick)."""


@dataclass(frozen=True)
class CarryExitProfile:
    """How one sleeve applies the shared exit rules (its documented divergences)."""

    name: str
    # EWMA-decay soft exit also requires the payback lock (``paid_back or ratio <= 0``) or the bleed override.
    ewma_decay_requires_payback_lock: bool
    # Low-APR soft exit with ``live < 0`` and no payback-bleed ratio skips the minimum hold.
    negative_apr_skips_min_hold: bool
    # Two-tier hysteresis needs ``paid_back or bleed_override`` (cex_dex: no).
    hysteresis_requires_payback: bool
    # Two-tier hysteresis EWMA hit also needs EWMA decay / cost / bleed when ``require_cost_or_ewma``.
    hysteresis_ewma_needs_cost_or_decay: bool
    # Soft exits wait ``min_payback_hold_mult x`` the estimated payback (capped at 72h) besides the minimum hold.
    soft_min_hold_includes_payback: bool
    # Carry APR the underwater-ROE rule judges.
    underwater_basis: UnderwaterBasis
    # Tier-0 benchmark the underwater-ROE rule compares against.
    tier0_mode: Tier0Mode
    # A paid-back position skips the "shortfall over the horizon exceeds the exit cost" gate.
    paid_back_waives_underwater_cost: bool
    # Underwater-ROE exit is only considered once the position has paid back its round trip.
    underwater_requires_paid_back: bool
    # Underwater-ROE horizon over which the Tier-0 shortfall must beat the exit cost.
    underwater_horizon_days: float | None
    # The Tier-0 shortfall over the horizon must exceed ``cost_mult x`` the exit cost (spot_perp: no,
    # its exit hurdle already amortizes the exit cost over 14 days).
    underwater_cost_gate: bool = True
    # ``hysteresis_step_hours``: ``opened_ms == now`` still counts as a step from the open.
    step_from_open_inclusive: bool = True
    # ``hysteresis_step_hours``: with no timestamps, fall back to the raw tick ``dt`` (uncapped).
    step_uncapped_fallback: bool = False


CEX_DEX_EXIT = CarryExitProfile(
    name="cex_dex",
    ewma_decay_requires_payback_lock=False,
    negative_apr_skips_min_hold=False,
    hysteresis_requires_payback=True,
    hysteresis_ewma_needs_cost_or_decay=False,
    soft_min_hold_includes_payback=False,
    underwater_basis="min_ewma_live_after_hold",
    tier0_mode="reserve_first",
    paid_back_waives_underwater_cost=True,
    underwater_requires_paid_back=False,
    underwater_horizon_days=14.0,
)
CROSS_DEX_EXIT = CarryExitProfile(
    name="cross_dex",
    ewma_decay_requires_payback_lock=True,
    negative_apr_skips_min_hold=True,
    hysteresis_requires_payback=True,
    hysteresis_ewma_needs_cost_or_decay=True,
    soft_min_hold_includes_payback=True,
    underwater_basis="max_ewma_live",
    tier0_mode="reserve_first",
    paid_back_waives_underwater_cost=True,
    underwater_requires_paid_back=False,
    underwater_horizon_days=14.0,
)
HIP3_EXIT = CarryExitProfile(
    name="hip3",
    ewma_decay_requires_payback_lock=True,
    negative_apr_skips_min_hold=True,
    hysteresis_requires_payback=True,
    hysteresis_ewma_needs_cost_or_decay=False,
    soft_min_hold_includes_payback=False,
    underwater_basis="min_ewma_live_after_hold",
    tier0_mode="max_reserve_idle",
    paid_back_waives_underwater_cost=True,
    underwater_requires_paid_back=False,
    underwater_horizon_days=None,  # cfg.underwater_roe_horizon_days
    step_from_open_inclusive=False,
    step_uncapped_fallback=True,
)
SPOT_PERP_EXIT = CarryExitProfile(
    name="spot_perp",
    ewma_decay_requires_payback_lock=True,
    negative_apr_skips_min_hold=False,
    hysteresis_requires_payback=False,
    hysteresis_ewma_needs_cost_or_decay=False,
    soft_min_hold_includes_payback=True,
    underwater_basis="ewma_12h",  # unused: spot_perp judges its live locked ROE against an exit hurdle
    tier0_mode="reserve_first",
    paid_back_waives_underwater_cost=False,
    underwater_requires_paid_back=False,
    underwater_horizon_days=14.0,
    underwater_cost_gate=False,
)
EXIT_PROFILES: dict[str, CarryExitProfile] = {
    p.name: p for p in (CEX_DEX_EXIT, CROSS_DEX_EXIT, HIP3_EXIT, SPOT_PERP_EXIT)
}


class CarryExitConfig(Protocol):
    """Exit fields every carry sleeve config shares (same names, sleeve-specific defaults)."""

    @property
    def min_hold_hours_before_soft_exit(self) -> float: ...
    @property
    def exit_ewma_half_life_hours(self) -> float: ...
    @property
    def exit_ewma_apr_threshold(self) -> float: ...
    @property
    def hysteresis_min_neg_hours(self) -> float: ...
    @property
    def hysteresis_bleed_exit_cost_ratio(self) -> float: ...
    @property
    def payback_bleed_exit_cost_ratio(self) -> float: ...
    @property
    def exit_cost_bleed_ratio(self) -> float: ...
    @property
    def exit_review_window_hours(self) -> float: ...
    @property
    def require_cost_or_ewma_for_soft_exit(self) -> bool: ...
    @property
    def ewma_exit_apr_pct(self) -> float: ...
    @property
    def exit_apr_pct(self) -> float: ...
    @property
    def exit_confirm_ticks(self) -> int: ...
    @property
    def min_negative_exit_ticks(self) -> int: ...


# --------------------------------------------------------------------------------------------
# Decisions and streaks
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class StreakClock:
    """Wall-clock streak spacing of one tick (see ``persistence_clock.advance_streak``)."""

    now_ms: int
    min_spacing_hours: float

    def advance(self, prev: object) -> dict[str, int]:
        return advance_streak(prev, qualifies=True, now_ms=self.now_ms, min_spacing_hours=self.min_spacing_hours)


@dataclass(frozen=True)
class ExitDecision:
    """``exit`` with its ``reason``; ``streaks`` maps a position key to its new value (``None`` drops it)."""

    exit: bool = False
    reason: str = ""
    streaks: Mapping[str, Any] = field(default_factory=dict)


def apply_streaks(pos: MutableMapping[str, Any], streaks: Mapping[str, Any]) -> None:
    """Persist streak updates of a decision: ``None`` removes the key, ``KEEP`` leaves it as is."""
    for key, value in streaks.items():
        if value is KEEP:
            continue
        if value is None:
            pos.pop(key, None)
        else:
            pos[key] = value


def confirm_streak(
    prev: object,
    *,
    qualifies: bool,
    clock: StreakClock,
    required_ticks: int,
    defer: bool = False,
) -> tuple[Any, bool]:
    """One confirmation step: ``(new streak value, confirmed)``.

    A non-qualifying tick drops the streak (``None``); a deferred qualifying tick keeps it
    (``KEEP``) without confirming; otherwise the streak advances and confirms at ``required_ticks``.
    """
    if not qualifies:
        return None, False
    if defer:
        return KEEP, False
    new = clock.advance(prev)
    return new, streak_count(new) >= required_ticks


# --------------------------------------------------------------------------------------------
# Carry state: step size, EWMA, negative-carry accumulation
# --------------------------------------------------------------------------------------------


def hysteresis_step_hours(
    *,
    now_ms: int,
    last_step_ms: int,
    opened_ms: int,
    dt_hours: float,
    dt_cap_hours: float,
    profile: CarryExitProfile,
) -> float:
    """Hours since the position's last exit-state update (falling back to its open, then the tick ``dt``)."""
    if last_step_ms > 0:
        return max(0.0, min(dt_cap_hours, (now_ms - last_step_ms) / MS_PER_HOUR))
    opened_ok = opened_ms > 0 and (now_ms >= opened_ms if profile.step_from_open_inclusive else now_ms > opened_ms)
    if opened_ok:
        return max(0.0, min(dt_cap_hours, (now_ms - opened_ms) / MS_PER_HOUR))
    if profile.step_uncapped_fallback:
        return max(0.0, dt_hours)
    if dt_hours > 0.0:
        return min(dt_cap_hours, float(dt_hours))
    return 1.0


def held_hours(*, stored_hours: float, opened_ms: int, now_ms: int, step_hours: float) -> float:
    """Hours in position: wall clock since ``opened_ms``; only a position without it adds the tick step.

    Adding steps counted a missing-quote stretch twice: once while it lasted, once on the first quoted tick.
    """
    if opened_ms > 0:
        return round(max(stored_hours, (now_ms - opened_ms) / MS_PER_HOUR), 2)
    return round(stored_hours + step_hours, 2)


def ewma_alpha(step_hours: float, half_life_hours: float) -> float:
    """Blend weight of a new sample after ``step_hours`` with an e-folding time of ``half_life_hours`` (>= 1h)."""
    return 1.0 - math.exp(-step_hours / max(half_life_hours, 1.0)) if step_hours > 0.0 else 0.0


def ewma_update(prev: float, value: float, *, step_hours: float, half_life_hours: float) -> float:
    alpha = ewma_alpha(step_hours, half_life_hours)
    return alpha * value + (1.0 - alpha) * prev


def accumulate_negative_carry(
    *,
    streak_hours: float,
    cum_bleed_usd: float,
    live_apr_pct: float,
    notional_usd: float,
    step_hours: float,
) -> tuple[float, float]:
    """``(hours of uninterrupted negative carry, USD bled over them)``; any non-negative tick resets both."""
    if live_apr_pct < 0.0:
        return (
            streak_hours + step_hours,
            cum_bleed_usd + notional_usd * (abs(live_apr_pct) / 100.0) * (step_hours / HOURS_PER_YEAR),
        )
    return 0.0, 0.0


# --------------------------------------------------------------------------------------------
# Exit economics and minimum hold
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class SoftExitEconomics:
    bleed_8h_usd: float
    expected_holding_loss_usd: float
    # Holding through the review window would lose more than ``exit_cost_bleed_ratio x`` the exit cost.
    cost_justified: bool
    # Paid back, or the sleeve does not lock unpaid positions (``payback_bleed_exit_cost_ratio <= 0``).
    payback_lock_ok: bool
    # Negative carry bleeds more over 8h than ``payback_bleed_exit_cost_ratio x`` the exit cost.
    bleed_override: bool


def soft_exit_economics(
    *,
    notional_usd: float,
    live_apr_pct: float,
    est_exit_cost_usd: float,
    paid_back: bool,
    exit_review_window_hours: float,
    exit_cost_bleed_ratio: float,
    payback_bleed_exit_cost_ratio: float,
) -> SoftExitEconomics:
    bleed_8h = notional_usd * (abs(min(0.0, live_apr_pct)) / 100.0) * (8.0 / HOURS_PER_YEAR)
    holding_loss = (
        notional_usd
        * (max(0.0, -live_apr_pct) / 100.0)
        * (max(1.0, float(exit_review_window_hours)) / HOURS_PER_YEAR)
    )
    return SoftExitEconomics(
        bleed_8h_usd=bleed_8h,
        expected_holding_loss_usd=holding_loss,
        cost_justified=holding_loss > max(0.0, float(exit_cost_bleed_ratio)) * est_exit_cost_usd,
        payback_lock_ok=paid_back or payback_bleed_exit_cost_ratio <= 0.0,
        bleed_override=(
            payback_bleed_exit_cost_ratio > 0.0
            and live_apr_pct < 0.0
            and bleed_8h > payback_bleed_exit_cost_ratio * est_exit_cost_usd
        ),
    )


def soft_exit_economics_for(
    cfg: CarryExitConfig, *, notional_usd: float, live_apr_pct: float, est_exit_cost_usd: float, paid_back: bool
) -> SoftExitEconomics:
    return soft_exit_economics(
        notional_usd=notional_usd,
        live_apr_pct=live_apr_pct,
        est_exit_cost_usd=est_exit_cost_usd,
        paid_back=paid_back,
        exit_review_window_hours=cfg.exit_review_window_hours,
        exit_cost_bleed_ratio=cfg.exit_cost_bleed_ratio,
        payback_bleed_exit_cost_ratio=cfg.payback_bleed_exit_cost_ratio,
    )


# Stand-in for a maintenance margin the venue does not publish. At the fund's $12k slot the real rates are mostly
# 0.3-1% and reach 5% on a few thin coins (24 Dec 2026), so it errs towards an early liquidation for most coins.
FALLBACK_LEG_MMR = 0.025


def leg_maintenance_margin_rate(max_leverage: float | None) -> float:
    """Maintenance margin of a leg as a share of its notional: half the initial margin at the coin's maximum
    leverage (Hyperliquid's rule), ``FALLBACK_LEG_MMR`` when the venue does not report that leverage."""
    return 0.5 / max(1.0, float(max_leverage)) if max_leverage else FALLBACK_LEG_MMR


def estimate_payback_hours(*, round_trip_cost_usd: float, notional_usd: float, carry_apr_pct: float) -> float | None:
    """Hours of ``carry_apr_pct`` on ``notional_usd`` that pay back the round trip; ``None`` if not computable."""
    hourly = notional_usd * (carry_apr_pct / 100.0) / HOURS_PER_YEAR
    if round_trip_cost_usd > 0.0 and hourly > 1e-9:
        return round_trip_cost_usd / hourly
    return None


def payback_min_hold_hours(est_payback_hours: float, *, mult: float, cap_hours: float = 72.0) -> float:
    """Minimum hold that lets a position earn back ``mult x`` its estimated payback (0 when disabled)."""
    if mult > 0.0 and est_payback_hours > 0.0:
        return min(cap_hours, float(mult) * est_payback_hours)
    return 0.0


def low_apr_required_ticks(*, exit_apr_pct: float, exit_confirm_ticks: int, min_negative_exit_ticks: int) -> int:
    """Confirmations a low-APR soft exit needs; a non-positive exit threshold also waits ``min_negative_exit_ticks``."""
    if exit_apr_pct <= 0.0:
        return max(1, exit_confirm_ticks, min_negative_exit_ticks)
    return max(1, exit_confirm_ticks)


# --------------------------------------------------------------------------------------------
# Hard flip and soft APR decay
# --------------------------------------------------------------------------------------------


def is_emergency_flip(live_apr_pct: float, emergency_flip_apr_pct: float) -> bool:
    """Carry flipped so far negative that the position closes on this tick, without confirmation."""
    return live_apr_pct <= emergency_flip_apr_pct


def evaluate_hard_flip(
    live_apr_pct: float,
    prev_streak: object,
    *,
    hard_flip_apr_pct: float,
    confirm_ticks: int,
    clock: StreakClock,
    reason: str,
    defer: bool = False,
    min_ticks: int = 1,
    allow_exit: bool = True,
    qualifies: bool = True,
) -> ExitDecision:
    """Confirmed hard flip: ``live <= hard_flip_apr_pct`` on ``max(min_ticks, confirm_ticks)`` spaced ticks."""
    streak, confirmed = confirm_streak(
        prev_streak,
        qualifies=qualifies and live_apr_pct <= hard_flip_apr_pct,
        clock=clock,
        required_ticks=max(min_ticks, confirm_ticks),
        defer=defer,
    )
    exit_now = confirmed and allow_exit
    return ExitDecision(exit=exit_now, reason=reason if exit_now else "", streaks={"hard_flip_streak": streak})


def soft_decay_exit_allowed(
    *,
    confirmed: bool,
    economics: SoftExitEconomics,
    hours_held: float,
    min_hold_hours: float,
    live_apr_pct: float,
    require_cost_or_ewma: bool,
    payback_bleed_exit_cost_ratio: float,
    profile: CarryExitProfile,
) -> bool:
    """Low-APR soft exit gate once the low-APR streak is ``confirmed``."""
    if not confirmed:
        return False
    if require_cost_or_ewma:
        return economics.cost_justified and (
            (economics.payback_lock_ok and hours_held >= min_hold_hours) or economics.bleed_override
        )
    hold_ok = hours_held >= min_hold_hours
    if profile.negative_apr_skips_min_hold:
        hold_ok = hold_ok or (live_apr_pct < 0.0 and payback_bleed_exit_cost_ratio <= 0.0)
    return (economics.payback_lock_ok and hold_ok) or economics.bleed_override


@dataclass(frozen=True)
class SoftDecayInputs:
    live_apr_pct: float
    ewma_apr_pct: float
    hours_held: float
    min_hold_hours: float
    ewma_exit_apr_pct: float
    exit_apr_pct: float
    exit_confirm_ticks: int
    min_negative_exit_ticks: int
    require_cost_or_ewma: bool
    payback_bleed_exit_cost_ratio: float
    economics: SoftExitEconomics


def soft_decay_inputs(
    cfg: CarryExitConfig,
    *,
    live_apr_pct: float,
    ewma_apr_pct: float,
    hours_held: float,
    min_hold_hours: float,
    economics: SoftExitEconomics,
) -> SoftDecayInputs:
    return SoftDecayInputs(
        live_apr_pct=live_apr_pct,
        ewma_apr_pct=ewma_apr_pct,
        hours_held=hours_held,
        min_hold_hours=min_hold_hours,
        ewma_exit_apr_pct=cfg.ewma_exit_apr_pct,
        exit_apr_pct=cfg.exit_apr_pct,
        exit_confirm_ticks=cfg.exit_confirm_ticks,
        min_negative_exit_ticks=cfg.min_negative_exit_ticks,
        require_cost_or_ewma=cfg.require_cost_or_ewma_for_soft_exit,
        payback_bleed_exit_cost_ratio=cfg.payback_bleed_exit_cost_ratio,
        economics=economics,
    )


def evaluate_soft_decay(
    inp: SoftDecayInputs,
    *,
    prev_ewma_streak: object,
    prev_low_streak: object,
    clock: StreakClock,
    profile: CarryExitProfile,
    reason: str,
    defer: bool = False,
    combo_basis_bps: float | None = None,
    combo_max_hold_hours: float = 0.0,
) -> ExitDecision:
    """Soft APR decay: the carry EWMA fell to ``ewma_exit_apr_pct`` or live APR stayed below ``exit_apr_pct``.

    ``defer`` (settlement blackout, off-hours underlying) holds both streaks. ``combo_basis_bps``
    marks a basis-carry combo (cross_dex), which exits on basis convergence or its max hold instead.
    """
    econ = inp.economics
    if inp.ewma_apr_pct <= inp.ewma_exit_apr_pct:
        streak, confirmed = confirm_streak(
            prev_ewma_streak, qualifies=True, clock=clock, required_ticks=max(1, inp.exit_confirm_ticks), defer=defer
        )
        exit_now = (
            confirmed
            and inp.hours_held >= inp.min_hold_hours
            and (not profile.ewma_decay_requires_payback_lock or econ.payback_lock_ok or econ.bleed_override)
        )
        return ExitDecision(exit=exit_now, reason=reason if exit_now else "", streaks={"ewma_exit_streak": streak})
    if inp.live_apr_pct < inp.exit_apr_pct:
        req = low_apr_required_ticks(
            exit_apr_pct=inp.exit_apr_pct,
            exit_confirm_ticks=inp.exit_confirm_ticks,
            min_negative_exit_ticks=inp.min_negative_exit_ticks,
        )
        streak, confirmed = confirm_streak(prev_low_streak, qualifies=True, clock=clock, required_ticks=req, defer=defer)
        streaks = {"ewma_exit_streak": None, "low_apr_streak": streak}
        if combo_basis_bps is not None:
            converged = combo_basis_bps <= 1.0
            if inp.require_cost_or_ewma:
                exit_now = confirmed and ((converged and econ.cost_justified) or inp.hours_held >= combo_max_hold_hours)
            else:
                exit_now = confirmed and (converged or inp.hours_held >= combo_max_hold_hours)
            combo_reason = (
                f"combo_converged({combo_basis_bps:+.1f}bps)" if converged else f"combo_max_hold({inp.hours_held:.1f}h)"
            )
            return ExitDecision(exit=exit_now, reason=combo_reason if exit_now else "", streaks=streaks)
        exit_now = soft_decay_exit_allowed(
            confirmed=confirmed,
            economics=econ,
            hours_held=inp.hours_held,
            min_hold_hours=inp.min_hold_hours,
            live_apr_pct=inp.live_apr_pct,
            require_cost_or_ewma=inp.require_cost_or_ewma,
            payback_bleed_exit_cost_ratio=inp.payback_bleed_exit_cost_ratio,
            profile=profile,
        )
        return ExitDecision(exit=exit_now, reason=reason if exit_now else "", streaks=streaks)
    return ExitDecision(streaks={"ewma_exit_streak": None, "low_apr_streak": None})


# --------------------------------------------------------------------------------------------
# Two-tier negative-carry hysteresis
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class HysteresisInputs:
    live_apr_pct: float
    ewma_12h_apr_pct: float
    hours_held: float
    # ``cfg.min_hold_hours_before_soft_exit`` (drives the strict 24h guard) and the effective soft hold.
    cfg_min_hold_hours: float
    soft_min_hold_hours: float
    exit_ewma_half_life_hours: float
    exit_ewma_apr_threshold: float
    neg_carry_hours: float
    neg_carry_bleed_usd: float
    hysteresis_min_neg_hours: float
    hysteresis_bleed_exit_cost_ratio: float
    est_exit_cost_usd: float
    paid_back: bool
    economics: SoftExitEconomics
    payback_bleed_exit_cost_ratio: float
    require_cost_or_ewma: bool
    ewma_exit_apr_pct: float
    exit_apr_pct: float


def hysteresis_inputs(
    cfg: CarryExitConfig,
    *,
    live_apr_pct: float,
    ewma_12h_apr_pct: float,
    hours_held: float,
    soft_min_hold_hours: float,
    neg_carry_hours: float,
    neg_carry_bleed_usd: float,
    est_exit_cost_usd: float,
    paid_back: bool,
    economics: SoftExitEconomics,
) -> HysteresisInputs:
    return HysteresisInputs(
        live_apr_pct=live_apr_pct,
        ewma_12h_apr_pct=ewma_12h_apr_pct,
        hours_held=hours_held,
        cfg_min_hold_hours=cfg.min_hold_hours_before_soft_exit,
        soft_min_hold_hours=soft_min_hold_hours,
        exit_ewma_half_life_hours=cfg.exit_ewma_half_life_hours,
        exit_ewma_apr_threshold=cfg.exit_ewma_apr_threshold,
        neg_carry_hours=neg_carry_hours,
        neg_carry_bleed_usd=neg_carry_bleed_usd,
        hysteresis_min_neg_hours=cfg.hysteresis_min_neg_hours,
        hysteresis_bleed_exit_cost_ratio=cfg.hysteresis_bleed_exit_cost_ratio,
        est_exit_cost_usd=est_exit_cost_usd,
        paid_back=paid_back,
        economics=economics,
        payback_bleed_exit_cost_ratio=cfg.payback_bleed_exit_cost_ratio,
        require_cost_or_ewma=cfg.require_cost_or_ewma_for_soft_exit,
        ewma_exit_apr_pct=cfg.ewma_exit_apr_pct,
        exit_apr_pct=cfg.exit_apr_pct,
    )


def strict_24h_guard(*, cfg_min_hold_hours: float, exit_ewma_half_life_hours: float) -> bool:
    """A >= 24h soft hold or 24h exit EWMA also gates the hysteresis on hold time and an inverted EWMA."""
    return cfg_min_hold_hours >= 24.0 or exit_ewma_half_life_hours >= 24.0


def two_tier_hysteresis_hit(inp: HysteresisInputs, *, profile: CarryExitProfile) -> bool:
    """cex_dex / cross_dex: sustained negative carry either bled the exit cost or inverted the 12h EWMA."""
    strict = strict_24h_guard(
        cfg_min_hold_hours=inp.cfg_min_hold_hours, exit_ewma_half_life_hours=inp.exit_ewma_half_life_hours
    )
    hold_ok = (not strict) or (inp.hours_held >= inp.soft_min_hold_hours)
    inverted = inp.ewma_12h_apr_pct < inp.exit_ewma_apr_threshold
    econ = inp.economics
    payback_ok = (
        (inp.payback_bleed_exit_cost_ratio <= 0.0) or inp.paid_back or econ.bleed_override
        if profile.hysteresis_requires_payback
        else True
    )
    neg_long_enough = inp.neg_carry_hours >= float(inp.hysteresis_min_neg_hours)
    bled_exit_cost = inp.neg_carry_bleed_usd >= inp.hysteresis_bleed_exit_cost_ratio * max(
        inp.est_exit_cost_usd, MIN_EXIT_COST_USD
    )
    bleed_hit = hold_ok and payback_ok and ((not strict) or inverted) and neg_long_enough and bled_exit_cost
    ewma_extra_ok = (
        (
            not inp.require_cost_or_ewma
            or inp.ewma_12h_apr_pct <= inp.ewma_exit_apr_pct
            or econ.cost_justified
            or bled_exit_cost
        )
        if profile.hysteresis_ewma_needs_cost_or_decay
        else True
    )
    ewma_hit = hold_ok and payback_ok and inverted and neg_long_enough and ewma_extra_ok
    return bool(bleed_hit or ewma_hit)


def confirmed_bleed_hysteresis_hit(inp: HysteresisInputs, *, hard_flip_confirmed: bool) -> bool:
    """hip3: a confirmed hard flip, or negative carry that bled the exit cost *and* is cost-justified."""
    strict = strict_24h_guard(
        cfg_min_hold_hours=inp.cfg_min_hold_hours, exit_ewma_half_life_hours=inp.exit_ewma_half_life_hours
    )
    econ = inp.economics
    hold_ok = (not strict) or (inp.hours_held >= inp.cfg_min_hold_hours)
    payback_ok = (inp.payback_bleed_exit_cost_ratio <= 0.0) or inp.paid_back or econ.bleed_override
    inverted = inp.ewma_12h_apr_pct < inp.exit_ewma_apr_threshold
    neg_long_enough = inp.neg_carry_hours >= float(inp.hysteresis_min_neg_hours)
    bled_exit_cost = inp.neg_carry_bleed_usd >= (
        inp.hysteresis_bleed_exit_cost_ratio * max(inp.est_exit_cost_usd, MIN_EXIT_COST_USD)
    )
    ewma_bleed_ok = hold_ok and payback_ok and inverted and bled_exit_cost and econ.cost_justified
    sustained_neg_bleed_ok = (
        hold_ok
        and payback_ok
        and ((not strict) or inverted)
        and neg_long_enough
        and bled_exit_cost
        and econ.cost_justified
        and inp.live_apr_pct < inp.exit_apr_pct
    )
    post_hold_ok = inp.hours_held >= inp.cfg_min_hold_hours and inp.paid_back and neg_long_enough and inverted
    return bool(hard_flip_confirmed or ewma_bleed_ok or sustained_neg_bleed_ok or post_hold_ok)


def funding_hysteresis_hit(
    *,
    live_apr_pct: float,
    ewma_12h_apr_pct: float,
    hours_held: float,
    soft_min_hold_hours: float,
    exit_ewma_apr_threshold: float,
    neg_carry_hours: float,
    neg_carry_bleed_usd: float,
    notional_usd: float,
    hysteresis_min_neg_hours: float,
    hysteresis_bleed_exit_cost_ratio: float,
    hysteresis_min_cum_bleed_bps: float,
    est_exit_cost_usd: float,
    bleed_allows_pre_payback_exit: bool,
) -> bool:
    """spot_perp: negative funding bled the exit cost (or a bps floor), or inverted the 12h EWMA.

    Below -20% APR the EWMA hit needs no minimum negative stretch; otherwise >= 2h.
    """
    cum_bleed_bps = (neg_carry_bleed_usd / max(notional_usd, 1.0)) * 1e4
    bleed_hit = (
        neg_carry_hours >= float(hysteresis_min_neg_hours)
        and neg_carry_bleed_usd >= hysteresis_bleed_exit_cost_ratio * max(est_exit_cost_usd, MIN_EXIT_COST_USD)
    ) or (hysteresis_min_cum_bleed_bps > 0.0 and cum_bleed_bps >= hysteresis_min_cum_bleed_bps)
    ewma_hit = (
        ewma_12h_apr_pct < exit_ewma_apr_threshold
        and neg_carry_hours >= max(2.0 if live_apr_pct > -20.0 else 0.0, float(hysteresis_min_neg_hours))
        and (
            hours_held >= soft_min_hold_hours
            or (
                bleed_allows_pre_payback_exit
                and (
                    live_apr_pct <= -20.0
                    or neg_carry_bleed_usd
                    >= max(0.35, hysteresis_bleed_exit_cost_ratio) * max(est_exit_cost_usd, MIN_EXIT_COST_USD)
                )
            )
        )
    )
    return bool(bleed_hit or ewma_hit)


# --------------------------------------------------------------------------------------------
# Sustained negative spread (cross_dex)
# --------------------------------------------------------------------------------------------


def evaluate_sustained_negative(
    *,
    live_apr_pct: float,
    ewma_apr_pct: float,
    hours_held: float,
    neg_carry_hours: float,
    prev_streak: object,
    clock: StreakClock,
    sustained_negative_apr_pct: float,
    sustained_negative_ewma_max_apr_pct: float,
    sustained_negative_min_hold_hours: float,
    sustained_negative_confirm_ticks: int,
    two_tier_hysteresis: bool,
    hysteresis_min_neg_hours: float,
) -> ExitDecision:
    """Clearly negative carry that persists past the soft-exit guards and a slow EWMA."""
    streak, confirmed = confirm_streak(
        prev_streak,
        qualifies=live_apr_pct <= float(sustained_negative_apr_pct),
        clock=clock,
        required_ticks=max(1, int(sustained_negative_confirm_ticks)),
    )
    ewma_collapsed = ewma_apr_pct <= float(sustained_negative_ewma_max_apr_pct)
    hyst_bleed_hours = bool(
        two_tier_hysteresis
        and neg_carry_hours >= max(float(sustained_negative_min_hold_hours), float(hysteresis_min_neg_hours))
    )
    exit_now = (
        confirmed
        and hours_held >= max(0.0, float(sustained_negative_min_hold_hours))
        and (ewma_collapsed or hyst_bleed_hours)
    )
    reason = f"sustained_neg_spread({live_apr_pct:+.1f}%,ewma={ewma_apr_pct:+.1f}%)" if exit_now else ""
    return ExitDecision(exit=exit_now, reason=reason, streaks={"sustained_neg_streak": streak})


# --------------------------------------------------------------------------------------------
# Underwater ROE on locked capital vs Tier-0
# --------------------------------------------------------------------------------------------


def locked_roe_apr_pct(carry_apr_pct: float, *, notional_usd: float, locked_capital_usd: float) -> float:
    """Carry APR on one leg's notional restated as APR on the capital the position locks."""
    return (carry_apr_pct * notional_usd) / locked_capital_usd


def underwater_carry_apr_pct(
    *,
    profile: CarryExitProfile,
    ewma_apr_pct: float,
    live_apr_pct: float,
    ewma_12h_apr_pct: float,
    hours_held: float,
    min_hold_hours: float,
) -> float:
    """Carry APR the underwater rule judges (see ``CarryExitProfile.underwater_basis``)."""
    if profile.underwater_basis == "min_ewma_live_after_hold":
        # The slower of EWMA / live once the position is >= 24h old, the EWMA alone before.
        return min(ewma_apr_pct, live_apr_pct) if hours_held >= max(24.0, float(min_hold_hours)) else ewma_apr_pct
    if profile.underwater_basis == "max_ewma_live":
        return max(ewma_apr_pct, live_apr_pct)
    return ewma_12h_apr_pct


def tier0_benchmark_apr_pct(
    *, profile: CarryExitProfile, reserve_benchmark_apr_pct: float, idle_cash_apr_pct: float | None
) -> float:
    """Tier-0 APR an underwater position is compared against (see ``CarryExitProfile.tier0_mode``)."""
    if profile.tier0_mode == "max_reserve_idle":
        return max(float(idle_cash_apr_pct or 0.0), reserve_benchmark_apr_pct)
    if reserve_benchmark_apr_pct > 0.0:
        return float(reserve_benchmark_apr_pct)
    if idle_cash_apr_pct is not None and idle_cash_apr_pct > 0.0:
        return float(idle_cash_apr_pct)
    return DEFAULT_TIER0_APR_PCT


def underwater_shortfall_usd(
    *, tier0_apr_pct: float, roe_apr_pct: float, locked_capital_usd: float, horizon_days: float
) -> float:
    """USD the locked capital would earn over ``horizon_days`` more in Tier-0 than in this position."""
    return max(0.0, tier0_apr_pct - roe_apr_pct) / 100.0 * (horizon_days / 365.0) * locked_capital_usd


def underwater_roe_qualifies(
    *,
    roe_apr_pct: float,
    tier0_apr_pct: float,
    gap_apr_pct: float,
    hours_held: float,
    min_hold_hours: float,
    shortfall_usd: float,
    est_exit_cost_usd: float,
    cost_mult: float,
    paid_back: bool,
    profile: CarryExitProfile,
) -> bool:
    """ROE on locked capital trails Tier-0 by more than ``gap_apr_pct`` and the shortfall pays for the exit."""
    cost_ok = (not profile.underwater_cost_gate) or (
        shortfall_usd > max(1.0, float(cost_mult)) * max(est_exit_cost_usd, MIN_EXIT_COST_USD)
    )
    if profile.paid_back_waives_underwater_cost:
        cost_ok = paid_back or cost_ok
    return hours_held >= min_hold_hours and roe_apr_pct < (tier0_apr_pct - float(gap_apr_pct)) and cost_ok


def evaluate_underwater_roe(
    *,
    qualifies: bool,
    prev_streak: object,
    clock: StreakClock,
    confirm_ticks: int,
    reason: str,
    defer: bool = False,
) -> ExitDecision:
    """Spaced confirmation of :func:`underwater_roe_qualifies` (cex_dex / cross_dex / spot_perp streak)."""
    streak, confirmed = confirm_streak(
        prev_streak, qualifies=qualifies, clock=clock, required_ticks=max(1, confirm_ticks), defer=defer
    )
    return ExitDecision(exit=confirmed, reason=reason if confirmed else "", streaks={"underwater_roe_streak": streak})


# --------------------------------------------------------------------------------------------
# Opportunity switch (slot rotation)
# --------------------------------------------------------------------------------------------


def slot_underwater_vs_tier0(
    *, carry_apr_pct: float, notional_usd: float, locked_capital_usd: float, tier0_apr_pct: float
) -> bool:
    """An open slot earns less than Tier-0, on locked capital or as raw carry APR (rotation candidate)."""
    live_roe = (carry_apr_pct * notional_usd) / locked_capital_usd
    return bool((live_roe - float(tier0_apr_pct)) < 0.0 or carry_apr_pct <= float(tier0_apr_pct))


def rotation_excess_carry_usd(
    *,
    notional_usd: float,
    carry_apr_pct: float,
    carry_discount: float,
    locked_capital_usd: float,
    idle_apr_frac: float,
) -> float:
    """Annual discounted carry above what the slot's locked capital would earn idle; the lowest slot rotates out."""
    return notional_usd * (carry_apr_pct * (1.0 - carry_discount) / 100.0) - locked_capital_usd * idle_apr_frac


def switch_payback_hours(*, switch_cost_usd: float, net_annual_uplift_usd: float) -> float:
    """Hours of the net carry uplift that pay back closing the old slot and opening the new one."""
    if net_annual_uplift_usd > 1e-9:
        return switch_cost_usd / (net_annual_uplift_usd / HOURS_PER_YEAR)
    return float("inf")


# --------------------------------------------------------------------------------------------
# Settlement-timing overlay
# --------------------------------------------------------------------------------------------

SETTLEMENT_OVERLAY_EXEMPT_PREFIXES: tuple[str, ...] = ("hard_", "split_margin_", "missing_")


def settlement_overlay_may_defer(reason: str, *, extra_exempt_prefixes: tuple[str, ...] = ()) -> bool:
    """Only soft exits wait for a better funding settlement; hard / liquidation / missing exits never do."""
    return not str(reason).startswith(SETTLEMENT_OVERLAY_EXEMPT_PREFIXES + extra_exempt_prefixes)


__all__ = [
    "CEX_DEX_EXIT",
    "CROSS_DEX_EXIT",
    "DEFAULT_TIER0_APR_PCT",
    "EXIT_PROFILES",
    "HIP3_EXIT",
    "HOURS_PER_YEAR",
    "KEEP",
    "SPOT_PERP_EXIT",
    "CarryExitConfig",
    "CarryExitProfile",
    "ExitDecision",
    "HysteresisInputs",
    "SoftDecayInputs",
    "SoftExitEconomics",
    "StreakClock",
    "accumulate_negative_carry",
    "apply_streaks",
    "confirm_streak",
    "confirmed_bleed_hysteresis_hit",
    "estimate_payback_hours",
    "evaluate_hard_flip",
    "evaluate_soft_decay",
    "evaluate_sustained_negative",
    "evaluate_underwater_roe",
    "ewma_alpha",
    "ewma_update",
    "funding_hysteresis_hit",
    "held_hours",
    "hysteresis_inputs",
    "hysteresis_step_hours",
    "is_emergency_flip",
    "leg_maintenance_margin_rate",
    "locked_roe_apr_pct",
    "low_apr_required_ticks",
    "payback_min_hold_hours",
    "rotation_excess_carry_usd",
    "settlement_overlay_may_defer",
    "slot_underwater_vs_tier0",
    "soft_decay_exit_allowed",
    "soft_decay_inputs",
    "soft_exit_economics",
    "soft_exit_economics_for",
    "strict_24h_guard",
    "switch_payback_hours",
    "tier0_benchmark_apr_pct",
    "two_tier_hysteresis_hit",
    "underwater_carry_apr_pct",
    "underwater_roe_qualifies",
    "underwater_shortfall_usd",
]
