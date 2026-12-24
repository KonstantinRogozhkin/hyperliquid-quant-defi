"""Shared entry gates of the carry paper sleeves (cex_dex, cross_dex, hip3, spot_perp).

Pure functions with explicit inputs, in the style of ``lifecycle`` (the exit rules): carry
half-life estimators, the breakeven round-trip cost and payback hours, the payback cap, the
half-life / breakeven ratio, the soft-persistence starter settings and streak sanitization.
Each sleeve still owns its gate order and records its own rejection reasons.

What differs between the sleeves is listed in ``CarryEntryProfile`` (one preset per sleeve,
each sleeve module exposes it as ``ENTRY_PROFILE``); ``tests/test_carry_entry_parity.py`` pins
that table, so changing a sleeve's entry behaviour is a deliberate edit of it.

Kept in the sleeves on purpose: gate order, which rejection is recorded first, ``gated_stats``,
cross_dex combo bookkeeping, cex_dex squeeze / fast-track / thin-venue logic, hip3 clean-key
qualification, external streak bootstrap and re-entry confirmation, and the whole spot_perp
entry model (funding AR(1) half-life, locked-ROE / HLP hurdle). Reserve-benchmark and Tier-0
floor lookups read snapshots, so they live in ``hl_quant.apps.carry_entry`` (``alpha`` is pure).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import math
import statistics
from typing import Any, Literal

from hl_quant.common.num import as_int

HOURS_PER_YEAR = 8760.0


# --------------------------------------------------------------------------- divergences


@dataclass(frozen=True, slots=True)
class CarryEntryProfile:
    """How one sleeve's entry gates differ from the others (documentation and dispatch)."""

    name: str
    # Which spread qualifies a streak tick.
    streak_qualifier: Literal["live_ge_entry", "clean_key", "live_ge_venue_entry", "scanner_eligible"]
    # ``update_streak_map`` options: decay on a miss, and whether misses keep their entry.
    streak_decay: Literal["none", "config", "always"]
    streak_keeps_non_qualifying: bool
    # Spacing of the spread history samples that feed the half-life estimator.
    history_spacing: Literal["effective_jitter", "raw", "none"]
    half_life_estimator: Literal["ar1_zero_origin", "ar1_zero_origin_shelf", "funding_ar1"]
    half_life_gate_bypassed_by_fast_track: bool
    # The soft-persistence starter must clear a Tier-0 locked-ROE floor before the book check.
    soft_starter_tier0_floor: bool
    # Payback cap: ``auto`` picks the maker / taker cap and relaxes it on a streak; ``fixed`` is one value.
    payback_cap: Literal["auto", "fixed"]
    # Legs whose maker-first role selects the taker payback cap (``auto`` only).
    taker_cap_maker_legs: Literal["either", "hyperliquid", "none"]
    # Extra round-trip bps in the credited breakeven cost unless both legs enter as ALO makers.
    credit_taker_extra_bps: float
    # APR the payback uses: the spread, or min(spread, EWMA) under the net-entry guard.
    breakeven_apr: Literal["spread", "min_spread_ewma_if_guard", "directional_funding"]
    # A separate ``net ROE > 0`` check on the full (uncredited) round trip.
    net_roe_positive_gate: bool
    # Mean-reversion discount and basis credit default in the sleeve's config.
    default_discount: float | None
    default_credit_basis: bool | None


CEX_DEX_ENTRY = CarryEntryProfile(
    name="cex_dex",
    streak_qualifier="live_ge_venue_entry",
    streak_decay="config",
    streak_keeps_non_qualifying=False,
    history_spacing="effective_jitter",
    half_life_estimator="ar1_zero_origin",
    half_life_gate_bypassed_by_fast_track=True,
    soft_starter_tier0_floor=True,
    payback_cap="auto",
    taker_cap_maker_legs="hyperliquid",
    credit_taker_extra_bps=2.0,
    breakeven_apr="spread",
    net_roe_positive_gate=False,
    default_discount=0.35,
    default_credit_basis=False,
)
CROSS_DEX_ENTRY = CarryEntryProfile(
    name="cross_dex",
    streak_qualifier="live_ge_entry",
    streak_decay="none",
    streak_keeps_non_qualifying=False,
    history_spacing="effective_jitter",
    half_life_estimator="ar1_zero_origin",
    half_life_gate_bypassed_by_fast_track=False,
    soft_starter_tier0_floor=True,
    payback_cap="auto",
    taker_cap_maker_legs="either",
    credit_taker_extra_bps=0.0,
    breakeven_apr="spread",
    net_roe_positive_gate=True,
    default_discount=0.0,
    default_credit_basis=True,
)
HIP3_ENTRY = CarryEntryProfile(
    name="hip3",
    streak_qualifier="clean_key",
    streak_decay="none",
    streak_keeps_non_qualifying=False,
    history_spacing="raw",
    half_life_estimator="ar1_zero_origin_shelf",
    half_life_gate_bypassed_by_fast_track=False,
    soft_starter_tier0_floor=False,
    payback_cap="fixed",
    taker_cap_maker_legs="none",
    credit_taker_extra_bps=0.0,
    breakeven_apr="min_spread_ewma_if_guard",
    net_roe_positive_gate=False,
    default_discount=0.0,
    default_credit_basis=True,
)
SPOT_PERP_ENTRY = CarryEntryProfile(
    name="spot_perp",
    streak_qualifier="scanner_eligible",
    streak_decay="always",
    streak_keeps_non_qualifying=True,
    history_spacing="none",
    half_life_estimator="funding_ar1",
    half_life_gate_bypassed_by_fast_track=True,
    soft_starter_tier0_floor=False,
    payback_cap="fixed",
    taker_cap_maker_legs="none",
    credit_taker_extra_bps=0.0,
    breakeven_apr="directional_funding",
    net_roe_positive_gate=False,
    default_discount=None,
    default_credit_basis=None,
)
ENTRY_PROFILES = {p.name: p for p in (CEX_DEX_ENTRY, CROSS_DEX_ENTRY, HIP3_ENTRY, SPOT_PERP_ENTRY)}


# --------------------------------------------------------------------------- streaks and starter


def sanitize_streak_val(raw_s: object) -> Any:
    """A stored streak: the spaced ``{n, first_ms, last_inc_ms}`` dict or a legacy bare count."""
    if isinstance(raw_s, dict):
        return {
            "n": max(0, as_int(raw_s.get("n"), 0)),
            "first_ms": max(0, as_int(raw_s.get("first_ms"), 0)),
            "last_inc_ms": max(0, as_int(raw_s.get("last_inc_ms"), 0)),
        }
    return max(0, as_int(raw_s, 0))


@dataclass(frozen=True, slots=True)
class SoftPersistenceSettings:
    enabled: bool
    starter_scale: float
    hurdle_mult: float


def resolve_soft_persistence(
    *,
    enable_override: bool | None,
    scale_override: float | None,
    hurdle_mult_override: float | None,
    cfg_enabled: bool | None,
    cfg_scale: float,
    cfg_hurdle_mult: float,
    env_enabled: Callable[[], bool],
) -> SoftPersistenceSettings:
    """Tick argument, else config, else the environment flag (read only when both are ``None``)."""
    enabled = (
        bool(enable_override)
        if enable_override is not None
        else (bool(cfg_enabled) if cfg_enabled is not None else env_enabled())
    )
    scale = max(0.05, min(1.0, float(scale_override if scale_override is not None else cfg_scale)))
    hurdle = max(1.0, float(hurdle_mult_override if hurdle_mult_override is not None else cfg_hurdle_mult))
    return SoftPersistenceSettings(enabled=enabled, starter_scale=scale, hurdle_mult=hurdle)


# --------------------------------------------------------------------------- spread EWMA

# ``ewma_alpha`` was set for the original 4h cadence (0.35 / 0.45 = a 6.4h / 4.6h half-life). The ticks
# now run every 30 minutes, so its weight follows the elapsed time instead of the number of ticks.
SPREAD_EWMA_ALPHA_HOURS = 4.0


def spread_ewma_weight(alpha: float, *, prev_ms: int, now_ms: int) -> float:
    """Weight of the live spread in its EWMA after ``now_ms - prev_ms``; ``alpha`` itself without a previous tick."""
    base = max(0.05, min(1.0, float(alpha)))
    if prev_ms <= 0 or now_ms <= prev_ms:
        return base
    return 1.0 - (1.0 - base) ** ((now_ms - prev_ms) / (SPREAD_EWMA_ALPHA_HOURS * 3_600_000.0))


# --------------------------------------------------------------------------- payback


def mean_reversion_discount(raw: float) -> float:
    """Funding mean-reversion haircut on the spread APR, clamped to [0, 0.9]."""
    return max(0.0, min(0.9, float(raw)))


def breakeven_rt_cost_bps(
    *,
    credit_basis: bool,
    rt_fee_bps: float,
    slip_bps: float,
    basis_bps: float,
    credit_cap_bps: float,
    extra_bps: float = 0.0,
    credit_extra_bps: float = 0.0,
) -> float:
    """Round-trip cost (bps) the funding must pay back before the pair is in profit.

    ``credit_basis``: a favourable entry basis offsets the cost (half of it, capped at one leg's fee,
    floored at -50 bps) and the slippage counts once; otherwise only an adverse basis adds to the
    cost and the slippage counts on both the entry and the exit. ``extra_bps`` is the book-mark
    divergence cost; ``credit_extra_bps`` is added in the credited branch only (cex_dex taker legs).
    """
    if credit_basis:
        eff_basis = (0.5 * basis_bps) if basis_bps > 0 else basis_bps
        credit = min(max(float(eff_basis), -50.0), credit_cap_bps)
        return max(1.0, rt_fee_bps + 1.0 * slip_bps + extra_bps + credit_extra_bps - credit)
    adverse_basis = min(0.0, float(basis_bps))
    return max(1.0, rt_fee_bps + 2.0 * slip_bps + extra_bps - max(-50.0, adverse_basis))


def breakeven_hours(rt_cost_bps: float, apr_pct: float, discount: float) -> tuple[float, float]:
    """``(hours to pay back rt_cost_bps, discounted APR)``; ``inf`` when the discounted APR is ~0."""
    eff_apr = max(0.0, apr_pct * (1.0 - discount))
    hourly_bps = eff_apr / (HOURS_PER_YEAR * 100.0) * 1e4
    return ((rt_cost_bps / hourly_bps) if hourly_bps > 1e-9 else float("inf")), eff_apr


def payback_cap_hours(
    *,
    explicit_hours: float | None,
    taker_hours: float,
    auto_hours: float,
    taker_leg_is_maker_first: bool,
    streak: int,
    starter_used: bool,
    streak_relaxed_hours: float,
) -> float:
    """Payback cap of the ``auto`` sleeves: an explicit cap wins; otherwise the taker cap when the
    maker-first leg makes the other leg a taker, else the maker cap, relaxed to
    ``streak_relaxed_hours`` once a non-starter pair has a 2-tick streak."""
    cap = (
        float(explicit_hours)
        if explicit_hours is not None
        else (float(taker_hours) if taker_leg_is_maker_first else auto_hours)
    )
    if (
        explicit_hours is None
        and cap > 0.0
        and streak >= 2
        and (not starter_used)
        and float(streak_relaxed_hours) > cap
    ):
        cap = float(streak_relaxed_hours)
    return cap


# --------------------------------------------------------------------------- half-life


def half_life_to_breakeven_ratio(half_life_hours: float, breakeven_hours_: float) -> float:
    return half_life_hours / max(breakeven_hours_, 1e-6)


def half_life_gate_rejects(ratio: float, min_ratio: float) -> bool:
    return min_ratio > 0.0 and ratio < min_ratio


def estimate_carry_half_life_hours(
    samples: list[list[float]] | list[tuple[float, float]] | None,
    *,
    spread_apr: float,
    ewma_apr: float | None = None,
    default_half_life_hours: float = 72.0,
    min_samples: int = 6,
    explicit_half_life_hours: float | None = None,
    entry_apr_pct: float | None = None,
) -> float:
    """Estimate expected carry spread half-life in hours via uncentered zero-origin AR(1) + shelf guard."""
    if explicit_half_life_hours is not None and math.isfinite(float(explicit_half_life_hours)) and float(explicit_half_life_hours) > 0.0:
        return float(explicit_half_life_hours)
    prior = max(1.0, float(default_half_life_hours))
    clean: list[tuple[float, float]] = []
    for item in samples or ():
        if isinstance(item, (list, tuple)) and len(item) >= 2:
            raw_ts, raw_apr = item[0], item[1]
            if raw_ts is None or raw_apr is None or isinstance(raw_ts, bool) or isinstance(raw_apr, bool) or type(raw_ts).__name__ in ("bool", "bool_") or type(raw_apr).__name__ in ("bool", "bool_"):
                continue
            try:
                ts_v, apr_v = float(raw_ts), float(raw_apr)
            except (TypeError, ValueError):
                continue
            if math.isfinite(ts_v) and math.isfinite(apr_v):
                clean.append((ts_v, apr_v))
    if len(clean) < max(2, int(min_samples)):
        if ewma_apr is not None and math.isfinite(float(ewma_apr)) and spread_apr > 1e-6:
            if float(ewma_apr) < 0.75 * spread_apr:
                ratio = max(0.15, min(1.0, max(0.0, float(ewma_apr)) / spread_apr))
                return round(max(4.0, prior * ratio), 3)
        return round(prior, 3)

    clean.sort(key=lambda kv: kv[0])
    dts = [(clean[i][0] - clean[i - 1][0]) / 3_600_000.0 for i in range(1, len(clean)) if clean[i][0] > clean[i - 1][0]]
    dt_h = float(statistics.median(dts)) if dts else 4.0
    dt_h = max(0.25, dt_h)
    vals = [v for _, v in clean]
    mu = sum(vals) / len(vals)
    var = sum((v - mu) ** 2 for v in vals) / len(vals)
    std = math.sqrt(max(0.0, var))
    if var <= 1e-6 or (abs(mu) > 1e-6 and std <= 0.10 * abs(mu) and vals[-1] >= 0.85 * abs(mu)):
        return round(prior, 3)

    y_pos = [max(0.0, v) for v in vals]
    if y_pos[-1] <= 1e-9:
        return round(max(0.5, dt_h), 3)
    num = sum(y_pos[i - 1] * y_pos[i] for i in range(1, len(y_pos)))
    den = sum(y_pos[i - 1] ** 2 for i in range(1, len(y_pos)))
    if den <= 1e-9:
        emp_hl = max(0.5, dt_h)
    else:
        phi = num / den
        if phi >= 0.995:
            emp_hl = min(240.0, max(prior, dt_h * len(vals)))
        elif phi <= 0.0:
            emp_hl = max(0.5, dt_h)
        else:
            emp_hl = max(0.5, min(240.0, -dt_h * math.log(2.0) / math.log(phi)))

    span_h = max(dt_h * len(vals), (clean[-1][0] - clean[0][0]) / 3_600_000.0)
    eff_entry = float(entry_apr_pct) if (entry_apr_pct is not None and float(entry_apr_pct) > 0.0) else 0.0
    if eff_entry > 0.0 and len(vals) >= 12:
        frac_above = sum(1 for v in vals if v >= eff_entry) / float(len(vals))
        if mu >= 1.5 * eff_entry and frac_above >= 0.75 and vals[-1] >= eff_entry:
            emp_hl = max(emp_hl, min(240.0, max(24.0, span_h)))
    return round(max(0.5, min(240.0, emp_hl)), 3)


def estimate_carry_half_life_hours_shelf(
    samples: list[list[float]] | list[tuple[float, float]] | None,
    *,
    spread_apr: float,
    ewma_apr: float | None = None,
    default_half_life_hours: float = 72.0,
    min_samples: int = 6,
    explicit_half_life_hours: float | None = None,
    shrink_short_samples: bool = False,
    entry_apr_pct: float | None = None,
) -> float:
    """Estimate expected carry spread half-life in hours via uncentered zero-origin AR(1) + shelf guard."""
    if explicit_half_life_hours is not None and math.isfinite(float(explicit_half_life_hours)) and float(explicit_half_life_hours) > 0.0:
        return float(explicit_half_life_hours)
    prior = max(1.0, float(default_half_life_hours))
    clean: list[tuple[float, float]] = []
    for item in samples or ():
        if isinstance(item, (list, tuple)) and len(item) >= 2:
            raw_ts, raw_apr = item[0], item[1]
            if raw_ts is None or raw_apr is None or isinstance(raw_ts, bool) or isinstance(raw_apr, bool) or type(raw_ts).__name__ in ("bool", "bool_") or type(raw_apr).__name__ in ("bool", "bool_"):
                continue
            try:
                ts_v, apr_v = float(raw_ts), float(raw_apr)
            except (TypeError, ValueError):
                continue
            if math.isfinite(ts_v) and math.isfinite(apr_v):
                clean.append((ts_v, apr_v))
    clean.sort(key=lambda kv: kv[0])
    vals = [v for _, v in clean]
    dts = [(clean[i][0] - clean[i - 1][0]) / 3_600_000.0 for i in range(1, len(clean)) if clean[i][0] > clean[i - 1][0]]
    dt_h = float(statistics.median(dts)) if dts else 4.0
    dt_h = max(0.25, dt_h)
    span_h = (
        max(dt_h * len(vals), (clean[-1][0] - clean[0][0]) / 3_600_000.0)
        if len(clean) >= 2
        else 0.0
    )
    mu = (sum(vals) / len(vals)) if vals else 0.0
    eff_entry = float(entry_apr_pct) if (entry_apr_pct is not None and float(entry_apr_pct) > 0.0) else 0.0
    shelf_floor_h = 0.0
    if eff_entry > 0.0 and vals and vals[-1] >= eff_entry:
        frac_above = sum(1 for v in vals if v >= eff_entry) / float(len(vals))
        ewma_ok = ewma_apr is None or (math.isfinite(float(ewma_apr)) and float(ewma_apr) >= eff_entry)
        if len(vals) >= 12 and mu >= 1.5 * eff_entry and frac_above >= 0.75:
            shelf_floor_h = min(240.0, max(24.0, 2.0 * span_h))
        elif len(vals) >= 6 and span_h >= 6.0 and ewma_ok and mu >= 1.25 * eff_entry and frac_above >= 0.75:
            shelf_floor_h = min(240.0, max(18.0, 2.0 * span_h))

    if len(clean) < max(2, int(min_samples)):
        if shelf_floor_h > 0.0:
            return round(max(prior, shelf_floor_h), 3)
        if ewma_apr is not None and math.isfinite(float(ewma_apr)) and spread_apr > 1e-6:
            if float(ewma_apr) < 0.75 * spread_apr:
                ratio = max(0.15, min(1.0, max(0.0, float(ewma_apr)) / spread_apr))
                return round(max(4.0, prior * ratio), 3)
        return round(prior, 3)

    var = sum((v - mu) ** 2 for v in vals) / len(vals)
    std = math.sqrt(max(0.0, var))
    if var <= 1e-6 or (abs(mu) > 1e-6 and std <= 0.10 * abs(mu) and vals[-1] >= 0.85 * abs(mu)):
        return round(max(prior, shelf_floor_h), 3)

    y_pos = [max(0.0, v) for v in vals]
    if y_pos[-1] <= 1e-9:
        emp_hl = max(0.5, dt_h)
    else:
        num = sum(y_pos[i - 1] * y_pos[i] for i in range(1, len(y_pos)))
        den = sum(y_pos[i - 1] ** 2 for i in range(1, len(y_pos)))
        if den <= 1e-9:
            emp_hl = max(0.5, dt_h)
        else:
            phi = num / den
            if phi >= 0.995:
                emp_hl = min(240.0, max(prior, dt_h * len(vals)))
            elif phi <= 0.0:
                emp_hl = max(0.5, dt_h)
            else:
                emp_hl = max(0.5, min(240.0, -dt_h * math.log(2.0) / math.log(phi)))

    if shrink_short_samples and len(vals) < 24:
        # Reduce finite-sample Kendall negative bias in short AR(1) windows by shrinking smoothly toward prior.
        w_emp = max(0.0, min(1.0, len(vals) / 24.0))
        emp_hl = w_emp * emp_hl + (1.0 - w_emp) * prior
    if shelf_floor_h > 0.0:
        emp_hl = max(emp_hl, shelf_floor_h)
    return round(max(0.5, min(240.0, emp_hl)), 3)
