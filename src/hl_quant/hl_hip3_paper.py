"""Read-only HIP-3 Cross-Builder Paper Tracker with Split-Margin & Oracle-Divergence Guardrails.

Zero orders placed. Tracks live dual-leg HIP-3 builder-perp arbitrage (`xyz` × `io` × `para`)
on HyperCore L1 with realistic execution accounting:
- **Zero-Bridge, Builder-Specific Fees:** uses live per-builder `est_taker_fee_bps` (or maker)
  derived from `growthMode` and `deployerFeeScale` (e.g. `1.8 bps` entry / `3.6 bps` RT taker
  when both legs are in Growth Mode).
- **Split-Margin Accounting:** each HIP-3 builder DEX clears and margins independently (no
  cross-DEX netting), so each pair locks `2 * leg_notional / per_leg_leverage` margin.
- **Oracle-Divergence & Persistence Guards:** refuses entries with `oracle_risk_warning` or
  `oracle_divergence_bps > max_oracle_div_bps`, requires `clean_streak >= min_clean_streak`
  (unchanged legs, no gaps), and emergency-exits if deployer oracles decouple beyond
  `exit_oracle_div_bps`.
- **Isolated-Market Sizing Discipline:** halves notional (`isolated_slot_scale = 0.5`) on
  `onlyIsolated` builder legs (or skips them entirely when `allow_only_isolated=False`).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import html
import json
import math
import os
from pathlib import Path
import statistics
import time
from typing import Any

import httpx
from hl_quant.common.http import make_client

from hl_quant import cross_dex_scanner as cds
from hl_quant import hl_hip3_builder_arb as hip3
from hl_quant import persistence_clock as pc
from hl_quant.storage.paper_ledger import (
    commit_paper_tick,
    read_paper_state,
    serialized_tick,
)
from hl_quant.alpha.carry.entry_economics import CarryAdmission, net_locked_roe
from hl_quant.alpha.carry import lifecycle as lc
from hl_quant.execution_stress import compute_top5_book_depth_usd, plan_concave_child_slices
from hl_quant.hl_payback import (
    accrue_idle_cash_reserve_yield,
    apply_idle_cash_reserve_sweep_to_state,
    compute_carry_net_roe_apr,
    resolve_live_reserve_benchmark_apr,
)
from hl_quant.hl_telemetry_diagnostics import (
    finalize_closed_position_timeline,
    record_gate_rejection,
    update_position_excursion,
)
from hl_quant.persistence_clock import streak_count, update_streak_map
from hl_quant.common.num import as_float, as_int, opt_finite_float


# Exit-rule divergences of this sleeve, see ``hl_quant.alpha.carry.lifecycle``.
EXIT_PROFILE = lc.HIP3_EXIT
NAV_GUARD_CONFIRM_MS = 3_600_000


@dataclass(frozen=True, slots=True)
class Hip3PaperConfig:
    starting_capital_usd: float = 50_000.0
    max_slots: int = 5
    slot_notional_usd: float = 5_000.0  # per leg on Cross markets -> $10k gross pair
    isolated_slot_scale: float = 0.5  # half clip ($2.5k/leg) on onlyIsolated builder legs
    per_leg_leverage: float = 2.0  # independent HIP-3 DEX margin: $2.5k/DEX = $5k total margin per $5k/leg pair
    max_margin_utilization: float = 0.80  # keep >= 20% free equity buffer
    min_leg_vol_usd: float = 200_000.0
    entry_apr_pct: float = 20.0  # matches frontier_persistence clean streak bar
    exit_apr_pct: float = -5.0  # hysteresis soft check only below -5%
    min_clean_streak: int = 2  # consecutive clean same-direction ticks required to open
    max_oracle_div_bps: float = 15.0  # reject pairs with single-tick builder oracle divergence > 15 bps
    max_median_oracle_div_bps: float = 5.0  # F6: reject pairs with rolling median oracle divergence > 5 bps
    oracle_div_history_window: int = 24  # rolling window for median oracle divergence
    oracle_div_allowlist: tuple[str, ...] = ("SKHX", "AAOI", "UNITREE", "TTWO")  # F6 allowlist
    exit_oracle_div_bps: float = 35.0  # emergency exit if oracles diverge > 35 bps while held
    max_l2_slip_bps: float = 6.0  # reject thin builder books with > 6 bps L2 VWAP slip (ALO Growth Mode >=25% APR scales to 10 bps)
    min_exec_basis_bps: float = -5.0  # refuse entries starting deep underwater on L2 basis
    max_book_mark_divergence_bps: float = 15.0  # reject stale/async L2 book vs mark basis divergence
    max_payback_hours: float = 72.0  # Live runner sets 24.0h; 72h default preserves unit-test compatibility
    use_taker_fees: bool = False  # F11: default to passive ALO maker fees
    use_passive_alo: bool = True  # F11: route entry & normal exit through Post-Only Maker (ALO)
    passive_urgency: float = 0.6
    passive_horizon_sec: float = 30.0
    allow_only_isolated: bool = True  # track both Cross and half-sized Isolated pairs in paper
    max_missing_ticks: int = 3  # tolerate transient missing market before force-closing
    min_streak_spacing_hours: float = 3.5  # local clean streak advances at most once per 4h window
    min_hold_hours_before_soft_exit: float = 8.0  # avoid closing positive-carry slots on a single 1h print < exit_apr_pct
    hard_flip_apr_pct: float = -20.0  # F7: confirmed negative funding flip threshold (%)
    emergency_flip_apr_pct: float = -50.0  # F7: 1-tick immediate exit on deep negative funding flip
    hard_flip_confirm_ticks: int = 3  # F7: consecutive negative-flip ticks when > emergency_flip_apr_pct
    ewma_exit_apr_pct: float = -18.0  # F7: EWMA(12h) sustained inversion exit threshold (%)
    exit_ewma_half_life_hours: float = 12.0  # F7: EWMA half-life (12-24h)
    exit_review_window_hours: float = 8.0  # F7: review window for expected holding loss vs exit cost
    exit_cost_bleed_ratio: float = 1.0  # F7: close soft exit only if holding loss > ratio * exit_cost
    require_cost_or_ewma_for_soft_exit: bool = True  # F7: suppress zero/mild negative churn
    payback_bleed_exit_cost_ratio: float = 0.0  # > 0 suppresses pre-payback negative-APR exit if 8h bleed < ratio * exit_cost
    enable_two_tier_exit_hysteresis: bool = False  # Suppress single-tick near-zero / mild negative funding exits
    hysteresis_min_neg_hours: int = 5  # Consecutive negative-carry hours required before soft hysteresis exit
    hysteresis_bleed_exit_cost_ratio: float = 1.0  # Cumulative negative bleed vs exit cost threshold
    exit_ewma_apr_threshold: float = -10.0  # EWMA(12h) sustained negative carry threshold (%)
    oracle_div_confirm_ticks: int = 1  # consecutive oracle-divergence ticks required unless > extreme_oracle_div_mult
    extreme_oracle_div_mult: float = 2.5  # immediate 1-tick exit when live_ora > exit_oracle_div_bps * mult
    # Cross-venue mark basis can blow out while builder oracles still agree (EWY 2026-12-14: +274 bps
    # past entry, -$98 basis MTM against +$47 funding). Close when the basis widens this far beyond the
    # executed entry basis; 0 disables. Confirm over consecutive ticks unless the move is extreme.
    exit_basis_widen_bps: float = 150.0
    basis_widen_confirm_ticks: int = 2
    extreme_basis_widen_mult: float = 2.0
    # After a protective exit (basis blowout, oracle divergence) the underlying stays dislocated for
    # hours: EWY was reopened 74 min after its basis stop at a 597 bps basis. Block the base symbol
    # on every venue pair for this long; 0 disables.
    protective_exit_reentry_cooldown_hours: float = 24.0
    # Refuse entries whose mark basis is already this dislocated (short leg rich by > N bps): the
    # funding spread there is a symptom of the dislocation, not carry. 0 disables.
    max_entry_basis_bps: float = 150.0
    defer_off_hours_soft_exits: bool = False  # avoid panic-closing into closed underlying cash sessions (KRX / US overnight)
    exit_confirm_ticks: int = 1  # consecutive low/mildly-negative APR ticks before soft exit
    max_tick_nav_jump_pct: float = 8.0  # Bounded NAV sanity guard
    block_off_hours_entries: bool = True  # block new TradFi entries during underlying off-hours (KRX closed / US overnight / weekend)
    crowded_short_convexity_bonus_apr_pct: float = 3.0  # tie-break bonus when long equity leg earns <= -25% crowded short funding
    crowded_short_funding_apr_threshold: float = -25.0
    # Churn-killing breakeven & hysteresis parameters
    credit_entry_basis_in_breakeven: bool = True  # Live runner sets False to treat favorable entry basis as a free option
    funding_mean_reversion_discount: float = 0.0  # Live runner sets 0.35 to discount live spread APR in breakeven calc
    ewma_alpha: float = 0.35  # Per-pair EWMA spread smoothing across ticks
    use_ewma_entry_gate: bool = True  # Gate new entries on EWMA spread >= entry_apr_pct
    min_half_life_to_breakeven_ratio: float = 2.5  # F8: Expected_Half_Life / Breakeven_Hours >= 2.5
    default_expected_half_life_hours: float = 72.0  # F8: cold-start prior half-life (hours)
    half_life_min_samples: int = 6  # Minimum samples before AR(1) overrides cold-start prior (CLI sets 16)
    shrink_short_half_life: bool = False  # CLI sets True: empirical-Bayes shrink AR(1) half-life toward prior when samples < 24
    apr_history_window: int = 48  # F8: rolling APR samples per pair for AR(1) half-life estimation
    min_negative_exit_ticks: int = 2  # Confirm true negative-funding inversion (< exit_apr_pct) over >= 2 ticks
    switch_uplift_apr_pct: float = 25.0  # Post-payback opportunity switching minimum APR uplift
    switch_max_payback_hours: float = 24.0  # Post-payback opportunity switching max payback hours
    premium_contradiction_bps: float = 25.0  # Block entry if short-leg mark-oracle premium contradicts funding direction
    min_leg_oi_usd: float = 0.0  # Optional static OI floor (disabled by default; dynamic OI sizing used instead)
    max_leg_oi_share: float = 0.0  # > 0 caps leg notional at N * min(short_oi, long_oi) (0.025 in prod)
    min_oi_scaled_notional_usd: float = 500.0
    enable_underwater_roe_exit: bool = False  # Passive ALO exit when 12h EWMA ROE trails Tier-0
    underwater_roe_min_hold_hours: float = 24.0
    underwater_roe_gap_apr_pct: float = 3.0
    underwater_roe_exit_cost_mult: float = 1.5
    underwater_roe_horizon_days: float = 14.0
    underwater_roe_confirm_ticks: int = 3
    underwater_off_hours_bypass_hours: float = 48.0
    require_growth_mode: bool = False  # Live CLI sets True to only enter both_growth_mode == True pairs
    basis_mean_reversion_weight: float = 0.0  # Live CLI sets 0.25 to reward positive mark-capped basis in ranking
    idle_cash_lending_apr_pct: float | None = None  # None auto-resolves live Tier-0 APR via resolve_live_reserve_benchmark_apr
    margin_buffer_share: float = 0.10  # F4: retain <= 10% free cash buffer when positions open (0.0075 in prod)
    min_tick_interval_ms: int = 0  # 0 preserves hourly idempotency; >0 enables sub-hourly cadence
    min_roe_excess_over_reserve_apr_pct: float = 0.0
    reserve_benchmark_apr_pct: float = 0.0
    roe_hurdle_amort_days: float = 14.0
    child_clip_usd: float = 0.0
    enable_concave_child_slicing: bool = False  # CLI sets True: deploy full slot via concave slices sized on child_clip_usd L2 check
    concave_impact_eta: float = 0.55
    replenishment_half_life_sec: float = 15.0
    max_slice_exec_sec: float = 180.0
    enable_lighter_rwa: bool = False  # Cross-venue HIP-3 Growth Mode x Lighter RWA (0.00 bps Standard fee)
    enable_variational_rwa: bool = False  # Cross-venue HIP-3 Growth Mode x Variational Omni RWA (0.00 bps RFQ)
    allowed_dexes: tuple[str, ...] = ()  # Non-empty restricts candidate scan to allowed builder DEXes (e.g. ("xyz", "io", "para"))
    alo_adverse_selection_half_spread_mult: float = 0.0  # > 0 (e.g. 0.5) charges mult * (s_half_sp + l_half_sp) on ALO entries/exits
    payback_funding_only: bool = False  # True requires pure cum_funding_usd (excluding noisy basis MTM) for payback_achieved
    allow_liquid_us_overnight_entries: bool = False  # Opt-in: allow US_OVERNIGHT entries on non-KRX liquid equities with tight oracle & strong carry
    liquid_us_overnight_max_oracle_div_bps: float = 10.0
    liquid_us_overnight_min_spread_apr_pct: float = 50.0
    allow_weekend_extreme_carry_entries: bool = False  # Opt-in: allow 0.35x US_WEEKEND entries on extreme persistent carry with tight oracle
    weekend_slot_scale: float = 0.35
    weekend_max_oracle_div_bps: float = 8.0
    weekend_min_persistent_spread_apr_pct: float = 120.0
    weekend_min_persistence_hours: float = 6.0
    # Opt-in H3 stepped soft-persistence starter clip (default False; honors HL_ENABLE_SOFT_PERSISTENCE_ENTRY)
    enable_soft_persistence_entry: bool | None = None
    soft_persistence_starter_scale: float = 0.35
    soft_persistence_hurdle_mult: float = 1.25
    # Clean ALO Growth-Mode soft-persistence starter (streak=1 at 0.35x when APR >= 20% & basis/liquidity clean)
    enable_alo_soft_starter: bool = True
    alo_soft_starter_scale: float = 0.35
    alo_soft_starter_min_apr_pct: float = 20.0
    # Calibrated oracle-div cap (never > 15.0 bps) for illiquid equity/commodity HIP-3 perps at >= 25% APR
    equity_carry_oracle_div_cap_bps: float = 15.0
    equity_carry_oracle_div_min_apr_pct: float = 25.0

    @property
    def use_alo_maker_active(self) -> bool:
        return bool(self.use_passive_alo and not self.use_taker_fees)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _soft_persistence_env_enabled() -> bool:
    return os.environ.get("HL_ENABLE_SOFT_PERSISTENCE_ENTRY", "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def _book_half_spread_bps(raw_book: Any) -> float:
    """Extract BBO half-spread (bps) from raw ``(bids, asks)`` L2 book; returns ``0.0`` if unavailable."""
    if not (isinstance(raw_book, (tuple, list)) and len(raw_book) == 2):
        return 0.0
    bids, asks = raw_book[0], raw_book[1]
    if not (isinstance(bids, (list, tuple)) and isinstance(asks, (list, tuple)) and bids and asks):
        return 0.0
    try:
        b0, a0 = bids[0], asks[0]
        bb = float(b0["px"] if isinstance(b0, dict) else b0[0])
        ba = float(a0["px"] if isinstance(a0, dict) else a0[0])
    except (TypeError, ValueError, KeyError, IndexError):
        return 0.0
    if not (math.isfinite(bb) and math.isfinite(ba) and bb > 0.0 and ba > bb):
        return 0.0
    mid = 0.5 * (bb + ba)
    return max(0.0, ((ba - bb) / (2.0 * mid)) * 1e4)


def _is_rfq_venue_market(mkt: hip3.Hip3BuilderMarket | None) -> bool:
    if mkt is None:
        return False
    return str(getattr(mkt, "dex", "") or "").strip().lower() == "variational" or str(
        getattr(mkt, "full_symbol", "") or ""
    ).startswith("variational:")


def _pos_has_rfq_leg(pos: dict[str, Any]) -> bool:
    return (
        str(pos.get("short_symbol") or "").startswith("variational:")
        or str(pos.get("long_symbol") or "").startswith("variational:")
        or str(pos.get("short_dex") or "").strip().lower() == "variational"
        or str(pos.get("long_dex") or "").strip().lower() == "variational"
    )


def _leg_rfq_vwap_slip_bps(raw_book: Any, *, side: str, clip_usd: float) -> float:
    """Measure one-way crossing slip (bps vs book mid) for an OLP RFQ venue like Variational."""
    if not (isinstance(raw_book, (tuple, list)) and len(raw_book) == 2):
        return 4.5
    bids_raw, asks_raw = raw_book[0], raw_book[1]
    if not (isinstance(bids_raw, (list, tuple)) and isinstance(asks_raw, (list, tuple)) and bids_raw and asks_raw):
        return 4.5
    bids: list[tuple[float, float]] = []
    asks: list[tuple[float, float]] = []
    for row in bids_raw:
        try:
            px = float(row["px"] if isinstance(row, dict) else row[0])
            sz = float(row["sz"] if isinstance(row, dict) else row[1])
            if math.isfinite(px) and math.isfinite(sz) and px > 0.0 and sz > 0.0:
                bids.append((px, sz))
        except (TypeError, ValueError, KeyError, IndexError):
            continue
    for row in asks_raw:
        try:
            px = float(row["px"] if isinstance(row, dict) else row[0])
            sz = float(row["sz"] if isinstance(row, dict) else row[1])
            if math.isfinite(px) and math.isfinite(sz) and px > 0.0 and sz > 0.0:
                asks.append((px, sz))
        except (TypeError, ValueError, KeyError, IndexError):
            continue
    if not bids or not asks:
        return 4.5
    bids.sort(key=lambda t: -t[0])
    asks.sort(key=lambda t: t[0])
    bb, ba = bids[0][0], asks[0][0]
    if ba < bb or bb <= 0.0:
        return 4.5
    mid = 0.5 * (bb + ba)
    levels = bids if side == "sell" else asks
    vwap, filled = cds.compute_book_vwap(levels, max(1.0, float(clip_usd)))
    if vwap is not None and filled > 0.0:
        slip = ((mid - vwap) / mid * 1e4) if side == "sell" else ((vwap - mid) / mid * 1e4)
        return round(max(0.0, slip), 4)
    return round(max(0.0, _book_half_spread_bps(raw_book)), 4)


def _sanitize_streak_val(raw_s: object) -> Any:
    if isinstance(raw_s, dict):
        return {
            "n": max(0, as_int(raw_s.get("n"), 0)),
            "first_ms": max(0, as_int(raw_s.get("first_ms"), 0)),
            "last_inc_ms": max(0, as_int(raw_s.get("last_inc_ms"), 0)),
        }
    return max(0, as_int(raw_s, 0))


PROTECTIVE_EXIT_REASONS = frozenset({"basis_blowout", "oracle_divergence"})


def _active_protective_blocks(raw: Any, now_ms: int) -> dict[str, int]:
    """Base symbols still blocked after a protective exit (``{base: until_ms}``), expired ones dropped."""
    if not isinstance(raw, dict):
        return {}
    return {str(k): as_int(v, 0) for k, v in raw.items() if as_int(v, 0) > now_ms}


def _advance_basis_widen(pos: dict[str, Any], cfg: Hip3PaperConfig) -> bool:
    """Count consecutive ticks with the mark basis widened past entry; True when the stop fires.

    The pair is short the rich leg, so it loses when ``short - long`` grows. Positions without an
    executed entry basis have no reference and are never stopped here.
    """
    entry_raw = pos.get("entry_exec_basis_bps")
    limit = float(cfg.exit_basis_widen_bps)
    widen = as_float(pos.get("live_mark_basis_bps"), float("nan")) - as_float(entry_raw, float("nan"))
    if entry_raw is None or limit <= 0.0 or not math.isfinite(widen) or widen <= limit:
        pos.pop("basis_widen_ticks", None)
        return False
    ticks = max(0, as_int(pos.get("basis_widen_ticks"), 0)) + 1
    pos["basis_widen_ticks"] = ticks
    return widen > limit * max(1.0, float(cfg.extreme_basis_widen_mult)) or ticks >= max(1, int(cfg.basis_widen_confirm_ticks))


def _sanitize_hip3_position(raw_pos: dict[str, Any], cfg: Hip3PaperConfig) -> dict[str, Any]:
    pos = dict(raw_pos)
    pos["opened_ms"] = max(0, as_int(pos.get("opened_ms"), 0))
    pos["last_accrual_ms"] = max(0, as_int(pos.get("last_accrual_ms"), 0))
    pos["clean_streak"] = max(0, as_int(pos.get("clean_streak"), 0))
    pos["missing_quote_ticks"] = max(0, as_int(pos.get("missing_quote_ticks"), 0))
    for streak_k in ("missing_streak", "oracle_div_streak", "hard_flip_streak", "ewma_exit_streak", "low_apr_streak"):
        if streak_k in pos:
            pos[streak_k] = _sanitize_streak_val(pos.get(streak_k))
    for opt_k in ("limit_px", "entry_short_limit_px", "entry_long_limit_px", "entry_alo_fill_prob", "mae_bps", "mfe_bps"):
        if opt_k in pos:
            pos[opt_k] = opt_finite_float(pos.get(opt_k))
    float_defaults: dict[str, float] = {
        "leg_notional_usd": cfg.slot_notional_usd,
        "short_qty": 0.0,
        "long_qty": 0.0,
        "short_notional_usd": 0.0,
        "long_notional_usd": 0.0,
        "net_delta_usd": 0.0,
        "margin_locked_usd": 0.0,
        "per_leg_leverage": cfg.per_leg_leverage,
        "hours_held": 0.0,
        "entry_short_px": 0.0,
        "entry_long_px": 0.0,
        "last_short_px": 0.0,
        "last_long_px": 0.0,
        "entry_spread_apr_pct": 0.0,
        "live_spread_apr_pct": 0.0,
        "ewma_spread_apr_pct": 0.0,
        "net_apr_split_margin_pct": 0.0,
        "entry_oracle_div_bps": 0.0,
        "live_oracle_div_bps": 0.0,
        "entry_fee_bps": 0.6,
        "entry_alo_adverse_bps": 0.0,
        "entry_l2_slip_bps": 2.0,
        "entry_exec_basis_bps": 0.0,
        "entry_credited_basis_bps": 0.0,
        "live_mark_basis_bps": 0.0,
        "entry_payback_hours": 0.0,
        "entry_expected_half_life_hours": cfg.default_expected_half_life_hours,
        "entry_hl_to_breakeven_ratio": 0.0,
        "entry_cost_usd": 0.0,
        "cum_cost_usd": 0.0,
        "cum_funding_usd": 0.0,
        "cum_short_funding_usd": 0.0,
        "cum_long_funding_usd": 0.0,
        "cum_basis_mtm_usd": 0.0,
        "net_pnl_usd": 0.0,
        "est_exit_cost_usd": 0.0,
        "liquidation_net_pnl_usd": 0.0,
        "neg_carry_streak_hours": 0.0,
        "neg_carry_cum_bleed_usd": 0.0,
        "ewma_12h_apr_pct": 0.0,
    }
    for fk, fdef in float_defaults.items():
        if fk in pos:
            pos[fk] = as_float(pos.get(fk), fdef)
    for k, v in list(pos.items()):
        if isinstance(v, float) and not math.isfinite(v):
            pos[k] = 0.0
    return pos


def _load_or_init_state(state_path: Path, cfg: Hip3PaperConfig) -> dict[str, Any]:
    st = read_paper_state(state_path)
    if st is not None:
        start_cap = as_float(st.get("starting_capital_usd"), cfg.starting_capital_usd)
        if start_cap <= 0.0:
            start_cap = cfg.starting_capital_usd
        st["starting_capital_usd"] = start_cap
        st["equity_usd"] = as_float(st.get("equity_usd"), start_cap)
        if not isinstance(st.get("clean_streaks"), dict):
            st["clean_streaks"] = {}
        raw_ewma = st.get("ewma_apr_by_key")
        st["ewma_apr_by_key"] = (
            {
                str(k): as_float(v, float("nan"))
                for k, v in raw_ewma.items()
                if math.isfinite(as_float(v, float("nan")))
            }
            if isinstance(raw_ewma, dict)
            else {}
        )
        raw_ora_h = st.get("oracle_div_history_by_key")
        st["oracle_div_history_by_key"] = (
            {
                str(k): [as_float(x, float("nan")) for x in v if math.isfinite(as_float(x, float("nan")))]
                for k, v in raw_ora_h.items()
                if isinstance(v, list)
            }
            if isinstance(raw_ora_h, dict)
            else {}
        )
        raw_med_ora = st.get("median_oracle_div_bps_by_key")
        st["median_oracle_div_bps_by_key"] = (
            {
                str(k): as_float(v, float("nan"))
                for k, v in raw_med_ora.items()
                if math.isfinite(as_float(v, float("nan")))
            }
            if isinstance(raw_med_ora, dict)
            else {}
        )
        raw_apr_h = st.get("apr_history_by_key")
        st["apr_history_by_key"] = (
            {
                str(k): [
                    [float(t_f), float(a_f)]
                    for row in v
                    if isinstance(row, (list, tuple)) and len(row) >= 2
                    for t_f, a_f in [(as_float(row[0], float("nan")), as_float(row[1], float("nan")))]
                    if math.isfinite(t_f) and math.isfinite(a_f)
                ]
                for k, v in raw_apr_h.items()
                if isinstance(v, list)
            }
            if isinstance(raw_apr_h, dict)
            else {}
        )
        raw_positions = st.get("positions")
        st["positions"] = (
            {
                str(b): _sanitize_hip3_position(p_v, cfg)
                for b, p_v in raw_positions.items()
                if isinstance(p_v, dict)
            }
            if isinstance(raw_positions, dict)
            else {}
        )
        st["cum_funding_usd"] = as_float(st.get("cum_funding_usd"), 0.0)
        st["cum_basis_mtm_usd"] = as_float(st.get("cum_basis_mtm_usd"), 0.0)
        st["cum_costs_usd"] = as_float(st.get("cum_costs_usd"), 0.0)
        st["closed_pairs_count"] = as_int(st.get("closed_pairs_count"), 0)
        st["payback_achieved_count"] = as_int(st.get("payback_achieved_count"), 0)
        st["nav_guard_triggers"] = as_int(st.get("nav_guard_triggers"), 0)
        st["nav_guard_triggered"] = bool(st.get("nav_guard_triggered", False))
        st["nav_guard_reason"] = str(st.get("nav_guard_reason") or "")
        ng_pend = as_int(st.get("nav_guard_pending_ms"), 0)
        st["nav_guard_pending_ms"] = ng_pend if ng_pend > 0 else None
        if st.get("nav_guard_pending_ret_pct") is not None:
            ng_ret = as_float(st.get("nav_guard_pending_ret_pct"), float("nan"))
            st["nav_guard_pending_ret_pct"] = ng_ret if math.isfinite(ng_ret) else None
        st["last_tick_ms"] = as_int(st.get("last_tick_ms"), 0)
        st["last_clamped_ms"] = as_int(st.get("last_clamped_ms"), 0)
        st["last_risk_check_ms"] = as_int(st.get("last_risk_check_ms"), 0)
        if not isinstance(st.get("gate_rejections"), dict):
            st["gate_rejections"] = {}
        if not isinstance(st.get("recent_gate_rejections"), list):
            st["recent_gate_rejections"] = []
        st["last_idle_accrual_ms"] = as_int(st.get("last_idle_accrual_ms"), st["last_tick_ms"])
        st["cum_idle_yield_usd"] = as_float(st.get("cum_idle_yield_usd"), 0.0)
        st["cum_tier0_lending_yield_usd"] = as_float(st.get("cum_tier0_lending_yield_usd"), st["cum_idle_yield_usd"])
        st["free_cash_usd"] = as_float(st.get("free_cash_usd"), st["equity_usd"])
        st["margin_buffer_usd"] = as_float(st.get("margin_buffer_usd"), 0.0)
        st["swept_treasury_usd"] = as_float(st.get("swept_treasury_usd"), 0.0)
        st["swept_to_treasury_usd"] = as_float(st.get("swept_to_treasury_usd"), 0.0)
        st["pooled_treasury_usd"] = as_float(st.get("pooled_treasury_usd"), 0.0)
        st.setdefault("in_centralized_treasury", False)
        st.setdefault("capital_pullback_on_signal", False)
        st["capital_pulled_back_usd"] = as_float(st.get("capital_pulled_back_usd"), 0.0)
        st["treasury_lending_apr_pct"] = as_float(
            st.get("treasury_lending_apr_pct"), float(cfg.idle_cash_lending_apr_pct or 0.0)
        )
        return st
    return {
        "starting_capital_usd": cfg.starting_capital_usd,
        "equity_usd": cfg.starting_capital_usd,
        "return_pct": 0.0,
        "margin_locked_usd": 0.0,
        "margin_utilization_pct": 0.0,
        "net_delta_usd": 0.0,
        "free_cash_usd": 0.0,
        "margin_buffer_usd": 0.0,
        "swept_treasury_usd": cfg.starting_capital_usd,
        "swept_to_treasury_usd": cfg.starting_capital_usd,
        "pooled_treasury_usd": cfg.starting_capital_usd,
        "in_centralized_treasury": True,
        "capital_pullback_on_signal": False,
        "capital_pulled_back_usd": 0.0,
        "treasury_lending_apr_pct": float(cfg.idle_cash_lending_apr_pct or 0.0),
        "cum_funding_usd": 0.0,
        "cum_basis_mtm_usd": 0.0,
        "cum_costs_usd": 0.0,
        "cum_idle_yield_usd": 0.0,
        "cum_tier0_lending_yield_usd": 0.0,
        "last_tick_ms": 0,
        "last_risk_check_ms": 0,
        "last_clamped_ms": 0,
        "last_idle_accrual_ms": 0,
        "ny_session": "",
        "positions": {},  # base_symbol -> position dict
        "clean_streaks": {},  # "BASE:short_sym->long_sym" -> consecutive clean ticks
        "ewma_apr_by_key": {},  # "BASE:short_sym->long_sym" -> smoothed EWMA spread APR (%)
        "oracle_div_history_by_key": {},  # "BASE:short_sym->long_sym" -> rolling oracle_div_bps list
        "median_oracle_div_bps_by_key": {},  # "BASE:short_sym->long_sym" -> rolling median oracle_div_bps
        "apr_history_by_key": {},  # "BASE:short_sym->long_sym" -> list[[ts_ms, spread_apr_pct]]
        "closed_pairs_count": 0,
        "payback_achieved_count": 0,
        "nav_guard_triggers": 0,
        "nav_guard_triggered": False,
        "nav_guard_reason": "",
        "nav_guard_pending_ms": None,
        "nav_guard_pending_ret_pct": None,
        "gate_rejections": {},
        "recent_gate_rejections": [],
    }


def _resolve_hip3_data_root(state_dir: Path) -> Path:
    parent = state_dir.parent
    if (parent / "hl_hyperevm_defi").exists() or (parent / "hl_hyperevm_yield_stack").exists():
        return parent
    if parent.name == "paper":
        gp = parent.parent
        if (gp / "hl_hyperevm_defi").exists() or (gp / "hl_hyperevm_yield_stack").exists():
            return gp
    return parent


def _is_oracle_median_blocked(
    base_symbol: str,
    med_oracle_div_bps: float,
    cfg: Hip3PaperConfig,
    *,
    effective_cap_bps: float | None = None,
) -> bool:
    cap = float(effective_cap_bps) if effective_cap_bps is not None else float(cfg.max_median_oracle_div_bps)
    if cap <= 0.0:
        return False
    allow = {str(s).strip().upper() for s in cfg.oracle_div_allowlist if str(s).strip()}
    if str(base_symbol or "").strip().upper() in allow:
        return False
    return med_oracle_div_bps > cap


def _effective_hip3_oracle_caps(
    opp: hip3.Hip3CrossBuilderOpp,
    cfg: Hip3PaperConfig,
) -> tuple[float, float]:
    """Resolve effective ``(max_oracle_div_bps, max_median_oracle_div_bps)`` never exceeding 15.0 bps."""
    base_ora = float(cfg.max_oracle_div_bps)
    base_med = float(cfg.max_median_oracle_div_bps)
    is_equity_or_cmdty = str(opp.base_symbol or "").strip().upper() not in hip3.CRYPTO_24X7_BASES
    if (
        cfg.use_alo_maker_active
        and cfg.require_growth_mode
        and is_equity_or_cmdty
        and not opp.oracle_risk_warning
        and float(opp.spread_apr_pct) >= float(cfg.equity_carry_oracle_div_min_apr_pct)
        and float(cfg.equity_carry_oracle_div_cap_bps) > base_ora
    ):
        cap_15 = min(15.0, float(cfg.equity_carry_oracle_div_cap_bps))
        eff_ora = max(base_ora, cap_15)
        eff_med = min(eff_ora, max(base_med, cap_15)) if base_med > 0.0 else base_med
        return eff_ora, eff_med
    return base_ora, base_med


def estimate_carry_half_life_hours(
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


def _load_external_clean_streaks(frontier_summary_path: Path | None) -> dict[str, int]:
    """Read verified zero-flip active clean streaks from ``hl_frontier_history/latest_summary.json``."""
    if frontier_summary_path is None or not frontier_summary_path.is_file():
        return {}
    try:
        raw = json.loads(frontier_summary_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    out: dict[str, int] = {}
    for row in raw.get("hip3_persistence") or []:
        if not isinstance(row, dict):
            continue
        if row.get("active_in_latest_tick") is False:
            continue
        if int(row.get("direction_flips", 0) or 0) > 0:
            continue
        base = str(row.get("base_symbol") or "").upper()
        short_sym = str(row.get("short_symbol") or "")
        long_sym = str(row.get("long_symbol") or "")
        streak = int(row.get("clean_streak", 0) or 0)
        if base and short_sym and long_sym and streak > 0:
            out[f"{base}:{short_sym}->{long_sym}"] = streak
    return out


def _leg_fee_bps(mkt: hip3.Hip3BuilderMarket, *, use_taker: bool) -> float:
    if use_taker:
        if mkt.growth_mode and mkt.est_taker_fee_bps == 4.5 and mkt.deployer_fee_scale == 1.0:
            return 0.90
        return float(mkt.est_taker_fee_bps)
    if mkt.growth_mode and mkt.est_maker_fee_bps == 1.5 and mkt.deployer_fee_scale == 1.0:
        return 0.30
    return float(mkt.est_maker_fee_bps)


def _pair_gross_notional_usd(pos: dict[str, Any]) -> float:
    s_n = opt_finite_float(pos.get("short_notional_usd"))
    l_n = opt_finite_float(pos.get("long_notional_usd"))
    if s_n is not None and l_n is not None:
        return max(0.0, s_n) + max(0.0, l_n)
    return 2.0 * max(0.0, as_float(pos.get("leg_notional_usd"), 0.0))


def settled_funding_by_position(
    client: Any,
    positions: dict[str, dict[str, Any]],
    symbols_of: Any,
    prev_ms: int,
    ts_ms: int,
    *,
    cap_hours: float | None = None,
    info_url: str = hip3.HL_INFO_URL,
) -> dict[Any, float]:
    """Realized ``fundingHistory`` rate sums per ``(start, symbol)`` and ``symbol``.

    ``symbols_of(pos)`` yields the HL symbols to fetch for a position. Symbols missing from the
    result (no history / unsupported) fall back to the snapshot rate in the caller.
    """
    if client is None or prev_ms <= 0 or not positions:
        return {}
    from hl_quant.hl_spot_perp_arb import fetch_settled_funding_sum

    by_start: dict[int, set[str]] = {}
    for pos in positions.values():
        start = pc.position_accrual_start_ms(pos, prev_ms)
        if cap_hours is not None and cap_hours > 0:
            # Same window as the snapshot-rate fallback used for the other leg (dt_cap_h), so equal
            # legs keep cancelling after a long gap.
            start = max(start, ts_ms - int(cap_hours * 3_600_000))
        if start > 0 and (ts_ms // 3_600_000) - (start // 3_600_000) > 0:
            by_start.setdefault(start, set()).update(str(s) for s in symbols_of(pos) if s)
    out: dict[Any, float] = {}
    for start, syms in by_start.items():
        try:
            fetched = fetch_settled_funding_sum(
                client, sorted(syms), start + 1, ts_ms, info_url=info_url, max_window_hours=cap_hours
            )
            for sym, val in fetched.items():
                out[sym] = val
                out[(start, sym)] = val
        except Exception:  # noqa: BLE001 - fall back to snapshot-rate accrual
            continue
    return out


@serialized_tick
def run_hip3_paper_tick(
    client: httpx.Client | None = None,
    *,
    state_dir: Path,
    cfg: Hip3PaperConfig = Hip3PaperConfig(),
    now_ms: int | None = None,
    markets: list[hip3.Hip3BuilderMarket] | None = None,
    book_fetcher: Any = None,
    frontier_summary_path: Path | None = None,
    exit_only: bool = False,
    net_entry_guard: bool = False,
    info_url: str = hip3.HL_INFO_URL,
    enable_soft_persistence_entry: bool | None = None,
    soft_persistence_starter_scale: float | None = None,
    soft_persistence_hurdle_mult: float | None = None,
) -> dict[str, Any]:
    """Run one idempotent HIP-3 cross-builder L2 paper tick and update the split-margin ledger."""
    eff_soft_persist_enabled = (
        bool(enable_soft_persistence_entry)
        if enable_soft_persistence_entry is not None
        else (
            bool(cfg.enable_soft_persistence_entry)
            if cfg.enable_soft_persistence_entry is not None
            else _soft_persistence_env_enabled()
        )
    )
    eff_soft_persist_scale = max(
        0.05,
        min(
            1.0,
            float(
                soft_persistence_starter_scale
                if soft_persistence_starter_scale is not None
                else cfg.soft_persistence_starter_scale
            ),
        ),
    )
    eff_soft_persist_hurdle_mult = max(
        1.0,
        float(
            soft_persistence_hurdle_mult
            if soft_persistence_hurdle_mult is not None
            else cfg.soft_persistence_hurdle_mult
        ),
    )
    ts_ms = int(now_ms if now_ms is not None else time.time() * 1000)
    ny_session = hip3.classify_ny_tradfi_session(ts_ms)
    state_dir.mkdir(parents=True, exist_ok=True)
    state_path = state_dir / "state.json"
    state = _load_or_init_state(state_path, cfg)

    prev_ms = as_int(state.get("last_tick_ms"), 0)
    prev_risk_ms = as_int(state.get("last_risk_check_ms"), 0)
    last_clamped_ms = as_int(state.get("last_clamped_ms"), 0)
    if exit_only:
        same_prev_hour = prev_risk_ms > 0 and (ts_ms <= prev_risk_ms or (ts_ms - prev_risk_ms) < 600_000)
        same_clamped_hour = (
            bool(state.get("nav_guard_pending_ms"))
            and last_clamped_ms > 0
            and (ts_ms <= last_clamped_ms or (ts_ms - last_clamped_ms) < 600_000)
        )
    elif int(cfg.min_tick_interval_ms) > 0:
        min_iv = int(cfg.min_tick_interval_ms)
        same_prev_hour = prev_ms > 0 and (ts_ms <= prev_ms or (ts_ms - prev_ms) < min_iv)
        same_clamped_hour = (
            bool(state.get("nav_guard_pending_ms"))
            and last_clamped_ms > 0
            and (ts_ms <= last_clamped_ms or (ts_ms - last_clamped_ms) < min_iv)
        )
    else:
        same_prev_hour = prev_ms > 0 and (ts_ms // 3_600_000) <= (prev_ms // 3_600_000)
        same_clamped_hour = (
            bool(state.get("nav_guard_pending_ms"))
            and last_clamped_ms > 0
            and (ts_ms // 3_600_000) <= (last_clamped_ms // 3_600_000)
        )
    if same_prev_hour or same_clamped_hour:
        pos_snap = state.get("positions") or {}
        gross_snap = round(sum(_pair_gross_notional_usd(p) for p in pos_snap.values()), 2)
        eq_snap = max(as_float(state.get("equity_usd"), cfg.starting_capital_usd), 1.0)
        return {
            "status": "duplicate_hour_skipped",
            "tick": {
                "ts_ms": ts_ms,
                "ny_session": ny_session,
                "dt_hours": 0.0,
                "equity_usd": state["equity_usd"],
                "liquidation_equity_usd": state.get("liquidation_equity_usd", state["equity_usd"]),
                "active_pairs": len(pos_snap),
                "gross_notional_usd": gross_snap,
                "gross_leverage": round(gross_snap / eq_snap, 3),
                "margin_locked_usd": state.get("margin_locked_usd", 0.0),
                "margin_utilization_pct": state.get("margin_utilization_pct", 0.0),
                "net_delta_usd": state.get("net_delta_usd", 0.0),
                "tick_funding_usd": 0.0,
                "tick_basis_mtm_usd": 0.0,
                "tick_costs_usd": 0.0,
                "tick_net_pnl_usd": 0.0,
                "opened_count": 0,
                "closed_count": 0,
                "nav_guard_triggered": bool(state.get("nav_guard_triggered", False)),
            },
            "state": state,
            "trades": [],
            "gated_stats": {},
            "markets_scanned": 0,
            "opps_evaluated": 0,
        }

    own_client = client is None and (markets is None or book_fetcher is None)
    http_client = client or (make_client(timeout=20.0, retries=2) if own_client else None)
    try:
        from hl_quant.hl_mm_avellaneda_stoikov import compute_passive_execution_quote

        if markets is None:
            assert http_client is not None
            _, live_markets = hip3.fetch_hip3_builders_and_markets(http_client, info_url=info_url, min_day_vol_usd=0.0)
            has_legacy_lighter_pos = any(
                isinstance(p, dict)
                and (
                    str(p.get("short_symbol") or "").startswith("lighter:")
                    or str(p.get("long_symbol") or "").startswith("lighter:")
                )
                for p in (state.get("positions") or {}).values()
            )
            has_legacy_variational_pos = any(
                isinstance(p, dict)
                and (
                    str(p.get("short_symbol") or "").startswith("variational:")
                    or str(p.get("long_symbol") or "").startswith("variational:")
                )
                for p in (state.get("positions") or {}).values()
            )
            if (cfg.enable_lighter_rwa or has_legacy_lighter_pos) and live_markets:
                hip3_bases = {m.base_symbol for m in live_markets}
                try:
                    lt_rwa_mkts = hip3.fetch_lighter_rwa_as_hip3_markets(
                        http_client, hip3_bases=hip3_bases, min_day_vol_usd=0.0
                    )
                    live_markets = [*live_markets, *lt_rwa_mkts]
                except Exception:
                    if cfg.enable_lighter_rwa:
                        raise
            if (cfg.enable_variational_rwa or has_legacy_variational_pos) and live_markets:
                hip3_bases = {m.base_symbol for m in live_markets if m.dex not in ("lighter", "variational")}
                try:
                    var_rwa_mkts = hip3.fetch_variational_rwa_as_hip3_markets(
                        http_client, hip3_bases=hip3_bases, min_day_vol_usd=0.0
                    )
                    live_markets = [*live_markets, *var_rwa_mkts]
                except Exception:
                    pass
        else:
            live_markets = list(markets)

        def _default_book(sym: str) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
            assert http_client is not None
            if sym.startswith("lighter:"):
                return cds.fetch_dex_l2_book(http_client, "lighter", sym.split(":", 1)[1], info_url=info_url)
            if sym.startswith("variational:"):
                return cds.fetch_dex_l2_book(http_client, "variational", sym.split(":", 1)[1], info_url=info_url)
            return cds.fetch_dex_l2_book(http_client, "hyperliquid", sym, info_url=info_url)

        get_book = book_fetcher or _default_book

        def _split_raw_l2_book(raw_book: Any) -> tuple[Any, Any]:
            if isinstance(raw_book, (tuple, list)) and len(raw_book) == 2:
                return raw_book[0], raw_book[1]
            return [], []
        by_symbol: dict[str, hip3.Hip3BuilderMarket] = {m.full_symbol: m for m in live_markets}

        dt_cap_h = 168.0 if state.get("nav_guard_pending_ms") else 24.0
        dt_hours = max(0.0, min(dt_cap_h, (ts_ms - prev_ms) / 3_600_000.0)) if prev_ms > 0 else 0.0

        positions: dict[str, dict[str, Any]] = state.get("positions") or {}
        positions_backup = {k: dict(v) for k, v in positions.items()}
        prev_equity_start = as_float(state.get("equity_usd"), cfg.starting_capital_usd)
        locked_margin_start = sum(as_float(p.get("margin_locked_usd"), 0.0) for p in positions.values())
        prev_swept = as_float(state.get("swept_treasury_usd"), as_float(state.get("swept_to_treasury_usd"), 0.0))
        eff_hip3_data_root = _resolve_hip3_data_root(state_dir)
        idle_accrual = accrue_idle_cash_reserve_yield(
            state,
            now_ms=ts_ms,
            locked_capital_usd=locked_margin_start,
            equity_usd=prev_equity_start,
            reserve_apr_pct=cfg.idle_cash_lending_apr_pct,
            data_root=eff_hip3_data_root,
            has_open_positions=bool(positions),
            margin_buffer_share=cfg.margin_buffer_share,
            dt_cap_hours=dt_cap_h,
            prev_tick_ms=prev_ms,
            enabled=True,
        )
        last_idle_ms = int(idle_accrual["last_idle_accrual_ms"])
        eff_idle_apr_pct = float(idle_accrual["reserve_apr_pct"])
        tick_idle_yield_usd = float(idle_accrual["tick_reserve_yield_usd"])
        tick_funding_usd = 0.0
        tick_basis_mtm_usd = 0.0
        tick_costs_usd = 0.0
        trade_rows: list[dict[str, Any]] = []

        # 1. Mark-to-market & accrue hourly funding on open dual-builder pairs; realized settlements
        # per leg (``fundingHistory``) when live, snapshot rate x hours as fallback.
        settled = (
            settled_funding_by_position(
                http_client,
                positions,
                lambda p: [
                    s for s in (p.get("short_symbol"), p.get("long_symbol"))
                    if s and not str(s).startswith(("lighter:", "variational:"))
                ],
                prev_ms,
                ts_ms,
                cap_hours=dt_cap_h,
                info_url=info_url,
            )
            if markets is None
            else {}
        )
        for _base, pos in list(positions.items()):
            s_mkt = by_symbol.get(str(pos["short_symbol"]))
            l_mkt = by_symbol.get(str(pos["long_symbol"]))
            if not (s_mkt and l_mkt):
                if prev_ms > 0:
                    opened_ms_raw = int(pos.get("opened_ms") or 0)
                    if opened_ms_raw > 0:
                        pos["hours_held"] = round(max(float(pos.get("hours_held", 0.0)), max(0.0, (ts_ms - opened_ms_raw) / 3_600_000.0)), 2)
                    else:
                        pos["hours_held"] = round(float(pos.get("hours_held", 0.0)) + dt_hours, 2)
                continue
            notional = as_float(pos.get("leg_notional_usd"), cfg.slot_notional_usd)
            prev_s = as_float(pos.get("last_short_px"), 0.0)
            prev_l = as_float(pos.get("last_long_px"), 0.0)
            cur_s_px = s_mkt.mark_px if (math.isfinite(s_mkt.mark_px) and s_mkt.mark_px > 0.0) else prev_s
            cur_l_px = l_mkt.mark_px if (math.isfinite(l_mkt.mark_px) and l_mkt.mark_px > 0.0) else prev_l
            if cur_s_px <= 0.0 or cur_l_px <= 0.0:
                continue
            if prev_s <= 0.0:
                prev_s = cur_s_px
            if prev_l <= 0.0:
                prev_l = cur_l_px
            entry_s = as_float(pos.get("entry_short_px"), prev_s) or prev_s
            entry_l = as_float(pos.get("entry_long_px"), prev_l) or prev_l
            short_qty = as_float(pos.get("short_qty"), 0.0) or (notional / entry_s if entry_s > 0 else 0.0)
            long_qty = as_float(pos.get("long_qty"), 0.0) or (notional / entry_l if entry_l > 0 else 0.0)
            # Short leg (-short_qty) profits when price drops; long leg (+long_qty) profits when price rises.
            basis_pnl = -short_qty * (cur_s_px - prev_s) + long_qty * (cur_l_px - prev_l)
            s_notional = short_qty * cur_s_px
            l_notional = long_qty * cur_l_px
            # Per-position clock: a tick skipped for a missing quote keeps its funding interval.
            pos_prev_ms = pc.position_accrual_start_ms(pos, prev_ms)
            eff_start = max(pos_prev_ms, ts_ms - int(dt_cap_h * 3_600_000)) if dt_cap_h > 0 else pos_prev_ms
            pos_settled_hours = pc.settled_hours_between(pos_prev_ms, ts_ms, cap_hours=dt_cap_h) if prev_ms > 0 else 0.0
            pos_dt_hours = max(0.0, min(dt_cap_h, (ts_ms - pos_prev_ms) / 3_600_000.0)) if pos_prev_ms > 0 else dt_hours
            pos["last_accrual_ms"] = ts_ms
            # Short receives positive funding (+s_mkt.funding_rate_h); long pays positive funding (-l_mkt.funding_rate_h).
            s_sym, l_sym = str(pos["short_symbol"]), str(pos["long_symbol"])
            s_rate_h = as_float(s_mkt.funding_rate_h, 0.0)
            l_rate_h = as_float(l_mkt.funding_rate_h, 0.0)

            def _leg_funding_rate_sum(
                leg_sym: str,
                leg_mkt: hip3.Hip3BuilderMarket,
                leg_rate_h: float,
                prefix: str,
            ) -> tuple[float, bool]:
                settled_val = settled.get((eff_start, leg_sym), settled.get(leg_sym))
                if settled_val is not None:
                    pos[f"last_{prefix}_funding_rate_h"] = leg_rate_h
                    return as_float(settled_val, 0.0), True
                is_var_leg = _is_rfq_venue_market(leg_mkt) or leg_sym.startswith("variational:")
                iv_h = float(
                    getattr(leg_mkt, "funding_interval_h", None)
                    or pos.get(f"{prefix}_funding_interval_hours")
                    or (8.0 if is_var_leg else 1.0)
                )
                next_ms = int(getattr(leg_mkt, "next_funding_ms", 0) or 0)
                pos[f"{prefix}_funding_interval_hours"] = iv_h
                if next_ms > 0:
                    pos[f"{prefix}_next_funding_ms"] = next_ms
                pre_rate_h = as_float(pos.get(f"last_{prefix}_funding_rate_h"), leg_rate_h)
                pos[f"last_{prefix}_funding_rate_h"] = leg_rate_h
                use_discrete = bool(pos.get(f"discrete_{prefix}_settlement", is_var_leg or iv_h > 1.0)) and iv_h > 1.0
                if use_discrete and pos_prev_ms > 0:
                    from hl_quant.hl_cex_dex_paper import _count_discrete_settlements

                    anchor_ms = next_ms or as_int(pos.get(f"{prefix}_next_funding_ms"), 0)
                    crossings = _count_discrete_settlements(
                        eff_start,
                        ts_ms,
                        interval_hours=iv_h,
                        anchor_ms=anchor_ms,
                        max_count=max(1, int(math.ceil(dt_cap_h / max(1.0, iv_h)))),
                    )
                    return (pre_rate_h * iv_h) * float(crossings), False
                return leg_rate_h * pos_settled_hours, False

            s_rate_sum, short_observed = _leg_funding_rate_sum(s_sym, s_mkt, s_rate_h, "short")
            l_rate_sum, long_observed = _leg_funding_rate_sum(l_sym, l_mkt, l_rate_h, "long")
            short_fund_pnl = s_notional * s_rate_sum
            long_fund_pnl = -l_notional * l_rate_sum
            fund_pnl = short_fund_pnl + long_fund_pnl
            if not (math.isfinite(basis_pnl) and math.isfinite(fund_pnl)):
                continue
            if pos.get("carry_cohort"):
                # External legs and failed history requests can coexist with a settled opposite leg.
                observed = (short_fund_pnl if short_observed else 0.0) + (long_fund_pnl if long_observed else 0.0)
                pos["history_funding_usd"] = round(as_float(pos.get("history_funding_usd")) + observed, 4)
            cum_short_fund = as_float(pos.get("cum_short_funding_usd"), 0.0) + short_fund_pnl
            cum_long_fund = as_float(pos.get("cum_long_funding_usd"), 0.0) + long_fund_pnl

            prev_live_apr = as_float(pos.get("live_spread_apr_pct"), 0.0)
            live_spread_apr = (
                round(s_mkt.funding_apr_pct - l_mkt.funding_apr_pct, 2)
                if (math.isfinite(s_mkt.funding_apr_pct) and math.isfinite(l_mkt.funding_apr_pct))
                else prev_live_apr
            )
            live_mark_basis = round((cur_s_px - cur_l_px) / cur_l_px * 1e4, 2) if cur_l_px > 0 else 0.0
            s_ora = s_mkt.oracle_px if (math.isfinite(s_mkt.oracle_px) and s_mkt.oracle_px > 0.0) else cur_s_px
            l_ora = l_mkt.oracle_px if (math.isfinite(l_mkt.oracle_px) and l_mkt.oracle_px > 0.0) else cur_l_px
            live_ora_div = round(abs(s_ora - l_ora) / l_ora * 1e4, 2) if l_ora > 0 else 0.0
            lev_p = max(as_float(pos.get("per_leg_leverage"), cfg.per_leg_leverage), 1.0)
            init_leg_m = notional / lev_p
            short_upnl = -short_qty * (cur_s_px - entry_s)
            long_upnl = long_qty * (cur_l_px - entry_l)
            s_mmr = 0.5 / max(1.0, as_float(s_mkt.max_leverage, 10.0))
            l_mmr = 0.5 / max(1.0, as_float(l_mkt.max_leverage, 10.0))
            leg_liquidated = (
                (init_leg_m + short_upnl + cum_short_fund) <= s_notional * s_mmr
                or (init_leg_m + long_upnl + cum_long_fund) <= l_notional * l_mmr
            )
            # Do NOT count unrealized profit (> 0) on the winning leg as locked margin!
            dyn_margin = max(0.0, max(init_leg_m + min(0.0, short_upnl), s_notional / lev_p)) + max(
                0.0, max(init_leg_m + min(0.0, long_upnl), l_notional / lev_p)
            )

            pos["short_qty"] = round(short_qty, 8)
            pos["long_qty"] = round(long_qty, 8)
            pos["short_notional_usd"] = round(s_notional, 2)
            pos["long_notional_usd"] = round(l_notional, 2)
            pos["net_delta_usd"] = round(l_notional - s_notional, 2)
            pos["margin_locked_usd"] = round(dyn_margin, 2)
            pos["split_margin_leg_liquidated"] = bool(leg_liquidated)
            pos["last_short_px"] = cur_s_px
            pos["last_long_px"] = cur_l_px
            pos["hours_held"] = round(as_float(pos.get("hours_held"), 0.0) + pos_dt_hours, 2)
            pos["cum_funding_usd"] = round(as_float(pos.get("cum_funding_usd"), 0.0) + fund_pnl, 4)
            pos["cum_short_funding_usd"] = round(cum_short_fund, 4)
            pos["cum_long_funding_usd"] = round(cum_long_fund, 4)
            pos["cum_basis_mtm_usd"] = round(as_float(pos.get("cum_basis_mtm_usd"), 0.0) + basis_pnl, 4)
            pos["live_spread_apr_pct"] = live_spread_apr
            prev_ewma_pos = as_float(pos.get("ewma_spread_apr_pct"), as_float(pos.get("entry_spread_apr_pct"), live_spread_apr))
            if pos_dt_hours > 0.0 and cfg.exit_ewma_half_life_hours > 0.0:
                w_alpha = 1.0 - math.exp(-math.log(2.0) * pos_dt_hours / cfg.exit_ewma_half_life_hours)
                w_alpha = max(0.05, min(0.95, w_alpha))
                new_ewma_pos = w_alpha * live_spread_apr + (1.0 - w_alpha) * prev_ewma_pos
            else:
                new_ewma_pos = prev_ewma_pos
            pos["ewma_spread_apr_pct"] = round(new_ewma_pos, 4)
            pos["live_mark_basis_bps"] = live_mark_basis
            pos["live_oracle_div_bps"] = live_ora_div
            pos["both_growth_mode"] = bool(s_mkt.growth_mode and l_mkt.growth_mode)
            pos["net_pnl_usd"] = round(
                pos["cum_funding_usd"] + pos["cum_basis_mtm_usd"] - as_float(pos.get("cum_cost_usd"), 0.0),
                4,
            )
            cur_leg_ntl = 0.5 * (s_notional + l_notional)
            use_alo_now = cfg.use_alo_maker_active
            alo_exit_adv_now = (
                as_float(pos.get("entry_alo_adverse_bps"), 0.0)
                if (cfg.alo_adverse_selection_half_spread_mult > 0.0 or _pos_has_rfq_leg(pos))
                else 0.0
            )
            est_exit_bps_now = (
                (_leg_fee_bps(s_mkt, use_taker=False) + _leg_fee_bps(l_mkt, use_taker=False) + alo_exit_adv_now)
                if use_alo_now
                else (
                    _leg_fee_bps(s_mkt, use_taker=True)
                    + _leg_fee_bps(l_mkt, use_taker=True)
                    + as_float(pos.get("entry_l2_slip_bps"), 2.0)
                )
            )
            pos["est_exit_cost_usd"] = round(cur_leg_ntl * est_exit_bps_now * 1e-4, 4)
            update_position_excursion(pos, notional_usd=cur_leg_ntl, pnl_usd=pos["net_pnl_usd"])
            payback_basis_usd = (
                pos["cum_funding_usd"]
                if cfg.payback_funding_only
                else (pos["cum_funding_usd"] + pos["cum_basis_mtm_usd"])
            )
            pos["payback_achieved"] = bool(payback_basis_usd >= as_float(pos.get("entry_cost_usd"), 0.0) * 2.0)

            tick_funding_usd += fund_pnl
            tick_basis_mtm_usd += basis_pnl

        # 1b. Bounded NAV Sanity Guard (clamp anomalous single-tick MTM jump until >= 1h confirmation)
        prev_equity = as_float(state.get("equity_usd"), cfg.starting_capital_usd)
        raw_tick_pnl = tick_funding_usd + tick_basis_mtm_usd + tick_idle_yield_usd
        raw_ret_pct = (raw_tick_pnl / prev_equity * 100.0) if prev_equity > 0 else 0.0
        pending_raw = as_int(state.get("nav_guard_pending_ms"), 0)
        nav_guard_pending: int | None = pending_raw if pending_raw > 0 else None
        pending_ret_raw = state.get("nav_guard_pending_ret_pct")
        pending_ret_f = as_float(pending_ret_raw, float("nan")) if pending_ret_raw is not None else float("nan")
        nav_guard_pending_ret: float | None = pending_ret_f if math.isfinite(pending_ret_f) else None
        jump_exceeded = (
            prev_ms > 0
            and prev_equity > 0
            and (
                (not math.isfinite(raw_ret_pct))
                or (cfg.max_tick_nav_jump_pct > 0.0 and abs(raw_ret_pct) > cfg.max_tick_nav_jump_pct)
            )
        )
        nav_guard_triggered = False
        nav_guard_reason = ""
        if jump_exceeded and nav_guard_pending is not None and ts_ms - nav_guard_pending >= NAV_GUARD_CONFIRM_MS:
            confirmed = math.isfinite(raw_ret_pct) and (
                nav_guard_pending_ret is None
                or (
                    (raw_ret_pct * nav_guard_pending_ret) > 0.0
                    and abs(raw_ret_pct - nav_guard_pending_ret)
                    <= max(cfg.max_tick_nav_jump_pct, 0.5 * abs(nav_guard_pending_ret))
                )
            )
            if confirmed:
                nav_guard_reason = (
                    f"Tick NAV jump {raw_ret_pct:+.2f}% persisted since the clamped tick; "
                    "accepted as genuine"
                )
                nav_guard_pending = None
                nav_guard_pending_ret = None
                jump_exceeded = False
            else:
                nav_guard_pending = ts_ms
                nav_guard_pending_ret = round(raw_ret_pct, 6) if math.isfinite(raw_ret_pct) else None
        elif not jump_exceeded:
            nav_guard_pending = None
            nav_guard_pending_ret = None
        if jump_exceeded:
            if nav_guard_pending is None:
                nav_guard_pending = ts_ms
            if nav_guard_pending_ret is None:
                nav_guard_pending_ret = round(raw_ret_pct, 6) if math.isfinite(raw_ret_pct) else None
            nav_guard_triggered = True
            nav_guard_reason = (
                "Tick NAV jump non-finite; clamping MTM & freezing rebalance"
                if not math.isfinite(raw_ret_pct)
                else (
                    f"Tick NAV jump {raw_ret_pct:+.2f}% exceeded "
                    f"+/-{cfg.max_tick_nav_jump_pct:.1f}% guard; clamping MTM & freezing rebalance"
                )
            )
            state["nav_guard_triggers"] = as_int(state.get("nav_guard_triggers"), 0) + 1
            positions = positions_backup
            tick_funding_usd = 0.0
            tick_basis_mtm_usd = 0.0
            tick_idle_yield_usd = 0.0

        # 2. Evaluate exits: split-margin leg liquidation, carry decay, oracle divergence spike, or delisted/missing legs
        hip3_online = bool(by_symbol)
        admission = CarryAdmission(state, cfg.to_dict(), ts_ms) if net_entry_guard else None
        closed_this_tick: set[str] = set()
        # After an unprofitable funding reversal, even a reduced-size starter
        # must rebuild the local clean streak. Switching venues or sides cannot
        # reuse observations collected before the exit.
        pending = state.get("reentry_requires_confirmation")
        reentry_pending = {b for b in pending if isinstance(b, str)} if isinstance(pending, list) else set()
        protective_until = _active_protective_blocks(state.get("protective_reentry_until_ms"), ts_ms)

        def _close_hip3_position(close_base: str, reason: str) -> bool:
            nonlocal tick_costs_usd, tick_basis_mtm_usd
            c_pos = positions[close_base]
            cs_mkt = by_symbol.get(str(c_pos["short_symbol"]))
            cl_mkt = by_symbol.get(str(c_pos["long_symbol"]))
            notional = float(c_pos["leg_notional_usd"])
            s_qty = float(c_pos.get("short_qty") or 0.0)
            l_qty = float(c_pos.get("long_qty") or 0.0)
            exit_notional = (
                0.5 * (s_qty * cs_mkt.mark_px + l_qty * cl_mkt.mark_px)
                if (cs_mkt and cl_mkt and s_qty > 0 and l_qty > 0)
                else notional
            )
            is_forced_liq = reason == "split_margin_leg_liquidation"
            r_low = str(reason or "").lower()
            c_live_apr = float(c_pos.get("live_spread_apr_pct", 0.0))
            is_hard_or_emerg_flip = (
                c_live_apr <= cfg.emergency_flip_apr_pct
                or (
                    c_live_apr <= cfg.hard_flip_apr_pct
                    and streak_count(c_pos.get("hard_flip_streak")) >= max(1, cfg.hard_flip_confirm_ticks)
                )
            )
            is_protective_exit = (
                is_forced_liq
                or is_hard_or_emerg_flip
                or r_low.startswith("hard_")
                or r_low.startswith("emergency_")
                or "liq" in r_low
                or "oracle_div" in r_low
                or "missing" in r_low
                or "basis" in r_low
                or "margin" in r_low
                or "stop" in r_low
            )
            use_alo_exit = bool(cfg.use_alo_maker_active and not is_forced_liq)
            l2_slip = 0.0 if use_alo_exit else 2.0
            exit_tif = "Alo" if use_alo_exit else "Ioc"
            exit_short_limit_px: float | None = None
            exit_long_limit_px: float | None = None
            exit_post_only_safe = True
            if use_alo_exit:
                if cs_mkt and cl_mkt:
                    raw_s_book = get_book(cs_mkt.full_symbol)
                    raw_l_book = get_book(cl_mkt.full_symbol)
                    cs_is_rfq = _is_rfq_venue_market(cs_mkt)
                    cl_is_rfq = _is_rfq_venue_market(cl_mkt)
                    cs_q = (
                        None
                        if cs_is_rfq
                        else compute_passive_execution_quote(
                            cs_mkt.full_symbol,
                            "buy",
                            l2_book=raw_s_book,
                            mid_px=cs_mkt.mark_px,
                            notional_usd=exit_notional,
                            growth_mode=cs_mkt.growth_mode,
                            maker_fee_bps=_leg_fee_bps(cs_mkt, use_taker=False),
                            urgency=cfg.passive_urgency,
                            horizon_sec=cfg.passive_horizon_sec,
                            reduce_only=True,
                            now_ms=ts_ms,
                        )
                    )
                    cl_q = (
                        None
                        if cl_is_rfq
                        else compute_passive_execution_quote(
                            cl_mkt.full_symbol,
                            "sell",
                            l2_book=raw_l_book,
                            mid_px=cl_mkt.mark_px,
                            notional_usd=exit_notional,
                            growth_mode=cl_mkt.growth_mode,
                            maker_fee_bps=_leg_fee_bps(cl_mkt, use_taker=False),
                            urgency=cfg.passive_urgency,
                            horizon_sec=cfg.passive_horizon_sec,
                            reduce_only=True,
                            now_ms=ts_ms,
                        )
                    )
                    exit_fee_bps = (
                        (_leg_fee_bps(cs_mkt, use_taker=True) if cs_q is None else float(cs_q.maker_fee_bps))
                        + (_leg_fee_bps(cl_mkt, use_taker=True) if cl_q is None else float(cl_q.maker_fee_bps))
                    )
                    exit_short_limit_px = None if cs_q is None else cs_q.limit_px
                    exit_long_limit_px = None if cl_q is None else cl_q.limit_px
                    exit_post_only_safe = bool(
                        (cs_is_rfq or (cs_q is not None and cs_q.post_only_safe and cs_q.halt_reason is None))
                        and (cl_is_rfq or (cl_q is not None and cl_q.post_only_safe and cl_q.halt_reason is None))
                    )
                    if not exit_post_only_safe:
                        if not is_protective_exit:
                            return False
                        exit_tif = "Ioc"
                        exit_short_limit_px = None
                        exit_long_limit_px = None
                        sb, sa = _split_raw_l2_book(raw_s_book)
                        lb, la = _split_raw_l2_book(raw_l_book)
                        _, sl, full_ok = cds.compute_executable_cross_dex_entry_bps(
                            sb, sa, lb, la, short_hl=False, clip_usd=exit_notional
                        )
                        l2_slip = sl if (sl is not None and full_ok) else max(float(sl or 0.0), 2.0)
                        exec_slip = max(l2_slip, 2.0)
                        exit_fee_bps = _leg_fee_bps(cs_mkt, use_taker=True) + _leg_fee_bps(
                            cl_mkt, use_taker=True
                        )
                    else:
                        s_exit_slip = (
                            _leg_rfq_vwap_slip_bps(raw_s_book, side="buy", clip_usd=exit_notional)
                            if cs_is_rfq
                            else (
                                cfg.alo_adverse_selection_half_spread_mult * _book_half_spread_bps(raw_s_book)
                                if cfg.alo_adverse_selection_half_spread_mult > 0.0
                                else 0.0
                            )
                        )
                        l_exit_slip = (
                            _leg_rfq_vwap_slip_bps(raw_l_book, side="sell", clip_usd=exit_notional)
                            if cl_is_rfq
                            else (
                                cfg.alo_adverse_selection_half_spread_mult * _book_half_spread_bps(raw_l_book)
                                if cfg.alo_adverse_selection_half_spread_mult > 0.0
                                else 0.0
                            )
                        )
                        exec_slip = round(s_exit_slip + l_exit_slip, 4)
                else:
                    exit_fee_bps = float(c_pos.get("entry_fee_bps", 0.6))
                    exit_short_limit_px = float(c_pos.get("last_short_px") or 0.0) or None
                    exit_long_limit_px = float(c_pos.get("last_long_px") or 0.0) or None
                    exec_slip = (
                        as_float(c_pos.get("entry_alo_adverse_bps"), 0.0)
                        if (cfg.alo_adverse_selection_half_spread_mult > 0.0 or _pos_has_rfq_leg(c_pos))
                        else 0.0
                    )
            elif cs_mkt and cl_mkt:
                sb, sa = _split_raw_l2_book(get_book(cs_mkt.full_symbol))
                lb, la = _split_raw_l2_book(get_book(cl_mkt.full_symbol))
                _, sl, full_ok = cds.compute_executable_cross_dex_entry_bps(
                    sb, sa, lb, la, short_hl=False, clip_usd=exit_notional
                )
                l2_slip = sl if (sl is not None and full_ok) else max(float(sl or 0.0), 2.0)
                exec_slip = l2_slip
                exit_fee_bps = _leg_fee_bps(cs_mkt, use_taker=True) + _leg_fee_bps(
                    cl_mkt, use_taker=True
                )
                exit_post_only_safe = False
            else:
                default_taker_bps = 1.8 if c_pos.get("both_growth_mode", True) else 9.0
                exit_fee_bps = max(default_taker_bps, float(c_pos.get("entry_fee_bps", default_taker_bps)))
                exec_slip = l2_slip
                exit_post_only_safe = False
            exit_cost_bps = exit_fee_bps + exec_slip
            exit_cost_usd = exit_notional * exit_cost_bps * 1e-4
            if reason == "split_margin_leg_liquidation" and cs_mkt and cl_mkt and s_qty > 0 and l_qty > 0:
                lev_liq = max(float(c_pos.get("per_leg_leverage") or cfg.per_leg_leverage), 1.0)
                init_m_liq = notional / lev_liq
                ent_s = float(c_pos.get("entry_short_px") or cs_mkt.mark_px)
                ent_l = float(c_pos.get("entry_long_px") or cl_mkt.mark_px)
                s_upnl_liq = -s_qty * (cs_mkt.mark_px - ent_s)
                l_upnl_liq = l_qty * (cl_mkt.mark_px - ent_l)
                s_def = max(0.0, -(init_m_liq + float(c_pos.get("cum_short_funding_usd", 0.0)) + s_upnl_liq))
                l_def = max(0.0, -(init_m_liq + float(c_pos.get("cum_long_funding_usd", 0.0)) + l_upnl_liq))
                relief = s_def + l_def
                if relief > 0.0:
                    tick_basis_mtm_usd += relief
                    c_pos["cum_basis_mtm_usd"] = round(float(c_pos.get("cum_basis_mtm_usd", 0.0)) + relief, 4)
            tick_costs_usd += exit_cost_usd
            c_pos["cum_cost_usd"] = round(float(c_pos.get("cum_cost_usd", 0.0)) + exit_cost_usd, 4)
            final_net = round(c_pos["cum_funding_usd"] + c_pos["cum_basis_mtm_usd"] - c_pos["cum_cost_usd"], 4)
            if reason == "apr_decay" and final_net < 0:
                reentry_pending.add(close_base)
            state["closed_pairs_count"] = int(state.get("closed_pairs_count", 0)) + 1
            closed_payback_metric = (
                c_pos["cum_funding_usd"]
                if cfg.payback_funding_only
                else (c_pos["cum_funding_usd"] + c_pos["cum_basis_mtm_usd"])
            )
            paid_back = closed_payback_metric >= c_pos["cum_cost_usd"]
            if paid_back:
                state["payback_achieved_count"] = int(state.get("payback_achieved_count", 0)) + 1
            trade_rows.append(
                {
                    "ts_ms": ts_ms,
                    "action": "CLOSE",
                    "exit_reason": reason,
                    "base_symbol": close_base,
                    "short_symbol": c_pos["short_symbol"],
                    "long_symbol": c_pos["long_symbol"],
                    "any_only_isolated": bool(c_pos.get("any_only_isolated", False)),
                    "both_growth_mode": bool(c_pos.get("both_growth_mode", False)),
                    "execution_tif": exit_tif,
                    "limit_px": exit_short_limit_px,
                    "exit_short_limit_px": exit_short_limit_px,
                    "exit_long_limit_px": exit_long_limit_px,
                    "post_only_safe": exit_post_only_safe,
                    "leg_notional_usd": notional,
                    "margin_locked_usd": float(c_pos.get("margin_locked_usd", 0.0)),
                    "spread_apr_pct": float(c_pos.get("live_spread_apr_pct", 0.0)),
                    "oracle_div_bps": float(c_pos.get("live_oracle_div_bps", 0.0)),
                    "l2_slip_bps": round(l2_slip, 2),
                    "cost_usd": round(exit_cost_usd, 4),
                    "round_trip_cost_usd": round(float(c_pos.get("cum_cost_usd", 0.0)), 4),
                    "hours_held": float(c_pos.get("hours_held", 0.0)),
                    "final_net_pnl_usd": final_net,
                    "funding_pnl_usd": round(float(c_pos.get("cum_funding_usd", 0.0)), 4),
                    "basis_pnl_usd": round(float(c_pos.get("cum_basis_mtm_usd", 0.0)), 4),
                    "entry_spread_apr_pct": float(c_pos.get("entry_spread_apr_pct", 0.0)),
                    "min_payback_hours_at_entry": opt_finite_float(c_pos.get("entry_payback_hours")),
                    "paid_back": paid_back,
                    "mae_bps": c_pos.get("mae_bps"),
                    "mfe_bps": c_pos.get("mfe_bps"),
                }
            )
            finalize_closed_position_timeline(
                state_dir,
                strategy_id="hip3_paper",
                pair=close_base,
                pos=c_pos,
                ts_ms=ts_ms,
                exit_reason=reason or "apr_decay",
                spot_1h_apr=float(c_pos.get("live_spread_apr_pct", 0.0)),
                ewma_24h_apr=opt_finite_float(c_pos.get("ewma_spread_apr_pct")),
                cum_funding_usd=float(c_pos.get("cum_funding_usd", 0.0)),
                cum_fees_usd=float(c_pos.get("cum_cost_usd", 0.0)),
                net_pnl_usd=final_net,
            )
            if admission:
                admission.close(close_base, c_pos, trade_rows[-1], cooldown_hours=min(
                    cfg.max_payback_hours, max(cfg.min_hold_hours_before_soft_exit, as_float(c_pos.get("entry_payback_hours")))
                ))
            positions.pop(close_base, None)
            closed_this_tick.add(close_base)
            if reason in PROTECTIVE_EXIT_REASONS and cfg.protective_exit_reentry_cooldown_hours > 0.0:
                protective_until[close_base] = ts_ms + int(cfg.protective_exit_reentry_cooldown_hours * 3_600_000)
            return True

        for base in (list(positions.keys()) if not nav_guard_triggered else []):
            pos = positions[base]
            s_mkt = by_symbol.get(str(pos["short_symbol"]))
            l_mkt = by_symbol.get(str(pos["long_symbol"]))
            exit_reason = ""
            is_legacy_lighter = (
                str(pos.get("short_symbol") or "").startswith("lighter:")
                or str(pos.get("long_symbol") or "").startswith("lighter:")
            )
            if bool(pos.get("split_margin_leg_liquidated", False)):
                exit_reason = "split_margin_leg_liquidation"
            elif is_legacy_lighter and (not cfg.enable_lighter_rwa) and (s_mkt and l_mkt):
                exit_reason = "venue_disabled_policy"
            elif not (s_mkt and l_mkt):
                if not hip3_online:
                    continue
                # Wall-clock ticks, not invocations (see cross_dex_paper).
                pos["missing_streak"] = pc.advance_streak(
                    pos.get("missing_streak"),
                    qualifies=True,
                    now_ms=ts_ms,
                    min_spacing_hours=cfg.min_streak_spacing_hours,
                )
                miss = streak_count(pos["missing_streak"])
                pos["missing_quote_ticks"] = miss
                if miss >= cfg.max_missing_ticks:
                    exit_reason = "delisted_or_missing"
            else:
                pos["missing_quote_ticks"] = 0
                pos.pop("missing_streak", None)
                live_apr = float(pos.get("live_spread_apr_pct", 0.0))
                pos_ewma = float(pos.get("ewma_spread_apr_pct", live_apr))
                live_ora = float(pos.get("live_oracle_div_bps", 0.0))
                hours_held = float(pos.get("hours_held", 0.0))
                leg_ntl_chk = float(pos.get("leg_notional_usd", cfg.slot_notional_usd))
                min_exit_floor = leg_ntl_chk * (0.00006 if cfg.use_alo_maker_active else 0.0004)
                est_exit_chk = max(float(pos.get("est_exit_cost_usd") or pos.get("entry_cost_usd") or 0.0), min_exit_floor)
                paid_back_now = bool(pos.get("payback_achieved", False))
                econ = lc.soft_exit_economics_for(
                    cfg, notional_usd=leg_ntl_chk, live_apr_pct=live_apr, est_exit_cost_usd=est_exit_chk, paid_back=paid_back_now
                )
                sym_off_hours = hip3.is_hip3_underlying_off_hours(base, ts_ms, ny_session=ny_session)
                defer_soft = bool(cfg.defer_off_hours_soft_exits and sym_off_hours)
                hyst_dt_h = lc.hysteresis_step_hours(
                    now_ms=ts_ms,
                    last_step_ms=int(pos.get("_last_hyst_ms") or 0),
                    opened_ms=as_int(pos.get("opened_ms"), 0),
                    dt_hours=dt_hours,
                    dt_cap_hours=dt_cap_h,
                    profile=EXIT_PROFILE,
                )
                pos["_last_hyst_ms"] = ts_ms
                ewma_12h = lc.ewma_update(
                    float(pos.get("ewma_12h_apr_pct", pos.get("ewma_spread_apr_pct", pos.get("entry_spread_apr_pct", live_apr)))),
                    live_apr,
                    step_hours=hyst_dt_h,
                    half_life_hours=cfg.exit_ewma_half_life_hours,
                )
                pos["ewma_12h_apr_pct"] = round(ewma_12h, 4)
                neg_h, neg_bleed = lc.accumulate_negative_carry(
                    streak_hours=float(pos.get("neg_carry_streak_hours", 0.0)),
                    cum_bleed_usd=float(pos.get("neg_carry_cum_bleed_usd", 0.0)),
                    live_apr_pct=live_apr,
                    notional_usd=leg_ntl_chk,
                    step_hours=hyst_dt_h,
                )
                pos["neg_carry_streak_hours"] = round(neg_h, 4)
                pos["neg_carry_cum_bleed_usd"] = round(neg_bleed, 6)
                exit_clock = lc.StreakClock(now_ms=ts_ms, min_spacing_hours=cfg.min_streak_spacing_hours)
                basis_blowout = _advance_basis_widen(pos, cfg)
                extreme_ora_cap = cfg.exit_oracle_div_bps * max(1.0, cfg.extreme_oracle_div_mult)
                if live_ora > extreme_ora_cap:
                    exit_reason = "oracle_divergence"
                elif live_ora > cfg.exit_oracle_div_bps:
                    if not defer_soft:
                        pos["oracle_div_streak"] = exit_clock.advance(pos.get("oracle_div_streak"))
                        if streak_count(pos["oracle_div_streak"]) >= max(1, cfg.oracle_div_confirm_ticks):
                            exit_reason = "oracle_divergence"
                    # A deferred or unconfirmed oracle exit must not shadow the protective basis stop.
                    if not exit_reason and basis_blowout:
                        exit_reason = "basis_blowout"
                elif basis_blowout:
                    pos.pop("oracle_div_streak", None)
                    exit_reason = "basis_blowout"
                elif lc.is_emergency_flip(live_apr, cfg.emergency_flip_apr_pct):
                    pos.pop("oracle_div_streak", None)
                    exit_reason = "apr_decay"
                elif cfg.enable_two_tier_exit_hysteresis and live_apr <= 0.0:
                    pos.pop("oracle_div_streak", None)
                    if not defer_soft:
                        flip = lc.evaluate_hard_flip(
                            live_apr,
                            pos.get("hard_flip_streak"),
                            hard_flip_apr_pct=cfg.hard_flip_apr_pct,
                            confirm_ticks=cfg.hard_flip_confirm_ticks,
                            clock=exit_clock,
                            reason="apr_decay",
                        )
                        low_streak, _ = lc.confirm_streak(
                            pos.get("low_apr_streak"),
                            qualifies=live_apr < cfg.exit_apr_pct or ewma_12h < cfg.exit_ewma_apr_threshold,
                            clock=exit_clock,
                            required_ticks=1,
                        )
                        lc.apply_streaks(pos, {**flip.streaks, "low_apr_streak": low_streak})
                        if lc.confirmed_bleed_hysteresis_hit(
                            lc.hysteresis_inputs(
                                cfg,
                                live_apr_pct=live_apr,
                                ewma_12h_apr_pct=ewma_12h,
                                hours_held=hours_held,
                                soft_min_hold_hours=cfg.min_hold_hours_before_soft_exit,
                                neg_carry_hours=float(pos.get("neg_carry_streak_hours", 0.0)),
                                neg_carry_bleed_usd=float(pos.get("neg_carry_cum_bleed_usd", 0.0)),
                                est_exit_cost_usd=est_exit_chk,
                                paid_back=paid_back_now,
                                economics=econ,
                            ),
                            hard_flip_confirmed=flip.exit,
                        ):
                            exit_reason = "apr_decay"
                else:
                    pos.pop("oracle_div_streak", None)
                    flip = lc.evaluate_hard_flip(
                        live_apr,
                        pos.get("hard_flip_streak"),
                        hard_flip_apr_pct=cfg.hard_flip_apr_pct,
                        confirm_ticks=cfg.hard_flip_confirm_ticks,
                        clock=exit_clock,
                        reason="apr_decay",
                        defer=defer_soft,
                    )
                    lc.apply_streaks(pos, flip.streaks)
                    if flip.exit:
                        exit_reason = flip.reason
                    if not exit_reason:
                        decay = lc.evaluate_soft_decay(
                            lc.soft_decay_inputs(
                                cfg,
                                live_apr_pct=live_apr,
                                ewma_apr_pct=pos_ewma,
                                hours_held=hours_held,
                                min_hold_hours=cfg.min_hold_hours_before_soft_exit,
                                economics=econ,
                            ),
                            prev_ewma_streak=pos.get("ewma_exit_streak"),
                            prev_low_streak=pos.get("low_apr_streak"),
                            clock=exit_clock,
                            profile=EXIT_PROFILE,
                            reason="apr_decay",
                            defer=defer_soft,
                        )
                        lc.apply_streaks(pos, decay.streaks)
                        if decay.exit:
                            exit_reason = decay.reason

                if (
                    not exit_reason
                    and cfg.enable_underwater_roe_exit
                    and hours_held >= cfg.underwater_roe_min_hold_hours
                    and (paid_back_now or not EXIT_PROFILE.underwater_requires_paid_back)
                ):
                    margin_locked_pos = max(as_float(pos.get("margin_locked_usd"), 0.0), 1.0)
                    leg_ntl_pos = max(as_float(pos.get("leg_notional_usd"), cfg.slot_notional_usd), 1.0)
                    locked_roe_12h = lc.locked_roe_apr_pct(
                        lc.underwater_carry_apr_pct(
                            profile=EXIT_PROFILE,
                            ewma_apr_pct=pos_ewma,
                            live_apr_pct=live_apr,
                            ewma_12h_apr_pct=ewma_12h,
                            hours_held=hours_held,
                            min_hold_hours=cfg.underwater_roe_min_hold_hours,
                        ),
                        notional_usd=leg_ntl_pos,
                        locked_capital_usd=margin_locked_pos,
                    )
                    tier0_ref = lc.tier0_benchmark_apr_pct(
                        profile=EXIT_PROFILE,
                        reserve_benchmark_apr_pct=as_float(cfg.reserve_benchmark_apr_pct, 0.0),
                        idle_cash_apr_pct=eff_idle_apr_pct,
                    )
                    is_underwater_roe = lc.underwater_roe_qualifies(
                        roe_apr_pct=locked_roe_12h,
                        tier0_apr_pct=tier0_ref,
                        gap_apr_pct=cfg.underwater_roe_gap_apr_pct,
                        hours_held=hours_held,
                        min_hold_hours=cfg.underwater_roe_min_hold_hours,
                        shortfall_usd=lc.underwater_shortfall_usd(
                            tier0_apr_pct=tier0_ref,
                            roe_apr_pct=locked_roe_12h,
                            locked_capital_usd=margin_locked_pos,
                            horizon_days=max(1.0, cfg.underwater_roe_horizon_days),
                        ),
                        est_exit_cost_usd=est_exit_chk,
                        cost_mult=cfg.underwater_roe_exit_cost_mult,
                        paid_back=paid_back_now,
                        profile=EXIT_PROFILE,
                    )
                    off_hours_uw_ok = (not defer_soft) or (
                        hours_held >= cfg.underwater_off_hours_bypass_hours and live_apr < -2.0
                    )
                    # hip3 counts underwater confirmations per tick (not wall-clock spaced like the other sleeves).
                    if is_underwater_roe and off_hours_uw_ok:
                        pos["underwater_roe_streak"] = int(pos.get("underwater_roe_streak") or 0) + 1
                        if pos["underwater_roe_streak"] >= max(1, int(cfg.underwater_roe_confirm_ticks)):
                            exit_reason = f"underwater_roe_below_tier0({locked_roe_12h:+.1f}%<{tier0_ref:.1f}%)"
                    else:
                        pos["underwater_roe_streak"] = 0

            if exit_reason:
                _close_hip3_position(base, exit_reason)

        # 3. Scan cross-builder candidates (restricted to allowed_dexes if configured) and update local clean streaks
        allowed_dex_set = {str(d).strip().lower() for d in cfg.allowed_dexes if str(d).strip()}
        if allowed_dex_set:
            if cfg.enable_lighter_rwa:
                allowed_dex_set.add("lighter")
            if cfg.enable_variational_rwa:
                allowed_dex_set.add("variational")
        scan_markets = [
            m
            for m in live_markets
            if (cfg.enable_lighter_rwa or (str(getattr(m, "dex", "") or "").strip().lower() != "lighter" and not str(getattr(m, "full_symbol", "") or "").startswith("lighter:")))
            and (cfg.enable_variational_rwa or (str(getattr(m, "dex", "") or "").strip().lower() != "variational" and not str(getattr(m, "full_symbol", "") or "").startswith("variational:")))
            and (not allowed_dex_set or str(getattr(m, "dex", "") or "").strip().lower() in allowed_dex_set)
        ]
        opps = hip3.scan_hip3_cross_builder_arb(
            scan_markets,
            min_leg_vol_usd=cfg.min_leg_vol_usd,
            min_spread_apr_pct=cfg.entry_apr_pct,
            book_fetcher=None,  # L2 books fetched below only for streak-qualified candidates
        )
        if cfg.crowded_short_convexity_bonus_apr_pct > 0.0 and opps:
            # Prioritize liquid HIP-3 equities/indices where the long leg collects deeply negative
            # crowded-short funding (positive carry + short-squeeze convexity).
            opps = sorted(
                opps,
                key=lambda o: -(
                    o.spread_apr_pct
                    + (
                        cfg.crowded_short_convexity_bonus_apr_pct
                        if (
                            o.base_symbol.upper() not in hip3.CRYPTO_24X7_BASES
                            and o.long_apr_pct <= cfg.crowded_short_funding_apr_threshold
                        )
                        else 0.0
                    )
                ),
            )
        ewma_apr_by_key: dict[str, float] = dict(state.get("ewma_apr_by_key") or {})
        ora_hist_by_key: dict[str, list[float]] = {
            str(k): [float(x) for x in (v or [])]
            for k, v in (state.get("oracle_div_history_by_key") or {}).items()
        }
        med_ora_by_key: dict[str, float] = dict(state.get("median_oracle_div_bps_by_key") or {})
        apr_hist_by_key: dict[str, list[list[float]]] = {
            str(k): [[float(pt_row[0]), float(pt_row[1])] for pt_row in (v or []) if isinstance(pt_row, (list, tuple)) and len(pt_row) >= 2]
            for k, v in (state.get("apr_history_by_key") or {}).items()
        }
        clean_keys: list[str] = []
        alpha = max(0.05, min(1.0, float(cfg.ewma_alpha)))
        ora_win = max(1, int(cfg.oracle_div_history_window))
        apr_win = max(6, int(cfg.apr_history_window))
        min_hist_spacing_ms = int(max(0.0, float(cfg.min_streak_spacing_hours)) * 3_600_000)
        seen_ora_keys: set[str] = set()
        for opp in opps:
            if not (math.isfinite(opp.spread_apr_pct) and math.isfinite(opp.oracle_divergence_bps)):
                continue
            k_opp = f"{opp.base_symbol}:{opp.short_symbol}->{opp.long_symbol}"
            seen_ora_keys.add(k_opp)
            if not nav_guard_triggered:
                prev_e = ewma_apr_by_key.get(k_opp)
                ewma_v = opp.spread_apr_pct if prev_e is None else (alpha * opp.spread_apr_pct + (1.0 - alpha) * float(prev_e))
                ewma_apr_by_key[k_opp] = round(ewma_v, 4)

                o_hist = ora_hist_by_key.setdefault(k_opp, [])
                o_hist.append(round(float(opp.oracle_divergence_bps), 4))
                if len(o_hist) > ora_win:
                    del o_hist[:-ora_win]
                med_ora = float(statistics.median(o_hist))
                med_ora_by_key[k_opp] = round(med_ora, 3)

                a_hist = apr_hist_by_key.setdefault(k_opp, [])
                if not a_hist or (ts_ms - int(a_hist[-1][0])) >= max(1, min_hist_spacing_ms):
                    a_hist.append([float(ts_ms), round(float(opp.spread_apr_pct), 4)])
                    if len(a_hist) > apr_win:
                        del a_hist[:-apr_win]
            else:
                ewma_v = float(ewma_apr_by_key.get(k_opp, opp.spread_apr_pct))
                med_ora = float(med_ora_by_key.get(k_opp, opp.oracle_divergence_bps))
            eff_gate_apr = ewma_v if cfg.use_ewma_entry_gate else opp.spread_apr_pct
            eff_ora_cap_c, eff_med_base_c = _effective_hip3_oracle_caps(opp, cfg)
            high_apr_c = float(opp.spread_apr_pct) >= 100.0
            eff_med_cap_c = (
                min(eff_ora_cap_c, max(eff_med_base_c, 12.0))
                if (high_apr_c and eff_med_base_c > 0.0)
                else eff_med_base_c
            )
            if (
                not (admission and opp.base_symbol in admission.until)
                and not (opp.base_symbol in closed_this_tick and opp.base_symbol in reentry_pending)
                and opp.spread_apr_pct >= cfg.entry_apr_pct
                and eff_gate_apr >= cfg.entry_apr_pct
                and not opp.oracle_risk_warning
                and opp.oracle_divergence_bps <= eff_ora_cap_c
                and (
                    not _is_oracle_median_blocked(opp.base_symbol, med_ora, cfg, effective_cap_bps=eff_med_base_c)
                    or (high_apr_c and med_ora <= eff_med_cap_c)
                )
            ):
                clean_keys.append(k_opp)
        if not nav_guard_triggered:
            for pos_b, pos_v in positions.items():
                k_pos = f"{pos_b}:{pos_v.get('short_symbol')}->{pos_v.get('long_symbol')}"
                if k_pos not in seen_ora_keys:
                    o_hist = ora_hist_by_key.setdefault(k_pos, [])
                    o_hist.append(round(float(pos_v.get("live_oracle_div_bps", 0.0)), 4))
                    if len(o_hist) > ora_win:
                        del o_hist[:-ora_win]
                    med_ora_by_key[k_pos] = round(float(statistics.median(o_hist)), 3)
        state["ewma_apr_by_key"] = ewma_apr_by_key
        state["oracle_div_history_by_key"] = ora_hist_by_key
        state["median_oracle_div_bps_by_key"] = med_ora_by_key
        state["apr_history_by_key"] = apr_hist_by_key
        if nav_guard_triggered:
            new_streaks = dict(state.get("clean_streaks") or {})
        else:
            new_streaks = update_streak_map(
                state.get("clean_streaks") or {},
                clean_keys,
                now_ms=ts_ms,
                min_spacing_hours=cfg.min_streak_spacing_hours,
            )
            state["clean_streaks"] = new_streaks
        external_streaks = _load_external_clean_streaks(frontier_summary_path)

        # 4. Open qualified new pairs within slot & split-margin limits
        opened_symbols: list[str] = []
        gated_stats = {
            "skipped_oracle": 0,
            "skipped_oracle_median": 0,
            "skipped_isolated": 0,
            "skipped_streak": 0,
            "skipped_l2_slip": 0,
            "skipped_basis": 0,
            "skipped_basis_source": 0,
            "skipped_payback": 0,
            "skipped_half_life": 0,
            "skipped_alo_safety": 0,
            "skipped_margin": 0,
            "skipped_ewma": 0,
            "skipped_premium_contradiction": 0,
            "skipped_growth_mode": 0,
            "skipped_oi": 0,
            "skipped_protective_cooldown": 0,
        }
        est_equity = float(state["equity_usd"]) + tick_funding_usd + tick_basis_mtm_usd + tick_idle_yield_usd - tick_costs_usd
        used_margin = sum(float(p.get("margin_locked_usd", 0.0)) for p in positions.values())
        max_margin_usd = max(0.0, est_equity * cfg.max_margin_utilization)
        has_paid_back_slot = any(
            bool(p.get("payback_achieved")) and not p.get("split_margin_leg_liquidated")
            for p in positions.values()
        )

        ranked_opps = opps
        if cfg.basis_mean_reversion_weight > 0.0 and opps:
            w_bmr = float(cfg.basis_mean_reversion_weight)
            ranked_opps = sorted(
                opps,
                key=lambda o: -(
                    float(o.spread_apr_pct)
                    + w_bmr * min(50.0, max(0.0, float(o.mark_basis_bps) - abs(float(o.oracle_divergence_bps))))
                ),
            )

        for opp in (ranked_opps if (not exit_only and not nav_guard_triggered) else []):
            if len(positions) >= cfg.max_slots and not has_paid_back_slot:
                break
            if opp.base_symbol in positions or opp.base_symbol in closed_this_tick:
                continue
            key = f"{opp.base_symbol}:{opp.short_symbol}->{opp.long_symbol}"
            opp_dir = f"{opp.short_symbol}/{opp.long_symbol}"
            if admission and opp.base_symbol in admission.until:
                admission.report["cooldown_rejections"] += 1
                record_gate_rejection(state, ts_ms=ts_ms, symbol=opp.base_symbol, venue="hip3", apr_pct=opp.spread_apr_pct,
                                      reason="carry_cooldown", detail=f"until_ms={admission.until[opp.base_symbol]}", direction=opp_dir)
                continue
            if opp.base_symbol in protective_until:
                gated_stats["skipped_protective_cooldown"] += 1
                record_gate_rejection(state, ts_ms=ts_ms, symbol=opp.base_symbol, venue="hip3", apr_pct=opp.spread_apr_pct,
                                      reason="carry_cooldown", detail=f"protective_exit_until_ms={protective_until[opp.base_symbol]}", direction=opp_dir)
                continue
            if cfg.max_entry_basis_bps > 0.0 and float(opp.mark_basis_bps) > cfg.max_entry_basis_bps:
                gated_stats["skipped_basis"] += 1
                record_gate_rejection(state, ts_ms=ts_ms, symbol=opp.base_symbol, venue="hip3", apr_pct=opp.spread_apr_pct,
                                      reason="basis_gate", detail=f"dislocated_mark_basis={float(opp.mark_basis_bps):.2f}bps", direction=opp_dir)
                continue
            if cfg.require_growth_mode and not opp.both_growth_mode:
                gated_stats["skipped_growth_mode"] += 1
                record_gate_rejection(state, ts_ms=ts_ms, symbol=opp.base_symbol, venue="hip3", apr_pct=opp.spread_apr_pct, reason="growth_mode", detail="not_both_growth_mode", direction=opp_dir)
                continue
            if cfg.min_leg_oi_usd > 0.0:
                s_oi = float(getattr(opp, "short_oi_usd", 0.0) or 0.0)
                l_oi = float(getattr(opp, "long_oi_usd", 0.0) or 0.0)
                if (s_oi > 0.0 and s_oi < cfg.min_leg_oi_usd) or (l_oi > 0.0 and l_oi < cfg.min_leg_oi_usd):
                    gated_stats["skipped_oi"] += 1
                    record_gate_rejection(state, ts_ms=ts_ms, symbol=opp.base_symbol, venue="hip3", apr_pct=opp.spread_apr_pct, reason="min_oi", detail=f"s_oi={s_oi:.0f},l_oi={l_oi:.0f}<{cfg.min_leg_oi_usd:.0f}", direction=opp_dir)
                    continue
            allow_us_wknd = False
            if cfg.block_off_hours_entries and hip3.is_hip3_underlying_off_hours(
                opp.base_symbol, ts_ms, ny_session=ny_session
            ):
                eff_ny_sess = ny_session or hip3.classify_ny_tradfi_session(ts_ms)
                allow_us_ovn = (
                    cfg.allow_liquid_us_overnight_entries
                    and eff_ny_sess == "US_OVERNIGHT"
                    and opp.base_symbol.strip().upper() not in hip3.KRX_EQUITY_BASES
                    and not opp.oracle_risk_warning
                    and float(opp.oracle_divergence_bps) <= float(cfg.liquid_us_overnight_max_oracle_div_bps)
                    and float(opp.spread_apr_pct) >= float(cfg.liquid_us_overnight_min_spread_apr_pct)
                )
                # Measure weekend persistence strictly against weekend_min_persistent_spread_apr_pct
                # (never let ordinary 20-30% carry streaks qualify a transient spike >120%).
                wk_hist = apr_hist_by_key.get(key) or []
                wk_run_cnt = 0
                wk_earliest_ms = ts_ms
                for pt in reversed(wk_hist):
                    if not isinstance(pt, (list, tuple)) or len(pt) < 2:
                        continue
                    pt_ms = int(as_float(pt[0], 0.0))
                    pt_apr = as_float(pt[1], 0.0)
                    if pt_apr > float(cfg.weekend_min_persistent_spread_apr_pct):
                        wk_run_cnt += 1
                        if pt_ms > 0:
                            wk_earliest_ms = min(wk_earliest_ms, pt_ms)
                    else:
                        break
                wk_persist_hours = (ts_ms - wk_earliest_ms) / 3_600_000.0 if wk_run_cnt >= 2 else 0.0
                wk_persist_ok = (
                    wk_run_cnt >= max(2, int(cfg.min_clean_streak))
                    and wk_persist_hours >= float(cfg.weekend_min_persistence_hours)
                )
                allow_us_wknd = (
                    cfg.allow_weekend_extreme_carry_entries
                    and eff_ny_sess == "US_WEEKEND"
                    and opp.base_symbol.strip().upper() not in hip3.KRX_EQUITY_BASES
                    and not opp.oracle_risk_warning
                    and float(opp.oracle_divergence_bps) < float(cfg.weekend_max_oracle_div_bps)
                    and float(opp.spread_apr_pct) > float(cfg.weekend_min_persistent_spread_apr_pct)
                    and wk_persist_ok
                )
                if not (allow_us_ovn or allow_us_wknd):
                    record_gate_rejection(state, ts_ms=ts_ms, symbol=opp.base_symbol, venue="hip3", apr_pct=opp.spread_apr_pct, reason="off_hours", detail="underlying_cash_closed", direction=opp_dir)
                    continue
            eff_ora_cap_entry, eff_med_base_entry = _effective_hip3_oracle_caps(opp, cfg)
            if opp.oracle_risk_warning or opp.oracle_divergence_bps > eff_ora_cap_entry:
                gated_stats["skipped_oracle"] += 1
                record_gate_rejection(state, ts_ms=ts_ms, symbol=opp.base_symbol, venue="hip3", apr_pct=opp.spread_apr_pct, reason="oracle_div", detail=f"ora={opp.oracle_divergence_bps:.2f}bps>{eff_ora_cap_entry:.1f}", direction=opp_dir)
                continue
            med_ora = float(med_ora_by_key.get(key, opp.oracle_divergence_bps))
            high_apr_carry = float(opp.spread_apr_pct) >= 100.0
            eff_med_ora_cap = (
                min(eff_ora_cap_entry, max(eff_med_base_entry, 12.0))
                if (high_apr_carry and eff_med_base_entry > 0.0)
                else eff_med_base_entry
            )
            if _is_oracle_median_blocked(opp.base_symbol, med_ora, cfg, effective_cap_bps=eff_med_base_entry) and (not high_apr_carry or med_ora > eff_med_ora_cap):
                gated_stats["skipped_oracle"] += 1
                gated_stats["skipped_oracle_median"] += 1
                record_gate_rejection(
                    state,
                    ts_ms=ts_ms,
                    symbol=opp.base_symbol,
                    venue="hip3",
                    apr_pct=opp.spread_apr_pct,
                    reason="oracle_div_median",
                    detail=f"med_ora={med_ora:.2f}bps>{eff_med_base_entry:.1f}",
                    direction=opp_dir,
                )
                continue
            if opp.any_only_isolated and not cfg.allow_only_isolated:
                gated_stats["skipped_isolated"] += 1
                continue

            ewma_apr = float(ewma_apr_by_key.get(key, opp.spread_apr_pct))
            if cfg.use_ewma_entry_gate and ewma_apr < cfg.entry_apr_pct:
                gated_stats["skipped_ewma"] += 1
                record_gate_rejection(state, ts_ms=ts_ms, symbol=opp.base_symbol, venue="hip3", apr_pct=opp.spread_apr_pct, reason="ewma_gate", detail=f"ewma={ewma_apr:.1f}%<{cfg.entry_apr_pct:.1f}%", direction=opp_dir)
                continue
            local_streak = streak_count(new_streaks.get(key))
            if opp.base_symbol in reentry_pending and local_streak < cfg.min_clean_streak:
                gated_stats["skipped_streak"] += 1
                record_gate_rejection(
                    state, ts_ms=ts_ms, symbol=opp.base_symbol, venue="hip3",
                    apr_pct=opp.spread_apr_pct, reason="persistence", direction=opp_dir,
                    detail=f"after_loss_streak={local_streak}<{cfg.min_clean_streak}",
                )
                continue
            # The frontier tracker counts streaks at a looser oracle cap (25 bps) with no wall-clock
            # spacing. It may only bootstrap a cold ledger (first tick ever); once this ledger has its
            # own history, a pair dirty on earlier ticks must not open on its first clean tick just
            # because the external count says so (SKHX at 16-25 bps -> 11 bps).
            if prev_ms <= 0 and local_streak >= 1:
                eff_streak = max(local_streak, int(external_streaks.get(key, 0)))
            else:
                eff_streak = local_streak
            soft_persistence_starter_used = False
            chosen_soft_scale = eff_soft_persist_scale
            if eff_streak < cfg.min_clean_streak:
                can_soft_persist = (
                    eff_soft_persist_enabled
                    and len(positions) < cfg.max_slots
                    and eff_streak >= 1
                    and float(opp.spread_apr_pct) >= eff_soft_persist_hurdle_mult * float(cfg.entry_apr_pct)
                    and ewma_apr > 0.0
                    and ((not cfg.use_ewma_entry_gate) or ewma_apr >= cfg.entry_apr_pct)
                )
                can_alo_soft_starter = (
                    enable_soft_persistence_entry is not False
                    and cfg.enable_soft_persistence_entry is not False
                    and cfg.enable_alo_soft_starter
                    and cfg.use_alo_maker_active
                    and cfg.require_growth_mode
                    and opp.both_growth_mode
                    and len(positions) < cfg.max_slots
                    and eff_streak >= 1
                    and float(opp.spread_apr_pct) >= max(float(cfg.entry_apr_pct), float(cfg.alo_soft_starter_min_apr_pct))
                    and ewma_apr > 0.0
                    and ((not cfg.use_ewma_entry_gate) or ewma_apr >= cfg.entry_apr_pct)
                    and float(opp.mark_basis_bps) >= float(cfg.min_exec_basis_bps)
                    and not opp.oracle_risk_warning
                )
                if can_soft_persist:
                    soft_persistence_starter_used = True
                    chosen_soft_scale = eff_soft_persist_scale
                elif can_alo_soft_starter:
                    soft_persistence_starter_used = True
                    chosen_soft_scale = max(0.05, min(1.0, float(cfg.alo_soft_starter_scale)))
                else:
                    gated_stats["skipped_streak"] += 1
                    record_gate_rejection(state, ts_ms=ts_ms, symbol=opp.base_symbol, venue="hip3", apr_pct=opp.spread_apr_pct, reason="persistence", detail=f"streak={eff_streak}<{cfg.min_clean_streak}", direction=opp_dir)
                    continue

            wknd_scale = max(0.05, min(1.0, float(cfg.weekend_slot_scale))) if allow_us_wknd else 1.0
            iso_scale = cfg.isolated_slot_scale if opp.any_only_isolated else 1.0
            soft_scale = chosen_soft_scale if soft_persistence_starter_used else 1.0
            eff_slot_scale = round(iso_scale * wknd_scale * soft_scale, 4)
            leg_notional = round(
                cfg.slot_notional_usd * iso_scale * wknd_scale * soft_scale, 2
            )
            if cfg.max_leg_oi_share > 0.0:
                leg_ois = [
                    v
                    for v in (
                        float(getattr(opp, "short_oi_usd", 0.0) or 0.0),
                        float(getattr(opp, "long_oi_usd", 0.0) or 0.0),
                    )
                    if v > 0.0
                ]
                if leg_ois:
                    oi_cap_ntl = round(min(leg_ois) * cfg.max_leg_oi_share, 2)
                    leg_notional = min(leg_notional, oi_cap_ntl)
                    if leg_notional < cfg.min_oi_scaled_notional_usd:
                        gated_stats["skipped_oi"] += 1
                        continue
            if cfg.child_clip_usd > 0.0 and not cfg.enable_concave_child_slicing:
                leg_notional = round(min(leg_notional, cfg.child_clip_usd), 2)
            min_possible_ntl = (
                round(min(leg_notional, cfg.child_clip_usd), 2)
                if (cfg.enable_concave_child_slicing and cfg.child_clip_usd > 0.0)
                else leg_notional
            )
            need_switch = len(positions) >= cfg.max_slots
            if not need_switch:
                avail_ntl = round(max(0.0, (max_margin_usd - used_margin) * max(cfg.per_leg_leverage, 1.0) / 2.0), 2)
                if avail_ntl + 1e-6 < min_possible_ntl:
                    gated_stats["skipped_margin"] += 1
                    continue
                if cfg.enable_concave_child_slicing and avail_ntl < leg_notional:
                    leg_notional = avail_ntl
            pair_margin = round((2.0 * leg_notional) / max(cfg.per_leg_leverage, 1.0), 2)

            s_mkt = by_symbol.get(opp.short_symbol)
            l_mkt = by_symbol.get(opp.long_symbol)
            if not (s_mkt and l_mkt):
                continue
            if not (
                math.isfinite(s_mkt.mark_px)
                and s_mkt.mark_px > 0.0
                and math.isfinite(l_mkt.mark_px)
                and l_mkt.mark_px > 0.0
                and math.isfinite(opp.spread_apr_pct)
            ):
                continue

            if s_mkt.oracle_px > 0:
                s_prem_bps = (s_mkt.mark_px - s_mkt.oracle_px) / s_mkt.oracle_px * 1e4
                if s_prem_bps < -cfg.premium_contradiction_bps:
                    gated_stats["skipped_premium_contradiction"] += 1
                    record_gate_rejection(state, ts_ms=ts_ms, symbol=opp.base_symbol, venue="hip3", apr_pct=opp.spread_apr_pct, reason="basis_gate", detail=f"prem={s_prem_bps:.1f}bps", direction=opp_dir)
                    continue

            raw_s_book = get_book(opp.short_symbol)
            raw_l_book = get_book(opp.long_symbol)
            sb, sa = _split_raw_l2_book(raw_s_book)
            lb, la = _split_raw_l2_book(raw_l_book)
            l2_eval_clip = min(leg_notional, cfg.child_clip_usd) if cfg.child_clip_usd > 0.0 else leg_notional
            concave_impact_bps = 0.0
            if cfg.enable_concave_child_slicing and cfg.child_clip_usd > 0.0 and leg_notional > cfg.child_clip_usd:
                min_d5 = min(compute_top5_book_depth_usd(sb), compute_top5_book_depth_usd(la))
                if min_d5 > 0.0:
                    sl_plan = plan_concave_child_slices(
                        leg_notional,
                        min_d5,
                        eta=cfg.concave_impact_eta,
                        replenishment_half_life_sec=cfg.replenishment_half_life_sec,
                        max_exec_sec=cfg.max_slice_exec_sec,
                        min_slice_usd=min(cfg.child_clip_usd, 500.0),
                        max_slice_impact_bps=cfg.max_l2_slip_bps,
                    )
                    if (
                        sl_plan.feasible
                        and sl_plan.child_clip_usd > 0.0
                        and sl_plan.total_exec_sec <= cfg.max_slice_exec_sec + 1e-6
                    ):
                        l2_eval_clip = min(leg_notional, sl_plan.child_clip_usd, cfg.child_clip_usd)
                        concave_impact_bps = max(0.0, float(sl_plan.concave_impact_bps))
                    else:
                        leg_notional = round(min(leg_notional, cfg.child_clip_usd), 2)
                        pair_margin = round((2.0 * leg_notional) / max(cfg.per_leg_leverage, 1.0), 2)
                        l2_eval_clip = leg_notional
                else:
                    leg_notional = round(min(leg_notional, cfg.child_clip_usd), 2)
                    pair_margin = round((2.0 * leg_notional) / max(cfg.per_leg_leverage, 1.0), 2)
                    l2_eval_clip = leg_notional
            eff_max_l2_slip = (
                min(15.0, cfg.max_l2_slip_bps * 2.0)
                if high_apr_carry
                else (
                    max(cfg.max_l2_slip_bps, 10.0)
                    if (
                        cfg.use_alo_maker_active
                        and cfg.require_growth_mode
                        and cfg.max_l2_slip_bps >= 6.0
                        and float(opp.spread_apr_pct) >= 25.0
                        and float(cfg.max_payback_hours) <= 72.0
                    )
                    else cfg.max_l2_slip_bps
                )
            )
            exec_basis, l2_slip, full_ok = cds.compute_executable_cross_dex_entry_bps(
                sb, sa, lb, la, short_hl=True, clip_usd=l2_eval_clip
            )
            if concave_impact_bps > 0.0 and l2_slip is not None and math.isfinite(l2_slip):
                l2_slip = round(max(float(l2_slip), concave_impact_bps), 4)
            # High-APR both_growth_mode pairs (e.g. NBIS, UNITREE) failing L2 slip at >= $2k (or $1k)
            # engage concave child slicing / smaller starter clips ($1,000 / $500) before rejecting.
            if (
                opp.both_growth_mode
                and float(opp.spread_apr_pct) >= max(float(cfg.entry_apr_pct), 25.0)
                and (
                    not full_ok
                    or l2_slip is None
                    or exec_basis is None
                    or not math.isfinite(l2_slip)
                    or not math.isfinite(exec_basis)
                    or l2_slip > eff_max_l2_slip
                )
                and (l2_eval_clip > 1000.0 + 1e-6 or (cfg.enable_concave_child_slicing and l2_eval_clip > 500.0 + 1e-6))
            ):
                min_d5_fb = min(compute_top5_book_depth_usd(sb), compute_top5_book_depth_usd(la))
                min_starter_floor = max(500.0, float(cfg.min_oi_scaled_notional_usd))
                for sub_clip in (1000.0, 500.0):
                    if sub_clip >= l2_eval_clip - 1e-6 or sub_clip < min_starter_floor - 1e-6:
                        continue
                    eff_sub_clip = min(leg_notional, sub_clip)
                    sub_basis, sub_slip, sub_full_ok = cds.compute_executable_cross_dex_entry_bps(
                        sb, sa, lb, la, short_hl=True, clip_usd=eff_sub_clip
                    )
                    if (
                        not sub_full_ok
                        or sub_slip is None
                        or sub_basis is None
                        or not math.isfinite(sub_slip)
                        or not math.isfinite(sub_basis)
                    ):
                        continue
                    if cfg.enable_concave_child_slicing and leg_notional > eff_sub_clip and min_d5_fb > 0.0:
                        sl_sub = plan_concave_child_slices(
                            leg_notional,
                            min_d5_fb,
                            eta=cfg.concave_impact_eta,
                            replenishment_half_life_sec=cfg.replenishment_half_life_sec,
                            max_exec_sec=cfg.max_slice_exec_sec,
                            min_slice_usd=min(eff_sub_clip, 500.0),
                            max_slice_impact_bps=eff_max_l2_slip,
                        )
                        if (
                            sl_sub.feasible
                            and sl_sub.child_clip_usd > 0.0
                            and sl_sub.total_exec_sec <= cfg.max_slice_exec_sec + 1e-6
                        ):
                            eff_sub_slip = round(
                                max(float(sub_slip), max(0.0, float(sl_sub.concave_impact_bps))), 4
                            )
                            if eff_sub_slip <= eff_max_l2_slip:
                                l2_eval_clip = min(leg_notional, float(sl_sub.child_clip_usd), eff_sub_clip)
                                exec_basis, l2_slip, full_ok = sub_basis, eff_sub_slip, True
                                break
                    if float(sub_slip) <= eff_max_l2_slip:
                        leg_notional = round(eff_sub_clip, 2)
                        pair_margin = round((2.0 * leg_notional) / max(cfg.per_leg_leverage, 1.0), 2)
                        l2_eval_clip = leg_notional
                        exec_basis, l2_slip, full_ok = sub_basis, float(sub_slip), True
                        break
            use_alo_entry = cfg.use_alo_maker_active
            s_is_rfq = _is_rfq_venue_market(s_mkt)
            l_is_rfq = _is_rfq_venue_market(l_mkt)
            s_q_pre: Any = None
            l_q_pre: Any = None
            if use_alo_entry and (
                not full_ok
                or l2_slip is None
                or exec_basis is None
                or not math.isfinite(l2_slip)
                or not math.isfinite(exec_basis)
            ):
                s_q_pre = (
                    None
                    if s_is_rfq
                    else compute_passive_execution_quote(
                        opp.short_symbol,
                        "sell",
                        l2_book=raw_s_book,
                        mid_px=s_mkt.mark_px,
                        notional_usd=l2_eval_clip,
                        growth_mode=s_mkt.growth_mode,
                        maker_fee_bps=_leg_fee_bps(s_mkt, use_taker=False),
                        urgency=cfg.passive_urgency,
                        horizon_sec=cfg.passive_horizon_sec,
                        reduce_only=False,
                        now_ms=ts_ms,
                    )
                )
                l_q_pre = (
                    None
                    if l_is_rfq
                    else compute_passive_execution_quote(
                        opp.long_symbol,
                        "buy",
                        l2_book=raw_l_book,
                        mid_px=l_mkt.mark_px,
                        notional_usd=l2_eval_clip,
                        growth_mode=l_mkt.growth_mode,
                        maker_fee_bps=_leg_fee_bps(l_mkt, use_taker=False),
                        urgency=cfg.passive_urgency,
                        horizon_sec=cfg.passive_horizon_sec,
                        reduce_only=False,
                        now_ms=ts_ms,
                    )
                )
                s_pre_ok = s_is_rfq or (s_q_pre.post_only_safe and s_q_pre.halt_reason is None)
                l_pre_ok = l_is_rfq or (l_q_pre.post_only_safe and l_q_pre.halt_reason is None)
                if (not s_pre_ok) or (not l_pre_ok):
                    gated_stats["skipped_alo_safety"] += 1
                    s_det = "rfq" if s_is_rfq else f"{s_q_pre.post_only_safe}/{s_q_pre.halt_reason}"
                    l_det = "rfq" if l_is_rfq else f"{l_q_pre.post_only_safe}/{l_q_pre.halt_reason}"
                    record_gate_rejection(
                        state,
                        ts_ms=ts_ms,
                        symbol=opp.base_symbol,
                        venue="hip3",
                        apr_pct=opp.spread_apr_pct,
                        reason="alo_safety",
                        detail=f"s={s_det},l={l_det}",
                        direction=opp_dir,
                    )
                    continue
            if (
                not full_ok
                or l2_slip is None
                or exec_basis is None
                or (not math.isfinite(l2_slip))
                or (not math.isfinite(exec_basis))
                or l2_slip > eff_max_l2_slip
            ):
                gated_stats["skipped_l2_slip"] += 1
                record_gate_rejection(state, ts_ms=ts_ms, symbol=opp.base_symbol, venue="hip3", apr_pct=opp.spread_apr_pct, reason="l2_slippage", detail=f"l2_slip={l2_slip}", direction=opp_dir)
                continue
            book_mid_basis = cds.compute_book_mid_basis_bps(sb, sa, lb, la, short_hl=True)
            eff_max_book_mark_div = (
                max(cfg.max_book_mark_divergence_bps, 18.0)
                if high_apr_carry
                else cfg.max_book_mark_divergence_bps
            )
            if (
                book_mid_basis is None
                or (not math.isfinite(book_mid_basis))
                or abs(book_mid_basis - opp.mark_basis_bps) > eff_max_book_mark_div
            ):
                gated_stats["skipped_basis_source"] += 1
                record_gate_rejection(state, ts_ms=ts_ms, symbol=opp.base_symbol, venue="hip3", apr_pct=opp.spread_apr_pct, reason="book_mark_div", detail="book_mark_div", direction=opp_dir)
                continue
            # Positions are marked on mark_px: an L2 basis better than the mark basis never realizes,
            # and the part of the mark basis explained by builder oracle divergence is structural
            # (it does not converge to zero), so it is never credited as an edge.
            mark_credit = cds.credited_entry_basis_bps(exec_basis, opp.mark_basis_bps)
            eff_min_exec_basis = (
                min(cfg.min_exec_basis_bps, -12.0)
                if high_apr_carry
                else cfg.min_exec_basis_bps
            )
            if (not math.isfinite(mark_credit)) or mark_credit < eff_min_exec_basis:
                gated_stats["skipped_basis"] += 1
                record_gate_rejection(state, ts_ms=ts_ms, symbol=opp.base_symbol, venue="hip3", apr_pct=opp.spread_apr_pct, reason="basis_gate", detail=f"basis={mark_credit:.2f}bps", direction=opp_dir)
                continue
            credited_basis = (
                max(0.0, mark_credit - abs(float(opp.oracle_divergence_bps))) if mark_credit > 0 else mark_credit
            )

            entry_short_limit_px: float | None = None
            entry_long_limit_px: float | None = None
            entry_alo_post_only_safe = True
            entry_alo_fill_prob: float | None = None
            if use_alo_entry:
                s_q = (
                    None
                    if s_is_rfq
                    else (
                        s_q_pre
                        or compute_passive_execution_quote(
                            opp.short_symbol,
                            "sell",
                            l2_book=raw_s_book,
                            mid_px=s_mkt.mark_px,
                            notional_usd=l2_eval_clip,
                            growth_mode=s_mkt.growth_mode,
                            maker_fee_bps=_leg_fee_bps(s_mkt, use_taker=False),
                            urgency=cfg.passive_urgency,
                            horizon_sec=cfg.passive_horizon_sec,
                            reduce_only=False,
                            now_ms=ts_ms,
                        )
                    )
                )
                l_q = (
                    None
                    if l_is_rfq
                    else (
                        l_q_pre
                        or compute_passive_execution_quote(
                            opp.long_symbol,
                            "buy",
                            l2_book=raw_l_book,
                            mid_px=l_mkt.mark_px,
                            notional_usd=l2_eval_clip,
                            growth_mode=l_mkt.growth_mode,
                            maker_fee_bps=_leg_fee_bps(l_mkt, use_taker=False),
                            urgency=cfg.passive_urgency,
                            horizon_sec=cfg.passive_horizon_sec,
                            reduce_only=False,
                            now_ms=ts_ms,
                        )
                    )
                )
                s_ok = s_is_rfq or (s_q is not None and s_q.post_only_safe and s_q.halt_reason is None)
                l_ok = l_is_rfq or (l_q is not None and l_q.post_only_safe and l_q.halt_reason is None)
                if (not s_ok) or (not l_ok):
                    gated_stats["skipped_alo_safety"] += 1
                    s_det = "rfq" if s_q is None else f"{s_q.post_only_safe}/{s_q.halt_reason}"
                    l_det = "rfq" if l_q is None else f"{l_q.post_only_safe}/{l_q.halt_reason}"
                    record_gate_rejection(
                        state,
                        ts_ms=ts_ms,
                        symbol=opp.base_symbol,
                        venue="hip3",
                        apr_pct=opp.spread_apr_pct,
                        reason="alo_safety",
                        detail=f"s={s_det},l={l_det}",
                        direction=opp_dir,
                    )
                    continue
                entry_fee_bps = (
                    (_leg_fee_bps(s_mkt, use_taker=True) if s_q is None else float(s_q.maker_fee_bps))
                    + (_leg_fee_bps(l_mkt, use_taker=True) if l_q is None else float(l_q.maker_fee_bps))
                )
                s_entry_slip = (
                    _leg_rfq_vwap_slip_bps(raw_s_book, side="sell", clip_usd=l2_eval_clip)
                    if s_q is None
                    else (
                        cfg.alo_adverse_selection_half_spread_mult * _book_half_spread_bps(raw_s_book)
                        if cfg.alo_adverse_selection_half_spread_mult > 0.0
                        else 0.0
                    )
                )
                l_entry_slip = (
                    _leg_rfq_vwap_slip_bps(raw_l_book, side="buy", clip_usd=l2_eval_clip)
                    if l_q is None
                    else (
                        cfg.alo_adverse_selection_half_spread_mult * _book_half_spread_bps(raw_l_book)
                        if cfg.alo_adverse_selection_half_spread_mult > 0.0
                        else 0.0
                    )
                )
                exec_slip_bps = round(s_entry_slip + l_entry_slip, 4)
                entry_tif = "Alo"
                entry_short_limit_px = None if s_q is None else s_q.limit_px
                entry_long_limit_px = None if l_q is None else l_q.limit_px
                fill_probs = [
                    float(q.fill_prob_est) for q in (s_q, l_q) if q is not None
                ]
                entry_alo_fill_prob = round(min(fill_probs), 4) if fill_probs else 1.0
            else:
                entry_fee_bps = _leg_fee_bps(s_mkt, use_taker=True) + _leg_fee_bps(
                    l_mkt, use_taker=True
                )
                exec_slip_bps = float(l2_slip)
                entry_tif = "Ioc"
                entry_short_limit_px = None
                entry_long_limit_px = None
                entry_alo_post_only_safe = False

            rt_fee_bps = 2.0 * entry_fee_bps
            if cfg.credit_entry_basis_in_breakeven:
                eff_exec_basis = (0.5 * credited_basis) if credited_basis > 0 else credited_basis
                basis_credit = min(max(float(eff_exec_basis), -50.0), entry_fee_bps)
                est_rt_cost_bps = max(1.0, rt_fee_bps + 1.0 * exec_slip_bps - basis_credit)
            else:
                adverse_basis = min(0.0, float(credited_basis))
                est_rt_cost_bps = max(1.0, rt_fee_bps + 2.0 * exec_slip_bps - max(-50.0, adverse_basis))
            disc = max(0.0, min(0.9, float(cfg.funding_mean_reversion_discount)))
            persistent_apr = min(opp.spread_apr_pct, ewma_apr) if admission else opp.spread_apr_pct
            eff_spread_apr = max(0.0, persistent_apr * (1.0 - disc))
            hourly_bps = eff_spread_apr / (hip3.HOURS_PER_YEAR * 100.0) * 1e4
            be_hours = (est_rt_cost_bps / hourly_bps) if hourly_bps > 1e-9 else float("inf")
            if be_hours > cfg.max_payback_hours:
                gated_stats["skipped_payback"] += 1
                record_gate_rejection(state, ts_ms=ts_ms, symbol=opp.base_symbol, venue="hip3", apr_pct=opp.spread_apr_pct, reason="payback_gate", detail=f"be={be_hours:.1f}h", direction=opp_dir)
                continue
            expected_hl_h = estimate_carry_half_life_hours(
                apr_hist_by_key.get(key) or [],
                spread_apr=opp.spread_apr_pct,
                ewma_apr=ewma_apr,
                default_half_life_hours=cfg.default_expected_half_life_hours,
                min_samples=cfg.half_life_min_samples,
                explicit_half_life_hours=getattr(opp, "expected_half_life_hours", None),
                shrink_short_samples=cfg.shrink_short_half_life,
                entry_apr_pct=cfg.entry_apr_pct,
            )
            if soft_persistence_starter_used:
                starter_locked_cap = max(1.0, 2.0 * (leg_notional / max(cfg.per_leg_leverage, 1.0)))
                starter_net_roe = compute_carry_net_roe_apr(
                    spread_apr_pct=min(float(opp.spread_apr_pct), ewma_apr) if ewma_apr > 0.0 else float(opp.spread_apr_pct),
                    leg_notional_usd=leg_notional,
                    total_locked_capital_usd=starter_locked_cap,
                    rt_cost_bps=est_rt_cost_bps,
                    amort_days=cfg.roe_hurdle_amort_days,
                )
                if starter_net_roe < 0.0:
                    gated_stats["skipped_streak"] += 1
                    record_gate_rejection(
                        state,
                        ts_ms=ts_ms,
                        symbol=opp.base_symbol,
                        venue="hip3",
                        apr_pct=opp.spread_apr_pct,
                        reason="persistence",
                        detail=f"soft_persistence_neg_net_carry({starter_net_roe:.2f}%)",
                        direction=opp_dir,
                    )
                    continue
            if cfg.min_roe_excess_over_reserve_apr_pct > 0.0:
                total_locked_capital_usd = 2.0 * (leg_notional / max(cfg.per_leg_leverage, 1.0))
                if admission:
                    expected_net_roe_apr = net_locked_roe(
                        spread_apr_pct=eff_spread_apr, cost_bps=est_rt_cost_bps,
                        horizon_hours=min(expected_hl_h, cfg.max_payback_hours, cfg.roe_hurdle_amort_days * 24),
                        margin_fraction=total_locked_capital_usd / max(leg_notional, 1e-9),
                    )
                else:
                    expected_net_roe_apr = compute_carry_net_roe_apr(
                        spread_apr_pct=opp.spread_apr_pct,
                        leg_notional_usd=leg_notional,
                        total_locked_capital_usd=total_locked_capital_usd,
                        rt_cost_bps=est_rt_cost_bps,
                        amort_days=cfg.roe_hurdle_amort_days,
                    )
                reserve_bench = (
                    float(cfg.reserve_benchmark_apr_pct)
                    if cfg.reserve_benchmark_apr_pct > 0.0
                    else resolve_live_reserve_benchmark_apr(
                        eff_hip3_data_root,
                        default_tier0_apr_pct=(
                            float(cfg.idle_cash_lending_apr_pct)
                            if cfg.idle_cash_lending_apr_pct is not None and cfg.idle_cash_lending_apr_pct > 0.0
                            else 10.42
                        ),
                    )[2]
                )
                roe_hurdle_apr = reserve_bench + cfg.min_roe_excess_over_reserve_apr_pct
                if expected_net_roe_apr < roe_hurdle_apr:
                    record_gate_rejection(
                        state,
                        ts_ms=ts_ms,
                        symbol=opp.base_symbol,
                        venue="hip3",
                        apr_pct=expected_net_roe_apr,
                        reason="roe_hurdle",
                        detail=f"net_roe={expected_net_roe_apr:.2f}%<hurdle={roe_hurdle_apr:.2f}%",
                        direction=opp_dir,
                    )
                    continue
            hl_to_be_ratio = expected_hl_h / max(be_hours, 1e-6)
            if cfg.min_half_life_to_breakeven_ratio > 0.0 and hl_to_be_ratio < cfg.min_half_life_to_breakeven_ratio:
                gated_stats["skipped_half_life"] += 1
                record_gate_rejection(
                    state,
                    ts_ms=ts_ms,
                    symbol=opp.base_symbol,
                    venue="hip3",
                    apr_pct=opp.spread_apr_pct,
                    reason="half_life_gate",
                    detail=f"hl={expected_hl_h:.1f}h/be={be_hours:.1f}h={hl_to_be_ratio:.2f}<{cfg.min_half_life_to_breakeven_ratio:.2f}",
                    direction=opp_dir,
                )
                continue

            if need_switch:
                paid_back_cands = [
                    (b_k, b_p)
                    for b_k, b_p in positions.items()
                    if bool(b_p.get("payback_achieved")) and not b_p.get("split_margin_leg_liquidated")
                ]
                if not paid_back_cands:
                    break
                worst_base, worst_pos = min(
                    paid_back_cands, key=lambda kv: float(kv[1].get("live_spread_apr_pct", 0.0))
                )
                uplift_apr = persistent_apr - float(worst_pos.get("live_spread_apr_pct", 0.0))
                switch_slip = 0.0 if use_alo_entry else (l2_slip + 2.0)
                switch_cost_bps = entry_fee_bps + float(worst_pos.get("entry_fee_bps", 0.6)) + switch_slip
                switch_hourly_bps = max(0.0, uplift_apr * (1.0 - disc)) / (hip3.HOURS_PER_YEAR * 100.0) * 1e4
                switch_be_h = (switch_cost_bps / switch_hourly_bps) if switch_hourly_bps > 1e-9 else float("inf")
                worst_margin = float(worst_pos.get("margin_locked_usd", 0.0))
                if (
                    uplift_apr < cfg.switch_uplift_apr_pct
                    or switch_be_h > cfg.switch_max_payback_hours
                    or (used_margin - worst_margin + pair_margin) > max_margin_usd + 1e-6
                ):
                    continue
                if not _close_hip3_position(worst_base, f"opportunity_switch(+{uplift_apr:.1f}%->{opp.base_symbol})"):
                    continue
                used_margin -= worst_margin
                has_paid_back_slot = any(
                    bool(p.get("payback_achieved")) and not p.get("split_margin_leg_liquidated")
                    for p in positions.values()
                )

            entry_cost_bps = entry_fee_bps + exec_slip_bps
            entry_cost_usd = leg_notional * entry_cost_bps * 1e-4
            tick_costs_usd += entry_cost_usd
            used_margin += pair_margin

            positions[opp.base_symbol] = {
                **(admission.open() if admission else {}),
                "base_symbol": opp.base_symbol,
                "short_symbol": opp.short_symbol,
                "long_symbol": opp.long_symbol,
                "direction": f"Short {opp.short_symbol} / Long {opp.long_symbol}",
                "short_dex": opp.short_dex,
                "long_dex": opp.long_dex,
                "short_funding_interval_hours": float(getattr(s_mkt, "funding_interval_h", 1.0) or 1.0),
                "long_funding_interval_hours": float(getattr(l_mkt, "funding_interval_h", 1.0) or 1.0),
                "short_next_funding_ms": getattr(s_mkt, "next_funding_ms", None),
                "long_next_funding_ms": getattr(l_mkt, "next_funding_ms", None),
                "discrete_short_settlement": bool(
                    _is_rfq_venue_market(s_mkt) or float(getattr(s_mkt, "funding_interval_h", 1.0) or 1.0) > 1.0
                ),
                "discrete_long_settlement": bool(
                    _is_rfq_venue_market(l_mkt) or float(getattr(l_mkt, "funding_interval_h", 1.0) or 1.0) > 1.0
                ),
                "last_short_funding_rate_h": as_float(s_mkt.funding_rate_h, 0.0),
                "last_long_funding_rate_h": as_float(l_mkt.funding_rate_h, 0.0),
                "both_growth_mode": bool(opp.both_growth_mode),
                "any_only_isolated": bool(opp.any_only_isolated),
                "margin_mode": "isolated" if opp.any_only_isolated else "cross",
                "entry_mode": "soft_persistence_starter" if soft_persistence_starter_used else "standard",
                "slot_scale": eff_slot_scale,
                "execution_tif": entry_tif,
                "limit_px": entry_short_limit_px,
                "entry_short_limit_px": entry_short_limit_px,
                "entry_long_limit_px": entry_long_limit_px,
                "post_only_safe": entry_alo_post_only_safe,
                "entry_alo_fill_prob": entry_alo_fill_prob,
                "leg_notional_usd": leg_notional,
                "short_qty": round(leg_notional / s_mkt.mark_px, 8) if s_mkt.mark_px > 0 else 0.0,
                "long_qty": round(leg_notional / l_mkt.mark_px, 8) if l_mkt.mark_px > 0 else 0.0,
                "short_notional_usd": leg_notional,
                "long_notional_usd": leg_notional,
                "net_delta_usd": 0.0,
                "margin_locked_usd": pair_margin,
                "per_leg_leverage": cfg.per_leg_leverage,
                "opened_ms": ts_ms,
                "last_accrual_ms": ts_ms,
                "hours_held": 0.0,
                "entry_short_px": s_mkt.mark_px,
                "entry_long_px": l_mkt.mark_px,
                "last_short_px": s_mkt.mark_px,
                "last_long_px": l_mkt.mark_px,
                "entry_spread_apr_pct": opp.spread_apr_pct,
                "live_spread_apr_pct": opp.spread_apr_pct,
                "ewma_24h_apr_at_entry": round(float(ewma_apr), 4),
                "ewma_spread_apr_pct": round(float(ewma_apr), 4),
                # Return on the 2 * N / L margin locked across both DEXs: spread * L / 2.
                "net_apr_split_margin_pct": round(opp.spread_apr_pct * cfg.per_leg_leverage / 2.0, 2),
                "entry_oracle_div_bps": opp.oracle_divergence_bps,
                "live_oracle_div_bps": opp.oracle_divergence_bps,
                "entry_fee_bps": round(entry_fee_bps, 2),
                "entry_alo_adverse_bps": round(exec_slip_bps, 4) if use_alo_entry else 0.0,
                "entry_l2_slip_bps": round(l2_slip, 2),
                "entry_exec_basis_bps": round(exec_basis, 2),
                "entry_credited_basis_bps": round(credited_basis, 2),
                "live_mark_basis_bps": opp.mark_basis_bps,
                "entry_payback_hours": round(be_hours, 1),
                "entry_expected_half_life_hours": round(expected_hl_h, 2),
                "entry_hl_to_breakeven_ratio": round(hl_to_be_ratio, 3),
                "entry_cost_usd": round(entry_cost_usd, 4),
                "cum_cost_usd": round(entry_cost_usd, 4),
                "cum_funding_usd": 0.0,
                "cum_short_funding_usd": 0.0,
                "cum_long_funding_usd": 0.0,
                "cum_basis_mtm_usd": 0.0,
                "net_pnl_usd": round(-entry_cost_usd, 4),
                "payback_achieved": False,
                "clean_streak": eff_streak,
                "missing_quote_ticks": 0,
            }
            opened_symbols.append(opp.base_symbol)
            reentry_pending.discard(opp.base_symbol)
            trade_rows.append(
                {
                    "ts_ms": ts_ms,
                    "action": "OPEN",
                    "min_payback_hours_at_entry": round(be_hours, 1),
                    "exit_reason": "",
                    "base_symbol": opp.base_symbol,
                    "short_symbol": opp.short_symbol,
                    "long_symbol": opp.long_symbol,
                    "any_only_isolated": bool(opp.any_only_isolated),
                    "both_growth_mode": bool(opp.both_growth_mode),
                    "entry_mode": "soft_persistence_starter" if soft_persistence_starter_used else "standard",
                    "slot_scale": eff_slot_scale,
                    "execution_tif": entry_tif,
                    "limit_px": entry_short_limit_px,
                    "entry_short_limit_px": entry_short_limit_px,
                    "entry_long_limit_px": entry_long_limit_px,
                    "post_only_safe": entry_alo_post_only_safe,
                    "leg_notional_usd": leg_notional,
                    "margin_locked_usd": pair_margin,
                    "spread_apr_pct": opp.spread_apr_pct,
                    "oracle_div_bps": opp.oracle_divergence_bps,
                    "l2_slip_bps": round(l2_slip, 2),
                    "cost_usd": round(entry_cost_usd, 4),
                    "hours_held": 0.0,
                    "final_net_pnl_usd": round(-entry_cost_usd, 4),
                }
            )

        # 5. Update portfolio equity, exit-cost liquidation NAV, split-margin utilization, and persist atomically
        for p in positions.values():
            s_q = as_float(p.get("short_qty"), 0.0)
            l_q = as_float(p.get("long_qty"), 0.0)
            s_px = as_float(p.get("last_short_px"), 0.0)
            l_px = as_float(p.get("last_long_px"), 0.0)
            cur_leg_ntl = (
                0.5 * (s_q * s_px + l_q * l_px)
                if (s_q > 0 and l_q > 0 and s_px > 0 and l_px > 0)
                else as_float(p.get("leg_notional_usd"), 0.0)
            )
            alo_exit_adv_final = (
                as_float(p.get("entry_alo_adverse_bps"), 0.0)
                if (cfg.alo_adverse_selection_half_spread_mult > 0.0 or _pos_has_rfq_leg(p))
                else 0.0
            )
            est_exit_bps = (
                (as_float(p.get("entry_fee_bps"), 0.6) + alo_exit_adv_final)
                if cfg.use_alo_maker_active
                else (
                    max(
                        as_float(p.get("entry_fee_bps"), 1.8),
                        1.8 if p.get("both_growth_mode", True) else 9.0,
                    )
                    + as_float(p.get("entry_l2_slip_bps"), 2.0)
                )
            )
            est_exit_usd = round(cur_leg_ntl * est_exit_bps * 1e-4, 4)
            p["est_exit_cost_usd"] = est_exit_usd
            p["liquidation_net_pnl_usd"] = round(as_float(p.get("net_pnl_usd"), 0.0) - est_exit_usd, 4)

        tick_net_pnl = tick_funding_usd + tick_basis_mtm_usd + tick_idle_yield_usd - tick_costs_usd
        raw_new_equity = as_float(state.get("equity_usd"), cfg.starting_capital_usd) + tick_net_pnl
        new_equity = round(raw_new_equity, 4) if math.isfinite(raw_new_equity) else round(as_float(state.get("equity_usd"), cfg.starting_capital_usd), 4)
        est_exit_costs_usd = round(sum(as_float(p.get("est_exit_cost_usd"), 0.0) for p in positions.values()), 4)
        liquidation_equity_usd = round(new_equity - est_exit_costs_usd, 4)
        start_cap = as_float(state.get("starting_capital_usd"), cfg.starting_capital_usd)
        margin_locked = round(sum(as_float(p.get("margin_locked_usd"), 0.0) for p in positions.values()), 2)
        margin_util = round((margin_locked / new_equity) * 100.0, 2) if new_equity > 0 else 0.0
        net_delta_total = round(sum(as_float(p.get("net_delta_usd"), 0.0) for p in positions.values()), 2)

        gross_notional_usd = round(sum(_pair_gross_notional_usd(p) for p in positions.values()), 2)
        gross_leverage = round(gross_notional_usd / max(new_equity, 1.0), 3)

        state["equity_usd"] = new_equity
        state["est_exit_costs_usd"] = est_exit_costs_usd
        state["liquidation_equity_usd"] = liquidation_equity_usd
        state["return_pct"] = round(((new_equity / start_cap) - 1.0) * 100.0, 4) if start_cap > 0 else 0.0
        state["gross_notional_usd"] = gross_notional_usd
        state["gross_leverage"] = gross_leverage
        state["margin_locked_usd"] = margin_locked
        state["margin_utilization_pct"] = margin_util
        state["net_delta_usd"] = net_delta_total
        state["cum_funding_usd"] = round(float(state["cum_funding_usd"]) + tick_funding_usd, 4)
        state["cum_basis_mtm_usd"] = round(float(state["cum_basis_mtm_usd"]) + tick_basis_mtm_usd, 4)
        state["cum_costs_usd"] = round(float(state["cum_costs_usd"]) + tick_costs_usd, 4)
        apply_idle_cash_reserve_sweep_to_state(
            state,
            now_ms=ts_ms,
            locked_capital_usd=margin_locked,
            equity_usd=new_equity,
            reserve_apr_pct=eff_idle_apr_pct,
            tick_reserve_yield_usd=tick_idle_yield_usd,
            has_open_positions=bool(positions),
            margin_buffer_share=cfg.margin_buffer_share,
            prev_swept_usd=prev_swept,
            prev_last_idle_ms=last_idle_ms,
            signal_triggered=bool(opened_symbols),
            nav_guard_triggered=nav_guard_triggered,
            enabled=True,
        )
        if exit_only:
            state["last_risk_check_ms"] = prev_risk_ms if nav_guard_triggered else ts_ms
        else:
            state["last_tick_ms"] = prev_ms if nav_guard_triggered else ts_ms
        state["last_clamped_ms"] = ts_ms if nav_guard_triggered else 0
        state["nav_guard_triggered"] = nav_guard_triggered
        state["nav_guard_reason"] = nav_guard_reason
        state["nav_guard_pending_ms"] = nav_guard_pending
        state["nav_guard_pending_ret_pct"] = nav_guard_pending_ret
        state["observed_at_utc"] = datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        state["ny_session"] = ny_session
        state["positions"] = positions
        if reentry_pending:
            state["reentry_requires_confirmation"] = sorted(reentry_pending)
        else:
            state.pop("reentry_requires_confirmation", None)
        if protective_until:
            state["protective_reentry_until_ms"] = dict(sorted(protective_until.items()))
        else:
            state.pop("protective_reentry_until_ms", None)

        tick_row = {
            "ts_ms": ts_ms,
            "ny_session": ny_session,
            "dt_hours": round(dt_hours, 3),
            "equity_usd": new_equity,
            "liquidation_equity_usd": liquidation_equity_usd,
            "active_pairs": len(positions),
            "gross_notional_usd": gross_notional_usd,
            "gross_leverage": gross_leverage,
            "margin_locked_usd": margin_locked,
            "margin_utilization_pct": margin_util,
            "net_delta_usd": net_delta_total,
            "idle_cash_usd": state["idle_cash_usd"],
            "swept_treasury_usd": state["swept_treasury_usd"],
            "tick_funding_usd": round(tick_funding_usd, 4),
            "tick_basis_mtm_usd": round(tick_basis_mtm_usd, 4),
            "tick_costs_usd": round(tick_costs_usd, 4),
            "tick_reserve_yield_usd": round(tick_idle_yield_usd, 4),
            "tick_idle_yield_usd": round(tick_idle_yield_usd, 4),
            "tick_net_pnl_usd": round(tick_net_pnl, 4),
            "opened_count": len(opened_symbols),
            "closed_count": sum(1 for t in trade_rows if t["action"] == "CLOSE"),
            "nav_guard_triggered": nav_guard_triggered,
        }
        from hl_quant.hl_telemetry_diagnostics import stamp_strategy_tick_artifacts

        stamp_strategy_tick_artifacts(state, trade_rows, cfg=admission.config if admission else cfg, ts_ms=ts_ms, tick_rows=[tick_row])
        # Append Parquet ledgers BEFORE committing state.json so a mid-write SIGTERM/error retries cleanly.
        commit_paper_tick(state_dir, state, ticks=[tick_row], trades=trade_rows)

        return {
            "status": "ok",
            "tick": tick_row,
            "state": state,
            "trades": trade_rows,
            "gated_stats": gated_stats,
            "markets_scanned": len(live_markets),
            "opps_evaluated": len(opps),
        }
    finally:
        if own_client and http_client is not None:
            http_client.close()


# --------------------------------------------------------------------------- Reporting


def format_hip3_paper_markdown(result: dict[str, Any]) -> str:
    st = result["state"]
    tk = result["tick"]
    gs = result.get("gated_stats") or {}
    ts = st.get("observed_at_utc") or datetime.fromtimestamp(tk["ts_ms"] / 1000, tz=timezone.utc).strftime(
        "%Y-%m-%d %H:%M UTC"
    )
    lines = [
        f"# HIP-3 Cross-Builder Split-Margin Paper Tracker ({ts})",
        "",
        f"- **Баланс Paper:** **${st['equity_usd']:,.2f}** (`{st['return_pct']:+.3f}%` от ${st['starting_capital_usd']:,.0f}) · сессия NY `{st.get('ny_session', '')}`",
        f"- **Split-маржа (независимые DEX):** залочено `${st['margin_locked_usd']:,.0f}` (`{st['margin_utilization_pct']:.1f}%`) · активных пар: **{tk['active_pairs']}** (gross `${tk['gross_notional_usd']:,.0f}`)",
        f"- **Накопленный PnL:** Funding `{st['cum_funding_usd']:+.2f}$` + Basis MTM `{st['cum_basis_mtm_usd']:+.2f}$` − L2/Fees `{st['cum_costs_usd']:.2f}$`",
        f"- **Фильтры на тике:** oracle `{gs.get('skipped_oracle', 0)}`, streak `{gs.get('skipped_streak', 0)}`, L2 slip `{gs.get('skipped_l2_slip', 0)}`, payback `{gs.get('skipped_payback', 0)}` · закрыто пар `{st['closed_pairs_count']}`, окупивших вход `{st['payback_achieved_count']}`",
        "",
        "## Активные HIP-3 пары (Zero-Bridge Split-Margin)",
        "",
        "| Тикер | Ноги | Режим | Номинал/ногу | Live APR | Oracle Div | L2 Slip | Часов | Funding | Basis MTM | Net PnL |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for p in sorted(st["positions"].values(), key=lambda x: -float(x["live_spread_apr_pct"])):
        mode_tag = ("⚡GM" if p.get("both_growth_mode") else "Std") + (
            " · Iso" if p.get("any_only_isolated") else " · Cross"
        )
        lines.append(
            f"| **{p['base_symbol']}** | `S {p['short_symbol']} / L {p['long_symbol']}` | {mode_tag} | "
            f"${p['leg_notional_usd']:,.0f} | **{p['live_spread_apr_pct']:+.1f}%** | "
            f"{p['live_oracle_div_bps']:.1f} б.п. | {p['entry_l2_slip_bps']:.1f} б.п. | {p['hours_held']:.1f}ч | "
            f"{p['cum_funding_usd']:+.2f}$ | {p['cum_basis_mtm_usd']:+.2f}$ | **{p['net_pnl_usd']:+.2f}$** |"
        )
    if not st["positions"]:
        lines.append("| — | Нет активных пар (ожидание clean_streak ≥ 2) | — | — | — | — | — | — | — | — | — |")
    return "\n".join(lines) + "\n"


def format_hip3_paper_telegram_rich_html(result: dict[str, Any]) -> str:
    st = result["state"]
    tk = result["tick"]
    dt = datetime.fromtimestamp(tk["ts_ms"] / 1000, tz=timezone.utc)
    date_str = dt.strftime("%d.%m.%Y")
    time_str = dt.strftime("%H:%M UTC")
    ret_pct = float(st.get("return_pct", 0.0))
    dot = "🟢" if ret_pct >= 0 else "🔴"

    parts = [
        f"<h1>🏛️ HIP-3 Split-Margin Paper · {html.escape(date_str)}</h1>",
        (
            f"<p>{dot} <b>Депозит ({html.escape(time_str)}):</b> ${st['equity_usd']:,.2f} ({ret_pct:+.3f}%) · "
            f"<b>Маржа:</b> ${st['margin_locked_usd']:,.0f} ({st['margin_utilization_pct']:.1f}%)<br>"
            f"<b>Пар:</b> {tk['active_pairs']} · Funding {st['cum_funding_usd']:+.2f}$ · "
            f"Basis {st['cum_basis_mtm_usd']:+.2f}$ · L2/Fees −{st['cum_costs_usd']:.2f}$</p>"
        ),
    ]
    if st["positions"]:
        rows = [
            "<tr>"
            '<th align="left">Тикер / Ноги</th>'
            '<th align="left">Режим</th>'
            '<th align="right">Live APR</th>'
            '<th align="right">Oracle</th>'
            '<th align="right">Net PnL</th>'
            "</tr>"
        ]
        for p in sorted(st["positions"].values(), key=lambda x: -float(x["live_spread_apr_pct"])):
            mode = ("⚡GM/" if p.get("both_growth_mode") else "Std/") + (
                "Iso" if p.get("any_only_isolated") else "Cross"
            )
            p_dot = "🟢" if float(p["net_pnl_usd"]) >= 0 else "🔴"
            rows.append(
                "<tr>"
                f'<td align="left"><b>{html.escape(str(p["base_symbol"]))}</b> ({html.escape(str(p["short_dex"]))}/{html.escape(str(p["long_dex"]))})</td>'
                f'<td align="left">{html.escape(mode)}</td>'
                f'<td align="right"><b>{p["live_spread_apr_pct"]:+.1f}%</b></td>'
                f'<td align="right">{p["live_oracle_div_bps"]:.1f} б.п.</td>'
                f'<td align="right">{p_dot} {p["net_pnl_usd"]:+.2f}$</td>'
                "</tr>"
            )
        parts.append('<table bordered striped>' + "".join(rows) + "</table>")

    parts.append("<footer>Read-only HIP-3 L2 Paper: Zero-Bridge Growth Mode · Split-Margin · Oracle Div ≤ 15 б.п.</footer>")
    return "".join(parts)
