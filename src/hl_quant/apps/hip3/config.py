"""HIP-3 paper sleeve configuration and exit profile."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from hl_quant.alpha.carry import entry_gates as eg
from hl_quant.alpha.carry import lifecycle as lc


# Exit-rule divergences of this sleeve, see ``hl_quant.alpha.carry.lifecycle``.
EXIT_PROFILE = lc.HIP3_EXIT
# Entry-gate divergences of this sleeve, see ``hl_quant.alpha.carry.entry_gates``.
ENTRY_PROFILE = eg.HIP3_ENTRY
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
    underwater_roe_min_hold_hours: float = 12.0
    underwater_roe_gap_apr_pct: float = 0.5
    underwater_roe_exit_cost_mult: float = 1.0
    underwater_roe_horizon_days: float = 14.0
    underwater_roe_confirm_ticks: int = 2
    underwater_off_hours_bypass_hours: float = 24.0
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
    # Opt-in Unusual Whales risk guards (default False keeps legacy config_hash & golden fixtures intact).
    enable_uw_earnings_blackout: bool = False
    uw_earnings_blackout_days_before: int = 2
    uw_earnings_blackout_days_after: int = 1
    enable_uw_borrow_filter: bool = False
    uw_max_borrow_fee_pct: float = 15.0
    uw_borrow_rank_penalty_mult: float = 0.5
    uw_snapshot_max_age_hours: float = 96.0
    # Opt-in FinzData high short-interest squeeze guard (default False keeps legacy config_hash intact).
    enable_finzdata_short_squeeze_guard: bool = False
    finzdata_snapshot_max_age_hours: float = 96.0

    @property
    def use_alo_maker_active(self) -> bool:
        return bool(self.use_passive_alo and not self.use_taker_fees)

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        if not (self.enable_uw_earnings_blackout or self.enable_uw_borrow_filter):
            for k in (
                "enable_uw_earnings_blackout",
                "uw_earnings_blackout_days_before",
                "uw_earnings_blackout_days_after",
                "enable_uw_borrow_filter",
                "uw_max_borrow_fee_pct",
                "uw_borrow_rank_penalty_mult",
                "uw_snapshot_max_age_hours",
            ):
                out.pop(k, None)
        if not self.enable_finzdata_short_squeeze_guard:
            out.pop("enable_finzdata_short_squeeze_guard", None)
            out.pop("finzdata_snapshot_max_age_hours", None)
        return out
