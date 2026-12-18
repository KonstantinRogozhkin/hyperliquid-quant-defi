"""Cross-DEX paper config, exit profile, NAV-guard confirm window and default toxic blacklist."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from hl_quant.alpha.carry import entry_gates as eg
from hl_quant.alpha.carry import lifecycle as lc


# Exit-rule divergences of this sleeve, see ``hl_quant.alpha.carry.lifecycle``.
EXIT_PROFILE = lc.CROSS_DEX_EXIT
# Entry-gate divergences of this sleeve, see ``hl_quant.alpha.carry.entry_gates``.
ENTRY_PROFILE = eg.CROSS_DEX_ENTRY
NAV_GUARD_CONFIRM_MS = 3_600_000
DEFAULT_TOXIC_BLACKLIST: frozenset[str] = frozenset(
    {"WLFI", "TRUMP", "FARTCOIN", "PUMP", "MELANIA", "LIT"}
)


@dataclass(frozen=True, slots=True)
class CrossDexPaperConfig:
    starting_capital_usd: float = 50_000.0
    max_slots: int = 5
    slot_notional_usd: float = 5_000.0  # per leg -> 2 legs = $10k gross per pair (<= 1.0x total)
    venue_margin_share: float = 0.50  # 50% of sleeve equity posted on HL cross-margin, 50% on counterparty DEX
    min_day_vol_usd: float = 500_000.0
    entry_apr_pct: float = 22.0  # F9: open persistent carry pair when spread APR >= 22%
    exit_apr_pct: float = -5.0  # F7: soft hysteresis check below -5%
    max_l2_slip_bps: float = 5.0  # tight L2 depth cap (blocks thin XMR/GRAM traps)
    min_exec_basis_bps: float = -3.0  # refuse entries heavily underwater on live L2 basis
    min_persistence_ticks: int = 2  # consecutive ticks >= entry_apr_pct required for pure carry
    max_breakeven_hours: float | None = None  # None -> auto 24h (maker) / 36h (taker)
    max_breakeven_hours_maker: float = 24.0  # F9: max breakeven hours under ALO maker
    max_breakeven_hours_taker: float = 36.0  # F9: max breakeven hours under taker
    streak_relaxed_max_breakeven_hours: float = 36.0  # Relaxed breakeven cap (h) for confirmed persistence (streak >= 2)
    hl_fee_bps: float = 4.5  # HL Tier-0 taker fee
    hl_maker_fee_bps: float = 1.5  # HL passive ALO maker fee
    use_hl_maker_fee: bool = True  # F11: default passive HL ALO maker leg
    use_passive_alo: bool = True  # F11: route entry & normal exit through Post-Only Maker (ALO)
    use_other_maker_alo: bool = True  # F11: quote counterparty leg passively when ALO active
    entry_mode: str = "maker_alo"  # "maker_alo" (post-only 2-4 bps RT) | "taker"
    passive_urgency: float = 0.6
    passive_horizon_sec: float = 30.0
    lighter_fee_bps: float = 0.0  # Lighter standard 0% fee
    extended_fee_bps: float = 2.0  # Extended conservative taker fee
    extended_maker_fee_bps: float | None = None  # Extended passive maker fee (CLI sets 0.0 bps; None falls back to extended_fee_bps)
    paradex_fee_bps: float = 0.0  # Paradex 0% perp fee
    paradex_maker_fee_bps: float | None = 0.0  # Paradex passive maker fee (0.0 bps)
    dydx_fee_bps: float = 1.0  # dYdX v4 conservative taker fee
    dydx_maker_fee_bps: float | None = 0.0  # dYdX v4 passive maker fee (0.0 bps)
    aster_fee_bps: float = 4.0  # Aster DEX taker fee (bps)
    aster_maker_fee_bps: float | None = 0.0  # Aster DEX passive maker fee (verified 0.0 bps)
    variational_fee_bps: float = 0.0  # Variational Omni RFQ fee (verified 0.0 bps; spread modeled via RFQ ladder)
    variational_maker_fee_bps: float | None = 0.0
    grvt_fee_bps: float = 4.5  # GRVT zkSync CLOB taker fee (bps)
    grvt_maker_fee_bps: float | None = -0.1  # GRVT verified -0.1 bps maker rebate
    bridge_drag_bps: float = 1.5  # amortized cross-DEX margin rebalance cost per entry
    min_other_oi_usd: float = 0.0  # Optional OI floor on other DEX leg (CLI sets 200_000.0 + 2.5% dynamic OI cap)
    max_leg_oi_share: float = 0.025  # Dynamic cap: leg_notional <= 2.5% of min(HL, other) OI when OI > 0
    min_tick_interval_ms: int = 0  # 0 preserves hourly idempotency; >0 enables sub-hourly cadence
    max_missing_ticks: int = 3  # tolerate transient missing quotes before assuming delisting
    enable_extended: bool = True  # scan Extended alongside Lighter
    enable_paradex: bool = False  # Prod CLI/scheduler disables Paradex (liquidity-dead)
    enable_dydx: bool = False  # Prod CLI/scheduler disables dYdX v4 (liquidity-dead)
    enable_aster: bool = False  # Prod CLI/scheduler enables True to scan Aster DEX (0.0 bps maker)
    enable_variational: bool = False  # Prod CLI/scheduler enables True to scan Variational Omni (0.0 bps RFQ)
    enable_grvt: bool = False  # Prod CLI/scheduler enables True to scan GRVT (-0.1 bps maker CLOB)
    enable_basis_carry_combo: bool = True  # H1: immediate entry on favorable basis + positive carry
    combo_min_exec_basis_bps: float = 8.0
    combo_min_apr_pct: float = 22.0  # F9: enforce >= 22% APR floor by default
    combo_max_hold_hours: float = 48.0  # time-stop if basis never converges once carry decays below exit_apr_pct
    min_hold_hours_before_soft_exit: float = 12.0  # avoid closing positive-carry slots prematurely before fee payback
    min_payback_hold_mult: float = 0.0  # > 0 (e.g. 1.5 in prod) floors soft/underwater hold at min(72h, mult * entry_breakeven_hours)
    hard_flip_apr_pct: float = -20.0  # F7: confirmed negative funding flip threshold (%)
    emergency_flip_apr_pct: float = -50.0  # F7: 1-tick immediate exit on deep negative funding flip
    hard_flip_confirm_ticks: int = 2  # F7: consecutive negative-flip ticks when > emergency_flip_apr_pct
    sustained_negative_apr_pct: float = -10.0  # Close clearly negative carry after consecutive ticks once EWMA collapses
    sustained_negative_confirm_ticks: int = 2  # Consecutive spaced ticks at <= sustained_negative_apr_pct with collapsed EWMA
    sustained_negative_min_hold_hours: float = 8.0  # Min hold/bleed hours (>6h dip guard) before sustained-negative-spread exit fires
    sustained_negative_ewma_max_apr_pct: float = 0.0  # Require EWMA spread <= this ceiling so transient 1-tick noise is ignored
    ewma_exit_apr_pct: float = -18.0  # F7: EWMA(8h) sustained inversion exit threshold (%)
    exit_review_window_hours: float = 12.0  # F7: review window (8-12h) for holding loss vs exit cost
    exit_cost_bleed_ratio: float = 1.0  # F7: close soft exit only if holding loss > ratio * exit_cost
    require_cost_or_ewma_for_soft_exit: bool = True  # F7: suppress zero/mild negative churn
    payback_bleed_exit_cost_ratio: float = 0.0  # > 0 suppresses pre-payback negative-APR exit if 8h bleed < ratio * exit_cost
    exit_confirm_ticks: int = 1  # consecutive low/mildly-negative APR ticks before soft exit
    # Spaced ticks (>= combo_min_apr_pct) required before an H1 combo entry. The combo must not
    # bypass persistence: a one-tick basis/funding spike is exactly what the gate exists to filter.
    combo_min_persistence_ticks: int = 2
    combo_require_ewma_gate: bool = False  # CLI sets True: require EWMA spread >= combo_min_apr_pct on H1 combo entries
    min_streak_spacing_hours: float = 3.5  # streaks advance at most once per ~4h cron window
    # Reject entries where the L2 book mid basis and the mark basis disagree by more than this:
    # the ledger marks on mark_px, so a book-only edge (stale/async snapshot) never realizes.
    max_book_mark_divergence_bps: float = 6.0
    enable_adaptive_book_mark_div: bool = False  # Scale book_mark_div cap by 25% of expected 24h carry up to cap
    max_adaptive_book_mark_div_bps: float = 22.0
    max_tick_nav_jump_pct: float = 8.0  # Bounded NAV sanity guard
    require_7d_hl_funding_stability: bool = False  # Reject 1-day HL altcoin spikes like XMR
    min_7d_hl_same_sign_share_pct: float = 55.0
    # Churn-killing breakeven & hysteresis parameters
    credit_entry_basis_in_breakeven: bool = True  # Live runner sets False to treat favorable entry basis as a free option
    funding_mean_reversion_discount: float = 0.0  # Live runner sets 0.35 to discount live spread APR in breakeven calc
    ewma_alpha: float = 0.35  # Per-pair EWMA spread smoothing across ticks
    use_ewma_entry_gate: bool = True  # Gate new entries on EWMA spread >= entry_apr_pct
    min_half_life_to_breakeven_ratio: float = 2.5  # F8: Expected_Half_Life / Breakeven_Hours >= 2.5
    default_expected_half_life_hours: float = 72.0  # F8: cold-start prior half-life (hours)
    spread_history_window: int = 48  # F8: rolling spread samples per pair for AR(1) half-life estimation
    min_negative_exit_ticks: int = 2  # Confirm true negative-funding inversion (< exit_apr_pct) over >= 2 ticks
    switch_uplift_apr_pct: float = 25.0  # Post-payback opportunity switching minimum APR uplift
    switch_max_payback_hours: float = 24.0  # Post-payback opportunity switching max payback hours
    premium_contradiction_bps: float = 25.0  # Block entry if HL mark-oracle premium contradicts funding direction
    idle_cash_lending_apr_pct: float | None = None  # None auto-resolves live Tier-0 APR via resolve_live_reserve_benchmark_apr
    margin_buffer_share: float = 0.10  # F4: retain <= 10% free cash buffer when positions open
    blacklisted_pairs: tuple[str, ...] = ()
    enforce_canonical_blacklist: bool = False  # Live CLI enables True to enforce config/instruments.yaml canonical blacklist
    respect_blacklist_ttl: bool = False  # Opt-in: graduate expired ttl_review_eligible entries in config/instruments.yaml
    enable_underwater_slot_rotation: bool = True  # Rotate underwater slots (ROE/APR <= Tier-0) when streak>=2 replacement pays back
    underwater_rotate_min_hold_hours: float = 4.0  # Min hold hours before rotating an underwater slot
    enable_two_tier_exit_hysteresis: bool = False
    exit_ewma_apr_threshold: float = -5.0
    exit_ewma_half_life_hours: float = 12.0
    hysteresis_min_neg_hours: int = 3
    hysteresis_bleed_exit_cost_ratio: float = 0.35
    enable_maker_first_legging: bool = False
    per_leg_leverage: float = 1.0
    min_roe_excess_over_reserve_apr_pct: float = 0.0
    reserve_benchmark_apr_pct: float = 0.0
    roe_hurdle_amort_days: float = 14.0
    child_clip_usd: float = 0.0  # Optional hard cap on entry clip; adaptive slicing uses $1.5k-$2.5k when L2 slip > cap
    enable_adaptive_clip_sizing: bool = True
    min_adaptive_clip_usd: float = 1_500.0
    maker_subslot_lvr_bps: float = 0.0  # Sub-second adverse selection / LVR drag on passive HL maker leg
    enable_dynamic_slip_payback_gate: bool = False  # Allow higher L2 slip (<=16 bps) when shrunk EWMA APR pays back <=24h
    max_dynamic_l2_slip_bps: float = 16.0
    max_dynamic_slip_payback_hours: float = 24.0
    enable_concave_child_slicing: bool = False  # Plan N concave-impact child slices spaced by 2*tau_replenish (<=180s)
    concave_impact_eta: float = 0.55
    replenishment_half_life_sec: float = 15.0
    max_slice_exec_sec: float = 180.0
    enable_settlement_timing_overlay: bool = False  # Free :00 UTC entry/soft-exit timing overlay when |HL funding| >= 40%
    settlement_overlay_min_apr_pct: float = 40.0
    # Passive underwater ROE exit parity with CEXxDEX/HIP-3
    enable_underwater_roe_exit: bool = False
    underwater_roe_exit_min_hold_hours: float = 6.0
    underwater_roe_exit_gap_apr_pct: float = 3.0
    underwater_roe_exit_cost_mult: float = 1.5
    # Opt-in H3 stepped soft-persistence starter clip (default False; honors HL_ENABLE_SOFT_PERSISTENCE_ENTRY)
    enable_soft_persistence_entry: bool | None = None
    soft_persistence_starter_scale: float = 0.35
    soft_persistence_hurdle_mult: float = 1.25

    @property
    def use_alo_maker_active(self) -> bool:
        if str(self.entry_mode).lower() == "taker":
            return False
        return bool(self.use_passive_alo and self.use_hl_maker_fee)

    @property
    def eff_hl_fee_bps(self) -> float:
        if self.use_alo_maker_active:
            return self.hl_maker_fee_bps + max(0.0, float(self.maker_subslot_lvr_bps))
        return self.hl_fee_bps

    @property
    def eff_max_breakeven_hours(self) -> float:
        if self.max_breakeven_hours is not None:
            return float(self.max_breakeven_hours)
        return (
            float(self.max_breakeven_hours_maker)
            if self.use_alo_maker_active
            else float(self.max_breakeven_hours_taker)
        )

    def other_fee_bps(self, dex: str, *, is_maker: bool = False) -> float:
        d_low = str(dex or "").strip().lower()
        if d_low == "lighter":
            return self.lighter_fee_bps
        if d_low == "paradex":
            if is_maker and self.paradex_maker_fee_bps is not None:
                return float(self.paradex_maker_fee_bps)
            return self.paradex_fee_bps
        if d_low == "dydx":
            if is_maker and self.dydx_maker_fee_bps is not None:
                return float(self.dydx_maker_fee_bps)
            return self.dydx_fee_bps
        if d_low == "aster":
            if is_maker and self.aster_maker_fee_bps is not None:
                return float(self.aster_maker_fee_bps)
            return self.aster_fee_bps
        if d_low == "variational":
            if is_maker and self.variational_maker_fee_bps is not None:
                return float(self.variational_maker_fee_bps)
            return self.variational_fee_bps
        if d_low == "grvt":
            if is_maker and self.grvt_maker_fee_bps is not None:
                return float(self.grvt_maker_fee_bps)
            return self.grvt_fee_bps
        if is_maker and self.extended_maker_fee_bps is not None:
            return float(self.extended_maker_fee_bps)
        return self.extended_fee_bps

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
