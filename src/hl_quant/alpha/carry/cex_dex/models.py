from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from hl_quant.alpha.carry import entry_gates as eg
from hl_quant.alpha.carry import lifecycle as lc
from hl_quant.common.num import as_float

# Legacy private aliases kept for backward-compatible external access
# (canonical implementations live in ``hl_quant.common``).
_f = as_float

# Exit-rule divergences of this sleeve, see ``hl_quant.alpha.carry.lifecycle``.
EXIT_PROFILE = lc.CEX_DEX_EXIT
# Entry-gate divergences of this sleeve, see ``hl_quant.alpha.carry.entry_gates``.
ENTRY_PROFILE = eg.CEX_DEX_ENTRY
NAV_GUARD_CONFIRM_MS = 3_600_000
DEFAULT_TOXIC_BLACKLIST: frozenset[str] = frozenset({"WLFI", "TRUMP", "FARTCOIN", "PUMP", "MELANIA", "LIT"})
CEX_VENUES: tuple[str, ...] = ("okx", "bybit", "binance")
ALL_CEX_VENUES: tuple[str, ...] = (
    "okx",
    "bybit",
    "binance",
    "gate",
    "bitget",
    "mexc",
    "kraken_futures",
    "deribit_usdc",
    "phemex",
)
VENUE_DISPLAY: dict[str, str] = {
    "hyperliquid": "Hyperliquid",
    "okx": "OKX",
    "bybit": "Bybit",
    "binance": "Binance",
    "gate": "Gate.io",
    "bitget": "Bitget",
    "mexc": "MEXC",
    "kraken_futures": "Kraken Futures",
    "deribit_usdc": "Deribit USDC",
    "phemex": "Phemex",
}


@dataclass(frozen=True, slots=True)
class CexDexPaperConfig:
    starting_capital_usd: float = 100_000.0
    max_slots: int = 10
    slot_notional_usd: float = 8_000.0  # per leg -> $16k gross per pair
    per_leg_leverage: float = 3.0  # $2.67k/leg = $5.33k margin locked per $8k/leg pair
    max_single_cex_venue_share: float = 0.25  # Velox-style <= 25% equity on any single CEX
    min_cash_buffer_share: float = 0.10  # 0.0075 in prod via scheduler/CLI
    min_day_vol_usd: float = 2_000_000.0
    entry_apr_pct: float = 12.0
    exit_apr_pct: float = -5.0
    hard_flip_apr_pct: float = -20.0
    emergency_flip_apr_pct: float = -50.0
    hard_flip_confirm_ticks: int = 2
    ewma_exit_apr_pct: float = -18.0
    exit_ewma_half_life_hours: float = 8.0
    exit_review_window_hours: float = 12.0
    exit_cost_bleed_ratio: float = 1.0
    require_cost_or_ewma_for_soft_exit: bool = True
    exit_confirm_ticks: int = 1
    min_persistence_ticks: int = 2
    min_streak_spacing_hours: float = 3.5
    min_hold_hours_before_soft_exit: float = 16.0
    max_payback_hours: float | None = None  # None -> auto 24h (maker) / 36h (taker); <=0 disables
    max_payback_hours_maker: float = 24.0
    max_payback_hours_taker: float = 36.0
    streak_relaxed_max_payback_hours: float = 36.0  # Relaxed payback cap (h) for confirmed persistence (streak >= 2)
    payback_bleed_exit_cost_ratio: float = (
        0.0  # > 0 suppresses pre-payback negative-APR exits if 8h bleed < ratio * exit_cost
    )
    require_7d_hl_funding_stability: bool = False
    min_7d_hl_same_sign_share_pct: float = 60.0
    max_l2_slip_bps: float = 4.0
    min_exec_basis_bps: float = -8.0
    max_adverse_exec_basis_bps: float = -80.0
    max_book_mark_divergence_bps: float = 6.0
    max_tick_nav_jump_pct: float = 6.0
    max_missing_ticks: int = 3
    use_maker_fees: bool = False
    use_hl_maker_fee: bool = True  # Passive ALO maker leg on HL + CEX hedge
    use_passive_alo: bool = True  # F11: route entry & normal exit through Post-Only Maker (ALO)
    entry_mode: str = "maker_alo"  # "maker_alo" (post-only 2-4 bps RT) | "taker"
    passive_urgency: float = 0.6
    passive_horizon_sec: float = 30.0
    hl_taker_fee_bps: float = 4.5
    cex_taker_fee_bps: float = 5.0
    hl_maker_fee_bps: float = 1.5
    # Base-tier (VIP 0) maker tariff of Binance, Bybit, OKX, Gate and Bitget; the other venues have their own field.
    cex_maker_fee_bps: float = 2.0
    rebalance_drag_bps: float = 1.0
    maker_subslot_lvr_bps: float = 0.0  # Sub-second adverse selection / LVR drag on passive HL maker leg
    # Churn-killing breakeven, hysteresis & CEX 8h settlement clock
    credit_entry_basis_in_breakeven: bool = False
    funding_mean_reversion_discount: float = 0.35
    ewma_alpha: float = 0.35
    use_ewma_entry_gate: bool = True
    ewma_entry_gate_ratio: float = 0.85  # Allow calibrated persistent EWMA >= ratio * entry_apr_pct (e.g. 0.85)
    require_ewma_6h_spot_ratio: float = 0.0  # Opt-in (>0, e.g. 0.70): block raw 1h spikes when ewma < ratio * spot_apr
    enable_dynamic_slip_payback_gate: bool = (
        True  # Replace rigid static 4-5 bps L2 slip cap with <=24h dynamic payback gate
    )
    max_dynamic_l2_slip_bps: float = 16.0
    max_dynamic_slip_payback_hours: float = 24.0
    min_half_life_to_breakeven_ratio: float = 2.5
    default_expected_half_life_hours: float = 72.0
    spread_history_window: int = 48
    min_negative_exit_ticks: int = 2
    switch_uplift_apr_pct: float = 25.0
    switch_max_payback_hours: float = 24.0
    premium_contradiction_bps: float = 25.0
    enforce_cex_settlement_clock: bool = False
    min_other_oi_usd: float = 0.0  # Optional OI floor on CEX leg (CLI sets 2_000_000.0)
    enable_adaptive_clip_sizing: bool = (
        True  # Step down L2 clip ($1.5k-$2.5k child clips) if full slot exceeds slip cap
    )
    min_adaptive_clip_usd: float = 2_000.0
    idle_cash_lending_apr_pct: float | None = (
        None  # None auto-resolves live Tier-0 APR via resolve_live_reserve_benchmark_apr
    )
    min_tick_interval_ms: int = 0  # 0 preserves hourly idempotency; >0 enables sub-hourly cadence
    enable_two_tier_exit_hysteresis: bool = False
    exit_ewma_apr_threshold: float = -5.0
    exit_ewma_half_life_hours: float = 8.0
    hysteresis_min_neg_hours: int = 3
    hysteresis_bleed_exit_cost_ratio: float = 0.35
    enable_positive_basis_fast_track: bool = False
    fast_track_min_basis_bps: float = 8.0
    fast_track_min_oi_usd: float = 5_000_000.0
    fast_track_min_live_apr_pct: float = 25.0
    require_funding_interval_match_on_squeeze: bool = True
    squeeze_funding_apr_threshold: float = -200.0
    min_roe_excess_over_reserve_apr_pct: float = 0.0
    reserve_benchmark_apr_pct: float = 0.0
    roe_hurdle_amort_days: float = 14.0
    child_clip_usd: float = 0.0  # Optional hard cap on entry clip; adaptive slicing uses $1.5k-$2.5k when L2 slip > cap
    enable_maker_first_legging: bool = False  # Live CLI sets True: passive ALO first leg on HL + CEX market hedge
    enable_concave_child_slicing: bool = False  # Plan N concave-impact child slices spaced by 2*tau_replenish (<=180s)
    concave_impact_eta: float = 0.55
    replenishment_half_life_sec: float = 15.0
    max_slice_exec_sec: float = 180.0
    enable_settlement_timing_overlay: bool = (
        False  # Free :00 UTC entry/soft-exit timing overlay when |HL funding| >= 40%
    )
    settlement_overlay_min_apr_pct: float = 40.0
    enable_adaptive_book_mark_div: bool = (
        False  # CLI sets True: scale book_mark_div cap by 25% of expected 24h carry (up to cap)
    )
    max_adaptive_book_mark_div_bps: float = 15.0
    allow_persistent_4h_squeeze: bool = False  # CLI sets True: permit persistent (>=3 streak) 1h<->4h squeezes with favorable basis or <=2.5h to CEX settlement
    allow_persistent_8h_squeeze: bool = False  # CLI sets True: permit persistent (>=4 streak) >=100% APR 1h<->8h squeezes at 0.5x clip <=2.5h to CEX settlement
    persistent_8h_squeeze_min_streak: int = 4
    persistent_8h_squeeze_min_apr_pct: float = 100.0
    persistent_8h_squeeze_slot_scale: float = 0.50
    allow_calendar_normalized_squeeze: bool = (
        False  # Lever 5: permit post-CEX-settlement aligned 4h/8h squeezes with net positive carry & $2k clip
    )
    squeeze_mismatch_clip_usd: float = 2_000.0
    squeeze_post_cex_align_hours: float = 2.0
    squeeze_basis_stop_guard_bps: float = -15.0
    max_high_slip_payback_hours: float = 12.0  # Stricter payback cap (h) when cand_slip > 16.0 bps
    enable_underwater_roe_exit: bool = False  # CLI sets True: unwind positions held >=12h whose locked ROE trails Tier-0 by >=3% and 14d shortfall > 1.5x exit cost
    underwater_roe_exit_min_hold_hours: float = 12.0
    underwater_roe_exit_gap_apr_pct: float = 3.0
    underwater_roe_exit_cost_mult: float = 1.5
    use_discrete_settlement_accrual: bool = (
        False  # When True, accrue HL 1h (:00) and CEX 4h/8h funding only on discrete settlement crossings
    )
    guard_positive_funding_squeeze: bool = False  # Guard >= +|squeeze_funding_apr_threshold| symmetrically (auto-active when allow_calendar_normalized_squeeze=True)
    enabled_cex_venues: tuple[str, ...] = (
        "okx",
        "bybit",
        "binance",
    )  # Prod CLI/scheduler enables 7 CEXs incl. gate,bitget,mexc,kraken_futures
    bybit_taker_fee_bps: float = 5.5
    gate_taker_fee_bps: float = 5.0
    bitget_taker_fee_bps: float = 6.0
    mexc_maker_fee_bps: float = 0.0
    mexc_taker_fee_bps: float = 2.0
    kraken_futures_maker_fee_bps: float = 2.0
    kraken_futures_taker_fee_bps: float = 5.0
    deribit_usdc_maker_fee_bps: float = 0.0
    deribit_usdc_taker_fee_bps: float = 5.0
    phemex_maker_fee_bps: float = 1.0
    phemex_taker_fee_bps: float = 6.0
    max_mexc_venue_share: float = 0.15  # Counterparty cap: <= 15% equity on MEXC
    max_kraken_futures_venue_share: float = 0.15  # Counterparty cap: <= 15% equity on Kraken Futures
    max_deribit_usdc_venue_share: float = 0.25  # Counterparty cap: <= 25% equity on Deribit USDC
    max_phemex_venue_share: float = 0.20  # Counterparty cap: <= 20% equity on Phemex
    kraken_futures_entry_apr_pct: float = 22.0  # Kraken 1h funding; applies only above entry_apr_pct
    kraken_futures_min_persistence_ticks: int = 2  # Calibrated 2-tick persistence for 1h-aligned Kraken
    kraken_futures_min_oi_usd: float = 1_000_000.0  # Calibrated Kraken OI floor (paired with 2.5% OI sizing cap)
    max_leg_oi_share: float = 0.025  # Dynamic cap: leg_notional <= 2.5% of min(HL, CEX) OI when OI > 0
    maker_alo_max_tob_spread_bps: float = 12.0  # Separate ALO ToB gate (decoupled from 4 bps taker cap)
    maker_alo_min_depth_25bps_mult: float = 3.0  # Require >= 3x child clip within 25 bps of mid in ALO mode
    maker_first_max_slices: int = 4  # Allow maker-first legging to accumulate up to 4 child slices
    use_streak_decay_hysteresis: bool = False  # Optional decay-by-1 hysteresis instead of binary wipe-to-0
    cex_entry_blackout_min: float = 0.0  # Prod sets 15.0: block new CEXxDEX entry within [T-15m, T-0m] pre-settlement
    cex_soft_exit_blackout_min: float = (
        0.0  # Prod sets 25.0: defer non-protective soft exits within [T-0m, T+25m] post-settlement
    )
    enable_soft_persistence_entry: bool | None = (
        None  # Opt-in H3 stepped soft-persistence starter clip (default False; honors HL_ENABLE_SOFT_PERSISTENCE_ENTRY)
    )
    soft_persistence_starter_scale: float = 0.35
    soft_persistence_thin_venue_starter_scale: float = 0.25  # Reduced starter clip on Tier-2 / thin CEX venues (gate, bitget, mexc, kraken_futures, phemex, deribit_usdc)
    soft_persistence_hurdle_mult: float = 1.25
    soft_persistence_require_warmed_ewma_on_thin_venues: bool = (
        True  # Disallow un-warmed spot_1h_funding-only starters on thin CEX venues
    )
    soft_persistence_min_exec_basis_bps: float = (
        -3.0
    )  # Reject adverse entry basis on starter entries (no payback-amortization bypass)
    soft_persistence_basis_stop_guard_bps: float = (
        -15.0
    )  # Attach protective basis stop guard (bps) to all starter positions
    enforce_canonical_blacklist: bool = True  # Enforce canonical toxic/illiquid blacklist from config/instruments.yaml
    respect_blacklist_ttl: bool = (
        False  # Opt-in: graduate expired ttl_review_eligible entries in config/instruments.yaml
    )
    blacklisted_coins: tuple[str, ...] = ()  # Optional extra blacklisted coins or coin@venue pairs
    enable_realistic_alo_execution: bool = (
        False  # Charge non-zero dual-ALO legging/pickoff slip & scale passive fill by entry_alo_fill_prob < 100%
    )
    min_dual_alo_legging_slip_bps: float = (
        0.85  # Minimum one-way two-venue legging/adverse-selection slip (bps) in dual-ALO mode
    )
    enable_24h_regime_shift_persistence_starter: bool = (
        False  # Allow 0.50x starter when 24h EWMA & streak >= 2 confirm regime shift ahead of 7d median
    )
    enable_underwater_slot_rotation: bool = (
        True  # Rotate underwater slots (ROE/APR <= Tier-0) when streak>=2 replacement pays back
    )
    underwater_rotate_min_hold_hours: float = 4.0  # Min hold hours before rotating an underwater slot

    # Additional limits for new entries. Existing hedges retain their normal exit rules.
    max_venue_notional_to_equity: float = 0.0
    stress_round_trip_mult: float = 1.0

    def within_venue_budget(
        self,
        positions: dict[str, dict[str, Any]],
        venue: str,
        clip_usd: float,
        equity_usd: float,
        *,
        replacing: str | None = None,
    ) -> bool:
        if self.max_venue_notional_to_equity <= 0:
            return True
        existing = sum(
            abs(as_float(pos.get("cex_notional_usd"), as_float(pos.get("leg_notional_usd"))))
            for key, pos in positions.items()
            if key != replacing and str(pos.get("cex_venue") or "").lower() == venue.lower()
        )
        return existing + clip_usd <= equity_usd * self.max_venue_notional_to_equity

    @property
    def use_alo_maker_active(self) -> bool:
        if str(self.entry_mode).lower() == "taker":
            return False
        return bool(self.use_passive_alo and (self.use_hl_maker_fee or self.use_maker_fees))

    @property
    def hl_alo_active(self) -> bool:
        if str(self.entry_mode).lower() == "taker":
            return False
        return bool(self.use_passive_alo and self.use_hl_maker_fee)

    @property
    def cex_alo_active(self) -> bool:
        if str(self.entry_mode).lower() == "taker":
            return False
        return bool(self.use_passive_alo and self.use_maker_fees)

    @property
    def eff_max_payback_hours(self) -> float:
        if self.max_payback_hours is not None:
            return float(self.max_payback_hours)
        return float(self.max_payback_hours_maker) if self.use_alo_maker_active else float(self.max_payback_hours_taker)

    @property
    def one_way_hl_bps(self) -> float:
        if self.hl_alo_active:
            return self.hl_maker_fee_bps + max(0.0, float(self.maker_subslot_lvr_bps))
        return self.hl_taker_fee_bps

    @property
    def one_way_cex_bps(self) -> float:
        return self.cex_maker_fee_bps if self.cex_alo_active else self.cex_taker_fee_bps

    def cex_taker_fee_bps_for(self, venue: str) -> float:
        v_low = str(venue or "").strip().lower()
        if v_low == "bybit":
            return float(self.bybit_taker_fee_bps)
        if v_low == "bitget":
            return float(self.bitget_taker_fee_bps)
        if v_low == "gate":
            return float(self.gate_taker_fee_bps)
        if v_low == "mexc":
            return float(self.mexc_taker_fee_bps)
        if v_low == "kraken_futures":
            return float(self.kraken_futures_taker_fee_bps)
        if v_low == "deribit_usdc":
            return float(self.deribit_usdc_taker_fee_bps)
        if v_low == "phemex":
            return float(self.phemex_taker_fee_bps)
        return float(self.cex_taker_fee_bps)

    def cex_maker_fee_bps_for(self, venue: str) -> float:
        v_low = str(venue or "").strip().lower()
        if v_low == "mexc":
            return float(self.mexc_maker_fee_bps)
        if v_low == "kraken_futures":
            return float(self.kraken_futures_maker_fee_bps)
        if v_low == "deribit_usdc":
            return float(self.deribit_usdc_maker_fee_bps)
        if v_low == "phemex":
            return float(self.phemex_maker_fee_bps)
        return float(self.cex_maker_fee_bps)

    def one_way_cex_bps_for(self, venue: str) -> float:
        return self.cex_maker_fee_bps_for(venue) if self.cex_alo_active else self.cex_taker_fee_bps_for(venue)

    def max_venue_share_for(self, venue: str) -> float:
        v_low = str(venue or "").strip().lower()
        base = float(self.max_single_cex_venue_share)
        if v_low == "mexc":
            return min(base, float(self.max_mexc_venue_share))
        if v_low == "kraken_futures":
            return min(base, float(self.max_kraken_futures_venue_share))
        if v_low == "deribit_usdc":
            return min(base, float(self.max_deribit_usdc_venue_share))
        if v_low == "phemex":
            return min(base, float(self.max_phemex_venue_share))
        return base

    def min_other_oi_usd_for(self, venue: str) -> float:
        v_low = str(venue or "").strip().lower()
        base = float(self.min_other_oi_usd)
        if base <= 0.0:
            return 0.0
        if v_low == "kraken_futures" and self.kraken_futures_min_oi_usd > 0.0:
            return min(base, float(self.kraken_futures_min_oi_usd))
        return base

    def entry_apr_pct_for(self, venue: str) -> float:
        v_low = str(venue or "").strip().lower()
        if v_low == "kraken_futures":
            return max(float(self.entry_apr_pct), float(self.kraken_futures_entry_apr_pct))
        return float(self.entry_apr_pct)

    def min_persistence_ticks_for(self, venue: str) -> int:
        v_low = str(venue or "").strip().lower()
        if v_low == "kraken_futures":
            return max(int(self.min_persistence_ticks), int(self.kraken_futures_min_persistence_ticks))
        return int(self.min_persistence_ticks)

    def one_way_total_bps_for(self, venue: str) -> float:
        return self.one_way_hl_bps + self.one_way_cex_bps_for(venue) + self.rebalance_drag_bps

    def normal_exit_bps_for(self, venue: str) -> float:
        """All-in two-leg cost of a normal close, shared by admission, marking and settlement."""
        if not self.use_alo_maker_active:
            return self.one_way_total_bps_for(venue) + 2.0
        slip = (
            max(float(self.min_dual_alo_legging_slip_bps), float(self.maker_subslot_lvr_bps) + 0.35)
            if self.enable_realistic_alo_execution
            else 0.0
        )
        if not (self.hl_alo_active and self.cex_alo_active):
            slip = max(1.0, slip)
        return self.one_way_total_bps_for(venue) + slip

    @property
    def one_way_total_bps(self) -> float:
        return self.one_way_hl_bps + self.one_way_cex_bps + self.rebalance_drag_bps

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
