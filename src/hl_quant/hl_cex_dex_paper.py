"""Read-only Multi-Venue CEX x DEX Paper Tracker: Hyperliquid x {OKX, Bybit, Binance}.

Zero API keys, zero live orders. Modeled on Neutral Trade's Velox *Delta Neutral Arbitrage*
book: low-leverage dual-leg funding & basis arbitrage across Hyperliquid and major CEX linear
perps with a strict <= 25% single-CEX-venue concentration cap, L2 depth VWAP entry checks,
persistence gating, and Bounded NAV Sanity Guard.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import statistics
import time
from typing import Any

import httpx
import pandas as pd

from hl_quant import cex_perp_public as cex
from hl_quant import cross_dex_scanner as cds
from hl_quant.common.config_loader import (
    build_eligibility_policy_from_config,
    load_instruments_config,
)
from hl_quant.data.fx_usdt_usdc import (
    USDT_QUOTED_CEX_VENUES,
    UsdtUsdcFxQuote,
    fetch_usdt_usdc_fx_rate,
    normalize_cex_l2_book_to_usdc,
    normalize_usdt_price_to_usdc,
    resolve_usdt_per_usdc,
)
from hl_quant.data.market_data_bus import (
    extract_mids_and_ctxs_from_bus,
    load_fresh_bus_snapshot,
)
from hl_quant.domain.instruments import canonicalize_coin
from hl_quant.execution_stress import (
    compute_top5_book_depth_usd,
    evaluate_settlement_timing_overlay,
    plan_concave_child_slices,
)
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
from hl_quant.persistence_clock import (
    advance_streak,
    effective_spacing_ms,
    streak_count,
    update_streak_map,
)

NAV_GUARD_CONFIRM_MS = 3_600_000
DEFAULT_TOXIC_BLACKLIST: frozenset[str] = frozenset(
    {"WLFI", "TRUMP", "FARTCOIN", "PUMP", "MELANIA", "LIT"}
)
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


def _soft_persistence_env_enabled() -> bool:
    return os.environ.get("HL_ENABLE_SOFT_PERSISTENCE_ENTRY", "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def _resolve_soft_persistence_tier0_roe_floor_pct(
    eff_idle_apr_pct: float,
    data_root: Path,
    *,
    fallback_floor_pct: float = 7.0,
) -> float:
    """Return strict Tier-0 ROE floor (%) for soft-persistence starter entries (INV-04 guard)."""
    tier0_apr = float(eff_idle_apr_pct) if eff_idle_apr_pct > 0.0 else 0.0
    if tier0_apr <= 0.0:
        tier0_apr = float(
            resolve_live_reserve_benchmark_apr(
                data_root,
                default_tier0_apr_pct=fallback_floor_pct,
            )[0]
        )
    return max(tier0_apr, float(fallback_floor_pct))


def _f(v: object, default: float = 0.0) -> float:
    if isinstance(v, bool) or type(v).__name__ in ("bool", "bool_"):
        return default
    try:
        x = float(v)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default
    return x if math.isfinite(x) else default


def _opt_f(v: object) -> float | None:
    if v is None or isinstance(v, bool) or type(v).__name__ in ("bool", "bool_"):
        return None
    try:
        x = float(v)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def _int_safe(v: object, default: int = 0) -> int:
    if v is None or isinstance(v, bool) or type(v).__name__ in ("bool", "bool_"):
        return default
    try:
        x = float(v)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default
    if not math.isfinite(x):
        return default
    try:
        return int(x)
    except (TypeError, ValueError, OverflowError):
        return default


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    tmp.replace(path)


def _append_parquet(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    new_df = pd.DataFrame(rows)
    if path.is_file():
        old = pd.read_parquet(path)
        combined = pd.concat([old, new_df], ignore_index=True)
    else:
        combined = new_df
    tmp = path.with_suffix(".tmp.parquet")
    combined.to_parquet(tmp, index=False)
    tmp.replace(path)


@dataclass(frozen=True, slots=True)
class CexDexPaperConfig:
    starting_capital_usd: float = 100_000.0
    max_slots: int = 8
    slot_notional_usd: float = 8_000.0  # per leg -> $16k gross per pair
    per_leg_leverage: float = 2.0  # $4k/leg = $8k margin locked per $8k/leg pair
    max_single_cex_venue_share: float = 0.25  # Velox-style <= 25% equity on any single CEX
    min_cash_buffer_share: float = 0.10  # 0.0075 in prod via scheduler/CLI
    min_day_vol_usd: float = 2_000_000.0
    entry_apr_pct: float = 22.0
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
    min_hold_hours_before_soft_exit: float = 8.0
    max_payback_hours: float | None = None  # None -> auto 24h (maker) / 36h (taker); <=0 disables
    max_payback_hours_maker: float = 24.0
    max_payback_hours_taker: float = 36.0
    streak_relaxed_max_payback_hours: float = 36.0  # Relaxed payback cap (h) for confirmed persistence (streak >= 2)
    payback_bleed_exit_cost_ratio: float = 0.0  # > 0 suppresses pre-payback negative-APR exits if 8h bleed < ratio * exit_cost
    require_7d_hl_funding_stability: bool = False
    min_7d_hl_same_sign_share_pct: float = 60.0
    max_l2_slip_bps: float = 4.0
    min_exec_basis_bps: float = -3.0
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
    cex_maker_fee_bps: float = 2.0
    rebalance_drag_bps: float = 1.0
    maker_subslot_lvr_bps: float = 0.0  # Sub-second adverse selection / LVR drag on passive HL maker leg
    # Churn-killing breakeven, hysteresis & CEX 8h settlement clock
    credit_entry_basis_in_breakeven: bool = False
    funding_mean_reversion_discount: float = 0.35
    ewma_alpha: float = 0.35
    use_ewma_entry_gate: bool = True
    ewma_entry_gate_ratio: float = 1.0  # Allow calibrated persistent EWMA >= ratio * entry_apr_pct (e.g. 0.85)
    require_ewma_6h_spot_ratio: float = 0.0  # Opt-in (>0, e.g. 0.70): block raw 1h spikes when ewma < ratio * spot_apr
    enable_dynamic_slip_payback_gate: bool = False  # Replace rigid static 4-5 bps L2 slip cap with <=24h dynamic payback gate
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
    enable_adaptive_clip_sizing: bool = True  # Step down L2 clip ($1.5k-$2.5k child clips) if full slot exceeds slip cap
    min_adaptive_clip_usd: float = 2_000.0
    idle_cash_lending_apr_pct: float | None = None  # None auto-resolves live Tier-0 APR via resolve_live_reserve_benchmark_apr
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
    enable_settlement_timing_overlay: bool = False  # Free :00 UTC entry/soft-exit timing overlay when |HL funding| >= 40%
    settlement_overlay_min_apr_pct: float = 40.0
    enable_adaptive_book_mark_div: bool = False  # CLI sets True: scale book_mark_div cap by 25% of expected 24h carry (up to cap)
    max_adaptive_book_mark_div_bps: float = 15.0
    allow_persistent_4h_squeeze: bool = False  # CLI sets True: permit persistent (>=3 streak) 1h<->4h squeezes with favorable basis or <=2.5h to CEX settlement
    allow_persistent_8h_squeeze: bool = False  # CLI sets True: permit persistent (>=4 streak) >=100% APR 1h<->8h squeezes at 0.5x clip <=2.5h to CEX settlement
    persistent_8h_squeeze_min_streak: int = 4
    persistent_8h_squeeze_min_apr_pct: float = 100.0
    persistent_8h_squeeze_slot_scale: float = 0.50
    allow_calendar_normalized_squeeze: bool = False  # Lever 5: permit post-CEX-settlement aligned 4h/8h squeezes with net positive carry & $2k clip
    squeeze_mismatch_clip_usd: float = 2_000.0
    squeeze_post_cex_align_hours: float = 2.0
    squeeze_basis_stop_guard_bps: float = -15.0
    max_high_slip_payback_hours: float = 12.0  # Stricter payback cap (h) when cand_slip > 16.0 bps
    enable_underwater_roe_exit: bool = False  # CLI sets True: unwind positions held >=12h whose locked ROE trails Tier-0 by >=3% and 14d shortfall > 1.5x exit cost
    underwater_roe_exit_min_hold_hours: float = 12.0
    underwater_roe_exit_gap_apr_pct: float = 3.0
    underwater_roe_exit_cost_mult: float = 1.5
    use_discrete_settlement_accrual: bool = False  # When True, accrue HL 1h (:00) and CEX 4h/8h funding only on discrete settlement crossings
    guard_positive_funding_squeeze: bool = False  # Guard >= +|squeeze_funding_apr_threshold| symmetrically (auto-active when allow_calendar_normalized_squeeze=True)
    enabled_cex_venues: tuple[str, ...] = ("okx", "bybit", "binance")  # Prod CLI/scheduler enables 7 CEXs incl. gate,bitget,mexc,kraken_futures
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
    kraken_futures_entry_apr_pct: float = 22.0  # Calibrated hurdle for Kraken 1h funding dispersion
    kraken_futures_min_persistence_ticks: int = 2  # Calibrated 2-tick persistence for 1h-aligned Kraken
    kraken_futures_min_oi_usd: float = 1_000_000.0  # Calibrated Kraken OI floor (paired with 2.5% OI sizing cap)
    max_leg_oi_share: float = 0.025  # Dynamic cap: leg_notional <= 2.5% of min(HL, CEX) OI when OI > 0
    maker_alo_max_tob_spread_bps: float = 12.0  # Separate ALO ToB gate (decoupled from 4 bps taker cap)
    maker_alo_min_depth_25bps_mult: float = 3.0  # Require >= 3x child clip within 25 bps of mid in ALO mode
    maker_first_max_slices: int = 4  # Allow maker-first legging to accumulate up to 4 child slices
    use_streak_decay_hysteresis: bool = False  # Optional decay-by-1 hysteresis instead of binary wipe-to-0
    cex_entry_blackout_min: float = 0.0  # Prod sets 15.0: block new CEXxDEX entry within [T-15m, T-0m] pre-settlement
    cex_soft_exit_blackout_min: float = 0.0  # Prod sets 25.0: defer non-protective soft exits within [T-0m, T+25m] post-settlement
    enable_soft_persistence_entry: bool | None = None  # Opt-in H3 stepped soft-persistence starter clip (default False; honors HL_ENABLE_SOFT_PERSISTENCE_ENTRY)
    soft_persistence_starter_scale: float = 0.35
    soft_persistence_thin_venue_starter_scale: float = 0.25  # Reduced starter clip on Tier-2 / thin CEX venues (gate, bitget, mexc, kraken_futures, phemex, deribit_usdc)
    soft_persistence_hurdle_mult: float = 1.25
    soft_persistence_require_warmed_ewma_on_thin_venues: bool = True  # Disallow un-warmed spot_1h_funding-only starters on thin CEX venues
    soft_persistence_min_exec_basis_bps: float = -3.0  # Reject adverse entry basis on starter entries (no payback-amortization bypass)
    soft_persistence_basis_stop_guard_bps: float = -15.0  # Attach protective basis stop guard (bps) to all starter positions
    enforce_canonical_blacklist: bool = True  # Enforce canonical toxic/illiquid blacklist from config/instruments.yaml
    respect_blacklist_ttl: bool = False  # Opt-in: graduate expired ttl_review_eligible entries in config/instruments.yaml
    blacklisted_coins: tuple[str, ...] = ()  # Optional extra blacklisted coins or coin@venue pairs
    enable_realistic_alo_execution: bool = False  # Charge non-zero dual-ALO legging/pickoff slip & scale passive fill by entry_alo_fill_prob < 100%
    min_dual_alo_legging_slip_bps: float = 0.85  # Minimum one-way two-venue legging/adverse-selection slip (bps) in dual-ALO mode
    enable_24h_regime_shift_persistence_starter: bool = False  # Allow 0.50x starter when 24h EWMA & streak >= 2 confirm regime shift ahead of 7d median
    enable_underwater_slot_rotation: bool = True  # Rotate underwater slots (ROE/APR <= Tier-0) when streak>=2 replacement pays back
    underwater_rotate_min_hold_hours: float = 4.0  # Min hold hours before rotating an underwater slot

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
        return (
            float(self.max_payback_hours_maker)
            if self.use_alo_maker_active
            else float(self.max_payback_hours_taker)
        )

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

    @property
    def one_way_total_bps(self) -> float:
        return self.one_way_hl_bps + self.one_way_cex_bps + self.rebalance_drag_bps

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _sanitize_streak_val(raw_s: object) -> Any:
    if isinstance(raw_s, dict):
        return {
            "n": max(0, _int_safe(raw_s.get("n"), 0)),
            "first_ms": max(0, _int_safe(raw_s.get("first_ms"), 0)),
            "last_inc_ms": max(0, _int_safe(raw_s.get("last_inc_ms"), 0)),
        }
    return max(0, _int_safe(raw_s, 0))


def _expired_ttl_blacklist_symbols(now_ms: int | None) -> set[str]:
    """Return symbols in ``toxic_blacklist_meta`` whose review TTL has elapsed and are eligible for graduation."""
    if not now_ms or now_ms <= 0:
        return set()
    try:
        doc = load_instruments_config()
    except Exception:
        return set()
    meta = doc.get("toxic_blacklist_meta")
    if not isinstance(meta, dict):
        return set()
    graduated: set[str] = set()
    for sym, info in meta.items():
        if not isinstance(info, dict):
            continue
        if str(info.get("evidence_status") or "").strip().lower() != "ttl_review_eligible":
            continue
        added_raw = str(info.get("added_at") or "").strip()
        try:
            ttl_days = float(info.get("ttl_days") or 0.0)
        except (TypeError, ValueError):
            continue
        if not added_raw or not math.isfinite(ttl_days) or ttl_days <= 0.0:
            continue
        try:
            added_dt = datetime.fromisoformat(added_raw.replace("Z", "+00:00"))
            if added_dt.tzinfo is None:
                added_dt = added_dt.replace(tzinfo=timezone.utc)
            expiry_ms = int(added_dt.timestamp() * 1000.0 + ttl_days * 86_400_000.0)
        except ValueError:
            continue
        if int(now_ms) >= expiry_ms:
            sym_u = str(sym).strip().upper()
            if sym_u:
                graduated.add(sym_u)
                canon = canonicalize_coin(sym_u)
                if canon:
                    graduated.add(canon.upper())
    return graduated


def _resolve_canonical_blacklist(
    cfg: CexDexPaperConfig,
    *,
    now_ms: int | None = None,
) -> frozenset[str]:
    """Resolve canonical toxic/illiquid blacklist from ``config/instruments.yaml`` + ``cfg.blacklisted_coins``."""
    coins: set[str] = set()
    if cfg.enforce_canonical_blacklist:
        try:
            policy = build_eligibility_policy_from_config()
            if policy.blacklist:
                coins.update(str(b).strip().upper() for b in policy.blacklist if str(b).strip())
            else:
                coins.update(DEFAULT_TOXIC_BLACKLIST)
        except Exception:
            coins.update(DEFAULT_TOXIC_BLACKLIST)
        if cfg.respect_blacklist_ttl:
            coins.difference_update(_expired_ttl_blacklist_symbols(now_ms))
    for raw in cfg.blacklisted_coins:
        s = str(raw or "").strip()
        if not s:
            continue
        coins.add(s.upper())
        if "@" not in s:
            canon = canonicalize_coin(s)
            if canon:
                coins.add(canon.upper())
    return frozenset(coins)


def _sanitize_cex_dex_position(raw_pos: dict[str, Any], cfg: CexDexPaperConfig) -> dict[str, Any]:
    pos = dict(raw_pos)
    pos["opened_ms"] = max(0, _int_safe(pos.get("opened_ms"), 0))
    pos["last_accrual_ms"] = max(0, _int_safe(pos.get("last_accrual_ms"), 0))
    pos["missing_quote_ticks"] = max(0, _int_safe(pos.get("missing_quote_ticks"), 0))
    for streak_k in ("missing_streak", "hard_flip_streak", "ewma_exit_streak", "low_apr_streak", "underwater_roe_streak"):
        if streak_k in pos:
            pos[streak_k] = _sanitize_streak_val(pos.get(streak_k))
    for opt_k in ("limit_px", "entry_hl_limit_px", "entry_cex_limit_px", "entry_alo_fill_prob", "mae_bps", "mfe_bps"):
        if opt_k in pos:
            pos[opt_k] = _opt_f(pos.get(opt_k))
    float_defaults: dict[str, float] = {
        "hl_sign": -1.0,
        "leg_notional_usd": cfg.slot_notional_usd,
        "hl_notional_usd": cfg.slot_notional_usd,
        "cex_notional_usd": cfg.slot_notional_usd,
        "hl_margin_usd": 0.0,
        "cex_margin_usd": 0.0,
        "margin_locked_usd": 0.0,
        "per_leg_leverage": cfg.per_leg_leverage,
        "last_hl_px": 0.0,
        "last_cex_px": 0.0,
        "entry_spread_apr_pct": 0.0,
        "live_spread_apr_pct": 0.0,
        "ewma_24h_apr_at_entry": 0.0,
        "ewma_spread_apr_pct": 0.0,
        "entry_l2_slip_bps": 0.0,
        "entry_exec_basis_bps": 0.0,
        "entry_breakeven_hours": 0.0,
        "entry_expected_half_life_hours": cfg.default_expected_half_life_hours,
        "entry_hl_to_breakeven_ratio": 0.0,
        "cum_cost_usd": 0.0,
        "cum_funding_usd": 0.0,
        "cum_basis_mtm_usd": 0.0,
        "net_pnl_usd": 0.0,
        "hours_held": 0.0,
        "est_exit_cost_usd": 0.0,
        "liquidation_net_pnl_usd": 0.0,
    }
    for fk, fdef in float_defaults.items():
        if fk in pos:
            pos[fk] = _f(pos.get(fk), fdef)
    for k, v in list(pos.items()):
        if isinstance(v, float) and not math.isfinite(v):
            pos[k] = 0.0
    return pos


def _load_or_init_state(state_path: Path, cfg: CexDexPaperConfig) -> dict[str, Any]:
    if state_path.is_file():
        try:
            st = json.loads(state_path.read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError):
            st = None
        if isinstance(st, dict):
            start_cap = _f(st.get("starting_capital_usd"), cfg.starting_capital_usd)
            if start_cap <= 0.0:
                start_cap = cfg.starting_capital_usd
            st["starting_capital_usd"] = start_cap
            st["equity_usd"] = _f(st.get("equity_usd"), start_cap)
            raw_positions = st.get("positions")
            st["positions"] = (
                {
                    str(c): _sanitize_cex_dex_position(p_v, cfg)
                    for c, p_v in raw_positions.items()
                    if isinstance(p_v, dict)
                }
                if isinstance(raw_positions, dict)
                else {}
            )
            if not isinstance(st.get("spread_streaks"), dict):
                st["spread_streaks"] = {}
            raw_ewma = st.get("ewma_apr_by_key")
            st["ewma_apr_by_key"] = (
                {
                    str(k): _f(v, float("nan"))
                    for k, v in raw_ewma.items()
                    if math.isfinite(_f(v, float("nan")))
                }
                if isinstance(raw_ewma, dict)
                else {}
            )
            raw_sh = st.get("spread_history_by_key")
            st["spread_history_by_key"] = (
                {
                    str(k): [
                        [float(t_f), float(a_f)]
                        for row in v
                        if isinstance(row, (list, tuple)) and len(row) >= 2
                        for t_f, a_f in [(_f(row[0], float("nan")), _f(row[1], float("nan")))]
                        if math.isfinite(t_f) and math.isfinite(a_f)
                    ]
                    for k, v in raw_sh.items()
                    if isinstance(v, list)
                }
                if isinstance(raw_sh, dict)
                else {}
            )
            st["cum_funding_usd"] = _f(st.get("cum_funding_usd"), 0.0)
            st["cum_basis_mtm_usd"] = _f(st.get("cum_basis_mtm_usd"), 0.0)
            st["cum_costs_usd"] = _f(st.get("cum_costs_usd"), 0.0)
            st["closed_pairs_count"] = _int_safe(st.get("closed_pairs_count"), 0)
            st["payback_achieved_count"] = _int_safe(st.get("payback_achieved_count"), 0)
            st["nav_guard_triggers"] = _int_safe(st.get("nav_guard_triggers"), 0)
            st["nav_guard_triggered"] = bool(st.get("nav_guard_triggered", False))
            st["nav_guard_reason"] = str(st.get("nav_guard_reason") or "")
            ng_pend = _int_safe(st.get("nav_guard_pending_ms"), 0)
            st["nav_guard_pending_ms"] = ng_pend if ng_pend > 0 else None
            if st.get("nav_guard_pending_ret_pct") is not None:
                ng_ret = _f(st.get("nav_guard_pending_ret_pct"), float("nan"))
                st["nav_guard_pending_ret_pct"] = ng_ret if math.isfinite(ng_ret) else None
            st["last_tick_ms"] = _int_safe(st.get("last_tick_ms"), 0)
            st["last_clamped_ms"] = _int_safe(st.get("last_clamped_ms"), 0)
            st["last_risk_check_ms"] = _int_safe(st.get("last_risk_check_ms"), 0)
            st["last_idle_accrual_ms"] = _int_safe(st.get("last_idle_accrual_ms"), st["last_tick_ms"])
            st["cum_idle_yield_usd"] = _f(st.get("cum_idle_yield_usd"), 0.0)
            st["cum_tier0_lending_yield_usd"] = _f(st.get("cum_tier0_lending_yield_usd"), st["cum_idle_yield_usd"])
            st["free_cash_usd"] = _f(st.get("free_cash_usd"), st["equity_usd"])
            st["margin_buffer_usd"] = _f(st.get("margin_buffer_usd"), 0.0)
            st["swept_treasury_usd"] = _f(st.get("swept_treasury_usd"), 0.0)
            st["swept_to_treasury_usd"] = _f(st.get("swept_to_treasury_usd"), 0.0)
            st["pooled_treasury_usd"] = _f(st.get("pooled_treasury_usd"), 0.0)
            st.setdefault("in_centralized_treasury", False)
            st.setdefault("capital_pullback_on_signal", False)
            st["capital_pulled_back_usd"] = _f(st.get("capital_pulled_back_usd"), 0.0)
            st["treasury_lending_apr_pct"] = _f(
                st.get("treasury_lending_apr_pct"), float(cfg.idle_cash_lending_apr_pct or 0.0)
            )
            if not isinstance(st.get("gate_rejections"), dict):
                st["gate_rejections"] = {}
            if not isinstance(st.get("recent_gate_rejections"), list):
                st["recent_gate_rejections"] = []
            return st
    return {
        "starting_capital_usd": cfg.starting_capital_usd,
        "equity_usd": cfg.starting_capital_usd,
        "share_price": 1.0,
        "return_pct": 0.0,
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
        "last_idle_accrual_ms": 0,
        "last_clamped_ms": 0,
        "positions": {},
        "spread_streaks": {},
        "ewma_apr_by_key": {},
        "spread_history_by_key": {},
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
            if raw_ts is None or raw_apr is None or isinstance(raw_ts, bool) or isinstance(raw_apr, bool):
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

    # Zero-origin (uncentered) AR(1) decay estimator: clips adverse-sign samples to 0 so persistent
    # high-mean regimes (e.g. +155%..+210% noisy around +185%) measure true decay toward 0 rather than
    # mean-reversion noise around mu, while genuine decay or sign flips still yield short half-lives.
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

    # High-mean structural shelf persistence override
    span_h = max(dt_h * len(vals), (clean[-1][0] - clean[0][0]) / 3_600_000.0)
    eff_entry = float(entry_apr_pct) if (entry_apr_pct is not None and float(entry_apr_pct) > 0.0) else 0.0
    if eff_entry > 0.0 and len(vals) >= 12:
        frac_above = sum(1 for v in vals if v >= eff_entry) / float(len(vals))
        if mu >= 1.5 * eff_entry and frac_above >= 0.75 and vals[-1] >= eff_entry:
            emp_hl = max(emp_hl, min(240.0, max(24.0, span_h)))
    return round(max(0.5, min(240.0, emp_hl)), 3)


def _compute_30d_leverage_stats(ticks_path: Path, cur_lev: float, now_ms: int) -> tuple[float, float]:
    vals = [cur_lev]
    if ticks_path.is_file():
        try:
            df = pd.read_parquet(ticks_path)
            if not df.empty and "gross_leverage" in df.columns and "tick_ms" in df.columns:
                cutoff = now_ms - 30 * 24 * 3_600_000
                recent = df[df["tick_ms"] >= cutoff]["gross_leverage"].dropna().astype(float).tolist()
                vals = recent + [cur_lev]
        except Exception:
            pass
    return round(sum(vals) / len(vals), 3), round(max(vals), 3)


def hours_to_next_cex_settlement(
    now_utc: datetime | int | float | None = None,
    *,
    interval_hours: float = 8.0,
) -> float:
    """Return hours remaining until the next CEX funding settlement (default 8h: 00:00, 08:00, 16:00 UTC)."""
    if now_utc is None:
        dt = datetime.now(tz=timezone.utc)
    elif isinstance(now_utc, (int, float)):
        val = float(now_utc)
        if val > 1e12:
            val /= 1000.0
        dt = datetime.fromtimestamp(val, tz=timezone.utc)
    else:
        dt = now_utc.astimezone(timezone.utc) if now_utc.tzinfo else now_utc.replace(tzinfo=timezone.utc)
    sec_in_day = dt.hour * 3600.0 + dt.minute * 60.0 + dt.second + dt.microsecond / 1e6
    period_sec = max(1.0, float(interval_hours)) * 3600.0
    rem_sec = period_sec - (sec_in_day % period_sec)
    if rem_sec <= 0.0:
        rem_sec = period_sec
    return rem_sec / 3600.0


def _hours_to_upcoming_cex_settlement(
    ts_ms: int,
    *,
    next_funding_ms: int,
    interval_hours: float,
) -> float:
    """Return hours remaining ``(0, interval_hours]`` until the next upcoming CEX settlement.

    Normalizes venues such as OKX whose ``nextFundingTime`` can be one full funding interval
    after the upcoming ``fundingTime`` (so ``next_funding_ms - ts_ms > interval_hours``) by
    folding modulo ``interval_hours``.
    """
    iv_h = max(1.0, float(interval_hours)) if (math.isfinite(interval_hours) and interval_hours > 0.0) else 8.0
    if next_funding_ms > ts_ms:
        raw_h = (next_funding_ms - ts_ms) / 3_600_000.0
        rem_h = raw_h % iv_h
        return iv_h if rem_h <= 1e-6 else rem_h
    return hours_to_next_cex_settlement(ts_ms, interval_hours=iv_h)


def _count_discrete_settlements(
    start_ms: int,
    end_ms: int,
    *,
    interval_hours: float,
    anchor_ms: int = 0,
    max_count: int = 168,
) -> int:
    """Count exact discrete funding settlement crossings in ``(start_ms, end_ms]``."""
    if end_ms <= start_ms or not math.isfinite(interval_hours) or interval_hours <= 0.0:
        return 0
    iv_ms = max(60_000, int(round(float(interval_hours) * 3_600_000.0)))
    # Round exchange-provided next_funding_ms to the nearest minute so sub-second API jitter
    # near :00:00 never creates a phantom extra or missed crossing.
    norm_anchor = int(round(float(anchor_ms) / 60_000.0)) * 60_000 if anchor_ms > 0 else 0
    phase = norm_anchor % iv_ms if norm_anchor > 0 else 0
    cnt = ((end_ms - phase) // iv_ms) - ((start_ms - phase) // iv_ms)
    return max(0, min(max(1, int(max_count)), int(cnt)))


class _HttpxVenueGetAdapter:
    """Minimal ``PublicGetClient.get`` adapter backed by an existing ``httpx.Client``."""

    __slots__ = ("_client", "_base_url")

    def __init__(self, client: httpx.Client, base_url: str) -> None:
        self._client = client
        self._base_url = base_url.rstrip("/")

    def get(self, path: str, params: dict[str, Any]) -> Any:
        url = f"{self._base_url}{path}" if path.startswith("/") else f"{self._base_url}/{path}"
        resp = self._client.get(url, params=params)
        if resp.status_code != 200:
            raise cex.CexDataError(f"{path} rejected with HTTP {resp.status_code}")
        return resp.json()


def _fetch_hl_settled_funding_events(
    client: httpx.Client,
    coin: str,
    start_ms: int,
    end_ms: int,
    *,
    info_url: str = cds.HL_INFO_URL,
) -> list[tuple[int, float]] | None:
    """Fetch realized Hyperliquid ``fundingHistory`` events in ``[start_ms, end_ms]``."""
    if end_ms < start_ms or not coin:
        return None
    events: dict[int, float] = {}
    cursor = int(start_ms)
    try:
        for _ in range(4):
            resp = client.post(
                info_url,
                json={"type": "fundingHistory", "coin": coin, "startTime": cursor, "endTime": int(end_ms)},
            )
            if resp.status_code != 200:
                return None
            rows = resp.json()
            if not isinstance(rows, list):
                return None
            if not rows:
                break
            max_t = cursor
            for item in rows:
                if not isinstance(item, dict) or "fundingRate" not in item:
                    continue
                t_val = _int_safe(item.get("time"), -1)
                r_val = _opt_f(item.get("fundingRate"))
                if r_val is not None and start_ms <= t_val <= end_ms:
                    events[t_val] = r_val
                if t_val > max_t:
                    max_t = t_val
            if len(rows) < 500 or max_t <= cursor or max_t >= end_ms:
                break
            cursor = max_t + 1
    except Exception:
        return None
    return sorted(events.items()) if events else None


def _fetch_cex_settled_funding_events(
    client: httpx.Client,
    venue: str,
    raw_symbol: str,
    start_ms: int,
    end_ms: int,
    *,
    now_ms: int,
) -> list[tuple[int, float]] | None:
    """Fetch realized historical CEX settlement coupons in ``[start_ms, end_ms]``."""
    if end_ms < start_ms or not raw_symbol:
        return None
    v_low = str(venue or "").strip().lower()
    if v_low == "gate":
        try:
            resp = client.get(
                f"{cex.GATE_API}/funding_rate",
                params={
                    "contract": raw_symbol,
                    "from": int(start_ms // 1000),
                    "to": int(end_ms // 1000),
                    "limit": 500,
                },
            )
            if resp.status_code != 200 or not isinstance(resp.json(), list):
                return None
            out_g: list[tuple[int, float]] = []
            for item in resp.json():
                if not isinstance(item, dict):
                    continue
                t_sec = _int_safe(item.get("t"), -1)
                r_val = _opt_f(item.get("r"))
                t_ms_v = t_sec * 1000 if t_sec > 0 else -1
                if r_val is not None and start_ms <= t_ms_v <= end_ms:
                    out_g.append((t_ms_v, r_val))
            out_g.sort(key=lambda kv: kv[0])
            return out_g if out_g else None
        except Exception:
            return None
    if v_low == "bitget":
        events_b: dict[int, float] = {}
        prev_oldest_b: int | None = None
        for page_no in range(1, 4):
            try:
                resp = client.get(
                    f"{cex.BITGET_API}/history-fund-rate",
                    params={
                        "productType": "USDT-FUTURES",
                        "symbol": raw_symbol,
                        "pageSize": 100,
                        "pageNo": page_no,
                    },
                )
                if resp.status_code != 200 or not isinstance(resp.json(), dict):
                    break
                rows_bg = resp.json().get("data")
            except Exception:
                break
            if not isinstance(rows_bg, list) or not rows_bg:
                break
            oldest_ms_b: int | None = None
            for item in rows_bg:
                if not isinstance(item, dict):
                    continue
                t_ms_v = _int_safe(item.get("fundingTime"), -1)
                if t_ms_v > 0:
                    oldest_ms_b = t_ms_v if oldest_ms_b is None else min(oldest_ms_b, t_ms_v)
                r_val = _opt_f(item.get("fundingRate"))
                if r_val is not None and start_ms <= t_ms_v <= end_ms:
                    events_b[t_ms_v] = r_val
            if (
                len(rows_bg) < 100
                or oldest_ms_b is None
                or oldest_ms_b <= start_ms
                or (prev_oldest_b is not None and oldest_ms_b >= prev_oldest_b)
            ):
                break
            prev_oldest_b = oldest_ms_b
        out_b = sorted(events_b.items())
        return out_b if out_b else None
    if v_low == "mexc":
        events_m: dict[int, float] = {}
        prev_oldest_m: int | None = None
        for page_num in range(1, 4):
            try:
                resp = client.get(
                    f"{cex.MEXC_API}/funding_rate/history",
                    params={"symbol": raw_symbol, "page_num": page_num, "page_size": 100},
                )
                if resp.status_code != 200 or not isinstance(resp.json(), dict):
                    break
                rlist = (resp.json().get("data") or {}).get("resultList")
            except Exception:
                break
            if not isinstance(rlist, list) or not rlist:
                break
            oldest_ms_m: int | None = None
            for item in rlist:
                if not isinstance(item, dict):
                    continue
                t_ms_v = _int_safe(item.get("settleTime"), -1)
                if t_ms_v > 0:
                    oldest_ms_m = t_ms_v if oldest_ms_m is None else min(oldest_ms_m, t_ms_v)
                r_val = _opt_f(item.get("fundingRate"))
                if r_val is not None and start_ms <= t_ms_v <= end_ms:
                    events_m[t_ms_v] = r_val
            if (
                len(rlist) < 100
                or oldest_ms_m is None
                or oldest_ms_m <= start_ms
                or (prev_oldest_m is not None and oldest_ms_m >= prev_oldest_m)
            ):
                break
            prev_oldest_m = oldest_ms_m
        out_m = sorted(events_m.items())
        return out_m if out_m else None
    if v_low == "kraken_futures":
        try:
            resp = client.get(
                f"{cex.KRAKEN_FUTURES_API}/v4/historicalfundingrates",
                params={"symbol": raw_symbol},
            )
            if resp.status_code != 200 or not isinstance(resp.json(), dict):
                return None
            rates_k = resp.json().get("rates")
            if not isinstance(rates_k, list):
                return None
            out_k: list[tuple[int, float]] = []
            for item in rates_k:
                if not isinstance(item, dict):
                    continue
                ts_raw = str(item.get("timestamp") or "").strip()
                if not ts_raw:
                    continue
                try:
                    dt_k = datetime.fromisoformat(ts_raw.replace("Z", "+00:00"))
                    t_ms_v = int(dt_k.timestamp() * 1000)
                except Exception:
                    continue
                r_val = _opt_f(item.get("relativeFundingRate"))
                if r_val is not None and start_ms <= t_ms_v <= end_ms:
                    out_k.append((t_ms_v, r_val))
            out_k.sort(key=lambda kv: kv[0])
            return out_k if out_k else None
        except Exception:
            return None
    if v_low == "deribit_usdc":
        try:
            resp = client.get(
                f"{cex.DERIBIT_API}/get_funding_rate_history",
                params={
                    "instrument_name": raw_symbol,
                    "start_timestamp": int(start_ms),
                    "end_timestamp": int(end_ms),
                },
            )
            if resp.status_code != 200 or not isinstance(resp.json(), dict):
                return None
            rows_d = resp.json().get("result")
            if not isinstance(rows_d, list):
                return None
            out_d: list[tuple[int, float]] = []
            for item in rows_d:
                if not isinstance(item, dict):
                    continue
                t_ms_v = _int_safe(item.get("timestamp"), -1)
                r_val = _opt_f(item.get("interest_1h"))
                if r_val is not None and start_ms <= t_ms_v <= end_ms:
                    out_d.append((t_ms_v, r_val))
            out_d.sort(key=lambda kv: kv[0])
            return out_d if out_d else None
        except Exception:
            return None
    if v_low == "phemex":
        phemex_sym = str(raw_symbol).strip()
        if not phemex_sym.startswith("."):
            phemex_sym = f".{phemex_sym}" if phemex_sym.endswith("FR8H") else f".{phemex_sym}FR8H"
        events_p: dict[int, float] = {}
        cursor_start = int(start_ms)
        cursor_end = int(end_ms)
        for _ in range(3):
            if cursor_start > cursor_end:
                break
            try:
                resp = client.get(
                    f"{cex.PHEMEX_API}/api-data/public/data/funding-rate-history",
                    params={
                        "symbol": phemex_sym,
                        "start": cursor_start,
                        "end": cursor_end,
                        "limit": 100,
                    },
                )
                if resp.status_code != 200 or not isinstance(resp.json(), dict):
                    break
                rows_p = (resp.json().get("data") or {}).get("rows")
            except Exception:
                break
            if not isinstance(rows_p, list) or not rows_p:
                break
            page_min_t: int | None = None
            page_max_t: int | None = None
            for item in rows_p:
                if not isinstance(item, dict):
                    continue
                t_ms_v = _int_safe(item.get("fundingTime"), -1)
                if t_ms_v > 0:
                    page_min_t = t_ms_v if page_min_t is None else min(page_min_t, t_ms_v)
                    page_max_t = t_ms_v if page_max_t is None else max(page_max_t, t_ms_v)
                r_val = _opt_f(item.get("fundingRate"))
                if r_val is not None and start_ms <= t_ms_v <= end_ms:
                    events_p[t_ms_v] = r_val
            if len(rows_p) < 100 or page_min_t is None or page_max_t is None:
                break
            gap_start = max(0, page_min_t - cursor_start)
            gap_end = max(0, cursor_end - page_max_t)
            if gap_start <= gap_end:
                next_start = page_max_t + 1
                if next_start <= cursor_start or next_start > cursor_end:
                    break
                cursor_start = next_start
            else:
                next_end = page_min_t - 1
                if next_end >= cursor_end or next_end < cursor_start:
                    break
                cursor_end = next_end
        out_p = sorted(events_p.items())
        return out_p if out_p else None
    base_urls = {
        "binance": cex.BINANCE_FAPI,
        "bybit": cex.BYBIT_API,
        "okx": cex.OKX_API,
    }
    base_url = base_urls.get(v_low)
    if not base_url:
        return None
    try:
        adapter = _HttpxVenueGetAdapter(client, base_url)
        collected = cex.collect_funding(
            adapter,  # type: ignore[arg-type]
            str(venue).lower(),
            raw_symbol,
            int(start_ms),
            int(end_ms),
            now_ms=int(now_ms),
            max_pages=4,
        )
        df = collected.rows
        if df is None or df.empty:
            return None
        out: list[tuple[int, float]] = []
        for row in df.itertuples(index=False):
            t_val = _int_safe(getattr(row, "time_ms", -1), -1)
            r_val = _opt_f(getattr(row, "funding_rate", None))
            if r_val is not None and start_ms <= t_val <= end_ms:
                out.append((t_val, r_val))
        out.sort(key=lambda kv: kv[0])
        return out if out else None
    except Exception:
        return None


def _resolve_discrete_coupon_sum(
    events: list[tuple[int, float]] | None,
    *,
    expected_crossings: int,
    fallback_coupon_rate: float,
) -> float:
    """Resolve total settled coupon rate for ``expected_crossings`` using historical events + pre-settlement fallback."""
    if expected_crossings <= 0:
        return 0.0
    if events:
        # Take at most the ``expected_crossings`` latest settled events in (eff_start_ms, ts_ms]
        # so millisecond timestamp jitter at an already-booked boundary cannot double-count.
        used = events[-expected_crossings:]
        hist_sum = sum(r for _, r in used)
        missing = expected_crossings - len(used)
        return hist_sum + (float(missing) * fallback_coupon_rate if missing > 0 else 0.0)
    return float(expected_crossings) * fallback_coupon_rate


def _bus_enabled() -> bool:
    return os.environ.get("HL_MARKET_DATA_BUS_ENABLED", "").strip().lower() in {"1", "true", "yes", "on"}


def _fetch_live_fx_env_enabled() -> bool:
    return os.environ.get("HL_FETCH_LIVE_USDT_USDC_FX", "").strip().lower() in {"1", "true", "yes", "on"}


def load_hyperliquid_quotes_from_bus(
    *,
    bus_snapshot: dict[str, Any] | None = None,
    bus_data_root: Path | None = None,
    max_age_s: float = 30.0,
    now_ms: int | None = None,
) -> dict[str, cds.DexMarketQuote] | None:
    """Try building Hyperliquid perp quotes from a fresh shared MarketDataBus snapshot (or ``None``)."""
    if bus_snapshot is None and bus_data_root is None and not _bus_enabled():
        return None
    snap = bus_snapshot
    if snap is None:
        snap = load_fresh_bus_snapshot(bus_data_root, max_age_s=max_age_s, now_ms=now_ms)
        if snap is None and bus_data_root is not None and _bus_enabled():
            snap = load_fresh_bus_snapshot(None, max_age_s=max_age_s, now_ms=now_ms)
    if snap is None:
        return None
    mids, ctxs = extract_mids_and_ctxs_from_bus(snap)
    ref_sec = int((now_ms / 1000.0) if now_ms is not None else time.time())
    next_funding_ms = ((ref_sec // 3600) + 1) * 3_600_000
    out: dict[str, cds.DexMarketQuote] = {}
    for raw_coin, ctx in ctxs.items():
        mark = _f(ctx.get("mark_px"), _f(mids.get(raw_coin)))
        funding_raw = ctx.get("funding_rate_h", ctx.get("funding"))
        oi_raw = ctx.get("oi_usd")
        vol_raw = ctx.get("day_vol_usd")
        if mark <= 0 or funding_raw is None or oi_raw is None or vol_raw is None:
            continue
        oi_usd = _f(oi_raw)
        day_vol_usd = _f(vol_raw)
        if oi_usd <= 0 or day_vol_usd <= 0:
            continue
        rate_h = _f(funding_raw)
        coin = cds._normalize_coin(raw_coin)
        oracle_px = _f(ctx.get("oracle_px"))
        spread_raw = ctx.get("spread_bps")
        out[coin] = cds.DexMarketQuote(
            dex="hyperliquid",
            coin=coin,
            raw_symbol=raw_coin,
            mark_px=mark,
            funding_rate_h=rate_h,
            funding_apr_pct=rate_h * cds.HOURS_PER_YEAR * 100.0,
            day_vol_usd=day_vol_usd,
            oi_usd=oi_usd,
            spread_bps=_f(spread_raw) if spread_raw is not None else None,
            oracle_px=oracle_px if oracle_px > 0 else None,
            funding_interval_h=1.0,
            next_funding_ms=next_funding_ms,
        )
    return out or None


def fetch_hyperliquid_quotes_with_bus(
    client: httpx.Client | None,
    *,
    bus_snapshot: dict[str, Any] | None = None,
    bus_data_root: Path | None = None,
    max_age_s: float = 30.0,
    now_ms: int | None = None,
) -> dict[str, cds.DexMarketQuote]:
    """Read Hyperliquid perp quotes from a fresh shared MarketDataBus snapshot, falling back to REST."""
    from_bus = load_hyperliquid_quotes_from_bus(
        bus_snapshot=bus_snapshot,
        bus_data_root=bus_data_root,
        max_age_s=max_age_s,
        now_ms=now_ms,
    )
    if from_bus is not None:
        return from_bus
    assert client is not None
    return cds.fetch_hyperliquid_quotes(client)


def run_cex_dex_paper_tick(
    client: httpx.Client | None = None,
    *,
    state_dir: Path,
    cfg: CexDexPaperConfig = CexDexPaperConfig(),
    now_ms: int | None = None,
    hl_quotes: dict[str, cds.DexMarketQuote] | None = None,
    cex_quotes_by_venue: dict[str, dict[str, cds.DexMarketQuote]] | None = None,
    book_fetcher: Any = None,
    settled_funding_fetcher: Any = None,
    exit_only: bool = False,
    usdt_usdc_fx: UsdtUsdcFxQuote | float | None = None,
    fetch_live_fx: bool = False,
    bus_snapshot: dict[str, Any] | None = None,
    bus_data_root: Path | None = None,
    enable_soft_persistence_entry: bool | None = None,
    soft_persistence_starter_scale: float | None = None,
    soft_persistence_hurdle_mult: float | None = None,
) -> dict[str, Any]:
    """Run one idempotent CEX x DEX paper tick across Hyperliquid x {OKX, Bybit, Binance}."""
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
    obs_utc = datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    state_dir.mkdir(parents=True, exist_ok=True)
    state_path = state_dir / "state.json"
    ticks_path = state_dir / "ticks.parquet"
    trades_path = state_dir / "trades.parquet"
    snap_path = state_dir / "snapshot.json"
    state = _load_or_init_state(state_path, cfg)

    prev_ms = _int_safe(state.get("last_tick_ms"), 0)
    prev_risk_ms = _int_safe(state.get("last_risk_check_ms"), 0)
    last_clamped_ms = _int_safe(state.get("last_clamped_ms"), 0)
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
        same_prev_hour = prev_ms > 0 and (
            ts_ms <= prev_ms
            or (ts_ms // 3_600_000) == (prev_ms // 3_600_000)
            or (ts_ms - prev_ms) < 60_000
        )
        same_clamped_hour = (
            bool(state.get("nav_guard_pending_ms"))
            and last_clamped_ms > 0
            and (
                ts_ms <= last_clamped_ms
                or (ts_ms // 3_600_000) == (last_clamped_ms // 3_600_000)
                or (ts_ms - last_clamped_ms) < 60_000
            )
        )
    if same_prev_hour or same_clamped_hour:
        return {"status": "duplicate_hour_skipped", "state": state, "trades_this_tick": []}

    bus_hl_map: dict[str, cds.DexMarketQuote] | None = None
    if hl_quotes is None:
        bus_hl_map = load_hyperliquid_quotes_from_bus(
            bus_snapshot=bus_snapshot,
            bus_data_root=bus_data_root or (state_dir.parent if _bus_enabled() else None),
            now_ms=ts_ms,
        )

    own_client = client is None and (
        (hl_quotes is None and bus_hl_map is None) or cex_quotes_by_venue is None or book_fetcher is None
    )
    http_client = client or (httpx.Client(timeout=20.0) if own_client else None)
    try:
        from hl_quant.hl_mm_avellaneda_stoikov import compute_passive_execution_quote
        if hl_quotes is not None:
            hl_map = dict(hl_quotes)
        elif bus_hl_map is not None:
            hl_map = bus_hl_map
        else:
            assert http_client is not None
            hl_map = cds.fetch_hyperliquid_quotes(http_client)

        active_cex_venues: tuple[str, ...] = tuple(
            dict.fromkeys(str(v).strip().lower() for v in cfg.enabled_cex_venues if str(v).strip())
        ) or CEX_VENUES
        held_venues: set[str] = {
            str(p.get("cex_venue") or "").strip().lower()
            for p in (state.get("positions") or {}).values()
            if isinstance(p, dict) and str(p.get("cex_venue") or "").strip()
        }
        fetch_venues = tuple(dict.fromkeys((*active_cex_venues, *sorted(held_venues))))

        if cex_quotes_by_venue is None:
            assert http_client is not None
            held_okx_coins = [
                c
                for c, p in (state.get("positions") or {}).items()
                if isinstance(p, dict) and str(p.get("cex_venue") or "") == "okx"
            ]
            held_gate_coins = [
                c
                for c, p in (state.get("positions") or {}).items()
                if isinstance(p, dict) and str(p.get("cex_venue") or "") == "gate"
            ]
            held_bitget_coins = [
                c
                for c, p in (state.get("positions") or {}).items()
                if isinstance(p, dict) and str(p.get("cex_venue") or "") == "bitget"
            ]
            held_mexc_coins = [
                c
                for c, p in (state.get("positions") or {}).items()
                if isinstance(p, dict) and str(p.get("cex_venue") or "") == "mexc"
            ]
            held_kraken_coins = [
                c
                for c, p in (state.get("positions") or {}).items()
                if isinstance(p, dict) and str(p.get("cex_venue") or "") == "kraken_futures"
            ]
            held_deribit_coins = [
                c
                for c, p in (state.get("positions") or {}).items()
                if isinstance(p, dict) and str(p.get("cex_venue") or "") == "deribit_usdc"
            ]
            held_phemex_coins = [
                c
                for c, p in (state.get("positions") or {}).items()
                if isinstance(p, dict) and str(p.get("cex_venue") or "") == "phemex"
            ]
            hl_prio_oi_coins = [
                c
                for c, hq in sorted(
                    hl_map.items(),
                    key=lambda kv: -abs(float(getattr(kv[1], "funding_apr_pct", 0.0) or 0.0)),
                )[:15]
                if abs(float(getattr(hq, "funding_apr_pct", 0.0) or 0.0)) >= 18.0
            ]

            def _fetch_binance_quotes(c: httpx.Client) -> dict[str, cds.DexMarketQuote]:
                try:
                    return cex.fetch_binance_live_quotes(c, oi_priority_coins=hl_prio_oi_coins)
                except TypeError:
                    return cex.fetch_binance_live_quotes(c)

            def _fetch_mexc_quotes(c: httpx.Client) -> dict[str, cds.DexMarketQuote]:
                try:
                    return cex.fetch_mexc_live_quotes(
                        c,
                        coins=hl_map.keys(),
                        held_coins=held_mexc_coins,
                        hl_coins=hl_map.keys(),
                        cache_path=state_dir.parent / "mexc_funding_cycle_cache.json",
                        require_verified_interval=True,
                    )
                except TypeError:
                    return cex.fetch_mexc_live_quotes(c, coins=hl_map.keys(), held_coins=held_mexc_coins)

            venue_fetchers: dict[str, Any] = {
                "binance": _fetch_binance_quotes,
                "bybit": cex.fetch_bybit_live_quotes,
                "okx": lambda c: cex.fetch_okx_live_quotes(c, coins=hl_map.keys(), held_coins=held_okx_coins),
                "gate": lambda c: cex.fetch_gate_live_quotes(c, coins=hl_map.keys(), held_coins=held_gate_coins),
                "bitget": lambda c: cex.fetch_bitget_live_quotes(c, coins=hl_map.keys(), held_coins=held_bitget_coins),
                "mexc": _fetch_mexc_quotes,
                "kraken_futures": lambda c: cex.fetch_kraken_futures_live_quotes(c, coins=hl_map.keys(), held_coins=held_kraken_coins),
                "deribit_usdc": lambda c: cex.fetch_deribit_usdc_live_quotes(c, coins=hl_map.keys(), held_coins=held_deribit_coins),
                "phemex": lambda c: cex.fetch_phemex_live_quotes(c, coins=hl_map.keys(), held_coins=held_phemex_coins),
            }
            cex_maps: dict[str, dict[str, cds.DexMarketQuote]] = {}
            valid_fetch_venues = list(dict.fromkeys(v for v in fetch_venues if v in venue_fetchers))
            use_parallel_fetch = len(valid_fetch_venues) > 1 and isinstance(
                getattr(http_client, "_transport", None), httpx.HTTPTransport
            )
            if use_parallel_fetch:
                def _fetch_one_venue(venue_name: str) -> tuple[str, dict[str, cds.DexMarketQuote]]:
                    fn_v = venue_fetchers[venue_name]
                    try:
                        with httpx.Client(timeout=httpx.Timeout(12.0, connect=5.0)) as thread_client:
                            return venue_name, fn_v(thread_client)
                    except Exception:
                        return venue_name, {}

                with ThreadPoolExecutor(max_workers=min(6, len(valid_fetch_venues))) as pool:
                    fut_map = {v: pool.submit(_fetch_one_venue, v) for v in valid_fetch_venues}
                    for v in valid_fetch_venues:
                        try:
                            # Per-request socket timeouts (12s read / 5s connect) bound stalled venues
                            # without prematurely discarding valid multi-request fallbacks (e.g. OKX).
                            _, v_quotes = fut_map[v].result()
                            cex_maps[v] = v_quotes
                        except Exception:
                            cex_maps[v] = {}
            else:
                for v in valid_fetch_venues:
                    fn = venue_fetchers[v]
                    try:
                        cex_maps[v] = fn(http_client)
                    except Exception:
                        cex_maps[v] = {}
        else:
            cex_maps = {str(k).lower(): dict(v) for k, v in cex_quotes_by_venue.items()}

        okx_ct_vals: dict[str, float] | None = None

        def _default_book(venue: str, coin_or_sym: str, coin: str = "") -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
            nonlocal okx_ct_vals
            assert http_client is not None
            if venue == "hyperliquid":
                return cds.fetch_dex_l2_book(http_client, "hyperliquid", coin_or_sym)
            ct_val: float | None = None
            if venue == "okx":
                if okx_ct_vals is None:
                    okx_ct_vals = cex.fetch_okx_swap_ct_vals(http_client)
                ct_val = okx_ct_vals.get(coin_or_sym)
            return cex.fetch_cex_l2_book(http_client, venue, coin_or_sym, hl_coin=coin or None, ct_val=ct_val)

        get_book = book_fetcher or _default_book

        def _split_raw_l2_book(raw_book: Any) -> tuple[Any, Any]:
            if isinstance(raw_book, (tuple, list)) and len(raw_book) == 2:
                return raw_book[0], raw_book[1]
            return [], []

        if isinstance(usdt_usdc_fx, UsdtUsdcFxQuote):
            fx_quote = usdt_usdc_fx
        elif usdt_usdc_fx is not None:
            fx_rate_val = resolve_usdt_per_usdc(usdt_usdc_fx)
            fx_quote = UsdtUsdcFxQuote(
                usdt_per_usdc=round(fx_rate_val, 8),
                usdc_per_usdt=round(1.0 / fx_rate_val, 8),
                peg_deviation_bps=round((fx_rate_val - 1.0) * 1e4, 4),
                sources={"override": round(fx_rate_val, 8)},
                is_fallback=False,
                ts_ms=ts_ms,
            )
        elif fetch_live_fx or _fetch_live_fx_env_enabled() or (hl_quotes is None and cex_quotes_by_venue is None):
            try:
                fx_quote = fetch_usdt_usdc_fx_rate(client=http_client, now_ms=ts_ms)
            except Exception:
                fx_quote = UsdtUsdcFxQuote(
                    usdt_per_usdc=1.0,
                    usdc_per_usdt=1.0,
                    peg_deviation_bps=0.0,
                    sources={},
                    is_fallback=True,
                    ts_ms=ts_ms,
                )
        else:
            fx_quote = UsdtUsdcFxQuote(
                usdt_per_usdc=1.0,
                usdc_per_usdt=1.0,
                peg_deviation_bps=0.0,
                sources={},
                is_fallback=True,
                ts_ms=ts_ms,
            )

        def _norm_cex_px(venue: str, raw_px: float) -> float:
            if (
                str(venue or "").strip().lower() in USDT_QUOTED_CEX_VENUES
                and abs(fx_quote.usdt_per_usdc - 1.0) > 1e-12
            ):
                return normalize_usdt_price_to_usdc(raw_px, fx_quote)
            return raw_px

        def _norm_cex_book(venue: str, bids_l: Any, asks_l: Any) -> tuple[Any, Any]:
            if (
                str(venue or "").strip().lower() in USDT_QUOTED_CEX_VENUES
                and abs(fx_quote.usdt_per_usdc - 1.0) > 1e-12
            ):
                return normalize_cex_l2_book_to_usdc(bids_l, asks_l, fx_quote)
            return bids_l, asks_l

        # Build candidate pairs per coin across all CEX venues
        candidates: list[dict[str, Any]] = []
        pair_by_key: dict[tuple[str, str], dict[str, Any]] = {}
        for coin, hl_q in hl_map.items():
            if hl_q.day_vol_usd < cfg.min_day_vol_usd:
                continue
            for v in active_cex_venues:
                cq = (cex_maps.get(v) or {}).get(coin)
                if cq is None or cq.day_vol_usd < cfg.min_day_vol_usd:
                    continue
                if not (
                    math.isfinite(hl_q.mark_px)
                    and hl_q.mark_px > 0.0
                    and math.isfinite(cq.mark_px)
                    and cq.mark_px > 0.0
                    and math.isfinite(hl_q.funding_apr_pct)
                    and math.isfinite(cq.funding_apr_pct)
                ):
                    continue
                cex_mark_usdc = _norm_cex_px(v, cq.mark_px)
                # Global cross-venue mark-price parity guard (kills 120x ticker collisions like Bybit PURRUSDT)
                if not cds.is_mark_price_parity_ok(hl_q.mark_px, cex_mark_usdc):
                    continue
                # Reject unverified funding interval symbols (e.g. MEXC unverified collectCycle)
                if getattr(cq, "interval_verified", True) is False:
                    continue
                # Long CEX, Short HL when HL funding > CEX funding; else Short CEX, Long HL
                diff_apr = hl_q.funding_apr_pct - cq.funding_apr_pct
                short_hl = diff_apr >= 0.0
                hl_sign = -1.0 if short_hl else 1.0
                spread_apr = abs(diff_apr)
                row = {
                    "coin": coin,
                    "cex_venue": v,
                    "cex_raw_symbol": cq.raw_symbol,
                    "hl_sign": hl_sign,
                    "short_hl": short_hl,
                    "direction": f"Long {v.upper()} / Short HL" if short_hl else f"Short {v.upper()} / Long HL",
                    "hl_apr_pct": round(hl_q.funding_apr_pct, 2),
                    "cex_apr_pct": round(cq.funding_apr_pct, 2),
                    "spread_apr_pct": round(spread_apr, 2),
                    "hl_mark_px": hl_q.mark_px,
                    "cex_mark_px": cex_mark_usdc,
                    "usdt_usdc_fx_rate": round(fx_quote.usdt_per_usdc, 6),
                    "fx_peg_deviation_bps": round(fx_quote.peg_deviation_bps, 4),
                    "hl_vol_usd": hl_q.day_vol_usd,
                    "cex_vol_usd": cq.day_vol_usd,
                    "other_oi_usd": float(getattr(cq, "oi_usd", 0.0) or 0.0),
                    "cex_funding_interval_hours": float(
                        getattr(cq, "funding_interval_h", None)
                        or getattr(cq, "funding_interval_hours", None)
                        or 8.0
                    ),
                    "cex_next_funding_ms": int(getattr(cq, "next_funding_ms", 0) or 0),
                }
                candidates.append(row)
                pair_by_key[(coin, v)] = row

        candidates.sort(key=lambda r: -r["spread_apr_pct"])

        dt_cap_h = 168.0 if state.get("nav_guard_pending_ms") else 24.0
        dt_hours = max(0.0, min(dt_cap_h, (ts_ms - prev_ms) / 3_600_000.0)) if prev_ms > 0 else 0.0
        prev_equity = _f(state.get("equity_usd"), cfg.starting_capital_usd)
        positions: dict[str, dict[str, Any]] = state.get("positions") or {}
        positions_backup = {k: dict(v) for k, v in positions.items()}
        prev_swept = _f(state.get("swept_treasury_usd"), _f(state.get("swept_to_treasury_usd"), 0.0))
        locked_start = sum(_f(p.get("margin_locked_usd")) for p in positions.values())
        liquid_cash_prev = prev_equity - locked_start
        idle_accrual = accrue_idle_cash_reserve_yield(
            state,
            now_ms=ts_ms,
            locked_capital_usd=locked_start,
            equity_usd=prev_equity,
            reserve_apr_pct=cfg.idle_cash_lending_apr_pct,
            data_root=state_dir.parent,
            has_open_positions=bool(positions),
            margin_buffer_share=cfg.min_cash_buffer_share,
            dt_cap_hours=dt_cap_h,
            prev_tick_ms=prev_ms,
            enabled=True,
        )
        last_idle_ms = int(idle_accrual["last_idle_accrual_ms"])
        eff_idle_apr_pct = float(idle_accrual["reserve_apr_pct"])
        tick_idle_yield_usd = float(idle_accrual["tick_reserve_yield_usd"])
        free_cash_prev = liquid_cash_prev
        free_cash = round(liquid_cash_prev + tick_idle_yield_usd, 4)
        spread_streaks: dict[str, Any] = state.get("spread_streaks") or {}
        trade_rows: list[dict[str, Any]] = []

        tick_funding_usd = 0.0
        tick_basis_mtm_usd = 0.0
        tick_costs_usd = 0.0
        nav_guard_triggered = False
        nav_guard_reason = ""

        # 1. Mark-to-market open positions & accrue directional funding
        for coin, pos in positions.items():
            v = str(pos.get("cex_venue") or "")
            hl_q = hl_map.get(coin)
            cq = (cex_maps.get(v) or {}).get(coin)
            if hl_q is None or cq is None:
                continue
            pos["missing_quote_ticks"] = 0
            pos.pop("missing_streak", None)
            p_start = _int_safe(pos.get("last_accrual_ms"), prev_ms) or prev_ms
            pos_dt_h = max(0.0, min(dt_cap_h, (ts_ms - p_start) / 3_600_000.0)) if p_start > 0 else dt_hours
            pos["last_accrual_ms"] = ts_ms

            hl_sign = _f(pos.get("hl_sign"), -1.0)
            p0_hl = _f(pos.get("last_hl_px"), 0.0)
            p0_cex = _f(pos.get("last_cex_px"), 0.0)
            # One-time currency migration for legacy USDT-persisted positions before USDC MTM comparison.
            if str(pos.get("cex_px_currency") or "").strip().lower() != "usdc":
                if p0_cex > 0.0:
                    p0_cex = _norm_cex_px(v, p0_cex)
                    pos["last_cex_px"] = p0_cex
                pos["cex_px_currency"] = "usdc"
            cur_hl_px = hl_q.mark_px if (math.isfinite(hl_q.mark_px) and hl_q.mark_px > 0.0) else p0_hl
            cur_cex_px = _norm_cex_px(v, cq.mark_px) if (math.isfinite(cq.mark_px) and cq.mark_px > 0.0) else p0_cex
            if cur_hl_px <= 0.0 or cur_cex_px <= 0.0:
                continue
            if p0_hl <= 0.0:
                p0_hl = cur_hl_px
            if p0_cex <= 0.0:
                p0_cex = cur_cex_px
            hl_ntl = _f(pos.get("hl_notional_usd"), _f(pos.get("leg_notional_usd")))
            cex_ntl = _f(pos.get("cex_notional_usd"), _f(pos.get("leg_notional_usd")))
            hl_pnl = hl_sign * hl_ntl * ((cur_hl_px - p0_hl) / p0_hl) if p0_hl > 0 else 0.0
            cex_pnl = (-hl_sign) * cex_ntl * ((cur_cex_px - p0_cex) / p0_cex) if p0_cex > 0 else 0.0
            basis_pnl = hl_pnl + cex_pnl

            prev_live_dir = _f(pos.get("live_spread_apr_pct"), 0.0)
            live_dir_apr = (
                hl_sign * (cq.funding_apr_pct - hl_q.funding_apr_pct)
                if (math.isfinite(cq.funding_apr_pct) and math.isfinite(hl_q.funding_apr_pct))
                else prev_live_dir
            )
            # Note: hl_sign == -1 means short HL (earns +hl_rate) & long CEX (pays +cex_rate)
            live_cex_iv_h = float(
                getattr(cq, "funding_interval_h", None)
                or getattr(cq, "funding_interval_hours", None)
                or pos.get("cex_funding_interval_hours")
                or 8.0
            )
            live_cex_next_ms = int(getattr(cq, "next_funding_ms", 0) or 0)
            pos["cex_funding_interval_hours"] = live_cex_iv_h
            if live_cex_next_ms > 0:
                pos["cex_next_funding_ms"] = live_cex_next_ms
            # Preserve each position's accounting mode across deploys: pre-existing legacy positions
            # without ``discrete_settlement_accrual`` already accrued continuous pro-rata funding inside
            # the current settlement period, so keep them continuous until closed instead of double-booking
            # a full CEX settlement coupon on the first post-deploy crossing.
            if "discrete_settlement_accrual" in pos:
                use_discrete_pos = bool(pos.get("discrete_settlement_accrual"))
            else:
                use_discrete_pos = False
            cur_hl_rate_h = _f(hl_q.funding_rate_h, 0.0)
            cur_cex_rate_h = _f(cq.funding_rate_h, 0.0)
            pre_settle_hl_rate_h = _f(pos.get("last_hl_funding_rate_h"), cur_hl_rate_h)
            pre_settle_cex_rate_h = _f(pos.get("last_cex_funding_rate_h"), cur_cex_rate_h)
            if use_discrete_pos and p_start > 0:
                cap_window_ms = int(round(dt_cap_h * 3_600_000.0))
                eff_start_ms = max(p_start, ts_ms - cap_window_ms)
                hl_crossings = _count_discrete_settlements(
                    eff_start_ms,
                    ts_ms,
                    interval_hours=1.0,
                    anchor_ms=0,
                    max_count=max(1, int(math.ceil(dt_cap_h))),
                )
                cex_anchor_ms = live_cex_next_ms or _int_safe(pos.get("cex_next_funding_ms"), 0)
                cex_crossings = _count_discrete_settlements(
                    eff_start_ms,
                    ts_ms,
                    interval_hours=live_cex_iv_h,
                    anchor_ms=cex_anchor_ms,
                    max_count=max(1, int(math.ceil(dt_cap_h / max(1.0, live_cex_iv_h)))),
                )
                hl_settled_events: list[tuple[int, float]] | None = None
                cex_settled_events: list[tuple[int, float]] | None = None
                if hl_crossings > 0:
                    if settled_funding_fetcher is not None:
                        try:
                            hl_settled_events = settled_funding_fetcher("hyperliquid", coin, eff_start_ms + 1, ts_ms)
                        except Exception:
                            hl_settled_events = None
                    elif http_client is not None:
                        hl_settled_events = _fetch_hl_settled_funding_events(
                            http_client, coin, eff_start_ms + 1, ts_ms
                        )
                if cex_crossings > 0:
                    raw_sym_pos = str(pos.get("cex_raw_symbol") or getattr(cq, "raw_symbol", "") or "")
                    if settled_funding_fetcher is not None:
                        try:
                            cex_settled_events = settled_funding_fetcher(v, raw_sym_pos, eff_start_ms + 1, ts_ms)
                        except Exception:
                            cex_settled_events = None
                    elif http_client is not None and raw_sym_pos:
                        cex_settled_events = _fetch_cex_settled_funding_events(
                            http_client, v, raw_sym_pos, eff_start_ms + 1, ts_ms, now_ms=ts_ms
                        )
                hl_coupon_sum = _resolve_discrete_coupon_sum(
                    hl_settled_events,
                    expected_crossings=hl_crossings,
                    fallback_coupon_rate=pre_settle_hl_rate_h,
                )
                cex_coupon_sum = _resolve_discrete_coupon_sum(
                    cex_settled_events,
                    expected_crossings=cex_crossings,
                    fallback_coupon_rate=pre_settle_cex_rate_h * live_cex_iv_h,
                )
                hl_fund_leg = (-hl_sign) * hl_ntl * hl_coupon_sum
                cex_fund_leg = hl_sign * cex_ntl * cex_coupon_sum
            else:
                hl_fund_leg = (-hl_sign) * hl_ntl * cur_hl_rate_h * pos_dt_h
                cex_fund_leg = hl_sign * cex_ntl * cur_cex_rate_h * pos_dt_h
            pos["last_hl_funding_rate_h"] = cur_hl_rate_h
            pos["last_cex_funding_rate_h"] = cur_cex_rate_h
            fund_pnl = hl_fund_leg + cex_fund_leg
            if not (math.isfinite(basis_pnl) and math.isfinite(fund_pnl)):
                continue

            pos["last_hl_px"] = cur_hl_px
            pos["last_cex_px"] = cur_cex_px
            new_hl_ntl = round(max(1.0, hl_ntl * (cur_hl_px / p0_hl)) if p0_hl > 0 else hl_ntl, 4)
            new_cex_ntl = round(max(1.0, cex_ntl * (cur_cex_px / p0_cex)) if p0_cex > 0 else cex_ntl, 4)
            fallback_pair_m = _f(
                pos.get("margin_locked_usd"),
                2.0 * (_f(pos.get("leg_notional_usd"), cfg.slot_notional_usd) / max(cfg.per_leg_leverage, 1.0)),
            )
            prev_cex_m = _f(pos.get("cex_margin_usd")) if "cex_margin_usd" in pos else 0.5 * fallback_pair_m
            prev_hl_m = (
                _f(pos.get("hl_margin_usd"))
                if "hl_margin_usd" in pos
                else (fallback_pair_m - prev_cex_m)
            )
            raw_hl_m = prev_hl_m + hl_pnl + hl_fund_leg
            raw_cex_m = prev_cex_m + cex_pnl + cex_fund_leg
            if not (math.isfinite(raw_hl_m) and math.isfinite(raw_cex_m)):
                continue
            leg_mmr = 0.025
            pos["split_margin_leg_liquidated"] = bool(
                raw_hl_m <= new_hl_ntl * leg_mmr or raw_cex_m <= new_cex_ntl * leg_mmr
            )
            pos["hl_notional_usd"] = new_hl_ntl
            pos["cex_notional_usd"] = new_cex_ntl
            # Preserve exact variation margin on active legs so floor clamping never fabricates equity;
            # isolated limited-liability relief is applied only upon split_margin_leg_liquidation exit.
            pos["hl_margin_usd"] = round(raw_hl_m, 4)
            pos["cex_margin_usd"] = round(raw_cex_m, 4)
            pos["margin_locked_usd"] = round(raw_hl_m + raw_cex_m, 4)
            pos["hours_held"] = round(_f(pos.get("hours_held")) + pos_dt_h, 2)
            live_dir_r = round(live_dir_apr, 2)
            pos["live_spread_apr_pct"] = live_dir_r
            prev_ewma_pos = _f(pos.get("ewma_spread_apr_pct"), _f(pos.get("entry_spread_apr_pct"), live_dir_r))
            if pos_dt_h > 0.0 and cfg.exit_ewma_half_life_hours > 0.0:
                w_alpha = 1.0 - math.exp(-math.log(2.0) * pos_dt_h / cfg.exit_ewma_half_life_hours)
                w_alpha = max(0.05, min(0.95, w_alpha))
                new_ewma_pos = w_alpha * live_dir_r + (1.0 - w_alpha) * prev_ewma_pos
            else:
                new_ewma_pos = prev_ewma_pos
            pos["ewma_spread_apr_pct"] = round(new_ewma_pos, 4)
            pos["cum_funding_usd"] = round(_f(pos.get("cum_funding_usd")) + fund_pnl, 4)
            pos["cum_basis_mtm_usd"] = round(_f(pos.get("cum_basis_mtm_usd")) + basis_pnl, 4)
            pos["net_pnl_usd"] = round(pos["cum_funding_usd"] + pos["cum_basis_mtm_usd"] - _f(pos.get("cum_cost_usd")), 4)
            leg_ntl_cur = 0.5 * (pos["hl_notional_usd"] + pos["cex_notional_usd"])
            update_position_excursion(pos, notional_usd=leg_ntl_cur, pnl_usd=pos["net_pnl_usd"])
            use_alo_now = cfg.use_alo_maker_active
            dual_alo_slip_floor = (
                max(float(cfg.min_dual_alo_legging_slip_bps), float(cfg.maker_subslot_lvr_bps) + 0.35)
                if cfg.enable_realistic_alo_execution
                else 0.0
            )
            est_exit_slip_bps = (
                dual_alo_slip_floor
                if (cfg.hl_alo_active and cfg.cex_alo_active)
                else (max(1.0, dual_alo_slip_floor) if use_alo_now else 2.0)
            )
            est_exit_c = leg_ntl_cur * (cfg.one_way_total_bps_for(v) + est_exit_slip_bps) / 1e4
            pos["est_exit_cost_usd"] = round(est_exit_c, 4)
            pos["payback_achieved"] = bool(
                (pos["cum_funding_usd"] + pos["cum_basis_mtm_usd"]) >= (_f(pos.get("cum_cost_usd")) + est_exit_c)
            )
            tick_funding_usd += fund_pnl
            tick_basis_mtm_usd += basis_pnl

        # 2. Bounded NAV Sanity Guard
        raw_tick_pnl = tick_funding_usd + tick_basis_mtm_usd + tick_idle_yield_usd
        raw_ret_pct = (raw_tick_pnl / prev_equity * 100.0) if prev_equity > 0 else 0.0
        pending_raw = _int_safe(state.get("nav_guard_pending_ms"), 0)
        nav_guard_pending: int | None = pending_raw if pending_raw > 0 else None
        pending_ret_raw = state.get("nav_guard_pending_ret_pct")
        pending_ret_f = _f(pending_ret_raw, float("nan")) if pending_ret_raw is not None else float("nan")
        nav_guard_pending_ret: float | None = pending_ret_f if math.isfinite(pending_ret_f) else None
        jump_exceeded = (
            prev_equity > 0
            and (
                (not math.isfinite(raw_ret_pct))
                or (cfg.max_tick_nav_jump_pct > 0.0 and abs(raw_ret_pct) > cfg.max_tick_nav_jump_pct)
            )
        )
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
                nav_guard_reason = f"Tick NAV jump {raw_ret_pct:+.2f}% persisted; accepted"
                jump_exceeded = False
                nav_guard_pending = None
                nav_guard_pending_ret = None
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
                "Tick NAV jump non-finite"
                if not math.isfinite(raw_ret_pct)
                else f"Tick NAV jump {raw_ret_pct:+.2f}% exceeded +/-{cfg.max_tick_nav_jump_pct:.1f}% guard"
            )
            state["nav_guard_triggers"] = _int_safe(state.get("nav_guard_triggers"), 0) + 1
            positions = positions_backup
            free_cash = free_cash_prev
            tick_funding_usd = 0.0
            tick_basis_mtm_usd = 0.0
            tick_idle_yield_usd = 0.0

        # 3. Evaluate exits
        closed_this_tick: set[str] = set()
        hrs_to_cex_settle = hours_to_next_cex_settlement(ts_ms)
        defer_soft_cex_exit = cfg.enforce_cex_settlement_clock and hrs_to_cex_settle <= 1.5

        def _close_cex_position(close_coin: str, reason: str) -> bool:
            nonlocal tick_costs_usd, tick_basis_mtm_usd, free_cash
            c_pos = positions[close_coin]
            cv = str(c_pos.get("cex_venue") or "")
            leg_ntl = 0.5 * (_f(c_pos.get("hl_notional_usd")) + _f(c_pos.get("cex_notional_usd")))
            is_forced_liq = reason == "split_margin_leg_liquidation"
            r_low = str(reason or "").lower()
            is_protective_exit = (
                is_forced_liq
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
            exit_tif = "Alo" if use_alo_exit else "Ioc"
            exit_hl_limit_px: float | None = None
            exit_cex_limit_px: float | None = None
            exit_post_only_safe = False
            if use_alo_exit:
                safe_flags: list[bool] = []
                if cfg.hl_alo_active:
                    hl_q_exit_mkt = hl_map.get(close_coin)
                    raw_hl_book_e: Any = None
                    try:
                        raw_hl_book_e = get_book("hyperliquid", close_coin)
                    except Exception:
                        raw_hl_book_e = None
                    hl_mid_e = hl_q_exit_mkt.mark_px if hl_q_exit_mkt else _f(c_pos.get("last_hl_px"))
                    has_nonempty_hl_book = (
                        raw_hl_book_e is not None
                        and raw_hl_book_e != ([], [])
                        and raw_hl_book_e != (None, None)
                    )
                    if has_nonempty_hl_book or hl_mid_e > 0.0:
                        try:
                            hl_q_exit = compute_passive_execution_quote(
                                close_coin,
                                "buy" if _f(c_pos.get("hl_sign"), -1.0) < 0 else "sell",
                                l2_book=raw_hl_book_e,
                                mid_px=hl_mid_e if hl_mid_e > 0.0 else None,
                                notional_usd=leg_ntl,
                                max_inventory_usd=max(leg_ntl, 10_000.0),
                                maker_fee_bps=cfg.hl_maker_fee_bps,
                                urgency=cfg.passive_urgency,
                                horizon_sec=cfg.passive_horizon_sec,
                                reduce_only=True,
                                now_ms=ts_ms,
                            )
                            exit_hl_limit_px = hl_q_exit.limit_px
                            safe_flags.append(bool(hl_q_exit.post_only_safe and hl_q_exit.halt_reason is None))
                        except ValueError:
                            safe_flags.append(False)
                if cfg.cex_alo_active:
                    cex_q_exit_mkt = (cex_maps.get(cv) or {}).get(close_coin)
                    raw_cex_book_e: Any = None
                    cex_raw_sym = str(c_pos.get("cex_raw_symbol") or close_coin)
                    try:
                        raw_cex_book_e = get_book(cv, cex_raw_sym, close_coin)
                    except Exception:
                        raw_cex_book_e = None
                    cex_mid_e = (
                        _norm_cex_px(cv, cex_q_exit_mkt.mark_px)
                        if cex_q_exit_mkt
                        else (
                            _f(c_pos.get("last_cex_px"))
                            if str(c_pos.get("cex_px_currency") or "").strip().lower() == "usdc"
                            else _norm_cex_px(cv, _f(c_pos.get("last_cex_px")))
                        )
                    )
                    if isinstance(raw_cex_book_e, (tuple, list)) and len(raw_cex_book_e) == 2:
                        raw_cex_book_e = _norm_cex_book(cv, raw_cex_book_e[0], raw_cex_book_e[1])
                    has_nonempty_cex_book = (
                        raw_cex_book_e is not None
                        and raw_cex_book_e != ([], [])
                        and raw_cex_book_e != (None, None)
                    )
                    if has_nonempty_cex_book or cex_mid_e > 0.0:
                        try:
                            cex_q_exit = compute_passive_execution_quote(
                                close_coin,
                                "sell" if _f(c_pos.get("hl_sign"), -1.0) < 0 else "buy",
                                l2_book=raw_cex_book_e,
                                mid_px=cex_mid_e if cex_mid_e > 0.0 else None,
                                notional_usd=leg_ntl,
                                max_inventory_usd=max(leg_ntl, 10_000.0),
                                maker_fee_bps=cfg.cex_maker_fee_bps,
                                urgency=cfg.passive_urgency,
                                horizon_sec=cfg.passive_horizon_sec,
                                reduce_only=True,
                                now_ms=ts_ms,
                            )
                            exit_cex_limit_px = cex_q_exit.limit_px
                            safe_flags.append(bool(cex_q_exit.post_only_safe and cex_q_exit.halt_reason is None))
                        except ValueError:
                            safe_flags.append(False)
                exit_post_only_safe = bool(safe_flags) and all(safe_flags)
                if not exit_post_only_safe:
                    if not is_protective_exit:
                        return False
                    exit_tif = "Ioc"
                    exit_hl_limit_px = None
                    exit_cex_limit_px = None
                    exit_fee_bps = cfg.hl_taker_fee_bps + cfg.cex_taker_fee_bps_for(cv) + cfg.rebalance_drag_bps
                    exit_cost = leg_ntl * (exit_fee_bps + 2.0) / 1e4
                else:
                    dual_exit_floor = (
                        max(float(cfg.min_dual_alo_legging_slip_bps), float(cfg.maker_subslot_lvr_bps) + 0.35)
                        if cfg.enable_realistic_alo_execution
                        else 0.0
                    )
                    exit_slip_bps = dual_exit_floor if (cfg.hl_alo_active and cfg.cex_alo_active) else max(1.0, dual_exit_floor)
                    exit_cost = leg_ntl * (cfg.one_way_total_bps_for(cv) + exit_slip_bps) / 1e4
            else:
                exit_fee_bps = (
                    (cfg.hl_taker_fee_bps + cfg.cex_taker_fee_bps_for(cv) + cfg.rebalance_drag_bps)
                    if is_forced_liq
                    else cfg.one_way_total_bps_for(cv)
                )
                exit_cost = leg_ntl * (exit_fee_bps + 2.0) / 1e4
            if reason == "split_margin_leg_liquidation":
                hl_def = max(0.0, -_f(c_pos.get("hl_margin_usd")))
                cex_def = max(0.0, -_f(c_pos.get("cex_margin_usd")))
                relief = hl_def + cex_def
                if relief > 0.0:
                    tick_basis_mtm_usd += relief
                    c_pos["cum_basis_mtm_usd"] = round(_f(c_pos.get("cum_basis_mtm_usd")) + relief, 4)
                    c_pos["hl_margin_usd"] = round(max(0.0, _f(c_pos.get("hl_margin_usd"))), 4)
                    c_pos["cex_margin_usd"] = round(max(0.0, _f(c_pos.get("cex_margin_usd"))), 4)
                    c_pos["margin_locked_usd"] = round(c_pos["hl_margin_usd"] + c_pos["cex_margin_usd"], 4)
            tick_costs_usd += exit_cost
            released = _f(c_pos.get("margin_locked_usd")) - exit_cost
            free_cash = round(free_cash + released, 4)
            tot_cost = _f(c_pos.get("cum_cost_usd")) + exit_cost
            gross_cb = _f(c_pos.get("cum_funding_usd")) + _f(c_pos.get("cum_basis_mtm_usd"))
            paid_back = gross_cb >= tot_cost
            state["closed_pairs_count"] = int(state.get("closed_pairs_count", 0)) + 1
            if paid_back:
                state["payback_achieved_count"] = int(state.get("payback_achieved_count", 0)) + 1
            close_short_hl = (
                bool(c_pos["short_hl"])
                if isinstance(c_pos.get("short_hl"), bool)
                else (_f(c_pos.get("hl_sign"), -1.0) < 0.0)
            )
            close_direction = str(c_pos.get("direction") or "").strip() or (
                "short_hl_long_cex" if close_short_hl else "long_hl_short_cex"
            )
            trade_rows.append(
                {
                    "tick_ms": ts_ms,
                    "observed_at_utc": obs_utc,
                    "action": "CLOSE",
                    "coin": close_coin,
                    "cex_venue": cv,
                    "direction": close_direction,
                    "short_hl": close_short_hl,
                    "execution_tif": exit_tif,
                    "limit_px": exit_hl_limit_px if exit_hl_limit_px is not None else exit_cex_limit_px,
                    "exit_hl_limit_px": exit_hl_limit_px,
                    "exit_cex_limit_px": exit_cex_limit_px,
                    "post_only_safe": exit_post_only_safe,
                    "notional_usd": round(leg_ntl, 2),
                    "cost_usd": round(exit_cost, 4),
                    "round_trip_cost_usd": round(tot_cost, 4),
                    "hours_held": round(_f(c_pos.get("hours_held")), 2),
                    "final_net_pnl_usd": round(gross_cb - tot_cost, 4),
                    "funding_pnl_usd": round(_f(c_pos.get("cum_funding_usd")), 4),
                    "basis_pnl_usd": round(_f(c_pos.get("cum_basis_mtm_usd")), 4),
                    "entry_spread_apr_pct": _f(c_pos.get("entry_spread_apr_pct")),
                    "ewma_24h_apr_at_entry": _f(c_pos.get("ewma_24h_apr_at_entry")),
                    "signal_source": str(
                        c_pos.get("signal_source")
                        or ("ewma_24h_funding" if _f(c_pos.get("ewma_24h_apr_at_entry")) != 0.0 else "spot_1h_funding")
                    ),
                    "spread_apr_pct": _f(c_pos.get("live_spread_apr_pct")),
                    "mae_bps": c_pos.get("mae_bps"),
                    "mfe_bps": c_pos.get("mfe_bps"),
                    "paid_back": paid_back,
                    "reason": reason,
                }
            )
            finalize_closed_position_timeline(
                state_dir,
                strategy_id="cex_dex_paper",
                pair=f"{close_coin}@{cv}" if cv else close_coin,
                pos=c_pos,
                ts_ms=ts_ms,
                exit_reason=reason or "apr_decay",
                spot_1h_apr=_f(c_pos.get("live_spread_apr_pct")),
                ewma_24h_apr=_f(c_pos.get("ewma_spread_apr_pct")) if c_pos.get("ewma_spread_apr_pct") is not None else None,
                cum_funding_usd=_f(c_pos.get("cum_funding_usd")),
                cum_fees_usd=tot_cost,
                net_pnl_usd=round(gross_cb - tot_cost, 4),
            )
            del positions[close_coin]
            closed_this_tick.add(close_coin)
            return True

        if not nav_guard_triggered:
            exit_blacklist = _resolve_canonical_blacklist(cfg, now_ms=ts_ms)
            for coin in list(positions.keys()):
                pos = positions[coin]
                v = str(pos.get("cex_venue") or "")
                hl_q = hl_map.get(coin)
                cq = (cex_maps.get(v) or {}).get(coin)
                exit_reason = ""
                coin_upper_ex = str(coin).strip().upper()
                coin_canon_ex = canonicalize_coin(coin_upper_ex).upper()
                pair_tag_ex = f"{coin_upper_ex}@{v.strip().upper()}"
                if bool(pos.get("split_margin_leg_liquidated")):
                    exit_reason = "split_margin_leg_liquidation"
                elif (
                    coin_upper_ex in exit_blacklist
                    or coin_canon_ex in exit_blacklist
                    or pair_tag_ex in exit_blacklist
                ):
                    exit_reason = "blacklisted_coin"
                elif hl_q is None or cq is None:
                    if hl_map and (cex_maps.get(v) or {}):
                        pos["missing_streak"] = advance_streak(
                            pos.get("missing_streak", pos.get("missing_quote_ticks", 0)),
                            qualifies=True,
                            now_ms=ts_ms,
                            min_spacing_hours=cfg.min_streak_spacing_hours,
                        )
                        miss = streak_count(pos["missing_streak"])
                        pos["missing_quote_ticks"] = miss
                        if miss >= cfg.max_missing_ticks:
                            exit_reason = "missing_market"
                else:
                    live_apr = _f(pos.get("live_spread_apr_pct"))
                    raw_bsg = pos.get("basis_stop_guard_bps")
                    if (
                        raw_bsg is not None
                        and math.isfinite(hl_q.mark_px)
                        and hl_q.mark_px > 0.0
                        and math.isfinite(cq.mark_px)
                        and cq.mark_px > 0.0
                    ):
                        cq_mark_usdc = _norm_cex_px(v, cq.mark_px)
                        if math.isfinite(cq_mark_usdc) and cq_mark_usdc > 0.0:
                            hl_sign_pos = _f(pos.get("hl_sign"), -1.0)
                            live_signed_spread_bps = hl_sign_pos * (hl_q.mark_px - cq_mark_usdc) / cq_mark_usdc * 1e4
                            raw_entry_spread = pos.get("entry_signed_spread_bps")
                            if raw_entry_spread is not None and math.isfinite(_f(raw_entry_spread, float("nan"))):
                                entry_signed_spread_bps = _f(raw_entry_spread, live_signed_spread_bps)
                            elif _f(pos.get("entry_cex_mark_px")) > 0.0 and _f(pos.get("entry_hl_mark_px")) > 0.0:
                                e_hl = _f(pos.get("entry_hl_mark_px"))
                                e_cx = _f(pos.get("entry_cex_mark_px"))
                                entry_signed_spread_bps = hl_sign_pos * (e_hl - e_cx) / e_cx * 1e4
                            else:
                                entry_signed_spread_bps = live_signed_spread_bps
                            if (live_signed_spread_bps - entry_signed_spread_bps) <= _f(raw_bsg):
                                exit_reason = "basis_stop_guard"
                    pos_ewma = _f(pos.get("ewma_spread_apr_pct"), live_apr)
                    hours_held = _f(pos.get("hours_held"))
                    pos_cex_iv_h = _f(pos.get("cex_funding_interval_hours"), 8.0)
                    pos_cex_next_ms = _int_safe(pos.get("cex_next_funding_ms"), 0)
                    hrs_to_pos_settle = _hours_to_upcoming_cex_settlement(
                        ts_ms, next_funding_ms=pos_cex_next_ms, interval_hours=pos_cex_iv_h
                    )
                    mins_since_pos_settle = (pos_cex_iv_h - hrs_to_pos_settle) * 60.0
                    if mins_since_pos_settle >= pos_cex_iv_h * 60.0 - 1e-6:
                        mins_since_pos_settle = 0.0
                    pos_in_post_settle_blackout = (
                        cfg.cex_soft_exit_blackout_min > 0.0
                        and 0.0 <= mins_since_pos_settle < float(cfg.cex_soft_exit_blackout_min)
                    )
                    eff_defer_soft_cex_exit = bool(defer_soft_cex_exit or pos_in_post_settle_blackout)
                    leg_ntl_chk = 0.5 * (_f(pos.get("hl_notional_usd")) + _f(pos.get("cex_notional_usd")))
                    est_exit_chk = _f(pos.get("est_exit_cost_usd")) or (leg_ntl_chk * (cfg.one_way_total_bps_for(v) + 1.0) / 1e4)
                    paid_back_now = bool(pos.get("payback_achieved"))
                    bleed_8h_usd = leg_ntl_chk * (abs(min(0.0, live_apr)) / 100.0) * (8.0 / cds.HOURS_PER_YEAR)
                    expected_holding_loss_usd = (
                        leg_ntl_chk
                        * (max(0.0, -live_apr) / 100.0)
                        * (max(1.0, float(cfg.exit_review_window_hours)) / cds.HOURS_PER_YEAR)
                    )
                    cost_justified = expected_holding_loss_usd > max(0.0, float(cfg.exit_cost_bleed_ratio)) * est_exit_chk
                    payback_lock_ok = paid_back_now or cfg.payback_bleed_exit_cost_ratio <= 0.0
                    bleed_override = (
                        cfg.payback_bleed_exit_cost_ratio > 0.0
                        and live_apr < 0.0
                        and bleed_8h_usd > cfg.payback_bleed_exit_cost_ratio * est_exit_chk
                    )
                    last_hyst_ms = int(pos.get("_last_hyst_ms") or 0)
                    opened_hyst_ms = int(pos.get("opened_ms") or 0)
                    if last_hyst_ms > 0:
                        hyst_dt_h = max(0.0, min(dt_cap_h, (ts_ms - last_hyst_ms) / 3_600_000.0))
                    elif opened_hyst_ms > 0 and ts_ms >= opened_hyst_ms:
                        hyst_dt_h = max(0.0, min(dt_cap_h, (ts_ms - opened_hyst_ms) / 3_600_000.0))
                    elif dt_hours > 0.0:
                        hyst_dt_h = min(dt_cap_h, float(dt_hours))
                    else:
                        hyst_dt_h = 1.0
                    pos["_last_hyst_ms"] = ts_ms
                    alpha_12 = (
                        1.0 - math.exp(-hyst_dt_h / max(cfg.exit_ewma_half_life_hours, 1.0))
                        if hyst_dt_h > 0.0
                        else 0.0
                    )
                    prev_ewma_12 = float(pos.get("ewma_12h_apr_pct", live_apr))
                    ewma_12h = alpha_12 * live_apr + (1.0 - alpha_12) * prev_ewma_12
                    pos["ewma_12h_apr_pct"] = round(ewma_12h, 4)
                    if live_apr < 0.0:
                        step_h = hyst_dt_h
                        pos["neg_carry_streak_hours"] = float(pos.get("neg_carry_streak_hours", 0.0)) + step_h
                        pos["neg_carry_cum_bleed_usd"] = (
                            float(pos.get("neg_carry_cum_bleed_usd", 0.0))
                            + leg_ntl_chk * (abs(live_apr) / 100.0) * (step_h / cds.HOURS_PER_YEAR)
                        )
                    else:
                        pos["neg_carry_streak_hours"] = 0.0
                        pos["neg_carry_cum_bleed_usd"] = 0.0
                    if live_apr <= cfg.emergency_flip_apr_pct:
                        exit_reason = f"hard_flip({live_apr:+.1f}%)"
                    elif cfg.enable_two_tier_exit_hysteresis and live_apr <= 0.0:
                        strict_24h_guard = (
                            cfg.min_hold_hours_before_soft_exit >= 24.0
                            or cfg.exit_ewma_half_life_hours >= 24.0
                        )
                        hold_window_ok = (not strict_24h_guard) or (hours_held >= cfg.min_hold_hours_before_soft_exit)
                        ewma_inverted_ok = ewma_12h < cfg.exit_ewma_apr_threshold
                        hyst_bleed_hit = (
                            hold_window_ok
                            and ((not strict_24h_guard) or ewma_inverted_ok)
                            and float(pos.get("neg_carry_streak_hours", 0.0)) >= float(cfg.hysteresis_min_neg_hours)
                            and float(pos.get("neg_carry_cum_bleed_usd", 0.0))
                            >= cfg.hysteresis_bleed_exit_cost_ratio * max(est_exit_chk, 0.01)
                        )
                        hyst_ewma_hit = (
                            hold_window_ok
                            and ewma_inverted_ok
                            and float(pos.get("neg_carry_streak_hours", 0.0)) >= float(cfg.hysteresis_min_neg_hours)
                        )
                        if hyst_bleed_hit or hyst_ewma_hit:
                            exit_reason = f"hard_flip({live_apr:+.1f}%)"
                        elif live_apr <= cfg.hard_flip_apr_pct:
                            pos["hard_flip_streak"] = advance_streak(
                                pos.get("hard_flip_streak"),
                                qualifies=True,
                                now_ms=ts_ms,
                                min_spacing_hours=cfg.min_streak_spacing_hours,
                            )
                            if streak_count(pos["hard_flip_streak"]) >= max(1, cfg.hard_flip_confirm_ticks):
                                exit_reason = f"hard_flip({live_apr:+.1f}%)"
                        else:
                            pos.pop("hard_flip_streak", None)
                    else:
                        if live_apr <= cfg.hard_flip_apr_pct:
                            pos["hard_flip_streak"] = advance_streak(
                                pos.get("hard_flip_streak"),
                                qualifies=True,
                                now_ms=ts_ms,
                                min_spacing_hours=cfg.min_streak_spacing_hours,
                            )
                            if streak_count(pos["hard_flip_streak"]) >= max(1, cfg.hard_flip_confirm_ticks):
                                exit_reason = f"hard_flip({live_apr:+.1f}%)"
                        else:
                            pos.pop("hard_flip_streak", None)

                        if not exit_reason:
                            if pos_ewma <= cfg.ewma_exit_apr_pct:
                                if not eff_defer_soft_cex_exit:
                                    pos["ewma_exit_streak"] = advance_streak(
                                        pos.get("ewma_exit_streak"),
                                        qualifies=True,
                                        now_ms=ts_ms,
                                        min_spacing_hours=cfg.min_streak_spacing_hours,
                                    )
                                    if (
                                        streak_count(pos["ewma_exit_streak"]) >= max(1, cfg.exit_confirm_ticks)
                                        and hours_held >= cfg.min_hold_hours_before_soft_exit
                                    ):
                                        exit_reason = f"carry_decay({live_apr:+.1f}%)"
                            elif live_apr < cfg.exit_apr_pct:
                                pos.pop("ewma_exit_streak", None)
                                if not eff_defer_soft_cex_exit:
                                    pos["low_apr_streak"] = advance_streak(
                                        pos.get("low_apr_streak"),
                                        qualifies=True,
                                        now_ms=ts_ms,
                                        min_spacing_hours=cfg.min_streak_spacing_hours,
                                    )
                                    req_low_ticks = (
                                        max(1, cfg.exit_confirm_ticks, cfg.min_negative_exit_ticks)
                                        if cfg.exit_apr_pct <= 0.0
                                        else max(1, cfg.exit_confirm_ticks)
                                    )
                                    confirm_ok = streak_count(pos["low_apr_streak"]) >= req_low_ticks
                                    if cfg.require_cost_or_ewma_for_soft_exit:
                                        if confirm_ok and cost_justified and (
                                            (payback_lock_ok and hours_held >= cfg.min_hold_hours_before_soft_exit)
                                            or bleed_override
                                        ):
                                            exit_reason = f"carry_decay({live_apr:+.1f}%)"
                                    else:
                                        if confirm_ok and (
                                            (payback_lock_ok and hours_held >= cfg.min_hold_hours_before_soft_exit)
                                            or bleed_override
                                        ):
                                            exit_reason = f"carry_decay({live_apr:+.1f}%)"
                            else:
                                pos.pop("ewma_exit_streak", None)
                                pos.pop("low_apr_streak", None)

                    # Passive underwater ROE exit (evaluated uniformly across live_apr regimes; always resets streak on nonqualifying ticks)
                    if not exit_reason and cfg.enable_underwater_roe_exit:
                        locked_cap_uw = max(1.0, _f(pos.get("margin_locked_usd"), 2.0 * leg_ntl_chk / max(cfg.per_leg_leverage, 1.0)))
                        ewma_roe_uw = (pos_ewma * leg_ntl_chk) / locked_cap_uw
                        inst_roe_uw = (live_apr * leg_ntl_chk) / locked_cap_uw
                        live_roe_uw = (
                            min(ewma_roe_uw, inst_roe_uw)
                            if hours_held >= max(24.0, float(cfg.underwater_roe_exit_min_hold_hours))
                            else ewma_roe_uw
                        )
                        t0_bench_uw = (
                            float(cfg.reserve_benchmark_apr_pct)
                            if cfg.reserve_benchmark_apr_pct > 0.0
                            else (
                                float(cfg.idle_cash_lending_apr_pct)
                                if cfg.idle_cash_lending_apr_pct is not None and cfg.idle_cash_lending_apr_pct > 0.0
                                else 10.42
                            )
                        )
                        shortfall_14d_uw = (
                            max(0.0, t0_bench_uw - live_roe_uw)
                            / 100.0
                            * (14.0 / 365.0)
                            * locked_cap_uw
                        )
                        uw_cost_ok = paid_back_now or (
                            shortfall_14d_uw > max(1.0, float(cfg.underwater_roe_exit_cost_mult)) * max(est_exit_chk, 0.01)
                        )
                        uw_base_qualifies = (
                            hours_held >= max(1.0, float(cfg.underwater_roe_exit_min_hold_hours))
                            and live_roe_uw < (t0_bench_uw - float(cfg.underwater_roe_exit_gap_apr_pct))
                            and uw_cost_ok
                        )
                        if uw_base_qualifies:
                            if not eff_defer_soft_cex_exit:
                                pos["underwater_roe_streak"] = advance_streak(
                                    pos.get("underwater_roe_streak"),
                                    qualifies=True,
                                    now_ms=ts_ms,
                                    min_spacing_hours=cfg.min_streak_spacing_hours,
                                )
                                if streak_count(pos["underwater_roe_streak"]) >= max(1, cfg.exit_confirm_ticks):
                                    exit_reason = f"underwater_roe_exit({live_roe_uw:+.1f}%<{t0_bench_uw:.1f}%)"
                        else:
                            pos.pop("underwater_roe_streak", None)
                    elif exit_reason:
                        pos.pop("underwater_roe_streak", None)

                if exit_reason:
                    if (
                        cfg.enable_settlement_timing_overlay
                        and hl_q is not None
                        and not str(exit_reason).startswith(("hard_", "split_margin_", "missing_", "basis_stop_guard"))
                    ):
                        defer_ex, _defer_ex_rsn = evaluate_settlement_timing_overlay(
                            ts_ms,
                            hl_funding_apr_pct=float(hl_q.funding_apr_pct),
                            is_entry=False,
                            short_hl=_f(pos.get("hl_sign"), -1.0) < 0.0,
                            high_funding_apr_threshold=cfg.settlement_overlay_min_apr_pct,
                        )
                        if defer_ex:
                            continue
                    _close_cex_position(coin, exit_reason)

            # 3b. Dynamic post-MTM <= max_single_cex_venue_share rebalance
            all_tracked_venues = tuple(
                dict.fromkeys(
                    (
                        *active_cex_venues,
                        *(str(p.get("cex_venue") or "").strip().lower() for p in positions.values() if p.get("cex_venue")),
                    )
                )
            )
            while True:
                cur_eq_cap = free_cash + sum(_f(p.get("margin_locked_usd")) for p in positions.values())
                breached_venue = ""
                for v_chk in all_tracked_venues:
                    cap_limit_v = cur_eq_cap * cfg.max_venue_share_for(v_chk)
                    v_locked = sum(
                        _f(p.get("cex_margin_usd"))
                        for p in positions.values()
                        if str(p.get("cex_venue") or "") == v_chk
                    )
                    if v_locked > cap_limit_v + 1e-6:
                        breached_venue = v_chk
                        break
                if not breached_venue:
                    break
                v_cands = [
                    (c_name, p_obj)
                    for c_name, p_obj in positions.items()
                    if str(p_obj.get("cex_venue") or "") == breached_venue
                ]
                if not v_cands:
                    break
                trim_coin, trim_pos = min(
                    v_cands,
                    key=lambda item: (_f(item[1].get("live_spread_apr_pct")), item[0]),
                )
                leg_ntl = 0.5 * (_f(trim_pos.get("hl_notional_usd")) + _f(trim_pos.get("cex_notional_usd")))
                exit_fee_bps = cfg.hl_taker_fee_bps + cfg.cex_taker_fee_bps_for(breached_venue) + cfg.rebalance_drag_bps
                exit_cost = leg_ntl * (exit_fee_bps + 2.0) / 1e4
                tick_costs_usd += exit_cost
                released = _f(trim_pos.get("margin_locked_usd")) - exit_cost
                free_cash = round(free_cash + released, 4)
                entry_cost_acc = _f(trim_pos.get("cum_cost_usd"))
                tot_cost = entry_cost_acc + exit_cost
                trim_pos["cum_cost_usd"] = round(tot_cost, 4)
                gross_cb = _f(trim_pos.get("cum_funding_usd")) + _f(trim_pos.get("cum_basis_mtm_usd"))
                paid_back = gross_cb >= tot_cost
                state["closed_pairs_count"] = int(state.get("closed_pairs_count", 0)) + 1
                if paid_back:
                    state["payback_achieved_count"] = int(state.get("payback_achieved_count", 0)) + 1
                trade_rows.append(
                    {
                        "tick_ms": ts_ms,
                        "observed_at_utc": obs_utc,
                        "action": "CLOSE",
                        "coin": trim_coin,
                        "cex_venue": breached_venue,
                        "execution_tif": "Ioc",
                        "limit_px": None,
                        "exit_hl_limit_px": None,
                        "exit_cex_limit_px": None,
                        "post_only_safe": False,
                        "notional_usd": round(leg_ntl, 2),
                        "cost_usd": round(exit_cost, 4),
                        "entry_fee_usd": round(entry_cost_acc, 4),
                        "exit_fee_usd": round(exit_cost, 4),
                        "round_trip_cost_usd": round(tot_cost, 4),
                        "hours_held": round(_f(trim_pos.get("hours_held")), 2),
                        "final_net_pnl_usd": round(gross_cb - tot_cost, 4),
                        "funding_pnl_usd": round(_f(trim_pos.get("cum_funding_usd")), 4),
                        "basis_pnl_usd": round(_f(trim_pos.get("cum_basis_mtm_usd")), 4),
                        "entry_spread_apr_pct": _f(trim_pos.get("entry_spread_apr_pct")),
                        "ewma_24h_apr_at_entry": _f(trim_pos.get("ewma_24h_apr_at_entry")),
                        "signal_source": str(
                            trim_pos.get("signal_source")
                            or ("ewma_24h_funding" if _f(trim_pos.get("ewma_24h_apr_at_entry")) != 0.0 else "spot_1h_funding")
                        ),
                        "spread_apr_pct": _f(trim_pos.get("live_spread_apr_pct")),
                        "mae_bps": trim_pos.get("mae_bps"),
                        "mfe_bps": trim_pos.get("mfe_bps"),
                        "paid_back": paid_back,
                        "reason": "cex_venue_cap_rebalance",
                    }
                )
                finalize_closed_position_timeline(
                    state_dir,
                    strategy_id="cex_dex_paper",
                    pair=f"{trim_coin}@{breached_venue}" if breached_venue else trim_coin,
                    pos=trim_pos,
                    ts_ms=ts_ms,
                    exit_reason="cex_venue_cap_rebalance",
                    spot_1h_apr=_f(trim_pos.get("live_spread_apr_pct")),
                    ewma_24h_apr=_f(trim_pos.get("ewma_spread_apr_pct")) if trim_pos.get("ewma_spread_apr_pct") is not None else None,
                    cum_funding_usd=_f(trim_pos.get("cum_funding_usd")),
                    cum_fees_usd=tot_cost,
                    net_pnl_usd=round(gross_cb - tot_cost, 4),
                )
                del positions[trim_coin]
                closed_this_tick.add(trim_coin)

        # 4. Update persistence streaks & open new entries respecting <=25% single CEX cap
        ewma_apr_by_key: dict[str, float] = dict(state.get("ewma_apr_by_key") or {})
        warmed_ewma_keys: set[str] = set()
        spread_hist_by_key: dict[str, list[list[float]]] = {
            str(k): [[float(pt_row[0]), float(pt_row[1])] for pt_row in (v or []) if isinstance(pt_row, (list, tuple)) and len(pt_row) >= 2]
            for k, v in (state.get("spread_history_by_key") or {}).items()
        }
        hist_win = max(6, int(cfg.spread_history_window))
        min_hist_spacing_ms = effective_spacing_ms(cfg.min_streak_spacing_hours)
        opened_coins_this_tick: list[str] = []
        if not nav_guard_triggered:
            alpha = max(0.05, min(1.0, float(cfg.ewma_alpha)))
            qual_keys: set[str] = set()
            for r in candidates:
                s_key = f"{r['coin']}@{r['cex_venue']}:{'short_hl' if r['short_hl'] else 'long_hl'}"
                live_r_apr = float(r["spread_apr_pct"])
                if not math.isfinite(live_r_apr):
                    continue
                prev_e = ewma_apr_by_key.get(s_key)
                if prev_e is not None:
                    warmed_ewma_keys.add(s_key)
                ewma_v = live_r_apr if prev_e is None else (alpha * live_r_apr + (1.0 - alpha) * float(prev_e))
                ewma_apr_by_key[s_key] = round(ewma_v, 4)

                s_hist = spread_hist_by_key.setdefault(s_key, [])
                if not s_hist or (ts_ms - int(s_hist[-1][0])) >= max(1, min_hist_spacing_ms):
                    s_hist.append([float(ts_ms), round(live_r_apr, 4)])
                    if len(s_hist) > hist_win:
                        del s_hist[:-hist_win]

                # Advance persistence streaks on live spread >= per-venue entry hurdle so EWMA warm-up and
                # persistence progress in parallel instead of double-locking each other on 20m/1h cadences.
                if live_r_apr >= cfg.entry_apr_pct_for(r["cex_venue"]):
                    qual_keys.add(s_key)
            spread_streaks = update_streak_map(
                spread_streaks,
                qual_keys,
                now_ms=ts_ms,
                min_spacing_hours=cfg.min_streak_spacing_hours,
                decay_step=1 if cfg.use_streak_decay_hysteresis else None,
            )

            cur_eq_pre = round(
                free_cash + sum(_f(p.get("margin_locked_usd")) for p in positions.values()),
                2,
            )
            min_free_cash = cur_eq_pre * cfg.min_cash_buffer_share
            per_cex_locked: dict[str, float] = {v: 0.0 for v in active_cex_venues}
            for p in positions.values():
                pv = str(p.get("cex_venue") or "").strip().lower()
                if pv:
                    per_cex_locked[pv] = per_cex_locked.get(pv, 0.0) + _f(p.get("cex_margin_usd"))
            stability_cache: dict[str, tuple[float, float] | None] = {}
            tier0_bench_rot = (
                float(cfg.reserve_benchmark_apr_pct)
                if cfg.reserve_benchmark_apr_pct > 0.0
                else (eff_idle_apr_pct if eff_idle_apr_pct > 0.0 else 10.42)
            )

            def _is_underwater_cex_pos(pos_d: dict[str, Any]) -> bool:
                if bool(pos_d.get("split_margin_leg_liquidated")):
                    return False
                if _f(pos_d.get("hours_held"), 0.0) < max(0.0, float(cfg.underwater_rotate_min_hold_hours)):
                    return False
                p_ntl = max(1.0, _f(pos_d.get("leg_notional_usd"), cfg.slot_notional_usd))
                p_apr = _f(pos_d.get("live_spread_apr_pct"), 0.0)
                p_lev = max(_f(pos_d.get("per_leg_leverage"), cfg.per_leg_leverage), 1.0)
                p_margin = max(1.0, _f(pos_d.get("margin_locked_usd"), 2.0 * p_ntl / p_lev))
                p_live_roe = (p_apr * p_ntl) / p_margin
                return bool((p_live_roe - tier0_bench_rot) < 0.0 or p_apr <= tier0_bench_rot)

            def _has_rotatable_cex_slot() -> bool:
                if defer_soft_cex_exit:
                    return False
                for p in positions.values():
                    if p.get("split_margin_leg_liquidated"):
                        continue
                    if bool(p.get("payback_achieved")):
                        return True
                    if cfg.enable_underwater_slot_rotation and _is_underwater_cex_pos(p):
                        return True
                return False

            # Evaluate every candidate inside the loop so 1h/continuous venues (Kraken, Deribit USDC)
            # and post-settlement calendar squeezes are never starved by the 8h CEX settlement clock.
            effective_blacklist = _resolve_canonical_blacklist(cfg, now_ms=ts_ms)
            allow_loop = not exit_only
            for r in (candidates if allow_loop else []):
                if len(positions) >= cfg.max_slots and not _has_rotatable_cex_slot():
                    break
                coin = r["coin"]
                v = r["cex_venue"]
                if coin in positions or coin in closed_this_tick:
                    continue
                coin_upper = str(coin).strip().upper()
                coin_canon = canonicalize_coin(coin_upper).upper()
                pair_tag_upper = f"{coin_upper}@{str(v).strip().upper()}"
                if (
                    coin_upper in effective_blacklist
                    or coin_canon in effective_blacklist
                    or pair_tag_upper in effective_blacklist
                ):
                    cand_short_bl = bool(r["short_hl"])
                    record_gate_rejection(
                        state,
                        ts_ms=ts_ms,
                        symbol=coin,
                        venue=v,
                        apr_pct=float(r["spread_apr_pct"]),
                        reason="blacklisted_pair",
                        detail="blacklisted",
                        direction="short_hl" if cand_short_bl else "long_hl",
                        short_hl=cand_short_bl,
                    )
                    continue
                venue_min_oi = cfg.min_other_oi_usd_for(v)
                if venue_min_oi > 0.0:
                    oth_oi = _f(r.get("other_oi_usd"))
                    if oth_oi > 0.0 and oth_oi < venue_min_oi:
                        cand_short_oi = bool(r["short_hl"])
                        record_gate_rejection(
                            state,
                            ts_ms=ts_ms,
                            symbol=coin,
                            venue=v,
                            apr_pct=float(r["spread_apr_pct"]),
                            reason="min_other_oi_usd",
                            detail=f"min_other_oi_usd:{oth_oi:.0f}<{venue_min_oi:.0f}",
                            direction="short_hl" if cand_short_oi else "long_hl",
                            short_hl=cand_short_oi,
                        )
                        continue
                cand_short_hl = bool(r["short_hl"])
                cand_dir = "short_hl" if cand_short_hl else "long_hl"
                s_key = f"{coin}@{v}:{cand_dir}"
                apr_cand = float(r["spread_apr_pct"])
                venue_entry_apr = cfg.entry_apr_pct_for(v)
                if apr_cand < venue_entry_apr:
                    continue
                ewma_apr = float(ewma_apr_by_key.get(s_key, apr_cand))
                hl_cand_q = hl_map.get(coin)
                hl_oi_usd = float(getattr(hl_cand_q, "oi_usd", 0.0) or 0.0) if hl_cand_q is not None else _f(r.get("hl_oi_usd"))
                oth_oi_usd = _f(r.get("other_oi_usd"))
                pre_mark_basis = (
                    (r["hl_mark_px"] - r["cex_mark_px"]) / r["cex_mark_px"] * 1e4
                    if cand_short_hl
                    else (r["cex_mark_px"] - r["hl_mark_px"]) / r["hl_mark_px"] * 1e4
                )
                fast_track_ok = (
                    cfg.enable_positive_basis_fast_track
                    and apr_cand >= cfg.fast_track_min_live_apr_pct
                    and pre_mark_basis >= cfg.fast_track_min_basis_bps
                    and (hl_oi_usd <= 0.0 or hl_oi_usd >= cfg.fast_track_min_oi_usd)
                    and (oth_oi_usd <= 0.0 or oth_oi_usd >= cfg.fast_track_min_oi_usd)
                )
                persistent_8h_squeeze_used = False
                calendar_squeeze_used = False
                cex_interval_h_cand = _f(r.get("cex_funding_interval_hours"), 8.0)
                next_cex_ms_cand = _int_safe(r.get("cex_next_funding_ms"), 0)
                hrs_to_cex_cand = _hours_to_upcoming_cex_settlement(
                    ts_ms,
                    next_funding_ms=next_cex_ms_cand,
                    interval_hours=cex_interval_h_cand,
                )
                cand_is_hourly_or_continuous = bool(
                    cex_interval_h_cand <= 1.05 or v in ("kraken_futures", "deribit_usdc")
                )
                cand_cex_open_window_ok = (
                    (not cfg.enforce_cex_settlement_clock)
                    or cand_is_hourly_or_continuous
                    or (hrs_to_cex_cand <= 3.75)
                )
                if cfg.require_funding_interval_match_on_squeeze:
                    hl_apr_v = _f(r.get("hl_apr_pct"), _f(r.get("hl_funding_apr_pct")))
                    cex_apr_v = _f(r.get("cex_apr_pct"), _f(r.get("cex_funding_apr_pct")))
                    sq_abs_thresh = abs(float(cfg.squeeze_funding_apr_threshold))
                    check_pos_squeeze = bool(cfg.guard_positive_funding_squeeze or cfg.allow_calendar_normalized_squeeze)
                    is_extreme_squeeze = (
                        min(hl_apr_v, cex_apr_v) <= cfg.squeeze_funding_apr_threshold
                        or (check_pos_squeeze and sq_abs_thresh > 0.0 and max(hl_apr_v, cex_apr_v) >= sq_abs_thresh)
                    )
                    if is_extreme_squeeze:
                        cex_interval_h = cex_interval_h_cand
                        if abs(cex_interval_h - 1.0) > 1e-3:
                            hrs_to_cex_sq = (
                                hrs_to_cex_cand
                                if next_cex_ms_cand > ts_ms
                                else float("inf")
                            )
                            cur_sq_streak = streak_count(spread_streaks.get(s_key))
                            persistent_4h_ok = (
                                cfg.allow_persistent_4h_squeeze
                                and abs(cex_interval_h - 4.0) <= 0.5
                                and cur_sq_streak >= 3
                                and (pre_mark_basis >= 5.0 or hrs_to_cex_sq <= 2.5)
                            )
                            persistent_8h_ok = (
                                cfg.allow_persistent_8h_squeeze
                                and abs(cex_interval_h - 8.0) <= 0.5
                                and cur_sq_streak >= max(1, int(cfg.persistent_8h_squeeze_min_streak))
                                and apr_cand >= float(cfg.persistent_8h_squeeze_min_apr_pct)
                                and pre_mark_basis >= 5.0
                                and hrs_to_cex_sq <= 2.5
                            )
                            # Lever 5: Calendar-normalized tolerance (compare accumulated 4h/8h HL funding vs
                            # projected CEX settlement, require post-CEX-settlement alignment, $2k clip, basis stop guard).
                            hl_window_bps = (hl_apr_v / (cds.HOURS_PER_YEAR * 100.0) * 1e4) * cex_interval_h
                            cex_window_bps = (cex_apr_v / (cds.HOURS_PER_YEAR * 100.0) * 1e4) * cex_interval_h
                            net_window_bps = (hl_window_bps - cex_window_bps) if cand_short_hl else (cex_window_bps - hl_window_bps)
                            eff_hrs_for_align = hrs_to_cex_sq if math.isfinite(hrs_to_cex_sq) else hrs_to_cex_cand
                            elapsed_since_cex_sq = (
                                (cex_interval_h - eff_hrs_for_align)
                                if (math.isfinite(eff_hrs_for_align) and eff_hrs_for_align <= cex_interval_h + 1e-6)
                                else float("inf")
                            )
                            post_cex_aligned = (
                                math.isfinite(elapsed_since_cex_sq)
                                and 0.0 <= elapsed_since_cex_sq <= float(cfg.squeeze_post_cex_align_hours)
                            )
                            calendar_normalized_ok = (
                                cfg.allow_calendar_normalized_squeeze
                                and post_cex_aligned
                                and net_window_bps > 0.0
                                and apr_cand >= cfg.entry_apr_pct
                                and pre_mark_basis >= float(cfg.squeeze_basis_stop_guard_bps)
                            )
                            if persistent_8h_ok and not persistent_4h_ok:
                                persistent_8h_squeeze_used = True
                            if calendar_normalized_ok and not (persistent_4h_ok or persistent_8h_ok):
                                calendar_squeeze_used = True
                            if not (persistent_4h_ok or persistent_8h_ok or calendar_normalized_ok):
                                if not cand_cex_open_window_ok:
                                    continue
                                record_gate_rejection(
                                    state,
                                    ts_ms=ts_ms,
                                    symbol=coin,
                                    venue=v,
                                    apr_pct=apr_cand,
                                    reason="interval_mismatch_squeeze_spread",
                                    detail=f"funding_interval_mismatch_squeeze({cex_interval_h:.0f}h!=1h)",
                                    direction=cand_dir,
                                    short_hl=cand_short_hl,
                                )
                                continue
                if (not cand_cex_open_window_ok) and (not calendar_squeeze_used):
                    continue
                eff_ewma_floor = venue_entry_apr * max(0.5, min(1.0, float(cfg.ewma_entry_gate_ratio)))
                venue_min_persist = cfg.min_persistence_ticks_for(v)
                req_streak = 1 if fast_track_ok else venue_min_persist
                ewma_spot_ratio_failed = bool(
                    cfg.require_ewma_6h_spot_ratio > 0.0
                    and apr_cand > 0.0
                    and ewma_apr < float(cfg.require_ewma_6h_spot_ratio) * apr_cand
                )
                ewma_failed = bool(
                    (cfg.use_ewma_entry_gate and ewma_apr < eff_ewma_floor and not fast_track_ok)
                    or ewma_spot_ratio_failed
                )
                persist_failed = streak_count(spread_streaks.get(s_key)) < req_streak
                basis_prem_failed = False
                hl_prem_bps = 0.0
                if hl_cand_q is not None and hl_cand_q.oracle_px is not None and hl_cand_q.oracle_px > 0:
                    hl_prem_bps = (hl_cand_q.mark_px - hl_cand_q.oracle_px) / hl_cand_q.oracle_px * 1e4
                    if (cand_short_hl and hl_prem_bps < -cfg.premium_contradiction_bps) or (
                        (not cand_short_hl) and hl_prem_bps > cfg.premium_contradiction_bps
                    ):
                        basis_prem_failed = True
                defer_en = False
                defer_en_rsn = ""
                mins_to_cex_cand = hrs_to_cex_cand * 60.0
                if (
                    (not cand_is_hourly_or_continuous)
                    and cfg.cex_entry_blackout_min > 0.0
                    and 0.0 < mins_to_cex_cand <= float(cfg.cex_entry_blackout_min)
                ):
                    defer_en = True
                    defer_en_rsn = f"cex_pre_settle_blackout({mins_to_cex_cand:.1f}m<={cfg.cex_entry_blackout_min:.0f}m)"
                elif cfg.enable_settlement_timing_overlay and hl_cand_q is not None:
                    defer_en, defer_en_rsn = evaluate_settlement_timing_overlay(
                        ts_ms,
                        hl_funding_apr_pct=float(hl_cand_q.funding_apr_pct),
                        is_entry=True,
                        short_hl=cand_short_hl,
                        high_funding_apr_threshold=cfg.settlement_overlay_min_apr_pct,
                    )
                pre_failed: list[str] = []
                if ewma_failed:
                    pre_failed.append("ewma_gate")
                if persist_failed:
                    pre_failed.append("persistence")
                if basis_prem_failed:
                    pre_failed.append("basis_gate")
                if defer_en:
                    pre_failed.append("timing_gate")

                if ewma_failed:
                    ewma_detail = (
                        f"ewma_spot_ratio={ewma_apr / max(apr_cand, 1e-6):.2f}<{cfg.require_ewma_6h_spot_ratio:.2f}"
                        if (ewma_spot_ratio_failed and ewma_apr >= eff_ewma_floor)
                        else f"ewma={ewma_apr:.1f}%<{eff_ewma_floor:.1f}%"
                    )
                    record_gate_rejection(
                        state,
                        ts_ms=ts_ms,
                        symbol=coin,
                        venue=v,
                        apr_pct=apr_cand,
                        reason="ewma_gate",
                        detail=ewma_detail,
                        direction=cand_dir,
                        short_hl=cand_short_hl,
                        failed_gates=pre_failed,
                    )
                    continue
                soft_persistence_starter_used = False
                cand_soft_persist_scale = eff_soft_persist_scale
                starter_roe_floor_pct = 0.0
                if persist_failed:
                    cur_streak_val = streak_count(spread_streaks.get(s_key))
                    is_thin_cex_venue = str(v).strip().lower() not in CEX_VENUES
                    thin_venue_ewma_ok = (
                        (not is_thin_cex_venue)
                        or (not cfg.soft_persistence_require_warmed_ewma_on_thin_venues)
                        or (
                            s_key in warmed_ewma_keys
                            and ewma_apr >= eff_soft_persist_hurdle_mult * venue_entry_apr
                        )
                    )
                    soft_persist_base_ok = (
                        eff_soft_persist_enabled
                        and len(positions) < cfg.max_slots
                        and cur_streak_val >= 1
                        and (not ewma_failed)
                        and (not basis_prem_failed)
                        and (not defer_en)
                        and thin_venue_ewma_ok
                        and apr_cand >= eff_soft_persist_hurdle_mult * venue_entry_apr
                        and ewma_apr > 0.0
                        and ((not cfg.use_ewma_entry_gate) or ewma_apr >= eff_ewma_floor)
                    )
                    if soft_persist_base_ok:
                        starter_roe_floor_pct = _resolve_soft_persistence_tier0_roe_floor_pct(
                            eff_idle_apr_pct, state_dir.parent
                        )
                        starter_eff_spread_pre = min(apr_cand, ewma_apr) if ewma_apr > 0.0 else apr_cand
                        starter_locked_roe_pre = starter_eff_spread_pre * (max(float(cfg.per_leg_leverage), 1.0) / 2.0)
                        if starter_locked_roe_pre >= starter_roe_floor_pct:
                            soft_persistence_starter_used = True
                            if is_thin_cex_venue:
                                thin_scale = max(
                                    0.05,
                                    min(1.0, float(cfg.soft_persistence_thin_venue_starter_scale)),
                                )
                                cand_soft_persist_scale = min(eff_soft_persist_scale, thin_scale)
                        else:
                            record_gate_rejection(
                                state,
                                ts_ms=ts_ms,
                                symbol=coin,
                                venue=v,
                                apr_pct=starter_locked_roe_pre,
                                reason="roe_hurdle",
                                detail=f"soft_persistence_below_tier0_roe({starter_locked_roe_pre:.2f}%<{starter_roe_floor_pct:.2f}%)",
                                direction=cand_dir,
                                short_hl=cand_short_hl,
                                failed_gates=[*pre_failed, "roe_hurdle"],
                            )
                            continue
                    else:
                        persist_detail = (
                            f"soft_persistence_thin_venue_unwarmed_ewma({v})"
                            if (
                                eff_soft_persist_enabled
                                and is_thin_cex_venue
                                and cfg.soft_persistence_require_warmed_ewma_on_thin_venues
                                and not thin_venue_ewma_ok
                            )
                            else f"streak={cur_streak_val}<{req_streak}"
                        )
                        record_gate_rejection(
                            state,
                            ts_ms=ts_ms,
                            symbol=coin,
                            venue=v,
                            apr_pct=apr_cand,
                            reason="persistence",
                            detail=persist_detail,
                            direction=cand_dir,
                            short_hl=cand_short_hl,
                            failed_gates=pre_failed,
                        )
                        continue
                if basis_prem_failed:
                    record_gate_rejection(
                        state,
                        ts_ms=ts_ms,
                        symbol=coin,
                        venue=v,
                        apr_pct=apr_cand,
                        reason="basis_gate",
                        detail=f"prem={hl_prem_bps:.1f}bps",
                        direction=cand_dir,
                        short_hl=cand_short_hl,
                        failed_gates=pre_failed,
                    )
                    continue
                if defer_en:
                    record_gate_rejection(
                        state,
                        ts_ms=ts_ms,
                        symbol=coin,
                        venue=v,
                        apr_pct=apr_cand,
                        reason="timing_gate",
                        detail=defer_en_rsn,
                        direction=cand_dir,
                        short_hl=cand_short_hl,
                        failed_gates=pre_failed,
                    )
                    continue

                need_switch = len(positions) >= cfg.max_slots
                try:
                    raw_hl_book = get_book("hyperliquid", coin)
                    raw_cex_book = get_book(v, r["cex_raw_symbol"], coin)
                except Exception:
                    continue
                hb, ha = _split_raw_l2_book(raw_hl_book)
                cb, ca = _split_raw_l2_book(raw_cex_book)
                cb, ca = _norm_cex_book(v, cb, ca)
                eff_cex_book_alo = (cb, ca) if (cb or ca) else raw_cex_book
                max_entry_clip_usd = (
                    min(cfg.slot_notional_usd, cfg.child_clip_usd)
                    if (cfg.child_clip_usd > 0.0 and not cfg.enable_concave_child_slicing)
                    else cfg.slot_notional_usd
                )
                if persistent_8h_squeeze_used:
                    scaled_8h = round(max_entry_clip_usd * max(0.1, min(1.0, float(cfg.persistent_8h_squeeze_slot_scale))), 2)
                    max_entry_clip_usd = (
                        max(cfg.min_adaptive_clip_usd, scaled_8h)
                        if max_entry_clip_usd >= cfg.min_adaptive_clip_usd
                        else scaled_8h
                    )
                if calendar_squeeze_used and cfg.squeeze_mismatch_clip_usd > 0.0:
                    max_entry_clip_usd = min(max_entry_clip_usd, float(cfg.squeeze_mismatch_clip_usd))
                if soft_persistence_starter_used:
                    starter_notional = round(cfg.slot_notional_usd * cand_soft_persist_scale, 2)
                    max_entry_clip_usd = min(max_entry_clip_usd, starter_notional)
                eff_min_adaptive_clip = (
                    min(cfg.min_adaptive_clip_usd, max_entry_clip_usd)
                    if soft_persistence_starter_used
                    else cfg.min_adaptive_clip_usd
                )
                # Enforce per-leg OI sizing cap across ALL execution paths (normal L2, concave, adaptive, maker-first, dual-maker, dynamic).
                if cfg.max_leg_oi_share > 0.0:
                    oi_caps = [
                        x * float(cfg.max_leg_oi_share)
                        for x in (hl_oi_usd, oth_oi_usd)
                        if math.isfinite(x) and x > 0.0
                    ]
                    if oi_caps:
                        oi_cap_usd = round(min(oi_caps), 2)
                        min_oi_clip = min(eff_min_adaptive_clip, max_entry_clip_usd)
                        if oi_cap_usd < min_oi_clip or oi_cap_usd <= 0.0:
                            record_gate_rejection(
                                state,
                                ts_ms=ts_ms,
                                symbol=coin,
                                venue=v,
                                apr_pct=apr_cand,
                                reason="l2_gate",
                                detail=f"oi_cap=${oi_cap_usd:.0f}<min=${min_oi_clip:.0f}",
                                direction=cand_dir,
                                short_hl=cand_short_hl,
                                failed_gates=["l2_gate"],
                            )
                            continue
                        max_entry_clip_usd = min(max_entry_clip_usd, oi_cap_usd)
                eff_clip_usd = max_entry_clip_usd
                concave_slice_count = 1
                concave_child_clip_usd = (
                    min(eff_clip_usd, cfg.child_clip_usd)
                    if (cfg.enable_concave_child_slicing and cfg.child_clip_usd > 0.0)
                    else eff_clip_usd
                )
                if cfg.enable_concave_child_slicing and concave_child_clip_usd > 0.0 and eff_clip_usd > concave_child_clip_usd:
                    concave_slice_count = max(1, int(math.ceil(eff_clip_usd / concave_child_clip_usd)))
                concave_exec_sec = 0.0
                maker_first_leg = ""
                exec_basis, l2_slip, full_ok = cds.compute_executable_cross_dex_entry_bps(
                    hb, ha, cb, ca, short_hl=bool(r["short_hl"]), clip_usd=eff_clip_usd
                )

                # Concave-impact child slicing runs BEFORE adaptive downsizing so full slot_notional_usd
                # (e.g. $8k split into 4 x $2k child clips) can deploy on medium-depth books instead of
                # being prematurely shrunk down to a single $2k clip.
                if (
                    cfg.enable_concave_child_slicing
                    and (
                        l2_slip is None
                        or exec_basis is None
                        or (not full_ok)
                        or (not math.isfinite(l2_slip))
                        or (not math.isfinite(exec_basis))
                        or l2_slip > cfg.max_l2_slip_bps
                    )
                ):
                    hl_d5 = compute_top5_book_depth_usd(hb if bool(r["short_hl"]) else ha)
                    cex_d5 = compute_top5_book_depth_usd(ca if bool(r["short_hl"]) else cb)
                    min_d5 = min(hl_d5, cex_d5)
                    if min_d5 > 0.0:
                        sl_plan = plan_concave_child_slices(
                            max_entry_clip_usd,
                            min_d5,
                            eta=cfg.concave_impact_eta,
                            replenishment_half_life_sec=cfg.replenishment_half_life_sec,
                            max_exec_sec=cfg.max_slice_exec_sec,
                            min_slice_usd=min(cfg.min_adaptive_clip_usd, 500.0),
                            max_slice_impact_bps=cfg.max_l2_slip_bps,
                        )
                        if (
                            sl_plan.feasible
                            and (
                                sl_plan.num_slices > 1
                                or (cfg.child_clip_usd > 0.0 and cfg.child_clip_usd < max_entry_clip_usd)
                            )
                            and sl_plan.total_exec_sec <= cfg.max_slice_exec_sec + 1e-6
                        ):
                            planned_child = (
                                min(float(sl_plan.child_clip_usd), float(cfg.child_clip_usd))
                                if cfg.child_clip_usd > 0.0
                                else float(sl_plan.child_clip_usd)
                            )
                            planned_n = max(int(sl_plan.num_slices), int(math.ceil(max_entry_clip_usd / max(planned_child, 1.0))))
                            interval_s_eff = float(sl_plan.interval_sec) if float(sl_plan.interval_sec) > 0.0 else max(1.0, 2.0 * float(cfg.replenishment_half_life_sec))
                            max_n_fit = max(1, int(math.floor(float(cfg.max_slice_exec_sec) / interval_s_eff)) + 1)
                            if planned_n > max_n_fit:
                                planned_n = max_n_fit
                                planned_target = round(min(max_entry_clip_usd, planned_child * planned_n), 2)
                            else:
                                planned_target = round(max_entry_clip_usd, 2)
                            planned_exec_s = round((planned_n - 1) * interval_s_eff, 1)
                            sc_exec, sc_slip, sc_ok = cds.compute_executable_cross_dex_entry_bps(
                                hb, ha, cb, ca, short_hl=bool(r["short_hl"]), clip_usd=planned_child
                            )
                            if (
                                sc_ok
                                and sc_slip is not None
                                and sc_exec is not None
                                and math.isfinite(sc_slip)
                                and math.isfinite(sc_exec)
                                and sc_slip <= cfg.max_l2_slip_bps
                                and planned_target >= eff_min_adaptive_clip
                            ):
                                eff_clip_usd = planned_target
                                exec_basis = sc_exec
                                l2_slip = round(max(float(sc_slip), float(sl_plan.concave_impact_bps)), 4)
                                full_ok = True
                                concave_slice_count = int(planned_n)
                                concave_child_clip_usd = round(planned_child, 2)
                                concave_exec_sec = planned_exec_s

                if (
                    l2_slip is None
                    or exec_basis is None
                    or (not full_ok)
                    or (not math.isfinite(l2_slip))
                    or (not math.isfinite(exec_basis))
                    or l2_slip > cfg.max_l2_slip_bps
                ) and cfg.enable_adaptive_clip_sizing:
                    seen_clips: set[float] = set()
                    adaptive_cands = [
                        max(eff_min_adaptive_clip, round(max_entry_clip_usd * scale, 2))
                        for scale in (0.75, 0.50, 0.35, 0.25)
                    ] + [2_500.0, 2_000.0, 1_500.0]
                    for cand_clip in adaptive_cands:
                        cand_clip = max(eff_min_adaptive_clip, min(max_entry_clip_usd, cand_clip))
                        if cand_clip > max_entry_clip_usd or cand_clip in seen_clips:
                            continue
                        seen_clips.add(cand_clip)
                        cand_exec, cand_slip, cand_ok = cds.compute_executable_cross_dex_entry_bps(
                            hb, ha, cb, ca, short_hl=bool(r["short_hl"]), clip_usd=cand_clip
                        )
                        if (
                            cand_ok
                            and cand_slip is not None
                            and cand_exec is not None
                            and math.isfinite(cand_slip)
                            and math.isfinite(cand_exec)
                            and cand_slip <= cfg.max_l2_slip_bps
                        ):
                            eff_clip_usd = cand_clip
                            concave_slice_count = 1
                            concave_child_clip_usd = cand_clip
                            exec_basis, l2_slip, full_ok = cand_exec, cand_slip, cand_ok
                            break

                # Maker ALO first leg on Hyperliquid + immediate CEX market hedge at TWAP child clip:
                # Active whenever CEX is market-hedged (not cex_alo_active) OR dual-leg L2 depth check fails.
                # When HL is passive post-only ALO (0 bps taker sweep + maker_subslot_lvr_bps),
                # L2 sweep slippage & CEX taker fee apply on the market-hedged CEX leg!
                if (
                    cfg.enable_maker_first_legging
                    and cfg.hl_alo_active
                    and hb
                    and ha
                    and cb
                    and ca
                    and (
                        (not cfg.cex_alo_active)
                        or l2_slip is None
                        or exec_basis is None
                        or (not full_ok)
                        or (not math.isfinite(l2_slip))
                        or (not math.isfinite(exec_basis))
                        or l2_slip > cfg.max_l2_slip_bps
                    )
                ):
                    def _safe_bbo_cx(bids_l: Any, asks_l: Any) -> tuple[float, float] | None:
                        if not isinstance(bids_l, (list, tuple)) or not isinstance(asks_l, (list, tuple)) or not bids_l or not asks_l:
                            return None
                        b0, a0 = bids_l[0], asks_l[0]
                        if not isinstance(b0, (list, tuple)) or not isinstance(a0, (list, tuple)) or len(b0) < 2 or len(a0) < 2:
                            return None
                        bp_v, ap_v = _opt_f(b0[0]), _opt_f(a0[0])
                        if bp_v is None or ap_v is None or bp_v <= 0.0 or ap_v <= 0.0 or bp_v > ap_v:
                            return None
                        return bp_v, ap_v

                    hl_bbo = _safe_bbo_cx(hb, ha)
                    cex_bbo = _safe_bbo_cx(cb, ca)
                    cex_mid = 0.5 * (cex_bbo[0] + cex_bbo[1]) if cex_bbo is not None else 0.0
                    hl_passive = (hl_bbo[1] if bool(r["short_hl"]) else hl_bbo[0]) if hl_bbo is not None else 0.0
                    if cex_mid > 0.0 and hl_passive > 0.0:
                        mf_clips = [eff_clip_usd]
                        if cfg.enable_adaptive_clip_sizing:
                            for sc in (0.75, 0.50, 0.35, 0.25):
                                c_cl = max(eff_min_adaptive_clip, round(max_entry_clip_usd * sc, 2))
                                if c_cl <= max_entry_clip_usd and c_cl not in mf_clips:
                                    mf_clips.append(c_cl)
                        for mf_clip in mf_clips:
                            if bool(r["short_hl"]):
                                cex_exec, cex_filled = cds.compute_book_vwap(ca, mf_clip)
                                if cex_exec is not None and cex_filled >= mf_clip * 0.98:
                                    cex_slip = max(0.0, (cex_exec - cex_mid) / cex_mid * 1e4)
                                    if cex_slip + max(0.0, float(cfg.maker_subslot_lvr_bps)) <= cfg.max_l2_slip_bps:
                                        # Scale maker-first child clips up to maker_first_max_slices (bounded by OI-capped max_entry_clip_usd)
                                        cap_total_mf = max_entry_clip_usd
                                        n_mf = max(1, min(int(cfg.maker_first_max_slices), int(math.floor(cap_total_mf / max(mf_clip, 1.0)))))
                                        eff_clip_usd = round(min(cap_total_mf, mf_clip * n_mf), 2)
                                        concave_slice_count = n_mf
                                        concave_child_clip_usd = mf_clip
                                        exec_basis = round((hl_passive - cex_exec) / cex_exec * 1e4, 4)
                                        l2_slip = round(cex_slip, 4)
                                        full_ok = True
                                        maker_first_leg = "hyperliquid"
                                        break
                            else:
                                cex_exec, cex_filled = cds.compute_book_vwap(cb, mf_clip)
                                if cex_exec is not None and cex_filled >= mf_clip * 0.98:
                                    cex_slip = max(0.0, (cex_mid - cex_exec) / cex_mid * 1e4)
                                    if cex_slip + max(0.0, float(cfg.maker_subslot_lvr_bps)) <= cfg.max_l2_slip_bps:
                                        cap_total_mf = max_entry_clip_usd
                                        n_mf = max(1, min(int(cfg.maker_first_max_slices), int(math.floor(cap_total_mf / max(mf_clip, 1.0)))))
                                        eff_clip_usd = round(min(cap_total_mf, mf_clip * n_mf), 2)
                                        concave_slice_count = n_mf
                                        concave_child_clip_usd = mf_clip
                                        exec_basis = round((cex_exec - hl_passive) / hl_passive * 1e4, 4)
                                        l2_slip = round(cex_slip, 4)
                                        full_ok = True
                                        maker_first_leg = "hyperliquid"
                                        break

                # Initialize effective slippage cap BEFORE the Dual-Maker ALO gate so passing it retains the relaxed cap.
                eff_l2_slip_cap = cfg.max_l2_slip_bps

                # Separate Dual-Maker ALO L2 gate (decoupled from 4 bps taker sweep cap):
                # When both legs execute passively via ALO, verify ToB spread <= 12 bps and 25 bps depth >= 3x child clip.
                if (
                    cfg.hl_alo_active
                    and cfg.cex_alo_active
                    and hb
                    and ha
                    and cb
                    and ca
                    and (
                        l2_slip is None
                        or exec_basis is None
                        or (not full_ok)
                        or (not math.isfinite(l2_slip))
                        or (not math.isfinite(exec_basis))
                        or l2_slip > cfg.max_l2_slip_bps
                    )
                ):
                    def _alo_book_metrics(bids_l: Any, asks_l: Any) -> tuple[float, float, float, float] | None:
                        if not bids_l or not asks_l:
                            return None
                        bp0, ap0 = _opt_f(bids_l[0][0]), _opt_f(asks_l[0][0])
                        if bp0 is None or ap0 is None or bp0 <= 0.0 or ap0 <= 0.0 or bp0 > ap0:
                            return None
                        mid0 = 0.5 * (bp0 + ap0)
                        tob0 = (ap0 - bp0) / mid0 * 1e4
                        d25_b = sum(
                            float(lv[0]) * float(lv[1])
                            for lv in bids_l
                            if len(lv) >= 2 and float(lv[0]) >= mid0 * (1.0 - 0.0025) and float(lv[1]) > 0.0
                        )
                        d25_a = sum(
                            float(lv[0]) * float(lv[1])
                            for lv in asks_l
                            if len(lv) >= 2 and float(lv[0]) <= mid0 * (1.0 + 0.0025) and float(lv[1]) > 0.0
                        )
                        return bp0, ap0, tob0, min(d25_b, d25_a)

                    hm_alo = _alo_book_metrics(hb, ha)
                    cm_alo = _alo_book_metrics(cb, ca)
                    child_ref_alo = concave_child_clip_usd if concave_child_clip_usd > 0.0 else min(eff_clip_usd, 2_000.0)
                    if (
                        hm_alo is not None
                        and cm_alo is not None
                        and hm_alo[2] <= float(cfg.maker_alo_max_tob_spread_bps)
                        and cm_alo[2] <= float(cfg.maker_alo_max_tob_spread_bps)
                        and min(hm_alo[3], cm_alo[3]) >= float(cfg.maker_alo_min_depth_25bps_mult) * child_ref_alo
                    ):
                        hl_px_alo = hm_alo[1] if bool(r["short_hl"]) else hm_alo[0]
                        cex_px_alo = cm_alo[0] if bool(r["short_hl"]) else cm_alo[1]
                        exec_basis = round(
                            ((hl_px_alo - cex_px_alo) / cex_px_alo * 1e4)
                            if bool(r["short_hl"])
                            else ((cex_px_alo - hl_px_alo) / hl_px_alo * 1e4),
                            4,
                        )
                        l2_slip = round(0.25 * (hm_alo[2] + cm_alo[2]), 4)
                        full_ok = True
                        eff_l2_slip_cap = max(cfg.max_l2_slip_bps, l2_slip)

                if (
                    cfg.enable_dynamic_slip_payback_gate
                    and (
                        l2_slip is None
                        or exec_basis is None
                        or (not full_ok)
                        or (not math.isfinite(l2_slip))
                        or (not math.isfinite(exec_basis))
                        or l2_slip > eff_l2_slip_cap
                    )
                ):
                    disc_dyn = max(0.0, min(0.9, float(cfg.funding_mean_reversion_discount)))
                    ref_apr_dyn = min(apr_cand, ewma_apr) if cfg.use_ewma_entry_gate else apr_cand
                    hourly_bps_dyn = max(0.0, ref_apr_dyn * (1.0 - disc_dyn)) / (cds.HOURS_PER_YEAR * 100.0) * 1e4
                    clip_scales = (1.0, 0.75, 0.50, 0.35, 0.25) if cfg.enable_adaptive_clip_sizing else (1.0,)
                    if hourly_bps_dyn > 1e-9:
                        for scale in clip_scales:
                            cand_clip = (
                                max_entry_clip_usd
                                if scale >= 1.0
                                else max(eff_min_adaptive_clip, round(max_entry_clip_usd * scale, 2))
                            )
                            if cand_clip > max_entry_clip_usd:
                                continue
                            cand_exec, cand_slip, cand_ok = cds.compute_executable_cross_dex_entry_bps(
                                hb, ha, cb, ca, short_hl=bool(r["short_hl"]), clip_usd=cand_clip
                            )
                            if (
                                not cand_ok
                                or cand_slip is None
                                or cand_exec is None
                                or not math.isfinite(cand_slip)
                                or not math.isfinite(cand_exec)
                                or cand_slip > cfg.max_dynamic_l2_slip_bps
                            ):
                                continue
                            eff_slip_dyn = (
                                (
                                    max(float(cfg.min_dual_alo_legging_slip_bps), 0.35 * float(cand_slip))
                                    if cfg.enable_realistic_alo_execution
                                    else 0.0
                                )
                                if (cfg.hl_alo_active and cfg.cex_alo_active)
                                else (0.5 * float(cand_slip) if cfg.use_alo_maker_active else float(cand_slip))
                            )
                            # Note: cand_exec already subtracts entry cand_slip from book_mid_basis; use pre_mark_basis
                            # here so entry L2 slippage is not double-counted in dynamic round-trip payback!
                            adv_basis_dyn = min(0.0, float(pre_mark_basis))
                            rt_bps_dyn = max(
                                1.0,
                                2.0 * cfg.one_way_total_bps + 2.0 * eff_slip_dyn - max(-50.0, adv_basis_dyn),
                            )
                            pb_h_dyn = rt_bps_dyn / hourly_bps_dyn
                            eff_dyn_pb_cap = (
                                cfg.max_high_slip_payback_hours
                                if cand_slip > 16.0
                                else cfg.max_dynamic_slip_payback_hours
                            )
                            if pb_h_dyn <= eff_dyn_pb_cap:
                                eff_clip_usd = cand_clip
                                concave_slice_count = 1
                                concave_child_clip_usd = cand_clip
                                concave_exec_sec = 0.0
                                exec_basis, l2_slip, full_ok = cand_exec, cand_slip, cand_ok
                                eff_l2_slip_cap = max(cfg.max_l2_slip_bps, float(cand_slip))
                                break
                use_alo_entry = cfg.use_alo_maker_active
                hl_q_alo_pre: Any = None
                cex_q_alo_pre: Any = None
                if use_alo_entry and (
                    (not full_ok)
                    or l2_slip is None
                    or exec_basis is None
                    or (not math.isfinite(l2_slip))
                    or (not math.isfinite(exec_basis))
                ):
                    if cfg.hl_alo_active:
                        alo_clip_usd = min(eff_clip_usd, cfg.child_clip_usd) if cfg.child_clip_usd > 0.0 else eff_clip_usd
                        hl_q_alo_pre = compute_passive_execution_quote(
                            coin,
                            "sell" if bool(r["short_hl"]) else "buy",
                            l2_book=raw_hl_book,
                            mid_px=r["hl_mark_px"],
                            notional_usd=alo_clip_usd,
                            max_inventory_usd=max(alo_clip_usd, 10_000.0),
                            maker_fee_bps=cfg.hl_maker_fee_bps,
                            urgency=cfg.passive_urgency,
                            horizon_sec=cfg.passive_horizon_sec,
                            reduce_only=False,
                            now_ms=ts_ms,
                        )
                        if (not hl_q_alo_pre.post_only_safe) or hl_q_alo_pre.halt_reason is not None:
                            record_gate_rejection(state, ts_ms=ts_ms, symbol=coin, venue=v, apr_pct=apr_cand, reason="alo_safety", detail=f"hl={hl_q_alo_pre.post_only_safe}/{hl_q_alo_pre.halt_reason}", direction=cand_dir, short_hl=cand_short_hl)
                            continue
                    if cfg.cex_alo_active and maker_first_leg != "hyperliquid":
                        alo_clip_usd = min(eff_clip_usd, cfg.child_clip_usd) if cfg.child_clip_usd > 0.0 else eff_clip_usd
                        cex_q_alo_pre = compute_passive_execution_quote(
                            coin,
                            "buy" if bool(r["short_hl"]) else "sell",
                            l2_book=eff_cex_book_alo,
                            mid_px=r["cex_mark_px"],
                            notional_usd=alo_clip_usd,
                            max_inventory_usd=max(alo_clip_usd, 10_000.0),
                            maker_fee_bps=cfg.cex_maker_fee_bps,
                            urgency=cfg.passive_urgency,
                            horizon_sec=cfg.passive_horizon_sec,
                            reduce_only=False,
                            now_ms=ts_ms,
                        )
                        if (not cex_q_alo_pre.post_only_safe) or cex_q_alo_pre.halt_reason is not None:
                            record_gate_rejection(state, ts_ms=ts_ms, symbol=coin, venue=v, apr_pct=apr_cand, reason="alo_safety", detail=f"cex={cex_q_alo_pre.post_only_safe}/{cex_q_alo_pre.halt_reason}", direction=cand_dir, short_hl=cand_short_hl)
                            continue
                book_mid_basis = cds.compute_book_mid_basis_bps(hb, ha, cb, ca, short_hl=bool(r["short_hl"]))
                mark_basis = (
                    (r["hl_mark_px"] - r["cex_mark_px"]) / r["cex_mark_px"] * 1e4
                    if r["short_hl"]
                    else (r["cex_mark_px"] - r["hl_mark_px"]) / r["hl_mark_px"] * 1e4
                )
                if (
                    l2_slip is None
                    or exec_basis is None
                    or (not full_ok)
                    or (not math.isfinite(l2_slip))
                    or (not math.isfinite(exec_basis))
                    or l2_slip > eff_l2_slip_cap
                ):
                    record_gate_rejection(
                        state,
                        ts_ms=ts_ms,
                        symbol=coin,
                        venue=v,
                        apr_pct=apr_cand,
                        reason="l2_slippage",
                        detail=f"l2_slip={l2_slip}",
                        direction=cand_dir,
                        short_hl=cand_short_hl,
                        l2_slip_bps=l2_slip if (l2_slip is not None and math.isfinite(l2_slip)) else None,
                        exec_basis_bps=exec_basis if (exec_basis is not None and math.isfinite(exec_basis)) else None,
                    )
                    continue
                if exec_basis < cfg.max_adverse_exec_basis_bps:
                    record_gate_rejection(
                        state,
                        ts_ms=ts_ms,
                        symbol=coin,
                        venue=v,
                        apr_pct=apr_cand,
                        reason="basis_gate",
                        detail=f"exec_basis={exec_basis:.2f}bps<floor={cfg.max_adverse_exec_basis_bps:.2f}bps",
                        direction=cand_dir,
                        short_hl=cand_short_hl,
                        l2_slip_bps=l2_slip,
                        exec_basis_bps=exec_basis,
                    )
                    continue
                if (
                    soft_persistence_starter_used
                    and exec_basis < float(cfg.soft_persistence_min_exec_basis_bps)
                ):
                    record_gate_rejection(
                        state,
                        ts_ms=ts_ms,
                        symbol=coin,
                        venue=v,
                        apr_pct=apr_cand,
                        reason="basis_gate",
                        detail=f"soft_persistence_exec_basis={exec_basis:.2f}bps<{cfg.soft_persistence_min_exec_basis_bps:.2f}bps",
                        direction=cand_dir,
                        short_hl=cand_short_hl,
                        l2_slip_bps=l2_slip,
                        exec_basis_bps=exec_basis,
                    )
                    continue
                if exec_basis < cfg.min_exec_basis_bps:
                    eff_one_way_fee_bps_bg = (
                        (
                            cfg.hl_maker_fee_bps
                            + max(0.0, float(cfg.maker_subslot_lvr_bps))
                            + cfg.cex_taker_fee_bps_for(v)
                            + cfg.rebalance_drag_bps
                        )
                        if maker_first_leg == "hyperliquid"
                        else cfg.one_way_total_bps_for(v)
                    )
                    rt_fee_bps_bg = 2.0 * eff_one_way_fee_bps_bg
                    cur_streak_bg = streak_count(spread_streaks.get(s_key))
                    eff_max_pb_bg = (
                        float(cfg.max_payback_hours)
                        if cfg.max_payback_hours is not None
                        else (
                            float(cfg.max_payback_hours_taker)
                            if maker_first_leg == "hyperliquid"
                            else cfg.eff_max_payback_hours
                        )
                    )
                    if (
                        cfg.max_payback_hours is None
                        and eff_max_pb_bg > 0.0
                        and cur_streak_bg >= 2
                        and (not soft_persistence_starter_used)
                        and float(cfg.streak_relaxed_max_payback_hours) > eff_max_pb_bg
                    ):
                        eff_max_pb_bg = float(cfg.streak_relaxed_max_payback_hours)
                    basis_pb_ok = False
                    total_pb_h_bg = float("inf")
                    disc_bg = max(0.0, min(0.9, float(cfg.funding_mean_reversion_discount)))
                    eff_ewma_apr_bg = ewma_apr * (1.0 - disc_bg)
                    if eff_ewma_apr_bg > 0.0 and eff_max_pb_bg > 0.0:
                        total_pb_h_bg = (rt_fee_bps_bg + max(0.0, -float(exec_basis))) / (eff_ewma_apr_bg / 87.6)
                        basis_pb_ok = total_pb_h_bg <= eff_max_pb_bg
                    if not basis_pb_ok:
                        record_gate_rejection(
                            state,
                            ts_ms=ts_ms,
                            symbol=coin,
                            venue=v,
                            apr_pct=apr_cand,
                            reason="basis_gate",
                            detail=f"exec_basis={exec_basis:.2f}bps,pb={total_pb_h_bg:.1f}h>{eff_max_pb_bg:.1f}h",
                            direction=cand_dir,
                            short_hl=cand_short_hl,
                            l2_slip_bps=l2_slip,
                            exec_basis_bps=exec_basis,
                        )
                        continue
                if fast_track_ok:
                    credited_ft = cds.credited_entry_basis_bps(exec_basis, mark_basis)
                    if credited_ft is None or credited_ft < cfg.fast_track_min_basis_bps:
                        record_gate_rejection(
                            state,
                            ts_ms=ts_ms,
                            symbol=coin,
                            venue=v,
                            apr_pct=apr_cand,
                            reason="ewma_gate",
                            detail=f"fast_track_credited_basis={credited_ft}<{cfg.fast_track_min_basis_bps}",
                            direction=cand_dir,
                            short_hl=cand_short_hl,
                            l2_slip_bps=l2_slip,
                            exec_basis_bps=exec_basis,
                        )
                        continue
                eff_max_bm_div = float(cfg.max_book_mark_divergence_bps)
                if cfg.enable_adaptive_book_mark_div:
                    ref_apr_bm = min(apr_cand, ewma_apr) if (cfg.use_ewma_entry_gate and not fast_track_ok) else apr_cand
                    exp_24h_carry_bps = max(0.0, ref_apr_bm) / 365.0 * 100.0
                    eff_max_bm_div = min(
                        max(eff_max_bm_div, float(cfg.max_adaptive_book_mark_div_bps)),
                        max(eff_max_bm_div, 0.25 * exp_24h_carry_bps),
                    )
                bm_div_bps = abs((book_mid_basis or 0.0) - mark_basis)
                if (
                    book_mid_basis is None
                    or (not math.isfinite(book_mid_basis))
                    or bm_div_bps > eff_max_bm_div
                ):
                    record_gate_rejection(state, ts_ms=ts_ms, symbol=coin, venue=v, apr_pct=apr_cand, reason="book_mark_div", detail=f"div={bm_div_bps:.1f}bps>{eff_max_bm_div:.1f}bps", direction=cand_dir, short_hl=cand_short_hl)
                    continue
                extra_bm_div_cost_bps = max(0.0, bm_div_bps - float(cfg.max_book_mark_divergence_bps)) if cfg.enable_adaptive_book_mark_div else 0.0

                leg_margin = eff_clip_usd / max(cfg.per_leg_leverage, 1.0)
                pair_margin = 2.0 * leg_margin
                cur_streak_cand = streak_count(spread_streaks.get(s_key))
                cand_streak_confirmed = cur_streak_cand >= 2 and (not soft_persistence_starter_used)
                if (
                    (not need_switch)
                    and (not defer_soft_cex_exit)
                    and cfg.enable_underwater_slot_rotation
                    and cand_streak_confirmed
                    and (free_cash - pair_margin < min_free_cash)
                    and any(_is_underwater_cex_pos(p) for p in positions.values())
                ):
                    need_switch = True
                if not need_switch:
                    if free_cash - pair_margin < min_free_cash:
                        record_gate_rejection(state, ts_ms=ts_ms, symbol=coin, venue=v, apr_pct=apr_cand, reason="margin_cap", detail="free_cash_low", direction=cand_dir, short_hl=cand_short_hl)
                        continue
                    cur_eq_live = free_cash + sum(_f(p.get("margin_locked_usd")) for p in positions.values())
                    if per_cex_locked.get(v, 0.0) + leg_margin > cur_eq_live * cfg.max_venue_share_for(v) * 0.995:
                        record_gate_rejection(state, ts_ms=ts_ms, symbol=coin, venue=v, apr_pct=apr_cand, reason="margin_cap", detail=f"venue_cap:{v}", direction=cand_dir, short_hl=cand_short_hl)
                        continue

                entry_tif = "Alo" if use_alo_entry else "Ioc"
                entry_hl_limit_px: float | None = None
                entry_cex_limit_px: float | None = None
                entry_alo_post_only_safe = False
                entry_alo_fill_prob: float | None = None
                if use_alo_entry:
                    safe_entry_flags: list[bool] = []
                    fill_probs: list[float] = []
                    alo_clip_usd = min(
                        eff_clip_usd,
                        concave_child_clip_usd,
                        cfg.child_clip_usd if cfg.child_clip_usd > 0.0 else eff_clip_usd,
                    )
                    if cfg.hl_alo_active:
                        hl_q_alo = hl_q_alo_pre or compute_passive_execution_quote(
                            coin,
                            "sell" if bool(r["short_hl"]) else "buy",
                            l2_book=raw_hl_book,
                            mid_px=r["hl_mark_px"],
                            notional_usd=alo_clip_usd,
                            max_inventory_usd=max(eff_clip_usd, 10_000.0),
                            maker_fee_bps=cfg.hl_maker_fee_bps,
                            urgency=cfg.passive_urgency,
                            horizon_sec=cfg.passive_horizon_sec,
                            reduce_only=False,
                            now_ms=ts_ms,
                        )
                        if (not hl_q_alo.post_only_safe) or hl_q_alo.halt_reason is not None:
                            record_gate_rejection(state, ts_ms=ts_ms, symbol=coin, venue=v, apr_pct=apr_cand, reason="alo_safety", detail=f"hl={hl_q_alo.post_only_safe}/{hl_q_alo.halt_reason}", direction=cand_dir, short_hl=cand_short_hl)
                            continue
                        entry_hl_limit_px = hl_q_alo.limit_px
                        safe_entry_flags.append(bool(hl_q_alo.post_only_safe))
                        fill_probs.append(float(hl_q_alo.fill_prob_est))
                    if cfg.cex_alo_active and maker_first_leg != "hyperliquid":
                        cex_q_alo = cex_q_alo_pre or compute_passive_execution_quote(
                            coin,
                            "buy" if bool(r["short_hl"]) else "sell",
                            l2_book=eff_cex_book_alo,
                            mid_px=r["cex_mark_px"],
                            notional_usd=alo_clip_usd,
                            max_inventory_usd=max(eff_clip_usd, 10_000.0),
                            maker_fee_bps=cfg.cex_maker_fee_bps,
                            urgency=cfg.passive_urgency,
                            horizon_sec=cfg.passive_horizon_sec,
                            reduce_only=False,
                            now_ms=ts_ms,
                        )
                        if (not cex_q_alo.post_only_safe) or cex_q_alo.halt_reason is not None:
                            record_gate_rejection(state, ts_ms=ts_ms, symbol=coin, venue=v, apr_pct=apr_cand, reason="alo_safety", detail=f"cex={cex_q_alo.post_only_safe}/{cex_q_alo.halt_reason}", direction=cand_dir, short_hl=cand_short_hl)
                            continue
                        entry_cex_limit_px = cex_q_alo.limit_px
                        safe_entry_flags.append(bool(cex_q_alo.post_only_safe))
                        fill_probs.append(float(cex_q_alo.fill_prob_est))
                    entry_alo_post_only_safe = bool(safe_entry_flags) and all(safe_entry_flags)
                    entry_alo_fill_prob = round(min(fill_probs), 4) if fill_probs else None
                    if maker_first_leg == "hyperliquid":
                        # Passive HL ALO + immediate CEX market hedge: NEVER zero out CEX hedge L2 slip!
                        exec_slip_bps = float(l2_slip)
                    elif cfg.enable_realistic_alo_execution:
                        p_fill_cx = max(0.20, min(0.90, float(entry_alo_fill_prob if entry_alo_fill_prob is not None else 0.65)))
                        base_alo_slip = max(
                            float(cfg.min_dual_alo_legging_slip_bps),
                            float(cfg.maker_subslot_lvr_bps),
                            0.35 * float(l2_slip),
                        )
                        exec_slip_bps = round(base_alo_slip + (1.0 - p_fill_cx) * max(1.0, 0.50 * float(l2_slip)), 4)
                        min_fill_clip = min(eff_clip_usd, max(500.0, float(eff_min_adaptive_clip) * 0.5))
                        eff_clip_usd = round(max(min_fill_clip, eff_clip_usd * p_fill_cx), 2)
                        leg_margin = eff_clip_usd / max(cfg.per_leg_leverage, 1.0)
                        pair_margin = 2.0 * leg_margin
                    else:
                        exec_slip_bps = (
                            0.0
                            if (cfg.hl_alo_active and cfg.cex_alo_active)
                            else 0.5 * float(l2_slip)
                        )
                else:
                    exec_slip_bps = float(l2_slip)

                # When maker_first_leg == "hyperliquid", HL pays Maker ALO + LVR and CEX pays TAKER fee!
                eff_one_way_fee_bps = (
                    (
                        cfg.hl_maker_fee_bps
                        + max(0.0, float(cfg.maker_subslot_lvr_bps))
                        + cfg.cex_taker_fee_bps_for(v)
                        + cfg.rebalance_drag_bps
                    )
                    if maker_first_leg == "hyperliquid"
                    else cfg.one_way_total_bps_for(v)
                )
                both_legs_alo_entry = (cfg.hl_alo_active and cfg.cex_alo_active) and (maker_first_leg != "hyperliquid")

                disc = max(0.0, min(0.9, float(cfg.funding_mean_reversion_discount)))
                if cfg.credit_entry_basis_in_breakeven:
                    rt_cost_bps = 2.0 * eff_one_way_fee_bps + exec_slip_bps + extra_bm_div_cost_bps + (0.0 if both_legs_alo_entry else 2.0)
                    eff_basis_credit = min(
                        max(0.5 * float(exec_basis or 0.0) if (exec_basis or 0.0) > 0 else float(exec_basis or 0.0), -50.0),
                        eff_one_way_fee_bps,
                    )
                    net_rt_bps = max(1.0, rt_cost_bps - eff_basis_credit)
                else:
                    basis_ref_for_be = mark_basis if cfg.enable_dynamic_slip_payback_gate else (exec_basis or 0.0)
                    adverse_basis = min(0.0, float(basis_ref_for_be))
                    net_rt_bps = max(1.0, 2.0 * eff_one_way_fee_bps + 2.0 * exec_slip_bps + extra_bm_div_cost_bps - max(-50.0, adverse_basis))
                eff_spread_apr = max(0.0, float(r["spread_apr_pct"]) * (1.0 - disc))
                hourly_spread_bps = eff_spread_apr / (cds.HOURS_PER_YEAR * 100.0) * 1e4
                est_payback_h = (net_rt_bps / hourly_spread_bps) if hourly_spread_bps > 1e-9 else float("inf")
                eff_max_pb = (
                    float(cfg.max_payback_hours)
                    if cfg.max_payback_hours is not None
                    else (
                        float(cfg.max_payback_hours_taker)
                        if maker_first_leg == "hyperliquid"
                        else cfg.eff_max_payback_hours
                    )
                )
                if (
                    cfg.max_payback_hours is None
                    and eff_max_pb > 0.0
                    and cur_streak_cand >= 2
                    and (not soft_persistence_starter_used)
                    and float(cfg.streak_relaxed_max_payback_hours) > eff_max_pb
                ):
                    eff_max_pb = float(cfg.streak_relaxed_max_payback_hours)
                if eff_max_pb > 0.0 and est_payback_h > eff_max_pb:
                    record_gate_rejection(
                        state,
                        ts_ms=ts_ms,
                        symbol=coin,
                        venue=v,
                        apr_pct=apr_cand,
                        reason="payback_gate",
                        detail=f"payback={est_payback_h:.1f}h>{eff_max_pb:.1f}h",
                        direction=cand_dir,
                        short_hl=cand_short_hl,
                        l2_slip_bps=l2_slip,
                        exec_basis_bps=exec_basis,
                    )
                    continue

                if soft_persistence_starter_used:
                    starter_locked_cap = max(1.0, 2.0 * (eff_clip_usd / max(cfg.per_leg_leverage, 1.0)))
                    starter_eff_spread = min(apr_cand, ewma_apr) if ewma_apr > 0.0 else apr_cand
                    starter_locked_roe_pct = starter_eff_spread * (eff_clip_usd / starter_locked_cap)
                    if starter_roe_floor_pct <= 0.0:
                        starter_roe_floor_pct = _resolve_soft_persistence_tier0_roe_floor_pct(
                            eff_idle_apr_pct, state_dir.parent
                        )
                    starter_net_roe = compute_carry_net_roe_apr(
                        spread_apr_pct=starter_eff_spread,
                        leg_notional_usd=eff_clip_usd,
                        total_locked_capital_usd=starter_locked_cap,
                        rt_cost_bps=net_rt_bps,
                        amort_days=cfg.roe_hurdle_amort_days,
                    )
                    if starter_locked_roe_pct < starter_roe_floor_pct or starter_net_roe < 0.0:
                        below_tier0 = starter_locked_roe_pct < starter_roe_floor_pct
                        record_gate_rejection(
                            state,
                            ts_ms=ts_ms,
                            symbol=coin,
                            venue=v,
                            apr_pct=starter_locked_roe_pct if below_tier0 else apr_cand,
                            reason="roe_hurdle" if below_tier0 else "persistence",
                            detail=(
                                f"soft_persistence_below_tier0_roe({starter_locked_roe_pct:.2f}%<{starter_roe_floor_pct:.2f}%)"
                                if below_tier0
                                else f"soft_persistence_neg_net_carry({starter_net_roe:.2f}%)"
                            ),
                            direction=cand_dir,
                            short_hl=cand_short_hl,
                            l2_slip_bps=l2_slip,
                            exec_basis_bps=exec_basis,
                        )
                        continue

                if cfg.min_roe_excess_over_reserve_apr_pct > 0.0:
                    total_locked_capital_usd = 2.0 * (eff_clip_usd / max(cfg.per_leg_leverage, 1.0))
                    expected_net_roe_apr = compute_carry_net_roe_apr(
                        spread_apr_pct=apr_cand,
                        leg_notional_usd=eff_clip_usd,
                        total_locked_capital_usd=total_locked_capital_usd,
                        rt_cost_bps=net_rt_bps,
                        amort_days=cfg.roe_hurdle_amort_days,
                    )
                    reserve_bench = (
                        float(cfg.reserve_benchmark_apr_pct)
                        if cfg.reserve_benchmark_apr_pct > 0.0
                        else resolve_live_reserve_benchmark_apr(
                            state_dir.parent,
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
                            symbol=coin,
                            venue=v,
                            apr_pct=expected_net_roe_apr,
                            reason="roe_hurdle",
                            detail=f"net_roe={expected_net_roe_apr:.2f}%<hurdle={roe_hurdle_apr:.2f}%",
                            direction=cand_dir,
                            short_hl=cand_short_hl,
                            l2_slip_bps=l2_slip,
                            exec_basis_bps=exec_basis,
                        )
                        continue

                expected_hl_h = estimate_carry_half_life_hours(
                    spread_hist_by_key.get(s_key) or [],
                    spread_apr=apr_cand,
                    ewma_apr=ewma_apr,
                    default_half_life_hours=cfg.default_expected_half_life_hours,
                    explicit_half_life_hours=r.get("expected_half_life_hours"),
                    entry_apr_pct=venue_entry_apr,
                )
                hl_to_be_ratio = expected_hl_h / max(est_payback_h, 1e-6)
                if cfg.min_half_life_to_breakeven_ratio > 0.0 and hl_to_be_ratio < cfg.min_half_life_to_breakeven_ratio and not fast_track_ok:
                    record_gate_rejection(
                        state,
                        ts_ms=ts_ms,
                        symbol=coin,
                        venue=v,
                        apr_pct=apr_cand,
                        reason="half_life_gate",
                        detail=f"hl={expected_hl_h:.1f}h/be={est_payback_h:.1f}h={hl_to_be_ratio:.2f}<{cfg.min_half_life_to_breakeven_ratio:.2f}",
                        direction=cand_dir,
                        short_hl=cand_short_hl,
                        l2_slip_bps=l2_slip,
                        exec_basis_bps=exec_basis,
                    )
                    continue

                if cfg.require_7d_hl_funding_stability:
                    short_hl_flag = bool(r["short_hl"])
                    hl_apr_cur = float(r.get("hl_apr_pct", 0.0))
                    cex_apr_cur = float(r.get("cex_apr_pct", 0.0))
                    other_driven_long_hl = (not short_hl_flag) and cex_apr_cur > 0.0
                    hl_long_tol = max(20.0, 0.35 * cex_apr_cur) if other_driven_long_hl else 5.0
                    if (short_hl_flag and hl_apr_cur < -5.0) or ((not short_hl_flag) and hl_apr_cur > hl_long_tol):
                        record_gate_rejection(state, ts_ms=ts_ms, symbol=coin, venue=v, apr_pct=apr_cand, reason="persistence", detail="7d_stability_cur", direction=cand_dir, short_hl=cand_short_hl)
                        continue
                    can_query_hist = http_client is not None and (
                        hl_quotes is None
                        or getattr(http_client, "_transport", None).__class__.__name__ == "MockTransport"
                    )
                    if can_query_hist:
                        from .hl_spot_perp_arb import fetch_7d_funding_stability

                        assert http_client is not None
                        if coin not in stability_cache:
                            stability_cache[coin] = fetch_7d_funding_stability(http_client, coin, ts_ms)
                        stab = stability_cache[coin]
                        if stab is not None:
                            med_7d, pos_7d = stab
                            same_sign_pct = pos_7d if short_hl_flag else (100.0 - pos_7d)
                            adverse_med_7d = (short_hl_flag and med_7d < -5.0) or ((not short_hl_flag) and med_7d > hl_long_tol)
                            sign_check_fails = (not other_driven_long_hl) and (same_sign_pct < cfg.min_7d_hl_same_sign_share_pct)
                            if sign_check_fails or adverse_med_7d:
                                if (
                                    cfg.enable_24h_regime_shift_persistence_starter
                                    and (not adverse_med_7d)
                                    and streak_count(spread_streaks.get(s_key)) >= 2
                                    and float(ewma_apr) >= max(24.0, float(cfg.entry_apr_pct) * 1.15)
                                ):
                                    eff_clip_usd = round(max(min(eff_clip_usd, 750.0), eff_clip_usd * 0.50), 2)
                                    leg_margin = eff_clip_usd / max(cfg.per_leg_leverage, 1.0)
                                    pair_margin = 2.0 * leg_margin
                                else:
                                    record_gate_rejection(state, ts_ms=ts_ms, symbol=coin, venue=v, apr_pct=apr_cand, reason="persistence", detail="7d_stability_hist", direction=cand_dir, short_hl=cand_short_hl)
                                    continue

                if need_switch:
                    def _in_post_settle_blackout_pos(c_p: dict[str, Any]) -> bool:
                        if cfg.cex_soft_exit_blackout_min <= 0.0:
                            return False
                        iv_h_p = _f(c_p.get("cex_funding_interval_hours"), 8.0)
                        nxt_ms_p = _int_safe(c_p.get("cex_next_funding_ms"), 0)
                        h_to_p = _hours_to_upcoming_cex_settlement(
                            ts_ms, next_funding_ms=nxt_ms_p, interval_hours=iv_h_p
                        )
                        m_since_p = (iv_h_p - h_to_p) * 60.0
                        if m_since_p >= iv_h_p * 60.0 - 1e-6:
                            m_since_p = 0.0
                        return 0.0 <= m_since_p < float(cfg.cex_soft_exit_blackout_min)

                    rotatable_cands: list[tuple[str, dict[str, Any], bool]] = []
                    for c_k, c_p in positions.items():
                        if c_p.get("split_margin_leg_liquidated") or _in_post_settle_blackout_pos(c_p):
                            continue
                        is_uw_slot = bool(cfg.enable_underwater_slot_rotation and _is_underwater_cex_pos(c_p))
                        if bool(c_p.get("payback_achieved")) or (is_uw_slot and cand_streak_confirmed):
                            rotatable_cands.append((c_k, c_p, is_uw_slot))
                    if not rotatable_cands:
                        if len(positions) >= cfg.max_slots and not _has_rotatable_cex_slot():
                            break
                        continue
                    idle_apr_frac_sw = max(0.0, float(eff_idle_apr_pct)) / 100.0

                    def _cex_pos_excess_carry_usd(pos_d: dict[str, Any]) -> float:
                        p_ntl = max(1.0, _f(pos_d.get("leg_notional_usd"), cfg.slot_notional_usd))
                        p_apr = _f(pos_d.get("live_spread_apr_pct"))
                        p_lev = max(_f(pos_d.get("per_leg_leverage"), cfg.per_leg_leverage), 1.0)
                        p_margin = _f(pos_d.get("margin_locked_usd"), 2.0 * p_ntl / p_lev)
                        return p_ntl * (p_apr * (1.0 - disc) / 100.0) - p_margin * idle_apr_frac_sw

                    worst_coin, worst_pos, worst_is_underwater = min(
                        rotatable_cands, key=lambda item: _cex_pos_excess_carry_usd(item[1])
                    )
                    worst_v = str(worst_pos.get("cex_venue") or "")
                    old_leg_ntl = max(1.0, _f(worst_pos.get("leg_notional_usd"), cfg.slot_notional_usd))
                    old_apr = _f(worst_pos.get("live_spread_apr_pct"))
                    new_apr = float(r["spread_apr_pct"])
                    uplift_apr = new_apr - old_apr
                    old_annual_carry_usd = old_leg_ntl * (old_apr * (1.0 - disc) / 100.0)
                    released_margin = max(0.0, _f(worst_pos.get("margin_locked_usd")) - pair_margin)
                    new_annual_carry_usd = eff_clip_usd * (new_apr * (1.0 - disc) / 100.0) + released_margin * (
                        max(0.0, eff_idle_apr_pct) / 100.0
                    )
                    net_annual_uplift_usd = new_annual_carry_usd - old_annual_carry_usd
                    switch_cost_usd = old_leg_ntl * (cfg.one_way_total_bps_for(worst_v) / 1e4) + eff_clip_usd * (
                        (eff_one_way_fee_bps + exec_slip_bps + 2.0) / 1e4
                    )
                    switch_be_h = (
                        (switch_cost_usd / (net_annual_uplift_usd / cds.HOURS_PER_YEAR))
                        if net_annual_uplift_usd > 1e-9
                        else float("inf")
                    )
                    use_underwater_rot = bool(worst_is_underwater and cand_streak_confirmed)
                    if use_underwater_rot:
                        if (
                            uplift_apr <= 0.0
                            or new_apr <= tier0_bench_rot
                            or net_annual_uplift_usd <= 0.0
                            or switch_be_h > cfg.switch_max_payback_hours
                        ):
                            continue
                    elif (
                        (not bool(worst_pos.get("payback_achieved")))
                        or uplift_apr < cfg.switch_uplift_apr_pct
                        or net_annual_uplift_usd <= 0.0
                        or switch_be_h > cfg.switch_max_payback_hours
                    ):
                        continue
                    worst_cex_m = _f(worst_pos.get("cex_margin_usd"))
                    worst_locked_m = _f(worst_pos.get("margin_locked_usd"))
                    est_worst_close_cost = old_leg_ntl * (cfg.one_way_total_bps_for(worst_v) + 2.0) / 1e4
                    proj_free_cash = free_cash + worst_locked_m - est_worst_close_cost
                    proj_eq_live = proj_free_cash + sum(
                        _f(p.get("margin_locked_usd")) for k_p, p in positions.items() if k_p != worst_coin
                    )
                    proj_cex_locked_v = max(
                        0.0,
                        per_cex_locked.get(v, 0.0) - (worst_cex_m if worst_v == v else 0.0),
                    )
                    if (
                        proj_free_cash - pair_margin < min_free_cash
                        or proj_cex_locked_v + leg_margin > proj_eq_live * cfg.max_venue_share_for(v) * 0.995
                    ):
                        record_gate_rejection(
                            state,
                            ts_ms=ts_ms,
                            symbol=coin,
                            venue=v,
                            apr_pct=apr_cand,
                            reason="margin_cap",
                            detail=f"switch_infeasible:{v}",
                            direction=cand_dir,
                            short_hl=cand_short_hl,
                        )
                        continue
                    sw_reason = (
                        f"opportunity_switch(+{uplift_apr:.1f}%->{coin},underwater)"
                        if (use_underwater_rot and not bool(worst_pos.get("payback_achieved")))
                        else f"opportunity_switch(+{uplift_apr:.1f}%->{coin})"
                    )
                    if not _close_cex_position(worst_coin, sw_reason):
                        continue
                    if worst_v in per_cex_locked:
                        per_cex_locked[worst_v] = max(0.0, per_cex_locked[worst_v] - worst_cex_m)
                    cur_eq_live = free_cash + sum(_f(p.get("margin_locked_usd")) for p in positions.values())
                    if (
                        free_cash - pair_margin < min_free_cash
                        or per_cex_locked.get(v, 0.0) + leg_margin > cur_eq_live * cfg.max_venue_share_for(v) * 0.995
                    ):
                        continue

                entry_cost = eff_clip_usd * (eff_one_way_fee_bps + exec_slip_bps) / 1e4
                tick_costs_usd += entry_cost
                free_cash = round(free_cash - pair_margin - entry_cost, 4)
                per_cex_locked[v] = per_cex_locked.get(v, 0.0) + leg_margin
                signal_source = (
                    "spot_1h_funding"
                    if (fast_track_ok or not cfg.use_ewma_entry_gate or s_key not in warmed_ewma_keys)
                    else "ewma_24h_funding"
                )
                positions[coin] = {
                    "coin": coin,
                    "cex_venue": v,
                    "cex_raw_symbol": r["cex_raw_symbol"],
                    "direction": r["direction"],
                    "short_hl": bool(r["short_hl"]),
                    "entry_mode": "soft_persistence_starter" if soft_persistence_starter_used else "standard",
                    "slot_scale": round(cand_soft_persist_scale, 4) if soft_persistence_starter_used else 1.0,
                    "hl_sign": r["hl_sign"],
                    "execution_tif": entry_tif,
                    "limit_px": entry_hl_limit_px if entry_hl_limit_px is not None else entry_cex_limit_px,
                    "entry_hl_limit_px": entry_hl_limit_px,
                    "entry_cex_limit_px": entry_cex_limit_px,
                    "post_only_safe": entry_alo_post_only_safe,
                    "entry_alo_fill_prob": entry_alo_fill_prob,
                    "leg_notional_usd": eff_clip_usd,
                    "hl_notional_usd": eff_clip_usd,
                    "cex_notional_usd": eff_clip_usd,
                    "hl_margin_usd": round(leg_margin, 4),
                    "cex_margin_usd": round(leg_margin, 4),
                    "margin_locked_usd": round(pair_margin, 4),
                    "per_leg_leverage": cfg.per_leg_leverage,
                    "last_hl_px": r["hl_mark_px"],
                    "last_cex_px": r["cex_mark_px"],
                    "cex_px_currency": "usdc",
                    "entry_spread_apr_pct": r["spread_apr_pct"],
                    "live_spread_apr_pct": r["spread_apr_pct"],
                    "ewma_24h_apr_at_entry": round(float(ewma_apr), 4),
                    "ewma_spread_apr_pct": round(float(ewma_apr), 4),
                    "signal_source": signal_source,
                    "entry_l2_slip_bps": round(l2_slip, 2),
                    "entry_exec_slip_bps": round(exec_slip_bps, 4),
                    "concave_slice_count": int(concave_slice_count),
                    "concave_child_clip_usd": round(concave_child_clip_usd, 2),
                    "concave_exec_sec": round(concave_exec_sec, 1),
                    "entry_one_way_fee_bps": round(eff_one_way_fee_bps, 4),
                    "maker_first_leg": maker_first_leg,
                    "entry_exec_basis_bps": round(exec_basis or 0.0, 2),
                    "entry_hl_mark_px": r["hl_mark_px"],
                    "entry_cex_mark_px": r["cex_mark_px"],
                    "entry_signed_spread_bps": (
                        round(_f(r["hl_sign"], -1.0) * (r["hl_mark_px"] - r["cex_mark_px"]) / r["cex_mark_px"] * 1e4, 4)
                        if r["cex_mark_px"] > 0.0
                        else 0.0
                    ),
                    "entry_breakeven_hours": round(est_payback_h, 1),
                    "entry_expected_half_life_hours": round(expected_hl_h, 2),
                    "entry_hl_to_breakeven_ratio": round(hl_to_be_ratio, 3),
                    "interval_mismatch_aligned": bool(calendar_squeeze_used),
                    "basis_stop_guard_bps": (
                        max(
                            float(cfg.squeeze_basis_stop_guard_bps),
                            float(cfg.soft_persistence_basis_stop_guard_bps),
                        )
                        if (
                            calendar_squeeze_used
                            and soft_persistence_starter_used
                            and float(cfg.soft_persistence_basis_stop_guard_bps) < 0.0
                        )
                        else (
                            float(cfg.squeeze_basis_stop_guard_bps)
                            if calendar_squeeze_used
                            else (
                                float(cfg.soft_persistence_basis_stop_guard_bps)
                                if (
                                    soft_persistence_starter_used
                                    and float(cfg.soft_persistence_basis_stop_guard_bps) < 0.0
                                )
                                else None
                            )
                        )
                    ),
                    "cex_funding_interval_hours": round(float(cex_interval_h_cand), 2),
                    "cex_next_funding_ms": int(next_cex_ms_cand),
                    "discrete_settlement_accrual": bool(cfg.use_discrete_settlement_accrual),
                    "last_hl_funding_rate_h": _f(
                        getattr(hl_cand_q, "funding_rate_h", None),
                        _f(r.get("hl_apr_pct")) / (cds.HOURS_PER_YEAR * 100.0),
                    ),
                    "last_cex_funding_rate_h": _f(
                        getattr((cex_maps.get(v) or {}).get(coin), "funding_rate_h", None),
                        _f(r.get("cex_apr_pct")) / (cds.HOURS_PER_YEAR * 100.0),
                    ),
                    "cum_cost_usd": round(entry_cost, 4),
                    "cum_funding_usd": 0.0,
                    "cum_basis_mtm_usd": 0.0,
                    "net_pnl_usd": round(-entry_cost, 4),
                    "hours_held": 0.0,
                    "opened_ms": ts_ms,
                    "last_accrual_ms": ts_ms,
                    "opened_at_utc": obs_utc,
                }
                opened_coins_this_tick.append(coin)
                trade_rows.append(
                    {
                        "tick_ms": ts_ms,
                        "observed_at_utc": obs_utc,
                        "action": "OPEN",
                        "coin": coin,
                        "cex_venue": v,
                        "direction": r["direction"],
                        "short_hl": bool(r["short_hl"]),
                        "entry_mode": "soft_persistence_starter" if soft_persistence_starter_used else "standard",
                        "slot_scale": round(cand_soft_persist_scale, 4) if soft_persistence_starter_used else 1.0,
                        "execution_tif": entry_tif,
                        "limit_px": entry_hl_limit_px if entry_hl_limit_px is not None else entry_cex_limit_px,
                        "entry_hl_limit_px": entry_hl_limit_px,
                        "entry_cex_limit_px": entry_cex_limit_px,
                        "post_only_safe": entry_alo_post_only_safe,
                        "notional_usd": eff_clip_usd,
                        "ewma_24h_apr_at_entry": round(float(ewma_apr), 4),
                        "signal_source": signal_source,
                        "cost_usd": round(entry_cost, 4),
                        "final_net_pnl_usd": round(-entry_cost, 4),
                        "paid_back": False,
                        "reason": f"streak={streak_count(spread_streaks[s_key])}",
                    }
                )

        # 5. Final equity & venue breakdown
        locked_total = sum(_f(p.get("margin_locked_usd")) for p in positions.values())
        raw_final_eq = free_cash + locked_total
        final_equity = round(raw_final_eq, 4) if math.isfinite(raw_final_eq) else round(prev_equity, 4)
        gross_ntl = sum(_f(p.get("hl_notional_usd")) + _f(p.get("cex_notional_usd")) for p in positions.values())
        gross_lev = round(gross_ntl / max(final_equity, 1.0), 3)
        lev_30d_avg, lev_30d_max = _compute_30d_leverage_stats(ticks_path, gross_lev, ts_ms)
        start_cap = float(state.get("starting_capital_usd", cfg.starting_capital_usd))
        ret_pct = round((final_equity / start_cap - 1.0) * 100.0, 4) if start_cap > 0 else 0.0

        state.update(
            {
                "equity_usd": final_equity,
                "share_price": round(final_equity / start_cap, 6) if start_cap > 0 else 1.0,
                "return_pct": ret_pct,
                "cum_funding_usd": round(_f(state.get("cum_funding_usd")) + tick_funding_usd, 4),
                "cum_basis_mtm_usd": round(_f(state.get("cum_basis_mtm_usd")) + tick_basis_mtm_usd, 4),
                "cum_costs_usd": round(_f(state.get("cum_costs_usd")) + tick_costs_usd, 4),
                "last_tick_ms": prev_ms if (nav_guard_triggered or exit_only) else ts_ms,
                "last_risk_check_ms": (prev_risk_ms if nav_guard_triggered else ts_ms) if exit_only else prev_risk_ms,
                "last_clamped_ms": ts_ms if nav_guard_triggered else 0,
                "observed_at_utc": obs_utc,
                "positions": positions,
                "spread_streaks": spread_streaks,
                "ewma_apr_by_key": ewma_apr_by_key,
                "spread_history_by_key": spread_hist_by_key,
                "nav_guard_triggered": nav_guard_triggered,
                "nav_guard_reason": nav_guard_reason,
                "nav_guard_pending_ms": nav_guard_pending if nav_guard_triggered else None,
                "nav_guard_pending_ret_pct": nav_guard_pending_ret if nav_guard_triggered else None,
                "usdt_usdc_fx_rate": round(fx_quote.usdt_per_usdc, 6),
                "fx_peg_deviation_bps": round(fx_quote.peg_deviation_bps, 4),
                "usdt_usdc_fx_is_fallback": bool(fx_quote.is_fallback),
            }
        )
        post_sweep_out = apply_idle_cash_reserve_sweep_to_state(
            state,
            now_ms=ts_ms,
            locked_capital_usd=locked_total,
            equity_usd=final_equity,
            reserve_apr_pct=eff_idle_apr_pct,
            tick_reserve_yield_usd=tick_idle_yield_usd,
            has_open_positions=bool(positions),
            margin_buffer_share=cfg.min_cash_buffer_share,
            prev_swept_usd=prev_swept,
            prev_last_idle_ms=last_idle_ms,
            signal_triggered=bool(opened_coins_this_tick),
            nav_guard_triggered=nav_guard_triggered,
            enabled=True,
        )

        venue_breakdown: dict[str, float] = {}
        hl_margin_sum = sum(_f(p.get("hl_margin_usd")) for p in positions.values())
        if hl_margin_sum > 0:
            venue_breakdown["Hyperliquid"] = round(hl_margin_sum, 2)
        breakdown_venues = tuple(
            dict.fromkeys(
                (
                    *active_cex_venues,
                    *(str(p.get("cex_venue") or "").strip().lower() for p in positions.values() if p.get("cex_venue")),
                )
            )
        )
        for v in breakdown_venues:
            vm = sum(_f(p.get("cex_margin_usd")) for p in positions.values() if str(p.get("cex_venue") or "").lower() == v)
            if vm > 0:
                venue_breakdown[VENUE_DISPLAY.get(v, v.upper())] = round(vm, 2)
        if post_sweep_out["free_cash_usd"] > 0:
            venue_breakdown["Cash / USDC"] = round(post_sweep_out["free_cash_usd"], 2)
        if post_sweep_out["swept_treasury_usd"] > 0:
            venue_breakdown["HyperEVM Lending (Morpho/Felix)"] = round(post_sweep_out["swept_treasury_usd"], 2)

        state["risk_telemetry"] = {
            "gross_leverage": gross_lev,
            "leverage_30d_avg": lev_30d_avg,
            "leverage_30d_max": lev_30d_max,
            "active_pairs": len(positions),
            "venue_breakdown_usd": venue_breakdown,
            "nav_guard_triggered": nav_guard_triggered,
            "usdt_usdc_fx_rate": round(fx_quote.usdt_per_usdc, 6),
            "fx_peg_deviation_bps": round(fx_quote.peg_deviation_bps, 4),
        }

        tick_row = {
            "tick_ms": ts_ms,
            "observed_at_utc": obs_utc,
            "equity_usd": final_equity,
            "return_pct": ret_pct,
            "gross_leverage": gross_lev,
            "gross_notional_usd": round(gross_ntl, 2),
            "active_pairs": len(positions),
            "idle_cash_usd": state["idle_cash_usd"],
            "swept_treasury_usd": state["swept_treasury_usd"],
            "tick_funding_usd": round(tick_funding_usd, 4),
            "tick_basis_mtm_usd": round(tick_basis_mtm_usd, 4),
            "tick_costs_usd": round(tick_costs_usd, 4),
            "tick_reserve_yield_usd": round(tick_idle_yield_usd, 4),
            "tick_idle_yield_usd": round(tick_idle_yield_usd, 4),
            "nav_guard_triggered": nav_guard_triggered,
            "usdt_usdc_fx_rate": round(fx_quote.usdt_per_usdc, 6),
            "fx_peg_deviation_bps": round(fx_quote.peg_deviation_bps, 4),
        }
        from hl_quant.hl_telemetry_diagnostics import stamp_strategy_tick_artifacts

        stamp_strategy_tick_artifacts(state, trade_rows, cfg=cfg, ts_ms=ts_ms, tick_rows=[tick_row])
        _append_parquet(ticks_path, [tick_row])
        _append_parquet(trades_path, trade_rows)
        all_spread_rates = [
            {
                "coin": r["coin"],
                "cex_venue": r["cex_venue"],
                "short_hl": bool(r["short_hl"]),
                "hl_apr_pct": r["hl_apr_pct"],
                "cex_apr_pct": r["cex_apr_pct"],
                "spread_apr_pct": r["spread_apr_pct"],
            }
            for r in candidates[40:]
        ]
        _write_json_atomic(
            snap_path,
            {
                "observed_at_ms": ts_ms,
                "observed_at_utc": obs_utc,
                "usdt_usdc_fx_rate": round(fx_quote.usdt_per_usdc, 6),
                "fx_peg_deviation_bps": round(fx_quote.peg_deviation_bps, 4),
                "usdt_usdc_fx_is_fallback": bool(fx_quote.is_fallback),
                "usdt_usdc_fx_sources": dict(fx_quote.sources),
                "candidates": candidates[:40],
                "all_spread_rates": all_spread_rates,
            },
        )
        _write_json_atomic(state_path, state)
        return {"status": "ok", "state": state, "trades_this_tick": trade_rows}
    finally:
        if own_client and http_client is not None:
            http_client.close()
