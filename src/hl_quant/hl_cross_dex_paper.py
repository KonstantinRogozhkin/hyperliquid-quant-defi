"""Read-only Multi-Venue Cross-DEX Paper Tracker v2: Hyperliquid × Lighter × Extended.

Zero orders placed. Tracks real-time funding spread persistence, L2 VWAP execution cost,
dual-leg basis MTM, and cumulative fee-payback across Hyperliquid, Lighter, and Extended.

v2 Guardrails (derived from live Tick #2 diagnostics):
- **Persistence Gate** (`min_persistence_ticks=2`): avoids 1-tick funding spikes (like `NEAR`
  collapsing +25% -> +0.4% in 1.7h) by requiring consecutive qualifying ticks before opening.
- **Tight L2 & Basis Entry Gate** (`max_l2_slip_bps=5.0`, `min_exec_basis_bps=-3.0`): rejects
  thin books (`XMR` 11.6 bps slip / -$14.4 basis swing) and entries already underwater on L2.
- **H1 Basis + Carry Combo** (`combo_min_exec_basis_bps=+8.0`, `combo_min_apr_pct=12.0`):
  lower carry threshold when the *mark-capped* favorable basis already pays round-trip fees +
  slippage. The combo has its own persistence gate (`combo_min_persistence_ticks=2` spaced
  ticks at `combo_min_apr_pct`); set it to 1 to restore same-tick entry.
- **Multi-Venue** (`Lighter` + `Extended`): picks the best risk-adjusted venue per coin.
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
import pandas as pd

from hl_quant import cross_dex_scanner as cds
from hl_quant import persistence_clock as pc
from hl_quant.common.config_loader import (
    build_eligibility_policy_from_config,
    load_instruments_config,
)
from hl_quant.data.market_data_bus import (
    extract_mids_and_ctxs_from_bus,
    load_fresh_bus_snapshot,
)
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
from hl_quant.instrument_registry import canonicalize_coin
from hl_quant.persistence_clock import effective_spacing_ms, streak_count, update_streak_map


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


def _sanitize_streak_val(raw_s: object) -> Any:
    if isinstance(raw_s, dict):
        return {
            "n": max(0, _int_safe(raw_s.get("n"), 0)),
            "first_ms": max(0, _int_safe(raw_s.get("first_ms"), 0)),
            "last_inc_ms": max(0, _int_safe(raw_s.get("last_inc_ms"), 0)),
        }
    return max(0, _int_safe(raw_s, 0))


def _sanitize_cross_dex_position(raw_pos: dict[str, Any], cfg: CrossDexPaperConfig) -> dict[str, Any]:
    pos = dict(raw_pos)
    pos["opened_ms"] = max(0, _int_safe(pos.get("opened_ms"), 0))
    pos["last_accrual_ms"] = max(0, _int_safe(pos.get("last_accrual_ms"), 0))
    if "other_next_funding_ms" in pos:
        pos["other_next_funding_ms"] = max(0, _int_safe(pos.get("other_next_funding_ms"), 0))
    pos["persistence_streak"] = max(0, _int_safe(pos.get("persistence_streak"), 0))
    pos["combo_persistence_streak"] = max(0, _int_safe(pos.get("combo_persistence_streak"), 0))
    pos["missing_quote_ticks"] = max(0, _int_safe(pos.get("missing_quote_ticks"), 0))
    for streak_k in ("missing_streak", "hard_flip_streak", "sustained_neg_streak", "ewma_exit_streak", "low_apr_streak", "underwater_roe_streak"):
        if streak_k in pos:
            pos[streak_k] = _sanitize_streak_val(pos.get(streak_k))
    for opt_k in ("limit_px", "entry_hl_limit_px", "entry_other_limit_px", "entry_alo_fill_prob", "mae_bps", "mfe_bps"):
        if opt_k in pos:
            pos[opt_k] = _opt_f(pos.get(opt_k))
    float_defaults: dict[str, float] = {
        "hl_sign": -1.0,
        "leg_notional_usd": cfg.slot_notional_usd,
        "hl_qty": 0.0,
        "other_qty": 0.0,
        "hl_notional_usd": cfg.slot_notional_usd,
        "other_notional_usd": cfg.slot_notional_usd,
        "hours_held": 0.0,
        "entry_hl_px": 0.0,
        "entry_other_px": 0.0,
        "last_hl_px": 0.0,
        "last_other_px": 0.0,
        "entry_lt_px": 0.0,
        "last_lt_px": 0.0,
        "entry_spread_apr_pct": 0.0,
        "live_spread_apr_pct": 0.0,
        "ewma_24h_apr_at_entry": 0.0,
        "ewma_spread_apr_pct": 0.0,
        "entry_l2_slip_bps": 0.0,
        "entry_exec_basis_bps": 0.0,
        "entry_book_mid_basis_bps": 0.0,
        "entry_credited_basis_bps": 0.0,
        "live_mark_basis_bps": 0.0,
        "entry_breakeven_hours": 0.0,
        "entry_expected_half_life_hours": cfg.default_expected_half_life_hours,
        "entry_hl_to_breakeven_ratio": 0.0,
        "entry_cost_usd": 0.0,
        "cum_cost_usd": 0.0,
        "cum_funding_usd": 0.0,
        "cum_hl_funding_usd": 0.0,
        "cum_other_funding_usd": 0.0,
        "cum_basis_mtm_usd": 0.0,
        "net_pnl_usd": 0.0,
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
    cfg: CrossDexPaperConfig,
    *,
    now_ms: int | None = None,
) -> frozenset[str]:
    """Resolve canonical toxic/illiquid blacklist from ``config/instruments.yaml`` + ``cfg.blacklisted_pairs``."""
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
    for raw in cfg.blacklisted_pairs:
        s = str(raw or "").strip()
        if not s:
            continue
        coins.add(s.upper())
        if "@" not in s:
            canon = canonicalize_coin(s)
            if canon:
                coins.add(canon.upper())
    return frozenset(coins)


def _is_underwater_rotatable_pos(
    pos_d: dict[str, Any],
    *,
    tier0_apr_pct: float,
    default_slot_usd: float,
    default_lev: float,
    min_hold_h: float,
) -> bool:
    """Return True if an open slot is underwater vs Tier-0 (ROE < Tier-0 or live APR <= Tier-0) and past min hold."""
    if bool(pos_d.get("split_margin_leg_liquidated")):
        return False
    if _f(pos_d.get("hours_held"), 0.0) < max(0.0, float(min_hold_h)):
        return False
    p_ntl = max(1.0, _f(pos_d.get("leg_notional_usd"), default_slot_usd))
    p_apr = _f(pos_d.get("live_spread_apr_pct"), 0.0)
    p_lev = max(_f(pos_d.get("per_leg_leverage"), default_lev), 1.0)
    p_margin = max(1.0, _f(pos_d.get("margin_locked_usd"), 2.0 * p_ntl / p_lev))
    p_live_roe = (p_apr * p_ntl) / p_margin
    excess_roe_vs_tier0 = p_live_roe - float(tier0_apr_pct)
    return bool(excess_roe_vs_tier0 < 0.0 or p_apr <= float(tier0_apr_pct))


def _load_or_init_state(state_path: Path, cfg: CrossDexPaperConfig) -> dict[str, Any]:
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
                    str(c): _sanitize_cross_dex_position(p_v, cfg)
                    for c, p_v in raw_positions.items()
                    if isinstance(p_v, dict)
                }
                if isinstance(raw_positions, dict)
                else {}
            )
            if not isinstance(st.get("spread_streaks"), dict):
                st["spread_streaks"] = {}
            if not isinstance(st.get("combo_streaks"), dict):
                st["combo_streaks"] = {}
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
            st["last_risk_check_ms"] = _int_safe(st.get("last_risk_check_ms"), 0)
            st["last_clamped_ms"] = _int_safe(st.get("last_clamped_ms"), 0)
            if not isinstance(st.get("gate_rejections"), dict):
                st["gate_rejections"] = {}
            if not isinstance(st.get("recent_gate_rejections"), list):
                st["recent_gate_rejections"] = []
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
            return st
    return {
        "starting_capital_usd": cfg.starting_capital_usd,
        "equity_usd": cfg.starting_capital_usd,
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
        "positions": {},  # coin -> position dict
        "spread_streaks": {},  # "COIN@dex:dir" -> consecutive qualifying ticks
        "combo_streaks": {},  # same keys, threshold combo_min_apr_pct (H1 combo persistence)
        "ewma_apr_by_key": {},  # "COIN@dex:dir" -> smoothed EWMA spread APR (%)
        "spread_history_by_key": {},  # "COIN@dex:dir" -> list[[ts_ms, spread_apr_pct]]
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


def _other_supports_maker_alo(dex: str) -> bool:
    """Return True when the counterparty DEX supports passive post-only ALO maker orders.

    Variational Omni is an OLP RFQ venue (0 bps explicit fee, firm bid/ask quotes);
    fills always cross the RFQ spread and must never be zero-slippage ALO modeled.
    """
    return str(dex or "").strip().lower() != "variational"


def _compute_one_leg_slip_bps(
    bids: Any,
    asks: Any,
    *,
    is_sell: bool,
    clip_usd: float,
) -> float | None:
    """Compute one-way L2/RFQ slippage (bps vs mid) for a single venue leg."""
    if not isinstance(bids, (list, tuple)) or not isinstance(asks, (list, tuple)) or not bids or not asks:
        return None
    b0, a0 = bids[0], asks[0]
    if not isinstance(b0, (list, tuple)) or not isinstance(a0, (list, tuple)) or len(b0) < 2 or len(a0) < 2:
        return None
    bp, ap = _opt_f(b0[0]), _opt_f(a0[0])
    if bp is None or ap is None or bp <= 0.0 or ap <= 0.0 or bp > ap:
        return None
    mid = 0.5 * (bp + ap)
    levels = bids if is_sell else asks
    vwap, filled = cds.compute_book_vwap(levels, clip_usd)
    if vwap is None or filled < clip_usd * 0.98 or mid <= 0.0:
        return None
    raw = ((mid - vwap) / mid * 1e4) if is_sell else ((vwap - mid) / mid * 1e4)
    return round(max(0.0, float(raw)), 4)


def _estimate_exit_cost_usd(
    cfg: CrossDexPaperConfig,
    other_dex: str,
    hl_notional_usd: float,
    other_notional_usd: float,
    pos: dict[str, Any],
) -> float:
    """Exit fees + L2 slip (entry-observed) for unwinding both legs at current notional.

    ``entry_cost_usd`` / ``net_pnl_usd`` only include costs already paid; this estimates the second
    half of the round trip so the liquidation view of an open pair is not overstated.
    """
    use_alo = cfg.use_alo_maker_active
    other_alo = bool(use_alo and cfg.use_other_maker_alo and _other_supports_maker_alo(other_dex))
    raw_slip = _f(pos.get("entry_l2_slip_bps"), 0.0)
    if other_alo:
        slip_bps = 0.0
    elif use_alo and not _other_supports_maker_alo(other_dex):
        saved_exec_slip = _opt_f(pos.get("entry_exec_slip_bps"))
        slip_bps = saved_exec_slip if (saved_exec_slip is not None and saved_exec_slip > 0.0) else raw_slip
    elif use_alo:
        slip_bps = 0.5 * raw_slip
    else:
        slip_bps = raw_slip
    exit_notional = 0.5 * (max(0.0, hl_notional_usd) + max(0.0, other_notional_usd))
    oth_exit_fee = cfg.other_fee_bps(other_dex, is_maker=other_alo)
    return exit_notional * (cfg.eff_hl_fee_bps + oth_exit_fee + slip_bps) * 1e-4


def _pair_gross_notional_usd(pos: dict[str, Any]) -> float:
    hl_n = _opt_f(pos.get("hl_notional_usd"))
    oth_n = _opt_f(pos.get("other_notional_usd"))
    if hl_n is not None and oth_n is not None:
        return max(0.0, hl_n) + max(0.0, oth_n)
    return 2.0 * max(0.0, _f(pos.get("leg_notional_usd"), 0.0))


def settled_funding_by_position(
    client: Any,
    positions: dict[str, dict[str, Any]],
    symbols_of: Any,
    prev_ms: int,
    ts_ms: int,
    *,
    cap_hours: float | None = None,
    info_url: str = cds.HL_INFO_URL,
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


def _bus_enabled() -> bool:
    return os.environ.get("HL_MARKET_DATA_BUS_ENABLED", "").strip().lower() in {"1", "true", "yes", "on"}


def fetch_hyperliquid_quotes_with_bus(
    client: httpx.Client | None,
    *,
    info_url: str = cds.HL_INFO_URL,
    bus_snapshot: dict[str, Any] | None = None,
    bus_data_root: Path | None = None,
    max_age_s: float = 30.0,
    now_ms: int | None = None,
) -> dict[str, cds.DexMarketQuote]:
    """Read Hyperliquid perp quotes from a fresh shared MarketDataBus snapshot, falling back to REST."""
    if bus_snapshot is not None or bus_data_root is not None or _bus_enabled():
        snap = bus_snapshot
        if snap is None:
            snap = load_fresh_bus_snapshot(bus_data_root, max_age_s=max_age_s, now_ms=now_ms)
            if snap is None and bus_data_root is not None and _bus_enabled():
                snap = load_fresh_bus_snapshot(None, max_age_s=max_age_s, now_ms=now_ms)
        if snap is not None:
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
            if out:
                return out
    assert client is not None
    return cds.fetch_hyperliquid_quotes(client, info_url=info_url)


def run_cross_dex_paper_tick(
    client: httpx.Client,
    *,
    state_dir: Path,
    cfg: CrossDexPaperConfig = CrossDexPaperConfig(),
    now_ms: int | None = None,
    hl_quotes: dict[str, cds.DexMarketQuote] | None = None,
    lighter_quotes: dict[str, cds.DexMarketQuote] | None = None,
    extended_quotes: dict[str, cds.DexMarketQuote] | None = None,
    paradex_quotes: dict[str, cds.DexMarketQuote] | None = None,
    dydx_quotes: dict[str, cds.DexMarketQuote] | None = None,
    aster_quotes: dict[str, cds.DexMarketQuote] | None = None,
    variational_quotes: dict[str, cds.DexMarketQuote] | None = None,
    grvt_quotes: dict[str, cds.DexMarketQuote] | None = None,
    book_fetcher: Any = None,
    exit_only: bool = False,
    info_url: str = cds.HL_INFO_URL,
    bus_snapshot: dict[str, Any] | None = None,
    bus_data_root: Path | None = None,
    enable_soft_persistence_entry: bool | None = None,
    soft_persistence_starter_scale: float | None = None,
    soft_persistence_hurdle_mult: float | None = None,
) -> dict[str, Any]:
    """Run one idempotent Hyperliquid × Lighter × Extended L2 paper tick and update the ledger."""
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
    state_dir.mkdir(parents=True, exist_ok=True)
    state_path = state_dir / "state.json"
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
        same_prev_hour = prev_ms > 0 and (ts_ms // 3_600_000) <= (prev_ms // 3_600_000)
        same_clamped_hour = (
            bool(state.get("nav_guard_pending_ms"))
            and last_clamped_ms > 0
            and (ts_ms // 3_600_000) <= (last_clamped_ms // 3_600_000)
        )
    if same_prev_hour or same_clamped_hour:
        pos_snap = state.get("positions") or {}
        gross_snap = round(sum(_pair_gross_notional_usd(p) for p in pos_snap.values()), 2)
        eq_snap = max(_f(state.get("equity_usd"), cfg.starting_capital_usd), 1.0)
        return {
            "status": "duplicate_hour_skipped",
            "tick": {
                "ts_ms": ts_ms,
                "dt_hours": 0.0,
                "equity_usd": state["equity_usd"],
                "liquidation_equity_usd": state.get("liquidation_equity_usd", state["equity_usd"]),
                "active_pairs": len(pos_snap),
                "gross_notional_usd": gross_snap,
                "gross_leverage": round(gross_snap / eq_snap, 3),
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
            "markets_scanned": {},
        }

    from hl_quant.hl_mm_avellaneda_stoikov import compute_passive_execution_quote

    hl_q = (
        hl_quotes
        if hl_quotes is not None
        else fetch_hyperliquid_quotes_with_bus(
            client,
            info_url=info_url,
            bus_snapshot=bus_snapshot,
            bus_data_root=bus_data_root or (state_dir.parent if _bus_enabled() else None),
            now_ms=ts_ms,
        )
    )
    lt_q = lighter_quotes if lighter_quotes is not None else cds.fetch_lighter_quotes(client)
    if extended_quotes is not None:
        ext_q = extended_quotes
    elif cfg.enable_extended and lighter_quotes is None:
        try:
            ext_q = cds.fetch_extended_quotes(client)
        except Exception:
            ext_q = {}
    else:
        ext_q = {}
    if paradex_quotes is not None:
        pdx_q = paradex_quotes
    elif cfg.enable_paradex and lighter_quotes is None:
        try:
            pdx_q = cds.fetch_paradex_quotes(client)
        except Exception:
            pdx_q = {}
    else:
        pdx_q = {}
    if dydx_quotes is not None:
        dydx_q = dydx_quotes
    elif cfg.enable_dydx and lighter_quotes is None:
        try:
            dydx_q = cds.fetch_dydx_quotes(client)
        except Exception:
            dydx_q = {}
    else:
        dydx_q = {}
    if aster_quotes is not None:
        aster_q = aster_quotes
    elif cfg.enable_aster and lighter_quotes is None:
        try:
            hl_apr_prio = [
                c
                for c, hq in sorted(
                    hl_q.items(),
                    key=lambda kv: -abs(float(getattr(kv[1], "funding_apr_pct", 0.0) or 0.0)),
                )[:15]
                if abs(float(getattr(hq, "funding_apr_pct", 0.0) or 0.0)) >= 18.0
            ]
            hl_vol_prio = [
                c
                for c, _ in sorted(
                    hl_q.items(),
                    key=lambda kv: -float(getattr(kv[1], "day_vol_usd", 0.0) or 0.0),
                )[:20]
            ]
            hl_prio = list(dict.fromkeys([*hl_apr_prio, *hl_vol_prio]))
            try:
                aster_q = cds.fetch_aster_quotes(
                    client,
                    fetch_oi_limit=35,
                    oi_budget_sec=6.0,
                    oi_priority_coins=hl_prio,
                    hl_coins=hl_q.keys(),
                    hl_quotes=hl_q,
                )
            except TypeError:
                aster_q = cds.fetch_aster_quotes(client, oi_priority_coins=hl_prio)
        except Exception:
            aster_q = {}
    else:
        aster_q = {}
    if variational_quotes is not None:
        var_q = variational_quotes
    elif cfg.enable_variational and lighter_quotes is None:
        try:
            var_q = cds.fetch_variational_quotes(client)
        except Exception:
            var_q = {}
    else:
        var_q = {}
    if grvt_quotes is not None:
        grvt_q = grvt_quotes
    elif cfg.enable_grvt and lighter_quotes is None:
        try:
            grvt_q = cds.fetch_grvt_quotes(client, hl_coins=hl_q.keys())
        except Exception:
            grvt_q = {}
    else:
        grvt_q = {}

    venue_quotes: dict[str, dict[str, cds.DexMarketQuote]] = {"lighter": lt_q}
    if ext_q:
        venue_quotes["extended"] = ext_q
    if pdx_q:
        venue_quotes["paradex"] = pdx_q
    if dydx_q:
        venue_quotes["dydx"] = dydx_q
    if aster_q:
        venue_quotes["aster"] = aster_q
    if var_q:
        venue_quotes["variational"] = var_q
    if grvt_q:
        venue_quotes["grvt"] = grvt_q

    get_book = book_fetcher or (lambda dex, sym: cds.fetch_dex_l2_book(client, dex, sym, info_url=info_url))

    def _split_raw_l2_book(raw_book: Any) -> tuple[Any, Any]:
        if isinstance(raw_book, (tuple, list)) and len(raw_book) == 2:
            return raw_book[0], raw_book[1]
        return [], []

    dt_cap_h = 168.0 if state.get("nav_guard_pending_ms") else 24.0
    dt_hours = max(0.0, min(dt_cap_h, (ts_ms - prev_ms) / 3_600_000.0)) if prev_ms > 0 else 0.0

    positions: dict[str, dict[str, Any]] = state.get("positions") or {}
    positions_backup = {k: dict(v) for k, v in positions.items()}
    prev_equity_start = _f(state.get("equity_usd"), cfg.starting_capital_usd)
    locked_notional_start = sum(
        _pair_gross_notional_usd(p) / max(_f(p.get("per_leg_leverage"), cfg.per_leg_leverage), 1.0)
        for p in positions.values()
    )
    prev_swept = _f(state.get("swept_treasury_usd"), _f(state.get("swept_to_treasury_usd"), 0.0))
    idle_accrual = accrue_idle_cash_reserve_yield(
        state,
        now_ms=ts_ms,
        locked_capital_usd=locked_notional_start,
        equity_usd=prev_equity_start,
        reserve_apr_pct=cfg.idle_cash_lending_apr_pct,
        data_root=state_dir.parent,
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

    # 1. Mark-to-market & accrue funding on all currently open dual-leg pairs. The HL leg uses the
    # realized hourly settlements (``fundingHistory``) when live; snapshot rate x hours otherwise
    # (offline quotes, other venues, missing history) — a spike at tick time no longer stretches
    # over the whole 4h window.
    settled_hl = (
        settled_funding_by_position(
            client,
            positions,
            lambda p: [p.get("raw_hl_symbol") or p.get("coin")],
            prev_ms,
            ts_ms,
            cap_hours=dt_cap_h,
            info_url=info_url,
        )
        if hl_quotes is None
        else {}
    )
    for coin, pos in list(positions.items()):
        other_dex = str(pos.get("other_dex") or "lighter")
        h = hl_q.get(coin)
        oth = (venue_quotes.get(other_dex) or {}).get(coin)
        if not (h and oth):
            if prev_ms > 0:
                opened_ms_raw = int(pos.get("opened_ms") or 0)
                if opened_ms_raw > 0:
                    pos["hours_held"] = round(max(float(pos.get("hours_held", 0.0)), max(0.0, (ts_ms - opened_ms_raw) / 3_600_000.0)), 2)
                else:
                    pos["hours_held"] = round(float(pos.get("hours_held", 0.0)) + dt_hours, 2)
            continue
        hl_sgn = _f(pos.get("hl_sign"), -1.0)  # -1.0 = Short HL / Long Other; +1.0 = Long HL / Short Other
        oth_sgn = -hl_sgn
        notional = _f(pos.get("leg_notional_usd"), cfg.slot_notional_usd)

        prev_hl = _f(pos.get("last_hl_px"), 0.0)
        prev_oth = _f(pos.get("last_other_px"), _f(pos.get("last_lt_px"), 0.0))
        cur_hl_px = h.mark_px if (math.isfinite(h.mark_px) and h.mark_px > 0.0) else prev_hl
        cur_oth_px = oth.mark_px if (math.isfinite(oth.mark_px) and oth.mark_px > 0.0) else prev_oth
        if cur_hl_px <= 0.0 or cur_oth_px <= 0.0:
            continue
        if prev_hl <= 0.0:
            prev_hl = cur_hl_px
        if prev_oth <= 0.0:
            prev_oth = cur_oth_px
        entry_hl = _f(pos.get("entry_hl_px"), prev_hl) or prev_hl
        entry_oth = _f(pos.get("entry_other_px"), _f(pos.get("entry_lt_px"), prev_oth)) or prev_oth
        hl_qty = _f(pos.get("hl_qty"), 0.0) or (notional / entry_hl if entry_hl > 0 else 0.0)
        oth_qty = _f(pos.get("other_qty"), 0.0) or (notional / entry_oth if entry_oth > 0 else 0.0)
        basis_pnl = hl_sgn * hl_qty * (cur_hl_px - prev_hl) + oth_sgn * oth_qty * (cur_oth_px - prev_oth)

        # Accrue from this position's own clock: a tick skipped for a missing quote must not drop
        # the funding of that interval (the global clock already advanced past it).
        pos_prev_ms = pc.position_accrual_start_ms(pos, prev_ms)
        eff_start = max(pos_prev_ms, ts_ms - int(dt_cap_h * 3_600_000)) if dt_cap_h > 0 else pos_prev_ms
        pos_settled_hours = pc.settled_hours_between(pos_prev_ms, ts_ms, cap_hours=dt_cap_h) if prev_ms > 0 else 0.0
        pos_dt_hours = max(0.0, min(dt_cap_h, (ts_ms - pos_prev_ms) / 3_600_000.0)) if pos_prev_ms > 0 else dt_hours
        pos["last_accrual_ms"] = ts_ms
        pos["raw_hl_symbol"] = str(pos.get("raw_hl_symbol") or h.raw_symbol or coin)
        raw_hl_sym = pos["raw_hl_symbol"]
        raw_other_sym = str(getattr(oth, "raw_symbol", "") or pos.get("raw_other_symbol") or "").strip()
        if raw_other_sym:
            pos["raw_other_symbol"] = raw_other_sym
        if other_dex == "lighter":
            lt_mid = raw_other_sym.split(":", 1)[-1].strip() if ":" in raw_other_sym else raw_other_sym
            if lt_mid.isdigit():
                pos["other_market_id"] = lt_mid
        hl_notional = hl_qty * cur_hl_px
        oth_notional = oth_qty * cur_oth_px
        settled_val = settled_hl.get((eff_start, raw_hl_sym), settled_hl.get(raw_hl_sym))
        hl_rate_h = _f(h.funding_rate_h, 0.0)
        oth_rate_h = _f(oth.funding_rate_h, 0.0)
        hl_fund_pnl = (
            hl_notional * (-hl_sgn) * _f(settled_val, 0.0)
            if settled_val is not None
            else hl_notional * (-hl_sgn) * hl_rate_h * pos_settled_hours
        )
        oth_iv_h = float(
            getattr(oth, "funding_interval_h", None)
            or pos.get("other_funding_interval_hours")
            or (8.0 if other_dex in {"aster", "grvt"} else 1.0)
        )
        oth_next_ms = int(getattr(oth, "next_funding_ms", 0) or 0)
        pos["other_funding_interval_hours"] = oth_iv_h
        if oth_next_ms > 0:
            pos["other_next_funding_ms"] = oth_next_ms
        pre_settle_oth_rate_h = _f(pos.get("last_other_funding_rate_h"), oth_rate_h)
        use_discrete_other = (
            bool(pos.get("discrete_other_settlement", other_dex in {"aster", "grvt", "variational"}))
            and oth_iv_h > 1.0
        )
        if use_discrete_other and pos_prev_ms > 0:
            from hl_quant.hl_cex_dex_paper import _count_discrete_settlements

            oth_anchor_ms = oth_next_ms or _int_safe(pos.get("other_next_funding_ms"), 0)
            oth_crossings = _count_discrete_settlements(
                eff_start,
                ts_ms,
                interval_hours=oth_iv_h,
                anchor_ms=oth_anchor_ms,
                max_count=max(1, int(math.ceil(dt_cap_h / max(1.0, oth_iv_h)))),
            )
            oth_fund_pnl = oth_notional * (-oth_sgn) * (pre_settle_oth_rate_h * oth_iv_h) * float(oth_crossings)
        else:
            oth_fund_pnl = oth_notional * (-oth_sgn) * oth_rate_h * pos_settled_hours
        pos["last_other_funding_rate_h"] = oth_rate_h
        fund_pnl = hl_fund_pnl + oth_fund_pnl
        if not (math.isfinite(basis_pnl) and math.isfinite(fund_pnl)):
            continue
        cum_hl_fund = _f(pos.get("cum_hl_funding_usd"), 0.0) + hl_fund_pnl
        cum_oth_fund = _f(pos.get("cum_other_funding_usd"), 0.0) + oth_fund_pnl

        pos["other_dex"] = other_dex
        pos["split_margin_leg_liquidated"] = False
        pos["cum_hl_funding_usd"] = round(cum_hl_fund, 4)
        pos["cum_other_funding_usd"] = round(cum_oth_fund, 4)
        pos["hl_qty"] = round(hl_qty, 8)
        pos["other_qty"] = round(oth_qty, 8)
        pos["hl_notional_usd"] = round(hl_notional, 2)
        pos["other_notional_usd"] = round(oth_notional, 2)
        pos["last_hl_px"] = cur_hl_px
        pos["last_other_px"] = cur_oth_px
        if other_dex == "lighter":
            pos["last_lt_px"] = cur_oth_px  # legacy alias kept only for Lighter legs
        else:
            pos.pop("last_lt_px", None)
            pos.pop("entry_lt_px", None)
        pos["hours_held"] = round(_f(pos.get("hours_held"), 0.0) + pos_dt_hours, 2)
        pos["cum_funding_usd"] = round(_f(pos.get("cum_funding_usd"), 0.0) + fund_pnl, 4)
        pos["cum_basis_mtm_usd"] = round(_f(pos.get("cum_basis_mtm_usd"), 0.0) + basis_pnl, 4)
        prev_live_dir_apr = _f(pos.get("live_spread_apr_pct"), 0.0)
        live_dir_apr = (
            round((-hl_sgn) * (h.funding_apr_pct - oth.funding_apr_pct), 2)
            if (math.isfinite(h.funding_apr_pct) and math.isfinite(oth.funding_apr_pct))
            else prev_live_dir_apr
        )
        pos["live_spread_apr_pct"] = live_dir_apr
        prev_ewma_pos = _f(pos.get("ewma_spread_apr_pct"), _f(pos.get("entry_spread_apr_pct"), live_dir_apr))
        if pos_dt_hours > 0.0 and cfg.exit_ewma_half_life_hours > 0.0:
            w_alpha = 1.0 - math.exp(-math.log(2.0) * pos_dt_hours / cfg.exit_ewma_half_life_hours)
            w_alpha = max(0.05, min(0.95, w_alpha))
            new_ewma_pos = w_alpha * live_dir_apr + (1.0 - w_alpha) * prev_ewma_pos
        else:
            new_ewma_pos = prev_ewma_pos
        pos["ewma_spread_apr_pct"] = round(new_ewma_pos, 4)
        live_basis_bps = (-hl_sgn) * (cur_hl_px - cur_oth_px) / cur_oth_px * 1e4 if cur_oth_px > 0 else 0.0
        pos["live_mark_basis_bps"] = round(live_basis_bps, 2)
        pos["net_pnl_usd"] = round(
            pos["cum_funding_usd"] + pos["cum_basis_mtm_usd"] - float(pos.get("cum_cost_usd", 0.0)),
            4,
        )
        update_position_excursion(pos, notional_usd=0.5 * (hl_notional + oth_notional), pnl_usd=pos["net_pnl_usd"])
        # Liquidation view: net PnL if both legs were closed now (fees + entry-observed L2 slip).
        est_exit_cost = _estimate_exit_cost_usd(cfg, other_dex, hl_notional, oth_notional, pos)
        pos["est_exit_cost_usd"] = round(est_exit_cost, 4)
        pos["liquidation_net_pnl_usd"] = round(pos["net_pnl_usd"] - est_exit_cost, 4)
        pos["payback_achieved"] = bool(
            (pos["cum_funding_usd"] + pos["cum_basis_mtm_usd"]) >= (float(pos.get("cum_cost_usd", 0.0)) + est_exit_cost)
        )

        tick_funding_usd += fund_pnl
        tick_basis_mtm_usd += basis_pnl

    # Aggregate cross-margin pool solvency across ALL open pairs per venue (including held legs with
    # missing quotes valued at their last valid marks, and using actual remaining realized equity).
    venue_relief_by_coin: dict[str, float] = {}
    if positions:
        leg_mmr = 0.025
        post_mtm_eq_all = float(state.get("equity_usd", cfg.starting_capital_usd)) + tick_funding_usd + tick_basis_mtm_usd
        open_net_pnl_sum = 0.0
        hl_pnl_sum = 0.0
        hl_maint_sum = 0.0
        hl_losses: dict[str, float] = {}
        oth_by_venue: dict[str, list[tuple[str, dict[str, Any], float, float]]] = {}
        for c_k, p_v in positions.items():
            p_v["split_margin_leg_liquidated"] = False
            h_cur_px = float(p_v.get("last_hl_px") or p_v.get("entry_hl_px") or 0.0)
            o_cur_px = float(
                p_v.get("last_other_px")
                or p_v.get("last_lt_px")
                or p_v.get("entry_other_px")
                or p_v.get("entry_lt_px")
                or 0.0
            )
            ent_hl_p = float(p_v.get("entry_hl_px") or h_cur_px)
            ent_oth_p = float(p_v.get("entry_other_px") or p_v.get("entry_lt_px") or o_cur_px)
            hl_sgn_v = float(p_v.get("hl_sign", -1.0))
            notional_v = float(p_v.get("leg_notional_usd", cfg.slot_notional_usd) or 0.0)
            hl_q_v = float(p_v.get("hl_qty") or (notional_v / ent_hl_p if ent_hl_p > 0 else 0.0))
            oth_q_v = float(p_v.get("other_qty") or (notional_v / ent_oth_p if ent_oth_p > 0 else 0.0))
            hl_ntl_v = hl_q_v * h_cur_px if h_cur_px > 0 else float(p_v.get("hl_notional_usd") or notional_v)
            oth_ntl_v = oth_q_v * o_cur_px if o_cur_px > 0 else float(p_v.get("other_notional_usd") or notional_v)
            pair_cost = float(p_v.get("cum_cost_usd", 0.0) or 0.0)
            hl_leg_net = (
                hl_sgn_v * hl_q_v * (h_cur_px - ent_hl_p)
                + float(p_v.get("cum_hl_funding_usd", 0.0) or 0.0)
                - 0.5 * pair_cost
            )
            oth_leg_net = (
                (-hl_sgn_v) * oth_q_v * (o_cur_px - ent_oth_p)
                + float(p_v.get("cum_other_funding_usd", 0.0) or 0.0)
                - 0.5 * pair_cost
            )
            open_net_pnl_sum += hl_leg_net + oth_leg_net
            hl_pnl_sum += hl_leg_net
            hl_maint_sum += hl_ntl_v * leg_mmr
            if hl_leg_net < 0.0:
                hl_losses[c_k] = -hl_leg_net
            v_name = str(p_v.get("other_dex") or "lighter")
            oth_by_venue.setdefault(v_name, []).append((c_k, p_v, oth_leg_net, oth_ntl_v))

        realized_sleeve_eq = max(0.0, post_mtm_eq_all - open_net_pnl_sum)
        hl_pool_base = realized_sleeve_eq * cfg.venue_margin_share
        hl_pool_eq = hl_pool_base + hl_pnl_sum
        if hl_maint_sum > 0.0 and hl_pool_eq <= hl_maint_sum:
            for p_v in positions.values():
                p_v["split_margin_leg_liquidated"] = True
            hl_deficit = max(0.0, -hl_pool_eq)
            if hl_deficit > 0.0 and hl_losses:
                loss_tot = sum(hl_losses.values())
                for c_k, l_v in hl_losses.items():
                    venue_relief_by_coin[c_k] = venue_relief_by_coin.get(c_k, 0.0) + (
                        hl_deficit * (l_v / loss_tot) if loss_tot > 0 else 0.0
                    )

        oth_total_entry = sum(
            float(p_v.get("leg_notional_usd", 0.0) or 0.0)
            for pairs_v in oth_by_venue.values()
            for _, p_v, _, _ in pairs_v
        )
        oth_capital_budget = realized_sleeve_eq * max(0.0, 1.0 - cfg.venue_margin_share)
        for v_name, pairs_v in oth_by_venue.items():
            v_entry_sum = sum(float(p_v.get("leg_notional_usd", 0.0) or 0.0) for _, p_v, _, _ in pairs_v)
            v_share = (v_entry_sum / oth_total_entry) if oth_total_entry > 0.0 else 0.0
            v_pool_base = oth_capital_budget * v_share
            v_pnl_sum = sum(oth_leg_net for _, _, oth_leg_net, _ in pairs_v)
            v_maint_sum = sum(oth_ntl_v * leg_mmr for _, _, _, oth_ntl_v in pairs_v)
            v_pool_eq = v_pool_base + v_pnl_sum
            if v_maint_sum > 0.0 and v_pool_eq <= v_maint_sum:
                v_losses = {
                    c_k: -oth_leg_net
                    for c_k, _, oth_leg_net, _ in pairs_v
                    if oth_leg_net < 0.0
                }
                for c_k, _, _, _ in pairs_v:
                    positions[c_k]["split_margin_leg_liquidated"] = True
                v_deficit = max(0.0, -v_pool_eq)
                if v_deficit > 0.0 and v_losses:
                    v_loss_tot = sum(v_losses.values())
                    for c_k, l_v in v_losses.items():
                        venue_relief_by_coin[c_k] = venue_relief_by_coin.get(c_k, 0.0) + (
                            v_deficit * (l_v / v_loss_tot) if v_loss_tot > 0 else 0.0
                        )

    # 1b. Bounded NAV Sanity Guard (clamp anomalous single-tick MTM jump until >= 1h confirmation)
    prev_equity = _f(state.get("equity_usd"), cfg.starting_capital_usd)
    raw_tick_pnl = tick_funding_usd + tick_basis_mtm_usd + tick_idle_yield_usd
    raw_ret_pct = (raw_tick_pnl / prev_equity * 100.0) if prev_equity > 0 else 0.0
    pending_raw = _int_safe(state.get("nav_guard_pending_ms"), 0)
    nav_guard_pending: int | None = pending_raw if pending_raw > 0 else None
    pending_ret_raw = state.get("nav_guard_pending_ret_pct")
    pending_ret_f = _f(pending_ret_raw, float("nan")) if pending_ret_raw is not None else float("nan")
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
        state["nav_guard_triggers"] = _int_safe(state.get("nav_guard_triggers"), 0) + 1
        positions = positions_backup
        tick_funding_usd = 0.0
        tick_basis_mtm_usd = 0.0
        tick_idle_yield_usd = 0.0

    # 2. Exit pairs whose spread decayed below exit_apr_pct (or H1 combo once basis converged & carry low)
    closed_this_tick: set[str] = set()

    def _close_position(close_coin: str, reason: str) -> bool:
        nonlocal tick_costs_usd, tick_basis_mtm_usd
        c_pos = positions[close_coin]
        c_dex = str(c_pos.get("other_dex") or "lighter")
        ch = hl_q.get(close_coin)
        c_oth = (venue_quotes.get(c_dex) or {}).get(close_coin)
        c_live_dir_apr = float(c_pos.get("live_spread_apr_pct", 0.0))
        notional = float(c_pos["leg_notional_usd"])
        hl_qty = float(c_pos.get("hl_qty") or 0.0)
        oth_qty = float(c_pos.get("other_qty") or 0.0)
        exit_notional = (
            0.5 * (hl_qty * ch.mark_px + oth_qty * c_oth.mark_px)
            if (ch and c_oth and hl_qty > 0 and oth_qty > 0)
            else notional
        )
        short_hl_exit = float(c_pos["hl_sign"]) > 0
        is_forced_liq = reason == "split_margin_leg_liquidation"
        r_low = str(reason or "").lower()
        is_protective_exit = (
            is_forced_liq
            or r_low.startswith("hard_")
            or r_low.startswith("emergency_")
            or r_low.startswith("sustained_neg_")
            or "liq" in r_low
            or "oracle_div" in r_low
            or "missing" in r_low
            or "basis" in r_low
            or "margin" in r_low
            or "stop" in r_low
        )
        use_alo_exit = bool(cfg.use_alo_maker_active and not is_forced_liq)
        l2_slip = 2.0
        raw_hl_book: Any = None
        raw_oth_book: Any = None
        if ch and c_oth:
            hl_book_sym = str(c_pos.get("raw_hl_symbol") or ch.raw_symbol)
            raw_hl_book = get_book("hyperliquid", hl_book_sym)
            raw_oth_book = get_book(c_dex, c_oth.raw_symbol)
            hb, ha = _split_raw_l2_book(raw_hl_book)
            ob, oa = _split_raw_l2_book(raw_oth_book)
            _, sl, full_ok = cds.compute_executable_cross_dex_entry_bps(
                hb, ha, ob, oa, short_hl=short_hl_exit, clip_usd=exit_notional
            )
            l2_slip = sl if (sl is not None and full_ok) else max(float(sl or 0.0), 2.0)

        exit_tif = "Alo" if use_alo_exit else "Ioc"
        exit_hl_limit_px: float | None = None
        exit_other_limit_px: float | None = None
        exit_post_only_safe = False
        if use_alo_exit:
            hl_mid_exit = ch.mark_px if ch else float(c_pos.get("last_hl_px") or 0.0)
            hl_q_exit = compute_passive_execution_quote(
                close_coin,
                "buy" if float(c_pos["hl_sign"]) < 0 else "sell",
                l2_book=raw_hl_book,
                mid_px=hl_mid_exit if hl_mid_exit > 0.0 else None,
                notional_usd=exit_notional,
                max_inventory_usd=max(exit_notional, 10_000.0),
                maker_fee_bps=cfg.hl_maker_fee_bps,
                urgency=cfg.passive_urgency,
                horizon_sec=cfg.passive_horizon_sec,
                reduce_only=True,
                now_ms=ts_ms,
            )
            exit_hl_limit_px = hl_q_exit.limit_px
            exit_post_only_safe = bool(hl_q_exit.post_only_safe and hl_q_exit.halt_reason is None)
            other_alo_exit = bool(cfg.use_other_maker_alo and _other_supports_maker_alo(c_dex))
            if other_alo_exit:
                oth_mid_exit = c_oth.mark_px if c_oth else float(c_pos.get("last_other_px") or c_pos.get("last_lt_px") or 0.0)
                oth_q_exit = compute_passive_execution_quote(
                    close_coin,
                    "sell" if float(c_pos["hl_sign"]) < 0 else "buy",
                    l2_book=raw_oth_book,
                    mid_px=oth_mid_exit if oth_mid_exit > 0.0 else None,
                    notional_usd=exit_notional,
                    max_inventory_usd=max(exit_notional, 10_000.0),
                    maker_fee_bps=cfg.other_fee_bps(c_dex, is_maker=True),
                    urgency=cfg.passive_urgency,
                    horizon_sec=cfg.passive_horizon_sec,
                    reduce_only=True,
                    now_ms=ts_ms,
                )
                exit_other_limit_px = oth_q_exit.limit_px
                exit_post_only_safe = exit_post_only_safe and bool(
                    oth_q_exit.post_only_safe and oth_q_exit.halt_reason is None
                )
                exec_slip = 0.0
            elif not _other_supports_maker_alo(c_dex):
                ob_ex, oa_ex = _split_raw_l2_book(raw_oth_book)
                rfq_exit_slip = _compute_one_leg_slip_bps(
                    ob_ex,
                    oa_ex,
                    is_sell=(float(c_pos["hl_sign"]) < 0),
                    clip_usd=exit_notional,
                )
                exec_slip = (
                    rfq_exit_slip
                    if rfq_exit_slip is not None
                    else (_opt_f(c_pos.get("entry_exec_slip_bps")) or l2_slip)
                )
            else:
                exec_slip = 0.5 * l2_slip
            if not exit_post_only_safe:
                if not is_protective_exit:
                    return False
                exit_tif = "Ioc"
                exit_hl_limit_px = None
                exit_other_limit_px = None
                exit_cost_bps = cfg.hl_fee_bps + cfg.other_fee_bps(c_dex, is_maker=False) + l2_slip
            else:
                exit_cost_bps = cfg.eff_hl_fee_bps + cfg.other_fee_bps(c_dex, is_maker=other_alo_exit) + exec_slip
        else:
            exit_hl_fee = cfg.hl_fee_bps if is_forced_liq else cfg.eff_hl_fee_bps
            exit_cost_bps = exit_hl_fee + cfg.other_fee_bps(c_dex, is_maker=False) + l2_slip
        exit_cost_usd = exit_notional * exit_cost_bps * 1e-4
        if reason == "split_margin_leg_liquidation":
            relief = float(venue_relief_by_coin.get(close_coin, 0.0) or 0.0)
            if relief > 0.0:
                tick_basis_mtm_usd += relief
                c_pos["cum_basis_mtm_usd"] = round(float(c_pos.get("cum_basis_mtm_usd", 0.0)) + relief, 4)
        tick_costs_usd += exit_cost_usd
        c_pos["cum_cost_usd"] = round(float(c_pos.get("cum_cost_usd", 0.0)) + exit_cost_usd, 4)
        final_net = round(c_pos["cum_funding_usd"] + c_pos["cum_basis_mtm_usd"] - c_pos["cum_cost_usd"], 4)
        state["closed_pairs_count"] = int(state.get("closed_pairs_count", 0)) + 1
        paid_back_ok = (c_pos["cum_funding_usd"] + c_pos["cum_basis_mtm_usd"]) >= c_pos["cum_cost_usd"]
        if paid_back_ok:
            state["payback_achieved_count"] = int(state.get("payback_achieved_count", 0)) + 1
        trade_rows.append(
            {
                "ts_ms": ts_ms,
                "action": "CLOSE",
                "coin": close_coin,
                "other_dex": c_dex,
                "entry_type": str(c_pos.get("entry_type", "carry_persistent")),
                "exit_reason": reason or "apr_decay",
                "reason": reason or "apr_decay",
                "execution_tif": exit_tif,
                "limit_px": exit_hl_limit_px,
                "exit_hl_limit_px": exit_hl_limit_px,
                "exit_other_limit_px": exit_other_limit_px,
                "post_only_safe": exit_post_only_safe,
                "direction": c_pos["direction"],
                "short_hl": bool(_f(c_pos.get("hl_sign"), -1.0) < 0.0),
                "leg_notional_usd": notional,
                "spread_apr_pct": c_live_dir_apr,
                "l2_slip_bps": round(l2_slip, 2),
                "cost_usd": round(exit_cost_usd, 4),
                "round_trip_cost_usd": round(c_pos["cum_cost_usd"], 4),
                "hours_held": c_pos["hours_held"],
                "final_net_pnl_usd": final_net,
                "funding_pnl_usd": round(float(c_pos.get("cum_funding_usd", 0.0)), 4),
                "basis_pnl_usd": round(float(c_pos.get("cum_basis_mtm_usd", 0.0)), 4),
                "entry_spread_apr_pct": float(c_pos.get("entry_spread_apr_pct", 0.0)),
                "mae_bps": c_pos.get("mae_bps"),
                "mfe_bps": c_pos.get("mfe_bps"),
                "paid_back": paid_back_ok,
            }
        )
        finalize_closed_position_timeline(
            state_dir,
            strategy_id="cross_dex_paper",
            pair=f"{close_coin}@{c_dex}" if c_dex else close_coin,
            pos=c_pos,
            ts_ms=ts_ms,
            exit_reason=reason or "apr_decay",
            spot_1h_apr=c_live_dir_apr,
            ewma_24h_apr=_opt_f(c_pos.get("ewma_spread_apr_pct")),
            cum_funding_usd=float(c_pos.get("cum_funding_usd", 0.0)),
            cum_fees_usd=float(c_pos.get("cum_cost_usd", 0.0)),
            net_pnl_usd=final_net,
        )
        positions.pop(close_coin, None)
        closed_this_tick.add(close_coin)
        return True

    exit_blacklist = _resolve_canonical_blacklist(cfg, now_ms=ts_ms)
    for coin in (list(positions.keys()) if not nav_guard_triggered else []):
        pos = positions[coin]
        other_dex = str(pos.get("other_dex") or "lighter")
        venue_online = bool(hl_q) and bool(venue_quotes.get(other_dex))
        h = hl_q.get(coin)
        oth = (venue_quotes.get(other_dex) or {}).get(coin)
        exit_reason = ""
        coin_upper_ex = str(coin).strip().upper()
        coin_canon_ex = canonicalize_coin(coin_upper_ex).upper()
        pair_tag_ex = f"{coin_upper_ex}@{other_dex.strip().upper()}"
        if bool(pos.get("split_margin_leg_liquidated")):
            should_exit = True
            exit_reason = "split_margin_leg_liquidation"
        elif (
            coin_upper_ex in exit_blacklist
            or coin_canon_ex in exit_blacklist
            or pair_tag_ex in exit_blacklist
        ):
            should_exit = True
            exit_reason = "blacklisted_pair"
        elif not h or not oth:
            if not venue_online:
                # Venue feed outage: hold position untouched rather than force-closing on synthetic slippage.
                continue
            # Count missing observations in wall-clock ticks (>= 3.5 h apart), not invocations: manual
            # re-runs during a partial outage must not force-close a pair on synthetic slippage.
            pos["missing_streak"] = pc.advance_streak(
                pos.get("missing_streak"),
                qualifies=True,
                now_ms=ts_ms,
                min_spacing_hours=cfg.min_streak_spacing_hours,
            )
            missing_n = streak_count(pos["missing_streak"])
            pos["missing_quote_ticks"] = missing_n
            if missing_n < cfg.max_missing_ticks:
                continue
            should_exit = True
            exit_reason = "missing_market"
        else:
            pos["missing_quote_ticks"] = 0
            pos.pop("missing_streak", None)
            live_dir_apr = float(pos.get("live_spread_apr_pct", 0.0))
            pos_ewma = float(pos.get("ewma_spread_apr_pct", live_dir_apr))
            live_basis = float(pos.get("live_mark_basis_bps", 0.0))
            hours_held = float(pos.get("hours_held", 0.0))
            is_combo = pos.get("entry_type") == "basis_carry_combo"
            leg_ntl_chk = float(pos.get("leg_notional_usd", cfg.slot_notional_usd))
            est_exit_chk = float(pos.get("est_exit_cost_usd") or (leg_ntl_chk * 0.00035))
            paid_back_now = bool(pos.get("payback_achieved", False))
            bleed_8h_usd = leg_ntl_chk * (abs(min(0.0, live_dir_apr)) / 100.0) * (8.0 / cds.HOURS_PER_YEAR)
            expected_holding_loss_usd = (
                leg_ntl_chk
                * (max(0.0, -live_dir_apr) / 100.0)
                * (max(1.0, float(cfg.exit_review_window_hours)) / cds.HOURS_PER_YEAR)
            )
            cost_justified = expected_holding_loss_usd > max(0.0, float(cfg.exit_cost_bleed_ratio)) * est_exit_chk
            payback_lock_ok = paid_back_now or cfg.payback_bleed_exit_cost_ratio <= 0.0
            bleed_override = (
                cfg.payback_bleed_exit_cost_ratio > 0.0
                and live_dir_apr < 0.0
                and bleed_8h_usd > cfg.payback_bleed_exit_cost_ratio * est_exit_chk
            )
            should_exit = False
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
            prev_ewma_12 = float(
                pos.get("ewma_12h_apr_pct", pos.get("ewma_spread_apr_pct", pos.get("entry_spread_apr_pct", live_dir_apr)))
            )
            ewma_12h = alpha_12 * live_dir_apr + (1.0 - alpha_12) * prev_ewma_12
            pos["ewma_12h_apr_pct"] = round(ewma_12h, 4)
            if live_dir_apr < 0.0:
                step_h = hyst_dt_h
                pos["neg_carry_streak_hours"] = float(pos.get("neg_carry_streak_hours", 0.0)) + step_h
                pos["neg_carry_cum_bleed_usd"] = (
                    float(pos.get("neg_carry_cum_bleed_usd", 0.0))
                    + leg_ntl_chk * (abs(live_dir_apr) / 100.0) * (step_h / cds.HOURS_PER_YEAR)
                )
            else:
                pos["neg_carry_streak_hours"] = 0.0
                pos["neg_carry_cum_bleed_usd"] = 0.0
            est_pb_h = _f(pos.get("entry_breakeven_hours"), 0.0)
            if est_pb_h <= 0.0:
                est_rt_pb_usd = max(0.0, _f(pos.get("entry_cost_usd"), 0.0) + max(est_exit_chk, 0.0))
                entry_apr_pb = abs(_f(pos.get("entry_spread_apr_pct"), 0.0))
                hourly_carry_pb = leg_ntl_chk * (entry_apr_pb / 100.0) / cds.HOURS_PER_YEAR
                if est_rt_pb_usd > 0.0 and hourly_carry_pb > 1e-9:
                    est_pb_h = est_rt_pb_usd / hourly_carry_pb
            payback_min_hold_h = (
                min(72.0, float(cfg.min_payback_hold_mult) * est_pb_h)
                if (cfg.min_payback_hold_mult > 0.0 and est_pb_h > 0.0)
                else 0.0
            )
            eff_soft_min_hold_h = max(float(cfg.min_hold_hours_before_soft_exit), payback_min_hold_h)
            if live_dir_apr <= cfg.emergency_flip_apr_pct:
                should_exit = True
                exit_reason = f"hard_flip({live_dir_apr:+.1f}%)"
            elif cfg.enable_two_tier_exit_hysteresis and live_dir_apr <= 0.0:
                strict_24h_guard = (
                    cfg.min_hold_hours_before_soft_exit >= 24.0
                    or cfg.exit_ewma_half_life_hours >= 24.0
                )
                hold_window_ok = (not strict_24h_guard) or (hours_held >= eff_soft_min_hold_h)
                ewma_inverted_ok = ewma_12h < cfg.exit_ewma_apr_threshold
                hyst_payback_ok = (cfg.payback_bleed_exit_cost_ratio <= 0.0) or paid_back_now or bleed_override
                hyst_bleed_hit = (
                    hold_window_ok
                    and hyst_payback_ok
                    and ((not strict_24h_guard) or ewma_inverted_ok)
                    and float(pos.get("neg_carry_streak_hours", 0.0)) >= float(cfg.hysteresis_min_neg_hours)
                    and float(pos.get("neg_carry_cum_bleed_usd", 0.0))
                    >= cfg.hysteresis_bleed_exit_cost_ratio * max(est_exit_chk, 0.01)
                )
                hyst_ewma_hit = (
                    hold_window_ok
                    and hyst_payback_ok
                    and ewma_inverted_ok
                    and float(pos.get("neg_carry_streak_hours", 0.0)) >= float(cfg.hysteresis_min_neg_hours)
                    and (
                        not cfg.require_cost_or_ewma_for_soft_exit
                        or ewma_12h <= cfg.ewma_exit_apr_pct
                        or cost_justified
                        or float(pos.get("neg_carry_cum_bleed_usd", 0.0))
                        >= cfg.hysteresis_bleed_exit_cost_ratio * max(est_exit_chk, 0.01)
                    )
                )
                should_exit = bool(hyst_bleed_hit or hyst_ewma_hit)
                if should_exit:
                    exit_reason = f"hard_flip({live_dir_apr:+.1f}%)"
                elif live_dir_apr <= cfg.hard_flip_apr_pct:
                    pos["hard_flip_streak"] = pc.advance_streak(
                        pos.get("hard_flip_streak"),
                        qualifies=True,
                        now_ms=ts_ms,
                        min_spacing_hours=cfg.min_streak_spacing_hours,
                    )
                    if streak_count(pos["hard_flip_streak"]) >= max(1, cfg.hard_flip_confirm_ticks):
                        should_exit = True
                        exit_reason = f"hard_flip({live_dir_apr:+.1f}%)"
                else:
                    pos.pop("hard_flip_streak", None)
            else:
                if live_dir_apr <= cfg.hard_flip_apr_pct:
                    pos["hard_flip_streak"] = pc.advance_streak(
                        pos.get("hard_flip_streak"),
                        qualifies=True,
                        now_ms=ts_ms,
                        min_spacing_hours=cfg.min_streak_spacing_hours,
                    )
                    if streak_count(pos["hard_flip_streak"]) >= max(1, cfg.hard_flip_confirm_ticks):
                        should_exit = True
                        exit_reason = f"hard_flip({live_dir_apr:+.1f}%)"
                else:
                    pos.pop("hard_flip_streak", None)

                if not should_exit:
                    if pos_ewma <= cfg.ewma_exit_apr_pct:
                        pos["ewma_exit_streak"] = pc.advance_streak(
                            pos.get("ewma_exit_streak"),
                            qualifies=True,
                            now_ms=ts_ms,
                            min_spacing_hours=cfg.min_streak_spacing_hours,
                        )
                        should_exit = (
                            streak_count(pos["ewma_exit_streak"]) >= max(1, cfg.exit_confirm_ticks)
                            and hours_held >= eff_soft_min_hold_h
                            and (payback_lock_ok or bleed_override)
                        )
                        if should_exit:
                            exit_reason = f"apr_decay({live_dir_apr:+.1f}%)"
                    elif live_dir_apr < cfg.exit_apr_pct:
                        pos.pop("ewma_exit_streak", None)
                        pos["low_apr_streak"] = pc.advance_streak(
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
                        if is_combo:
                            if cfg.require_cost_or_ewma_for_soft_exit:
                                should_exit = confirm_ok and (
                                    (live_basis <= 1.0 and cost_justified) or hours_held >= cfg.combo_max_hold_hours
                                )
                            else:
                                should_exit = confirm_ok and (live_basis <= 1.0 or hours_held >= cfg.combo_max_hold_hours)
                            if should_exit:
                                exit_reason = (
                                    f"combo_converged({live_basis:+.1f}bps)"
                                    if live_basis <= 1.0
                                    else f"combo_max_hold({hours_held:.1f}h)"
                                )
                        else:
                            if cfg.require_cost_or_ewma_for_soft_exit:
                                should_exit = confirm_ok and cost_justified and (
                                    (payback_lock_ok and hours_held >= eff_soft_min_hold_h)
                                    or bleed_override
                                )
                            else:
                                neg_unblocked = live_dir_apr < 0.0 and cfg.payback_bleed_exit_cost_ratio <= 0.0
                                should_exit = confirm_ok and (
                                    (payback_lock_ok and (hours_held >= eff_soft_min_hold_h or neg_unblocked))
                                    or bleed_override
                                )
                            if should_exit:
                                exit_reason = f"apr_decay({live_dir_apr:+.1f}%)"
                    else:
                        pos.pop("ewma_exit_streak", None)
                        pos.pop("low_apr_streak", None)
                        should_exit = False

            # Sustained-negative-spread exit: prevent positions from bleeding clearly negative carry
            # (e.g. <= -10% APR) behind 24h soft-exit / hysteresis guards or slow 24h-half-life EWMA inertia.
            if not should_exit and float(cfg.sustained_negative_apr_pct) < 0.0:
                if live_dir_apr <= float(cfg.sustained_negative_apr_pct):
                    pos["sustained_neg_streak"] = pc.advance_streak(
                        pos.get("sustained_neg_streak"),
                        qualifies=True,
                        now_ms=ts_ms,
                        min_spacing_hours=cfg.min_streak_spacing_hours,
                    )
                    neg_streak_h = float(pos.get("neg_carry_streak_hours", 0.0))
                    sustained_ewma_collapsed = pos_ewma <= float(cfg.sustained_negative_ewma_max_apr_pct)
                    sustained_hyst_bleed_h = bool(
                        cfg.enable_two_tier_exit_hysteresis
                        and neg_streak_h
                        >= max(
                            float(cfg.sustained_negative_min_hold_hours),
                            float(cfg.hysteresis_min_neg_hours),
                        )
                    )
                    if (
                        streak_count(pos["sustained_neg_streak"]) >= max(1, int(cfg.sustained_negative_confirm_ticks))
                        and hours_held >= max(0.0, float(cfg.sustained_negative_min_hold_hours))
                        and (sustained_ewma_collapsed or sustained_hyst_bleed_h)
                    ):
                        should_exit = True
                        exit_reason = f"sustained_neg_spread({live_dir_apr:+.1f}%,ewma={pos_ewma:+.1f}%)"
                else:
                    pos.pop("sustained_neg_streak", None)
            elif should_exit:
                pos.pop("sustained_neg_streak", None)

            # Passive underwater ROE exit (evaluated uniformly across live_dir_apr regimes; resets on non-qualifying ticks)
            if not should_exit and cfg.enable_underwater_roe_exit:
                locked_cap_uw = max(
                    1.0,
                    _f(pos.get("margin_locked_usd"), 2.0 * leg_ntl_chk / max(cfg.per_leg_leverage, 1.0)),
                )
                eff_uw_apr = max(pos_ewma, live_dir_apr)
                live_roe_uw = (eff_uw_apr * leg_ntl_chk) / locked_cap_uw
                t0_bench_uw = (
                    float(cfg.reserve_benchmark_apr_pct)
                    if cfg.reserve_benchmark_apr_pct > 0.0
                    else (eff_idle_apr_pct if eff_idle_apr_pct > 0.0 else 10.42)
                )
                shortfall_14d_uw = (
                    max(0.0, t0_bench_uw - live_roe_uw)
                    / 100.0
                    * (14.0 / 365.0)
                    * locked_cap_uw
                )
                uw_shortfall_exceeds_cost = (
                    shortfall_14d_uw > max(1.0, float(cfg.underwater_roe_exit_cost_mult)) * max(est_exit_chk, 0.01)
                )
                uw_cost_ok = paid_back_now or uw_shortfall_exceeds_cost
                eff_uw_min_hold_h = max(1.0, float(cfg.underwater_roe_exit_min_hold_hours))
                if not (paid_back_now or uw_shortfall_exceeds_cost):
                    eff_uw_min_hold_h = max(eff_uw_min_hold_h, payback_min_hold_h)
                uw_qualifies = (
                    hours_held >= eff_uw_min_hold_h
                    and live_roe_uw < (t0_bench_uw - float(cfg.underwater_roe_exit_gap_apr_pct))
                    and uw_cost_ok
                )
                if uw_qualifies:
                    pos["underwater_roe_streak"] = pc.advance_streak(
                        pos.get("underwater_roe_streak"),
                        qualifies=True,
                        now_ms=ts_ms,
                        min_spacing_hours=cfg.min_streak_spacing_hours,
                    )
                    if streak_count(pos["underwater_roe_streak"]) >= max(1, cfg.exit_confirm_ticks):
                        should_exit = True
                        exit_reason = f"underwater_roe_exit({live_roe_uw:+.1f}%<{t0_bench_uw:.1f}%)"
                else:
                    pos.pop("underwater_roe_streak", None)
            elif should_exit:
                pos.pop("underwater_roe_streak", None)
        if should_exit:
            if (
                cfg.enable_settlement_timing_overlay
                and h is not None
                and not str(exit_reason or "").startswith(("hard_", "split_margin_", "missing_", "sustained_neg_"))
            ):
                defer_exit, _defer_rsn = evaluate_settlement_timing_overlay(
                    ts_ms,
                    hl_funding_apr_pct=float(h.funding_apr_pct),
                    is_entry=False,
                    short_hl=float(pos.get("hl_sign", -1.0)) < 0.0,
                    high_funding_apr_threshold=cfg.settlement_overlay_min_apr_pct,
                )
                if defer_exit:
                    continue
            _close_position(coin, exit_reason or "apr_decay")

    # 3. Scan multi-venue opportunities (Lighter + Extended) and update persistence streaks
    cand_frames: list[pd.DataFrame] = []
    for dex_name, v_q in venue_quotes.items():
        if not v_q:
            continue
        df_v = cds.scan_cross_dex_opportunities(
            hl_q,
            v_q,
            min_day_vol_usd=cfg.min_day_vol_usd,
            round_trip_fee_bps=2.0
            * (
                cfg.eff_hl_fee_bps
                + cfg.other_fee_bps(
                    dex_name,
                    is_maker=bool(
                        cfg.use_alo_maker_active
                        and cfg.use_other_maker_alo
                        and _other_supports_maker_alo(dex_name)
                    ),
                )
            ),
            bridge_rebalance_drag_bps=cfg.bridge_drag_bps,
        )
        if not df_v.empty:
            cand_frames.append(df_v)

    all_opps = (
        pd.concat(cand_frames, ignore_index=True).sort_values("spread_apr_pct", ascending=False)
        if cand_frames
        else pd.DataFrame()
    )

    ewma_apr_by_key: dict[str, float] = dict(state.get("ewma_apr_by_key") or {})
    spread_hist_by_key: dict[str, list[list[float]]] = {
        str(k): [[float(pt_row[0]), float(pt_row[1])] for pt_row in (v or []) if isinstance(pt_row, (list, tuple)) and len(pt_row) >= 2]
        for k, v in (state.get("spread_history_by_key") or {}).items()
    }
    hist_win = max(6, int(cfg.spread_history_window))
    min_hist_spacing_ms = effective_spacing_ms(cfg.min_streak_spacing_hours)
    qualifying_keys: list[str] = []
    if not all_opps.empty:
        alpha = max(0.05, min(1.0, float(cfg.ewma_alpha)))
        for r in all_opps.itertuples(index=False):
            key = f"{r.coin}@{r.other_dex}:{r.direction}"
            live_r_apr = float(r.spread_apr_pct)
            if not math.isfinite(live_r_apr):
                continue
            if not nav_guard_triggered:
                prev_ewma = ewma_apr_by_key.get(key)
                ewma_val = live_r_apr if prev_ewma is None else (alpha * live_r_apr + (1.0 - alpha) * float(prev_ewma))
                ewma_apr_by_key[key] = round(ewma_val, 4)

                s_hist = spread_hist_by_key.setdefault(key, [])
                if not s_hist or (ts_ms - int(s_hist[-1][0])) >= max(1, min_hist_spacing_ms):
                    s_hist.append([float(ts_ms), round(live_r_apr, 4)])
                    if len(s_hist) > hist_win:
                        del s_hist[:-hist_win]
            else:
                ewma_val = float(ewma_apr_by_key.get(key, live_r_apr))
            # Advance persistence streaks on live spread >= entry_apr_pct so EWMA warm-up and
            # persistence progress in parallel (matching CEXxDEX), while EWMA remains gated at entry.
            if live_r_apr >= cfg.entry_apr_pct:
                qualifying_keys.append(key)
    state["ewma_apr_by_key"] = ewma_apr_by_key
    state["spread_history_by_key"] = spread_hist_by_key
    if nav_guard_triggered or exit_only:
        new_streaks = dict(state.get("spread_streaks") or {})
        combo_streaks = dict(state.get("combo_streaks") or {})
    else:
        new_streaks = update_streak_map(
            state.get("spread_streaks") or {},
            qualifying_keys,
            now_ms=ts_ms,
            min_spacing_hours=cfg.min_streak_spacing_hours,
        )
        state["spread_streaks"] = new_streaks
        combo_keys: list[str] = []
        if cfg.enable_basis_carry_combo and not all_opps.empty:
            for r in all_opps.itertuples(index=False):
                if float(r.spread_apr_pct) >= cfg.combo_min_apr_pct:
                    combo_keys.append(f"{r.coin}@{r.other_dex}:{r.direction}")
        combo_streaks = update_streak_map(
            state.get("combo_streaks") or {},
            combo_keys,
            now_ms=ts_ms,
            min_spacing_hours=cfg.min_streak_spacing_hours,
        )
        state["combo_streaks"] = combo_streaks

    # 4. Evaluate candidates with Persistence Gate, Tight-L2 + Basis Gate, and H1 Basis+Carry Combo
    opened_coins: list[str] = []
    gated_stats = {
        "skipped_persistence": 0,
        "skipped_l2_slip": 0,
        "skipped_basis": 0,
        "skipped_breakeven": 0,
        "skipped_half_life": 0,
        "skipped_alo_safety": 0,
        "skipped_basis_source": 0,
        "skipped_7d_stability": 0,
        "skipped_ewma": 0,
        "skipped_premium_contradiction": 0,
        "skipped_oi": 0,
    }
    stability_cache: dict[str, tuple[float, float] | None] = {}
    tier0_bench_rot = (
        float(cfg.reserve_benchmark_apr_pct)
        if cfg.reserve_benchmark_apr_pct > 0.0
        else (eff_idle_apr_pct if eff_idle_apr_pct > 0.0 else 10.42)
    )

    def _has_rotatable_slot() -> bool:
        for p in positions.values():
            if p.get("split_margin_leg_liquidated"):
                continue
            if bool(p.get("payback_achieved")):
                return True
            if cfg.enable_underwater_slot_rotation and _is_underwater_rotatable_pos(
                p,
                tier0_apr_pct=tier0_bench_rot,
                default_slot_usd=cfg.slot_notional_usd,
                default_lev=cfg.per_leg_leverage,
                min_hold_h=cfg.underwater_rotate_min_hold_hours,
            ):
                return True
        return False

    if (
        not exit_only
        and not nav_guard_triggered
        and not all_opps.empty
        and (len(positions) < cfg.max_slots or _has_rotatable_slot())
    ):
        # Check top 30 candidates by spread UNIONED with any H1-combo candidates with strong favorable basis
        min_scan_apr = min(cfg.entry_apr_pct, cfg.combo_min_apr_pct) if cfg.enable_basis_carry_combo else cfg.entry_apr_pct
        elig_opps = all_opps[all_opps["spread_apr_pct"] >= min_scan_apr]
        top30 = elig_opps.head(30)
        if cfg.enable_basis_carry_combo and "favorable_basis_bps" in elig_opps.columns:
            combo_cands = elig_opps[
                (elig_opps["spread_apr_pct"] >= cfg.combo_min_apr_pct)
                & (elig_opps["favorable_basis_bps"] >= (cfg.combo_min_exec_basis_bps - 2.0))
            ]
            pool = pd.concat([top30, combo_cands], ignore_index=False)
            pool = pool[~pool.index.duplicated(keep="first")]
        else:
            pool = top30
        for r in pool.itertuples(index=False):
            if len(positions) >= cfg.max_slots and not _has_rotatable_slot():
                break
            coin = str(r.coin)
            other_dex = str(r.other_dex)
            direction = str(r.direction)
            short_hl = direction.startswith("Short HL")
            spread_apr = float(r.spread_apr_pct)
            if coin in positions or coin in closed_this_tick:
                continue
            coin_upper = str(coin).strip().upper()
            coin_canon = canonicalize_coin(coin_upper).upper()
            pair_tag_upper = f"{coin_upper}@{str(other_dex).strip().upper()}"
            if (
                coin_upper in exit_blacklist
                or coin_canon in exit_blacklist
                or pair_tag_upper in exit_blacklist
            ):
                record_gate_rejection(state, ts_ms=ts_ms, symbol=coin, venue=other_dex, apr_pct=spread_apr, reason="blacklisted_pair", detail="blacklisted_pair", direction=direction, short_hl=short_hl)
                continue

            h = hl_q[coin]
            oth = venue_quotes[other_dex][coin]
            if not (
                math.isfinite(h.mark_px)
                and h.mark_px > 0.0
                and math.isfinite(oth.mark_px)
                and oth.mark_px > 0.0
                and math.isfinite(spread_apr)
            ):
                continue
            if not cds.is_mark_price_parity_ok(h.mark_px, oth.mark_px):
                continue
            if cfg.min_other_oi_usd > 0.0:
                oth_oi = float(getattr(oth, "oi_usd", 0.0) or 0.0)
                if oth_oi > 0.0 and oth_oi < cfg.min_other_oi_usd:
                    gated_stats["skipped_oi"] += 1
                    record_gate_rejection(
                        state,
                        ts_ms=ts_ms,
                        symbol=coin,
                        venue=other_dex,
                        apr_pct=spread_apr,
                        reason="min_other_oi_usd",
                        detail=f"min_other_oi_usd:{oth_oi:.0f}<{cfg.min_other_oi_usd:.0f}",
                        direction=direction,
                        short_hl=short_hl,
                    )
                    continue
            streak_key = f"{coin}@{other_dex}:{direction}"
            ewma_apr = float(ewma_apr_by_key.get(streak_key, spread_apr))
            streak = streak_count(new_streaks.get(streak_key))
            combo_streak = streak_count(combo_streaks.get(streak_key))

            # Predicted funding / mark-oracle premium contradiction guard
            if h.oracle_px is not None and h.oracle_px > 0:
                hl_prem_bps = (h.mark_px - h.oracle_px) / h.oracle_px * 1e4
                if (short_hl and hl_prem_bps < -cfg.premium_contradiction_bps) or (
                    (not short_hl) and hl_prem_bps > cfg.premium_contradiction_bps
                ):
                    gated_stats["skipped_premium_contradiction"] += 1
                    record_gate_rejection(state, ts_ms=ts_ms, symbol=coin, venue=other_dex, apr_pct=spread_apr, reason="basis_gate", detail=f"prem={hl_prem_bps:.1f}bps", direction=direction, short_hl=short_hl)
                    continue

            # Quick mark-basis pre-filter before hitting L2 endpoints if persistence not yet met
            # Same directional denominator as cds.favorable_basis_bps / compute_book_mid_basis_bps
            # (other venue when short HL, HL when long HL) so the two bases are comparable.
            mark_basis_dir = (h.mark_px - oth.mark_px) / oth.mark_px * 1e4 if short_hl else (oth.mark_px - h.mark_px) / h.mark_px * 1e4
            combo_persist_ok = combo_streak >= max(1, int(cfg.combo_min_persistence_ticks))
            could_be_combo = (
                cfg.enable_basis_carry_combo
                and spread_apr >= cfg.combo_min_apr_pct
                and combo_persist_ok
                and mark_basis_dir >= (cfg.combo_min_exec_basis_bps - 2.0)
            )
            passes_persist = spread_apr >= cfg.entry_apr_pct and streak >= cfg.min_persistence_ticks
            soft_persist_base_ok = (
                eff_soft_persist_enabled
                and (not passes_persist)
                and (not could_be_combo)
                and len(positions) < cfg.max_slots
                and streak >= 1
                and spread_apr >= eff_soft_persist_hurdle_mult * cfg.entry_apr_pct
                and ewma_apr > 0.0
                and ((not cfg.use_ewma_entry_gate) or ewma_apr >= cfg.entry_apr_pct)
            )
            starter_roe_floor_pct = (
                _resolve_soft_persistence_tier0_roe_floor_pct(eff_idle_apr_pct, state_dir.parent)
                if soft_persist_base_ok
                else 0.0
            )
            starter_eff_spread_pre = min(spread_apr, ewma_apr) if ewma_apr > 0.0 else spread_apr
            starter_locked_roe_pre = starter_eff_spread_pre * (max(float(cfg.per_leg_leverage), 1.0) / 2.0)
            soft_persistence_starter_used = (
                soft_persist_base_ok and starter_locked_roe_pre >= starter_roe_floor_pct
            )
            if not (passes_persist or could_be_combo or soft_persistence_starter_used):
                if soft_persist_base_ok and starter_locked_roe_pre < starter_roe_floor_pct:
                    gated_stats["skipped_persistence"] += 1
                    record_gate_rejection(
                        state,
                        ts_ms=ts_ms,
                        symbol=coin,
                        venue=other_dex,
                        apr_pct=starter_locked_roe_pre,
                        reason="roe_hurdle",
                        detail=f"soft_persistence_below_tier0_roe({starter_locked_roe_pre:.2f}%<{starter_roe_floor_pct:.2f}%)",
                        direction=direction,
                        short_hl=short_hl,
                    )
                elif spread_apr >= cfg.entry_apr_pct or (
                    cfg.enable_basis_carry_combo and spread_apr >= cfg.combo_min_apr_pct and not combo_persist_ok
                ):
                    gated_stats["skipped_persistence"] += 1
                    record_gate_rejection(state, ts_ms=ts_ms, symbol=coin, venue=other_dex, apr_pct=spread_apr, reason="persistence", detail=f"streak={streak}", direction=direction, short_hl=short_hl)
                continue

            if cfg.enable_settlement_timing_overlay:
                defer_entry, defer_entry_rsn = evaluate_settlement_timing_overlay(
                    ts_ms,
                    hl_funding_apr_pct=float(h.funding_apr_pct),
                    is_entry=True,
                    short_hl=short_hl,
                    high_funding_apr_threshold=cfg.settlement_overlay_min_apr_pct,
                )
                if defer_entry:
                    record_gate_rejection(
                        state,
                        ts_ms=ts_ms,
                        symbol=coin,
                        venue=other_dex,
                        apr_pct=spread_apr,
                        reason="timing_gate",
                        detail=defer_entry_rsn,
                        direction=direction,
                        short_hl=short_hl,
                    )
                    continue

            raw_hl_book = get_book("hyperliquid", h.raw_symbol)
            raw_oth_book = get_book(other_dex, oth.raw_symbol)
            hb, ha = _split_raw_l2_book(raw_hl_book)
            ob, oa = _split_raw_l2_book(raw_oth_book)
            # When concave child slicing is active, child_clip_usd bounds individual child slices,
            # NOT the parent slot notional (prevents throttling a $5k slot down to $1.75k).
            max_entry_clip_usd = (
                cfg.slot_notional_usd
                if cfg.enable_concave_child_slicing
                else (
                    min(cfg.slot_notional_usd, cfg.child_clip_usd)
                    if cfg.child_clip_usd > 0.0
                    else cfg.slot_notional_usd
                )
            )
            if soft_persistence_starter_used:
                starter_notional = round(cfg.slot_notional_usd * eff_soft_persist_scale, 2)
                max_entry_clip_usd = min(max_entry_clip_usd, starter_notional)
            if cfg.max_leg_oi_share > 0.0:
                hl_oi_c = float(getattr(h, "oi_usd", 0.0) or 0.0)
                oth_oi_c = float(getattr(oth, "oi_usd", 0.0) or 0.0)
                pos_ois = [x for x in (hl_oi_c, oth_oi_c) if x > 0.0]
                if pos_ois:
                    oi_cap_usd = round(min(pos_ois) * float(cfg.max_leg_oi_share), 2)
                    if oi_cap_usd < min(cfg.min_adaptive_clip_usd, 500.0):
                        gated_stats["skipped_oi"] += 1
                        record_gate_rejection(
                            state,
                            ts_ms=ts_ms,
                            symbol=coin,
                            venue=other_dex,
                            apr_pct=spread_apr,
                            reason="min_oi_leg_cap",
                            detail=f"max_leg_oi_cap:{oi_cap_usd:.0f}<500",
                            direction=direction,
                            short_hl=short_hl,
                        )
                        continue
                    max_entry_clip_usd = min(max_entry_clip_usd, oi_cap_usd)
            eff_clip_usd = max_entry_clip_usd
            alo_order_clip_usd = eff_clip_usd
            maker_first_leg = ""
            concave_slice_count = 1
            concave_child_clip_usd = eff_clip_usd
            concave_exec_sec = 0.0
            exec_basis, l2_slip, full_ok = cds.compute_executable_cross_dex_entry_bps(
                hb, ha, ob, oa, short_hl=short_hl, clip_usd=eff_clip_usd
            )

            single_clip_cap = (
                min(max_entry_clip_usd, cfg.child_clip_usd)
                if cfg.child_clip_usd > 0.0
                else max_entry_clip_usd
            )
            # Try full-capacity concave child slicing BEFORE adaptive downsizing so a $5k slot is
            # sliced into N child clips spaced by 2*tau_replenish instead of permanently downsized.
            concave_selected = False
            if (
                cfg.enable_concave_child_slicing
                and (
                    not full_ok
                    or l2_slip is None
                    or exec_basis is None
                    or (not math.isfinite(l2_slip))
                    or (not math.isfinite(exec_basis))
                    or l2_slip > cfg.max_l2_slip_bps
                    or (cfg.child_clip_usd > 0.0 and eff_clip_usd > cfg.child_clip_usd + 1e-6)
                )
            ):
                hl_depth_5 = compute_top5_book_depth_usd(hb if short_hl else ha)
                oth_depth_5 = compute_top5_book_depth_usd(oa if short_hl else ob)
                min_top5 = min(hl_depth_5, oth_depth_5)
                if min_top5 > 0.0:
                    min_slice_floor = (
                        min(cfg.min_adaptive_clip_usd, 500.0, cfg.child_clip_usd)
                        if cfg.child_clip_usd > 0.0
                        else min(cfg.min_adaptive_clip_usd, 500.0)
                    )
                    slice_plan = plan_concave_child_slices(
                        max_entry_clip_usd,
                        min_top5,
                        eta=cfg.concave_impact_eta,
                        replenishment_half_life_sec=cfg.replenishment_half_life_sec,
                        max_exec_sec=cfg.max_slice_exec_sec,
                        min_slice_usd=min_slice_floor,
                        max_slice_impact_bps=cfg.max_l2_slip_bps,
                    )
                    interval_s = max(
                        1.0,
                        float(slice_plan.interval_sec) or (2.0 * max(1.0, float(cfg.replenishment_half_life_sec))),
                    )
                    max_n_time = max(1, int(math.floor(max(0.0, float(cfg.max_slice_exec_sec)) / interval_s)) + 1)
                    max_n_size = max(
                        1,
                        int(math.floor(max_entry_clip_usd / max(1.0, min_slice_floor))),
                    )
                    cap_n = min(8, max_n_time, max_n_size)
                    eta_c = max(0.35, min(0.85, float(cfg.concave_impact_eta)))
                    if (
                        slice_plan.feasible
                        and slice_plan.total_exec_sec <= cfg.max_slice_exec_sec + 1e-6
                    ):
                        start_n = max(2, int(slice_plan.num_slices))
                        if cfg.child_clip_usd > 0.0 and max_entry_clip_usd > cfg.child_clip_usd + 1e-6:
                            start_n = max(start_n, int(math.ceil(max_entry_clip_usd / cfg.child_clip_usd)))
                        for cand_n in range(start_n, cap_n + 1):
                            cand_child_clip = round(max_entry_clip_usd / cand_n, 2)
                            cand_exec_sec = round((cand_n - 1) * interval_s, 1)
                            if cand_exec_sec > cfg.max_slice_exec_sec + 1e-6:
                                break
                            cand_concave_bps = round(15.0 * ((cand_child_clip / min_top5) ** eta_c), 4)
                            if cand_concave_bps > cfg.max_l2_slip_bps:
                                continue
                            s_exec, s_slip, s_ok = cds.compute_executable_cross_dex_entry_bps(
                                hb, ha, ob, oa, short_hl=short_hl, clip_usd=cand_child_clip
                            )
                            if (
                                s_ok
                                and s_slip is not None
                                and s_exec is not None
                                and math.isfinite(s_slip)
                                and math.isfinite(s_exec)
                                and s_slip <= cfg.max_l2_slip_bps
                            ):
                                eff_clip_usd = round(slice_plan.target_notional_usd, 2)
                                alo_order_clip_usd = round(cand_child_clip, 2)
                                exec_basis = s_exec
                                l2_slip = round(max(float(s_slip), float(cand_concave_bps)), 4)
                                full_ok = True
                                concave_slice_count = cand_n
                                concave_child_clip_usd = round(cand_child_clip, 2)
                                concave_exec_sec = cand_exec_sec
                                concave_selected = True
                                break
                    # If full parent notional requires > cap_n child slices within max_slice_exec_sec,
                    # scale parent down to the largest feasible capped schedule (cap_n * child_clip_usd)
                    # rather than ever leaking an uncapped parent order > child_clip_usd.
                    if (
                        not concave_selected
                        and cfg.child_clip_usd > 0.0
                        and cap_n >= 2
                        and (cap_n * cfg.child_clip_usd) < max_entry_clip_usd
                    ):
                        capped_child = round(float(cfg.child_clip_usd), 2)
                        capped_parent = round(min(max_entry_clip_usd, cap_n * capped_child), 2)
                        capped_exec_sec = round((cap_n - 1) * interval_s, 1)
                        capped_concave_bps = round(15.0 * ((capped_child / min_top5) ** eta_c), 4)
                        if (
                            capped_exec_sec <= cfg.max_slice_exec_sec + 1e-6
                            and capped_concave_bps <= cfg.max_l2_slip_bps
                        ):
                            s_exec, s_slip, s_ok = cds.compute_executable_cross_dex_entry_bps(
                                hb, ha, ob, oa, short_hl=short_hl, clip_usd=capped_child
                            )
                            if (
                                s_ok
                                and s_slip is not None
                                and s_exec is not None
                                and math.isfinite(s_slip)
                                and math.isfinite(s_exec)
                                and s_slip <= cfg.max_l2_slip_bps
                            ):
                                eff_clip_usd = capped_parent
                                alo_order_clip_usd = capped_child
                                exec_basis = s_exec
                                l2_slip = round(max(float(s_slip), float(capped_concave_bps)), 4)
                                full_ok = True
                                concave_slice_count = cap_n
                                concave_child_clip_usd = capped_child
                                concave_exec_sec = capped_exec_sec
                                concave_selected = True

            # Hard invariant: when child_clip_usd > 0 and no multi-slice schedule was selected,
            # downsize strictly to single_clip_cap and re-verify L2 (never keep an uncapped parent order).
            if cfg.child_clip_usd > 0.0 and not concave_selected and alo_order_clip_usd > single_clip_cap + 1e-6:
                eff_clip_usd = single_clip_cap
                alo_order_clip_usd = single_clip_cap
                concave_child_clip_usd = single_clip_cap
                concave_slice_count = 1
                concave_exec_sec = 0.0
                exec_basis, l2_slip, full_ok = cds.compute_executable_cross_dex_entry_bps(
                    hb, ha, ob, oa, short_hl=short_hl, clip_usd=eff_clip_usd
                )

            if (
                not full_ok
                or l2_slip is None
                or exec_basis is None
                or (not math.isfinite(l2_slip))
                or (not math.isfinite(exec_basis))
                or l2_slip > cfg.max_l2_slip_bps
            ) and cfg.enable_adaptive_clip_sizing:
                seen_clips: set[float] = set()
                adaptive_min_clip = min(cfg.min_adaptive_clip_usd, single_clip_cap)
                adaptive_cands = [
                    max(adaptive_min_clip, round(single_clip_cap * sc, 2))
                    for sc in (1.0, 0.75, 0.50, 0.35, 0.25)
                ] + [2_500.0, 2_000.0, 1_500.0]
                for cand_clip in adaptive_cands:
                    cand_clip = max(adaptive_min_clip, min(single_clip_cap, cand_clip))
                    if cand_clip > single_clip_cap or cand_clip in seen_clips:
                        continue
                    seen_clips.add(cand_clip)
                    c_exec, c_slip, c_ok = cds.compute_executable_cross_dex_entry_bps(
                        hb, ha, ob, oa, short_hl=short_hl, clip_usd=cand_clip
                    )
                    if (
                        c_ok
                        and c_slip is not None
                        and c_exec is not None
                        and math.isfinite(c_slip)
                        and math.isfinite(c_exec)
                        and c_slip <= cfg.max_l2_slip_bps
                    ):
                        eff_clip_usd = cand_clip
                        alo_order_clip_usd = cand_clip
                        concave_child_clip_usd = cand_clip
                        concave_slice_count = 1
                        concave_exec_sec = 0.0
                        exec_basis, l2_slip, full_ok = c_exec, c_slip, c_ok
                        break
            use_alo_entry = cfg.use_alo_maker_active
            other_alo_allowed = bool(cfg.use_other_maker_alo and _other_supports_maker_alo(other_dex))
            oth_fee = cfg.other_fee_bps(other_dex, is_maker=False)
            oth_maker_fee = cfg.other_fee_bps(other_dex, is_maker=True)
            lvr_v = max(0.0, float(cfg.maker_subslot_lvr_bps))
            dual_l2_failed = (
                not full_ok
                or l2_slip is None
                or exec_basis is None
                or (not math.isfinite(l2_slip))
                or (not math.isfinite(exec_basis))
                or l2_slip > cfg.max_l2_slip_bps
            )
            if (
                cfg.enable_maker_first_legging
                and hb
                and ha
                and ob
                and oa
                and (dual_l2_failed or not (use_alo_entry and other_alo_allowed))
            ):
                def _safe_bbo_xd(bids_l: Any, asks_l: Any) -> tuple[float, float] | None:
                    if not isinstance(bids_l, (list, tuple)) or not isinstance(asks_l, (list, tuple)) or not bids_l or not asks_l:
                        return None
                    b0, a0 = bids_l[0], asks_l[0]
                    if not isinstance(b0, (list, tuple)) or not isinstance(a0, (list, tuple)) or len(b0) < 2 or len(a0) < 2:
                        return None
                    bp_v, ap_v = _opt_f(b0[0]), _opt_f(a0[0])
                    if bp_v is None or ap_v is None or bp_v <= 0.0 or ap_v <= 0.0 or bp_v > ap_v:
                        return None
                    return bp_v, ap_v

                hl_bbo_xd = _safe_bbo_xd(hb, ha)
                oth_bbo_xd = _safe_bbo_xd(ob, oa)
                if hl_bbo_xd is not None and oth_bbo_xd is not None:
                    hl_mid = 0.5 * (hl_bbo_xd[0] + hl_bbo_xd[1])
                    oth_mid = 0.5 * (oth_bbo_xd[0] + oth_bbo_xd[1])
                    mf_clips = [min(eff_clip_usd, single_clip_cap)]
                    if cfg.enable_adaptive_clip_sizing:
                        mf_min = min(cfg.min_adaptive_clip_usd, single_clip_cap)
                        for sc in (0.75, 0.50, 0.35, 0.25):
                            c_cl = max(mf_min, round(single_clip_cap * sc, 2))
                            if c_cl <= single_clip_cap and c_cl not in mf_clips:
                                mf_clips.append(c_cl)
                    for mf_clip in mf_clips:
                        best_mf: tuple[float, float, float, str] | None = None  # (total_one_way_cost, slip, basis, maker_leg)
                        # Option A: Passive Maker ALO first leg on Lighter/Extended (+ LVR) + immediate HL TAKER market hedge.
                        # On Lighter Standard, passive-first maker also avoids the 300ms taker last-look latency window.
                        if hl_mid > 0.0 and _other_supports_maker_alo(other_dex):
                            if short_hl:
                                hl_exec, hl_filled = cds.compute_book_vwap(hb, mf_clip)
                                oth_passive = oth_bbo_xd[0]
                                if hl_exec is not None and hl_filled >= mf_clip * 0.98 and oth_passive > 0.0:
                                    m_slip = max(0.0, (hl_mid - hl_exec) / hl_mid * 1e4)
                                    if m_slip + lvr_v <= cfg.max_l2_slip_bps:
                                        tot_cost_a = oth_maker_fee + lvr_v + cfg.hl_fee_bps + m_slip
                                        best_mf = (tot_cost_a, round(m_slip, 4), round((hl_exec - oth_passive) / oth_passive * 1e4, 4), other_dex)
                            else:
                                hl_exec, hl_filled = cds.compute_book_vwap(ha, mf_clip)
                                oth_passive = oth_bbo_xd[1]
                                if hl_exec is not None and hl_filled >= mf_clip * 0.98 and oth_passive > 0.0:
                                    m_slip = max(0.0, (hl_exec - hl_mid) / hl_mid * 1e4)
                                    if m_slip + lvr_v <= cfg.max_l2_slip_bps:
                                        tot_cost_a = oth_maker_fee + lvr_v + cfg.hl_fee_bps + m_slip
                                        best_mf = (tot_cost_a, round(m_slip, 4), round((oth_passive - hl_exec) / hl_exec * 1e4, 4), other_dex)
                        # Option B: Passive Maker ALO first leg on Hyperliquid (+ LVR) + immediate Lighter/Extended market hedge
                        if oth_mid > 0.0 and cfg.use_alo_maker_active:
                            lighter_taker_pen = 1.5 if other_dex == "lighter" else 0.0
                            if short_hl:
                                oth_exec, oth_filled = cds.compute_book_vwap(oa, mf_clip)
                                hl_passive = hl_bbo_xd[1]
                                if oth_exec is not None and oth_filled >= mf_clip * 0.98 and hl_passive > 0.0:
                                    m_slip = max(0.0, (oth_exec - oth_mid) / oth_mid * 1e4)
                                    if m_slip + lvr_v <= cfg.max_l2_slip_bps:
                                        tot_cost_b = cfg.hl_maker_fee_bps + lvr_v + oth_fee + m_slip + lighter_taker_pen
                                        cand_b = (tot_cost_b, round(m_slip, 4), round((hl_passive - oth_exec) / oth_exec * 1e4, 4), "hyperliquid")
                                        if best_mf is None or cand_b[0] < best_mf[0]:
                                            best_mf = cand_b
                            else:
                                oth_exec, oth_filled = cds.compute_book_vwap(ob, mf_clip)
                                hl_passive = hl_bbo_xd[0]
                                if oth_exec is not None and oth_filled >= mf_clip * 0.98 and hl_passive > 0.0:
                                    m_slip = max(0.0, (oth_mid - oth_exec) / oth_mid * 1e4)
                                    if m_slip + lvr_v <= cfg.max_l2_slip_bps:
                                        tot_cost_b = cfg.hl_maker_fee_bps + lvr_v + oth_fee + m_slip + lighter_taker_pen
                                        cand_b = (tot_cost_b, round(m_slip, 4), round((oth_exec - hl_passive) / hl_passive * 1e4, 4), "hyperliquid")
                                        if best_mf is None or cand_b[0] < best_mf[0]:
                                            best_mf = cand_b
                        if best_mf is not None:
                            eff_clip_usd = mf_clip
                            alo_order_clip_usd = mf_clip
                            concave_child_clip_usd = mf_clip
                            concave_slice_count = 1
                            concave_exec_sec = 0.0
                            _, l2_slip, exec_basis, maker_first_leg = best_mf
                            full_ok = True
                            break

            eff_l2_slip_cap = cfg.max_l2_slip_bps
            if (
                cfg.enable_dynamic_slip_payback_gate
                and (
                    not full_ok
                    or l2_slip is None
                    or exec_basis is None
                    or (not math.isfinite(l2_slip))
                    or (not math.isfinite(exec_basis))
                    or l2_slip > cfg.max_l2_slip_bps
                )
            ):
                disc_dyn = max(0.0, min(0.9, float(cfg.funding_mean_reversion_discount)))
                ref_apr_dyn = min(spread_apr, ewma_apr) if cfg.use_ewma_entry_gate else spread_apr
                hourly_bps_dyn = max(0.0, ref_apr_dyn * (1.0 - disc_dyn)) / (cds.HOURS_PER_YEAR * 100.0) * 1e4
                clip_scales = (1.0, 0.75, 0.50, 0.35, 0.25) if cfg.enable_adaptive_clip_sizing else (1.0,)
                if hourly_bps_dyn > 1e-9:
                    oth_eff_dyn = oth_maker_fee if (use_alo_entry and other_alo_allowed) else oth_fee
                    one_way_dyn = cfg.eff_hl_fee_bps + oth_eff_dyn
                    for sc in clip_scales:
                        dyn_min = min(cfg.min_adaptive_clip_usd, single_clip_cap)
                        cand_clip = (
                            single_clip_cap
                            if sc >= 1.0
                            else max(dyn_min, round(single_clip_cap * sc, 2))
                        )
                        if cand_clip > single_clip_cap:
                            continue
                        c_exec, c_slip, c_ok = cds.compute_executable_cross_dex_entry_bps(
                            hb, ha, ob, oa, short_hl=short_hl, clip_usd=cand_clip
                        )
                        if (
                            not c_ok
                            or c_slip is None
                            or c_exec is None
                            or (not math.isfinite(c_slip))
                            or (not math.isfinite(c_exec))
                            or c_slip > cfg.max_dynamic_l2_slip_bps
                        ):
                            continue
                        if use_alo_entry and other_alo_allowed:
                            eff_slip_dyn = 0.0
                        elif use_alo_entry and not _other_supports_maker_alo(other_dex):
                            rfq_dyn = _compute_one_leg_slip_bps(
                                ob, oa, is_sell=(not short_hl), clip_usd=cand_clip
                            )
                            eff_slip_dyn = rfq_dyn if rfq_dyn is not None else float(c_slip)
                        elif use_alo_entry:
                            eff_slip_dyn = 0.5 * float(c_slip)
                        else:
                            eff_slip_dyn = float(c_slip)
                        adv_basis_dyn = min(0.0, float(mark_basis_dir))
                        rt_bps_dyn = max(
                            1.0,
                            2.0 * one_way_dyn + cfg.bridge_drag_bps + 2.0 * eff_slip_dyn - max(-50.0, adv_basis_dyn),
                        )
                        pb_h_dyn = rt_bps_dyn / hourly_bps_dyn
                        if pb_h_dyn <= cfg.max_dynamic_slip_payback_hours:
                            eff_clip_usd = cand_clip
                            alo_order_clip_usd = cand_clip
                            concave_child_clip_usd = cand_clip
                            concave_slice_count = 1
                            concave_exec_sec = 0.0
                            exec_basis, l2_slip, full_ok = c_exec, c_slip, c_ok
                            eff_l2_slip_cap = max(cfg.max_l2_slip_bps, float(c_slip))
                            break

            hl_q_alo_pre: Any = None
            oth_q_alo_pre: Any = None
            if use_alo_entry and (
                not full_ok
                or l2_slip is None
                or exec_basis is None
                or (not math.isfinite(l2_slip))
                or (not math.isfinite(exec_basis))
            ):
                if maker_first_leg != other_dex:
                    hl_q_alo_pre = compute_passive_execution_quote(
                        coin,
                        "sell" if short_hl else "buy",
                        l2_book=raw_hl_book,
                        mid_px=h.mark_px,
                        notional_usd=eff_clip_usd,
                        max_inventory_usd=max(eff_clip_usd, 10_000.0),
                        maker_fee_bps=cfg.hl_maker_fee_bps,
                        urgency=cfg.passive_urgency,
                        horizon_sec=cfg.passive_horizon_sec,
                        reduce_only=False,
                        now_ms=ts_ms,
                    )
                    if (not hl_q_alo_pre.post_only_safe) or hl_q_alo_pre.halt_reason is not None:
                        gated_stats["skipped_alo_safety"] += 1
                        record_gate_rejection(state, ts_ms=ts_ms, symbol=coin, venue=other_dex, apr_pct=spread_apr, reason="alo_safety", detail=f"hl={hl_q_alo_pre.post_only_safe}/{hl_q_alo_pre.halt_reason}", direction=direction, short_hl=short_hl)
                        continue
                if other_alo_allowed and maker_first_leg != "hyperliquid":
                    oth_q_alo_pre = compute_passive_execution_quote(
                        coin,
                        "buy" if short_hl else "sell",
                        l2_book=raw_oth_book,
                        mid_px=oth.mark_px,
                        notional_usd=eff_clip_usd,
                        max_inventory_usd=max(eff_clip_usd, 10_000.0),
                        maker_fee_bps=oth_maker_fee,
                        urgency=cfg.passive_urgency,
                        horizon_sec=cfg.passive_horizon_sec,
                        reduce_only=False,
                        now_ms=ts_ms,
                    )
                    if (not oth_q_alo_pre.post_only_safe) or oth_q_alo_pre.halt_reason is not None:
                        gated_stats["skipped_alo_safety"] += 1
                        record_gate_rejection(state, ts_ms=ts_ms, symbol=coin, venue=other_dex, apr_pct=spread_apr, reason="alo_safety", detail=f"oth={oth_q_alo_pre.post_only_safe}/{oth_q_alo_pre.halt_reason}", direction=direction, short_hl=short_hl)
                        continue
            if (
                not full_ok
                or l2_slip is None
                or exec_basis is None
                or (not math.isfinite(l2_slip))
                or (not math.isfinite(exec_basis))
                or l2_slip > eff_l2_slip_cap
            ):
                gated_stats["skipped_l2_slip"] += 1
                _cd_fg = ["l2_slippage"]
                if not passes_persist:
                    _cd_fg.append("persistence")
                if cfg.use_ewma_entry_gate and ewma_apr < cfg.entry_apr_pct:
                    _cd_fg.append("ewma_gate")
                record_gate_rejection(
                    state,
                    ts_ms=ts_ms,
                    symbol=coin,
                    venue=other_dex,
                    apr_pct=spread_apr,
                    reason="l2_slippage",
                    detail=f"l2_slip={l2_slip}",
                    direction=direction,
                    short_hl=short_hl,
                    failed_gates=_cd_fg,
                )
                continue

            book_mid_basis = cds.compute_book_mid_basis_bps(hb, ha, ob, oa, short_hl=short_hl)
            bm_div_bps = (
                abs(book_mid_basis - mark_basis_dir)
                if (book_mid_basis is not None and math.isfinite(book_mid_basis))
                else float("inf")
            )
            eff_max_bm_div = float(cfg.max_book_mark_divergence_bps)
            if cfg.enable_adaptive_book_mark_div:
                exp_24h_carry_bps = max(0.0, float(spread_apr)) / 365.0 * 100.0
                eff_max_bm_div = min(
                    max(eff_max_bm_div, float(cfg.max_adaptive_book_mark_div_bps)),
                    max(eff_max_bm_div, 0.25 * exp_24h_carry_bps),
                )
            if (
                book_mid_basis is None
                or (not math.isfinite(book_mid_basis))
                or bm_div_bps > eff_max_bm_div
            ):
                gated_stats["skipped_basis_source"] += 1
                _bm_fg = ["book_mark_div"]
                if not passes_persist:
                    _bm_fg.append("persistence")
                if cfg.use_ewma_entry_gate and ewma_apr < cfg.entry_apr_pct:
                    _bm_fg.append("ewma_gate")
                record_gate_rejection(
                    state,
                    ts_ms=ts_ms,
                    symbol=coin,
                    venue=other_dex,
                    apr_pct=spread_apr,
                    reason="book_mark_div",
                    detail=f"div={bm_div_bps:.1f}bps>{eff_max_bm_div:.1f}bps" if math.isfinite(bm_div_bps) else "book_mark_div",
                    direction=direction,
                    short_hl=short_hl,
                    failed_gates=_bm_fg,
                )
                continue
            extra_bm_div_cost_bps = (
                max(0.0, bm_div_bps - float(cfg.max_book_mark_divergence_bps))
                if cfg.enable_adaptive_book_mark_div
                else 0.0
            )
            credited_basis = cds.credited_entry_basis_bps(exec_basis, mark_basis_dir)
            if not math.isfinite(credited_basis):
                gated_stats["skipped_basis"] += 1
                continue

            # Exact leg fees under Maker-First Legging vs standard execution:
            # Passive leg pays maker fee + maker_subslot_lvr_bps; market-hedged leg pays TAKER fee + L2 slip!
            if maker_first_leg == "hyperliquid":
                one_way_fee = cfg.hl_maker_fee_bps + lvr_v + oth_fee
            elif maker_first_leg == other_dex:
                one_way_fee = cfg.hl_fee_bps + oth_maker_fee + lvr_v
            else:
                one_way_fee = cfg.eff_hl_fee_bps + (oth_maker_fee if (use_alo_entry and other_alo_allowed) else oth_fee)
            venue_rt_fee_bps = 2.0 * one_way_fee + cfg.bridge_drag_bps
            combo_basis_floor = max(cfg.combo_min_exec_basis_bps, venue_rt_fee_bps)
            combo_ewma_ok = (
                (not cfg.combo_require_ewma_gate)
                or (not cfg.use_ewma_entry_gate)
                or (ewma_apr >= cfg.combo_min_apr_pct)
            )
            is_h1_combo = (
                cfg.enable_basis_carry_combo
                and spread_apr >= cfg.combo_min_apr_pct
                and combo_persist_ok
                and credited_basis >= combo_basis_floor
                and combo_ewma_ok
            )
            if not is_h1_combo:
                _post_fg: list[str] = []
                if not passes_persist:
                    _post_fg.append("persistence")
                if credited_basis < cfg.min_exec_basis_bps:
                    _post_fg.append("basis_gate")
                if (cfg.use_ewma_entry_gate and ewma_apr < cfg.entry_apr_pct) or (not combo_ewma_ok):
                    _post_fg.append("ewma_gate")
                if (
                    not passes_persist
                    and not combo_ewma_ok
                    and cfg.enable_basis_carry_combo
                    and spread_apr >= cfg.combo_min_apr_pct
                    and combo_persist_ok
                    and credited_basis >= combo_basis_floor
                ):
                    gated_stats["skipped_ewma"] += 1
                    record_gate_rejection(
                        state,
                        ts_ms=ts_ms,
                        symbol=coin,
                        venue=other_dex,
                        apr_pct=spread_apr,
                        reason="ewma_gate",
                        detail=f"combo_ewma={ewma_apr:.1f}%",
                        direction=direction,
                        short_hl=short_hl,
                        failed_gates=_post_fg,
                    )
                    continue
                if (not passes_persist) and (not soft_persistence_starter_used):
                    gated_stats["skipped_persistence"] += 1
                    record_gate_rejection(
                        state,
                        ts_ms=ts_ms,
                        symbol=coin,
                        venue=other_dex,
                        apr_pct=spread_apr,
                        reason="persistence",
                        detail=f"streak={streak}",
                        direction=direction,
                        short_hl=short_hl,
                        failed_gates=_post_fg,
                    )
                    continue
                if credited_basis < cfg.min_exec_basis_bps:
                    gated_stats["skipped_basis"] += 1
                    record_gate_rejection(
                        state,
                        ts_ms=ts_ms,
                        symbol=coin,
                        venue=other_dex,
                        apr_pct=spread_apr,
                        reason="basis_gate",
                        detail=f"basis={credited_basis:.2f}bps",
                        direction=direction,
                        short_hl=short_hl,
                        failed_gates=_post_fg,
                    )
                    continue

            if cfg.use_ewma_entry_gate and not is_h1_combo and ewma_apr < cfg.entry_apr_pct:
                gated_stats["skipped_ewma"] += 1
                record_gate_rejection(
                    state,
                    ts_ms=ts_ms,
                    symbol=coin,
                    venue=other_dex,
                    apr_pct=spread_apr,
                    reason="ewma_gate",
                    detail=f"ewma={ewma_apr:.1f}%",
                    direction=direction,
                    short_hl=short_hl,
                    failed_gates=["ewma_gate"],
                )
                continue

            entry_tif = "Alo" if (use_alo_entry or bool(maker_first_leg)) else "Ioc"
            entry_hl_limit_px: float | None = None
            entry_other_limit_px: float | None = None
            entry_alo_post_only_safe = False
            entry_alo_fill_prob: float | None = None
            if maker_first_leg == "hyperliquid":
                hl_q_alo = hl_q_alo_pre or compute_passive_execution_quote(
                    coin,
                    "sell" if short_hl else "buy",
                    l2_book=raw_hl_book,
                    mid_px=h.mark_px,
                    notional_usd=eff_clip_usd,
                    max_inventory_usd=max(eff_clip_usd, 10_000.0),
                    maker_fee_bps=cfg.hl_maker_fee_bps,
                    urgency=cfg.passive_urgency,
                    horizon_sec=cfg.passive_horizon_sec,
                    reduce_only=False,
                    now_ms=ts_ms,
                )
                if (not hl_q_alo.post_only_safe) or hl_q_alo.halt_reason is not None:
                    gated_stats["skipped_alo_safety"] += 1
                    record_gate_rejection(state, ts_ms=ts_ms, symbol=coin, venue=other_dex, apr_pct=spread_apr, reason="alo_safety", detail=f"hl={hl_q_alo.post_only_safe}/{hl_q_alo.halt_reason}", direction=direction, short_hl=short_hl)
                    continue
                entry_hl_limit_px = hl_q_alo.limit_px
                entry_alo_post_only_safe = bool(hl_q_alo.post_only_safe)
                entry_alo_fill_prob = round(float(hl_q_alo.fill_prob_est), 4)
                # Market-hedged other_dex leg incurs exact L2 sweep slippage (never zeroed out)
                exec_slip_bps = float(l2_slip)
            elif maker_first_leg == other_dex:
                oth_q_alo = oth_q_alo_pre or compute_passive_execution_quote(
                    coin,
                    "buy" if short_hl else "sell",
                    l2_book=raw_oth_book,
                    mid_px=oth.mark_px,
                    notional_usd=eff_clip_usd,
                    max_inventory_usd=max(eff_clip_usd, 10_000.0),
                    maker_fee_bps=oth_maker_fee,
                    urgency=cfg.passive_urgency,
                    horizon_sec=cfg.passive_horizon_sec,
                    reduce_only=False,
                    now_ms=ts_ms,
                )
                if (not oth_q_alo.post_only_safe) or oth_q_alo.halt_reason is not None:
                    gated_stats["skipped_alo_safety"] += 1
                    record_gate_rejection(state, ts_ms=ts_ms, symbol=coin, venue=other_dex, apr_pct=spread_apr, reason="alo_safety", detail=f"oth={oth_q_alo.post_only_safe}/{oth_q_alo.halt_reason}", direction=direction, short_hl=short_hl)
                    continue
                entry_other_limit_px = oth_q_alo.limit_px
                entry_alo_post_only_safe = bool(oth_q_alo.post_only_safe)
                entry_alo_fill_prob = round(float(oth_q_alo.fill_prob_est), 4)
                # Market-hedged Hyperliquid leg incurs exact L2 sweep slippage (never zeroed out)
                exec_slip_bps = float(l2_slip)
            elif use_alo_entry:
                hl_q_alo = hl_q_alo_pre or compute_passive_execution_quote(
                    coin,
                    "sell" if short_hl else "buy",
                    l2_book=raw_hl_book,
                    mid_px=h.mark_px,
                    notional_usd=alo_order_clip_usd,
                    max_inventory_usd=max(eff_clip_usd, 10_000.0),
                    maker_fee_bps=cfg.hl_maker_fee_bps,
                    urgency=cfg.passive_urgency,
                    horizon_sec=cfg.passive_horizon_sec,
                    reduce_only=False,
                    now_ms=ts_ms,
                )
                if (not hl_q_alo.post_only_safe) or hl_q_alo.halt_reason is not None:
                    gated_stats["skipped_alo_safety"] += 1
                    record_gate_rejection(state, ts_ms=ts_ms, symbol=coin, venue=other_dex, apr_pct=spread_apr, reason="alo_safety", detail=f"hl={hl_q_alo.post_only_safe}/{hl_q_alo.halt_reason}", direction=direction, short_hl=short_hl)
                    continue
                entry_hl_limit_px = hl_q_alo.limit_px
                entry_alo_post_only_safe = bool(hl_q_alo.post_only_safe)
                entry_alo_fill_prob = float(hl_q_alo.fill_prob_est)
                if other_alo_allowed:
                    oth_q_alo = oth_q_alo_pre or compute_passive_execution_quote(
                        coin,
                        "buy" if short_hl else "sell",
                        l2_book=raw_oth_book,
                        mid_px=oth.mark_px,
                        notional_usd=alo_order_clip_usd,
                        max_inventory_usd=max(eff_clip_usd, 10_000.0),
                        maker_fee_bps=oth_maker_fee,
                        urgency=cfg.passive_urgency,
                        horizon_sec=cfg.passive_horizon_sec,
                        reduce_only=False,
                        now_ms=ts_ms,
                    )
                    if (not oth_q_alo.post_only_safe) or oth_q_alo.halt_reason is not None:
                        gated_stats["skipped_alo_safety"] += 1
                        record_gate_rejection(state, ts_ms=ts_ms, symbol=coin, venue=other_dex, apr_pct=spread_apr, reason="alo_safety", detail=f"oth={oth_q_alo.post_only_safe}/{oth_q_alo.halt_reason}", direction=direction, short_hl=short_hl)
                        continue
                    entry_other_limit_px = oth_q_alo.limit_px
                    entry_alo_fill_prob = round(min(entry_alo_fill_prob, float(oth_q_alo.fill_prob_est)), 4)
                    exec_slip_bps = 0.0
                elif not _other_supports_maker_alo(other_dex):
                    rfq_entry_slip = _compute_one_leg_slip_bps(
                        ob, oa, is_sell=(not short_hl), clip_usd=eff_clip_usd
                    )
                    exec_slip_bps = rfq_entry_slip if rfq_entry_slip is not None else float(l2_slip)
                else:
                    exec_slip_bps = 0.5 * float(l2_slip)
            else:
                exec_slip_bps = float(l2_slip)

            entry_cost_bps = one_way_fee + cfg.bridge_drag_bps + exec_slip_bps
            if cfg.credit_entry_basis_in_breakeven:
                eff_exec_basis = (0.5 * credited_basis) if credited_basis > 0 else credited_basis
                basis_credit_bps = min(max(float(eff_exec_basis), -50.0), one_way_fee)
                est_rt_cost_bps = max(1.0, venue_rt_fee_bps + 1.0 * exec_slip_bps + extra_bm_div_cost_bps - basis_credit_bps)
            else:
                adverse_basis_bps = min(0.0, float(credited_basis))
                est_rt_cost_bps = max(1.0, venue_rt_fee_bps + 2.0 * exec_slip_bps + extra_bm_div_cost_bps - max(-50.0, adverse_basis_bps))
            disc = max(0.0, min(0.9, float(cfg.funding_mean_reversion_discount)))
            eff_spread_apr = max(0.0, spread_apr * (1.0 - disc))
            hourly_bps = eff_spread_apr / (cds.HOURS_PER_YEAR * 100.0) * 1e4
            be_hours = (est_rt_cost_bps / hourly_bps) if hourly_bps > 1e-9 else float("inf")
            eff_max_be = (
                float(cfg.max_breakeven_hours)
                if cfg.max_breakeven_hours is not None
                else (
                    float(cfg.max_breakeven_hours_taker)
                    if maker_first_leg in (other_dex, "hyperliquid")
                    else cfg.eff_max_breakeven_hours
                )
            )
            if (
                cfg.max_breakeven_hours is None
                and eff_max_be > 0.0
                and streak >= 2
                and (not soft_persistence_starter_used)
                and float(cfg.streak_relaxed_max_breakeven_hours) > eff_max_be
            ):
                eff_max_be = float(cfg.streak_relaxed_max_breakeven_hours)
            if eff_max_be > 0.0 and be_hours > eff_max_be:
                gated_stats["skipped_breakeven"] += 1
                record_gate_rejection(state, ts_ms=ts_ms, symbol=coin, venue=other_dex, apr_pct=spread_apr, reason="payback_gate", detail=f"be={be_hours:.1f}h>{eff_max_be:.1f}h", direction=direction, short_hl=short_hl)
                continue

            full_rt_cost_bps = max(
                est_rt_cost_bps,
                venue_rt_fee_bps + 2.0 * exec_slip_bps + extra_bm_div_cost_bps - max(-50.0, min(0.0, float(credited_basis))),
            )
            total_locked_capital_usd = 2.0 * (eff_clip_usd / max(cfg.per_leg_leverage, 1.0))
            expected_net_roe_apr = compute_carry_net_roe_apr(
                spread_apr_pct=spread_apr,
                leg_notional_usd=eff_clip_usd,
                total_locked_capital_usd=total_locked_capital_usd,
                rt_cost_bps=full_rt_cost_bps,
                amort_days=cfg.roe_hurdle_amort_days,
            )
            if expected_net_roe_apr <= 0.0:
                record_gate_rejection(
                    state,
                    ts_ms=ts_ms,
                    symbol=coin,
                    venue=other_dex,
                    apr_pct=expected_net_roe_apr,
                    reason="roe_hurdle",
                    detail=f"net_roe={expected_net_roe_apr:.2f}%<=0.0%(rt={full_rt_cost_bps:.1f}bps)",
                    direction=direction,
                    short_hl=short_hl,
                )
                continue
            if soft_persistence_starter_used:
                starter_eff_spread = min(spread_apr, ewma_apr) if ewma_apr > 0.0 else spread_apr
                starter_locked_cap = max(1.0, total_locked_capital_usd)
                starter_locked_roe_pct = starter_eff_spread * (eff_clip_usd / starter_locked_cap)
                starter_net_roe = compute_carry_net_roe_apr(
                    spread_apr_pct=starter_eff_spread,
                    leg_notional_usd=eff_clip_usd,
                    total_locked_capital_usd=starter_locked_cap,
                    rt_cost_bps=full_rt_cost_bps,
                    amort_days=cfg.roe_hurdle_amort_days,
                )
                if starter_locked_roe_pct < starter_roe_floor_pct or starter_net_roe < 0.0:
                    gated_stats["skipped_persistence"] += 1
                    below_tier0 = starter_locked_roe_pct < starter_roe_floor_pct
                    record_gate_rejection(
                        state,
                        ts_ms=ts_ms,
                        symbol=coin,
                        venue=other_dex,
                        apr_pct=starter_locked_roe_pct if below_tier0 else spread_apr,
                        reason="roe_hurdle" if below_tier0 else "persistence",
                        detail=(
                            f"soft_persistence_below_tier0_roe({starter_locked_roe_pct:.2f}%<{starter_roe_floor_pct:.2f}%)"
                            if below_tier0
                            else f"soft_persistence_neg_net_carry({starter_net_roe:.2f}%)"
                        ),
                        direction=direction,
                        short_hl=short_hl,
                    )
                    continue
            if cfg.min_roe_excess_over_reserve_apr_pct > 0.0:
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
                        venue=other_dex,
                        apr_pct=expected_net_roe_apr,
                        reason="roe_hurdle",
                        detail=f"net_roe={expected_net_roe_apr:.2f}%<hurdle={roe_hurdle_apr:.2f}%",
                        direction=direction,
                        short_hl=short_hl,
                    )
                    continue

            expected_hl_h = estimate_carry_half_life_hours(
                spread_hist_by_key.get(streak_key) or [],
                spread_apr=spread_apr,
                ewma_apr=ewma_apr,
                default_half_life_hours=cfg.default_expected_half_life_hours,
                explicit_half_life_hours=getattr(r, "expected_half_life_hours", None),
                entry_apr_pct=cfg.entry_apr_pct,
            )
            hl_to_be_ratio = expected_hl_h / max(be_hours, 1e-6)
            if cfg.min_half_life_to_breakeven_ratio > 0.0 and hl_to_be_ratio < cfg.min_half_life_to_breakeven_ratio:
                gated_stats["skipped_half_life"] += 1
                record_gate_rejection(
                    state,
                    ts_ms=ts_ms,
                    symbol=coin,
                    venue=other_dex,
                    apr_pct=spread_apr,
                    reason="half_life_gate",
                    detail=f"hl={expected_hl_h:.1f}h/be={be_hours:.1f}h={hl_to_be_ratio:.2f}<{cfg.min_half_life_to_breakeven_ratio:.2f}",
                    direction=direction,
                    short_hl=short_hl,
                )
                continue

            if cfg.require_7d_hl_funding_stability:
                other_apr_cur = float(getattr(oth, "funding_apr_pct", 0.0) or 0.0)
                other_driven_long_hl = (not short_hl) and other_apr_cur > 0.0
                hl_long_tol = max(20.0, 0.35 * other_apr_cur) if other_driven_long_hl else 5.0
                adverse_hl_leg = (short_hl and h.funding_apr_pct < -5.0) or (
                    (not short_hl) and h.funding_apr_pct > hl_long_tol
                )
                if adverse_hl_leg:
                    gated_stats["skipped_7d_stability"] += 1
                    record_gate_rejection(state, ts_ms=ts_ms, symbol=coin, venue=other_dex, apr_pct=spread_apr, reason="persistence", detail="7d_stability_cur", direction=direction, short_hl=short_hl)
                    continue
                if client is not None:
                    from .hl_spot_perp_arb import fetch_7d_funding_stability

                    if coin not in stability_cache:
                        stability_cache[coin] = fetch_7d_funding_stability(client, coin, ts_ms)
                    stab = stability_cache[coin]
                    if stab is not None:
                        med_7d, pos_7d = stab
                        same_sign_pct = pos_7d if short_hl else (100.0 - pos_7d)
                        adverse_med_7d = (short_hl and med_7d < -5.0) or ((not short_hl) and med_7d > hl_long_tol)
                        sign_check_fails = (not other_driven_long_hl) and (same_sign_pct < cfg.min_7d_hl_same_sign_share_pct)
                        if sign_check_fails or adverse_med_7d:
                            gated_stats["skipped_7d_stability"] += 1
                            record_gate_rejection(state, ts_ms=ts_ms, symbol=coin, venue=other_dex, apr_pct=spread_apr, reason="persistence", detail="7d_stability_hist", direction=direction, short_hl=short_hl)
                            continue

            if len(positions) >= cfg.max_slots:
                cand_streak_confirmed = streak >= 2 and (not soft_persistence_starter_used)
                rotatable_cands: list[tuple[str, dict[str, Any], bool]] = []
                for c_k, c_p in positions.items():
                    if c_p.get("split_margin_leg_liquidated"):
                        continue
                    is_uw_slot = bool(
                        cfg.enable_underwater_slot_rotation
                        and _is_underwater_rotatable_pos(
                            c_p,
                            tier0_apr_pct=tier0_bench_rot,
                            default_slot_usd=cfg.slot_notional_usd,
                            default_lev=cfg.per_leg_leverage,
                            min_hold_h=cfg.underwater_rotate_min_hold_hours,
                        )
                    )
                    if bool(c_p.get("payback_achieved")) or (is_uw_slot and cand_streak_confirmed):
                        rotatable_cands.append((c_k, c_p, is_uw_slot))
                if not rotatable_cands:
                    if not _has_rotatable_slot():
                        break
                    continue

                idle_apr_frac = max(0.0, float(eff_idle_apr_pct)) / 100.0

                def _pos_excess_annual_carry_usd(pos_d: dict[str, Any]) -> float:
                    p_ntl = max(1.0, float(pos_d.get("leg_notional_usd", cfg.slot_notional_usd) or cfg.slot_notional_usd))
                    p_apr = float(pos_d.get("live_spread_apr_pct", 0.0) or 0.0)
                    p_lev = max(float(pos_d.get("per_leg_leverage") or cfg.per_leg_leverage), 1.0)
                    p_margin = float(pos_d.get("margin_locked_usd") or (2.0 * p_ntl / p_lev))
                    return p_ntl * (p_apr * (1.0 - disc) / 100.0) - p_margin * idle_apr_frac

                worst_coin, worst_pos, worst_is_underwater = min(
                    rotatable_cands, key=lambda item: _pos_excess_annual_carry_usd(item[1])
                )
                old_leg_ntl = max(
                    1.0, float(worst_pos.get("leg_notional_usd", cfg.slot_notional_usd) or cfg.slot_notional_usd)
                )
                old_apr = float(worst_pos.get("live_spread_apr_pct", 0.0) or 0.0)
                uplift_apr = spread_apr - old_apr
                worst_dex = str(worst_pos.get("other_dex") or "lighter")
                old_margin_locked = float(
                    worst_pos.get("margin_locked_usd")
                    or (
                        2.0
                        * old_leg_ntl
                        / max(float(worst_pos.get("per_leg_leverage") or cfg.per_leg_leverage), 1.0)
                    )
                )
                new_pair_margin = 2.0 * eff_clip_usd / max(cfg.per_leg_leverage, 1.0)
                margin_delta = old_margin_locked - new_pair_margin
                old_annual_carry_usd = old_leg_ntl * (old_apr * (1.0 - disc) / 100.0)
                new_annual_carry_usd = (
                    eff_clip_usd * (spread_apr * (1.0 - disc) / 100.0) + margin_delta * idle_apr_frac
                )
                net_annual_uplift_usd = new_annual_carry_usd - old_annual_carry_usd
                worst_other_alo = bool(
                    cfg.use_alo_maker_active
                    and cfg.use_other_maker_alo
                    and _other_supports_maker_alo(worst_dex)
                )
                min_exit_slip_bps = 0.0 if worst_other_alo else 2.0
                old_exit_cost_usd = max(
                    _estimate_exit_cost_usd(cfg, worst_dex, old_leg_ntl, old_leg_ntl, worst_pos),
                    old_leg_ntl
                    * (
                        cfg.eff_hl_fee_bps
                        + cfg.other_fee_bps(worst_dex, is_maker=worst_other_alo)
                        + min_exit_slip_bps
                    )
                    * 1e-4,
                )
                new_entry_cost_usd = eff_clip_usd * entry_cost_bps * 1e-4
                switch_cost_usd = old_exit_cost_usd + new_entry_cost_usd
                switch_be_h = (
                    (switch_cost_usd / (net_annual_uplift_usd / cds.HOURS_PER_YEAR))
                    if net_annual_uplift_usd > 1e-9
                    else float("inf")
                )
                use_underwater_rot = bool(worst_is_underwater and cand_streak_confirmed)
                eff_sw_max_pb_h = min(24.0, float(cfg.switch_max_payback_hours)) if cfg.switch_max_payback_hours > 0 else 24.0
                if use_underwater_rot:
                    min_uw_rot_uplift = min(float(cfg.switch_uplift_apr_pct), 12.0)
                    if (
                        float(worst_pos.get("hours_held") or 0.0) < float(cfg.underwater_rotate_min_hold_hours)
                        or uplift_apr < min_uw_rot_uplift
                        or spread_apr <= tier0_bench_rot
                        or net_annual_uplift_usd <= 0.0
                        or switch_be_h > eff_sw_max_pb_h
                    ):
                        continue
                elif (
                    (not bool(worst_pos.get("payback_achieved")))
                    or uplift_apr < cfg.switch_uplift_apr_pct
                    or net_annual_uplift_usd <= 0.0
                    or switch_be_h > eff_sw_max_pb_h
                ):
                    continue
                sw_reason = (
                    f"opportunity_switch(+{uplift_apr:.1f}%->{coin},underwater)"
                    if (use_underwater_rot and not bool(worst_pos.get("payback_achieved")))
                    else f"opportunity_switch(+{uplift_apr:.1f}%->{coin})"
                )
                if not _close_position(worst_coin, sw_reason):
                    continue

            entry_type = "basis_carry_combo" if is_h1_combo else "carry_persistent"
            entry_cost_usd = eff_clip_usd * entry_cost_bps * 1e-4
            tick_costs_usd += entry_cost_usd
            pair_margin_locked = round(2.0 * eff_clip_usd / max(cfg.per_leg_leverage, 1.0), 4)
            raw_other_sym = str(getattr(oth, "raw_symbol", "") or "").strip()
            other_market_id = (
                (raw_other_sym.split(":", 1)[-1].strip() if ":" in raw_other_sym else raw_other_sym)
                if other_dex == "lighter"
                else ""
            )
            positions[coin] = {
                "coin": coin,
                "raw_hl_symbol": h.raw_symbol,
                "other_dex": other_dex,
                "raw_other_symbol": raw_other_sym or None,
                "entry_type": entry_type,
                "entry_mode": "soft_persistence_starter" if soft_persistence_starter_used else "standard",
                "slot_scale": round(eff_soft_persist_scale, 4) if soft_persistence_starter_used else 1.0,
                "direction": direction,
                "hl_sign": -1.0 if short_hl else 1.0,
                "leg_notional_usd": eff_clip_usd,
                "hl_qty": round(eff_clip_usd / h.mark_px, 8) if h.mark_px > 0 else 0.0,
                "other_qty": round(eff_clip_usd / oth.mark_px, 8) if oth.mark_px > 0 else 0.0,
                "hl_notional_usd": round(eff_clip_usd, 2),
                "other_notional_usd": round(eff_clip_usd, 2),
                "per_leg_leverage": cfg.per_leg_leverage,
                "margin_locked_usd": pair_margin_locked,
                "maker_first_leg": maker_first_leg,
                "opened_ms": ts_ms,
                "last_accrual_ms": ts_ms,
                "hours_held": 0.0,
                "entry_hl_px": h.mark_px,
                "entry_other_px": oth.mark_px,
                "last_hl_px": h.mark_px,
                "last_other_px": oth.mark_px,
                "entry_spread_apr_pct": spread_apr,
                "live_spread_apr_pct": spread_apr,
                "ewma_24h_apr_at_entry": round(float(ewma_apr), 4),
                "ewma_spread_apr_pct": round(float(ewma_apr), 4),
                "execution_tif": entry_tif,
                "limit_px": entry_hl_limit_px if entry_hl_limit_px is not None else entry_other_limit_px,
                "entry_hl_limit_px": entry_hl_limit_px,
                "entry_other_limit_px": entry_other_limit_px,
                "post_only_safe": entry_alo_post_only_safe,
                "entry_alo_fill_prob": entry_alo_fill_prob,
                "entry_l2_slip_bps": round(l2_slip, 2),
                "entry_exec_slip_bps": round(exec_slip_bps, 4),
                "concave_slice_count": int(concave_slice_count),
                "concave_child_clip_usd": round(concave_child_clip_usd, 2),
                "concave_exec_sec": round(concave_exec_sec, 1),
                "entry_one_way_fee_bps": round(one_way_fee, 4),
                "entry_exec_basis_bps": round(exec_basis, 2),
                "entry_book_mid_basis_bps": round(book_mid_basis, 2),
                "entry_credited_basis_bps": round(credited_basis, 2),
                "live_mark_basis_bps": round(mark_basis_dir, 2),
                "entry_breakeven_hours": round(be_hours, 1),
                "entry_expected_half_life_hours": round(expected_hl_h, 2),
                "entry_hl_to_breakeven_ratio": round(hl_to_be_ratio, 3),
                "entry_cost_usd": round(entry_cost_usd, 4),
                "cum_cost_usd": round(entry_cost_usd, 4),
                "cum_funding_usd": 0.0,
                "cum_basis_mtm_usd": 0.0,
                "net_pnl_usd": round(-entry_cost_usd, 4),
                "payback_achieved": False,
                "persistence_streak": streak,
                "combo_persistence_streak": combo_streak,
                "other_funding_interval_hours": round(
                    float(
                        getattr(oth, "funding_interval_h", None)
                        or (8.0 if other_dex in {"aster", "grvt"} else 1.0)
                    ),
                    2,
                ),
                "other_next_funding_ms": int(getattr(oth, "next_funding_ms", 0) or 0),
                "discrete_other_settlement": bool(
                    other_dex in {"aster", "grvt", "variational"}
                    and float(
                        getattr(oth, "funding_interval_h", None)
                        or (8.0 if other_dex in {"aster", "grvt"} else 1.0)
                    )
                    > 1.0
                ),
                "last_other_funding_rate_h": _f(oth.funding_rate_h, 0.0),
            }
            if other_dex == "lighter":
                positions[coin]["entry_lt_px"] = oth.mark_px  # legacy alias (Lighter only)
                positions[coin]["last_lt_px"] = oth.mark_px
                if other_market_id.isdigit():
                    positions[coin]["other_market_id"] = other_market_id
            est_exit = _estimate_exit_cost_usd(
                cfg, other_dex, eff_clip_usd, eff_clip_usd, positions[coin]
            )
            positions[coin]["est_exit_cost_usd"] = round(est_exit, 4)
            positions[coin]["liquidation_net_pnl_usd"] = round(-entry_cost_usd - est_exit, 4)
            opened_coins.append(f"{coin}@{other_dex}")
            hl_lim_valid = (
                float(entry_hl_limit_px)
                if (
                    entry_hl_limit_px is not None
                    and math.isfinite(float(entry_hl_limit_px))
                    and float(entry_hl_limit_px) > 0.0
                )
                else None
            )
            oth_lim_valid = (
                float(entry_other_limit_px)
                if (
                    entry_other_limit_px is not None
                    and math.isfinite(float(entry_other_limit_px))
                    and float(entry_other_limit_px) > 0.0
                )
                else None
            )
            if entry_tif == "Alo":
                hl_mark_fb = _f(h.mark_px, 0.0)
                oth_mark_fb = _f(oth.mark_px, 0.0)
                trade_hl_limit_px = hl_lim_valid if hl_lim_valid is not None else (hl_mark_fb if hl_mark_fb > 0.0 else None)
                trade_other_limit_px = (
                    oth_lim_valid if oth_lim_valid is not None else (oth_mark_fb if oth_mark_fb > 0.0 else None)
                )
                trade_limit_px = (
                    hl_lim_valid
                    if hl_lim_valid is not None
                    else (
                        oth_lim_valid
                        if oth_lim_valid is not None
                        else (trade_hl_limit_px if trade_hl_limit_px is not None else trade_other_limit_px)
                    )
                )
            else:
                trade_hl_limit_px = hl_lim_valid
                trade_other_limit_px = oth_lim_valid
                trade_limit_px = hl_lim_valid if hl_lim_valid is not None else oth_lim_valid
            trade_rows.append(
                {
                    "ts_ms": ts_ms,
                    "action": "OPEN",
                    "coin": coin,
                    "other_dex": other_dex,
                    "entry_type": entry_type,
                    "entry_mode": "soft_persistence_starter" if soft_persistence_starter_used else "standard",
                    "slot_scale": round(eff_soft_persist_scale, 4) if soft_persistence_starter_used else 1.0,
                    "execution_tif": entry_tif,
                    "limit_px": trade_limit_px,
                    "entry_hl_limit_px": trade_hl_limit_px,
                    "entry_other_limit_px": trade_other_limit_px,
                    "post_only_safe": entry_alo_post_only_safe,
                    "direction": direction,
                    "short_hl": bool(short_hl),
                    "leg_notional_usd": eff_clip_usd,
                    "spread_apr_pct": spread_apr,
                    "l2_slip_bps": round(l2_slip, 2),
                    "cost_usd": round(entry_cost_usd, 4),
                    "hours_held": 0.0,
                    "final_net_pnl_usd": round(-entry_cost_usd, 4),
                }
            )

    # 5. Update portfolio equity & persist atomically
    tick_net_pnl = tick_funding_usd + tick_basis_mtm_usd + tick_idle_yield_usd - tick_costs_usd
    raw_eq_xd = _f(state.get("equity_usd"), cfg.starting_capital_usd) + tick_net_pnl
    state["equity_usd"] = round(raw_eq_xd, 4) if math.isfinite(raw_eq_xd) else round(_f(state.get("equity_usd"), cfg.starting_capital_usd), 4)
    state["cum_funding_usd"] = round(float(state["cum_funding_usd"]) + tick_funding_usd, 4)
    state["cum_basis_mtm_usd"] = round(float(state["cum_basis_mtm_usd"]) + tick_basis_mtm_usd, 4)
    state["cum_costs_usd"] = round(float(state["cum_costs_usd"]) + tick_costs_usd, 4)
    if exit_only:
        state["last_risk_check_ms"] = prev_risk_ms if nav_guard_triggered else ts_ms
    else:
        state["last_tick_ms"] = prev_ms if nav_guard_triggered else ts_ms
    state["last_clamped_ms"] = ts_ms if nav_guard_triggered else 0
    state["nav_guard_triggered"] = nav_guard_triggered
    state["nav_guard_reason"] = nav_guard_reason
    state["nav_guard_pending_ms"] = nav_guard_pending
    state["nav_guard_pending_ret_pct"] = nav_guard_pending_ret
    state["positions"] = positions
    # Mark-to-liquidation NAV: what the book is worth if every open pair were closed now.
    est_exit_total = sum(_f(p.get("est_exit_cost_usd"), 0.0) for p in positions.values())
    state["est_exit_costs_usd"] = round(est_exit_total, 4)
    state["liquidation_equity_usd"] = round(_f(state.get("equity_usd"), cfg.starting_capital_usd) - est_exit_total, 4)
    gross_notional_usd = round(sum(_pair_gross_notional_usd(p) for p in positions.values()), 2)
    locked_margin_after = round(
        sum(
            _pair_gross_notional_usd(p) / max(_f(p.get("per_leg_leverage"), cfg.per_leg_leverage), 1.0)
            for p in positions.values()
        ),
        2,
    )
    gross_leverage = round(gross_notional_usd / max(_f(state.get("equity_usd"), cfg.starting_capital_usd), 1.0), 3)
    state["gross_notional_usd"] = gross_notional_usd
    state["margin_locked_usd"] = locked_margin_after
    state["gross_leverage"] = gross_leverage
    apply_idle_cash_reserve_sweep_to_state(
        state,
        now_ms=ts_ms,
        locked_capital_usd=locked_margin_after,
        equity_usd=float(state["equity_usd"]),
        reserve_apr_pct=eff_idle_apr_pct,
        tick_reserve_yield_usd=tick_idle_yield_usd,
        has_open_positions=bool(positions),
        margin_buffer_share=cfg.margin_buffer_share,
        prev_swept_usd=prev_swept,
        prev_last_idle_ms=last_idle_ms,
        signal_triggered=bool(opened_coins),
        nav_guard_triggered=nav_guard_triggered,
        enabled=True,
    )

    tick_row = {
        "ts_ms": ts_ms,
        "dt_hours": round(dt_hours, 3),
        "equity_usd": state["equity_usd"],
        "liquidation_equity_usd": state["liquidation_equity_usd"],
        "active_pairs": len(positions),
        "gross_notional_usd": gross_notional_usd,
        "gross_leverage": gross_leverage,
        "idle_cash_usd": state["idle_cash_usd"],
        "swept_treasury_usd": state["swept_treasury_usd"],
        "tick_funding_usd": round(tick_funding_usd, 4),
        "tick_basis_mtm_usd": round(tick_basis_mtm_usd, 4),
        "tick_costs_usd": round(tick_costs_usd, 4),
        "tick_reserve_yield_usd": round(tick_idle_yield_usd, 4),
        "tick_idle_yield_usd": round(tick_idle_yield_usd, 4),
        "tick_net_pnl_usd": round(tick_net_pnl, 4),
        "opened_count": len(opened_coins),
        "closed_count": sum(1 for t in trade_rows if t["action"] == "CLOSE"),
        "nav_guard_triggered": nav_guard_triggered,
    }
    from hl_quant.hl_telemetry_diagnostics import stamp_strategy_tick_artifacts

    stamp_strategy_tick_artifacts(state, trade_rows, cfg=cfg, ts_ms=ts_ms, tick_rows=[tick_row])
    # Append Parquet ledgers BEFORE committing state.json so a mid-write SIGTERM/error retries cleanly.
    _append_parquet(state_dir / "ticks.parquet", [tick_row])
    _append_parquet(state_dir / "trades.parquet", trade_rows)

    tmp_st = state_path.with_suffix(".tmp.json")
    tmp_st.write_text(json.dumps(state, indent=2), encoding="utf-8")
    tmp_st.replace(state_path)

    return {
        "status": "ok",
        "tick": tick_row,
        "state": state,
        "trades": trade_rows,
        "gated_stats": gated_stats,
        "markets_scanned": {
            "hyperliquid": len(hl_q),
            "lighter": len(lt_q),
            "extended": len(ext_q),
            "paradex": len(pdx_q),
            "dydx": len(dydx_q),
            "aster": len(aster_q),
            "variational": len(var_q),
            "grvt": len(grvt_q),
        },
    }


# --------------------------------------------------------------------------- Reporting


def format_cross_dex_paper_markdown(result: dict[str, Any]) -> str:
    st = result["state"]
    tk = result["tick"]
    gs = result.get("gated_stats") or {}
    ts = datetime.fromtimestamp(tk["ts_ms"] / 1000, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    start_cap = float(st["starting_capital_usd"])
    ret_pct = (float(st["equity_usd"]) / start_cap - 1.0) * 100.0 if start_cap > 0 else 0.0
    lines = [
        f"# Cross-DEX Paper Tracker v2 · Hyperliquid × Lighter × Extended ({ts})",
        "",
        f"- **Баланс Paper:** **${st['equity_usd']:,.2f}** (`{ret_pct:+.3f}%` от ${start_cap:,.0f}) · активных пар: **{tk['active_pairs']}** (gross `${tk['gross_notional_usd']:,.0f}`)",
        f"- **Накопленный PnL:** Funding `{st['cum_funding_usd']:+.2f}$` + Basis MTM `{st['cum_basis_mtm_usd']:+.2f}$` − L2/Fees `{st['cum_costs_usd']:.2f}$`",
        f"- **Фильтры v2 на тике:** отсеяно персистентностью `{gs.get('skipped_persistence', 0)}`, L2-слипом `>5 б.п.` `{gs.get('skipped_l2_slip', 0)}`, базисом `{gs.get('skipped_basis', 0)}` · активных серий спреда: `{len(st.get('spread_streaks') or {})}`",
        f"- **Статистика персистентности:** закрыто пар `{st['closed_pairs_count']}`, окупивших вход: `{st['payback_achieved_count']}`",
        "",
        "## Активные дельта-нейтральные пары (HL × Lighter × Extended)",
        "",
        "| Монета | Площадка / Тип | Направление | Live APR | L2 Slip | Exec Basis | Окуп. | Часов | Funding | Basis MTM | Net PnL |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for p in sorted(st["positions"].values(), key=lambda x: -float(x["live_spread_apr_pct"])):
        dex_tag = str(p.get("other_dex") or "lighter")
        mode_tag = "H1-Combo" if p.get("entry_type") == "basis_carry_combo" else "Carry"
        eb = p.get("entry_exec_basis_bps")
        eb_txt = f"{float(eb):+.1f} б.п." if eb is not None else "—"
        lines.append(
            f"| **{p['coin']}** | `{dex_tag}` · {mode_tag} | {p['direction']} | **{p['live_spread_apr_pct']:+.1f}%** | "
            f"{p['entry_l2_slip_bps']:.1f} б.п. | {eb_txt} | {p['entry_breakeven_hours']:.0f}ч | {p['hours_held']:.1f}ч | "
            f"{p['cum_funding_usd']:+.2f}$ | {p['cum_basis_mtm_usd']:+.2f}$ | **{p['net_pnl_usd']:+.2f}$** |"
        )
    return "\n".join(lines) + "\n"


def format_cross_dex_paper_telegram_rich_html(result: dict[str, Any]) -> str:
    st = result["state"]
    tk = result["tick"]
    dt = datetime.fromtimestamp(tk["ts_ms"] / 1000, tz=timezone.utc)
    date_str = dt.strftime("%d.%m.%Y")
    time_str = dt.strftime("%H:%M UTC")
    start_cap = float(st["starting_capital_usd"])
    ret_pct = (float(st["equity_usd"]) / start_cap - 1.0) * 100.0 if start_cap > 0 else 0.0
    dot = "🟢" if ret_pct >= 0 else "🔴"

    parts = [
        f"<h1>🔀 Cross-DEX Paper v2 (HL × Lighter × Extended) · {html.escape(date_str)}</h1>",
        (
            f"<p>{dot} <b>Депозит Paper ({html.escape(time_str)}):</b> ${st['equity_usd']:,.2f} ({ret_pct:+.3f}%)<br>"
            f"<b>Активных пар:</b> {tk['active_pairs']} · Funding {st['cum_funding_usd']:+.2f}$ · "
            f"Basis {st['cum_basis_mtm_usd']:+.2f}$ · L2/Fees −{st['cum_costs_usd']:.2f}$</p>"
        ),
    ]
    if st["positions"]:
        rows = [
            "<tr>"
            '<th align="left">Монета</th>'
            '<th align="left">Пара / Тип</th>'
            '<th align="right">Спред APR</th>'
            '<th align="right">Slip L2</th>'
            '<th align="right">Net PnL</th>'
            "</tr>"
        ]
        for p in sorted(st["positions"].values(), key=lambda x: -float(x["live_spread_apr_pct"])):
            dex_s = {
                "extended": "EXT",
                "paradex": "PDX",
                "dydx": "DYDX",
                "aster": "AST",
                "variational": "VAR",
                "grvt": "GRVT",
                "lighter": "LT",
            }.get(str(p.get("other_dex") or "lighter").lower(), str(p.get("other_dex") or "LT").upper()[:4])
            short_dir = f"Шорт HL / Лонг {dex_s}" if float(p["hl_sign"]) < 0 else f"Лонг HL / Шорт {dex_s}"
            if p.get("entry_type") == "basis_carry_combo":
                short_dir += " (H1)"
            p_dot = "🟢" if float(p["net_pnl_usd"]) >= 0 else "🔴"
            rows.append(
                "<tr>"
                f'<td align="left"><b>{html.escape(p["coin"])}</b></td>'
                f'<td align="left">{html.escape(short_dir)}</td>'
                f'<td align="right"><b>{p["live_spread_apr_pct"]:+.1f}%</b></td>'
                f'<td align="right">{p["entry_l2_slip_bps"]:.1f} б.п.</td>'
                f'<td align="right">{p_dot} {p["net_pnl_usd"]:+.2f}$</td>'
                "</tr>"
            )
        parts.append('<table bordered striped>' + "".join(rows) + "</table>")

    parts.append("<footer>Read-only L2 v2: Persistence Gate + Slip ≤ 5 б.п. + H1 Basis+Carry (HL × Lighter × Extended)</footer>")
    return "".join(parts)
