"""Pure mathematical Avellaneda–Stoikov and logit-outcome MM quoting engines.

Zero external I/O, network, adapter, storage, or scheduler imports. The hot path
(:func:`compute_as_quotes`) is designed for ``< 20 us`` p50 CPU latency using
only O(1) scalar arithmetic and ``hl_quant.domain.instruments`` lookups.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any, Protocol

from hl_quant.alpha.mm.toxicity import (
    compute_informed_flow_surcharge,
    evaluate_dvol_mm_guard,
)
from hl_quant.domain.instruments import (
    HIP3_GROWTH_MAKER_FEE_BPS,
    is_crypto_dvol_sensitive_coin,
    is_hip3_growth_market,
    is_hip3_us_equity as _is_hip3_us_equity_ticker,
)
from hl_quant.hl_mm_ev_model import (
    ConditionalMMCalibration,
    ConditionalMMContext,
    classify_session_bucket,
    classify_vol_regime,
    optimize_quote_ev_half_spread,
)

__all__ = [
    "ASParams",
    "AssetSpecLike",
    "L2BookSnapshot",
    "MMQuoteDecision",
    "OutcomeQuoteDecision",
    "compute_adaptive_action_interval_ms",
    "compute_as_quotes",
    "compute_logit_outcome_quotes",
    "reduce_only_is_valid",
]

_DEFAULT_COMPRESSED_MAJORS: tuple[str, ...] = ("BTC", "ETH", "SOL", "HYPE")
_POW10: tuple[float, ...] = (1.0, 10.0, 100.0, 1_000.0, 10_000.0, 100_000.0, 1_000_000.0)


class AssetSpecLike(Protocol):
    """Minimal structural contract satisfied by ``AssetSpec`` and ``InstrumentSpec``."""

    @property
    def sz_decimals(self) -> int: ...

    @property
    def growth_mode(self) -> bool: ...


# --------------------------------------------------------------------------- Pure Hyperliquid precision helpers


def _round_hl_price(px: float, sz_decimals: int, *, side: str = "buy") -> float:
    """Round price to Hyperliquid perp precision: <=5 sig figs and <= 6 - szDecimals decimals.

    For post-only safety, buys round down (never cross ask) and sells round up (never cross bid).
    """
    if not math.isfinite(px) or px <= 0.0:
        raise ValueError(f"invalid price {px}")
    max_dec = max(0, 6 - int(sz_decimals))
    if px >= 100_000.0:
        return float(math.floor(px) if side == "buy" else math.ceil(px))
    sig_dec = max(0, 4 - math.floor(math.log10(px)))
    decimals = max_dec if max_dec < sig_dec else sig_dec
    factor = _POW10[decimals] if decimals <= 6 else 10.0**decimals
    if side == "buy":
        rounded = math.floor(px * factor + 1e-12) / factor
        if rounded <= 0.0:
            raise ValueError(f"price {px} rounds to 0 at sz_decimals={sz_decimals}")
        return rounded
    return math.ceil(px * factor - 1e-12) / factor


def _round_hl_size(sz: float, sz_decimals: int) -> float:
    """Round base-asset size down to ``sz_decimals`` decimal places."""
    if not math.isfinite(sz) or sz <= 0.0:
        return 0.0
    sz_d = int(sz_decimals)
    factor = _POW10[sz_d] if 0 <= sz_d <= 6 else 10.0**sz_d
    return math.floor(sz * factor + 1e-12) / factor


def _hl_price_tick(px: float, sz_decimals: int) -> float:
    """Minimum Hyperliquid perp price tick at ``px`` for ``sz_decimals``."""
    if not math.isfinite(px) or px <= 0:
        return 1e-6
    if px >= 100_000:
        return 1.0
    max_dec = max(0, 6 - int(sz_decimals))
    sig_dec = max(0, 4 - math.floor(math.log10(px)))
    return float(10.0 ** (-min(max_dec, sig_dec)))


def reduce_only_is_valid(side: str, sz: float, account_position_sz: float) -> bool:
    """True when a ``side`` order of ``sz`` only reduces the signed *account* position."""
    if sz <= 0:
        return False
    return (account_position_sz >= sz - 1e-12) if side == "sell" else (account_position_sz <= -sz + 1e-12)


# --------------------------------------------------------------------------- Data models


@dataclass(frozen=True, slots=True)
class ASParams:
    """Scale-invariant Avellaneda–Stoikov parameters (prices/vol in basis points)."""

    gamma: float = 0.03  # Inventory risk aversion (1/bp)
    kappa: float = 0.35  # Arrival intensity decay (1/bp); small gamma -> spread ~ 2/kappa = 5.7 bps
    horizon_sec: float = 30.0  # Effective inventory holding horizon tau (seconds)
    default_sigma_bps: float = 10.0  # Cold-start horizon volatility before EWMA warms up
    vol_half_life_sec: float = 30.0  # EWMA half-life for realized volatility
    min_sigma_bps: float = 4.0  # Floor on effective horizon volatility
    max_sigma_bps: float = 40.0  # Cap on volatility plugged into spread formula
    vol_halt_sigma_bps: float = 65.0  # Hard circuit breaker: halt quoting above this horizon vol
    obi_tilt_bps: float = 2.0  # Microstructure fair-price tilt from top-5 OBI in [-1, 1]
    maker_fee_bps: float = 1.5  # Hyperliquid Tier-0 perp maker fee
    min_edge_bps: float = 1.0  # Minimum required gross edge per side above maker fee
    min_half_spread_bps: float = 2.5  # Absolute floor on half-spread (bps)
    max_half_spread_bps: float = 60.0  # Ceiling on half-spread (bps)
    clamp_to_bbo: bool = True  # Enforce bid <= best_bid and ask >= best_ask for strict ALO
    base_order_usd: float = 30.0  # Base quote size per side in USD
    max_inventory_usd: float = 100.0  # Hard per-coin net inventory cap in USD
    min_order_usd: float = 15.0  # Minimum notional per order (HL min ~$10)
    requote_threshold_bps: float = 1.0  # Deadband to preserve queue priority
    max_book_spread_bps: float = 25.0  # Halt quoting if L2 book spread exceeds this
    min_book_spread_bps: float = 0.0  # Minimum book spread required to quote (0 = disabled for backward compat)
    exclude_compressed_majors: bool = False  # Exclude compressed-spread majors (BTC/ETH/SOL/HYPE) when spread < min
    compressed_major_coins: tuple[str, ...] = _DEFAULT_COMPRESSED_MAJORS
    max_session_drawdown_usd: float = 10.0  # Hard session PnL stop-loss
    adverse_markout_widen_bps: float = -8.0  # Widen spreads 1.5x if rolling markout falls below this
    adverse_markout_halt_bps: float = -20.0  # Halt quoting if rolling markout collapses below this
    enable_markout_spread_widening: bool = True  # Widen min half-spread floor on negative rolling 5s markout
    markout_widen_trigger_bps: float = -1.0  # Rolling 5s markout (bps) below which spread floor widens
    markout_widen_slope: float = 0.5  # Half-spread widening (bps) per 1 bps markout below trigger
    markout_widen_max_bps: float = 3.0  # Max additive markout-based half-spread widening (bps)
    lead_beta: float = 0.60  # Cross-exchange CEX lead-lag weight into fair price
    lead_pull_bps: float = 2.0  # Pull exposed side immediately if CEX jumps >= this many bps vs basis
    max_lead_shift_bps: float = 15.0  # Cap on lead-lag fair-price shift
    portfolio_beta_coupling: float = 0.25  # Cross-asset inventory beta spill in multi-coin MM
    funding_overlay_apr_threshold: float = 25.0  # Trigger :59->:05 quote skew when |funding APR| >= 25%
    funding_overlay_skew_bps: float = 2.5  # Bearish fair-price tilt (bps) across :59->:05 settlement window
    continuous_funding_skew_beta: float = 0.0  # Continuous funding-drift reservation tilt (-beta * funding_1h_bps)
    max_continuous_funding_skew_bps: float = 3.0  # Hard cap on continuous funding fair-price tilt (bps)
    vpin_window_sec: float = 60.0  # Rolling trade-flow toxicity window (seconds)
    vpin_min_volume_usd: float = 500.0  # Minimum notional flow before VPIN widens spreads
    vpin_widen_threshold: float = 0.75  # |V_buy - V_sell| / (V_buy + V_sell) trigger for 1.35x toxic spread + explicit cancel
    api_budget_free_buffer_reqs: int = 40  # Initial free requests before adaptive rate-limit throttle engages
    hip3_growth_mode: bool = False  # HIP-3 Growth Mode (-90% fee/volume tier: 0.30 bps maker fee at deployerFeeScale=1.0)
    deployer_fee_scale: float | None = None  # Exact per-asset HIP-3 deployerFeeScale (None defaults to 1.0 -> 0.30 bps)
    max_quoting_half_spread_bps: float = 0.0  # Pause quoting if required half-spread exceeds this (0 = disabled)
    max_quoting_half_spread_book_mult: float = 0.0  # > 0 scales wide-spread pause cap to mult * rolling_median_half_spread_bps
    max_quoting_half_spread_hard_cap_bps: float = 20.0  # Absolute ceiling (bps) for relative wide-spread pause cap
    require_fresh_calibration: bool = False  # Hard-gate: pause quoting if calibration_age_min is None, stale, or not ok
    paper_adverse_pause_bps: float = 0.0  # Pause paper quoting if rolling markout <= this after >= 6 fills (CLI sets -5.0)
    paper_adverse_pause_cooldown_min: float = 0.0  # > 0 enables auto-recovery after cooldown (decays stale EWMA markout & probes at 0.5x size)
    us_open_toxicity_mult: float = 1.0  # > 1.0 widens HIP-3 quotes during US equity cash open (13:30-14:30 UTC)
    tkan_tilt_weight: float = 1.0  # Weight applied to T-KAN +5s microprice tilt (bps)
    tkan_halt_on_decay: bool = False  # Halt quoting when T-KAN rolling +5s IC monitor reports decay
    fee_scale_min_book_spread: bool = True  # Scale min_book_spread_bps to max(0.8, 2*maker_fee+0.5) on HIP-3 Growth Mode
    tighten_unloading_quote_on_inventory: bool = False  # Keep inventory-unloading quote tight near BBO (1-2 bps) instead of toxic widening
    hip3_growth_only: bool = False  # Restrict quoting strictly to HIP-3 Growth Mode (0.30 bps) unless standard maker_fee_bps <= 0.0
    quote_refresh_ms: float = 350.0  # Target sub-second quote refresh cadence (ms) for paper/WS loops
    normal_vol_toxicity_mult: float = 1.0  # > 1.0 widens spreads during normal_vol regime (sigma >= 8 bps)
    high_vol_toxicity_mult: float = 1.0  # > 1.0 widens spreads during high_vol regime (sigma >= 20 bps)
    pause_on_high_vol: bool = False  # Pause MM quoting during high_vol regime (focus on low_vol/off_hours)
    pause_on_us_open: bool = False  # Pause MM quoting during us_open session instead of widening
    pause_on_us_open_equities: bool = False  # Pause US equity HIP-3 tickers during 09:30-10:30 ET cash open
    pause_on_weekend_equities: bool = False  # Pause non-crypto HIP-3 TradFi tickers during weekend off-hours
    require_book_half_spread_ge_calibrated: bool = False  # Gate quoting on median_book_half_spread_bps >= calibrated_min_half_spread_bps
    funding_target_inventory_share: float = 0.0  # > 0 shifts target inventory q*_fund toward funding-receiving side (up to share * max_inventory_usd)
    funding_target_inventory_min_apr_pct: float = 10.0  # Minimum |funding APR| (%) to activate target inventory shift q*_fund
    high_vol_relative_mult: float = 0.0  # > 0 triggers scale-invariant high_vol pause when sigma_tau >= mult * baseline_sigma_tau
    tkan_asymmetric_widen_mult: float = 0.0  # > 0 asymmetrically widens the vulnerable side proportional to |tkan_shift|
    enable_hip3_growth_lead_widening: bool = False  # Enable soft cross-builder/oracle lead-lag widening on HIP-3 Growth markets
    enable_ws_queue_touch_fills: bool = False  # Enable non-adverse passive queue-touch fills in run_mm_paper_ws_loop
    asset_vol_warn_sigma_1s_bps: float = 0.0  # Non-crypto HIP-3 1s vol warn threshold (bps) -> 2.0x spread + 0.25x inv cap (0 = disabled)
    asset_vol_halt_sigma_1s_bps: float = 0.0  # Non-crypto HIP-3 1s vol halt threshold (bps) -> asset_vol_halt (0 = disabled)
    asia_toxicity_mult: float = 1.0  # > 1.0 widens spreads during Asia session (00:00-08:00 UTC)
    weekend_spread_mult: float = 1.0  # > 1.0 widens spreads during weekend session
    max_quote_age_sec: float = 0.0  # > 0 enforces ceiling (<= 2.0s) on quote_refresh_ms / quote lifetime
    fast_scratch_age_sec: float = 0.0  # > 0 ramps inventory skew once held >= age_sec (e.g. 12.0s)
    fast_scratch_skew_mult: float = 2.5  # Max inventory reservation skew multiplier under fast-scratch
    pause_on_normal_vol: bool = False  # Negative-EV guard: pause MM quoting during normal_vol regime (sigma >= 8 bps)
    pause_on_weekend: bool = False  # Negative-EV guard: pause MM quoting during weekend session
    asia_size_mult: float = 1.0  # > 1.0 boosts quote order sizing during positive-EV Asia session (00:00-08:00 UTC)
    tkan_ic_priority_threshold: float = 0.05  # T-KAN +5s IC threshold for priority quote sizing
    tkan_ic_priority_size_mult: float = 1.0  # > 1.0 boosts quote order sizing when tkan_alpha_ic > threshold

    @classmethod
    def retargeted_hip3_growth(cls, **overrides: Any) -> ASParams:
        """Preset retargeted off base-tier BTC/ETH/SOL/HYPE onto HIP-3 Growth Mode & mid-liq alts (>5 bps)."""
        defaults: dict[str, Any] = {
            "hip3_growth_mode": True,
            "min_book_spread_bps": 5.0,
            "exclude_compressed_majors": True,
            "max_quoting_half_spread_bps": 8.0,
            "paper_adverse_pause_bps": -5.0,
            "lead_pull_bps": 1.0,
            "fee_scale_min_book_spread": True,
            "tighten_unloading_quote_on_inventory": True,
        }
        defaults.update(overrides)
        return cls(**defaults)

    @classmethod
    def mm_v31_hip3_growth(cls, **overrides: Any) -> ASParams:
        """Lever 9A / Wave-2 MM v3.1 preset: 5s horizon, gamma=0.08, funding q*, scale-invariant vol pause, asymmetric T-KAN & WS queue-touch."""
        defaults: dict[str, Any] = {
            "gamma": 0.08,
            "horizon_sec": 5.0,
            "us_open_toxicity_mult": 1.8,
            "normal_vol_toxicity_mult": 1.8,
            "high_vol_toxicity_mult": 1.8,
            "pause_on_high_vol": True,
            "require_book_half_spread_ge_calibrated": True,
            "funding_target_inventory_share": 0.35,
            "high_vol_relative_mult": 2.5,
            "tkan_asymmetric_widen_mult": 0.50,
            "enable_hip3_growth_lead_widening": True,
            "enable_ws_queue_touch_fills": True,
        }
        defaults.update(overrides)
        return cls.retargeted_hip3_growth(**defaults)

    def effective_maker_fee_bps(self) -> float:
        """Return active maker fee in bps (exact HIP-3 deployerFeeScale Growth tier, else ``maker_fee_bps``)."""
        if self.hip3_growth_mode:
            dfs = self.deployer_fee_scale
            if dfs is not None and (dfs - dfs == 0.0):
                fs = dfs if dfs > 0.0 else 0.0
                scale_mult = (1.0 + fs) if fs <= 1.0 else (2.0 * fs)
                return round(0.15 * scale_mult, 4)
            return HIP3_GROWTH_MAKER_FEE_BPS
        return float(self.maker_fee_bps)

    def effective_max_quoting_half_spread_bps(self, ref_book_half_spread_bps: float = 0.0) -> float:
        """Return effective wide-spread adverse pause cap (bps), optionally scaled to book half-spread."""
        base_cap = float(self.max_quoting_half_spread_bps)
        if base_cap <= 0.0:
            return 0.0
        mult = float(self.max_quoting_half_spread_book_mult)
        if mult > 0.0 and ref_book_half_spread_bps > 0.0 and math.isfinite(ref_book_half_spread_bps):
            rel_cap = mult * float(ref_book_half_spread_bps)
            hard_cap = float(self.max_quoting_half_spread_hard_cap_bps)
            if hard_cap > 0.0 and rel_cap > hard_cap:
                rel_cap = hard_cap
            if rel_cap > base_cap:
                return rel_cap
        return base_cap

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class L2BookSnapshot:
    coin: str
    observed_ms: int
    best_bid: float
    best_ask: float
    bid_sz1: float
    ask_sz1: float
    imbalance5: float
    mid_px: float
    microprice: float
    book_spread_bps: float


@dataclass(frozen=True, slots=True)
class MMQuoteDecision:
    coin: str
    mid_px: float
    fair_px: float
    reservation_px: float
    sigma_tau_bps: float
    q_norm: float
    skew_bps: float
    half_spread_bps: float
    bid_px: float | None
    bid_sz: float
    ask_px: float | None
    ask_sz: float
    bid_reduce_only: bool = False
    ask_reduce_only: bool = False
    halt_reason: str | None = None
    bid_half_spread_bps: float = 0.0
    ask_half_spread_bps: float = 0.0
    alpha_tox: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class OutcomeQuoteDecision:
    """Bounded ``[0, 1]`` prediction / outcome market quotes in logit coordinates (arXiv:2607.17991)."""

    prob_mid: float
    prob_reservation: float
    logit_mid: float
    logit_skew: float
    logit_half_spread: float
    prob_bid: float
    prob_ask: float
    prob_spread: float
    jump_risk_variance_add: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# --------------------------------------------------------------------------- Adaptive cadence


def compute_adaptive_action_interval_ms(
    base_interval_ms: int,
    api_reqs: int,
    volume_usd: float,
    *,
    free_buffer_reqs: int = 40,
    is_growth_mode: bool = False,
) -> int:
    """Dynamically slow calm requotes as address API usage approaches HyperCore's rate-limit budget.

    Standard HyperCore markets grant ``1 request per 1 USDC`` traded; HIP-3 **Growth Mode** applies
    a ``-90%`` fee/volume scale so every ``$1`` traded contributes only ``0.1`` request quota
    (effective ``1 req / 10 USDC``).
    """
    base = max(50, int(base_interval_ms))
    if api_reqs <= free_buffer_reqs:
        return base
    vol_weight = 0.1 if is_growth_mode else 1.0
    ratio = (api_reqs - free_buffer_reqs) / max(float(volume_usd) * vol_weight, 1.0)
    if ratio >= 1.2:
        return base * 8
    if ratio >= 0.9:
        return base * 4
    if ratio >= 0.6:
        return base * 2
    return base


# --------------------------------------------------------------------------- Cold-path helpers (zero hot-path cost)


def _halt_decision(
    coin: str,
    mid_px: float,
    fair_px: float,
    reservation_px: float,
    sigma_tau_bps: float,
    q_norm: float,
    halt_reason: str,
    *,
    skew_bps: float = 0.0,
    half_spread_bps: float = 0.0,
    bid_half_spread_bps: float = 0.0,
    ask_half_spread_bps: float = 0.0,
    alpha_tox: float = 0.0,
) -> MMQuoteDecision:
    """Construct a flat/halted ``MMQuoteDecision`` on cold-path guard exits."""
    return MMQuoteDecision(
        coin=coin, mid_px=mid_px, fair_px=fair_px, reservation_px=reservation_px,
        sigma_tau_bps=sigma_tau_bps, q_norm=q_norm, skew_bps=skew_bps, half_spread_bps=half_spread_bps,
        bid_px=None, bid_sz=0.0, ask_px=None, ask_sz=0.0, halt_reason=halt_reason,
        bid_half_spread_bps=bid_half_spread_bps, ask_half_spread_bps=ask_half_spread_bps, alpha_tox=alpha_tox,
    )


def _try_round_hl_price(px: float, sz_decimals: int, side: str) -> float | None:
    try:
        return _round_hl_price(px, sz_decimals, side=side)
    except ValueError:
        return None


def _enforce_post_only_non_crossing(
    bid_px: float | None,
    ask_px: float | None,
    best_bid: float,
    best_ask: float,
    sz_decimals: int,
    fee_floor: float,
) -> tuple[float | None, float | None]:
    """Cold-path fallback guaranteeing strict ALO non-crossing (bid < best_ask, ask > best_bid, bid < ask)."""
    if best_bid < best_ask:
        if bid_px is not None:
            bb_r = _try_round_hl_price(best_bid, sz_decimals, "buy")
            bid_px = None if bb_r is None else (bb_r if bb_r < bid_px else bid_px)
        if ask_px is not None:
            ba_r = _try_round_hl_price(best_ask, sz_decimals, "sell")
            ask_px = None if ba_r is None else (ba_r if ba_r > ask_px else ask_px)
    if bid_px is not None and ((ask_px is not None and bid_px >= ask_px) or bid_px >= best_ask):
        cand_bid = min(best_ask - _hl_price_tick(best_bid, sz_decimals), best_bid * (1.0 - fee_floor * 1e-4))
        bid_px = _try_round_hl_price(cand_bid, sz_decimals, "buy") if cand_bid > 0.0 else None
    if ask_px is not None and ((bid_px is not None and ask_px <= bid_px) or ask_px <= best_bid):
        cand_ask = max(best_bid + _hl_price_tick(best_ask, sz_decimals), best_ask * (1.0 + fee_floor * 1e-4))
        ask_px = _try_round_hl_price(cand_ask, sz_decimals, "sell")
    return bid_px, ask_px


def _apply_conditional_ev_spreads(
    cal: ConditionalMMCalibration,
    book: L2BookSnapshot,
    ev_common: dict[str, Any],
    *,
    fair_px: float,
    reservation_px: float,
    sigma_tau_bps: float,
    skew_bps: float,
    fee_floor: float,
    eff_max_half_sp: float,
    tox_mult: float,
    sv_mult: float,
    base_half_spread_bps: float,
    bid_add_bps: float,
    ask_add_bps: float,
    bid_half_spread_bps: float,
    ask_half_spread_bps: float,
    eff_quote_pause_cap: float,
    alpha_tox: float,
    grid_points: int,
) -> tuple[str, str, bool, bool, float, float, MMQuoteDecision | None]:
    """Cold-path opt-in conditional quote-EV optimization before tick rounding."""
    ev_sess = classify_session_bucket(book.observed_ms)
    ev_vol = classify_vol_regime(sigma_tau_bps)
    kw = {
        **ev_common,
        "min_half_spread_bps": fee_floor,
        "max_half_spread_bps": eff_max_half_sp,
        "grid_points": grid_points,
    }
    ev_bid = optimize_quote_ev_half_spread(cal, ConditionalMMContext(book.coin, "bid", ev_sess, ev_vol), **kw)
    ev_ask = optimize_quote_ev_half_spread(cal, ConditionalMMContext(book.coin, "ask", ev_sess, ev_vol), **kw)
    ev_bid_ok, ev_ask_ok = ev_bid.should_quote, ev_ask.should_quote
    q_norm = ev_common["inventory_frac"]
    if not ev_bid_ok and not ev_ask_ok:
        halt = _halt_decision(
            book.coin, book.mid_px, fair_px, reservation_px, sigma_tau_bps, q_norm, "negative_conditional_ev",
            skew_bps=skew_bps, half_spread_bps=0.5 * (ev_bid.optimal_half_spread_bps + ev_ask.optimal_half_spread_bps),
            bid_half_spread_bps=ev_bid.optimal_half_spread_bps, ask_half_spread_bps=ev_ask.optimal_half_spread_bps,
            alpha_tox=alpha_tox,
        )
        return ev_sess, ev_vol, False, False, bid_half_spread_bps, ask_half_spread_bps, halt
    if ev_bid_ok:
        bid_half_spread_bps = max(ev_bid.optimal_half_spread_bps * tox_mult * sv_mult, base_half_spread_bps) + bid_add_bps
        bid_half_spread_bps = max(fee_floor, min(eff_max_half_sp, bid_half_spread_bps))
    if ev_ask_ok:
        ask_half_spread_bps = max(ev_ask.optimal_half_spread_bps * tox_mult * sv_mult, base_half_spread_bps) + ask_add_bps
        ask_half_spread_bps = max(fee_floor, min(eff_max_half_sp, ask_half_spread_bps))
    if (
        eff_quote_pause_cap > 0.0
        and (not ev_bid_ok or (bid_half_spread_bps / sv_mult) > eff_quote_pause_cap)
        and (not ev_ask_ok or (ask_half_spread_bps / sv_mult) > eff_quote_pause_cap)
    ):
        halt = _halt_decision(
            book.coin, book.mid_px, fair_px, reservation_px, sigma_tau_bps, q_norm, "wide_spread_adverse_pause",
            skew_bps=skew_bps, half_spread_bps=0.5 * (bid_half_spread_bps + ask_half_spread_bps),
            bid_half_spread_bps=bid_half_spread_bps, ask_half_spread_bps=ask_half_spread_bps, alpha_tox=alpha_tox,
        )
        return ev_sess, ev_vol, ev_bid_ok, ev_ask_ok, bid_half_spread_bps, ask_half_spread_bps, halt
    return ev_sess, ev_vol, ev_bid_ok, ev_ask_ok, bid_half_spread_bps, ask_half_spread_bps, None


def _recheck_conditional_ev_emitted(
    cal: ConditionalMMCalibration,
    book: L2BookSnapshot,
    ev_sess: str,
    ev_vol: str,
    ev_common: dict[str, Any],
    bid_px: float | None,
    bid_sz: float,
    ask_px: float | None,
    ask_sz: float,
    ev_bid_allowed: bool,
    ev_ask_allowed: bool,
) -> tuple[float | None, float, float | None, float, bool]:
    """Cold-path post-rounding EV recheck at actual emitted mid-relative quote prices."""
    mid_px = book.mid_px
    if ev_bid_allowed and bid_px is not None:
        actual_bid_delta_bps = (mid_px - bid_px) / mid_px * 1e4
        ev_bid_allowed = actual_bid_delta_bps > 0.0 and optimize_quote_ev_half_spread(
            cal,
            ConditionalMMContext(book.coin, "bid", ev_sess, ev_vol),
            min_half_spread_bps=actual_bid_delta_bps,
            max_half_spread_bps=actual_bid_delta_bps,
            grid_points=1,
            **ev_common,
        ).should_quote
    if ev_ask_allowed and ask_px is not None:
        actual_ask_delta_bps = (ask_px - mid_px) / mid_px * 1e4
        ev_ask_allowed = actual_ask_delta_bps > 0.0 and optimize_quote_ev_half_spread(
            cal,
            ConditionalMMContext(book.coin, "ask", ev_sess, ev_vol),
            min_half_spread_bps=actual_ask_delta_bps,
            max_half_spread_bps=actual_ask_delta_bps,
            grid_points=1,
            **ev_common,
        ).should_quote
    if not ev_bid_allowed:
        bid_px, bid_sz = None, 0.0
    if not ev_ask_allowed:
        ask_px, ask_sz = None, 0.0
    return bid_px, bid_sz, ask_px, ask_sz, (not ev_bid_allowed and not ev_ask_allowed)


# --------------------------------------------------------------------------- Avellaneda–Stoikov core


def compute_as_quotes(
    book: L2BookSnapshot,
    spec: AssetSpecLike,
    *,
    inventory_sz: float,
    sigma_tau_bps: float,
    params: ASParams = ASParams(),
    toxicity_mult: float = 1.0,
    lead_impulse_bps: float = 0.0,
    portfolio_other_inv_usd: float = 0.0,
    funding_overlay_bps: float = 0.0,
    funding_rate_1h_bps: float = 0.0,
    account_position_sz: float | None = None,
    signed_vpin: float = 0.0,
    rolling_markout_5s_bps: float | None = None,
    tkan_tilt_bps: float = 0.0,
    tkan_decayed: bool = False,
    liq_cascade_bias: float = 0.0,
    depth_toxicity_bps: float = 0.0,
    calibrated_min_half_spread_bps: float = 0.0,
    rolling_median_half_spread_bps: float | None = None,
    session_vol_mult: float = 1.0,
    btc_dvol: float | None = None,
    btc_dvol_24h_ratio: float | None = None,
    h6_stress_bias: float = 0.0,
    conditional_ev_cal: ConditionalMMCalibration | None = None,
    conditional_ev_use_adverse: bool = True,
    conditional_ev_grid_points: int = 9,
    ewma_sigma_1s_bps: float | None = None,
    inventory_age_sec: float = 0.0,
    session_bucket: str | None = None,
    tkan_alpha_ic: float | None = None,
) -> MMQuoteDecision:
    """Compute Avellaneda–Stoikov reservation price, optimal spread, and post-only ALO quotes.

    Supports external CEX lead-lag fair-price shifting & toxic-side pulling, cross-asset
    portfolio beta inventory coupling, and hourly ``:59->:05`` funding-unwind overlay.

    ``inventory_sz`` is the MM *session* inventory (drives skew and caps). The exchange applies
    ``reduceOnly`` to the *account* position, which on a shared address also holds other engines'
    inventory; pass ``account_position_sz`` so the unwind side is only flagged reduce-only when it
    actually reduces the account position (otherwise Hyperliquid rejects it and the MM sticks).
    """
    mid_px = book.mid_px
    best_bid = book.best_bid
    best_ask = book.best_ask
    book_coin = book.coin
    book_spread_bps = book.book_spread_bps
    sz_decimals = spec.sz_decimals

    if (
        not (mid_px > 0.0 and mid_px - mid_px == 0.0)
        or not (best_bid > 0.0 and best_bid - best_bid == 0.0)
        or not (best_ask > 0.0 and best_ask - best_ask == 0.0)
        or book_spread_bps - book_spread_bps != 0.0
    ):
        safe_mid = mid_px if (mid_px > 0.0 and mid_px - mid_px == 0.0) else 0.0
        safe_sig = sigma_tau_bps if (sigma_tau_bps >= 0.0 and math.isfinite(sigma_tau_bps)) else 0.0
        return _halt_decision(book_coin, safe_mid, safe_mid, safe_mid, safe_sig, 0.0, "invalid_book_prices")
    if sigma_tau_bps != sigma_tau_bps or (sigma_tau_bps < 0.0 and not math.isfinite(sigma_tau_bps)):
        return _halt_decision(book_coin, mid_px, mid_px, mid_px, 0.0, 0.0, "non_finite_sigma")
    if sigma_tau_bps < 0.0:
        sigma_tau_bps = 0.0
    if inventory_sz - inventory_sz != 0.0:
        safe_sig = sigma_tau_bps if math.isfinite(sigma_tau_bps) else 0.0
        return _halt_decision(book_coin, mid_px, mid_px, mid_px, safe_sig, 0.0, "non_finite_inventory")

    other_inv = portfolio_other_inv_usd if (portfolio_other_inv_usd - portfolio_other_inv_usd == 0.0) else 0.0
    lead_imp = lead_impulse_bps if (lead_impulse_bps - lead_impulse_bps == 0.0) else 0.0
    fund_overlay = funding_overlay_bps if (funding_overlay_bps - funding_overlay_bps == 0.0) else 0.0
    raw_micro = book.microprice
    micro_px = raw_micro if (raw_micro > 0.0 and raw_micro - raw_micro == 0.0) else mid_px
    raw_imb5 = book.imbalance5
    imb5 = raw_imb5 if (raw_imb5 - raw_imb5 == 0.0) else 0.0

    dvol_spread_mult = 1.0
    dvol_inv_scale = 1.0
    if btc_dvol is not None or btc_dvol_24h_ratio is not None:
        dvol_halt, dvol_spread_mult, dvol_inv_scale, dvol_tag = evaluate_dvol_mm_guard(
            btc_dvol, btc_dvol_24h_ratio, coin=book_coin
        )
        if dvol_halt:
            max_i_halt = params.max_inventory_usd
            q_halt = (inventory_sz * mid_px) / (max_i_halt if max_i_halt > 1.0 else 1.0)
            return _halt_decision(
                book_coin, mid_px, micro_px, micro_px, sigma_tau_bps, q_halt, dvol_tag or "btc_dvol_halt"
            )

    warn_sig1s = params.asset_vol_warn_sigma_1s_bps
    halt_sig1s = params.asset_vol_halt_sigma_1s_bps
    if (halt_sig1s > 0.0 or warn_sig1s > 0.0) and not is_crypto_dvol_sensitive_coin(book_coin):
        if ewma_sigma_1s_bps is not None and ewma_sigma_1s_bps > 0.0 and ewma_sigma_1s_bps - ewma_sigma_1s_bps == 0.0:
            sig_1s = ewma_sigma_1s_bps
        else:
            h_s = params.horizon_sec if params.horizon_sec > 0.0 else 30.0
            sig_1s = sigma_tau_bps / math.sqrt(h_s)
        if halt_sig1s > 0.0 and sig_1s > halt_sig1s:
            max_i_halt = params.max_inventory_usd
            q_halt = (inventory_sz * mid_px) / (max_i_halt if max_i_halt > 1.0 else 1.0)
            return _halt_decision(
                book_coin, mid_px, micro_px, micro_px, sigma_tau_bps, q_halt,
                f"asset_vol_halt:{sig_1s:.2f}>{halt_sig1s:.2f}",
            )
        if warn_sig1s > 0.0 and sig_1s > warn_sig1s:
            dvol_spread_mult = 2.0 if dvol_spread_mult < 2.0 else dvol_spread_mult
            dvol_inv_scale = 0.25 if dvol_inv_scale > 0.25 else dvol_inv_scale

    inv_usd = inventory_sz * mid_px
    eff_inv_usd = inv_usd if other_inv == 0.0 else (inv_usd + params.portfolio_beta_coupling * other_inv)
    max_inv_usd = params.max_inventory_usd * dvol_inv_scale
    q_norm = eff_inv_usd / (max_inv_usd if max_inv_usd > 1.0 else 1.0)
    max_lead_shift = params.max_lead_shift_bps
    lead_shift = params.lead_beta * lead_imp
    lead_shift = max_lead_shift if lead_shift > max_lead_shift else (-max_lead_shift if lead_shift < -max_lead_shift else lead_shift)
    tkan_w = params.tkan_tilt_weight
    tkan_shift = (
        float(tkan_tilt_bps) * float(tkan_w)
        if ((tkan_tilt_bps - tkan_tilt_bps == 0.0) and (tkan_w - tkan_w == 0.0))
        else 0.0
    )
    tkan_shift = max_lead_shift if tkan_shift > max_lead_shift else (-max_lead_shift if tkan_shift < -max_lead_shift else tkan_shift)
    cont_fund_skew = 0.0
    cf_beta = params.continuous_funding_skew_beta
    if cf_beta > 0.0 and funding_rate_1h_bps != 0.0 and (funding_rate_1h_bps - funding_rate_1h_bps == 0.0):
        cont_fund_skew = -cf_beta * funding_rate_1h_bps
        max_cf = params.max_continuous_funding_skew_bps
        cont_fund_skew = max_cf if cont_fund_skew > max_cf else (-max_cf if cont_fund_skew < -max_cf else cont_fund_skew)
    fair_px = micro_px * (
        1.0 + (params.obi_tilt_bps * imb5 + lead_shift + tkan_shift + fund_overlay + cont_fund_skew) * 1e-4
    )

    # Pre-quote circuit breakers
    if (
        params.hip3_growth_only
        and params.maker_fee_bps > 0.0
        and not (spec.growth_mode or (params.hip3_growth_mode and is_hip3_growth_market(book_coin)))
    ):
        return _halt_decision(
            book_coin, mid_px, fair_px, fair_px, sigma_tau_bps, q_norm,
            f"non_hip3_growth_fee_excluded:{book_coin}:{params.maker_fee_bps:.2f}bps",
        )
    if params.tkan_halt_on_decay and tkan_decayed:
        return _halt_decision(book_coin, mid_px, fair_px, fair_px, sigma_tau_bps, q_norm, "tkan_alpha_decayed")
    if params.pause_on_weekend and session_bucket == "weekend":
        return _halt_decision(book_coin, mid_px, fair_px, fair_px, sigma_tau_bps, q_norm, "weekend_negative_ev_pause")
    if params.pause_on_normal_vol and sigma_tau_bps >= 8.0:
        return _halt_decision(
            book_coin, mid_px, fair_px, fair_px, sigma_tau_bps, q_norm,
            f"normal_vol_negative_ev_pause:{sigma_tau_bps:.1f}bps>=8.0bps",
        )
    min_bk_sp = params.min_book_spread_bps
    if params.exclude_compressed_majors:
        coin_u = book_coin.strip().upper()
        req_sp = min_bk_sp if min_bk_sp > 5.0 else 5.0
        if any(coin_u == c.upper() for c in params.compressed_major_coins) and book_spread_bps < req_sp:
            return _halt_decision(
                book_coin, mid_px, fair_px, fair_px, sigma_tau_bps, q_norm,
                f"compressed_major_excluded:{book_coin}:{book_spread_bps:.2f}bps",
            )
    eff_min_bk_sp = min_bk_sp
    cal_floor_valid = (
        calibrated_min_half_spread_bps > 0.0
        and calibrated_min_half_spread_bps - calibrated_min_half_spread_bps == 0.0
    )
    if params.require_book_half_spread_ge_calibrated and cal_floor_valid:
        eff_med_half = (
            rolling_median_half_spread_bps
            if (
                rolling_median_half_spread_bps is not None
                and rolling_median_half_spread_bps > 0.0
                and rolling_median_half_spread_bps - rolling_median_half_spread_bps == 0.0
            )
            else (0.5 * book_spread_bps)
        )
        if eff_med_half < calibrated_min_half_spread_bps:
            return _halt_decision(
                book_coin, mid_px, fair_px, fair_px, sigma_tau_bps, q_norm,
                f"compressed_book_spread:{eff_med_half:.2f}bps<{calibrated_min_half_spread_bps:.2f}bps",
            )
    else:
        if (
            min_bk_sp > 0.0
            and params.fee_scale_min_book_spread
            and (spec.growth_mode or (params.hip3_growth_mode and is_hip3_growth_market(book_coin)))
        ):
            fee_min_sp = 2.0 * HIP3_GROWTH_MAKER_FEE_BPS + 0.5
            fee_min_sp = 0.8 if fee_min_sp < 0.8 else fee_min_sp
            if fee_min_sp < eff_min_bk_sp:
                eff_min_bk_sp = fee_min_sp
        if eff_min_bk_sp > 0.0 and book_spread_bps < eff_min_bk_sp:
            return _halt_decision(
                book_coin, mid_px, fair_px, fair_px, sigma_tau_bps, q_norm,
                f"compressed_book_spread:{book_spread_bps:.2f}bps<{eff_min_bk_sp:.2f}bps",
            )
    if book_spread_bps > params.max_book_spread_bps:
        return _halt_decision(
            book_coin, mid_px, fair_px, fair_px, sigma_tau_bps, q_norm,
            f"wide_book_spread:{book_spread_bps:.1f}bps>{params.max_book_spread_bps:.1f}bps",
        )
    if sigma_tau_bps > params.vol_halt_sigma_bps:
        return _halt_decision(
            book_coin, mid_px, fair_px, fair_px, sigma_tau_bps, q_norm,
            f"high_volatility:{sigma_tau_bps:.1f}bps>{params.vol_halt_sigma_bps:.1f}bps",
        )

    eff_sigma = params.min_sigma_bps if sigma_tau_bps < params.min_sigma_bps else (
        params.max_sigma_bps if sigma_tau_bps > params.max_sigma_bps else sigma_tau_bps
    )
    gamma = params.gamma if params.gamma >= 0.0 else 0.0
    kappa = params.kappa if params.kappa >= 1e-4 else 1e-4
    # Avellaneda-Stoikov HJB dimensional consistency: reservation skew uses inventory in order-lot
    # units q_lots = (eff_inv_usd - target_inv_usd) / base_order_usd with the same gamma as total_spread_bps,
    # optionally centering equilibrium inventory q*_fund toward the funding-receiving side.
    base_order_usd = params.base_order_usd
    order_unit_usd = base_order_usd if base_order_usd > 1.0 else 1.0
    target_inv_usd = 0.0
    f_share = params.funding_target_inventory_share
    if f_share > 0.0 and funding_rate_1h_bps != 0.0 and (funding_rate_1h_bps - funding_rate_1h_bps == 0.0):
        # HIP-3 US equity negative-funding spikes are 1h session/oracle artifacts that flip back positive:
        # restrict HIP-3 US equity funding-skew strictly to SHORT+ (positive funding >= 30% APR).
        is_hip3_eq_f = (":" in book_coin) and _is_hip3_us_equity_ticker(book_coin)
        if not (is_hip3_eq_f and funding_rate_1h_bps < 0.0):
            abs_apr_est = (funding_rate_1h_bps if funding_rate_1h_bps >= 0.0 else -funding_rate_1h_bps) * 87.6
            min_f_apr = (
                30.0
                if (is_hip3_eq_f and params.funding_target_inventory_min_apr_pct < 30.0)
                else params.funding_target_inventory_min_apr_pct
            )
            if abs_apr_est >= min_f_apr:
                ramp = 1.0 if abs_apr_est > 40.0 else (abs_apr_est / 40.0)
                f_share_cap = 0.75 if f_share > 0.75 else f_share
                target_inv_usd = (-1.0 if funding_rate_1h_bps > 0.0 else 1.0) * f_share_cap * max_inv_usd * ramp
    q_lots = (eff_inv_usd - target_inv_usd) / order_unit_usd
    max_inv_or_unit = max_inv_usd if max_inv_usd > order_unit_usd else order_unit_usd
    max_lots_cap = 1.5 * max_inv_or_unit / order_unit_usd
    if max_lots_cap < 1.5:
        max_lots_cap = 1.5
    q_lots_clamped = max_lots_cap if q_lots > max_lots_cap else (-max_lots_cap if q_lots < -max_lots_cap else q_lots)

    # 1. Reservation price offset (bps): delta_r = -q_lots * gamma * sigma^2 (+ H2 liquidation magnet skew)
    liq_bias = float(liq_cascade_bias) if (liq_cascade_bias - liq_cascade_bias == 0.0) else 0.0
    liq_bias = -1.0 if liq_bias < -1.0 else (1.0 if liq_bias > 1.0 else liq_bias)
    eff_sigma2 = eff_sigma * eff_sigma
    max_half_sp = params.max_half_spread_bps
    scratch_age = params.fast_scratch_age_sec
    if (
        scratch_age > 0.0
        and inventory_age_sec >= scratch_age
        and (inventory_age_sec - inventory_age_sec == 0.0)
        and (inv_usd > 1e-6 or inv_usd < -1e-6)
    ):
        target_mult = params.fast_scratch_skew_mult
        if target_mult > 1.0 and (target_mult - target_mult == 0.0):
            capped_mult = 10.0 if target_mult > 10.0 else target_mult
            age_excess = (inventory_age_sec - scratch_age) / scratch_age
            ramp_frac = 0.5 + 0.5 * (1.0 if age_excess > 1.0 else age_excess)
            scratch_mult = 1.0 + (capped_mult - 1.0) * ramp_frac
        else:
            scratch_mult = 1.0
        skew_bps = -q_lots_clamped * gamma * eff_sigma2 * scratch_mult + liq_bias * 3.0
    else:
        skew_bps = -q_lots_clamped * gamma * eff_sigma2 + liq_bias * 3.0
    skew_bps = max_half_sp if skew_bps > max_half_sp else (-max_half_sp if skew_bps < -max_half_sp else skew_bps)
    reservation_px = fair_px * (1.0 + skew_bps * 1e-4)

    # 2. Optimal total spread (bps): delta = gamma * sigma^2 + (2 / gamma) * ln(1 + gamma / kappa)
    adverse_term = (2.0 / kappa) if gamma < 1e-9 else ((2.0 / gamma) * math.log(1.0 + gamma / kappa))
    tox_mult = toxicity_mult if toxicity_mult > 1.0 else 1.0
    sv_mult = (session_vol_mult if session_vol_mult > 1.0 else 1.0) * dvol_spread_mult
    total_spread_bps = (gamma * eff_sigma2 + adverse_term) * tox_mult

    is_growth = params.hip3_growth_mode
    raw_maker_fee = params.effective_maker_fee_bps()
    unknown_maker_fee = raw_maker_fee - raw_maker_fee != 0.0
    if unknown_maker_fee:
        if -1e-9 <= inv_usd <= 1e-9:
            return _halt_decision(
                book_coin, mid_px, fair_px, reservation_px, sigma_tau_bps, q_norm, "invalid_maker_fee",
                skew_bps=skew_bps, half_spread_bps=0.5 * total_spread_bps,
            )
        eff_maker_fee = 1.5
    else:
        eff_maker_fee = raw_maker_fee
    eff_fee_floor = eff_maker_fee + params.min_edge_bps
    min_half_sp = params.min_half_spread_bps
    fee_floor = (
        eff_fee_floor
        if (is_growth and eff_fee_floor <= min_half_sp)
        else (min_half_sp if min_half_sp > eff_fee_floor else eff_fee_floor)
    )
    if depth_toxicity_bps > 0.0 and (depth_toxicity_bps - depth_toxicity_bps == 0.0):
        d_floor = eff_maker_fee + depth_toxicity_bps
        if d_floor > fee_floor:
            fee_floor = d_floor
    if (
        calibrated_min_half_spread_bps > fee_floor
        and calibrated_min_half_spread_bps - calibrated_min_half_spread_bps == 0.0
    ):
        fee_floor = calibrated_min_half_spread_bps
    if (
        params.enable_markout_spread_widening
        and rolling_markout_5s_bps is not None
        and (rolling_markout_5s_bps - rolling_markout_5s_bps == 0.0)
        and rolling_markout_5s_bps < params.markout_widen_trigger_bps
    ):
        widen_add = (params.markout_widen_trigger_bps - rolling_markout_5s_bps) * params.markout_widen_slope
        widen_add = params.markout_widen_max_bps if widen_add > params.markout_widen_max_bps else widen_add
        if widen_add > 0.0:
            fee_floor += widen_add
    eff_max_half_sp = max_half_sp if max_half_sp >= (fee_floor * sv_mult) else (fee_floor * sv_mult)
    base_half_spread_bps = 0.5 * total_spread_bps
    if base_half_spread_bps < fee_floor:
        base_half_spread_bps = fee_floor
    base_half_spread_bps *= sv_mult
    if base_half_spread_bps > eff_max_half_sp:
        base_half_spread_bps = eff_max_half_sp
    eff_quote_pause_cap = params.max_quoting_half_spread_bps
    if eff_quote_pause_cap > 0.0 and params.max_quoting_half_spread_book_mult > 0.0:
        ref_book_half = (
            rolling_median_half_spread_bps
            if (rolling_median_half_spread_bps is not None and rolling_median_half_spread_bps > 0.0)
            else (0.5 * book_spread_bps)
        )
        eff_quote_pause_cap = params.effective_max_quoting_half_spread_bps(ref_book_half)
    if eff_quote_pause_cap > 0.0 and (base_half_spread_bps / sv_mult) > eff_quote_pause_cap:
        return _halt_decision(
            book_coin, mid_px, fair_px, reservation_px, sigma_tau_bps, q_norm, "wide_spread_adverse_pause",
            skew_bps=skew_bps, half_spread_bps=base_half_spread_bps,
        )

    if signed_vpin > 1e-9 or signed_vpin < -1e-9 or rolling_markout_5s_bps is not None:
        exp_adv = 0.5 * adverse_term
        alpha_tox, bid_add_bps, ask_add_bps = compute_informed_flow_surcharge(
            signed_vpin=signed_vpin,
            rolling_markout_5s_bps=rolling_markout_5s_bps,
            lead_impulse_bps=lead_imp,
            expected_adverse_move_bps=2.0 if exp_adv < 2.0 else exp_adv,
        )
    else:
        alpha_tox, bid_add_bps, ask_add_bps = 0.0, 0.0, 0.0
    if liq_bias < 0.0:
        bid_add_bps += (-liq_bias) * 4.0
    elif liq_bias > 0.0:
        ask_add_bps += liq_bias * 4.0
    tkan_asym = params.tkan_asymmetric_widen_mult
    if tkan_asym > 0.0 and tkan_shift != 0.0:
        if tkan_shift > 0.0:
            ask_add_bps += tkan_shift * tkan_asym
        else:
            bid_add_bps += (-tkan_shift) * tkan_asym
    lead_pull_bps = params.lead_pull_bps
    if (not is_growth or params.enable_hip3_growth_lead_widening) and lead_pull_bps > 0.0:
        abs_lead = lead_imp if lead_imp >= 0.0 else -lead_imp
        if abs_lead >= 0.5 * lead_pull_bps:
            if lead_imp > 0.0:
                ask_add_bps += abs_lead
            elif lead_imp < 0.0:
                bid_add_bps += abs_lead

    bid_half_spread_bps = base_half_spread_bps + bid_add_bps
    bid_half_spread_bps = fee_floor if bid_half_spread_bps < fee_floor else (eff_max_half_sp if bid_half_spread_bps > eff_max_half_sp else bid_half_spread_bps)
    ask_half_spread_bps = base_half_spread_bps + ask_add_bps
    ask_half_spread_bps = fee_floor if ask_half_spread_bps < fee_floor else (eff_max_half_sp if ask_half_spread_bps > eff_max_half_sp else ask_half_spread_bps)

    # Never push the inventory-unloading quote out into the 10-15 bps toxic sweep zone:
    # keep the unloading side tight near BBO (1.3-2.0 bps) while widening/pausing the accumulating side.
    has_tox_widen = tox_mult > 1.001 or depth_toxicity_bps > 0.0 or bid_add_bps > 0.0 or ask_add_bps > 0.0
    if params.tighten_unloading_quote_on_inventory or has_tox_widen:
        unload_cap = eff_fee_floor if eff_fee_floor > 1.8 else 1.8
        if cal_floor_valid and calibrated_min_half_spread_bps > unload_cap:
            unload_cap = calibrated_min_half_spread_bps
        lead_lim = lead_pull_bps if lead_pull_bps > 0.0 else 2.0
        if q_lots >= 0.5 and liq_bias <= 0.0 and lead_imp <= lead_lim:
            if ask_half_spread_bps > unload_cap:
                ask_half_spread_bps = unload_cap
        elif q_lots <= -0.5 and liq_bias >= 0.0 and lead_imp >= -lead_lim:
            if bid_half_spread_bps > unload_cap:
                bid_half_spread_bps = unload_cap

    if (
        eff_quote_pause_cap > 0.0
        and (bid_half_spread_bps / sv_mult) > eff_quote_pause_cap
        and (ask_half_spread_bps / sv_mult) > eff_quote_pause_cap
    ):
        return _halt_decision(
            book_coin, mid_px, fair_px, reservation_px, sigma_tau_bps, q_norm, "wide_spread_adverse_pause",
            skew_bps=skew_bps, half_spread_bps=0.5 * (bid_half_spread_bps + ask_half_spread_bps),
        )
    ev_sess = ""
    ev_vol = ""
    ev_common: dict[str, Any] = {}
    ev_bid_allowed = True
    ev_ask_allowed = True
    if conditional_ev_cal is not None:
        ev_common = {
            "maker_fee_bps": eff_maker_fee,
            "sigma_tau_bps": eff_sigma,
            "inventory_frac": q_norm,
            "gamma": gamma,
            "horizon_sec": params.horizon_sec,
            "tkan_tilt_bps": tkan_shift,
            "use_conditional_adverse": conditional_ev_use_adverse,
        }
        (
            ev_sess, ev_vol, ev_bid_allowed, ev_ask_allowed,
            bid_half_spread_bps, ask_half_spread_bps, ev_halt,
        ) = _apply_conditional_ev_spreads(
            conditional_ev_cal, book, ev_common,
            fair_px=fair_px, reservation_px=reservation_px, sigma_tau_bps=sigma_tau_bps, skew_bps=skew_bps,
            fee_floor=fee_floor, eff_max_half_sp=eff_max_half_sp, tox_mult=tox_mult, sv_mult=sv_mult,
            base_half_spread_bps=base_half_spread_bps, bid_add_bps=bid_add_bps, ask_add_bps=ask_add_bps,
            bid_half_spread_bps=bid_half_spread_bps, ask_half_spread_bps=ask_half_spread_bps,
            eff_quote_pause_cap=eff_quote_pause_cap, alpha_tox=alpha_tox, grid_points=conditional_ev_grid_points,
        )
        if ev_halt is not None:
            return ev_halt

    half_spread_bps = 0.5 * (bid_half_spread_bps + ask_half_spread_bps)
    raw_bid = reservation_px * (1.0 - bid_half_spread_bps * 1e-4)
    raw_ask = reservation_px * (1.0 + ask_half_spread_bps * 1e-4)
    if cal_floor_valid:
        cal_bid_cap = mid_px * (1.0 - calibrated_min_half_spread_bps * 1e-4)
        cal_ask_floor = mid_px * (1.0 + calibrated_min_half_spread_bps * 1e-4)
        if raw_bid > cal_bid_cap:
            raw_bid = cal_bid_cap
        if raw_ask < cal_ask_floor:
            raw_ask = cal_ask_floor
    if params.clamp_to_bbo:
        if raw_bid > best_bid:
            raw_bid = best_bid
        if raw_ask < best_ask:
            raw_ask = best_ask

    try:
        bid_px: float | None = _round_hl_price(raw_bid, sz_decimals, side="buy")
    except ValueError:
        bid_px = None
    try:
        ask_px: float | None = _round_hl_price(raw_ask, sz_decimals, side="sell")
    except ValueError:
        ask_px = None
    # Guarantee strict post-only non-crossing (bid < best_ask, ask > best_bid, bid < ask) even when clamp_to_bbo=False
    if (bid_px is not None and ((ask_px is not None and bid_px >= ask_px) or bid_px >= best_ask)) or (
        ask_px is not None and ask_px <= best_bid
    ):
        bid_px, ask_px = _enforce_post_only_non_crossing(bid_px, ask_px, best_bid, best_ask, sz_decimals, fee_floor)

    # 3. Inventory-aware asymmetric quote sizing & hard inventory caps
    bid_reduce_only = False
    ask_reduce_only = False
    priority_size_mult = 1.0
    if session_bucket == "asia" and params.asia_size_mult > 1.0:
        a_m = params.asia_size_mult
        priority_size_mult *= 2.0 if a_m > 2.0 else a_m
    if (
        tkan_alpha_ic is not None
        and params.tkan_ic_priority_size_mult > 1.0
        and (tkan_alpha_ic - tkan_alpha_ic == 0.0)
        and tkan_alpha_ic > params.tkan_ic_priority_threshold
    ):
        tk_m = params.tkan_ic_priority_size_mult
        priority_size_mult *= 2.0 if tk_m > 2.0 else tk_m
    eff_base_order_usd = base_order_usd * priority_size_mult

    if unknown_maker_fee:
        if inv_usd > 1e-9:
            bid_px, bid_usd = None, 0.0
            ask_usd = eff_base_order_usd if eff_base_order_usd < inv_usd else inv_usd
            ask_reduce_only = True
        elif inv_usd < -1e-9:
            ask_px, ask_usd = None, 0.0
            abs_inv = -inv_usd
            bid_usd = eff_base_order_usd if eff_base_order_usd < abs_inv else abs_inv
            bid_reduce_only = True
        else:
            bid_px, bid_usd = None, 0.0
            ask_px, ask_usd = None, 0.0
    elif inv_usd >= max_inv_usd:
        # At or above max long cap -> turn off bids completely, unwind aggressively on ask
        bid_px, bid_usd = None, 0.0
        abs_inv = inv_usd if inv_usd >= 0.0 else -inv_usd
        cap_ord = eff_base_order_usd * 1.5
        ask_usd = cap_ord if cap_ord < abs_inv else abs_inv
        ask_reduce_only = True
    elif inv_usd <= -max_inv_usd:
        # At or below max short cap -> turn off asks completely, unwind aggressively on bid
        ask_px, ask_usd = None, 0.0
        abs_inv = inv_usd if inv_usd >= 0.0 else -inv_usd
        cap_ord = eff_base_order_usd * 1.5
        bid_usd = cap_ord if cap_ord < abs_inv else abs_inv
        bid_reduce_only = True
    else:
        if q_norm >= 0.0:
            bid_scale = 1.0 - 0.85 * q_norm
            bid_usd = eff_base_order_usd * bid_scale if bid_scale > 0.0 else 0.0
            ask_usd = eff_base_order_usd * (1.0 + 0.5 * q_norm)
        else:
            abs_qn = -q_norm
            bid_usd = eff_base_order_usd * (1.0 + 0.5 * abs_qn)
            ask_scale = 1.0 - 0.85 * abs_qn
            ask_usd = eff_base_order_usd * ask_scale if ask_scale > 0.0 else 0.0
        if max_inv_usd > 0.0:
            rem_bid = max_inv_usd - inv_usd
            rem_bid = 0.0 if rem_bid < 0.0 else rem_bid
            if rem_bid < bid_usd:
                bid_usd = rem_bid
            rem_ask = max_inv_usd + inv_usd
            rem_ask = 0.0 if rem_ask < 0.0 else rem_ask
            if rem_ask < ask_usd:
                ask_usd = rem_ask

    min_order_usd = params.min_order_usd
    bid_sz = _round_hl_size(bid_usd / bid_px, sz_decimals) if (bid_px and bid_usd >= min_order_usd) else 0.0
    if bid_px is None or bid_sz <= 0.0 or bid_sz * bid_px < min_order_usd:
        bid_px, bid_sz = None, 0.0

    ask_sz = _round_hl_size(ask_usd / ask_px, sz_decimals) if (ask_px and ask_usd >= min_order_usd) else 0.0
    if ask_px is None or ask_sz <= 0.0 or ask_sz * ask_px < min_order_usd:
        ask_px, ask_sz = None, 0.0

    if account_position_sz is not None:
        bid_reduce_only = bid_reduce_only and reduce_only_is_valid("buy", bid_sz, account_position_sz)
        ask_reduce_only = ask_reduce_only and reduce_only_is_valid("sell", ask_sz, account_position_sz)

    # 4. Lead-Lag toxic-side instant pull (protect stale quotes when Binance jumps sharply)
    if lead_pull_bps > 0.0:
        if lead_imp >= lead_pull_bps and not ask_reduce_only:
            ask_px, ask_sz = None, 0.0
        elif lead_imp <= -lead_pull_bps and not bid_reduce_only:
            bid_px, bid_sz = None, 0.0

    # 5. Liquidation cascade & H6 mark-oracle dislocation one-sided block
    # (never catch a falling knife or sell into an upside squeeze / mark-oracle dislocation;
    # apply bid & ask vetoes independently so conflicting signals suppress both sides!)
    if liq_bias <= -0.5 or (h6_stress_bias <= -0.5 and (h6_stress_bias - h6_stress_bias == 0.0)):
        bid_px, bid_sz = None, 0.0
    if liq_bias >= 0.5 or (h6_stress_bias >= 0.5 and (h6_stress_bias - h6_stress_bias == 0.0)):
        ask_px, ask_sz = None, 0.0
    if conditional_ev_cal is not None:
        bid_px, bid_sz, ask_px, ask_sz, both_refused = _recheck_conditional_ev_emitted(
            conditional_ev_cal, book, ev_sess, ev_vol, ev_common,
            bid_px, bid_sz, ask_px, ask_sz, ev_bid_allowed, ev_ask_allowed,
        )
        if both_refused:
            return _halt_decision(
                book_coin, mid_px, fair_px, reservation_px, sigma_tau_bps, q_norm, "negative_conditional_ev",
                skew_bps=skew_bps, half_spread_bps=half_spread_bps,
                bid_half_spread_bps=bid_half_spread_bps, ask_half_spread_bps=ask_half_spread_bps, alpha_tox=alpha_tox,
            )

    return MMQuoteDecision(
        coin=book_coin,
        mid_px=mid_px,
        fair_px=fair_px,
        reservation_px=reservation_px,
        sigma_tau_bps=sigma_tau_bps,
        q_norm=q_norm,
        skew_bps=skew_bps,
        half_spread_bps=half_spread_bps,
        bid_px=bid_px,
        bid_sz=bid_sz,
        ask_px=ask_px,
        ask_sz=ask_sz,
        bid_reduce_only=bid_reduce_only,
        ask_reduce_only=ask_reduce_only,
        bid_half_spread_bps=bid_half_spread_bps,
        ask_half_spread_bps=ask_half_spread_bps,
        alpha_tox=alpha_tox,
    )


# --------------------------------------------------------------------------- Bounded [0, 1] logit outcome quoting


def compute_logit_outcome_quotes(
    prob_bid: float,
    prob_ask: float,
    *,
    inventory_contracts: float,
    max_inventory_contracts: float = 100.0,
    sigma_logit_tau: float = 0.08,
    time_to_expiry_sec: float = 3_600.0,
    ref_horizon_sec: float = 3_600.0,
    gamma: float = 0.25,
    kappa_logit: float = 5.0,
    expiry_jump_hazard: float = 0.04,
    min_prob: float = 0.001,
    max_prob: float = 0.999,
) -> OutcomeQuoteDecision:
    """Compute optimal MM quotes on bounded ``[0, 1]`` binary/outcome contracts (arXiv:2607.17991, 2604.10005).

    Transforms probability ``p`` to logit ``x = ln(p / (1 - p))``, incorporates terminal binary
    jump-to-``{0, 1}`` risk as ``time_to_expiry_sec -> 0``, and maps back via sigmoid so probability
    spreads compress smoothly by the Jacobian ``p * (1 - p)`` near ``{0, 1}`` without breaching bounds.
    """
    lo = max(1e-5, min(0.49, float(min_prob)))
    hi = min(1.0 - 1e-5, max(0.51, float(max_prob)))
    b_clamped = max(lo, min(hi, float(prob_bid)))
    a_clamped = max(b_clamped, min(hi, float(prob_ask)))
    p_mid = max(lo, min(hi, 0.5 * (b_clamped + a_clamped)))
    x_mid = math.log(p_mid / (1.0 - p_mid))

    q_norm = max(-1.5, min(1.5, float(inventory_contracts) / max(1.0, float(max_inventory_contracts))))
    tte = max(30.0, float(time_to_expiry_sec))
    ref_h = max(60.0, float(ref_horizon_sec))
    # Near resolution, binary payoff jump hazard dominates diffusive logit variance
    jump_var_add = max(0.0, float(expiry_jump_hazard)) * min(10.0, math.sqrt(ref_h / tte))
    eff_var = (max(0.005, float(sigma_logit_tau)) ** 2) + jump_var_add

    eff_gamma = max(0.0, float(gamma))
    eff_kappa = max(0.1, float(kappa_logit))
    logit_skew = -q_norm * eff_gamma * eff_var
    x_res = x_mid + logit_skew

    if eff_gamma < 1e-9:
        logit_total_spread = 2.0 / eff_kappa
    else:
        logit_total_spread = eff_gamma * eff_var + (2.0 / eff_gamma) * math.log(1.0 + eff_gamma / eff_kappa)
    logit_half = max(0.01, min(3.0, 0.5 * logit_total_spread))

    def _sigmoid(x: float) -> float:
        xc = max(-12.0, min(12.0, x))
        return 1.0 / (1.0 + math.exp(-xc))

    p_res = max(lo, min(hi, _sigmoid(x_res)))
    p_bid_out = max(lo, min(hi - 1e-4, _sigmoid(x_res - logit_half)))
    p_ask_out = max(p_bid_out + 1e-4, min(hi, _sigmoid(x_res + logit_half)))

    return OutcomeQuoteDecision(
        prob_mid=round(p_mid, 6),
        prob_reservation=round(p_res, 6),
        logit_mid=round(x_mid, 6),
        logit_skew=round(logit_skew, 6),
        logit_half_spread=round(logit_half, 6),
        prob_bid=round(p_bid_out, 6),
        prob_ask=round(p_ask_out, 6),
        prob_spread=round(p_ask_out - p_bid_out, 6),
        jump_risk_variance_add=round(jump_var_add, 6),
    )
