"""Native Single-Venue HyperCore Spot + Perp Funding Arb + 10% HLP Reserve Engine.

Inspired by Neutral Trade's flagship *Hyperliquid Funding Arb* strategy (zero bridges,
zero CEX counterparty risk, ~1.3x–1.5x low leverage, 10% USDC reserve in HLP Vault),
upgraded with HyperCore L2 depth VWAP pricing, proxy-hedge basis guardrails (e.g. XAUT0/PAXG),
optional Pendle Boros fixed-rate lock discovery, automatic margin-drift rebalancing,
bounded NAV sanity checks, and live Risk & Exposure telemetry (30D avg/max leverage,
venue concentration, and market-cap tier breakdown).

100% read-only against Mainnet public APIs; zero live orders placed.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import html
import json
import math
import os
from pathlib import Path
import time
from typing import Any, Mapping, Sequence

import httpx
import pandas as pd

from hl_quant import cross_dex_scanner as cds
from hl_quant import hl_boros_fixed_funding as boros
from hl_quant import hl_hyperevm_defi as evm
from hl_quant import persistence_clock as pc
from hl_quant.alpha.carry import lifecycle as lc
from hl_quant.data.borrow_rates_public import (
    BorrowGateDecision,
    BorrowReserveState,
    evaluate_borrow_gate,
    fetch_live_borrow_reserves,
)
from hl_quant.data.market_data_bus import (
    extract_mids_and_ctxs_from_bus,
    load_fresh_bus_snapshot,
)
from hl_quant.hl_autopilot import (
    accrue_treasury_yield,
    apply_treasury_auto_sweep_to_state,
    compute_treasury_auto_sweep,
)
from hl_quant.hl_mm_avellaneda_stoikov import (
    PassiveLegExecutionQuote,
    compute_passive_execution_quote,
)
from hl_quant.hl_payback import (
    compute_tier0_lending_apr_from_snapshots,
    resolve_live_reserve_benchmark_apr,
)
from hl_quant.hl_telemetry_diagnostics import record_gate_rejection, update_position_excursion
from hl_quant.persistence_clock import advance_streak, streak_count, update_streak_map
from hl_quant.common.io import write_json_atomic
from hl_quant.common.num import as_float, as_int, opt_finite_float

# Legacy private aliases kept for backward-compatible external access
# (canonical implementations live in ``hl_quant.common``).
_f = as_float

HL_INFO_URL = "https://api.hyperliquid.xyz/info"
HOURS_PER_YEAR = 8760.0
# A NAV-guard clamp is confirmed (accepted) by a tick at least this much later.
# Exit-rule divergences of this sleeve, see ``hl_quant.alpha.carry.lifecycle``.
EXIT_PROFILE = lc.SPOT_PERP_EXIT
NAV_GUARD_CONFIRM_MS = 3_600_000

# Canonical HyperCore spot token -> HyperCore perpetual symbol aliases.
# Unit bridge tokens (UBTC, UETH, USOL, ...) represent 1:1 native assets on HyperCore.
SPOT_TO_PERP_ALIASES: dict[str, str] = {
    "UBTC": "BTC",
    "UETH": "ETH",
    "USOL": "SOL",
    "UZEC": "ZEC",
    "UPUMP": "PUMP",
    "UFART": "FARTCOIN",
    "UXPL": "XPL",
    "UBONK": "kBONK",
    "UENA": "ENA",
    "USUI": "SUI",
    "UAAVE": "AAVE",
    "ULINK": "LINK",
    "FXRP": "XRP",
    "ONEAR": "NEAR",
    "HXMR": "XMR",
    "XMR2": "XMR",
    "XAUT0": "PAXG",
    "PAXG": "PAXG",
}

# Cross-issuer proxy hedges carry issuer/peg spread risk (treated with stricter basis limits & half size).
PROXY_HEDGE_PAIRS: set[tuple[str, str]] = {
    ("XAUT0", "PAXG"),
    ("XMR2", "XMR"),
}

# Market-cap / asset-class classification for Risk & Exposure telemetry.
LARGE_CAP_COINS: set[str] = {"BTC", "ETH", "SOL", "XRP", "HYPE", "BNB", "ADA", "DOGE", "AVAX", "LINK", "SUI"}
MID_CAP_COINS: set[str] = {"ZEC", "XMR", "NEAR", "AAVE", "ENA", "TAO", "UNI", "LTC", "ARB", "OP", "APT"}
GOLD_RWA_COINS: set[str] = {"PAXG", "XAUT", "XAUT0"}


def classify_asset_tier(perp_coin: str) -> str:
    """Classify perp underlying into Neutral-style market-cap / asset-class risk tiers."""
    c = perp_coin.upper()
    if c in GOLD_RWA_COINS:
        return "Gold RWA"
    if c in LARGE_CAP_COINS:
        return "Crypto - Large Cap"
    if c in MID_CAP_COINS:
        return "Crypto - Mid Cap"
    return "Crypto - Small/Meme"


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
class BorrowQuote:
    """Read-only live spot-borrow rate and availability quote from a lending/margin venue."""

    asset: str
    venue: str
    borrow_apr_pct: float
    available_liquidity_usd: float
    observed_at_ms: int
    utilization_pct: float | None = None
    is_borrowable: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class BorrowVerificationResult:
    """Result of verifying live spot-borrow rate and liquidity for reverse carry."""

    asset: str
    verified: bool
    borrow_apr_pct: float | None
    available_liquidity_usd: float
    venue: str | None
    quote_age_ms: int | None
    reason: str
    selected_quote: BorrowQuote | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _borrow_asset_aliases(asset: str) -> set[str]:
    """Return uppercase asset symbol plus 1:1 interchangeable HyperCore bridge equivalents.

    Cross-issuer proxy hedge pairs (``PROXY_HEDGE_PAIRS``, e.g. ``XAUT0 -> PAXG``, ``XMR2 -> XMR``)
    are explicitly excluded because borrowing the proxy perp underlying cannot deliver the distinct
    spot token required by a reverse spot-short leg.
    """
    key = str(asset or "").strip().upper()
    if not key:
        return set()
    aliases = {key}
    mapped = SPOT_TO_PERP_ALIASES.get(key)
    if mapped and (key, mapped.upper()) not in PROXY_HEDGE_PAIRS:
        aliases.add(mapped.upper())
    for spot_k, perp_v in SPOT_TO_PERP_ALIASES.items():
        spot_u = spot_k.upper()
        perp_u = perp_v.upper()
        if perp_u == key and (spot_u, perp_u) not in PROXY_HEDGE_PAIRS:
            aliases.add(spot_u)
    return aliases


def verify_live_borrow_availability(
    asset: str,
    *,
    required_notional_usd: float,
    borrow_quotes: Mapping[str, BorrowQuote | Sequence[BorrowQuote]] | Sequence[BorrowQuote] | None,
    max_quote_age_ms: int = 300_000,
    now_ms: int | None = None,
    max_utilization_pct: float = 95.0,
    max_borrow_apr_pct: float = 200.0,
) -> BorrowVerificationResult:
    """Verify fresh live spot-borrow availability and select the cheapest qualifying borrow APR.

    Strictly read-only. Checks quote freshness (``<= max_quote_age_ms``), venue borrowable flag,
    finite non-negative APR (``<= max_borrow_apr_pct``), utilization ceiling, and sufficient
    ``available_liquidity_usd >= required_notional_usd``.
    """
    asset_u = str(asset or "").strip().upper()
    if not math.isfinite(required_notional_usd) or required_notional_usd <= 0.0:
        return BorrowVerificationResult(
            asset=asset_u,
            verified=False,
            borrow_apr_pct=None,
            available_liquidity_usd=0.0,
            venue=None,
            quote_age_ms=None,
            reason="invalid_required_notional",
            selected_quote=None,
        )
    if not borrow_quotes or not asset_u:
        return BorrowVerificationResult(
            asset=asset_u,
            verified=False,
            borrow_apr_pct=None,
            available_liquidity_usd=0.0,
            venue=None,
            quote_age_ms=None,
            reason="no_borrow_quotes",
            selected_quote=None,
        )

    aliases = _borrow_asset_aliases(asset_u)
    exact_candidates: list[BorrowQuote] = []
    alias_candidates: list[BorrowQuote] = []

    def _collect(item: BorrowQuote, key_hint: str | None = None) -> None:
        q_asset = str(item.asset or key_hint or "").strip().upper()
        if q_asset == asset_u:
            exact_candidates.append(item)
        elif q_asset in aliases:
            alias_candidates.append(item)

    if isinstance(borrow_quotes, Mapping):
        for k, v in borrow_quotes.items():
            k_u = str(k or "").strip().upper()
            if isinstance(v, BorrowQuote):
                _collect(v, key_hint=k_u)
            elif isinstance(v, Sequence) and not isinstance(v, (str, bytes)):
                for sub in v:
                    if isinstance(sub, BorrowQuote):
                        _collect(sub, key_hint=k_u)
    else:
        for item in borrow_quotes:
            if isinstance(item, BorrowQuote):
                _collect(item)

    if not exact_candidates and not alias_candidates:
        return BorrowVerificationResult(
            asset=asset_u,
            verified=False,
            borrow_apr_pct=None,
            available_liquidity_usd=0.0,
            venue=None,
            quote_age_ms=None,
            reason="no_borrow_quotes",
            selected_quote=None,
        )

    ts_now = int(now_ms if now_ms is not None else time.time() * 1000)
    max_age = max(0, int(max_quote_age_ms))

    def _evaluate_pool(
        pool: Sequence[BorrowQuote],
    ) -> tuple[list[tuple[float, float, int, BorrowQuote]], set[str], float, int | None]:
        pool_qualifying: list[tuple[float, float, int, BorrowQuote]] = []
        pool_reasons: set[str] = set()
        pool_max_liq = 0.0
        pool_min_age: int | None = None

        for q in pool:
            obs_ms = int(q.observed_at_ms)
            age_ms = ts_now - obs_ms
            if obs_ms > 0 and age_ms >= 0:
                pool_min_age = age_ms if pool_min_age is None else min(pool_min_age, age_ms)
            if math.isfinite(q.available_liquidity_usd) and q.available_liquidity_usd > pool_max_liq:
                pool_max_liq = float(q.available_liquidity_usd)

            if not q.is_borrowable:
                pool_reasons.add("borrow_disabled")
                continue
            if (
                not math.isfinite(q.borrow_apr_pct)
                or q.borrow_apr_pct < 0.0
                or q.borrow_apr_pct > max_borrow_apr_pct
            ):
                pool_reasons.add("invalid_borrow_rate")
                continue
            if obs_ms <= 0 or age_ms > max_age or age_ms < -60_000:
                pool_reasons.add("stale_borrow_quote")
                continue
            if q.utilization_pct is not None and (
                not math.isfinite(q.utilization_pct) or q.utilization_pct >= max_utilization_pct
            ):
                pool_reasons.add("borrow_utilization_too_high")
                continue
            if not math.isfinite(q.available_liquidity_usd) or q.available_liquidity_usd < required_notional_usd:
                pool_reasons.add("insufficient_borrow_liquidity")
                continue
            pool_qualifying.append((float(q.borrow_apr_pct), -float(q.available_liquidity_usd), max(0, age_ms), q))
        return pool_qualifying, pool_reasons, pool_max_liq, pool_min_age

    qualifying, failure_reasons, max_seen_liq, min_seen_age = (
        _evaluate_pool(exact_candidates) if exact_candidates else ([], set(), 0.0, None)
    )
    if not qualifying and alias_candidates:
        alias_qualifying, alias_reasons, alias_max_liq, alias_min_age = _evaluate_pool(alias_candidates)
        if alias_qualifying:
            qualifying = alias_qualifying
        else:
            failure_reasons.update(alias_reasons)
            max_seen_liq = max(max_seen_liq, alias_max_liq)
            if alias_min_age is not None:
                min_seen_age = alias_min_age if min_seen_age is None else min(min_seen_age, alias_min_age)

    if qualifying:
        qualifying.sort(key=lambda row: (row[0], row[1], row[2]))
        best_apr, _, best_age, best_q = qualifying[0]
        return BorrowVerificationResult(
            asset=asset_u,
            verified=True,
            borrow_apr_pct=round(best_apr, 4),
            available_liquidity_usd=round(float(best_q.available_liquidity_usd), 2),
            venue=str(best_q.venue),
            quote_age_ms=best_age,
            reason="ok",
            selected_quote=best_q,
        )

    reason_priority = (
        "insufficient_borrow_liquidity",
        "borrow_utilization_too_high",
        "stale_borrow_quote",
        "borrow_disabled",
        "invalid_borrow_rate",
        "no_borrow_quotes",
    )
    chosen_reason = next((r for r in reason_priority if r in failure_reasons), "no_borrow_quotes")
    return BorrowVerificationResult(
        asset=asset_u,
        verified=False,
        borrow_apr_pct=None,
        available_liquidity_usd=round(max_seen_liq, 2),
        venue=None,
        quote_age_ms=min_seen_age,
        reason=chosen_reason,
        selected_quote=None,
    )


@dataclass(frozen=True, slots=True)
class SpotPerpOpportunity:
    base_symbol: str  # HyperCore perp symbol (e.g. "BTC", "HYPE", "PAXG")
    spot_pair: str  # HyperCore spot l2Book coin key (e.g. "@142", "@107", "PURR/USDC")
    spot_token: str  # Spot token symbol (e.g. "UBTC", "HYPE", "XAUT0")
    quote_token: str
    asset_tier: str
    is_proxy_hedge: bool
    only_isolated: bool
    max_leverage: int
    spot_mid_px: float
    perp_mark_px: float
    perp_oracle_px: float
    mark_basis_bps: float  # (perp_mark - spot_mid) / spot_mid * 1e4
    funding_rate_h: float
    funding_apr_pct: float
    spot_day_vol_usd: float
    perp_day_vol_usd: float
    perp_oi_usd: float
    entry_l2_slip_bps: float | None
    exec_basis_bps: float | None  # positive = sell perp above spot ask (favorable entry!)
    l2_full_fill_ok: bool
    one_way_fee_bps: float  # spot_fee + perp_fee for entering one unit of hedged notional
    capital_efficiency_pct: float  # L / (L + 1) * 100
    net_deposit_apr_pct: float  # funding_apr * cap_eff
    boros_fixed_apr_pct: float | None
    payback_hours: float | None
    eligible: bool
    reject_reason: str
    direction: str = "forward"  # "forward" (long spot + short perp) or "reverse" (short spot borrow + long perp)
    borrow_apr_pct: float = 0.0
    expected_half_life_hours: float | None = None
    half_life_breakeven_ratio: float | None = None
    execution_mode: str = "TAKER"
    alo_effective_cost_bps: float | None = None
    alo_payback_hours: float | None = None
    alo_spot_limit_px: float | None = None
    alo_perp_limit_px: float | None = None
    alo_post_only_safe: bool | None = None
    alo_used_l2_fallback: bool | None = None
    borrow_verified: bool | None = None
    borrow_venue: str | None = None
    borrow_available_usd: float | None = None
    borrow_rate_source: str | None = None
    borrow_utilization_pct: float | None = None
    baseline_floor_carry_override: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class SpotPerpScanSnapshot:
    observed_at_ms: int
    observed_at_utc: str
    hlp_apr_pct: float
    hlp_tvl_usd: float
    clip_usd: float
    target_perp_leverage: float
    use_maker_fees: bool
    opportunities: list[SpotPerpOpportunity]

    def to_dict(self) -> dict[str, Any]:
        return {
            "observed_at_ms": self.observed_at_ms,
            "observed_at_utc": self.observed_at_utc,
            "hlp_apr_pct": self.hlp_apr_pct,
            "hlp_tvl_usd": self.hlp_tvl_usd,
            "clip_usd": self.clip_usd,
            "target_perp_leverage": self.target_perp_leverage,
            "use_maker_fees": self.use_maker_fees,
            "opportunities": [o.to_dict() for o in self.opportunities],
        }


@dataclass(frozen=True, slots=True)
class SpotPerpPaperConfig:
    starting_capital_usd: float = 100_000.0
    hlp_reserve_share: float = 0.10  # 10% of equity deployed to HLP Vault (Neutral Trade benchmark)
    max_hlp_reserve_share: float = 0.15  # Hard risk cap on HLP reserve
    min_cash_buffer_share: float = 0.05  # Keep >= 5% free USDC for margin top-ups
    max_slots: int = 6
    slot_equity_usd: float = 14_000.0  # Total capital per full slot (split into spot + perp margin)
    proxy_slot_scale: float = 0.5  # Half-size clip on cross-issuer proxies (e.g. XAUT0 -> PAXG)
    isolated_slot_scale: float = 0.5  # Half-size clip on onlyIsolated perp markets
    target_perp_leverage: float = 2.0  # cap_eff = 2/3 -> portfolio gross leverage ~1.2x-1.4x
    max_perp_leverage: float = 3.5  # Rebalance deadband trigger if rally pushes perp lev > 3.5x
    min_spot_vol_usd: float = 200_000.0
    min_perp_vol_usd: float = 1_000_000.0
    entry_apr_pct: float = 8.0  # Enter when positive funding >= 8% APR
    exit_apr_pct: float = -5.0  # Cost-aware hysteresis exit only below -5% APR
    ewma_exit_apr_pct: float = -20.0  # Sustained EWMA(6-12h) negative funding exit threshold
    ewma_exit_tau_hours: float = 8.0  # EWMA decay constant for exit hysteresis (6-12h window)
    exit_review_window_hours: float = 24.0  # Forward holding-loss horizon compared against exit cost
    hard_flip_apr_pct: float = -20.0  # Multi-tick negative funding flip threshold
    emergency_flip_apr_pct: float = -50.0  # Immediate 1-tick exit on extreme negative funding flip
    hard_flip_confirm_ticks: int = 2  # Spaced ticks required when emergency_flip_apr_pct < apr <= hard_flip_apr_pct
    payback_bleed_exit_cost_ratio: float = 0.0  # > 0 suppresses pre-payback negative-APR exit if 8h bleed < ratio * exit_cost
    exit_confirm_ticks: int = 2  # Consecutive low-APR ticks before soft exit
    min_clean_streak: int = 2  # Consecutive eligible ticks before entry
    # Wall-clock spacing between streak increments: manual re-runs / worker restarts inside the
    # 4h cron window must not advance entry or exit gates (prevents minute-scale fee churn).
    min_streak_spacing_hours: float = 3.5
    min_hold_hours_before_soft_exit: float = 16.0  # soft funding-decay exits wait >= 16h after entry
    min_payback_hold_mult: float = 0.0  # > 0 (1.5 in prod) floors soft/underwater exit hold at min(72h, mult * entry_payback_h)
    # Opportunity-cost hurdle: a slot must out-earn parking the same capital in HLP
    # (net_deposit_apr >= hlp_apr * hurdle_mult); otherwise skip the entry and its fees.
    require_hlp_hurdle: bool = True
    hlp_hurdle_mult: float = 1.0
    max_reserve_switch_payback_hours: float = 72.0
    max_l2_slip_bps: float = 10.0
    min_exec_basis_bps: float = -12.0
    max_book_mark_divergence_bps: float = 15.0
    max_proxy_basis_bps: float = 120.0
    max_payback_hours: float = 168.0  # Max 7 days round-trip payback
    use_maker_fees: bool = True  # Realistic ALO execution (spot 4.0 + perp 1.5 = 5.5 bps one-way)
    spot_maker_fee_bps: float = 4.0
    perp_maker_fee_bps: float = 1.5
    spot_taker_fee_bps: float = 7.0
    perp_taker_fee_bps: float = 4.5
    allow_proxy_hedges: bool = True
    proxy_apr_discount_pct: float = 5.0  # Structural cross-issuer basis risk discount when proxy hedges enabled
    min_liq_distance_pct: float = 40.0  # Dynamic short-perp liquidation-distance floor (%)
    enforce_settlement_window: bool = False  # Defer new opens during :00..:10 post-settlement (True in live runner)
    allow_only_isolated: bool = False
    max_missing_ticks: int = 3
    max_tick_nav_jump_pct: float = 5.0  # Bounded NAV sanity guard (Neutral Trade circuit breaker)
    default_hlp_apr_pct: float = 12.0  # Fallback only if HLP API is momentarily unreachable
    # 7-day trailing funding persistence gate (blocks 1-day alt spikes like ZEC from trapping fees)
    require_7d_funding_stability: bool = False
    min_7d_median_apr_pct: float = 3.0
    min_7d_positive_share_pct: float = 60.0
    # Payback-tiered slot sizing: full slot when payback <= fast_payback_hours, scaled otherwise
    fast_payback_hours: float = 36.0
    slow_payback_slot_scale: float = 1.0
    high_conviction_slot_scale: float = 1.0  # > 1.0 boosts liquid non-proxy slots with >=20% APR & <=2 bps slip
    blacklisted_coins: tuple[str, ...] = ()
    enable_two_tier_exit_hysteresis: bool = False
    exit_ewma_apr_threshold: float = -5.0
    exit_ewma_half_life_hours: float = 12.0
    hysteresis_min_neg_hours: int = 3
    hysteresis_bleed_exit_cost_ratio: float = 0.35
    # Smart idle-cash HLP auto-sweep with instant hot margin buffer & 4-day lockup cap
    enable_idle_hlp_sweep: bool = False
    idle_sweep_hot_cash_share: float = 0.25
    idle_sweep_max_hlp_share: float = 0.45
    # Tier-based perp leverage (Neutral hlfundingarb style: conservative leverage on small/meme)
    use_tier_based_leverage: bool = False
    large_cap_perp_leverage: float = 2.0
    gold_rwa_perp_leverage: float = 2.0
    mid_cap_perp_leverage: float = 1.5
    small_meme_perp_leverage: float = 1.25
    # Active Pendle Boros fixed-rate lock switching
    enable_boros_fixed_lock: bool = True
    boros_lock_min_edge_apr_pct: float = 2.0
    boros_margin_share: float = 0.10
    boros_fee_drag_bps: float = 10.0
    use_dynamic_boros_ttm_hurdle: bool = False
    # Opt-in yield-bearing spot collateral (kHYPE/stHYPE/FEUSD)
    enable_yield_bearing_collateral: bool = False
    default_lst_collateral_apr_pct: float = 2.5
    # Opt-in Reverse Carry (short spot borrow + long perp when funding <= -entry_apr_pct)
    enable_reverse_carry: bool = False
    default_spot_borrow_apr_pct: float = 5.0
    require_verified_live_borrow: bool = False  # Prod strict gate: require live verified borrow quote & APR instead of flat default
    use_live_borrow_rates: bool = False  # Query HyperCore allBorrowLendReserveStates + fail-closed utilization gate
    max_borrow_quote_age_ms: int = 300_000
    max_borrow_utilization_pct: float = 85.0
    min_borrow_available_usd: float = 50_000.0
    borrow_fail_closed_on_missing: bool = False
    min_roe_excess_over_reserve_apr_pct: float = 0.0
    tier0_lending_apr_pct: float = 5.79
    min_tick_interval_ms: int = 0  # 0 preserves hourly idempotency; >0 enables sub-hourly cadence
    # F4: Unified Treasury / Tier-0 Lending auto-sweep beyond <=10% margin buffer (100% at 0 positions)
    enable_treasury_auto_sweep: bool = True
    treasury_margin_buffer_share: float = 0.10
    # F8: Half-life / breakeven entry gate
    min_half_life_breakeven_ratio: float = 2.5
    enforce_half_life_gate: bool = True
    strict_half_life_history_required: bool = False
    # F10: Pre-settlement (< 45m before :00) 4-6h EWMA confirmation filter
    enforce_pre_settlement_ewma_filter: bool = True
    pre_settlement_block_minutes: int = 45
    ewma_entry_tau_hours: float = 5.0
    min_ewma_entry_samples: int = 2
    # F11: Post-Only Maker (ALO) passive leg execution
    use_alo_maker_execution: bool = True
    enforce_alo_maker_fee_floor: bool = False  # Prod CLI/scheduler enables True so ALO never understates exchange maker fees
    require_alo_post_only_safe: bool = True
    alo_urgency: float = 1.0  # Join BBO touch via ALO to minimize Carry leg-execution risk
    # F14: Capital-adjusted hurdle rate vs max(tier0_apr, yield_stack_apr) + amortized_rt_cost
    require_capital_adjusted_hurdle: bool = True
    default_yield_stack_apr_pct: float = 0.0
    hurdle_amortization_days: float = 30.0
    # F15: Higher leverage 3.5x-4.0x on liquid pairs + safe auto margin top-up
    liquid_pairs: tuple[str, ...] = ("BTC", "ETH", "SOL", "HYPE")
    liquid_pair_perp_leverage: float = 3.75
    liquid_pair_max_perp_leverage: float = 5.0
    liquid_pair_min_liq_distance_pct: float = 18.0
    auto_top_up_margin: bool = True
    # F16: Expanded yield-bearing spot collateral (kHYPE/stHYPE/FEUSD/UETH/UBTC) + Portfolio Margin
    enable_portfolio_margin: bool = False
    portfolio_margin_collateral_haircut: float = 0.15
    portfolio_margin_buffer_share: float = 0.10
    default_ueth_collateral_apr_pct: float = 3.0  # Legacy dataclass default; prod CLI/scheduler passes 0.0 (Unit-bridged UETH earns 0%)
    default_ubtc_collateral_apr_pct: float = 1.0  # Legacy dataclass default; prod CLI/scheduler passes 0.0 (Unit-bridged UBTC earns 0%)
    min_hold_hours_before_passive_uw_exit: float = 24.0  # Opt-in longer hold floor (48h in prod) before passive underwater ROE exits
    max_spot_leg_rt_slip_bps: float = 0.0
    positive_basis_fast_track_cover_ratio: float = 0.0
    hysteresis_min_cum_bleed_bps: float = 0.0
    include_hlp_in_capital_hurdle: bool = False
    # Audit 0ded5a8: Exact 24h EWMA Locked Capital ROE entry hurdle + passive underwater ROE exit
    use_24h_ewma_roe_hurdle: bool = False
    locked_roe_buffer_apr_pct: float = 2.0
    enable_passive_underwater_roe_exit: bool = True
    # P1 #7: Composite kHYPE / HyperLend Collateral Loop (caps effective capital lock at ~1.05x-1.15x)
    enable_khype_collateral_loop: bool = True
    khype_loop_assets: tuple[str, ...] = ("HYPE", "KHYPE", "STHYPE")
    khype_loop_max_ltv: float = 0.60
    khype_loop_repay_ltv: float = 0.65
    khype_loop_liq_ltv: float = 0.80
    khype_loop_own_margin_floor: float = 0.10
    default_khype_staking_apr_pct: float = 3.0
    default_khype_borrow_apr_pct: float = 4.5
    # H1: Opt-in structural baseline floor carry override for liquid majors at HyperCore's 10.95% floor
    allow_baseline_floor_carry: bool = False
    min_net_apr_pct: float = 7.5
    # Blue-chip soft-persistence starter (BTC/ETH/SOL/HYPE) on streak=1 at reduced slot scale when carry & basis are clean
    enable_bluechip_soft_starter: bool = True
    bluechip_soft_starter_scale: float = 0.50
    enable_carry_amortized_basis_gate: bool = False  # Allow adverse basis down to min_exec_basis_bps - min(8, 0.5*24h_carry_bps) when payback <= 0.75*max_payback
    enable_24h_regime_shift_persistence_starter: bool = False  # Allow 0.50x starter when 24h positive share >= 75% & streak >= 2 even if trailing 7d lags
    enable_realistic_alo_fill_model: bool = False  # Scale passive ALO fills by min(spot_fill_prob, perp_fill_prob) < 100% + missed-quote pickoff penalty

    @property
    def one_way_fee_bps(self) -> float:
        if self.use_maker_fees:
            return self.spot_maker_fee_bps + self.perp_maker_fee_bps
        return self.spot_taker_fee_bps + self.perp_taker_fee_bps

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _is_liquid_pair(base_symbol: str, cfg: SpotPerpPaperConfig) -> bool:
    c = str(base_symbol or "").upper()
    return bool(c and c in {str(s).upper() for s in (cfg.liquid_pairs or ())})


def _effective_liq_guard(
    base_symbol: str,
    is_squeeze: bool,
    cfg: SpotPerpPaperConfig,
) -> tuple[float, float]:
    """Return ``(eff_max_perp_leverage, req_min_liq_distance_pct)`` consistently for entry & Step 3."""
    if cfg.use_tier_based_leverage and _is_liquid_pair(base_symbol, cfg):
        base_max_lev = max(float(cfg.max_perp_leverage), float(cfg.liquid_pair_max_perp_leverage))
        base_min_liq = float(cfg.liquid_pair_min_liq_distance_pct)
    else:
        base_max_lev = float(cfg.max_perp_leverage)
        base_min_liq = float(cfg.min_liq_distance_pct)
    if is_squeeze:
        return min(base_max_lev, 1.25), 50.0
    return base_max_lev, base_min_liq


def resolve_tier_perp_leverage(
    asset_tier: str,
    cfg: SpotPerpPaperConfig,
    *,
    max_leverage: int = 10,
    base_symbol: str = "",
) -> float:
    """Resolve perp leverage by liquid-pair override or asset tier, capped by market max_leverage."""
    cap = max(1.0, float(max_leverage or 10))
    if not cfg.use_tier_based_leverage:
        return min(cap, max(1.0, float(cfg.target_perp_leverage)))
    if base_symbol and _is_liquid_pair(base_symbol, cfg):
        raw = float(cfg.liquid_pair_perp_leverage)
        return min(cap, min(4.0, max(1.0, raw)))
    t = str(asset_tier or "")
    if t == "Gold RWA":
        raw = cfg.gold_rwa_perp_leverage
    elif t == "Crypto - Large Cap":
        raw = cfg.large_cap_perp_leverage
    elif t == "Crypto - Mid Cap":
        raw = cfg.mid_cap_perp_leverage
    else:
        raw = cfg.small_meme_perp_leverage
    return min(cap, max(1.0, float(raw)))


def _load_yield_benchmarks(
    data_root: Path | None,
    cfg: SpotPerpPaperConfig,
) -> tuple[float, float, dict[str, Any]]:
    """Load ``(tier0_apr_pct, yield_stack_apr_pct, ys_inputs)`` once per tick from local snapshots."""
    tier0_apr = float(cfg.tier0_lending_apr_pct)
    ys_apr = float(cfg.default_yield_stack_apr_pct)
    ys_inputs: dict[str, Any] = {}
    if data_root is None:
        return tier0_apr, ys_apr, ys_inputs
    ys_path = data_root / "hl_hyperevm_yield_stack" / "snapshot.json"
    ys_doc: dict[str, Any] | None = None
    if ys_path.is_file():
        try:
            raw = json.loads(ys_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                ys_doc = raw
        except Exception:
            ys_doc = None
    evm_path = data_root / "hl_hyperevm_defi" / "snapshot.json"
    evm_doc: dict[str, Any] | None = None
    if evm_path.is_file():
        try:
            raw_evm = json.loads(evm_path.read_text(encoding="utf-8"))
            if isinstance(raw_evm, dict):
                evm_doc = raw_evm
        except Exception:
            evm_doc = None
    resolved_t0 = compute_tier0_lending_apr_from_snapshots(
        ys_doc,
        evm_doc,
        default_tier0_apr_pct=float(cfg.tier0_lending_apr_pct),
    )
    if resolved_t0 is not None:
        tier0_apr = resolved_t0
    if isinstance(ys_doc, dict):
        from hl_quant.hl_hyperevm_yield_stack import is_allocatable_yield_stack_strategy

        raw_in = ys_doc.get("inputs")
        if isinstance(raw_in, dict):
            ys_inputs = raw_in

        peg_healthy = ys_doc.get("peg_healthy") is not False
        if isinstance(evm_doc, dict):
            evm_chain = evm_doc.get("chain") if isinstance(evm_doc.get("chain"), dict) else evm_doc
            if evm_doc.get("peg_healthy") is False or abs(as_float(evm_chain.get("usdt0_peg_discount_bps"), 0.0)) > 50.0:
                peg_healthy = False
        if peg_healthy:
            strat_cands = [
                as_float(s.get("net_deposit_apr_pct"))
                for s in (ys_doc.get("strategies") or [])
                if isinstance(s, dict)
                and is_allocatable_yield_stack_strategy(s)
                and as_float(s.get("net_deposit_apr_pct"), 0.0) > 0.0
                and (s.get("liq_buffer_pct") is None or as_float(s.get("liq_buffer_pct"), 0.0) >= 20.0)
            ]
            if strat_cands:
                ys_apr = max(ys_apr, max(strat_cands))
    if tier0_apr == float(cfg.tier0_lending_apr_pct):
        for fb_rel in (
            ("hl_autopilot", "state.json"),
            ("hl_frontier_history", "latest_summary.json"),
        ):
            fb_path = data_root / fb_rel[0] / fb_rel[1]
            if fb_path.is_file():
                try:
                    fb_doc = json.loads(fb_path.read_text(encoding="utf-8"))
                    if isinstance(fb_doc, dict):
                        rt_doc = fb_doc.get("risk_telemetry") if isinstance(fb_doc.get("risk_telemetry"), dict) else fb_doc
                        fb_t0 = as_float(rt_doc.get("tier0_lending_apr_pct"), 0.0)
                        if fb_t0 > 0.0:
                            tier0_apr = min(25.0, fb_t0)
                            break
                except Exception:
                    pass
    return tier0_apr, ys_apr, ys_inputs


def _resolve_spot_collateral_apr_pct(
    base_symbol: str,
    spot_token: str,
    ys_inputs: dict[str, Any],
    cfg: SpotPerpPaperConfig,
    *,
    direction: str = "forward",
) -> float:
    """Resolve yield-bearing spot collateral APR (%) across scan, entry, accrual, and exit."""
    if not cfg.enable_yield_bearing_collateral or direction == "reverse":
        return 0.0
    b = str(base_symbol or "").upper()
    tok = str(spot_token or "").upper()
    if tok in ("KHYPE", "STHYPE") or b == "HYPE":
        kh = as_float(ys_inputs.get("khype_apy_pct"))
        sh = as_float(ys_inputs.get("sthype_apy_pct"))
        if tok == "KHYPE" and kh > 0.0:
            return kh
        if tok == "STHYPE" and sh > 0.0:
            return sh
        return max(kh, sh, float(cfg.default_lst_collateral_apr_pct))
    if b == "FEUSD" or tok == "FEUSD":
        return max(as_float(ys_inputs.get("morpho_feusd_apy_pct")), float(cfg.default_lst_collateral_apr_pct))
    if tok in ("UETH", "ETH") or b == "ETH":
        return max(
            as_float(ys_inputs.get("ueth_apy_pct")),
            as_float(ys_inputs.get("eth_staking_apy_pct")),
            float(cfg.default_ueth_collateral_apr_pct),
        )
    if tok in ("UBTC", "BTC") or b == "BTC":
        return max(
            as_float(ys_inputs.get("ubtc_apy_pct")),
            as_float(ys_inputs.get("btc_yield_apy_pct")),
            float(cfg.default_ubtc_collateral_apr_pct),
        )
    return 0.0


def compute_spot_perp_locked_roe_hurdle_apr(
    *,
    tier0_apr_pct: float,
    hlp_apr_pct: float,
    rt_cost_bps: float,
    capital_lock_multiplier: float,
    amort_days: float = 7.0,
    buffer_apr_pct: float = 2.0,
    net_collateral_yield_apr_pct: float = 0.0,
) -> tuple[float, float]:
    """Compute exact Locked Capital ROE entry hurdle for Spot+Perp carry.

    Formula:
        required_locked_roe = max(Tier0, HLP) + (RT_Cost_pct * 365 / amort_days) + buffer_apr_pct
        required_nominal_funding_ewma_24h = required_locked_roe * capital_lock_multiplier - net_collateral_yield_apr

    Returns ``(required_locked_roe_apr_pct, required_nominal_funding_apr_pct)``.
    """
    reserve_apr = max(0.0, as_float(tier0_apr_pct, 0.0), as_float(hlp_apr_pct, 0.0))
    rt_cost_pct = max(0.0, as_float(rt_cost_bps, 0.0)) / 100.0
    amort_drag_apr = rt_cost_pct * (365.0 / max(1.0, as_float(amort_days, 7.0)))
    req_locked_roe = reserve_apr + amort_drag_apr + max(0.0, as_float(buffer_apr_pct, 0.0))
    mult = max(1.0, as_float(capital_lock_multiplier, 1.0))
    req_nominal = req_locked_roe * mult - as_float(net_collateral_yield_apr_pct, 0.0)
    return round(req_locked_roe, 4), round(req_nominal, 4)


def compute_spot_perp_exit_roe_hurdle_apr(
    *,
    exit_benchmark_apr_pct: float,
    exit_cost_usd: float,
    net_equity_usd: float,
    exit_amort_days: float = 14.0,
    entry_roe_hurdle_apr_pct: float | None = None,
    min_hysteresis_gap_apr_pct: float = 0.01,
) -> float:
    """Compute sunk-cost-aware passive ROE exit hurdle: ``exit_benchmark - exit_fee_amortization``.

    Strictly guarantees ``exit_roe_hurdle < entry_roe_hurdle`` when ``entry_roe_hurdle_apr_pct``
    is provided (hysteresis invariant).
    """
    bench = max(0.0, as_float(exit_benchmark_apr_pct, 0.0))
    eq = max(1.0, as_float(net_equity_usd, 1.0))
    cost = max(0.0, as_float(exit_cost_usd, 0.0))
    amort_d = max(1.0, as_float(exit_amort_days, 14.0))
    exit_fee_amort_apr = (cost / eq) * 100.0 * (365.0 / amort_d)
    exit_hurdle = bench - exit_fee_amort_apr
    if entry_roe_hurdle_apr_pct is not None:
        max_allowed = float(entry_roe_hurdle_apr_pct) - max(1e-4, as_float(min_hysteresis_gap_apr_pct, 0.01))
        if exit_hurdle >= max_allowed:
            exit_hurdle = max_allowed
    return round(exit_hurdle, 4)


def _is_khype_loop_eligible(
    base_symbol: str,
    spot_token: str,
    cfg: SpotPerpPaperConfig,
    *,
    direction: str = "forward",
    use_portfolio_margin: bool = False,
    only_isolated: bool = False,
    is_proxy_hedge: bool = False,
) -> bool:
    if (
        not cfg.enable_khype_collateral_loop
        or not cfg.enable_yield_bearing_collateral
        or direction == "reverse"
        or use_portfolio_margin
        or only_isolated
        or is_proxy_hedge
    ):
        return False
    allowed = {str(x).upper() for x in cfg.khype_loop_assets}
    return str(base_symbol or "").upper() in allowed or str(spot_token or "").upper() in allowed


def _resolve_khype_loop_rates(
    ys_inputs: dict[str, Any],
    cfg: SpotPerpPaperConfig,
    data_root: Path | None = None,
) -> tuple[float, float]:
    """Resolve live ``(khype_staking_apr_pct, hyperlend_borrow_apr_pct)`` from HyperEVM snapshots with safe defaults."""
    staking_apr = as_float(ys_inputs.get("khype_apy_pct"), 0.0)
    if staking_apr <= 0.0:
        staking_apr = as_float(ys_inputs.get("sthype_apy_pct"), 0.0)
    borrow_apr = 0.0
    for key in (
        "hyperlend_borrow_apr_pct",
        "hyperlend_usdc_borrow_apr_pct",
        "felix_borrow_apr_pct",
        "felix_feusd_borrow_apr_pct",
        "stable_borrow_apr_pct",
    ):
        val = as_float(ys_inputs.get(key), 0.0)
        if val > 0.0:
            borrow_apr = val
            break

    if (staking_apr <= 0.0 or borrow_apr <= 0.0) and data_root is not None:
        for rel in (
            "hl_hyperevm_defi/snapshot.json",
            "paper/hl_hyperevm_defi/snapshot.json",
            "hl_hyperevm_yield_stack/snapshot.json",
            "paper/hl_hyperevm_yield_stack/snapshot.json",
        ):
            p = data_root / rel
            if not p.is_file():
                continue
            try:
                doc = json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                continue
            if not isinstance(doc, dict):
                continue
            inp = doc.get("inputs") if isinstance(doc.get("inputs"), dict) else doc
            if staking_apr <= 0.0:
                for sk in ("khype_apy_pct", "khype_staking_apr_pct", "sthype_apy_pct"):
                    sv = as_float(inp.get(sk), as_float(doc.get(sk), 0.0))
                    if sv > 0.0:
                        staking_apr = sv
                        break
            if borrow_apr <= 0.0:
                for bk in (
                    "hyperlend_borrow_apr_pct",
                    "hyperlend_usdc_borrow_apr_pct",
                    "felix_borrow_apr_pct",
                    "felix_feusd_borrow_apr_pct",
                    "stable_borrow_apr_pct",
                ):
                    bv = as_float(inp.get(bk), as_float(doc.get(bk), 0.0))
                    if bv > 0.0:
                        borrow_apr = bv
                        break
            if staking_apr > 0.0 and borrow_apr > 0.0:
                break

    if staking_apr <= 0.0:
        staking_apr = max(float(cfg.default_khype_staking_apr_pct), float(cfg.default_lst_collateral_apr_pct))
    if borrow_apr <= 0.0:
        borrow_apr = float(cfg.default_khype_borrow_apr_pct)
    return round(min(20.0, max(0.0, staking_apr)), 3), round(min(25.0, max(0.0, borrow_apr)), 3)


def _compute_khype_loop_sizing(
    perp_leverage: float,
    *,
    max_ltv: float = 0.60,
    own_margin_floor: float = 0.10,
) -> tuple[float, float, float]:
    """Compute ``(own_perp_margin_ratio, borrowed_margin_ratio, capital_lock_multiplier)`` for kHYPE/HyperLend loop.

    With ``perp_leverage=2.3`` (full perp margin ``0.4348``), ``max_ltv=0.60``, and ``own_margin_floor=0.10``:
    - ``borrowed_margin_ratio = min(0.60, max(0.0, 0.4348 - 0.10)) = 0.3348`` (safe LTV 33.5%)
    - ``own_perp_margin_ratio = 0.4348 - 0.3348 = 0.10``
    - ``capital_lock_multiplier = 1.0 + 0.10 = 1.10x`` (down from ``1.4348x``!)
    """
    lev = max(1.0, as_float(perp_leverage, 2.0))
    full_perp_ratio = 1.0 / lev
    safe_ltv = min(0.65, max(0.0, as_float(max_ltv, 0.60)))
    floor_m = min(full_perp_ratio, max(0.05, as_float(own_margin_floor, 0.10)))
    borrowed_ratio = min(safe_ltv, max(0.0, full_perp_ratio - floor_m))
    own_perp_ratio = max(0.0, full_perp_ratio - borrowed_ratio)
    cap_lock_mult = 1.0 + own_perp_ratio
    return round(own_perp_ratio, 6), round(borrowed_ratio, 6), round(cap_lock_mult, 6)


def _compute_spot_leg_rt_slip_bps(
    sb: list[tuple[float, float]],
    sa: list[tuple[float, float]],
    clip_usd: float,
) -> float | None:
    """Measure round-trip VWAP slippage (bps) on the spot L2 book alone for ``clip_usd``."""
    if not isinstance(sb, (list, tuple)) or not isinstance(sa, (list, tuple)) or not sb or not sa or clip_usd <= 0.0:
        return None
    if not isinstance(sb[0], (list, tuple)) or len(sb[0]) < 2 or not isinstance(sa[0], (list, tuple)) or len(sa[0]) < 2:
        return None
    best_bid = as_float(sb[0][0])
    best_ask = as_float(sa[0][0])
    if best_bid <= 0.0 or best_ask <= 0.0 or best_ask < best_bid:
        return None
    mid = 0.5 * (best_bid + best_ask)

    def _vwap(levels: list[tuple[float, float]]) -> float | None:
        rem = clip_usd
        qty_tot = 0.0
        usd_tot = 0.0
        for lvl in levels:
            if not isinstance(lvl, (list, tuple)) or len(lvl) < 2:
                continue
            px = as_float(lvl[0])
            sz = as_float(lvl[1])
            if px <= 0.0 or sz <= 0.0:
                continue
            lvl_usd = px * sz
            take_usd = min(rem, lvl_usd)
            qty_tot += take_usd / px
            usd_tot += take_usd
            rem -= take_usd
            if rem <= 1e-6:
                break
        if rem > 1e-2 or qty_tot <= 0.0:
            return None
        return usd_tot / qty_tot

    buy_vwap = _vwap(sa)
    sell_vwap = _vwap(sb)
    if buy_vwap is None or sell_vwap is None:
        return None
    buy_slip = max(0.0, (buy_vwap - mid) / mid * 1e4)
    sell_slip = max(0.0, (mid - sell_vwap) / mid * 1e4)
    return round(buy_slip + sell_slip, 3)


def _split_raw_l2_book(raw_book: Any) -> tuple[Any, Any]:
    if isinstance(raw_book, (tuple, list)) and len(raw_book) == 2:
        return raw_book[0], raw_book[1]
    return [], []


def _quote_spot_perp_alo_legs(
    *,
    base_symbol: str,
    spot_pair: str,
    direction: str,
    is_exit: bool,
    notional_usd: float,
    spot_mid_px: float,
    perp_mark_px: float,
    spot_book: tuple[list[tuple[float, float]], list[tuple[float, float]]] | None,
    perp_book: tuple[list[tuple[float, float]], list[tuple[float, float]]] | None,
    cfg: SpotPerpPaperConfig,
    now_ms: int | None = None,
) -> dict[str, Any]:
    """Compute dual-leg Post-Only Maker (ALO) execution quotes for Spot+Perp via M5 passive layer."""
    is_rev = direction == "reverse"
    if not is_exit:
        spot_side = "sell" if is_rev else "buy"
        perp_side = "buy" if is_rev else "sell"
    else:
        spot_side = "buy" if is_rev else "sell"
        perp_side = "sell" if is_rev else "buy"

    spot_q: PassiveLegExecutionQuote = compute_passive_execution_quote(
        spot_pair,
        spot_side,
        l2_book=spot_book,
        mid_px=spot_mid_px if spot_mid_px > 0 else None,
        notional_usd=notional_usd,
        urgency=cfg.alo_urgency,
        maker_fee_bps=cfg.spot_maker_fee_bps,
        reduce_only=False,
        now_ms=now_ms,
    )
    perp_q: PassiveLegExecutionQuote = compute_passive_execution_quote(
        base_symbol,
        perp_side,
        l2_book=perp_book,
        mid_px=perp_mark_px if perp_mark_px > 0 else None,
        notional_usd=notional_usd,
        urgency=cfg.alo_urgency,
        maker_fee_bps=cfg.perp_maker_fee_bps,
        reduce_only=bool(is_exit),
        now_ms=now_ms,
    )
    halt_reasons = list(dict.fromkeys(r for r in (spot_q.halt_reason, perp_q.halt_reason) if r))
    halt_reason = ";".join(halt_reasons) if halt_reasons else None
    if cfg.enforce_alo_maker_fee_floor:
        spot_eff_bps = max(float(spot_q.effective_cost_bps), max(0.0, float(cfg.spot_maker_fee_bps)))
        perp_eff_bps = max(float(perp_q.effective_cost_bps), max(0.0, float(cfg.perp_maker_fee_bps)))
    else:
        spot_eff_bps = float(spot_q.effective_cost_bps)
        perp_eff_bps = float(perp_q.effective_cost_bps)
    return {
        "spot_quote": spot_q,
        "perp_quote": perp_q,
        "effective_cost_bps": round(spot_eff_bps + perp_eff_bps, 4),
        "spot_limit_px": spot_q.limit_px,
        "perp_limit_px": perp_q.limit_px,
        "post_only_safe": bool(spot_q.post_only_safe and perp_q.post_only_safe and not halt_reasons),
        "fill_prob_est": round(min(float(spot_q.fill_prob_est), float(perp_q.fill_prob_est)), 4),
        "halt_reason": halt_reason,
        "used_l2_fallback": bool(spot_q.used_l2_fallback or perp_q.used_l2_fallback),
        "tif": "Alo",
    }


def _coerce_finite_float(v: object) -> float | None:
    if v is None or isinstance(v, bool) or type(v).__name__ in ("bool", "bool_"):
        return None
    try:
        x = float(v)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def _coerce_rate_list(items: list[Any] | tuple[Any, ...]) -> list[float]:
    out: list[float] = []
    for item in items:
        val = _coerce_finite_float(item)
        if val is not None:
            out.append(val)
    return out


def compute_funding_half_life_hours(
    rates: list[float] | tuple[float, ...],
    *,
    max_half_life_hours: float = 720.0,
    step_hours: float = 1.0,
    directional_sign: float | None = None,
) -> float | None:
    """Estimate funding-rate persistence half-life (hours) via zero-intercept AR(1) ``r_{t+1} = phi * r_t``.

    Returns ``None`` if fewer than 12 finite observations are available (or all zero with no signal).
    When ``directional_sign`` is ``+1.0`` or ``-1.0``, clips adverse-sign intervals at ``0.0`` so a
    prior opposite-sign regime cannot inflate the persistence of a brand-new sign flip.
    """
    vals = _coerce_rate_list(rates)
    if len(vals) < 12:
        return None
    dt_step = max(0.25, float(step_hours))
    if directional_sign is not None:
        sgn = 1.0 if directional_sign >= 0.0 else -1.0
        vals = [max(0.0, sgn * v) for v in vals]
        if vals[-1] <= 0.0:
            return 1.0

    # Structural-shelf & upside-spike protection (Bug 3B):
    # A transient upside funding spike (e.g. +106% -> +10.95% HL baseline) must not dominate
    # sum(y^2) 100x and collapse half-life to 1.9h when >= 85% of the lookback stays on a positive shelf.
    shelf_floor_hl: float | None = None
    if directional_sign is not None and vals[-1] > 0.0:
        sorted_v = sorted(vals)
        med_v = sorted_v[len(sorted_v) // 2]
        frac_above_cur = sum(1 for v in vals if v >= 0.80 * vals[-1]) / float(len(vals))
        span_h = float(len(vals)) * dt_step
        if med_v > 0.0 and vals[-1] >= 0.85 * med_v and frac_above_cur >= 0.85:
            spike_cap = max(2.0 * med_v, 1.5 * vals[-1])
            vals = [min(v, spike_cap) for v in vals]
            if span_h >= 24.0:
                shelf_floor_hl = min(float(max_half_life_hours), max(168.0, span_h))

    y = vals[:-1]
    y_next = vals[1:]
    denom = sum(v * v for v in y)
    if denom <= 1e-18:
        if abs(vals[-1]) <= 1e-9:
            return None
        if all(abs(v - vals[-1]) <= 1e-12 for v in vals):
            return float(max_half_life_hours)
        return round(shelf_floor_hl, 2) if shelf_floor_hl is not None else 1.0
    phi = sum(y[i] * y_next[i] for i in range(len(y))) / denom
    if not math.isfinite(phi):
        return None
    if phi >= 1.0 - 1e-6:
        mean_abs = abs(sum(vals) / len(vals))
        return float(max_half_life_hours) if mean_abs > 1e-9 else 1.0
    if phi <= 1e-6:
        return round(shelf_floor_hl, 2) if shelf_floor_hl is not None else 1.0
    hl = (-math.log(2.0) / math.log(phi)) * dt_step
    if not math.isfinite(hl):
        return None
    if shelf_floor_hl is not None:
        hl = max(hl, shelf_floor_hl)
    return round(max(1.0, min(float(max_half_life_hours), hl)), 2)


def load_local_boros_fixed_rates(
    data_root: Path | None,
    *,
    now_ms: int | None = None,
    max_snapshot_age_ms: int = 24 * 3_600_000,
) -> dict[str, dict[str, Any]]:
    """Load actionable, non-stale Hyperliquid fixed-rate bids from local ``hl_boros/snapshot.json``."""
    if data_root is None:
        return {}
    snap_path = data_root / "hl_boros" / "snapshot.json"
    if not snap_path.is_file():
        return {}
    try:
        doc = json.loads(snap_path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    if not isinstance(doc, dict):
        return {}
    ref_ms = int(now_ms if now_ms is not None else time.time() * 1000)
    obs_ms = int(as_float(doc.get("observed_at_ms"), 0.0))
    if obs_ms > 0 and max_snapshot_age_ms > 0 and (ref_ms - obs_ms) > max_snapshot_age_ms:
        return {}
    markets = doc.get("markets")
    if not isinstance(markets, list):
        return {}
    out: dict[str, dict[str, Any]] = {}
    for m in markets:
        if not isinstance(m, dict):
            continue
        if not m.get("is_hyperliquid") or m.get("is_spread_market") or not m.get("is_actionable", True):
            continue
        raw_mat = as_float(m.get("maturity_ts", m.get("maturity_ms")), 0.0)
        if raw_mat > 0.0:
            mat_ms = int(raw_mat * 1000.0) if raw_mat < 1e12 else int(raw_mat)
            days = (mat_ms - ref_ms) / 86_400_000.0
        else:
            days = as_float(m.get("days_to_maturity"), 0.0)
            mat_ms = (obs_ms if obs_ms > 0 else ref_ms) + int(days * 86_400_000.0)
            days = (mat_ms - ref_ms) / 86_400_000.0
        bid = m.get("best_bid_apr_pct")
        if days < 7.0 or bid is None:
            continue
        u = str(m.get("underlying") or "").upper()
        bid_f = float(bid)
        if not u:
            continue
        if u not in out or bid_f > float(out[u]["fixed_bid_apr_pct"]):
            out[u] = {
                "fixed_bid_apr_pct": round(bid_f, 2),
                "days_to_maturity": round(days, 2),
                "maturity_ms": mat_ms,
                "market_name": str(m.get("name") or u),
            }
    return out


# --------------------------------------------------------------------------- Live Readers & Scanner


def fetch_hlp_vault_summary(
    client: httpx.Client,
    *,
    vault_address: str = evm.HLP_VAULT_ADDRESS,
    info_url: str = HL_INFO_URL,
) -> tuple[float, float]:
    """Fetch live HLP parent vault ``(apr_pct, tvl_usd)`` with a single lightweight POST."""
    r = client.post(info_url, json={"type": "vaultDetails", "vaultAddress": vault_address})
    r.raise_for_status()
    vd = r.json() or {}
    if not isinstance(vd, dict):
        return 0.0, 0.0
    apr_pct = round(as_float(vd.get("apr")) * 100.0, 2)
    tvl_usd = 0.0
    for p_name, p_data in vd.get("portfolio") or []:
        if p_name == "allTime":
            hist = (p_data or {}).get("accountValueHistory") or []
            if hist:
                tvl_usd = round(as_float(hist[-1][1]), 2)
            break
    return apr_pct, tvl_usd


def fetch_boros_hl_fixed_rates(client: httpx.Client) -> dict[str, float]:
    """Optional lookup of live Pendle Boros fixed-bid APRs (%) by underlying for HL perps."""
    out: dict[str, float] = {}
    try:
        _, mkts = boros.fetch_boros_active_markets(client)
        for m in mkts:
            if not (
                m.is_hyperliquid
                and not m.is_spread_market
                and m.days_to_maturity >= 7.0
                and m.is_actionable
            ):
                continue
            if m.best_bid_apr_pct is None:
                continue
            u = m.underlying.upper()
            if u not in out or m.best_bid_apr_pct > out[u]:
                out[u] = round(float(m.best_bid_apr_pct), 2)
    except Exception:
        return {}
    return out


def _bus_enabled() -> bool:
    return os.environ.get("HL_MARKET_DATA_BUS_ENABLED", "").strip().lower() in {"1", "true", "yes", "on"}


def _live_borrow_rates_enabled(
    cfg: SpotPerpPaperConfig,
    *,
    explicit_override: bool | None = None,
) -> bool:
    if explicit_override is not None:
        return bool(explicit_override)
    if cfg.use_live_borrow_rates:
        return True
    return os.environ.get("HL_USE_LIVE_BORROW_RATES", "").strip().lower() in {"1", "true", "yes", "on"}


def _baseline_floor_carry_enabled(
    cfg: SpotPerpPaperConfig,
    *,
    explicit_override: bool | None = None,
) -> bool:
    if explicit_override is not None:
        return bool(explicit_override)
    if cfg.allow_baseline_floor_carry:
        return True
    return os.environ.get("HL_SPOT_PERP_ALLOW_BASELINE_CARRY", "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def load_perp_contexts_from_bus(
    *,
    bus_snapshot: dict[str, Any] | None = None,
    bus_data_root: Path | None = None,
    max_age_s: float = 30.0,
    now_ms: int | None = None,
) -> tuple[dict[str, dict[str, Any]] | None, dict[str, Any] | None]:
    """Extract HyperCore perp contexts from a fresh shared MarketDataBus snapshot (or ``(None, None)``)."""
    if bus_snapshot is None and bus_data_root is None and not _bus_enabled():
        return None, None
    snap = bus_snapshot
    if snap is None:
        snap = load_fresh_bus_snapshot(bus_data_root, max_age_s=max_age_s, now_ms=now_ms)
        if snap is None and bus_data_root is not None and _bus_enabled():
            snap = load_fresh_bus_snapshot(None, max_age_s=max_age_s, now_ms=now_ms)
    if snap is None:
        return None, None
    mids, ctxs = extract_mids_and_ctxs_from_bus(snap)
    perps: dict[str, dict[str, Any]] = {}
    for coin, ctx in ctxs.items():
        mark = as_float(ctx.get("mark_px"), as_float(mids.get(coin)))
        funding_raw = ctx.get("funding_rate_h", ctx.get("funding"))
        oi_usd_raw = ctx.get("oi_usd")
        day_vol_raw = ctx.get("day_vol_usd")
        if mark <= 0 or funding_raw is None or oi_usd_raw is None or day_vol_raw is None:
            continue
        oi_usd = as_float(oi_usd_raw)
        day_vol = as_float(day_vol_raw)
        if oi_usd <= 0 or day_vol <= 0:
            continue
        oracle = as_float(ctx.get("oracle_px"))
        perps[coin] = {
            "coin": coin,
            "mark_px": mark,
            "oracle_px": oracle if oracle > 0 else mark,
            "funding_rate_h": as_float(funding_raw),
            "day_vol_usd": day_vol,
            "oi_usd": oi_usd,
            "only_isolated": bool(ctx.get("only_isolated", False)),
            "max_leverage": int(ctx.get("max_leverage") or 10),
        }
    if not perps:
        return None, None
    return perps, snap


def fetch_matched_spot_perp_markets(
    client: httpx.Client,
    *,
    info_url: str = HL_INFO_URL,
    min_spot_vol_usd: float = 10_000.0,
    include_bases: set[str] | None = None,
    bus_snapshot: dict[str, Any] | None = None,
    bus_data_root: Path | None = None,
    bus_max_age_s: float = 30.0,
    now_ms: int | None = None,
) -> list[dict[str, Any]]:
    """Fetch HyperCore USDC spot pairs matched cleanly via ``ctx['coin']`` to HyperCore perps.

    Note: ``spotMetaAndAssetCtxs`` universe and ctx lists are NOT index-aligned (ctxs include
    delisted/historical pairs), so matching MUST join on ``ctx['coin'] == u['name']``.
    Currently held ``include_bases`` bypass the ``min_spot_vol_usd`` and ``[0.90, 1.10]`` parity
    filters so depegged or illiquid open positions are accurately marked to market and closed.
    """
    held_bases = set(include_bases or set())
    held_upper = {b.upper() for b in held_bases}
    bus_perps, resolved_snap = load_perp_contexts_from_bus(
        bus_snapshot=bus_snapshot,
        bus_data_root=bus_data_root,
        max_age_s=bus_max_age_s,
        now_ms=now_ms,
    )
    if bus_perps is not None:
        perps = bus_perps
    else:
        p_resp = client.post(info_url, json={"type": "metaAndAssetCtxs"})
        p_resp.raise_for_status()
        p_meta, p_ctxs = p_resp.json()
        perps = {}
        for u, ctx in zip(p_meta.get("universe") or [], p_ctxs or [], strict=False):
            if u.get("isDelisted"):
                continue
            coin = str(u.get("name") or "").strip()
            mark = as_float(ctx.get("markPx"))
            if not coin or mark <= 0:
                continue
            perps[coin] = {
                "coin": coin,
                "mark_px": mark,
                "oracle_px": as_float(ctx.get("oraclePx")) if as_float(ctx.get("oraclePx")) > 0 else mark,
                "funding_rate_h": as_float(ctx.get("funding")),
                "day_vol_usd": as_float(ctx.get("dayNtlVlm")),
                "oi_usd": as_float(ctx.get("openInterest")) * mark,
                "only_isolated": bool(u.get("onlyIsolated", False))
                or str(u.get("marginMode") or "") in {"strictIsolated", "noCross", "onlyIsolated"},
                "max_leverage": int(u.get("maxLeverage") or 10),
            }

    if (
        resolved_snap is not None
        and isinstance(resolved_snap.get("spot_meta_and_ctxs"), list)
        and len(resolved_snap["spot_meta_and_ctxs"]) == 2
    ):
        s_meta, s_ctxs = resolved_snap["spot_meta_and_ctxs"]
    else:
        s_resp = client.post(info_url, json={"type": "spotMetaAndAssetCtxs"})
        s_resp.raise_for_status()
        s_meta, s_ctxs = s_resp.json()
    tokens_by_idx = {int(t["index"]): t for t in (s_meta.get("tokens") or [])}
    univ_by_name = {str(u.get("name")): u for u in (s_meta.get("universe") or [])}

    # Keep the highest-volume USDC spot pair per underlying perp (prefer exact canonical bridge over proxy).
    best_by_perp: dict[str, dict[str, Any]] = {}
    for ctx in s_ctxs or []:
        pair_name = str(ctx.get("coin") or "")
        u = univ_by_name.get(pair_name)
        if not u:
            continue
        toks = u.get("tokens") or []
        if len(toks) < 2:
            continue
        t0 = tokens_by_idx.get(int(toks[0]), {})
        t1 = tokens_by_idx.get(int(toks[1]), {})
        quote = str(t1.get("name") or "").upper()
        if quote != "USDC":
            continue
        spot_tok = str(t0.get("name") or "").strip()
        spot_mid = as_float(ctx.get("midPx")) if as_float(ctx.get("midPx")) > 0 else as_float(ctx.get("markPx"))
        spot_vol = as_float(ctx.get("dayNtlVlm"))
        if not spot_tok or spot_mid <= 0:
            continue

        perp_cand = SPOT_TO_PERP_ALIASES.get(spot_tok, spot_tok)
        if perp_cand not in perps and spot_tok.startswith("U") and spot_tok[1:] in perps:
            perp_cand = spot_tok[1:]
        if perp_cand not in perps:
            continue

        is_held = perp_cand in held_bases or perp_cand.upper() in held_upper
        if not is_held and spot_vol < min_spot_vol_usd:
            continue

        p = perps[perp_cand]
        ratio = spot_mid / p["mark_px"]
        if not is_held and not (0.90 <= ratio <= 1.10):
            continue

        is_proxy = (spot_tok, perp_cand) in PROXY_HEDGE_PAIRS
        row = {
            "base_symbol": perp_cand,
            "spot_pair": pair_name,
            "spot_token": spot_tok,
            "quote_token": quote,
            "is_proxy_hedge": is_proxy,
            "spot_mid_px": spot_mid,
            "spot_day_vol_usd": spot_vol,
            "perp_mark_px": p["mark_px"],
            "perp_oracle_px": p["oracle_px"],
            "funding_rate_h": p["funding_rate_h"],
            "perp_day_vol_usd": p["day_vol_usd"],
            "perp_oi_usd": p["oi_usd"],
            "only_isolated": p["only_isolated"],
            "max_leverage": p["max_leverage"],
        }
        prev = best_by_perp.get(perp_cand)
        if prev is None or (prev["is_proxy_hedge"] and not is_proxy) or (
            prev["is_proxy_hedge"] == is_proxy and spot_vol > prev["spot_day_vol_usd"]
        ):
            best_by_perp[perp_cand] = row

    rows = list(best_by_perp.values())
    rows.sort(key=lambda r: (-r["spot_day_vol_usd"], r["base_symbol"]))
    return rows


def _evaluate_spot_perp_live_borrow(
    spot_token: str,
    base_symbol: str,
    *,
    is_proxy_hedge: bool,
    notional_usd: float,
    reserves: Mapping[str, BorrowReserveState] | None,
    cfg: SpotPerpPaperConfig,
    now_ms: int,
    fail_closed_override: bool | None = None,
) -> BorrowGateDecision:
    fail_closed = (
        bool(cfg.borrow_fail_closed_on_missing or cfg.require_verified_live_borrow)
        if fail_closed_override is None
        else bool(fail_closed_override)
    )
    max_age_s = max(1.0, float(cfg.max_borrow_quote_age_ms) / 1000.0)
    decision = evaluate_borrow_gate(
        spot_token,
        notional_usd,
        reserves,
        default_borrow_apr_pct=cfg.default_spot_borrow_apr_pct,
        max_utilization_pct=cfg.max_borrow_utilization_pct,
        min_available_usd=cfg.min_borrow_available_usd,
        max_age_s=max_age_s,
        now_ms=now_ms,
        fail_closed_on_missing=fail_closed,
    )
    if (
        decision.source in {"missing", "default_fallback"}
        and not is_proxy_hedge
        and str(spot_token).strip().upper() != str(base_symbol).strip().upper()
    ):
        alt = evaluate_borrow_gate(
            base_symbol,
            notional_usd,
            reserves,
            default_borrow_apr_pct=cfg.default_spot_borrow_apr_pct,
            max_utilization_pct=cfg.max_borrow_utilization_pct,
            min_available_usd=cfg.min_borrow_available_usd,
            max_age_s=max_age_s,
            now_ms=now_ms,
            fail_closed_on_missing=fail_closed,
        )
        if alt.source not in {"missing", "default_fallback"}:
            return alt
    return decision


def scan_spot_perp_opportunities(
    client: httpx.Client | None = None,
    *,
    cfg: SpotPerpPaperConfig = SpotPerpPaperConfig(),
    clip_usd: float | None = None,
    fetch_l2: bool = True,
    fetch_boros: bool = False,
    markets: list[dict[str, Any]] | None = None,
    book_fetcher: Any = None,
    hlp_summary: tuple[float, float] | None = None,
    include_bases: set[str] | None = None,
    info_url: str = HL_INFO_URL,
    now_ms: int | None = None,
    funding_history_map: dict[str, Any] | None = None,
    funding_history_cache: dict[str, list[float]] | None = None,
    borrow_quotes: Mapping[str, BorrowQuote | Sequence[BorrowQuote]] | Sequence[BorrowQuote] | None = None,
    borrow_reserves: Mapping[str, BorrowReserveState] | None = None,
    use_live_borrow_rates: bool | None = None,
    allow_baseline_floor_carry: bool | None = None,
    bus_snapshot: dict[str, Any] | None = None,
    bus_data_root: Path | None = None,
) -> SpotPerpScanSnapshot:
    """Scan all matched HyperCore Spot+Perp pairs with L2 VWAP slippage, fees, and payback."""
    ts_ms = int(now_ms if now_ms is not None else time.time() * 1000)
    obs_utc = datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lev = max(1.0, float(cfg.target_perp_leverage))
    cap_eff = lev / (lev + 1.0)
    target_clip = float(clip_usd if clip_usd is not None else cfg.slot_equity_usd * cap_eff)
    held_bases = set(include_bases or set())
    fh_cache = funding_history_cache if funding_history_cache is not None else {}

    own_client = client is None and (
        markets is None
        or hlp_summary is None
        or fetch_boros
        or (fetch_l2 and book_fetcher is None and bool(markets))
    )
    http_client = client or (httpx.Client(timeout=20.0) if own_client else None)
    try:
        if markets is None:
            assert http_client is not None
            raw_markets = fetch_matched_spot_perp_markets(
                http_client,
                info_url=info_url,
                min_spot_vol_usd=10_000.0,
                include_bases=held_bases,
                bus_snapshot=bus_snapshot,
                bus_data_root=bus_data_root,
                now_ms=ts_ms,
            )
        else:
            raw_markets = list(markets)

        if hlp_summary is not None:
            hlp_apr, hlp_tvl = hlp_summary
        else:
            try:
                assert http_client is not None
                hlp_apr, hlp_tvl = fetch_hlp_vault_summary(http_client, info_url=info_url)
            except Exception:
                hlp_apr, hlp_tvl = cfg.default_hlp_apr_pct, 0.0

        boros_rates: dict[str, float] = {}
        if fetch_boros and http_client is not None:
            boros_rates = fetch_boros_hl_fixed_rates(http_client)

        eff_use_live_borrow = _live_borrow_rates_enabled(cfg, explicit_override=use_live_borrow_rates)
        eff_allow_baseline_carry = _baseline_floor_carry_enabled(
            cfg,
            explicit_override=allow_baseline_floor_carry,
        )
        live_borrow_reserves: Mapping[str, BorrowReserveState] | None = borrow_reserves
        if (
            live_borrow_reserves is None
            and eff_use_live_borrow
            and cfg.enable_reverse_carry
            and http_client is not None
        ):
            live_borrow_reserves = fetch_live_borrow_reserves(
                http_client,
                info_url=info_url,
                now_ms=ts_ms,
            )

        def _default_book(coin_key: str) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
            assert http_client is not None
            return cds.fetch_dex_l2_book(http_client, "hyperliquid", coin_key, info_url=info_url)

        get_book = book_fetcher or _default_book
        one_way_fee = cfg.one_way_fee_bps
        rt_fee_bps = 2.0 * one_way_fee

        opps: list[SpotPerpOpportunity] = []
        for m in raw_markets:
            base = str(m["base_symbol"])
            spot_pair = str(m["spot_pair"])
            spot_tok = str(m["spot_token"])
            is_proxy = bool(m.get("is_proxy_hedge", False))
            only_iso = bool(m.get("only_isolated", False))
            raw_spot_mid = _coerce_finite_float(m.get("spot_mid_px"))
            raw_perp_mark = _coerce_finite_float(m.get("perp_mark_px"))
            raw_fund_h = _coerce_finite_float(m.get("funding_rate_h"))
            non_finite_mark = (
                raw_spot_mid is None
                or raw_spot_mid <= 0.0
                or raw_perp_mark is None
                or raw_perp_mark <= 0.0
            )
            non_finite_funding = raw_fund_h is None
            if non_finite_mark and base not in held_bases:
                continue
            spot_mid = raw_spot_mid if (raw_spot_mid is not None and raw_spot_mid > 0.0) else 0.0
            perp_mark = raw_perp_mark if (raw_perp_mark is not None and raw_perp_mark > 0.0) else 0.0
            raw_perp_ora = _coerce_finite_float(m.get("perp_oracle_px"))
            perp_ora = raw_perp_ora if (raw_perp_ora is not None and raw_perp_ora > 0.0) else perp_mark
            mark_basis_bps = round((perp_mark - spot_mid) / spot_mid * 1e4, 2) if (spot_mid > 0.0 and perp_mark > 0.0) else 0.0
            fund_h = raw_fund_h if raw_fund_h is not None else 0.0
            fund_apr = round(fund_h * HOURS_PER_YEAR * 100.0, 2)
            is_reverse = bool(cfg.enable_reverse_carry and fund_apr <= -cfg.entry_apr_pct)
            direction = "reverse" if is_reverse else "forward"
            borrow_apr = float(cfg.default_spot_borrow_apr_pct) if is_reverse else 0.0
            borrow_verified: bool | None = None
            borrow_venue: str | None = None
            borrow_available_usd: float | None = None
            borrow_rate_source: str | None = None
            borrow_utilization_pct: float | None = None
            borrow_reject_reason: str | None = None
            if is_reverse and borrow_quotes is None and (eff_use_live_borrow or live_borrow_reserves is not None):
                b_dec = _evaluate_spot_perp_live_borrow(
                    spot_tok,
                    base,
                    is_proxy_hedge=is_proxy,
                    notional_usd=target_clip,
                    reserves=live_borrow_reserves,
                    cfg=cfg,
                    now_ms=ts_ms,
                )
                borrow_apr = float(b_dec.borrow_apr_pct)
                borrow_rate_source = b_dec.source
                borrow_utilization_pct = b_dec.utilization_pct
                if b_dec.available_liquidity_usd > 0.0:
                    borrow_available_usd = b_dec.available_liquidity_usd
                if b_dec.blocked:
                    borrow_verified = False
                    borrow_reject_reason = f"live_borrow_blocked:{b_dec.block_reason}"
                elif b_dec.source not in {"default_fallback", "stale_fallback", "missing"}:
                    borrow_verified = True
                    borrow_venue = b_dec.source
            elif is_reverse and (cfg.require_verified_live_borrow or borrow_quotes is not None):
                b_ver = verify_live_borrow_availability(
                    spot_tok,
                    required_notional_usd=target_clip,
                    borrow_quotes=borrow_quotes,
                    max_quote_age_ms=cfg.max_borrow_quote_age_ms,
                    now_ms=ts_ms,
                    max_utilization_pct=cfg.max_borrow_utilization_pct,
                )
                if (
                    not b_ver.verified
                    and b_ver.reason == "no_borrow_quotes"
                    and not is_proxy
                    and spot_tok.upper() != base.upper()
                ):
                    b_ver = verify_live_borrow_availability(
                        base,
                        required_notional_usd=target_clip,
                        borrow_quotes=borrow_quotes,
                        max_quote_age_ms=cfg.max_borrow_quote_age_ms,
                        now_ms=ts_ms,
                        max_utilization_pct=cfg.max_borrow_utilization_pct,
                    )
                if b_ver.verified and b_ver.borrow_apr_pct is not None:
                    borrow_apr = float(b_ver.borrow_apr_pct)
                    borrow_verified = True
                    borrow_venue = b_ver.venue
                    borrow_rate_source = b_ver.venue
                    borrow_available_usd = b_ver.available_liquidity_usd
                    if b_ver.selected_quote is not None:
                        borrow_utilization_pct = b_ver.selected_quote.utilization_pct
                else:
                    borrow_verified = False
                    if b_ver.available_liquidity_usd > 0.0:
                        borrow_available_usd = b_ver.available_liquidity_usd
                    if cfg.require_verified_live_borrow:
                        borrow_reject_reason = f"unverified_live_borrow:{b_ver.reason}"
            dir_fund_apr = (-fund_apr - borrow_apr) if is_reverse else fund_apr
            spot_vol = as_float(m.get("spot_day_vol_usd"), 0.0)
            perp_vol = as_float(m.get("perp_day_vol_usd"), 0.0)
            perp_oi = as_float(m.get("perp_oi_usd"), 0.0)

            entry_slip: float | None = None
            exec_basis: float | None = None
            book_mid_basis: float | None = None
            full_ok = False
            sb: list[tuple[float, float]] = []
            sa: list[tuple[float, float]] = []
            pb: list[tuple[float, float]] = []
            pa: list[tuple[float, float]] = []
            raw_spot_book: Any = None
            raw_perp_book: Any = None
            if fetch_l2 and (base in held_bases or spot_vol >= min(50_000.0, cfg.min_spot_vol_usd)):
                raw_spot_book = get_book(spot_pair)
                raw_perp_book = get_book(base)
                sb, sa = _split_raw_l2_book(raw_spot_book)
                pb, pa = _split_raw_l2_book(raw_perp_book)
                # Forward: short perp + buy spot -> short_hl=True. Reverse: long perp + sell spot -> short_hl=False.
                exec_basis, entry_slip, full_ok = cds.compute_executable_cross_dex_entry_bps(
                    pb, pa, sb, sa, short_hl=(not is_reverse), clip_usd=target_clip
                )
                book_mid_basis = cds.compute_book_mid_basis_bps(pb, pa, sb, sa, short_hl=(not is_reverse))

            # Effective round-trip hurdle (bps):
            # When exec_basis is observed, it ALREADY subtracts 1x entry_slip from mid basis, so add 1x eff_slip
            # for the exit leg and cap basis_credit at one_way_fee (<= 0 for proxy hedges).
            dir_mark_basis_bps = -mark_basis_bps if is_reverse else mark_basis_bps
            eff_exec_basis = (
                cds.credited_entry_basis_bps(exec_basis, dir_mark_basis_bps) if exec_basis is not None else None
            )
            eff_slip = float(entry_slip) if entry_slip is not None else 4.0
            if exec_basis is not None and eff_exec_basis is not None:
                basis_credit = min(max(float(eff_exec_basis), -50.0), one_way_fee)
                if is_proxy:
                    # Proxy hedge (e.g. XAUT0 spot vs PAXG perp): the cross-issuer basis is structural
                    # and does not converge, so a favorable entry basis is never credited to payback.
                    basis_credit = min(basis_credit, 0.0)
                net_hurdle_bps = max(rt_fee_bps + 1.0 * eff_slip - basis_credit, 1.0)
            else:
                basis_credit = 0.0
                net_hurdle_bps = max(rt_fee_bps + 2.0 * eff_slip, 1.0)
            hourly_bps = (dir_fund_apr / 100.0 / HOURS_PER_YEAR) * 1e4
            raw_payback_h = (net_hurdle_bps / hourly_bps) if hourly_bps > 1e-6 else None
            payback_h = round(raw_payback_h, 1) if raw_payback_h is not None else None

            # F11: Post-Only Maker (ALO) dual-leg passive quote
            alo_mode = "ALO" if cfg.use_alo_maker_execution else "TAKER"
            alo_cost_bps: float | None = None
            raw_alo_payback_h: float | None = None
            alo_payback_h: float | None = None
            alo_spot_px: float | None = None
            alo_perp_px: float | None = None
            alo_safe: bool | None = None
            alo_fb: bool | None = None
            alo_halt_reason: str | None = None
            if cfg.use_alo_maker_execution:
                alo_q = _quote_spot_perp_alo_legs(
                    base_symbol=base,
                    spot_pair=spot_pair,
                    direction=direction,
                    is_exit=False,
                    notional_usd=target_clip,
                    spot_mid_px=spot_mid,
                    perp_mark_px=perp_mark,
                    spot_book=raw_spot_book,
                    perp_book=raw_perp_book,
                    cfg=cfg,
                    now_ms=ts_ms,
                )
                alo_cost_bps = float(alo_q["effective_cost_bps"])
                alo_spot_px = float(alo_q["spot_limit_px"])
                alo_perp_px = float(alo_q["perp_limit_px"])
                alo_safe = bool(alo_q["post_only_safe"])
                alo_fb = bool(alo_q["used_l2_fallback"])
                alo_halt_reason = str(alo_q["halt_reason"]) if alo_q.get("halt_reason") is not None else None
                alo_hurdle_bps = max(2.0 * alo_cost_bps - min(max(basis_credit, 0.0), alo_cost_bps), 1.0)
                raw_alo_payback_h = (alo_hurdle_bps / hourly_bps) if hourly_bps > 1e-6 else None
                alo_payback_h = round(raw_alo_payback_h, 1) if raw_alo_payback_h is not None else None

            # F8: Expected Half-Life / Breakeven_Hours >= 2.5
            explicit_hl_f = _coerce_finite_float(m.get("expected_half_life_hours"))
            raw_expected_hl: float | None = (
                explicit_hl_f if explicit_hl_f is not None and explicit_hl_f > 0.0 else None
            )
            expected_hl: float | None = round(raw_expected_hl, 2) if raw_expected_hl is not None else None
            if raw_expected_hl is None:
                hist_rates: list[float] = []
                step_h = 1.0
                raw_m_hist = m.get("funding_history")
                if isinstance(raw_m_hist, (list, tuple)) and len(raw_m_hist) >= 12:
                    hist_rates = _coerce_rate_list(raw_m_hist)
                elif funding_history_map and base in funding_history_map:
                    mapped = funding_history_map[base]
                    if isinstance(mapped, list) and mapped and isinstance(mapped[0], dict):
                        ts_pairs: list[tuple[int, float]] = []
                        for item in mapped:
                            if not isinstance(item, dict) or "r" not in item:
                                continue
                            r_val = _coerce_finite_float(item.get("r"))
                            t_val = _coerce_finite_float(item.get("t"))
                            if r_val is not None:
                                ts_pairs.append((int(t_val or 0), r_val))
                        if len(ts_pairs) >= 12:
                            hist_rates = [r for _, r in ts_pairs]
                            dts = [max(0.25, (ts_pairs[i + 1][0] - ts_pairs[i][0]) / 3_600_000.0) for i in range(len(ts_pairs) - 1) if ts_pairs[i + 1][0] > ts_pairs[i][0]]
                            if dts:
                                dts_sorted = sorted(dts)
                                step_h = dts_sorted[len(dts_sorted) // 2]
                    elif isinstance(mapped, (list, tuple)) and len(mapped) >= 12:
                        hist_rates = _coerce_rate_list(mapped)
                if not hist_rates and http_client is not None and cfg.enforce_half_life_gate and (
                    dir_fund_apr >= cfg.entry_apr_pct
                    and spot_vol >= cfg.min_spot_vol_usd
                    and perp_vol >= cfg.min_perp_vol_usd
                ):
                    if base not in fh_cache:
                        fh_cache[base] = fetch_funding_history_rates(
                            http_client, base, ts_ms, info_url=info_url, lookback_hours=168
                        )
                    hist_rates = fh_cache.get(base) or []
                if len(hist_rates) >= 12:
                    est_hl = compute_funding_half_life_hours(
                        hist_rates,
                        step_hours=step_h,
                        directional_sign=(-1.0 if is_reverse else 1.0),
                    )
                    if est_hl is not None:
                        raw_expected_hl = float(est_hl)
                        expected_hl = est_hl

            breakeven_for_hl = (
                alo_payback_h
                if (cfg.use_alo_maker_execution and alo_payback_h is not None)
                else payback_h
            )
            raw_breakeven_for_hl = (
                raw_alo_payback_h
                if (cfg.use_alo_maker_execution and raw_alo_payback_h is not None)
                else raw_payback_h
            )
            raw_hl_ratio = (
                raw_expected_hl / raw_breakeven_for_hl
                if (raw_expected_hl is not None and raw_breakeven_for_hl is not None and raw_breakeven_for_hl > 0.0)
                else None
            )
            hl_ratio = (
                round(expected_hl / breakeven_for_hl, 2)
                if (expected_hl is not None and breakeven_for_hl is not None and breakeven_for_hl > 0.0)
                else None
            )

            reasons: list[str] = []
            est_rt_cost_scan_bps = (
                2.0 * alo_cost_bps
                if (cfg.use_alo_maker_execution and alo_cost_bps is not None)
                else (rt_fee_bps + 2.0 * eff_slip)
            )
            basis_fast_track_ok = (
                cfg.positive_basis_fast_track_cover_ratio > 0.0
                and not is_proxy
                and dir_fund_apr >= 0.0
                and eff_exec_basis is not None
                and math.isfinite(eff_exec_basis)
                and eff_exec_basis >= cfg.positive_basis_fast_track_cover_ratio * max(est_rt_cost_scan_bps, 1.0)
            )
            spot_rt_slip_bps = _compute_spot_leg_rt_slip_bps(sb, sa, target_clip) if fetch_l2 else None
            if non_finite_mark:
                reasons.append("non_finite_mark")
            if non_finite_funding:
                reasons.append("non_finite_funding")
            if spot_vol < cfg.min_spot_vol_usd:
                reasons.append(f"spot_vol<${cfg.min_spot_vol_usd/1e3:.0f}k")
            if perp_vol < cfg.min_perp_vol_usd:
                reasons.append(f"perp_vol<${cfg.min_perp_vol_usd/1e6:.1f}M")
            if only_iso and not cfg.allow_only_isolated:
                reasons.append("onlyIsolated")
            if is_proxy and not cfg.allow_proxy_hedges:
                reasons.append("proxy_disabled")
            if is_proxy and abs(mark_basis_bps) > cfg.max_proxy_basis_bps:
                reasons.append(f"proxy_basis>{cfg.max_proxy_basis_bps:.0f}bps")
            if dir_fund_apr < cfg.entry_apr_pct and not basis_fast_track_ok:
                reasons.append(f"apr<{cfg.entry_apr_pct:.1f}%")
            if borrow_reject_reason is not None:
                reasons.append(borrow_reject_reason)
            if fetch_l2:
                alo_maker_gate_active = bool(
                    cfg.use_maker_fees
                    and cfg.use_alo_maker_execution
                    and alo_safe is True
                    and alo_cost_bps is not None
                    and math.isfinite(alo_cost_bps)
                )
                if cfg.use_alo_maker_execution and alo_halt_reason in {"invalid_book", "crossed_book"}:
                    reasons.append(alo_halt_reason)
                elif alo_maker_gate_active:
                    # In passive ALO mode, gate on ALO effective cost + depth sanity rather than full-clip taker sweep cap.
                    max_alo_one_way_bps = max(8.0, 2.0 * float(cfg.max_l2_slip_bps))
                    max_alo_book_sanity_bps = max(20.0, 4.0 * float(cfg.max_l2_slip_bps))
                    if float(alo_cost_bps) > max_alo_one_way_bps:  # type: ignore[arg-type]
                        reasons.append(f"alo_cost>{max_alo_one_way_bps:.1f}bps")
                    elif entry_slip is None or (not math.isfinite(entry_slip)) or (not full_ok):
                        reasons.append("thin_l2_book")
                    elif entry_slip > max_alo_book_sanity_bps:
                        reasons.append(f"l2_slip>{max_alo_book_sanity_bps:.1f}bps")
                else:
                    if entry_slip is None or (not math.isfinite(entry_slip)) or not full_ok:
                        reasons.append("thin_l2_book")
                    elif entry_slip > cfg.max_l2_slip_bps:
                        reasons.append(f"l2_slip>{cfg.max_l2_slip_bps:.1f}bps")
                    if cfg.max_spot_leg_rt_slip_bps > 0.0 and (
                        spot_rt_slip_bps is None or spot_rt_slip_bps > cfg.max_spot_leg_rt_slip_bps
                    ):
                        reasons.append(f"spot_l2_rt_slip>{cfg.max_spot_leg_rt_slip_bps:.1f}bps")
                eff_min_exec_basis = float(cfg.min_exec_basis_bps)
                if cfg.enable_carry_amortized_basis_gate and dir_fund_apr > 0.0:
                    carry_24h_bps = (dir_fund_apr / 365.0) * 100.0
                    eff_check_pb_bg = (
                        raw_alo_payback_h
                        if (cfg.use_maker_fees and cfg.use_alo_maker_execution and raw_alo_payback_h is not None)
                        else raw_payback_h
                    )
                    if eff_check_pb_bg is not None and eff_check_pb_bg <= 0.75 * float(cfg.max_payback_hours):
                        eff_min_exec_basis = max(-22.0, eff_min_exec_basis - min(8.0, 0.5 * carry_24h_bps))
                if eff_exec_basis is not None and (not math.isfinite(eff_exec_basis) or eff_exec_basis < eff_min_exec_basis):
                    reasons.append(f"neg_basis<{eff_min_exec_basis:.0f}bps")
                if (
                    book_mid_basis is not None
                    and math.isfinite(book_mid_basis)
                    and abs(book_mid_basis - dir_mark_basis_bps) > cfg.max_book_mark_divergence_bps
                ):
                    reasons.append(f"book_mark_div>{cfg.max_book_mark_divergence_bps:.0f}bps")
            asset_tier = classify_asset_tier(base)
            max_lev_mkt = int(m.get("max_leverage", 10))
            eff_lev_opp = resolve_tier_perp_leverage(
                asset_tier, cfg, max_leverage=max_lev_mkt, base_symbol=base
            )
            opp_cap_eff = eff_lev_opp / (eff_lev_opp + 1.0)
            eff_fund_apr = dir_fund_apr - (cfg.proxy_apr_discount_pct if is_proxy else 0.0)
            net_dep_apr = round(max(0.0, eff_fund_apr) * opp_cap_eff, 2)

            eff_pb_check = (
                raw_alo_payback_h
                if (cfg.use_maker_fees and cfg.use_alo_maker_execution and raw_alo_payback_h is not None)
                else raw_payback_h
            )
            if not basis_fast_track_ok and (eff_pb_check is None or eff_pb_check > cfg.max_payback_hours):
                reasons.append(f"payback>{cfg.max_payback_hours:.0f}h")

            min_net_apr_floor = max(0.0, as_float(getattr(cfg, "min_net_apr_pct", 7.5), 7.5))
            baseline_floor_carry_ok = bool(
                eff_allow_baseline_carry
                and not is_reverse
                and not is_proxy
                and perp_oi >= 50_000_000.0
                and spot_vol >= 5_000_000.0
                and full_ok is True
                and fund_apr >= 10.0
                and net_dep_apr >= min_net_apr_floor
                and eff_pb_check is not None
                and math.isfinite(eff_pb_check)
                and eff_pb_check <= 120.0
                and raw_payback_h is not None
                and math.isfinite(raw_payback_h)
                and raw_payback_h <= 120.0
                and math.isfinite(mark_basis_bps)
                and mark_basis_bps >= 0.0
            )
            baseline_floor_carry_override = False
            if cfg.enforce_half_life_gate and not basis_fast_track_ok:
                if raw_expected_hl is None:
                    if cfg.strict_half_life_history_required:
                        if baseline_floor_carry_ok:
                            baseline_floor_carry_override = True
                        else:
                            reasons.append("half_life_missing")
                elif raw_hl_ratio is None or raw_hl_ratio < cfg.min_half_life_breakeven_ratio:
                    if baseline_floor_carry_ok:
                        baseline_floor_carry_override = True
                    else:
                        reasons.append(f"half_life_ratio<{cfg.min_half_life_breakeven_ratio:.1f}")

            opps.append(
                SpotPerpOpportunity(
                    base_symbol=base,
                    spot_pair=spot_pair,
                    spot_token=spot_tok,
                    quote_token=str(m.get("quote_token", "USDC")),
                    asset_tier=asset_tier,
                    is_proxy_hedge=is_proxy,
                    only_isolated=only_iso,
                    max_leverage=max_lev_mkt,
                    spot_mid_px=round(spot_mid, 6),
                    perp_mark_px=round(perp_mark, 6),
                    perp_oracle_px=round(perp_ora, 6),
                    mark_basis_bps=mark_basis_bps,
                    funding_rate_h=fund_h,
                    funding_apr_pct=fund_apr,
                    spot_day_vol_usd=round(spot_vol, 2),
                    perp_day_vol_usd=round(perp_vol, 2),
                    perp_oi_usd=round(perp_oi, 2),
                    entry_l2_slip_bps=entry_slip,
                    exec_basis_bps=exec_basis,
                    l2_full_fill_ok=full_ok,
                    one_way_fee_bps=round(one_way_fee, 2),
                    capital_efficiency_pct=round(opp_cap_eff * 100.0, 1),
                    net_deposit_apr_pct=net_dep_apr,
                    boros_fixed_apr_pct=boros_rates.get(base.upper()),
                    payback_hours=payback_h,
                    eligible=(len(reasons) == 0),
                    reject_reason=", ".join(reasons),
                    direction=direction,
                    borrow_apr_pct=borrow_apr,
                    expected_half_life_hours=expected_hl,
                    half_life_breakeven_ratio=hl_ratio,
                    execution_mode=alo_mode,
                    alo_effective_cost_bps=alo_cost_bps,
                    alo_payback_hours=alo_payback_h,
                    alo_spot_limit_px=alo_spot_px,
                    alo_perp_limit_px=alo_perp_px,
                    alo_post_only_safe=alo_safe,
                    alo_used_l2_fallback=alo_fb,
                    borrow_verified=borrow_verified,
                    borrow_venue=borrow_venue,
                    borrow_available_usd=borrow_available_usd,
                    borrow_rate_source=borrow_rate_source,
                    borrow_utilization_pct=borrow_utilization_pct,
                    baseline_floor_carry_override=baseline_floor_carry_override,
                )
            )

        opps.sort(
            key=lambda o: (
                not o.eligible,
                o.is_proxy_hedge,
                -o.net_deposit_apr_pct,
                -(o.exec_basis_bps if o.exec_basis_bps is not None else -999.0),
                -o.spot_day_vol_usd,
            )
        )
        return SpotPerpScanSnapshot(
            observed_at_ms=ts_ms,
            observed_at_utc=obs_utc,
            hlp_apr_pct=hlp_apr,
            hlp_tvl_usd=hlp_tvl,
            clip_usd=round(target_clip, 2),
            target_perp_leverage=lev,
            use_maker_fees=cfg.use_maker_fees,
            opportunities=opps,
        )
    finally:
        if own_client and http_client is not None:
            http_client.close()


# --------------------------------------------------------------------------- 4h Paper Ledger Engine


def _sanitize_streak_val(raw_s: object) -> Any:
    if isinstance(raw_s, dict):
        return {
            "n": max(0, as_int(raw_s.get("n"), 0)),
            "first_ms": max(0, as_int(raw_s.get("first_ms"), 0)),
            "last_inc_ms": max(0, as_int(raw_s.get("last_inc_ms"), 0)),
        }
    return max(0, as_int(raw_s, 0))


def _sanitize_spot_perp_position(raw_pos: dict[str, Any], cfg: SpotPerpPaperConfig) -> dict[str, Any]:
    pos = dict(raw_pos)
    pos["max_leverage"] = max(1, as_int(pos.get("max_leverage"), 10))
    pos["opened_ms"] = max(0, as_int(pos.get("opened_ms"), 0))
    pos["last_accrual_ms"] = max(0, as_int(pos.get("last_accrual_ms"), 0))
    pos["missing_quote_ticks"] = max(0, as_int(pos.get("missing_quote_ticks"), 0))
    if "boros_maturity_ms" in pos:
        bm = as_int(pos.get("boros_maturity_ms"), 0)
        pos["boros_maturity_ms"] = bm if bm > 0 else None
    for streak_k in ("missing_streak", "hard_flip_streak", "underwater_roe_streak"):
        if streak_k in pos:
            pos[streak_k] = _sanitize_streak_val(pos.get(streak_k))
    for opt_k in ("boros_locked_apr_pct", "spot_limit_px", "perp_limit_px", "alo_effective_cost_bps", "mae_bps", "mfe_bps", "borrow_utilization_pct"):
        if opt_k in pos:
            pos[opt_k] = opt_finite_float(pos.get(opt_k))
    float_defaults: dict[str, float] = {
        "qty": 0.0,
        "entry_spot_px": 0.0,
        "entry_perp_px": 0.0,
        "last_spot_px": 0.0,
        "last_perp_px": 0.0,
        "spot_notional_usd": 0.0,
        "perp_notional_usd": 0.0,
        "perp_margin_usd": 0.0,
        "boros_margin_usd": 0.0,
        "pm_collateral_haircut": cfg.portfolio_margin_collateral_haircut,
        "pm_collateral_credit_usd": 0.0,
        "effective_perp_leverage": 0.0,
        "perp_liq_distance_pct": 100.0,
        "entry_funding_apr_pct": 0.0,
        "live_funding_apr_pct": 0.0,
        "ewma_funding_apr_pct": 0.0,
        "entry_exec_basis_bps": 0.0,
        "live_mark_basis_bps": 0.0,
        "entry_l2_slip_bps": 3.0,
        "entry_cost_usd": 0.0,
        "cum_cost_usd": 0.0,
        "cum_funding_usd": 0.0,
        "cum_basis_mtm_usd": 0.0,
        "cum_collateral_yield_usd": 0.0,
        "collateral_apr_pct": 0.0,
        "net_pnl_usd": 0.0,
        "hours_held": 0.0,
        "borrow_apr_pct": cfg.default_spot_borrow_apr_pct,
        "cum_borrow_usd": 0.0,
        "neg_carry_bleed_usd": 0.0,
        "est_exit_cost_usd": 0.0,
        "liquidation_net_pnl_usd": 0.0,
        "khype_borrowed_margin_usd": 0.0,
        "cum_khype_borrow_cost_usd": 0.0,
        "khype_staking_apr_pct": 0.0,
        "khype_borrow_apr_pct": 0.0,
        "khype_cdp_ltv": 0.0,
        "khype_net_collateral_apr_pct": 0.0,
        "cum_net_collateral_yield_usd": 0.0,
        "margin_locked_usd": 0.0,
        "capital_lock_multiplier": 1.0,
        "ewma_24h_funding_apr_pct": 0.0,
        "live_locked_roe_apr_pct": 0.0,
    }
    for fk, fdef in float_defaults.items():
        if fk in pos:
            pos[fk] = as_float(pos.get(fk), fdef)
    if "khype_borrowed_margin_usd" in pos:
        pos["khype_borrowed_margin_usd"] = max(0.0, as_float(pos.get("khype_borrowed_margin_usd"), 0.0))
    if "cum_khype_borrow_cost_usd" in pos:
        pos["cum_khype_borrow_cost_usd"] = max(0.0, as_float(pos.get("cum_khype_borrow_cost_usd"), 0.0))
    if "spot_collateral_usd" in pos:
        pos["spot_collateral_usd"] = as_float(pos.get("spot_collateral_usd"), as_float(pos.get("spot_notional_usd"), 0.0))
    for k, v in list(pos.items()):
        if isinstance(v, float) and not math.isfinite(v):
            pos[k] = 0.0
    return pos


def _load_or_init_state(state_path: Path, cfg: SpotPerpPaperConfig) -> dict[str, Any]:
    if state_path.is_file():
        try:
            st = json.loads(state_path.read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError):
            st = None
        if isinstance(st, dict):
            start_cap = as_float(st.get("starting_capital_usd"), cfg.starting_capital_usd)
            if start_cap <= 0.0:
                start_cap = cfg.starting_capital_usd
            st["starting_capital_usd"] = start_cap
            st["equity_usd"] = as_float(st.get("equity_usd"), start_cap)
            st["free_cash_usd"] = as_float(st.get("free_cash_usd"), st["equity_usd"])
            st["hlp_reserve_usd"] = as_float(st.get("hlp_reserve_usd"), 0.0)
            st["hlp_apr_pct"] = as_float(st.get("hlp_apr_pct"), cfg.default_hlp_apr_pct)
            st["swept_treasury_usd"] = max(0.0, as_float(st.get("swept_treasury_usd"), 0.0))
            st["pooled_treasury_usd"] = max(0.0, as_float(st.get("pooled_treasury_usd"), st["swept_treasury_usd"]))
            st["cum_idle_yield_usd"] = as_float(st.get("cum_idle_yield_usd"), 0.0)
            st["cum_tier0_lending_yield_usd"] = as_float(st.get("cum_tier0_lending_yield_usd"), st["cum_idle_yield_usd"])
            st["cum_funding_usd"] = as_float(st.get("cum_funding_usd"), 0.0)
            st["cum_hlp_yield_usd"] = as_float(st.get("cum_hlp_yield_usd"), 0.0)
            st["cum_collateral_yield_usd"] = as_float(st.get("cum_collateral_yield_usd"), 0.0)
            st["cum_khype_borrow_cost_usd"] = max(0.0, as_float(st.get("cum_khype_borrow_cost_usd"), 0.0))
            st["cum_basis_mtm_usd"] = as_float(st.get("cum_basis_mtm_usd"), 0.0)
            st["cum_costs_usd"] = as_float(st.get("cum_costs_usd"), 0.0)
            st["last_tick_ms"] = as_int(st.get("last_tick_ms"), 0)
            st["last_clamped_ms"] = as_int(st.get("last_clamped_ms"), 0)
            st["last_hlp_accrual_ms"] = as_int(st.get("last_hlp_accrual_ms"), st["last_tick_ms"])
            st["last_idle_accrual_ms"] = as_int(st.get("last_idle_accrual_ms"), st["last_tick_ms"])
            raw_positions = st.get("positions")
            st["positions"] = (
                {
                    str(b): _sanitize_spot_perp_position(p_v, cfg)
                    for b, p_v in raw_positions.items()
                    if isinstance(p_v, dict)
                }
                if isinstance(raw_positions, dict)
                else {}
            )
            for map_k in ("clean_streaks", "low_apr_streaks", "gate_rejections"):
                if not isinstance(st.get(map_k), dict):
                    st[map_k] = {}
            for ewma_k in ("ewma_exit_apr_by_symbol", "ewma_entry_apr_by_symbol", "ewma_24h_apr_by_symbol"):
                raw_ew = st.get(ewma_k)
                if isinstance(raw_ew, dict):
                    clean_ew: dict[str, dict[str, Any]] = {}
                    for sym_k, rec_v in raw_ew.items():
                        if isinstance(rec_v, dict):
                            val_f = as_float(rec_v.get("val"), float("nan"))
                            if math.isfinite(val_f):
                                clean_ew[str(sym_k)] = {
                                    "val": val_f,
                                    "last_ms": as_int(rec_v.get("last_ms"), 0),
                                    "samples": max(0, as_int(rec_v.get("samples"), 1)),
                                }
                    st[ewma_k] = clean_ew
                else:
                    st[ewma_k] = {}
            raw_fh = st.get("funding_history_by_symbol")
            if isinstance(raw_fh, dict):
                clean_fh: dict[str, list[dict[str, Any]]] = {}
                for sym_k, rows_v in raw_fh.items():
                    if isinstance(rows_v, list):
                        clean_rows = []
                        for item in rows_v:
                            if isinstance(item, dict):
                                t_i = as_int(item.get("t"), 0)
                                r_f = as_float(item.get("r"), float("nan"))
                                if t_i > 0 and math.isfinite(r_f):
                                    clean_rows.append({"t": t_i, "r": r_f})
                        clean_fh[str(sym_k)] = clean_rows
                st["funding_history_by_symbol"] = clean_fh
            else:
                st["funding_history_by_symbol"] = {}
            st["closed_positions_count"] = as_int(st.get("closed_positions_count"), 0)
            st["rebalances_count"] = as_int(st.get("rebalances_count"), 0)
            st["nav_guard_triggers"] = as_int(st.get("nav_guard_triggers"), 0)
            st["last_risk_check_ms"] = as_int(st.get("last_risk_check_ms"), 0)
            ng_pend = as_int(st.get("nav_guard_pending_ms"), 0)
            st["nav_guard_pending_ms"] = ng_pend if ng_pend > 0 else None
            if st.get("nav_guard_pending_ret_pct") is not None:
                ng_ret = as_float(st.get("nav_guard_pending_ret_pct"), float("nan"))
                st["nav_guard_pending_ret_pct"] = ng_ret if math.isfinite(ng_ret) else None
            if not isinstance(st.get("recent_gate_rejections"), list):
                st["recent_gate_rejections"] = []
            return st
    hlp_init = round(cfg.starting_capital_usd * min(cfg.hlp_reserve_share, cfg.max_hlp_reserve_share), 2)
    return {
        "starting_capital_usd": cfg.starting_capital_usd,
        "equity_usd": cfg.starting_capital_usd,
        "share_price": 1.0,
        "return_pct": 0.0,
        "hlp_reserve_usd": hlp_init,
        "hlp_apr_pct": cfg.default_hlp_apr_pct,
        "free_cash_usd": round(cfg.starting_capital_usd - hlp_init, 2),
        "swept_treasury_usd": 0.0,
        "pooled_treasury_usd": 0.0,
        "cum_idle_yield_usd": 0.0,
        "cum_tier0_lending_yield_usd": 0.0,
        "cum_funding_usd": 0.0,
        "cum_hlp_yield_usd": 0.0,
        "cum_basis_mtm_usd": 0.0,
        "cum_costs_usd": 0.0,
        "last_tick_ms": 0,
        "last_risk_check_ms": 0,
        "positions": {},
        "clean_streaks": {},
        "low_apr_streaks": {},
        "ewma_exit_apr_by_symbol": {},
        "ewma_entry_apr_by_symbol": {},
        "ewma_24h_apr_by_symbol": {},
        "funding_history_by_symbol": {},
        "cum_khype_borrow_cost_usd": 0.0,
        "closed_positions_count": 0,
        "rebalances_count": 0,
        "nav_guard_triggers": 0,
        "gate_rejections": {},
        "recent_gate_rejections": [],
    }


def _PerpMMR(max_leverage: object) -> float:
    """Hyperliquid maintenance margin fraction: ``1 / (2 * max_leverage)`` (e.g. 40x -> 1.25%, 3x -> 16.67%)."""
    try:
        lev = float(max_leverage)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        lev = 10.0
    if not math.isfinite(lev) or lev < 1.0:
        lev = 10.0
    return 0.5 / lev


def fetch_settled_funding_sum(
    client: httpx.Client,
    coins: list[str] | set[str],
    start_ms: int,
    end_ms: int,
    *,
    info_url: str = HL_INFO_URL,
    max_window_hours: float | None = 24.0,
) -> dict[str, float]:
    """Sum realized hourly ``fundingHistory`` rates over ``[start_ms, end_ms]`` per perp coin.

    Capped at ``max_window_hours`` (default 24h) and fails closed (omits coin) if any pagination
    request fails HTTP != 200 so partial page-1 sums are never mistaken for complete windows.
    """
    out: dict[str, float] = {}
    eff_start = int(start_ms)
    if max_window_hours is not None and max_window_hours > 0:
        eff_start = max(eff_start, int(end_ms) - int(max_window_hours * 3_600_000) + 1)
    if end_ms < eff_start:
        return out
    for coin in sorted({str(c) for c in coins if c}):
        try:
            cursor = eff_start
            total_rate = 0.0
            valid = 0
            fetch_failed = False
            for _ in range(10):
                resp = client.post(
                    info_url,
                    json={"type": "fundingHistory", "coin": coin, "startTime": cursor, "endTime": int(end_ms)},
                )
                if resp.status_code != 200:
                    fetch_failed = True
                    break
                rows = resp.json()
                if not isinstance(rows, list):
                    fetch_failed = True
                    break
                if not rows:
                    break
                max_t = cursor
                for item in rows:
                    if not isinstance(item, dict) or "fundingRate" not in item:
                        continue
                    t = int(as_float(item.get("time"), -1))
                    if cursor <= t <= end_ms:
                        total_rate += as_float(item.get("fundingRate"), 0.0)
                        valid += 1
                    if t > max_t:
                        max_t = t
                if len(rows) < 500 or max_t <= cursor or max_t >= end_ms:
                    break
                cursor = max_t + 1
            if valid > 0 and not fetch_failed:
                out[coin] = total_rate
        except Exception:
            continue
    return out


def fetch_funding_history_rates(
    client: httpx.Client,
    coin: str,
    end_ms: int,
    *,
    info_url: str = HL_INFO_URL,
    lookback_hours: int = 168,
) -> list[float]:
    """Fetch chronological hourly ``fundingHistory`` rates over trailing ``lookback_hours``."""
    start_ms = int(end_ms) - int(lookback_hours * 3_600_000)
    dated_rates: list[tuple[int, float]] = []
    cursor = max(0, start_ms)
    try:
        for _ in range(4):
            resp = client.post(
                info_url,
                json={"type": "fundingHistory", "coin": str(coin), "startTime": cursor, "endTime": int(end_ms)},
            )
            if resp.status_code != 200:
                return []
            rows = resp.json()
            if not isinstance(rows, list) or not rows:
                break
            max_t = cursor
            for item in rows:
                if not isinstance(item, dict) or "fundingRate" not in item:
                    continue
                t = int(as_float(item.get("time"), -1))
                if start_ms <= t <= end_ms:
                    dated_rates.append((t, as_float(item.get("fundingRate"), 0.0)))
                if t > max_t:
                    max_t = t
            if len(rows) < 500 or max_t <= cursor or max_t >= end_ms:
                break
            cursor = max_t + 1
    except Exception:
        return []
    dated_rates.sort(key=lambda x: x[0])
    return [r for _, r in dated_rates]


def fetch_7d_funding_stability(
    client: httpx.Client,
    coin: str,
    end_ms: int,
    *,
    info_url: str = HL_INFO_URL,
    lookback_hours: int = 168,
    cached_rates: list[float] | None = None,
) -> tuple[float, float] | None:
    """Return ``(median_apr_pct, positive_share_pct)`` over trailing ``lookback_hours`` settlements."""
    rates = (
        list(cached_rates)
        if cached_rates is not None
        else fetch_funding_history_rates(client, coin, end_ms, info_url=info_url, lookback_hours=lookback_hours)
    )
    if len(rates) < 24:
        return None
    arr = sorted(rates)
    mid = len(arr) // 2
    med_h = arr[mid] if len(arr) % 2 == 1 else 0.5 * (arr[mid - 1] + arr[mid])
    med_apr = round(med_h * HOURS_PER_YEAR * 100.0, 2)
    pos_pct = round(sum(1 for r in arr if r > 0.0) / len(arr) * 100.0, 1)
    return med_apr, pos_pct


def _compute_30d_leverage_stats(ticks_path: Path, current_leverage: float, now_ms: int) -> tuple[float, float]:
    """Compute Neutral-style ``(leverage_30d_avg, leverage_30d_max)`` from persisted tick history."""
    vals = [current_leverage]
    if ticks_path.is_file():
        try:
            df = pd.read_parquet(ticks_path)
            if not df.empty and "gross_leverage" in df.columns and "tick_ms" in df.columns:
                if "nav_guard_triggered" in df.columns:
                    ng = df["nav_guard_triggered"].map(lambda v: bool(v) if pd.notna(v) else False)
                    if (~ng).any():
                        df = df[~ng]
                cutoff = now_ms - 30 * 24 * 3_600_000
                recent = df[df["tick_ms"] >= cutoff]["gross_leverage"].dropna().astype(float).tolist()
                vals = recent + [current_leverage]
        except Exception:
            pass
    avg_lev = sum(vals) / len(vals)
    max_lev = max(vals)
    return round(avg_lev, 3), round(max_lev, 3)


def is_good_settlement_entry_window(
    now_utc: datetime | int | float | None = None,
    *,
    ewma_confirmed: bool | None = None,
    pre_settlement_block_minutes: int = 45,
) -> bool:
    """Block ``:00..:10`` globally and block ``< pre_settlement_block_minutes`` before ``:00`` without EWMA confirmation."""
    if now_utc is None:
        dt = datetime.now(tz=timezone.utc)
    elif isinstance(now_utc, bool):
        return False
    elif isinstance(now_utc, (int, float)):
        val = float(now_utc)
        if not math.isfinite(val):
            return False
        if val > 1e12:
            val /= 1000.0
        try:
            dt = datetime.fromtimestamp(val, tz=timezone.utc)
        except (OverflowError, OSError, ValueError):
            return False
    else:
        dt = now_utc.astimezone(timezone.utc) if now_utc.tzinfo else now_utc.replace(tzinfo=timezone.utc)
    if dt.minute <= 10:
        return False
    if ewma_confirmed is None:
        return True
    mins_to_settlement = 60 - dt.minute
    if mins_to_settlement < max(0, int(pre_settlement_block_minutes)):
        return bool(ewma_confirmed)
    return True


def _extract_upside_squeeze_coins(liq_signals: dict[str, Any] | None) -> set[str]:
    """Extract coins with active ``upside_squeeze`` or short-liq cluster within 15% upside."""
    out: set[str] = set()
    if not isinstance(liq_signals, dict):
        return out

    def _check_entry(coin: str, item: Any) -> None:
        c = str(coin or "").upper()
        if not c:
            return
        if isinstance(item, str):
            if item == "upside_squeeze":
                out.add(c)
            return
        if not isinstance(item, dict):
            return
        if str(item.get("regime") or "").lower() == "upside_squeeze":
            out.add(c)
            return
        mark_px = as_float(item.get("mark_px") or item.get("mark_price"))
        liq_px = as_float(item.get("nearest_short_liq_px"))
        if mark_px > 0 and liq_px > mark_px and ((liq_px - mark_px) / mark_px) <= 0.15:
            out.add(c)
            return
        dist_pct = item.get("short_liq_dist_pct")
        if dist_pct is not None and 0.0 < as_float(dist_pct) <= 15.0:
            out.add(c)

    clusters = liq_signals.get("clusters")
    if isinstance(clusters, list):
        for cl in clusters:
            if isinstance(cl, dict):
                _check_entry(str(cl.get("coin") or cl.get("base_symbol") or ""), cl)

    signals = liq_signals.get("signals")
    if isinstance(signals, dict):
        for k, v in signals.items():
            _check_entry(k, v)

    for k, v in liq_signals.items():
        if k in ("clusters", "signals", "ts_ms", "observed_at_utc", "summary", "meta"):
            continue
        _check_entry(k, v)
    return out


def run_spot_perp_paper_tick(
    client: httpx.Client | None = None,
    *,
    state_dir: Path,
    cfg: SpotPerpPaperConfig = SpotPerpPaperConfig(),
    now_ms: int | None = None,
    markets: list[dict[str, Any]] | None = None,
    book_fetcher: Any = None,
    hlp_summary: tuple[float, float] | None = None,
    boros_rates: dict[str, dict[str, Any]] | None = None,
    liq_signals: dict[str, Any] | None = None,
    exit_only: bool = False,
    data_root: Path | None = None,
    info_url: str = HL_INFO_URL,
    borrow_quotes: Mapping[str, BorrowQuote | Sequence[BorrowQuote]] | Sequence[BorrowQuote] | None = None,
    borrow_reserves: Mapping[str, BorrowReserveState] | None = None,
    use_live_borrow_rates: bool | None = None,
    allow_baseline_floor_carry: bool | None = None,
    bus_snapshot: dict[str, Any] | None = None,
    bus_data_root: Path | None = None,
) -> dict[str, Any]:
    """Run one idempotent single-venue HyperCore Spot+Perp + 10% HLP paper tick."""
    squeeze_coins = _extract_upside_squeeze_coins(liq_signals)
    ts_ms = int(now_ms if now_ms is not None else time.time() * 1000)
    obs_utc = datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    state_dir.mkdir(parents=True, exist_ok=True)
    state_path = state_dir / "state.json"
    ticks_path = state_dir / "ticks.parquet"
    trades_path = state_dir / "trades.parquet"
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
        return {
            "status": "duplicate_hour_skipped",
            "state": state,
            "scan": {},
            "trades_this_tick": [],
        }

    own_client = client is None and (
        markets is None
        or hlp_summary is None
        or (book_fetcher is None and (bool(markets) or bool(state.get("positions"))))
    )
    http_client = client or (httpx.Client(timeout=20.0) if own_client else None)
    try:
        held_bases = set((state.get("positions") or {}).keys())
        fh_cache: dict[str, list[float]] = {}
        eff_data_root = data_root or state_dir.parent
        tier0_apr_eff, yield_stack_apr_eff, ys_inputs = _load_yield_benchmarks(eff_data_root, cfg)
        live_t0_apr, live_hlp_apr, _ = resolve_live_reserve_benchmark_apr(
            eff_data_root,
            default_tier0_apr_pct=tier0_apr_eff,
            default_hlp_apr_pct=cfg.default_hlp_apr_pct,
        )
        if live_t0_apr > 0.0 and tier0_apr_eff == float(cfg.tier0_lending_apr_pct):
            tier0_apr_eff = live_t0_apr
        raw_m_hist_by_base: dict[str, list[float]] = {}
        if markets:
            for _m in markets:
                if isinstance(_m, dict) and isinstance(_m.get("funding_history"), (list, tuple)):
                    raw_m_hist_by_base[str(_m.get("base_symbol") or "")] = _coerce_rate_list(_m["funding_history"])
        eff_use_live_borrow = _live_borrow_rates_enabled(cfg, explicit_override=use_live_borrow_rates)
        eff_allow_baseline_carry = _baseline_floor_carry_enabled(
            cfg,
            explicit_override=allow_baseline_floor_carry,
        )
        eff_borrow_reserves: Mapping[str, BorrowReserveState] | None = borrow_reserves
        if (
            eff_borrow_reserves is None
            and eff_use_live_borrow
            and cfg.enable_reverse_carry
            and http_client is not None
        ):
            eff_borrow_reserves = fetch_live_borrow_reserves(
                http_client,
                info_url=info_url,
                cache_path=eff_data_root / "hl_borrow_reserves_cache.json",
                now_ms=ts_ms,
            )
        scan = scan_spot_perp_opportunities(
            http_client,
            cfg=cfg,
            fetch_l2=True,
            fetch_boros=False,
            markets=markets,
            book_fetcher=book_fetcher,
            hlp_summary=hlp_summary,
            include_bases=held_bases,
            info_url=info_url,
            now_ms=ts_ms,
            funding_history_map=state.get("funding_history_by_symbol") or {},
            funding_history_cache=fh_cache,
            borrow_quotes=borrow_quotes,
            borrow_reserves=eff_borrow_reserves,
            use_live_borrow_rates=eff_use_live_borrow,
            allow_baseline_floor_carry=eff_allow_baseline_carry,
            bus_snapshot=bus_snapshot,
            bus_data_root=bus_data_root or (eff_data_root if _bus_enabled() else None),
        )

        def _default_book(coin_key: str) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
            assert http_client is not None
            return cds.fetch_dex_l2_book(http_client, "hyperliquid", coin_key, info_url=info_url)

        get_book = book_fetcher or _default_book
        by_base: dict[str, SpotPerpOpportunity] = {o.base_symbol: o for o in scan.opportunities}

        def _pos_spot_equity(p_row: dict[str, Any]) -> float:
            return as_float(p_row.get("spot_collateral_usd"), as_float(p_row.get("spot_notional_usd"), 0.0))

        def _pos_net_equity(p_row: dict[str, Any], *, include_boros: bool = True) -> float:
            bm = as_float(p_row.get("boros_margin_usd"), 0.0) if include_boros else 0.0
            return (
                _pos_spot_equity(p_row)
                + as_float(p_row.get("perp_margin_usd"), 0.0)
                - as_float(p_row.get("khype_borrowed_margin_usd"), 0.0)
                + bm
            )

        prev_ms = as_int(state.get("last_tick_ms"), 0)
        dt_cap_h = 168.0 if state.get("nav_guard_pending_ms") else 24.0
        dt_hours = max(0.0, min(dt_cap_h, (ts_ms - prev_ms) / 3_600_000.0)) if prev_ms > 0 else 0.0
        prev_hlp_ms = as_int(state.get("last_hlp_accrual_ms"), prev_ms) or prev_ms
        hlp_dt_hours = max(0.0, min(dt_cap_h, (ts_ms - prev_hlp_ms) / 3_600_000.0)) if prev_hlp_ms > 0 else 0.0
        prev_idle_ms = as_int(state.get("last_idle_accrual_ms"), prev_ms) or prev_ms
        idle_dt_hours = max(0.0, min(dt_cap_h, (ts_ms - prev_idle_ms) / 3_600_000.0)) if prev_idle_ms > 0 else 0.0
        prev_equity = as_float(state.get("equity_usd"), cfg.starting_capital_usd)

        positions: dict[str, dict[str, Any]] = state.get("positions") or {}
        low_apr_streaks: dict[str, Any] = state.get("low_apr_streaks") or {}
        ewma_exit_map: dict[str, dict[str, Any]] = dict(state.get("ewma_exit_apr_by_symbol") or {})
        ewma_entry_map: dict[str, dict[str, Any]] = dict(state.get("ewma_entry_apr_by_symbol") or {})
        ewma_24h_map: dict[str, dict[str, Any]] = dict(state.get("ewma_24h_apr_by_symbol") or {})
        fh_state_map: dict[str, list[dict[str, Any]]] = {
            k: list(v) for k, v in (state.get("funding_history_by_symbol") or {}).items() if isinstance(v, list)
        }
        ewma_exit_backup = {k: dict(v) for k, v in ewma_exit_map.items() if isinstance(v, dict)}
        ewma_entry_backup = {k: dict(v) for k, v in ewma_entry_map.items() if isinstance(v, dict)}
        ewma_24h_backup = {k: dict(v) for k, v in ewma_24h_map.items() if isinstance(v, dict)}
        fh_state_backup = {k: list(v) for k, v in fh_state_map.items()}
        low_apr_backup = dict(low_apr_streaks)
        trade_rows: list[dict[str, Any]] = []

        def _update_ewma_map(
            ewma_map: dict[str, dict[str, Any]],
            base_sym: str,
            apr_pct: float,
            tau_h: float,
            seed_rates: list[float] | None = None,
            max_seed_len: int = 8,
        ) -> None:
            prev_rec = ewma_map.get(base_sym)
            if not isinstance(prev_rec, dict) or prev_rec.get("val") is None:
                if seed_rates and len(seed_rates) >= 2:
                    tail = seed_rates[-min(len(seed_rates), max_seed_len) :]
                    a_seed = 1.0 - math.exp(-1.0 / max(tau_h, 0.1))
                    v = float(tail[0]) * HOURS_PER_YEAR * 100.0
                    for r_h in tail[1:]:
                        v = a_seed * (float(r_h) * HOURS_PER_YEAR * 100.0) + (1.0 - a_seed) * v
                    ewma_map[base_sym] = {"val": round(v, 4), "last_ms": ts_ms, "samples": len(tail)}
                else:
                    ewma_map[base_sym] = {"val": round(apr_pct, 4), "last_ms": ts_ms, "samples": 1}
                return
            last_ewma_ms = int(prev_rec.get("last_ms") or 0)
            dt_e = max(0.0, (ts_ms - last_ewma_ms) / 3_600_000.0) if last_ewma_ms > 0 else 0.0
            prev_val = float(prev_rec["val"])
            prev_samples = int(prev_rec.get("samples", 1))
            if dt_e > 0.0:
                alpha = 1.0 - math.exp(-dt_e / max(tau_h, 0.1))
                new_val = alpha * apr_pct + (1.0 - alpha) * prev_val
                new_samples = prev_samples + (1 if dt_e >= 0.25 else 0)
            else:
                new_val = prev_val
                new_samples = prev_samples
            ewma_map[base_sym] = {"val": round(new_val, 4), "last_ms": ts_ms, "samples": new_samples}

        for opp_i in scan.opportunities:
            b_i = opp_i.base_symbol
            if "non_finite_funding" in opp_i.reject_reason or not math.isfinite(opp_i.funding_apr_pct):
                continue
            seed_i = raw_m_hist_by_base.get(b_i) or fh_cache.get(b_i)
            _update_ewma_map(ewma_exit_map, b_i, opp_i.funding_apr_pct, cfg.ewma_exit_tau_hours, seed_i)
            _update_ewma_map(ewma_entry_map, b_i, opp_i.funding_apr_pct, cfg.ewma_entry_tau_hours, seed_i)
            _update_ewma_map(ewma_24h_map, b_i, opp_i.funding_apr_pct, 24.0, seed_i, max_seed_len=24)
            hist_list = fh_state_map.setdefault(b_i, [])
            if not hist_list or ts_ms > as_int(hist_list[-1].get("t"), 0):
                hist_list.append({"t": ts_ms, "r": opp_i.funding_rate_h})
                if len(hist_list) > 168:
                    fh_state_map[b_i] = hist_list[-168:]

        tick_funding_usd = 0.0
        tick_basis_mtm_usd = 0.0
        tick_collateral_yield_usd = 0.0
        tick_khype_borrow_cost_usd = 0.0
        tick_costs_usd = 0.0
        nav_guard_triggered = False
        nav_guard_reason = ""

        # 1. Accrue HLP reserve yield & pull swept Treasury cash + idle lending yield into working cash
        hlp_apr = scan.hlp_apr_pct if (math.isfinite(scan.hlp_apr_pct) and scan.hlp_apr_pct != 0.0) else as_float(state.get("hlp_apr_pct"), cfg.default_hlp_apr_pct)
        if hlp_summary is None and live_hlp_apr > 0.0 and hlp_apr == float(cfg.default_hlp_apr_pct):
            hlp_apr = live_hlp_apr
        hlp_usd_prev = as_float(state.get("hlp_reserve_usd"), 0.0)
        free_cash_prev = as_float(state.get("free_cash_usd"), 0.0)
        swept_prev = max(0.0, as_float(state.get("swept_treasury_usd"), as_float(state.get("pooled_treasury_usd"), 0.0)))
        tick_idle_yield_usd = (
            accrue_treasury_yield(swept_prev, tier0_apr_eff, idle_dt_hours)
            if ((cfg.enable_treasury_auto_sweep or cfg.enable_idle_hlp_sweep) and idle_dt_hours > 0.0 and swept_prev > 0.0)
            else 0.0
        )
        free_cash = round(free_cash_prev + swept_prev + tick_idle_yield_usd, 4)
        positions_backup = {k: dict(v) for k, v in positions.items()}
        hlp_usd = hlp_usd_prev
        tick_hlp_usd = hlp_usd * (hlp_apr / 100.0 / HOURS_PER_YEAR) * hlp_dt_hours if hlp_dt_hours > 0 else 0.0
        hlp_usd = round(hlp_usd + tick_hlp_usd, 4)

        # 2. Mark-to-market open positions (delta-neutral spot + short perp) & accrue settled hourly funding
        # Per-position accrual clock: a position skipped on an earlier tick (missing quote) keeps its
        # own ``last_accrual_ms``, so its settled-funding window starts where it last accrued.
        pos_start_ms = {base: pc.position_accrual_start_ms(pos, prev_ms) for base, pos in positions.items()}
        settled_rates: dict[Any, float] = {}
        cap_window_ms = int(dt_cap_h * 3_600_000)
        if prev_ms > 0 and positions and markets is None and http_client is not None:
            by_start: dict[int, list[str]] = {}
            for base, start in pos_start_ms.items():
                eff_s = max(start, ts_ms - cap_window_ms) if dt_cap_h > 0 else start
                if eff_s > 0 and (ts_ms // 3_600_000) - (eff_s // 3_600_000) > 0:
                    by_start.setdefault(eff_s, []).append(base)
            for start, bases in by_start.items():
                fetched = fetch_settled_funding_sum(
                    http_client, bases, start + 1, ts_ms, info_url=info_url, max_window_hours=dt_cap_h
                )
                for b_sym, r_val in fetched.items():
                    settled_rates[(start, b_sym)] = r_val
                    settled_rates[b_sym] = r_val

        pos_dt_hours_by_base: dict[str, float] = {}
        for base, pos in list(positions.items()):
            opp = by_base.get(base)
            if opp is None:
                if prev_ms > 0:
                    opened_ms_raw = as_int(pos.get("opened_ms"), 0)
                    if opened_ms_raw > 0:
                        pos["hours_held"] = round(max(as_float(pos.get("hours_held"), 0.0), max(0.0, (ts_ms - opened_ms_raw) / 3_600_000.0)), 2)
                    else:
                        pos["hours_held"] = round(as_float(pos.get("hours_held"), 0.0) + dt_hours, 2)
                continue
            qty = as_float(pos.get("qty"), 0.0)
            prev_spot = as_float(pos.get("last_spot_px"), 0.0)
            prev_perp = as_float(pos.get("last_perp_px"), 0.0)
            cur_spot = opp.spot_mid_px if (math.isfinite(opp.spot_mid_px) and opp.spot_mid_px > 0.0) else prev_spot
            cur_perp = opp.perp_mark_px if (math.isfinite(opp.perp_mark_px) and opp.perp_mark_px > 0.0) else prev_perp
            if cur_spot <= 0.0 or cur_perp <= 0.0:
                continue
            if prev_spot <= 0.0:
                prev_spot = cur_spot
            if prev_perp <= 0.0:
                prev_perp = cur_perp

            is_rev = pos.get("direction") == "reverse"
            if is_rev:
                # Reverse carry: short spot borrow (-qty); long perp (+qty)
                spot_pnl = qty * (prev_spot - cur_spot)
                perp_pnl = qty * (cur_perp - prev_perp)
            else:
                # Forward carry: spot leg is long (+qty); perp leg is short (-qty)
                spot_pnl = qty * (cur_spot - prev_spot)
                perp_pnl = qty * (prev_perp - cur_perp)
            basis_pnl = spot_pnl + perp_pnl
            perp_notional = qty * cur_perp
            spot_notional = qty * cur_spot
            if is_rev:
                prev_spot_col = as_float(pos.get("spot_collateral_usd"), as_float(pos.get("spot_notional_usd"), spot_notional))
                pos["spot_collateral_usd"] = round(prev_spot_col + spot_pnl, 4)
            else:
                pos["spot_collateral_usd"] = round(spot_notional, 4)
            p_start = pos_start_ms.get(base, prev_ms)
            eff_p_start = max(p_start, ts_ms - cap_window_ms) if dt_cap_h > 0 else p_start
            # Same cap as the global clock (168h while a NAV-guard confirmation is pending).
            pos_dt_hours = max(0.0, min(dt_cap_h, (ts_ms - p_start) / 3_600_000.0)) if p_start > 0 else dt_hours
            pos_dt_hours_by_base[base] = pos_dt_hours
            pos_settlements = (ts_ms // 3_600_000) - (p_start // 3_600_000) if p_start > 0 else 0
            pos["last_accrual_ms"] = ts_ms
            settled_r = settled_rates.get((eff_p_start, base), settled_rates.get(base))
            eff_boros = (
                boros_rates
                if boros_rates is not None
                else (
                    load_local_boros_fixed_rates(eff_data_root, now_ms=ts_ms)
                    if cfg.enable_boros_fixed_lock
                    else {}
                )
            )
            pos_is_boros = (
                cfg.enable_boros_fixed_lock
                and pos.get("rate_mode") == "boros_fixed"
                and ts_ms < as_int(pos.get("boros_maturity_ms"), 0)
                and as_float(pos.get("boros_locked_apr_pct")) > 0.0
            )
            fund_sign = -1.0 if is_rev else 1.0
            if pos_is_boros:
                locked_rate_h = as_float(pos.get("boros_locked_apr_pct")) / 100.0 / HOURS_PER_YEAR
                fund_pnl = perp_notional * locked_rate_h * pos_dt_hours
            elif prev_ms > 0 and markets is None and pos_settlements == 0:
                # Sub-hour re-run with zero `:00` settlements crossed accrues zero settled funding.
                fund_pnl = 0.0
            elif settled_r is not None:
                fund_pnl = fund_sign * perp_notional * as_float(settled_r, 0.0)
            else:
                fund_pnl = fund_sign * perp_notional * as_float(opp.funding_rate_h, 0.0) * pos_dt_hours
            if not (math.isfinite(spot_pnl) and math.isfinite(perp_pnl) and math.isfinite(fund_pnl)):
                continue

            borrow_fee_usd = 0.0
            if is_rev and pos_dt_hours > 0.0:
                if borrow_quotes is None and (eff_use_live_borrow or eff_borrow_reserves is not None):
                    b_acc_dec = _evaluate_spot_perp_live_borrow(
                        str(pos.get("spot_token") or base),
                        base,
                        is_proxy_hedge=bool(pos.get("is_proxy_hedge", False)),
                        notional_usd=max(spot_notional, 1.0),
                        reserves=eff_borrow_reserves,
                        cfg=cfg,
                        now_ms=ts_ms,
                        fail_closed_override=False,
                    )
                    if b_acc_dec.source not in {"default_fallback", "stale_fallback", "missing"}:
                        pos["borrow_apr_pct"] = float(b_acc_dec.borrow_apr_pct)
                        pos["borrow_rate_source"] = b_acc_dec.source
                        pos["borrow_utilization_pct"] = float(b_acc_dec.utilization_pct)
                        pos["borrow_venue"] = b_acc_dec.source
                elif borrow_quotes is not None:
                    b_acc_ver = verify_live_borrow_availability(
                        str(pos.get("spot_token") or base),
                        required_notional_usd=max(spot_notional, 1.0),
                        borrow_quotes=borrow_quotes,
                        max_quote_age_ms=cfg.max_borrow_quote_age_ms,
                        now_ms=ts_ms,
                        max_utilization_pct=cfg.max_borrow_utilization_pct,
                    )
                    if b_acc_ver.verified and b_acc_ver.borrow_apr_pct is not None:
                        pos["borrow_apr_pct"] = float(b_acc_ver.borrow_apr_pct)
                        pos["borrow_verified"] = True
                        pos["borrow_venue"] = b_acc_ver.venue
                        pos["borrow_rate_source"] = b_acc_ver.venue
                        if b_acc_ver.selected_quote is not None:
                            pos["borrow_utilization_pct"] = b_acc_ver.selected_quote.utilization_pct
                b_apr = as_float(pos.get("borrow_apr_pct"), cfg.default_spot_borrow_apr_pct)
                borrow_fee_usd = spot_notional * (b_apr / 100.0 / HOURS_PER_YEAR) * pos_dt_hours
                free_cash = round(free_cash - borrow_fee_usd, 4)
                pos["cum_borrow_usd"] = round(as_float(pos.get("cum_borrow_usd"), 0.0) + borrow_fee_usd, 4)
                pos["cum_cost_usd"] = round(as_float(pos.get("cum_cost_usd"), 0.0) + borrow_fee_usd, 4)
                tick_costs_usd += borrow_fee_usd

            # Evaluate switching floating position to Boros fixed-rate lock (funding collateral from free_cash)
            if (
                cfg.enable_boros_fixed_lock
                and not is_rev
                and not pos_is_boros
                and base.upper() in eff_boros
            ):
                b_info = eff_boros[base.upper()]
                b_bid = as_float(b_info.get("fixed_bid_apr_pct"))
                b_mat_ms = int(b_info.get("maturity_ms") or 0)
                b_days = (
                    (b_mat_ms - ts_ms) / 86_400_000.0
                    if b_mat_ms > ts_ms
                    else max(7.0, as_float(b_info.get("days_to_maturity"), 28.0))
                )
                fee_drag_apr = (cfg.boros_fee_drag_bps / 100.0) * (365.0 / max(b_days, 7.0))
                net_coupon_apr = b_bid - fee_drag_apr
                # Capital-efficiency hurdle penalizes extra Boros collateral for comparison only;
                # locked coupon itself is NOT hair-cut twice since req_boros_margin is deducted from free_cash.
                eff_fixed = net_coupon_apr / (1.0 + max(0.0, cfg.boros_margin_share))
                req_boros_margin = round(perp_notional * cfg.boros_margin_share, 2)
                eff_boros_hurdle_hold = (
                    boros.compute_boros_ttm_lock_hurdle_apr(
                        b_days,
                        base_edge_apr_pct=cfg.boros_lock_min_edge_apr_pct,
                        boros_fee_bps=cfg.boros_fee_drag_bps,
                    )
                    if cfg.use_dynamic_boros_ttm_hurdle
                    else cfg.boros_lock_min_edge_apr_pct
                )
                if (
                    b_days >= 7.0
                    and eff_fixed - opp.funding_apr_pct >= eff_boros_hurdle_hold
                    and free_cash - req_boros_margin >= prev_equity * cfg.min_cash_buffer_share
                ):
                    free_cash = round(free_cash - req_boros_margin, 4)
                    pos["rate_mode"] = "boros_fixed"
                    pos["boros_locked_apr_pct"] = round(net_coupon_apr, 2)
                    pos["boros_maturity_ms"] = b_mat_ms if b_mat_ms > ts_ms else ts_ms + int(b_days * 86_400_000)
                    pos["boros_margin_usd"] = req_boros_margin
                elif pos.get("rate_mode") == "boros_fixed":
                    released_bm = as_float(pos.get("boros_margin_usd"), 0.0)
                    if released_bm > 0:
                        free_cash = round(free_cash + released_bm, 4)
                    pos["rate_mode"] = "floating"
                    pos["boros_margin_usd"] = 0.0
            elif not pos_is_boros and pos.get("rate_mode") == "boros_fixed":
                released_bm = as_float(pos.get("boros_margin_usd"), 0.0)
                if released_bm > 0:
                    free_cash = round(free_cash + released_bm, 4)
                pos["rate_mode"] = "floating"
                pos["boros_margin_usd"] = 0.0

            # Update perp margin with unrealized perp PnL + funding accrued on perp account
            cur_perp_margin_val = as_float(pos.get("perp_margin_usd"), 0.0)
            raw_perp_margin = cur_perp_margin_val + perp_pnl + fund_pnl
            if bool(pos.get("only_isolated", False)) and raw_perp_margin < 0.0:
                # Isolated perp limited liability: loss on the isolated perp leg cannot exceed posted margin.
                perp_pnl = -cur_perp_margin_val - fund_pnl
                basis_pnl = spot_pnl + perp_pnl
                perp_margin = 0.0
            else:
                perp_margin = raw_perp_margin
            max_lev = max(1, as_int(pos.get("max_leverage"), as_int(opp.max_leverage, 10)))
            pos["max_leverage"] = max_lev
            mmr = _PerpMMR(max_lev)

            pos["last_spot_px"] = cur_spot
            pos["last_perp_px"] = cur_perp
            pos["spot_notional_usd"] = round(spot_notional, 4)
            pos["perp_notional_usd"] = round(perp_notional, 4)
            pos["perp_margin_usd"] = round(perp_margin, 4)
            if pos.get("portfolio_margin") and not is_rev:
                hc = as_float(pos.get("pm_collateral_haircut"), cfg.portfolio_margin_collateral_haircut)
                pm_credit = spot_notional * (1.0 - hc)
                pos["pm_collateral_credit_usd"] = round(pm_credit, 4)
                eff_pm_margin = perp_margin + pm_credit
                pos["effective_perp_leverage"] = round(perp_notional / max(eff_pm_margin, 1.0), 3)
                pos["perp_liq_distance_pct"] = round(
                    max(0.0, (eff_pm_margin / max(perp_notional, 1.0) - mmr) / (1.0 + mmr) * 100.0), 2
                )
            else:
                pos["effective_perp_leverage"] = round(perp_notional / max(perp_margin, 1.0), 3)
                pos["perp_liq_distance_pct"] = round(
                    max(0.0, (perp_margin / max(perp_notional, 1.0) - mmr) / (1.0 + mmr) * 100.0), 2
                )
            pos["hours_held"] = round(as_float(pos.get("hours_held"), 0.0) + pos_dt_hours, 2)
            if "non_finite_funding" not in opp.reject_reason and math.isfinite(opp.funding_apr_pct):
                pos["live_funding_apr_pct"] = opp.funding_apr_pct
            if "non_finite_mark" not in opp.reject_reason and math.isfinite(opp.mark_basis_bps):
                pos["live_mark_basis_bps"] = opp.mark_basis_bps
            pos["cum_funding_usd"] = round(as_float(pos.get("cum_funding_usd"), 0.0) + fund_pnl, 4)
            pos["cum_basis_mtm_usd"] = round(as_float(pos.get("cum_basis_mtm_usd"), 0.0) + basis_pnl, 4)

            col_apr = _resolve_spot_collateral_apr_pct(
                base,
                str(pos.get("spot_token") or opp.spot_token),
                ys_inputs,
                cfg,
                direction=("reverse" if is_rev else "forward"),
            )
            if col_apr > 0.0 and pos_dt_hours > 0.0:
                col_yield = spot_notional * (col_apr / 100.0 / HOURS_PER_YEAR) * pos_dt_hours
                free_cash = round(free_cash + col_yield, 4)
                pos["collateral_apr_pct"] = round(col_apr, 2)
                pos["cum_collateral_yield_usd"] = round(as_float(pos.get("cum_collateral_yield_usd"), 0.0) + col_yield, 4)
                tick_collateral_yield_usd += col_yield
            elif not cfg.enable_yield_bearing_collateral and "collateral_apr_pct" in pos:
                pos["collateral_apr_pct"] = 0.0
            else:
                pos["collateral_apr_pct"] = round(col_apr, 2)

            # P1 #7: Composite kHYPE / HyperLend collateral loop borrow accrual & live locked-margin telemetry
            khype_borrowed = max(0.0, as_float(pos.get("khype_borrowed_margin_usd"), 0.0))
            if bool(pos.get("khype_collateral_loop")) and khype_borrowed > 0.0 and not is_rev:
                _k_stake_live, k_borrow_live = _resolve_khype_loop_rates(ys_inputs, cfg, eff_data_root)
                pos["khype_staking_apr_pct"] = round(col_apr if col_apr > 0.0 else _k_stake_live, 2)
                pos["khype_borrow_apr_pct"] = round(k_borrow_live, 2)
                pos["khype_cdp_ltv"] = round(khype_borrowed / max(spot_notional, 1.0), 4)
                pos["khype_net_collateral_apr_pct"] = round(
                    pos["khype_staking_apr_pct"] - pos["khype_cdp_ltv"] * k_borrow_live, 2
                )
                if pos_dt_hours > 0.0:
                    khype_borrow_fee = khype_borrowed * (k_borrow_live / 100.0 / HOURS_PER_YEAR) * pos_dt_hours
                    free_cash = round(free_cash - khype_borrow_fee, 4)
                    pos["cum_khype_borrow_cost_usd"] = round(
                        as_float(pos.get("cum_khype_borrow_cost_usd"), 0.0) + khype_borrow_fee, 4
                    )
                    pos["cum_borrow_usd"] = round(as_float(pos.get("cum_borrow_usd"), 0.0) + khype_borrow_fee, 4)
                    pos["cum_cost_usd"] = round(as_float(pos.get("cum_cost_usd"), 0.0) + khype_borrow_fee, 4)
                    tick_khype_borrow_cost_usd += khype_borrow_fee
                    tick_costs_usd += khype_borrow_fee
                pos["cum_net_collateral_yield_usd"] = round(
                    as_float(pos.get("cum_collateral_yield_usd"), 0.0) - as_float(pos.get("cum_khype_borrow_cost_usd"), 0.0), 4
                )
            own_perp_locked = max(0.0, as_float(pos.get("perp_margin_usd"), 0.0) - khype_borrowed)
            pos["margin_locked_usd"] = round(own_perp_locked, 4)
            pos["capital_lock_multiplier"] = round(
                (_pos_spot_equity(pos) + own_perp_locked) / max(spot_notional, 1.0), 4
            )
            ewma24_rec_pos = ewma_24h_map.get(base)
            ewma24_raw_pos = (
                as_float(ewma24_rec_pos.get("val"), as_float(pos.get("live_funding_apr_pct"), 0.0))
                if isinstance(ewma24_rec_pos, dict)
                else as_float(pos.get("live_funding_apr_pct"), 0.0)
            )
            ewma24_dir_pos = (
                (-ewma24_raw_pos - as_float(pos.get("borrow_apr_pct"), cfg.default_spot_borrow_apr_pct))
                if is_rev
                else ewma24_raw_pos
            )
            net_col_apr_pos = (
                as_float(pos.get("khype_net_collateral_apr_pct"), col_apr)
                if bool(pos.get("khype_collateral_loop"))
                else col_apr
            )
            pos_own_cap_now = max(1.0, _pos_net_equity(pos, include_boros=False))
            pos["ewma_24h_funding_apr_pct"] = round(ewma24_dir_pos, 4)
            pos["live_locked_roe_apr_pct"] = round(
                ((ewma24_dir_pos + net_col_apr_pos) * perp_notional) / pos_own_cap_now, 2
            )

            cum_col_usd = as_float(pos.get("cum_collateral_yield_usd"), 0.0)
            gross_pos_carry = pos["cum_funding_usd"] + pos["cum_basis_mtm_usd"] + cum_col_usd
            pos["net_pnl_usd"] = round(
                gross_pos_carry - as_float(pos.get("cum_cost_usd"), 0.0),
                4,
            )
            update_position_excursion(pos, notional_usd=perp_notional, pnl_usd=pos["net_pnl_usd"])
            if cfg.use_alo_maker_execution and pos.get("execution_mode") == "ALO":
                alo_pos_bps = opt_finite_float(pos.get("alo_effective_cost_bps"))
                est_exit_bps_pb = (
                    alo_pos_bps
                    if alo_pos_bps is not None
                    else (float(opp.alo_effective_cost_bps) if opp.alo_effective_cost_bps is not None else cfg.one_way_fee_bps)
                )
            else:
                est_exit_bps_pb = cfg.one_way_fee_bps + as_float(pos.get("entry_l2_slip_bps"), 3.0)
            est_rt_cost = as_float(pos.get("entry_cost_usd"), 0.0) + perp_notional * est_exit_bps_pb / 1e4
            pos["payback_achieved"] = bool(
                (gross_pos_carry - as_float(pos.get("cum_borrow_usd"), 0.0)) >= est_rt_cost
            )

            tick_funding_usd += fund_pnl
            tick_basis_mtm_usd += basis_pnl

        # 2b. Bounded NAV Sanity Guard (Neutral Trade circuit breaker). A jump is clamped once; if
        # it persists on a tick >= NAV_GUARD_CONFIRM_MS later it is accepted as genuine. A clamped
        # tick keeps ``last_tick_ms`` so the confirming tick re-accrues funding/HLP/basis over the
        # whole interval (nothing is lost and the ledger cannot freeze forever).
        raw_tick_pnl = (
            tick_funding_usd
            + tick_basis_mtm_usd
            + tick_hlp_usd
            + tick_collateral_yield_usd
            + tick_idle_yield_usd
            - tick_khype_borrow_cost_usd
        )
        raw_ret_pct = (raw_tick_pnl / prev_equity * 100.0) if prev_equity > 0 else 0.0
        pending_raw = as_int(state.get("nav_guard_pending_ms"), 0)
        nav_guard_pending: int | None = pending_raw if pending_raw > 0 else None
        pending_ret_raw = state.get("nav_guard_pending_ret_pct")
        pending_ret_f = as_float(pending_ret_raw, float("nan")) if pending_ret_raw is not None else float("nan")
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
        swept_usd = 0.0 if (cfg.enable_treasury_auto_sweep or cfg.enable_idle_hlp_sweep) else swept_prev
        if jump_exceeded:
            if nav_guard_pending is None:
                nav_guard_pending = ts_ms
            if nav_guard_pending_ret is None:
                nav_guard_pending_ret = round(raw_ret_pct, 6) if math.isfinite(raw_ret_pct) else None
            nav_guard_triggered = True
            nav_guard_reason = (
                "Tick NAV jump non-finite; pausing entries & clamping MTM"
                if not math.isfinite(raw_ret_pct)
                else (
                    f"Tick NAV jump {raw_ret_pct:+.2f}% exceeded "
                    f"+/-{cfg.max_tick_nav_jump_pct:.1f}% guard; pausing entries & clamping MTM"
                )
            )
            state["nav_guard_triggers"] = as_int(state.get("nav_guard_triggers"), 0) + 1
            # Revert anomalous tick MTM to protect equity ledger integrity
            positions = positions_backup
            hlp_usd = hlp_usd_prev
            free_cash = free_cash_prev
            swept_usd = swept_prev
            ewma_exit_map = ewma_exit_backup
            ewma_entry_map = ewma_entry_backup
            ewma_24h_map = ewma_24h_backup
            fh_state_map = fh_state_backup
            low_apr_streaks = low_apr_backup
            tick_funding_usd = 0.0
            tick_basis_mtm_usd = 0.0
            tick_hlp_usd = 0.0
            tick_collateral_yield_usd = 0.0
            tick_khype_borrow_cost_usd = 0.0
            tick_idle_yield_usd = 0.0
            tick_costs_usd = 0.0

        write_json_atomic(state_dir / "snapshot.json", scan.to_dict())

        # 3. Auto-rebalance perp margin if a sharp rally erodes short-perp margin beyond max_perp_leverage,
        # but NEVER resurrect an already-liquidated position (check maintenance margin BEFORE MARGIN_TOPUP).
        if not nav_guard_triggered:
            cur_eq_step3 = sum(_pos_net_equity(p) for p in positions.values()) + hlp_usd + free_cash
            base_target_hlp_step3 = cur_eq_step3 * min(cfg.hlp_reserve_share, cfg.max_hlp_reserve_share)
            for base, pos in list(positions.items()):
                mmr_pre = _PerpMMR(pos.get("max_leverage", 10))
                perp_ntl = float(pos.get("perp_notional_usd", 0.0))
                is_rev_pos = pos.get("direction") == "reverse"
                is_pm_pos = bool(pos.get("portfolio_margin")) and not is_rev_pos
                if is_pm_pos:
                    hc_pre = float(pos.get("pm_collateral_haircut", cfg.portfolio_margin_collateral_haircut))
                    pm_credit_pre = float(pos.get("spot_notional_usd", 0.0)) * (1.0 - hc_pre)
                    eff_margin_pre = float(pos.get("perp_margin_usd", 0.0)) + pm_credit_pre
                else:
                    pm_credit_pre = 0.0
                    eff_margin_pre = float(pos.get("perp_margin_usd", 0.0))
                spot_liq_breached_pre = is_rev_pos and (
                    _pos_spot_equity(pos) <= float(pos.get("spot_notional_usd", 0.0)) * mmr_pre
                )
                if (
                    eff_margin_pre <= perp_ntl * mmr_pre
                    or float(pos.get("perp_liq_distance_pct", 100.0)) <= 0.0
                    or spot_liq_breached_pre
                ):
                    # Already breached maintenance margin -> let Step 4 liquidate rather than rescuing post-hoc.
                    continue

                eff_lev = float(pos.get("effective_perp_leverage", 0.0))
                liq_dist = float(pos.get("perp_liq_distance_pct", 100.0))
                is_squeeze = base.upper() in squeeze_coins
                eff_max_lev, req_min_liq_dist = _effective_liq_guard(base, is_squeeze, cfg)
                target_lev = resolve_tier_perp_leverage(
                    str(pos.get("asset_tier") or "Crypto - Small/Meme"),
                    cfg,
                    max_leverage=int(pos.get("max_leverage") or 10),
                    base_symbol=base,
                )
                if is_squeeze:
                    target_lev = min(target_lev, 1.25)
                min_margin_for_liq = perp_ntl * (mmr_pre + (req_min_liq_dist / 100.0) * (1.0 + mmr_pre))
                target_margin = max(perp_ntl / max(target_lev, 1.0), min_margin_for_liq)

                # F17: Internal zero-fee two-leg margin rebalance for Reverse Carry (short spot + long perp)
                if is_rev_pos and perp_ntl > 0.0:
                    spot_col_cur = _pos_spot_equity(pos)
                    spot_ntl_cur = float(pos.get("spot_notional_usd", 0.0))
                    min_spot_col_floor = spot_ntl_cur * max(0.50, mmr_pre + (req_min_liq_dist / 100.0) * (1.0 + mmr_pre))
                    if spot_col_cur < min_spot_col_floor:
                        excess_perp = max(0.0, float(pos["perp_margin_usd"]) - target_margin)
                        spot_need = max(0.0, spot_ntl_cur - spot_col_cur)
                        xfer = min(excess_perp, spot_need)
                        if xfer > 1.0:
                            pos["perp_margin_usd"] = round(float(pos["perp_margin_usd"]) - xfer, 4)
                            pos["spot_collateral_usd"] = round(spot_col_cur + xfer, 4)
                            pos["effective_perp_leverage"] = round(perp_ntl / max(pos["perp_margin_usd"], 1.0), 3)
                            pos["perp_liq_distance_pct"] = round(
                                max(0.0, (pos["perp_margin_usd"] / max(perp_ntl, 1.0) - mmr_pre) / (1.0 + mmr_pre) * 100.0),
                                2,
                            )
                            eff_lev = float(pos["effective_perp_leverage"])
                            liq_dist = float(pos["perp_liq_distance_pct"])
                            state["rebalances_count"] = int(state.get("rebalances_count", 0)) + 1
                    elif float(pos["perp_margin_usd"]) < target_margin and spot_col_cur > spot_ntl_cur * 1.05:
                        excess_spot = max(0.0, spot_col_cur - spot_ntl_cur)
                        perp_need = max(0.0, target_margin - float(pos["perp_margin_usd"]))
                        xfer = min(excess_spot, perp_need)
                        if xfer > 1.0:
                            pos["spot_collateral_usd"] = round(spot_col_cur - xfer, 4)
                            pos["perp_margin_usd"] = round(float(pos["perp_margin_usd"]) + xfer, 4)
                            pos["effective_perp_leverage"] = round(perp_ntl / max(pos["perp_margin_usd"], 1.0), 3)
                            pos["perp_liq_distance_pct"] = round(
                                max(0.0, (pos["perp_margin_usd"] / max(perp_ntl, 1.0) - mmr_pre) / (1.0 + mmr_pre) * 100.0),
                                2,
                            )
                            eff_lev = float(pos["effective_perp_leverage"])
                            liq_dist = float(pos["perp_liq_distance_pct"])
                            state["rebalances_count"] = int(state.get("rebalances_count", 0)) + 1

                # H2: Composite kHYPE / HyperLend CDP LTV repayment & liquidation guard on sharp HYPE drawdowns.
                khype_borrowed_cur = max(0.0, as_float(pos.get("khype_borrowed_margin_usd"), 0.0))
                spot_ntl_cur_k = float(pos.get("spot_notional_usd", 0.0))
                if bool(pos.get("khype_collateral_loop")) and khype_borrowed_cur > 0.0 and not is_rev_pos:
                    cur_cdp_ltv = (khype_borrowed_cur / spot_ntl_cur_k) if spot_ntl_cur_k > 1e-6 else float("inf")
                    pos["khype_cdp_ltv"] = round(cur_cdp_ltv, 4) if math.isfinite(cur_cdp_ltv) else 999.0
                    if cur_cdp_ltv > cfg.khype_loop_repay_ltv:
                        target_debt = max(0.0, spot_ntl_cur_k * cfg.khype_loop_max_ltv)
                        repay_need = max(0.0, khype_borrowed_cur - target_debt)
                        repaid_total = 0.0
                        # 1) Withdraw excess short-perp margin above safe target_margin (equity-conserving)
                        excess_perp_for_repay = max(0.0, float(pos.get("perp_margin_usd", 0.0)) - target_margin)
                        repay_from_perp = min(repay_need, excess_perp_for_repay)
                        if repay_from_perp > 1e-4:
                            pos["perp_margin_usd"] = round(float(pos["perp_margin_usd"]) - repay_from_perp, 4)
                            khype_borrowed_cur = round(max(0.0, khype_borrowed_cur - repay_from_perp), 4)
                            repay_need = max(0.0, repay_need - repay_from_perp)
                            repaid_total += repay_from_perp
                        # 2) Top-up repayment from free_cash (and excess idle HLP if enabled, equity-conserving)
                        if repay_need > 1e-4:
                            if repay_need > free_cash and cfg.enable_idle_hlp_sweep and hlp_usd > base_target_hlp_step3:
                                hlp_rel_k = min(hlp_usd - base_target_hlp_step3, repay_need - free_cash)
                                if hlp_rel_k > 0.0:
                                    hlp_usd = round(hlp_usd - hlp_rel_k, 4)
                                    free_cash = round(free_cash + hlp_rel_k, 4)
                            repay_from_cash = min(repay_need, max(0.0, free_cash))
                            if repay_from_cash > 1e-4:
                                free_cash = round(free_cash - repay_from_cash, 4)
                                khype_borrowed_cur = round(max(0.0, khype_borrowed_cur - repay_from_cash), 4)
                                repay_need = max(0.0, repay_need - repay_from_cash)
                                repaid_total += repay_from_cash
                        if repaid_total > 1e-4:
                            pos["khype_borrowed_margin_usd"] = khype_borrowed_cur
                            new_eff_m_k = float(pos["perp_margin_usd"]) + pm_credit_pre
                            pos["effective_perp_leverage"] = round(perp_ntl / max(new_eff_m_k, 1.0), 3)
                            pos["perp_liq_distance_pct"] = round(
                                max(0.0, (new_eff_m_k / max(perp_ntl, 1.0) - mmr_pre) / (1.0 + mmr_pre) * 100.0),
                                2,
                            )
                            pos["margin_locked_usd"] = round(
                                max(0.0, float(pos["perp_margin_usd"]) - khype_borrowed_cur), 4
                            )
                            eff_lev = float(pos["effective_perp_leverage"])
                            liq_dist = float(pos["perp_liq_distance_pct"])
                            state["rebalances_count"] = int(state.get("rebalances_count", 0)) + 1
                            trade_rows.append(
                                {
                                    "tick_ms": ts_ms,
                                    "observed_at_utc": obs_utc,
                                    "action": "KHYPE_CDP_REPAY",
                                    "base_symbol": base,
                                    "spot_pair": pos["spot_pair"],
                                    "notional_usd": round(repaid_total, 2),
                                    "funding_apr_pct": pos.get("live_funding_apr_pct", 0.0),
                                    "cost_usd": 0.0,
                                    "reason": f"khype_cdp_ltv>{cfg.khype_loop_repay_ltv:.2f}",
                                }
                            )
                        new_cdp_ltv = (khype_borrowed_cur / spot_ntl_cur_k) if spot_ntl_cur_k > 1e-6 else float("inf")
                        pos["khype_cdp_ltv"] = round(new_cdp_ltv, 4) if math.isfinite(new_cdp_ltv) else 999.0
                        pos["capital_lock_multiplier"] = round(
                            (_pos_spot_equity(pos) + max(0.0, float(pos["perp_margin_usd"]) - khype_borrowed_cur))
                            / max(spot_ntl_cur_k, 1.0),
                            4,
                        )
                        if new_cdp_ltv >= cfg.khype_loop_liq_ltv:
                            pos["_khype_cdp_force_close"] = "khype_cdp_ltv_liquidation_guard"

                pm_var_shortfall = (
                    max(0.0, perp_ntl * max(0.02, float(cfg.portfolio_margin_buffer_share)) - float(pos["perp_margin_usd"]))
                    if (is_pm_pos and float(pos["perp_margin_usd"]) < 0.0)
                    else 0.0
                )
                if eff_lev > eff_max_lev or liq_dist < req_min_liq_dist or pm_var_shortfall > 1.0:
                    if is_pm_pos:
                        eff_shortfall = max(0.0, target_margin - eff_margin_pre, pm_var_shortfall)
                    else:
                        eff_shortfall = max(0.0, target_margin - float(pos["perp_margin_usd"]))
                    reason_tag = (
                        "upside_squeeze_50pct_floor"
                        if is_squeeze
                        else (
                            f"liq_dist<{req_min_liq_dist:.0f}%"
                            if liq_dist < req_min_liq_dist
                            else ("pm_variation_margin" if pm_var_shortfall > 1.0 else f"perp_lev>{eff_max_lev:.1f}x")
                        )
                    )
                    if cfg.auto_top_up_margin:
                        if eff_shortfall > free_cash and cfg.enable_idle_hlp_sweep and hlp_usd > base_target_hlp_step3:
                            hlp_rel = min(hlp_usd - base_target_hlp_step3, eff_shortfall - free_cash)
                            if hlp_rel > 0.0:
                                hlp_usd = round(hlp_usd - hlp_rel, 4)
                                free_cash = round(free_cash + hlp_rel, 4)
                        topup = min(eff_shortfall, max(0.0, free_cash))
                        if topup > 1.0:
                            pos["perp_margin_usd"] = round(float(pos["perp_margin_usd"]) + topup, 4)
                            free_cash = round(free_cash - topup, 4)
                            new_eff_m = float(pos["perp_margin_usd"]) + pm_credit_pre
                            pos["effective_perp_leverage"] = round(perp_ntl / max(new_eff_m, 1.0), 3)
                            pos["perp_liq_distance_pct"] = round(
                                max(0.0, (new_eff_m / max(perp_ntl, 1.0) - mmr_pre) / (1.0 + mmr_pre) * 100.0),
                                2,
                            )
                            state["rebalances_count"] = int(state.get("rebalances_count", 0)) + 1
                            trade_rows.append(
                                {
                                    "tick_ms": ts_ms,
                                    "observed_at_utc": obs_utc,
                                    "action": "MARGIN_TOPUP",
                                    "base_symbol": base,
                                    "spot_pair": pos["spot_pair"],
                                    "notional_usd": round(topup, 2),
                                    "funding_apr_pct": pos.get("live_funding_apr_pct", 0.0),
                                    "cost_usd": 0.0,
                                    "reason": reason_tag,
                                }
                            )
                    # If free cash was insufficient to restore the liquidation-distance floor, deleverage proportionally
                    if float(pos.get("perp_liq_distance_pct", 100.0)) + 1e-6 < req_min_liq_dist and min_margin_for_liq > 0:
                        cur_margin = float(pos["perp_margin_usd"])
                        cur_eff_margin = cur_margin + pm_credit_pre
                        req_ratio = mmr_pre + (req_min_liq_dist / 100.0) * (1.0 + mmr_pre)
                        fee_rate = (cfg.one_way_fee_bps + 3.0) / 1e4
                        spot_col_old = _pos_spot_equity(pos)
                        spot_ntl_old = float(pos["spot_notional_usd"])
                        if is_pm_pos:
                            net_release_usd = spot_col_old - perp_ntl * fee_rate
                            num = cur_margin + net_release_usd
                            denom = (req_ratio + 1e-6) * perp_ntl + net_release_usd - pm_credit_pre
                            if net_release_usd <= 0.0 or denom <= 0.0 or num <= 0.0:
                                pos["_deleverage_force_close"] = f"deleverage_unrecoverable_{reason_tag}"
                                scale = 0.0
                            else:
                                scale = num / denom
                        else:
                            new_perp_ntl_np = cur_eff_margin / max(req_ratio, 1e-6)
                            scale = new_perp_ntl_np / max(perp_ntl, 1.0)
                            if scale <= 0.0:
                                pos["_deleverage_force_close"] = f"deleverage_unrecoverable_{reason_tag}"
                        if 0.0 < scale < 1.0 - 1e-6:
                            new_spot_col = round(spot_col_old * scale, 4)
                            new_spot_ntl = round(spot_ntl_old * scale, 4)
                            new_perp_ntl_r = round(perp_ntl * scale, 4)
                            reduce_ntl = max(0.0, perp_ntl - new_perp_ntl_r)
                            exit_cost = reduce_ntl * fee_rate
                            khype_b_old = max(0.0, as_float(pos.get("khype_borrowed_margin_usd"), 0.0))
                            khype_b_new = round(khype_b_old * scale, 4)
                            khype_repay = max(0.0, khype_b_old - khype_b_new)
                            raw_freed = spot_col_old - new_spot_col - khype_repay - exit_cost
                            pos["qty"] = float(pos["qty"]) * scale
                            pos["spot_notional_usd"] = new_spot_ntl
                            pos["spot_collateral_usd"] = new_spot_col
                            pos["perp_notional_usd"] = new_perp_ntl_r
                            if khype_b_old > 0.0:
                                pos["khype_borrowed_margin_usd"] = khype_b_new
                                pos["khype_cdp_ltv"] = round(khype_b_new / max(new_spot_ntl, 1.0), 4)
                            if is_pm_pos:
                                hc_pre = float(pos.get("pm_collateral_haircut", cfg.portfolio_margin_collateral_haircut))
                                pm_credit_new = new_spot_ntl * (1.0 - hc_pre)
                                pos["pm_collateral_credit_usd"] = round(pm_credit_new, 4)
                                buf_share = max(0.02, float(cfg.portfolio_margin_buffer_share))
                                target_perp_after = max(
                                    buf_share * new_perp_ntl_r,
                                    req_ratio * new_perp_ntl_r - pm_credit_new,
                                )
                                perp_deficit = max(0.0, target_perp_after - cur_margin)
                                to_perp = min(max(0.0, raw_freed), perp_deficit)
                                to_free = raw_freed - to_perp
                                pos["perp_margin_usd"] = round(cur_margin + to_perp, 4)
                                cur_eff_margin = float(pos["perp_margin_usd"]) + pm_credit_new
                            else:
                                to_free = raw_freed
                                cur_eff_margin = cur_margin
                            pos["cum_cost_usd"] = round(float(pos.get("cum_cost_usd", 0.0)) + exit_cost, 4)
                            pos["effective_perp_leverage"] = round(new_perp_ntl_r / max(cur_eff_margin, 1.0), 3)
                            pos["perp_liq_distance_pct"] = round(
                                max(0.0, (cur_eff_margin / max(new_perp_ntl_r, 1.0) - mmr_pre) / (1.0 + mmr_pre) * 100.0),
                                2,
                            )
                            tick_costs_usd += exit_cost
                            free_cash = round(free_cash + to_free, 4)
                            state["rebalances_count"] = int(state.get("rebalances_count", 0)) + 1
                            trade_rows.append(
                                {
                                    "tick_ms": ts_ms,
                                    "observed_at_utc": obs_utc,
                                    "action": "DELEVERAGE",
                                    "base_symbol": base,
                                    "spot_pair": pos["spot_pair"],
                                    "notional_usd": round(reduce_ntl, 2),
                                    "funding_apr_pct": pos.get("live_funding_apr_pct", 0.0),
                                    "cost_usd": round(exit_cost, 2),
                                    "reason": f"deleverage_{reason_tag}",
                                }
                            )
                            if is_pm_pos and float(pos.get("perp_liq_distance_pct", 100.0)) + 1e-6 < req_min_liq_dist:
                                pos["_deleverage_force_close"] = f"deleverage_shortfall_{reason_tag}"

        # 4. Evaluate exits: short-perp liquidation, funding flip/decay, proxy basis dislocation, or missing market
        closed_this_tick: set[str] = set()
        if not nav_guard_triggered:
            market_online = bool(by_base)
            eff_max_hlp_share_exit = (
                max(cfg.hlp_reserve_share, cfg.idle_sweep_max_hlp_share)
                if cfg.enable_idle_hlp_sweep
                else cfg.max_hlp_reserve_share
            )
            cur_eq_exit = sum(_pos_net_equity(p) for p in positions.values()) + hlp_usd + free_cash
            hlp_room_exit = max(0.0, cur_eq_exit * eff_max_hlp_share_exit - hlp_usd)
            for base in list(positions.keys()):
                pos = positions[base]
                opp = by_base.get(base)
                exit_reason = ""
                mmr_chk = _PerpMMR(pos.get("max_leverage", 10))
                is_rev_exit = pos.get("direction") == "reverse"
                is_pm_exit = bool(pos.get("portfolio_margin")) and not is_rev_exit
                eff_margin_chk = (
                    float(pos.get("perp_margin_usd", 0.0)) + float(pos.get("pm_collateral_credit_usd", 0.0))
                    if is_pm_exit
                    else float(pos.get("perp_margin_usd", 0.0))
                )
                spot_liq_breached = (
                    is_rev_exit
                    and _pos_spot_equity(pos) <= float(pos.get("spot_notional_usd", 0.0)) * mmr_chk
                )
                force_close_reason = pos.pop("_deleverage_force_close", None)
                khype_cdp_force_close = pos.pop("_khype_cdp_force_close", None)
                khype_b_chk = max(0.0, as_float(pos.get("khype_borrowed_margin_usd"), 0.0))
                khype_cdp_liq_breached = (
                    bool(pos.get("khype_collateral_loop"))
                    and not is_rev_exit
                    and khype_b_chk > 0.0
                    and (khype_b_chk / max(float(pos.get("spot_notional_usd", 0.0)), 1e-6)) >= cfg.khype_loop_liq_ltv
                )
                if force_close_reason:
                    exit_reason = str(force_close_reason)
                elif (
                    eff_margin_chk <= float(pos.get("perp_notional_usd", 0.0)) * mmr_chk
                    or float(pos.get("perp_liq_distance_pct", 100.0)) <= 0.0
                    or spot_liq_breached
                ):
                    exit_reason = "perp_margin_liquidation"
                elif khype_cdp_force_close or khype_cdp_liq_breached:
                    exit_reason = str(khype_cdp_force_close or "khype_cdp_ltv_liquidation_guard")
                elif opp is None:
                    if not market_online:
                        continue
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
                    pos["missing_quote_ticks"] = 0
                    pos.pop("missing_streak", None)
                    pos_boros_locked = (
                        cfg.enable_boros_fixed_lock
                        and pos.get("rate_mode") == "boros_fixed"
                        and ts_ms < int(pos.get("boros_maturity_ms") or 0)
                    )
                    held_h = float(pos.get("hours_held", 0.0))
                    live_dir_apr = (
                        -opp.funding_apr_pct - float(pos.get("borrow_apr_pct", cfg.default_spot_borrow_apr_pct))
                        if is_rev_exit
                        else opp.funding_apr_pct
                    )
                    ewma_rec = ewma_exit_map.get(base)
                    ewma_8h_raw = float(ewma_rec["val"]) if isinstance(ewma_rec, dict) and ewma_rec.get("val") is not None else opp.funding_apr_pct
                    ewma_8h_samples = int(ewma_rec.get("samples", 1)) if isinstance(ewma_rec, dict) else 1
                    pos["ewma_funding_apr_pct"] = round(ewma_8h_raw, 2)
                    ewma_dir_apr = (
                        -ewma_8h_raw - float(pos.get("borrow_apr_pct", cfg.default_spot_borrow_apr_pct))
                        if is_rev_exit
                        else ewma_8h_raw
                    )
                    ntl_chk = float(pos.get("perp_notional_usd", 0.0))
                    if cfg.use_alo_maker_execution and opp.alo_effective_cost_bps is not None:
                        est_exit_chk = ntl_chk * float(opp.alo_effective_cost_bps) / 1e4
                    else:
                        est_exit_chk = ntl_chk * (cfg.one_way_fee_bps + float(pos.get("entry_l2_slip_bps", 3.0))) / 1e4
                    econ = lc.soft_exit_economics(
                        notional_usd=ntl_chk,
                        live_apr_pct=live_dir_apr,
                        est_exit_cost_usd=est_exit_chk,
                        paid_back=bool(pos.get("payback_achieved")),
                        exit_review_window_hours=cfg.exit_review_window_hours,
                        exit_cost_bleed_ratio=0.0,
                        payback_bleed_exit_cost_ratio=cfg.payback_bleed_exit_cost_ratio,
                    )
                    expected_holding_loss_usd = econ.expected_holding_loss_usd
                    dt_pos_h = pos_dt_hours_by_base.get(base, dt_hours)
                    if not pos_boros_locked and live_dir_apr < cfg.exit_apr_pct:
                        pos["neg_carry_bleed_usd"] = float(pos.get("neg_carry_bleed_usd", 0.0)) + (
                            ntl_chk * (max(0.0, -live_dir_apr) / 100.0) * (dt_pos_h / HOURS_PER_YEAR)
                        )
                    else:
                        pos.pop("neg_carry_bleed_usd", None)
                    bleed_8h_usd = econ.bleed_8h_usd
                    est_rt_cost_pb = max(0.0, as_float(pos.get("entry_cost_usd"), 0.0) + est_exit_chk)
                    raw_entry_apr_pb = as_float(pos.get("entry_funding_apr_pct"), 0.0)
                    if is_rev_exit:
                        borrow_apr_pb = max(0.0, as_float(pos.get("borrow_apr_pct"), cfg.default_spot_borrow_apr_pct))
                        net_entry_apr_pb = (-raw_entry_apr_pb) - borrow_apr_pb
                    else:
                        net_entry_apr_pb = raw_entry_apr_pb
                    est_pb_h = lc.estimate_payback_hours(
                        round_trip_cost_usd=est_rt_cost_pb, notional_usd=ntl_chk, carry_apr_pct=max(0.0, net_entry_apr_pb)
                    )
                    if est_pb_h is None:
                        # Unknown carry with a known cost: assume the 72h cap rather than no hold at all.
                        est_pb_h = 72.0 if (est_rt_cost_pb > 0.0 and raw_entry_apr_pb != 0.0) else 0.0
                    payback_min_hold_h = lc.payback_min_hold_hours(est_pb_h, mult=cfg.min_payback_hold_mult)
                    eff_soft_min_hold_h = max(float(cfg.min_hold_hours_before_soft_exit), payback_min_hold_h)
                    bleed_allows_pre_payback_exit = (
                        cfg.payback_bleed_exit_cost_ratio <= 0.0
                        or bool(pos.get("payback_achieved"))
                        or held_h >= eff_soft_min_hold_h
                        or bleed_8h_usd >= cfg.payback_bleed_exit_cost_ratio * max(est_exit_chk, 0.01)
                    )
                    opp_cap_eff_exit = (opp.capital_efficiency_pct / 100.0) if opp.capital_efficiency_pct > 0 else (
                        float(pos.get("spot_notional_usd", 0.0))
                        / max(float(pos.get("spot_notional_usd", 0.0)) + float(pos.get("perp_margin_usd", 0.0)), 1.0)
                    )
                    live_opp_net_apr = max(0.0, live_dir_apr - (cfg.proxy_apr_discount_pct if opp.is_proxy_hedge else 0.0)) * opp_cap_eff_exit
                    col_apr_exit = _resolve_spot_collateral_apr_pct(
                        base,
                        str(pos.get("spot_token") or opp.spot_token),
                        ys_inputs,
                        cfg,
                        direction=("reverse" if is_rev_exit else "forward"),
                    )
                    col_roe_exit = col_apr_exit * (
                        float(pos.get("spot_notional_usd", 0.0))
                        / max(float(pos.get("spot_notional_usd", 0.0)) + float(pos.get("perp_margin_usd", 0.0)), 1.0)
                    )
                    hyst_dt_h = lc.hysteresis_step_hours(
                        now_ms=ts_ms,
                        last_step_ms=int(pos.get("_last_hyst_ms") or 0),
                        opened_ms=int(pos.get("opened_ms") or 0),
                        dt_hours=dt_hours,
                        dt_cap_hours=dt_cap_h,
                        profile=EXIT_PROFILE,
                    )
                    pos["_last_hyst_ms"] = ts_ms
                    ewma_12h = lc.ewma_update(
                        float(pos.get("ewma_12h_apr_pct", pos.get("ewma_apr_pct", pos.get("entry_apr_pct", live_dir_apr)))),
                        live_dir_apr,
                        step_hours=hyst_dt_h,
                        half_life_hours=cfg.exit_ewma_half_life_hours,
                    )
                    pos["ewma_12h_apr_pct"] = round(ewma_12h, 4)
                    pos["neg_carry_streak_hours"], pos["neg_carry_cum_bleed_usd"] = lc.accumulate_negative_carry(
                        streak_hours=float(pos.get("neg_carry_streak_hours", 0.0)),
                        cum_bleed_usd=float(pos.get("neg_carry_cum_bleed_usd", 0.0)),
                        live_apr_pct=live_dir_apr,
                        notional_usd=ntl_chk,
                        step_hours=hyst_dt_h,
                    )
                    exit_clock = lc.StreakClock(now_ms=ts_ms, min_spacing_hours=cfg.min_streak_spacing_hours)

                    live_roe_exit = as_float(pos.get("live_locked_roe_apr_pct"), live_opp_net_apr + col_roe_exit)
                    pos_eq_exit = max(1.0, _pos_net_equity(pos, include_boros=False))
                    pos_cap_mult_exit = max(1.0, pos_eq_exit / max(ntl_chk, 1.0))
                    pos_rt_bps_exit = 2.0 * (
                        float(opp.alo_effective_cost_bps)
                        if (cfg.use_alo_maker_execution and opp.alo_effective_cost_bps is not None)
                        else float(cfg.one_way_fee_bps)
                    )
                    entry_roe_hurdle_exit, _ = compute_spot_perp_locked_roe_hurdle_apr(
                        tier0_apr_pct=float(tier0_apr_eff),
                        hlp_apr_pct=float(hlp_apr) if cfg.require_hlp_hurdle else 0.0,
                        rt_cost_bps=pos_rt_bps_exit,
                        capital_lock_multiplier=pos_cap_mult_exit,
                        amort_days=float(cfg.hurdle_amortization_days),
                        buffer_apr_pct=float(cfg.locked_roe_buffer_apr_pct),
                    )
                    maker_exit_cost_usd = max(
                        1.0,
                        float(pos["perp_notional_usd"]) * (cfg.spot_maker_fee_bps + cfg.perp_maker_fee_bps) / 1e4,
                    )
                    uw_exit_hurdle = compute_spot_perp_exit_roe_hurdle_apr(
                        exit_benchmark_apr_pct=float(tier0_apr_eff),
                        exit_cost_usd=maker_exit_cost_usd,
                        net_equity_usd=pos_eq_exit,
                        exit_amort_days=14.0,
                        entry_roe_hurdle_apr_pct=entry_roe_hurdle_exit,
                    )
                    is_paid_back_neg_roe = bool(pos.get("payback_achieved")) and live_roe_exit < 0.0
                    uw_min_hold_h = (
                        min(6.0, max(1.0, cfg.min_hold_hours_before_soft_exit))
                        if is_paid_back_neg_roe
                        else max(24.0, eff_soft_min_hold_h, cfg.min_hold_hours_before_passive_uw_exit)
                    )
                    uw_passive_ok = (
                        not pos_boros_locked
                        and cfg.enable_passive_underwater_roe_exit
                        and cfg.require_capital_adjusted_hurdle
                        and cfg.enable_treasury_auto_sweep
                        # The hurdle already amortizes the exit cost, so there is no separate shortfall gate.
                        and lc.underwater_roe_qualifies(
                            roe_apr_pct=live_roe_exit,
                            tier0_apr_pct=uw_exit_hurdle,
                            gap_apr_pct=0.0,
                            hours_held=held_h,
                            min_hold_hours=uw_min_hold_h,
                            shortfall_usd=0.0,
                            est_exit_cost_usd=est_exit_chk,
                            cost_mult=1.0,
                            paid_back=bool(pos.get("payback_achieved")),
                            profile=EXIT_PROFILE,
                        )
                        # Never whipsaw-close a position whose live funding currently beats Tier-0 by > 2%
                        # just because a lagging 24h EWMA dipped below a transient reserve spike.
                        and live_dir_apr <= float(tier0_apr_eff) + 2.0
                    )
                    uw_reason = f"underwater_roe_passive_exit({live_roe_exit:+.2f}%<Tier0 {tier0_apr_eff:+.2f}%)"
                    flip_reason = f"hard_funding_flip({live_dir_apr:+.1f}%)"

                    if not pos_boros_locked and lc.is_emergency_flip(live_dir_apr, cfg.emergency_flip_apr_pct):
                        exit_reason = flip_reason
                    elif not pos_boros_locked and cfg.enable_two_tier_exit_hysteresis and live_dir_apr <= 0.0:
                        if lc.funding_hysteresis_hit(
                            live_apr_pct=live_dir_apr,
                            ewma_12h_apr_pct=ewma_12h,
                            hours_held=held_h,
                            soft_min_hold_hours=eff_soft_min_hold_h,
                            exit_ewma_apr_threshold=cfg.exit_ewma_apr_threshold,
                            neg_carry_hours=float(pos.get("neg_carry_streak_hours", 0.0)),
                            neg_carry_bleed_usd=float(pos.get("neg_carry_cum_bleed_usd", 0.0)),
                            notional_usd=ntl_chk,
                            hysteresis_min_neg_hours=cfg.hysteresis_min_neg_hours,
                            hysteresis_bleed_exit_cost_ratio=cfg.hysteresis_bleed_exit_cost_ratio,
                            hysteresis_min_cum_bleed_bps=cfg.hysteresis_min_cum_bleed_bps,
                            est_exit_cost_usd=est_exit_chk,
                            bleed_allows_pre_payback_exit=bleed_allows_pre_payback_exit,
                        ):
                            exit_reason = flip_reason
                        elif uw_passive_ok and is_paid_back_neg_roe:
                            uw = lc.evaluate_underwater_roe(
                                qualifies=True,
                                prev_streak=pos.get("underwater_roe_streak"),
                                clock=exit_clock,
                                confirm_ticks=cfg.exit_confirm_ticks,
                                reason=uw_reason,
                            )
                            lc.apply_streaks(pos, uw.streaks)
                            if uw.exit:
                                exit_reason = uw.reason
                        else:
                            pos.pop("underwater_roe_streak", None)
                    elif opp.is_proxy_hedge and abs(opp.mark_basis_bps) > cfg.max_proxy_basis_bps * 1.5:
                        exit_reason = f"proxy_basis_break({opp.mark_basis_bps:+.1f}bps)"
                    else:
                        # A moderate flip before the soft hold with no funding collected needs 2 ticks and a real bleed.
                        early_zero_fund_moderate = (
                            live_dir_apr > -20.0
                            and held_h < eff_soft_min_hold_h
                            and float(pos.get("cum_funding_usd", 0.0)) <= 0.0
                        )
                        flip = lc.evaluate_hard_flip(
                            live_dir_apr,
                            pos.get("hard_flip_streak"),
                            hard_flip_apr_pct=cfg.hard_flip_apr_pct,
                            confirm_ticks=cfg.hard_flip_confirm_ticks,
                            clock=exit_clock,
                            reason=flip_reason,
                            qualifies=not pos_boros_locked,
                            min_ticks=2 if early_zero_fund_moderate else 1,
                            allow_exit=bleed_allows_pre_payback_exit
                            and (
                                (not early_zero_fund_moderate)
                                or bleed_8h_usd >= max(0.35, cfg.payback_bleed_exit_cost_ratio) * max(est_exit_chk, 0.01)
                            ),
                        )
                        lc.apply_streaks(pos, flip.streaks)
                        if flip.exit:
                            exit_reason = flip.reason

                        if not exit_reason:
                            if (
                                not pos_boros_locked
                                and ewma_dir_apr <= cfg.ewma_exit_apr_pct
                                and (ewma_8h_samples >= 2 and held_h >= eff_soft_min_hold_h)
                                and bleed_allows_pre_payback_exit
                            ):
                                exit_reason = f"ewma_funding_decay({ewma_dir_apr:+.1f}%)"
                            elif (
                                not pos_boros_locked
                                and live_dir_apr < cfg.exit_apr_pct
                                and (float(pos.get("neg_carry_bleed_usd", 0.0)) + expected_holding_loss_usd) > est_exit_chk
                            ):
                                low_apr_streaks[base] = advance_streak(
                                    low_apr_streaks.get(base),
                                    qualifies=True,
                                    now_ms=ts_ms,
                                    min_spacing_hours=cfg.min_streak_spacing_hours,
                                )
                                if (
                                    streak_count(low_apr_streaks[base]) >= cfg.exit_confirm_ticks
                                    and held_h >= eff_soft_min_hold_h
                                ):
                                    exit_reason = f"funding_decay({live_dir_apr:+.1f}%)"
                            elif uw_passive_ok:
                                uw = lc.evaluate_underwater_roe(
                                    qualifies=True,
                                    prev_streak=pos.get("underwater_roe_streak"),
                                    clock=exit_clock,
                                    confirm_ticks=cfg.exit_confirm_ticks,
                                    reason=uw_reason,
                                )
                                lc.apply_streaks(pos, uw.streaks)
                                if uw.exit:
                                    exit_reason = uw.reason
                            elif (
                                not pos_boros_locked
                                and cfg.require_hlp_hurdle
                                and bool(pos.get("payback_achieved"))
                                and held_h >= max(24.0, cfg.min_hold_hours_before_soft_exit)
                                and hlp_room_exit >= float(pos.get("spot_notional_usd", 0.0)) * 0.5
                                and (live_opp_net_apr + col_roe_exit) < hlp_apr * 0.65
                                and (hlp_apr - (live_opp_net_apr + col_roe_exit)) > 0.0
                                and (
                                    cfg.max_reserve_switch_payback_hours <= 0.0
                                    or (
                                        (
                                            (est_exit_chk / max(pos_eq_exit, 1.0)) * 1e4
                                            if ntl_chk > 0.0
                                            else float(cfg.one_way_fee_bps) / max(pos_cap_mult_exit, 1.0)
                                        )
                                        / ((hlp_apr - (live_opp_net_apr + col_roe_exit)) / 87.6)
                                    )
                                    <= cfg.max_reserve_switch_payback_hours
                                )
                            ):
                                low_apr_streaks[base] = advance_streak(
                                    low_apr_streaks.get(base),
                                    qualifies=True,
                                    now_ms=ts_ms,
                                    min_spacing_hours=cfg.min_streak_spacing_hours,
                                )
                                if streak_count(low_apr_streaks[base]) >= cfg.exit_confirm_ticks:
                                    exit_reason = f"hlp_opportunity_cost({live_opp_net_apr:+.1f}%<HLP {hlp_apr:+.1f}%)"
                            elif (
                                not pos_boros_locked
                                and cfg.require_capital_adjusted_hurdle
                                and cfg.include_hlp_in_capital_hurdle
                                and cfg.enable_treasury_auto_sweep
                                and bool(pos.get("payback_achieved"))
                                and held_h >= max(24.0, cfg.min_hold_hours_before_soft_exit)
                                and live_dir_apr <= float(tier0_apr_eff) + 2.0
                                and live_roe_exit
                                < compute_spot_perp_exit_roe_hurdle_apr(
                                    exit_benchmark_apr_pct=max(
                                        hlp_apr if cfg.require_hlp_hurdle else 0.0,
                                        float(tier0_apr_eff),
                                    ),
                                    exit_cost_usd=2.0 * est_exit_chk,
                                    net_equity_usd=pos_eq_exit,
                                    exit_amort_days=14.0,
                                    entry_roe_hurdle_apr_pct=entry_roe_hurdle_exit,
                                )
                            ):
                                low_apr_streaks[base] = advance_streak(
                                    low_apr_streaks.get(base),
                                    qualifies=True,
                                    now_ms=ts_ms,
                                    min_spacing_hours=cfg.min_streak_spacing_hours,
                                )
                                if streak_count(low_apr_streaks[base]) >= cfg.exit_confirm_ticks:
                                    bench_ex = max(hlp_apr if cfg.require_hlp_hurdle else 0.0, float(tier0_apr_eff))
                                    exit_reason = f"reserve_opportunity_cost({live_roe_exit:+.1f}%<Res {bench_ex:+.1f}%)"
                            else:
                                low_apr_streaks[base] = advance_streak(None, qualifies=False, now_ms=ts_ms)
                                pos.pop("underwater_roe_streak", None)

                if exit_reason:
                    notional = float(pos["perp_notional_usd"])
                    exit_slip = 3.0
                    sb_x: list[tuple[float, float]] = []
                    sa_x: list[tuple[float, float]] = []
                    pb_x: list[tuple[float, float]] = []
                    pa_x: list[tuple[float, float]] = []
                    raw_spot_x: Any = None
                    raw_perp_x: Any = None
                    if opp is not None:
                        raw_spot_x = get_book(opp.spot_pair)
                        raw_perp_x = get_book(base)
                        sb_x, sa_x = _split_raw_l2_book(raw_spot_x)
                        pb_x, pa_x = _split_raw_l2_book(raw_perp_x)
                        # Closing forward: buy back perp + sell spot (short_hl=False); reverse: sell perp + buy spot (short_hl=True)
                        _, sl, full_ok = cds.compute_executable_cross_dex_entry_bps(
                            pb_x, pa_x, sb_x, sa_x, short_hl=is_rev_exit, clip_usd=notional
                        )
                        exit_slip = sl if (sl is not None and full_ok) else max(float(sl or 0.0), 3.0)

                    is_passive_opp_exit = exit_reason.startswith(
                        ("underwater_roe_passive_exit(", "reserve_opportunity_cost(", "hlp_opportunity_cost(")
                    )
                    close_exec_mode = "TAKER"
                    close_tif = "Ioc"
                    close_spot_limit_px: float | None = None
                    close_perp_limit_px: float | None = None
                    close_alo_safe: bool | None = None
                    if cfg.use_alo_maker_execution or is_passive_opp_exit:
                        alo_exit = _quote_spot_perp_alo_legs(
                            base_symbol=base,
                            spot_pair=str(pos.get("spot_pair") or (opp.spot_pair if opp else base)),
                            direction=str(pos.get("direction") or "forward"),
                            is_exit=True,
                            notional_usd=notional,
                            spot_mid_px=opp.spot_mid_px if opp is not None else float(pos.get("last_spot_px", 1.0)),
                            perp_mark_px=opp.perp_mark_px if opp is not None else float(pos.get("last_perp_px", 1.0)),
                            spot_book=raw_spot_x,
                            perp_book=raw_perp_x,
                            cfg=cfg,
                            now_ms=ts_ms,
                        )
                        close_spot_limit_px = float(alo_exit["spot_limit_px"])
                        close_perp_limit_px = float(alo_exit["perp_limit_px"])
                        close_alo_safe = bool(alo_exit["post_only_safe"])
                        if (
                            alo_exit.get("halt_reason") is None
                            and (alo_exit["post_only_safe"] or alo_exit["used_l2_fallback"])
                            and exit_reason != "perp_margin_liquidation"
                            and exit_reason != "khype_cdp_ltv_liquidation_guard"
                            and not exit_reason.startswith("deleverage_")
                        ):
                            exit_cost = notional * float(alo_exit["effective_cost_bps"]) / 1e4
                            close_exec_mode = "ALO"
                            close_tif = "Alo"
                        elif is_passive_opp_exit:
                            # Underwater-ROE / opportunity-cost unwinds MUST NOT cross as Taker and churn fees!
                            pos["pending_passive_exit_reason"] = exit_reason
                            continue
                        else:
                            exit_cost = notional * (cfg.one_way_fee_bps + exit_slip) / 1e4
                    else:
                        exit_cost = notional * (cfg.one_way_fee_bps + exit_slip) / 1e4
                    tick_costs_usd += exit_cost
                    # Release spot collateral + perp margin (minus any HyperLend CDP debt repayment & exit cost)
                    raw_pm_close = as_float(pos.get("perp_margin_usd"), 0.0)
                    perp_rem = (
                        max(0.0, raw_pm_close)
                        if bool(pos.get("only_isolated", False))
                        else raw_pm_close
                    )
                    released_usd = (
                        _pos_spot_equity(pos)
                        + perp_rem
                        - as_float(pos.get("khype_borrowed_margin_usd"), 0.0)
                        + as_float(pos.get("boros_margin_usd"), 0.0)
                        - exit_cost
                    )
                    free_cash = round(free_cash + released_usd, 4)
                    tot_rt_cost = as_float(pos.get("cum_cost_usd"), 0.0) + exit_cost
                    gross_cb = (
                        as_float(pos.get("cum_funding_usd"), 0.0)
                        + as_float(pos.get("cum_basis_mtm_usd"), 0.0)
                        + as_float(pos.get("cum_collateral_yield_usd"), 0.0)
                    )
                    final_net_pnl = round(gross_cb - tot_rt_cost, 4)
                    paid_back_ok = gross_cb >= tot_rt_cost
                    state["closed_positions_count"] = as_int(state.get("closed_positions_count"), 0) + 1
                    if paid_back_ok:
                        state["payback_achieved_count"] = as_int(state.get("payback_achieved_count"), 0) + 1
                    from hl_quant.hl_telemetry_diagnostics import (
                        append_trade_timeline_snapshot,
                        make_trade_id,
                        persist_closed_trade_timeline,
                    )

                    sp_trade_id = make_trade_id(
                        "spot_perp_paper",
                        base,
                        as_int(pos.get("opened_ms"), 0) or None,
                        fallback_ts_ms=ts_ms,
                    )
                    append_trade_timeline_snapshot(
                        pos,
                        ts_ms=ts_ms,
                        spot_1h_apr=opp.funding_apr_pct if opp else opt_finite_float(pos.get("live_funding_apr_pct")),
                        ewma_24h_apr=opt_finite_float(pos.get("ewma_24h_funding_apr_pct")),
                        fixed_yu_apr=opt_finite_float(pos.get("boros_locked_apr_pct")) if pos.get("rate_mode") == "boros_fixed" else None,
                        cum_funding_usd=as_float(pos.get("cum_funding_usd"), 0.0),
                        cum_fees_usd=tot_rt_cost,
                        net_pnl_usd=final_net_pnl,
                        event=f"exit:{exit_reason}",
                    )
                    persist_closed_trade_timeline(
                        state_dir,
                        trade_id=sp_trade_id,
                        strategy_id="spot_perp_paper",
                        pair=base,
                        snapshots=list(pos.get("timeline_snapshots") or []),
                    )
                    trade_rows.append(
                        {
                            "tick_ms": ts_ms,
                            "observed_at_utc": obs_utc,
                            "action": "CLOSE",
                            "base_symbol": base,
                            "spot_pair": pos["spot_pair"],
                            "direction": str(pos.get("direction") or "forward"),
                            "borrow_apr_pct": round(as_float(pos.get("borrow_apr_pct"), 0.0), 4),
                            "notional_usd": round(notional, 2),
                            "funding_apr_pct": opp.funding_apr_pct if opp else 0.0,
                            "cost_usd": round(exit_cost, 4),
                            "round_trip_cost_usd": round(tot_rt_cost, 4),
                            "hours_held": round(as_float(pos.get("hours_held"), 0.0), 2),
                            "final_net_pnl_usd": final_net_pnl,
                            "funding_pnl_usd": round(as_float(pos.get("cum_funding_usd"), 0.0), 4),
                            "basis_pnl_usd": round(as_float(pos.get("cum_basis_mtm_usd"), 0.0), 4),
                            "entry_spread_apr_pct": as_float(pos.get("entry_funding_apr_pct"), 0.0),
                            "mae_bps": pos.get("mae_bps"),
                            "mfe_bps": pos.get("mfe_bps"),
                            "paid_back": paid_back_ok,
                            "reason": exit_reason,
                            "execution_mode": close_exec_mode,
                            "tif": close_tif,
                            "spot_limit_px": close_spot_limit_px,
                            "perp_limit_px": close_perp_limit_px,
                            "alo_post_only_safe": close_alo_safe,
                        }
                    )
                    del positions[base]
                    low_apr_streaks.pop(base, None)
                    closed_this_tick.add(base)

        # 5. Update clean persistence streaks & evaluate new entries
        if nav_guard_triggered:
            clean_streaks = dict(state.get("clean_streaks") or {})
        else:
            opp_dir_by_base = {o.base_symbol: o.direction for o in scan.opportunities if o.eligible}
            prev_clean_map = dict(state.get("clean_streaks") or {})
            for b_sym, b_dir in opp_dir_by_base.items():
                prev_ent = prev_clean_map.get(b_sym)
                if isinstance(prev_ent, dict) and prev_ent.get("direction") and prev_ent.get("direction") != b_dir:
                    prev_clean_map.pop(b_sym, None)
            clean_streaks = update_streak_map(
                prev_clean_map,
                set(opp_dir_by_base.keys()),
                now_ms=ts_ms,
                min_spacing_hours=cfg.min_streak_spacing_hours,
                keep_non_qualifying=True,
                decay_step=1,
            )
            for b_sym, b_dir in opp_dir_by_base.items():
                if isinstance(clean_streaks.get(b_sym), dict):
                    clean_streaks[b_sym] = {**clean_streaks[b_sym], "direction": b_dir}
        hurdle_apr = hlp_apr * cfg.hlp_hurdle_mult if cfg.require_hlp_hurdle else float("-inf")

        # Recompute total equity before sizing new entries
        deployed_eq = sum(_pos_net_equity(p) for p in positions.values())
        cur_equity = round(deployed_eq + hlp_usd + free_cash, 2)
        min_free_cash = cur_equity * cfg.min_cash_buffer_share

        if not nav_guard_triggered:
            base_target_hlp = cur_equity * min(cfg.hlp_reserve_share, cfg.max_hlp_reserve_share)
            if not cfg.enable_idle_hlp_sweep:
                # Standard fixed-share HLP reserve (10% target with 2% deadband)
                if abs(hlp_usd - base_target_hlp) / max(cur_equity, 1.0) > 0.02:
                    delta_hlp = base_target_hlp - hlp_usd
                    if delta_hlp > 0 and free_cash - delta_hlp >= min_free_cash:
                        hlp_usd = round(hlp_usd + delta_hlp, 4)
                        free_cash = round(free_cash - delta_hlp, 4)
                    elif delta_hlp < 0:
                        hlp_usd = round(hlp_usd + delta_hlp, 4)
                        free_cash = round(free_cash - delta_hlp, 4)
            else:
                # Release swept HLP cash down toward base_target_hlp if new qualifying entries or hot buffer need USDC
                std_roe_floor = (
                    max(hlp_apr, tier0_apr_eff) + cfg.min_roe_excess_over_reserve_apr_pct
                    if cfg.min_roe_excess_over_reserve_apr_pct > 0.0
                    else float("-inf")
                )
                pm_buf_share_q = max(0.02, min(0.50, float(cfg.portfolio_margin_buffer_share)))

                def _opp_qualifies_for_hlp_release(o: SpotPerpOpportunity) -> bool:
                    o_streak = streak_count(clean_streaks.get(o.base_symbol))
                    o_bluechip_starter = (
                        cfg.enable_bluechip_soft_starter
                        and cfg.use_tier_based_leverage
                        and o.direction == "forward"
                        and not o.is_proxy_hedge
                        and not o.only_isolated
                        and _is_liquid_pair(o.base_symbol, cfg)
                        and o_streak >= 1
                        and o.funding_apr_pct >= cfg.entry_apr_pct
                        and o.mark_basis_bps >= 0.0
                    )
                    if (
                        not o.eligible
                        or o.base_symbol in positions
                        or o.base_symbol in closed_this_tick
                        or (o_streak < cfg.min_clean_streak and not o_bluechip_starter)
                    ):
                        return False
                    is_sq_o = o.base_symbol.upper() in squeeze_coins
                    use_pm_o = bool(
                        cfg.enable_portfolio_margin
                        and o.direction != "reverse"
                        and not o.only_isolated
                        and not o.is_proxy_hedge
                        and not is_sq_o
                    )
                    o_cap_eff = o.capital_efficiency_pct / 100.0 if o.capital_efficiency_pct > 0 else 0.0
                    if use_pm_o:
                        cap_eff_o = 1.0 / (1.0 + pm_buf_share_q)
                    elif is_sq_o:
                        eff_lev_o = min(
                            resolve_tier_perp_leverage(
                                o.asset_tier, cfg, max_leverage=o.max_leverage, base_symbol=o.base_symbol
                            ),
                            1.25,
                        )
                        cap_eff_o = eff_lev_o / (eff_lev_o + 1.0)
                    else:
                        cap_eff_o = o_cap_eff
                    eff_opp_apr = (o.net_deposit_apr_pct / o_cap_eff) if o_cap_eff > 0 else 0.0
                    col_apr_o = _resolve_spot_collateral_apr_pct(
                        o.base_symbol, o.spot_token, ys_inputs, cfg, direction=o.direction
                    )
                    base_roe_o = (
                        eff_opp_apr * cap_eff_o
                        if (use_pm_o or is_sq_o)
                        else o.net_deposit_apr_pct
                    )
                    expected_roe_o = base_roe_o + col_apr_o * cap_eff_o
                    if cfg.require_capital_adjusted_hurdle:
                        est_ow_bps_o = (
                            float(o.alo_effective_cost_bps)
                            if (cfg.use_alo_maker_execution and o.alo_effective_cost_bps is not None)
                            else (
                                cfg.one_way_fee_bps
                                + (float(o.entry_l2_slip_bps) if o.entry_l2_slip_bps is not None else 3.0)
                            )
                        )
                        rt_bps_o = 2.0 * est_ow_bps_o
                        dir_mark_o = -o.mark_basis_bps if o.direction == "reverse" else o.mark_basis_bps
                        cred_basis_o = (
                            cds.credited_entry_basis_bps(o.exec_basis_bps, dir_mark_o)
                            if o.exec_basis_bps is not None
                            else None
                        )
                        basis_ft_o = (
                            cfg.positive_basis_fast_track_cover_ratio > 0.0
                            and not o.is_proxy_hedge
                            and eff_opp_apr >= 0.0
                            and cred_basis_o is not None
                            and cred_basis_o >= cfg.positive_basis_fast_track_cover_ratio * max(rt_bps_o, 1.0)
                        )
                        amortized_rt_o = (
                            (rt_bps_o / 100.0)
                            * (365.0 / max(float(cfg.hurdle_amortization_days), 1.0))
                            * cap_eff_o
                        )
                        bench_apr_o = max(
                            float(tier0_apr_eff),
                            float(yield_stack_apr_eff),
                            float(hlp_apr) if (cfg.require_hlp_hurdle and cfg.include_hlp_in_capital_hurdle) else 0.0,
                        )
                        cap_hurdle_o = bench_apr_o + amortized_rt_o
                        if not basis_ft_o and expected_roe_o <= cap_hurdle_o:
                            return False
                    if expected_roe_o < hurdle_apr and not (
                        cfg.positive_basis_fast_track_cover_ratio > 0.0
                        and o.exec_basis_bps is not None
                        and o.exec_basis_bps >= cfg.positive_basis_fast_track_cover_ratio * 10.0
                    ):
                        return False
                    if cfg.min_roe_excess_over_reserve_apr_pct > 0.0 and expected_roe_o <= std_roe_floor:
                        return False
                    return True

                qual_cnt = sum(1 for o in scan.opportunities if _opp_qualifies_for_hlp_release(o))
                hot_buf_pre = cur_equity * max(cfg.min_cash_buffer_share, cfg.idle_sweep_hot_cash_share)
                needed_cash = hot_buf_pre + min(max(0, cfg.max_slots - len(positions)), qual_cnt) * cfg.slot_equity_usd
                if free_cash < needed_cash and hlp_usd > base_target_hlp:
                    release = min(hlp_usd - base_target_hlp, needed_cash - free_cash)
                    if release > 0:
                        hlp_usd = round(hlp_usd - release, 4)
                        free_cash = round(free_cash + release, 4)

            stability_cache: dict[str, tuple[float, float] | None] = {}
            eff_boros_open = (
                boros_rates
                if boros_rates is not None
                else (
                    load_local_boros_fixed_rates(eff_data_root, now_ms=ts_ms)
                    if cfg.enable_boros_fixed_lock
                    else {}
                )
            )

            dt_utc_now = datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc)
            settlement_window_ok = (not cfg.enforce_settlement_window) or (dt_utc_now.minute > 10)
            sp_blacklist = {str(c).strip().upper() for c in cfg.blacklisted_coins if str(c).strip()}
            for opp in ([] if (exit_only or not settlement_window_ok) else scan.opportunities):
                if len(positions) >= cfg.max_slots:
                    break
                if not opp.eligible:
                    if (
                        cfg.use_alo_maker_execution
                        and opp.base_symbol not in positions
                        and opp.base_symbol not in closed_this_tick
                        and ("invalid_book" in opp.reject_reason or "crossed_book" in opp.reject_reason)
                    ):
                        detail_r = "invalid_book" if "invalid_book" in opp.reject_reason else "crossed_book"
                        record_gate_rejection(
                            state,
                            ts_ms=ts_ms,
                            symbol=opp.base_symbol,
                            venue="hyperliquid",
                            apr_pct=opp.net_deposit_apr_pct,
                            reason="l2_slip",
                            detail=detail_r,
                            direction=opp.direction,
                            borrow_apr_pct=opp.borrow_apr_pct,
                        )
                    elif (
                        cfg.require_verified_live_borrow
                        and opp.direction == "reverse"
                        and opp.base_symbol not in positions
                        and opp.base_symbol not in closed_this_tick
                        and "unverified_live_borrow:" in opp.reject_reason
                    ):
                        record_gate_rejection(
                            state,
                            ts_ms=ts_ms,
                            symbol=opp.base_symbol,
                            venue="hyperliquid",
                            apr_pct=opp.net_deposit_apr_pct,
                            reason="borrow_liquidity_unverified",
                            detail=opp.reject_reason,
                            direction=opp.direction,
                            borrow_apr_pct=opp.borrow_apr_pct,
                        )
                    continue
                if opp.base_symbol in positions or opp.base_symbol in closed_this_tick:
                    continue
                if opp.base_symbol.strip().upper() in sp_blacklist:
                    record_gate_rejection(state, ts_ms=ts_ms, symbol=opp.base_symbol, venue="hyperliquid", apr_pct=opp.net_deposit_apr_pct, reason="blocked_coin", detail="blacklisted_coin", direction=opp.direction, borrow_apr_pct=opp.borrow_apr_pct)
                    continue
                ewma_ent_rec_ft = ewma_entry_map.get(opp.base_symbol)
                ewma_ent_raw_ft = (
                    float(ewma_ent_rec_ft["val"])
                    if isinstance(ewma_ent_rec_ft, dict) and ewma_ent_rec_ft.get("val") is not None
                    else opp.funding_apr_pct
                )
                ewma_ent_samples_ft = int(ewma_ent_rec_ft.get("samples", 1)) if isinstance(ewma_ent_rec_ft, dict) else 1
                ewma_ent_dir_ft = (
                    -ewma_ent_raw_ft - opp.borrow_apr_pct
                    if opp.direction == "reverse"
                    else ewma_ent_raw_ft
                )
                dir_mark_ft = -opp.mark_basis_bps if opp.direction == "reverse" else opp.mark_basis_bps
                live_dir_ft = (-opp.funding_apr_pct - opp.borrow_apr_pct) if opp.direction == "reverse" else opp.funding_apr_pct
                high_funding_fast_track = (
                    not opp.is_proxy_hedge
                    and live_dir_ft >= 25.0
                    and ewma_ent_dir_ft >= 20.0
                    and dir_mark_ft >= 0.0
                )
                cur_sp_streak = streak_count(clean_streaks.get(opp.base_symbol))
                bluechip_soft_starter = (
                    cfg.enable_bluechip_soft_starter
                    and cfg.use_tier_based_leverage
                    and opp.direction == "forward"
                    and not opp.is_proxy_hedge
                    and not opp.only_isolated
                    and _is_liquid_pair(opp.base_symbol, cfg)
                    and cur_sp_streak >= 1
                    and live_dir_ft >= cfg.entry_apr_pct
                    and ewma_ent_dir_ft >= cfg.entry_apr_pct
                    and dir_mark_ft >= 0.0
                )
                req_sp_streak = 1 if (high_funding_fast_track or bluechip_soft_starter) else cfg.min_clean_streak
                is_bluechip_starter_entry = bool(
                    bluechip_soft_starter
                    and not high_funding_fast_track
                    and cur_sp_streak < cfg.min_clean_streak
                )
                if cur_sp_streak < req_sp_streak:
                    record_gate_rejection(state, ts_ms=ts_ms, symbol=opp.base_symbol, venue="hyperliquid", apr_pct=opp.net_deposit_apr_pct, reason="persistence", detail=f"streak={cur_sp_streak}", direction=opp.direction, borrow_apr_pct=opp.borrow_apr_pct)
                    continue

                # F10: Per-coin pre-settlement (< 45m before :00) 4-6h EWMA confirmation filter
                if cfg.enforce_settlement_window and cfg.enforce_pre_settlement_ewma_filter:
                    ewma_ent_rec = ewma_entry_map.get(opp.base_symbol)
                    ewma_ent_raw = (
                        float(ewma_ent_rec["val"])
                        if isinstance(ewma_ent_rec, dict) and ewma_ent_rec.get("val") is not None
                        else opp.funding_apr_pct
                    )
                    ewma_ent_samples = int(ewma_ent_rec.get("samples", 1)) if isinstance(ewma_ent_rec, dict) else 1
                    ewma_ent_dir = (
                        -ewma_ent_raw - opp.borrow_apr_pct
                        if opp.direction == "reverse"
                        else ewma_ent_raw
                    )
                    ewma_confirmed = (
                        ewma_ent_samples >= max(1, int(cfg.min_ewma_entry_samples))
                        and ewma_ent_dir >= cfg.entry_apr_pct
                    )
                    if not is_good_settlement_entry_window(
                        ts_ms,
                        ewma_confirmed=ewma_confirmed,
                        pre_settlement_block_minutes=cfg.pre_settlement_block_minutes,
                    ):
                        record_gate_rejection(
                            state,
                            ts_ms=ts_ms,
                            symbol=opp.base_symbol,
                            venue="hyperliquid",
                            apr_pct=opp.net_deposit_apr_pct,
                            reason="ewma_gate",
                            detail=f"pre_settlement_ewma={ewma_ent_dir:.1f}%,n={ewma_ent_samples}",
                            direction=opp.direction,
                            borrow_apr_pct=opp.borrow_apr_pct,
                        )
                        continue

                slot_eq = cfg.slot_equity_usd
                if is_bluechip_starter_entry:
                    slot_eq *= max(0.25, min(1.0, float(cfg.bluechip_soft_starter_scale)))
                if opp.is_proxy_hedge:
                    slot_eq *= cfg.proxy_slot_scale
                if opp.only_isolated:
                    slot_eq *= cfg.isolated_slot_scale
                is_squeeze_open = opp.base_symbol.upper() in squeeze_coins
                eff_lev_open = resolve_tier_perp_leverage(
                    opp.asset_tier, cfg, max_leverage=opp.max_leverage, base_symbol=opp.base_symbol
                )
                if is_squeeze_open:
                    eff_lev_open = min(eff_lev_open, 1.25)

                use_pm_open = bool(
                    cfg.enable_portfolio_margin
                    and opp.direction != "reverse"
                    and not opp.only_isolated
                    and not opp.is_proxy_hedge
                    and not is_squeeze_open
                )
                pm_buf_share = max(0.02, min(0.50, float(cfg.portfolio_margin_buffer_share)))
                if use_pm_open:
                    cap_eff = 1.0 / (1.0 + pm_buf_share)
                else:
                    cap_eff = eff_lev_open / (eff_lev_open + 1.0)

                mmr_open = _PerpMMR(opp.max_leverage)
                _eff_max_lev_open, req_min_liq_open = _effective_liq_guard(opp.base_symbol, is_squeeze_open, cfg)
                est_one_way_bps_open = (
                    float(opp.alo_effective_cost_bps)
                    if (cfg.use_alo_maker_execution and opp.alo_effective_cost_bps is not None)
                    else (
                        cfg.one_way_fee_bps
                        + (float(opp.entry_l2_slip_bps) if opp.entry_l2_slip_bps is not None else 3.0)
                    )
                )
                if not use_pm_open and (cfg.use_tier_based_leverage or eff_lev_open > 2.5):
                    req_r_liq = mmr_open + ((req_min_liq_open + 0.5) / 100.0) * (1.0 + mmr_open) + est_one_way_bps_open / 1e4
                    if req_r_liq >= 0.99:
                        continue
                    if (1.0 / max(eff_lev_open, 1.0)) < req_r_liq:
                        eff_lev_open = min(eff_lev_open, max(1.0, (1.0 / req_r_liq) - 1e-4))
                        cap_eff = eff_lev_open / (eff_lev_open + 1.0)

                boosted_entry_slip: float | None = None
                if (
                    cfg.high_conviction_slot_scale > 1.0
                    and not opp.is_proxy_hedge
                    and not opp.only_isolated
                    and opp.funding_apr_pct >= 20.0
                    and opp.entry_l2_slip_bps is not None
                    and opp.entry_l2_slip_bps <= 2.0
                ):
                    candidate_slot_eq = min(cur_equity * 0.22, slot_eq * cfg.high_conviction_slot_scale)
                    boosted_clip_usd = candidate_slot_eq * cap_eff
                    if book_fetcher is not None or http_client is not None:
                        try:
                            pb, pa = _split_raw_l2_book(get_book(opp.base_symbol))
                            sb, sa = _split_raw_l2_book(get_book(opp.spot_pair))
                            _b_exec, b_entry, b_full_ok = cds.compute_executable_cross_dex_entry_bps(
                                pb, pa, sb, sa, short_hl=(opp.direction != "reverse"), clip_usd=boosted_clip_usd
                            )
                            if b_full_ok and b_entry is not None and b_entry <= cfg.max_l2_slip_bps:
                                slot_eq = candidate_slot_eq
                                boosted_entry_slip = b_entry
                        except Exception:
                            pass
                if (
                    cfg.slow_payback_slot_scale < 1.0
                    and opp.payback_hours is not None
                    and opp.payback_hours > cfg.fast_payback_hours
                ):
                    slot_eq *= max(0.25, cfg.slow_payback_slot_scale)

                col_apr_open = _resolve_spot_collateral_apr_pct(
                    opp.base_symbol, opp.spot_token, ys_inputs, cfg, direction=opp.direction
                )
                use_khype_loop_open = _is_khype_loop_eligible(
                    opp.base_symbol,
                    opp.spot_token,
                    cfg,
                    direction=opp.direction,
                    use_portfolio_margin=use_pm_open,
                    only_isolated=opp.only_isolated,
                    is_proxy_hedge=opp.is_proxy_hedge,
                )
                khype_own_margin_ratio = 0.0
                khype_borrowed_ratio = 0.0
                khype_staking_apr_open = col_apr_open
                khype_borrow_apr_open = 0.0
                net_col_yield_on_notional = col_apr_open
                if use_khype_loop_open:
                    khype_own_margin_ratio, khype_borrowed_ratio, cap_lock_mult_open = _compute_khype_loop_sizing(
                        eff_lev_open,
                        max_ltv=cfg.khype_loop_max_ltv,
                        own_margin_floor=cfg.khype_loop_own_margin_floor,
                    )
                    k_stake_r, k_borrow_r = _resolve_khype_loop_rates(ys_inputs, cfg, eff_data_root)
                    khype_staking_apr_open = col_apr_open if col_apr_open > 0.0 else k_stake_r
                    khype_borrow_apr_open = k_borrow_r
                    net_col_yield_on_notional = khype_staking_apr_open - khype_borrowed_ratio * khype_borrow_apr_open
                    eff_cap_eff_open = 1.0 / cap_lock_mult_open
                else:
                    eff_cap_eff_open = cap_eff
                    cap_lock_mult_open = (1.0 / max(eff_cap_eff_open, 1e-6))

                col_bonus_apr = net_col_yield_on_notional * eff_cap_eff_open
                opp_total_net_apr = opp.net_deposit_apr_pct + col_bonus_apr
                opp_cap_eff = (opp.capital_efficiency_pct / 100.0) if opp.capital_efficiency_pct > 0 else eff_cap_eff_open
                eff_opp_apr = (opp.net_deposit_apr_pct / opp_cap_eff) if opp_cap_eff > 0 else 0.0

                ewma24_rec_open = ewma_24h_map.get(opp.base_symbol)
                ewma24_raw_open = (
                    as_float(ewma24_rec_open.get("val"), opp.funding_apr_pct)
                    if isinstance(ewma24_rec_open, dict)
                    else opp.funding_apr_pct
                )
                ewma24_dir_open = (
                    (-ewma24_raw_open - opp.borrow_apr_pct)
                    if opp.direction == "reverse"
                    else ewma24_raw_open
                )
                if opp.is_proxy_hedge:
                    ewma24_dir_open = ewma24_dir_open - cfg.proxy_apr_discount_pct
                eff_ewma_hurdle_apr = (
                    max(ewma24_dir_open, 0.5 * ewma_ent_dir_ft + 0.5 * ewma24_dir_open)
                    if (high_funding_fast_track and ewma_ent_samples_ft >= 2)
                    else ewma24_dir_open
                )
                hurdle_nominal_apr_open = eff_ewma_hurdle_apr if cfg.use_24h_ewma_roe_hurdle else eff_opp_apr
                expected_roe = hurdle_nominal_apr_open * eff_cap_eff_open + col_bonus_apr

                # F14 + Audit 0ded5a8: Exact Locked Capital ROE Entry Hurdle (24h EWMA when enabled)
                rt_cost_bps_hurdle = (
                    2.0 * float(opp.alo_effective_cost_bps)
                    if (cfg.use_alo_maker_execution and opp.alo_effective_cost_bps is not None)
                    else 2.0 * est_one_way_bps_open
                )
                dir_mark_open = -opp.mark_basis_bps if opp.direction == "reverse" else opp.mark_basis_bps
                cred_basis_open = (
                    cds.credited_entry_basis_bps(opp.exec_basis_bps, dir_mark_open)
                    if opp.exec_basis_bps is not None
                    else None
                )
                basis_fast_track_open = (
                    not cfg.use_24h_ewma_roe_hurdle
                    and cfg.positive_basis_fast_track_cover_ratio > 0.0
                    and not opp.is_proxy_hedge
                    and eff_opp_apr >= 0.0
                    and cred_basis_open is not None
                    and cred_basis_open >= cfg.positive_basis_fast_track_cover_ratio * max(rt_cost_bps_hurdle, 1.0)
                )
                if cfg.use_24h_ewma_roe_hurdle and cfg.require_capital_adjusted_hurdle:
                    eff_hlp_sweep_ceiling = min(
                        max(0.0, float(cfg.max_hlp_reserve_share)),
                        max(
                            max(0.0, float(cfg.hlp_reserve_share)),
                            max(0.0, float(cfg.idle_sweep_max_hlp_share)) if cfg.enable_idle_hlp_sweep else float(cfg.max_hlp_reserve_share),
                        ),
                    )
                    hlp_cap_saturated = (
                        cur_equity > 0.0
                        and (
                            eff_hlp_sweep_ceiling <= 1e-6
                            or (
                                cfg.max_hlp_reserve_share > 0.0
                                and hlp_usd >= cur_equity * eff_hlp_sweep_ceiling * 0.98
                            )
                        )
                    )
                    eff_hlp_hurdle_apr = (
                        float(hlp_apr) if (cfg.require_hlp_hurdle and not hlp_cap_saturated) else 0.0
                    )
                    req_locked_roe, req_nominal_funding = compute_spot_perp_locked_roe_hurdle_apr(
                        tier0_apr_pct=float(tier0_apr_eff),
                        hlp_apr_pct=eff_hlp_hurdle_apr,
                        rt_cost_bps=rt_cost_bps_hurdle,
                        capital_lock_multiplier=cap_lock_mult_open,
                        amort_days=float(cfg.hurdle_amortization_days),
                        buffer_apr_pct=float(cfg.locked_roe_buffer_apr_pct),
                        net_collateral_yield_apr_pct=net_col_yield_on_notional,
                    )
                    if hurdle_nominal_apr_open < req_nominal_funding:
                        record_gate_rejection(
                            state,
                            ts_ms=ts_ms,
                            symbol=opp.base_symbol,
                            venue="hyperliquid",
                            apr_pct=expected_roe,
                            reason="roe_hurdle",
                            detail=(
                                f"ewma24={hurdle_nominal_apr_open:.2f}%<req_nom={req_nominal_funding:.2f}%"
                                f"(roe={expected_roe:.2f}%<req_roe={req_locked_roe:.2f}%,mult={cap_lock_mult_open:.2f}x)"
                            ),
                            direction=opp.direction,
                            borrow_apr_pct=opp.borrow_apr_pct,
                        )
                        continue
                elif cfg.require_capital_adjusted_hurdle and not basis_fast_track_open:
                    amortized_rt_cost = (
                        (rt_cost_bps_hurdle / 100.0)
                        * (365.0 / max(float(cfg.hurdle_amortization_days), 1.0))
                        * eff_cap_eff_open
                    )
                    reserve_bench_open = max(
                        float(tier0_apr_eff),
                        float(yield_stack_apr_eff),
                        float(hlp_apr) if (cfg.require_hlp_hurdle and cfg.include_hlp_in_capital_hurdle) else 0.0,
                    )
                    cap_hurdle_floor = reserve_bench_open + amortized_rt_cost
                    if expected_roe <= cap_hurdle_floor:
                        record_gate_rejection(
                            state,
                            ts_ms=ts_ms,
                            symbol=opp.base_symbol,
                            venue="hyperliquid",
                            apr_pct=expected_roe,
                            reason="roe_hurdle",
                            detail=f"roe={expected_roe:.2f}%<=cap_hurdle={cap_hurdle_floor:.2f}%",
                            direction=opp.direction,
                            borrow_apr_pct=opp.borrow_apr_pct,
                        )
                        continue

                passed_exact_locked_roe_hurdle = bool(
                    cfg.use_24h_ewma_roe_hurdle and cfg.require_capital_adjusted_hurdle
                )
                needs_overflow_bypass = (
                    (not passed_exact_locked_roe_hurdle)
                    and (expected_roe < hurdle_apr)
                    and not basis_fast_track_open
                )
                if (
                    not passed_exact_locked_roe_hurdle
                    and not needs_overflow_bypass
                    and not basis_fast_track_open
                    and cfg.min_roe_excess_over_reserve_apr_pct > 0.0
                    and expected_roe
                    <= max(hlp_apr, tier0_apr_eff) + cfg.min_roe_excess_over_reserve_apr_pct
                ):
                    needs_overflow_bypass = True

                overflow_only_cap: float | None = None
                is_core_pair = opp.base_symbol.upper() in {"BTC", "ETH"} or opp.spot_token.upper() in {"UBTC", "UETH"}
                if needs_overflow_bypass:
                    if cfg.use_24h_ewma_roe_hurdle and cfg.require_capital_adjusted_hurdle:
                        record_gate_rejection(
                            state,
                            ts_ms=ts_ms,
                            symbol=opp.base_symbol,
                            venue="hyperliquid",
                            apr_pct=expected_roe,
                            reason="roe_hurdle",
                            detail=f"roe={expected_roe:.2f}%<hurdle_no_overflow_bypass",
                            direction=opp.direction,
                            borrow_apr_pct=opp.borrow_apr_pct,
                        )
                        continue
                    if cfg.min_roe_excess_over_reserve_apr_pct > 0.0 and expected_roe <= tier0_apr_eff + 1.0:
                        record_gate_rejection(
                            state,
                            ts_ms=ts_ms,
                            symbol=opp.base_symbol,
                            venue="hyperliquid",
                            apr_pct=expected_roe,
                            reason="roe_hurdle",
                            detail=f"net={expected_roe:.1f}%<=floor={tier0_apr_eff + 1.0:.1f}%",
                            direction=opp.direction,
                            borrow_apr_pct=opp.borrow_apr_pct,
                        )
                        continue
                    # When idle HLP sweep is enabled and HLP reserve capacity is already saturated,
                    # excess cash above (hot_buffer + remaining_hlp_room) earns 0.0% — deploy that
                    # overflow into eligible positive-carry slots without pulling capital out of HLP.
                    # Core pairs (BTC, ETH, UBTC/BTC, UETH/ETH) may deploy excess free_cash above min_cash_buffer_share.
                    if cfg.enable_idle_hlp_sweep and cfg.require_hlp_hurdle:
                        buf_share = (
                            cfg.min_cash_buffer_share
                            if is_core_pair
                            else max(cfg.min_cash_buffer_share, cfg.idle_sweep_hot_cash_share)
                        )
                        hot_buf_cur = cur_equity * buf_share
                        max_hlp_cur = cur_equity * max(cfg.hlp_reserve_share, cfg.idle_sweep_max_hlp_share)
                        rem_hlp_room = max(0.0, max_hlp_cur - hlp_usd)
                        overflow_cash = max(0.0, (free_cash - hot_buf_cur) - rem_hlp_room)
                        if overflow_cash < slot_eq * 0.5:
                            continue
                        overflow_only_cap = overflow_cash
                    elif is_core_pair and cfg.require_hlp_hurdle:
                        overflow_cash = max(0.0, free_cash - min_free_cash)
                        if overflow_cash < slot_eq * 0.5:
                            continue
                        overflow_only_cap = overflow_cash
                    else:
                        record_gate_rejection(state, ts_ms=ts_ms, symbol=opp.base_symbol, venue="hyperliquid", apr_pct=expected_roe, reason="roe_hurdle", detail=f"net={expected_roe:.1f}%<hurdle={hurdle_apr:.1f}%", direction=opp.direction, borrow_apr_pct=opp.borrow_apr_pct)
                        continue

                regime_shift_24h_starter = False
                if cfg.require_7d_funding_stability and http_client is not None:
                    if opp.base_symbol not in stability_cache:
                        cached_fh = fh_cache.get(opp.base_symbol)
                        if cached_fh is None:
                            cached_fh = fetch_funding_history_rates(
                                http_client, opp.base_symbol, ts_ms, info_url=info_url
                            )
                            fh_cache[opp.base_symbol] = cached_fh
                        stability_cache[opp.base_symbol] = fetch_7d_funding_stability(
                            http_client, opp.base_symbol, ts_ms, info_url=info_url, cached_rates=cached_fh
                        )
                    stab = stability_cache[opp.base_symbol]
                    if stab is not None:
                        med_7d, pos_7d = stab
                        recent_fh = fh_cache.get(opp.base_symbol) or []
                        recent_24 = recent_fh[-24:] if len(recent_fh) >= 12 else []
                        if opp.direction == "reverse":
                            fails_7d = (-med_7d) < cfg.min_7d_median_apr_pct or (100.0 - pos_7d) < cfg.min_7d_positive_share_pct
                            if fails_7d:
                                neg_24_pct = (sum(1 for r_v in recent_24 if float(r_v) < 0.0) / len(recent_24) * 100.0) if recent_24 else 0.0
                                if (
                                    cfg.enable_24h_regime_shift_persistence_starter
                                    and cur_sp_streak >= max(2, int(cfg.min_clean_streak))
                                    and neg_24_pct >= 75.0
                                    and ewma24_dir_open >= max(12.0, float(cfg.entry_apr_pct) * 1.15)
                                ):
                                    regime_shift_24h_starter = True
                                else:
                                    record_gate_rejection(state, ts_ms=ts_ms, symbol=opp.base_symbol, venue="hyperliquid", apr_pct=opp_total_net_apr, reason="persistence", detail="7d_stability_rev", direction=opp.direction, borrow_apr_pct=opp.borrow_apr_pct)
                                    continue
                        elif med_7d < cfg.min_7d_median_apr_pct or pos_7d < cfg.min_7d_positive_share_pct:
                            pos_24_pct = (sum(1 for r_v in recent_24 if float(r_v) > 0.0) / len(recent_24) * 100.0) if recent_24 else 0.0
                            if (
                                cfg.enable_24h_regime_shift_persistence_starter
                                and cur_sp_streak >= max(2, int(cfg.min_clean_streak))
                                and pos_24_pct >= 75.0
                                and ewma24_dir_open >= max(12.0, float(cfg.entry_apr_pct) * 1.15)
                            ):
                                regime_shift_24h_starter = True
                            else:
                                record_gate_rejection(state, ts_ms=ts_ms, symbol=opp.base_symbol, venue="hyperliquid", apr_pct=opp_total_net_apr, reason="persistence", detail="7d_stability", direction=opp.direction, borrow_apr_pct=opp.borrow_apr_pct)
                                continue
                if regime_shift_24h_starter:
                    slot_eq *= 0.50

                available_to_deploy = max(0.0, free_cash - min_free_cash)
                if overflow_only_cap is not None:
                    available_to_deploy = min(available_to_deploy, overflow_only_cap)
                if available_to_deploy < slot_eq * 0.5:
                    if overflow_only_cap is not None:
                        continue
                    break
                alloc_eq = min(slot_eq, available_to_deploy)
                if use_khype_loop_open:
                    notional = alloc_eq * eff_cap_eff_open
                    own_perp_margin = alloc_eq - notional
                    khype_borrowed_open = round(notional * khype_borrowed_ratio, 4)
                    perp_margin = own_perp_margin + khype_borrowed_open
                else:
                    notional = alloc_eq * cap_eff
                    own_perp_margin = alloc_eq - notional
                    khype_borrowed_open = 0.0
                    perp_margin = own_perp_margin
                open_borrow_apr = float(opp.borrow_apr_pct)
                open_borrow_verified = opp.borrow_verified
                open_borrow_venue = opp.borrow_venue
                open_borrow_rate_source = opp.borrow_rate_source
                open_borrow_utilization_pct = opp.borrow_utilization_pct
                open_ewma24_dir = ewma24_dir_open
                open_expected_roe = expected_roe
                if (
                    opp.direction == "reverse"
                    and borrow_quotes is None
                    and (eff_use_live_borrow or eff_borrow_reserves is not None)
                ):
                    b_open_dec = _evaluate_spot_perp_live_borrow(
                        opp.spot_token,
                        opp.base_symbol,
                        is_proxy_hedge=opp.is_proxy_hedge,
                        notional_usd=notional,
                        reserves=eff_borrow_reserves,
                        cfg=cfg,
                        now_ms=ts_ms,
                    )
                    open_borrow_rate_source = b_open_dec.source
                    open_borrow_utilization_pct = b_open_dec.utilization_pct
                    if b_open_dec.blocked:
                        record_gate_rejection(
                            state,
                            ts_ms=ts_ms,
                            symbol=opp.base_symbol,
                            venue="hyperliquid",
                            apr_pct=open_expected_roe,
                            reason="borrow_liquidity_blocked",
                            detail=f"live_borrow_blocked:{b_open_dec.block_reason}",
                            direction=opp.direction,
                            borrow_apr_pct=float(b_open_dec.borrow_apr_pct),
                        )
                        continue
                    open_borrow_apr = float(b_open_dec.borrow_apr_pct)
                    if b_open_dec.source not in {"default_fallback", "stale_fallback", "missing"}:
                        open_borrow_verified = True
                        open_borrow_venue = b_open_dec.source
                elif opp.direction == "reverse" and (cfg.require_verified_live_borrow or borrow_quotes is not None):
                    b_open_ver = verify_live_borrow_availability(
                        opp.spot_token,
                        required_notional_usd=notional,
                        borrow_quotes=borrow_quotes,
                        max_quote_age_ms=cfg.max_borrow_quote_age_ms,
                        now_ms=ts_ms,
                        max_utilization_pct=cfg.max_borrow_utilization_pct,
                    )
                    if (
                        not b_open_ver.verified
                        and b_open_ver.reason == "no_borrow_quotes"
                        and not opp.is_proxy_hedge
                        and opp.spot_token.upper() != opp.base_symbol.upper()
                    ):
                        b_open_ver = verify_live_borrow_availability(
                            opp.base_symbol,
                            required_notional_usd=notional,
                            borrow_quotes=borrow_quotes,
                            max_quote_age_ms=cfg.max_borrow_quote_age_ms,
                            now_ms=ts_ms,
                            max_utilization_pct=cfg.max_borrow_utilization_pct,
                        )
                    if not b_open_ver.verified or b_open_ver.borrow_apr_pct is None:
                        if cfg.require_verified_live_borrow:
                            record_gate_rejection(
                                state,
                                ts_ms=ts_ms,
                                symbol=opp.base_symbol,
                                venue="hyperliquid",
                                apr_pct=open_expected_roe,
                                reason="borrow_liquidity_unverified",
                                detail=f"unverified_live_borrow:{b_open_ver.reason}",
                                direction=opp.direction,
                                borrow_apr_pct=open_borrow_apr,
                            )
                            continue
                    else:
                        open_borrow_apr = float(b_open_ver.borrow_apr_pct)
                        open_borrow_verified = True
                        open_borrow_venue = b_open_ver.venue
                        borrow_delta_apr = open_borrow_apr - float(opp.borrow_apr_pct)
                        if abs(borrow_delta_apr) > 1e-9:
                            open_ewma24_dir = ewma24_dir_open - borrow_delta_apr
                            open_eff_opp_apr = eff_opp_apr - borrow_delta_apr
                            open_hurdle_nom = (
                                (eff_ewma_hurdle_apr - borrow_delta_apr)
                                if cfg.use_24h_ewma_roe_hurdle
                                else open_eff_opp_apr
                            )
                            open_expected_roe = open_hurdle_nom * eff_cap_eff_open + col_bonus_apr
                            if borrow_delta_apr > 1e-9:
                                open_dir_fund_apr = -float(opp.funding_apr_pct) - open_borrow_apr
                                size_reject_detail: str | None = None
                                if open_dir_fund_apr < cfg.entry_apr_pct and not basis_fast_track_open:
                                    size_reject_detail = (
                                        f"size_borrow_apr={open_borrow_apr:.2f}%>scanned={opp.borrow_apr_pct:.2f}%,"
                                        f"net_apr={open_dir_fund_apr:.2f}%<{cfg.entry_apr_pct:.1f}%"
                                    )
                                elif not basis_fast_track_open:
                                    eff_carry_h = open_dir_fund_apr / (HOURS_PER_YEAR * 100.0)
                                    recalc_pb_h = (
                                        (rt_cost_bps_hurdle / 1e4) / eff_carry_h
                                        if eff_carry_h > 0.0
                                        else None
                                    )
                                    if recalc_pb_h is None or recalc_pb_h > cfg.max_payback_hours:
                                        size_reject_detail = (
                                            f"size_borrow_apr={open_borrow_apr:.2f}%,payback>{cfg.max_payback_hours:.0f}h"
                                        )
                                if size_reject_detail is None:
                                    if cfg.use_24h_ewma_roe_hurdle and cfg.require_capital_adjusted_hurdle:
                                        if open_hurdle_nom < req_nominal_funding:
                                            size_reject_detail = (
                                                f"size_borrow_apr={open_borrow_apr:.2f}%,"
                                                f"ewma24={open_hurdle_nom:.2f}%<req_nom={req_nominal_funding:.2f}%"
                                            )
                                    elif cfg.require_capital_adjusted_hurdle and not basis_fast_track_open:
                                        if open_expected_roe <= cap_hurdle_floor:
                                            size_reject_detail = (
                                                f"size_borrow_apr={open_borrow_apr:.2f}%,"
                                                f"roe={open_expected_roe:.2f}%<=cap_hurdle={cap_hurdle_floor:.2f}%"
                                            )
                                if size_reject_detail is None and not basis_fast_track_open:
                                    if overflow_only_cap is None:
                                        if open_expected_roe < hurdle_apr or (
                                            cfg.min_roe_excess_over_reserve_apr_pct > 0.0
                                            and open_expected_roe
                                            <= max(hlp_apr, tier0_apr_eff) + cfg.min_roe_excess_over_reserve_apr_pct
                                        ):
                                            size_reject_detail = (
                                                f"size_borrow_apr={open_borrow_apr:.2f}%,"
                                                f"roe={open_expected_roe:.2f}%<hurdle={hurdle_apr:.2f}%"
                                            )
                                    elif (
                                        cfg.min_roe_excess_over_reserve_apr_pct > 0.0
                                        and open_expected_roe <= tier0_apr_eff + 1.0
                                    ):
                                        size_reject_detail = (
                                            f"size_borrow_apr={open_borrow_apr:.2f}%,"
                                            f"roe={open_expected_roe:.2f}%<=floor={tier0_apr_eff + 1.0:.1f}%"
                                        )
                                if size_reject_detail is not None:
                                    record_gate_rejection(
                                        state,
                                        ts_ms=ts_ms,
                                        symbol=opp.base_symbol,
                                        venue="hyperliquid",
                                        apr_pct=open_expected_roe,
                                        reason="roe_hurdle",
                                        detail=size_reject_detail,
                                        direction=opp.direction,
                                        borrow_apr_pct=open_borrow_apr,
                                    )
                                    continue
                entry_slip = (
                    float(boosted_entry_slip)
                    if boosted_entry_slip is not None
                    else (float(opp.entry_l2_slip_bps) if opp.entry_l2_slip_bps is not None else 3.0)
                )

                open_exec_mode = "TAKER"
                open_tif = "Ioc"
                open_spot_limit_px: float | None = None
                open_perp_limit_px: float | None = None
                open_alo_cost_bps: float | None = None
                open_alo_safe: bool | None = None
                open_alo_fb: bool | None = None
                if cfg.use_alo_maker_execution:
                    raw_spot_o: Any = None
                    raw_perp_o: Any = None
                    if book_fetcher is not None or http_client is not None:
                        try:
                            raw_spot_o = get_book(opp.spot_pair)
                            raw_perp_o = get_book(opp.base_symbol)
                        except Exception:
                            raw_spot_o, raw_perp_o = None, None
                    alo_entry = _quote_spot_perp_alo_legs(
                        base_symbol=opp.base_symbol,
                        spot_pair=opp.spot_pair,
                        direction=opp.direction,
                        is_exit=False,
                        notional_usd=notional,
                        spot_mid_px=opp.spot_mid_px,
                        perp_mark_px=opp.perp_mark_px,
                        spot_book=raw_spot_o,
                        perp_book=raw_perp_o,
                        cfg=cfg,
                        now_ms=ts_ms,
                    )
                    if alo_entry.get("halt_reason") is not None or (
                        cfg.require_alo_post_only_safe
                        and not alo_entry["post_only_safe"]
                        and not alo_entry["used_l2_fallback"]
                    ):
                        record_gate_rejection(
                            state,
                            ts_ms=ts_ms,
                            symbol=opp.base_symbol,
                            venue="hyperliquid",
                            apr_pct=expected_roe,
                            reason="l2_slip",
                            detail=str(alo_entry.get("halt_reason") or "alo_not_post_only_safe"),
                            direction=opp.direction,
                            borrow_apr_pct=opp.borrow_apr_pct,
                        )
                        continue
                    open_spot_limit_px = float(alo_entry["spot_limit_px"])
                    open_perp_limit_px = float(alo_entry["perp_limit_px"])
                    open_alo_safe = bool(alo_entry["post_only_safe"])
                    open_alo_fb = bool(alo_entry["used_l2_fallback"])
                    if alo_entry.get("halt_reason") is None and (
                        alo_entry["post_only_safe"] or alo_entry["used_l2_fallback"]
                    ):
                        open_exec_mode = "ALO"
                        open_tif = "Alo"
                        open_alo_cost_bps = float(alo_entry["effective_cost_bps"])
                        if cfg.enable_realistic_alo_fill_model:
                            p_fill_sp = max(0.40, min(0.90, as_float(alo_entry.get("fill_prob_est"), 0.72)))
                            if alloc_eq * p_fill_sp >= max(1_000.0, cfg.slot_equity_usd * 0.25):
                                alloc_eq = round(alloc_eq * p_fill_sp, 4)
                                if use_khype_loop_open:
                                    notional = alloc_eq * eff_cap_eff_open
                                    own_perp_margin = alloc_eq - notional
                                    khype_borrowed_open = round(notional * khype_borrowed_ratio, 4)
                                    perp_margin = own_perp_margin + khype_borrowed_open
                                else:
                                    notional = alloc_eq * cap_eff
                                    own_perp_margin = alloc_eq - notional
                                    khype_borrowed_open = 0.0
                                    perp_margin = own_perp_margin
                            open_alo_cost_bps = round(open_alo_cost_bps + (1.0 - p_fill_sp) * 2.0, 4)
                        entry_cost = notional * open_alo_cost_bps / 1e4
                    else:
                        open_exec_mode = "TAKER"
                        open_tif = "Ioc"
                        entry_cost = notional * (cfg.one_way_fee_bps + entry_slip) / 1e4
                else:
                    entry_cost = notional * (cfg.one_way_fee_bps + entry_slip) / 1e4
                if perp_margin <= entry_cost:
                    continue
                perp_margin_after_fee = perp_margin - entry_cost
                qty = notional / opp.spot_mid_px

                tick_costs_usd += entry_cost
                free_cash = round(free_cash - alloc_eq, 4)
                open_rate_mode = "floating"
                open_boros_apr = None
                open_boros_mat_ms = None
                open_boros_margin = 0.0
                if (
                    cfg.enable_boros_fixed_lock
                    and opp.direction != "reverse"
                    and opp.base_symbol.upper() in eff_boros_open
                ):
                    b_info = eff_boros_open[opp.base_symbol.upper()]
                    b_bid = as_float(b_info.get("fixed_bid_apr_pct"))
                    b_mat_ms = int(b_info.get("maturity_ms") or 0)
                    b_days = (
                        (b_mat_ms - ts_ms) / 86_400_000.0
                        if b_mat_ms > ts_ms
                        else max(7.0, as_float(b_info.get("days_to_maturity"), 28.0))
                    )
                    fee_drag_open = (cfg.boros_fee_drag_bps / 100.0) * (365.0 / max(b_days, 7.0))
                    net_coupon_open = b_bid - fee_drag_open
                    eff_fixed = net_coupon_open / (1.0 + max(0.0, cfg.boros_margin_share))
                    req_bm = round((qty * opp.perp_mark_px) * cfg.boros_margin_share, 2)
                    eff_boros_hurdle = (
                        boros.compute_boros_ttm_lock_hurdle_apr(
                            b_days,
                            base_edge_apr_pct=cfg.boros_lock_min_edge_apr_pct,
                            boros_fee_bps=cfg.boros_fee_drag_bps,
                        )
                        if cfg.use_dynamic_boros_ttm_hurdle
                        else cfg.boros_lock_min_edge_apr_pct
                    )
                    if (
                        b_days >= 7.0
                        and eff_fixed - opp.funding_apr_pct >= eff_boros_hurdle
                        and (available_to_deploy - alloc_eq) >= req_bm
                    ):
                        open_rate_mode = "boros_fixed"
                        open_boros_apr = round(net_coupon_open, 2)
                        open_boros_mat_ms = b_mat_ms if b_mat_ms > ts_ms else ts_ms + int(b_days * 86_400_000)
                        open_boros_margin = req_bm
                        free_cash = round(free_cash - open_boros_margin, 4)

                perp_ntl_open = qty * opp.perp_mark_px
                if use_pm_open:
                    hc_open = max(0.0, min(0.95, float(cfg.portfolio_margin_collateral_haircut)))
                    pm_credit_open = notional * (1.0 - hc_open)
                    eff_margin_open = perp_margin_after_fee + pm_credit_open
                else:
                    hc_open = 0.0
                    pm_credit_open = 0.0
                    eff_margin_open = perp_margin_after_fee
                positions[opp.base_symbol] = {
                    "base_symbol": opp.base_symbol,
                    "spot_pair": opp.spot_pair,
                    "spot_token": opp.spot_token,
                    "asset_tier": opp.asset_tier,
                    "rate_mode": open_rate_mode,
                    "boros_locked_apr_pct": open_boros_apr,
                    "boros_maturity_ms": open_boros_mat_ms,
                    "boros_margin_usd": open_boros_margin,
                    "is_proxy_hedge": opp.is_proxy_hedge,
                    "only_isolated": opp.only_isolated,
                    "max_leverage": opp.max_leverage,
                    "qty": qty,
                    "entry_spot_px": opp.spot_mid_px,
                    "entry_perp_px": opp.perp_mark_px,
                    "last_spot_px": opp.spot_mid_px,
                    "last_perp_px": opp.perp_mark_px,
                    "spot_notional_usd": round(notional, 4),
                    "spot_collateral_usd": round(notional, 4),
                    "perp_notional_usd": round(perp_ntl_open, 4),
                    "perp_margin_usd": round(perp_margin_after_fee, 4),
                    "margin_locked_usd": round(max(0.0, perp_margin_after_fee - khype_borrowed_open), 4),
                    "capital_lock_multiplier": round(cap_lock_mult_open, 4),
                    "khype_collateral_loop": bool(use_khype_loop_open),
                    "khype_staking_apr_pct": round(khype_staking_apr_open, 2) if use_khype_loop_open else 0.0,
                    "khype_borrow_apr_pct": round(khype_borrow_apr_open, 2) if use_khype_loop_open else 0.0,
                    "khype_borrowed_margin_usd": round(khype_borrowed_open, 4),
                    "khype_cdp_ltv": round(khype_borrowed_open / max(notional, 1.0), 4) if use_khype_loop_open else 0.0,
                    "khype_net_collateral_apr_pct": round(net_col_yield_on_notional, 2) if use_khype_loop_open else 0.0,
                    "cum_khype_borrow_cost_usd": 0.0,
                    "cum_net_collateral_yield_usd": 0.0,
                    "ewma_24h_funding_apr_pct": round(open_ewma24_dir, 4),
                    "gross_locked_roe_apr_pct": round(open_expected_roe, 2),
                    "live_locked_roe_apr_pct": round(open_expected_roe, 2),
                    "portfolio_margin": use_pm_open,
                    "pm_collateral_haircut": hc_open,
                    "pm_collateral_credit_usd": round(pm_credit_open, 4),
                    "effective_perp_leverage": round(perp_ntl_open / max(eff_margin_open, 1.0), 3),
                    "perp_liq_distance_pct": round(
                        max(0.0, (eff_margin_open / max(perp_ntl_open, 1.0) - mmr_open) / (1.0 + mmr_open) * 100.0),
                        2,
                    ),
                    "entry_funding_apr_pct": opp.funding_apr_pct,
                    "live_funding_apr_pct": opp.funding_apr_pct,
                    "entry_exec_basis_bps": opp.exec_basis_bps,
                    "live_mark_basis_bps": opp.mark_basis_bps,
                    "entry_l2_slip_bps": entry_slip,
                    "entry_cost_usd": round(entry_cost, 4),
                    "cum_cost_usd": round(entry_cost, 4),
                    "cum_funding_usd": 0.0,
                    "cum_basis_mtm_usd": 0.0,
                    "cum_collateral_yield_usd": 0.0,
                    "collateral_apr_pct": round(col_apr_open, 2),
                    "net_pnl_usd": round(-entry_cost, 4),
                    "hours_held": 0.0,
                    "opened_ms": ts_ms,
                    "last_accrual_ms": ts_ms,
                    "payback_achieved": False,
                    "direction": opp.direction,
                    "borrow_apr_pct": open_borrow_apr,
                    "borrow_verified": open_borrow_verified,
                    "borrow_venue": open_borrow_venue,
                    "borrow_rate_source": open_borrow_rate_source,
                    "borrow_utilization_pct": open_borrow_utilization_pct,
                    "cum_borrow_usd": 0.0,
                    "opened_at_utc": obs_utc,
                    "execution_mode": open_exec_mode,
                    "tif": open_tif,
                    "spot_limit_px": open_spot_limit_px,
                    "perp_limit_px": open_perp_limit_px,
                    "alo_effective_cost_bps": open_alo_cost_bps,
                    "alo_post_only_safe": open_alo_safe,
                    "alo_used_l2_fallback": open_alo_fb,
                    "signal_source": "ewma_24h_funding" if cfg.use_24h_ewma_roe_hurdle else "spot_1h_funding",
                    "spot_apr_at_entry": round(float(opp.funding_apr_pct), 2),
                    "ewma_24h_apr_at_entry": round(float(open_ewma24_dir), 2),
                    "locked_roe_at_entry_pct": round(float(open_expected_roe), 2),
                    "benchmark_tier0_apr_at_entry": round(float(tier0_apr_eff), 2),
                }
                trade_rows.append(
                    {
                        "tick_ms": ts_ms,
                        "observed_at_utc": obs_utc,
                        "action": "OPEN",
                        "base_symbol": opp.base_symbol,
                        "spot_pair": opp.spot_pair,
                        "direction": opp.direction,
                        "borrow_apr_pct": round(as_float(open_borrow_apr, 0.0), 4),
                        "borrow_rate_source": open_borrow_rate_source,
                        "borrow_utilization_pct": open_borrow_utilization_pct,
                        "notional_usd": round(notional, 2),
                        "spot_notional_usd": round(notional, 2),
                        "margin_locked_usd": round(max(0.0, perp_margin_after_fee - khype_borrowed_open), 2),
                        "funding_apr_pct": opp.funding_apr_pct,
                        "signal_source": "ewma_24h_funding" if cfg.use_24h_ewma_roe_hurdle else "spot_1h_funding",
                        "spot_apr_at_entry": round(float(opp.funding_apr_pct), 2),
                        "ewma_24h_apr_at_entry": round(float(open_ewma24_dir), 2),
                        "capital_lock_multiplier": round(float(cap_lock_mult_open), 4),
                        "locked_roe_at_entry_pct": round(float(open_expected_roe), 2),
                        "benchmark_tier0_apr_at_entry": round(float(tier0_apr_eff), 2),
                        "cost_usd": round(entry_cost, 4),
                        "reason": f"streak={streak_count(clean_streaks[opp.base_symbol])},basis={opp.exec_basis_bps}bps",
                        "execution_mode": open_exec_mode,
                        "tif": open_tif,
                        "spot_limit_px": open_spot_limit_px,
                        "perp_limit_px": open_perp_limit_px,
                        "alo_post_only_safe": open_alo_safe,
                    }
                )

        # 5b. Smart Idle-Cash HLP Auto-Sweep (zero entry fee; respects hot margin buffer & 4-day lockup cap)
        if cfg.enable_idle_hlp_sweep and not nav_guard_triggered:
            post_deployed_eq = sum(
                _pos_net_equity(p, include_boros=(p.get("rate_mode") == "boros_fixed"))
                for p in positions.values()
            )
            post_eq = round(post_deployed_eq + hlp_usd + free_cash, 2)
            hot_buf = post_eq * max(cfg.min_cash_buffer_share, cfg.idle_sweep_hot_cash_share)
            min_hlp = post_eq * min(cfg.hlp_reserve_share, cfg.idle_sweep_max_hlp_share)
            max_hlp = post_eq * max(cfg.hlp_reserve_share, cfg.idle_sweep_max_hlp_share)
            desired_hlp = min(max_hlp, max(min_hlp, post_eq - post_deployed_eq - hot_buf))
            if abs(desired_hlp - hlp_usd) / max(post_eq, 1.0) > 0.02:
                delta_sweep = desired_hlp - hlp_usd
                if delta_sweep > 0 and free_cash - delta_sweep >= post_eq * cfg.min_cash_buffer_share:
                    hlp_usd = round(hlp_usd + delta_sweep, 4)
                    free_cash = round(free_cash - delta_sweep, 4)
                elif delta_sweep < 0:
                    hlp_usd = round(hlp_usd + delta_sweep, 4)
                    free_cash = round(free_cash - delta_sweep, 4)

        # 5c. F4: Unified Treasury / Tier-0 Lending Auto-Sweep beyond <=10% margin buffer (100% when 0 positions)
        if not nav_guard_triggered:
            if cfg.enable_treasury_auto_sweep or cfg.enable_idle_hlp_sweep:
                if free_cash < 0.0:
                    swept_usd = 0.0
                    state["free_cash_usd"] = round(free_cash, 4)
                    state["margin_buffer_usd"] = 0.0
                    state["swept_treasury_usd"] = 0.0
                    state["swept_to_treasury_usd"] = 0.0
                    state["pooled_treasury_usd"] = 0.0
                    state["in_centralized_treasury"] = False
                    state["capital_pullback_on_signal"] = any(t["action"] == "OPEN" for t in trade_rows)
                    state["capital_pulled_back_usd"] = round(swept_prev, 4) if swept_prev > 0 else 0.0
                    state["treasury_lending_apr_pct"] = round(max(0.0, float(tier0_apr_eff)), 2)
                    if tick_idle_yield_usd > 0.0:
                        prev_idle_yield = max(0.0, as_float(state.get("cum_idle_yield_usd")))
                        new_idle_yield = round(prev_idle_yield + tick_idle_yield_usd, 4)
                        state["cum_idle_yield_usd"] = new_idle_yield
                        state["cum_tier0_lending_yield_usd"] = round(
                            max(new_idle_yield, as_float(state.get("cum_tier0_lending_yield_usd"))), 4
                        )
                else:
                    locked_capital_usd = sum(
                        _pos_net_equity(p, include_boros=(p.get("rate_mode") == "boros_fixed"))
                        for p in positions.values()
                    )
                    pre_sweep_eq = locked_capital_usd + hlp_usd + free_cash
                    eff_sweep_buf_share = (
                        min(0.10, cfg.min_cash_buffer_share, cfg.treasury_margin_buffer_share)
                        if cfg.enable_idle_hlp_sweep
                        else min(0.10, cfg.treasury_margin_buffer_share)
                    )
                    sweep_res = compute_treasury_auto_sweep(
                        equity_usd=pre_sweep_eq,
                        locked_capital_usd=locked_capital_usd,
                        open_positions_count=len(positions),
                        margin_buffer_share=eff_sweep_buf_share,
                        prev_swept_treasury_usd=swept_prev,
                        hlp_reserve_usd=hlp_usd,
                        lending_apr_pct=tier0_apr_eff,
                        dt_hours=0.0,
                        accrue_yield=False,
                        signal_triggered=any(t["action"] == "OPEN" for t in trade_rows),
                    )
                    apply_treasury_auto_sweep_to_state(state, sweep_res, tick_idle_yield_usd=tick_idle_yield_usd)
                    free_cash = sweep_res.free_cash_usd
                    swept_usd = sweep_res.swept_treasury_usd
                    state["swept_treasury_usd"] = round(swept_usd, 4)
                    state["swept_to_treasury_usd"] = round(swept_usd, 4)
                    state["pooled_treasury_usd"] = round(swept_usd, 4)
            else:
                swept_usd = 0.0
                state["swept_treasury_usd"] = 0.0
                state["swept_to_treasury_usd"] = 0.0
                state["pooled_treasury_usd"] = 0.0
                state["in_centralized_treasury"] = False

        # 6. Compute final equity, exit-cost liquidation NAV & Neutral-style Live Risk & Exposure telemetry
        for p in positions.values():
            alo_row_bps = opt_finite_float(p.get("alo_effective_cost_bps"))
            if cfg.use_alo_maker_execution and p.get("execution_mode") == "ALO" and alo_row_bps is not None:
                est_exit_bps_row = alo_row_bps
            else:
                est_exit_bps_row = cfg.one_way_fee_bps + as_float(p.get("entry_l2_slip_bps"), 3.0)
            est_exit_usd = round(as_float(p.get("spot_notional_usd"), 0.0) * est_exit_bps_row / 1e4, 4)
            p["est_exit_cost_usd"] = est_exit_usd
            p["liquidation_net_pnl_usd"] = round(as_float(p.get("net_pnl_usd"), 0.0) - est_exit_usd, 4)

        spot_total_usd = sum(as_float(p.get("spot_notional_usd"), 0.0) for p in positions.values())
        spot_col_total_usd = sum(_pos_spot_equity(p) for p in positions.values())
        perp_total_usd = sum(as_float(p.get("perp_notional_usd"), 0.0) for p in positions.values())
        perp_margin_total_usd = sum(as_float(p.get("perp_margin_usd"), 0.0) for p in positions.values())
        khype_borrowed_total_usd = sum(as_float(p.get("khype_borrowed_margin_usd"), 0.0) for p in positions.values())
        boros_margin_total = sum(
            as_float(p.get("boros_margin_usd"), 0.0)
            for p in positions.values()
            if p.get("rate_mode") == "boros_fixed"
        )
        raw_final_eq = (
            spot_col_total_usd
            + perp_margin_total_usd
            - khype_borrowed_total_usd
            + boros_margin_total
            + hlp_usd
            + free_cash
            + swept_usd
        )
        final_equity = round(raw_final_eq, 2) if math.isfinite(raw_final_eq) else round(prev_equity, 2)
        est_exit_costs_usd = round(sum(as_float(p.get("est_exit_cost_usd"), 0.0) for p in positions.values()), 2)
        liquidation_equity_usd = round(final_equity - est_exit_costs_usd, 2)
        start_cap = as_float(state.get("starting_capital_usd"), cfg.starting_capital_usd)
        ret_pct = round((final_equity / start_cap - 1.0) * 100.0, 4) if start_cap > 0 else 0.0
        share_price = round(final_equity / start_cap, 6) if start_cap > 0 else 1.0

        gross_notional_usd = spot_total_usd + perp_total_usd + hlp_usd
        gross_leverage = round(gross_notional_usd / max(final_equity, 1.0), 3)
        lev_30d_avg, lev_30d_max = _compute_30d_leverage_stats(ticks_path, gross_leverage, ts_ms)
        net_delta_usd = round(
            sum(
                (-1.0 if p.get("direction") == "reverse" else 1.0)
                * (as_float(p.get("spot_notional_usd"), 0.0) - as_float(p.get("perp_notional_usd"), 0.0))
                for p in positions.values()
            ),
            2,
        )
        net_delta_pct = round(net_delta_usd / max(final_equity, 1.0) * 100.0, 4)
        min_liq_dist = (
            min(as_float(p.get("perp_liq_distance_pct"), 100.0) for p in positions.values()) if positions else 100.0
        )

        # Weighted live expected APR across deployed portfolio (spot+perp funding/Boros lock + HLP + Tier-0 sweep)
        def _pos_expected_apr(p_row: dict[str, Any]) -> float:
            if (
                p_row.get("rate_mode") == "boros_fixed"
                and ts_ms < as_int(p_row.get("boros_maturity_ms"), 0)
                and as_float(p_row.get("boros_locked_apr_pct")) > 0.0
            ):
                return as_float(p_row.get("boros_locked_apr_pct"))
            if p_row.get("direction") == "reverse":
                return -as_float(p_row.get("live_funding_apr_pct"), 0.0) - as_float(
                    p_row.get("borrow_apr_pct"), cfg.default_spot_borrow_apr_pct
                )
            return as_float(p_row.get("live_funding_apr_pct"), 0.0)

        blended_apr_num = (
            sum(as_float(p.get("perp_notional_usd"), 0.0) * _pos_expected_apr(p) for p in positions.values())
            + hlp_usd * hlp_apr
            + swept_usd * tier0_apr_eff
        )
        blended_portfolio_apr_pct = round(blended_apr_num / max(final_equity, 1.0), 2)

        tier_breakdown: dict[str, float] = {}
        for p in positions.values():
            tier = str(p.get("asset_tier") or "Crypto - Small/Meme")
            tier_breakdown[tier] = round(
                tier_breakdown.get(tier, 0.0)
                + _pos_spot_equity(p)
                + as_float(p.get("perp_margin_usd"), 0.0)
                - as_float(p.get("khype_borrowed_margin_usd"), 0.0),
                2,
            )
        if boros_margin_total > 0:
            tier_breakdown["Pendle Boros Margin"] = round(boros_margin_total, 2)
        if hlp_usd > 0:
            tier_breakdown["HLP Vault Reserve"] = round(hlp_usd, 2)
        if swept_usd > 0:
            tier_breakdown["Stablecoin Lending (Tier-0)"] = round(swept_usd, 2)
        if abs(free_cash) > 0:
            tier_breakdown["Free USDC Buffer"] = round(free_cash, 2)

        net_own_perp_margin_usd = max(0.0, perp_margin_total_usd - khype_borrowed_total_usd)
        khype_debt_spillover_to_spot = max(0.0, khype_borrowed_total_usd - perp_margin_total_usd)
        net_spot_venue_usd = max(0.0, spot_col_total_usd - khype_debt_spillover_to_spot)
        venue_breakdown = {
            "HyperCore Spot": round(net_spot_venue_usd, 2),
            "HyperCore Perp Margin": round(net_own_perp_margin_usd, 2),
            "HyperCore HLP Vault": round(hlp_usd, 2),
            "Free USDC Reserve": round(free_cash, 2),
        }
        if swept_usd > 0:
            venue_breakdown["HyperEVM Lending (Morpho/Felix)"] = round(swept_usd, 2)
        if boros_margin_total > 0:
            venue_breakdown["Pendle Boros Margin"] = round(boros_margin_total, 2)

        cum_idle_total = round(as_float(state.get("cum_idle_yield_usd"), 0.0), 4)
        state.update(
            {
                "equity_usd": final_equity,
                "est_exit_costs_usd": est_exit_costs_usd,
                "liquidation_equity_usd": liquidation_equity_usd,
                "share_price": share_price,
                "return_pct": ret_pct,
                "hlp_reserve_usd": round(hlp_usd, 4),
                "hlp_reserve_share_pct": round(hlp_usd / max(final_equity, 1.0) * 100.0, 2),
                "hlp_apr_pct": hlp_apr,
                "hlp_tvl_usd": scan.hlp_tvl_usd,
                "free_cash_usd": round(free_cash, 4),
                "idle_cash_usd": round(swept_usd, 4),
                "reserve_apr_pct": round(max(0.0, float(tier0_apr_eff)), 4),
                "reserve_yield_usd": cum_idle_total,
                "idle_cash_yield_usd": cum_idle_total,
                "tick_reserve_yield_usd": round(tick_idle_yield_usd, 4),
                "tick_idle_yield_usd": round(tick_idle_yield_usd, 4),
                "blended_portfolio_apr_pct": blended_portfolio_apr_pct,
                "cum_funding_usd": round(as_float(state.get("cum_funding_usd"), 0.0) + tick_funding_usd, 4),
                "cum_hlp_yield_usd": round(as_float(state.get("cum_hlp_yield_usd"), 0.0) + tick_hlp_usd, 4),
                "cum_collateral_yield_usd": round(as_float(state.get("cum_collateral_yield_usd"), 0.0) + tick_collateral_yield_usd, 4),
                "cum_khype_borrow_cost_usd": round(
                    as_float(state.get("cum_khype_borrow_cost_usd"), 0.0) + tick_khype_borrow_cost_usd, 4
                ),
                "cum_basis_mtm_usd": round(as_float(state.get("cum_basis_mtm_usd"), 0.0) + tick_basis_mtm_usd, 4),
                "cum_costs_usd": round(as_float(state.get("cum_costs_usd"), 0.0) + tick_costs_usd, 4),
                "last_tick_ms": prev_ms if (nav_guard_triggered or exit_only) else ts_ms,
                "last_risk_check_ms": (prev_risk_ms if nav_guard_triggered else ts_ms) if exit_only else prev_risk_ms,
                "last_hlp_accrual_ms": prev_hlp_ms if nav_guard_triggered else ts_ms,
                "last_idle_accrual_ms": prev_idle_ms if nav_guard_triggered else ts_ms,
                "last_clamped_ms": ts_ms if nav_guard_triggered else 0,
                "nav_guard_pending_ms": nav_guard_pending,
                "nav_guard_pending_ret_pct": nav_guard_pending_ret,
                "observed_at_utc": obs_utc,
                "positions": positions,
                "clean_streaks": clean_streaks,
                "low_apr_streaks": low_apr_streaks,
                "ewma_exit_apr_by_symbol": ewma_exit_map,
                "ewma_entry_apr_by_symbol": ewma_entry_map,
                "ewma_24h_apr_by_symbol": ewma_24h_map,
                "funding_history_by_symbol": fh_state_map,
                "risk_telemetry": {
                    "gross_leverage": gross_leverage,
                    "leverage_30d_avg": lev_30d_avg,
                    "leverage_30d_max": lev_30d_max,
                    "active_assets": len(positions),
                    "venues_count": 1,
                    "net_delta_usd": net_delta_usd,
                    "net_delta_pct": net_delta_pct,
                    "min_perp_liq_distance_pct": round(min_liq_dist, 2),
                    "venue_breakdown_usd": venue_breakdown,
                    "asset_tier_breakdown_usd": tier_breakdown,
                    "khype_cdp_debt_usd": round(khype_borrowed_total_usd, 2),
                    "nav_guard_triggered": nav_guard_triggered,
                    "nav_guard_reason": nav_guard_reason,
                },
            }
        )

        # Append Parquet ledgers BEFORE committing state.json so a mid-write SIGTERM/error retries cleanly.
        tick_row = {
            "tick_ms": ts_ms,
            "observed_at_utc": obs_utc,
            "equity_usd": final_equity,
            "share_price": share_price,
            "return_pct": ret_pct,
            "gross_leverage": gross_leverage,
            "net_delta_pct": net_delta_pct,
            "active_assets": len(positions),
            "hlp_reserve_usd": round(hlp_usd, 2),
            "swept_treasury_usd": round(swept_usd, 2),
            "blended_portfolio_apr_pct": blended_portfolio_apr_pct,
            "tick_funding_usd": round(tick_funding_usd, 4),
            "tick_hlp_usd": round(tick_hlp_usd, 4),
            "tick_idle_yield_usd": round(tick_idle_yield_usd, 4),
            "tick_basis_mtm_usd": round(tick_basis_mtm_usd, 4),
            "tick_costs_usd": round(tick_costs_usd, 4),
            "nav_guard_triggered": nav_guard_triggered,
        }
        from hl_quant.hl_telemetry_diagnostics import stamp_strategy_tick_artifacts

        stamp_strategy_tick_artifacts(state, trade_rows, cfg=cfg, ts_ms=ts_ms, tick_rows=[tick_row])
        _append_parquet(ticks_path, [tick_row])
        _append_parquet(trades_path, trade_rows)
        write_json_atomic(state_path, state)

        return {
            "status": "ok",
            "state": state,
            "scan": scan.to_dict(),
            "trades_this_tick": trade_rows,
        }
    finally:
        if own_client and http_client is not None:
            http_client.close()


# --------------------------------------------------------------------------- Formatting


def format_spot_perp_scan_markdown(snap: SpotPerpScanSnapshot) -> str:
    elig = [o for o in snap.opportunities if o.eligible]
    lines = [
        f"# HyperCore Native Spot + Perp Funding Arb Scan ({snap.observed_at_utc})",
        "",
        f"- **Matched Pairs:** `{len(snap.opportunities)}` (`{len(elig)}` eligible) · "
        f"**Target Clip:** `${snap.clip_usd:,.0f}` · **Perp Lev:** `{snap.target_perp_leverage:.1f}x` · "
        f"**Fee Mode:** `{'Maker ALO' if snap.use_maker_fees else 'Taker'}`",
        f"- **HLP Reserve Benchmark (10% sleeve):** **`{snap.hlp_apr_pct:+.2f}%` APR** (TVL `${snap.hlp_tvl_usd/1e6:,.2f}M`)",
        "",
        "| Pair (Spot -> Perp) | Tier | Spot Vol | Perp APR | Net Dep APR | Exec Basis | L2 Slip | Payback | Boros Fix | Status |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for o in snap.opportunities[:20]:
        proxy_tag = " [proxy]" if o.is_proxy_hedge else ""
        basis_s = f"{o.exec_basis_bps:+.1f} bps" if o.exec_basis_bps is not None else f"{o.mark_basis_bps:+.1f} (m)"
        slip_s = f"{o.entry_l2_slip_bps:.1f} bps" if o.entry_l2_slip_bps is not None else "—"
        pb_s = f"{o.payback_hours:.0f}h" if o.payback_hours is not None else "—"
        bor_s = f"{o.boros_fixed_apr_pct:+.2f}%" if o.boros_fixed_apr_pct is not None else "—"
        st_s = "✅ ELIGIBLE" if o.eligible else f"⏸ {o.reject_reason}"
        lines.append(
            f"| **{o.spot_token} -> {o.base_symbol}** (`{o.spot_pair}`){proxy_tag} | {o.asset_tier} | "
            f"${o.spot_day_vol_usd/1e6:.2f}M | {o.funding_apr_pct:+.2f}% | **{o.net_deposit_apr_pct:+.2f}%** | "
            f"{basis_s} | {slip_s} | {pb_s} | {bor_s} | {st_s} |"
        )
    return "\n".join(lines) + "\n"


def format_spot_perp_paper_markdown(result: dict[str, Any]) -> str:
    st = result["state"]
    rt = st.get("risk_telemetry") or {}
    positions = list((st.get("positions") or {}).values())
    lines = [
        f"# HyperCore Spot + Perp + 10% HLP Paper Ledger ({st.get('observed_at_utc', '')})",
        "",
        f"- **Equity:** `${st['equity_usd']:,.2f}` (`{st['return_pct']:+.4f}%` · Share `${st['share_price']:.4f}`)",
        f"- **Blended Portfolio APR:** **`{st.get('blended_portfolio_apr_pct', 0.0):+.2f}%`** · "
        f"**HLP Reserve:** `${st['hlp_reserve_usd']:,.2f}` (`{st.get('hlp_reserve_share_pct', 0.0):.1f}%` @ `{st['hlp_apr_pct']:+.2f}%`) · "
        f"**Free Cash:** `${st['free_cash_usd']:,.2f}`",
        f"- **PnL Attribution:** Funding `${st['cum_funding_usd']:+.2f}` · HLP `${st['cum_hlp_yield_usd']:+.2f}` · "
        f"Basis MTM `${st['cum_basis_mtm_usd']:+.2f}` · Costs `-${st['cum_costs_usd']:.2f}`",
        f"- **Risk Telemetry:** Leverage `{rt.get('gross_leverage', 0):.2f}x` "
        f"(30D avg `{rt.get('leverage_30d_avg', 0):.2f}x` / max `{rt.get('leverage_30d_max', 0):.2f}x`) · "
        f"Net Delta `{rt.get('net_delta_pct', 0):+.3f}%` · Min Perp Liq Dist `{rt.get('min_perp_liq_distance_pct', 100):.1f}%`",
        "",
    ]
    if positions:
        lines += [
            "| Asset | Spot Pair | Tier | Notional | Perp Lev | Live APR | Funding PnL | Net PnL | Hours |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|",
        ]
        for p in sorted(positions, key=lambda x: -float(x.get("perp_notional_usd", 0.0))):
            lines.append(
                f"| **{p['base_symbol']}** ({p['spot_token']}) | `{p['spot_pair']}` | {p['asset_tier']} | "
                f"${p['perp_notional_usd']:,.0f} | {p['effective_perp_leverage']:.2f}x | "
                f"{p['live_funding_apr_pct']:+.2f}% | ${p['cum_funding_usd']:+.2f} | "
                f"${p['net_pnl_usd']:+.2f} | {p['hours_held']:.1f}h |"
            )
    else:
        lines.append("_No open Spot+Perp slots yet (waiting for clean persistence streak or eligible funding)._")
    return "\n".join(lines) + "\n"


def format_spot_perp_paper_telegram_rich_html(result: dict[str, Any]) -> str:
    st = result["state"]
    rt = st.get("risk_telemetry") or {}
    pos_cnt = len(st.get("positions") or {})
    return (
        f"<h1>⚡ HyperCore Spot+Perp + 10% HLP · {html.escape(str(st.get('observed_at_utc', '')))}</h1>"
        f"<p>Equity: <b>${st['equity_usd']:,.2f}</b> ({st['return_pct']:+.3f}%) · "
        f"Blended APR: <b>{st.get('blended_portfolio_apr_pct', 0.0):+.2f}%</b> · "
        f"Slots: <b>{pos_cnt}</b> · HLP: <b>${st['hlp_reserve_usd']:,.0f}</b> ({st['hlp_apr_pct']:+.1f}%)</p>"
        f"<p>Leverage: <b>{rt.get('gross_leverage', 0):.2f}x</b> (30D max {rt.get('leverage_30d_max', 0):.2f}x) · "
        f"Delta: {rt.get('net_delta_pct', 0):+.3f}% · Funding ${st['cum_funding_usd']:+.2f} · HLP ${st['cum_hlp_yield_usd']:+.2f}</p>"
    )
