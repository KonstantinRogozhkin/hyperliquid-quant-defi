from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from hl_quant.alpha.carry import entry_gates as eg
from hl_quant.alpha.carry import lifecycle as lc
from hl_quant.common.num import as_float

# Legacy private aliases kept for backward-compatible external access
# (canonical implementations live in ``hl_quant.common``).
_f = as_float

HL_INFO_URL = "https://api.hyperliquid.xyz/info"
HOURS_PER_YEAR = 8760.0
# A NAV-guard clamp is confirmed (accepted) by a tick at least this much later.
# Exit-rule divergences of this sleeve, see ``hl_quant.alpha.carry.lifecycle``.
EXIT_PROFILE = lc.SPOT_PERP_EXIT
# Entry-gate divergences of this sleeve, see ``hl_quant.alpha.carry.entry_gates``.
ENTRY_PROFILE = eg.SPOT_PERP_ENTRY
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

# Collateral factors of HyperCore portfolio margin: ``ltv`` of the spot tokens in ``allBorrowLendReserveStates``
# (checked on 25 December 2026). Every other token adds nothing to the margin of the short.
PORTFOLIO_MARGIN_LTV: dict[str, float] = {"HYPE": 0.65, "UBTC": 0.50}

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
    payback_bleed_exit_cost_ratio: float = (
        0.0  # > 0 suppresses pre-payback negative-APR exit if 8h bleed < ratio * exit_cost
    )
    exit_confirm_ticks: int = 2  # Consecutive low-APR ticks before soft exit
    min_clean_streak: int = 2  # Consecutive eligible ticks before entry
    # Wall-clock spacing between streak increments: manual re-runs / worker restarts inside the
    # 4h cron window must not advance entry or exit gates (prevents minute-scale fee churn).
    min_streak_spacing_hours: float = 3.5
    min_hold_hours_before_soft_exit: float = 16.0  # soft funding-decay exits wait >= 16h after entry
    min_payback_hold_mult: float = (
        0.0  # > 0 (1.5 in prod) floors soft/underwater exit hold at min(72h, mult * entry_payback_h)
    )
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
    require_verified_live_borrow: bool = (
        False  # Prod strict gate: require live verified borrow quote & APR instead of flat default
    )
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
    enforce_alo_maker_fee_floor: bool = (
        False  # Prod CLI/scheduler enables True so ALO never understates exchange maker fees
    )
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
    default_ueth_collateral_apr_pct: float = (
        3.0  # Legacy dataclass default; prod CLI/scheduler passes 0.0 (Unit-bridged UETH earns 0%)
    )
    default_ubtc_collateral_apr_pct: float = (
        1.0  # Legacy dataclass default; prod CLI/scheduler passes 0.0 (Unit-bridged UBTC earns 0%)
    )
    min_hold_hours_before_passive_uw_exit: float = (
        24.0  # Opt-in longer hold floor (48h in prod) before passive underwater ROE exits
    )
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
    enable_24h_regime_shift_persistence_starter: bool = (
        False  # Allow 0.50x starter when 24h positive share >= 75% & streak >= 2 even if trailing 7d lags
    )
    enable_realistic_alo_fill_model: bool = (
        False  # Scale passive ALO fills by min(spot_fill_prob, perp_fill_prob) < 100% + missed-quote pickoff penalty
    )

    @property
    def one_way_fee_bps(self) -> float:
        if self.use_maker_fees:
            return self.spot_maker_fee_bps + self.perp_maker_fee_bps
        return self.spot_taker_fee_bps + self.perp_taker_fee_bps

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
