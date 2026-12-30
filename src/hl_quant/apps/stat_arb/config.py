"""Stat-arb paper sleeve configuration, pair universes and coin clusters."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from hl_quant.common.num import as_float
from hl_quant.hl_mm_avellaneda_stoikov import HIP3_GROWTH_MAKER_FEE_BPS


# Legacy private aliases kept for backward-compatible external access
# (canonical implementations live in ``hl_quant.common``).
_f = as_float


HL_INFO_URL = "https://api.hyperliquid.xyz/info"


NAV_GUARD_CONFIRM_MS = 3_600_000


_XSEC_CACHE_SAFE_LOOKBACK_HOURS = 768  # 32d: safely inside xsec_candle_cache's 40d retention window


DEFAULT_PAIRS: tuple[tuple[str, str], ...] = (
    ("ETH", "BTC"),
    ("SOL", "SUI"),
    ("AVAX", "LINK"),
    ("DOGE", "WIF"),
    ("ARB", "OP"),
    ("DYDX", "ARB"),
    ("TON", "SUI"),
    ("AVAX", "DOT"),
    ("AAVE", "UNI"),
    ("TAO", "RENDER"),
    ("SUI", "SEI"),
    ("BTC", "SOL"),
    ("LINK", "UNI"),
    # 90d/30d OOS walk-forward validated additions (Sharpe 2.39-5.34 under production z-hook/breakout/drift/ADF gates)
    ("ETH", "SOL"),
    ("SOL", "AVAX"),
    ("INJ", "TIA"),
    ("WLD", "FET"),
    ("FET", "RENDER"),
)


WAVE2_OOS_PAIRS: tuple[tuple[str, str], ...] = (
    ("AVAX", "NEAR"),
    ("AAVE", "CRV"),
    ("LTC", "BCH"),
)


HIP3_GROWTH_PAIRS: tuple[tuple[str, str], ...] = (
    ("xyz:NVDA", "xyz:AVGO"),
    ("xyz:NVDA", "xyz:MRVL"),
    ("xyz:LRCX", "xyz:INTC"),
    ("xyz:AVGO", "xyz:MRVL"),
    ("xyz:XYZ100", "xyz:SP500"),
    ("xyz:GOLD", "xyz:SILVER"),
)


# Wave-2 Stat-Arb V3: strictly IS-selected ultra-liquid HyperCore sector pairs (A5_UltraLiq27 ex-bleeders
# HYPE/SOL, HYPE/ETH, SOL/SUI + 5 OOS-verified liquid sector diversifiers; all OI >= $3.9M, tight impact spread).
STAT_ARB_V3_ULTRA_LIQ_PAIRS: tuple[tuple[str, str], ...] = (
    ("ADA", "AVAX"),
    ("BNB", "SOL"),
    ("ONDO", "LINK"),
    ("ETH", "LINK"),
    ("ETH", "AAVE"),
    ("AVAX", "SUI"),
    ("BTC", "BNB"),
    ("SUI", "NEAR"),
    ("ETH", "SOL"),
    ("AVAX", "LINK"),
    ("ADA", "SUI"),
    ("AAVE", "ONDO"),
    ("SOL", "LINK"),
    ("ETH", "BTC"),
    ("BTC", "HYPE"),
    ("SOL", "AVAX"),
    ("ETH", "BNB"),
    ("BTC", "SOL"),
    ("ADA", "LTC"),
    ("AVAX", "NEAR"),
    ("ADA", "SOL"),
    ("TAO", "NEAR"),
    ("LTC", "XRP"),
    ("XRP", "ADA"),
    # Liquid sector diversifiers (OOS PF >= 1.69, OI >= $3.9M)
    ("DOGE", "kPEPE"),
    ("ONDO", "ENA"),
    ("ADA", "XLM"),
    ("LINK", "UNI"),
    ("AVAX", "DOT"),
)


STAT_ARB_V3_BLACKLISTED_PAIRS: tuple[str, ...] = (
    "TON/SUI",
    "AAVE/MKR",
    "DYDX/ARB",
    "PENDLE/ENA",
    "HYPE/SOL",
    "HYPE/ETH",
    "SOL/SUI",
    "AAVE/CRV",
    "LTC/BCH",
    "INJ/TIA",
    "WLD/FET",
)


COIN_CLUSTERS: dict[str, str] = {
    "BTC": "majors_l1",
    "ETH": "majors_l1",
    "SOL": "majors_l1",
    "BNB": "majors_l1",
    "HYPE": "majors_l1",
    "ARB": "l2_perp",
    "OP": "l2_perp",
    "DYDX": "l2_perp",
    "STRK": "l2_perp",
    "ZK": "l2_perp",
    "SUI": "alt_l1",
    "SEI": "alt_l1",
    "TON": "alt_l1",
    "AVAX": "alt_l1",
    "DOT": "alt_l1",
    "NEAR": "alt_l1",
    "APT": "alt_l1",
    "INJ": "cosmos_l1",
    "TIA": "cosmos_l1",
    "AAVE": "defi",
    "UNI": "defi",
    "LINK": "defi",
    "ONDO": "defi",
    "PENDLE": "defi",
    "ENA": "synthetic_usd",
    "MKR": "defi",
    "CRV": "defi",
    "TAO": "ai_compute",
    "RENDER": "ai_compute",
    "FET": "ai_compute",
    "WLD": "ai_compute",
    "DOGE": "memes",
    "WIF": "memes",
    "kPEPE": "memes",
    "kBONK": "memes",
    "FARTCOIN": "memes",
    "LTC": "pow_legacy",
    "BCH": "pow_legacy",
    "ADA": "payments_pow",
    "XRP": "payments_pow",
    "XLM": "payments_pow",
    # HIP-3 Growth Mode sectors (semiconductors, indices, commodities)
    "NVDA": "hip3_semis",
    "AVGO": "hip3_semis",
    "MRVL": "hip3_semis",
    "LRCX": "hip3_semis",
    "INTC": "hip3_semis",
    "XYZ100": "hip3_indices",
    "SP500": "hip3_indices",
    "GOLD": "hip3_commodities",
    "SILVER": "hip3_commodities",
}


def pair_cluster(coin_a: str, coin_b: str) -> str:
    """Return canonical sector cluster label for a Stat-Arb pair."""
    a_up = str(coin_a or "").strip()
    b_up = str(coin_b or "").strip()
    a_base = a_up.split(":", 1)[-1]
    b_base = b_up.split(":", 1)[-1]
    ca = COIN_CLUSTERS.get(a_up, COIN_CLUSTERS.get(a_base, COIN_CLUSTERS.get(a_base.upper(), f"other:{a_base.upper()}")))
    cb = COIN_CLUSTERS.get(b_up, COIN_CLUSTERS.get(b_base, COIN_CLUSTERS.get(b_base.upper(), f"other:{b_base.upper()}")))
    if ca == cb:
        return ca
    return f"{min(ca, cb)}+{max(ca, cb)}"


@dataclass(frozen=True, slots=True)
class StatArbPaperConfig:
    starting_capital_usd: float = 100_000.0
    slot_notional_usd: float = 10_000.0
    slot_equity_frac: float = 0.0  # > 0 sizes each leg notional as cur_eq * slot_equity_frac
    per_leg_leverage: float = 2.0
    max_slots: int = 6
    max_pairs_per_cluster: int = 2  # Cap concurrent pairs in the same sector cluster (0 disables)
    max_pairs_per_coin: int = 2  # Cap concurrent pairs sharing the same underlying coin (0 disables)
    lookback_bars: int = 60
    entry_z: float = 2.0
    max_entry_z: float = 0.0  # Optional upper z-score cap (0 disables) to skip runaway trends near stop_z
    exit_z: float = 0.10
    stop_z: float = 3.1
    min_stop_z_distance: float = 0.0  # > 0 (e.g. 1.8 in prod) floors effective_stop_z at max(stop_z, |entry_z| + min_stop_z_distance)
    stop_cooldown_hours: float = 0.0  # > 0 blocks re-entering a pair for N hours after a stop_z exit
    min_half_life_hours: float = 0.0  # > 0 requires OU AR(1) half-life >= min hours
    max_half_life_hours: float = 0.0  # > 0 requires mean-reverting slope (beta < 0) and half-life <= max hours
    use_beta_neutral_sizing: bool = False  # Kalman hedge ratio beta in [0.5, 2.0] for spread & leg sizing
    enable_stationarity_filter: bool = False  # Require simultaneous (adf_tstat <= max_adf_tstat and reversion_prob >= stationarity_min_reversion_prob)
    max_adf_tstat: float = -2.86
    max_hurst: float = 0.45
    stationarity_min_reversion_prob: float = 0.58
    accrue_funding: bool = True  # Accrue hourly HL perp funding on both pair legs when quotes are available
    max_funding_drag_share: float = 0.0  # > 0 skips entries if negative net funding over half-life eats > share of expected edge
    max_adverse_funding_apr_pct: float = 0.0  # > 0 skips entries if annualized net funding drag > N% APR
    require_non_negative_funding: bool = False  # Reject entries whose expected net perp funding APR is < 0%
    time_stop_half_life_mult: float = 0.0  # > 0 exits when hours_held > mult * entry_half_life_hours
    enable_adaptive_hl_exit: bool = False  # Linearly widen exit_z after adaptive_hl_decay_start_mult * entry_hl
    adaptive_hl_decay_start_mult: float = 1.5
    adaptive_hl_max_exit_z: float = 0.40
    max_hold_hours: float = 168.0
    one_way_cost_bps: float = 1.5
    min_cash_buffer_share: float = 0.20
    max_tick_nav_jump_pct: float = 6.0
    # F4: Centralized Treasury / Tier-0 Lending auto-sweep
    enable_treasury_auto_sweep: bool = True
    treasury_margin_buffer_share: float = 0.10
    idle_cash_lending_apr_pct: float | None = None  # None = resolve live via autopilot.reserve_yield.resolve_live_reserve_benchmark_apr (fallback 5.5%)
    # F12: ALO Maker execution, cointegration/vol-jump exit, vol-scaled sizing, TP cost gate
    use_alo_maker: bool = True
    alo_urgency: float = 0.5
    maker_fee_bps: float = 1.5
    min_alo_cost_bps: float = 0.5
    enable_cointegration_break_exit: bool = True
    exit_max_adf_tstat: float = -2.0
    exit_max_hurst: float = 0.55
    enable_vol_jump_exit: bool = True
    vol_jump_short_window: int = 6
    vol_jump_exit_mult: float = 2.5
    enable_vol_scaled_sizing: bool = True
    target_spread_vol: float = 0.015
    min_vol_scale: float = 0.35
    max_vol_scale: float = 1.0
    max_effective_vol_scale: float = 1.25  # Hard ceiling on effective vol-parity multiplier even when callers pass higher max_vol_scale (<= 0 disables)
    max_pair_gross_equity_frac: float = 0.25  # Cap single-pair gross notional (2 * leg_notional) to <= 25% of sleeve equity (<= 0 disables)
    max_single_pair_equity_share: float | None = None  # Optional explicit per-leg equity share cap (None derives from max_pair_gross_equity_frac)
    enable_vol_parity_sizing: bool = False  # Normalize slot notional inversely to 14d realized spread vol across universe
    vol_parity_lookback_bars: int = 336  # 14d hourly realized spread volatility window
    enable_breakout_divergence_filter: bool = False  # Skip fading violent directional momentum/liquidation breakouts
    breakout_window_bars: int = 6
    max_leg_breakout_z: float = 2.3  # Strictly below stop_z (3.1) so entries do not fade accelerating breakouts
    require_z_hook_confirmation: bool = False  # Require |z_t| - |z_{t-1}| <= max_entry_z_accel (same sign) before opening
    max_entry_z_accel: float = 0.0  # 0.0 = strict z-hook reversal/stall (|z_t| <= |z_{t-1}|)
    hook_confirmed_max_entry_z: float = 0.0  # > max_entry_z allows z-hook-confirmed entries up to this |z| at scaled size
    hook_extended_slot_scale: float = 0.65  # Slot notional multiplier for z-hook-confirmed entries above max_entry_z
    partial_entry_on_unconfirmed_z_hook_fraction: float = 0.0  # > 0 (e.g. 0.40 in CLI) allows controlled partial probe entry when |z| >= partial_entry_min_abs_z is blocked solely by z_hook_unconfirmed
    partial_entry_min_abs_z: float = 2.5  # Min |z| threshold for partial probe entry on unconfirmed z-hook
    min_tp_cost_mult: float = 2.0
    blacklisted_pairs: tuple[str, ...] = ()
    extra_pairs: tuple[tuple[str, str], ...] = ()
    max_loss_bps: float = 0.0
    max_loss_spread_vol_mult: float = 0.0  # > 0 scales MAE stop-loss by entry_spread_vol * 1e4 (capped by max_loss_vol_cap_bps)
    max_loss_vol_cap_bps: float = 350.0  # Hard safety cap (bps) for vol-adaptive MAE stop-loss
    cap_trim_hysteresis_frac: float = 0.02  # 2% hysteresis buffer above equity cap before partial cap_trim fires
    cap_trim_min_notional_usd: float = 250.0  # Skip dust partial trims (< $250/leg) unless breach exceeds 5% of ceiling
    min_take_profit_roe_bps: float = 0.0
    max_drift_divergence_ann_pct: float = 0.0  # > 0 rejects pairs with |ann_drift_a - ann_drift_b| > threshold (%)
    enable_vol_normalized_drift_filter: bool = False  # When True, use vol-normalized drift t-stat (|cum_diff| / (bar_sd * sqrt(T))) instead of flat ann %
    max_drift_divergence_z: float = 1.5  # Max vol-normalized drift divergence t-stat when enable_vol_normalized_drift_filter=True
    # Lever 6: MFE partial TP + breakeven trailing stop, target_risk_usd / sigma_spread_24h, HIP-3 Growth Mode pairs
    enable_mfe_partial_tp: bool = True
    mfe_partial_tp_bps: float = 75.0
    mfe_partial_retrace_frac: float = 0.50
    mfe_partial_retrace_min_pnl_bps: float = 25.0  # Require net_pnl_bps >= threshold before z-retrace partial TP fires
    mfe_partial_realize_frac: float = 0.50
    mfe_breakeven_stop_bps: float = 10.0
    mfe_trailing_stop_vol_mult: float = 0.0  # > 0 dynamically ratchets post-partial-TP trailing stop to max(be, mfe - mult * sigma_24h_bps)
    target_risk_usd: float = 0.0  # > 0 sizes pair leg notional as target_risk_usd / sigma_spread_24h (clamped)
    min_slot_notional_usd: float = 0.0  # Optional lower clip for vol-parity notional (<= 0 uses min_vol_scale * base)
    max_slot_notional_usd: float = 0.0  # Optional upper clip for vol-parity notional (<= 0 uses max_vol_scale * base)
    enable_hip3_growth_pairs: bool = False  # Include HIP3_GROWTH_PAIRS (0.30 bps maker, off-hours guarded)
    hip3_growth_maker_fee_bps: float = HIP3_GROWTH_MAKER_FEE_BPS
    respect_hip3_off_hours: bool = True
    enable_realistic_alo_slippage: bool = False  # Enforce 4.0 bps RT HL ALO floor + capped passive ALO maker slippage
    realistic_hl_min_alo_cost_bps: float = 1.0  # 1.0 bps/leg/side (= 4.0 bps RT) for standard HL pairs
    alo_maker_slippage_fraction: float = 0.25  # Passive ALO adverse-selection/queue-reprice fraction of raw L2 book-walk slippage
    alo_maker_max_slippage_bps: float = 2.5  # Cap passive ALO maker slippage per leg one-way (bps)
    # Wave-2 Stat-Arb V3: Ultra-liquid universe, MeanReversionProbabilityModel overlay + confidence sizer,
    # positive-carry asymmetric exit, and live pre-trade liquidity floor (opt-in defaults for backward test compat)
    use_v3_ultra_liq_universe: bool = False  # Use STAT_ARB_V3_ULTRA_LIQ_PAIRS when default pairs passed
    enable_reversion_prob_model: bool = False  # Pure-NumPy B2 L2-LogReg overlay gate + 0.65x-1.35x confidence sizer
    reversion_prob_min_threshold: float = 0.4784  # IS-calibrated q30 trap filter threshold
    reversion_prob_hi_threshold: float = 0.5588  # IS-calibrated q85 full confidence threshold
    reversion_prob_min_scale: float = 0.65  # Confidence sizer lower bound at q30
    reversion_prob_max_scale: float = 1.35  # Confidence sizer upper bound at q85
    pos_funding_apr_thresh: float = 0.0  # > 0 (e.g. 15.0) shifts exit_z to pos_funding_exit_z when carrying rich positive funding
    pos_funding_exit_z: float = -0.15  # Let positive-carry spreads overshoot past 0 before voluntary TP
    min_pair_oi_usd: float = 0.0  # > 0 (e.g. 3_500_000) rejects entries if min(OI_A, OI_B) < floor (when live quotes present)
    max_pair_impact_spread_bps: float = 0.0  # > 0 (e.g. 15.0) rejects entries if max(spread_A, spread_B) > cap
    stationarity_lookback_bars: int = 0  # > 0 (168 = 7d in prod) computes ADF & Hurst on longer window than z-score lookback_bars
    enable_vol_adaptive_entry_z: bool = False  # Scale entry_z by sqrt(btc_vol_regime) clamped to [vol_adaptive_entry_z_min, vol_adaptive_entry_z_max]
    vol_adaptive_entry_z_min: float = 1.9
    vol_adaptive_entry_z_max: float = 2.5

    @property
    def effective_max_leg_equity_share(self) -> float:
        """Return effective per-leg equity cap fraction (<= 0 disables)."""
        if self.max_single_pair_equity_share is not None:
            return max(0.0, float(self.max_single_pair_equity_share))
        gross_cap = max(0.0, float(self.max_pair_gross_equity_frac))
        return min(0.25, gross_cap) if gross_cap > 0.0 else 0.0

    @property
    def effective_max_pair_gross_equity_frac(self) -> float:
        """Return effective pair gross equity cap fraction (<= 0 disables)."""
        gross_cap = max(0.0, float(self.max_pair_gross_equity_frac))
        if self.max_single_pair_equity_share is not None:
            leg_cap = max(0.0, float(self.max_single_pair_equity_share))
            if gross_cap <= 0.0:
                return 2.0 * leg_cap
            return min(gross_cap, 2.0 * leg_cap)
        return gross_cap

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
