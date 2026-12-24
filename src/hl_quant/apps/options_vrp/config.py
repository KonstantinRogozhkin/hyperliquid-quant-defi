"""Configuration for the short-dated options VRP paper sleeve (Xanthas model)."""

from __future__ import annotations

from dataclasses import dataclass

STRATEGY_ID = "options_vrp_paper"
HL_INFO_URL = "https://api.hyperliquid.xyz/info"
DERIBIT_BOOK_SUMMARY_URL = "https://www.deribit.com/api/v2/public/get_book_summary_by_currency"


@dataclass(frozen=True, slots=True)
class OptionsVrpConfig:
    """Risk-bounded configuration for delta-hedged short-dated winged Iron Condors."""

    starting_capital_usd: float = 50_000.0
    underlyings: tuple[str, ...] = ("BTC", "ETH")
    min_dte_days: float = 1.0
    max_dte_days: float = 7.0
    min_vrp_spread_vol_pts: float = 8.0
    min_iv_rv_ratio: float = 1.15
    enable_long_gamma: bool = True
    long_gamma_max_vrp_spread_vol_pts: float = -10.0
    long_gamma_max_iv_rv_ratio: float = 0.82
    long_gamma_max_premium_nav_share: float = 0.04
    enable_calendar_spread: bool = True
    calendar_back_min_dte_days: float = 14.0
    calendar_back_max_dte_days: float = 35.0
    calendar_min_term_spread_vol_pts: float = 12.0
    calendar_max_debit_nav_share: float = 0.04
    enable_skew_harvest: bool = True
    skew_min_rr25_vol_pts: float = 6.0
    skew_max_term_slope_vol_pts: float = 4.0
    skew_max_margin_nav_share: float = 0.15
    short_credit_tp_frac: float = 0.55
    short_credit_sl_mult: float = 2.0
    short_gamma_pin_dte_days: float = 0.50
    long_gamma_tp_frac: float = 0.60
    long_gamma_sl_frac: float = 0.40
    backwardation_block_vol_pts: float = 8.0
    max_bid_ask_spread_ratio: float = 0.25
    short_delta_target: float = 0.22
    wing_delta_target: float = 0.05
    # Worst case of all condors together, wing to wing. On the Deribit chain of Dec 24 2026 their short legs stand for
    # 1-3x NAV by expiry, and a 10% gap between two ticks costs the 5% DD stop (at the former 0.50: 16x and 31%).
    max_nav_margin_util: float = 0.08
    max_dd_stop_pct: float = 5.0
    delta_hedge_band_usd: float = 500.0
    option_fee_bps: float = 3.0
    option_fee_cap_frac: float = 0.125  # Deribit: neither fee ever exceeds 12.5% of the option's price
    option_delivery_fee_bps: float = 1.5
    perp_fee_bps: float = 1.5
    tier0_idle_apr_pct: float = 4.5
    min_open_interest: float = 5.0
    option_lots: tuple[tuple[str, float], ...] = (("BTC", 0.1), ("ETH", 1.0))  # Deribit ``min_trade_amount``
    min_tick_interval_ms: int = 300_000
    strategy_id: str = STRATEGY_ID
