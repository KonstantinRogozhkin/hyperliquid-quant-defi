"""Configuration for the Hyperliquid positioning crowding-fade paper sleeve."""

from __future__ import annotations

from dataclasses import dataclass

STRATEGY_ID = "crowding_fade_paper"
HL_INFO_URL = "https://api.hyperliquid.xyz/info"


@dataclass(frozen=True, slots=True)
class CrowdingFadeConfig:
    """Risk-bounded configuration for dollar-neutral positioning crowding tail fade."""

    starting_capital_usd: float = 50_000.0
    universe_size: int = 40
    min_day_vol_usd: float = 10_000_000.0
    min_oi_usd: float = 8_000_000.0
    target_gross_leverage: float = 1.0
    max_single_weight: float = 0.08
    min_side_legs: int = 5
    max_side_legs: int = 8
    long_crash_guard_ret_24h: float = -0.12
    short_squeeze_guard_ret_24h: float = 0.20
    short_squeeze_override_funding_apr: float = 80.0
    entry_z_threshold: float = 0.75
    rebalance_interval_hours: float = 4.0
    rebalance_deadband_weight: float = 0.025
    max_book_net_weight: float = 0.01  # net the deadband may leave in the dollar-neutral book
    maker_fee_bps: float = 1.5
    slippage_bps: float = 2.0
    max_dd_stop_pct: float = 6.0
    tier0_idle_apr_pct: float = 4.5
    oi_history_window: int = 24
    min_tick_interval_ms: int = 300_000
    strategy_id: str = STRATEGY_ID
