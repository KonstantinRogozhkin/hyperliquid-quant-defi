"""Configuration for the HIP-3 equity/RWA sector-neutral relative-value paper sleeve."""

from __future__ import annotations

from dataclasses import dataclass

STRATEGY_ID = "hip3_equity_rv_paper"
HL_INFO_URL = "https://api.hyperliquid.xyz/info"

DEFAULT_CLUSTERS: dict[str, tuple[str, ...]] = {
    "semis": (
        "xyz:NVDA",
        "xyz:MU",
        "xyz:SKHX",
        "xyz:SNDK",
        "xyz:DRAM",
        "xyz:SMSN",
        "xyz:INTC",
        "xyz:AMD",
        "xyz:AVGO",
    ),
    "tech": (
        "xyz:AAPL",
        "xyz:GOOGL",
        "xyz:META",
        "xyz:TSLA",
        "xyz:XYZ100",
        "xyz:PLTR",
        "xyz:NBIS",
    ),
    "indices": (
        "xyz:SP500",
        "xyz:XYZ100",
        "xyz:EWY",
    ),
    "commodities": (
        "xyz:GOLD",
        "xyz:SILVER",
        "xyz:BRENTOIL",
        "xyz:NATGAS",
    ),
    "crypto_proxy": (
        "xyz:CRCL",
        "xyz:COIN",
        "xyz:MSTR",
    ),
}


@dataclass(frozen=True, slots=True)
class Hip3EquityRvConfig:
    """Risk-bounded configuration for dollar- and sector-neutral HIP-3 equity/RWA dispersion."""

    starting_capital_usd: float = 50_000.0
    target_gross_leverage: float = 2.1
    max_single_weight: float = 0.15
    min_day_vol_usd: float = 1_000_000.0
    min_cluster_active_symbols: int = 3
    rebalance_interval_hours: float = 6.0
    rebalance_deadband_weight: float = 0.04
    max_book_net_weight: float = 0.01  # net the deadband may leave in the dollar-neutral book
    maker_fee_bps: float = 0.30
    slippage_bps: float = 2.5
    max_dd_stop_pct: float = 6.0
    earnings_max_1h_ret_pct: float = 8.0
    earnings_max_24h_ret_pct: float = 15.0
    enable_uw_earnings_blackout: bool = True
    uw_earnings_days_before: int = 2
    uw_earnings_days_after: int = 1
    tier0_idle_apr_pct: float = 4.5
    min_tick_interval_ms: int = 300_000
    strategy_id: str = STRATEGY_ID
