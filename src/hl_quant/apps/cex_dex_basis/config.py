"""Configuration for the cross-venue CEX vs Hyperliquid basis dislocation paper sleeve."""

from __future__ import annotations

from dataclasses import dataclass

STRATEGY_ID = "cex_dex_basis_paper"
HL_INFO_URL = "https://api.hyperliquid.xyz/info"
DEFAULT_CEX_VENUES: tuple[str, ...] = (
    "binance",
    "bybit",
    "okx",
    "gate",
    "bitget",
    "mexc",
    "kraken_futures",
    "deribit_usdc",
    "phemex",
)


@dataclass(frozen=True, slots=True)
class CexDexBasisConfig:
    """Risk-bounded configuration for pure cross-venue basis dislocation mean-reversion."""

    starting_capital_usd: float = 50_000.0
    max_slots: int = 8
    slot_notional_usd: float = 10_000.0
    per_leg_leverage: float = 3.0
    max_single_cex_venue_share: float = 0.35
    entry_basis_bps: float = 20.0
    exit_basis_bps: float = 4.0
    max_entry_basis_bps: float = 250.0
    stop_loss_widen_bps: float = 80.0
    max_hold_hours: float = 24.0
    min_hl_oi_usd: float = 5_000_000.0
    min_cex_vol_usd: float = 5_000_000.0
    round_trip_fee_bps: float = 5.0
    slippage_bps: float = 2.0
    max_dd_stop_pct: float = 5.0
    tier0_idle_apr_pct: float = 4.5
    min_tick_interval_ms: int = 300_000
    require_multi_venue_consensus: bool = True
    consensus_min_venues: int = 2
    min_consensus_basis_bps: float = 10.0
    max_venue_vs_median_bps: float = 25.0
    funding_alignment_horizon_hours: float = 8.0
    max_funding_boost_bps: float = 15.0
    min_aligned_funding_apr_pct: float = -150.0
    enabled_venues: tuple[str, ...] = DEFAULT_CEX_VENUES
    strategy_id: str = STRATEGY_ID
