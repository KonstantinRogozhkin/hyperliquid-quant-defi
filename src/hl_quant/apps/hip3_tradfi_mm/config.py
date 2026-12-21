"""Configuration for the HIP-3 TradFi equity perps maker-only MM paper sleeve."""

from __future__ import annotations

from dataclasses import dataclass

STRATEGY_ID = "hip3_tradfi_mm_paper"
HL_INFO_URL = "https://api.hyperliquid.xyz/info"


@dataclass(frozen=True, slots=True)
class Hip3TradfiMmConfig:
    """Maker-only quoting parameters with NY equity session gating and microprice skew."""

    starting_capital_usd: float = 50_000.0
    allowed_dexes: tuple[str, ...] = ("xyz", "io", "para")
    target_edge_bps: float = 12.0
    maker_fee_bps: float = 0.30  # matches config/strategies/mm_hip3.yaml
    max_gross_leverage: float = 2.6
    max_single_symbol_weight: float = 0.25
    max_dd_stop_pct: float = 10.0
    us_offhours_spread_mult: float = 1.8
    adverse_selection_half_spread_mult: float = 0.45
    inventory_skew_bps: float = 6.0
    max_oracle_basis_bps: float = 35.0
    enable_uw_earnings_blackout: bool = True
    uw_earnings_days_before: int = 2
    uw_earnings_days_after: int = 1
    tier0_idle_apr_pct: float = 4.5
    max_symbols: int = 8
    min_tick_interval_ms: int = 300_000
    strategy_id: str = STRATEGY_ID
