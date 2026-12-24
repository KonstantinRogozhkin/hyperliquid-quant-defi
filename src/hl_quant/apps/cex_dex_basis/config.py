"""Configuration for the cross-venue CEX vs Hyperliquid basis dislocation paper sleeve."""

from __future__ import annotations

from dataclasses import dataclass

from hl_quant.alpha.carry.cex_dex.models import CexDexPaperConfig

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

# One tariff table for both CEX sleeves.
_TARIFFS = CexDexPaperConfig()


@dataclass(frozen=True, slots=True)
class CexDexBasisConfig:
    """Risk-bounded configuration for pure cross-venue basis dislocation mean-reversion."""

    starting_capital_usd: float = 50_000.0
    # A pair locks $10,667 and the engine stops at 85% of equity: 4 pairs fit from $50,196 up, 3 below it.
    max_slots: int = 4
    slot_notional_usd: float = 16_000.0
    per_leg_leverage: float = 3.0
    max_single_cex_venue_share: float = 0.35
    entry_basis_bps: float = 15.0
    exit_basis_bps: float = 4.0
    max_entry_basis_bps: float = 250.0
    stop_loss_widen_bps: float = 80.0
    max_hold_hours: float = 72.0
    base_max_hold_hours: float = 24.0
    carry_extend_min_apr_pct: float = 18.0
    min_hl_oi_usd: float = 5_000_000.0
    min_cex_vol_usd: float = 5_000_000.0
    # None: Hyperliquid maker plus CEX taker at the venue's base tariff. The sleeve enters at the mark and
    # reads no order book, so it cannot claim that both legs rest until they are filled.
    round_trip_fee_bps: float | None = None
    slippage_bps: float = 2.0
    max_dd_stop_pct: float = 5.0
    tier0_idle_apr_pct: float = 4.5
    min_tick_interval_ms: int = 300_000
    use_fx_normalized_basis: bool = True
    fx_bias_min_coins: int = 6
    min_persist_ticks: int = 2
    persist_ratio: float = 0.75
    require_multi_venue_consensus: bool = True
    consensus_min_venues: int = 2
    min_consensus_basis_bps: float = 10.0
    max_venue_vs_median_bps: float = 25.0
    funding_alignment_horizon_hours: float = 8.0
    max_funding_boost_bps: float = 15.0
    min_aligned_funding_apr_pct: float = 15.0
    enabled_venues: tuple[str, ...] = DEFAULT_CEX_VENUES
    strategy_id: str = STRATEGY_ID

    def round_trip_cost_bps(self, venue: str) -> float:
        """All-in cost of opening and closing one pair, in bps of one leg's notional."""
        fee = self.round_trip_fee_bps
        if fee is None:
            fee = 2.0 * (_TARIFFS.hl_maker_fee_bps + _TARIFFS.cex_taker_fee_bps_for(venue))
        return float(fee) + self.slippage_bps
