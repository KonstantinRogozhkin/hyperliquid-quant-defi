"""Configuration for the HLP inventory flow and liquidation-wall magnet paper sleeve."""

from __future__ import annotations

from dataclasses import dataclass

STRATEGY_ID = "hlp_flow_liq_paper"
HL_INFO_URL = "https://api.hyperliquid.xyz/info"
DEFAULT_ONCHAIN_SNAPSHOT_PATH = "data/analytics/hl_onchain_events/latest_snapshot.json"
DEFAULT_HLP_HEDGE_SNAPSHOT_PATH = "data/analytics/hl_hlp_hedge/snapshot.json"


@dataclass(frozen=True, slots=True)
class HlpFlowLiqConfig:
    """Risk-bounded configuration for dollar-neutral HLP inventory + liq-wall alpha."""

    starting_capital_usd: float = 50_000.0
    target_gross_leverage: float = 1.6
    max_single_weight: float = 0.12
    min_day_vol_usd: float = 10_000_000.0
    min_oi_usd: float = 8_000_000.0
    rebalance_interval_hours: float = 1.0
    rebalance_deadband_weight: float = 0.03
    maker_fee_bps: float = 1.5
    slippage_bps: float = 2.0
    max_dd_stop_pct: float = 5.0
    tier0_idle_apr_pct: float = 4.5
    max_onchain_age_ms: int = 2 * 3_600_000
    max_hlp_hedge_age_ms: int = 8 * 3_600_000
    min_tick_interval_ms: int = 300_000
    h5_weight: float = 0.65
    h2_weight: float = 0.35
    h6_stress_penalty: float = 0.5
    min_signal_abs: float = 0.05
    max_wall_distance_pct: float = 8.0
    strategy_id: str = STRATEGY_ID
