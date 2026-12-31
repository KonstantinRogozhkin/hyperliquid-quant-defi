"""Audited Counter-NMR Hedge System (single source of truth for backtest, advisor & paper ledger)."""

from hl_quant.apps.nmr_hedge.backtest import (
    BacktestResult,
    compute_live_target_positions,
    compute_window_pnl,
    run_backtest,
)
from hl_quant.apps.nmr_hedge.config import (
    ALL_ASSETS,
    BYBIT_RISK_SPECS,
    HL_RISK_SPECS,
    MAJOR_ASSETS,
    NmrHedgeConfig,
    VenueRiskSpec,
    default_nmr_hedge_cache_dir,
    risk_specs_for_venue,
)
from hl_quant.apps.nmr_hedge.data import (
    MarketPanel,
    fetch_binance_multiyear_panel,
    fetch_bybit_multiyear_panel,
    fetch_live_bybit_panel,
    fetch_live_bybit_tickers,
)
from hl_quant.apps.nmr_hedge.margin import (
    BarStepResult,
    VenueAccountState,
    estimate_short_liquidation_price,
    mark_venue_bar_4h,
    max_safe_short_qty,
    rebalance_venue_bar_4h,
    round_qty_step,
    step_venue_bar_4h,
)
from hl_quant.apps.nmr_hedge.paper_ledger import (
    detect_paper_alerts,
    format_nmr_hedge_alert_html,
    load_paper_status,
    run_paper_tick,
)
from hl_quant.apps.nmr_hedge.signals import (
    SignalDecision,
    compute_target_positions_from_row,
    prepare_indicators_4h,
)

__all__ = [
    "ALL_ASSETS",
    "BYBIT_RISK_SPECS",
    "HL_RISK_SPECS",
    "MAJOR_ASSETS",
    "BacktestResult",
    "BarStepResult",
    "MarketPanel",
    "NmrHedgeConfig",
    "SignalDecision",
    "VenueAccountState",
    "VenueRiskSpec",
    "compute_live_target_positions",
    "compute_target_positions_from_row",
    "compute_window_pnl",
    "default_nmr_hedge_cache_dir",
    "detect_paper_alerts",
    "estimate_short_liquidation_price",
    "fetch_binance_multiyear_panel",
    "fetch_bybit_multiyear_panel",
    "fetch_live_bybit_panel",
    "fetch_live_bybit_tickers",
    "format_nmr_hedge_alert_html",
    "load_paper_status",
    "mark_venue_bar_4h",
    "max_safe_short_qty",
    "prepare_indicators_4h",
    "rebalance_venue_bar_4h",
    "risk_specs_for_venue",
    "round_qty_step",
    "run_backtest",
    "run_paper_tick",
    "step_venue_bar_4h",
]
