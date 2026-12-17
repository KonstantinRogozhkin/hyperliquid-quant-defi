"""Institutional Analytics & Risk Engine modeled on Neutral Trade's `/analytics` standard.

Computes unified, auditable quantitative analytics directly from persisted atomic paper/live
artifacts under ``HL_DATA_ROOT`` (100% local read-only, zero blocking network calls):
- **Strategy vs Buy-&-Hold Leaderboard:** 7D / 30D / YTD / All-Time Gross & Net (HWM) returns
  and APY (never annualizing negative returns), trailing 90D Sharpe & Sortino, Max Drawdown,
  Drawdown Recovery days, Positive Days %, Longest Win/Loss Streaks, and NAV Share Price.
- **Lower-Triangular Pearson Correlation Matrix (ρ):** pairwise daily log-return correlations.
- **OLS Market Exposure Regression:** ``β``, ``R²``, ``α (ann.)``, and daily scatter points
  against live benchmarks (``BTC``, ``ETH``, ``HYPE``).
- **Monthly Historical Returns Matrix:** Year × Month grid (Gross & Net).
- **Consolidated Live Risk & Exposure Telemetry:** Current / 30D Avg / 30D Max Leverage,
  Venue Concentration, Market-Cap / Asset Tier breakdown, and Bounded NAV Guard audit.

This module is the stable public entrypoint (a backward-compatible re-export facade). The
implementation lives in ``hl_quant.analytics``:

- ``_shared``: ``STRATEGY_NAMES``, experimental ids, APY/Sharpe minimums, ``_read_json``,
  ``is_dry_run_audit_rec``;
- ``performance``: returns / drawdown / streak math, ``compute_series_performance``,
  ``compute_monthly_returns``, correlation (plain and shrunk) and OLS market exposure;
- ``sources``: benchmark daily closes and the live testnet ALO series;
- ``lookthrough``: tier / venue taxonomy, Autopilot look-through, ``extract_sleeve_cash_and_sweep``;
- ``exposure``: ``build_consolidated_risk_exposure``;
- ``readiness``: ``compute_strategy_readiness_and_capacity``;
- ``sleeve_rows``: per-row idle cash, P&L bridge and neutrality audits;
- ``desk_payload``: ``build_desk_analytics_payload`` (``/api/v1/analytics``).

Output is frozen by ``tests/invariants/test_analytics_golden.py``.

Note: names below are re-exported bindings. ``monkeypatch.setattr`` on this module changes what
callers that look names up on it see (``ar.build_desk_analytics_payload``,
``ar._read_parquet_cached`` in ``hl_strategy_updates``, the Autopilot), not what the implementation
modules call; to change that, patch the owning ``hl_quant.analytics`` submodule instead.
"""

from __future__ import annotations

from hl_quant.common.io import (
    dict_or_empty as dict_or_empty,
)
from hl_quant.common.parquet import (
    read_parquet_cached as _read_parquet_cached,
)
from hl_quant.common.num import (
    as_float as _f,
)
from hl_quant.domain.share_history import (
    FUND_MGMT_FEE_PCT as FUND_MGMT_FEE_PCT,
    FUND_PERF_FEE_PCT as FUND_PERF_FEE_PCT,
    TRADING_DAYS_PER_YEAR as TRADING_DAYS_PER_YEAR,
    _inception_anchor_date_str as _inception_anchor_date_str,
    _period_key as _period_key,
    _quarter_key as _quarter_key,
    _to_utc_dt as _to_utc_dt,
    calculate_share_history as calculate_share_history,
    simulate_hwm_net_series as simulate_hwm_net_series,
    simulate_net_series_from_inception as simulate_net_series_from_inception,
)
from hl_quant.domain.sleeve_pnl import (
    IO_READ_ENGINES as IO_READ_ENGINES,
    read_sleeve_pnl as read_sleeve_pnl,
    sleeve_cost_magnitude_usd as sleeve_cost_magnitude_usd,
)
from hl_quant.domain.strategy_registry import (
    PAPER_SLEEVE_ENGINES as PAPER_SLEEVE_ENGINES,
    analytics_artifact_dirs as analytics_artifact_dirs,
    engine_of as engine_of,
    experimental_analytics_ids as experimental_analytics_ids,
    strategy_display_names as strategy_display_names,
)
from hl_quant.common.portfolio_store import (
    portfolio_store as portfolio_store,
)
from hl_quant.analytics._shared import (
    MS_PER_DAY as MS_PER_DAY,
    MIN_APY_DAYS as MIN_APY_DAYS,
    MIN_SHARPE_DAYS as MIN_SHARPE_DAYS,
    STRATEGY_NAMES as STRATEGY_NAMES,
    EXPERIMENTAL_ANALYTICS_IDS as EXPERIMENTAL_ANALYTICS_IDS,
    _read_json as _read_json,
    is_dry_run_audit_rec as is_dry_run_audit_rec,
    _effective_experimental_analytics_ids as _effective_experimental_analytics_ids,
)
from hl_quant.analytics.performance import (
    _clean_zero as _clean_zero,
    _annualize_return_pct as _annualize_return_pct,
    _window_return as _window_return,
    _daily_close_series as _daily_close_series,
    _daily_closes as _daily_closes,
    _consecutive_day_step_mask as _consecutive_day_step_mask,
    _consecutive_daily_returns as _consecutive_daily_returns,
    _consecutive_ordinal_log_returns as _consecutive_ordinal_log_returns,
    _consecutive_daily_log_returns as _consecutive_daily_log_returns,
    _consecutive_daily_simple_returns as _consecutive_daily_simple_returns,
    _compute_drawdown_stats as _compute_drawdown_stats,
    _current_drawdown_pct as _current_drawdown_pct,
    _compute_streaks as _compute_streaks,
    compute_series_performance as compute_series_performance,
    compute_monthly_returns as compute_monthly_returns,
    MIN_STAT_OVERLAP_DAYS as MIN_STAT_OVERLAP_DAYS,
    compute_correlation_matrix as compute_correlation_matrix,
    compute_shrunk_correlation_matrix as compute_shrunk_correlation_matrix,
    compute_ols_market_exposure as compute_ols_market_exposure,
    _with_inception_anchor as _with_inception_anchor,
)
from hl_quant.analytics.sources import (
    _live_cta_benchmark_price as _live_cta_benchmark_price,
    _load_benchmarks as _load_benchmarks,
    _load_testnet_live_series as _load_testnet_live_series,
)
from hl_quant.analytics.lookthrough import (
    TIER_HLP as TIER_HLP,
    TIER_LENDING as TIER_LENDING,
    TIER_CASH as TIER_CASH,
    TIER_GOLD as TIER_GOLD,
    TIER_CTA_CRYPTO as TIER_CTA_CRYPTO,
    _CANONICAL_TIER as _CANONICAL_TIER,
    _GOLD_COINS as _GOLD_COINS,
    canonical_tier as canonical_tier,
    _SLEEVE_TIER_LABEL as _SLEEVE_TIER_LABEL,
    VENUE_HLP as VENUE_HLP,
    VENUE_LENDING as VENUE_LENDING,
    _CANONICAL_VENUE as _CANONICAL_VENUE,
    _SLEEVE_VENUE_LABEL as _SLEEVE_VENUE_LABEL,
    canonical_venue as canonical_venue,
    _cxd_locked_margin as _cxd_locked_margin,
    _boros_locked_margin as _boros_locked_margin,
    _micro_alpha_locked_margin as _micro_alpha_locked_margin,
    _autopilot_look_through_venues as _autopilot_look_through_venues,
    _autopilot_look_through_tiers as _autopilot_look_through_tiers,
    metamodel_position_gross as metamodel_position_gross,
    extract_sleeve_cash_and_sweep as extract_sleeve_cash_and_sweep,
)
from hl_quant.analytics.exposure import (
    _leverage_history_stats as _leverage_history_stats,
    _cross_dex_pair_gross as _cross_dex_pair_gross,
    _hip3_pair_gross as _hip3_pair_gross,
    _cross_dex_hl_sign as _cross_dex_hl_sign,
    build_consolidated_risk_exposure as build_consolidated_risk_exposure,
)
from hl_quant.analytics.readiness import (
    _clamp_0_100 as _clamp_0_100,
    _linear_score as _linear_score,
    _estimate_strategy_capacity as _estimate_strategy_capacity,
    compute_strategy_readiness_and_capacity as compute_strategy_readiness_and_capacity,
    _uses_xsec_engine as _uses_xsec_engine,
)
from hl_quant.analytics.sleeve_rows import (
    _compute_row_idle_cash_and_capital_eff as _compute_row_idle_cash_and_capital_eff,
    _compute_row_pnl_bridge as _compute_row_pnl_bridge,
    _compute_row_neutrality_audit as _compute_row_neutrality_audit,
)
from hl_quant.analytics.desk_payload import (
    _compute_metrics_by_window as _compute_metrics_by_window,
    _slice_and_rebase_curve as _slice_and_rebase_curve,
    build_desk_analytics_payload as build_desk_analytics_payload,
)

__all__ = [
    "MS_PER_DAY",
    "MIN_APY_DAYS",
    "MIN_SHARPE_DAYS",
    "STRATEGY_NAMES",
    "EXPERIMENTAL_ANALYTICS_IDS",
    "_read_json",
    "_clean_zero",
    "_annualize_return_pct",
    "_window_return",
    "_daily_close_series",
    "_daily_closes",
    "_consecutive_day_step_mask",
    "_consecutive_daily_returns",
    "_consecutive_ordinal_log_returns",
    "_consecutive_daily_log_returns",
    "_consecutive_daily_simple_returns",
    "_compute_drawdown_stats",
    "_current_drawdown_pct",
    "_compute_streaks",
    "compute_series_performance",
    "compute_monthly_returns",
    "MIN_STAT_OVERLAP_DAYS",
    "compute_correlation_matrix",
    "compute_shrunk_correlation_matrix",
    "compute_ols_market_exposure",
    "_live_cta_benchmark_price",
    "_load_benchmarks",
    "TIER_HLP",
    "TIER_LENDING",
    "TIER_CASH",
    "TIER_GOLD",
    "TIER_CTA_CRYPTO",
    "_CANONICAL_TIER",
    "_GOLD_COINS",
    "canonical_tier",
    "_SLEEVE_TIER_LABEL",
    "VENUE_HLP",
    "VENUE_LENDING",
    "_CANONICAL_VENUE",
    "_SLEEVE_VENUE_LABEL",
    "canonical_venue",
    "_cxd_locked_margin",
    "_boros_locked_margin",
    "_micro_alpha_locked_margin",
    "_autopilot_look_through_venues",
    "_autopilot_look_through_tiers",
    "metamodel_position_gross",
    "_leverage_history_stats",
    "_cross_dex_pair_gross",
    "_hip3_pair_gross",
    "_cross_dex_hl_sign",
    "build_consolidated_risk_exposure",
    "_with_inception_anchor",
    "is_dry_run_audit_rec",
    "_load_testnet_live_series",
    "_clamp_0_100",
    "_linear_score",
    "_estimate_strategy_capacity",
    "compute_strategy_readiness_and_capacity",
    "_effective_experimental_analytics_ids",
    "extract_sleeve_cash_and_sweep",
    "_compute_row_idle_cash_and_capital_eff",
    "_uses_xsec_engine",
    "_compute_row_pnl_bridge",
    "_compute_row_neutrality_audit",
    "_compute_metrics_by_window",
    "_slice_and_rebase_curve",
    "build_desk_analytics_payload",
    "dict_or_empty",
    "_read_parquet_cached",
    "_f",
    "FUND_MGMT_FEE_PCT",
    "FUND_PERF_FEE_PCT",
    "TRADING_DAYS_PER_YEAR",
    "_inception_anchor_date_str",
    "_period_key",
    "_quarter_key",
    "_to_utc_dt",
    "calculate_share_history",
    "simulate_hwm_net_series",
    "simulate_net_series_from_inception",
    "IO_READ_ENGINES",
    "read_sleeve_pnl",
    "sleeve_cost_magnitude_usd",
    "PAPER_SLEEVE_ENGINES",
    "analytics_artifact_dirs",
    "engine_of",
    "experimental_analytics_ids",
    "strategy_display_names",
    "portfolio_store",
]
