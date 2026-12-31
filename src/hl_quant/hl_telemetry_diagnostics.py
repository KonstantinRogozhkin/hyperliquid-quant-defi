"""Read-only Telemetry Diagnostics, P&L Attribution & Stress-Testing Helpers.

Powers the 4 diagnostic JSON endpoints (``/api/v1/trades``, ``/api/v1/diagnostics/gates``,
``/api/v1/autopilot/attribution``, ``/api/v1/risk/stress``) and supplies low-cardinality
aggregates to ``hl_quant.metrics.render_prometheus_metrics``.

This module is the stable public entrypoint (a backward-compatible re-export facade). The
implementation lives in ``hl_quant.diagnostics.telemetry``:

- ``_shared``: canonical folders/aliases and reason vocabularies, coercion/time helpers,
  ``normalize_*_reason`` and ``make_trade_id``;
- ``recording``: write path used by sleeve processes (gate counters, trade timeline snapshots,
  closed-trade finalisation, ``stamp_strategy_tick_artifacts``, MAE/MFE excursions);
- ``trade_extraction``: per-strategy trade extraction (``_extract_strategy_trades``);
- ``trades``: ``build_trades_payload`` and ``build_trade_timeline_payload``;
- ``gates``: ``build_gates_diagnostics_payload`` (parts in ``gate_report``, reason classes in ``gate_rules``);
- ``lookthrough``: look-through exposure, venue and sleeve helpers;
- ``attribution``: ``build_autopilot_attribution_payload`` (``attribution_report``, ``legacy_attribution``);
- ``risk_stress``: ``build_risk_stress_payload``;
- ``metrics_bundle``: execution funnel / tracking error, excess ROE vs Tier-0 and
  ``build_metrics_diagnostics_bundle``;
- ``deploy_epochs``: ``compute_deploy_epoch_comparison``.

Payload output is frozen by ``tests/invariants/test_telemetry_diagnostics_golden.py``.

Note: names below are re-exported bindings. ``monkeypatch.setattr`` on this module does not
change what the implementation modules call; patch the owning ``hl_quant.diagnostics.telemetry``
submodule instead.
"""

from __future__ import annotations

from hl_quant.domain.strategy_registry import telemetry_sleeve_folders as telemetry_sleeve_folders
from hl_quant.analytics.lookthrough import extract_sleeve_cash_and_sweep as extract_sleeve_cash_and_sweep
from hl_quant.common.parquet import read_parquet_cached as _read_parquet_cached  # noqa: F401
from hl_quant.portfolio.cta_idle_cash import cta_idle_cash_and_swept_tier0 as _cta_idle_cash_and_swept_tier0  # noqa: F401
from hl_quant.hl_boros_fixed_funding import (
    DEFAULT_PERP_ROUND_TRIP_COST_BPS as DEFAULT_PERP_ROUND_TRIP_COST_BPS,
    compute_boros_ttm_lock_hurdle_apr as compute_boros_ttm_lock_hurdle_apr,
)
from hl_quant.hl_diagnostics_doctor import (
    _parse_utc_to_ms as _parse_utc_to_ms,
    build_doctor_diagnostics_payload as build_doctor_diagnostics_payload,
    build_mm_diagnostics_payload as build_mm_diagnostics_payload,
    canonical_strategy_id as canonical_strategy_id,
    compute_capital_efficiency as compute_capital_efficiency,
    extract_position_nominal_apr as extract_position_nominal_apr,
    extract_testnet_net_delta_pct as extract_testnet_net_delta_pct,
    resolve_deploy_epoch as resolve_deploy_epoch,
    resolve_tier0_benchmark_apr as resolve_tier0_benchmark_apr,
    resolve_window_cutoff_ms as resolve_window_cutoff_ms,
    strategy_mode as strategy_mode,
)
from hl_quant.hl_portfolio_dashboard import (
    normalize_autopilot_state as normalize_autopilot_state,
)
from hl_quant.diagnostics.telemetry._shared import (
    CANONICAL_EXIT_REASONS as CANONICAL_EXIT_REASONS,
    CANONICAL_GATE_REASONS as CANONICAL_GATE_REASONS,
    CANONICAL_REBALANCE_REASONS as CANONICAL_REBALANCE_REASONS, RISK_CUT_REASONS as RISK_CUT_REASONS,
    _STRATEGY_ALIASES as _STRATEGY_ALIASES,
    _STRATEGY_FOLDERS as _STRATEGY_FOLDERS,
    _clean_str as _clean_str,
    _f as _f,
    _first_opt_f as _first_opt_f,
    _fmt_utc as _fmt_utc,
    _fmt_utc_or_norm as _fmt_utc_or_norm,
    _normalize_gate_token as _normalize_gate_token,
    _opt_f as _opt_f,
    _read_json as _read_json,
    _row_ts_ms as _row_ts_ms,
    make_trade_id as make_trade_id,
    normalize_exit_reason as normalize_exit_reason,
    normalize_gate_reason as normalize_gate_reason,
    normalize_rebalance_reason as normalize_rebalance_reason,
)
from hl_quant.diagnostics.telemetry.recording import (
    _XSEC_STRATEGIES as _XSEC_STRATEGIES,
    _apply_partial_trims_to_snapshots as _apply_partial_trims_to_snapshots,
    _increment_gate_hourly_bucket as _increment_gate_hourly_bucket,
    _init_gate_bucket_coverage_marker as _init_gate_bucket_coverage_marker,
    _load_lifecycle_partial_trims as _load_lifecycle_partial_trims,
    append_trade_timeline_snapshot as append_trade_timeline_snapshot,
    finalize_closed_position_timeline as finalize_closed_position_timeline,
    persist_closed_trade_timeline as persist_closed_trade_timeline,
    record_gate_pass as record_gate_pass,
    record_gate_rejection as record_gate_rejection,
    stamp_strategy_tick_artifacts as stamp_strategy_tick_artifacts,
    update_position_excursion as update_position_excursion,
)
from hl_quant.diagnostics.telemetry.open_trade_rows import (
    _compute_min_payback_hours as _compute_min_payback_hours,
    _entry_payback_hours as _entry_payback_hours,
    _open_trade_rows as _open_trade_rows,
)
from hl_quant.diagnostics.telemetry.trade_extraction import (
    _TradeHistory as _TradeHistory,
    _HistoryEntry as _HistoryEntry,
    _MAX_HISTORY_ROWS as _MAX_HISTORY_ROWS,
    _HISTORY_LOCKS as _HISTORY_LOCKS,
    _HISTORIES as _HISTORIES,
    _load_trade_history as _load_trade_history,
    _build_trade_history as _build_trade_history,
    _disambiguate_trade_ids as _disambiguate_trade_ids,
    _diagnostic_trade_rows as _diagnostic_trade_rows,
    _extract_strategy_trades as _extract_strategy_trades,
    _gate_counterfactual_key as _gate_counterfactual_key,
    _load_counterfactual_lookup as _load_counterfactual_lookup,
    _parse_window_ms as _parse_window_ms,
    _trade_counterfactual_key as _trade_counterfactual_key,
    _trade_pair_and_legs as _trade_pair_and_legs,
)
from hl_quant.diagnostics.telemetry.trades import (
    _timeline_search_folders as _timeline_search_folders,
    build_trade_timeline_payload as build_trade_timeline_payload,
    build_trades_payload as build_trades_payload,
)
from hl_quant.diagnostics.telemetry.gates import (
    _SAFETY_GATE_CANONICAL as _SAFETY_GATE_CANONICAL,
    _SAFETY_GATE_RAW_TOKENS as _SAFETY_GATE_RAW_TOKENS,
    _classify_gate_class as _classify_gate_class,
    _extract_boros_gate_state as _extract_boros_gate_state,
    _resolve_event_gate_reason as _resolve_event_gate_reason,
    build_gates_diagnostics_payload as build_gates_diagnostics_payload,
)
from hl_quant.diagnostics.telemetry.lookthrough import (
    CARRY_EXCESS_ROE_SLEEVES as CARRY_EXCESS_ROE_SLEEVES,
    _CARRY_STRESS_SLEEVES as _CARRY_STRESS_SLEEVES,
    _CEX_VENUE_CAP_WEIGHTS as _CEX_VENUE_CAP_WEIGHTS,
    _DISPERSION_STRESS_SLEEVES as _DISPERSION_STRESS_SLEEVES,
    _XSEC_ENGINE_SLEEVES as _XSEC_ENGINE_SLEEVES,
    _EXTERNAL_DEX_VENUES as _EXTERNAL_DEX_VENUES,
    _HL_INTERNAL_DEX_NAMES as _HL_INTERNAL_DEX_NAMES,
    _NON_CRYPTO_SYMBOLS as _NON_CRYPTO_SYMBOLS,
    _allocate_external_venue_equity as _allocate_external_venue_equity,
    _autopilot_allocation_map as _autopilot_allocation_map,
    _compute_lookthrough_metrics as _compute_lookthrough_metrics,
    _compute_sleeve_locked_usd as _compute_sleeve_locked_usd,
    _detect_day0_bootstrap_cost_usd as _detect_day0_bootstrap_cost_usd,
    _extract_cta_net_btc_usd as _extract_cta_net_btc_usd,
    _extract_ex_ante_sleeve_btc_beta as _extract_ex_ante_sleeve_btc_beta,
    _extract_hip3_leg_venues as _extract_hip3_leg_venues,
    _is_non_crypto_symbol as _is_non_crypto_symbol,
    _sleeve_daily_returns as _sleeve_daily_returns,
    _sleeve_intraday_nav_move_24h_pct as _sleeve_intraday_nav_move_24h_pct,
)
from hl_quant.diagnostics.telemetry.attribution import (
    LEGACY_PRE_SCHEMA_SLEEVE_KEY as LEGACY_PRE_SCHEMA_SLEEVE_KEY,
    LEGACY_PRE_SCHEMA_SLEEVE_LABEL as LEGACY_PRE_SCHEMA_SLEEVE_LABEL,
    _parse_weight_json as _parse_weight_json,
    _reconstruct_historical_sleeve_pnl as _reconstruct_historical_sleeve_pnl,
    _reconstruct_legacy_null_weight_attribution as _reconstruct_legacy_null_weight_attribution,
    build_autopilot_attribution_payload as build_autopilot_attribution_payload,
)
from hl_quant.diagnostics.telemetry.risk_stress import (
    _compute_venue_margin_headroom as _compute_venue_margin_headroom,
    build_risk_stress_payload as build_risk_stress_payload,
)
from hl_quant.diagnostics.telemetry.metrics_bundle import (
    _compute_execution_funnel_and_te as _compute_execution_funnel_and_te,
    build_metrics_diagnostics_bundle as build_metrics_diagnostics_bundle,
    compute_execution_funnel_and_te as compute_execution_funnel_and_te,
    compute_position_excess_roe_vs_tier0 as compute_position_excess_roe_vs_tier0,
    iter_open_positions_excess_roe as iter_open_positions_excess_roe,
)
from hl_quant.diagnostics.telemetry.deploy_epochs import (
    MAX_PRIOR_EPOCHS as MAX_PRIOR_EPOCHS,
    _CLOSING_TRADE_ACTIONS as _CLOSING_TRADE_ACTIONS,
    _FUND_FEE_FIELDS as _FUND_FEE_FIELDS,
    _EPOCH_EXTRA_SLEEVE_FOLDERS as _EPOCH_EXTRA_SLEEVE_FOLDERS,
    _OPENING_TRADE_ACTIONS as _OPENING_TRADE_ACTIONS,
    _compute_epoch_curve_metrics as _compute_epoch_curve_metrics,
    _compute_sleeve_deploy_epochs as _compute_sleeve_deploy_epochs,
    _extract_trade_row_fee_usd as _extract_trade_row_fee_usd,
    compute_deploy_epoch_comparison as compute_deploy_epoch_comparison,
)

__all__ = [
    "_STRATEGY_FOLDERS",
    "_STRATEGY_ALIASES",
    "CANONICAL_GATE_REASONS",
    "CANONICAL_EXIT_REASONS",
    "CANONICAL_REBALANCE_REASONS", "RISK_CUT_REASONS",
    "_f",
    "_opt_f",
    "_first_opt_f",
    "_clean_str",
    "_read_json",
    "_fmt_utc",
    "_fmt_utc_or_norm",
    "_row_ts_ms",
    "_normalize_gate_token",
    "normalize_gate_reason",
    "normalize_exit_reason",
    "normalize_rebalance_reason",
    "_increment_gate_hourly_bucket",
    "_init_gate_bucket_coverage_marker",
    "record_gate_rejection",
    "record_gate_pass",
    "make_trade_id",
    "append_trade_timeline_snapshot",
    "_XSEC_STRATEGIES",
    "_load_lifecycle_partial_trims",
    "_apply_partial_trims_to_snapshots",
    "persist_closed_trade_timeline",
    "finalize_closed_position_timeline",
    "stamp_strategy_tick_artifacts",
    "update_position_excursion",
    "_parse_window_ms",
    "_trade_pair_and_legs",
    "_compute_min_payback_hours",
    "_entry_payback_hours",
    "_load_counterfactual_lookup",
    "_trade_counterfactual_key",
    "_gate_counterfactual_key",
    "_TradeHistory",
    "_HistoryEntry",
    "_MAX_HISTORY_ROWS",
    "_HISTORY_LOCKS",
    "_HISTORIES",
    "_load_trade_history",
    "_build_trade_history",
    "_diagnostic_trade_rows",
    "_open_trade_rows",
    "_extract_strategy_trades",
    "_disambiguate_trade_ids",
    "build_trades_payload",
    "build_trade_timeline_payload",
    "_timeline_search_folders",
    "_extract_boros_gate_state",
    "_SAFETY_GATE_RAW_TOKENS",
    "_SAFETY_GATE_CANONICAL",
    "_resolve_event_gate_reason",
    "_classify_gate_class",
    "build_gates_diagnostics_payload",
    "_CARRY_STRESS_SLEEVES",
    "CARRY_EXCESS_ROE_SLEEVES",
    "_DISPERSION_STRESS_SLEEVES",
    "_XSEC_ENGINE_SLEEVES",
    "_CEX_VENUE_CAP_WEIGHTS",
    "_EXTERNAL_DEX_VENUES",
    "_HL_INTERNAL_DEX_NAMES",
    "_NON_CRYPTO_SYMBOLS",
    "_is_non_crypto_symbol",
    "_autopilot_allocation_map",
    "_compute_sleeve_locked_usd",
    "_extract_ex_ante_sleeve_btc_beta",
    "_extract_hip3_leg_venues",
    "_extract_cta_net_btc_usd",
    "_allocate_external_venue_equity",
    "_compute_lookthrough_metrics",
    "_detect_day0_bootstrap_cost_usd",
    "_sleeve_daily_returns",
    "_sleeve_intraday_nav_move_24h_pct",
    "LEGACY_PRE_SCHEMA_SLEEVE_KEY",
    "LEGACY_PRE_SCHEMA_SLEEVE_LABEL",
    "_parse_weight_json",
    "_reconstruct_historical_sleeve_pnl",
    "_reconstruct_legacy_null_weight_attribution",
    "build_autopilot_attribution_payload",
    "_compute_venue_margin_headroom",
    "build_risk_stress_payload",
    "compute_execution_funnel_and_te",
    "_compute_execution_funnel_and_te",
    "compute_position_excess_roe_vs_tier0",
    "iter_open_positions_excess_roe",
    "build_metrics_diagnostics_bundle",
    "MAX_PRIOR_EPOCHS", "_EPOCH_EXTRA_SLEEVE_FOLDERS",
    "_CLOSING_TRADE_ACTIONS",
    "_FUND_FEE_FIELDS",
    "_OPENING_TRADE_ACTIONS",
    "_extract_trade_row_fee_usd",
    "_compute_epoch_curve_metrics",
    "_compute_sleeve_deploy_epochs",
    "compute_deploy_epoch_comparison",
]
