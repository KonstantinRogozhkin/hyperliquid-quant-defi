"""Multi-Strategy "Autopilot" Master Portfolio Allocator with Deadband Rebalancing & <=5% Crisis-CTA Sleeve.

Inspired by Neutral Trade's *Neutral Autopilot* master vault:
- **Market-Neutral Core (80–85%):** aggregates live/paper desk sleeves (``spot_perp_paper``,
  ``cross_dex_paper``, ``hip3_paper``, plus Sharpe-gated ``metamodel_paper``) with shrinkage
  inverse-volatility risk-parity weighting and per-sleeve concentration caps (<= 40%).
- **Liquidity Reserve Floor (>= 10%):** HLP / USDC Savings buffer so margin swings never force
  emergency unwinds.
- **Directional Crisis-Alpha CTA Sleeve (hard cap <= 5.0%):** low-turnover multi-horizon
  time-series momentum (10d/20d/40d TSMOM) over HyperCore majors + Gold RWA (``BTC, ETH, SOL,
  HYPE, PAXG``) with volatility targeting and signal deadband — designed to deliver negative
  correlation during bear drawdowns when funding compresses.
- **Deadband Rebalancing:** avoids burning 5 bps execution drag on tiny weight drifts; only
  rebalances when ``max(|actual_w - target_w|) >= rebalance_deadband_pct`` or a hard risk limit
  is breached.
- **Institutional NAV Hygiene:** Gross vs Net-of-Fee High-Water Mark (HWM) share-price tracking
  plus a **Bounded NAV Sanity Guard** (circuit breaker against anomalous upstream ticks).

100% read-only against Hyperliquid public APIs; zero live orders placed.

This module is the stable public entrypoint (a backward-compatible re-export facade). The
implementation lives in ``hl_quant.autopilot``:

- ``config``: constants, the ``hl_quant.hl_autopilot`` logger, YAML-backed defaults, ``AutopilotConfig``;
- ``sleeve_quality``: regime summary, CUSUM alpha-decay brake, shrunk quality scores, config epochs,
  health/graduation baselines and bleeding-sleeve clamps;
- ``treasury``: Tier-0 treasury yield accrual and auto-sweep;
- ``market_data``: Hyperliquid ``/info`` access with retry and HyperCore daily closes;
- ``sleeve_metrics``: ``collect_desk_sleeve_metrics``, tick/daily return readers, liquidity ladder;
- ``caps``: readiness/graduation checks and per-sleeve hard caps (incl. post-EWMA enforcement);
- ``yield_stack``: HyperEVM yield-stack qualifying protocols, cap and blended APR;
- ``portable_alpha``: portable-alpha overlay;
- ``expected_returns``: expected/uncertainty-adjusted APR and rebalance carry;
- ``weights``: ``compute_autopilot_target_weights`` and projection caps;
- ``state``: state load/init and legacy perf-fee healing;
- ``tick``: serialized orchestration via ``run_autopilot_tick``;
- ``tick_inputs``, ``cta_tick``, ``fund_valuation``: historical baselines and interval valuation;
- ``allocation_targets``, ``allocation_limits``: model weights and risk constraints;
- ``rebalance_plan``, ``rebalance_costs``, ``rebalance_decision``: feasibility and expected carry;
- ``execution_targets``, ``rebalance_booking``: executed transfers and journal entries;
- ``overlay_settlement``, ``fee_accounting``, ``cta_settlement``: closing quantities, fees and NAV;
- ``fund_telemetry``, ``fund_checkpoint``: closing exposures, attribution and persistence;
- ``report``: Markdown and Telegram reports.

Output is frozen by ``tests/invariants/test_autopilot_golden.py``.

Note: names below are re-exported bindings. ``monkeypatch.setattr`` on this module only changes
callers that look the name up here (e.g. ``scripts/analytics/run_hl_autopilot_tick.py`` calling
``ap.run_autopilot_tick``). To stub a collaborator of the tick (``collect_desk_sleeve_metrics``,
``fetch_hypercore_daily_closes_with_dates``, ``_post_info_with_retry``, ...), patch it on
``hl_quant.autopilot.tick``, the module whose globals the tick reads.
"""

from __future__ import annotations

# Legacy attribute: callers patch ``hl_autopilot.time.sleep``.
import time as time

from hl_quant.log_safety import (
    safe_exc_summary as safe_exc_summary,
)
from hl_quant.alpha.cta.crisis_cta import (
    CTA_ALT_COINS as CTA_ALT_COINS,
    CTA_HIP3_GROWTH_MACRO_UNIVERSE as CTA_HIP3_GROWTH_MACRO_UNIVERSE,
    CTA_HIP3_STANDARD_FEE_COINS as CTA_HIP3_STANDARD_FEE_COINS,
    CTA_UNIVERSE as CTA_UNIVERSE,
    CTA_UNIVERSE_V2 as CTA_UNIVERSE_V2,
    CTA_UNIVERSE_V3 as CTA_UNIVERSE_V3,
    _compute_donchian_signal as _compute_donchian_signal,
    _is_cta_regime_active as _is_cta_regime_active,
    compute_crisis_cta_weights as compute_crisis_cta_weights,
    compute_donchian_signal as compute_donchian_signal,
    compute_tsmom_signal as compute_tsmom_signal,
    compute_tsmom_signal_with_zscore as compute_tsmom_signal_with_zscore,
    is_cta_regime_active as is_cta_regime_active,
)
from hl_quant.portfolio.bayes_cusum import (
    CusumDecayConfig as CusumDecayConfig,
    CusumDecayState as CusumDecayState,
    evaluate_cusum_alpha_decay as evaluate_cusum_alpha_decay,
)
from hl_quant.portfolio.capacity_shortfall import (
    compute_dynamic_idle_floor_release as compute_dynamic_idle_floor_release,
)
from hl_quant.portfolio.regimes import (
    RegimeFeatures as RegimeFeatures,
    classify_market_regime as classify_market_regime,
    extract_canonical_regime_features as extract_canonical_regime_features,
)
from hl_quant.portfolio.projection import (
    SLEEVE_RISK_CLUSTERS as SLEEVE_RISK_CLUSTERS,
    XS_MOMENTUM_CLUSTER_SLEEVES as XS_MOMENTUM_CLUSTER_SLEEVES,
    _allocate_exact_usd as _allocate_exact_usd,
    _apply_hlp_lockup_constraint as _apply_hlp_lockup_constraint,
    _apply_single_step_unwind_cap as _apply_single_step_unwind_cap,
    _enforce_xs_cluster_cap_on_weights as _enforce_xs_cluster_cap_on_weights,
    _project_capped_simplex_weights as _project_capped_simplex_weights,
    _project_nearest_psd_corr as _project_nearest_psd_corr,
    _sleeve_sharpe_and_vol as _sleeve_sharpe_and_vol,
    _solve_erc_tilt_scores as _solve_erc_tilt_scores,
    _trim_rounded_xs_cluster_overflow as _trim_rounded_xs_cluster_overflow,
    ledoit_wolf_shrink_corr as ledoit_wolf_shrink_corr,
    ledoit_wolf_shrink_cov as ledoit_wolf_shrink_cov,
    project_capped_simplex_weights as project_capped_simplex_weights,
    solve_erc_tilt_scores as solve_erc_tilt_scores,
)
from hl_quant.common.io import (
    read_json_safe as read_json_safe,
    write_json_atomic as write_json_atomic,
)
from hl_quant.common.num import (
    as_float as as_float,
    as_int as as_int,
)
from hl_quant.autopilot.config import (
    AutopilotConfig as AutopilotConfig,
    DEFAULT_BASE_WEIGHTS as DEFAULT_BASE_WEIGHTS,
    HL_INFO_URL as HL_INFO_URL,
    HOURS_PER_YEAR as HOURS_PER_YEAR,
    NAV_GUARD_CONFIRM_MS as NAV_GUARD_CONFIRM_MS,
    PORTABLE_ALPHA_ELIGIBLE_SLEEVES as PORTABLE_ALPHA_ELIGIBLE_SLEEVES,
    SLEEVE_CATEGORY as SLEEVE_CATEGORY,
    SLEEVE_REBALANCE_COST_BPS as SLEEVE_REBALANCE_COST_BPS,
    _EVENT_ALPHA_SLEEVES as _EVENT_ALPHA_SLEEVES,
    _PORTABLE_ALPHA_VOL_FLOOR_PCT as _PORTABLE_ALPHA_VOL_FLOOR_PCT,
    _XSEC_ALPHA_SLEEVES as _XSEC_ALPHA_SLEEVES,
    _append_parquet as _append_parquet,
    _default_boros_sandbox_min_open_positions as _default_boros_sandbox_min_open_positions,
    _default_boros_sandbox_weight_cap as _default_boros_sandbox_weight_cap,
    _default_promoted_pool_grad_field as _default_promoted_pool_grad_field,
    _f as _f,
    _load_boros_sandbox_yaml_defaults as _load_boros_sandbox_yaml_defaults,
    _load_promoted_pool_graduation_yaml_defaults as _load_promoted_pool_graduation_yaml_defaults,
    _YAML_DEFAULTS_MEMO as _YAML_DEFAULTS_MEMO,
    _YAML_DEFAULTS_MEMO_LOCK as _YAML_DEFAULTS_MEMO_LOCK,
    _YAML_DEFAULTS_MEMO_MAX as _YAML_DEFAULTS_MEMO_MAX,
    _autopilot_yaml_version as _autopilot_yaml_version,
    _boros_sandbox_yaml_defaults as _boros_sandbox_yaml_defaults,
    _memoized_yaml_defaults as _memoized_yaml_defaults,
    _promoted_pool_graduation_yaml_defaults as _promoted_pool_graduation_yaml_defaults,
    logger as logger,
)
from hl_quant.autopilot.sleeve_quality import (
    _aggregate_subblock_returns as _aggregate_subblock_returns,
    _build_autopilot_smart_regime_summary as _build_autopilot_smart_regime_summary,
    _clamp_bleeding_sleeve_increases as _clamp_bleeding_sleeve_increases,
    _compute_shrunk_sleeve_quality_scores as _compute_shrunk_sleeve_quality_scores,
    _evaluate_sleeve_cusum_for_autopilot as _evaluate_sleeve_cusum_for_autopilot,
    _is_flat_underwater_stat_arb as _is_flat_underwater_stat_arb,
    _epoch_start_equity_from_ticks as _epoch_start_equity_from_ticks,
    _read_sleeve_epoch_start_equity_usd as _read_sleeve_epoch_start_equity_usd,
    _resolve_cusum_alpha_brake as _resolve_cusum_alpha_brake,
    _resolve_dynamic_idle_floor_release as _resolve_dynamic_idle_floor_release,
    _sleeve_graduation_baseline_equity_usd as _sleeve_graduation_baseline_equity_usd,
    _sleeve_health_baseline_equity_usd as _sleeve_health_baseline_equity_usd,
    _slice_current_config_epoch as _slice_current_config_epoch,
    standardize_returns_for_cusum as standardize_returns_for_cusum,
)
from hl_quant.autopilot.treasury import (
    TreasurySweepResult as TreasurySweepResult,
    accrue_treasury_yield as accrue_treasury_yield,
    apply_treasury_auto_sweep_to_state as apply_treasury_auto_sweep_to_state,
    compute_treasury_auto_sweep as compute_treasury_auto_sweep,
    extract_ticks_parquet_z_returns as extract_ticks_parquet_z_returns, tier0_apr_history as tier0_apr_history,
)
from hl_quant.autopilot.market_data import (
    builder_venues as builder_venues,
    fetch_mid_prices as fetch_mid_prices,
    _load_local_funding_apr_map as _load_local_funding_apr_map,
    _metamodel_position_gross as _metamodel_position_gross,
    _post_info_with_retry as _post_info_with_retry,
    fetch_hypercore_daily_closes as fetch_hypercore_daily_closes,
    fetch_hypercore_daily_closes_with_dates as fetch_hypercore_daily_closes_with_dates,
)
from hl_quant.autopilot.sleeve_metrics import (
    HIP3_MAX_POSITION_QUOTE_APR_PCT as HIP3_MAX_POSITION_QUOTE_APR_PCT,
    _mm_as_dir as _mm_as_dir, _read_book as _read_book, _ledger_clock as _ledger_clock,
    _read_sleeve_daily_returns_and_days as _read_sleeve_daily_returns_and_days,
    _read_sleeve_tick_returns as _read_sleeve_tick_returns,
    _read_sleeve_tick_returns_with_dt as _read_sleeve_tick_returns_with_dt,
    _read_sleeve_tick_track as _read_sleeve_tick_track,
    _read_sleeve_trailing_dd_pct as _read_sleeve_trailing_dd_pct,
    _weighted_positions_carry_apr_pct as _weighted_positions_carry_apr_pct,
    collect_desk_sleeve_metrics as collect_desk_sleeve_metrics,
    compute_liquidity_ladder as compute_liquidity_ladder,
    sleeve_ticks_paths as sleeve_ticks_paths,
)
from hl_quant.autopilot.caps import (
    _CARRY_SLEEVES as _CARRY_SLEEVES,
    _below_reserve_carry_cap as _below_reserve_carry_cap,
    below_reserve_directional_cap as below_reserve_directional_cap,
    fixed_sleeve_cap as fixed_sleeve_cap,
    _compute_sleeve_hard_cap as _compute_sleeve_hard_cap,
    _enforce_post_ewma_hard_caps as _enforce_post_ewma_hard_caps,
    _evaluate_promoted_pool_for_autopilot as _evaluate_promoted_pool_for_autopilot,
    _extract_readiness_meta as _extract_readiness_meta,
    _is_14d_track_confirmed as _is_14d_track_confirmed,
    _is_boros_sandbox_eligible as _is_boros_sandbox_eligible,
    _is_micro_alpha_statistically_proven as _is_micro_alpha_statistically_proven,
    _is_negative_itd_observation_sleeve as _is_negative_itd_observation_sleeve,
    _promoted_pool_graduation_policy as _promoted_pool_graduation_policy,
)
from hl_quant.autopilot.yield_stack import (
    _CREDIT_PROTOCOL_CAP as _CREDIT_PROTOCOL_CAP,
    _compute_yield_stack_blended_apr as _compute_yield_stack_blended_apr,
    _effective_yield_stack_cap as _effective_yield_stack_cap,
    _protocol_cap as _protocol_cap,
    _yield_stack_qualifying_protocols as _yield_stack_qualifying_protocols,
)
from hl_quant.autopilot.portable_alpha import (
    _compute_realized_portfolio_ann_vol_pct as _compute_realized_portfolio_ann_vol_pct,
    _evaluate_portable_alpha_overlay_metrics as _evaluate_portable_alpha_overlay_metrics,
    compute_portable_alpha_overlay as compute_portable_alpha_overlay,
)
from hl_quant.autopilot.expected_returns import (
    _CARRY_REALIZED_MAX_WEIGHT as _CARRY_REALIZED_MAX_WEIGHT,
    _EPOCH_LOSS_TOLERANCE_MIN as _EPOCH_LOSS_TOLERANCE_MIN,
    _EPOCH_LOSS_TOLERANCE_SIGMA as _EPOCH_LOSS_TOLERANCE_SIGMA,
    _PAYBACK_EXEMPT_RESERVE_SLEEVES as _PAYBACK_EXEMPT_RESERVE_SLEEVES,
    _QUOTED_CARRY_SLEEVES as _QUOTED_CARRY_SLEEVES,
    _XS_ROBUST_APR_CAP_PCT as _XS_ROBUST_APR_CAP_PCT,
    _XS_ROBUST_APR_FLOOR_PCT as _XS_ROBUST_APR_FLOOR_PCT,
    _XS_ROBUST_TRIM_BEST_FRAC as _XS_ROBUST_TRIM_BEST_FRAC,
    _XS_ROBUST_WINSOR_K as _XS_ROBUST_WINSOR_K,
    _add_track_calibration as _add_track_calibration,
    _blend_quote_with_realized_apr as _blend_quote_with_realized_apr,
    _bucket_returns_by_day as _bucket_returns_by_day,
    _compound_return as _compound_return,
    _epoch_loss_tolerance as _epoch_loss_tolerance,
    _quote_realized_parts as _quote_realized_parts,
    _select_payback_return_series as _select_payback_return_series,
    compute_rebalance_expected_daily_carry_usd as compute_rebalance_expected_daily_carry_usd,
    compute_uncertainty_adjusted_apr_pct as compute_uncertainty_adjusted_apr_pct,
    estimate_sleeve_expected_apr_pct as estimate_sleeve_expected_apr_pct,
    estimate_sleeve_obs_days_and_vol_pct as estimate_sleeve_obs_days_and_vol_pct,
    explain_sleeve_expected_apr_pct as explain_sleeve_expected_apr_pct,
    realized_track_apr_pct as realized_track_apr_pct,
    robust_xs_expected_apr_pct as robust_xs_expected_apr_pct,
)
from hl_quant.autopilot.weight_priors import (
    _compute_raw_mn_optimizer_scores as _compute_raw_mn_optimizer_scores,
    _select_eligible_mn_sleeves as _select_eligible_mn_sleeves,
    _split_autopilot_reserve as _split_autopilot_reserve,
)
from hl_quant.autopilot.weights import (
    _build_projection_caps as _build_projection_caps,
    _xs_lacks_robust_edge as _xs_lacks_robust_edge,
    compute_autopilot_target_weights as compute_autopilot_target_weights,
)
from hl_quant.autopilot.state import (
    _fee_period_key as _fee_period_key,
    _heal_legacy_single_period_perf_fee as _heal_legacy_single_period_perf_fee,
    _load_or_init_autopilot_state as _load_or_init_autopilot_state,
)
from hl_quant.autopilot.tick import (
    _STEP_CLAMP_EXEMPT_SLEEVES as _STEP_CLAMP_EXEMPT_SLEEVES,
    _rebalance_step_limit_reason as _rebalance_step_limit_reason,
    _run_autopilot_tick_locked as _run_autopilot_tick_locked, _frozen_books as _frozen_books, _paid_to_ms as _paid_to_ms, _accrued_to_ms as _accrued_to_ms, _record_book_health as _record_book_health, _unfrozen_hours as _unfrozen_hours,
    run_autopilot_tick as run_autopilot_tick, _BOOK_TICK_HOURS as _BOOK_TICK_HOURS, _stale_books as _stale_books,
)
from hl_quant.autopilot.report import (
    format_autopilot_markdown as format_autopilot_markdown,
    format_autopilot_telegram_rich_html as format_autopilot_telegram_rich_html,
)
from hl_quant.autopilot.reserve_guard import (
    CASH as CASH, PEG_LIMIT_BPS as PEG_LIMIT_BPS, PEG_TTL_MS as PEG_TTL_MS, QUOTE_FILE as QUOTE_FILE,
    SNAPSHOT_TTL_MS as SNAPSHOT_TTL_MS, ReserveGuard as ReserveGuard, _peg_history as _peg_history,
    reserve_guard as reserve_guard, sample_peg as sample_peg,
)
from hl_quant.autopilot.reserve_yield import (
    _CROSS_CHAIN_TIER0_POOL_KEYS as _CROSS_CHAIN_TIER0_POOL_KEYS, _HYPEREVM_TIER0_POOL_KEYS as _HYPEREVM_TIER0_POOL_KEYS,
    accrue_idle_cash_reserve_yield as accrue_idle_cash_reserve_yield, reserve_yield_blocked as reserve_yield_blocked,
    compute_tier0_lending_apr_from_snapshots as compute_tier0_lending_apr_from_snapshots,
    resolve_live_reserve_benchmark_apr as resolve_live_reserve_benchmark_apr,
)
from hl_quant.autopilot.risk_budget import (
    AllocationBudget as AllocationBudget,
    DAY_MS as DAY_MS,
    DEFENSIVE_DRAWDOWN as DEFENSIVE_DRAWDOWN,
    DOUBLE_RISK as DOUBLE_RISK,
    DEFENSIVE_LOSS as DEFENSIVE_LOSS,
    FREEZE_LOSS as FREEZE_LOSS,
    FixedTargetPolicy as FixedTargetPolicy,
    MAX_ACTIVE_SLEEVE_WEIGHT as MAX_ACTIVE_SLEEVE_WEIGHT,
    MODES as MODES, PEAK_STEP as PEAK_STEP, MEASURED as MEASURED, _RESERVES as _RESERVES,
    NEUTRAL as NEUTRAL,
    PaperRiskPolicy as PaperRiskPolicy,
    QUARANTINE as QUARANTINE,
    RESERVE as RESERVE,
    RISK_ON as RISK_ON,
    SAFETY_CEILINGS as SAFETY_CEILINGS,
    V1_TARGETS as V1_TARGETS,
    WATCH_PRICE_TTL_MS as WATCH_PRICE_TTL_MS,
    XS as XS,
    _position_mark as _position_mark, hold_frozen as hold_frozen,
    _watch_for_tick as _watch_for_tick,
    check_paper_book as check_paper_book,
    coin_weights as coin_weights,
    held_cta_symbols as held_cta_symbols,
    loss_budget as loss_budget,
    marked_xs_book as marked_xs_book,
    next_loss_buffer as next_loss_buffer,
    opening_budget as opening_budget,
    read_watch as read_watch,
)
from hl_quant.autopilot.evidence_allocation import (
    BASE_KEYS as BASE_KEYS,
    NON_SLEEVE_KEYS as NON_SLEEVE_KEYS,
    ZERO_VARIANCE_MIN_EXCESS_APR_PCT as ZERO_VARIANCE_MIN_EXCESS_APR_PCT,
    ZERO_VARIANCE_T_STAT as ZERO_VARIANCE_T_STAT,
    EvidencePolicy as EvidencePolicy,
    _complete_daily_returns as _complete_daily_returns, tier0_daily_returns as tier0_daily_returns,
    evidence_target_weights as evidence_target_weights, elapsed_days_utc as elapsed_days_utc,
    sleeve_evidence as sleeve_evidence, tier0_apr_by_day as tier0_apr_by_day,
)
from hl_quant.autopilot.trial_view import (
    COMPARISONS as COMPARISONS,
    LIVE_PROFILE as LIVE_PROFILE,
    REVIEW_DAYS as REVIEW_DAYS,
    _CAP_FIELDS as _CAP_FIELDS,
    _cumulative as _cumulative,
    _round as _round,
    trial_scoreboard as trial_scoreboard,
)
from hl_quant.autopilot.trial_inputs import (
    _FOLDERS as _FOLDERS, _ECONOMIC_PACKAGES as _ECONOMIC_PACKAGES,
    _FILES as _FILES, _ECONOMIC_FILES as _ECONOMIC_FILES,
    digest as digest,
    _inventory as _inventory,
    freeze_inputs as freeze_inputs,
    economic_revision as economic_revision, economic_files as economic_files,
)

from hl_quant.autopilot.allocation_limits import (
    AllocationSnapshot as AllocationSnapshot,
    ConstrainedWeights as ConstrainedWeights,
    LimitBreaches as LimitBreaches,
    _assess_breaches as _assess_breaches,
    _constrain_weights as _constrain_weights, _rest_to_tier0 as _rest_to_tier0,
)
from hl_quant.autopilot.allocation_targets import (
    ModelTargets as ModelTargets,
    _model_targets as _model_targets, _halve_sleeves_in_drawdown as _halve_sleeves_in_drawdown,
    _release_fixed_sleeves_from_cusum as _release_fixed_sleeves_from_cusum,
)
from hl_quant.autopilot.cta_settlement import (
    CtaExposure as CtaExposure,
    _settle_cta as _settle_cta,
)
from hl_quant.autopilot.cta_tick import (
    CtaValuation as CtaValuation,
    _cta_turnover_rate as _cta_turnover_rate, _cta_cost_bps as _cta_cost_bps,
    _mark_cta as _mark_cta,
    _restrict_cta_to_reductions as _restrict_cta_to_reductions,
)
from hl_quant.autopilot.execution_targets import (
    ExecutableTransfers as ExecutableTransfers,
    _execution_targets as _execution_targets,
)
from hl_quant.autopilot.fee_accounting import (
    CostReconciliation as CostReconciliation,
    FeeSettlement as FeeSettlement,
    _reconcile_costs as _reconcile_costs,
    _settle_fees as _settle_fees,
)
from hl_quant.autopilot.fund_checkpoint import (
    _append_tick_row as _append_tick_row,
    _record_netting as _record_netting,
    _record_portfolio as _record_portfolio,
)
from hl_quant.autopilot.fund_telemetry import (
    AccountClose as AccountClose,
    ClosingConstraints as ClosingConstraints,
    ClosingExposure as ClosingExposure,
    SleeveSummary as SleeveSummary,
    _closing_exposure as _closing_exposure,
    _describe_constraints as _describe_constraints,
    _describe_sleeves as _describe_sleeves,
)
from hl_quant.autopilot.fund_valuation import (
    FundHoldings as FundHoldings,
    MarkedPortfolio as MarkedPortfolio,
    _mark_portfolio as _mark_portfolio,
    _measure_holdings as _measure_holdings,
)
from hl_quant.autopilot.overlay_settlement import (
    GrossSettlement as GrossSettlement,
    _around_frozen as _around_frozen, _settle_overlay as _settle_overlay, _state_overlay as _state_overlay,
)
from hl_quant.autopilot.rebalance_booking import (
    BookedTransfers as BookedTransfers,
    ExecutionQuote as ExecutionQuote,
    _book_rebalance as _book_rebalance, _allocate_around_frozen as _allocate_around_frozen,
    _book_residuals as _book_residuals,
    _price_execution as _price_execution,
)
from hl_quant.autopilot.rebalance_costs import (
    RebalanceCosts as RebalanceCosts,
    RotationQuote as RotationQuote,
    _price_rotation as _price_rotation, _paid_flow_usd as _paid_flow_usd,
)
from hl_quant.autopilot.rebalance_decision import (
    RebalanceDecision as RebalanceDecision,
    RebalanceProposal as RebalanceProposal,
    _below_reserve_donors as _below_reserve_donors, XS_VOL_TOLERANCE as XS_VOL_TOLERANCE,
    _decide_rebalance as _decide_rebalance, _risk_cuts as _risk_cuts,
)
from hl_quant.autopilot.rebalance_plan import (
    PlannedTransfers as PlannedTransfers,
    RebalanceBands as RebalanceBands,
    _apply_symmetric_step_clamp as _apply_symmetric_step_clamp,
    _plan_transfers as _plan_transfers,
    _rebalance_bands as _rebalance_bands,
)
from hl_quant.autopilot.tick_inputs import (
    TickContext as TickContext, STORED_CLOSES_MAX_AGE_DAYS as STORED_CLOSES_MAX_AGE_DAYS,
    TickMarket as TickMarket, CANDLES_BUDGET_S as CANDLES_BUDGET_S,
    _ACCELERATED_SLEEVES as _ACCELERATED_SLEEVES,
    _ALPHA_SLEEVES as _ALPHA_SLEEVES,
    _READINESS_SLEEVES as _READINESS_SLEEVES,
    _TRADING_SLEEVES as _TRADING_SLEEVES,
    _backfill_tick_history as _backfill_tick_history,
    _cta_universe_coins as _cta_universe_coins,
    _load_tick_market as _load_tick_market,
    _read_tick_sleeves as _read_tick_sleeves,
    _resolve_tick_dvol as _resolve_tick_dvol,
)
from hl_quant.autopilot.tick_history import _accepted_ticks as _accepted_ticks, _numeric_column as _numeric_column, _ordered_ticks as _ordered_ticks
from hl_quant.autopilot.regime_shift_guard import (
    RegimeShiftGateResult as RegimeShiftGateResult,
    evaluate_non_protective_regime_shift_gate as evaluate_non_protective_regime_shift_gate,
)
