"""Pydantic v2 response schemas for diagnostic endpoints & cross-cutting standards.

All models set ``extra="allow"`` so forward-compatible fields are never stripped from JSON payloads.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class _FlexibleModel(BaseModel):
    model_config = ConfigDict(extra="allow")


class DeployEpochModel(_FlexibleModel):
    build_sha: str
    epoch_id: str
    started_at_utc: str | None = None
    cutoff_ms: int = 0
    source: str = "none"


class CapitalEfficiencyModel(_FlexibleModel):
    notional_usd: float
    locked_spot_usd: float
    locked_margin_usd: float
    total_locked_capital_usd: float
    nominal_apr_pct: float
    gross_roe_on_locked_pct: float
    benchmark_tier0_apr_pct: float
    excess_roe_vs_tier0_pct: float


class DoctorCheckModel(_FlexibleModel):
    check_id: str
    category: str
    status: str
    summary: str
    metric_value: Any = None
    threshold: Any = None
    affected_strategies: list[str] = Field(default_factory=list)
    hint: str = ""
    evidence: dict[str, Any] = Field(default_factory=dict)


class DoctorSummaryModel(_FlexibleModel):
    total_checks: int
    ok: int
    warn: int
    crit: int


class SystemInvariantModel(_FlexibleModel):
    id: str
    code: str
    status: str
    severity: str
    component: str
    formula: str
    message: str
    metric_value: Any = None
    threshold: Any = None
    evidence: dict[str, Any] = Field(default_factory=dict)


class InvariantsSummaryModel(_FlexibleModel):
    total: int
    pass_count: int = Field(alias="pass", default=0)
    warn: int = 0
    fail: int = 0
    critical: int = 0
    warning: int = 0
    model_config = ConfigDict(extra="allow", populate_by_name=True)


class ActiveAnomalyModel(_FlexibleModel):
    id: str | None = None
    code: str
    severity: str
    component: str
    message: str
    metric_value: Any = None
    threshold: Any = None


class DeployEpochSegmentModel(_FlexibleModel):
    fees_coverage_complete: bool | None = None
    attributed_sleeve_fees_usd: float | None = None
    epoch_id: str | None = None
    build_sha: str | None = None
    config_hash: str | None = None
    started_at_utc: str | None = None
    ended_at_utc: str | None = None
    start_ms: int | None = None
    end_ms: int | None = None
    duration_hours: float | None = None
    meets_min_duration: bool | None = None
    ticks_count: int | None = None
    trades_count: int | None = None
    net_pnl_usd: float | None = None
    fees_usd: float | None = None
    return_pct: float | None = None
    sharpe: float | None = None
    max_dd_pct: float | None = None


class SleeveDeployEpochSummaryModel(_FlexibleModel):
    strategy_id: str | None = None
    current_epoch: DeployEpochSegmentModel | None = None
    prior_epochs: list[DeployEpochSegmentModel] = Field(default_factory=list)
    filtered_short_epochs_count: int | None = None
    epoch_delta_vs_prior: dict[str, Any] = Field(default_factory=dict)


class DeployEpochsPortfolioSummaryModel(_FlexibleModel):
    current_build_sha: str | None = None
    api_build_sha: str | None = None
    current_epoch_hours: float | None = None
    current_epoch_net_pnl_usd: float | None = None
    prior_epochs_net_pnl_usd: float | None = None
    current_epoch_fees_usd: float | None = None
    current_epoch_fee_coverage: str | None = None
    current_epoch_sleeves_fees_usd: float | None = None
    current_epoch_attributed_sleeve_fees_usd: float | None = None
    prior_epochs_fees_usd: float | None = None
    current_epoch_trades_count: int | None = None
    prior_epochs_trades_count: int | None = None
    active_sleeves_in_current_epoch: int | None = None
    sleeves_with_prior_epochs: int | None = None
    excluded_experimental_sleeves: list[str] | None = None
    is_clean_post_deploy_sample: bool | None = None


class DeployEpochsComparisonModel(_FlexibleModel):
    current_build_sha: str | None = None
    api_build_sha: str | None = None
    min_epoch_hours: float | None = None
    current_epoch_hours: float | None = None
    current_epoch_net_pnl_usd: float | None = None
    prior_epochs_net_pnl_usd: float | None = None
    is_clean_post_deploy_sample: bool | None = None
    portfolio_summary: DeployEpochsPortfolioSummaryModel | None = None
    sleeves: dict[str, SleeveDeployEpochSummaryModel] = Field(default_factory=dict)
    autopilot: SleeveDeployEpochSummaryModel | None = None


class DoctorDiagnosticsResponse(_FlexibleModel):
    generated_at_utc: str
    window: str
    deploy_epoch: DeployEpochModel
    deploy_epochs: DeployEpochsComparisonModel | None = None
    overall_status: str
    summary: DoctorSummaryModel
    checks: list[DoctorCheckModel] = Field(default_factory=list)
    invariants_summary: dict[str, Any] = Field(default_factory=dict)
    invariants: list[SystemInvariantModel] = Field(default_factory=list)
    active_anomalies: list[ActiveAnomalyModel] = Field(default_factory=list)
    unattributed_pnl_threshold_usd: float | None = None


class TradeTimelineSnapshotModel(_FlexibleModel):
    t_plus_h: float
    ts_ms: int | None = None
    observed_at_utc: str | None = None
    spot_1h_apr: float | None = None
    ewma_24h_apr: float | None = None
    fixed_yu_apr: float | None = None
    px_long: float | None = None
    px_short: float | None = None
    cum_funding_usd: float = 0.0
    cum_fees_usd: float = 0.0
    net_pnl_usd: float = 0.0
    event: str | None = None


class TradeTimelineResponse(_FlexibleModel):
    trade_id: str
    strategy_id: str
    pair: str
    status: str
    source: str = "ring_buffer"
    snapshots: list[TradeTimelineSnapshotModel] = Field(default_factory=list)


class BridgeComponentsModel(_FlexibleModel):
    universe_mismatch_bps: float
    partial_alo_unhedged_delta_bps: float
    unattributed_bps: float = 0.0
    adverse_markout_vs_paper_fill_bps: float
    orphan_or_illiquid_book_gaps_bps: float
    fee_and_rebate_diff_bps: float
    funding_timing_diff_bps: float


class BridgeOffenderModel(_FlexibleModel):
    coin: str
    impact_bps: float
    net_pnl_usd: float
    root_cause: str


class ReconciliationBridgeResponse(_FlexibleModel):
    window: str
    requested_window: str
    effective_window: str
    window_applied: bool
    window_note: str | None = None
    paper_source: str | None = None
    deploy_epoch: DeployEpochModel
    strategy_id: str
    mode: str
    paper_return_bps: float
    live_return_bps: float
    total_tracking_diff_bps: float
    bridge_components_bps: BridgeComponentsModel
    worst_offenders: list[BridgeOffenderModel] = Field(default_factory=list)
    data_completeness: dict[str, bool] = Field(default_factory=dict)


class TkanHealthModel(_FlexibleModel):
    weights_artifact_loaded: bool
    warmup_progress_pct: float
    inference_p99_us: float | None = None
    rolling_ic_1s: float | None = None
    rolling_ic_5s: float | None = None
    active_tilt_p90_bps: float
    tilt_std_bps: float
    ic_by_coin: dict[str, float] = Field(default_factory=dict)
    decayed_coins: list[str] = Field(default_factory=list)


class HorizonCalibrationAuditModel(_FlexibleModel):
    quote_lifetime_p50_sec: float | None = None
    calibration_window_sec: float | None = None
    horizon_to_calib_ratio: float | None = None
    status: str


class UniverseSelectorAuditItem(_FlexibleModel):
    coin: str
    paused: bool
    pause_reason: str | None = None
    active_quoting_uptime_pct: float
    avg_half_spread_bps: float | None = None
    median_book_spread_bps: float | None = None
    calibration_ok: bool | None = None


class MmDiagnosticsResponse(_FlexibleModel):
    strategy_id: str
    mode: str
    total_coins: int
    universe_coins_count: int | None = None
    active_coins_count: int
    paused_coins_count: int
    dominant_pause_reason: str | None = None
    pause_reasons_breakdown: dict[str, int] = Field(default_factory=dict)
    active_quoting_ratio: float
    tkan_health: TkanHealthModel
    feature_health: dict[str, Any] | None = None
    venue_fee_viability: dict[str, Any] = Field(default_factory=dict)
    horizon_calibration_audit: HorizonCalibrationAuditModel
    universe_selector_audit: list[UniverseSelectorAuditItem] = Field(default_factory=list)
    fill_toxicity_matrix: dict[str, Any] = Field(default_factory=dict)
    testnet_live: dict[str, Any] | None = None


class WorkerPlaneStatusModel(_FlexibleModel):
    started_at_utc: str | None = None
    heartbeat_utc: str | None = None
    in_process_heartbeat_utc: str | None = None
    build_sha: str | None = None
    jobs_count: int | None = None


class PaybackStrategyRowModel(_FlexibleModel):
    ongoing_fee_burn_per_day_usd: float | None = None
    strategy_id: str
    alpha_price_pnl_usd: float | None = None
    alpha_price_pnl_by_sleeve_usd: dict[str, float] | None = None


class AutopilotTreasuryPoolModel(_FlexibleModel):
    master_tier0_reserve_usd: float | None = None
    sleeve_swept_treasury_usd: float | None = None
    standalone_sleeves_swept_usd: float | None = None
    sleeve_in_centralized_treasury: list[str] | None = None
    pullback_active_sleeves: list[str] | None = None


class AutopilotRiskTelemetryModel(_FlexibleModel):
    gross_leverage: float | None = None
    policy_floor_cold_start_payback_override: bool | None = None


class AutopilotStateModel(_FlexibleModel):
    starting_capital_usd: float | None = None
    gross_equity_usd: float | None = None
    net_equity_usd: float | None = None
    cum_rebalance_cost_usd: float | None = None
    overlay_rebal_cost_usd: float | None = None
    reconstructed_cum_rebalance_cost_usd: float | None = None
    rebalance_cost_reconciliation_adj_usd: float | None = None
    treasury_pool: AutopilotTreasuryPoolModel | None = None
    risk_telemetry: AutopilotRiskTelemetryModel | None = None


class AutopilotAttributionResponse(_FlexibleModel):
    window: str | None = None
    unattributed_pnl_usd: float | None = None
    unattributed_pnl_threshold_usd: float | None = None
    max_sleeve_nav_move_24h_pct: float | None = None
    overlay_rebal_cost_usd: float | None = None


class EvmPoolArbOpportunityModel(_FlexibleModel):
    dex: str | None = None
    label: str | None = None
    executable: bool | None = None
    execution_blocked_reason: str | None = None


class GateRejectionEventModel(_FlexibleModel):
    strategy: str | None = None
    strategy_id: str | None = None
    symbol: str | None = None
    venue: str | None = None
    apr_pct: float | None = None
    entry_apr_pct: float | None = None
    gate_class: str | None = None
    reason: str | None = None


class GatesDiagnosticsResponse(_FlexibleModel):
    window: str | None = None
    top_rejected: list[GateRejectionEventModel] = Field(default_factory=list)
    shadow_items: list[GateRejectionEventModel] = Field(default_factory=list)


class LiveArbSpreadRowModel(_FlexibleModel):
    coin: str
    venue: str
    venue_label: str | None = None
    leg_a_venue: str | None = None
    leg_a_label: str | None = None
    leg_b_venue: str | None = None
    leg_b_label: str | None = None
    oi_missing: bool | None = None
    hl_oi_missing: bool | None = None
    venue_oi_missing: bool | None = None
    hl_open_interest_usd: float | None = None
    venue_open_interest_usd: float | None = None


class LiveArbDepthClipModel(_FlexibleModel):
    clip_usd: float
    exec_basis_bps: float | None = None
    l2_slip_bps: float | None = None
    full_fill_ok: bool
    credited_basis_bps: float | None = None
    net_payback_maker_h: float | None = None
    net_payback_taker_h: float | None = None


class LiveArbDepthResponse(_FlexibleModel):
    coin: str
    venue: str
    venue_label: str
    leg_a_venue: str | None = None
    leg_a_label: str | None = None
    leg_b_venue: str | None = None
    leg_b_label: str | None = None
    direction: str | None = None
    short_hl: bool
    clip_usd: float
    observed_at_utc: str
    book_mid_basis_bps: float | None = None
    mark_basis_bps: float | None = None
    hl_spread_apr_pct: float | None = None
    venue_spread_apr_pct: float | None = None
    leg_a_spread_apr_pct: float | None = None
    leg_b_spread_apr_pct: float | None = None
    spread_apr_pct: float | None = None
    maker_rt_bps: float
    taker_rt_bps: float
    clips: list[LiveArbDepthClipModel] = Field(default_factory=list)


class AlphaPaperStateModel(_FlexibleModel):
    equity_usd: float | None = None
    cum_funding_usd: float | None = None
    cum_price_pnl_usd: float | None = None
    cum_costs_usd: float | None = None


# --------------------------------------------------------------------------- key read-only payloads
#
# Documentation-only response models of the big cached routes (``/overview``, ``/analytics``,
# ``/payback``, ``/trades``, ``/v2/architecture``, ``/portfolios``, ``/portfolios/{id}``). Those routes
# return their pre-sanitized payload as ready JSON bytes (see ``hl_quant.api.routers.json_response``),
# so these models only describe the contract in OpenAPI and are never run on a request. Field names
# and required/optional mirror ``frontend/src/types.ts``; ``scripts/ops/check_openapi_ts_contract.py``
# checks them against it, and ``tests/test_api_response_models.py`` validates real payloads with them.


class BuildInfoModel(_FlexibleModel):
    service: str
    sha: str
    built_at: str


class SystemHealthAlertModel(_FlexibleModel):
    check_id: str
    status: str
    summary: str


class SystemHealthFlagsModel(_FlexibleModel):
    overall_status: str
    summary: DoctorSummaryModel
    invariants_summary: dict[str, Any] | None = None
    active_alerts: list[SystemHealthAlertModel]


class FundPortfolioHealthModel(_FlexibleModel):
    """One virtual fund portfolio of the last portfolio run (``hl_portfolios/last_run.json`` + its state)."""

    status: str
    last_tick_ms: int | None
    net_equity_usd: float | None
    net_return_pct: float | None
    below_hwm_pct: float | None
    tick_seconds: float | None


class FundPortfoliosSummaryModel(_FlexibleModel):
    """``fund_portfolios`` of ``/overview``: ``None`` before the first portfolio run."""

    last_run_ms: int | None
    portfolios: dict[str, FundPortfolioHealthModel]


class PaybackGoLiveGateModel(_FlexibleModel):
    ready_for_mainnet: bool
    passed_count: int
    total_count: int
    readiness_pct: float
    summary_en: str
    summary_ru: str
    criteria: list[dict[str, Any]]


class PaybackResponse(_FlexibleModel):
    """``/api/v1/payback`` (``PaybackPayload``); also the ``payback`` block of ``/overview``."""

    generated_at_utc: str
    primary_strategy_id: str
    strategies: list[PaybackStrategyRowModel]
    open_positions: list[dict[str, Any]]  # the paper books, each in its own dollars
    fund_positions: list[dict[str, Any]] | None = None  # what the fund holds, in fund dollars
    churn_detectors: list[dict[str, Any]]
    closed_summary: list[dict[str, Any]] | None = None
    recent_closed_deals: list[dict[str, Any]] | None = None
    boros_locks: list[dict[str, Any]] | None = None
    go_live_gate: PaybackGoLiveGateModel | None = None


class ForwardPaperCandidateModel(_FlexibleModel):
    """One isolated 48h forward-paper OOS candidate (0% capital, outside PAP registry)."""

    candidate_id: str
    label_en: str | None = None
    label_ru: str | None = None
    venues: list[str] = Field(default_factory=list)
    rebalance_hours: int = 48
    group: str | None = None
    rank: int | None = None
    tier: str | None = None
    division: str | None = None
    pipeline_route: str | None = None
    target_phase: str | None = None
    family: str | None = None
    research_sharpe: float | None = None
    status: str = "pending"
    capital_weight_pct: float = 0.0
    isolated_from_capital: bool = True
    initial_capital_usd: float = 25_000.0
    nav_usd: float = 25_000.0
    maker_nav_usd: float = 25_000.0
    net_return_pct: float = 0.0
    maker_return_pct: float = 0.0
    fee_drag_pct: float = 0.0
    funding_pnl_usd: float = 0.0
    ann_sharpe: float | None = None
    max_dd_pct: float = 0.0
    corr_with_pap: float | None = None
    live_hours: float = 0.0
    rebalance_cycles: int = 0
    traded_cycles: int = 0
    target_cycles: int = 15
    signal_version: int = 1
    active_positions: int = 0
    gross_exposure_pct: float = 0.0
    last_rebalance_utc: str | None = None
    next_rebalance_utc: str | None = None
    gate_ready: bool = False


class ForwardPaperSummaryModel(_FlexibleModel):
    """Read-only summary of isolated forward-paper OOS candidates shown on Strategy Pipeline."""

    schema_name: str | None = Field(default=None, alias="schema")
    updated_at_utc: str | None = None
    isolated_from_capital: bool = True
    capital_weight_pct: float = 0.0
    current_market_phase: str | None = None
    current_market_phase_raw: str | None = None
    venue_health: dict[str, dict[str, Any]] = Field(default_factory=dict)
    candidates: list[ForwardPaperCandidateModel] = Field(default_factory=list)


class UwFeedSummaryModel(_FlexibleModel):
    """Read-only summary of Unusual Whales daily feed, vintage revision audit, and HIP-3 guards."""

    schema_name: str | None = Field(default=None, alias="schema")
    status: str = "unconfigured"
    updated_at_utc: str | None = None
    tickers_fetched: int = 0
    errors_count: int = 0
    crypto_proxy_gex: dict[str, Any] | None = None
    etf_gex: dict[str, Any] | None = None
    vintage_audit: dict[str, dict[str, Any]] = Field(default_factory=dict)
    active_earnings_blackouts: list[dict[str, Any]] = Field(default_factory=list)
    hard_to_borrow_tickers: list[dict[str, Any]] = Field(default_factory=list)
    upcoming_earnings: list[dict[str, Any]] = Field(default_factory=list)


class OverviewResponse(_FlexibleModel):
    """``/api/v1/overview`` (``OverviewPayload``): the full desk snapshot.

    ``?include=summary,anomalies,scheduler,payback`` returns a subset of these keys (always with
    ``build_info`` and ``system_health_flags``). ``?view=desk`` drops the branches the Live Desk never reads
    (``overview_views``). Strategy paper states and many diagnostics blocks are passed through as objects;
    only the cross-cutting blocks are typed here.
    """

    generated_at_utc: str
    build_info: BuildInfoModel | None = None
    worker_status: dict[str, Any] | None = None
    artifact_freshness: dict[str, Any] | None = None
    system_health_flags: SystemHealthFlagsModel | None = None
    active_anomalies: list[ActiveAnomalyModel] | None = None
    attribution: dict[str, Any] | None = None
    paper: dict[str, Any] | None = None
    autopilot: dict[str, Any] | None = None
    autopilot_watch: dict[str, Any] | None = None
    autopilot_trial: dict[str, Any] | None = None
    fund_portfolios: FundPortfoliosSummaryModel | None = None
    forward_paper_summary: ForwardPaperSummaryModel | None = None
    uw_feed_summary: UwFeedSummaryModel | None = None
    payback: PaybackResponse | None = None
    circuit_breaker: dict[str, Any] | None = None
    reconciliation: dict[str, Any] | None = None
    testnet_risk: dict[str, Any] | None = None
    testnet_alo_live: dict[str, Any] | None = None


class AnalyticsCorrelationModel(_FlexibleModel):
    ids: list[str]
    labels: dict[str, str] | None = None
    matrix: list[list[float | None]]
    overlap_days: int


class AnalyticsRiskExposureModel(_FlexibleModel):
    leverage_by_strategy: list[dict[str, Any]]
    venue_concentration: list[dict[str, Any]]
    asset_tier_concentration: list[dict[str, Any]]
    total_nav_guard_triggers: int


class AnalyticsResponse(_FlexibleModel):
    """``/api/v1/analytics`` (``AnalyticsPayload``): desk leaderboard, curves, correlation and risk."""

    generated_at_utc: str
    window: str | None = None
    window_applied: bool | None = None
    deploy_epoch: DeployEpochModel | None = None
    tier0_benchmark: dict[str, Any] | None = None
    methodology: dict[str, Any] | None = None
    leaderboard: list[dict[str, Any]]
    curves: dict[str, dict[str, Any]]
    correlation: AnalyticsCorrelationModel
    market_exposure: dict[str, dict[str, Any]]
    risk_exposure: AnalyticsRiskExposureModel
    strategy_readiness: list[dict[str, Any]] | None = None


class TradesResponse(_FlexibleModel):
    """``/api/v1/trades`` (``TradesPayload``): the closed/open trade journal."""

    window: str
    deploy_epoch: DeployEpochModel
    status: str
    strategy: str | None
    count: int
    total_available: int
    duplicate_trade_ids_disambiguated: int
    summary_by_strategy: dict[str, dict[str, Any]]
    trades: list[dict[str, Any]]


class V2OrderLedgerSummaryModel(_FlexibleModel):
    present: bool
    observed_at_ms: int | None
    total_events: int
    open_orders_count: int
    net_positions_count: int
    last_reconciliation_ok: bool | None
    last_reconciliation_breaches_count: int


class V2MarketDataBusSummaryModel(_FlexibleModel):
    present: bool
    seq: int
    ts_ms: int | None
    ws_connected: bool
    reconnect_count: int
    dropped_messages: int
    coins_count: int
    stale_coins_count: int
    stale_coins: list[str]


class V2LowLatencyRunnerSummaryModel(_FlexibleModel):
    present: bool
    observed_at_ms: int | None
    status: str | None
    halted: bool
    halt_reason: str | None
    mm_quotes_refreshed: int
    stale_quotes_cancelled: int
    cycle_latency_us: float | None
    active_quotes_count: int


class V2ArchitectureResponse(_FlexibleModel):
    """``/api/v1/v2/architecture`` (``V2ArchitecturePayload``)."""

    observed_at_utc: str
    order_ledger: V2OrderLedgerSummaryModel
    market_data_bus: V2MarketDataBusSummaryModel
    low_latency_runner: V2LowLatencyRunnerSummaryModel


class PortfolioPositionModel(_FlexibleModel):
    """One open position in the shared schema of ``/api/v1/portfolios`` (``PortfolioPosition``)."""

    label: str
    side: str | None
    notional_usd: float | None
    signed_notional_usd: float | None
    entry_px: float | None
    mark_px: float | None
    pnl_usd: float | None
    apr_pct: float | None
    hours_held: float | None
    opened_ms: int | None
    weight_pct: float | None
    venue: str | None
    live: bool | None = None


class PortfolioCurveModel(_FlexibleModel):
    dates: list[str]
    return_pct: list[float]


class PortfolioPromotionModel(_FlexibleModel):
    """Promotion Gate of a virtual ``pf_*`` portfolio against the live fund (read only)."""

    baseline: str
    days: int
    min_days: int
    first_day: str | None
    last_day: str | None
    delta_excess_usd: float
    mean_daily_delta_usd: float | None
    ci95_usd: list[float] | None
    delta_without_best_day_usd: float | None
    stressed_delta_usd: float
    max_drawdown_pct: float
    ready: bool
    blockers: list[str]


class PortfolioCompareRowModel(_FlexibleModel):
    """One running portfolio on the comparison page (``PortfolioCompareRow``)."""

    id: str
    name: str
    category: str
    group: str
    mode: str
    is_experimental: bool
    status: str
    last_update_ms: int | None
    equity_usd: float | None
    net_equity_usd: float | None = None
    starting_capital_usd: float | None = None
    pnl_usd: float | None
    return_pct: float | None
    return_gross_pct: float | None = None
    return_7d_pct: float | None
    apy_pct: float | None
    excess_vs_tier0_pct: float | None
    sharpe: float | None
    sortino: float | None
    max_drawdown_pct: float | None
    current_drawdown_pct: float | None
    positive_days_pct: float | None
    days_tracked: int
    fund_weight_pct: float | None
    positions_count: int
    gross_exposure_usd: float | None
    net_exposure_usd: float | None
    open_pnl_usd: float | None
    positions: list[PortfolioPositionModel]
    positions_truncated: bool
    curve: PortfolioCurveModel | None
    pnl_basis: str | None = None
    promotion: PortfolioPromotionModel | None = None


class PortfolioBenchmarkModel(_FlexibleModel):
    id: str
    name: str
    kind: str
    apr_pct: float | None = None
    return_pct: float | None
    curve: PortfolioCurveModel


class PortfolioCompareSummaryModel(_FlexibleModel):
    portfolios: int
    running: int
    open_positions: int
    best_id: str | None


class PortfolioCompareResponse(_FlexibleModel):
    """``/api/v1/portfolios`` (``PortfolioComparePayload``): every running portfolio side by side."""

    generated_at_utc: str
    stale_after_hours: float
    summary: PortfolioCompareSummaryModel
    portfolios: list[PortfolioCompareRowModel]
    benchmarks: list[PortfolioBenchmarkModel]
    trial: dict[str, Any] | None
    ai_arena: dict[str, Any] | None = None
    v6_study: dict[str, Any] | None = None
    gaps: list[str]


class PortfolioDetailSpecModel(_FlexibleModel):
    name: str
    allocator: str
    description: str
    enabled: bool
    capital_usd: float | None
    limits: dict[str, Any] | None


class PortfolioDetailStateModel(_FlexibleModel):
    """Normalized Autopilot state of one fund portfolio; only the fields the portfolio page reads are typed."""

    last_tick_ms: int | None = None
    last_rebalance_ms: int | None = None
    rebalances_count: int | None = None
    sleeves: list[dict[str, Any]] | None = None
    target_weights: dict[str, float] | None = None
    actual_weights: dict[str, float] | None = None
    sleeve_allocations_usd: dict[str, float] | None = None
    risk_telemetry: dict[str, Any] | None = None


class PortfolioRebalanceRecordModel(_FlexibleModel):
    tick_ms: int | None = None
    observed_at_utc: str | None = None
    reason: str | None = None
    trigger_reason: str | None = None
    max_drift_pct: float | None = None
    turnover_pct: float | None = None
    turnover_usd: float | None = None
    cost_usd: float | None = None
    risk_limit: str | None = None
    risk_coin: str | None = None
    risk_value_pct: float | None = None
    risk_limit_pct: float | None = None


class PortfolioDetailResponse(_FlexibleModel):
    """``/api/v1/portfolios/{portfolio_id}`` (``PortfolioDetailPayload``): one fund portfolio in full."""

    id: str
    portfolio_id: str
    is_primary: bool
    spec: PortfolioDetailSpecModel | None
    row: PortfolioCompareRowModel
    state: PortfolioDetailStateModel | None
    risk_watch: dict[str, Any] | None
    ticks: list[dict[str, Any]]
    rebalances: list[PortfolioRebalanceRecordModel]
