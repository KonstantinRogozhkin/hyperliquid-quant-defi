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


class V2ShadowDecisionModel(_FlexibleModel):
    candidate_id: str | None = None
    verdict: str | None = None
    approved: bool | None = None
    reasons: list[str] | None = None
    paired_tstat: float | None = None
    sharpe_delta: float | None = None
    sharpe_delta_ready: bool | None = None


class V2ShadowRunnerSummaryModel(_FlexibleModel):
    present: bool = False
    observed_at_ms: int | None = None
    strategy_id: str | None = None
    active_config_version: str | None = None
    active_config_sha256: str | None = None
    build_sha: str | None = None
    candidates_count: int = 0
    approved_count: int = 0
    control_migrated_from_legacy: bool | None = None
    decisions: list[V2ShadowDecisionModel] = Field(default_factory=list)
