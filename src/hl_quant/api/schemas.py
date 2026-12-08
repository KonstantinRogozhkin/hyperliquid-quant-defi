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


class DoctorDiagnosticsResponse(_FlexibleModel):
    generated_at_utc: str
    window: str
    deploy_epoch: DeployEpochModel
    overall_status: str
    summary: DoctorSummaryModel
    checks: list[DoctorCheckModel] = Field(default_factory=list)
    invariants_summary: dict[str, Any] = Field(default_factory=dict)
    invariants: list[SystemInvariantModel] = Field(default_factory=list)
    active_anomalies: list[ActiveAnomalyModel] = Field(default_factory=list)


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
