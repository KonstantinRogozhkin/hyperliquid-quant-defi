// Generated from the FastAPI OpenAPI schema by scripts/ops/generate_ts_types.py. Do not edit by hand:
// change the Pydantic model in src/hl_quant/api/schemas.py and run `make update-api-types`.

import type {
  ActiveAnomaly,
  AiArenaPayload,
  AnalyticsCurve,
  AnalyticsFactorExposure,
  AnalyticsStrategyReadinessRow,
  AutopilotSleeveRow,
  AutopilotState,
  AutopilotTrial,
  BridgeDataCompleteness,
  ForwardPaperVenueHealth,
  FundPositionRow,
  InvariantsSummary,
  LeaderboardRow,
  MmFeatureHealth,
  MmFillToxicityMatrix,
  MmTestnetLive,
  MmVenueFeeViability,
  PaperRiskWatch,
  PaybackBorosLockRow,
  PaybackChurnRow,
  PaybackClosedDealRow,
  PaybackClosedSummaryRow,
  PaybackGoLiveCriterion,
  PaybackOpenPositionRow,
  PaybackStrategyRow,
  PortfolioV6Study,
  RiskConcentrationRow,
  StrategyLeverageRow,
  SystemInvariantItem,
  Tier0BenchmarkSummary,
  TradeStrategySummary,
  UwCryptoProxyGex,
  UwEarningsEvent,
  UwEtfGex,
  UwHardToBorrowTicker,
  UwVintageAuditDataset,
} from "./types";

/** `/api/v1/allora/status`: read-only Allora Forge worker & on-chain submission status. */
export interface AlloraStatusPayload {
  available: boolean;
  /** `ok`, `degraded`, `local_only`, or `unconfigured`. */
  status: string;
  network: string;
  rest_url: string;
  window_hours: number;
  queried_at_utc: string;
  stale: boolean;
  local_state_present: boolean;
  summary: AlloraSummary;
  topics: AlloraTopicStatus[];
}

/** Aggregated on-chain counters across all tracked Allora topics. */
export interface AlloraSummary {
  topics_total: number;
  topics_watched: number;
  topics_active: number;
  topics_with_errors: number;
  confirmed_txs: number;
  failed_txs: number;
  confirmed_unique_nonces: number;
  confirmed_per_hour: number;
}

/** Status snapshot for a single Allora 15m volatility topic. */
export interface AlloraTopicStatus {
  name: string;
  asset: string;
  topic_id: number;
  network: string;
  worker_address: string | null;
  confirmed_txs: number;
  failed_txs: number;
  confirmed_unique_nonces: number;
  confirmed_per_hour: number;
  latest_confirmed_nonce: number | null;
  latest_confirmed_at_utc: string | null;
  truncated: boolean;
  pred_15m_vol: number | null;
  predicted_at_utc: string | null;
  model_r2_oos: number | null;
  model_qlike_oos: number | null;
  model_composite_oos: number | null;
  nonlinear_backend: string | null;
  query_error: string | null;
}

export interface AnalyticsCorrelation {
  ids: string[];
  labels?: Record<string, string>;
  matrix: Array<Array<number | null>>;
  overlap_days: number;
}

/** `/api/v1/analytics` (`AnalyticsPayload`): desk leaderboard, curves, correlation and risk. */
export interface AnalyticsPayload {
  generated_at_utc: string;
  window?: string;
  window_applied?: boolean;
  deploy_epoch?: DeployEpochInfo;
  tier0_benchmark?: Tier0BenchmarkSummary | null;
  methodology?: Record<string, unknown>;
  leaderboard: LeaderboardRow[];
  curves: Record<string, AnalyticsCurve>;
  correlation: AnalyticsCorrelation;
  market_exposure: Record<string, AnalyticsFactorExposure>;
  risk_exposure: AnalyticsRiskExposure;
  strategy_readiness?: AnalyticsStrategyReadinessRow[];
}

export interface AnalyticsRiskExposure {
  leverage_by_strategy: StrategyLeverageRow[];
  venue_concentration: RiskConcentrationRow[];
  asset_tier_concentration: RiskConcentrationRow[];
  total_nav_guard_triggers: number;
}

export interface BridgeComponents {
  universe_mismatch_bps: number;
  partial_alo_unhedged_delta_bps: number;
  unattributed_bps?: number;
  adverse_markout_vs_paper_fill_bps: number;
  orphan_or_illiquid_book_gaps_bps: number;
  fee_and_rebate_diff_bps: number;
  funding_timing_diff_bps: number;
}

export interface BridgeOffender {
  coin: string;
  impact_bps: number;
  net_pnl_usd: number;
  root_cause: string;
}

export interface BuildInfo {
  service: string;
  sha: string;
  built_at: string;
}

export interface DeployEpochInfo {
  build_sha: string;
  epoch_id: string;
  started_at_utc: string | null;
  cutoff_ms: number;
  source: string;
}

export interface DeployEpochSegment {
  fees_coverage_complete?: boolean | null;
  attributed_sleeve_fees_usd?: number | null;
  epoch_id?: string | null;
  build_sha?: string | null;
  config_hash?: string | null;
  started_at_utc?: string | null;
  ended_at_utc?: string | null;
  start_ms?: number | null;
  end_ms?: number | null;
  duration_hours?: number | null;
  meets_min_duration?: boolean | null;
  ticks_count?: number | null;
  trades_count?: number | null;
  net_pnl_usd?: number | null;
  fees_usd?: number | null;
  return_pct?: number | null;
  sharpe?: number | null;
  max_dd_pct?: number | null;
  [key: string]: unknown;
}

export interface DeployEpochsComparison {
  current_build_sha?: string | null;
  api_build_sha?: string | null;
  min_epoch_hours?: number | null;
  current_epoch_hours?: number | null;
  current_epoch_net_pnl_usd?: number | null;
  prior_epochs_net_pnl_usd?: number | null;
  is_clean_post_deploy_sample?: boolean | null;
  portfolio_summary?: DeployEpochsPortfolioSummary | null;
  sleeves?: Record<string, SleeveDeployEpochSummary>;
  autopilot?: SleeveDeployEpochSummary | null;
}

export interface DeployEpochsPortfolioSummary {
  current_build_sha?: string | null;
  api_build_sha?: string | null;
  current_epoch_hours?: number | null;
  current_epoch_net_pnl_usd?: number | null;
  prior_epochs_net_pnl_usd?: number | null;
  current_epoch_fees_usd?: number | null;
  current_epoch_fee_coverage?: string | null;
  current_epoch_sleeves_fees_usd?: number | null;
  current_epoch_attributed_sleeve_fees_usd?: number | null;
  prior_epochs_fees_usd?: number | null;
  current_epoch_trades_count?: number | null;
  prior_epochs_trades_count?: number | null;
  active_sleeves_in_current_epoch?: number | null;
  sleeves_with_prior_epochs?: number | null;
  excluded_experimental_sleeves?: string[] | null;
  is_clean_post_deploy_sample?: boolean | null;
}

export interface DoctorCheckItem {
  check_id: string;
  category: string;
  /** `OK`, `WARN` or `CRIT`. */
  status: string;
  summary: string;
  metric_value: number | string | null;
  threshold: number | string | null;
  affected_strategies: string[];
  hint: string;
  evidence: Record<string, unknown>;
}

export interface DoctorDiagnosticsPayload {
  generated_at_utc: string;
  window: string;
  deploy_epoch: DeployEpochInfo;
  deploy_epochs?: DeployEpochsComparison | null;
  /** `OK`, `WARN` or `CRIT`. */
  overall_status: string;
  summary: DoctorSummary;
  checks: DoctorCheckItem[];
  invariants_summary?: InvariantsSummary;
  invariants?: SystemInvariantItem[];
  active_anomalies?: ActiveAnomaly[];
  unattributed_pnl_threshold_usd?: number | null;
}

export interface DoctorSummary {
  total_checks: number;
  ok: number;
  warn: number;
  crit: number;
}

/** One isolated 48h forward-paper OOS candidate (0% capital, outside PAP registry). */
export interface ForwardPaperCandidate {
  candidate_id: string;
  label_en?: string | null;
  label_ru?: string | null;
  venues: string[];
  rebalance_hours: number;
  group?: string | null;
  rank?: number | null;
  tier?: string | null;
  division?: string | null;
  pipeline_route?: string | null;
  target_phase?: string | null;
  family?: string | null;
  research_sharpe?: number | null;
  status: string;
  capital_weight_pct: number;
  isolated_from_capital: boolean;
  initial_capital_usd: number;
  nav_usd: number;
  maker_nav_usd: number;
  net_return_pct: number;
  maker_return_pct: number;
  fee_drag_pct: number;
  funding_pnl_usd: number;
  ann_sharpe?: number | null;
  max_dd_pct: number;
  corr_with_pap?: number | null;
  live_hours: number;
  rebalance_cycles: number;
  /** Rebalances with a trade or an open book: the only ones the gate counts towards `target_cycles`. */
  traded_cycles?: number | null;
  target_cycles: number;
  /** Above 1: the signal was corrected and the track restarted; results of the older signal are kept apart. */
  signal_version?: number | null;
  active_positions: number;
  gross_exposure_pct: number;
  last_rebalance_utc?: string | null;
  next_rebalance_utc?: string | null;
  gate_ready: boolean;
}

/** Read-only summary of isolated forward-paper OOS candidates shown on Strategy Pipeline. */
export interface ForwardPaperSummary {
  schema?: string | null;
  updated_at_utc?: string | null;
  isolated_from_capital: boolean;
  capital_weight_pct: number;
  current_market_phase?: string | null;
  current_market_phase_raw?: string | null;
  venue_health: Record<string, ForwardPaperVenueHealth>;
  candidates: ForwardPaperCandidate[];
}

/** One virtual fund portfolio of the last portfolio run (`hl_portfolios/last_run.json` + its state). */
export interface FundPortfolioHealth {
  status: string;
  last_tick_ms: number | null;
  net_equity_usd: number | null;
  net_return_pct: number | null;
  below_hwm_pct: number | null;
  tick_seconds: number | null;
}

/** `fund_portfolios` of `/overview`: `None` before the first portfolio run. */
export interface FundPortfoliosSummary {
  last_run_ms: number | null;
  portfolios: Record<string, FundPortfolioHealth>;
}

export interface HorizonCalibrationAudit {
  quote_lifetime_p50_sec: number | null;
  calibration_window_sec: number | null;
  horizon_to_calib_ratio: number | null;
  status: string;
}

export interface MmDiagnosticsPayload {
  strategy_id: string;
  mode: string;
  total_coins: number;
  universe_coins_count?: number | null;
  active_coins_count: number;
  paused_coins_count: number;
  dominant_pause_reason?: string | null;
  pause_reasons_breakdown?: Record<string, number>;
  active_quoting_ratio: number;
  tkan_health: TkanHealth;
  feature_health?: MmFeatureHealth | null;
  venue_fee_viability: Record<string, MmVenueFeeViability>;
  horizon_calibration_audit: HorizonCalibrationAudit;
  universe_selector_audit: UniverseSelectorAuditItem[];
  fill_toxicity_matrix: MmFillToxicityMatrix;
  /** Live P&L of the MM's own Testnet sub-account (`null` until the `mm_testnet_live` job has run). */
  testnet_live?: MmTestnetLive | null;
}

export interface PaybackGoLiveGate {
  ready_for_mainnet: boolean;
  passed_count: number;
  total_count: number;
  readiness_pct: number;
  summary_en: string;
  summary_ru: string;
  criteria: PaybackGoLiveCriterion[];
}

/** `/api/v1/payback` (`PaybackPayload`); also the `payback` block of `/overview`. */
export interface PaybackPayload {
  generated_at_utc: string;
  primary_strategy_id: string;
  strategies: PaybackStrategyRow[];
  /** Positions of the paper books, each in its own dollars. */
  open_positions: PaybackOpenPositionRow[];
  /** What the fund holds, in fund dollars. Absent on an older backend; `[]` when it holds nothing. */
  fund_positions?: FundPositionRow[];
  churn_detectors: PaybackChurnRow[];
  closed_summary?: PaybackClosedSummaryRow[];
  recent_closed_deals?: PaybackClosedDealRow[];
  boros_locks?: PaybackBorosLockRow[];
  go_live_gate?: PaybackGoLiveGate;
}

export interface PortfolioBenchmark {
  id: string;
  name: string;
  /** `tier0` or `buy_and_hold`. */
  kind: string;
  apr_pct?: number | null;
  return_pct: number | null;
  curve: PortfolioCurve;
}

/** `/api/v1/portfolios` (`PortfolioComparePayload`): every running portfolio side by side. */
export interface PortfolioComparePayload {
  generated_at_utc: string;
  stale_after_hours: number;
  summary: PortfolioCompareSummary;
  portfolios: PortfolioCompareRow[];
  benchmarks: PortfolioBenchmark[];
  trial: AutopilotTrial | null;
  ai_arena?: AiArenaPayload | null;
  v6_study?: PortfolioV6Study;
  gaps: string[];
}

/** One running portfolio on the comparison page (`PortfolioCompareRow`). */
export interface PortfolioCompareRow {
  id: string;
  name: string;
  category: string;
  /** `PortfolioGroup`: `fund`, `fund_sleeve`, `live`, `book` or `sandbox`. */
  group: string;
  mode: string;
  is_experimental: boolean;
  /** `PortfolioStatus`: `running`, `paused`, `stale` or `unknown`. */
  status: string;
  last_update_ms: number | null;
  equity_usd: number | null;
  net_equity_usd?: number | null;
  starting_capital_usd?: number | null;
  pnl_usd: number | null;
  return_pct: number | null;
  return_gross_pct?: number | null;
  return_7d_pct: number | null;
  apy_pct: number | null;
  excess_vs_tier0_pct: number | null;
  sharpe: number | null;
  sortino: number | null;
  max_drawdown_pct: number | null;
  current_drawdown_pct: number | null;
  positive_days_pct: number | null;
  days_tracked: number;
  fund_weight_pct: number | null;
  positions_count: number;
  gross_exposure_usd: number | null;
  net_exposure_usd: number | null;
  open_pnl_usd: number | null;
  positions: PortfolioPosition[];
  positions_truncated: boolean;
  curve: PortfolioCurve | null;
  /** Set once the live overlay is applied (see `PortfolioPnlBasis`). */
  pnl_basis?: string | null;
  /** Virtual fund portfolios (`pf_*`) only: Promotion Gate against the live fund. Read only. */
  promotion?: PortfolioPromotion | null;
}

export interface PortfolioCompareSummary {
  portfolios: number;
  running: number;
  open_positions: number;
  best_id: string | null;
}

export interface PortfolioCurve {
  dates: string[];
  return_pct: number[];
}

/**
 * `/api/v1/portfolios/{portfolio_id}` (`PortfolioDetailPayload`): one fund portfolio
 * (`autopilot` or `pf_<id>`) in full.
 */
export interface PortfolioDetailPayload {
  id: string;
  portfolio_id: string;
  is_primary: boolean;
  spec: PortfolioDetailSpec | null;
  row: PortfolioCompareRow;
  state: PortfolioDetailState | null;
  /** Minute loss-budget estimate of the portfolio (`risk_watch.json` without private fallback prices). */
  risk_watch: PaperRiskWatch | null;
  ticks: Record<string, unknown>[];
  rebalances: PortfolioRebalanceRecord[];
}

export interface PortfolioDetailSpec {
  name: string;
  allocator: string;
  description: string;
  enabled: boolean;
  capital_usd: number | null;
  limits: Record<string, number | boolean | string> | null;
}

/** Normalized Autopilot state of one fund portfolio; only the fields the portfolio page reads are typed. */
export interface PortfolioDetailState {
  last_tick_ms?: number | null;
  last_rebalance_ms?: number | null;
  rebalances_count?: number | null;
  sleeves?: AutopilotSleeveRow[];
  /** Fractions of equity (0.12 = 12%). */
  target_weights?: Record<string, number>;
  actual_weights?: Record<string, number>;
  sleeve_allocations_usd?: Record<string, number>;
  risk_telemetry?: AutopilotState["risk_telemetry"];
  [key: string]: unknown;
}

/** One open position in the shared schema of `/api/v1/portfolios` (`PortfolioPosition`). */
export interface PortfolioPosition {
  label: string;
  side: string | null;
  notional_usd: number | null;
  signed_notional_usd: number | null;
  entry_px: number | null;
  mark_px: number | null;
  pnl_usd: number | null;
  apr_pct: number | null;
  hours_held: number | null;
  opened_ms: number | null;
  weight_pct: number | null;
  venue: string | null;
  /** Set once the live overlay is applied: true = live price, false = last tick's price. */
  live?: boolean | null;
}

/**
 * Promotion Gate of a virtual `pf_*` portfolio: its daily excess over Tier-0 minus the live fund's, on the
 * completed UTC days both cover, scored with the forward trial's rule. `ready` never switches the fund.
 */
export interface PortfolioPromotion {
  baseline: string;
  days: number;
  min_days: number;
  first_day: string | null;
  last_day: string | null;
  delta_excess_usd: number;
  mean_daily_delta_usd: number | null;
  ci95_usd: [number, number] | null;
  delta_without_best_day_usd: number | null;
  stressed_delta_usd: number;
  max_drawdown_pct: number;
  ready: boolean;
  /** `collecting`, `ci_not_above_zero`, `depends_on_best_day`, `drawdown`, `fails_double_costs`. */
  blockers: string[];
}

/** One row of a fund portfolio's `rebalances.jsonl`. */
export interface PortfolioRebalanceRecord {
  tick_ms?: number | null;
  observed_at_utc?: string | null;
  reason?: string | null;
  trigger_reason?: string | null;
  max_drift_pct?: number | null;
  turnover_pct?: number | null;
  turnover_usd?: number | null;
  cost_usd?: number | null;
  /** The limit a `paper_risk_budget` cut hit, its coin if any, and the held share against the limit, % of NAV. */
  risk_limit?: string | null;
  risk_coin?: string | null;
  risk_value_pct?: number | null;
  risk_limit_pct?: number | null;
  [key: string]: unknown;
}

export interface ReconciliationBridgePayload {
  window: string;
  requested_window: string;
  effective_window: string;
  window_applied: boolean;
  window_note: string | null;
  paper_source?: string | null;
  deploy_epoch: DeployEpochInfo;
  strategy_id: string;
  mode: string;
  paper_return_bps: number;
  live_return_bps: number;
  total_tracking_diff_bps: number;
  bridge_components_bps: BridgeComponents;
  /** Keys of `bridge_components_bps` that are 0 because nobody measures them, not because they are 0. */
  not_measured_components: string[];
  worst_offenders: BridgeOffender[];
  data_completeness: BridgeDataCompleteness;
}

export interface SleeveDeployEpochSummary {
  strategy_id?: string | null;
  current_epoch?: DeployEpochSegment | null;
  prior_epochs?: DeployEpochSegment[];
  filtered_short_epochs_count?: number | null;
  epoch_delta_vs_prior?: Record<string, unknown>;
}

export interface SystemHealthAlert {
  check_id: string;
  status: string;
  summary: string;
}

export interface SystemHealthFlags {
  /** `OK`, `WARN` or `CRIT`. */
  overall_status: string;
  summary: DoctorSummary;
  invariants_summary?: Partial<InvariantsSummary> & Record<string, unknown>;
  active_alerts: SystemHealthAlert[];
}

export interface TkanHealth {
  weights_artifact_loaded: boolean;
  warmup_progress_pct: number;
  inference_p99_us: number | null;
  rolling_ic_1s: number | null;
  rolling_ic_5s: number | null;
  active_tilt_p90_bps: number;
  tilt_std_bps: number;
  ic_by_coin: Record<string, number>;
  decayed_coins?: string[];
}

export interface TradeTimelineResponse {
  trade_id: string;
  strategy_id: string;
  pair: string;
  status: string;
  source?: string;
  snapshots: TradeTimelineSnapshot[];
}

export interface TradeTimelineSnapshot {
  t_plus_h: number;
  ts_ms?: number | null;
  observed_at_utc?: string | null;
  spot_1h_apr?: number | null;
  ewma_24h_apr?: number | null;
  fixed_yu_apr?: number | null;
  px_long?: number | null;
  px_short?: number | null;
  cum_funding_usd: number;
  cum_fees_usd: number;
  net_pnl_usd: number;
  event?: string | null;
}

/** `/api/v1/trades` (`TradesPayload`): the closed/open trade journal. */
export interface TradesPayload {
  window: string;
  deploy_epoch: DeployEpochInfo;
  /** The requested filter: `closed`, `open` or `all`. */
  status: string;
  strategy: string | null;
  count: number;
  total_available: number;
  duplicate_trade_ids_disambiguated: number;
  summary_by_strategy: Record<string, TradeStrategySummary>;
  trades: Record<string, unknown>[];
}

export interface UniverseSelectorAuditItem {
  coin: string;
  paused: boolean;
  pause_reason: string | null;
  active_quoting_uptime_pct: number;
  avg_half_spread_bps: number | null;
  median_book_spread_bps?: number | null;
  calibration_ok: boolean | null;
}

/** Read-only summary of Unusual Whales daily feed, vintage revision audit, and HIP-3 guards. */
export interface UwFeedSummary {
  schema?: string | null;
  status: string;
  updated_at_utc?: string | null;
  tickers_fetched: number;
  errors_count: number;
  crypto_proxy_gex?: UwCryptoProxyGex | null;
  etf_gex?: UwEtfGex | null;
  vintage_audit: Record<string, UwVintageAuditDataset>;
  active_earnings_blackouts: UwEarningsEvent[];
  hard_to_borrow_tickers: UwHardToBorrowTicker[];
  upcoming_earnings: UwEarningsEvent[];
}

/** `/api/v1/v2/architecture` (`V2ArchitecturePayload`). */
export interface V2ArchitecturePayload {
  observed_at_utc: string;
  order_ledger: V2OrderLedgerSummary;
  market_data_bus: V2MarketDataBusSummary;
  low_latency_runner: V2LowLatencyRunnerSummary;
}

export interface V2LowLatencyRunnerSummary {
  present: boolean;
  observed_at_ms: number | null;
  status: string | null;
  halted: boolean;
  halt_reason: string | null;
  mm_quotes_refreshed: number;
  stale_quotes_cancelled: number;
  cycle_latency_us: number | null;
  active_quotes_count: number;
}

export interface V2MarketDataBusSummary {
  present: boolean;
  seq: number;
  ts_ms: number | null;
  ws_connected: boolean;
  reconnect_count: number;
  dropped_messages: number;
  coins_count: number;
  stale_coins_count: number;
  stale_coins: string[];
}

export interface V2OrderLedgerSummary {
  present: boolean;
  observed_at_ms: number | null;
  total_events: number;
  open_orders_count: number;
  net_positions_count: number;
  last_reconciliation_ok: boolean | null;
  last_reconciliation_breaches_count: number;
}
