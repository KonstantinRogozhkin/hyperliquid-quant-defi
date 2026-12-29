export type WorkspaceId =
  | "home"
  | "wallet"
  | "portfolio"
  | "portfolios"
  | "ai_arena"
  | "wiki"
  | "radar"
  | "strategies"
  | "pipeline"
  | "analytics"
  | "lab"
  | "changelog"
  | "activity"
  | "api"
  | "system";

export interface CircuitBreakerReason {
  source?: string;
  code?: string;
  detail?: string;
}

export interface FundBreakerState {
  tripped: boolean;
  reasons?: CircuitBreakerReason[];
  tripped_at_ms?: number;
  cooldown_until_ms?: number;
}

export interface CircuitBreakerState {
  tripped: boolean;
  severity: "ok" | "degraded" | "halted" | string;
  manual_ack_required?: boolean;
  reasons?: CircuitBreakerReason[];
  tripped_at_ms?: number;
  cooldown_until_ms?: number;
  market_cooldown_until_ms?: number;
  market_cooldown_reasons?: CircuitBreakerReason[];
  /** The same trip without the reasons of the Testnet account; absent in payloads before Dec 24, 2026. */
  fund?: FundBreakerState;
  evaluated_at_ms?: number;
  evaluated_at_utc?: string;
  config_hash?: string;
}

export interface ReconciliationSummary {
  ok: boolean;
  breaches?: string[];
  total_pos_drift_usd?: number;
  local_equity_usd?: number;
  exchange_equity_usd?: number;
  equity_drift_usd?: number;
  equity_drift_pct?: number;
  observed_at_ms?: number;
  observed_at_utc?: string;
}

export interface BuildInfo {
  service: string;
  sha: string;
  built_at: string;
}

export interface StrategyUpdateItem {
  ts_ms: number;
  observed_at_utc: string;
  strategy_id: string;
  category: string;
  title_en: string;
  title_ru: string;
}

/** Share of checks with its sample size and 95% interval. */
export interface DryRunShare {
  hits: number;
  n: number;
  share_pct: number | null;
  interval_95_pct: [number, number] | null;
}

/** Dry-run canary behind a strategy: what its orders would have done at real size. Nothing is sent. */
export interface ExecutionDryRun {
  last_tick_ms: number;
  halted: boolean;
  halt_reason: string;
  open_pairs: number;
  sessions: number;
  pairs_opened: number;
  pairs_closed: number;
  both_legs_maker: DryRunShare;
  opens_missed: DryRunShare;
  maker_share_by_venue: { hyperliquid: DryRunShare; bybit: DryRunShare };
  mean_cost_bps: number | null;
  mean_paper_cost_bps: number | null;
  mean_cost_minus_paper_bps: number | null;
}

export interface StrategyDetailPayload {
  id: string;
  name: string;
  summary: LeaderboardRow;
  mandate: {
    max_leverage?: string;
    max_dd_pct?: string;
    venue_caps?: string;
    redemption_window_en?: string;
    redemption_window_ru?: string;
    fee_structure?: string;
  };
  series: Array<{
    date: string;
    gross_share_price: number | null;
    net_share_price: number | null;
    phase: string;
  }>;
  positions: Array<Record<string, unknown>>;
  liquidity_ladder?: {
    total_usd: number;
    t0_instant_usd: number;
    t0_instant_pct: number;
    t1h_liquid_usd: number;
    t1h_liquid_pct: number;
    t4d_locked_usd: number;
    t4d_locked_pct: number;
  } | null;
  execution_dry_run?: ExecutionDryRun | null;
  updates: StrategyUpdateItem[];
}

export interface ArtifactFreshness {
  exists: boolean;
  path: string;
  updated_at_utc: string | null;
  age_minutes: number | null;
  expected_sla_minutes?: number;
  is_stale?: boolean;
  disabled?: boolean;
}

export interface WorkerJobStatus {
  name: string;
  job_id?: string;
  strategy_id?: string;
  mode?: string;
  plane?: string;
  in_process?: boolean;
  detail?: Record<string, unknown> | string | null;
  description: string;
  cron_expr: string;
  readonly: boolean;
  enabled: boolean;
  status_reason: string;
  state: string;
  process_status?: string;
  domain_sla_status?: "ok" | "violated" | "idle" | "disabled" | string;
  expected_cron_window?: string;
  last_run_utc?: string | null;
  phase_lag_sec?: number | null;
  /** True when the last run started off-slot by design, so its phase lag is informational only. */
  phase_check_exempt?: boolean;
  /** Why the last run started: "cron" | "risk_watch" | "deferred_retry" | "bootstrap" | "manual" | "live_stop". */
  last_trigger?: string | null;
  noop_consecutive_runs?: number;
  last_started_at_utc: string | null;
  last_finished_at_utc: string | null;
  last_exit_code: number | null;
  last_duration_s: number | null;
  last_error?: string | null;
  runs_ok: number;
  runs_failed: number;
  alerted_failed?: boolean;
  last_failure_alert_utc?: string | null;
  /** Runs of only a part of the job (one book's stops, one portfolio), by label; they never change the fields above. */
  partial_runs?: Record<string, Partial<WorkerJobStatus>>;
  next_run_utc: string;
}

export interface WorkerPlaneStatus {
  started_at_utc?: string;
  heartbeat_utc?: string;
  in_process_heartbeat_utc?: string | null;
  build_sha?: string | null;
  jobs_count?: number;
  [key: string]: unknown;
}

export interface WorkerStatus {
  service: string;
  plane?: string;
  planes?: Record<string, WorkerPlaneStatus>;
  env_profile?: string | null;
  build_sha: string;
  started_at_utc: string;
  heartbeat_utc: string;
  telegram_enabled: boolean;
  testnet_execution_enabled: boolean;
  jobs: WorkerJobStatus[];
}

export interface Hip3PersistenceRow {
  base_symbol: string;
  short_symbol: string;
  long_symbol: string;
  ticks_seen: number;
  active_in_latest_tick?: boolean;
  ticks_since_last_seen?: number;
  raw_apr_streak: number;
  clean_streak: number;
  direction_flips?: number;
  latest_apr_pct: number;
  median_apr_pct: number;
  median_oracle_div_bps: number;
  both_growth_mode: boolean;
  any_only_isolated: boolean;
}

export interface PaperPositionRow {
  coin: string;
  hl_weight: number;
  cex_weight: number;
  cex_venue: string;
  cex_legs?: Record<string, number>;
  last_hl_px: number | null;
  l2_spread_bps: number | null;
  cum_pnl_usd: number;
}

export type MetamodelPosition = PaperPositionRow;

export interface TestnetAuditRecord {
  ts_ms: number;
  observed_at_utc: string | null;
  status: string;
  /** `leg_reconciliation`: the orders that evened out the legs after a cycle. Absent on the cycle itself. */
  event?: string;
  mode?: string;
  derisk_mode?: string | null;
  violations: string[];
  cancelled_count: number;
  placed_count: number;
  total_notional_usd: number;
  high_water_mark_usd: number;
  equity_usd?: number | null;
  free_margin_usd?: number | null;
  drawdown_pct?: number | null;
  orphan_notional_usd?: number | null;
  capital_base_usd?: number | null;
  capital_loss_pct?: number | null;
  orphan_unwind_count?: number;
  blocked_isolated_coins: string[];
  blocked_leverage_coins?: string[];
  cancel_failed_coins?: string[];
  oracle_band_blocked_coins?: string[];
  thin_book_blocked_coins?: string[];
  rejected_count?: number;
  foreign_coins?: string[];
  skipped_unquoted_coins?: string[];
  orphan_positions?: Record<string, number> | null;
  surveillance_meta?: Record<string, unknown> | null;
}

export interface TestnetRiskSnapshot {
  observed_at_ms?: number;
  observed_at_utc?: string | null;
  equity_usd: number;
  oracle_adjusted_equity_usd?: number;
  free_margin_usd: number;
  high_water_mark_usd: number;
  hwm_reanchored_at_ms?: number | null;
  peak_equity_usd?: number;
  drawdown_from_peak_pct?: number;
  max_drawdown_pct?: number;
  capital_base_usd?: number | null;
  capital_loss_pct?: number | null;
  capital_floor_loss_pct?: number | null;
  capital_floor_headroom_pct?: number | null;
  drawdown_pct: number;
  kill_switch_drawdown_pct?: number;
  drawdown_headroom_pct?: number;
  open_positions: number;
  unknown_books?: number;
  gross_notional_usd: number;
  gross_leverage: number | null;
  unrealized_pnl_mark_usd?: number;
  unrealized_pnl_oracle_usd?: number;
  mark_oracle_pnl_gap_usd?: number;
  mark_oracle_pnl_gap_pct?: number | null;
  max_mark_oracle_dev_pct: number;
  max_mark_oracle_dev_coin?: string | null;
  orphan_positions:
    | number
    | Record<
        string,
        {
          szi?: number;
          notional_usd?: number;
          unrealized_pnl_usd?: number;
          book?: string;
        }
      >;
  unmanaged_orphan_positions?: number;
  orphan_notional_usd: number;
  orphan_unrealized_pnl_usd?: number;
  open_orders?: number;
  per_coin?: Array<Record<string, unknown>>;
}

export interface CoinAttributionRow {
  coin: string;
  position_sz: number;
  position_usd: number;
  entry_px: number | null;
  current_mid: number | null;
  leverage_mode: string;
  liq_px: number | null;
  liq_distance_pct: number | null;
  fills_count: number;
  fill_volume_usd: number;
  maker_share_pct: number;
  net_pnl_usd: number;
  vw_markout_bps: number | null;
  adl_rank_score: number | null;
}

export interface Hip3Opp {
  base_symbol: string;
  short_symbol: string;
  long_symbol: string;
  spread_apr_pct: number;
  net_apr_split_margin_pct?: number;
  oracle_divergence_bps: number;
  oracle_risk_warning: boolean;
  both_growth_mode: boolean;
  l2_slip_5k_bps: number | null;
  payback_hours_5k: number | null;
  min_growth_lock_days_left?: number | null;
}

export interface BorosMarket {
  market_id: number;
  name: string;
  symbol: string;
  underlying: string;
  is_spread_market: boolean;
  days_to_maturity: number;
  best_bid_apr_pct: number | null;
  best_ask_apr_pct: number | null;
  floating_apr_pct: number;
  fixed_minus_float_bid_pct: number | null;
  recommended_action: string;
  is_actionable?: boolean;
  collateral_symbol?: string;
}

export interface YieldStrategyRow {
  name: string;
  rate_type: string;
  gross_stacked_apr_pct: number;
  capital_efficiency_pct: number;
  net_deposit_apr_pct: number;
  spread_vs_hlp_pct: number;
  perp_leverage: number;
  liq_buffer_pct: number;
  key_risks: string;
}

export interface CrossDexOpp {
  coin: string;
  other_dex: string;
  direction: string;
  hl_apr_pct: number;
  other_apr_pct: number;
  spread_apr_pct: number;
  favorable_basis_bps: number;
  breakeven_hours: number | null;
  exec_basis_10k_bps?: number | null;
  l2_slip_10k_bps?: number | null;
  l2_slip_50k_bps?: number | null;
  depth_be_10k_h?: number | null;
  depth_50k_ok?: boolean;
  hl_vol_m?: number;
  oi_missing?: boolean;
}

export interface CrossDexPosition {
  coin: string;
  other_dex?: string;
  entry_type?: string;
  direction: string;
  leg_notional_usd: number;
  hours_held: number;
  entry_spread_apr_pct: number;
  entry_apr_pct?: number | null;
  live_spread_apr_pct: number;
  entry_l2_slip_bps: number;
  entry_exec_basis_bps: number;
  cum_funding_usd?: number;
  cum_basis_mtm_usd?: number;
  cum_cost_usd?: number;
  net_pnl_usd?: number;
}

export interface Hip3PaperPosition {
  base_symbol: string;
  short_symbol: string;
  long_symbol: string;
  short_dex: string;
  long_dex: string;
  both_growth_mode: boolean;
  any_only_isolated: boolean;
  margin_mode: string;
  leg_notional_usd: number;
  margin_locked_usd: number;
  hours_held: number;
  entry_spread_apr_pct: number;
  live_spread_apr_pct: number;
  live_oracle_div_bps: number;
  entry_l2_slip_bps: number;
  entry_exec_basis_bps: number;
  cum_funding_usd: number;
  cum_basis_mtm_usd: number;
  cum_cost_usd: number;
  net_pnl_usd: number;
  clean_streak: number;
}

export interface Hip3PaperState {
  starting_capital_usd: number;
  equity_usd: number;
  return_pct: number;
  margin_locked_usd: number;
  margin_utilization_pct: number;
  cum_funding_usd: number;
  cum_basis_mtm_usd: number;
  cum_costs_usd: number;
  observed_at_utc?: string;
  ny_session?: string;
  positions: Record<string, Hip3PaperPosition>;
  closed_pairs_count: number;
  payback_achieved_count: number;
}

export interface PaperTick {
  tick_hour_ms: number;
  equity_usd: number;
  net_pnl_usd: number;
  fund_pnl_usd: number;
  cost_pnl_usd: number;
  turnover: number;
}

export interface SettlementMeta {
  observed_at_ms?: number;
  bar_interval?: string;
  span_days?: number;
  total_settlement_events?: number;
  coins_requested?: number;
  coins_collected?: number;
  coins_failed?: string[];
  collection_ratio?: number;
  degraded?: boolean;
}

export interface SettlementStat {
  strategy: string;
  bucket: string;
  split: string;
  events: number;
  mean_gross_bps: number;
  t_stat: number;
  win_rate_pct: number;
  net_maker_bps: number;
  net_taker_bps: number;
  t_stat_clustered?: number | null;
  n_clusters?: number | null;
  clusters?: number | null;
  ex_top1_gross_bps?: number | null;
  ex_top1_t_stat?: number | null;
  top1_coin?: string | null;
  net_t_stat?: number | null;
  net_t_stat_clustered?: number | null;
  fdr_pass?: boolean | null;
}

export interface CalibrationPoint {
  delta_bps: number;
  lambda_per_sec: number;
  fitted_lambda: number;
}

export interface CoinCalibration {
  coin: string;
  trades_count: number;
  empirical_sigma_tau_bps: number;
  kappa_per_bp: number;
  arrival_a_per_sec: number;
  r2_fit: number;
  implied_min_half_spread_bps: number;
  calibration_ok?: boolean;
  calibration_reason?: string;
  /** Why the calibration was refused: `code:detail` parts joined with `;`. */
  calibration_reject_reason?: string | null;
  depth_curve: CalibrationPoint[];
}

export interface SystemHealthFlags {
  overall_status: "OK" | "WARN" | "CRIT" | string;
  summary: {
    total_checks: number;
    ok: number;
    warn: number;
    crit: number;
  };
  invariants_summary?: Partial<InvariantsSummary> & Record<string, unknown>;
  active_alerts: Array<{
    check_id: string;
    status: string;
    summary: string;
  }>;
}

export interface EvmPoolArbRow {
  dex?: string;
  label?: string;
  executable?: boolean;
  execution_blocked_reason?: string | null;
  [key: string]: unknown;
}

export interface AlphaPaperState {
  equity_usd?: number;
  cum_funding_usd?: number;
  cum_price_pnl_usd?: number | null;
  cum_costs_usd?: number;
  positions?: Record<string, unknown> | unknown[] | null;
  settlement_positions?: Record<string, unknown> | unknown[] | null;
  open_positions_count?: number | null;
  [key: string]: unknown;
}

export interface OverviewPayload {
  generated_at_utc: string;
  build_info?: BuildInfo;
  worker_status?: WorkerStatus | null;
  artifact_freshness?: Record<string, ArtifactFreshness>;
  attribution?: Record<string, unknown> | null;
  paper?: {
    ticks: number;
    starting_capital_usd: number;
    equity_usd: number;
    return_pct: number;
    active_positions: number;
    cum_funding_usd?: number;
    cum_price_pnl_usd?: number | null;
    cum_costs_usd?: number;
    nav_guard_triggers?: number;
    nav_guard_triggered?: boolean;
    gross_hl?: number;
    gross_cex?: number;
  } | null;
  paper_ticks?: PaperTick[];
  paper_positions?: PaperPositionRow[];
  testnet_audit_recent?: TestnetAuditRecord[];
  testnet_risk?: TestnetRiskSnapshot | null;
  latency_bench?: {
    iterations: number;
    p50_us: number;
    p95_us: number;
    p99_us: number;
    throughput_ticks_per_sec: number;
  } | null;
  settlement_stats?: SettlementStat[];
  settlement_meta?: SettlementMeta | null;
  settlement_last_attempt?: SettlementMeta | null;
  frontier_history?: {
    observed_at_utc: string;
    ny_session: string;
    hlp_apr_pct: number;
    total_logged: Record<string, number>;
    hip3_persistence: Hip3PersistenceRow[];
  } | null;
  hip3?: {
    observed_at_ms: number;
    ny_session: string;
    builders_discovered: number;
    active_markets_count: number;
    total_hip3_day_vol_usd: number;
    cross_builder_opps: Hip3Opp[];
  } | null;
  hip3_paper?: Hip3PaperState | null;
  boros?: {
    active_markets_count: number;
    hl_and_spread_count: number;
    markets: BorosMarket[];
  } | null;
  yield_stack?: {
    inputs?: Record<string, unknown>;
    strategies: YieldStrategyRow[];
  } | null;
  cross_dex_paper?: {
    starting_capital_usd: number;
    equity_usd: number;
    cum_funding_usd: number;
    cum_basis_mtm_usd: number;
    cum_costs_usd: number;
    positions: Record<string, CrossDexPosition>;
    closed_pairs_count: number;
    payback_achieved_count: number;
  } | null;
  cex_dex_paper?: {
    starting_capital_usd: number;
    equity_usd: number;
    return_pct: number;
    cum_funding_usd: number;
    cum_basis_mtm_usd: number;
    cum_costs_usd: number;
    positions?: Record<string, unknown>;
    risk_telemetry?: Record<string, unknown>;
  } | null;
  circuit_breaker?: CircuitBreakerState | null;
  reconciliation?: ReconciliationSummary | null;
  portfolio_netting?: {
    gross_order_notional_usd: number;
    net_order_notional_usd: number;
    netted_offset_usd: number;
    netting_efficiency_pct: number;
    estimated_fee_savings_usd: number;
  } | null;
  cross_dex_all?: CrossDexOpp[];
  onchain_events?: {
    observed_at_utc: string;
    hlp_tvl_usd: number;
    hlp_mm_pnl?: Record<string, unknown>;
    alerts_count?: Record<string, number>;
    total_logged?: Record<string, number>;
    any_alert: boolean;
    active_alert_keys?: string[];
    new_alert_keys?: string[];
    h2_events?: Array<Record<string, unknown>>;
    h4_events?: Array<Record<string, unknown>>;
    h5_events?: Array<Record<string, unknown>>;
    h6_events?: Array<Record<string, unknown>>;
  } | null;
  liq_funding?: {
    whales_scanned: number;
    whales_with_positions: number;
    clusters: Array<Record<string, unknown>>;
    funding_micro: Array<Record<string, unknown>>;
  } | null;
  hyperevm?: {
    observed_at_utc?: string;
    chain?: Record<string, unknown>;
    l1_read_oracles?: Array<Record<string, unknown>>;
    evm_arb?: Array<EvmPoolArbRow>;
    vaults?: Array<Record<string, unknown>>;
  } | null;
  mm_calibration?: Record<string, CoinCalibration> | null;
  mm_session?: (Record<string, unknown> & { feature_health?: MmFeatureHealth }) | null;
  mm_paper_queue?: (Record<string, unknown> & { feature_health?: MmFeatureHealth }) | null;
  stat_arb_paper?: AlphaPaperState | null;
  boros_paper?: Record<string, unknown> | null;
  micro_alpha_paper?: AlphaPaperState | null;
  xsec_alpha_paper?: AlphaPaperState | null;
  xs_funding_shock_paper?: AlphaPaperState | null;
  xs_session_vol_paper?: AlphaPaperState | null;
  xs_clv_pressure_paper?: AlphaPaperState | null;
  xs_funding_vr_paper?: AlphaPaperState | null;
  listing_short_paper?: AlphaPaperState | null;
  promoted_alpha_pool_paper?: AlphaPaperState | null;
  options_vrp_paper?: AlphaPaperState | null;
  hip3_tradfi_mm_paper?: AlphaPaperState | null;
  hip3_equity_rv_paper?: AlphaPaperState | null;
  cex_dex_basis_paper?: AlphaPaperState | null;
  crowding_fade_paper?: AlphaPaperState | null;
  hlp_flow_liq_paper?: AlphaPaperState | null;
  promoted_alpha_pool_summary?: PromotedAlphaPoolSummary | null;
  forward_paper_summary?: ForwardPaperSummary | null;
  uw_feed_summary?: UwFeedSummary | null;
  fund_portfolios?: FundPortfoliosSummary | null;
  hlp_hedge?: Record<string, unknown> | null;
  hlp_metrics?: Record<string, unknown> | null;
  system_health_flags?: SystemHealthFlags | null;
  testnet_alo_live?: TestnetAloLiveSummary | null;
  active_anomalies?: ActiveAnomaly[];
  spot_perp_paper?: SpotPerpPaperState | null;
  spot_perp_scan?: SpotPerpScanSnapshot | null;
  autopilot?: AutopilotState | null;
  autopilot_watch?: PaperRiskWatch | null;
  /** Public scoreboard of the forward trial of Autopilot risk profiles (A-F). */
  autopilot_trial?: AutopilotTrial | null;
  /** Slim `tick_ms` / `net_equity_usd` series of recent Autopilot ticks (Home charts). */
  autopilot_equity_curve?: AutopilotTickPoint[] | null;
  payback?: PaybackPayload | null;
}

export interface PromotedAlphaPoolModel {
  public_id: string;
  name: string;
  direction: string;
  pinned?: boolean;
  registry_tier: "shadow" | "sandbox" | "core" | string;
  effective_tier: "shadow" | "sandbox" | "core" | string;
  stage_verified: string;
  forward_1d_return_pct?: number | null;
  promoted_at_utc?: string;
  code_sha256?: string;
  status: string;
  quarantined: boolean;
  quarantine_reason?: string | null;
  active_signal: boolean;
  ensemble_share: number;
  runtime_failed?: boolean;
  deferred_reason?: string;
  capacity_excluded?: boolean;
  live_hours: number;
  live_total_return_pct: number;
  live_max_dd_pct: number;
  live_sharpe?: number | null;
  /** One-sided t-statistic of the live mean return: Sharpe x sqrt(years observed). */
  live_tstat?: number | null;
  live_btc_corr?: number | null;
  t0_stressed_sharpe?: number | null;
  t0_lag1h_sharpe?: number | null;
  oou_stressed_sharpe?: number | null;
  novelty_deg?: number | null;
}

export interface PromotedAlphaPoolGraduation {
  stage: "shadow" | "sandbox" | "core" | string;
  stage_code: number;
  cap_weight: number;
  cap_weight_pct: number;
  autopilot_actual_weight_pct?: number | null;
  autopilot_target_weight_pct?: number | null;
  active_models: number;
  sandbox_or_core_active_models: number;
  core_active_models: number;
  quarantined_models: number;
  sleeve_live_hours: number;
  sleeve_sharpe?: number | null;
  sleeve_tstat?: number | null;
  trailing_dd_pct?: number | null;
  net_btc_beta?: number | null;
  equity_usd?: number | null;
  starting_capital_usd?: number | null;
  positions_count: number;
  next_stage?: "sandbox" | "core" | null;
  next_stage_cap_weight_pct?: number | null;
  progress_pct: number;
  blocking_reasons: string[];
  gate_results?: Record<string, boolean>;
  obs_count?: number | null;
  epoch_start_equity_usd?: number | null;
  max_model_share?: number | null;
  max_single_model_share?: number | null;
  /** The limit the gate applied: above `max_single_model_share` when an equal split of 2-3 models needs it. */
  effective_model_share_limit?: number | null;
  sandbox_thresholds?: {
    cap_weight_pct: number;
    min_active_models: number;
    min_models: number;
    min_observations?: number;
    min_hours: number;
    min_sharpe: number;
    min_tstat?: number;
    max_dd_pct: number;
    max_abs_btc_beta: number;
  };
  core_thresholds?: {
    cap_weight_pct: number;
    min_active_models: number;
    min_models: number;
    min_observations?: number;
    min_hours: number;
    min_sharpe: number;
    min_tstat?: number;
    max_dd_pct: number;
    max_abs_btc_beta: number;
  };
}

/** Does research rank models the way live trading does (Pearson, models with >= min_live_hours). */
export interface PromotedAlphaPoolCalibration {
  min_live_hours: number;
  models: number;
  mean_live_return_pct?: number | null;
  positive_live_models: number;
  median_live_hours?: number | null;
  corr_oou_sharpe_vs_live?: number | null;
  corr_t0_sharpe_vs_live?: number | null;
  corr_forward_1d_vs_live?: number | null;
  research_predicts_live: boolean;
}

export interface PromotedAlphaPoolEvidenceThresholds {
  sandbox_min_hours: number;
  sandbox_min_tstat: number;
  core_min_hours: number;
  core_min_tstat: number;
  max_direction_share: number;
}

export interface PromotedAlphaPoolFundContribution {
  actual_weight_pct?: number | null;
  target_weight_pct?: number | null;
  cum_pnl_usd?: number | null;
  policy_blocked: boolean;
}

export interface PromotedAlphaPoolSummary {
  evaluation_ms?: number;
  deferred_models?: number;
  fund_policy_blocked?: boolean;
  policy?: {
    max_active_models?: number;
    max_ensemble_models?: number;
    quarantine_min_hours_dd?: number;
    quarantine_min_hours_sharpe?: number;
    quarantine_max_dd_pct?: number;
    quarantine_max_abs_btc_corr?: number;
    quarantine_min_rolling_sharpe?: number;
  };
  schema?: string;
  source?: string;
  updated_at_utc?: string | null;
  last_replenished_date_utc?: string | null;
  registry_updated_at_utc?: string | null;
  total_models: number;
  active_models: number;
  registry_active_models?: number;
  capital_eligible_models?: number;
  shadow_isolated_from_capital?: boolean;
  quarantined_models: number;
  retired_models: number;
  tier_counts?: Record<string, number>;
  internal_netting_pct: number;
  bars_used?: number;
  coins_used?: number;
  integrity_errors?: string[];
  models: PromotedAlphaPoolModel[];
  sleeve_equity_usd?: number | null;
  sleeve_total_return_pct?: number | null;
  graduation?: PromotedAlphaPoolGraduation | null;
  calibration?: PromotedAlphaPoolCalibration | null;
  evidence_thresholds?: PromotedAlphaPoolEvidenceThresholds | null;
  fund_contribution?: PromotedAlphaPoolFundContribution | null;
}

export interface PaybackHistoryPoint {
  date: string;
  equity_usd: number;
}

export interface PaybackForecastPoint {
  day_offset: number;
  date: string;
  current_pace_usd: number;
  target_mode_usd: number;
  conservative_usd: number;
}

export interface PaybackStrategyRow {
  ongoing_fee_burn_per_day_usd?: number | null;
  net_equity_usd?: number | null;
  strategy_id: string;
  label_en: string;
  label_ru: string;
  category: string;
  is_live: boolean;
  is_experimental?: boolean;
  starting_capital_usd: number;
  current_equity_usd: number;
  net_delta_usd: number;
  net_delta_pct: number;
  gap_to_start_usd: number;
  profit_above_start_usd: number;
  sunk_entry_fees_usd: number;
  est_exit_cost_usd: number;
  total_fee_budget_usd: number;
  breakeven_required_usd: number;
  earned_carry_usd: number;
  basis_mtm_usd: number;
  alpha_price_pnl_usd?: number | null;
  observed_net_pnl_per_day_usd?: number | null;
  observed_net_apr_pct?: number | null;
  spot_net_carry_per_day_usd?: number;
  largest_cex_dex_coin?: string;
  net_carry_without_top_cex_dex_per_day_usd?: number;
  sleeve_rotation_per_day_usd?: number;
  /** Rebalance costs of the last 14 days that will not repeat; not part of `net_carry_per_day_usd`. */
  rebalance_one_off_cost_14d_usd?: number;
  reference_tier0_apr_pct?: number | null;
  alpha_price_pnl_by_sleeve_usd?: Record<string, number> | null;
  fees_recovered_pct: number;
  raw_fees_recovered_pct: number;
  gross_carry_per_day_usd: number;
  mgmt_fee_per_day_usd: number;
  net_carry_per_day_usd: number;
  net_carry_per_month_usd: number;
  current_net_apr_pct: number;
  target_working_apr_pct: number;
  conservative_apr_pct: number;
  open_positions_count: number;
  active_notional_usd: number;
  reserve_notional_usd: number;
  days_observed?: number;
  eta_breakeven_days: number | null;
  eta_breakeven_date_utc: string | null;
  eta_target_mode_days: number | null;
  status_code: "in_profit" | "recovering" | "active_positions" | "in_cash_waiting" | "churn_exceeds_carry" | string;
  status_en: string;
  status_ru: string;
  history: PaybackHistoryPoint[];
  forecast_30d: PaybackForecastPoint[];
  forecast_90d: PaybackForecastPoint[];
}

export interface PaybackOpenPositionRow {
  strategy_id: string;
  strategy_label_en: string;
  strategy_label_ru: string;
  is_experimental?: boolean;
  symbol: string;
  direction: string;
  notional_usd: number;
  hours_held: number | null;
  entry_plus_exit_cost_usd: number;
  earned_carry_usd: number;
  basis_mtm_usd: number;
  net_pnl_usd: number;
  payback_pct: number;
  carry_payback_pct?: number;
  carry_per_day_usd: number;
  live_apr_pct: number;
  entry_apr_pct?: number | null;
  eta_breakeven_hours: number | null;
  status_code: string;
  status_en: string;
  status_ru: string;
}

/**
 * A position the fund itself holds (`payback.fund_positions`): every amount is in fund dollars. Sizes are the
 * sleeve book's amount times `fund_scale`; P&L is the fund's own, not the book's. `payback.open_positions` lists the strategy accounts instead.
 */
export interface FundPositionRow {
  /** Fund sleeve id, the same as `autopilot.sleeves[].name`. */
  strategy_id: string;
  strategy_label_en: string;
  strategy_label_ru: string;
  /** spread: a two-leg pair; leg: one coin of an XS / micro-alpha basket; reserve: lending, HLP, sleeve cash. */
  category: "spread" | "leg" | "cta" | "reserve";
  symbol: string;
  direction: string;
  side: "long" | "short" | null;
  notional_usd: number;
  hours_held: number | null;
  entry_plus_exit_cost_usd: number;
  earned_carry_usd: number | null;
  basis_mtm_usd: number | null;
  /** What the fund earned on it since it last entered the sleeve; null when unknown and for Yield Stack lots. */
  net_pnl_usd: number | null;
  payback_pct: number | null;
  carry_payback_pct: number | null;
  carry_per_day_usd: number | null;
  live_apr_pct: number | null;
  eta_breakeven_hours: number | null;
  status_code: string;
  status_en: string;
  status_ru: string;
  sleeve_weight_pct: number;
  sleeve_allocation_usd: number;
  fund_scale: number;
  maturity_ms?: number | null;
  /** Dollar price of the issuer's stablecoin, only on a Yield Stack lot marked down with it. */
  asset_px?: number | null;
}

export interface PaybackChurnRow {
  strategy_id: string;
  label_en: string;
  label_ru: string;
  is_experimental?: boolean;
  days_observed: number;
  daily_carry_usd: number;
  daily_fee_burn_usd: number;
  /** The fund only: with the one-off rebalances of the window, as the Go-Live criterion counts it. */
  daily_fee_burn_all_costs_usd?: number;
  fee_to_carry_ratio: number | null;
  verdict: "healthy_carry" | "watch_carry" | "idle_cash" | "fee_churn_warning" | "thin_book_outlier" | "non_carry_sleeve" | string;
  note_en: string;
  note_ru: string;
  worst_coin: string | null;
  worst_coin_pnl_usd: number | null;
  worst_coin_share_pct: number | null;
  best_coin: string | null;
  best_coin_pnl_usd: number | null;
  recovery_days_at_15pct_apr: number | null;
  thin_book_guards_active: boolean;
  thin_book_guards?: {
    max_entry_spread_bps: number;
    min_entry_top5_depth_usd: number;
    min_entry_depth_order_mult: number;
    max_entry_oracle_dev_pct: number;
    max_alt_coin_weight_pct: number;
    max_exit_oracle_collar_pct: number;
  };
  recent_blocked_coins: string[];
}

export interface PaybackClosedSummaryRow {
  strategy_id: string;
  label_en: string;
  label_ru: string;
  is_experimental?: boolean;
  closed_count: number;
  paid_back_count: number;
  payback_hit_rate_pct: number | null;
  avg_hold_hours: number | null;
  realized_net_pnl_usd: number | null;
}

export interface PaybackClosedDealRow {
  strategy_id: string;
  strategy_label_en: string;
  strategy_label_ru: string;
  is_experimental?: boolean;
  symbol: string;
  closed_at_utc: string;
  hours_held: number | null;
  round_trip_cost_usd: number;
  net_pnl_usd: number | null;
  paid_back: boolean;
  reason: string;
}

export interface PaybackBorosLockRow {
  market_id: number;
  underlying: string;
  symbol: string;
  days_to_maturity: number;
  fixed_bid_apr_pct: number;
  floating_apr_pct: number;
  lock_edge_pct: number;
  held_in_spot_perp: boolean;
  note_en: string;
  note_ru: string;
}

export interface PaybackGoLiveCriterion {
  id: string;
  label_en: string;
  label_ru: string;
  target_en: string;
  target_ru: string;
  actual_en: string;
  actual_ru: string;
  passed: boolean;
  progress_pct: number;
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

export interface PaybackPayload {
  generated_at_utc: string;
  primary_strategy_id: string;
  strategies: PaybackStrategyRow[];
  open_positions: PaybackOpenPositionRow[];
  /** Absent on an older backend; `[]` when the fund holds nothing. */
  fund_positions?: FundPositionRow[];
  churn_detectors: PaybackChurnRow[];
  closed_summary?: PaybackClosedSummaryRow[];
  recent_closed_deals?: PaybackClosedDealRow[];
  boros_locks?: PaybackBorosLockRow[];
  go_live_gate?: PaybackGoLiveGate;
}

export interface SpotPerpOpportunity {
  base_symbol: string;
  spot_pair: string;
  spot_token: string;
  asset_tier: string;
  is_proxy_hedge: boolean;
  spot_day_vol_usd: number;
  funding_apr_pct: number;
  net_deposit_apr_pct: number;
  exec_basis_bps: number | null;
  mark_basis_bps: number;
  entry_l2_slip_bps: number | null;
  payback_hours: number | null;
  boros_fixed_apr_pct: number | null;
  /** "forward" = long spot / short perp; "reverse" = short (borrowed) spot / long perp. */
  direction?: "forward" | "reverse" | string;
  eligible: boolean;
  reject_reason: string;
}

export interface SpotPerpScanSnapshot {
  observed_at_utc: string;
  hlp_apr_pct: number;
  hlp_tvl_usd: number;
  clip_usd: number;
  opportunities: SpotPerpOpportunity[];
}

export interface SpotPerpPosition {
  base_symbol: string;
  spot_pair: string;
  spot_token: string;
  asset_tier: string;
  spot_notional_usd: number;
  perp_notional_usd: number;
  effective_perp_leverage: number;
  perp_liq_distance_pct: number;
  live_funding_apr_pct: number;
  entry_apr_pct?: number | null;
  cum_funding_usd: number;
  net_pnl_usd: number;
  hours_held: number;
}

export interface SpotPerpPaperState {
  starting_capital_usd: number;
  equity_usd: number;
  share_price: number;
  return_pct: number;
  hlp_reserve_usd: number;
  hlp_reserve_share_pct: number;
  hlp_apr_pct: number;
  free_cash_usd: number;
  blended_portfolio_apr_pct: number;
  cum_funding_usd: number;
  cum_hlp_yield_usd: number;
  cum_basis_mtm_usd: number;
  cum_costs_usd: number;
  observed_at_utc?: string;
  positions: Record<string, SpotPerpPosition>;
  risk_telemetry?: {
    gross_leverage: number;
    leverage_30d_avg: number;
    leverage_30d_max: number;
    active_assets: number;
    net_delta_pct: number;
    min_perp_liq_distance_pct: number;
    venue_breakdown_usd?: Record<string, number>;
    asset_tier_breakdown_usd?: Record<string, number>;
    nav_guard_triggered?: boolean;
  };
}

export interface AutopilotSleeveRow {
  name: string;
  category: string;
  target_weight_pct: number;
  actual_weight_pct: number;
  drift_pct: number;
  allocation_usd: number;
  tick_pnl_usd: number;
}

export interface AutopilotCtaAsset {
  coin: string;
  last_close: number;
  tsmom_signal: number;
  ann_vol_pct: number;
  weight: number;
  target_weight: number;
}

export interface AutopilotTreasuryPool {
  master_tier0_reserve_usd?: number;
  sleeve_swept_treasury_usd?: number;
  standalone_sleeves_swept_usd?: number | null;
  sleeve_in_centralized_treasury?: string[];
  pullback_active_sleeves?: string[];
}

export interface PaperRiskWatch {
  reserve_guard?: { blocked: boolean; reason: string; observed_ms: number; usdt0_per_usdc_deviation_bps: number | null };
  base_tick_ms: number;
  ts_ms: number;
  estimated_net_usd: number;
  urgent: boolean;
  quotes_received?: number;
  quotes_required?: number;
  missing_books?: string[];
  next_loss_buffer_usd?: number | null;
  /** Full size of the limit `next_loss_buffer_usd` runs to (the day's loss or the drawdown from the peak). */
  next_loss_allowance_usd?: number | null;
  since_tick_usd?: Record<string, number>;
  budget: {
    day_utc: number;
    mode: "normal" | "freeze" | "defensive";
    daily_pnl_usd: number;
    drawdown_pct: number;
    opening_net_usd: number;
    peak_net_usd?: number | null;
  };
}

/** One point of `/overview.autopilot_equity_curve` (recent Autopilot fund ticks). */
export interface AutopilotTickPoint {
  tick_ms: number;
  net_equity_usd: number | null;
  observed_at_utc?: string | null;
}

export interface AutopilotState {
  last_rebalance_deltas?: Record<string, number>;
  last_tick_ms?: number;
  nav_guard_pending_ms?: number | null;
  starting_capital_usd: number;
  gross_equity_usd: number;
  net_equity_usd: number;
  gross_share_price: number;
  net_share_price: number;
  hwm_net_share_price: number;
  gross_return_pct: number;
  net_return_pct: number;
  cum_mgmt_fee_usd: number;
  cum_perf_fee_usd: number;
  cum_rebalance_cost_usd: number;
  overlay_rebal_cost_usd?: number | null;
  reconstructed_cum_rebalance_cost_usd?: number | null;
  rebalance_cost_reconciliation_adj_usd?: number | null;
  yield_stack_apr_pct?: number | null;
  yield_stack_held_lots?: Record<
    string,
    {
      instrument?: string;
      fixed?: boolean;
      chain?: string;
      maturity_ms?: number | null;
      entry_apr_pct?: number;
      mark_apr_pct?: number;
      pt_yield_pct?: number;
      borrow_apr_pct?: number;
    }
  > | null;
  treasury_pool?: AutopilotTreasuryPool | null;
  observed_at_utc?: string;
  sleeves: AutopilotSleeveRow[];
  cta_state?: {
    gross_leverage?: number;
    net_exposure?: number;
    cum_pnl_usd?: number;
    assets?: Record<string, AutopilotCtaAsset>;
    /** Coins the sleeve holds now, in units; empty while it has no money. */
    positions_qty?: Record<string, number> | null;
  };
  risk_telemetry?: {
    gross_leverage: number;
    leverage_30d_avg: number;
    leverage_30d_max: number;
    net_directional_exposure_pct: number;
    directional_sleeve_pct: number;
    reserve_sleeve_pct: number;
    yield_stack_apr_pct?: number | null;
    tier0_lending_apr_pct?: number | null;
    hlp_reserve_apr_pct?: number | null;
    max_weight_drift_pct: number;
    rebalanced_this_tick: boolean;
    rebalance_skip_reason?: string;
    rebalance_payback_ok?: boolean;
    tick_rebalance_cost_usd?: number;
    rebalance_derisk_donors?: string[];
    rebalance_deadband_pct?: number;
    rebalance_l1_deadband_pct?: number;
    pre_rebalance_max_drift_pct?: number;
    pre_rebalance_l1_drift_pct?: number;
    est_rebalance_cost_usd?: number;
    delta_expected_daily_net_carry_usd?: number;
    rebalance_contributions?: Record<string, {
      weight_delta_pct: number;
      net_apr_pct: number;
      adjusted_apr_pct: number;
      daily_delta_usd: number;
    }>;
    /** How each held or targeted sleeve's expected APR (%) was formed; telemetry only. */
    expected_apr_breakdown?: Record<string, {
      source: 'quote' | 'robust_xs' | 'model';
      expected_apr_pct: number;
      quote_apr_pct?: number;
      churn_fee_drag_apr_pct?: number;
      quote_net_apr_pct?: number;
      realized_apr_pct?: number;
      realized_hours?: number;
      realized_weight?: number;
      blended_apr_pct?: number;
      capped_by_quote?: boolean;
      reserve_apr_pct?: number;
      [key: string]: unknown;
    }>;
    incomplete_fee_sleeves?: string[];
    attributed_sleeve_fees_usd?: number;
    nav_guard_triggered?: boolean;
    policy_floor_cold_start_payback_override?: boolean | null;
    portable_alpha?: Record<string, unknown> | null;
    /** Record of the portfolio allocator that produced the last targets. */
    evidence_allocation?: { portfolio_allocator?: string; [key: string]: unknown } | null;
  };
}

export interface AutopilotLookthrough {
  lookthrough_idle_cash_pct?: number | null;
  lookthrough_hlp_pct?: number | null;
  lookthrough_tier0_pct?: number | null;
  lookthrough_hyperevm_pct?: number | null;
  expected_blended_net_apr_pct?: number | null;
  /** Before fund fees; the sleeve APRs are the autopilot's own estimates when ``expected_apr_source`` is "autopilot". */
  expected_blended_gross_apr_pct?: number | null;
  expected_fund_fees_apr_pct?: number | null;
  expected_apr_source?: "autopilot" | "lookthrough" | null;
  net_btc_beta?: number | null;
}

export interface AutopilotAttributionPayload {
  window?: string;
  deploy_epoch?: DeployEpochInfo;
  master_net_pnl_itd_usd?: number;
  window_pnl_usd?: number | null;
  window_turnover_usd?: number;
  window_rebalance_cost_usd?: number;
  cum_rebalance_cost_usd?: number;
  overlay_rebal_cost_usd?: number | null;
  bootstrap_cost_usd?: number;
  ongoing_rebalance_cost_usd?: number;
  cum_fees_usd?: number;
  unattributed_pnl_usd?: number | null;
  unattributed_pnl_threshold_usd?: number | null;
  unattributed_pnl_breakdown_usd?: Record<string, number | null>;
  max_sleeve_nav_move_24h_pct?: number | null;
  reconciliation?: Record<string, unknown>;
  lookthrough?: AutopilotLookthrough | null;
  sleeves?: Array<Record<string, unknown>>;
  /** Rebalances of the window by reason; unlike `rebalances` not cut to the latest 100. */
  rebalance_reasons?: Record<string, number>;
  rebalances?: Array<Record<string, unknown>>;
  [key: string]: unknown;
}

export interface GateRejectionEvent {
  strategy?: string;
  strategy_id?: string;
  mode?: string;
  symbol?: string;
  venue?: string;
  apr_pct?: number | null;
  entry_apr_pct?: number | null;
  realized_24h_apr_pct?: number | null;
  reason?: string;
  reason_raw?: string;
  gate_class?: "safety" | "economics" | "liquidity" | "timing" | string | null;
  detail?: string;
  failed_gates?: string[];
  shadow_net_pnl_24h_bps?: number | null;
  shadow_outcome_24h?: Record<string, unknown> | null;
  ts_ms?: number;
  observed_at_utc?: string | null;
}

export interface GatesDiagnosticsPayload {
  window?: string;
  deploy_epoch?: DeployEpochInfo;
  total_rejections?: number;
  top_rejected?: GateRejectionEvent[];
  shadow_items?: GateRejectionEvent[];
  [key: string]: unknown;
}

export interface HorizonMetrics {
  "7d": number | null;
  "30d": number | null;
  ytd: number | null;
  all_time: number | null;
}

export interface MonthlyReturnRow {
  year: number;
  months: Record<string, number>;
  ytd: number | null;
  /** Month key ("1".."12") of the series' first, partially covered calendar month (null otherwise). */
  partial_first_month?: string | null;
}

export interface StrategyReadinessSummary {
  score_pct: number;
  tier: "Curated Core" | "Sandbox" | "Observation" | string;
  recommended_cap_weight_pct: number;
  axes: {
    sharpe: number;
    drawdown: number;
    neutrality: number;
    execution: number;
    payback: number;
    track_record: number;
  };
}

/** How much of the readiness score the history supports. Absent for the fund itself and for benchmarks. */
export interface ReturnEvidence {
  /** unproven: the 95% lower bound of the net Sharpe is not above zero; early: above zero, under `min_days`. */
  status: "unproven" | "early" | "proven";
  sharpe_low95: number | null;
  days: number;
  min_days: number;
  score_pct: number;
  axes: StrategyReadinessSummary["axes"];
}

export interface StrategyCapacitySummary {
  capacity_cap_usd: number;
  allocated_usd: number;
  utilization_pct: number;
  bottleneck_note: string;
}

export interface Tier0BenchmarkSummary {
  benchmark_id: string;
  rate_source: string;
  historical_rate_coverage_pct: number;
  starting_capital_usd: number;
  tier0_benchmark_equity_usd: number;
  autopilot_net_equity_usd: number;
  days_observed: number;
  avg_tier0_apr_pct: number;
  tier0_benchmark_return_pct: number;
  autopilot_net_return_pct: number;
  excess_return_vs_tier0_pct: number;
  excess_pnl_vs_tier0_usd: number;
  excess_alpha_vs_tier0_apr_pct: number | null;
  beats_tier0_benchmark: boolean;
}

export interface IdleCashDragSummary {
  uninvested_cash_usd: number;
  uninvested_cash_pct: number;
  deployed_usd: number;
  hlp_or_tier0_swept_usd: number;
  foregone_tier0_yield_usd_per_day: number;
  idle_cash_drag_usd_per_day: number;
  reserve_sweep_enabled: boolean;
  reserve_apr_pct: number;
  reserve_yield_usd: number;
}

export interface AnalyticsStrategyReadinessRow extends StrategyReadinessSummary, StrategyCapacitySummary {
  id: string;
  strategy_id?: string;
  mode?: string;
  name: string;
  is_experimental?: boolean;
}

export interface LeaderboardRow {
  id: string;
  strategy_id?: string;
  mode?: string;
  name: string;
  category: string;
  is_benchmark: boolean;
  is_experimental?: boolean;
  fee_schedule: string;
  equity_usd: number | null;
  /** The fund only: NAV before and after its fees. `equity_usd` is the gross one. */
  gross_equity_usd?: number | null;
  net_equity_usd?: number | null;
  share_price_gross: number | null;
  share_price_net: number | null;
  spot_price_usd?: number | null;
  days_tracked: number;
  observations?: number;
  elapsed_days?: number;
  apy_min_days?: number;
  gross_returns: HorizonMetrics;
  gross_apy: HorizonMetrics;
  net_returns: HorizonMetrics;
  net_apy: HorizonMetrics;
  sharpe_gross: number | null;
  sortino_gross: number | null;
  sharpe_net: number | null;
  sortino_net: number | null;
  psr_gross_pct?: number | null;
  psr_net_pct?: number | null;
  /** One-sided 95% lower bound of the Sharpe ratio. */
  sharpe_gross_low95?: number | null;
  sharpe_net_low95?: number | null;
  metrics_by_window?: Record<string, { return_pct: number | null; [key: string]: unknown }>;
  max_dd_gross_pct: number;
  max_dd_net_pct: number;
  current_dd_gross_pct?: number;
  current_dd_net_pct?: number;
  /** Longest completed peak-to-recovery span in days (null if no drawdown has recovered yet). */
  dd_recovery_days: number | null;
  /** Length of the still-open drawdown in days (0 at a high-water mark). */
  current_underwater_days?: number;
  dd_recovery_net_days?: number | null;
  current_underwater_net_days?: number;
  positive_days_pct: number | null;
  positive_days_net_pct?: number | null;
  longest_win_streak: number;
  longest_loss_streak: number;
  longest_win_streak_net?: number;
  longest_loss_streak_net?: number;
  monthly_gross: MonthlyReturnRow[];
  monthly_net: MonthlyReturnRow[];
  readiness?: StrategyReadinessSummary;
  evidence?: ReturnEvidence;
  capacity?: StrategyCapacitySummary;
  tier0_benchmark?: Tier0BenchmarkSummary | null;
  idle_cash_drag?: IdleCashDragSummary | null;
  capital_efficiency?: CapitalEfficiency | null;
  pnl_bridge?: PnlBridge | null;
  neutrality_audit?: NeutralityAudit | null;
}

export type AnalyticsLeaderboardRow = LeaderboardRow;

export interface AnalyticsCurve {
  id: string;
  name: string;
  category: string;
  is_benchmark: boolean;
  is_experimental?: boolean;
  dates: string[];
  gross_shares: number[];
  net_shares: number[];
  inception_share?: number;
}

export interface OlsScatterPoint {
  date: string;
  factor_ret_pct: number;
  strat_ret_pct: number;
}

export interface OlsExposureRow {
  id: string;
  name: string;
  beta: number | null;
  r2_pct: number | null;
  /** null below 30 full days; the partial first day is never in the regression. */
  alpha_ann_pct: number | null;
  days: number;
  scatter: OlsScatterPoint[];
}

export interface RiskConcentrationRow {
  label: string;
  usd: number;
  share_pct: number;
}

export interface StrategyLeverageRow {
  /** Leaderboard id (autopilot, spot_perp, cross_dex, hip3_paper, metamodel). */
  id?: string;
  strategy: string;
  current_leverage: number;
  /** null: the book held positions in the window without recording their size. */
  leverage_30d_avg: number | null;
  leverage_30d_max: number | null;
  net_exposure_pct: number;
  nav_guard_triggers: number;
}

export interface AnalyticsPayload {
  generated_at_utc: string;
  window?: string;
  window_applied?: boolean;
  deploy_epoch?: DeployEpochInfo;
  tier0_benchmark?: Tier0BenchmarkSummary | null;
  methodology?: Record<string, unknown>;
  leaderboard: LeaderboardRow[];
  curves: Record<string, AnalyticsCurve>;
  correlation: {
    ids: string[];
    labels?: Record<string, string>;
    matrix: Array<Array<number | null>>;
    overlap_days: number;
  };
  market_exposure: Record<
    string,
    {
      factor: string;
      factor_days: number;
      rows: OlsExposureRow[];
    }
  >;
  risk_exposure: {
    leverage_by_strategy: StrategyLeverageRow[];
    venue_concentration: RiskConcentrationRow[];
    asset_tier_concentration: RiskConcentrationRow[];
    total_nav_guard_triggers: number;
  };
  strategy_readiness?: AnalyticsStrategyReadinessRow[];
}

export interface AuthorizedWalletEntry {
  address: string;
  label: string;
  default_network: "mainnet" | "testnet" | string;
  source: string;
}

export interface AuthSessionPayload {
  authenticated: boolean;
  address: string | null;
  is_admin: boolean;
  admin_lock_enabled: boolean;
  expires_at_utc: string | null;
  available_accounts: AuthorizedWalletEntry[];
}

export interface ApiTokenIssueResponse {
  token: string;
  token_preview: string;
  scope: string;
  address: string;
  is_admin: boolean;
  ttl_days: number;
  issued_at_utc: string;
  expires_at_utc: string;
}

/** GET /api/v1/auth/api-token/current — last minted token, read back from its HttpOnly cookie. */
export type ApiTokenCurrentResponse = { present: false } | ({ present: true } & ApiTokenIssueResponse);

export interface ApiTokenVerifyResponse {
  valid: boolean;
  scope: string;
  address: string;
  is_admin: boolean;
  expires_at_utc: string;
}

export interface LivePerpPosition {
  coin: string;
  side: "LONG" | "SHORT" | string;
  szi: number;
  entry_px: number | null;
  mark_px: number | null;
  oracle_px: number | null;
  liquidation_px: number | null;
  position_value_usd: number;
  margin_used_usd: number;
  leverage_type: string;
  leverage_value: number;
  unrealized_pnl_usd: number;
  roe_pct: number | null;
  funding_apr_pct: number | null;
  cum_funding_since_open_usd: number;
  cum_funding_all_time_usd: number;
}

export interface LiveOpenOrder {
  oid: number | string | null;
  coin: string;
  side: "BUY" | "SELL" | string;
  limit_px: number;
  sz: number;
  orig_sz: number;
  filled_sz: number;
  notional_usd: number;
  order_type: string;
  tif: string;
  is_alo: boolean;
  reduce_only: boolean;
  is_trigger: boolean;
  timestamp_ms: number;
  timestamp_utc: string | null;
}

export interface LiveSpotBalance {
  coin: string;
  total: number;
  hold: number;
  available: number;
  mid_px_usd: number | null;
  value_usd: number | null;
  entry_ntl_usd: number | null;
}

export interface LiveVaultEntry {
  vault_address: string;
  name: string;
  is_hlp: boolean;
  equity_usd: number;
  locked_until_ms: number | null;
}

export interface LiveSubaccountEntry {
  name: string;
  address: string;
  equity_usd: number;
}

export interface LiveFillEntry {
  tid: number | string | null;
  oid: number | string | null;
  coin: string;
  dir: string;
  side: "BUY" | "SELL" | string;
  px: number;
  sz: number;
  notional_usd: number;
  fee_raw?: number;
  fee_usd: number | null;
  fee_token: string;
  closed_pnl_usd: number;
  is_maker: boolean;
  time_ms: number;
  time_utc: string | null;
}

export interface LiveAccountPayload {
  observed_at_utc: string;
  observed_at_ms: number;
  network: "mainnet" | "testnet" | string;
  account_address: string;
  account_mode: string;
  is_unified_account: boolean;
  degraded_sections?: string[];
  /** HIP-3 builder dexes that hold money or a position; their equity is in `summary.hip3_account_value_usd`. */
  hip3_active_dexes?: string[];
  /** Number of builder dexes past the scan limit: they are not read at all. */
  hip3_dexes_skipped?: number;
  cache_hit: boolean;
  cache_age_s: number;
  cache_ttl_s: number;
  summary: {
    total_net_worth_usd: number | null;
    perp_equity_usd: number | null;
    raw_perp_account_value_usd: number;
    hip3_account_value_usd?: number | null;
    free_margin_usd: number;
    withdrawable_usd: number;
    margin_used_usd: number;
    maintenance_margin_usd: number;
    gross_notional_usd: number;
    net_delta_usd: number;
    gross_leverage: number;
    unrealized_pnl_usd: number;
    spot_total_usd: number | null;
    spot_non_usdc_usd: number | null;
    vaults_equity_usd: number | null;
    /** HYPE in the staking account (delegated, undelegated, pending withdrawal) and its value, part of the net worth. */
    staking_hype?: number | null;
    staking_equity_usd?: number | null;
    open_positions_count: number;
    open_orders_count: number | null;
  };
  positions: LivePerpPosition[];
  open_orders: LiveOpenOrder[];
  spot_balances: LiveSpotBalance[];
  vaults: LiveVaultEntry[];
  subaccounts: LiveSubaccountEntry[];
  recent_fills: LiveFillEntry[];
}

export interface LiveArbSpreadRow {
  coin: string;
  venue: string;
  venue_label: string;
  venue_type: "CEX" | "DEX" | string;
  direction: string;
  short_hl: boolean;
  hl_mark_px: number;
  venue_mark_px: number;
  favorable_basis_bps: number;
  hl_apr_pct: number;
  venue_apr_pct: number;
  spread_apr_pct: number;
  rt_cost_bps: number;
  breakeven_hours: number | null;
  hl_vol_m: number;
  venue_vol_m: number;
  hl_oi_m: number;
  venue_oi_m: number;
  oi_missing?: boolean;
  hl_oi_missing?: boolean;
  venue_oi_missing?: boolean;
  hl_open_interest_usd?: number | null;
  venue_open_interest_usd?: number | null;
  effective_breakeven_hours?: number | null;
  est_bbo_slip_bps?: number | null;
  hl_oracle_dev_bps?: number | null;
  hl_funding_interval_h?: number | null;
  venue_funding_interval_h?: number | null;
  next_venue_funding_ms?: number | null;
  quality_grade?: string;
  quality_score?: number;
  risk_flags?: string[];
  streak_ticks?: number;
  avg_spread_apr_pct?: number;
  leg_a_venue?: string;
  leg_a_label?: string;
  leg_a_type?: "CEX" | "DEX" | string;
  leg_a_mark_px?: number | null;
  leg_a_apr_pct?: number | null;
  leg_b_venue?: string;
  leg_b_label?: string;
  leg_b_type?: "CEX" | "DEX" | string;
}

export interface LiveArbSpreadsPayload {
  observed_at_utc: string;
  observed_at_ms: number;
  cache_hit: boolean;
  cache_age_s: number;
  cache_ttl_s: number;
  hl_markets_count: number;
  venues_ok: string[];
  venues_failed: Record<string, string>;
  venues_stale?: Record<string, number>;
  /** Pairs left out because the two prices differ by more than 15%: most often two tokens with one ticker. */
  price_mismatch_count?: number;
  total_candidates: number;
  count: number;
  rows: LiveArbSpreadRow[];
}

export interface LiveArbDepthClip {
  clip_usd: number;
  exec_basis_bps: number | null;
  l2_slip_bps: number | null;
  full_fill_ok: boolean;
  credited_basis_bps: number | null;
  net_payback_maker_h: number | null;
  net_payback_taker_h: number | null;
}

export interface LiveArbDepthPayload {
  coin: string;
  venue: string;
  venue_label: string;
  leg_a_venue?: string;
  leg_a_label?: string;
  leg_b_venue?: string;
  leg_b_label?: string;
  direction?: string;
  short_hl: boolean;
  clip_usd: number;
  observed_at_utc: string;
  book_mid_basis_bps: number | null;
  mark_basis_bps: number | null;
  hl_spread_apr_pct?: number | null;
  venue_spread_apr_pct?: number | null;
  leg_a_spread_apr_pct?: number | null;
  leg_b_spread_apr_pct?: number | null;
  spread_apr_pct: number | null;
  maker_rt_bps: number;
  taker_rt_bps: number;
  clips: LiveArbDepthClip[];
}

export interface LiveArbHistoryLeg {
  side: "long" | "short";
  venue: string;
  label: string;
  symbol: string;
  mark_px: number;
  funding_apr_pct: number;
  funding_interval_h: number | null;
  has_history: boolean;
  has_funding_history: boolean;
}

export interface LiveArbLiveTick {
  ts_ms: number;
  spread_apr_pct: number;
  basis_bps: number | null;
}

export interface LiveArbHistoryStats {
  basis_now_bps: number | null;
  basis_mean_bps: number | null;
  basis_std_bps: number | null;
  basis_min_bps: number | null;
  basis_max_bps: number | null;
  realized_net_apr_24h_pct: number | null;
  realized_net_apr_7d_pct: number | null;
  funding_positive_share_pct: number | null;
  funding_hours: number;
  live_spread_apr_pct: number | null;
  live_short_apr_pct: number | null;
  live_long_apr_pct: number | null;
}

export interface LiveArbHistoryPayload {
  coin: string;
  venue: string;
  direction: string;
  short_hl: boolean;
  observed_at_ms: number;
  window_start_ms: number;
  legs: LiveArbHistoryLeg[];
  points: PositionSpreadPoint[];
  funding: ScannerFundingPoint[];
  live_ticks: LiveArbLiveTick[];
  stats: LiveArbHistoryStats;
  sources: string[];
  warnings: string[];
}

export interface DeployEpochInfo {
  build_sha: string;
  epoch_id: string;
  started_at_utc: string | null;
  cutoff_ms: number;
  source: string;
}

export interface CapitalEfficiency {
  notional_usd: number;
  locked_spot_usd: number;
  locked_margin_usd: number;
  total_locked_capital_usd: number;
  nominal_apr_pct: number;
  gross_roe_on_locked_pct: number;
  benchmark_tier0_apr_pct: number;
  excess_roe_vs_tier0_pct: number;
}

export interface ReadinessAxisExplain {
  score: number;
  raw_value: number | null;
  formula: string;
  is_fallback: boolean;
  fallback_reason?: string | null;
  alt_trade_payback_pct?: number | null;
  gross_over_cost_ratio?: number | null;
  live_net_delta_pct?: number | null;
  live_ex_ante_btc_beta?: number | null;
}

export interface TradeExitDiagnostics {
  min_payback_hours_at_entry: number | null;
  hold_to_payback_ratio: number | null;
  premature_exit_flag: boolean;
  entry_signal_ewma_apr: number | null;
  exit_spot_apr: number | null;
  exit_ewma_24h_apr: number | null;
  exit_cost_vs_24h_bleed_ratio: number | null;
}

export interface DoctorCheckItem {
  check_id: string;
  category: string;
  status: "OK" | "WARN" | "CRIT" | string;
  summary: string;
  metric_value: number | string | null;
  threshold: number | string | null;
  affected_strategies: string[];
  hint: string;
  evidence: Record<string, unknown>;
}

export interface ActiveAnomaly {
  code: string;
  severity: "critical" | "warning" | string;
  component: string;
  message: string;
  metric_value?: number | string | null;
  threshold?: number | string | null;
  uncalibrated_active?: string[];
  calibrated_but_halted?: string[];
}

export interface MmFeeTierBreakdownRow {
  fills: number;
  net_pnl_usd: number;
  vw_markout_60s_bps: number | null;
}

export interface MmFeatureHealth {
  tkan_nonzero_coins_count: number;
  tkan_status: string;
  lead_lag_active_coins_count: number;
  calibrated_active_coverage_pct: number;
  uncalibrated_active?: string[];
  calibrated_but_halted?: string[];
  /** Paused coins whose calibration is too old to count as fresh. */
  stale_calibrated_halted?: string[];
  fee_tier_breakdown: {
    hip3_growth_0_3bps: MmFeeTierBreakdownRow;
    core_standard_1_5bps: MmFeeTierBreakdownRow;
  };
}

export interface TestnetAloDiagnostics {
  idle_reason: string | null;
  perps_available_margin_usd: number;
  spot_usdc_trapped_usd: number;
  worst_contributor_coin: string | null;
  worst_contributor_share_of_loss_pct: number | null;
  illiquid_fills_gt_100bps_drift_count: number;
}

export interface TestnetAloLiveSummary {
  enabled: boolean;
  equity_usd?: number | null;
  perps_equity_usd?: number | null;
  spot_usdc_usd?: number | null;
  total_fills?: number;
  net_pnl_usd?: number | null;
  orders_24h?: number;
  execution_blockers: string[];
  concentration_risk: Record<string, unknown>;
  diagnostics: TestnetAloDiagnostics;
}

export interface PnlBridge {
  gross_funding_usd: number;
  gross_basis_or_pair_mtm_usd: number;
  idle_reserve_yield_usd: number;
  total_gross_income_usd: number;
  entry_exit_fees_usd: number;
  slippage_impact_usd: number;
  total_execution_costs_usd: number;
  net_total_pnl_usd: number;
  cost_to_gross_alpha_ratio: number | null;
  // Autopilot only: breakdown of entry_exit_fees_usd (rebalance cost + fund-level fees).
  mgmt_fee_usd?: number;
  perf_fee_usd?: number;
  rebalance_cost_usd?: number;
}

export interface NeutralityAudit {
  is_hedged_structure: boolean;
  max_net_directional_usd_24h: number;
  max_net_directional_pct_nav: number;
  realized_beta_btc: number | null;
}

export interface EntryDecisionAudit {
  signal_source: string;
  spot_apr_at_entry: number | null;
  ewma_24h_apr_at_entry: number | null;
  ewma_7d_apr_at_entry: number | null;
  capital_lock_multiplier: number | null;
  locked_roe_at_entry_pct: number | null;
  benchmark_tier0_apr_at_entry: number | null;
  excess_roe_at_entry_pct: number | null;
  hours_to_maturity_at_entry: number | null;
  payback_exceeds_maturity: boolean;
}

export interface TradeLiveHealth {
  current_spread_spot_apr: number | null;
  current_spread_ewma_24h_apr: number | null;
  live_locked_roe_pct: number | null;
  live_excess_vs_tier0_pct: number | null;
  payback_progress_pct: number | null;
  eta_to_breakeven_hours: number | null;
  distance_to_exit_trigger_apr: number | null;
  nearest_exit_rule: string | null;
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

export interface TradeTimelineResponse {
  trade_id: string;
  strategy_id: string;
  pair: string;
  status: string;
  source?: string;
  snapshots: TradeTimelineSnapshot[];
}

export interface FundPortfolioHealth {
  status: string;
  last_tick_ms: number | null;
  net_equity_usd: number | null;
  net_return_pct: number | null;
  below_hwm_pct: number | null;
  tick_seconds: number | null;
}

export interface FundPortfoliosSummary {
  last_run_ms: number | null;
  portfolios: Record<string, FundPortfolioHealth>;
}

export interface SystemInvariantItem {
  id: string;
  code: string;
  name?: string;
  status: "PASS" | "WARN" | "FAIL" | string;
  severity: "critical" | "warning" | "info" | string;
  component: string;
  formula: string;
  message: string;
  metric_value: number | string | null;
  threshold: number | string | null;
  evidence: Record<string, unknown>;
}

export interface InvariantsSummary {
  total: number;
  pass: number;
  warn: number;
  fail: number;
  critical: number;
  warning: number;
}

export interface DeployEpochSegment {
  fees_coverage_complete?: boolean | null;
  attributed_sleeve_fees_usd?: number | null;
  epoch_id?: string;
  build_sha?: string;
  config_hash?: string | null;
  started_at_utc?: string | null;
  ended_at_utc?: string | null;
  start_ms?: number;
  end_ms?: number;
  duration_hours?: number;
  meets_min_duration?: boolean;
  ticks_count?: number;
  trades_count?: number;
  net_pnl_usd?: number;
  fees_usd?: number;
  return_pct?: number | null;
  sharpe?: number | null;
  max_dd_pct?: number | null;
  [key: string]: unknown;
}

export interface SleeveDeployEpochSummary {
  strategy_id?: string;
  current_epoch?: DeployEpochSegment | null;
  prior_epochs?: DeployEpochSegment[];
  filtered_short_epochs_count?: number;
  epoch_delta_vs_prior?: Record<string, unknown>;
}

export interface DeployEpochsPortfolioSummary {
  current_build_sha?: string;
  api_build_sha?: string | null;
  current_epoch_hours?: number;
  current_epoch_net_pnl_usd?: number;
  prior_epochs_net_pnl_usd?: number;
  current_epoch_fees_usd?: number;
  current_epoch_fee_coverage?: string | null;
  current_epoch_sleeves_fees_usd?: number | null;
  current_epoch_attributed_sleeve_fees_usd?: number | null;
  prior_epochs_fees_usd?: number;
  current_epoch_trades_count?: number;
  prior_epochs_trades_count?: number;
  active_sleeves_in_current_epoch?: number;
  sleeves_with_prior_epochs?: number;
  excluded_experimental_sleeves?: string[];
  is_clean_post_deploy_sample?: boolean;
}

export interface DeployEpochsComparison {
  current_build_sha?: string;
  api_build_sha?: string | null;
  min_epoch_hours?: number;
  current_epoch_hours?: number;
  current_epoch_net_pnl_usd?: number;
  prior_epochs_net_pnl_usd?: number;
  is_clean_post_deploy_sample?: boolean;
  portfolio_summary?: DeployEpochsPortfolioSummary | null;
  sleeves?: Record<string, SleeveDeployEpochSummary>;
  autopilot?: SleeveDeployEpochSummary | null;
}

export interface DoctorDiagnosticsPayload {
  generated_at_utc: string;
  window: string;
  deploy_epoch: DeployEpochInfo;
  deploy_epochs?: DeployEpochsComparison | null;
  overall_status: "OK" | "WARN" | "CRIT" | string;
  summary: {
    total_checks: number;
    ok: number;
    warn: number;
    crit: number;
  };
  checks: DoctorCheckItem[];
  invariants_summary?: InvariantsSummary;
  invariants?: SystemInvariantItem[];
  active_anomalies?: ActiveAnomaly[];
  unattributed_pnl_threshold_usd?: number | null;
}

export interface ReconciliationBridgePayload {
  window: string;
  requested_window: string;
  effective_window: string;
  window_applied: boolean;
  window_note: string | null;
  paper_source?: string;
  deploy_epoch: DeployEpochInfo;
  strategy_id: string;
  mode: string;
  paper_return_bps: number;
  live_return_bps: number;
  total_tracking_diff_bps: number;
  bridge_components_bps: {
    universe_mismatch_bps: number;
    partial_alo_unhedged_delta_bps: number;
    unattributed_bps?: number;
    adverse_markout_vs_paper_fill_bps: number;
    orphan_or_illiquid_book_gaps_bps: number;
    fee_and_rebate_diff_bps: number;
    funding_timing_diff_bps: number;
  };
  worst_offenders: Array<{
    coin: string;
    impact_bps: number;
    net_pnl_usd: number;
    root_cause: string;
  }>;
  data_completeness: {
    has_attribution: boolean;
    has_paper_comparison: boolean;
    has_testnet_risk: boolean;
    windowed_paper_components_available?: boolean;
    comparable_sources?: boolean;
    has_window_fills?: boolean;
  };
}

export interface MmDiagnosticsPayload {
  strategy_id: string;
  mode: string;
  total_coins: number;
  universe_coins_count?: number;
  active_coins_count: number;
  paused_coins_count: number;
  dominant_pause_reason?: string | null;
  pause_reasons_breakdown?: Record<string, number>;
  active_quoting_ratio: number;
  feature_health?: MmFeatureHealth;
  tkan_health: {
    weights_artifact_loaded: boolean;
    warmup_progress_pct: number;
    inference_p99_us: number | null;
    rolling_ic_1s: number | null;
    rolling_ic_5s: number | null;
    active_tilt_p90_bps: number;
    tilt_std_bps: number;
    ic_by_coin: Record<string, number>;
    decayed_coins?: string[];
  };
  venue_fee_viability: Record<
    string,
    {
      maker_fee_bps: number;
      median_book_spread_bps?: number | null;
      median_book_half_spread_bps?: number | null;
      min_profitable_half_spread_bps: number;
      universe_coins_count?: number;
      active_coins_count?: number;
      viable: boolean;
    }
  >;
  horizon_calibration_audit: {
    quote_lifetime_p50_sec: number | null;
    calibration_window_sec: number | null;
    horizon_to_calib_ratio: number | null;
    status: string;
  };
  universe_selector_audit: Array<{
    coin: string;
    paused: boolean;
    pause_reason: string | null;
    active_quoting_uptime_pct: number;
    avg_half_spread_bps: number | null;
    median_book_spread_bps?: number | null;
    calibration_ok: boolean | null;
  }>;
  fill_toxicity_matrix: {
    overall: {
      vw_markout_5s_bps: number | null;
      vw_markout_30s_bps: number | null;
      coins_sampled: number;
    };
    by_session: Record<string, { fills: number; vw_markout_5s_bps: number; vw_markout_30s_bps: number }>;
    by_btc_vol_regime: Record<string, { fills: number; vw_markout_5s_bps: number; vw_markout_30s_bps: number }>;
  };
  /** Live P&L of the MM's own Testnet sub-account (`null` until the `mm_testnet_live` job has run). */
  testnet_live?: MmTestnetLive | null;
}

export interface MmTestnetLive {
  observed_at_utc: string | null;
  equity_usd: number | null;
  net_flows_usd: number | null;
  pnl_usd: number | null;
  return_pct: number | null;
  drawdown_pct: number | null;
  max_drawdown_pct: number | null;
  halted: boolean | null;
  halt_reason: string | null;
  fills_count: number | null;
  fees_usd: number | null;
  open_positions_count: number | null;
  coins: Record<
    string,
    {
      fills_count: number | null;
      maker_share_pct: number | null;
      notional_usd: number | null;
      fees_usd: number | null;
      closed_pnl_usd: number | null;
      net_pnl_usd: number | null;
    }
  >;
}

/** `/api/v1/activity` — unified chronological feed of every recorded system action. */
export type ActivityLevel = "error" | "warn" | "success" | "info";
export type ActivityCategory = "execution" | "mm" | "risk" | "scheduler" | "trade" | "rebalance" | "deploy";
export type ActivityMode = "testnet" | "paper" | "dry_run" | "system";

export interface ActivityEvent {
  id: string;
  ts_ms: number;
  observed_at_utc: string;
  level: ActivityLevel | string;
  category: ActivityCategory | string;
  strategy_id: string | null;
  mode: ActivityMode | string;
  title_en: string;
  title_ru: string;
  detail_en: string;
  detail_ru: string;
  source: string;
  context: Record<string, unknown>;
}

export interface ActivityLogPayload {
  generated_at_ms: number;
  limit: number;
  total_available: number;
  truncated: boolean;
  events: ActivityEvent[];
  counts: {
    level: Record<string, number>;
    category: Record<string, number>;
    mode: Record<string, number>;
  };
  sources: Array<{ source: string; category: string; ok: boolean; events: number }>;
  /** Current breaker state, independent of the bounded event history (absent on older backends). */
  circuit_breaker?: {
    tripped: boolean;
    severity: string;
    manual_ack_required: boolean;
    reasons: string[];
    tripped_at_ms: number | null;
    evaluated_at_ms: number | null;
  } | null;
}

export interface PositionSpreadLeg {
  side: "long" | "short";
  venue: string;
  symbol: string;
  entry_px: number | null;
  last_px: number | null;
  has_history: boolean;
}

export interface PositionSpreadPoint {
  ts_ms: number;
  long_px: number | null;
  short_px: number | null;
  spread_bps: number | null;
}

export interface PositionSpreadPayload {
  strategy_id: string;
  symbol: string;
  /** same_asset = one asset on two venues; pair = stat-arb of two assets; single = one directional leg; reserve = no legs */
  kind: "same_asset" | "pair" | "single" | "reserve";
  direction: string;
  opened_ms: number | null;
  observed_at_ms: number;
  interval: string;
  legs: PositionSpreadLeg[];
  points: PositionSpreadPoint[];
  entry_spread_bps: number | null;
  current_spread_bps: number | null;
  spread_change_bps: number | null;
  entry_z: number | null;
  /** Pair only: long/short weights relative to the average leg notional (beta-neutral sizing). */
  leg_weights?: number[] | null;
  /** True when an entry price was taken from the opening-hour candle (engine stored none). */
  entry_px_estimated?: boolean;
  sources: string[];
  warnings: string[];
}

export interface ScannerFundingPoint {
  ts_ms: number;
  short_apr_pct: number | null;
  long_apr_pct: number | null;
  /** What the pair collects: short-leg funding minus long-leg funding, annualised %. */
  net_apr_pct: number;
}

export interface ScannerHistoryPoint {
  ts_ms: number;
  spread_apr_pct: number | null;
  oracle_divergence_bps: number | null;
  exec_basis_5k_bps: number | null;
  l2_slip_5k_bps: number | null;
  payback_hours_5k: number | null;
}

export interface ScannerPairPayload {
  kind: "hip3" | "spot_perp";
  base_symbol: string;
  direction: string;
  observed_at_ms: number;
  window_start_ms: number;
  legs: Array<{ side: "long" | "short"; venue: string; symbol: string; has_history: boolean }>;
  points: PositionSpreadPoint[];
  funding: ScannerFundingPoint[];
  scanner_history: ScannerHistoryPoint[];
  snapshot: Record<string, string | number | boolean | null>;
  stats: {
    basis_now_bps: number | null;
    basis_mean_bps: number | null;
    basis_std_bps: number | null;
    realized_net_apr_24h_pct: number | null;
    realized_net_apr_7d_pct: number | null;
    funding_positive_share_pct: number | null;
    funding_hours: number;
  };
  warnings: string[];
}

export interface TradeStrategySummary {
  strategy_id: string;
  mode: string;
  closed_count: number;
  open_count: number;
  payback_rate_pct: number | null;
  premature_exits_count: number;
  avg_hold_hours: number | null;
  realized_net_pnl_usd: number;
  missing_net_pnl_count: number;
}

export interface TradesPayload {
  window: string;
  deploy_epoch: DeployEpochInfo;
  status: "closed" | "open" | "all" | string;
  strategy: string | null;
  count: number;
  total_available: number;
  duplicate_trade_ids_disambiguated: number;
  summary_by_strategy: Record<string, TradeStrategySummary>;
  trades: Array<Record<string, unknown>>;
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

export interface V2ArchitecturePayload {
  observed_at_utc: string;
  order_ledger: V2OrderLedgerSummary;
  market_data_bus: V2MarketDataBusSummary;
  low_latency_runner: V2LowLatencyRunnerSummary;
}

export interface AutopilotTrialProfile {
  is_live: boolean;
  caps: Record<"cta_cap" | "xs_cap" | "coin_cap" | "freeze_loss" | "defensive_loss" | "defensive_drawdown", number | null> | null;
  allocator: string;
  net_pnl_usd: number | null;
  excess_usd: number | null;
  double_cost_excess_usd: number | null;
  max_drawdown_pct: number | null;
  coverage: boolean;
  days: number;
  evidence_sufficient: boolean;
  mean_daily_excess_ci95_usd: [number | null, number | null] | null;
  cum_daily_excess_usd: number[];
}

export interface AutopilotTrialComparison {
  id: string;
  candidate: string;
  baseline: string;
  delta_excess_usd: number | null;
  mean_daily_delta_usd: number | null;
  simultaneous_ci95_usd: [number | null, number | null] | null;
  evidence_sufficient: boolean;
}

export interface AutopilotTrial {
  status: "collecting" | "review" | "invalid_coverage" | string;
  live_profile: string | null;
  start_ms: number | null;
  last_ms: number | null;
  days: number;
  review_days: number;
  aligned: boolean;
  complete: boolean;
  benchmark?: string | null;
  starting_capital_usd: number | null;
  environment_revision_count: number;
  profiles: Record<string, AutopilotTrialProfile>;
  comparisons: AutopilotTrialComparison[];
}

/** One open position, reduced to the shared schema of `/api/v1/portfolios`. */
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

export interface PortfolioCurve {
  dates: string[];
  return_pct: number[];
}

export type PortfolioGroup = "fund" | "fund_sleeve" | "live" | "book" | "sandbox";
export type PortfolioStatus = "running" | "paused" | "stale" | "unknown";

export interface PortfolioCompareRow {
  id: string;
  name: string;
  category: string;
  group: PortfolioGroup | string;
  mode: string;
  is_experimental: boolean;
  status: PortfolioStatus | string;
  last_update_ms: number | null;
  net_equity_usd?: number | null;
  equity_usd: number | null;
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

/** Promotion Gate of a virtual portfolio: its daily excess over Tier-0 minus the live fund's, on the
 * completed UTC days both cover, scored with the forward trial's rule. `ready` never switches the fund. */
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

export interface PortfolioBenchmark {
  id: string;
  name: string;
  kind: "tier0" | "buy_and_hold" | string;
  apr_pct?: number | null;
  return_pct: number | null;
  curve: PortfolioCurve;
}

/** `live` = every open position revalued at a live price, `partial` = some of them, `estimate` = the
 * fund scaled from its sleeves, `tick` = values of the last tick (no live price used). */
export type PortfolioPnlBasis = "live" | "partial" | "estimate" | "tick";

export interface PortfolioLivePosition {
  label: string;
  mark_px: number | null;
  pnl_usd: number | null;
  live: boolean;
}

export interface PortfolioLiveRow {
  pnl_basis: PortfolioPnlBasis | string;
  delta_usd: number | null;
  net_equity_usd?: number | null;
  equity_usd: number | null;
  pnl_usd: number | null;
  open_pnl_usd: number | null;
  return_pct: number | null;
  live_positions: number;
  stale_positions: number;
  positions: PortfolioLivePosition[];
}

export interface PortfolioLiveMarks {
  state: "live" | "stale" | "disconnected" | "missing" | string;
  live: boolean;
  snapshot_age_s: number | null;
  max_age_s: number;
  coins: number;
}

export interface PortfolioLivePayload {
  generated_at_ms: number;
  marks: PortfolioLiveMarks;
  portfolios: Record<string, PortfolioLiveRow>;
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

/** `/api/v1/portfolios/{id}` — one fund portfolio (`autopilot` or `pf_<id>`) in full. */
export interface PortfolioDetailPayload {
  id: string;
  portfolio_id: string;
  is_primary: boolean;
  spec: PortfolioDetailSpec | null;
  row: PortfolioCompareRow;
  state: PortfolioDetailState | null;
  /** Minute loss-budget estimate of the portfolio (`risk_watch.json` without private fallback prices). */
  risk_watch: PaperRiskWatch | null;
  ticks: Array<Record<string, unknown>>;
  rebalances: PortfolioRebalanceRecord[];
}

export interface AiArenaToolCall {
  name: string;
  arguments: Record<string, unknown>;
  result_summary: Record<string, unknown>;
  /** Computed by the client and put into the prompt: the model did not call the tool. */
  precomputed?: boolean;
}

export interface AiArenaRecentDecision {
  generated_at_ms: number | null;
  action: string;
  models: string[];
  safety_passed: boolean;
  fallback_reason: string | null;
  expected_net_gain_bps_7d: number | null;
  estimated_rebalance_cost_bps: number | null;
  total_latency_ms: number;
  total_tokens: number;
  total_cost_usd: number;
  tool_calls_total: number;
  rationale_summary: string;
}

export interface AiArenaStageTrace {
  stage: string;
  provider: string;
  model: string;
  action: string;
  confidence: number | null;
  expected_net_gain_bps_7d?: number | null;
  estimated_rebalance_cost_bps?: number | null;
  risk_flags?: string[];
  target_weights?: Record<string, number>;
  rationale_summary: string;
  valid_constraints: boolean;
  fallback_reason: string | null;
  tool_calls_count: number;
  tool_calls?: AiArenaToolCall[];
  input_tokens?: number;
  output_tokens?: number;
  latency_ms: number;
  estimated_cost_usd: number;
}

export interface AiArenaLatestDecision {
  generated_at_ms: number | null;
  valid_until_ms: number | null;
  packet_hash: string | null;
  action: string;
  expected_net_gain_bps_7d: number | null;
  estimated_rebalance_cost_bps: number | null;
  confidence: number | null;
  rationale_summary: string;
  risk_flags: string[];
  weights: Record<string, number>;
  total_latency_ms: number;
  total_tokens: number;
  total_cost_usd: number;
  safety_passed: boolean;
  fallback_reason: string | null;
  stages: AiArenaStageTrace[];
  champion_meta?: Record<string, unknown> | null;
}

export interface AiArenaParticipant {
  id: string;
  row_id: string;
  arm: string;
  name: string;
  description?: string;
  allocator: string;
  strategy_kind: string;
  model_id?: string | null;
  model_label?: string;
  cadence_hours?: number | null;
  is_baseline: boolean;
  status: string;
  apy_pct: number | null;
  return_pct: number | null;
  excess_vs_tier0_pct: number | null;
  excess_usd: number | null;
  delta_vs_baseline_usd: number | null;
  delta_ci95_usd: [number, number] | null;
  sharpe: number | null;
  max_drawdown_pct: number | null;
  double_cost_excess_usd: number | null;
  hold_rate_pct: number | null;
  decisions_count?: number;
  fallbacks: number;
  /** Decisions that fell back to HOLD because the LLM provider call failed. */
  provider_errors?: number;
  /** Latest fallback, e.g. `provider_error:HTTPStatusError:429:RESOURCE_EXHAUSTED`. */
  last_fallback_reason?: string | null;
  /** False when the arm can't lead the board (`provider_errors_only`, `no_decisions`, `collecting`). */
  leader_eligible?: boolean;
  leader_block_reason?: string | null;
  safety_violations: number;
  api_cost_usd: number;
  promotion_ready: boolean;
  promotion_days: number;
  latest_decision: AiArenaLatestDecision | null;
  recent_decisions?: AiArenaRecentDecision[];
}

export interface AiArenaPayload {
  cohort: string;
  /** Start of the compared period; every column of the leaderboard counts from here. */
  cohort_reset_ms?: number;
  status: string;
  days: number;
  review_days: number;
  baseline_arm: string;
  leader_id: string | null;
  /** Leader's excess over the days all eligible arms share (USD). */
  leader_score_usd?: number | null;
  leader_window_days?: number;
  total_api_cost_usd: number;
  episodes_recorded: number;
  participants: AiArenaParticipant[];
}

export interface PortfolioComparePayload {
  generated_at_utc: string;
  stale_after_hours: number;
  summary: { portfolios: number; running: number; open_positions: number; best_id: string | null };
  portfolios: PortfolioCompareRow[];
  benchmarks: PortfolioBenchmark[];
  trial: AutopilotTrial | null;
  ai_arena?: AiArenaPayload | null;
  v6_study?: {
    complete: boolean;
    days: number;
    min_days: number;
    target_net_apr_pct: number;
    windows: Record<string, Record<string, { net_apr_pct: number | null; delta_vs_control_usd: number }>>;
  };
  gaps: string[];
}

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

export interface ForwardPaperSummary {
  schema?: string | null;
  updated_at_utc?: string | null;
  isolated_from_capital: boolean;
  capital_weight_pct: number;
  current_market_phase?: string | null;
  current_market_phase_raw?: string | null;
  venue_health: Record<string, { status?: string; coins_ok?: number; coins_err?: number; last_error?: string | null }>;
  candidates: ForwardPaperCandidate[];
}

export interface UwVintageAuditDataset {
  vintage_days: number;
  matched_rows: number;
  changed_rows: number;
  revision_rate_pct: number;
  max_abs_diff: number;
}

export interface UwFeedSummary {
  schema?: string | null;
  status: string;
  updated_at_utc?: string | null;
  tickers_fetched: number;
  errors_count: number;
  crypto_proxy_gex?: {
    as_of_date?: string | null;
    cp_gex_z?: number | null;
    cp_gex_ema3?: number | null;
    n_tickers?: number;
  } | null;
  etf_gex?: {
    crypto_etf_gex_z?: number | null;
    crypto_etf_gex_ema3?: number | null;
    macro_etf_gex_z?: number | null;
    macro_etf_gex_ema3?: number | null;
    by_etf?: Record<string, { as_of_date?: string | null; gex_z?: number | null; gex_ema3?: number | null }>;
  } | null;
  vintage_audit: Record<string, UwVintageAuditDataset>;
  active_earnings_blackouts: Array<{ ticker: string; report_date: string; offset_days: number }>;
  hard_to_borrow_tickers: Array<{ ticker: string; fee_rate_pct: number; borrow_date?: string | null }>;
  upcoming_earnings: Array<{ ticker: string; report_date: string; offset_days: number }>;
}
