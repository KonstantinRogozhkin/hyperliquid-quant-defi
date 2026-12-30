// `/api/v1/analytics`: leaderboard rows, curves, exposure and readiness.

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

export interface AnalyticsFactorExposure {
  factor: string;
  factor_days: number;
  rows: OlsExposureRow[];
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
