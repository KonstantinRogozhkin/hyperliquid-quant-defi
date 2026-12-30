// Promoted alpha pool, forward-paper candidates and the Unusual Whales feed.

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

export interface ForwardPaperVenueHealth {
  status?: string;
  coins_ok?: number;
  coins_err?: number;
  last_error?: string | null;
}

export interface UwCryptoProxyGex {
  as_of_date?: string | null;
  cp_gex_z?: number | null;
  cp_gex_ema3?: number | null;
  n_tickers?: number;
}

export interface UwEtfGex {
  crypto_etf_gex_z?: number | null;
  crypto_etf_gex_ema3?: number | null;
  macro_etf_gex_z?: number | null;
  macro_etf_gex_ema3?: number | null;
  by_etf?: Record<string, { as_of_date?: string | null; gex_z?: number | null; gex_ema3?: number | null }>;
}

export interface UwEarningsEvent {
  ticker: string;
  report_date: string;
  offset_days: number;
}

export interface UwHardToBorrowTicker {
  ticker: string;
  fee_rate_pct: number;
  borrow_date?: string | null;
}

export interface UwVintageAuditDataset {
  vintage_days: number;
  matched_rows: number;
  changed_rows: number;
  revision_rate_pct: number;
  max_abs_diff: number;
}
