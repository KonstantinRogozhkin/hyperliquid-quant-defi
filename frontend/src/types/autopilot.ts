// Autopilot fund: state, minute risk watch, attribution and the forward trial of its risk profiles.
import type { DeployEpochInfo } from "../types.generated";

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
