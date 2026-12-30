// `/api/v1/payback`: rows of the fee payback report.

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
  /** P&L columns: `null` for a Crisis-CTA leg, whose P&L the fund books only for the whole sleeve. */
  earned_carry_usd: number | null;
  basis_mtm_usd: number | null;
  net_pnl_usd: number | null;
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
