// Trade journal: entry and exit audit, live health and per-strategy summary.

export interface TradeExitDiagnostics {
  min_payback_hours_at_entry: number | null;
  hold_to_payback_ratio: number | null;
  premature_exit_flag: boolean;
  entry_signal_ewma_apr: number | null;
  exit_spot_apr: number | null;
  exit_ewma_24h_apr: number | null;
  exit_cost_vs_24h_bleed_ratio: number | null;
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
