// Market making: settlement study, order-flow calibration and `/api/v1/mm/diagnostics` blocks.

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

export interface MmVenueFeeViability {
  maker_fee_bps: number;
  median_book_spread_bps?: number | null;
  median_book_half_spread_bps?: number | null;
  min_profitable_half_spread_bps: number;
  universe_coins_count?: number;
  active_coins_count?: number;
  viable: boolean;
}

export interface MmFillToxicity {
  fills: number;
  vw_markout_5s_bps: number;
  vw_markout_30s_bps: number;
}

export interface MmFillToxicityMatrix {
  overall: {
    vw_markout_5s_bps: number | null;
    vw_markout_30s_bps: number | null;
    coins_sampled: number;
  };
  by_session: Record<string, MmFillToxicity>;
  by_btc_vol_regime: Record<string, MmFillToxicity>;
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
