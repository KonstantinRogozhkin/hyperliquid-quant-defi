// Testnet account: audit records, risk snapshot, attribution and the ALO executor.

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
