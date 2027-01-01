export interface NmrHedgeVenueAccount {
  venue: string;
  equity_usd: number;
  positions_qty: Record<string, number>;
  liquidated_bars: number;
  deleverage_events: number;
  min_equity_usd: number;
  max_mmr_util_pct: number;
  min_headroom_usd: number;
  total_fees_usd: number;
  total_funding_usd: number;
  total_price_pnl_usd: number;
  total_earn_usd: number;
  total_turnover_usd: number;
}

export interface NmrHedgeDecision {
  as_of_ms: number;
  as_of_utc: string | null;
  nmr_hedge_mode: string;
  nmr_mark_price: number | null;
  nmr_target_short_qty: number;
  nmr_target_notional_usd: number;
  nmr_target_ratio: number;
  nmr_raw_ratio: number;
  nmr_capped_by_headroom: boolean;
  nmr_squeeze_throttled: boolean;
  nmr_proxy_active: boolean;
  nmr_proxy_targets_short_qty: Record<string, number>;
  nmr_proxy_targets_notional_usd: Record<string, number>;
  nmr_funding_24h_apr_pct: number | null;
  nmr_ema20: number | null;
  nmr_liq_price_usd: number | null;
  nmr_squeeze_mult_to_liq: number | null;
  bear_cta_mode: string;
  bear_cta_venue: string;
  bear_regime: string;
  bear_breadth_count: number;
  bear_rv30: number | null;
  bear_tsmom_avg: number | null;
  bear_targets_short_qty: Record<string, number>;
  bear_targets_notional_usd: Record<string, number>;
}

export interface NmrHedgeHistoryPoint {
  bar_utc: string;
  tick_utc: string | null;
  nmr_eq_usd: number;
  bybit_eq_usd: number;
  hl_eq_usd: number;
  total_eq_usd: number;
  nmr_short_qty: number;
  bybit_max_mmr_util_pct: number;
  liquidated_bars_total: number;
  bars_processed: number;
}

export interface NmrHedgePayload {
  available: boolean;
  status: string;
  updated_at_utc: string | null;
  config_fingerprint: string | null;
  started_at_ms: number | null;
  last_bar_ms: number | null;
  last_bar_utc: string | null;
  days_tracked: number;
  forward_gate_days: number;
  gate_ready: boolean;
  nmr_total_tokens: number;
  nmr_eq_usd: number;
  total_equity_usd: number;
  bybit: NmrHedgeVenueAccount | null;
  hyperliquid: NmrHedgeVenueAccount | null;
  last_decision: NmrHedgeDecision | null;
  history: NmrHedgeHistoryPoint[];
  history_count: number;
  /** Only for the book with a price grid (`strategy=nmr_hedge_v3_grid_paper`). */
  grid?: { anchor_px: number | null; nmr_level: number; bear_index: number | null };
}
