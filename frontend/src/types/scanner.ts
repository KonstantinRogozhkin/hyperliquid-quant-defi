// Live arbitrage scanner and price history of position legs.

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
