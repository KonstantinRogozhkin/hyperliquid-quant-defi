// Strategy paper books, scans and `/api/v1/strategies/{id}`.
import type { LeaderboardRow } from "./analytics";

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

export interface PaperTick {
  tick_hour_ms: number;
  equity_usd: number;
  net_pnl_usd: number;
  fund_pnl_usd: number;
  cost_pnl_usd: number;
  turnover: number;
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
