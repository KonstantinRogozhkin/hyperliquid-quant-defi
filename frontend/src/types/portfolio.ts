// Portfolio comparison: group and status codes, the live overlay and the V6 study.

export type PortfolioGroup = "fund" | "fund_sleeve" | "live" | "book" | "sandbox";

export type PortfolioStatus = "running" | "paused" | "stale" | "unknown";

/** `live` = every open position revalued at a live price, `partial` = some of them, `estimate` = the
 * fund scaled from its sleeves, `tick` = values of the last tick (no live price used). */
export type PortfolioPnlBasis = "live" | "partial" | "estimate" | "tick";

export interface PortfolioLivePosition {
  label: string;
  mark_px: number | null;
  pnl_usd: number | null;
  live: boolean;
}

export interface PortfolioLiveRow {
  pnl_basis: PortfolioPnlBasis | string;
  delta_usd: number | null;
  net_equity_usd?: number | null;
  equity_usd: number | null;
  pnl_usd: number | null;
  open_pnl_usd: number | null;
  return_pct: number | null;
  live_positions: number;
  stale_positions: number;
  positions: PortfolioLivePosition[];
}

export interface PortfolioLiveMarks {
  state: "live" | "stale" | "disconnected" | "missing" | string;
  live: boolean;
  snapshot_age_s: number | null;
  max_age_s: number;
  coins: number;
}

export interface PortfolioLivePayload {
  generated_at_ms: number;
  marks: PortfolioLiveMarks;
  portfolios: Record<string, PortfolioLiveRow>;
}

export interface PortfolioV6Study {
  complete: boolean;
  days: number;
  min_days: number;
  target_net_apr_pct: number;
  windows: Record<string, Record<string, { net_apr_pct: number | null; delta_vs_control_usd: number }>>;
}
