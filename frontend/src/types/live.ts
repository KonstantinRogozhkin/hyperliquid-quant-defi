// `/api/v1/live/account`: the connected wallet.

export interface LivePerpPosition {
  coin: string;
  side: "LONG" | "SHORT" | string;
  szi: number;
  entry_px: number | null;
  mark_px: number | null;
  oracle_px: number | null;
  liquidation_px: number | null;
  position_value_usd: number;
  margin_used_usd: number;
  leverage_type: string;
  leverage_value: number;
  unrealized_pnl_usd: number;
  roe_pct: number | null;
  funding_apr_pct: number | null;
  cum_funding_since_open_usd: number;
  cum_funding_all_time_usd: number;
}

export interface LiveOpenOrder {
  oid: number | string | null;
  coin: string;
  side: "BUY" | "SELL" | string;
  limit_px: number;
  sz: number;
  orig_sz: number;
  filled_sz: number;
  notional_usd: number;
  order_type: string;
  tif: string;
  is_alo: boolean;
  reduce_only: boolean;
  is_trigger: boolean;
  timestamp_ms: number;
  timestamp_utc: string | null;
}

export interface LiveSpotBalance {
  coin: string;
  total: number;
  hold: number;
  available: number;
  mid_px_usd: number | null;
  value_usd: number | null;
  entry_ntl_usd: number | null;
}

export interface LiveVaultEntry {
  vault_address: string;
  name: string;
  is_hlp: boolean;
  equity_usd: number;
  locked_until_ms: number | null;
}

export interface LiveSubaccountEntry {
  name: string;
  address: string;
  equity_usd: number;
}

export interface LiveFillEntry {
  tid: number | string | null;
  oid: number | string | null;
  coin: string;
  dir: string;
  side: "BUY" | "SELL" | string;
  px: number;
  sz: number;
  notional_usd: number;
  fee_raw?: number;
  fee_usd: number | null;
  fee_token: string;
  closed_pnl_usd: number;
  is_maker: boolean;
  time_ms: number;
  time_utc: string | null;
}

export interface LiveAccountPayload {
  observed_at_utc: string;
  observed_at_ms: number;
  network: "mainnet" | "testnet" | string;
  account_address: string;
  account_mode: string;
  is_unified_account: boolean;
  degraded_sections?: string[];
  /** HIP-3 builder dexes that hold money or a position; their equity is in `summary.hip3_account_value_usd`. */
  hip3_active_dexes?: string[];
  /** Number of builder dexes past the scan limit: they are not read at all. */
  hip3_dexes_skipped?: number;
  cache_hit: boolean;
  cache_age_s: number;
  cache_ttl_s: number;
  summary: {
    total_net_worth_usd: number | null;
    perp_equity_usd: number | null;
    raw_perp_account_value_usd: number;
    hip3_account_value_usd?: number | null;
    free_margin_usd: number;
    withdrawable_usd: number;
    margin_used_usd: number;
    maintenance_margin_usd: number;
    gross_notional_usd: number;
    net_delta_usd: number;
    gross_leverage: number;
    unrealized_pnl_usd: number;
    spot_total_usd: number | null;
    spot_non_usdc_usd: number | null;
    vaults_equity_usd: number | null;
    /** HYPE in the staking account (delegated, undelegated, pending withdrawal) and its value, part of the net worth. */
    staking_hype?: number | null;
    staking_equity_usd?: number | null;
    open_positions_count: number;
    open_orders_count: number | null;
  };
  positions: LivePerpPosition[];
  open_orders: LiveOpenOrder[];
  spot_balances: LiveSpotBalance[];
  vaults: LiveVaultEntry[];
  subaccounts: LiveSubaccountEntry[];
  recent_fills: LiveFillEntry[];
}
