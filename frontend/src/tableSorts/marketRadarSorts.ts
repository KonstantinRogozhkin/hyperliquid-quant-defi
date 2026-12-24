import { num } from "../helpers";
import type { SortableColumn } from "../components/SortableTable";
import type {
  BorosMarket,
  CrossDexOpp,
  CrossDexPosition,
  Hip3Opp,
  Hip3PaperPosition,
  Hip3PersistenceRow,
  SpotPerpOpportunity,
} from "../types";

export const crossDexPosCols: SortableColumn<CrossDexPosition>[] = [
  { key: "coin", k: "colCoin", value: (p) => p.coin },
  {
    key: "venue",
    k: "colVenue",
    value: (p) =>
      p.other_dex || (String(p.direction ?? "").toLowerCase().includes("extended") ? "extended" : "lighter"),
  },
  { key: "dir", k: "colDirection", value: (p) => p.direction },
  { key: "size", k: "colLegSize", num: true, value: (p) => num(p.leg_notional_usd) },
  { key: "hours", k: "colHoursHeld", num: true, value: (p) => num(p.hours_held) },
  { key: "entry", k: "colEntryApr", num: true, value: (p) => num(p.entry_spread_apr_pct) },
  { key: "live", k: "colLiveAprDual", num: true, value: (p) => num(p.live_spread_apr_pct) },
  { key: "basis", k: "colEntryBasis", num: true, value: (p) => num(p.entry_exec_basis_bps) },
  { key: "funding", k: "colFunding", num: true, value: (p) => num(p.cum_funding_usd) },
  { key: "mtm", k: "colBasisMtm", num: true, value: (p) => num(p.cum_basis_mtm_usd) },
  { key: "pnl", k: "colNetPnl", num: true, value: (p) => num(p.net_pnl_usd) },
];

export const crossDexOppCols: SortableColumn<CrossDexOpp>[] = [
  { key: "coin", k: "colCoin", value: (o) => o.coin },
  { key: "venue", k: "colVenue", value: (o) => o.other_dex },
  { key: "dir", k: "colDirection", value: (o) => o.direction },
  { key: "hl", k: "colHlApr", num: true, value: (o) => num(o.hl_apr_pct) },
  { key: "other", k: "colOtherApr", num: true, value: (o) => num(o.other_apr_pct) },
  { key: "spread", k: "colSpreadApr", num: true, value: (o) => num(o.spread_apr_pct) },
  { key: "basis", k: "colFavBasis", num: true, value: (o) => num(o.exec_basis_10k_bps ?? o.favorable_basis_bps) },
  { key: "slip", k: "colDexL2Slip10k", num: true, value: (o) => num(o.l2_slip_10k_bps) },
  { key: "be", k: "colBreakeven", num: true, value: (o) => num(o.depth_be_10k_h !== undefined ? o.depth_be_10k_h : o.breakeven_hours) },
];

export function h2Cols(useLiveH2: boolean): SortableColumn<Record<string, unknown>>[] {
  return [
    { key: "coin", k: "colCoin", value: (c) => String(c.coin ?? "") },
    { key: "mark", k: "colMark", num: true, value: (c) => num(c.mark_px) },
    ...(useLiveH2
      ? [
          { key: "tot05", k: "colTotal05" as const, num: true, value: (c: Record<string, unknown>) => num(c.total_0_5_usd) },
          { key: "ls05", k: "colLongShort05" as const, num: true, value: (c: Record<string, unknown>) => num(c.long_0_5_usd) },
        ]
      : []),
    { key: "tot010", k: "colTotal010", num: true, value: (c) => num(c.total_0_10_usd) },
    ...(useLiveH2
      ? [{ key: "wall", k: "colNearestWall" as const, num: true, value: (c: Record<string, unknown>) => num(c.nearest_wall_pct) }]
      : [
          { key: "nl", k: "colNearestL" as const, num: true, value: (c: Record<string, unknown>) => num(c.nearest_long_dist_pct) },
          { key: "ns", k: "colNearestS" as const, num: true, value: (c: Record<string, unknown>) => num(c.nearest_short_dist_pct) },
        ]),
    { key: "bias", k: "colBias", value: (c) => String(c.cascade_bias ?? "") },
  ];
}

export const l1ReadCols: SortableColumn<Record<string, unknown>>[] = [
  { key: "coin", k: "colCoin", value: (o) => String(o.coin ?? "") },
  { key: "l1", k: "colL1ReadMark", num: true, value: (o) => num(o.l1read_mark_px) },
  { key: "rest", k: "colRestMark", num: true, value: (o) => num(o.rest_mark_px) },
  { key: "drift", k: "colDrift", num: true, value: (o) => num(o.drift_bps) },
];

export const h5Cols: SortableColumn<Record<string, unknown>>[] = [
  { key: "coin", k: "colCoin", value: (e) => String(e.coin ?? "") },
  { key: "side", k: "colHlpSide", value: (e) => String(e.hlp_side ?? "") },
  { key: "net", k: "colHlpNetUsd", num: true, value: (e) => num(e.hlp_net_usd) },
  { key: "share", k: "colHlpTvlShare", num: true, value: (e) => num(e.hlp_tvl_share_pct) },
  { key: "vaults", k: "colVaultsCount", num: true, value: (e) => num(e.vaults_holding) },
  { key: "alert", k: "colAlert", num: true, value: (e) => (e.alert ? 1 : 0) },
];

export const h6Cols: SortableColumn<Record<string, unknown>>[] = [
  { key: "coin", k: "colCoin", value: (e) => String(e.coin ?? "") },
  { key: "mid", k: "colMidMarkBps", num: true, value: (e) => num(e.mid_vs_mark_bps) },
  { key: "mark", k: "colMarkOracleBps", num: true, value: (e) => num(e.mark_vs_oracle_bps) },
  { key: "fund", k: "colFundingApr", num: true, value: (e) => num(e.funding_apr_pct) },
  { key: "type", k: "colStressType", value: (e) => String(e.stress_type ?? "") },
];

export const h4Cols: SortableColumn<Record<string, unknown>>[] = [
  { key: "dex", k: "colDex", value: (e) => String(e.dex ?? "") },
  { key: "pool", k: "colPool", value: (e) => String(e.pool ?? "") },
  { key: "spread", k: "colPegAdjSpread", num: true, value: (e) => num(e.peg_adjusted_spread_bps) },
  { key: "net", k: "colNetArb", num: true, value: (e) => num(e.net_arb_bps) },
  { key: "slip", k: "colSlip25k", num: true, value: (e) => num(e.slippage_25k_bps) },
  { key: "depth", k: "colV3Depth", num: true, value: (e) => num(e.virtual_depth_usd) },
  { key: "alert", k: "colAlert", num: true, value: (e) => (e.alert ? 1 : 0) },
];

export function hip3PersistCols(proMode: boolean): SortableColumn<Hip3PersistenceRow>[] {
  return [
    { key: "ticker", k: "colTicker", value: (r) => r.base_symbol },
    { key: "status", k: "colStatus", num: true, value: (r) => (r.active_in_latest_tick === false ? 0 : 1) },
    { key: "legs", k: "colLegs", value: (r) => `${r.short_symbol}/${r.long_symbol}` },
    ...(proMode
      ? [
          { key: "ticks", k: "colTicks" as const, num: true, value: (r: Hip3PersistenceRow) => num(r.ticks_seen) },
          { key: "raw", k: "colRawStreak" as const, num: true, value: (r: Hip3PersistenceRow) => num(r.raw_apr_streak) },
        ]
      : []),
    { key: "clean", k: "colCleanStreak", num: true, value: (r) => num(r.clean_streak) },
    { key: "flips", k: "colFlips", num: true, value: (r) => num(r.direction_flips ?? 0) },
    { key: "latest", k: "colLatestApr", num: true, value: (r) => num(r.latest_apr_pct) },
    { key: "median", k: "colMedianApr", num: true, value: (r) => num(r.median_apr_pct) },
    { key: "odiv", k: "colMedianOracleDiv", num: true, value: (r) => num(r.median_oracle_div_bps) },
    { key: "mode", k: "colMode", num: true, value: (r) => (r.both_growth_mode ? 1 : 0) },
  ];
}

export const hip3LiveCols: SortableColumn<Hip3Opp>[] = [
  { key: "ticker", k: "colTicker", value: (o) => o.base_symbol },
  { key: "legs", k: "colLegs", value: (o) => `${o.short_symbol}/${o.long_symbol}` },
  { key: "spread", k: "colSpreadApr", num: true, value: (o) => num(o.spread_apr_pct) },
  { key: "netsplit", k: "colNetSplitApr", num: true, value: (o) => num(o.net_apr_split_margin_pct) },
  { key: "odiv", k: "colOracleDiv", num: true, value: (o) => num(o.oracle_divergence_bps) },
  { key: "slip", k: "colL2Slip5k", num: true, value: (o) => num(o.l2_slip_5k_bps) },
  { key: "payback", k: "colPayback5k", num: true, value: (o) => num(o.payback_hours_5k) },
  { key: "lock", k: "colGmLockDays", num: true, value: (o) => num(o.min_growth_lock_days_left) },
];

export function borosCols(proMode: boolean): SortableColumn<BorosMarket>[] {
  return [
    { key: "market", k: "colMarket", value: (m) => m.name || m.symbol },
    { key: "dtm", k: "colDtm", num: true, value: (m) => num(m.days_to_maturity) },
    { key: "bid", k: "colFixedBid", num: true, value: (m) => num(m.best_bid_apr_pct) },
    { key: "flt", k: "colFloat", num: true, value: (m) => num(m.floating_apr_pct) },
    { key: "edge", k: "colLockEdge", num: true, value: (m) => num(m.fixed_minus_float_bid_pct) },
    ...(proMode
      ? [{ key: "hurdle", k: "colLockHurdle" as const, num: true, value: (m: BorosMarket) => num((m as unknown as Record<string, unknown>).dynamic_lock_hurdle_apr_pct) }]
      : []),
    { key: "voloi", k: "colVolOi", num: true, value: (m) => num((m as unknown as Record<string, unknown>).volume_24h) },
    { key: "action", k: "colAction", value: (m) => m.recommended_action ?? "" },
  ];
}

export const yieldStackCols: SortableColumn<{ name?: string; rate_type?: string; net_deposit_apr_pct?: number; spread_vs_hlp_pct?: number; liq_buffer_pct?: number }>[] = [
  { key: "name", k: "colYieldStrategy", value: (s) => s.name ?? "" },
  { key: "rate", k: "colRateType", value: (s) => s.rate_type ?? "" },
  { key: "net", k: "colNetApr", num: true, value: (s) => num(s.net_deposit_apr_pct) },
  { key: "vshlp", k: "colVsHlp", num: true, value: (s) => num(s.spread_vs_hlp_pct) },
  { key: "buf", k: "colLiqBuf", num: true, value: (s) => num(s.liq_buffer_pct) },
];

export const spotScanCols: SortableColumn<SpotPerpOpportunity>[] = [
  { key: "coin", k: "colCoin", value: (o) => o.base_symbol },
  { key: "pair", k: "colPair", value: (o) => o.spot_pair },
  { key: "fund", k: "colFundingApr", num: true, value: (o) => num(o.funding_apr_pct) },
  { key: "net", k: "colNetDepApr", num: true, value: (o) => num(o.net_deposit_apr_pct) },
  { key: "basis", k: "colMarkBasis", num: true, value: (o) => num(o.mark_basis_bps) },
  { key: "be", k: "colBreakeven", num: true, value: (o) => num(o.payback_hours) },
  { key: "status", k: "colScanStatus", num: true, value: (o) => (o.eligible ? 1 : 0) },
];

export const hip3PaperPosCols: SortableColumn<Hip3PaperPosition>[] = [
  { key: "ticker", k: "colTicker", value: (p) => p.base_symbol },
  { key: "legs", k: "colLegs", value: (p) => `${p.short_symbol}/${p.long_symbol}` },
  { key: "mode", k: "colMode", num: true, value: (p) => (p.both_growth_mode ? 1 : 0) },
  { key: "notional", k: "colLegNotional", num: true, value: (p) => num(p.leg_notional_usd) },
  { key: "apr", k: "colLiveApr", num: true, value: (p) => num(p.live_spread_apr_pct) },
  { key: "odiv", k: "colOracleDiv", num: true, value: (p) => num(p.live_oracle_div_bps) },
  { key: "hours", k: "colHours", num: true, value: (p) => num(p.hours_held) },
  { key: "funding", k: "colFunding", num: true, value: (p) => num(p.cum_funding_usd) },
  { key: "mtm", k: "colBasisMtm", num: true, value: (p) => num(p.cum_basis_mtm_usd) },
  { key: "pnl", k: "colNetPnl", num: true, value: (p) => num(p.net_pnl_usd) },
];
