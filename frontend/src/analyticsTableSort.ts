import { shownApy, shownReadiness } from "./evidence";
import type {
  AutopilotSleeveRow,
  HorizonMetrics,
  LeaderboardRow,
  OlsExposureRow,
  SpotPerpOpportunity,
  StrategyLeverageRow,
} from "./types";

export type SortDir = "asc" | "desc";
export type TableSortState<K extends string> = { key: K; dir: SortDir } | null;

export function toggleTableSort<K extends string>(
  prev: TableSortState<K>,
  nextKey: K,
  defaultDir: SortDir,
): { key: K; dir: SortDir } {
  if (prev?.key === nextKey) {
    return { key: nextKey, dir: prev.dir === "asc" ? "desc" : "asc" };
  }
  return { key: nextKey, dir: defaultDir };
}

export function finiteNum(v: number | null | undefined): number | null {
  return typeof v === "number" && Number.isFinite(v) ? v : null;
}

export function compareNullableNumbers(
  a: number | null | undefined,
  b: number | null | undefined,
  dir: SortDir,
): number {
  const na = finiteNum(a);
  const nb = finiteNum(b);
  if (na === null && nb === null) return 0;
  if (na === null) return 1;
  if (nb === null) return -1;
  if (na === nb) return 0;
  return (dir === "asc" ? 1 : -1) * (na - nb);
}

export function compareText(
  a: string | null | undefined,
  b: string | null | undefined,
  dir: SortDir,
  locale: string,
): number {
  const sa = (a ?? "").trim();
  const sb = (b ?? "").trim();
  if (!sa && !sb) return 0;
  if (!sa) return 1;
  if (!sb) return -1;
  const cmp = sa.localeCompare(sb, locale, { sensitivity: "base", numeric: true });
  if (cmp === 0) return 0;
  return (dir === "asc" ? 1 : -1) * cmp;
}

export function sortByColumn<T, K extends string>(
  rows: readonly T[],
  sort: TableSortState<K>,
  compare: (a: T, b: T, key: K, dir: SortDir) => number,
): T[] {
  if (!sort) return [...rows];
  return rows
    .map((row, idx) => ({ row, idx }))
    .sort((a, b) => compare(a.row, b.row, sort.key, sort.dir) || a.idx - b.idx)
    .map(({ row }) => row);
}

export type LeaderboardSortKey =
  | "name"
  | "category"
  | "readiness"
  | "capacity"
  | "ret_7d"
  | "ret_30d"
  | "ret_ytd"
  | "ret_all"
  | "sharpe"
  | "sortino"
  | "max_dd"
  | "dd_recov"
  | "pos_days"
  | "win_loss"
  | "share_px";

export const LEADERBOARD_DEFAULT_DIR: Record<LeaderboardSortKey, SortDir> = {
  name: "asc",
  category: "asc",
  readiness: "desc",
  capacity: "desc",
  ret_7d: "desc",
  ret_30d: "desc",
  ret_ytd: "desc",
  ret_all: "desc",
  sharpe: "desc",
  sortino: "desc",
  max_dd: "desc",
  dd_recov: "desc",
  pos_days: "desc",
  win_loss: "desc",
  share_px: "desc",
};

export function getLeaderboardHorizons(
  r: LeaderboardRow,
  feeMode: "gross" | "net",
  showMode: "returns" | "apy",
): HorizonMetrics {
  if (feeMode === "gross") {
    return showMode === "returns" ? r.gross_returns : shownApy(r, r.gross_apy);
  }
  return showMode === "returns" ? r.net_returns : shownApy(r, r.net_apy);
}

function ddRecoveryValue(r: LeaderboardRow, feeMode: "gross" | "net"): number | null {
  return feeMode === "gross"
    ? r.dd_recovery_days
    : r.dd_recovery_net_days !== undefined
      ? r.dd_recovery_net_days
      : r.dd_recovery_days;
}

function ddUnderwaterValue(r: LeaderboardRow, feeMode: "gross" | "net"): number | null {
  const raw =
    feeMode === "gross"
      ? (r.current_underwater_days ?? 0)
      : (r.current_underwater_net_days ?? r.current_underwater_days ?? 0);
  const v = finiteNum(raw);
  return v !== null && v > 0 ? v : null;
}

function streakPair(r: LeaderboardRow, feeMode: "gross" | "net"): { win: number | null; loss: number | null } {
  const rawWin = feeMode === "net" ? (r.longest_win_streak_net ?? r.longest_win_streak) : r.longest_win_streak;
  const rawLoss = feeMode === "net" ? (r.longest_loss_streak_net ?? r.longest_loss_streak) : r.longest_loss_streak;
  const win = finiteNum(rawWin);
  const loss = finiteNum(rawLoss);
  if (win === null || loss === null) return { win: null, loss: null };
  return { win, loss };
}

export function sortLeaderboardRows(
  rows: readonly LeaderboardRow[],
  sort: TableSortState<LeaderboardSortKey>,
  opts: {
    feeMode: "gross" | "net";
    showMode: "returns" | "apy";
    lang: "en" | "ru";
    catLabel: (cat: string) => string;
  },
): LeaderboardRow[] {
  const locale = opts.lang === "ru" ? "ru" : "en";
  return sortByColumn(rows, sort, (a, b, key, dir) => {
    switch (key) {
      case "name":
        return compareText(a.name, b.name, dir, locale);
      case "category":
        return compareText(opts.catLabel(a.category), opts.catLabel(b.category), dir, locale);
      case "readiness":
        return compareNullableNumbers(
          a.is_benchmark ? null : shownReadiness(a)?.scorePct,
          b.is_benchmark ? null : shownReadiness(b)?.scorePct,
          dir,
        );
      case "capacity":
        return (
          compareNullableNumbers(
            a.is_benchmark ? null : a.capacity?.capacity_cap_usd,
            b.is_benchmark ? null : b.capacity?.capacity_cap_usd,
            dir,
          ) ||
          compareNullableNumbers(
            a.is_benchmark ? null : a.capacity?.utilization_pct,
            b.is_benchmark ? null : b.capacity?.utilization_pct,
            dir,
          )
        );
      case "ret_7d":
        return compareNullableNumbers(
          getLeaderboardHorizons(a, opts.feeMode, opts.showMode)["7d"],
          getLeaderboardHorizons(b, opts.feeMode, opts.showMode)["7d"],
          dir,
        );
      case "ret_30d":
        return compareNullableNumbers(
          getLeaderboardHorizons(a, opts.feeMode, opts.showMode)["30d"],
          getLeaderboardHorizons(b, opts.feeMode, opts.showMode)["30d"],
          dir,
        );
      case "ret_ytd":
        return compareNullableNumbers(
          getLeaderboardHorizons(a, opts.feeMode, opts.showMode).ytd,
          getLeaderboardHorizons(b, opts.feeMode, opts.showMode).ytd,
          dir,
        );
      case "ret_all":
        return compareNullableNumbers(
          getLeaderboardHorizons(a, opts.feeMode, opts.showMode).all_time,
          getLeaderboardHorizons(b, opts.feeMode, opts.showMode).all_time,
          dir,
        );
      case "sharpe":
        return compareNullableNumbers(
          opts.feeMode === "gross" ? a.sharpe_gross : a.sharpe_net,
          opts.feeMode === "gross" ? b.sharpe_gross : b.sharpe_net,
          dir,
        );
      case "sortino":
        return compareNullableNumbers(
          opts.feeMode === "gross" ? a.sortino_gross : a.sortino_net,
          opts.feeMode === "gross" ? b.sortino_gross : b.sortino_net,
          dir,
        );
      case "max_dd":
        return compareNullableNumbers(
          opts.feeMode === "gross" ? a.max_dd_gross_pct : a.max_dd_net_pct,
          opts.feeMode === "gross" ? b.max_dd_gross_pct : b.max_dd_net_pct,
          dir,
        );
      case "dd_recov":
        return (
          compareNullableNumbers(ddRecoveryValue(a, opts.feeMode), ddRecoveryValue(b, opts.feeMode), dir) ||
          compareNullableNumbers(ddUnderwaterValue(a, opts.feeMode), ddUnderwaterValue(b, opts.feeMode), dir)
        );
      case "pos_days": {
        const pa = opts.feeMode === "net" ? (a.positive_days_net_pct ?? a.positive_days_pct) : a.positive_days_pct;
        const pb = opts.feeMode === "net" ? (b.positive_days_net_pct ?? b.positive_days_pct) : b.positive_days_pct;
        return compareNullableNumbers(pa, pb, dir);
      }
      case "win_loss": {
        const sa = streakPair(a, opts.feeMode);
        const sb = streakPair(b, opts.feeMode);
        return (
          compareNullableNumbers(sa.win, sb.win, dir) ||
          compareNullableNumbers(sa.loss, sb.loss, "asc")
        );
      }
      case "share_px": {
        const spa = a.is_benchmark ? a.spot_price_usd : opts.feeMode === "gross" ? a.share_price_gross : a.share_price_net;
        const spb = b.is_benchmark ? b.spot_price_usd : opts.feeMode === "gross" ? b.share_price_gross : b.share_price_net;
        return compareNullableNumbers(spa, spb, dir);
      }
      default:
        return 0;
    }
  });
}

export type OlsSortKey = "name" | "beta" | "r2_pct" | "alpha_ann_pct" | "days";

export const OLS_DEFAULT_DIR: Record<OlsSortKey, SortDir> = {
  name: "asc",
  beta: "desc",
  r2_pct: "desc",
  alpha_ann_pct: "desc",
  days: "desc",
};

export function sortOlsRows(
  rows: readonly OlsExposureRow[],
  sort: TableSortState<OlsSortKey>,
  lang: "en" | "ru",
): OlsExposureRow[] {
  const locale = lang === "ru" ? "ru" : "en";
  return sortByColumn(rows, sort, (a, b, key, dir) => {
    switch (key) {
      case "name":
        return compareText(a.name, b.name, dir, locale);
      case "beta":
        return compareNullableNumbers(a.beta, b.beta, dir);
      case "r2_pct":
        return compareNullableNumbers(a.r2_pct, b.r2_pct, dir);
      case "alpha_ann_pct":
        return compareNullableNumbers(a.alpha_ann_pct, b.alpha_ann_pct, dir);
      case "days":
        return compareNullableNumbers(a.days, b.days, dir);
      default:
        return 0;
    }
  });
}

export type LiveRiskSortKey =
  | "strategy"
  | "current_leverage"
  | "leverage_30d_avg"
  | "leverage_30d_max"
  | "net_exposure_pct"
  | "nav_guard_triggers";

export const LIVE_RISK_DEFAULT_DIR: Record<LiveRiskSortKey, SortDir> = {
  strategy: "asc",
  current_leverage: "desc",
  leverage_30d_avg: "desc",
  leverage_30d_max: "desc",
  net_exposure_pct: "desc",
  nav_guard_triggers: "desc",
};

export function sortLiveRiskRows(
  rows: readonly StrategyLeverageRow[],
  sort: TableSortState<LiveRiskSortKey>,
  lang: "en" | "ru",
): StrategyLeverageRow[] {
  const locale = lang === "ru" ? "ru" : "en";
  return sortByColumn(rows, sort, (a, b, key, dir) => {
    switch (key) {
      case "strategy":
        return compareText(a.strategy, b.strategy, dir, locale);
      case "current_leverage":
        return compareNullableNumbers(a.current_leverage, b.current_leverage, dir);
      case "leverage_30d_avg":
        return compareNullableNumbers(a.leverage_30d_avg, b.leverage_30d_avg, dir);
      case "leverage_30d_max":
        return compareNullableNumbers(a.leverage_30d_max, b.leverage_30d_max, dir);
      case "net_exposure_pct":
        return compareNullableNumbers(a.net_exposure_pct, b.net_exposure_pct, dir);
      case "nav_guard_triggers":
        return compareNullableNumbers(a.nav_guard_triggers, b.nav_guard_triggers, dir);
      default:
        return 0;
    }
  });
}

export type SleeveSortKey =
  | "name"
  | "category"
  | "target_weight_pct"
  | "actual_weight_pct"
  | "drift_pct"
  | "allocation_usd"
  | "executed_delta"
  | "plan_delta";

export const SLEEVE_DEFAULT_DIR: Record<SleeveSortKey, SortDir> = {
  name: "asc",
  category: "asc",
  target_weight_pct: "desc",
  actual_weight_pct: "desc",
  drift_pct: "desc",
  allocation_usd: "desc",
  executed_delta: "desc",
  plan_delta: "desc",
};

export function sortSleeveRows(
  rows: readonly AutopilotSleeveRow[],
  sort: TableSortState<SleeveSortKey>,
  opts: {
    lang: "en" | "ru";
    catLabel: (cat: string) => string;
    lastRebalanceDeltas?: Record<string, number> | null;
    rebalanceContributions?: Record<string, { daily_delta_usd?: number | null }> | null;
  },
): AutopilotSleeveRow[] {
  const locale = opts.lang === "ru" ? "ru" : "en";
  return sortByColumn(rows, sort, (a, b, key, dir) => {
    switch (key) {
      case "name":
        return compareText(a.name, b.name, dir, locale);
      case "category":
        return compareText(opts.catLabel(a.category), opts.catLabel(b.category), dir, locale);
      case "target_weight_pct":
        return compareNullableNumbers(a.target_weight_pct, b.target_weight_pct, dir);
      case "actual_weight_pct":
        return compareNullableNumbers(a.actual_weight_pct, b.actual_weight_pct, dir);
      case "drift_pct":
        return compareNullableNumbers(a.drift_pct, b.drift_pct, dir);
      case "allocation_usd":
        return compareNullableNumbers(a.allocation_usd, b.allocation_usd, dir);
      case "executed_delta":
        return compareNullableNumbers(
          opts.lastRebalanceDeltas?.[a.name] ?? null,
          opts.lastRebalanceDeltas?.[b.name] ?? null,
          dir,
        );
      case "plan_delta":
        return compareNullableNumbers(
          opts.rebalanceContributions?.[a.name]?.daily_delta_usd ?? null,
          opts.rebalanceContributions?.[b.name]?.daily_delta_usd ?? null,
          dir,
        );
      default:
        return 0;
    }
  });
}

export type ScannerSortKey =
  | "pair"
  | "tier"
  | "funding_apr_pct"
  | "net_deposit_apr_pct"
  | "exec_basis_bps"
  | "entry_l2_slip_bps"
  | "status";

export const SCANNER_DEFAULT_DIR: Record<ScannerSortKey, SortDir> = {
  pair: "asc",
  tier: "asc",
  funding_apr_pct: "desc",
  net_deposit_apr_pct: "desc",
  exec_basis_bps: "desc",
  entry_l2_slip_bps: "desc",
  status: "asc",
};

export function sortScannerRows(
  rows: readonly SpotPerpOpportunity[],
  sort: TableSortState<ScannerSortKey>,
  opts: {
    lang: "en" | "ru";
    venueTierLabel: (lbl: string) => string;
    rejectReasonLabel: (raw: string | undefined) => string;
  },
): SpotPerpOpportunity[] {
  const locale = opts.lang === "ru" ? "ru" : "en";
  return sortByColumn(rows, sort, (a, b, key, dir) => {
    switch (key) {
      case "pair":
        return compareText(`${a.spot_token}→${a.base_symbol}`, `${b.spot_token}→${b.base_symbol}`, dir, locale);
      case "tier":
        return compareText(opts.venueTierLabel(a.asset_tier), opts.venueTierLabel(b.asset_tier), dir, locale);
      case "funding_apr_pct":
        return compareNullableNumbers(a.funding_apr_pct, b.funding_apr_pct, dir);
      case "net_deposit_apr_pct":
        return compareNullableNumbers(a.net_deposit_apr_pct, b.net_deposit_apr_pct, dir);
      case "exec_basis_bps":
        return compareNullableNumbers(a.exec_basis_bps, b.exec_basis_bps, dir);
      case "entry_l2_slip_bps":
        return compareNullableNumbers(a.entry_l2_slip_bps, b.entry_l2_slip_bps, dir);
      case "status": {
        if (a.eligible !== b.eligible) {
          const rank = a.eligible ? -1 : 1;
          return dir === "asc" ? rank : -rank;
        }
        return compareText(
          a.eligible ? "" : opts.rejectReasonLabel(a.reject_reason),
          b.eligible ? "" : opts.rejectReasonLabel(b.reject_reason),
          dir,
          locale,
        );
      }
      default:
        return 0;
    }
  });
}
