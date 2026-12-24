import { num } from "./helpers";
import type { AnalyticsPayload, PortfolioCompareRow } from "./types";

/**
 * Daily history of one portfolio or strategy book: the live track record, the period before launch and
 * the correlations of what it holds. Everything here is arithmetic over payloads the API already serves.
 */

const DAY_MS = 86_400_000;

/** Close of one UTC day: `pct` is the net return since launch, `ts` the end of that day. */
export interface HistoryPoint {
  ts: number;
  date: string;
  pct: number;
}

export interface CurveLike {
  dates: string[];
  return_pct: number[];
}

/** What a portfolio holds, in % of its equity. */
export interface WeightItem {
  name: string;
  pct: number;
}

/** Reserves have no daily curve of their own; before launch they earn the average Tier-0 lending rate. */
export const RESERVES: ReadonlySet<string> = new Set(["tier0_lending_reserve", "hyperevm_yield_stack", "hlp_savings_reserve"]);
/** Below this share of capital with known results a pre-launch line would mostly be a guess. */
export const MIN_PRE_LAUNCH_COVERAGE_PCT = 60;

/** The API rounds `return_pct` to 0.01%, i.e. $25 on $250k. */
const RETURN_ROUNDING_PCT = 0.005;

/** Net return of a compare row without the 0.01% rounding of `return_pct`, taken from its net equity. */
export function rowReturnPct(row: Pick<PortfolioCompareRow, "return_pct" | "net_equity_usd" | "starting_capital_usd">): number | null {
  const rounded = num(row.return_pct);
  const equity = num(row.net_equity_usd);
  const start = num(row.starting_capital_usd);
  if (rounded === null || equity === null || start === null || start <= 0) return rounded;
  const exact = (equity / start - 1) * 100;
  // A larger gap means the two figures are not the same measure (e.g. gross equity).
  return Math.abs(exact - rounded) <= RETURN_ROUNDING_PCT + 1e-6 ? exact : rounded;
}

const dayStart = (date: string) => Date.parse(`${date.slice(0, 10)}T00:00:00Z`);
const isoDay = (ts: number) => new Date(ts).toISOString().slice(0, 10);

/**
 * Live track record from launch (0%). Several marks of one day are spread inside that day. `liveReturnPct`
 * replaces the last mark, so the line ends at the figure shown next to it. Before the first tick of a UTC
 * day the last mark is yesterday's close: the live move then opens today's point instead of rewriting it.
 */
export function liveHistory(
  curve: CurveLike | null | undefined,
  liveReturnPct?: number | null,
  nowMs: number = Date.now(),
): HistoryPoint[] {
  const marks = (curve?.dates ?? [])
    .map((date, i) => ({ date: date.slice(0, 10), pct: num(curve?.return_pct[i]) }))
    .filter((m): m is { date: string; pct: number } => m.pct !== null && Number.isFinite(dayStart(m.date)));
  if (marks.length === 0) return [];
  const perDay = new Map<string, number>();
  for (const m of marks) perDay.set(m.date, (perDay.get(m.date) ?? 0) + 1);
  const seen = new Map<string, number>();
  const points = marks.map((m) => {
    const k = (seen.get(m.date) ?? 0) + 1;
    seen.set(m.date, k);
    return { ...m, ts: dayStart(m.date) + (DAY_MS * k) / (perDay.get(m.date) ?? 1) };
  });
  const last = num(liveReturnPct);
  const close = points[points.length - 1];
  if (last !== null) {
    if (close.date === isoDay(nowMs - DAY_MS) && Math.abs(last - close.pct) >= RETURN_ROUNDING_PCT) {
      const date = isoDay(nowMs);
      points.push({ ts: dayStart(date) + DAY_MS, date, pct: last });
    } else {
      close.pct = last;
    }
  }
  if (points[0].pct === 0) return points;
  // The curve starts at the first day's close: launch itself, a moment before it, is 0%.
  const ts = dayStart(points[0].date);
  return [{ ts, date: isoDay(ts - DAY_MS), pct: 0 }, ...points];
}

export interface DailyPnl {
  date: string;
  usd: number;
  pct: number;
}

/** Net P&L of each UTC day, from the daily return since launch. */
export function dailyPnl(points: HistoryPoint[], capitalUsd: number | null | undefined): DailyPnl[] {
  const capital = num(capitalUsd);
  if (capital === null || points.length < 2) return [];
  const closes = new Map<string, number>();
  for (const p of points.slice(1)) closes.set(p.date, p.pct);
  let prev = points[0].pct;
  return [...closes].map(([date, pct]) => {
    const delta = pct - prev;
    prev = pct;
    return { date, usd: (delta / 100) * capital, pct: delta };
  });
}

/** Shift a curve so that it ends at 0% at launch (the close of `launch.date`) and the live line continues it. */
export function endAtLaunch(curve: CurveLike, launch: HistoryPoint): HistoryPoint[] {
  const points = (curve?.dates ?? [])
    .map((date, i) => {
      const pct = num(curve.return_pct[i]);
      const startTs = dayStart(date);
      return pct !== null && Number.isFinite(startTs)
        ? { date: date.slice(0, 10), pct, ts: startTs + DAY_MS }
        : null;
    })
    .filter((p): p is HistoryPoint => p !== null && p.date <= launch.date);
  if (points.length < 2) return [];
  const end = 1 + points[points.length - 1].pct / 100;
  if (!Number.isFinite(end) || end <= 0) return [];
  return points.map((p) => ({ ...p, pct: ((1 + p.pct / 100) / end - 1) * 100 }));
}

/** Strategy ids differ by a `_paper` suffix between the fund state and the analytics payload. */
export function curveId(name: string, known: Record<string, unknown>): string | null {
  for (const id of [name, name.replace(/_paper$/, ""), `${name}_paper`]) if (id in known) return id;
  return null;
}

function dailyReturns(curve: { dates: string[]; net_shares?: Array<number | null>; gross_shares?: Array<number | null> }) {
  const shares = curve.net_shares?.length ? curve.net_shares : (curve.gross_shares ?? []);
  const out = new Map<string, number>();
  let prev: number | null = null;
  curve.dates.forEach((date, i) => {
    const share = num(shares[i]);
    if (share === null || share <= 0) return;
    if (prev !== null) out.set(date.slice(0, 10), share / prev - 1);
    prev = share;
  });
  return out;
}

export interface PreLaunch {
  points: HistoryPoint[];
  /** Share of capital whose daily results before launch are known (reserves at the Tier-0 rate included). */
  coveragePct: number;
}

/**
 * The portfolio before it existed: today's weights times what its strategies really earned on their own demo
 * accounts. The weights were chosen later, so this flatters the portfolio; it is not a record of its trading.
 */
export function portfolioBeforeLaunch(
  weights: WeightItem[],
  analytics: Pick<AnalyticsPayload, "curves" | "tier0_benchmark"> | null | undefined,
  launch: HistoryPoint | undefined,
): PreLaunch | null {
  if (!analytics?.curves || !launch) return null;
  const reserveDaily = (num(analytics.tier0_benchmark?.avg_tier0_apr_pct) ?? 0) / 100 / 365;
  const total = weights.reduce((sum, w) => sum + w.pct, 0);
  if (total <= 0) return null;
  let covered = 0;
  let firstDay: string | null = null;
  const parts: Array<{ share: number; on: (date: string) => number }> = [];
  for (const w of weights) {
    if (RESERVES.has(w.name)) {
      covered += w.pct;
      parts.push({ share: w.pct / 100, on: () => reserveDaily });
      continue;
    }
    const id = curveId(w.name, analytics.curves);
    const returns = id ? dailyReturns(analytics.curves[id]) : null;
    if (!returns?.size) continue;
    const start = [...returns.keys()][0];
    if (start > launch.date) continue;
    covered += w.pct;
    if (firstDay === null || start < firstDay) firstDay = start;
    parts.push({ share: w.pct / 100, on: (date) => returns.get(date) ?? 0 });
  }
  const coveragePct = (covered / total) * 100;
  if (firstDay === null || coveragePct < MIN_PRE_LAUNCH_COVERAGE_PCT) return null;
  const dates = [isoDay(dayStart(firstDay) - DAY_MS)];
  const values = [0];
  let nav = 1;
  for (let ts = dayStart(firstDay); isoDay(ts) <= launch.date; ts += DAY_MS) {
    const date = isoDay(ts);
    nav *= 1 + parts.reduce((sum, p) => sum + p.share * p.on(date), 0);
    dates.push(date);
    values.push((nav - 1) * 100);
  }
  const points = endAtLaunch({ dates, return_pct: values }, launch);
  return points.length >= 3 ? { points, coveragePct } : null;
}

export interface CorrelationGrid {
  names: string[];
  /** Pearson correlation of daily returns; `null` where the pair has too little shared history. */
  cells: Array<Array<number | null>>;
  /** Fewest shared days among the shown pairs. */
  minDays: number;
}

/** Correlation of the held strategies from `/api/v1/analytics`. Reserves have no daily curve and are left out. */
export function correlationGrid(
  names: string[],
  analytics: Pick<AnalyticsPayload, "correlation" | "curves"> | null | undefined,
): CorrelationGrid | null {
  const corr = analytics?.correlation;
  if (!corr?.ids?.length || !Array.isArray(corr.matrix) || !analytics?.curves) return null;
  const index = Object.fromEntries(corr.ids.map((id, i) => [id, i]));
  const held = names
    .map((name) => ({ name, id: curveId(name, index) }))
    .filter((h): h is { name: string; id: string } => h.id !== null);
  if (held.length < 2) return null;
  const days = held.map((h) => new Set(dailyReturns(analytics.curves[h.id] ?? { dates: [] }).keys()));
  let minDays = Infinity;
  const cells = held.map((a, i) =>
    held.map((b, j) => {
      if (i === j) return 1;
      minDays = Math.min(minDays, [...days[i]].filter((d) => days[j].has(d)).length);
      const [hi, lo] = [Math.max(index[a.id], index[b.id]), Math.min(index[a.id], index[b.id])];
      return num(corr.matrix[hi]?.[lo]);
    }),
  );
  return { names: held.map((h) => h.name), cells, minDays };
}

/** Holdings of a compare row: sleeve weights of a fund portfolio, or position shares of a strategy book. */
export function rowHoldings(row: Pick<PortfolioCompareRow, "positions">): WeightItem[] {
  const usd = row.positions.map((p) => Math.abs(num(p.notional_usd) ?? 0));
  const total = usd.reduce((a, b) => a + b, 0);
  return row.positions
    .map((p, i) => ({ name: p.label, pct: num(p.weight_pct) ?? (total > 0 ? (usd[i] / total) * 100 : 0) }))
    .filter((w) => w.pct > 0.005)
    .sort((a, b) => b.pct - a.pct);
}
