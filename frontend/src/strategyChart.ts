import { parseDateMs } from "./components/Charts";
import { underwaterSeries } from "./components/StrategyDetailModal";
import type { StrategyDetailPayload } from "./types";

export type FeeMode = "net" | "gross";
export type ChartMode = "return" | "drawdown";
/** Visible days; 0 is the whole history. */
export type Range = 7 | 30 | 90 | 0;

const DAY_MS = 86_400_000;

/** Dated chart points for a share-price series: cumulative return or drawdown from peak, in %. */
export function strategyChartPoints(
  series: StrategyDetailPayload["series"],
  fee: FeeMode,
  mode: ChartMode,
  rangeDays: Range,
): Array<{ ts: number; value: number }> {
  const priced = series
    // A strategy's first day comes as full timestamps, one per tick; later days as plain dates.
    .map((p) => ({ ts: parseDateMs(p.date), price: fee === "net" ? p.net_share_price : p.gross_share_price }))
    .filter((p): p is { ts: number; price: number } => p.ts !== null && typeof p.price === "number" && p.price > 0);
  if (priced.length === 0) return [];
  const end = priced[priced.length - 1].ts;
  const visible = (p: { ts: number }) => rangeDays === 0 || p.ts >= end - rangeDays * DAY_MS;
  if (mode === "drawdown") {
    // The peak may lie before the visible window
    const dd = underwaterSeries(priced.map((p) => p.price));
    return priced.map((p, i) => ({ ts: p.ts, value: dd[i] ?? 0 })).filter(visible);
  }
  const inRange = priced.filter(visible);
  const base = inRange[0].price;
  return inRange.map((p) => ({ ts: p.ts, value: (p.price / base - 1) * 100 }));
}
