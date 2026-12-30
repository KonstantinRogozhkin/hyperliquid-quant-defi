import type { PaybackOpenPositionRow } from "../types";

type DealIdentity = Pick<PaybackOpenPositionRow, "strategy_id" | "symbol" | "direction">;

/**
 * Tiny deal classifiers shared by the Live PnL board and the spread modal. They live outside
 * `PositionSpreadModal.tsx` so first-screen code can use them without bundling the modal + chart.
 */

/** Reserves (HLP / lending / idle USDC) have no legs and no spread to chart. */
export function isReserveDeal(d: DealIdentity): boolean {
  if (/reserve/i.test(d.direction)) return true;
  return d.strategy_id === "autopilot" && !d.symbol.endsWith("(CTA)");
}

export function isCtaDeal(d: DealIdentity): boolean {
  return d.strategy_id === "autopilot" && d.symbol.endsWith("(CTA)");
}

/** A P&L column of `payback.open_positions`: the API sends 0 for a CTA leg, whose P&L nobody measures. Show a dash. */
export function shownPnl(d: DealIdentity, usd: number): number | null {
  return isCtaDeal(d) ? null : usd ?? null;
}
