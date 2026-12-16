import type { PaybackOpenPositionRow } from "../types";

/**
 * Tiny deal classifiers shared by the Live PnL board and the spread modal. They live outside
 * `PositionSpreadModal.tsx` so first-screen code can use them without bundling the modal + chart.
 */

/** Reserves (HLP / lending / idle USDC) have no legs and no spread to chart. */
export function isReserveDeal(d: PaybackOpenPositionRow): boolean {
  if (/reserve/i.test(d.direction)) return true;
  return d.strategy_id === "autopilot" && !d.symbol.endsWith("(CTA)");
}

export function isCtaDeal(d: PaybackOpenPositionRow): boolean {
  return d.strategy_id === "autopilot" && d.symbol.endsWith("(CTA)");
}
