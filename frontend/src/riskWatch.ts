/** Freshness of the minute risk check (`autopilot_watch`): the API serves its last file however old it is. */
import { num } from "./helpers";
import type { AutopilotState, OverviewPayload, PaperRiskWatch } from "./types";

const DAY = 86_400_000;
const WATCH_TTL = 300_000;

export type RiskWatchedFund = Pick<AutopilotState, "last_tick_ms" | "nav_guard_pending_ms">;

/** When a displayed estimate must disappear: its TTL or the end of its UTC day, whichever comes first. */
export function riskWatchExpiryMs(watch: PaperRiskWatch): number {
  return Math.min(watch.ts_ms + WATCH_TTL, (watch.budget.day_utc + 1) * DAY);
}

/** True when the intraday estimate belongs to the latest fund tick, is fresh and covers today (UTC). */
export function isRiskWatchUsable(watch: PaperRiskWatch, fund: RiskWatchedFund, now: number) {
  const ts = num(watch.ts_ms);
  const tick = num(fund.last_tick_ms);
  return !fund.nav_guard_pending_ms && ts !== null && tick !== null && tick > 0 &&
    tick === watch.base_tick_ms && tick < ts && ts <= now && now - ts < WATCH_TTL &&
    Math.floor(now / DAY) === watch.budget?.day_utc && Math.floor(ts / DAY) === watch.budget.day_utc &&
    ["normal", "freeze", "defensive"].includes(watch.budget.mode) &&
    num(watch.budget.daily_pnl_usd) !== null && num(watch.estimated_net_usd) !== null;
}

/** The risk check in force now, or null when it is missing, stale or belongs to an earlier fund tick. */
export function freshRiskWatch(data: OverviewPayload | null, nowMs: number = Date.now()): PaperRiskWatch | null {
  const watch = data?.autopilot_watch;
  const fund = data?.autopilot;
  return watch && fund && isRiskWatchUsable(watch, fund, nowMs) ? watch : null;
}
