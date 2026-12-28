/**
 * The one APR figure shown for a strategy in the catalog and on Home, and what that figure is.
 *
 * Kept out of `strategyCatalog.ts`, which pulls the ~95 KB guide texts: Home is a first-screen component.
 */

import { num } from "./helpers";
import type { AnalyticsPayload, LeaderboardRow, OverviewPayload, PaybackStrategyRow } from "./types";

/**
 * `loss` and `unproven` are the raw net return since the start, not an APR: the backend never annualizes a loss,
 * and a gain that cannot be told from luck yet has no yearly rate worth showing.
 */
export type DisplayAprKind = "realized" | "loss" | "unproven" | "rate" | "forecast" | null;

export function isPeriodReturn(kind: DisplayAprKind): boolean {
  return kind === "loss" || kind === "unproven";
}

export interface DisplayApr {
  realizedAprPct: number | null;
  forecastAprPct: number | null;
  displayAprPct: number | null;
  displayAprKind: DisplayAprKind;
}

/** Losses below this snap to 0% on screen (Zero-Noise Policy), so they do not replace the forecast. */
const LOSS_FLOOR_PCT = 0.01;

function resolveReserveAprPct(
  id: string,
  data: OverviewPayload | null,
  analytics: AnalyticsPayload | null,
  autopilotPayback: PaybackStrategyRow | undefined,
): number | null {
  const rt = data?.autopilot?.risk_telemetry;
  if (id === "hyperevm_yield_stack") {
    return (
      num(data?.autopilot?.yield_stack_apr_pct) ??
      num(rt?.yield_stack_apr_pct) ??
      num(rt?.expected_apr_breakdown?.hyperevm_yield_stack?.expected_apr_pct)
    );
  }
  if (id === "tier0_lending_reserve") {
    return (
      num(rt?.tier0_lending_apr_pct) ??
      num(autopilotPayback?.reference_tier0_apr_pct) ??
      num(rt?.expected_apr_breakdown?.tier0_lending_reserve?.expected_apr_pct) ??
      num(analytics?.tier0_benchmark?.avg_tier0_apr_pct)
    );
  }
  if (id === "hlp_savings_reserve") {
    return (
      num(rt?.hlp_reserve_apr_pct) ??
      num(data?.yield_stack?.inputs?.hlp_apr_pct) ??
      num(data?.frontier_history?.hlp_apr_pct)
    );
  }
  return null;
}

/**
 * Net result since the start, %. The Testnet account takes it from its payback row, whose dollars stand next to
 * it on screen: both count from the money still paid in, while the NAV curve divides by every deposit ever made.
 */
export function sinceStartReturnPct(
  id: string,
  payback: PaybackStrategyRow | undefined,
  leaderboard: LeaderboardRow | undefined,
): number | null {
  const curve = num(leaderboard?.net_returns?.all_time);
  const account = num(payback?.net_delta_pct);
  return id === "testnet_alo_live" ? account ?? curve : curve ?? account;
}

/** What the fund's share of a book earns a day: the book's own pace scaled from its account to the allocation. */
export function fundShareDailyUsd(
  bookDailyUsd: number | null,
  allocationUsd: number | null,
  bookEquityUsd: number | null,
): number | null {
  if (bookDailyUsd === null || allocationUsd === null || bookEquityUsd === null || bookEquityUsd <= 0) return bookDailyUsd;
  return bookDailyUsd * (allocationUsd / bookEquityUsd);
}

/**
 * Prefer the realized APY (the plain return while it is unproven), then the realized loss; the live reserve rate and
 * the forecast pace are the fallback.
 */
export function resolveDisplayApr({
  id,
  isMaster,
  isReserve,
  payback,
  leaderboard,
  data,
  analytics,
  autopilotPayback,
}: {
  id: string;
  isMaster: boolean;
  isReserve: boolean;
  payback: PaybackStrategyRow | undefined;
  leaderboard: LeaderboardRow | undefined;
  data: OverviewPayload | null;
  analytics: AnalyticsPayload | null;
  autopilotPayback: PaybackStrategyRow | undefined;
}): DisplayApr {
  if (isReserve) {
    const rate = resolveReserveAprPct(id, data, analytics, autopilotPayback);
    return { realizedAprPct: null, forecastAprPct: rate, displayAprPct: rate, displayAprKind: rate === null ? null : "rate" };
  }
  const realizedAprPct =
    num(leaderboard?.net_apy?.all_time) ?? (isMaster ? num(payback?.observed_net_apr_pct) : null);
  const forecastAprPct = num(payback?.current_net_apr_pct);
  // `net_apy` is null for any loss, so "no APY" on its own does not mean "no result yet".
  const netReturnPct = sinceStartReturnPct(id, payback, leaderboard);
  if (realizedAprPct !== null) {
    if (leaderboard?.evidence?.status === "unproven" && netReturnPct !== null) {
      return { realizedAprPct, forecastAprPct, displayAprPct: netReturnPct, displayAprKind: "unproven" };
    }
    return { realizedAprPct, forecastAprPct, displayAprPct: realizedAprPct, displayAprKind: "realized" };
  }
  if (netReturnPct !== null && netReturnPct <= -LOSS_FLOOR_PCT) {
    return { realizedAprPct, forecastAprPct, displayAprPct: netReturnPct, displayAprKind: "loss" };
  }
  return {
    realizedAprPct,
    forecastAprPct,
    displayAprPct: forecastAprPct,
    displayAprKind: forecastAprPct === null ? null : "forecast",
  };
}
