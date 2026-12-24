/** Pure helpers behind `/wiki`: live fund weights, the protection mode in force and what each mode does. */
import { fundHalted } from "./fundBreaker";
import policy from "./fundPolicy.json";
import { fmtPct, num } from "./helpers";
import { freshRiskWatch } from "./riskWatch";
import type { OverviewPayload } from "./types";

export const YIELD_STACK = "hyperevm_yield_stack";
export const TIER0 = "tier0_lending_reserve";
export const CASH = "uninvested_cash";
export const POOL = "promoted_alpha_pool_paper";

/** Sleeves in the order the page lists them; any other sleeve that holds money is appended. */
export const FUND_SLEEVES: ReadonlyArray<{ id: string; color: string }> = [
  { id: YIELD_STACK, color: "#10b981" },
  { id: "xs_funding_shock_paper", color: "#38bdf8" },
  { id: "xs_funding_vr_paper", color: "#0ea5e9" },
  { id: "xs_clv_pressure_paper", color: "#7dd3fc" },
  { id: "cex_dex_paper", color: "#818cf8" },
  { id: "micro_alpha_paper", color: "#f59e0b" },
  { id: POOL, color: "#a78bfa" },
  { id: TIER0, color: "#94a3b8" },
];
const OTHER_COLOR = "#64748b";

export type FundWeights = Record<string, number>;

export type RiskScenarioId = "normal" | "freeze" | "defensive" | "circuit_breaker" | "reserve_blocked";

/** `0.035` -> `3.5%`: every share in the policy file is a fraction of NAV. */
export function share(fraction: number): string {
  return fmtPct(fraction * 100, 1, false);
}

/** The weights a fresh fund starts from: the core, the allocator's priors under the XS limit and the reserve. */
export function policyStartWeights(): FundWeights {
  const raw = policy.prior_weights as FundWeights;
  const cut = Math.min(1, policy.limits.xs_cap / Math.max(xsWeight(raw), 1e-9));
  const priors = Object.fromEntries(Object.entries(raw).map(([id, w]) => [id, isXs(id) ? w * cut : w]));
  const active = Object.values(priors).reduce((sum, w) => sum + w, 0);
  return { [YIELD_STACK]: policy.yield_stack_weight, ...priors, [TIER0]: 1 - policy.yield_stack_weight - active };
}

export interface FundBook {
  live: boolean;
  actual: FundWeights;
  target: FundWeights;
}

/** Live weights of the fund; `live: false` means the start weights of the policy are shown instead. */
export function fundBook(data: OverviewPayload | null): FundBook {
  const actual: FundWeights = {};
  const target: FundWeights = {};
  for (const row of data?.autopilot?.sleeves ?? []) {
    actual[row.name] = (num(row.actual_weight_pct) ?? 0) / 100;
    target[row.name] = (num(row.target_weight_pct) ?? 0) / 100;
  }
  if (Object.values(actual).some((w) => w > 0)) return { live: true, actual, target };
  const start = policyStartWeights();
  return { live: false, actual: start, target: start };
}

/** Rows of the capital table: every sleeve of the policy plus anything else that holds at least 0.1% NAV. */
export function bookRows(weights: FundWeights): Array<{ id: string; color: string; weight: number }> {
  const known = new Set(FUND_SLEEVES.map((s) => s.id));
  const extra = Object.keys(weights)
    .filter((id) => !known.has(id) && weights[id] >= 0.001)
    .map((id) => ({ id, color: OTHER_COLOR }));
  return [...FUND_SLEEVES, ...extra].map((s) => ({ ...s, weight: weights[s.id] ?? 0 }));
}

/** Combined weight of the baskets under the shared XS limit (the promoted pool counts, Micro-Alpha does not). */
export function xsWeight(weights: FundWeights): number {
  return policy.risk_on_sleeves
    .filter(isXs)
    .reduce((sum, id) => sum + (weights[id] ?? 0), 0);
}

function isXs(id: string): boolean {
  return isRiskOn(id) && id !== "micro_alpha_paper";
}

export function isRiskOn(id: string): boolean {
  return policy.risk_on_sleeves.includes(id);
}

/** What the fund holds once a mode has acted. Only the defensive mode sells; the others stop purchases. */
export function weightsUnder(scenario: RiskScenarioId, held: FundWeights): FundWeights {
  if (scenario !== "defensive") return held;
  const out: FundWeights = {};
  let freed = 0;
  for (const [id, w] of Object.entries(held)) {
    out[id] = isRiskOn(id) ? 0 : w;
    freed += w - out[id];
  }
  out[TIER0] = (out[TIER0] ?? 0) + freed;
  return out;
}

/** The protection in force right now; null while there is no fresh risk check to tell. */
export function liveScenario(data: OverviewPayload | null): RiskScenarioId | null {
  if (fundHalted(data)) return "circuit_breaker";
  const watch = freshRiskWatch(data);
  const mode = watch?.budget?.mode;
  if (mode === "freeze" || mode === "defensive") return mode;
  if (watch?.reserve_guard?.blocked) return "reserve_blocked";
  return mode === "normal" ? "normal" : null;
}

/** Hours between fund ticks from the worker's own cron (`40 * * * *` -> 1, `40 *\/4 * * *` -> 4). */
export function fundTickHours(data: OverviewPayload | null): number | null {
  const cron = data?.worker_status?.jobs?.find((job) => job.name === "autopilot_allocator")?.cron_expr;
  const hour = cron?.trim().split(/\s+/)[1];
  if (hour === "*") return 1;
  const step = hour?.match(/^\*\/(\d+)$/)?.[1];
  return step ? Number(step) : null;
}

/** Id of the allocator the last tick ran, to notice a fund that moved on from the policy described here. */
export function livePolicyId(data: OverviewPayload | null): string | null {
  const id = data?.autopilot?.risk_telemetry?.evidence_allocation?.portfolio_allocator;
  return typeof id === "string" && id ? id : null;
}
