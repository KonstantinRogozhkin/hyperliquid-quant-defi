import { num } from "./helpers";
import { countVerificationStages, type VerificationCounts } from "./pipelineModelLabels";
import type { PromotedAlphaPoolSummary } from "./types";

export interface PipelinePoolCounts {
  total: number;
  shadow: number;
  sandbox: number;
  core: number;
  quarantined: number;
  retired: number;
  waiting: number;
}

export interface PipelinePoolStats extends PipelinePoolCounts, VerificationCounts {
  /** Models with an active signal and a measured first day on new data, and how many of them lost money. */
  firstDayMeasured: number;
  firstDayLosses: number;
  directionsCount: number;
}

export function buildPoolStats(pool: PromotedAlphaPoolSummary | null): PipelinePoolStats {
  const models = pool?.models ?? [];
  let waiting = 0;
  let shadow = 0;
  let sandbox = 0;
  let core = 0;
  let quarantined = 0;
  let firstDayMeasured = 0;
  let firstDayLosses = 0;
  const dirs = new Set<string>();

  for (const m of models) {
    if (m.status === "retired") continue;
    if (m.capacity_excluded) waiting += 1;
    else if (m.quarantined) quarantined += 1;
    else if (m.effective_tier === "core") core += 1;
    else if (m.effective_tier === "sandbox") sandbox += 1;
    else shadow += 1;
    if (m.active_signal) {
      const day = num(m.forward_1d_return_pct);
      if (day != null) {
        firstDayMeasured += 1;
        if (day < 0) firstDayLosses += 1;
      }
    }
    if (m.direction) dirs.add(m.direction);
  }

  return {
    waiting,
    total: pool?.total_models ?? models.length,
    retired: pool?.retired_models ?? models.filter((m) => m.status === "retired").length,
    firstDayMeasured,
    firstDayLosses,
    shadow,
    sandbox,
    core,
    quarantined,
    ...countVerificationStages(models),
    directionsCount: dirs.size,
  };
}
