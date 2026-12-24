import { forwardHoldDays } from "./pipelineModelLabels";
import type { PromotedAlphaPoolModel } from "./types";

export interface PipelineDailyCohortRow {
  date: string;
  created: number;
  /** Passed at least the 1-day forward hold. */
  oosPassed: number;
  inCheckShadow: number;
  graduatedSandbox: number;
  graduatedCore: number;
  graduatedTotal: number;
  inWorkActive: number;
  firingSignals: number;
  quarantined: number;
  waiting: number;
  retired: number;
  retentionPct: number;
}

export interface PipelineDailyStatsSummary {
  rows: PipelineDailyCohortRow[];
  totals: PipelineDailyCohortRow;
}

export function extractCohortDateUtc(promotedAtUtc: string | null | undefined): string {
  if (!promotedAtUtc) return "—";
  const trimmed = promotedAtUtc.trim();
  return /^\d{4}-\d{2}-\d{2}/.test(trimmed) ? trimmed.slice(0, 10) : "—";
}

export function splitIntegrityErrors(errors: readonly string[] | null | undefined): {
  pendingTickOnly: boolean;
  blockingErrors: string[];
  hasPendingTick: boolean;
} {
  const list = (errors ?? []).filter(Boolean);
  const hasPendingTick = list.includes("registry_pending_tick");
  const blockingErrors = list.filter((err) => err !== "registry_pending_tick");
  return {
    pendingTickOnly: hasPendingTick && blockingErrors.length === 0,
    blockingErrors,
    hasPendingTick,
  };
}

function emptyRow(date: string): PipelineDailyCohortRow {
  return {
    date,
    created: 0,
    oosPassed: 0,
    inCheckShadow: 0,
    graduatedSandbox: 0,
    graduatedCore: 0,
    graduatedTotal: 0,
    inWorkActive: 0,
    firingSignals: 0,
    quarantined: 0,
    waiting: 0,
    retired: 0,
    retentionPct: 0,
  };
}

function accumulateModel(row: PipelineDailyCohortRow, m: PromotedAlphaPoolModel): void {
  row.created += 1;
  if (forwardHoldDays(m.stage_verified) >= 1) {
    row.oosPassed += 1;
  }
  if (m.status === "retired") {
    row.retired += 1;
    return;
  }
  if (m.capacity_excluded) {
    row.waiting += 1;
    return;
  }
  if (m.quarantined) {
    row.quarantined += 1;
    return;
  }
  row.inWorkActive += 1;
  if (m.active_signal) {
    row.firingSignals += 1;
  }
  if (m.effective_tier === "core") {
    row.graduatedCore += 1;
    row.graduatedTotal += 1;
  } else if (m.effective_tier === "sandbox") {
    row.graduatedSandbox += 1;
    row.graduatedTotal += 1;
  } else {
    row.inCheckShadow += 1;
  }
}

function finalizeRetention(row: PipelineDailyCohortRow): PipelineDailyCohortRow {
  row.retentionPct = row.created > 0 ? (100 * row.inWorkActive) / row.created : 0;
  return row;
}

export function buildPipelineDailyStats(
  models: readonly PromotedAlphaPoolModel[],
): PipelineDailyStatsSummary {
  const byDay = new Map<string, PipelineDailyCohortRow>();
  const totals = emptyRow("total");

  for (const m of models) {
    const day = extractCohortDateUtc(m.promoted_at_utc);
    let row = byDay.get(day);
    if (!row) {
      row = emptyRow(day);
      byDay.set(day, row);
    }
    accumulateModel(row, m);
    accumulateModel(totals, m);
  }

  const rows = Array.from(byDay.values())
    .map(finalizeRetention)
    .sort((a, b) => {
      if (a.date === "—") return 1;
      if (b.date === "—") return -1;
      return b.date.localeCompare(a.date);
    });

  return {
    rows,
    totals: finalizeRetention(totals),
  };
}
