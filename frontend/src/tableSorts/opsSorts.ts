import { num } from "../helpers";
import type { ColumnAccessor } from "../tableSort";
import type { ArtifactFreshness, WorkerJobStatus } from "../types";

export const JOB_SORT_SPEC: Record<string, ColumnAccessor<WorkerJobStatus>> = {
  name: { value: (j) => j.name, defaultDir: "asc" },
  cron: { value: (j) => j.cron_expr, defaultDir: "asc" },
  state: { value: (j) => j.state, defaultDir: "asc" },
  last_finished: (j) => j.last_finished_at_utc ?? null,
  duration: (j) => j.last_duration_s ?? null,
  ok_fail: { value: (j) => j.runs_ok, tie: (j) => j.runs_failed },
  next_run: { value: (j) => j.next_run_utc ?? null, defaultDir: "asc" },
};

export const ARTIFACT_SORT_SPEC: Record<string, ColumnAccessor<[string, ArtifactFreshness]>> = {
  key: { value: ([k]) => k, defaultDir: "asc" },
  path: { value: ([, i]) => i.path, defaultDir: "asc" },
  status: { value: ([, i]) => (i.exists ? 1 : 0) },
  updated: ([, i]) => i.updated_at_utc ?? null,
  age: ([, i]) => num(i.age_minutes),
};
