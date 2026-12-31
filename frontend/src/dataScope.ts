import type { WorkspaceId } from "./types";

/**
 * Which slice of `/api/v1/overview` and whether `/api/v1/analytics` a workspace needs.
 *
 * The "full" scope carries every scanner / paper-sleeve state for all workspaces; the Home screen and the
 * always-visible shell (header pills, circuit-breaker banner, notification center, ⌘K palette) read only the
 * top-level keys below, so Home asks the backend for that subset via `?include=`. The backend always adds
 * `build_info`, `system_health_flags` and (for `anomalies`) `active_anomalies`; unknown keys are ignored.
 *
 * Keep this list in sync when Home / LivePnlBoard / NotificationCenter / CommandPalette / the App shell start
 * reading a new top-level overview field (`dataScope.test.ts` scans those files and fails on drift).
 */
export const HOME_OVERVIEW_INCLUDE = [
  "generated_at_utc",
  "worker_status",
  "circuit_breaker",
  "reconciliation",
  "onchain_events",
  "autopilot",
  "autopilot_watch",
  "autopilot_equity_curve",
  "payback",
  "frontier_history",
  "cross_dex_all",
  "boros",
] as const;

export const PIPELINE_OVERVIEW_INCLUDE = [
  "generated_at_utc",
  "worker_status",
  "circuit_breaker",
  "reconciliation",
  "onchain_events",
  "payback",
  "promoted_alpha_pool_summary",
  "promoted_alpha_pool_paper",
  "forward_paper_summary",
  "uw_feed_summary",
] as const;

export type OverviewScope = "home" | "pipeline" | "full";

/** Workspaces that load their own data (or none): the overview only feeds the shell around them. */
const SHELL_ONLY_WORKSPACES: ReadonlySet<WorkspaceId> = new Set<WorkspaceId>([
  "portfolios",
  "ai_arena",
  "wiki",
  "activity",
  "api",
  "wallet",
]);

export function overviewScopeFor(workspace: WorkspaceId): OverviewScope {
  if (workspace === "home" || workspace === "pipeline") return workspace;
  return SHELL_ONLY_WORKSPACES.has(workspace) ? "home" : "full";
}

/**
 * The desk's own shape of the document: without the branches no screen reads (the list is in
 * `src/hl_quant/api/overview_views.py`, and `tests/test_overview_desk_view.py` fails when a file here starts to
 * read one of them). The address without it is the public API and stays complete.
 */
const DESK_VIEW = "view=desk";

export function overviewUrl(scope: OverviewScope): string {
  if (scope === "full") return `/api/v1/overview?${DESK_VIEW}`;
  const fields = scope === "home" ? HOME_OVERVIEW_INCLUDE : PIPELINE_OVERVIEW_INCLUDE;
  return `/api/v1/overview?include=${fields.join(",")}&${DESK_VIEW}`;
}

/** Workspaces that render `/api/v1/analytics` data (curves, leaderboard, risk). Others never fetch it. */
const ANALYTICS_WORKSPACES: ReadonlySet<WorkspaceId> = new Set<WorkspaceId>([
  "home",
  "portfolio",
  "strategies",
  "analytics",
  "lab",
]);

export function workspaceNeedsAnalytics(workspace: WorkspaceId): boolean {
  return ANALYTICS_WORKSPACES.has(workspace);
}
