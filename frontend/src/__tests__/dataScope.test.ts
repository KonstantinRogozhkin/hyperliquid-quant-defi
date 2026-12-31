import { describe, expect, it } from "vitest";
import pipelineSrc from "../components/StrategyPipelineWorkspace.tsx?raw";
import appSrc from "../App.tsx?raw";
import commandPaletteSrc from "../components/CommandPalette.tsx?raw";
import homeSrc from "../components/HomeWorkspace.tsx?raw";
import livePnlSrc from "../components/LivePnlBoard.tsx?raw";
import notificationSrc from "../components/NotificationCenter.tsx?raw";
import { HOME_OVERVIEW_INCLUDE, overviewScopeFor, overviewUrl, workspaceNeedsAnalytics } from "../dataScope";
import type { WorkspaceId } from "../types";

// Keys the backend adds to every `?include=` response regardless of the requested list.
const ALWAYS_INCLUDED = new Set(["build_info", "system_health_flags", "active_anomalies"]);

function topLevelOverviewKeys(src: string): Set<string> {
  const keys = new Set<string>();
  for (const m of src.matchAll(/\bdata\??\.([a-z_][a-z0-9_]*)/g)) keys.add(m[1]);
  return keys;
}

describe("dataScope", () => {
  it("scopes Home to the ?include= subset", () => {
    expect(overviewScopeFor("home")).toBe("home");
    expect(overviewScopeFor("portfolios")).toBe("home");
    expect(overviewScopeFor("wiki")).toBe("home");
    for (const ws of ["portfolio", "radar", "analytics", "system"] as WorkspaceId[]) {
      expect(overviewScopeFor(ws)).toBe("full");
    }
    expect(overviewUrl("full")).toBe("/api/v1/overview?view=desk");
    expect(overviewUrl("home")).toBe(`/api/v1/overview?include=${HOME_OVERVIEW_INCLUDE.join(",")}&view=desk`);
  });

  it.each([
    ["activity", "ActivityWorkspace"],
    ["api", "ApiWorkspace"],
    ["wallet", "LiveAccountTab"],
  ] as [WorkspaceId, string][])("asks only for what the shell shows on %s, whose screen gets no overview", (ws, component) => {
    expect(overviewScopeFor(ws)).toBe("home");
    const start = appSrc.indexOf(`{workspace === "${ws}" && `);
    const screen = appSrc.slice(start, appSrc.indexOf("{workspace === ", start + 1));
    expect(screen).toContain(`<${component}`);
    expect(screen).not.toMatch(/\b(viewData|data|analytics)\b(?!-)/);
  });

  it("covers the pipeline and shared shell without unrelated strategy snapshots", () => {
    const url = new URL(overviewUrl(overviewScopeFor("pipeline")), "https://desk.example.test");
    const fields = (url.searchParams.get("include") ?? "").split(",");
    const allowed = new Set([...fields, ...ALWAYS_INCLUDED]);
    for (const src of [appSrc, pipelineSrc, commandPaletteSrc, notificationSrc]) {
      expect([...topLevelOverviewKeys(src)].filter((key) => !allowed.has(key))).toEqual([]);
    }
    expect(allowed.has("spot_perp_paper")).toBe(false);
  });

  it("fetches analytics only for workspaces that render it", () => {
    for (const ws of ["home", "portfolio", "strategies", "analytics", "lab"] as WorkspaceId[]) {
      expect(workspaceNeedsAnalytics(ws)).toBe(true);
    }
    for (const ws of ["wallet", "portfolios", "radar", "pipeline", "wiki", "changelog", "activity", "api", "system"] as WorkspaceId[]) {
      expect(workspaceNeedsAnalytics(ws)).toBe(false);
    }
  });

  it.each([
    ["App shell", appSrc],
    ["HomeWorkspace", homeSrc],
    ["LivePnlBoard", livePnlSrc],
    ["NotificationCenter", notificationSrc],
    ["CommandPalette", commandPaletteSrc],
  ])("covers every top-level overview field %s reads on Home", (_name, src) => {
    const allowed = new Set<string>([...HOME_OVERVIEW_INCLUDE, ...ALWAYS_INCLUDED]);
    const missing = [...topLevelOverviewKeys(src)].filter((k) => !allowed.has(k));
    expect(missing).toEqual([]);
  });
});
