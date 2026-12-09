/**
 * Module-level early kickoff for `/api/v1/overview` invoked by `main.tsx`
 * before React mounts the component tree, shaving mount + layout latency off
 * first paint without touching browser storage or unit-test `App` imports.
 */

let inflightOverview: Promise<Response> | null = null;

export function startEarlyOverviewFetch(): void {
  if (inflightOverview !== null || typeof fetch !== "function") return;
  try {
    const p = fetch("/api/v1/overview", { cache: "no-store" });
    // Prevent unhandled-rejection noise if the tab closes or aborts before consumption.
    p.catch(() => {});
    inflightOverview = p;
  } catch {
    inflightOverview = null;
  }
}

export function consumeEarlyOverviewFetch(): Promise<Response> | null {
  const p = inflightOverview;
  inflightOverview = null;
  return p;
}
