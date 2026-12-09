/**
 * Module-level early kickoff for `/api/v1/overview` invoked by `main.tsx`
 * before React mounts the component tree, shaving mount + layout latency off
 * first paint without touching browser storage or unit-test `App` imports.
 */

let inflightOverview: Promise<Response> | null = null;
let inflightController: AbortController | null = null;

export function startEarlyOverviewFetch(): void {
  if (inflightOverview !== null || typeof fetch !== "function") return;
  try {
    const ctrl = typeof AbortController === "function" ? new AbortController() : null;
    const p = fetch("/api/v1/overview", { cache: "no-store", signal: ctrl?.signal });
    // Prevent unhandled-rejection noise if the tab closes or aborts before consumption.
    p.catch(() => {});
    inflightOverview = p;
    inflightController = ctrl;
  } catch {
    inflightOverview = null;
    inflightController = null;
  }
}

export function consumeEarlyOverviewFetch(signal?: AbortSignal): Promise<Response> | null {
  const p = inflightOverview;
  const ctrl = inflightController;
  inflightOverview = null;
  inflightController = null;
  if (!p) return null;
  if (signal && ctrl) {
    if (signal.aborted) {
      ctrl.abort();
    } else {
      signal.addEventListener("abort", () => ctrl.abort(), { once: true });
    }
  }
  return p;
}
