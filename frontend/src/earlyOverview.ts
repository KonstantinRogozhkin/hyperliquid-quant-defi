/**
 * Module-level early kickoff for `/api/v1/overview` invoked by `main.tsx`
 * before React mounts the component tree, shaving mount + layout latency off
 * first paint without touching browser storage or unit-test `App` imports.
 */

import { apiFetch } from "./apiClient";
import { overviewUrl } from "./dataScope";

let inflightOverview: Promise<Response> | null = null;
let inflightController: AbortController | null = null;
let inflightUrl: string | null = null;

/** `url` is the scoped overview URL for the landing route (see `dataScope.ts`); defaults to the "full" scope. */
export function startEarlyOverviewFetch(url: string = overviewUrl("full")): void {
  if (inflightOverview !== null || typeof fetch !== "function") return;
  try {
    const ctrl = typeof AbortController === "function" ? new AbortController() : null;
    const p = apiFetch(url, { signal: ctrl?.signal });
    // Prevent unhandled-rejection noise if the tab closes or aborts before consumption.
    p.catch(() => {});
    inflightOverview = p;
    inflightController = ctrl;
    inflightUrl = url;
  } catch {
    inflightOverview = null;
    inflightController = null;
    inflightUrl = null;
  }
}

/**
 * Hand the prefetched response to the first `loadAll()`. When `expectedUrl` is given and differs from the
 * prefetched URL (the user navigated before the first load ran), the stale prefetch is aborted and `null` is
 * returned so the caller fetches the scope it actually needs.
 */
export function consumeEarlyOverviewFetch(signal?: AbortSignal, expectedUrl?: string): Promise<Response> | null {
  const p = inflightOverview;
  const ctrl = inflightController;
  const url = inflightUrl;
  inflightOverview = null;
  inflightController = null;
  inflightUrl = null;
  if (!p) return null;
  if (expectedUrl !== undefined && url !== expectedUrl) {
    ctrl?.abort();
    return null;
  }
  if (signal && ctrl) {
    if (signal.aborted) {
      ctrl.abort();
    } else {
      signal.addEventListener("abort", () => ctrl.abort(), { once: true });
    }
  }
  return p;
}
