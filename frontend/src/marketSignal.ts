import { parseUtcTs } from "./helpers";
import type { OverviewPayload } from "./types";

/** What the on-chain collector says about the market. `unknown`: it has not reported, or not lately. */
export type MarketSignal = "alert" | "calm" | "unknown";

/** The collector runs every 15 minutes; same limit as `ARTIFACT_SLA_MINUTES["onchain_events"]` in the API. */
const MAX_AGE_MS = 30 * 60_000;

/** One rule for every screen: silence of the collector is not a calm market. Age is measured on the server clock. */
export function marketSignal(data: OverviewPayload | null | undefined, nowMs: number = Date.now()): MarketSignal {
  const events = data?.onchain_events;
  const seenMs = parseUtcTs(events?.observed_at_utc);
  if (!events || seenMs === null) return "unknown";
  if ((parseUtcTs(data?.generated_at_utc) ?? nowMs) - seenMs > MAX_AGE_MS) return "unknown";
  return events.any_alert ? "alert" : "calm";
}
