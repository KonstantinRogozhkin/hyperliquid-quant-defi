/** Regressions of the 2026-12-27 audit: statuses that sounded surer than the data behind them. */
import { render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { SimpleHome } from "../components/SimpleHome";
import { LangProvider } from "../i18n";
import { marketSignal } from "../marketSignal";
import { systemStatus } from "../systemStatus";
import type { AuthSessionPayload, LiveAccountPayload, OverviewPayload } from "../types";
import { positionsLabel, walletSafety } from "../walletSafety";

const en = (text: string) => text;
const overview = (extra: Record<string, unknown>) =>
  ({ generated_at_utc: "2026-12-27 13:44 UTC", ...extra }) as unknown as OverviewPayload;
const account = (extra: Record<string, unknown> = {}, open = 0) =>
  ({ degraded_sections: [], positions: [], summary: { open_positions_count: open, total_net_worth_usd: 1000 }, ...extra }) as unknown as LiveAccountPayload;
const position = (mark: number | null, liq: number | null) => ({ coin: "BTC", mark_px: mark, liquidation_px: liq });

afterEach(() => vi.unstubAllGlobals());

describe("wallet safety", () => {
  it.each([
    ["everything read, no positions", account(), "Safe", "None"],
    ["builder dexes failed", account({ degraded_sections: ["hip3"] }), "Unknown: incomplete data", "Incomplete data"],
    ["builder dexes past the scan limit", account({ hip3_dexes_skipped: 2 }), "Unknown: incomplete data", "Incomplete data"],
    ["a position without a price", account({ positions: [position(null, 50_000)] }, 1), "Unknown: incomplete data", "At least 1, data incomplete"],
    ["a known risk outranks the gap", account({ degraded_sections: ["hip3"], positions: [position(60_000, 57_000)] }, 1), "Close to liquidation", "At least 1, data incomplete"],
    ["a section that holds no positions", account({ degraded_sections: ["staking"], positions: [position(60_000, 30_000)] }, 1), "Safe", "Active (1)"],
    ["no liquidation price at all", account({ positions: [position(60_000, null)] }, 1), "Safe", "Active (1)"],
  ])("%s", (_name, acc, safety, positions) => {
    expect(walletSafety(acc, en).text).toBe(safety);
    expect(positionsLabel(acc, en)).toBe(positions);
  });

  it("the Home card does not call a half-read wallet safe", async () => {
    const doc = account({ degraded_sections: ["hip3"] });
    vi.stubGlobal("fetch", vi.fn(async () => new Response(JSON.stringify(doc), { status: 200 })));
    const session = { authenticated: true, address: `0x${"a".repeat(40)}` } as AuthSessionPayload;
    render(
      <LangProvider>
        <SimpleHome data={null} primaryPayback={null} openDealsCount={0} walletSession={session} onNavigate={() => undefined} />
      </LangProvider>,
    );
    const card = screen.getByTestId("simple-wallet-card");
    await waitFor(() => expect(card).toHaveTextContent("Safety statusUnknown: incomplete data"));
    expect(card).not.toHaveTextContent("Safe ");
    expect(screen.getByTestId("simple-home")).toHaveTextContent("Market: no data");
  });
});

describe("market signal", () => {
  it.each([
    [null, "unknown"],
    [overview({}), "unknown"],
    [overview({ onchain_events: { any_alert: false } }), "unknown"],
    [overview({ onchain_events: { any_alert: false, observed_at_utc: "2026-12-27 13:30 UTC" } }), "calm"],
    [overview({ onchain_events: { any_alert: true, observed_at_utc: "2026-12-27 13:30 UTC" } }), "alert"],
    [overview({ onchain_events: { any_alert: false, observed_at_utc: "2026-12-27 12:00 UTC" } }), "unknown"],
  ] as const)("case %#", (data, signal) => expect(marketSignal(data)).toBe(signal));
});

describe("system status", () => {
  const worker = { worker_status: { heartbeat_utc: "2026-12-27 13:44:04 UTC" } };
  const health = (overall_status: string, warn: number, crit = 0) => ({ system_health_flags: { overall_status, summary: { warn, crit } } });
  it.each([
    [overview({ ...worker, ...health("OK", 0) }), false, "System Online", "var(--green)"],
    [overview({ ...worker, ...health("WARN", 2) }), false, "Online · warnings: 2", "var(--amber)"],
    [overview({ ...worker, ...health("WARN", 2) }), true, "Service online", "var(--green)"],
    [overview({ ...worker, ...health("CRIT", 1, 1) }), true, "Needs attention", "var(--amber)"],
    [overview(worker), false, "Worker online", "var(--green)"],
    [overview(health("OK", 0)), false, "Worker status unknown", "var(--muted)"],
  ] as const)("case %#", (data, simple, text, color) => {
    expect(systemStatus(data, false, simple, en)).toMatchObject({ text, color });
  });
});
