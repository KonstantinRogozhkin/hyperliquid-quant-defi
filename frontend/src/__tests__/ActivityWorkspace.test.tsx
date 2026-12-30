import { act, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { ActivityWorkspace, matchesFilters } from "../components/ActivityWorkspace";
import { LangProvider } from "../i18n";
import type { ActivityEvent, ActivityLogPayload } from "../types";

const NOW = Date.UTC(2026, 11, 4, 14, 33, 0);

function ev(partial: Partial<ActivityEvent> & Pick<ActivityEvent, "id" | "ts_ms" | "level" | "category">): ActivityEvent {
  return {
    observed_at_utc: new Date(partial.ts_ms).toISOString().replace("T", " ").slice(0, 19) + " UTC",
    strategy_id: null,
    mode: "system",
    title_en: partial.id,
    title_ru: partial.id,
    detail_en: "",
    detail_ru: "",
    source: "test.jsonl",
    context: {},
    ...partial,
  };
}

const EVENTS: ActivityEvent[] = [
  ev({
    id: "cb",
    ts_ms: NOW - 60_000,
    level: "error",
    category: "risk",
    strategy_id: "autopilot",
    source: "circuit_breaker.json",
    title_en: "Circuit breaker tripped",
    detail_en: "halted · dd_breach",
    context: { reasons: ["dd_breach"] },
  }),
  ev({
    id: "exec",
    ts_ms: NOW - 120_000,
    level: "warn",
    category: "execution",
    mode: "testnet",
    strategy_id: "testnet_alo",
    title_en: "Executor cycle with blocks",
    detail_en: "thin book: kPEPE",
  }),
  ev({
    id: "job",
    ts_ms: NOW - 2 * 3_600_000,
    level: "success",
    category: "scheduler",
    title_en: "Job frontier_persistence: failed",
    detail_en: "30.0 s · exit 1",
    context: { job: "frontier_persistence", last_error: "upstream Paradex orderbook timeout" },
  }),
  ev({
    id: "trade",
    ts_ms: NOW - 3 * 3_600_000,
    level: "info",
    category: "trade",
    mode: "paper",
    strategy_id: "cross_dex",
    title_en: "OPEN HYPE",
    detail_en: "notional $5,000",
  }),
];

function payload(events: ActivityEvent[] = EVENTS): ActivityLogPayload {
  return {
    generated_at_ms: NOW,
    limit: 1000,
    total_available: events.length,
    truncated: false,
    events,
    counts: { level: {}, category: {}, mode: {} },
    sources: [],
  };
}

function mockActivity(body: ActivityLogPayload | null, status = 200) {
  return vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
    const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
    if (url.includes("/api/v1/activity")) {
      return new Response(body ? JSON.stringify(body) : "boom", { status, headers: { "Content-Type": "application/json" } });
    }
    return new Response("Not found", { status: 404 });
  });
}

function renderWs() {
  return render(
    <LangProvider>
      <ActivityWorkspace />
    </LangProvider>,
  );
}

function feedTitles(): string[] {
  const feed = screen.getByRole("region", { name: "Event feed" });
  return within(feed)
    .queryAllByRole("button", { pressed: false })
    .concat(within(feed).queryAllByRole("button", { pressed: true }))
    .map((b) => b.textContent ?? "")
    .filter((txt) => /Circuit breaker|Executor|Job |OPEN/.test(txt));
}

describe("ActivityWorkspace", () => {
  beforeEach(() => {
    window.localStorage.setItem("hl_desk_lang", "en");
  });
  afterEach(() => {
    vi.restoreAllMocks();
    window.localStorage.clear();
  });

  it("renders the unified feed, summary strip and inspector for the newest event", async () => {
    const spy = mockActivity(payload());
    renderWs();
    await screen.findAllByText("Circuit breaker tripped");
    expect(spy.mock.calls.some(([u]) => String(u).includes("/api/v1/activity"))).toBe(true);
    expect(screen.getByText("4 of 4")).toBeInTheDocument();
    expect(screen.getByText(/Tripped · 14:32:00/)).toBeInTheDocument();

    const inspector = screen.getByRole("complementary", { name: "Event details" });
    expect(within(inspector).getByRole("heading", { name: "Circuit breaker tripped" })).toBeInTheDocument();
    expect(within(inspector).getByText("circuit_breaker.json")).toBeInTheDocument();
    expect(within(inspector).getByText(/dd_breach/, { selector: "pre" })).toBeInTheDocument();
  });

  it.each([
    ["en", "Strategy", "Trading against the crowd"],
    ["ru", "Стратегия", "Сделки против толпы"],
  ])("names the shadow book of a scheduler job (%s)", async (lang, facet, name) => {
    window.localStorage.setItem("hl_desk_lang", lang);
    const tick = { id: "Job crowding_fade_paper: ok", category: "scheduler", strategy_id: "crowding_fade_paper" } as const;
    mockActivity(payload([ev({ ...tick, ts_ms: NOW - 1_000, level: "success" }), ...EVENTS]));
    renderWs();
    await screen.findAllByText(tick.id);
    const facetBox = screen.getByRole("group", { name: facet });
    await userEvent.setup().click(within(facetBox).getByRole("checkbox", { name: new RegExp(name) }));
    expect(screen.getByText(lang === "ru" ? "1 из 5" : "1 of 5")).toBeInTheDocument();
    expect(screen.getAllByText(new RegExp(name)).length).toBe(3); // facet, feed row, inspector
  });

  it("does not cancel a slow request with the next refresh tick", async () => {
    vi.useFakeTimers();
    try {
      let answer: (r: Response) => void = () => undefined;
      const signals: AbortSignal[] = [];
      const spy = vi.spyOn(globalThis, "fetch").mockImplementation((_input, init) => {
        signals.push(init!.signal!);
        return new Promise<Response>((resolve) => { answer = resolve; });
      });
      renderWs();
      await act(() => vi.advanceTimersByTimeAsync(20_000));
      expect(spy).toHaveBeenCalledTimes(1);
      expect(signals[0].aborted).toBe(false);
      answer(new Response(JSON.stringify(payload()), { status: 200, headers: { "Content-Type": "application/json" } }));
      await act(() => vi.advanceTimersByTimeAsync(10));
      expect(screen.getAllByText("Circuit breaker tripped").length).toBeGreaterThan(0);
      // Polling goes on once the answer is in
      await act(() => vi.advanceTimersByTimeAsync(15_000));
      expect(spy).toHaveBeenCalledTimes(2);
    } finally {
      vi.useRealTimers();
    }
  });

  it("filters by facet checkbox, saved view, search and period", async () => {
    mockActivity(payload());
    const user = userEvent.setup();
    renderWs();
    await screen.findAllByText("Circuit breaker tripped");
    const filtersPanel = screen.getByRole("complementary", { name: "Filters" });

    await user.click(within(filtersPanel).getByRole("checkbox", { name: /Errors/ }));
    expect(screen.getByText("1 of 4")).toBeInTheDocument();
    expect(feedTitles()).toHaveLength(1);

    await user.click(within(filtersPanel).getByRole("button", { name: /Problems only/ }));
    expect(screen.getByText("2 of 4")).toBeInTheDocument();

    await user.click(within(filtersPanel).getByRole("button", { name: /All events/ }));
    await user.type(screen.getByRole("searchbox", { name: "Search events" }), "hype");
    expect(screen.getByText("1 of 4")).toBeInTheDocument();
    expect(feedTitles()[0]).toContain("OPEN HYPE");

    await user.click(screen.getByRole("button", { name: "Reset" }));
    await user.click(screen.getByRole("button", { name: "1h" }));
    expect(screen.getByText("2 of 4")).toBeInTheDocument();
  });

  it("shows details of a clicked event and its nearby chain", async () => {
    mockActivity(payload());
    const user = userEvent.setup();
    renderWs();
    await screen.findAllByText("Circuit breaker tripped");
    const feed = screen.getByRole("region", { name: "Event feed" });
    await user.click(within(feed).getByRole("button", { name: /Executor cycle with blocks/ }));
    const inspector = screen.getByRole("complementary", { name: "Event details" });
    await waitFor(() => expect(within(inspector).getByRole("heading", { name: "Executor cycle with blocks" })).toBeInTheDocument());
    expect(within(inspector).getByText("Testnet ALO")).toBeInTheDocument();
    expect(within(inspector).getByText("Nearby chain · ±30 min")).toBeInTheDocument();
  });

  it("finds scheduler failures by their context error text", async () => {
    mockActivity(payload());
    const user = userEvent.setup();
    renderWs();
    await screen.findAllByText("Circuit breaker tripped");
    await user.type(screen.getByRole("searchbox", { name: "Search events" }), "paradex");
    expect(screen.getByText("1 of 4")).toBeInTheDocument();
    expect(feedTitles()[0]).toContain("frontier_persistence");
  });

  it("uses the backend breaker state even when the trip fell out of the feed", async () => {
    const tripAt = NOW - 5 * 3_600_000;
    mockActivity({
      ...payload(EVENTS.slice(1)),
      circuit_breaker: {
        tripped: true,
        severity: "halted",
        manual_ack_required: true,
        reasons: ["dd_breach"],
        tripped_at_ms: tripAt,
        evaluated_at_ms: NOW,
      },
    });
    renderWs();
    expect(await screen.findByText(/Tripped · 09:33:00/)).toBeInTheDocument();
  });

  it("surfaces backend errors and empty feeds", async () => {
    mockActivity(null, 500);
    renderWs();
    expect(await screen.findByRole("alert")).toHaveTextContent("HTTP 500");
    vi.restoreAllMocks();

    mockActivity(payload([]));
    renderWs();
    expect(await screen.findByText("No recorded actions yet")).toBeInTheDocument();
  });

  it("pauses live polling while the tab is hidden and refreshes once when it is visible again", async () => {
    const setVisibility = (state: DocumentVisibilityState) => {
      Object.defineProperty(document, "visibilityState", { configurable: true, get: () => state });
      document.dispatchEvent(new Event("visibilitychange"));
    };
    vi.useFakeTimers({ shouldAdvanceTime: true });
    try {
      const spy = mockActivity(payload());
      renderWs();
      await screen.findAllByText("Circuit breaker tripped");
      const activityCalls = () => spy.mock.calls.filter(([u]) => String(u).includes("/api/v1/activity")).length;
      expect(activityCalls()).toBe(1);

      await act(() => vi.advanceTimersByTimeAsync(15_000));
      expect(activityCalls()).toBe(2);

      setVisibility("hidden");
      await vi.advanceTimersByTimeAsync(60_000);
      expect(activityCalls()).toBe(2);

      setVisibility("visible");
      await waitFor(() => expect(activityCalls()).toBe(3));
    } finally {
      Object.defineProperty(document, "visibilityState", { configurable: true, get: () => "visible" });
      vi.useRealTimers();
    }
  });

  it("matchesFilters honours facets, time window and bilingual search", () => {
    const empty = { level: [], category: [], mode: [], strategy: [] };
    expect(matchesFilters(EVENTS[3], { ...empty, strategy: ["cross_dex"] }, "", null)).toBe(true);
    expect(matchesFilters(EVENTS[2], { ...empty, strategy: ["__none__"] }, "", null)).toBe(true);
    expect(matchesFilters(EVENTS[3], empty, "", NOW - 3_600_000)).toBe(false);
    expect(matchesFilters(EVENTS[0], { ...empty, level: ["info"] }, "", null, "level")).toBe(true);
  });
});
