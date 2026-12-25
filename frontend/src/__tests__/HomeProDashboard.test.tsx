import { act, render, renderHook, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { FundPace } from "../components/FundPace";
import { FundRiskWatch, lossBudgetLeft } from "../components/FundRiskWatch";
import { FundEquityChart } from "../components/HomeVisuals";
import { HOME_TOP_REFRESH_MS, HomeTopPortfolios, launchTrend, topPortfolios } from "../components/HomeTopPortfolios";
import { HOME_ACCOUNT_REFRESH_MS, minLiqBufferPct, useHomeAccount } from "../homeAccount";
import { LangProvider } from "../i18n";
import type {
  LiveAccountPayload,
  PaperRiskWatch,
  PaybackStrategyRow,
  PortfolioCompareRow,
  PortfolioLivePayload,
} from "../types";

const HOUR = 3_600_000;
const stamp = Date.parse("2026-12-15T14:35:00Z");
const tick = Date.parse("2026-12-15T12:40:00Z");
const day = Math.floor(stamp / 86_400_000);

const watch: PaperRiskWatch = {
  base_tick_ms: tick,
  ts_ms: stamp,
  budget: { day_utc: day, daily_pnl_usd: -90, drawdown_pct: 0.03, opening_net_usd: 250_908, peak_net_usd: 250_950, mode: "normal" },
  estimated_net_usd: 250_818,
  next_loss_buffer_usd: 161,
  urgent: false,
  quotes_received: 34,
  quotes_required: 34,
};

beforeEach(() => {
  localStorage.setItem("hl_desk_lang", "en");
});
afterEach(() => {
  vi.useRealTimers();
  vi.unstubAllGlobals();
  localStorage.removeItem("hl_desk_lang");
});

it("measures the loss allowance left against the limit in force, not the all-time peak", () => {
  expect(lossBudgetLeft({ ...watch, next_loss_allowance_usd: 251 })).toBeCloseTo(161 / 251, 6);
  // Without the limit's size: buffer 161 + today's loss (opening 250 908 - estimate 250 818 = 90)
  expect(lossBudgetLeft(watch)).toBeCloseTo(161 / 251, 6);
  expect(lossBudgetLeft({ ...watch, next_loss_buffer_usd: null })).toBeNull();
  expect(lossBudgetLeft({ ...watch, estimated_net_usd: 251_100 })).toBe(1);
});

it("renders the PRO risk tiles with trend, limit meter and quote sync state", () => {
  vi.useFakeTimers();
  vi.setSystemTime(stamp);
  const ticks = [
    { tick_ms: stamp - 30 * HOUR, net_equity_usd: 250_700 },
    { tick_ms: stamp - 6 * HOUR, net_equity_usd: 250_900 },
    { tick_ms: stamp - 3 * HOUR, net_equity_usd: 250_870 },
    { tick_ms: tick, net_equity_usd: 250_850 },
  ];
  render(
    <LangProvider>
      <FundRiskWatch fund={{ last_tick_ms: tick, starting_capital_usd: 250_000 }} watch={watch} ticks={ticks} sleeveName={(s) => s} />
    </LangProvider>,
  );
  const panel = screen.getByTestId("fund-risk-watch");
  expect(panel).toHaveTextContent("Demo fund — Intraday risk");
  expect(panel).toHaveTextContent("To next risk limit$161");
  expect(panel).toHaveTextContent("Safe");
  expect(panel).toHaveTextContent("34 / 34");
  expect(panel).toHaveTextContent("In sync");
  // -$90 on a $250 908 opening and +0.33% since the $250k launch
  expect(panel).toHaveTextContent("-0.04%");
  expect(panel).toHaveTextContent("+0.33%");
  expect(screen.getByRole("meter")).toHaveAttribute("aria-valuenow", "64");
  expect(screen.getAllByRole("img").length).toBe(2);
});

it("hides the limit meter and safety flag when quotes are incomplete", () => {
  vi.useFakeTimers();
  vi.setSystemTime(stamp);
  render(
    <LangProvider>
      <FundRiskWatch fund={{ last_tick_ms: tick }} watch={{ ...watch, quotes_received: 30 }} sleeveName={(s) => s} />
    </LangProvider>,
  );
  expect(screen.queryByRole("meter")).toBeNull();
  expect(screen.getByTestId("fund-risk-watch")).not.toHaveTextContent("Safe");
  expect(screen.getByTestId("fund-risk-watch")).toHaveTextContent("Incomplete");
});

it("lays out the fund pace as a banner plus scenario chips in the grid variant", () => {
  const row = {
    strategy_id: "autopilot", net_equity_usd: 250_727, observed_net_pnl_per_day_usd: 41,
    net_carry_per_day_usd: 33, current_net_apr_pct: 7.8, observed_net_apr_pct: 5.9,
    reference_tier0_apr_pct: 7.3,
  } as PaybackStrategyRow;
  render(<LangProvider><FundPace row={row} layout="grid" extra={<b>32 active deals</b>} /></LangProvider>);
  const pace = screen.getByTestId("fund-pace");
  expect(pace.querySelector(".fund-pace-banner")).toHaveTextContent("Average net P&L since start+$41/d");
  expect(pace.querySelectorAll(".fund-pace-chip")).toHaveLength(5);
  expect(pace).toHaveTextContent("+$33/d · +7.8% APR");
  expect(screen.getByTestId("fund-goal")).toHaveTextContent(/20% APR.*\$137/);
  expect(pace).toHaveTextContent("32 active deals");
});

it("draws intraday fund equity with an hourly UTC axis and falls back to daily history", () => {
  const end = Date.parse("2026-12-15T12:40:00Z");
  const ticks = Array.from({ length: 8 }, (_, i) => ({ tick_ms: end - (7 - i) * HOUR, net_equity_usd: 250_600 + i * 15 }));
  const { rerender } = render(<LangProvider><FundEquityChart ticks={ticks} paceUsd={41} equityUsd={250_727} /></LangProvider>);
  const chart = screen.getByTestId("home-fund-chart");
  expect(chart).toHaveTextContent("+$41/d");
  expect(chart).toHaveTextContent("$250 727");
  const labels = [...chart.querySelectorAll(".fund-chart-axis span")].map((s) => s.textContent);
  expect(labels).toEqual(["06:00", "07:00", "08:00", "09:00", "10:00", "11:00", "12:00"]);

  rerender(
    <LangProvider>
      <FundEquityChart
        ticks={[]}
        history={[
          { date: "2026-12-01", equity_usd: 250_000 },
          { date: "2026-12-08", equity_usd: 250_400 },
          { date: "2026-12-15", equity_usd: 250_727 },
        ]}
      />
    </LangProvider>,
  );
  const dayLabels = [...screen.getByTestId("home-fund-chart").querySelectorAll(".fund-chart-axis span")];
  expect(dayLabels.length).toBeGreaterThan(1);
  expect(dayLabels[0].textContent).toMatch(/Dec/);
});

it("plots fund equity since launch, not just the last day", () => {
  const end = Date.parse("2026-12-17T14:40:00Z");
  const launch = Date.parse("2026-11-27T14:40:00Z");
  const ticks = Array.from({ length: (end - launch) / (4 * HOUR) + 1 }, (_, i) => ({
    tick_ms: launch + i * 4 * HOUR,
    net_equity_usd: 250_000 + i * 3,
  }));
  render(<LangProvider><FundEquityChart ticks={ticks} equityUsd={250_360} /></LangProvider>);
  const labels = [...screen.getByTestId("home-fund-chart").querySelectorAll(".fund-chart-axis span")].map((s) => s.textContent);
  // A whole-life span gets a daily axis starting near launch, not hourly labels of the last 24h.
  expect(labels.length).toBeGreaterThan(1);
  expect(labels[0]).toMatch(/Nov/);
  expect(labels[labels.length - 1]).toMatch(/Dec/);
});

const address = "0x6b9C00000000000000000000000000000000a3fD";

function account(): LiveAccountPayload {
  return {
    summary: { open_positions_count: 2, open_orders_count: 4, unrealized_pnl_usd: 182, spot_total_usd: 1532 },
    positions: [
      { coin: "ETH", mark_px: 3000, liquidation_px: 2100 },
      { coin: "BTC", mark_px: 90000, liquidation_px: 120000 },
    ],
    open_orders: [],
  } as unknown as LiveAccountPayload;
}

it("reads the signed-in wallet from the read-only account endpoint", async () => {
  const fetchMock = vi.fn(async (_url: string) => new Response(JSON.stringify(account()), { status: 200 }));
  vi.stubGlobal("fetch", fetchMock);
  const { result } = renderHook(() => useHomeAccount(address));
  expect(result.current).toEqual({ status: "loading" });
  await waitFor(() => expect(result.current).toEqual({ status: "ok", account: account() }));
  expect(minLiqBufferPct(account())).toBeCloseTo(30, 6);
  expect(minLiqBufferPct({ positions: [] } as unknown as LiveAccountPayload)).toBeNull();
  expect(String(fetchMock.mock.calls[0][0])).toContain("/api/v1/live/account?network=mainnet&address=0x6b9C");
});

it("re-reads the account while Home stays open and drops the snapshot if a refresh fails", async () => {
  vi.useFakeTimers();
  const fetchMock = vi
    .fn(async (_url: string) => new Response("{}", { status: 503 }))
    .mockImplementationOnce(async () => new Response(JSON.stringify(account()), { status: 200 }));
  vi.stubGlobal("fetch", fetchMock);
  const { result } = renderHook(() => useHomeAccount(address));
  await act(async () => { await vi.advanceTimersByTimeAsync(0); });
  expect(result.current?.status).toBe("ok");

  await act(async () => { await vi.advanceTimersByTimeAsync(HOME_ACCOUNT_REFRESH_MS); });
  expect(fetchMock).toHaveBeenCalledTimes(2);
  expect(result.current).toEqual({ status: "error" });
});

it("stops polling the wallet account while the tab is hidden and resumes when it is visible again", async () => {
  vi.useFakeTimers();
  let visibility: DocumentVisibilityState = "visible";
  Object.defineProperty(document, "visibilityState", { configurable: true, get: () => visibility });
  const setVisibility = (next: DocumentVisibilityState) => {
    visibility = next;
    document.dispatchEvent(new Event("visibilitychange"));
  };
  try {
    const fetchMock = vi.fn(async (_url: string) => new Response(JSON.stringify(account()), { status: 200 }));
    vi.stubGlobal("fetch", fetchMock);
    renderHook(() => useHomeAccount(address));
    await act(async () => { await vi.advanceTimersByTimeAsync(0); });
    expect(fetchMock).toHaveBeenCalledTimes(1);

    // Hidden: no request to /api/v1/live/account (each one fans out to Hyperliquid) for several intervals.
    await act(async () => { setVisibility("hidden"); });
    await act(async () => { await vi.advanceTimersByTimeAsync(HOME_ACCOUNT_REFRESH_MS * 5); });
    expect(fetchMock).toHaveBeenCalledTimes(1);

    // Visible again: one catch-up read, then the regular interval resumes.
    await act(async () => { setVisibility("visible"); });
    await act(async () => { await vi.advanceTimersByTimeAsync(0); });
    expect(fetchMock).toHaveBeenCalledTimes(2);
    await act(async () => { await vi.advanceTimersByTimeAsync(HOME_ACCOUNT_REFRESH_MS); });
    expect(fetchMock).toHaveBeenCalledTimes(3);
    expect(String(fetchMock.mock.calls[2][0])).toContain("/api/v1/live/account?");
  } finally {
    setVisibility("visible");
    // Drop the instance override so later tests see jsdom's own `visibilityState` again.
    delete (document as unknown as { visibilityState?: DocumentVisibilityState }).visibilityState;
  }
});

it("never labels an almost-spent loss buffer as safe in normal mode", () => {
  vi.useFakeTimers();
  vi.setSystemTime(stamp);
  // $1 left before the limit after giving back $250 since the opening -> near the limit, not "Safe"
  const thin = { ...watch, next_loss_buffer_usd: 1, estimated_net_usd: 250_658, budget: { ...watch.budget, opening_net_usd: 250_908, peak_net_usd: 250_908 } };
  render(
    <LangProvider>
      <FundRiskWatch fund={{ last_tick_ms: tick }} watch={thin} sleeveName={(s) => s} />
    </LangProvider>,
  );
  const panel = screen.getByTestId("fund-risk-watch");
  expect(panel).toHaveTextContent("Near the limit");
  expect(panel).not.toHaveTextContent("Safe");
});

function portfolio(id: string, return_pct: number | null, over: Partial<PortfolioCompareRow> = {}): PortfolioCompareRow {
  return {
    id, name: `Name ${id}`, group: "book", status: "running", return_pct, return_7d_pct: null, days_tracked: 5, positions: [], ...over,
  } as PortfolioCompareRow;
}

function stubPortfolios(rows: PortfolioCompareRow[], live: unknown = null) {
  const fetchMock = vi.fn(async (url: string) =>
    String(url).includes("/portfolios/live")
      ? new Response(JSON.stringify(live ?? {}), { status: live ? 200 : 503 })
      : new Response(JSON.stringify({ generated_at_utc: "2026-12-22 22:47 UTC", portfolios: rows }), { status: 200 }),
  );
  vi.stubGlobal("fetch", fetchMock);
  return fetchMock;
}

it("ranks running portfolios by live return and leaves out sandbox, Testnet and rows without a result", () => {
  const many = Array.from({ length: 25 }, (_, i) => portfolio(`b${i}`, -i));
  const rows = [
    ...many,
    portfolio("sandboxed", 90, { group: "sandbox" }),
    portfolio("testnet", 80, { group: "live" }),
    portfolio("stale", 70, { status: "stale" }),
    portfolio("empty", null),
  ];
  const live = { portfolios: { b3: { return_pct: 12.5 } } } as unknown as PortfolioLivePayload;
  const top = topPortfolios(rows, live, "strategies");
  expect(top).toHaveLength(20);
  expect(top.slice(0, 3).map((r) => r.id)).toEqual(["b3", "b0", "b1"]);
  expect(top[0].return_pct).toBe(12.5);
  expect(topPortfolios(rows, null, "strategies")[0].id).toBe("b0");
  // Portfolios and single-strategy books never share a ranking.
  const mixed = [portfolio("cta", 9, { group: "fund_sleeve" }), portfolio("pf_a", 1, { group: "fund" }), portfolio("b", 5)];
  expect(topPortfolios(mixed, null, "portfolios").map((r) => r.id)).toEqual(["pf_a"]);
  expect(topPortfolios(mixed, null, "strategies").map((r) => r.id)).toEqual(["cta", "b"]);
});

it("draws the trend from 0% at launch to the return shown in the row", () => {
  const curve = (return_pct: number[]) => ({ dates: return_pct.map(() => "2026-12-20"), return_pct });
  expect(launchTrend({ curve: curve([0, 2.9, 8.5]), return_pct: 8.3 })).toEqual([0, 2.9, 8.3]);
  // This curve starts at the first day's close, after launch.
  expect(launchTrend({ curve: curve([0.09, 0.13, 0.1]), return_pct: 0.07 })).toEqual([0, 0.09, 0.13, 0.07]);
  // Day-1 single-point curve uses return_pct so the trend endpoint matches the displayed figure.
  expect(launchTrend({ curve: curve([0.1]), return_pct: 0.45 })).toEqual([0, 0.45]);
  expect(launchTrend({ curve: null, return_pct: 1 })).toEqual([]);
});

it("splits the top list into portfolios and strategies and opens the details of any row", async () => {
  stubPortfolios([
    portfolio("autopilot", -0.37, { group: "fund", days_tracked: 26 }),
    portfolio("xs_funding_shock_paper", 8.55, { return_7d_pct: -2.64, days_tracked: 18, curve: { dates: ["2026-12-04", "2026-12-05", "2026-12-22"], return_pct: [0, 2.88, 8.55] } }),
  ]);
  const onNavigate = vi.fn();
  const onOpenPortfolio = vi.fn();
  render(<LangProvider><HomeTopPortfolios onNavigate={onNavigate} onOpenPortfolio={onOpenPortfolio} /></LangProvider>);
  const card = screen.getByTestId("home-top-portfolios");
  const [head, fund, ...rest] = await within(card).findAllByRole("row");
  expect(rest).toHaveLength(0);
  expect(fund).toHaveTextContent("1Name autopilot26");
  // No history, no invented line; no 7-day figures, no 7-day column.
  expect(within(fund).queryByRole("img")).toBeNull();
  expect(head).not.toHaveTextContent("7 days");
  const link = within(fund).getByRole("link");
  expect(link).toHaveAttribute("href", "/portfolio/autopilot");
  await userEvent.click(link);
  expect(onOpenPortfolio.mock.calls).toEqual([["autopilot"]]);
  await userEvent.click(within(card).getByRole("button", { name: /All portfolios/ }));
  expect(onNavigate).toHaveBeenLastCalledWith("portfolios");

  await userEvent.click(within(card).getByRole("button", { name: "Strategies" }));
  expect(within(card).getByRole("heading", { name: "Strategies by return" })).toBeInTheDocument();
  const [bookHead, book, ...others] = within(card).getAllByRole("row");
  expect(others).toHaveLength(0);
  expect(bookHead).toHaveTextContent("7 days");
  expect(book).toHaveTextContent("1Name xs_funding_shock_paper18-2.6%+8.6%");
  expect(within(book).getByRole("img", { name: "Name xs_funding_shock_paper: return since launch" })).toBeInTheDocument();
  await userEvent.click(within(book).getByRole("button"));
  expect(onOpenPortfolio.mock.calls[1]).toEqual(["xs_funding_shock_paper"]);
  await userEvent.click(within(book).getByText("+8.6%"));
  expect(onOpenPortfolio).toHaveBeenCalledTimes(3);
  await userEvent.click(within(card).getByRole("button", { name: /All strategies/ }));
  expect(onNavigate).toHaveBeenLastCalledWith("strategies", "showcase");
});

it("previews the leader and follows the cursor over the list", async () => {
  const sleeve = (label: string, weight_pct: number) => ({ label, weight_pct, notional_usd: weight_pct * 1000 });
  stubPortfolios([
    portfolio("pf_a", 1, { group: "fund", net_equity_usd: 252_500, starting_capital_usd: 250_000, pnl_usd: 2_500, positions: [sleeve("cex_dex_paper", 60), sleeve("tier0_lending_reserve", 40)] as never }),
    portfolio("pf_b", -1, { group: "fund", max_drawdown_pct: 3.3 }),
    portfolio("book", 5),
  ]);
  const onOpenPortfolio = vi.fn();
  render(<LangProvider><HomeTopPortfolios onNavigate={() => undefined} onOpenPortfolio={onOpenPortfolio} /></LangProvider>);
  const preview = () => screen.getByTestId("home-portfolio-preview");
  const rowB = (await screen.findByText("Name pf_b")).closest("tr")!;
  expect(preview()).toHaveTextContent("Name pf_aBest portfolio");
  expect(preview()).toHaveTextContent("$252 500");
  expect(preview()).toHaveTextContent("Tier-0 Instant Liquidity Lending Reserve 40%");

  await userEvent.hover(rowB);
  expect(preview()).toHaveTextContent("Name pf_bPortfolio");
  expect(preview()).toHaveTextContent("Max drawdown3.3%");
  expect(rowB).toHaveClass("is-focus");
  // The pointed row stays while the cursor crosses to the card, so its button is reachable.
  await userEvent.hover(preview());
  await userEvent.click(within(preview()).getByRole("button", { name: /Details/ }));
  expect(onOpenPortfolio).toHaveBeenCalledWith("pf_b");
  await userEvent.unhover(preview());
  expect(preview()).toHaveTextContent("Name pf_a");

  await userEvent.click(screen.getByRole("button", { name: "Strategies" }));
  expect(preview()).toHaveTextContent("Name bookBest strategy");
});

it("keeps the last ranking but flags it when a refresh fails, and shows no rows without data", async () => {
  vi.useFakeTimers();
  stubPortfolios([portfolio("pf_a", 1, { group: "fund" })]);
  const { unmount } = render(<LangProvider><HomeTopPortfolios onNavigate={() => undefined} /></LangProvider>);
  await act(async () => { await vi.advanceTimersByTimeAsync(0); });
  const card = screen.getByTestId("home-top-portfolios");
  expect(card).toHaveTextContent("Name pf_a");
  vi.stubGlobal("fetch", vi.fn(async () => new Response("{}", { status: 503 })));
  await act(async () => { await vi.advanceTimersByTimeAsync(HOME_TOP_REFRESH_MS); });
  expect(card).toHaveTextContent("Name pf_a");
  expect(card).toHaveTextContent("Refresh failed, data as of 2026-12-22 22:47 UTC");
  unmount();

  render(<LangProvider><HomeTopPortfolios onNavigate={() => undefined} /></LangProvider>);
  await act(async () => { await vi.advanceTimersByTimeAsync(0); });
  expect(screen.getByTestId("home-top-portfolios")).toHaveTextContent("Portfolio data is unavailable.");
  expect(screen.queryByRole("table")).toBeNull();
});
