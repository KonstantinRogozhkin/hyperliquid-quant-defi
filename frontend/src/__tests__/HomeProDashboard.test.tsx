import { act, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { FundPace } from "../components/FundPace";
import { FundRiskWatch, lossBudgetLeft } from "../components/FundRiskWatch";
import { FundEquityChart } from "../components/HomeVisuals";
import { HOME_ACCOUNT_REFRESH_MS, HomeWalletCard, minLiqBufferPct } from "../components/HomeWalletCard";
import { LangProvider } from "../i18n";
import type { AuthSessionPayload, LiveAccountPayload, PaperRiskWatch, PaybackStrategyRow } from "../types";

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

it("measures the loss allowance left against the day's opening or peak equity", () => {
  // buffer 161 + (peak 250 950 - estimate 250 818 = 132) -> 161 / 293
  expect(lossBudgetLeft(watch)).toBeCloseTo(161 / 293, 6);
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
  expect(screen.getByRole("meter")).toHaveAttribute("aria-valuenow", "55");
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

const session: AuthSessionPayload = {
  authenticated: true,
  address: "0x6b9C00000000000000000000000000000000a3fD",
  is_admin: false,
  admin_lock_enabled: false,
  expires_at_utc: null,
  available_accounts: [],
};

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

it("summarizes the signed-in wallet from the read-only account endpoint", async () => {
  localStorage.setItem("hl_desk_lang", "ru");
  const fetchMock = vi.fn(async (_url: string) => new Response(JSON.stringify(account()), { status: 200 }));
  vi.stubGlobal("fetch", fetchMock);
  render(<LangProvider><HomeWalletCard session={session} onNavigate={() => undefined} /></LangProvider>);
  const card = screen.getByTestId("home-wallet-card");
  expect(card).toHaveTextContent("0x6b9C...a3fD");
  await waitFor(() => expect(card).toHaveTextContent("Активны (2 позиции)"));
  expect(card).toHaveTextContent("4 ордера");
  expect(card).toHaveTextContent("Безопасно");
  expect(card).toHaveTextContent("30% до ликвидации");
  expect(String(fetchMock.mock.calls[0][0])).toContain("/api/v1/live/account?network=mainnet&address=0x6b9C");
});

it("never invents wallet figures when the account request fails or nobody is signed in", async () => {
  vi.stubGlobal("fetch", vi.fn(async () => new Response("{}", { status: 401 })));
  const { rerender } = render(<LangProvider><HomeWalletCard session={session} onNavigate={() => undefined} /></LangProvider>);
  await waitFor(() => expect(screen.getAllByText("No data yet")).toHaveLength(3));
  rerender(<LangProvider><HomeWalletCard session={null} onNavigate={() => undefined} /></LangProvider>);
  expect(screen.getByTestId("home-wallet-card")).toHaveTextContent("Connect MetaMask");
  expect(minLiqBufferPct({ positions: [] } as unknown as LiveAccountPayload)).toBeNull();
});

it("keeps a failed open-orders request as unavailable instead of zero orders", async () => {
  const degraded = {
    ...account(),
    degraded_sections: ["open_orders"],
    summary: { ...account().summary, open_orders_count: null },
    open_orders: [],
  } as unknown as LiveAccountPayload;
  vi.stubGlobal("fetch", vi.fn(async () => new Response(JSON.stringify(degraded), { status: 200 })));
  render(<LangProvider><HomeWalletCard session={session} onNavigate={() => undefined} /></LangProvider>);
  const card = screen.getByTestId("home-wallet-card");
  await waitFor(() => expect(card).toHaveTextContent("Active (2 positions)"));
  expect(card).toHaveTextContent("Orders unavailable");
  expect(card).not.toHaveTextContent("0 orders");
});

it("re-reads the account while Home stays open and drops the snapshot if a refresh fails", async () => {
  vi.useFakeTimers();
  const fetchMock = vi
    .fn(async (_url: string) => new Response("{}", { status: 503 }))
    .mockImplementationOnce(async () => new Response(JSON.stringify(account()), { status: 200 }));
  vi.stubGlobal("fetch", fetchMock);
  render(<LangProvider><HomeWalletCard session={session} onNavigate={() => undefined} /></LangProvider>);
  await act(async () => { await vi.advanceTimersByTimeAsync(0); });
  const card = screen.getByTestId("home-wallet-card");
  expect(card).toHaveTextContent("Active (2 positions)");

  await act(async () => { await vi.advanceTimersByTimeAsync(HOME_ACCOUNT_REFRESH_MS); });
  expect(fetchMock).toHaveBeenCalledTimes(2);
  expect(card).not.toHaveTextContent("Active (2 positions)");
  expect(card).not.toHaveTextContent("Safe");
  expect(screen.getAllByText("No data yet")).toHaveLength(3);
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
    render(<LangProvider><HomeWalletCard session={session} onNavigate={() => undefined} /></LangProvider>);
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
