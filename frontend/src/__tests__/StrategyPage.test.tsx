import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { StrategyPage, strategyChartPoints } from "../components/StrategyPage";
import { LangProvider } from "../i18n";
import { pathToRoute, routeToPath, strategyPageId } from "../routes";
import type { StrategyDetailPayload } from "../types";

beforeEach(() => localStorage.setItem("hl_desk_lang", "en"));
afterEach(() => {
  localStorage.removeItem("hl_desk_lang");
  vi.unstubAllGlobals();
});

it("maps /strategies/<id> to a strategy page route and keeps the catalog sub-routes", () => {
  const route = pathToRoute("/strategies/cex_dex_paper");
  expect(strategyPageId(route)).toBe("cex_dex_paper");
  expect(routeToPath(route)).toBe("/strategies/cex_dex_paper");
  expect(pathToRoute("/strategies/table")).toEqual({ workspace: "strategies", sub: "table" });
  expect(pathToRoute("/strategies/guide")).toEqual({ workspace: "strategies", sub: "guide" });
  expect(strategyPageId(pathToRoute("/strategies/nmr_hedge_paper"))).toBe("nmr_hedge_paper");
  expect(routeToPath({ workspace: "strategies", sub: "strategy:nmr_hedge_paper" })).toBe("/strategies/nmr_hedge_paper");
  expect(strategyPageId(pathToRoute("/strategies/../../etc"))).toBeNull();
  expect(strategyPageId({ workspace: "strategies", sub: "strategy:Bad-Id" })).toBeNull();
});

const series = [
  { date: "2026-12-01", net_share_price: 1.0, gross_share_price: 1.0, phase: "paper" },
  { date: "2026-12-10", net_share_price: 1.02, gross_share_price: 1.03, phase: "paper" },
  { date: "2026-12-12", net_share_price: 1.01, gross_share_price: 1.02, phase: "paper" },
  { date: "2026-12-16", net_share_price: 1.03, gross_share_price: 1.05, phase: "paper" },
];

it("builds return and drawdown points over the selected window", () => {
  const all = strategyChartPoints(series, "net", "return", 0);
  expect(all.map((p) => Number(p.value.toFixed(4)))).toEqual([0, 2, 1, 3]);
  const week = strategyChartPoints(series, "net", "return", 7);
  expect(week).toHaveLength(3);
  expect(week[0].value).toBe(0);
  const dd = strategyChartPoints(series, "net", "drawdown", 0);
  expect(dd[2].value).toBeLessThan(0);
  expect(dd[3].value).toBe(0);
  expect(strategyChartPoints(series, "gross", "return", 0)[3].value).toBeCloseTo(5, 6);
});

it("measures drawdown from the historical peak, not from the start of the window", () => {
  const point = (date: string, price: number) => ({ date, net_share_price: price, gross_share_price: price, phase: "paper" });
  const book = [point("2026-12-05", 1), point("2026-12-10", 1.05), point("2026-12-17", 1.02), point("2026-12-24", 1.03)];
  const week = strategyChartPoints(book, "net", "drawdown", 7);
  expect(week).toHaveLength(2);
  expect(week[1].value).toBeCloseTo((1.03 / 1.05 - 1) * 100, 6);
  // The first day of a strategy comes as full timestamps
  const firstDay = ["10:00:00", "11:00:00", "12:00:00"].map((h, i) => point(`2026-12-24T${h}Z`, 1 + i / 100));
  expect(strategyChartPoints(firstDay, "net", "return", 0).map((p) => new Date(p.ts).getUTCHours())).toEqual([10, 11, 12]);
});

const detail = {
  id: "cex_dex_paper",
  name: "CEX DEX",
  summary: {
    net_returns: { all_time: 3, "30d": 1 },
    gross_returns: { all_time: 5, "30d": 2 },
    net_apy: { all_time: 11.3, "30d": 9 },
    gross_apy: { all_time: 15, "30d": 12 },
    sharpe_net: 2.5,
    sortino_net: 3.1,
    max_dd_net_pct: 0.2,
    equity_usd: 100_674,
    capacity: { utilization_pct: 90, capacity_cap_usd: 144_746, allocated_usd: 100_674 },
    monthly_net: [{ year: 2026, months: { "11": -0.02, "12": 0.52 }, ytd: 0.5 }],
    monthly_gross: [{ year: 2026, months: { "11": 0.1, "12": 0.9 }, ytd: 1 }],
    days_tracked: 18,
  },
  mandate: { redemption_window_en: "T+1h", fee_structure: "1% mgmt + 20% perf" },
  series,
  positions: [],
  updates: [],
} as unknown as StrategyDetailPayload;

it("renders the strategy page from the detail API without deposit or bonus features", async () => {
  vi.stubGlobal("fetch", vi.fn(async () => new Response(JSON.stringify(detail), { status: 200 })));
  const onBack = vi.fn();
  render(
    <LangProvider>
      <StrategyPage strategyId="cex_dex_paper" data={null} analytics={null} onBack={onBack} />
    </LangProvider>,
  );
  const page = screen.getByTestId("strategy-page");
  await waitFor(() => expect(page).toHaveTextContent("11.3% APY"));
  expect(page).toHaveTextContent("Nearly full");
  expect(page).toHaveTextContent("$100 674");
  expect(page).toHaveTextContent("T+1h");
  expect(page).not.toHaveTextContent(/deposit strategy|VIP|bonus/i);
  expect(screen.getByRole("link", { name: "Export CSV" })).toHaveAttribute("href", "/api/v1/strategies/cex_dex_paper/export.csv");

  const user = userEvent.setup();
  const monthly = screen.getByRole("table");
  expect(within(monthly).getByText("+0.52%")).toBeInTheDocument();
  await user.click(screen.getByRole("button", { name: "Gross" }));
  expect(within(screen.getByRole("table")).getByText("+0.9%")).toBeInTheDocument();
  await user.click(screen.getByRole("tab", { name: "Terms & updates" }));
  expect(page).toHaveTextContent("1% mgmt + 20% perf");
  await user.click(screen.getByRole("button", { name: /Strategy catalog/ }));
  expect(onBack).toHaveBeenCalled();
});

it("renders a dedicated reserve page for hyperevm_yield_stack without fetching /api/v1/strategies/*", async () => {
  const fetchMock = vi.fn();
  vi.stubGlobal("fetch", fetchMock);
  const onBack = vi.fn();
  const data = {
    generated_at_utc: "2026-12-22 12:00 UTC",
    autopilot: {
      yield_stack_apr_pct: 14.5,
      yield_stack_held_lots: {
        axis: {
          instrument: "Pendle PT-sUSDx Loop 2x (Ethereum)",
          chain: "Ethereum",
          entry_apr_pct: 19.8,
          mark_apr_pct: 14.98,
          borrow_apr_pct: 9.86,
        },
      },
      sleeves: [{ name: "hyperevm_yield_stack", actual_weight_pct: 39.9, allocation_usd: 100_184 }],
    },
  } as never;
  render(
    <LangProvider>
      <StrategyPage strategyId="hyperevm_yield_stack" data={data} analytics={null} onBack={onBack} />
    </LangProvider>,
  );
  const page = screen.getByTestId("strategy-page");
  expect(page).toHaveTextContent("14.5% APR");
  expect(page).toHaveTextContent("No DD · 2x DeFi");
  expect(page).toHaveTextContent("Pendle PT-sUSDx Loop 2x (Ethereum)");
  expect(page).toHaveTextContent("$100 184");
  expect(fetchMock).not.toHaveBeenCalled();
});

it("renders a clean not-found card on unknown strategy 404 instead of raw HTTP 404", async () => {
  vi.stubGlobal("fetch", vi.fn(async () => new Response(JSON.stringify({ detail: "Unknown strategy" }), { status: 404 })));
  const onBack = vi.fn();
  render(
    <LangProvider>
      <StrategyPage strategyId="nonexistent_xyz" data={null} analytics={null} onBack={onBack} />
    </LangProvider>,
  );
  const notFound = await screen.findByTestId("strategy-not-found");
  expect(notFound).toHaveTextContent("Strategy not found");
  expect(notFound).not.toHaveTextContent("HTTP 404");
  await userEvent.setup().click(within(notFound).getByRole("button", { name: "Back to strategy catalog" }));
  expect(onBack).toHaveBeenCalled();
});

const readiness = {
  score_pct: 98.1,
  tier: "Curated Core",
  recommended_cap_weight_pct: 35,
  axes: { sharpe: 100, drawdown: 90.4, neutrality: 100, execution: 100, payback: 100, track_record: 100 },
};
/** xs_funding_vr_paper on 2026-12-28: 24 lucky days. */
const lucky = {
  ...detail,
  summary: {
    ...detail.summary,
    net_returns: { all_time: 7.68, "30d": null },
    net_apy: { all_time: 223.69, "30d": null },
    sharpe_net: 5.18,
    sharpe_net_low95: -1.73,
    days_tracked: 24,
    readiness,
    evidence: {
      status: "unproven", sharpe_low95: -1.73, days: 24, min_days: 90, score_pct: 65.8,
      axes: { ...readiness.axes, sharpe: 0, track_record: 26.7 },
    },
  },
} as unknown as StrategyDetailPayload;

async function openPage(payload: StrategyDetailPayload) {
  vi.stubGlobal("fetch", vi.fn(async () => new Response(JSON.stringify(payload), { status: 200 })));
  render(
    <LangProvider>
      <StrategyPage strategyId="xs_funding_vr_paper" data={null} analytics={null} onBack={() => undefined} />
    </LangProvider>,
  );
  const page = screen.getByTestId("strategy-page");
  await waitFor(() => expect(page).toHaveTextContent("/100"));
  return page;
}

it("does not annualize a result that cannot be told from luck", async () => {
  const page = await openPage(lucky);
  expect(page).not.toHaveTextContent("223");
  expect(page).not.toHaveTextContent("APY");
  expect(page).toHaveTextContent("Net return over 24 days");
  expect(page).toHaveTextContent("Not annualized: not proven yet");
  expect(page).toHaveTextContent("Not proven · 66/100");
  expect(page).not.toHaveTextContent("Curated Core");
  expect(page).toHaveTextContent("Lower bound (95%): -1.7");
  await userEvent.setup().click(screen.getByRole("tab", { name: "Risks" }));
  expect(page).toHaveTextContent("Sharpe is above -1.7");
});

it("shows the tier and the yearly rate of a proven strategy", async () => {
  const proven = {
    ...lucky,
    summary: { ...lucky.summary, evidence: { status: "proven", sharpe_low95: 2.4, days: 200, min_days: 90, score_pct: 98.1, axes: readiness.axes } },
  } as unknown as StrategyDetailPayload;
  const page = await openPage(proven);
  expect(page).toHaveTextContent("224% APY");
  expect(page).toHaveTextContent("Curated Core · 98/100");
});
