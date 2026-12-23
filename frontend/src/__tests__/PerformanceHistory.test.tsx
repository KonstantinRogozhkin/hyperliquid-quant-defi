import { fireEvent, render, screen, within } from "@testing-library/react";
import { afterEach, beforeEach, expect, it, onTestFinished, vi } from "vitest";
import { CorrelationTable } from "../components/CorrelationTable";
import { DailyPnlBars } from "../components/DailyPnlBars";
import { EquityHistoryChart } from "../components/EquityHistoryChart";
import { StrategyHistory } from "../components/PerformanceHistory";
import backtests from "../data/strategyBacktests.json";
import { LangProvider } from "../i18n";
import { liveHistory } from "../portfolioHistory";

beforeEach(() => localStorage.setItem("hl_desk_lang", "en"));
afterEach(() => {
  vi.restoreAllMocks();
  localStorage.removeItem("hl_desk_lang");
});

const live = { dates: ["2026-12-04", "2026-12-05", "2026-12-06"], return_pct: [0, 2, 1] };

it("marks where the live test starts and says which part the cursor is on", () => {
  const before = [
    { ts: Date.UTC(2026, 11, 1), date: "2026-11-30", pct: -5 },
    { ts: Date.UTC(2026, 11, 2), date: "2026-12-01", pct: 0 },
  ];
  render(<LangProvider><EquityHistoryChart live={liveHistory(live)} before={before} beforeLabel="Backtest" label="Equity" /></LangProvider>);
  expect(screen.getByTestId("equity-launch-marker")).toHaveTextContent("Live test started · Dec 5");
  const plot = screen.getByRole("img", { name: "Equity" }).parentElement!;
  vi.spyOn(plot, "getBoundingClientRect").mockReturnValue({ left: 0, width: 600 } as DOMRect);
  fireEvent.mouseMove(plot, { clientX: 0 });
  expect(plot).toHaveTextContent("-5% Nov 30Backtest");
  fireEvent.mouseMove(plot, { clientX: 600 });
  expect(plot).toHaveTextContent("+1% Dec 6Live test");
});

it("draws the committed backtest for a cross-sectional book and says so when there is none", async () => {
  const { rerender } = render(<LangProvider><StrategyHistory strategyId="xs_clv_pressure_paper" curve={live} capitalUsd={50_000} /></LangProvider>);
  expect(await screen.findByTestId("backtest-note")).toHaveTextContent(/Backtest: .* over \d+ days, drawdown/);
  expect(screen.getByTestId("equity-launch-marker")).toBeInTheDocument();
  expect(screen.getByTestId("daily-pnl")).toHaveTextContent("Best day: +$1 000 · Dec 5");
  rerender(<LangProvider><StrategyHistory strategyId="boros_paper" curve={live} capitalUsd={50_000} /></LangProvider>);
  expect(screen.getByTestId("backtest-note")).toHaveTextContent("No backtest for this strategy");
  expect(screen.queryByTestId("equity-launch-marker")).toBeNull();
});

it("says when the drawdown limit stopped a backtest and that some books depend on their start day", async () => {
  const book = (backtests.strategies as Record<string, { stopped_on: string | null }>).xs_funding_shock_paper;
  const original = book.stopped_on;
  book.stopped_on = "2026-08-28";
  onTestFinished(() => {
    book.stopped_on = original;
  });
  render(<LangProvider><StrategyHistory strategyId="xs_funding_shock_paper" curve={live} capitalUsd={50_000} /></LangProvider>);
  const note = await screen.findByTestId("backtest-note");
  expect(note).toHaveTextContent("On Aug 28 the 12% drawdown limit stopped the book");
  expect(note).toHaveTextContent("one of many possible paths");
});

it("ships backtests that end before the live start and are not degenerate", () => {
  const books = Object.values(backtests.strategies as Record<string, { dates: string[]; return_pct: number[]; max_drawdown_pct: number }>);
  expect(books.length).toBeGreaterThanOrEqual(4);
  for (const b of books) {
    expect(b.dates.length).toBe(b.return_pct.length);
    expect(b.dates.length).toBeGreaterThan(90);
    expect(b.dates[b.dates.length - 1] < backtests.live_start).toBe(true);
    expect(b.return_pct[0]).toBe(0);
    expect(b.max_drawdown_pct).toBeGreaterThan(0);
  }
});

it("lists P&L by day and warns when correlations rest on few days", () => {
  render(
    <LangProvider>
      <DailyPnlBars days={[{ date: "2026-12-21", usd: 120, pct: 0.05 }, { date: "2026-12-22", usd: -300, pct: -0.12 }]} />
      <CorrelationTable grid={{ names: ["cex_dex_paper", "micro_alpha_paper"], cells: [[1, 0.25], [0.25, 1]], minDays: 19 }} />
    </LangProvider>,
  );
  const rows = within(screen.getByTestId("daily-pnl")).getAllByRole("row");
  expect(rows[1]).toHaveTextContent("Dec 22-$300-0.12%");
  expect(screen.getByTestId("correlation-table")).toHaveTextContent("shares 19 days. That is little");
});
