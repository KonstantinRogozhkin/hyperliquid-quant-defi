import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import type { CatalogStrategyItem } from "../strategyCatalog";
import { StrategyShowcase, strategyRisk, trailing30d } from "../components/StrategyShowcase";
import { LangProvider } from "../i18n";
import type { AnalyticsPayload, OverviewPayload } from "../types";

function item(over: Partial<CatalogStrategyItem>): CatalogStrategyItem {
  return { isExperimental: false, group: "carry", maxDdPct: null, sparkPoints: [], ...over } as CatalogStrategyItem;
}

beforeEach(() => localStorage.setItem("hl_desk_lang", "en"));
afterEach(() => localStorage.removeItem("hl_desk_lang"));

it("derives a plain risk tier strictly from max drawdown, unrated when absent, and none for paper-only", () => {
  expect(strategyRisk(item({ maxDdPct: 0.4 }))).toBe("low");
  expect(strategyRisk(item({ maxDdPct: -3.2 }))).toBe("medium");
  expect(strategyRisk(item({ maxDdPct: 9.19 }))).toBe("high");
  expect(strategyRisk(item({ group: "reserve" }))).toBe("unrated");
  expect(strategyRisk(item({ group: "master" }))).toBe("unrated");
  expect(strategyRisk(item({ group: "alpha" }))).toBe("unrated");
  expect(strategyRisk(item({ isExperimental: true, maxDdPct: 0.1 }))).toBeNull();
});

it("measures the 30-day trend on dated NAV points only", () => {
  const dates = Array.from({ length: 40 }, (_, i) => new Date(Date.UTC(2026, 10, 7 + i)).toISOString().slice(0, 10));
  const shares = dates.map((_, i) => 1 + i * 0.001);
  const { values, changePct } = trailing30d(
    item({ curve: { id: "x", name: "x", category: "", is_benchmark: false, dates, gross_shares: shares, net_shares: shares } }),
  );
  expect(values).toHaveLength(31);
  expect(changePct).toBeCloseTo(((1.039 / 1.009) - 1) * 100, 6);
  expect(trailing30d(item({ sparkPoints: [] })).changePct).toBeNull();
});

const overview = {
  generated_at_utc: "2026-12-16 17:00 UTC",
  autopilot: {
    yield_stack_apr_pct: 14.5,
    yield_stack_held_lots: {
      axis: { instrument: "Pendle PT-sUSDx Loop 2x (Ethereum)", chain: "Ethereum", entry_apr_pct: 19.8, mark_apr_pct: 14.98, borrow_apr_pct: 9.86 },
    },
    risk_telemetry: {
      tier0_lending_apr_pct: 7.15,
    },
    sleeves: [
      { name: "cex_dex_paper", actual_weight_pct: 2, allocation_usd: 5000 },
      { name: "hyperevm_yield_stack", actual_weight_pct: 40, allocation_usd: 100_000 },
      { name: "tier0_lending_reserve", actual_weight_pct: 11, allocation_usd: 27_500 },
    ],
  },
  xs_funding_shock_paper: {
    positions: Object.fromEntries(Array.from({ length: 16 }, (_, i) => [`COIN${i}`, {}])),
  },
  xs_clv_pressure_paper: {
    positions: Object.fromEntries(Array.from({ length: 14 }, (_, i) => [`CLV${i}`, {}])),
  },
  xs_funding_vr_paper: {
    positions: Object.fromEntries(Array.from({ length: 16 }, (_, i) => [`VR${i}`, {}])),
  },
  payback: {
    primary_strategy_id: "autopilot",
    strategies: [
      {
        strategy_id: "autopilot",
        label_en: "Autopilot",
        label_ru: "Автопилот",
        current_net_apr_pct: -2.02,
        observed_net_apr_pct: 5.52,
        current_equity_usd: 251_121,
        starting_capital_usd: 250_000,
        open_positions_count: 48,
        history: [],
      },
      { strategy_id: "cex_dex_paper", label_en: "CEX×DEX", label_ru: "CEX×DEX", current_net_apr_pct: 2.4, current_equity_usd: 100_000, history: [] },
      { strategy_id: "metamodel_paper", label_en: "Metamodel 5bps ($100k)", label_ru: "Метамодель", is_experimental: true, history: [] },
    ],
    open_positions: [],
  },
} as unknown as OverviewPayload;

const analytics = {
  generated_at_utc: "2026-12-16 17:00 UTC",
  leaderboard: [
    { id: "cex_dex_paper", max_dd_net_pct: 3.5, days_tracked: 24, net_returns: { all_time: 0.62 }, net_apy: { all_time: 10.4 } },
    { id: "autopilot", max_dd_net_pct: 0.8, days_tracked: 26, net_returns: { all_time: 0.38 }, net_apy: { all_time: 5.7 } },
    { id: "xs_funding_shock_paper", max_dd_net_pct: 4.67, days_tracked: 18, net_returns: { all_time: 10.6 }, net_apy: { all_time: 769 } },
    { id: "xs_clv_pressure_paper", max_dd_net_pct: 2.87, days_tracked: 18, net_returns: { all_time: 4.4 }, net_apy: { all_time: 152 } },
    { id: "xs_funding_vr_paper", max_dd_net_pct: 1.95, days_tracked: 18, net_returns: { all_time: 7.3 }, net_apy: { all_time: 351 } },
  ],
  curves: {},
} as unknown as AnalyticsPayload;

it("Simple: unifies realized APY, shows live reserve rates, honest risk badges, short-history caveat, and hides empty heading", async () => {
  const onOpenModal = vi.fn();
  const onNavigateFund = vi.fn();
  const onOpenStrategy = vi.fn();
  render(
    <LangProvider>
      <StrategyShowcase
        data={overview}
        analytics={analytics}
        proMode={false}
        onOpenModal={onOpenModal}
        onOpenGuide={() => undefined}
        onNavigateFund={onNavigateFund}
        onOpenStrategy={onOpenStrategy}
      />
    </LangProvider>,
  );
  const user = userEvent.setup();
  const featured = screen.getByTestId("showcase-featured");
  expect(featured).toHaveTextContent("Low risk");
  expect(featured).toHaveTextContent("5.7% a year");
  expect(featured).toHaveTextContent("Est. pace: -2%");
  await user.click(within(featured).getByRole("button", { name: "Open fund" }));
  expect(onNavigateFund).toHaveBeenCalled();
  expect(screen.queryByRole("button", { name: /invest/i })).toBeNull();

  // CEXxDEX matches StrategyPage realized APY (10.4%) instead of forecast pace (2.4%)
  const cex = screen.getByTestId("showcase-row-cex_dex_paper");
  expect(cex).toHaveTextContent("Medium risk");
  expect(cex).toHaveTextContent("10.4% a year");

  // Reserves show live API rates and honest unrated badges (no silent "Low risk")
  const yieldStack = screen.getByTestId("showcase-row-hyperevm_yield_stack");
  expect(yieldStack).toHaveTextContent("14.5% a year");
  expect(yieldStack).toHaveTextContent("Live rate");
  expect(yieldStack).toHaveTextContent("No DD · 2x DeFi");
  const tier0 = screen.getByTestId("showcase-row-tier0_lending_reserve");
  expect(tier0).toHaveTextContent("7.2% a year");
  expect(tier0).toHaveTextContent("No DD data");

  // Clicking Details on a reserve opens its dedicated strategy route
  await user.click(within(yieldStack).getByRole("button", { name: /Details:/ }));
  expect(onOpenStrategy).toHaveBeenCalledWith("hyperevm_yield_stack");

  expect(screen.getByTestId("showcase-experiments-section")).toHaveTextContent("Metamodel 5bps ($100k)");

  // Low risk excludes unrated reserves
  await user.click(screen.getByRole("button", { name: "Low risk" }));
  expect(screen.queryByTestId("showcase-row-cex_dex_paper")).toBeNull();
  expect(screen.queryByTestId("showcase-row-tier0_lending_reserve")).toBeNull();
  expect(screen.queryByTestId("showcase-row-hyperevm_yield_stack")).toBeNull();

  // High yield shows short-history caveat note and period return in parentheses
  await user.click(screen.getByRole("button", { name: "High yield" }));
  expect(screen.getByText(/under 30 days of history/i)).toBeInTheDocument();
  expect(screen.getByTestId("showcase-row-xs_funding_shock_paper")).toHaveTextContent("18d (+10.6%)");

  // Ready-made portfolios hides empty "Investment strategies" section heading
  await user.click(screen.getByRole("button", { name: "Ready-made portfolios" }));
  expect(screen.queryByRole("heading", { name: "Investment strategies" })).toBeNull();
});

it("Simple: applies neg class to negative APR when no realized APY is available", () => {
  const negOverview = {
    ...overview,
    payback: {
      ...overview.payback!,
      strategies: [{ strategy_id: "autopilot", label_en: "Autopilot", label_ru: "Автопилот", current_net_apr_pct: -2.02, history: [] }],
    },
  } as unknown as OverviewPayload;
  const emptyAnalytics = { generated_at_utc: "2026-12-16 17:00 UTC", leaderboard: [], curves: {} } as unknown as AnalyticsPayload;
  render(
    <LangProvider>
      <StrategyShowcase data={negOverview} analytics={emptyAnalytics} proMode={false}
        onOpenModal={() => undefined} onOpenGuide={() => undefined} />
    </LangProvider>,
  );
  const aprEl = within(screen.getByTestId("showcase-featured")).getByText("-2% a year");
  expect(aprEl).toHaveClass("sc2-apr", "neg");
});

it("PRO: groups strategies by family with weights, live positions for XS sleeves, and opens the detail modal", async () => {
  const onOpenModal = vi.fn();
  render(
    <LangProvider>
      <StrategyShowcase data={overview} analytics={analytics} proMode
        onOpenModal={onOpenModal} onOpenGuide={() => undefined} />
    </LangProvider>,
  );
  const user = userEvent.setup();
  expect(screen.getByTestId("showcase-row-autopilot")).toHaveTextContent("Whole fund");
  expect(screen.getByTestId("showcase-row-tier0_lending_reserve")).toHaveTextContent("11%");
  expect(screen.getByTestId("showcase-row-xs_funding_shock_paper")).toHaveTextContent("16");
  expect(screen.getByTestId("showcase-row-xs_clv_pressure_paper")).toHaveTextContent("14");
  expect(screen.getByTestId("showcase-row-xs_funding_vr_paper")).toHaveTextContent("16");
  expect(screen.getByTestId("showcase-experiments-section")).toHaveTextContent("0%");
  await user.click(screen.getByRole("button", { name: /Details: .*CEX/ }));
  expect(onOpenModal).toHaveBeenCalledWith(expect.stringContaining("cex_dex"), "about");
});
