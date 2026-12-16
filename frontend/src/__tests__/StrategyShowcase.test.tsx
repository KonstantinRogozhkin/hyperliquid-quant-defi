import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import type { CatalogStrategyItem } from "../components/StrategyCatalogTable";
import { StrategyShowcase, strategyRisk, trailing30d } from "../components/StrategyShowcase";
import { LangProvider } from "../i18n";
import type { AnalyticsPayload, OverviewPayload } from "../types";

function item(over: Partial<CatalogStrategyItem>): CatalogStrategyItem {
  return { isExperimental: false, group: "carry", maxDdPct: null, sparkPoints: [], ...over } as CatalogStrategyItem;
}

beforeEach(() => localStorage.setItem("hl_desk_lang", "en"));
afterEach(() => localStorage.removeItem("hl_desk_lang"));

it("derives a plain risk tier from max drawdown and gives paper-only strategies none", () => {
  expect(strategyRisk(item({ maxDdPct: 0.4 }))).toBe("low");
  expect(strategyRisk(item({ maxDdPct: -3.2 }))).toBe("medium");
  expect(strategyRisk(item({ maxDdPct: 9.19 }))).toBe("high");
  expect(strategyRisk(item({ group: "reserve" }))).toBe("low");
  expect(strategyRisk(item({ group: "alpha" }))).toBe("medium");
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
    sleeves: [
      { name: "cex_dex_paper", actual_weight_pct: 2, allocation_usd: 5000 },
      { name: "tier0_lending_reserve", actual_weight_pct: 30, allocation_usd: 75000 },
    ],
  },
  payback: {
    primary_strategy_id: "autopilot",
    strategies: [
      { strategy_id: "autopilot", label_en: "Autopilot", label_ru: "Автопилот", current_net_apr_pct: 6.8, current_equity_usd: 251_121, starting_capital_usd: 250_000, history: [] },
      { strategy_id: "cex_dex_paper", label_en: "CEX×DEX", label_ru: "CEX×DEX", current_net_apr_pct: 24, current_equity_usd: 100_000, history: [] },
      { strategy_id: "metamodel_paper", label_en: "Metamodel 5bps ($100k)", label_ru: "Метамодель", is_experimental: true, history: [] },
    ],
    open_positions: [],
  },
} as unknown as OverviewPayload;
const analytics = {
  generated_at_utc: "2026-12-16 17:00 UTC",
  leaderboard: [
    { id: "cex_dex_paper", max_dd_net_pct: 3.5, net_apy: { all_time: 24 } },
    { id: "autopilot", max_dd_net_pct: 0.8, net_apy: { all_time: 6.8 } },
  ],
  curves: {},
} as unknown as AnalyticsPayload;

it("Simple: recommends the fund, filters by risk and yield, and never offers fake invest actions", async () => {
  const onOpenModal = vi.fn();
  const onNavigateFund = vi.fn();
  render(
    <LangProvider>
      <StrategyShowcase data={overview} analytics={analytics} proMode={false}
        onOpenModal={onOpenModal} onOpenGuide={() => undefined} onNavigateFund={onNavigateFund} />
    </LangProvider>,
  );
  const user = userEvent.setup();
  const featured = screen.getByTestId("showcase-featured");
  expect(featured).toHaveTextContent("Low risk");
  await user.click(within(featured).getByRole("button", { name: "Open fund" }));
  expect(onNavigateFund).toHaveBeenCalled();
  expect(screen.queryByRole("button", { name: /invest/i })).toBeNull();

  const cex = screen.getByTestId("showcase-row-cex_dex_paper");
  expect(cex).toHaveTextContent("Medium risk");
  expect(screen.getByTestId("showcase-experiments-section")).toHaveTextContent("Metamodel 5bps ($100k)");

  await user.click(screen.getByRole("button", { name: "Low risk" }));
  expect(screen.queryByTestId("showcase-row-cex_dex_paper")).toBeNull();
  await user.click(screen.getByRole("button", { name: "High yield" }));
  expect(screen.getByTestId("showcase-row-cex_dex_paper")).toBeInTheDocument();
  expect(screen.queryByTestId("showcase-row-tier0_lending_reserve")).toBeNull();
});

it("PRO: groups strategies by family with weights and opens the detail modal", async () => {
  const onOpenModal = vi.fn();
  render(
    <LangProvider>
      <StrategyShowcase data={overview} analytics={analytics} proMode
        onOpenModal={onOpenModal} onOpenGuide={() => undefined} />
    </LangProvider>,
  );
  const user = userEvent.setup();
  expect(screen.getByTestId("showcase-row-autopilot")).toHaveTextContent("Whole fund");
  expect(screen.getByTestId("showcase-row-tier0_lending_reserve")).toHaveTextContent("30%");
  expect(screen.getByTestId("showcase-experiments-section")).toHaveTextContent("0%");
  await user.click(screen.getByRole("button", { name: /Details: .*CEX/ }));
  expect(onOpenModal).toHaveBeenCalledWith(expect.stringContaining("cex_dex"), "about");
});
