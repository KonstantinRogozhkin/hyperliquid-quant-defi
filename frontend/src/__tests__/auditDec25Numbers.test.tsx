/** Regression tests of the 25 Dec audit: figures that stand next to each other must be of one kind. */
import { render, screen } from "@testing-library/react";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { HomePortfolioPreview } from "../components/HomePortfolioPreview";
import { StrategyPage } from "../components/StrategyPage";
import { LangProvider } from "../i18n";
import { pnlPct } from "../portfoliosHelpers";
import { humanSleeveName } from "../strategyGuideMeta";
import { sleeveDisplayName } from "../strategyGuides";
import type { PortfolioCompareRow, StrategyDetailPayload } from "../types";

beforeEach(() => localStorage.setItem("hl_desk_lang", "en"));
afterEach(() => {
  localStorage.removeItem("hl_desk_lang");
  vi.unstubAllGlobals();
});

const book = {
  id: "xs_funding_vr_paper", name: "Funding VR", equity_usd: 53_778, starting_capital_usd: 50_000, pnl_usd: 3_778,
  return_pct: 5.86, positions: [], curve: null,
} as unknown as PortfolioCompareRow;

const preview = (row: PortfolioCompareRow) =>
  render(<LangProvider><HomePortfolioPreview row={row} isLeader placeholder="" onOpen={() => undefined} /></LangProvider>);

it("puts the percent of the same dollars next to the dollars, and names the one after fees", () => {
  preview(book);
  expect(screen.getByTestId("home-portfolio-preview")).toHaveTextContent("+$3 778 (+7.6%) · Start $50 000 · after fund fees +5.9%");
});

it("says nothing about fees where both figures are already net", () => {
  const fund = { ...book, id: "autopilot", equity_usd: 249_167, net_equity_usd: 249_113, starting_capital_usd: 250_000, pnl_usd: -887, return_pct: -0.35 };
  preview(fund);
  expect(screen.getByTestId("home-portfolio-preview")).toHaveTextContent("-$887 (-0.35%) · Start $250 000");
  expect(document.body).not.toHaveTextContent("after fund fees");
  expect(pnlPct({ ...book, starting_capital_usd: null })).toBe(5.86);
});

it("shows the fund's capital after its fees on the strategy page", async () => {
  const detail = {
    id: "autopilot", name: "Autopilot",
    summary: { id: "autopilot", equity_usd: 249_509.26, net_equity_usd: 249_055.1, net_returns: { all_time: -0.38 }, gross_returns: { all_time: -0.36 } },
    mandate: {}, series: [], positions: [], liquidity_ladder: null, updates: [],
  } as unknown as StrategyDetailPayload;
  vi.stubGlobal("fetch", vi.fn(async () => new Response(JSON.stringify(detail), { status: 200 })));
  render(<LangProvider><StrategyPage strategyId="autopilot" data={null} analytics={null} onBack={() => undefined} /></LangProvider>);
  expect(await screen.findByText(/\$249\s055/)).toBeInTheDocument();
  expect(document.body).not.toHaveTextContent("249 509");
});

it("names the shadow books in both languages", () => {
  for (const id of ["options_vrp", "hip3_tradfi_mm", "hip3_equity_rv", "cex_dex_basis", "crowding_fade", "hlp_flow_liq"]) {
    for (const lang of ["en", "ru"] as const) expect(humanSleeveName(`${id}_paper`, lang)).not.toBe(id.replace(/_/g, " "));
  }
  expect(humanSleeveName("hip3_equity_rv_paper", "ru")).toBe("Перекосы цен перпов акций");
  expect(sleeveDisplayName("hip3_equity_rv_paper", "ru")).toBe("Перекосы цен перпов акций");
});
