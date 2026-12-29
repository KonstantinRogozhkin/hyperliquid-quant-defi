import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { PortfoliosWorkspace } from "../components/PortfoliosWorkspace";
import { LangProvider } from "../i18n";
import type { PortfolioCompareRow, PortfolioComparePayload, PortfolioLivePayload } from "../types";

const DATES = ["2026-12-01", "2026-12-02", "2026-12-03"];

function row(partial: Partial<PortfolioCompareRow> & Pick<PortfolioCompareRow, "id" | "name">): PortfolioCompareRow {
  return {
    category: "carry",
    group: "book",
    mode: "paper",
    is_experimental: false,
    status: "running",
    last_update_ms: Date.now() - 600_000,
    equity_usd: 10_000,
    starting_capital_usd: 10_000,
    pnl_usd: 0,
    return_pct: 0,
    return_gross_pct: 0,
    return_7d_pct: 0,
    apy_pct: 0,
    excess_vs_tier0_pct: 0,
    sharpe: null,
    sortino: null,
    max_drawdown_pct: 0,
    current_drawdown_pct: 0,
    positive_days_pct: 50,
    days_tracked: 3,
    fund_weight_pct: null,
    positions_count: 0,
    gross_exposure_usd: 0,
    net_exposure_usd: 0,
    open_pnl_usd: null,
    positions: [],
    positions_truncated: false,
    curve: { dates: DATES, return_pct: [0, 0.1, 0.2] },
    ...partial,
  };
}

const PAYLOAD: PortfolioComparePayload = {
  generated_at_utc: "2026-12-17 12:00 UTC",
  stale_after_hours: 26,
  summary: { portfolios: 3, running: 2, open_positions: 2, best_id: "xs_funding_vr_paper" },
  portfolios: [
    row({ id: "autopilot", name: "Autopilot fund", group: "fund", equity_usd: 250_000, net_equity_usd: 249_825, return_pct: -0.07, pnl_usd: -175 }),
    row({
      id: "xs_funding_vr_paper",
      name: "Funding VR",
      return_pct: 3.2,
      pnl_usd: 320,
      fund_weight_pct: 8.1,
      positions_count: 2,
      gross_exposure_usd: 1500,
      positions: [
        { label: "SOL", side: "short", notional_usd: 900, signed_notional_usd: -900, entry_px: 140, mark_px: 138, pnl_usd: 12, apr_pct: 22, hours_held: 30, opened_ms: null, weight_pct: null, venue: null },
        { label: "HYPE", side: "long", notional_usd: 600, signed_notional_usd: 600, entry_px: 30, mark_px: 31, pnl_usd: 20, apr_pct: null, hours_held: 5, opened_ms: null, weight_pct: null, venue: null },
      ],
    }),
    row({ id: "metamodel", name: "Metamodel", group: "sandbox", is_experimental: true, status: "paused", return_pct: -1.5 }),
  ],
  benchmarks: [
    { id: "bench_tier0", name: "Tier-0", kind: "tier0", apr_pct: 3.65, return_pct: 0.03, curve: { dates: DATES, return_pct: [0, 0.01, 0.03] } },
    { id: "bench_btc", name: "BTC buy & hold", kind: "buy_and_hold", return_pct: -2, curve: { dates: DATES, return_pct: [0, -1, -2] } },
  ],
  trial: null,
  gaps: ["trial_profiles_have_no_positions", "curves_are_daily"],
};

function mockPortfolios(body: PortfolioComparePayload | null, status = 200, live: PortfolioLivePayload | null = null) {
  return vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
    const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
    if (url.includes("/api/v1/portfolios/live")) {
      return live
        ? new Response(JSON.stringify(live), { status: 200, headers: { "Content-Type": "application/json" } })
        : new Response("Not found", { status: 404 });
    }
    if (url.includes("/api/v1/portfolios")) {
      return new Response(body ? JSON.stringify(body) : "boom", { status, headers: { "Content-Type": "application/json" } });
    }
    return new Response("Not found", { status: 404 });
  });
}

function renderWs(onOpenStrategy?: (id: string) => void) {
  return render(
    <LangProvider>
      <PortfoliosWorkspace onOpenStrategy={onOpenStrategy} />
    </LangProvider>,
  );
}

describe("PortfoliosWorkspace", () => {
  beforeEach(() => {
    window.localStorage.setItem("hl_desk_lang", "en");
  });
  afterEach(() => {
    vi.restoreAllMocks();
    window.localStorage.clear();
  });

  it("lists every portfolio with status, results and the asset exposure", async () => {
    mockPortfolios(PAYLOAD);
    renderWs();
    const fund = await screen.findByTestId("portfolios-fund-table");
    expect(within(fund).getByTestId("portfolio-row-autopilot")).toHaveTextContent(/249\s*825/);
    const books = screen.getByTestId("portfolios-books-table");
    expect(within(books).getByText("paused")).toBeTruthy();
    // Default sort is by return, best first; the sandbox keeps its own subgroup after the books.
    const ids = within(books)
      .getAllByRole("row")
      .map((r) => r.getAttribute("data-testid"))
      .filter(Boolean);
    expect(ids).toEqual(["portfolio-row-xs_funding_vr_paper", "portfolio-row-metamodel"]);
    const coins = screen.getByTestId("portfolios-coins");
    expect(within(coins).getByText("SOL")).toBeTruthy();
    expect(within(coins).getByText("HYPE")).toBeTruthy();
  });

  it("opens a portfolio's open positions and links to the strategy card", async () => {
    const onOpen = vi.fn();
    mockPortfolios(PAYLOAD);
    renderWs(onOpen);
    const user = userEvent.setup();
    await user.click(await screen.findByTestId("portfolio-row-xs_funding_vr_paper"));
    const detail = screen.getByTestId("portfolio-detail");
    const positions = within(detail).getByTestId("portfolio-positions");
    expect(within(positions).getAllByRole("row")).toHaveLength(3);
    expect(within(positions).getByText("short")).toBeTruthy();
    await user.click(within(detail).getByRole("button", { name: "Strategy details" }));
    expect(onOpen).toHaveBeenCalledWith("xs_funding_vr_paper");
  });

  it("counts open positions of the books, not the fund's shares in them, and opens a book from the keyboard", async () => {
    const withSleeves = PAYLOAD.portfolios.map((r) => (r.id === "autopilot" ? { ...r, positions_count: 8 } : r));
    mockPortfolios({ ...PAYLOAD, portfolios: withSleeves, summary: { ...PAYLOAD.summary, open_positions: 10 } });
    renderWs();
    const books = await screen.findByTestId("portfolios-books-table");
    expect(screen.getByText("Open positions").nextElementSibling).toHaveTextContent(/^2$/);
    const name = within(within(books).getByTestId("portfolio-row-xs_funding_vr_paper")).getByRole("button");
    name.focus();
    await userEvent.setup().keyboard("{Enter}");
    expect(screen.getByTestId("portfolio-detail")).toBeTruthy();
    expect(name).toHaveAttribute("aria-expanded", "true");
  });

  it("filters to running books only", async () => {
    mockPortfolios(PAYLOAD);
    renderWs();
    const user = userEvent.setup();
    await screen.findByTestId("portfolios-books-table");
    await user.click(screen.getByLabelText("Running only"));
    expect(screen.queryByTestId("portfolio-row-metamodel")).toBeNull();
  });

  it("shows the API error", async () => {
    mockPortfolios(null, 500);
    renderWs();
    expect((await screen.findByRole("alert")).textContent).toContain("HTTP 500");
  });

  it("shows open P&L and equity at live prices and flags positions without one", async () => {
    const live: PortfolioLivePayload = {
      generated_at_ms: Date.now(),
      marks: { state: "live", live: true, snapshot_age_s: 2, max_age_s: 15, coins: 40 },
      portfolios: {
        xs_funding_vr_paper: {
          pnl_basis: "partial",
          delta_usd: 18,
          equity_usd: 10_018,
          pnl_usd: 338,
          open_pnl_usd: 50,
          return_pct: 3.38,
          live_positions: 1,
          stale_positions: 1,
          positions: [
            { label: "SOL", mark_px: 136, pnl_usd: 30, live: true },
            { label: "HYPE", mark_px: null, pnl_usd: null, live: false },
          ],
        },
      },
    };
    mockPortfolios(PAYLOAD, 200, live);
    renderWs();
    const user = userEvent.setup();
    const status = await screen.findByTestId("portfolios-live-status");
    await vi.waitFor(() => expect(status.textContent).toContain("Live prices"));
    const rowEl = screen.getByTestId("portfolio-row-xs_funding_vr_paper");
    expect(within(rowEl).getByText("partly live")).toBeTruthy();
    expect(rowEl.textContent).toContain("+$338");
    await user.click(rowEl);
    const positions = within(screen.getByTestId("portfolio-detail")).getByTestId("portfolio-positions");
    expect(positions.textContent).toContain("136");
    expect(screen.getByTestId("positions-tick-note")).toBeTruthy();
  });

  it("says prices are not live when the live feed is unavailable", async () => {
    mockPortfolios(PAYLOAD);
    renderWs();
    await screen.findByTestId("portfolios-books-table");
    expect(screen.getByTestId("portfolios-live-status").textContent).toContain("Prices not live");
  });

  it("splits fund portfolios from strategy books and keeps Testnet and Sandbox apart", async () => {
    const payload: PortfolioComparePayload = {
      ...PAYLOAD,
      portfolios: [
        ...PAYLOAD.portfolios,
        row({
          id: "pf_max_sharpe",
          name: "Max Sharpe",
          group: "fund",
          promotion: {
            baseline: "autopilot",
            days: 4,
            min_days: 30,
            first_day: "2026-12-14",
            last_day: "2026-12-17",
            delta_excess_usd: 12,
            mean_daily_delta_usd: 3,
            ci95_usd: [-1, 7],
            delta_without_best_day_usd: 4,
            stressed_delta_usd: 9,
            max_drawdown_pct: 0.2,
            ready: false,
            blockers: ["collecting"],
          },
        }),
        row({ id: "crisis_cta", name: "Crisis CTA", group: "fund_sleeve" }),
        row({ id: "testnet_alo_live", name: "Testnet ALO", group: "live" }),
      ],
    };
    mockPortfolios(payload);
    renderWs();
    const fund = await screen.findByTestId("portfolios-fund-table");
    expect(within(fund).getByRole("heading", { name: "Fund portfolios" })).toBeTruthy();
    const fundIds = within(fund)
      .getAllByRole("row")
      .map((r) => r.getAttribute("data-testid"))
      .filter(Boolean)
      .sort();
    expect(fundIds).toEqual(["portfolio-row-autopilot", "portfolio-row-pf_max_sharpe"]);
    expect(within(fund).getByTestId("portfolio-promotion-pf_max_sharpe").textContent).toBe("4 / 30 d");
    expect(within(fund).getByTestId("portfolio-promotion-autopilot").textContent).toBe("baseline");

    const books = screen.getByTestId("portfolios-books-table");
    expect(within(books).getByRole("heading", { name: "Strategy books" })).toBeTruthy();
    expect(within(books).queryByTestId("portfolio-row-autopilot")).toBeNull();
    expect(within(books).queryByTestId("portfolio-row-pf_max_sharpe")).toBeNull();
    expect(within(screen.getByTestId("portfolios-books-book")).getByTestId("portfolio-row-xs_funding_vr_paper")).toBeTruthy();
    expect(within(screen.getByTestId("portfolios-books-fund_sleeve")).getByTestId("portfolio-row-crisis_cta")).toBeTruthy();
    expect(within(screen.getByTestId("portfolios-books-live")).getByTestId("portfolio-row-testnet_alo_live")).toBeTruthy();
    expect(within(screen.getByTestId("portfolios-books-sandbox")).getByTestId("portfolio-row-metamodel")).toBeTruthy();

    const user = userEvent.setup();
    await user.click(within(books).getByRole("button", { name: "Sandbox" }));
    expect(screen.queryByTestId("portfolios-books-book")).toBeNull();
    expect(screen.getByTestId("portfolios-books-sandbox")).toBeTruthy();
    // The fund table does not follow the books filter.
    expect(within(fund).getByTestId("portfolio-row-autopilot")).toBeTruthy();
  });

  it("isolates the five V6 links and labels the APR as a target", async () => {
    const arms = ["control", "defensive", "nfrc", "arbitrage", "multi_alpha"].map((name) => row({ id: "pf_v6_" + name, name, group: "fund" }));
    mockPortfolios({ ...PAYLOAD, portfolios: [...PAYLOAD.portfolios, ...arms] });
    renderWs();
    const group = await screen.findByTestId("portfolios-v6-table");
    expect(group.textContent).toContain("Target net APR 27%");
    expect(within(group).getAllByTestId(/^portfolio-link-pf_v6_/)).toHaveLength(5);
    expect(within(screen.getByTestId("portfolios-fund-table")).queryByTestId("portfolio-row-pf_v6_control")).toBeNull();
  });

  it("links fund portfolio rows to their own page", async () => {
    const onOpenPortfolio = vi.fn();
    const payload: PortfolioComparePayload = {
      ...PAYLOAD,
      portfolios: [...PAYLOAD.portfolios, row({ id: "pf_evidence", name: "Evidence", group: "fund" })],
    };
    mockPortfolios(payload);
    render(
      <LangProvider>
        <PortfoliosWorkspace onOpenPortfolio={onOpenPortfolio} />
      </LangProvider>,
    );
    const link = await screen.findByTestId("portfolio-link-pf_evidence");
    expect(link.getAttribute("href")).toBe("/portfolio/pf_evidence");
    expect(screen.getByTestId("portfolio-link-autopilot").getAttribute("href")).toBe("/portfolio/autopilot");
    // Strategy books have no portfolio page.
    expect(screen.queryByTestId("portfolio-link-xs_funding_vr_paper")).toBeNull();
    const user = userEvent.setup();
    await user.click(link);
    expect(onOpenPortfolio).toHaveBeenCalledWith("pf_evidence");
    // The click opens the page instead of the inline details.
    expect(screen.queryByTestId("portfolio-detail")).toBeNull();
    await user.click(screen.getByTestId("portfolio-row-autopilot"));
    await user.click(within(screen.getByTestId("portfolio-detail")).getByRole("button", { name: "Open portfolio page" }));
    expect(onOpenPortfolio).toHaveBeenLastCalledWith("autopilot");
  });
});
