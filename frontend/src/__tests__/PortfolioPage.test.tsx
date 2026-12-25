import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { PortfolioDetailModal } from "../components/PortfolioDetailModal";
import { limitRows, PortfolioPage, rebalanceReason, sleeveWeights } from "../components/PortfolioPage";
import { brokenLimitText } from "../portfolioLimitLabels";
import { LangProvider } from "../i18n";
import { pathToRoute, portfolioPageId, routeToPath } from "../routes";
import type { PortfolioCompareRow, PortfolioDetailPayload, PortfolioDetailState } from "../types";

const DAY = 86_400_000;
const DATES = ["2026-12-15", "2026-12-16", "2026-12-17"];

function makeRow(partial: Partial<PortfolioCompareRow> = {}): PortfolioCompareRow {
  return {
    id: "pf_max_sharpe",
    name: "Max Sharpe",
    category: "Master Vault",
    group: "fund",
    mode: "paper",
    is_experimental: false,
    status: "running",
    last_update_ms: Date.now() - 600_000,
    equity_usd: 250_310,
    starting_capital_usd: 250_000,
    pnl_usd: 310,
    return_pct: 0.12,
    return_gross_pct: 0.13,
    return_7d_pct: 0.1,
    apy_pct: 2.1,
    excess_vs_tier0_pct: -0.27,
    sharpe: 0.46,
    sortino: 0.67,
    max_drawdown_pct: 0.81,
    current_drawdown_pct: 0.34,
    positive_days_pct: 50,
    days_tracked: 21,
    fund_weight_pct: null,
    positions_count: 2,
    gross_exposure_usd: 250_000,
    net_exposure_usd: null,
    open_pnl_usd: 7,
    positions: [
      { label: "tier0_lending_reserve", side: null, notional_usd: 99_590, signed_notional_usd: null, entry_px: null, mark_px: null, pnl_usd: 0.4, apr_pct: null, hours_held: null, opened_ms: null, weight_pct: 39.8, venue: null },
      { label: "cex_dex_paper", side: null, notional_usd: 65_010, signed_notional_usd: null, entry_px: null, mark_px: null, pnl_usd: 6.6, apr_pct: null, hours_held: null, opened_ms: null, weight_pct: 26, venue: null },
    ],
    positions_truncated: false,
    curve: { dates: DATES, return_pct: [0, 0.05, 0.12] },
    promotion: {
      baseline: "autopilot",
      days: 4,
      min_days: 30,
      first_day: "2026-12-14",
      last_day: "2026-12-17",
      delta_excess_usd: 42,
      mean_daily_delta_usd: 10.5,
      ci95_usd: [-3, 24],
      delta_without_best_day_usd: 12,
      stressed_delta_usd: 30,
      max_drawdown_pct: 0.4,
      ready: false,
      blockers: ["collecting", "ci_not_above_zero"],
    },
    ...partial,
  };
}

function makePayload(partial: Partial<PortfolioDetailPayload> = {}): PortfolioDetailPayload {
  const now = Date.now();
  const tick = now - 120_000;
  return {
    id: "pf_max_sharpe",
    portfolio_id: "max_sharpe",
    is_primary: false,
    spec: {
      name: "Max Sharpe · V1 sleeves",
      allocator: "max_sharpe",
      description: "Long-only maximum Sharpe over the V1 sleeves inside a 40% active budget.",
      enabled: true,
      capital_usd: null,
      limits: { name: "max_sharpe", method: "max_sharpe", freeze_loss: 0.002, coin_cap: 0.02, lookback_days: 60, override_config_caps: true, brand_new_knob: 1.5 },
    },
    row: makeRow(),
    state: {
      last_tick_ms: tick,
      rebalances_count: 2,
      sleeves: [
        { name: "tier0_lending_reserve", category: "Reserve", target_weight_pct: 40, actual_weight_pct: 39.84, drift_pct: -0.16, allocation_usd: 99_590, tick_pnl_usd: 0.4 },
        { name: "cex_dex_paper", category: "Market Neutral", target_weight_pct: 26, actual_weight_pct: 26, drift_pct: 0, allocation_usd: 65_010, tick_pnl_usd: 6.6 },
        { name: "spot_perp_paper", category: "Market Neutral", target_weight_pct: 0, actual_weight_pct: 0, drift_pct: 0, allocation_usd: 0, tick_pnl_usd: 0 },
      ],
      risk_telemetry: { rebalance_skip_reason: "cooldown_active", max_weight_drift_pct: 0.16 } as NonNullable<PortfolioDetailState["risk_telemetry"]>,
    },
    risk_watch: {
      base_tick_ms: tick,
      ts_ms: now - 1_000,
      estimated_net_usd: 250_017,
      urgent: false,
      quotes_required: 18,
      quotes_received: 18,
      missing_books: [],
      next_loss_buffer_usd: 517.57,
      budget: { day_utc: Math.floor((now - 1_000) / DAY), mode: "freeze", daily_pnl_usd: 17.57, drawdown_pct: 0.013, opening_net_usd: 250_000, peak_net_usd: 250_050 },
    },
    ticks: [
      { tick_ms: tick - 7_200_000, net_equity_usd: 250_000 },
      { tick_ms: tick - 3_600_000, net_equity_usd: 250_100 },
      { tick_ms: tick, net_equity_usd: 250_310 },
    ],
    rebalances: [
      { tick_ms: Date.UTC(2026, 11, 16, 9, 0), reason: "hard_limit_breach", trigger_reason: "hard_limit_breach", turnover_pct: 3.2, turnover_usd: 8_000, max_drift_pct: 3.2, cost_usd: 0.4 },
      { tick_ms: Date.UTC(2026, 11, 17, 21, 40), reason: "deadband_drift(69.95%)", trigger_reason: "regime_shift", turnover_pct: 69.95, turnover_usd: 174_889.91, max_drift_pct: 69.95, cost_usd: 0.5332 },
    ],
    ...partial,
  };
}

function mockDetail(status: number, body: unknown) {
  return vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
    const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
    if (url.includes("/api/v1/portfolios/live")) return new Response("Not found", { status: 404 });
    if (url.includes("/api/v1/portfolios/")) {
      return new Response(typeof body === "string" ? body : JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } });
    }
    return new Response("Not found", { status: 404 });
  });
}

function renderPage(id = "pf_max_sharpe", onBack = vi.fn(), onOpenStrategy?: (id: string) => void) {
  return render(
    <LangProvider>
      <PortfolioPage portfolioId={id} onBack={onBack} onOpenStrategy={onOpenStrategy} />
    </LangProvider>,
  );
}

describe("PortfolioPage", () => {
  beforeEach(() => {
    window.localStorage.setItem("hl_desk_lang", "en");
  });
  afterEach(() => {
    vi.restoreAllMocks();
    window.localStorage.clear();
  });

  it("renders every section of a virtual fund portfolio", async () => {
    const fetchMock = mockDetail(200, makePayload());
    const onOpenStrategy = vi.fn();
    renderPage("pf_max_sharpe", vi.fn(), onOpenStrategy);

    expect((await screen.findByTestId("portfolio-page-title")).textContent).toBe("Max Sharpe · V1 sleeves");
    expect(fetchMock.mock.calls.some(([u]) => String(u) === "/api/v1/portfolios/pf_max_sharpe")).toBe(true);
    expect(screen.getByText("Virtual portfolio")).toBeTruthy();
    expect(screen.getByText("Allocator: max_sharpe")).toBeTruthy();
    expect(screen.getByText("Policy: max_sharpe")).toBeTruthy();
    expect(screen.getByText(/40% active budget/)).toBeTruthy();

    const kpis = screen.getByTestId("portfolio-kpis");
    expect(kpis.textContent).toContain("+0.12%");
    expect(kpis.textContent).toContain("-0.27%");
    expect(kpis.textContent).toContain("0.46");
    expect(kpis.textContent).toContain("0.81%");
    expect(kpis.textContent).toContain("21");

    expect(screen.getByTestId("portfolio-chart").querySelector("svg")).toBeTruthy();

    const weights = screen.getByTestId("portfolio-weights");
    expect(within(weights).getByTestId("portfolio-weight-tier0_lending_reserve").textContent).toContain("-0.16%");
    expect(within(weights).queryByTestId("portfolio-weight-spot_perp_paper")).toBeNull();
    expect(within(weights).getByText("Waiting for the next rebalance window")).toBeTruthy();

    const limits = screen.getByTestId("portfolio-limits");
    expect(within(limits).getByText("Daily loss that freezes new risk").nextElementSibling?.textContent).toBe("0.2%");
    expect(within(limits).getByText("Lookback window").nextElementSibling?.textContent).toBe("60 d");
    expect(within(limits).getByText("Policy caps override the config").nextElementSibling?.textContent).toBe("yes");
    expect(within(limits).getByText("brand new knob").nextElementSibling?.textContent).toBe("1.5");
    expect(within(limits).queryByText("method")).toBeNull();

    const watch = screen.getByTestId("portfolio-risk-watch");
    expect(within(watch).getByTestId("portfolio-risk-mode").textContent).toBe("Risk increases frozen");
    expect(within(watch).getByTestId("portfolio-risk-buffer").textContent).toBe("$518");
    expect(within(watch).getByTestId("portfolio-risk-freshness").textContent).toContain("fresh");

    const gate = screen.getByTestId("portfolio-promotion");
    expect(within(gate).getByTestId("portfolio-promotion-status").textContent).toBe("Not ready");
    expect(gate.textContent).toContain("4 / 30");
    expect(within(gate).getByText("Still collecting days")).toBeTruthy();
    expect(within(gate).getByText("Confidence interval not above zero")).toBeTruthy();

    const positions = screen.getByTestId("portfolio-positions");
    expect(within(positions).getAllByRole("row")).toHaveLength(3);

    const rebalances = within(screen.getByTestId("portfolio-rebalances")).getAllByRole("row");
    // Newest first, with readable reasons and zero-noise numbers.
    expect(rebalances[1].textContent).toContain("2026-12-17 21:40 UTC");
    expect(rebalances[1].textContent).toContain("Weight drift past the band · 70%");
    expect(rebalances[1].textContent).toContain("Regime shift");
    expect(rebalances[1].textContent).toContain("$174 890");
    expect(rebalances[2].textContent).toContain("Hard limit breach");

    const user = userEvent.setup();
    await user.click(within(weights).getByRole("button", { name: "CEX × DEX Multi-Venue Funding Carry" }));
    expect(onOpenStrategy).toHaveBeenCalledWith("cex_dex_paper");
  });

  it("shows the change over the visible ticks, not since the start of the portfolio", async () => {
    const tick = Date.now() - 600_000;
    const ticks = Array.from({ length: 200 }, (_, i) => ({ tick_ms: tick - (199 - i) * 3_600_000, net_equity_usd: 251_500 - i * 5 }));
    mockDetail(200, makePayload({ ticks }));
    renderPage();
    await userEvent.setup().click(await screen.findByRole("button", { name: "Equity by tick" }));
    // $251 500 -> $250 505; against the $250k start the same line would read +0.2%
    expect(screen.getByTestId("portfolio-chart")).toHaveTextContent("-0.4%");
    expect(screen.getByTestId("portfolio-chart")).not.toHaveTextContent("+0.2%");
    expect(screen.getByTestId("portfolio-risk-watch")).toHaveTextContent("Drawdown from peak");
  });

  it("marks the live fund as the Promotion Gate baseline", async () => {
    mockDetail(200, makePayload({ id: "autopilot", portfolio_id: "autopilot", is_primary: true, row: makeRow({ id: "autopilot", promotion: undefined }) }));
    renderPage("autopilot");
    await screen.findByTestId("portfolio-page-title");
    expect(screen.getByText("Live fund")).toBeTruthy();
    expect(screen.queryByTestId("portfolio-promotion")).toBeNull();
    expect(screen.getByTestId("portfolio-baseline-note")).toBeTruthy();
  });

  it("explains the trial control's no-risk-limits blocker", async () => {
    const base = makeRow();
    mockDetail(
      200,
      makePayload({ row: makeRow({ promotion: { ...base.promotion!, blockers: ["no_risk_limits"] } }) }),
    );
    renderPage("pf_max_sharpe");
    const gate = await screen.findByTestId("portfolio-promotion-blockers");
    expect(within(gate).getByText("No risk limits (trial control): never promoted")).toBeTruthy();
  });

  it("flags a stale risk watch and a portfolio without one", async () => {
    const stale = makePayload();
    stale.risk_watch = { ...stale.risk_watch!, ts_ms: Date.now() - 30 * 60_000 };
    mockDetail(200, stale);
    const { unmount } = renderPage();
    const freshness = await screen.findByTestId("portfolio-risk-freshness");
    expect(freshness.textContent).toContain("stale");
    unmount();
    vi.restoreAllMocks();
    mockDetail(200, makePayload({ risk_watch: null }));
    renderPage();
    const watch = await screen.findByTestId("portfolio-risk-watch");
    expect(watch.textContent).toContain("No risk estimate for this portfolio yet.");
  });

  it("opens in a dialog that closes by Escape only while no other dialog covers it", async () => {
    mockDetail(200, makePayload());
    const onClose = vi.fn();
    const onOpenPage = vi.fn();
    const modal = (covered: boolean) => (
      <LangProvider>
        <PortfolioDetailModal portfolioId="pf_max_sharpe" covered={covered} onClose={onClose} onOpenPage={onOpenPage} onOpenStrategy={vi.fn()} />
      </LangProvider>
    );
    const { rerender } = render(modal(true));
    const dialog = screen.getByRole("dialog", { name: "Portfolio details" });
    expect(await within(dialog).findByTestId("portfolio-page-title")).toBeInTheDocument();
    expect(within(dialog).queryByTestId("portfolio-page-back")).toBeNull();
    expect(within(dialog).getByRole("button", { name: "Close" })).toHaveFocus();

    const user = userEvent.setup();
    await user.keyboard("{Escape}");
    expect(onClose).not.toHaveBeenCalled();
    rerender(modal(false));
    await user.keyboard("{Escape}");
    expect(onClose).toHaveBeenCalledTimes(1);

    const page = within(dialog).getByRole("link", { name: /Open full page/ });
    expect(page).toHaveAttribute("href", "/portfolio/pf_max_sharpe");
    await user.click(page);
    expect(onOpenPage).toHaveBeenCalledTimes(1);
  });

  it("shows the not-found state on 404 and goes back to the compare page", async () => {
    mockDetail(404, { detail: "not a fund portfolio" });
    const onBack = vi.fn();
    renderPage("pf_nope", onBack);
    const box = await screen.findByTestId("portfolio-page-not-found");
    expect(within(box).getByRole("heading", { name: "Portfolio not found" })).toBeTruthy();
    expect(box.textContent).toContain("pf_nope");
    const user = userEvent.setup();
    await user.click(screen.getByTestId("portfolio-page-back"));
    expect(onBack).toHaveBeenCalled();
  });

  it("shows loading, then the API error with a retry", async () => {
    mockDetail(500, "boom");
    renderPage();
    expect(screen.getByRole("status").textContent).toContain("Loading portfolio");
    expect((await screen.findByRole("alert")).textContent).toContain("HTTP 500");
  });

  it("speaks Russian", async () => {
    window.localStorage.setItem("hl_desk_lang", "ru");
    mockDetail(200, makePayload());
    renderPage();
    await screen.findByTestId("portfolio-page-title");
    expect(screen.getByText("Виртуальный портфель")).toBeTruthy();
    expect(screen.getByRole("heading", { name: "Лимиты риска" })).toBeTruthy();
    expect(screen.getByText("Ещё набираем дни")).toBeTruthy();
  });
});

describe("portfolio page helpers", () => {
  it("routes /portfolio/<id> for fund portfolios only", () => {
    expect(pathToRoute("/portfolio/pf_max_sharpe")).toEqual({ workspace: "portfolios", sub: "pf:pf_max_sharpe" });
    expect(pathToRoute("/portfolio/autopilot/")).toEqual({ workspace: "portfolios", sub: "pf:autopilot" });
    expect(routeToPath({ workspace: "portfolios", sub: "pf:pf_evidence" })).toBe("/portfolio/pf_evidence");
    expect(routeToPath({ workspace: "portfolios" })).toBe("/portfolio/compare");
    // Existing portfolio routes keep their meaning.
    expect(pathToRoute("/portfolio/compare")).toEqual({ workspace: "portfolios" });
    expect(pathToRoute("/portfolio/wallet")).toEqual({ workspace: "wallet" });
    expect(pathToRoute("/portfolio/fund")).toEqual({ workspace: "portfolio", sub: "summary" });
    // Strategy books and unknown ids have no portfolio page.
    expect(pathToRoute("/portfolio/xs_funding_vr_paper")).toEqual({ workspace: "home" });
    expect(portfolioPageId({ workspace: "portfolios", sub: "pf:../etc" })).toBeNull();
  });

  it("reads weights from the weight maps when the sleeve table is missing", () => {
    const rows = sleeveWeights({ target_weights: { a: 0.3, b: 0 }, actual_weights: { a: 0.25, b: 0 }, sleeve_allocations_usd: { a: 1000 } });
    expect(rows).toHaveLength(1);
    expect(rows[0].target_pct).toBeCloseTo(30);
    expect(rows[0].actual_pct).toBeCloseTo(25);
    expect(rows[0].drift_pct).toBeCloseTo(-5);
  });

  it("formats limits and rebalance reasons", () => {
    const t = (en: string) => en;
    expect(limitRows({ defensive_drawdown: 0.01, sleeve_dd_scale: 2, name: "fixed_v1" }, "en", t).map((r) => r.value)).toEqual(["1%", "×2"]);
    expect(rebalanceReason("deadband_l1_drift(17.541%)", "en")).toBe("Total drift past the band · 17.5%");
    expect(rebalanceReason("reserve_to_alpha_drift(4.45%)", "ru")).toBe("Свободный резерв вложен в стратегии · 4.5%");
    expect(rebalanceReason("drawdown_brake", "en")).toBe("Strategy drawdown, weight halved");
    expect(rebalanceReason("something_new", "en")).toBe("something new");
    expect(rebalanceReason("tail_sweep", "ru")).toBe("Нулевая цель");
    expect(rebalanceReason(null, "en")).toBe("—");
  });

  it("names the limit and the coin behind a risk cut", () => {
    const cut = { reason: "paper_risk_budget", risk_limit: "coin_cap", risk_coin: "STRK", risk_value_pct: 0.81, risk_limit_pct: 0.73 };
    expect(rebalanceReason(cut.reason, "ru")).toBe("Лимит риска");
    expect(brokenLimitText(cut, "ru")).toBe("STRK 0.81% / 0.73%");
    expect(brokenLimitText({ risk_limit: "xs_cap", risk_value_pct: 20.6, risk_limit_pct: 20 }, "en")).toBe("all XS baskets 21% / 20%");
    expect(brokenLimitText({ risk_limit: "loss_budget" }, "ru")).toBe("убыток за день или падение от пика");
    expect(brokenLimitText({ risk_limit: "closed_sleeve" }, "ru")).toBe("стратегия закрыта для портфеля");
    expect(brokenLimitText({ reason: "deadband_drift(5.1%)" }, "en")).toBe("");
  });
});
