import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import type { ReactElement } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import App from "../App";
import { CapitalPaybackTab } from "../components/CapitalPaybackTab";
import { CatalogAprCell } from "../components/CatalogAprCell";
import { HomeActiveEngines } from "../components/HomeActiveEngines";
import { HomeWorkspace } from "../components/HomeWorkspace";
import { LiveAccountTab } from "../components/LiveAccountTab";
import { NotificationCenter } from "../components/NotificationCenter";
import { PortfolioWorkspace } from "../components/PortfolioWorkspace";
import { AprMeta, aprLabel } from "../components/StrategyShowcaseParts";
import { modalDeal } from "../fundDeals";
import { fmtPx, fmtUsd } from "../helpers";
import { LangProvider } from "../i18n";
import { buildPipelineDailyStats } from "../pipelineDailyStats";
import { countVerificationStages, forwardHoldDays } from "../pipelineModelLabels";
import { buildCatalogRows } from "../strategyCatalog";
import type {
  AnalyticsPayload,
  FundPositionRow,
  OverviewPayload,
  PaybackOpenPositionRow,
  PaybackPayload,
  PaybackStrategyRow,
  PromotedAlphaPoolModel,
} from "../types";

/** Regression tests for the frontend findings of the 24 December audit. */

const SEP = "\u202F";

const en = (ui: ReactElement) => <LangProvider>{ui}</LangProvider>;

beforeEach(() => localStorage.setItem("hl_desk_lang", "en"));
afterEach(() => localStorage.removeItem("hl_desk_lang"));

describe("formatters at a rounding boundary", () => {
  it("picks the unit by the rounded value", () => {
    expect(fmtUsd(999_999.6)).toBe("$1M");
    expect(fmtUsd(-999_999.6)).toBe("-$1M");
    expect(fmtUsd(999_999.4)).toBe(`$999${SEP}999`);
    expect(fmtUsd(999_950_000)).toBe("$1B");
    expect(fmtUsd(999_940_000)).toBe("$999.9M");
  });

  it("groups thousands and never prints an exponent for a price", () => {
    expect(fmtPx(999.996)).toBe(`1${SEP}000`);
    expect(fmtPx(42.156)).toBe("42.16");
    expect(fmtPx(0.0000001234)).toBe("0.0000001234");
    expect(fmtPx(0.00001234)).toBe("0.00001234");
  });
});

function catalog(netReturnPct: number, netApyPct: number | null) {
  const data = {
    payback: {
      strategies: [
        {
          strategy_id: "cross_dex_paper",
          label_en: "Cross-DEX",
          label_ru: "Кросс-DEX",
          net_delta_pct: netReturnPct,
          current_net_apr_pct: 12,
          target_working_apr_pct: 15,
          net_carry_per_day_usd: 32,
          open_positions_count: 3,
          history: [],
          status_code: "recovering",
          eta_breakeven_days: 90,
        },
      ],
      churn_detectors: [],
      open_positions: [],
    },
  } as unknown as OverviewPayload;
  const analytics = {
    leaderboard: [
      { id: "cross_dex", net_returns: { all_time: netReturnPct }, net_apy: { all_time: netApyPct }, days_tracked: 40 },
    ],
    curves: {},
  } as unknown as AnalyticsPayload;
  return buildCatalogRows(data, analytics)[0];
}

const aprCell = (row: ReturnType<typeof catalog>) =>
  render(
    en(
      <table>
        <tbody>
          <tr>
            <CatalogAprCell row={row} />
          </tr>
        </tbody>
      </table>,
    ),
  );

describe("strategy catalog APR", () => {
  it("shows the loss of a losing strategy and names the forecast separately", () => {
    const row = catalog(-3, null);
    expect(row).toMatchObject({ displayAprPct: -3, displayAprKind: "loss", currentAprPct: -3, forecastAprPct: 12 });
    expect(aprLabel(row, " a year")).toBe("-3%");

    const { container } = aprCell(row);
    const cell = container.querySelector("td")!;
    expect(cell.querySelector("strong")).toHaveTextContent("-3%");
    expect(cell.querySelector("strong")).toHaveClass("neg");
    expect(cell).toHaveTextContent(/loss over 40d\s*est\. \+12%/);
    // The 15% target is an annual rate, the loss is not
    expect(cell).not.toHaveTextContent("/ 15%");

    render(en(<AprMeta item={row} />));
    expect(screen.getByText(/loss over 40d · est\. pace \+12%/)).toBeInTheDocument();
  });

  it("labels a forecast as a forecast and keeps the realized APY first", () => {
    const young = catalog(0.4, null);
    expect(young).toMatchObject({ displayAprPct: 12, displayAprKind: "forecast" });
    const { container } = aprCell(young);
    expect(container.querySelector("td")).toHaveTextContent("+12% / 15%est. pace · +$32/d");
    expect(catalog(0.9, 8)).toMatchObject({ displayAprPct: 8, displayAprKind: "realized" });
  });
});

const fundRow = (over: Partial<FundPositionRow>): FundPositionRow => ({
  strategy_id: "cex_dex_paper",
  strategy_label_en: "CEX × DEX",
  strategy_label_ru: "CEX × DEX",
  category: "spread",
  symbol: "HYPE",
  direction: "Short HL / Long Binance",
  side: null,
  notional_usd: 10_000,
  hours_held: 20,
  entry_plus_exit_cost_usd: 5,
  earned_carry_usd: 9,
  basis_mtm_usd: 1,
  net_pnl_usd: 5,
  payback_pct: 80,
  carry_payback_pct: 80,
  carry_per_day_usd: 4,
  live_apr_pct: 14,
  eta_breakeven_hours: 5,
  status_code: "recovering",
  status_en: "Recovering",
  status_ru: "Окупается",
  sleeve_weight_pct: 17,
  sleeve_allocation_usd: 42_500,
  fund_scale: 0.425,
  ...over,
});

const FUND_ROWS: FundPositionRow[] = [
  fundRow({
    strategy_id: "hyperevm_yield_stack", strategy_label_en: "HyperEVM Yield Stack", category: "reserve",
    symbol: "Pendle PT-sUSDx (Ethereum)", direction: "Yield Stack Reserve", notional_usd: 117_500,
    net_pnl_usd: null, payback_pct: 100, carry_per_day_usd: 40, status_en: "Yielding",
  }),
  fundRow({}),
  fundRow({
    strategy_id: "xs_clv_pressure_paper", strategy_label_en: "CLV-14 Bar-Pressure", category: "leg", side: "short",
    symbol: "ZEC", direction: "Short Perp", notional_usd: 1_500, net_pnl_usd: -60, payback_pct: null,
    carry_per_day_usd: null, live_apr_pct: null, status_code: "flat", status_en: "Flat",
  }),
];

const accountRow = (over: Partial<PaybackOpenPositionRow>) =>
  ({ ...fundRow({}), is_experimental: false, fund_scale: undefined, category: undefined, ...over }) as unknown as PaybackOpenPositionRow;

const ACCOUNT_ROWS = [
  { strategy_id: "autopilot", strategy_label_en: "Capital Autopilot", symbol: "Tier-0 Lending (25%)", direction: "HyperEVM Stable Lending Reserve", notional_usd: 62_500 },
  { strategy_id: "spot_perp_paper", strategy_label_en: "Spot + Perp", symbol: "PURR", direction: "Long Spot PURR / Short Perp PURR", notional_usd: 30_000, net_pnl_usd: -600 },
].map((over) => {
  const { fund_scale: _scale, category: _category, side: _side, ...row } = accountRow(over) as unknown as Record<string, unknown>;
  return row as unknown as PaybackOpenPositionRow;
});

function fundOverview(fundPositions?: FundPositionRow[]): OverviewPayload {
  const sleeve = (name: string, pct: number) => ({ name, actual_weight_pct: pct, target_weight_pct: pct, allocation_usd: pct * 2_500 });
  return {
    generated_at_utc: "2026-12-24 12:00 UTC",
    autopilot: {
      sleeves: [
        sleeve("hyperevm_yield_stack", 47),
        sleeve("tier0_lending_reserve", 25),
        sleeve("cex_dex_paper", 17),
        sleeve("xs_clv_pressure_paper", 8),
        sleeve("spot_perp", 0),
      ],
    },
    payback: {
      primary_strategy_id: "autopilot",
      strategies: [{ strategy_id: "autopilot", label_en: "Autopilot", label_ru: "Автопилот", open_positions_count: 21, history: [] }],
      open_positions: ACCOUNT_ROWS,
      churn_detectors: [],
      ...(fundPositions && { fund_positions: fundPositions }),
    },
  } as unknown as OverviewPayload;
}

const fundPage = (data: OverviewPayload) =>
  render(
    en(
      <PortfolioWorkspace
        data={data}
        proMode
        accountScope="demo"
        standaloneFundMode
        onAccountScopeChange={() => undefined}
        onNavigateRadar={() => undefined}
        onNavigateStrategies={() => undefined}
      />,
    ),
  );

const bodyRows = () => [...document.querySelectorAll<HTMLTableRowElement>("tbody tr[data-cat]")];

describe("fund page: open positions", () => {
  it("shows no P&L total while the fund's P&L on one of the deals is not known", () => {
    fundPage(fundOverview(FUND_ROWS.map((r) => (r.symbol === "HYPE" ? { ...r, net_pnl_usd: null } : r))));
    const total = screen.getByTestId("deals-total-row");
    expect(total).toHaveTextContent("$129 000");
    expect(total).toHaveTextContent("—no data: 1");
    expect(total).not.toHaveTextContent("-$60");
  });

  it("lists and sums the fund's own positions, baskets and Yield Stack included", async () => {
    fundPage(fundOverview(FUND_ROWS));
    expect(bodyRows().map((r) => r.querySelector("strong")!.textContent)).toEqual([
      "Pendle PT-sUSDx (Ethereum)", "HYPE", "ZEC",
    ]);
    const total = screen.getByTestId("deals-total-row");
    expect(total).toHaveTextContent("Total (deals: 2, reserves: 1)");
    expect(total).toHaveTextContent("$129 000");
    expect(total).toHaveTextContent("+$44");
    expect(total).toHaveTextContent("-$55");
    // ZEC has no funding quote: the daily total says one deal is missing instead of counting it as zero
    // and the P&L total says that it leaves out the reserve whose P&L is not known
    expect([...total.querySelectorAll(".section-sub")].map((x) => x.textContent)).toEqual(["no data: 1", "without reserves: 1"]);
    expect(screen.queryByTestId("deals-scale-note")).toBeNull();
    // Spot + Perp has no weight in the fund, so its account position is not here
    expect(document.body).not.toHaveTextContent("PURR");
    expect(screen.getByRole("button", { name: /Active Deals & Allocation \(2\)/ })).toBeInTheDocument();

    // A basket leg shows its side, has no payback figure and opens no spread chart
    const leg = bodyRows()[2];
    expect(leg.querySelector(".leg-chip")).toHaveClass("leg-short");
    expect(leg.querySelector(".badge")!.textContent).toBe("Flat");
    expect(leg).not.toHaveAttribute("tabindex");
    expect(bodyRows()[1]).toHaveAttribute("tabindex", "0");

    const user = userEvent.setup();
    const legend = within(document.querySelector<HTMLElement>(".home-alloc-legend")!);
    await user.click(legend.getByRole("button", { name: /Yield Stack/ }));
    expect(bodyRows().map((r) => r.dataset.cat)).toEqual(["reserve"]);
    await user.click(legend.getByRole("button", { name: /CLV/ }));
    expect(bodyRows().map((r) => r.querySelector("strong")!.textContent)).toEqual(["ZEC"]);
  });

  it("adds the P&L of a Yield Stack lot to the total", () => {
    fundPage(fundOverview(FUND_ROWS.map((r) => (r.category === "reserve" ? { ...r, net_pnl_usd: 160, hours_held: 262.5 } : r))));
    const total = screen.getByTestId("deals-total-row");
    expect(bodyRows()[0]).toHaveTextContent("+$160");
    expect(total).toHaveTextContent("+$105");
    expect(total).not.toHaveTextContent("without reserves");
  });

  it("marks a Yield Stack lot whose stablecoin lost its peg", () => {
    const lot = (over: Partial<FundPositionRow>) =>
      fundRow({ ...FUND_ROWS[0], payback_pct: null, status_code: "flat", status_en: "Stablecoin at $0.930", ...over });
    fundPage(fundOverview([lot({ asset_px: 0.93 }), lot({ symbol: "Weak", asset_px: 0.98 }), lot({ symbol: "Par", status_en: "Yield Stack lot" })]));
    const badges = bodyRows().map((r) => r.querySelector(".badge")!);
    expect(badges.map((b) => b.textContent)).toEqual(["Stablecoin at $0.93", "Stablecoin at $0.98", "Yield Stack lot"]);
    expect(badges.map((b) => b.className)).toEqual(["badge badge-danger", "badge badge-warn", "badge"]);
  });

  it("opens a fund pair under the account id the history endpoint knows", () => {
    expect(modalDeal(fundRow({ strategy_id: "spot_perp" }))).toMatchObject({ strategy_id: "spot_perp_paper", notional_usd: 10_000 });
    expect(modalDeal(fundRow({ strategy_id: "crisis_cta", category: "cta", side: "long", symbol: "BTC (CTA)" }))).toMatchObject({
      strategy_id: "autopilot",
    });
    expect(modalDeal(FUND_ROWS[2])).toBeNull();
  });

  it("sorts rows without a figure last", async () => {
    fundPage(fundOverview(FUND_ROWS));
    const user = userEvent.setup();
    const sort = screen.getByLabelText("Sort open deals");
    await user.selectOptions(sort, "pnl_desc");
    expect(bodyRows().map((r) => r.querySelector("strong")!.textContent)).toEqual(["HYPE", "ZEC", "Pendle PT-sUSDx (Ethereum)"]);
    await user.selectOptions(sort, "pnl_asc");
    expect(bodyRows().map((r) => r.querySelector("strong")!.textContent)).toEqual(["ZEC", "HYPE", "Pendle PT-sUSDx (Ethereum)"]);
  });

  it("says that an older backend only sends strategy accounts and shows no total", async () => {
    fundPage(fundOverview());
    expect(bodyRows()).toHaveLength(2);
    expect(screen.getByTestId("deals-scale-note")).toHaveTextContent("Strategy accounts, not fund scale");
    expect(screen.queryByTestId("deals-total-row")).toBeNull();
    // The count comes from the fund's own row, not from the listed accounts
    expect(screen.getByRole("button", { name: /Active Deals & Allocation \(21\)/ })).toBeInTheDocument();
    const user = userEvent.setup();
    const legend = document.querySelector<HTMLElement>(".home-alloc-legend")!;
    await user.click(within(legend).getByRole("button", { name: /Yield Stack/ }));
    expect(bodyRows()).toHaveLength(0);
    expect(screen.getByText("No open positions match the current filter.")).toBeInTheDocument();
  });
});

describe("home without data and with unlisted sleeves", () => {
  const sleeve = (name: string, pct: number) => ({ name, actual_weight_pct: pct, allocation_usd: pct * 2_500 });

  it("calls a sleeve a passive reserve only when it is one, and shows the catalog's APR", () => {
    const data = {
      autopilot: { sleeves: [sleeve("tier0_lending_reserve", 40), sleeve("xs_funding_vr_paper", 9), sleeve("cross_dex", 8)] },
      payback: {
        strategies: [{ strategy_id: "cross_dex_paper", current_net_apr_pct: 12, net_delta_pct: -3, net_carry_per_day_usd: 30, current_equity_usd: 100_000 }],
      },
    } as unknown as OverviewPayload;
    const analytics = {
      leaderboard: [{ id: "cross_dex", net_returns: { all_time: -3 }, net_apy: { all_time: null }, days_tracked: 40 }],
    } as unknown as AnalyticsPayload;
    render(en(<HomeActiveEngines data={data} analytics={analytics} onNavigate={() => undefined} />));
    const [reserve, basket, losing] = [...document.querySelectorAll(".home-engine-card")];
    expect(reserve).toHaveTextContent("Passive reserve / steady yield");
    expect(basket).not.toHaveTextContent("Passive reserve");
    expect(losing).toHaveTextContent("-3% over 40d");
    expect(losing).not.toHaveTextContent("+12%");
  });

  it("counts the fund's trades without reserve rows and with the basket books", () => {
    vi.spyOn(globalThis, "fetch").mockImplementation(async () => new Response("{}", { status: 500 }));
    const count = (data: OverviewPayload) => {
      const { unmount } = render(en(<HomeWorkspace data={data} analytics={null} proMode={false} walletSession={null} onNavigate={() => undefined} />));
      const label = screen.getByText("Active trades");
      const text = label.parentElement!.textContent;
      unmount();
      return text;
    };
    const data = fundOverview();
    expect(count(data)).toContain("21");
    const old = { ...data, payback: { ...data.payback!, strategies: [] } };
    // Fallback: two rows, one of them the Tier-0 reserve
    expect(count(old)).toMatch(/Active trades\D*1$/);
  });

  it("does not report a calm market or a clear breaker before data arrives", () => {
    vi.spyOn(globalThis, "fetch").mockImplementation(async () => new Response("{}", { status: 500 }));
    render(en(<HomeWorkspace data={null} analytics={null} proMode walletSession={null} onNavigate={() => undefined} />));
    const pulse = document.querySelector(".home-pulse-items")!;
    expect(pulse).toHaveTextContent("Market: no data");
    expect(pulse).toHaveTextContent("Circuit Breaker: —");
    expect(pulse.querySelector(".pos")).toBeNull();
  });
});

describe("status while the backend is down", () => {
  const bell = (props: Partial<Parameters<typeof NotificationCenter>[0]>) =>
    render(
      en(
        <NotificationCenter
          data={null}
          analyticsError={null}
          feBuild={null}
          shaAligned
          workerState="unknown"
          onNavigate={() => undefined}
          {...props}
        />,
      ),
    );

  it("does not say all clear without a snapshot", async () => {
    bell({});
    await userEvent.setup().click(screen.getByRole("button", { name: "Notifications (waiting for data)" }));
    expect(screen.getByRole("dialog")).toHaveTextContent("state of the circuit breaker and the worker is unknown");
    expect(screen.getByRole("dialog")).not.toHaveTextContent(/All clear|All systems normal|is online/);
  });

  it("raises a notice when the overview fails, and claims a live worker only when it is online", async () => {
    const { unmount } = bell({ overviewError: "HTTP 502" });
    await userEvent.setup().click(screen.getByRole("button", { name: "Notifications (1)" }));
    expect(screen.getByRole("dialog")).toHaveTextContent("Backend is not responding");
    unmount();
    bell({ data: { generated_at_utc: "2026-12-24 12:00 UTC" } as OverviewPayload, workerState: "external" });
    await userEvent.setup().click(screen.getByRole("button", { name: "Notifications (all clear)" }));
    expect(screen.getByRole("dialog")).toHaveTextContent("does not report its heartbeat");
    expect(screen.getByRole("dialog")).not.toHaveTextContent("worker is online");
  });

  it("marks the sidebar and the regime pill as unknown when the API answers 502", async () => {
    vi.spyOn(globalThis, "fetch").mockImplementation(async () => new Response("{}", { status: 502 }));
    render(<App />);
    await waitFor(() => expect(document.querySelector(".sidebar-status-btn")).toHaveTextContent("API is not responding"));
    expect(document.querySelector(".pill-inner-btn")).toHaveTextContent("Regime: no data");
    expect(document.body).not.toHaveTextContent(/System Online|Calm Regime/);
  });
});

describe("payback tab", () => {
  const strategy = {
    strategy_id: "autopilot",
    label_en: "Autopilot",
    label_ru: "Автопилот",
    starting_capital_usd: 250_000,
    current_equity_usd: 252_000,
    net_delta_usd: 2_000,
    net_delta_pct: 0.8,
    basis_mtm_usd: -40,
    alpha_price_pnl_usd: 2_278,
    open_positions_count: 60,
    status_code: "in_profit",
    status_en: "In profit",
    status_ru: "В плюсе",
    history: [],
    forecast_30d: [],
    forecast_90d: [],
  } as unknown as PaybackStrategyRow;
  const churn = (id: string, verdict: string) => ({
    strategy_id: id, label_en: id, label_ru: id, verdict, daily_carry_usd: 24, daily_fee_burn_usd: 13, note_en: "n", note_ru: "n",
  });

  it("names the watch and the non-carry verdicts instead of calling both a fee churn", () => {
    const payback = {
      primary_strategy_id: "autopilot",
      strategies: [strategy],
      open_positions: [],
      churn_detectors: [churn("spot_perp_paper", "watch_carry"), churn("stat_arb_paper", "non_carry_sleeve"), churn("hip3_paper", "fee_churn_warning")],
    } as unknown as PaybackPayload;
    render(en(<CapitalPaybackTab overview={null} payback={payback} />));
    expect(screen.getByText("Watch: Fees Near Carry")).toBeInTheDocument();
    expect(screen.getByText("Not a Carry Sleeve")).toBeInTheDocument();
    expect(screen.getAllByText("Fee Churn > Carry")).toHaveLength(1);
    // The price result of the baskets is part of the equity change, so the row has to show it
    expect(screen.getByText(/alpha price PnL/)).toHaveTextContent("+$2 278");
  });
});

describe("pipeline forward checkpoints", () => {
  const model = (stage: string, status = "active") =>
    ({ stage_verified: stage, status, promoted_at_utc: "2026-12-19T10:00:00Z" }) as unknown as PromotedAlphaPoolModel;

  it("counts only models that passed the live forward hold", () => {
    const models = [
      model("hl_90d_oou43_bybit85_passed"),
      model("multi_era_833d_hl_oou_passed"),
      model("forward_1d_passed"),
      model("forward_14d_passed"),
      model("forward_7d_passed", "retired"),
    ];
    expect(countVerificationStages(models)).toEqual({ oos1d: 2, oos7d: 1, oos14d: 1, backtestOnly: 2 });
    expect(["multi_era_540d_oou_passed", "hl_90d_bybit85_passed", ""].map(forwardHoldDays)).toEqual([0, 0, 0]);
    expect(buildPipelineDailyStats(models.slice(0, 3)).totals.oosPassed).toBe(1);
  });
});

describe("wallet and spread scanner", () => {
  const WALLET = "0x71C7656EC7ab88b098defB751B7401B5f6d8976F";
  const json = (body: unknown) => new Response(JSON.stringify(body), { status: 200, headers: { "Content-Type": "application/json" } });

  it("shows a section Hyperliquid did not return as unknown, not as empty", async () => {
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = String(input);
      if (url.includes("/auth/session")) {
        return json({ authenticated: true, address: WALLET, is_admin: false, admin_lock_enabled: false, available_accounts: [] });
      }
      if (url.includes("/live/account")) {
        return json({
          network: "mainnet",
          account_address: WALLET,
          degraded_sections: ["open_orders", "recent_fills"],
          summary: { total_net_worth_usd: 1_000, open_positions_count: 0, open_orders_count: null },
          positions: [], open_orders: [], spot_balances: [], vaults: [], subaccounts: [], recent_fills: [],
        });
      }
      return json({});
    });
    render(en(<LiveAccountTab viewMode="wallet" />));
    const user = userEvent.setup();
    await user.click(await screen.findByRole("button", { name: "Active Orders (—)" }));
    expect(screen.getByText(/Hyperliquid did not return this section/)).toBeInTheDocument();
    expect(screen.queryByText(/No active resting orders/)).toBeNull();
    expect(screen.getByRole("button", { name: "Trade History (—)" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Spot & HLP (0)" })).toBeInTheDocument();
  });

  it("keeps the APR filter and its label in step with the presets, and sorts from the keyboard", async () => {
    const row = (coin: string, apr: number) => ({
      coin, venue: "bybit", venue_type: "CEX", short_hl: true, direction: "Short HL / Long Bybit", spread_apr_pct: apr,
      quality_score: 80, breakeven_hours: 5, hl_vol_m: 5, venue_vol_m: 5, hl_oi_m: 1, risk_flags: [],
    });
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) =>
      json(String(input).includes("arb-spreads") ? { observed_at_utc: "x", venues_ok: [], rows: [row("AAA", 20), row("BBB", 60)] } : {}),
    );
    render(en(<LiveAccountTab viewMode="spreads" />));
    const user = userEvent.setup();
    const apr = screen.getByLabelText("Minimum spread APR") as HTMLSelectElement;
    await user.click(screen.getByRole("button", { name: /Best Clean/ }));
    expect(apr.selectedOptions[0]).toHaveTextContent("Min 15% APR");
    // The API never sends pairs below $250k a day, so the widest choice says so
    expect(within(screen.getByLabelText("Minimum 24h liquidity")).getAllByRole("option")[0]).toHaveTextContent("all from $250k");

    const header = await screen.findByRole("button", { name: "Gross Spread APR" });
    header.focus();
    await user.keyboard("{Enter}");
    expect(header.closest("th")).toHaveAttribute("aria-sort", "descending");
  });
});
