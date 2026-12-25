/** Audit 2026-12-25: one test per confirmed defect of the fund, portfolio, strategy, pipeline and Arena pages. */
import { sleeveDisplayName } from "../strategyGuides";
import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import type { ReactElement } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import App from "../App";
import { API_TIMEOUT_MS } from "../apiClient";
import { AiArenaInspector } from "../components/AiArenaInspector";
import { AiArenaWorkspace } from "../components/AiArenaWorkspace";
import { CapitalPaybackTab } from "../components/CapitalPaybackTab";
import { PaybackFanChart } from "../components/Charts";
import { FundRiskWatch, lossBudgetLeft } from "../components/FundRiskWatch";
import { HomeWorkspace } from "../components/HomeWorkspace";
import { KappaCalibrationCards } from "../components/KappaCalibrationCards";
import { LivePnlBoard } from "../components/LivePnlBoard";
import { OpenDealsSection } from "../components/OpenDealsSection";
import { PipelineGoal100Table } from "../components/PipelineGoal100Table";
import { PortfolioAbout } from "../components/PortfolioPageTables";
import { PortfolioPositionsTable } from "../components/PortfolioPositionsTable";
import { PortfoliosWorkspace } from "../components/PortfoliosWorkspace";
import { StrategiesWorkspace } from "../components/StrategiesWorkspace";
import { StrategyCatalogTable } from "../components/StrategyCatalogTable";
import { StrategyDetailModal } from "../components/StrategyDetailModal";
import { StrategyPage } from "../components/StrategyPage";
import { FETCH_TIMEOUT_MS, nySessionLabel } from "../helpers";
import { LangProvider } from "../i18n";
import { overlayPauseLabel } from "../overlayReason";
import { buildPipelineDailyStats } from "../pipelineDailyStats";
import { countVerificationStages } from "../pipelineModelLabels";
import { limitRows } from "../portfolioLimitLabels";
import { chartColors, defaultChartIds } from "../portfoliosHelpers";
import { buildCatalogRows } from "../strategyCatalog";
import { TRIAL_PROFILE_TEXT } from "../tableSorts/portfolioSorts";
import type {
  AiArenaParticipant,
  AnalyticsPayload,
  ForwardPaperCandidate,
  FundPositionRow,
  OverviewPayload,
  PaperRiskWatch,
  PaybackPayload,
  PortfolioCompareRow,
  PortfolioPosition,
  PromotedAlphaPoolModel,
} from "../types";

const json = (body: unknown, status = 200) => new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } });
const page = (el: ReactElement) => render(<LangProvider>{el}</LangProvider>);
const overview = (doc: object) => ({ generated_at_utc: "2026-12-25 16:20 UTC", ...doc }) as unknown as OverviewPayload;
const urlOf = (input: RequestInfo | URL) => (typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url);

beforeEach(() => window.localStorage.setItem("hl_desk_lang", "en"));
afterEach(() => {
  vi.useRealTimers();
  vi.restoreAllMocks();
  window.localStorage.clear();
  window.history.replaceState(null, "", "/");
});

describe("live PnL board", () => {
  const sleeve = (name: string, weight: number) => ({ name, category: "Carry", target_weight_pct: weight, actual_weight_pct: weight, drift_pct: 0, allocation_usd: weight * 2_500, tick_pnl_usd: 0 });
  const data = overview({
    autopilot: {
      starting_capital_usd: 250_000,
      net_equity_usd: 249_055,
      sleeves: [sleeve("cex_dex_paper", 21), sleeve("xs_session_vol_paper", 10), sleeve("tier0_lending_reserve", 12)],
      risk_telemetry: { portable_alpha: { enabled: false, active: false, reason: "disabled" } },
    },
  });
  const attribution = { "24h": 102, "7d": -1286 } as Record<string, number>;
  const closed = (win: string) => ({
    window: win,
    summary_by_strategy: {},
    trades: [{ strategy_id: "cex_dex_paper", symbol: win === "24h" ? "DAYCOIN" : "WEEKCOIN", net_pnl_usd: win === "24h" ? 40 : -900, hold_hours: 5 }],
  });
  // US-Session on production, 2026-12-25: $4 066 shown, -$45 of it open, $4 111 booked by partial closes.
  const open = {
    window: "itd",
    trades: [
      { strategy_id: "xs_session_vol_paper", symbol: "ZEC", net_pnl_usd: 1444, partial_realized_pnl_usd: 1365 },
      { strategy_id: "xs_session_vol_paper", symbol: "SOL", net_pnl_usd: 2622, partial_realized_pnl_usd: 2746 },
    ],
  };
  function serve(week: () => Promise<Response>) {
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = urlOf(input);
      if (url.includes("status=open")) return json(open);
      const win = /window=(\w+)/.exec(url)?.[1] ?? "";
      if (win === "7d") return week();
      return json(url.includes("attribution") ? { window: win, window_pnl_usd: attribution[win], master_net_pnl_itd_usd: -945, sleeves: [] } : closed(win));
    });
  }

  it("counts only the open part of a trimmed position as mark-to-market and shows the booked part apart", async () => {
    serve(async () => json({}, 504));
    page(<LivePnlBoard data={data} proMode />);
    const strip = await screen.findByTestId("live-pnl-strip");
    await waitFor(() => expect(strip).toHaveTextContent("2 (-$45)"));
    expect(strip).toHaveTextContent("Partial closes: +$4 111");
    expect(strip).not.toHaveTextContent("$4 066");
    const row = within(screen.getByTestId("live-pnl-table")).getByText("Cross-Sectional US-Session + Volume Surge").closest("tr");
    expect(row).toHaveTextContent("2-$45trimmed +$4 111");
    // The overlay is switched off in the fund's policy, not paused by an event
    expect(strip).toHaveTextContent("Portable Alpha OverlayOff");
  });

  it("never shows figures of the previous window under the new one, while loading or after an error", async () => {
    let fail = () => {};
    const gate = new Promise<void>((resolve) => { fail = resolve; });
    serve(() => gate.then(() => json({}, 504)));
    const user = userEvent.setup();
    page(<LivePnlBoard data={data} proMode />);
    const strip = await screen.findByTestId("live-pnl-strip");
    await waitFor(() => expect(strip).toHaveTextContent("+$102"));
    expect(screen.getByTestId("live-pnl-insights")).toHaveTextContent("DAYCOIN");

    await user.click(screen.getByTestId("pnl-win-7d"));
    for (const stage of ["loading", "failed"]) {
      if (stage === "failed") {
        await act(async () => fail());
        await screen.findByTestId("pnl-refresh-stale");
      }
      expect(strip).toHaveTextContent("Autopilot P&L (7d)—");
      expect(strip).toHaveTextContent("Closed Trades (7d)—");
      expect(strip).not.toHaveTextContent("+$102");
      expect(strip).toHaveTextContent("ITD -$945"); // does not depend on the window
      expect(screen.queryByText(/DAYCOIN/)).toBeNull();
    }
  });

  it("sorts names in the direction the arrow shows and keeps rows without a figure last", async () => {
    serve(async () => json({}, 504));
    const user = userEvent.setup();
    page(<LivePnlBoard data={data} proMode />);
    const table = await screen.findByTestId("live-pnl-table");
    await waitFor(() => expect(table).toHaveTextContent("+$40"));
    const names = () => [...table.querySelectorAll("tbody .pnl-strat-name strong")].map((n) => n.textContent ?? "");
    await user.click(within(table).getByRole("button", { name: /Strategy \/ Sleeve/ }));
    expect(within(table).getByRole("columnheader", { name: /Strategy/ })).toHaveAttribute("aria-sort", "ascending");
    expect(names()).toEqual([...names()].sort((a, b) => a.localeCompare(b, "en")));
    const winrate = within(table).getByRole("button", { name: /Winrate/ });
    for (let i = 0; i < 2; i += 1) {
      await user.click(winrate);
      expect(names()[0]).toContain("CEX × DEX"); // the only strategy with closed trades
    }
  });
});

describe("intraday loss allowance", () => {
  // Production, 2026-12-25 16:21 UTC: a flat day $2 351 under the all-time peak; the daily limit is $996.
  const stamp = Date.parse("2026-12-25T16:21:00Z");
  const watch: PaperRiskWatch = {
    base_tick_ms: stamp - 60_000,
    ts_ms: stamp,
    budget: { day_utc: Math.floor(stamp / 86_400_000), daily_pnl_usd: 15.4, drawdown_pct: 0.94, opening_net_usd: 249_085, peak_net_usd: 251_451.92, mode: "normal" },
    estimated_net_usd: 249_100.7,
    next_loss_buffer_usd: 1011.58,
    urgent: false,
    quotes_received: 34,
    quotes_required: 34,
  };

  it("is full on a day without a loss, however far the all-time peak is", () => {
    expect(lossBudgetLeft(watch)).toBe(1);
    expect(lossBudgetLeft({ ...watch, next_loss_allowance_usd: 996.34 })).toBe(1);
    // An opening at $248 400 used to turn on "Near the limit" with nothing lost
    const lower = { ...watch, estimated_net_usd: 248_400, next_loss_buffer_usd: 993.6, budget: { ...watch.budget, opening_net_usd: 248_400, daily_pnl_usd: 0 } };
    vi.useFakeTimers();
    vi.setSystemTime(stamp);
    page(<FundRiskWatch fund={{ last_tick_ms: watch.base_tick_ms }} watch={lower} sleeveName={(s) => s} />);
    expect(screen.getByRole("meter")).toHaveAttribute("aria-valuenow", "100");
    expect(screen.getByTestId("fund-risk-watch")).toHaveTextContent("Safe");
  });

  it("is measured against the drawdown limit when that one is closer", () => {
    // $534 left of the $6 286 drawdown limit on a flat day: the day's own loss says nothing about it
    expect(lossBudgetLeft({ ...watch, estimated_net_usd: 245_700, next_loss_buffer_usd: 534.4, next_loss_allowance_usd: 6286.3, budget: { ...watch.budget, opening_net_usd: 245_700 } })).toBeCloseTo(0.085, 3);
  });
});

describe("portfolio page", () => {
  const detail = {
    id: "autopilot", portfolio_id: "autopilot", is_primary: true, spec: { name: "Fund", allocator: "x", description: "Live paper fund", enabled: true, capital_usd: null, limits: {} },
    row: { id: "autopilot", name: "Fund", group: "fund", status: "running", positions: [], positions_count: 0, last_update_ms: Date.now() },
    state: { sleeves: [
      { name: "hyperevm_yield_stack", target_weight_pct: 40, actual_weight_pct: 40, drift_pct: 0, allocation_usd: 99_664 },
      { name: "cex_dex_paper", target_weight_pct: 21, actual_weight_pct: 21, drift_pct: 0, allocation_usd: 52_723 },
    ] },
    risk_watch: null, ticks: [], rebalances: [],
  };

  it("opens a reserve's own page, since the API has no card for it", async () => {
    const calls: string[] = [];
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = urlOf(input);
      calls.push(url);
      if (url.includes("/api/v1/portfolios/autopilot")) return json(detail);
      if (url.includes("/api/v1/overview")) return json({ generated_at_utc: "2026-12-25 16:20 UTC" });
      return json({ detail: "not found" }, 404);
    });
    window.history.replaceState(null, "", "/portfolio/autopilot");
    render(<App />);
    const weights = await screen.findByTestId("portfolio-weights", {}, { timeout: 5_000 });
    await userEvent.setup().click(within(weights).getByRole("button", { name: /Yield Stack/ }));
    expect(window.location.pathname).toBe("/strategies/hyperevm_yield_stack");
    expect(screen.queryByRole("dialog")).toBeNull();
    expect(calls.some((u) => u.includes("/api/v1/strategies/hyperevm_yield_stack"))).toBe(false);
  });

  it("names sleeves in the positions table and describes the live fund in Russian", () => {
    window.localStorage.setItem("hl_desk_lang", "ru");
    const row = (label: string) => ({ label, side: null, notional_usd: 100, pnl_usd: null }) as unknown as PortfolioPosition;
    const { unmount } = page(<PortfolioPositionsTable rows={[row("hyperevm_yield_stack"), row("SOL")]} />);
    expect(screen.getByText(sleeveDisplayName("hyperevm_yield_stack", "ru"))).toBeInTheDocument();
    expect(screen.getByText("SOL")).toBeInTheDocument();
    expect(screen.queryByText("hyperevm_yield_stack")).toBeNull();
    unmount();
    page(<><PortfolioAbout description="Live paper fund" isPrimary /><PortfolioAbout description="V5 study" /></>);
    expect(screen.queryByText("Live paper fund")).toBeNull();
    expect(screen.getByText(/распределяет деньги между независимыми/)).toBeInTheDocument();
    expect(screen.getByText("V5 study")).toBeInTheDocument();
  });

  it("calls a limit of 0 switched off only where the backend does", () => {
    const rows = limitRows({ coin_risk_cap: 0, net_delta_cap: 0, portable_alpha_overlay_cap: 0, coin_cap: 0.035 }, "ru", (_en, ru) => ru);
    expect(Object.fromEntries(rows.map((r) => [r.key, r.value]))).toEqual({
      coin_risk_cap: "выключен", net_delta_cap: "выключен", portable_alpha_overlay_cap: "0%", coin_cap: "3.5%",
    });
  });
});

describe("one sort order at a time", () => {
  const deal = (symbol: string, notional_usd: number, net_pnl_usd: number) =>
    ({ strategy_id: "cex_dex_paper", strategy_label_en: "CEX", strategy_label_ru: "CEX", symbol, direction: symbol, notional_usd, net_pnl_usd, category: "leg", fund_scale: 1, side: null, status_en: "Open", status_ru: "Открыта" }) as unknown as FundPositionRow;

  it("lets the sort list and Reset replace a clicked column of the open deals", async () => {
    const user = userEvent.setup();
    page(
      <OpenDealsSection data={overview({})} deals={{ rows: [deal("SOL", 100, 5), deal("AAVE", 300, -7), deal("BTC", 200, 0)], inFundDollars: true, dealCount: 3 }}
        simpleFund={false} stratFilter="all" onStratFilterChange={() => {}} onNavigateRadar={() => {}} onNavigateStrategies={() => {}} />,
    );
    const symbols = () => [...document.querySelectorAll("tbody td.mono strong")].map((n) => n.textContent);
    const list = screen.getByRole("combobox", { name: "Sort open deals" });
    expect(document.querySelector("tbody")).toHaveTextContent("+$5"); // a profit carries its plus
    const asset = screen.getAllByRole("columnheader")[0].querySelector("button") as HTMLElement;
    await user.click(asset);
    expect(symbols()).toEqual(["AAVE", "BTC", "SOL"]);
    expect(list).toHaveDisplayValue("Sort: By column");
    await user.selectOptions(list, "notional_desc");
    expect(symbols()).toEqual(["AAVE", "BTC", "SOL"].sort((a, b) => ({ AAVE: 300, BTC: 200, SOL: 100 })[b]! - ({ AAVE: 300, BTC: 200, SOL: 100 })[a]!));
    await user.selectOptions(list, "pnl_desc");
    expect(symbols()).toEqual(["SOL", "BTC", "AAVE"]);
    await user.click(asset);
    await user.click(screen.getByRole("button", { name: "Reset" }));
    expect(symbols()).toEqual(["SOL", "AAVE", "BTC"]);
    expect(list).toHaveDisplayValue("Sort: Default");
  });

  it("lets a preset of the Goal-100 table replace a clicked column", async () => {
    const candidate = (candidate_id: string, rank: number, net_return_pct: number) =>
      ({ candidate_id, label_en: candidate_id, label_ru: candidate_id, group: "goal_100", rank, status: "tracking", net_return_pct, active_positions: 1 }) as unknown as ForwardPaperCandidate;
    const user = userEvent.setup();
    page(<PipelineGoal100Table candidates={[candidate("BRAVO", 1, 1), candidate("ALPHA", 2, -2), candidate("CHARLIE", 3, 9)]} currentPhase={null} />);
    const order = () => [...document.querySelectorAll("tbody tr")].map((r) => /ALPHA|BRAVO|CHARLIE/.exec(r.textContent ?? "")?.[0]);
    const header = within(screen.getAllByRole("columnheader")[1]).getByRole("button");
    const top = screen.getByRole("button", { name: "Top Net %" });
    await user.click(header);
    expect(order()).toEqual(["ALPHA", "BRAVO", "CHARLIE"]);
    await user.click(top);
    expect(order()).toEqual(["CHARLIE", "BRAVO", "ALPHA"]);
    expect(top).toHaveClass("tab-active");
    await user.click(header);
    expect(top).not.toHaveClass("tab-active");
    await user.click(screen.getByRole("button", { name: /^All \(3\)/ }));
    expect(order()).toEqual(["BRAVO", "ALPHA", "CHARLIE"]);
    await user.click(header);
    await user.selectOptions(screen.getByRole("combobox", { name: "Sort strategies" }), "net");
    expect(order()).toEqual(["CHARLIE", "BRAVO", "ALPHA"]);
  });
});

describe("strategy catalog", () => {
  const lb = (id: string, equity_usd: number, all_time: number) => ({ id, name: id, is_benchmark: false, is_experimental: false, equity_usd, net_returns: { all_time }, net_apy: { all_time: null } });
  const payback = (strategy_id: string, over: object) => ({ strategy_id, label_en: strategy_id, label_ru: strategy_id, status_code: "in_profit", open_positions_count: 0, history: [], ...over });
  const data = overview({
    autopilot: {
      sleeves: [
        { name: "cex_dex_paper", actual_weight_pct: 21.16, target_weight_pct: 21, drift_pct: 0, allocation_usd: 52_723, tick_pnl_usd: 0 },
        { name: "crisis_cta", actual_weight_pct: 0, target_weight_pct: 0, drift_pct: 0, allocation_usd: 0, tick_pnl_usd: 0 },
      ],
      cta_state: { positions_qty: {}, assets: { BTC: { weight: -0.2 }, ETH: { weight: 0.1 } } },
    },
    xs_session_vol_paper: { positions: { ZEC: {}, SOL: {} } },
    boros_paper: { positions: { a: {}, b: {}, c: {} } },
    payback: {
      primary_strategy_id: "autopilot",
      strategies: [
        payback("autopilot", { starting_capital_usd: 250_000, current_equity_usd: 249_055, observed_net_apr_pct: -4.92, current_net_apr_pct: -3.79, net_carry_per_day_usd: -25.83, is_experimental: false }),
        payback("cex_dex_paper", { current_equity_usd: 101_231, net_carry_per_day_usd: -6, is_experimental: false }),
        payback("testnet_alo_live", { is_live: true, is_experimental: true, starting_capital_usd: 649, current_equity_usd: 586.71, net_delta_usd: -62.29, net_delta_pct: -9.5977, status_code: "churn_exceeds_carry" }),
      ],
    },
  });
  const analytics = { leaderboard: [lb("autopilot", 249_109, -0.38), lb("xs_session_vol_paper", 49_940, -0.18), lb("boros_paper", 25_031, 0.05), lb("xsec_alpha_paper", 45_663, -8.73), lb("testnet_alo_live", 586.71, -5.42)], curves: {} } as unknown as AnalyticsPayload;
  const rows = () => Object.fromEntries(buildCatalogRows(data, analytics).map((r) => [r.id, r]));

  it("counts what a book holds: no positions in an empty CTA sleeve, no 'in cash' with open ones", () => {
    const r = rows();
    expect(r.crisis_cta.openPositionsCount).toBe(0);
    expect([r.xs_session_vol_paper, r.boros_paper].map((b) => [b.openPositionsCount, b.statusRu])).toEqual([[2, "Активна"], [3, "Активна"]]);
    expect(r.xsec_alpha_paper.statusRu).toBe("В кэше");
  });

  it("takes the Testnet result in % from the same start as its dollars", () => {
    const tn = rows().testnet_alo_live;
    expect(tn.netReturnPct).toBeCloseTo(-9.5977, 6);
    expect(tn.displayAprPct).toBeCloseTo(-9.5977, 6);
    expect(tn.netReturnPct! / 100).toBeCloseTo(tn.netDeltaUsd! / tn.startingCapitalUsd!, 4);
  });

  it("scales a book's daily pace to the fund's share on the strategy page, as Home does", async () => {
    vi.spyOn(globalThis, "fetch").mockImplementation(() => new Promise(() => {}));
    page(<StrategyPage strategyId="cex_dex_paper" data={data} analytics={analytics} onBack={() => {}} />);
    // -$6 a day on $101 231; the fund holds $52 723 of it
    expect(screen.getByText("Allocated capital").closest("dl")).toHaveTextContent("Expected per day-$3");
  });

  const table = (d: OverviewPayload | null, a: AnalyticsPayload | null, proMode: boolean) =>
    page(<StrategyCatalogTable data={d} analytics={a} proMode={proMode} liveTnEquityUsd={null} onOpenModal={() => {}} onOpenGuide={() => {}} />);

  it("puts the forecast in % next to the same forecast in $ on the pace card, and 0% without decimals", () => {
    table(data, analytics, true);
    const card = screen.getByText("Blended Yield Pace").closest(".sc-kpi-card");
    expect(card).toHaveTextContent("-3.8% APR");
    expect(card).toHaveTextContent("-$26/d");
    expect(card).not.toHaveTextContent("-4.9%");
  });

  it("shows the empty Testnet row with a clean 0%", () => {
    table(null, null, false);
    expect(screen.getByTestId("catalog-row-testnet_alo_fallback")).toHaveTextContent("0%");
    expect(screen.queryByText("0.0%")).toBeNull();
  });
});

describe("lab", () => {
  it("names the reason a calibration was refused and calls a sample small by its trades", () => {
    const cal = (coin: string, trades_count: number, reason: string | null) => ({ coin, trades_count, r2_fit: 1, kappa_per_bp: 1, depth_curve: [], calibration_ok: reason === null, calibration_reject_reason: reason }) as never;
    page(<KappaCalibrationCards calibration={{
      a: cal("xyz:ANT", 372, "compressed_book_spread:0.641bps<1.10bps;adverse_exceeds_book_spread:2.90bps>0.64bps"),
      b: cal("io:DRAM", 2, null),
      c: cal("xyz:NVDA", 43, "brand_new_reason:1<2"),
    }} />);
    const ant = screen.getByTestId("kappa-xyz:ANT");
    expect(ant).toHaveTextContent("Rejected: book spread too narrow, adverse move exceeds the spread");
    expect(ant).not.toHaveTextContent("Low sample");
    expect(screen.getByTestId("kappa-io:DRAM")).toHaveTextContent("Low sample: 2");
    expect(screen.getByTestId("kappa-io:DRAM")).not.toHaveTextContent("Rejected");
    expect(screen.getByTestId("kappa-xyz:NVDA")).toHaveTextContent("Rejected: brand new reason");
  });

  it("shows the return of the alpha pool account", () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValue(json({}, 404));
    const data = overview({ promoted_alpha_pool_paper: { equity_usd: 49_646.04 }, promoted_alpha_pool_summary: { sleeve_total_return_pct: -0.7079, models: [], internal_netting_pct: 0 } });
    page(<StrategiesWorkspace data={data} analytics={null} analyticsError={null} proMode section="lab" activeSubView="lab" />);
    expect(screen.getByTestId("promoted-alpha-pool-panel")).toHaveTextContent("$49 646 (-0.71%)");
  });
});

describe("comparison chart", () => {
  const curve = { dates: ["2026-12-24", "2026-12-25"], return_pct: [0, 1] };
  const row = (id: string, group: string, return_pct: number, fund_weight_pct: number | null = null) =>
    ({ id, name: id, group, status: "running", return_pct, fund_weight_pct, curve }) as unknown as PortfolioCompareRow;
  const rows = [
    row("autopilot", "fund", -0.38),
    ...["spot_perp", "cross_dex", "stat_arb_paper"].map((id) => row(id, "book", 0.2, 0)),
    row("cex_dex_paper", "book", 0.9, 21.16),
    row("micro_alpha_paper", "book", 0.6, 10.56),
    ...["b1", "b2", "b3", "b4", "b5", "b6"].map((id) => row(id, "sandbox", 0)),
    row("xs_funding_vr_paper", "book", 5.9, 7.85), // the 13th row: its own colour is the fund's
    row("xs_clv_pressure_paper", "book", 1.8, 4.11),
    row("crisis_cta", "fund_sleeve", -6, 0),
    ...Array.from({ length: 40 }, (_, i) => row(`pf_${i}`, "fund", i / 100)),
  ];

  it("starts with six readable lines of different colours", () => {
    const ids = defaultChartIds(rows);
    expect(ids).toEqual(["autopilot", "pf_39", "pf_38", "cex_dex_paper", "micro_alpha_paper", "xs_funding_vr_paper"]);
    const colors = chartColors(rows, ids);
    expect(new Set(ids.map((id) => colors.get(id))).size).toBe(6);
  });

  it("draws those lines and no others when the page opens", async () => {
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) =>
      urlOf(input).endsWith("/api/v1/portfolios")
        ? json({ generated_at_utc: "2026-12-25 16:20 UTC", summary: {}, portfolios: rows.map((r) => ({ ...r, positions: [] })), benchmarks: [], trial: null })
        : json({}, 404));
    page(<PortfoliosWorkspace />);
    const chart = await screen.findByRole("img", { name: "Portfolio equity curves" });
    expect(chart.querySelectorAll("polyline")).toHaveLength(6);
  });
});

describe("pipeline exam", () => {
  const model = (over: object) => ({ stage_verified: "multi_era_833d_hl_oou_passed", status: "active", promoted_at_utc: "2026-12-19T10:00:00Z", live_hours: 0, live_total_return_pct: 0, live_max_dd_pct: 0, ...over }) as unknown as PromotedAlphaPoolModel;

  it("counts a model admitted on a backtest once its live hours pass the 1-day exam", () => {
    const models = [
      model({ live_hours: 134, live_total_return_pct: 1.2, live_max_dd_pct: -0.8 }), // passed
      model({ live_hours: 167, live_total_return_pct: -2.96, live_max_dd_pct: -3.69 }), // lost too much
      model({ live_hours: 167, live_total_return_pct: -1, live_max_dd_pct: -4.4 }), // too deep a drawdown
      model({ live_hours: 12, live_total_return_pct: 1 }), // too early
    ];
    expect(countVerificationStages(models)).toEqual({ oos1d: 1, oos7d: 0, oos14d: 0, backtestOnly: 3 });
    expect(buildPipelineDailyStats(models).totals.oosPassed).toBe(1);
  });
});

describe("AI Arena", () => {
  it("says that the server did not answer instead of an empty page", async () => {
    vi.useFakeTimers();
    vi.spyOn(globalThis, "fetch").mockImplementation(
      (_input, init) => new Promise((_resolve, reject) => {
        init?.signal?.addEventListener("abort", () => reject(new DOMException("The operation was aborted.", "AbortError")));
      }),
    );
    page(<AiArenaWorkspace />);
    await act(async () => { await vi.advanceTimersByTimeAsync(FETCH_TIMEOUT_MS + 10); });
    expect(screen.getByRole("alert")).toHaveTextContent("Failed to load AI Arena: the server did not answer in time");
    expect(screen.queryByText("Loading AI Arena…")).toBeNull();
  });

  it("wraps long reason codes, so that the page keeps its width on a phone", () => {
    const flag = "hyperevm_yield_stack_no_realized_track_record_apr_is_model_expected_only";
    const decision = { action: "HOLD", fallback_reason: null, safety_passed: true, risk_flags: [flag], stages: [], weights: {}, confidence: null, expected_net_gain_bps_7d: null, estimated_rebalance_cost_bps: null };
    page(<AiArenaInspector participant={{ id: "g", arm: "G", name: "GPT", allocator: "ai_decision", latest_decision: decision } as unknown as AiArenaParticipant} />);
    expect(screen.getByText(flag)).toHaveClass("badge-wrap");
  });
});

describe("small texts and formats", () => {
  it("does not call every reserve HLP in the payback table", () => {
    // The fund on production: $233 106 in Yield Stack and Tier-0, nothing in HLP
    const fund = { strategy_id: "autopilot", label_en: "Autopilot", label_ru: "Автопилот", starting_capital_usd: 250_000, current_equity_usd: 249_055, net_delta_usd: -945, net_delta_pct: -0.38, open_positions_count: 48, reserve_notional_usd: 233_106, status_code: "recovering", status_en: "Recovering", status_ru: "Окупается", history: [], forecast_30d: [], forecast_90d: [] };
    page(<CapitalPaybackTab overview={null} payback={{ primary_strategy_id: "autopilot", strategies: [fund], open_positions: [], churn_detectors: [] } as unknown as PaybackPayload} />);
    expect(screen.getByText(/48 open pos/)).toHaveTextContent("48 open pos · Reserve $233 106");
  });

  it("writes the first point of the payback chart without a sign on zero", () => {
    page(
      <PaybackFanChart
        startingCapitalUsd={250_000}
        history={[{ date: "2026-11-26", equity_usd: 250_000 }, { date: "2026-12-25", equity_usd: 249_055 }]}
        forecast={[{ day_offset: 0, date: "2026-12-25", current_pace_usd: 249_055, target_mode_usd: 249_055, conservative_usd: 249_055 }, { day_offset: 90, date: "2027-03-25", current_pace_usd: 250_000, target_mode_usd: 255_000, conservative_usd: 249_500 }]}
        etaDays={null}
        etaTargetDays={null}
        etaDateUtc={null}
      />,
    );
    const svg = screen.getByRole("img", { name: /forecast fan chart/i });
    vi.spyOn(svg, "getBoundingClientRect").mockReturnValue({ left: 0, top: 0, width: 800, height: 220, right: 800, bottom: 220, x: 0, y: 0, toJSON: () => ({}) });
    fireEvent.mouseMove(svg, { clientX: 1, clientY: 100 });
    expect(screen.getByTestId("fan-hover-readout")).toHaveTextContent("$250 000 ($0)");
  });

  it("says in words what the US stock session is, and a holiday from a weekend", () => {
    expect(nySessionLabel("US_WEEKEND", "2026-12-25 16:43 UTC", "ru")).toBe("закрыта, праздник"); // Christmas, a Friday
    expect(nySessionLabel("US_WEEKEND", "2026-12-26 16:43 UTC", "ru")).toBe("закрыта, выходные");
    expect(nySessionLabel("US_WEEKEND", "2026-12-19 02:00 UTC", "ru")).toBe("закрыта, выходные"); // Friday 21:00 in New York
    expect(nySessionLabel("NY_REGULAR", "2026-12-24 16:43 UTC", "en")).toBe("regular session");
    expect(nySessionLabel("NEW_CODE", null, "ru")).toBe("NEW_CODE");
    // A snapshot from Sunday 20:50 in New York, read after the reopening at 21:00, is still about the weekend
    expect(nySessionLabel("US_WEEKEND", Date.parse("2026-12-21T01:50:00Z"), "en")).toBe("closed for the weekend");
    expect(overlayPauseLabel("disabled", "ru")).toBe("Выключен");
    expect(overlayPauseLabel("vol_cap_halted", "ru")).toBe("Пауза · лимит волатильности");
    expect(TRIAL_PROFILE_TEXT.N.ru).toMatch(/риск/);
  });

  it("reads the session on Home at the time it was recorded, not at the time of the answer", () => {
    // Recorded on Sunday 20:50 in New York, shown 15 minutes later, after the reopening at 21:00
    const data = overview({ generated_at_utc: "2026-12-21 02:05 UTC", frontier_history: { observed_at_utc: "2026-12-21 01:50 UTC", ny_session: "US_WEEKEND", hlp_apr_pct: 7.9 } });
    page(<HomeWorkspace data={data} analytics={null} proMode walletSession={null} onNavigate={() => {}} />);
    expect(document.querySelector(".home-pulse-items")).toHaveTextContent("US stocks: closed for the weekend");
  });

  it("gives up on a hanging request instead of loading forever", async () => {
    const limit = new AbortController();
    const timeout = vi.spyOn(AbortSignal, "timeout").mockReturnValue(limit.signal);
    vi.spyOn(globalThis, "fetch").mockImplementation(
      (_input, init) => new Promise((_resolve, reject) => init?.signal?.addEventListener("abort", () => reject(init.signal?.reason))),
    );
    page(<StrategyDetailModal strategyId="cex_dex_paper" onClose={() => {}} />);
    expect(screen.getByText("Loading…")).toBeInTheDocument();
    expect(timeout).toHaveBeenCalledWith(API_TIMEOUT_MS);
    await act(async () => limit.abort(new DOMException("signal timed out", "TimeoutError")));
    expect(screen.getByText(/signal timed out/)).toBeInTheDocument();
    expect(screen.queryByText("Loading…")).toBeNull();
  });
});
