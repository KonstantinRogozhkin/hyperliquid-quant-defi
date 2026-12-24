import { fireEvent, render, screen, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { AiArenaBoard } from "../components/AiArenaBoard";
import { AiArenaInspector } from "../components/AiArenaInspector";
import { AiArenaWorkspace } from "../components/AiArenaWorkspace";
import { AutopilotTrialBoard } from "../components/AutopilotTrialBoard";
import { DailyPnlBars } from "../components/DailyPnlBars";
import { FundCapitalAnatomy } from "../components/FundCapitalAnatomy";
import { OpenDealsSection } from "../components/OpenDealsSection";
import { PortfolioPositionsTable } from "../components/PortfolioPositionsTable";
import { PortfoliosWorkspace } from "../components/PortfoliosWorkspace";
import { SystemWorkspace } from "../components/SystemWorkspace";
import { ApiEndpointsTable, DepthClipsTable, ModalPositionsTable } from "../components/OpsTables";
import { PaybackBorosLocksTable, PaybackClosedDealsTable } from "../components/CapitalPaybackTables";
import { LangProvider } from "../i18n";
import { compareSortValues, sortRowsBySpec } from "../tableSort";
import type {
  AiArenaParticipant,
  AiArenaPayload,
  AutopilotTrial,
  OverviewPayload,
  PortfolioComparePayload,
  PortfolioCompareRow,
  PortfolioPosition,
} from "../types";

const DATES = ["2026-12-01", "2026-12-02", "2026-12-03"];

function makePortfolio(partial: Partial<PortfolioCompareRow> & Pick<PortfolioCompareRow, "id" | "name">): PortfolioCompareRow {
  return {
    category: "carry",
    group: "book",
    mode: "paper",
    is_experimental: false,
    status: "running",
    last_update_ms: Date.now() - 60_000,
    equity_usd: 10_000,
    starting_capital_usd: 10_000,
    pnl_usd: 100,
    return_pct: 1,
    return_gross_pct: 1,
    return_7d_pct: 0.5,
    apy_pct: 12,
    excess_vs_tier0_pct: 0.8,
    sharpe: 1.5,
    sortino: 2.0,
    max_drawdown_pct: 0.5,
    current_drawdown_pct: 0.1,
    positive_days_pct: 60,
    days_tracked: 3,
    fund_weight_pct: null,
    positions_count: 1,
    gross_exposure_usd: 5_000,
    net_exposure_usd: 0,
    open_pnl_usd: 10,
    positions: [],
    positions_truncated: false,
    curve: { dates: DATES, return_pct: [0, 0.5, 1] },
    ...partial,
  };
}

const ARENA_PARTICIPANTS: AiArenaParticipant[] = [
  {
    id: "arm_a",
    row_id: "pf_a",
    arm: "A",
    name: "Fixed V2",
    allocator: "fixed",
    strategy_kind: "fixed",
    model_label: "Formula",
    is_baseline: true,
    status: "running",
    apy_pct: 10,
    return_pct: 0.4,
    excess_vs_tier0_pct: 0.2,
    excess_usd: 500,
    delta_vs_baseline_usd: 0,
    delta_ci95_usd: null,
    sharpe: 1.5,
    max_drawdown_pct: 0.4,
    double_cost_excess_usd: 450,
    hold_rate_pct: 100,
    decisions_count: 0,
    fallbacks: 0,
    safety_violations: 0,
    api_cost_usd: 0,
    promotion_ready: false,
    promotion_days: 10,
    latest_decision: null,
    recent_decisions: [],
  },
  {
    id: "arm_b",
    row_id: "pf_b",
    arm: "B",
    name: "Council 6h",
    allocator: "ai_decision",
    strategy_kind: "council_3stage",
    model_label: "GPT → Gemini",
    is_baseline: false,
    status: "running",
    apy_pct: 25,
    return_pct: 1.2,
    excess_vs_tier0_pct: 1.0,
    excess_usd: 1500,
    delta_vs_baseline_usd: 1000,
    delta_ci95_usd: null,
    sharpe: 3.1,
    max_drawdown_pct: 0.1,
    double_cost_excess_usd: 1400,
    hold_rate_pct: 50,
    decisions_count: 8,
    fallbacks: 0,
    safety_violations: 0,
    api_cost_usd: 1.2,
    promotion_ready: true,
    promotion_days: 30,
    latest_decision: null,
    recent_decisions: [
      {
        generated_at_ms: 1766000000000,
        action: "HOLD",
        models: ["gemini"],
        safety_passed: true,
        fallback_reason: null,
        expected_net_gain_bps_7d: 2,
        estimated_rebalance_cost_bps: 1,
        tool_calls_total: 1,
        total_tokens: 1000,
        total_latency_ms: 500,
        total_cost_usd: 0.01,
        rationale_summary: "Hold",
      },
      {
        generated_at_ms: 1766100000000,
        action: "REBALANCE",
        models: ["gpt"],
        safety_passed: true,
        fallback_reason: null,
        expected_net_gain_bps_7d: 18,
        estimated_rebalance_cost_bps: 3,
        tool_calls_total: 5,
        total_tokens: 9000,
        total_latency_ms: 1200,
        total_cost_usd: 0.08,
        rationale_summary: "Rebalance",
      },
    ],
  },
];

const ARENA_PAYLOAD: AiArenaPayload = {
  cohort: "ai_arena",
  status: "collecting",
  days: 10,
  review_days: 30,
  baseline_arm: "A",
  leader_id: "arm_b",
  total_api_cost_usd: 1.2,
  episodes_recorded: 10,
  participants: ARENA_PARTICIPANTS,
};

const COMPARE_PAYLOAD: PortfolioComparePayload = {
  generated_at_utc: "2026-12-24 12:00 UTC",
  stale_after_hours: 26,
  summary: { portfolios: 4, running: 4, open_positions: 0, best_id: "book_b" },
  portfolios: [
    makePortfolio({
      id: "autopilot",
      name: "Live Fund",
      group: "fund",
      days_tracked: 42,
      return_pct: 1.2,
      promotion: null,
    }),
    makePortfolio({
      id: "pf_alt",
      name: "Alt Profile",
      group: "fund",
      days_tracked: 15,
      return_pct: 2.4,
      promotion: { baseline: "autopilot", days: 15, min_days: 30, first_day: null, last_day: null, ready: false } as PortfolioCompareRow["promotion"],
    }),
    makePortfolio({ id: "book_a", name: "Book A", days_tracked: 7, return_pct: 3.1 }),
    makePortfolio({ id: "book_b", name: "Book B", days_tracked: 29, return_pct: 5.5 }),
  ],
  benchmarks: [],
  trial: null,
  gaps: [],
  ai_arena: ARENA_PAYLOAD,
};

describe("tableSort engine", () => {
  it("always sorts null, undefined, NaN, and empty strings to the bottom", () => {
    expect(compareSortValues(null, 1, "asc")).toBeGreaterThan(0);
    expect(compareSortValues(null, 1, "desc")).toBeGreaterThan(0);
    expect(compareSortValues(Number.NaN, 1, "asc")).toBeGreaterThan(0);
    expect(compareSortValues("   ", "abc", "asc")).toBeGreaterThan(0);
    expect(compareSortValues("abc", "", "desc")).toBeLessThan(0);
    expect(compareSortValues(true, false, "asc")).toBeLessThan(0);
  });

  it("sorts stably with tie-breaker and preserves order when sort is null", () => {
    const items = [
      { id: "a", score: 10, tie: 1 },
      { id: "b", score: 10, tie: 5 },
      { id: "c", score: 20, tie: 0 },
    ];
    const spec = { score: { value: (x: (typeof items)[0]) => x.score, tie: (x: (typeof items)[0]) => x.tie } };
    expect(sortRowsBySpec(items, null, spec, "en").map((x) => x.id)).toEqual(["a", "b", "c"]);
    expect(sortRowsBySpec(items, { key: "score", dir: "desc" }, spec, "en").map((x) => x.id)).toEqual(["c", "b", "a"]);
  });
});

describe("AI Arena sorting (/ai-arena)", () => {
  beforeEach(() => {
    window.localStorage.setItem("hl_desk_lang", "en");
    vi.spyOn(globalThis, "fetch").mockImplementation(async () =>
      new Response(JSON.stringify(COMPARE_PAYLOAD), { status: 200, headers: { "Content-Type": "application/json" } }),
    );
  });
  afterEach(() => {
    vi.restoreAllMocks();
    window.localStorage.clear();
  });

  it("sorts AiArenaWorkspace leaderboard by Net APY and Participant", async () => {
    render(
      <LangProvider>
        <AiArenaWorkspace />
      </LangProvider>,
    );
    const tbl = await screen.findByTestId("ai-arena-table");
    const rowOrder = () =>
      within(tbl)
        .getAllByRole("row")
        .slice(1)
        .map((r) => r.getAttribute("data-testid"));

    expect(rowOrder()).toEqual(["ai-arena-row-arm_a", "ai-arena-row-arm_b"]);
    const apyBtn = within(tbl).getByRole("button", { name: /Net APY/i });
    fireEvent.click(apyBtn);
    expect(apyBtn.closest("th")).toHaveAttribute("aria-sort", "descending");
    expect(rowOrder()).toEqual(["ai-arena-row-arm_b", "ai-arena-row-arm_a"]);

    fireEvent.click(apyBtn);
    expect(apyBtn.closest("th")).toHaveAttribute("aria-sort", "ascending");
    expect(rowOrder()).toEqual(["ai-arena-row-arm_a", "ai-arena-row-arm_b"]);
  });

  it("sorts AiArenaBoard and AiArenaInspector tables", () => {
    render(
      <LangProvider>
        <>
          <AiArenaBoard arena={ARENA_PAYLOAD} />
          <AiArenaInspector participant={ARENA_PARTICIPANTS[1]} />
        </>
      </LangProvider>,
    );
    const board = screen.getByTestId("ai-arena-board");
    const gateBtn = within(board).getByRole("button", { name: /Gate/i });
    fireEvent.click(gateBtn);
    expect(gateBtn.closest("th")).toHaveAttribute("aria-sort", "descending");
    expect(within(board).getAllByRole("row")[1]).toHaveTextContent("Council 6h");

    const inspector = screen.getByTestId("ai-arena-inspector");
    const tokensBtn = within(inspector).getByRole("button", { name: /Tokens/i });
    fireEvent.click(tokensBtn);
    expect(tokensBtn.closest("th")).toHaveAttribute("aria-sort", "descending");
    expect(within(inspector).getAllByRole("row")[1]).toHaveTextContent("REBALANCE");
  });
});

describe("PortfoliosWorkspace Days live column & universal sorting", () => {
  beforeEach(() => {
    window.localStorage.setItem("hl_desk_lang", "en");
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
      if (url.includes("/api/v1/portfolios/live")) return new Response("no live", { status: 404 });
      return new Response(JSON.stringify(COMPARE_PAYLOAD), { status: 200, headers: { "Content-Type": "application/json" } });
    });
  });
  afterEach(() => {
    vi.restoreAllMocks();
    window.localStorage.clear();
  });

  it("renders dedicated Days live column in both tables and sorts by it", async () => {
    render(
      <LangProvider>
        <PortfoliosWorkspace />
      </LangProvider>,
    );
    const fund = await screen.findByTestId("portfolios-fund-table");
    const books = screen.getByTestId("portfolios-books-table");

    const daysBtn = within(fund).getByRole("button", { name: /Days live/i });
    expect(within(fund).getByTestId("portfolio-row-autopilot")).toHaveTextContent("42");
    expect(within(books).getByRole("button", { name: /Days live/i })).toBeInTheDocument();

    fireEvent.click(daysBtn);
    expect(daysBtn.closest("th")).toHaveAttribute("aria-sort", "descending");
    const fundIds = within(fund)
      .getAllByRole("row")
      .slice(1)
      .map((r) => r.getAttribute("data-testid"));
    expect(fundIds).toEqual(["portfolio-row-autopilot", "portfolio-row-pf_alt"]);

    const bookIds = within(books)
      .getAllByRole("row")
      .map((r) => r.getAttribute("data-testid"))
      .filter(Boolean);
    expect(bookIds).toEqual(["portfolio-row-book_b", "portfolio-row-book_a"]);
  });

  it("renders Дней в работе in Russian locale", async () => {
    window.localStorage.setItem("hl_desk_lang", "ru");
    render(
      <LangProvider>
        <PortfoliosWorkspace />
      </LangProvider>,
    );
    const fund = await screen.findByTestId("portfolios-fund-table");
    expect(within(fund).getByRole("button", { name: /Дней в работе/i })).toBeInTheDocument();
  });

  it("sorts PortfolioPositionsTable and secondary universal tables", () => {
    const positions: PortfolioPosition[] = [
      { label: "ETH", side: "long", notional_usd: 500, signed_notional_usd: 500, entry_px: 3000, mark_px: 3100, pnl_usd: 20, apr_pct: 5, hours_held: 2, opened_ms: null, weight_pct: 10, venue: "HL" },
      { label: "BTC", side: "short", notional_usd: 2000, signed_notional_usd: -2000, entry_px: 90000, mark_px: 89000, pnl_usd: 50, apr_pct: 15, hours_held: 10, opened_ms: null, weight_pct: 40, venue: "HL" },
    ];
    const trial: AutopilotTrial = {
      status: "collecting",
      live_profile: "A",
      start_ms: 1766000000000,
      last_ms: 1766100000000,
      days: 5,
      review_days: 30,
      aligned: true,
      complete: false,
      starting_capital_usd: 250_000,
      environment_revision_count: 0,
      profiles: {
        A: { is_live: true, caps: null, allocator: "model", net_pnl_usd: 100, excess_usd: 50, double_cost_excess_usd: 40, max_drawdown_pct: 0.2, coverage: true, days: 5, evidence_sufficient: false, mean_daily_excess_ci95_usd: null, cum_daily_excess_usd: [10, 50] },
        B: { is_live: false, caps: null, allocator: "model", net_pnl_usd: 300, excess_usd: 250, double_cost_excess_usd: 200, max_drawdown_pct: 0.1, coverage: true, days: 5, evidence_sufficient: true, mean_daily_excess_ci95_usd: null, cum_daily_excess_usd: [20, 250] },
      },
      comparisons: [],
    };
    const overview = {
      generated_at_utc: "2026-12-24 12:00 UTC",
      worker_status: {
        heartbeat_utc: "2026-12-24 12:00 UTC",
        testnet_execution_enabled: false,
        telegram_enabled: false,
        jobs: [
          { name: "z_job", description: "", cron_expr: "0 * * * *", readonly: true, enabled: true, status_reason: "", state: "ok", last_started_at_utc: null, last_finished_at_utc: null, last_duration_s: 1.5, runs_ok: 10, runs_failed: 0, next_run_utc: "2026-12-24 13:00 UTC" },
          { name: "a_job", description: "", cron_expr: "0 * * * *", readonly: true, enabled: true, status_reason: "", state: "ok", last_started_at_utc: null, last_finished_at_utc: null, last_duration_s: 8.2, runs_ok: 5, runs_failed: 0, next_run_utc: "2026-12-24 13:00 UTC" },
        ],
      },
      artifact_freshness: {},
    } as unknown as OverviewPayload;

    render(
      <LangProvider>
        <>
          <PortfolioPositionsTable rows={positions} />
          <AutopilotTrialBoard trial={trial} />
          <DailyPnlBars days={[{ date: "2026-12-01", usd: 100, pct: 0.1 }, { date: "2026-12-02", usd: -50, pct: -0.05 }]} />
          <FundCapitalAnatomy data={overview} book={{ live: false, actual: { tier0_lending_reserve: 0.5, hyperevm_yield_stack: 0.5 }, target: {} }} onNavigate={() => {}} />
          <OpenDealsSection data={null} deals={{ rows: [], inFundDollars: false, dealCount: 0 }} simpleFund={false} stratFilter="all" onStratFilterChange={() => {}} onNavigateRadar={() => {}} onNavigateStrategies={() => {}} />
          <SystemWorkspace data={overview} feBuild={null} refreshSec={60} onRefreshSecChange={() => {}} onManualRefresh={() => {}} />
          <ApiEndpointsTable endpoints={[{ method: "GET", path: "/z", auth: "public", summaryEn: "Z", summaryRu: "Z" }, { method: "GET", path: "/a", auth: "public", summaryEn: "A", summaryRu: "A" }]} />
          <DepthClipsTable clips={[{ clip_usd: 10000, exec_basis_bps: 1, l2_slip_bps: 2, full_fill_ok: true, net_payback_maker_h: 5, net_payback_taker_h: 8 }, { clip_usd: 50000, exec_basis_bps: 3, l2_slip_bps: 6, full_fill_ok: false, net_payback_maker_h: 12, net_payback_taker_h: 20 }]} activeClipUsd={10000} />
          <ModalPositionsTable rows={[{ coin: "SOL", notional_usd: 100 }, { coin: "ARB", notional_usd: 500 }]} />
          <PaybackClosedDealsTable rows={[{ strategy_id: "s", strategy_label_en: "S", strategy_label_ru: "S", symbol: "SOL", closed_at_utc: "2026-12-01", hours_held: 4, round_trip_cost_usd: 2, net_pnl_usd: 10, paid_back: true, reason: "tp" }]} />
          <PaybackBorosLocksTable rows={[{ market_id: 1, underlying: "ETH", symbol: "ETH-MAR", days_to_maturity: 30, fixed_bid_apr_pct: 12, floating_apr_pct: 8, lock_edge_pct: 4, held_in_spot_perp: false, note_en: "ok", note_ru: "ok" }]} />
        </>
      </LangProvider>,
    );

    const posTbl = screen.getByTestId("portfolio-positions");
    fireEvent.click(within(posTbl).getByRole("button", { name: /Notional/i }));
    expect(within(posTbl).getAllByRole("row")[1]).toHaveTextContent("BTC");

    const trialBoard = screen.getByTestId("autopilot-trial-board");
    fireEvent.click(within(trialBoard).getByRole("button", { name: /^P&L/i }));
    expect(within(trialBoard).getAllByRole("row")[1]).toHaveTextContent("B");

    const sys = screen.getByTestId("system-workspace");
    fireEvent.click(within(sys).getByRole("button", { name: /Duration/i }));
    expect(within(sys).getAllByRole("row")[1]).toHaveTextContent("a_job");
  });
});
