import { fireEvent, render, screen, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import {
  compareNullableNumbers,
  compareText,
  LEADERBOARD_DEFAULT_DIR,
  sortLeaderboardRows,
  sortLiveRiskRows,
  sortOlsRows,
  sortScannerRows,
  sortSleeveRows,
  toggleTableSort,
  type LeaderboardSortKey,
} from "../analyticsTableSort";
import { AnalyticsRiskTab } from "../components/AnalyticsRiskTab";
import { LangProvider } from "../i18n";
import type {
  AnalyticsPayload,
  AutopilotSleeveRow,
  LeaderboardRow,
  OlsExposureRow,
  OverviewPayload,
  SpotPerpOpportunity,
  StrategyLeverageRow,
} from "../types";

function makeRow(overrides: Partial<LeaderboardRow> & { id: string; name: string }): LeaderboardRow {
  return {
    category: "Market Neutral",
    is_benchmark: false,
    fee_schedule: "0% mgmt / 20% perf",
    equity_usd: 100_000,
    share_price_gross: 1.0,
    share_price_net: 1.0,
    days_tracked: 30,
    gross_returns: { "7d": 0, "30d": 0, ytd: 0, all_time: 0 },
    gross_apy: { "7d": null, "30d": 0, ytd: 0, all_time: 0 },
    net_returns: { "7d": 0, "30d": 0, ytd: 0, all_time: 0 },
    net_apy: { "7d": null, "30d": 0, ytd: 0, all_time: 0 },
    sharpe_gross: 1.0,
    sortino_gross: 1.5,
    sharpe_net: 0.8,
    sortino_net: 1.2,
    max_dd_gross_pct: 1.0,
    max_dd_net_pct: 1.2,
    dd_recovery_days: 5,
    positive_days_pct: 60,
    longest_win_streak: 4,
    longest_loss_streak: 2,
    monthly_gross: [],
    monthly_net: [],
    ...overrides,
  };
}

const SAMPLE_ROWS: LeaderboardRow[] = [
  makeRow({
    id: "beta_strat",
    name: "Beta Strat",
    category: "Directional CTA",
    readiness: { score_pct: 65, tier: "Sandbox", axes: { sharpe: 60, drawdown: 70, neutrality: 50, execution: 70, payback: 60, track_record: 80 } } as LeaderboardRow["readiness"],
    capacity: { allocated_usd: 20_000, capacity_cap_usd: 200_000, utilization_pct: 10, bottleneck_note: "low" } as LeaderboardRow["capacity"],
    gross_returns: { "7d": 1.2, "30d": 4.0, ytd: 10.0, all_time: 12.0 },
    gross_apy: { "7d": null, "30d": 60.0, ytd: 40.0, all_time: 38.0 },
    net_returns: { "7d": 0.9, "30d": 3.0, ytd: 8.0, all_time: 9.0 },
    net_apy: { "7d": null, "30d": 42.0, ytd: 30.0, all_time: 28.0 },
    sharpe_gross: 2.5,
    sharpe_net: 1.1,
    sortino_gross: 3.1,
    sortino_net: 1.4,
    max_dd_gross_pct: 3.0,
    max_dd_net_pct: 4.5,
    dd_recovery_days: 10,
    dd_recovery_net_days: 14,
    current_underwater_net_days: 3,
    positive_days_pct: 55,
    positive_days_net_pct: 50,
    longest_win_streak: 5,
    longest_loss_streak: 4,
    longest_win_streak_net: 4,
    longest_loss_streak_net: 5,
    share_price_gross: 1.12,
    share_price_net: 1.09,
  }),
  makeRow({
    id: "alpha_strat",
    name: "Alpha Strat",
    category: "Market Neutral",
    readiness: { score_pct: 82, tier: "Curated Core", axes: { sharpe: 85, drawdown: 85, neutrality: 90, execution: 80, payback: 75, track_record: 70 } } as LeaderboardRow["readiness"],
    capacity: { allocated_usd: 50_000, capacity_cap_usd: 500_000, utilization_pct: 10, bottleneck_note: "ok" } as LeaderboardRow["capacity"],
    gross_returns: { "7d": 0.5, "30d": 2.0, ytd: 6.0, all_time: 7.0 },
    gross_apy: { "7d": null, "30d": 25.0, ytd: 20.0, all_time: 18.0 },
    net_returns: { "7d": 2.1, "30d": 5.5, ytd: 14.0, all_time: 16.0 },
    net_apy: { "7d": null, "30d": 88.0, ytd: 55.0, all_time: 52.0 },
    sharpe_gross: 1.2,
    sharpe_net: 2.9,
    sortino_gross: 1.8,
    sortino_net: 4.2,
    max_dd_gross_pct: 0.8,
    max_dd_net_pct: 1.1,
    dd_recovery_days: 4,
    dd_recovery_net_days: 6,
    current_underwater_net_days: 0,
    positive_days_pct: 72,
    positive_days_net_pct: 68,
    longest_win_streak: 8,
    longest_loss_streak: 2,
    longest_win_streak_net: 7,
    longest_loss_streak_net: 2,
    share_price_gross: 1.07,
    share_price_net: 1.16,
  }),
  makeRow({
    id: "btc_bench",
    name: "BTC Hold",
    category: "Benchmark",
    is_benchmark: true,
    gross_returns: { "7d": -1.0, "30d": null, ytd: 15.0, all_time: 20.0 },
    gross_apy: { "7d": null, "30d": null, ytd: 50.0, all_time: 45.0 },
    net_returns: { "7d": -1.0, "30d": null, ytd: 15.0, all_time: 20.0 },
    net_apy: { "7d": null, "30d": null, ytd: 50.0, all_time: 45.0 },
    sharpe_gross: null,
    sharpe_net: null,
    sortino_gross: null,
    sortino_net: null,
    max_dd_gross_pct: 12.0,
    max_dd_net_pct: 12.0,
    dd_recovery_days: null,
    positive_days_pct: null,
    longest_win_streak: Number.NaN,
    longest_loss_streak: Number.NaN,
    spot_price_usd: 95_000,
  }),
];

const EXP_ROWS: LeaderboardRow[] = [
  makeRow({
    id: "metamodel",
    name: "MetaModel",
    category: "Experiments",
    is_experimental: true,
    net_returns: { "7d": 0.2, "30d": 1.0, ytd: 2.0, all_time: 2.0 },
    sharpe_net: 0.4,
  }),
  makeRow({
    id: "mm_paper_queue",
    name: "MM Queue",
    category: "Experiments",
    is_experimental: true,
    net_returns: { "7d": 1.5, "30d": 4.2, ytd: 9.0, all_time: 9.0 },
    sharpe_net: 2.1,
  }),
];

describe("analyticsTableSort helpers", () => {
  it("toggles direction for same column and resets to default direction for a new column", () => {
    expect(toggleTableSort(null, "sharpe", "desc")).toEqual({ key: "sharpe", dir: "desc" });
    expect(toggleTableSort({ key: "sharpe", dir: "desc" }, "sharpe", "desc")).toEqual({ key: "sharpe", dir: "asc" });
    expect(toggleTableSort({ key: "sharpe", dir: "asc" }, "name", "asc")).toEqual({ key: "name", dir: "asc" });
  });

  it("places null, undefined, and NaN at the bottom in both asc and desc", () => {
    expect(compareNullableNumbers(null, 5, "asc")).toBeGreaterThan(0);
    expect(compareNullableNumbers(null, 5, "desc")).toBeGreaterThan(0);
    expect(compareNullableNumbers(Number.NaN, 5, "asc")).toBeGreaterThan(0);
    expect(compareNullableNumbers(5, undefined, "desc")).toBeLessThan(0);
    expect(compareText("", "Alpha", "asc", "en")).toBeGreaterThan(0);
    expect(compareText("Alpha", "", "desc", "en")).toBeLessThan(0);
  });

  it("preserves input order when sort is null", () => {
    const out = sortLeaderboardRows(SAMPLE_ROWS, null, {
      feeMode: "net",
      showMode: "returns",
      lang: "en",
      catLabel: (c) => c,
    });
    expect(out.map((r) => r.id)).toEqual(["beta_strat", "alpha_strat", "btc_bench"]);
  });

  it("sorts all 15 leaderboard columns properly and keeps missing values at bottom", () => {
    const opts = { feeMode: "net" as const, showMode: "returns" as const, lang: "en" as const, catLabel: (c: string) => c };
    const cases: Array<[LeaderboardSortKey, "asc" | "desc", string[]]> = [
      ["name", "asc", ["alpha_strat", "beta_strat", "btc_bench"]],
      ["category", "asc", ["btc_bench", "beta_strat", "alpha_strat"]],
      ["readiness", "desc", ["alpha_strat", "beta_strat", "btc_bench"]],
      ["capacity", "desc", ["alpha_strat", "beta_strat", "btc_bench"]],
      ["ret_7d", "desc", ["alpha_strat", "beta_strat", "btc_bench"]],
      ["ret_30d", "desc", ["alpha_strat", "beta_strat", "btc_bench"]],
      ["ret_ytd", "desc", ["btc_bench", "alpha_strat", "beta_strat"]],
      ["ret_all", "desc", ["btc_bench", "alpha_strat", "beta_strat"]],
      ["sharpe", "desc", ["alpha_strat", "beta_strat", "btc_bench"]],
      ["sortino", "desc", ["alpha_strat", "beta_strat", "btc_bench"]],
      ["max_dd", "desc", ["btc_bench", "beta_strat", "alpha_strat"]],
      ["dd_recov", "desc", ["beta_strat", "alpha_strat", "btc_bench"]],
      ["pos_days", "desc", ["alpha_strat", "beta_strat", "btc_bench"]],
      ["win_loss", "desc", ["alpha_strat", "beta_strat", "btc_bench"]],
      ["share_px", "desc", ["btc_bench", "alpha_strat", "beta_strat"]],
    ];

    for (const [key, dir, expected] of cases) {
      const sorted = sortLeaderboardRows(SAMPLE_ROWS, { key, dir }, opts);
      expect(sorted.map((r) => r.id), `key=${key} dir=${dir}`).toEqual(expected);
    }

    // Missing Sharpe remains last in ascending order too.
    const sharpeAsc = sortLeaderboardRows(SAMPLE_ROWS, { key: "sharpe", dir: "asc" }, opts);
    expect(sharpeAsc.map((r) => r.id)).toEqual(["beta_strat", "alpha_strat", "btc_bench"]);
  });

  it("re-sorts dynamically across gross/net and returns/apy modes", () => {
    const gross = sortLeaderboardRows(SAMPLE_ROWS, { key: "sharpe", dir: "desc" }, {
      feeMode: "gross",
      showMode: "returns",
      lang: "en",
      catLabel: (c) => c,
    });
    expect(gross.map((r) => r.id)).toEqual(["beta_strat", "alpha_strat", "btc_bench"]);

    const net = sortLeaderboardRows(SAMPLE_ROWS, { key: "sharpe", dir: "desc" }, {
      feeMode: "net",
      showMode: "returns",
      lang: "en",
      catLabel: (c) => c,
    });
    expect(net.map((r) => r.id)).toEqual(["alpha_strat", "beta_strat", "btc_bench"]);

    const apy30 = sortLeaderboardRows(SAMPLE_ROWS, { key: "ret_30d", dir: "desc" }, {
      feeMode: "gross",
      showMode: "apy",
      lang: "en",
      catLabel: (c) => c,
    });
    expect(apy30.map((r) => r.id)).toEqual(["beta_strat", "alpha_strat", "btc_bench"]);
  });

  it("breaks ties for capacity, dd_recov, and win_loss deterministically", () => {
    const tied = [
      makeRow({
        id: "a",
        name: "A",
        capacity: { allocated_usd: 10_000, capacity_cap_usd: 100_000, utilization_pct: 10, bottleneck_note: "" } as LeaderboardRow["capacity"],
        dd_recovery_days: 5,
        current_underwater_days: 2,
        longest_win_streak: 6,
        longest_loss_streak: 4,
      }),
      makeRow({
        id: "b",
        name: "B",
        capacity: { allocated_usd: 80_000, capacity_cap_usd: 100_000, utilization_pct: 80, bottleneck_note: "" } as LeaderboardRow["capacity"],
        dd_recovery_days: 5,
        current_underwater_days: 7,
        longest_win_streak: 6,
        longest_loss_streak: 1,
      }),
    ];
    const opts = { feeMode: "gross" as const, showMode: "returns" as const, lang: "en" as const, catLabel: (c: string) => c };
    expect(sortLeaderboardRows(tied, { key: "capacity", dir: "desc" }, opts).map((r) => r.id)).toEqual(["b", "a"]);
    expect(sortLeaderboardRows(tied, { key: "dd_recov", dir: "desc" }, opts).map((r) => r.id)).toEqual(["b", "a"]);
    expect(sortLeaderboardRows(tied, { key: "win_loss", dir: "desc" }, opts).map((r) => r.id)).toEqual(["b", "a"]);
  });

  it("sorts secondary analytics tables (OLS, Live Risk, Sleeves, Scanner)", () => {
    const ols: OlsExposureRow[] = [
      { id: "1", name: "Gamma", beta: 0.2, r2_pct: 5, alpha_ann_pct: 4, days: 10, scatter: [] },
      { id: "2", name: "Alpha", beta: 0.8, r2_pct: 30, alpha_ann_pct: 12, days: 25, scatter: [] },
    ];
    expect(sortOlsRows(ols, { key: "beta", dir: "desc" }, "en").map((r) => r.id)).toEqual(["2", "1"]);
    expect(sortOlsRows(ols, { key: "name", dir: "asc" }, "en").map((r) => r.id)).toEqual(["2", "1"]);

    const liveRisk: StrategyLeverageRow[] = [
      { id: "1", strategy: "Strat B", current_leverage: 1.2, leverage_30d_avg: 1.0, leverage_30d_max: 2.0, net_exposure_pct: 1, nav_guard_triggers: 0 },
      { id: "2", strategy: "Strat A", current_leverage: 2.5, leverage_30d_avg: 2.1, leverage_30d_max: 3.5, net_exposure_pct: -2, nav_guard_triggers: 3 },
    ];
    expect(sortLiveRiskRows(liveRisk, { key: "nav_guard_triggers", dir: "desc" }, "en").map((r) => r.id)).toEqual(["2", "1"]);

    const sleeves: AutopilotSleeveRow[] = [
      { name: "spot_perp", category: "Market Neutral", target_weight_pct: 30, actual_weight_pct: 28, drift_pct: -2, allocation_usd: 28_000, tick_pnl_usd: 10 },
      { name: "cross_dex", category: "Market Neutral", target_weight_pct: 50, actual_weight_pct: 52, drift_pct: 2, allocation_usd: 52_000, tick_pnl_usd: 20 },
    ];
    expect(
      sortSleeveRows(sleeves, { key: "plan_delta", dir: "desc" }, {
        lang: "en",
        catLabel: (c) => c,
        rebalanceContributions: { spot_perp: { daily_delta_usd: 50 }, cross_dex: { daily_delta_usd: 10 } },
      }).map((r) => r.name),
    ).toEqual(["spot_perp", "cross_dex"]);

    const opps: SpotPerpOpportunity[] = [
      { base_symbol: "SOL", spot_pair: "SOL/USDC", spot_token: "SOL", asset_tier: "Mid", is_proxy_hedge: false, spot_day_vol_usd: 1e6, funding_apr_pct: 12, net_deposit_apr_pct: 9, exec_basis_bps: 3, mark_basis_bps: 2, entry_l2_slip_bps: 4, payback_hours: 10, boros_fixed_apr_pct: null, eligible: false, reject_reason: "low_apr_9pct" },
      { base_symbol: "BTC", spot_pair: "BTC/USDC", spot_token: "BTC", asset_tier: "Large", is_proxy_hedge: false, spot_day_vol_usd: 1e7, funding_apr_pct: 25, net_deposit_apr_pct: 18, exec_basis_bps: 1, mark_basis_bps: 1, entry_l2_slip_bps: 1, payback_hours: 5, boros_fixed_apr_pct: null, eligible: true, reject_reason: "" },
    ];
    expect(
      sortScannerRows(opps, { key: "status", dir: "asc" }, {
        lang: "en",
        venueTierLabel: (s) => s,
        rejectReasonLabel: (s) => s ?? "",
      }).map((o) => o.base_symbol),
    ).toEqual(["BTC", "SOL"]);
    expect(LEADERBOARD_DEFAULT_DIR.name).toBe("asc");
    expect(LEADERBOARD_DEFAULT_DIR.sharpe).toBe("desc");
  });
});

describe("AnalyticsRiskTab interactive column sorting", () => {
  beforeEach(() => {
    window.localStorage.setItem("hl_desk_lang", "en");
  });
  afterEach(() => {
    window.localStorage.removeItem("hl_desk_lang");
  });

  const analytics: AnalyticsPayload = {
    generated_at_utc: "2026-12-24 12:00 UTC",
    leaderboard: [...SAMPLE_ROWS, ...EXP_ROWS],
    curves: {},
    correlation: { ids: [], matrix: [], overlap_days: 0 },
    market_exposure: {
      BTC: {
        factor: "BTC",
        factor_days: 30,
        rows: [
          { id: "beta_strat", name: "Beta Strat", beta: 0.15, r2_pct: 3.2, alpha_ann_pct: 10, days: 30, scatter: [] },
          { id: "alpha_strat", name: "Alpha Strat", beta: 0.65, r2_pct: 22.1, alpha_ann_pct: 18, days: 15, scatter: [] },
        ],
      },
    },
    risk_exposure: {
      leverage_by_strategy: [
        { id: "beta_strat", strategy: "Beta Strat", current_leverage: 1.0, leverage_30d_avg: 1.0, leverage_30d_max: 1.5, net_exposure_pct: 0.5, nav_guard_triggers: 0 },
        { id: "alpha_strat", strategy: "Alpha Strat", current_leverage: 2.2, leverage_30d_avg: 1.9, leverage_30d_max: 3.0, net_exposure_pct: 2.0, nav_guard_triggers: 2 },
      ],
      venue_concentration: [],
      asset_tier_concentration: [],
      total_nav_guard_triggers: 2,
    },
  };

  const overview = {
    generated_at_utc: "2026-12-24 12:00 UTC",
    autopilot: {
      sleeves: [
        { name: "spot_perp", category: "Market Neutral", target_weight_pct: 40, actual_weight_pct: 35, drift_pct: -5, allocation_usd: 35_000, tick_pnl_usd: 10 },
        { name: "cross_dex", category: "Market Neutral", target_weight_pct: 60, actual_weight_pct: 65, drift_pct: 5, allocation_usd: 65_000, tick_pnl_usd: 20 },
      ],
      risk_telemetry: { rebalance_contributions: { spot_perp: { daily_delta_usd: 15 }, cross_dex: { daily_delta_usd: 5 } } },
    },
    spot_perp_scan: {
      observed_at_utc: "2026-12-24 12:00 UTC",
      hlp_apr_pct: 5,
      hlp_tvl_usd: 1e8,
      clip_usd: 10_000,
      opportunities: [
        { base_symbol: "ETH", spot_pair: "ETH/USDC", spot_token: "ETH", asset_tier: "Large", is_proxy_hedge: false, spot_day_vol_usd: 1e7, funding_apr_pct: 10, net_deposit_apr_pct: 7, exec_basis_bps: 2, mark_basis_bps: 1, entry_l2_slip_bps: 2, payback_hours: 12, boros_fixed_apr_pct: null, eligible: true, reject_reason: "" },
        { base_symbol: "DOGE", spot_pair: "DOGE/USDC", spot_token: "DOGE", asset_tier: "Small", is_proxy_hedge: false, spot_day_vol_usd: 5e6, funding_apr_pct: 30, net_deposit_apr_pct: 22, exec_basis_bps: 8, mark_basis_bps: 6, entry_l2_slip_bps: 9, payback_hours: 8, boros_fixed_apr_pct: null, eligible: false, reject_reason: "high_slip_9bps" },
      ],
    },
  } as unknown as OverviewPayload;

  it("sorts both Core and Experiments leaderboard tables on header click and updates aria-sort", () => {
    render(
      <LangProvider>
        <AnalyticsRiskTab analytics={analytics} overview={overview} />
      </LangProvider>,
    );

    const tables = screen.getAllByRole("table");
    const coreTable = tables[0];
    const expTable = tables[1];

    const bodyNames = (tbl: HTMLElement) =>
      within(tbl)
        .getAllByRole("row")
        .slice(1)
        .map((tr) => within(tr).getAllByRole("cell")[0].querySelector("strong")?.textContent);

    expect(bodyNames(coreTable)).toEqual(["Beta Strat", "Alpha Strat", "BTC Hold"]);
    expect(bodyNames(expTable)).toEqual(["MetaModel", "MM Queue"]);

    // Click Sharpe (90D) inner button: first click -> descending, no double-fire.
    const sharpeBtn = within(coreTable).getByRole("button", { name: /Sharpe \(90D\)/i });
    const sharpeTh = sharpeBtn.closest("th")!;
    fireEvent.click(sharpeBtn);
    expect(sharpeTh).toHaveAttribute("aria-sort", "descending");
    expect(bodyNames(coreTable)).toEqual(["Alpha Strat", "Beta Strat", "BTC Hold"]);
    expect(bodyNames(expTable)).toEqual(["MM Queue", "MetaModel"]);

    // Second click -> ascending, missing BTC Hold stays at bottom.
    fireEvent.click(sharpeBtn);
    expect(sharpeTh).toHaveAttribute("aria-sort", "ascending");
    expect(bodyNames(coreTable)).toEqual(["Beta Strat", "Alpha Strat", "BTC Hold"]);

    // Switch Gross mode while sorted ascending by Sharpe -> Alpha (1.2) precedes Beta (2.5).
    fireEvent.click(screen.getByRole("button", { name: "Gross" }));
    expect(bodyNames(coreTable)).toEqual(["Alpha Strat", "Beta Strat", "BTC Hold"]);

    // Text column defaults to ascending on first click.
    const stratBtn = within(coreTable).getByRole("button", { name: /Strategy \/ Benchmark/i });
    fireEvent.click(stratBtn);
    expect(stratBtn.closest("th")).toHaveAttribute("aria-sort", "ascending");
    expect(bodyNames(coreTable)).toEqual(["Alpha Strat", "Beta Strat", "BTC Hold"]);

    // Secondary tables sort cleanly on click.
    const olsTable = screen.getByRole("button", { name: /β to BTC/i }).closest("table")!;
    const betaBtn = within(olsTable).getByRole("button", { name: /β to BTC/i });
    fireEvent.click(betaBtn);
    expect(betaBtn.closest("th")).toHaveAttribute("aria-sort", "descending");
    expect(bodyNames(olsTable)).toEqual(["Alpha Strat", "Beta Strat"]);

    const navGuardBtn = screen.getByRole("button", { name: /NAV Guard|Guard/i });
    const liveRiskTable = navGuardBtn.closest("table")!;
    fireEvent.click(navGuardBtn);
    expect(navGuardBtn.closest("th")).toHaveAttribute("aria-sort", "descending");
    expect(bodyNames(liveRiskTable)).toEqual(["Alpha Strat", "Beta Strat"]);

    const planBtn = screen.getByRole("button", { name: /Plan Δ\/day/i });
    const sleeveTable = planBtn.closest("table")!;
    fireEvent.click(planBtn);
    expect(planBtn.closest("th")).toHaveAttribute("aria-sort", "descending");
    expect(bodyNames(sleeveTable)).toEqual(["spot_perp", "cross_dex"]);

    const perpAprBtn = screen.getByRole("button", { name: /Perp APR/i });
    const scanTable = perpAprBtn.closest("table")!;
    fireEvent.click(perpAprBtn);
    expect(perpAprBtn.closest("th")).toHaveAttribute("aria-sort", "descending");
    expect(bodyNames(scanTable)).toEqual(["DOGE→DOGE", "ETH→ETH"]);
  });

  it("renders Russian sortable headers cleanly", () => {
    window.localStorage.setItem("hl_desk_lang", "ru");
    render(
      <LangProvider>
        <AnalyticsRiskTab analytics={analytics} overview={overview} />
      </LangProvider>,
    );
    const tables = screen.getAllByRole("table");
    const sharpeBtn = within(tables[0]).getByRole("button", { name: /Шарп \(90Д\)/i });
    fireEvent.click(sharpeBtn);
    expect(sharpeBtn.closest("th")).toHaveAttribute("aria-sort", "descending");
  });
});
