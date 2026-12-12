import { fireEvent, render, screen, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { StrategyDetailModal, underwaterSeries } from "../components/StrategyDetailModal";
import type { LeaderboardRow, StrategyDetailPayload } from "../types";

function summary(): LeaderboardRow {
  return {
    id: "stat_arb_paper",
    name: "Stat-Arb Pairs (Zero-Beta)",
    category: "Strategy",
    is_benchmark: false,
    fee_schedule: "maker 1.5 bps",
    equity_usd: 100_920,
    share_price_gross: 1.012,
    share_price_net: 1.0092,
    days_tracked: 8,
    observations: 48,
    gross_returns: { "7d": 1.1, "30d": 1.2, ytd: 1.2, all_time: 1.2 },
    gross_apy: { "7d": 70, "30d": 60, ytd: 60, all_time: 60 },
    net_returns: { "7d": 0.85, "30d": 0.92, ytd: 0.92, all_time: 0.92 },
    net_apy: { "7d": 55, "30d": 50, ytd: 50, all_time: 50 },
    sharpe_gross: 3.1,
    sortino_gross: 4.2,
    sharpe_net: 2.4,
    sortino_net: 3.3,
    max_dd_gross_pct: 0.2,
    max_dd_net_pct: 0.31,
    current_dd_net_pct: 0.05,
    dd_recovery_days: 1.5,
    current_underwater_days: 0.4,
    positive_days_pct: 75,
    positive_days_net_pct: 62.5,
    longest_win_streak: 4,
    longest_loss_streak: 2,
    monthly_gross: [{ year: 2026, months: { "11": 0.2, "12": 1.0 }, ytd: 1.2, partial_first_month: "11" }],
    monthly_net: [{ year: 2026, months: { "11": 0.1, "12": -0.3 }, ytd: 0.92, partial_first_month: "11" }],
    readiness: {
      score_pct: 68,
      tier: "Sandbox",
      recommended_cap_weight_pct: 5,
      axes: { sharpe: 80, drawdown: 90, neutrality: 70, execution: 40, payback: 60, track_record: 20 },
    },
    capacity: { capacity_cap_usd: 200_000, allocated_usd: 100_000, utilization_pct: 50, bottleneck_note: "xyz L2 depth" },
    pnl_bridge: {
      gross_funding_usd: 600,
      gross_basis_or_pair_mtm_usd: 500,
      idle_reserve_yield_usd: 100,
      total_gross_income_usd: 1200,
      entry_exit_fees_usd: 200,
      slippage_impact_usd: 80,
      total_execution_costs_usd: 280,
      net_total_pnl_usd: 920,
      cost_to_gross_alpha_ratio: 0.233,
    },
    neutrality_audit: { is_hedged_structure: true, max_net_directional_usd_24h: 1500, max_net_directional_pct_nav: 1.5, realized_beta_btc: 0.04 },
  };
}

function detail(): StrategyDetailPayload {
  return {
    id: "stat_arb_paper",
    name: "Stat-Arb Pairs (Zero-Beta)",
    summary: summary(),
    mandate: { max_leverage: "2x", max_dd_pct: "5%", fee_structure: "maker-first" },
    series: [
      { date: "2026-11-28", gross_share_price: 1.0, net_share_price: 1.0, phase: "paper" },
      { date: "2026-11-30", gross_share_price: 1.005, net_share_price: 1.004, phase: "paper" },
      { date: "2026-12-02", gross_share_price: 1.002, net_share_price: 1.0005, phase: "paper" },
      { date: "2026-12-05", gross_share_price: 1.012, net_share_price: 1.0092, phase: "paper" },
    ],
    positions: [{ pair: "xyz:NVDA/xyz:AVGO", direction: "Long xyz:NVDA / Short xyz:AVGO", notional_a_usd: 5293, net_pnl_usd: 5.02, hours_held: 76 }],
    liquidity_ladder: { total_usd: 100_000, t0_instant_usd: 60_000, t0_instant_pct: 60, t1h_liquid_usd: 30_000, t1h_liquid_pct: 30, t4d_locked_usd: 10_000, t4d_locked_pct: 10 },
    updates: [{ ts_ms: 1, observed_at_utc: "2026-12-05 03:00 UTC", strategy_id: "stat_arb_paper", category: "entry", title_en: "Opened NVDA/AVGO", title_ru: "Открыта NVDA/AVGO" }],
  };
}

afterEach(() => vi.unstubAllGlobals());

describe("underwaterSeries", () => {
  it("measures drawdown from the running peak and skips gaps", () => {
    const out = underwaterSeries([1, 1.1, null, 0.99, 1.2]);
    expect(out[0]).toBe(0);
    expect(out[1]).toBe(0);
    expect(out[2]).toBeNull();
    expect(out[3]).toBeCloseTo(-10, 6);
    expect(out[4]).toBe(0);
  });
});

describe("StrategyDetailModal", () => {
  it("shows 8 tooltipped KPIs, curve + underwater + horizons + monthly, and switches net/gross", async () => {
    vi.stubGlobal("fetch", vi.fn(() => Promise.resolve(new Response(JSON.stringify(detail()), { status: 200 }))));
    render(<StrategyDetailModal strategyId="stat_arb_paper" onClose={() => undefined} />);
    const dialog = await screen.findByRole("dialog", { name: "Stat-Arb Pairs (Zero-Beta)" });
    await within(dialog).findByText("Capital");
    const kpis = dialog.querySelectorAll(".dm-kpi");
    expect(kpis).toHaveLength(8);
    expect(dialog.querySelectorAll(".dm-kpi .tip-icon")).toHaveLength(8);
    expect(within(dialog).getAllByText("+0.92%", { selector: ".dm-kpi > .dm-kpi-value" })).toHaveLength(1);
    expect(within(dialog).getByText("2.4")).toBeInTheDocument();
    expect(within(dialog).getByText("Sandbox · 68/100")).toBeInTheDocument();
    expect(within(dialog).getByRole("img", { name: "Underwater curve" })).toBeInTheDocument();
    expect(dialog.querySelectorAll(".sd-horizon")).toHaveLength(4);
    expect(within(dialog).getByText("-0.30")).toBeInTheDocument();

    fireEvent.click(within(dialog).getByRole("button", { name: "Gross" }));
    expect(within(dialog).getByText("+1.2%", { selector: ".dm-kpi > .dm-kpi-value" })).toBeInTheDocument();
    expect(within(dialog).getByText("3.1")).toBeInTheDocument();
  });

  it("navigates tabs with arrows and renders about, risk, PnL waterfall, positions and terms", async () => {
    vi.stubGlobal("fetch", vi.fn(() => Promise.resolve(new Response(JSON.stringify(detail()), { status: 200 }))));
    const onClose = vi.fn();
    render(<StrategyDetailModal strategyId="stat_arb_paper" onClose={onClose} />);
    const dialog = await screen.findByRole("dialog");
    await within(dialog).findByText("Capital");

    fireEvent.keyDown(window, { key: "ArrowRight" });
    expect(within(dialog).getByRole("tab", { name: "How it works" })).toHaveAttribute("aria-selected", "true");
    expect(within(dialog).getByText("How it works (in plain words)")).toBeInTheDocument();
    expect(within(dialog).getByText("Where the profit comes from")).toBeInTheDocument();
    expect(within(dialog).getByText("Simple trade example")).toBeInTheDocument();

    fireEvent.keyDown(window, { key: "ArrowRight" });
    expect(within(dialog).getByRole("tab", { name: "Risk" })).toHaveAttribute("aria-selected", "true");
    expect(dialog.querySelectorAll(".sd-score")).toHaveLength(6);
    expect(within(dialog).getByText("Hedged")).toBeInTheDocument();
    expect(within(dialog).getByText("0.04")).toBeInTheDocument();
    expect(within(dialog).getByText("$100 000 / $200 000 · 50%")).toBeInTheDocument();

    fireEvent.keyDown(window, { key: "ArrowRight" });
    expect(dialog.querySelectorAll(".sd-wf-row")).toHaveLength(7);
    expect(within(dialog).getByText("23%")).toBeInTheDocument();

    fireEvent.keyDown(window, { key: "ArrowRight" });
    expect(within(dialog).getByText("xyz:NVDA/xyz:AVGO")).toBeInTheDocument();
    expect(within(dialog).getByText("$5 293")).toBeInTheDocument();

    fireEvent.keyDown(window, { key: "ArrowRight" });
    expect(within(dialog).getByText("Opened NVDA/AVGO")).toBeInTheDocument();
    expect(within(dialog).getByText("2x")).toBeInTheDocument();

    fireEvent.keyDown(window, { key: "ArrowRight" });
    expect(within(dialog).getByRole("tab", { name: "Performance" })).toHaveAttribute("aria-selected", "true");
    fireEvent.keyDown(window, { key: "Escape" });
    expect(onClose).toHaveBeenCalledTimes(1);
  });

  it("opens directly on the How it works tab when initialTab='about'", async () => {
    vi.stubGlobal("fetch", vi.fn(() => Promise.resolve(new Response(JSON.stringify(detail()), { status: 200 }))));
    render(<StrategyDetailModal strategyId="stat_arb_paper" initialTab="about" onClose={() => undefined} />);
    const dialog = await screen.findByRole("dialog");
    await within(dialog).findByTestId("sd-about-pane");
    expect(within(dialog).getByRole("tab", { name: "How it works" })).toHaveAttribute("aria-selected", "true");
    expect(within(dialog).getByText("Main risks & safeguards")).toBeInTheDocument();
  });

  it("degrades gracefully when the summary is minimal", async () => {
    const d = detail();
    d.summary = { id: "x", name: "X", category: "Strategy" } as unknown as LeaderboardRow;
    d.series = [];
    d.positions = [];
    vi.stubGlobal("fetch", vi.fn(() => Promise.resolve(new Response(JSON.stringify(d), { status: 200 }))));
    render(<StrategyDetailModal strategyId="x" onClose={() => undefined} />);
    const dialog = await screen.findByRole("dialog");
    expect(await within(dialog).findByText("No curve history yet.")).toBeInTheDocument();
    fireEvent.click(within(dialog).getByRole("tab", { name: "How it works" }));
    expect(within(dialog).getByText("Plain-language description for this strategy is not yet available.")).toBeInTheDocument();
    fireEvent.click(within(dialog).getByRole("tab", { name: "PnL breakdown" }));
    expect(within(dialog).getByText("No PnL breakdown for this strategy yet.")).toBeInTheDocument();
    fireEvent.click(within(dialog).getByRole("tab", { name: "Positions" }));
    expect(within(dialog).getByText("No open positions right now.")).toBeInTheDocument();
  });
});

describe("StrategyDetailModal cost ratio", () => {
  it("always converts the plain cost/gross ratio to percent (6 -> 600%, red)", async () => {
    const d = detail();
    d.summary.pnl_bridge = { ...(d.summary.pnl_bridge as NonNullable<LeaderboardRow["pnl_bridge"]>), cost_to_gross_alpha_ratio: 6 };
    vi.stubGlobal("fetch", vi.fn(() => Promise.resolve(new Response(JSON.stringify(d), { status: 200 }))));
    render(<StrategyDetailModal strategyId="stat_arb_paper" onClose={() => undefined} />);
    const dialog = await screen.findByRole("dialog");
    await within(dialog).findByText("Capital");
    fireEvent.click(within(dialog).getByRole("tab", { name: "PnL breakdown" }));
    const v = within(dialog).getByText("600%");
    expect(v.className).toContain("neg");
  });

  it("splits Autopilot fees into rebalance costs and fund-level fees", async () => {
    const d = detail();
    d.summary.pnl_bridge = {
      ...(d.summary.pnl_bridge as NonNullable<LeaderboardRow["pnl_bridge"]>),
      entry_exit_fees_usd: -140,
      rebalance_cost_usd: -84,
      mgmt_fee_usd: -45,
      perf_fee_usd: -11,
    };
    vi.stubGlobal("fetch", vi.fn(() => Promise.resolve(new Response(JSON.stringify(d), { status: 200 }))));
    render(<StrategyDetailModal strategyId="stat_arb_paper" onClose={() => undefined} />);
    const dialog = await screen.findByRole("dialog");
    await within(dialog).findByText("Capital");
    fireEvent.click(within(dialog).getByRole("tab", { name: "PnL breakdown" }));
    expect(within(dialog).getByText("Rebalance costs")).toBeInTheDocument();
    expect(within(dialog).getByText("Management / performance fees")).toBeInTheDocument();
    expect(within(dialog).queryByText("Entry / exit fees")).not.toBeInTheDocument();
  });
});
