import { fireEvent, render, screen, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { StrategyCatalogTable } from "../components/StrategyCatalogTable";
import { LangProvider } from "../i18n";
import type { AnalyticsPayload, OverviewPayload } from "../types";

function makeOverview(): OverviewPayload {
  return {
    generated_at_utc: "2026-12-08 11:00 UTC",
    autopilot: {
      starting_capital_usd: 250_000,
      gross_equity_usd: 251_200,
      net_equity_usd: 251_000,
      gross_share_price: 1.0048,
      net_share_price: 1.004,
      hwm_net_share_price: 1.004,
      gross_return_pct: 0.48,
      net_return_pct: 0.4,
      cum_mgmt_fee_usd: 20,
      cum_perf_fee_usd: 0,
      cum_rebalance_cost_usd: 35,
      sleeves: [
        {
          name: "cex_dex_paper",
          category: "Carry",
          target_weight_pct: 25.0,
          actual_weight_pct: 25.0,
          drift_pct: 0,
          allocation_usd: 62_750,
          tick_pnl_usd: 15.2,
        },
        {
          name: "spot_perp_paper",
          category: "Carry",
          target_weight_pct: 10.0,
          actual_weight_pct: 8.0,
          drift_pct: -2.0,
          allocation_usd: 20_080,
          tick_pnl_usd: 4.1,
        },
        {
          name: "xsec_alpha_paper",
          category: "Alpha",
          target_weight_pct: 18.5,
          actual_weight_pct: 12.0,
          drift_pct: -6.5,
          allocation_usd: 30_120,
          tick_pnl_usd: -9.4,
        },
        {
          name: "hyperevm_yield_stack",
          category: "Reserve",
          target_weight_pct: 32.5,
          actual_weight_pct: 32.5,
          drift_pct: 0,
          allocation_usd: 81_575,
          tick_pnl_usd: 12.8,
        },
        {
          name: "mm_as_sleeve",
          category: "Sandbox",
          target_weight_pct: 0,
          actual_weight_pct: 0,
          drift_pct: 0,
          allocation_usd: 0,
          tick_pnl_usd: 0,
        },
      ],
    },
    payback: {
      generated_at_utc: "2026-12-08 11:00 UTC",
      primary_strategy_id: "autopilot",
      strategies: [
        {
          strategy_id: "autopilot",
          label_en: "Capital Autopilot ($250k)",
          label_ru: "Автопилот капитала ($250k)",
          category: "Multi-Strategy",
          is_live: false,
          is_experimental: false,
          starting_capital_usd: 250_000,
          current_equity_usd: 251_000,
          net_delta_usd: 1_000,
          net_delta_pct: 0.4,
          gap_to_start_usd: 0,
          profit_above_start_usd: 1_000,
          sunk_entry_fees_usd: 120,
          est_exit_cost_usd: 30,
          total_fee_budget_usd: 150,
          breakeven_required_usd: 0,
          earned_carry_usd: 1_150,
          basis_mtm_usd: 0,
          fees_recovered_pct: 100,
          raw_fees_recovered_pct: 766,
          gross_carry_per_day_usd: 90,
          mgmt_fee_per_day_usd: 1.5,
          net_carry_per_day_usd: 88.5,
          net_carry_per_month_usd: 2_655,
          current_net_apr_pct: 12.9,
          target_working_apr_pct: 10,
          conservative_apr_pct: 5,
          open_positions_count: 14,
          active_notional_usd: 130_000,
          reserve_notional_usd: 81_575,
          days_observed: 5,
          eta_breakeven_days: 0,
          eta_breakeven_date_utc: null,
          eta_target_mode_days: 0,
          status_code: "in_profit",
          status_en: "In profit (+$1,000)",
          status_ru: "В плюсе (+$1,000)",
          history: [
            { date: "2026-12-06", equity_usd: 250_000 },
            { date: "2026-12-07", equity_usd: 250_450 },
            { date: "2026-12-08", equity_usd: 251_000 },
          ],
          forecast_30d: [],
          forecast_90d: [],
        },
        {
          strategy_id: "cex_dex_paper",
          label_en: "CEX×DEX HL×OKX/Bybit ($100k)",
          label_ru: "CEX×DEX HL×OKX/Bybit ($100k)",
          category: "Market Neutral",
          is_live: false,
          is_experimental: false,
          starting_capital_usd: 100_000,
          current_equity_usd: 100_420,
          net_delta_usd: 420,
          net_delta_pct: 0.42,
          gap_to_start_usd: 0,
          profit_above_start_usd: 420,
          sunk_entry_fees_usd: 40,
          est_exit_cost_usd: 20,
          total_fee_budget_usd: 60,
          breakeven_required_usd: 0,
          earned_carry_usd: 480,
          basis_mtm_usd: 0,
          fees_recovered_pct: 100,
          raw_fees_recovered_pct: 800,
          gross_carry_per_day_usd: 44,
          mgmt_fee_per_day_usd: 0,
          net_carry_per_day_usd: 44,
          net_carry_per_month_usd: 1_320,
          current_net_apr_pct: 16.1,
          target_working_apr_pct: 10,
          conservative_apr_pct: 6,
          open_positions_count: 5,
          active_notional_usd: 50_000,
          reserve_notional_usd: 50_000,
          days_observed: 5,
          eta_breakeven_days: 0,
          eta_breakeven_date_utc: null,
          eta_target_mode_days: 0,
          status_code: "in_profit",
          status_en: "In profit (+$420)",
          status_ru: "В плюсе (+$420)",
          history: [],
          forecast_30d: [],
          forecast_90d: [],
        },
        {
          strategy_id: "spot_perp_paper",
          label_en: "Spot + Perp + HLP ($100k)",
          label_ru: "Спот + Перп + HLP ($100k)",
          category: "Market Neutral",
          is_live: false,
          is_experimental: false,
          starting_capital_usd: 100_000,
          current_equity_usd: 99_880,
          net_delta_usd: -120,
          net_delta_pct: -0.12,
          gap_to_start_usd: 120,
          profit_above_start_usd: 0,
          sunk_entry_fees_usd: 120,
          est_exit_cost_usd: 20,
          total_fee_budget_usd: 140,
          breakeven_required_usd: 140,
          earned_carry_usd: 55,
          basis_mtm_usd: -55,
          fees_recovered_pct: 39,
          raw_fees_recovered_pct: 39,
          gross_carry_per_day_usd: 18,
          mgmt_fee_per_day_usd: 0,
          net_carry_per_day_usd: 18,
          net_carry_per_month_usd: 540,
          current_net_apr_pct: 6.6,
          target_working_apr_pct: 11.5,
          conservative_apr_pct: 6,
          open_positions_count: 0,
          active_notional_usd: 0,
          reserve_notional_usd: 99_880,
          days_observed: 5,
          eta_breakeven_days: 7.8,
          eta_breakeven_date_utc: "2026-12-16",
          eta_target_mode_days: 4.5,
          status_code: "recovering",
          status_en: "~7.8d to breakeven",
          status_ru: "~7.8 дн. до нуля",
          history: [],
          forecast_30d: [],
          forecast_90d: [],
        },
        {
          strategy_id: "mm_paper_queue",
          label_en: "Paper MM Queue ($10k)",
          label_ru: "Очередь MM ($10k)",
          category: "Experiments",
          is_live: false,
          is_experimental: true,
          starting_capital_usd: 10_000,
          current_equity_usd: 9_990,
          net_delta_usd: -10,
          net_delta_pct: -0.1,
          gap_to_start_usd: 10,
          profit_above_start_usd: 0,
          sunk_entry_fees_usd: 10,
          est_exit_cost_usd: 0,
          total_fee_budget_usd: 10,
          breakeven_required_usd: 10,
          earned_carry_usd: 0,
          basis_mtm_usd: 0,
          fees_recovered_pct: 0,
          raw_fees_recovered_pct: 0,
          gross_carry_per_day_usd: 0,
          mgmt_fee_per_day_usd: 0,
          net_carry_per_day_usd: -4,
          net_carry_per_month_usd: -120,
          current_net_apr_pct: -14.6,
          target_working_apr_pct: 12,
          conservative_apr_pct: 6,
          open_positions_count: 1,
          active_notional_usd: 500,
          reserve_notional_usd: 0,
          days_observed: 2,
          eta_breakeven_days: null,
          eta_breakeven_date_utc: null,
          eta_target_mode_days: null,
          status_code: "churn_exceeds_carry",
          status_en: "Fees > Carry",
          status_ru: "Комиссии > кэри",
          history: [],
          forecast_30d: [],
          forecast_90d: [],
        },
      ],
      open_positions: [],
      churn_detectors: [
        {
          strategy_id: "cex_dex_paper",
          label_en: "CEX×DEX",
          label_ru: "CEX×DEX",
          days_observed: 5,
          daily_carry_usd: 44,
          daily_fee_burn_usd: 12,
          fee_to_carry_ratio: 0.27,
          verdict: "healthy_carry",
          note_en: "Healthy",
          note_ru: "Здоровый кэри",
          worst_coin: null,
          worst_coin_pnl_usd: null,
          worst_coin_share_pct: null,
          best_coin: "SOL",
          best_coin_pnl_usd: 95,
          recovery_days_at_15pct_apr: 0,
          thin_book_guards_active: true,
          recent_blocked_coins: [],
        },
      ],
      closed_summary: [
        {
          strategy_id: "cex_dex_paper",
          label_en: "CEX×DEX",
          label_ru: "CEX×DEX",
          closed_count: 12,
          paid_back_count: 9,
          payback_hit_rate_pct: 75,
          avg_hold_hours: 12.2,
          realized_net_pnl_usd: 54.09,
        },
      ],
    },
  } as unknown as OverviewPayload;
}

function makeAnalytics(): AnalyticsPayload {
  return {
    generated_at_utc: "2026-12-08 11:00 UTC",
    leaderboard: [
      {
        id: "spot_perp",
        name: "HyperCore Spot+Perp",
        category: "Market Neutral",
        is_benchmark: false,
        is_experimental: false,
        fee_schedule: "0% mgmt",
        equity_usd: 99_880,
        share_price_gross: 0.999,
        share_price_net: 0.9988,
        days_tracked: 5,
        gross_returns: { "7d": null, "30d": null, ytd: -0.1, all_time: -0.1 },
        gross_apy: { "7d": null, "30d": null, ytd: null, all_time: null },
        net_returns: { "7d": null, "30d": null, ytd: -0.12, all_time: -0.12 },
        net_apy: { "7d": null, "30d": null, ytd: null, all_time: null },
        sharpe_gross: null,
        sortino_gross: null,
        sharpe_net: null,
        sortino_net: null,
        max_dd_gross_pct: 0.25,
        max_dd_net_pct: 0.28,
        dd_recovery_days: null,
        positive_days_pct: 60,
        longest_win_streak: 2,
        longest_loss_streak: 1,
        monthly_gross: [],
        monthly_net: [],
        readiness: {
          score_pct: 64,
          tier: "Sandbox",
          recommended_cap_weight_pct: 10,
          axes: { sharpe: 0, drawdown: 100, neutrality: 99, execution: 72, payback: 60, track_record: 35 },
        },
        capacity: { capacity_cap_usd: 500_000, allocated_usd: 100_000, utilization_pct: 20, bottleneck_note: "HL spot depth" },
      },
      {
        id: "xsec_alpha_paper",
        name: "Cross-Sectional 24h Reversal",
        category: "Market Neutral",
        is_benchmark: false,
        is_experimental: false,
        fee_schedule: "maker 1.5 bps",
        equity_usd: 98_500,
        share_price_gross: 0.99,
        share_price_net: 0.985,
        days_tracked: 2,
        gross_returns: { "7d": null, "30d": null, ytd: -1.0, all_time: -1.0 },
        gross_apy: { "7d": null, "30d": null, ytd: null, all_time: null },
        net_returns: { "7d": null, "30d": null, ytd: -1.5, all_time: -1.5 },
        net_apy: { "7d": null, "30d": null, ytd: null, all_time: null },
        sharpe_gross: null,
        sortino_gross: null,
        sharpe_net: null,
        sortino_net: null,
        max_dd_gross_pct: 2.1,
        max_dd_net_pct: 2.4,
        dd_recovery_days: null,
        positive_days_pct: 50,
        longest_win_streak: 1,
        longest_loss_streak: 1,
        monthly_gross: [],
        monthly_net: [],
        readiness: {
          score_pct: 48,
          tier: "Observation",
          recommended_cap_weight_pct: 5,
          axes: { sharpe: 0, drawdown: 92, neutrality: 94, execution: 55, payback: 30, track_record: 14 },
        },
        capacity: { capacity_cap_usd: 300_000, allocated_usd: 30_120, utilization_pct: 10, bottleneck_note: "LIQ30 book" },
      },
      {
        id: "listing_short_paper",
        name: "New-Listing Short (BTC-beta hedged)",
        category: "Event Driven",
        is_benchmark: false,
        is_experimental: true,
        fee_schedule: "taker",
        equity_usd: 50_000,
        share_price_gross: 1.0,
        share_price_net: 1.0,
        days_tracked: 2,
        gross_returns: { "7d": null, "30d": null, ytd: 0, all_time: 0 },
        gross_apy: { "7d": null, "30d": null, ytd: null, all_time: null },
        net_returns: { "7d": null, "30d": null, ytd: 0, all_time: 0 },
        net_apy: { "7d": null, "30d": null, ytd: null, all_time: null },
        sharpe_gross: null,
        sortino_gross: null,
        sharpe_net: null,
        sortino_net: null,
        max_dd_gross_pct: 0,
        max_dd_net_pct: 0,
        dd_recovery_days: null,
        positive_days_pct: 0,
        longest_win_streak: 0,
        longest_loss_streak: 0,
        monthly_gross: [],
        monthly_net: [],
        readiness: {
          score_pct: 51,
          tier: "Sandbox",
          recommended_cap_weight_pct: 0,
          axes: { sharpe: 0, drawdown: 100, neutrality: 95, execution: 70, payback: 50, track_record: 14 },
        },
      },
      {
        id: "bench_btc",
        name: "BTC Benchmark",
        category: "Benchmark",
        is_benchmark: true,
        fee_schedule: "",
        equity_usd: null,
        share_price_gross: null,
        share_price_net: null,
        days_tracked: 365,
        gross_returns: { "7d": 1, "30d": 5, ytd: 10, all_time: 20 },
        gross_apy: { "7d": 1, "30d": 5, ytd: 10, all_time: 20 },
        net_returns: { "7d": 1, "30d": 5, ytd: 10, all_time: 20 },
        net_apy: { "7d": 1, "30d": 5, ytd: 10, all_time: 20 },
        sharpe_gross: 1,
        sortino_gross: 1,
        sharpe_net: 1,
        sortino_net: 1,
        max_dd_gross_pct: 20,
        max_dd_net_pct: 20,
        dd_recovery_days: 30,
        positive_days_pct: 55,
        longest_win_streak: 5,
        longest_loss_streak: 4,
        monthly_gross: [],
        monthly_net: [],
      },
    ],
    curves: {
      cex_dex_paper: {
        id: "cex_dex_paper",
        name: "CEX×DEX",
        category: "Carry",
        is_benchmark: false,
        dates: ["2026-12-06", "2026-12-07", "2026-12-08"],
        gross_shares: [1.0, 1.002, 1.005],
        net_shares: [1.0, 1.0018, 1.0042],
      },
      xsec_alpha_paper: {
        id: "xsec_alpha_paper",
        name: "XSec Alpha",
        category: "Alpha",
        is_benchmark: false,
        dates: ["2026-12-06", "2026-12-07", "2026-12-08"],
        gross_shares: [1.0, 0.995, 0.99],
        net_shares: [1.0, 0.992, 0.985],
      },
    },
    correlation: { ids: [], matrix: [], overlap_days: 0 },
    market_exposure: {},
    risk_exposure: {
      leverage_by_strategy: [
        { id: "xsec_alpha_paper", strategy: "XSec", current_leverage: 1.26, leverage_30d_avg: 1.2, leverage_30d_max: 1.5, net_exposure_pct: 0.45, nav_guard_triggers: 0 },
        { id: "cex_dex_paper", strategy: "CEX×DEX", current_leverage: 0.59, leverage_30d_avg: 0.6, leverage_30d_max: 1.0, net_exposure_pct: 0.01, nav_guard_triggers: 0 },
      ],
      venue_concentration: [],
      asset_tier_concentration: [],
      total_nav_guard_triggers: 0,
    },
  };
}

afterEach(() => {
  window.localStorage.clear();
});

describe("StrategyCatalogTable", () => {
  it("shows fund sleeves without counting the fund itself and restores the list after a search", () => {
    window.localStorage.setItem("hl_desk_lang", "en");
    render(
      <LangProvider>
        <StrategyCatalogTable compact data={makeOverview()} analytics={makeAnalytics()} proMode={false}
          liveTnEquityUsd={null} onOpenModal={vi.fn()} onOpenGuide={vi.fn()} />
      </LangProvider>,
    );
    const list = within(screen.getByTestId("strategy-catalog-table"));
    expect(list.queryByTestId("catalog-row-autopilot")).toBeNull();
    expect(list.queryByTestId("catalog-row-mm_paper_queue")).toBeNull();
    const spot = list.getByTestId("catalog-row-spot_perp");
    expect(spot).toHaveTextContent("8%");
    expect(spot).toHaveTextContent("$20 080");
    fireEvent.change(list.getByRole("searchbox"), { target: { value: "no-such-strategy" } });
    expect(list.getByRole("status")).toHaveTextContent("No matching strategies");
    fireEvent.click(list.getByRole("button", { name: "Reset" }));
    expect(list.getByTestId("catalog-row-spot_perp")).toBeInTheDocument();
  });

  it("unifies payback, leaderboard, and reserve sleeves while deduplicating aliases and isolating Sandbox", () => {
    window.localStorage.setItem("hl_desk_lang", "ru");
    const onOpenModal = vi.fn();
    const onOpenGuide = vi.fn();

    render(
      <LangProvider>
        <StrategyCatalogTable
          data={makeOverview()}
          analytics={makeAnalytics()}
          proMode={false}
          liveTnEquityUsd={1_000}
          onOpenModal={onOpenModal}
          onOpenGuide={onOpenGuide}
        />
      </LangProvider>,
    );

    const coreTable = screen.getByTestId("strategy-catalog-table");
    // Core rows: autopilot, cex_dex_paper, spot_perp (deduped from spot_perp_paper), xsec_alpha_paper, hyperevm_yield_stack
    expect(within(coreTable).getByTestId("catalog-row-autopilot")).toBeInTheDocument();
    expect(within(coreTable).getByTestId("catalog-row-cex_dex_paper")).toBeInTheDocument();
    expect(within(coreTable).getByTestId("catalog-row-spot_perp")).toBeInTheDocument();
    expect(within(coreTable).getByTestId("catalog-row-xsec_alpha_paper")).toBeInTheDocument();
    expect(within(coreTable).getByTestId("catalog-row-hyperevm_yield_stack")).toBeInTheDocument();

    // Benchmarks and Sandbox rows never leak into core table
    expect(within(coreTable).queryByTestId("catalog-row-bench_btc")).not.toBeInTheDocument();
    expect(within(coreTable).queryByTestId("catalog-row-mm_paper_queue")).not.toBeInTheDocument();
    expect(within(coreTable).queryByTestId("catalog-row-listing_short_paper")).not.toBeInTheDocument();

    // Experimental sleeves live inside isolated Sandbox table (mm_as_sleeve deduplicated into mm_paper_queue)
    const sandboxSection = screen.getByTestId("showcase-experiments-section");
    expect(within(sandboxSection).getByTestId("catalog-row-mm_paper_queue")).toBeInTheDocument();
    expect(within(sandboxSection).getByTestId("catalog-row-listing_short_paper")).toBeInTheDocument();
    expect(within(sandboxSection).queryByTestId("catalog-row-mm_as_sleeve")).not.toBeInTheDocument();

    // Clicking Details on spot_perp opens normalized detail modal
    const spotRow = within(coreTable).getByTestId("catalog-row-spot_perp");
    fireEvent.click(within(spotRow).getByRole("button", { name: "Подробнее →" }));
    expect(onOpenModal).toHaveBeenCalledWith("spot_perp", "performance");
  });

  it("supports sorting, filtering, search, inline dossier expansion, and PRO quant columns", () => {
    window.localStorage.setItem("hl_desk_lang", "en");
    const onOpenModal = vi.fn();

    render(
      <LangProvider>
        <StrategyCatalogTable
          data={makeOverview()}
          analytics={makeAnalytics()}
          proMode
          liveTnEquityUsd={1_000}
          onOpenModal={onOpenModal}
          onOpenGuide={() => undefined}
        />
      </LangProvider>,
    );

    const coreTable = screen.getByTestId("strategy-catalog-table");
    // PRO mode exposes Sharpe and Leverage columns + honest warmup indicator
    expect(within(coreTable).getByText("Sharpe / Win%")).toBeInTheDocument();
    expect(within(coreTable).getByText("Lev / Net Δ")).toBeInTheDocument();
    expect(within(coreTable).getByText("Warmup 2/14d")).toBeInTheDocument();
    expect(within(coreTable).getByText("1.26x")).toBeInTheDocument();

    // Expand inline dossier on CEXxDEX row
    fireEvent.click(within(coreTable).getByTestId("catalog-row-cex_dex_paper"));
    const dossier = within(coreTable).getByTestId("strategy-dossier-cex_dex_paper");
    expect(within(dossier).getByText("Carry > Fees")).toBeInTheDocument();
    expect(within(dossier).getByText(/12 · 75%/)).toBeInTheDocument();

    // Sort by APR descending -> CEXxDEX (16.1%) comes before Autopilot (12.9%) and Spot+Perp (6.6%)
    fireEvent.click(within(coreTable).getByRole("button", { name: /APR \/ Pace/i }));
    const dataRows = Array.from(coreTable.querySelectorAll("tbody tr[data-testid^='catalog-row-']"));
    expect(dataRows[0]).toHaveAttribute("data-testid", "catalog-row-cex_dex_paper");

    // Filter by "With Positions" -> Spot+Perp (0 pos) disappears while CEXxDEX (5 pos) remains
    fireEvent.click(screen.getByRole("button", { name: "With Positions" }));
    expect(within(coreTable).queryByTestId("catalog-row-spot_perp")).not.toBeInTheDocument();
    expect(within(coreTable).getByTestId("catalog-row-cex_dex_paper")).toBeInTheDocument();

    // Search filters cleanly and Reset restores everything
    fireEvent.change(screen.getByRole("searchbox", { name: "Search strategy catalog" }), {
      target: { value: "Autopilot" },
    });
    expect(within(coreTable).getByTestId("catalog-row-autopilot")).toBeInTheDocument();
    expect(within(coreTable).queryByTestId("catalog-row-cex_dex_paper")).not.toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "Reset" }));
    expect(within(coreTable).getByTestId("catalog-row-spot_perp")).toBeInTheDocument();
  });
});
