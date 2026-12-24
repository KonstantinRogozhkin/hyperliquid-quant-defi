import { fireEvent, render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";
import App from "../App";
import { EquityCurveChart, MultiSeriesChart, PaybackFanChart } from "../components/Charts";
import { PortfolioWorkspace } from "../components/PortfolioWorkspace";
import { LangProvider } from "../i18n";
import type { OverviewPayload, PaybackOpenPositionRow } from "../types";
import { UI_FEATURES } from "../uiMode";

/** The build ships with Simple mode switched off; tests of the Simple shell turn it on. */
function enableSimpleMode() {
  UI_FEATURES.simpleMode = true;
  window.localStorage.setItem("hl_desk_ui_mode", "simple");
}

afterEach(() => {
  UI_FEATURES.simpleMode = false;
});

function makeDeal(overrides: Partial<PaybackOpenPositionRow> = {}): PaybackOpenPositionRow {
  return {
    strategy_id: "spot_perp_paper",
    strategy_label_en: "Spot + Perp Carry",
    strategy_label_ru: "Спот + Перп",
    symbol: "HYPE",
    direction: "Long Spot / Short Perp",
    notional_usd: 30_000,
    hours_held: 18,
    entry_plus_exit_cost_usd: 28,
    earned_carry_usd: 110,
    basis_mtm_usd: 12,
    net_pnl_usd: 94,
    payback_pct: 100,
    eta_breakeven_hours: null,
    carry_per_day_usd: 24.5,
    live_apr_pct: 29.8,
    status_code: "in_profit",
    status_en: "In profit",
    status_ru: "В плюсе",
    ...overrides,
  };
}

function makeRichOverview(): OverviewPayload {
  return {
    generated_at_utc: "2026-12-08 12:00 UTC",
    build_info: { service: "hl-backend", sha: "abc12345", built_at: "2026-12-08T11:50:00Z" },
    autopilot: {
      starting_capital_usd: 250_000,
      gross_equity_usd: 252_600,
      net_equity_usd: 252_410,
      gross_share_price: 1.0104,
      net_share_price: 1.0096,
      hwm_net_share_price: 1.0096,
      gross_return_pct: 1.04,
      net_return_pct: 0.96,
      cum_mgmt_fee_usd: 80,
      cum_perf_fee_usd: 0,
      cum_rebalance_cost_usd: 110,
      sleeves: [
        {
          name: "spot_perp",
          category: "Carry",
          target_weight_pct: 40,
          actual_weight_pct: 40,
          drift_pct: 0,
          allocation_usd: 100_000,
          tick_pnl_usd: 25,
        },
        {
          name: "hip3_paper",
          category: "Carry",
          target_weight_pct: 30,
          actual_weight_pct: 30,
          drift_pct: 0,
          allocation_usd: 75_000,
          tick_pnl_usd: 19,
        },
        {
          name: "hlp_savings_reserve",
          category: "Reserve",
          target_weight_pct: 30,
          actual_weight_pct: 30,
          drift_pct: 0,
          allocation_usd: 75_000,
          tick_pnl_usd: 11,
        },
      ],
    },
    payback: {
      generated_at_utc: "2026-12-08 12:00 UTC",
      primary_strategy_id: "autopilot",
      strategies: [
        {
          strategy_id: "autopilot",
          label_en: "Capital Autopilot ($250k)",
          label_ru: "Автопилот капитала ($250k)",
          category: "Master",
          is_live: false,
          starting_capital_usd: 250_000,
          current_equity_usd: 252_410,
          net_delta_usd: 2_410,
          net_delta_pct: 0.96,
          gap_to_start_usd: 0,
          profit_above_start_usd: 2_410,
          sunk_entry_fees_usd: 120,
          est_exit_cost_usd: 40,
          total_fee_budget_usd: 160,
          breakeven_required_usd: 0,
          earned_carry_usd: 2_570,
          basis_mtm_usd: 0,
          fees_recovered_pct: 100,
          raw_fees_recovered_pct: 100,
          gross_carry_per_day_usd: 150,
          mgmt_fee_per_day_usd: 6.8,
          net_carry_per_day_usd: 143.2,
          net_carry_per_month_usd: 4_296,
          current_net_apr_pct: 20.9,
          target_working_apr_pct: 22,
          conservative_apr_pct: 12,
          open_positions_count: 3,
          active_notional_usd: 175_000,
          reserve_notional_usd: 75_000,
          eta_breakeven_days: 0,
          eta_breakeven_date_utc: null,
          eta_target_mode_days: 0,
          status_code: "in_profit",
          status_en: "In profit (+$2,410)",
          status_ru: "В плюсе (+$2,410)",
          history: [
            { date: "2026-12-06", equity_usd: 250_000, net_delta_usd: 0 },
            { date: "2026-12-07", equity_usd: 251_200, net_delta_usd: 1_200 },
            { date: "2026-12-08", equity_usd: 252_410, net_delta_usd: 2_410 },
          ],
          forecast_30d: [],
          forecast_90d: [],
        },
        {
          strategy_id: "spot_perp_paper",
          label_en: "Spot + Perp Carry",
          label_ru: "Спот + Перп",
          category: "Carry",
          is_live: false,
          starting_capital_usd: 100_000,
          current_equity_usd: 101_100,
          net_delta_usd: 1_100,
          net_delta_pct: 1.1,
          gap_to_start_usd: 0,
          profit_above_start_usd: 1_100,
          sunk_entry_fees_usd: 40,
          est_exit_cost_usd: 15,
          total_fee_budget_usd: 55,
          breakeven_required_usd: 0,
          earned_carry_usd: 1_155,
          basis_mtm_usd: 0,
          fees_recovered_pct: 100,
          raw_fees_recovered_pct: 100,
          gross_carry_per_day_usd: 50,
          mgmt_fee_per_day_usd: 0,
          net_carry_per_day_usd: 50,
          net_carry_per_month_usd: 1_500,
          current_net_apr_pct: 18.2,
          target_working_apr_pct: 18,
          conservative_apr_pct: 10,
          open_positions_count: 1,
          active_notional_usd: 30_000,
          reserve_notional_usd: 70_000,
          eta_breakeven_days: 0,
          eta_breakeven_date_utc: null,
          eta_target_mode_days: 0,
          status_code: "in_profit",
          status_en: "In profit",
          status_ru: "В плюсе",
          history: [],
          forecast_30d: [],
          forecast_90d: [],
        },
      ],
      open_positions: [
        makeDeal(),
        makeDeal({
          strategy_id: "hip3_paper",
          strategy_label_en: "HIP-3 Cross-Builder",
          strategy_label_ru: "HIP-3 Билдеры",
          symbol: "NVDA",
          direction: "Short xyz:NVDA / Long flx:NVDA",
          notional_usd: 50_000,
          carry_per_day_usd: 42.0,
          live_apr_pct: 31.2,
          net_pnl_usd: 215,
          payback_pct: 85,
          status_en: "Recovering",
          status_ru: "Отбивается",
        }),
        makeDeal({
          strategy_id: "autopilot",
          strategy_label_en: "HLP Reserve",
          strategy_label_ru: "Резерв HLP",
          symbol: "HLP Vault",
          direction: "HLP Passive Reserve",
          notional_usd: 75_000,
          carry_per_day_usd: 22.0,
          live_apr_pct: 10.7,
          net_pnl_usd: 40,
          payback_pct: 100,
          status_en: "Active",
          status_ru: "Активна",
        }),
      ],
      churn_detectors: [],
    },
  } as unknown as OverviewPayload;
}

describe("Stage 2 UX: Command Palette, Home Sparkline & Engines, Interactive Portfolio Deals", () => {
  it("opens Command Palette via Cmd+K, searches bilingual routes/deals, and navigates via keyboard", async () => {
    enableSimpleMode();
    const overview = makeRichOverview();
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
      if (url.includes("/api/v1/overview")) {
        return new Response(JSON.stringify(overview), { status: 200, headers: { "Content-Type": "application/json" } });
      }
      if (url.includes("/build-info.json")) {
        return new Response(JSON.stringify({ service: "hl-frontend", sha: "abc12345", built_at: "" }), { status: 200 });
      }
      if (url.includes("/api/v1/analytics")) {
        return new Response(JSON.stringify({ generated_at_utc: overview.generated_at_utc, leaderboard: [], curves: {} }), {
          status: 200,
        });
      }
      return new Response(JSON.stringify({ authenticated: false }), { status: 200 });
    });

    const user = userEvent.setup();
    render(<App />);
    await screen.findByTestId("home-workspace");

    const more = screen.getByRole("button", { name: "Open navigation menu" });
    await user.click(more);
    expect(more).toHaveAttribute("aria-expanded", "true");
    expect(screen.getByRole("button", { name: "Close menu" })).toHaveFocus();
    await user.keyboard("{Escape}");
    expect(more).toHaveFocus();
    expect(more).toHaveAttribute("aria-expanded", "false");
    expect(screen.queryByTestId("home-top-portfolios")).toBeNull();

    // Daily equity history and allocated strategies use readable labels.
    expect(screen.getByTestId("simple-home")).toBeInTheDocument();
    expect(screen.getByRole("img", { name: "Autopilot fund equity since launch, UTC" })).toBeInTheDocument();
    const enginesSec = screen.getByTestId("home-active-engines");
    expect(within(enginesSec).getByText("Spot + Perp Cash-and-Carry")).toBeInTheDocument();
    expect(within(enginesSec).getByText("HLP Community Vault Reserve")).toBeInTheDocument();
    expect(within(enginesSec).queryByText("hlp_savings_reserve")).not.toBeInTheDocument();

    // Open Command Palette via Ctrl+K
    await user.keyboard("{Control>}k{/Control}");
    const palette = await screen.findByTestId("command-palette");
    const searchInput = within(palette).getByRole("searchbox");
    expect(searchInput).toHaveFocus();

    // Search for System Health & navigate via Enter
    await user.type(searchInput, "cron");
    expect(within(palette).getByText("System Health & Background Jobs")).toBeInTheDocument();
    await user.keyboard("{Enter}");

    expect(screen.queryByTestId("command-palette")).not.toBeInTheDocument();
    expect(await screen.findByTestId("system-workspace")).toBeInTheDocument();
    expect(window.location.pathname).toBe("/ops/system");

    // Reopen via topbar button and close on Escape
    await user.click(screen.getByTestId("cmdk-trigger"));
    expect(await screen.findByTestId("command-palette")).toBeInTheDocument();
    await user.keyboard("{Escape}");
    expect(screen.queryByTestId("command-palette")).not.toBeInTheDocument();
  });

  it("filters, searches, sorts Active Deals and updates Totals footer in PortfolioWorkspace", async () => {
    const overview = makeRichOverview();
    const payback = overview.payback!;
    payback.fund_positions = payback.open_positions.map((d, i) => ({
      ...d,
      strategy_id: ["spot_perp", "hip3_paper", "hlp_savings_reserve"][i],
      category: i === 2 ? "reserve" : "spread",
      side: null,
      carry_payback_pct: d.payback_pct,
      sleeve_weight_pct: 30,
      sleeve_allocation_usd: d.notional_usd,
      fund_scale: 1,
    }));
    const user = userEvent.setup();
    render(
      <LangProvider>
        <PortfolioWorkspace
          data={overview}
          proMode={false}
          accountScope="demo"
          standaloneFundMode
          onAccountScopeChange={() => undefined}
          onNavigateRadar={() => undefined}
          onNavigateStrategies={() => undefined}
        />
      </LangProvider>,
    );

    const toolbar = screen.getByTestId("deals-toolbar");
    const totalRow = screen.getByTestId("deals-total-row");
    expect(totalRow).toHaveTextContent("Total (deals: 2, reserves: 1)");
    expect(totalRow).toHaveTextContent("$155 000");

    // Sort by Net PnL descending -> NVDA ($215) moves to row 0
    await user.selectOptions(within(toolbar).getByLabelText("Sort open deals"), "pnl_desc");
    let dealRows = document.querySelectorAll("tr.deal-row");
    expect(dealRows[0]).toHaveTextContent("NVDA");

    // Filter by Reserves category -> only HLP Vault remains
    await user.click(within(toolbar).getByRole("button", { name: /Reserves \(1\)/i }));
    dealRows = document.querySelectorAll("tr.deal-row");
    expect(dealRows).toHaveLength(1);
    expect(dealRows[0]).toHaveTextContent("HLP Vault");

    // Reset restores all 3 deals, then text search narrows to HYPE
    await user.click(within(toolbar).getByRole("button", { name: "Reset" }));
    expect(document.querySelectorAll("tr.deal-row")).toHaveLength(3);

    await user.type(within(toolbar).getByRole("searchbox", { name: "Search open deals" }), "hype");
    dealRows = document.querySelectorAll("tr.deal-row");
    expect(dealRows).toHaveLength(1);
    expect(dealRows[0]).toHaveTextContent("HYPE");
  });

  it("renders interactive hover crosshairs and readouts on MultiSeriesChart, EquityCurveChart, and PaybackFanChart", () => {
    const { container } = render(
      <LangProvider>
        <div>
          <MultiSeriesChart
            dates={["2026-12-01", "2026-12-02", "2026-12-03"]}
            series={[
              { id: "ap", name: "Autopilot", color: "#10b981", values: [0, 1.25, 2.5] },
              { id: "btc", name: "BTC", color: "#f59e0b", values: [0, -1.0, -3.0] },
            ]}
          />
          <EquityCurveChart values={[10_000, 10_150, 10_320]} initialValue={10_000} />
          <PaybackFanChart
            startingCapitalUsd={250_000}
            etaDays={10}
            etaDateUtc="2026-12-18"
            history={[
              { date: "2026-12-06", equity_usd: 249_800 },
              { date: "2026-12-08", equity_usd: 249_950 },
            ]}
            forecast={[
              { day_offset: 0, date: "2026-12-08", current_pace_usd: 249_950, target_mode_usd: 249_950, conservative_usd: 249_950 },
              { day_offset: 30, date: "2027-01-07", current_pace_usd: 253_500, target_mode_usd: 254_200, conservative_usd: 251_800 },
            ]}
          />
        </div>
      </LangProvider>,
    );

    const svgs = container.querySelectorAll("svg");
    svgs.forEach((svg) => {
      vi.spyOn(svg, "getBoundingClientRect").mockReturnValue({
        left: 0,
        top: 0,
        width: 800,
        height: 220,
        right: 800,
        bottom: 220,
        x: 0,
        y: 0,
        toJSON: () => ({}),
      });
    });

    // MultiSeriesChart hover shows crosshair and exact % readout, then clears on leave
    const multiSvg = screen.getByRole("img", { name: "Multi-strategy cumulative performance chart" });
    fireEvent.mouseMove(multiSvg, { clientX: 780, clientY: 100 });
    expect(screen.getByTestId("chart-crosshair")).toBeInTheDocument();
    expect(screen.getByTestId("chart-hover-readout")).toHaveTextContent("Autopilot:");
    expect(screen.getByTestId("chart-hover-readout")).toHaveTextContent("+2.5%");
    fireEvent.mouseLeave(multiSvg);
    expect(screen.queryByTestId("chart-hover-readout")).not.toBeInTheDocument();

    // EquityCurveChart hover shows tick & whole-dollar equity readout
    const eqSvg = screen.getByRole("img", { name: "Equity curve" });
    fireEvent.mouseMove(eqSvg, { clientX: 400, clientY: 60 });
    expect(screen.getByTestId("equity-hover-marker")).toBeInTheDocument();
    expect(screen.getByTestId("equity-hover-readout")).toHaveTextContent("$10 150");
    fireEvent.mouseLeave(eqSvg);
    expect(screen.queryByTestId("equity-hover-readout")).not.toBeInTheDocument();

    // PaybackFanChart hover on forecast side shows target / current / conservative readout
    const fanSvg = screen.getByRole("img", { name: /Capital trajectory and forecast fan chart/i });
    fireEvent.mouseMove(fanSvg, { clientX: 760, clientY: 100 });
    expect(screen.getByTestId("fan-crosshair")).toBeInTheDocument();
    expect(screen.getByTestId("fan-hover-readout")).toHaveTextContent("$254 200");
    fireEvent.mouseLeave(fanSvg);
    expect(screen.queryByTestId("fan-hover-readout")).not.toBeInTheDocument();
  });

  it("toggles and persists collapsible desktop sidebar and applies 1-click Market Scanner presets", async () => {
    enableSimpleMode();
    const overview = makeRichOverview();
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
      if (url.includes("/api/v1/overview")) {
        return new Response(JSON.stringify(overview), { status: 200, headers: { "Content-Type": "application/json" } });
      }
      if (url.includes("/build-info.json")) {
        return new Response(JSON.stringify({ service: "hl-frontend", sha: "abc12345", built_at: "" }), { status: 200 });
      }
      if (url.includes("/api/v1/analytics")) {
        return new Response(JSON.stringify({ generated_at_utc: overview.generated_at_utc, leaderboard: [], curves: {} }), {
          status: 200,
        });
      }
      if (url.includes("/api/v1/live/arb-spreads")) {
        return new Response(
          JSON.stringify({
            observed_at_utc: "2026-12-08 12:00:00 UTC",
            observed_at_ms: 1796731200000,
            cache_hit: false,
            cache_age_s: 0,
            cache_ttl_s: 4,
            hl_markets_count: 150,
            venues_ok: ["hyperliquid", "binance", "lighter"],
            venues_failed: {},
            total_candidates: 2,
            count: 2,
            rows: [
              {
                coin: "SOL",
                venue: "binance",
                venue_label: "Binance",
                venue_type: "CEX",
                direction: "Short HL / Long Binance",
                short_hl: true,
                hl_mark_px: 200,
                venue_mark_px: 199.8,
                favorable_basis_bps: 10,
                hl_apr_pct: 45,
                venue_apr_pct: 10,
                spread_apr_pct: 35,
                rt_cost_bps: 14,
                breakeven_hours: 3.5,
                hl_vol_m: 120,
                venue_vol_m: 400,
                hl_oi_m: 80,
                venue_oi_m: 200,
                quality_score: 88,
                risk_flags: [],
              },
              {
                coin: "MEME",
                venue: "lighter",
                venue_label: "Lighter",
                venue_type: "DEX",
                direction: "Short HL / Long Lighter",
                short_hl: true,
                hl_mark_px: 1,
                venue_mark_px: 0.95,
                favorable_basis_bps: -40,
                hl_apr_pct: 60,
                venue_apr_pct: 5,
                spread_apr_pct: 55,
                rt_cost_bps: 14,
                breakeven_hours: 2.2,
                hl_vol_m: 0.5,
                venue_vol_m: 0.2,
                hl_oi_m: 0.3,
                venue_oi_m: 0.1,
                quality_score: 20,
                risk_flags: ["ORACLE_DECOUPLING"],
              },
            ],
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      return new Response(JSON.stringify({ authenticated: false }), { status: 200 });
    });

    const user = userEvent.setup();
    render(<App />);
    await screen.findByTestId("home-workspace");

    // Collapse desktop sidebar & verify persistence
    const collapseBtn = screen.getByTestId("sidebar-collapse-btn");
    await user.click(collapseBtn);
    expect(collapseBtn).toHaveAttribute("aria-pressed", "true");
    expect(window.localStorage.getItem("hl_desk_sidebar_collapsed")).toBe("1");

    // Navigate to Market Radar even while sidebar is collapsed
    const nav = screen.getByRole("navigation", { name: /Dashboard sections/i });
    await user.click(within(nav).getByRole("button", { name: /Market Radar/i }));
    const spreadsSec = await screen.findByTestId("live-arb-spreads-section");
    expect(await within(spreadsSec).findByText("MEME")).toBeInTheDocument();

    // Apply "⭐ Best Clean (1/coin)" preset -> hides ORACLE_DECOUPLING MEME trap, keeps clean SOL
    await user.click(within(spreadsSec).getByRole("button", { name: /Filters/ }));
    expect(within(spreadsSec).getByRole("option", { name: "Binance" })).toBeInTheDocument();
    const presets = within(spreadsSec).getByTestId("scanner-presets");
    await user.click(within(presets).getByRole("button", { name: /Best Clean/i }));
    expect(within(spreadsSec).queryByText("MEME")).not.toBeInTheDocument();
    expect(within(spreadsSec).getByText("SOL")).toBeInTheDocument();
  });

  it("handles PR #164 review regressions: reserve sleeve filter, Cmd+K deal >20 reveal, hasDetailModal=false routing, and focused Esc Enter", async () => {
    const overview = makeRichOverview();
    // 1. Clicking HLP reserve sleeve chip filters to the HLP reserve row emitted under strategy_id="autopilot"
    const user = userEvent.setup();
    const { unmount } = render(
      <LangProvider>
        <PortfolioWorkspace
          data={overview}
          proMode={false}
          accountScope="demo"
          standaloneFundMode
          onAccountScopeChange={() => undefined}
          onNavigateRadar={() => undefined}
          onNavigateStrategies={() => undefined}
        />
      </LangProvider>,
    );

    await user.click(screen.getByRole("button", { name: /HLP Community Vault Reserve 30%/i }));
    let dealRows = document.querySelectorAll("tr.deal-row");
    expect(dealRows).toHaveLength(1);
    expect(dealRows[0]).toHaveTextContent("HLP Vault");
    unmount();

    // 2. Cmd+K selecting deal #25 (beyond initial 20-row cap) expands list and opens PositionSpreadModal
    const manyDeals = Array.from({ length: 25 }, (_, i) =>
      makeDeal({ symbol: `COIN${i + 1}`, direction: "Long Spot / Short Perp" }),
    );
    const manyOverview = {
      ...overview,
      payback: { ...overview.payback!, open_positions: manyDeals },
    } as OverviewPayload;

    const requestedUrls: string[] = [];
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
      requestedUrls.push(url);
      if (url.includes("/api/v1/overview")) {
        return new Response(JSON.stringify(manyOverview), { status: 200, headers: { "Content-Type": "application/json" } });
      }
      if (url.includes("/api/v1/positions/spread-history")) {
        return new Response(
          JSON.stringify({
            strategy_id: "spot_perp_paper",
            symbol: "COIN25",
            kind: "funding_arb",
            legs: [],
            points: [],
            sources: [],
            warnings: [],
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      if (url.includes("/build-info.json")) {
        return new Response(JSON.stringify({ service: "hl-frontend", sha: "abc12345", built_at: "" }), { status: 200 });
      }
      if (url.includes("/api/v1/analytics")) {
        return new Response(JSON.stringify({ generated_at_utc: overview.generated_at_utc, leaderboard: [], curves: {} }), {
          status: 200,
        });
      }
      return new Response(JSON.stringify({ authenticated: false }), { status: 200 });
    });

    render(<App />);
    await screen.findByTestId("home-workspace");

    // 3. Focusing Esc button inside Cmd+K and pressing Enter closes the palette (does not activate item 0)
    await user.click(screen.getByTestId("cmdk-trigger"));
    const palette1 = await screen.findByTestId("command-palette");
    const escBtn = within(palette1).getByRole("button", { name: "Esc" });
    escBtn.focus();
    await user.keyboard("{Enter}");
    expect(screen.queryByTestId("command-palette")).not.toBeInTheDocument();
    expect(window.location.pathname).toBe("/");

    // 4. Selecting hasDetailModal=false reserve guide routes to /strategies/guide without fetching /api/v1/strategies/*
    await user.click(screen.getByTestId("cmdk-trigger"));
    const palette2 = await screen.findByTestId("command-palette");
    await user.type(within(palette2).getByRole("searchbox"), "HLP Community Vault");
    await user.keyboard("{Enter}");
    expect(await screen.findByTestId("strategy-guide-section")).toBeInTheDocument();
    expect(window.location.pathname).toBe("/strategies/guide");
    expect(requestedUrls.some((u) => u.includes("/api/v1/strategies/hlp_savings_reserve"))).toBe(false);

    // Now pick deal #25 from Cmd+K -> opens PortfolioWorkspace with PositionSpreadModal on COIN25
    await user.click(screen.getByTestId("cmdk-trigger"));
    const palette3 = await screen.findByTestId("command-palette");
    await user.type(within(palette3).getByRole("searchbox"), "COIN25");
    await user.keyboard("{Enter}");
    const dialog = await screen.findByRole("dialog");
    expect(within(dialog).getByRole("heading", { name: "COIN25" })).toBeInTheDocument();
  });

  it("matches Crisis CTA sleeve legs emitted under autopilot and scales Home engine daily carry by allocation", async () => {
    const base = makeRichOverview();
    const withCta: OverviewPayload = {
      ...base,
      autopilot: {
        ...base.autopilot!,
        sleeves: [
          {
            name: "spot_perp",
            category: "Carry",
            target_weight_pct: 10,
            actual_weight_pct: 10,
            drift_pct: 0,
            allocation_usd: 10_000,
            tick_pnl_usd: 5,
          },
          {
            name: "crisis_cta",
            category: "Hedge",
            target_weight_pct: 10,
            actual_weight_pct: 10,
            drift_pct: 0,
            allocation_usd: 25_000,
            tick_pnl_usd: 4,
          },
        ],
      },
      payback: {
        ...base.payback!,
        strategies: [
          base.payback!.strategies[0],
          {
            ...base.payback!.strategies[1],
            current_equity_usd: 100_000,
            net_carry_per_day_usd: 50,
          },
        ],
        open_positions: [
          makeDeal(),
          makeDeal({
            strategy_id: "autopilot",
            strategy_label_en: "Crisis CTA",
            strategy_label_ru: "Кризисный CTA",
            symbol: "BTC (CTA)",
            direction: "Short BTC Perp",
          }),
        ],
      },
    };

    const user = userEvent.setup();
    const { unmount } = render(
      <LangProvider>
        <PortfolioWorkspace
          data={withCta}
          proMode={false}
          accountScope="demo"
          standaloneFundMode
          onAccountScopeChange={() => undefined}
          onNavigateRadar={() => undefined}
          onNavigateStrategies={() => undefined}
        />
      </LangProvider>,
    );

    await user.click(screen.getAllByRole("button", { name: /Crisis.*10%/i })[0]);
    const rows = document.querySelectorAll("tr.deal-row");
    expect(rows).toHaveLength(1);
    expect(rows[0]).toHaveTextContent("BTC (CTA)");
    unmount();

    // Home Active Engine card scales $50/d standalone carry on $100k strategy down to $5.00/d for $10k allocation
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
      if (url.includes("/api/v1/overview")) {
        return new Response(JSON.stringify(withCta), { status: 200, headers: { "Content-Type": "application/json" } });
      }
      if (url.includes("/build-info.json")) {
        return new Response(JSON.stringify({ service: "hl-frontend", sha: "abc12345", built_at: "" }), { status: 200 });
      }
      if (url.includes("/api/v1/analytics")) {
        return new Response(JSON.stringify({ generated_at_utc: withCta.generated_at_utc, leaderboard: [], curves: {} }), {
          status: 200,
        });
      }
      return new Response(JSON.stringify({ authenticated: false }), { status: 200 });
    });

    render(<App />);
    const engines = await screen.findByTestId("home-active-engines");
    expect(within(engines).getByText(/\+\$5\/d/)).toBeInTheDocument();
    expect(within(engines).queryByText(/\+\$50\/d/)).not.toBeInTheDocument();
  });
});
