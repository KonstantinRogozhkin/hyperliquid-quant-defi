import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";
import { LivePnlBoard } from "../components/LivePnlBoard";
import { LangProvider } from "../i18n";
import { pathToRoute, routeToPath } from "../routes";
import type { OverviewPayload } from "../types";

function makeOverview(): OverviewPayload {
  return {
    generated_at_utc: "2026-12-09 14:55 UTC",
    autopilot: {
      starting_capital_usd: 250_000,
      gross_equity_usd: 250_108.65,
      net_equity_usd: 250_065.94,
      gross_share_price: 1.0004,
      net_share_price: 1.0003,
      hwm_net_share_price: 1.005,
      gross_return_pct: 0.04,
      net_return_pct: 0.03,
      cum_mgmt_fee_usd: 42.69,
      cum_perf_fee_usd: 0,
      cum_rebalance_cost_usd: 63.99,
      observed_at_utc: "2026-12-09 12:40 UTC",
      sleeves: [
        {
          name: "hyperevm_yield_stack",
          category: "Yield",
          target_weight_pct: 36.1,
          actual_weight_pct: 37.1,
          drift_pct: 1.0,
          allocation_usd: 92_771,
          tick_pnl_usd: 12.4,
        },
        {
          name: "xs_funding_vr_paper",
          category: "XSec",
          target_weight_pct: 10.0,
          actual_weight_pct: 8.5,
          drift_pct: -1.5,
          allocation_usd: 21_203,
          tick_pnl_usd: 95.2,
        },
        {
          name: "cex_dex_paper",
          category: "Carry",
          target_weight_pct: 18.0,
          actual_weight_pct: 21.9,
          drift_pct: 3.9,
          allocation_usd: 54_652,
          tick_pnl_usd: 8.1,
        },
        {
          name: "metamodel_paper",
          category: "Sandbox",
          target_weight_pct: 0.0,
          actual_weight_pct: 0.0,
          drift_pct: 0.0,
          allocation_usd: 0,
          tick_pnl_usd: 0,
        },
      ],
      risk_telemetry: {
        gross_leverage: 1.2,
        leverage_30d_avg: 1.1,
        leverage_30d_max: 1.4,
        net_directional_exposure_pct: 0.3,
        directional_sleeve_pct: 4.9,
        reserve_sleeve_pct: 37.2,
        max_weight_drift_pct: 3.9,
        rebalanced_this_tick: false,
        portable_alpha: {
          active: true,
          reason: "full_target",
          overlay_total_weight_pct: 6.34,
          overlay_total_usd: 15_858,
          cum_overlay_net_pnl_usd: 292.39,
          zero_netting_margin_util_pct: 19.77,
          zero_netting_stressed_mmr_x: 27.36,
        },
      },
    },
  };
}

function makeMockFetch() {
  return vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
    const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
    if (url.includes("/api/v1/autopilot/attribution")) {
      const is7d = url.includes("window=7d");
      return new Response(
        JSON.stringify({
          window: is7d ? "7d" : "24h",
          master_net_pnl_itd_usd: 65.94,
          window_pnl_usd: is7d ? 812.4 : 429.55,
          window_turnover_usd: 194_347.89,
          window_rebalance_cost_usd: 7.19,
          lookthrough: {
            expected_blended_net_apr_pct: 14.22,
            net_btc_beta: -0.0033,
            lookthrough_idle_cash_pct: 0.68,
          },
          sleeves: [
            { sleeve: "hyperevm_yield_stack", actual_weight_pct: 37.1, target_weight_pct: 36.1, pnl_itd_usd: 60.16 },
            { sleeve: "xs_funding_vr_paper", actual_weight_pct: 8.5, target_weight_pct: 10.0, pnl_itd_usd: 914.3 },
            { sleeve: "cex_dex_paper", actual_weight_pct: 21.9, target_weight_pct: 18.0, pnl_itd_usd: 71.26 },
          ],
          rebalances: [
            { date: "2026-12-09 04:40 UTC", turnover_usd: 84_844, cost_usd: 0.99 },
          ],
          rebalance_reasons: { deadband_drift: 90, regime_shift: 37 },
        }),
        { status: 200, headers: { "Content-Type": "application/json" } },
      );
    }
    if (url.includes("/api/v1/trades") && url.includes("status=closed")) {
      return new Response(
        JSON.stringify({
          window: "24h",
          status: "closed",
          count: 3,
          total_available: 3,
          summary_by_strategy: {},
          trades: [
            {
              strategy_id: "xs_funding_vr_paper",
              symbol: "LIT",
              net_pnl_usd: 1227.38,
              funding_pnl_usd: 39.65,
              round_trip_cost_usd: 25.97,
              hold_hours: 18.0,
              exit_reason: "rebalance",
            },
            {
              strategy_id: "xs_funding_vr_paper",
              symbol: "ONDO",
              net_pnl_usd: -200.0,
              funding_pnl_usd: -4.0,
              round_trip_cost_usd: 5.0,
              hold_hours: 6.0,
              exit_reason: "signal_flip",
            },
            {
              strategy_id: "cex_dex_paper",
              symbol: "PAXG",
              net_pnl_usd: 15.5,
              funding_pnl_usd: 22.0,
              round_trip_cost_usd: 6.5,
              hold_hours: 24.0,
              exit_reason: "below_exit_threshold",
            },
          ],
        }),
        { status: 200, headers: { "Content-Type": "application/json" } },
      );
    }
    if (url.includes("/api/v1/trades") && url.includes("status=open")) {
      return new Response(
        JSON.stringify({
          window: "itd",
          status: "open",
          count: 2,
          total_available: 2,
          summary_by_strategy: {},
          trades: [
            { strategy_id: "xs_funding_vr_paper", symbol: "BTC", net_pnl_usd: 185.0 },
            { strategy_id: "cex_dex_paper", symbol: "ETH", net_pnl_usd: -12.5 },
          ],
        }),
        { status: 200, headers: { "Content-Type": "application/json" } },
      );
    }
    return new Response("Not found", { status: 404 });
  });
}

afterEach(() => {
  vi.restoreAllMocks();
});

describe("LivePnlBoard", () => {
  it("renders Autopilot KPI strip, sortable strategy PnL rows, totals, and top trade insights", async () => {
    window.localStorage.setItem("hl_desk_lang", "en");
    const fetchSpy = makeMockFetch();
    const user = userEvent.setup();

    const onOpenStrategy = vi.fn();
    render(
      <LangProvider>
        <LivePnlBoard data={makeOverview()} proMode onOpenStrategy={onOpenStrategy} />
      </LangProvider>,
    );

    const strip = await screen.findByTestId("live-pnl-strip");
    await waitFor(() => {
      expect(strip.textContent).toContain("+$430");
    });
    expect(strip.textContent).toContain("14.2%");
    expect(strip.textContent).toContain("6.3%");
    expect(strip.textContent).toContain("β 0");

    const table = screen.getByTestId("live-pnl-table");
    // Default "Active & Allocated" excludes 0%-weight Sandbox metamodel_paper
    expect(table.textContent).toContain("Yield Stack");
    expect(table.textContent).toContain("Cross-Sectional Funding-Vol + Variance-Ratio");
    expect(table.textContent).not.toContain("Metamodel");
    // Realized Net P&L for xs_funding_vr_paper = 1227.38 - 200 = +1,027
    expect(table.textContent).toContain("+$1\u202F027");
    // Open MTM for xs_funding_vr_paper = +$185
    expect(table.textContent).toContain("+$185");
    // Totals row closed count = 3, realized net = +$1 043
    expect(table.textContent).toContain("TOTAL");
    expect(table.textContent).toContain("+$1\u202F043");
    // The visible rows add up to +$1 046 of ITD, the fund itself made +$66: the total is the fund's number and
    // one line names the difference, so hidden losses cannot turn the total around.
    const totalRow = within(table).getAllByRole("row").at(-1);
    expect(totalRow?.textContent).toContain("+$66");
    expect(screen.getByTestId("pnl-outside-row").textContent).toContain("-$980");

    // Top winners, losers, and exit reasons strip
    const insights = screen.getByTestId("live-pnl-insights");
    expect(insights.textContent).toContain("LIT");
    expect(insights.textContent).toContain("ONDO");
    expect(insights.textContent).toContain("rebalance: 1");
    expect(insights.textContent).toContain("signal flip: 1");
    // The API lists only the latest 100 rebalances; the count covers all of them
    expect(insights.textContent).toContain("127 · Turnover");

    // Sorting by Net P&L puts xs_funding_vr_paper first
    await user.click(within(table).getByRole("button", { name: /Net P&L/i }));
    const sortedRows = within(table).getAllByRole("row");
    expect(sortedRows[1].textContent).toContain("Cross-Sectional Funding-Vol + Variance-Ratio");

    // Clicking strategy name invokes onOpenStrategy
    await user.click(within(table).getByRole("button", { name: /CEX × DEX Multi-Venue Funding Carry/i }));
    expect(onOpenStrategy).toHaveBeenCalledWith("cex_dex_paper");

    // Switching window to 7d refetches attribution & closed trades with window=7d
    await user.click(screen.getByTestId("pnl-win-7d"));
    await waitFor(() => {
      expect(strip.textContent).toContain("+$812");
    });
    expect(
      fetchSpy.mock.calls.some(([u]) => String(u).includes("/api/v1/trades?status=closed&window=7d")),
    ).toBe(true);

    // Toggle "All" reveals 0%-weight Sandbox rows too
    await user.click(screen.getByTestId("pnl-toggle-all"));
    const bodyRows = within(table).getAllByRole("row");
    expect(bodyRows.length).toBeGreaterThanOrEqual(5);
  });

  it("degrades gracefully on 404 trade/attribution endpoints using overview fallback", async () => {
    window.localStorage.setItem("hl_desk_lang", "ru");
    vi.spyOn(globalThis, "fetch").mockResolvedValue(new Response("Not found", { status: 404 }));

    render(
      <LangProvider>
        <LivePnlBoard data={makeOverview()} proMode={false} />
      </LangProvider>,
    );

    const board = await screen.findByTestId("live-pnl-board");
    expect(board.textContent).toContain("Живая PnL-таблица и статус Автопилота");
    expect(board.textContent).toContain("Yield Stack");
    expect(board.textContent).toContain("37%");
  });

  it("merges active Crisis-CTA legs from payback open_positions and clears loading on partial request timeout", async () => {
    window.localStorage.setItem("hl_desk_lang", "en");
    const ov = makeOverview();
    ov.autopilot!.sleeves.push({
      name: "crisis_cta",
      category: "CTA",
      target_weight_pct: 5.0,
      actual_weight_pct: 4.9,
      drift_pct: -0.1,
      allocation_usd: 12_261,
      tick_pnl_usd: 14.0,
    });
    ov.payback = {
      generated_at_utc: "2026-12-09 14:55 UTC",
      primary_strategy_id: "autopilot",
      strategies: [],
      churn_detectors: [],
      open_positions: [
        {
          strategy_id: "autopilot",
          strategy_label_en: "Capital Autopilot",
          strategy_label_ru: "Автопилот капитала",
          symbol: "BTC (CTA)",
          direction: "Short Perp TSMOM",
          notional_usd: 4_200,
          hours_held: 14,
          entry_plus_exit_cost_usd: 3.8,
          earned_carry_usd: 0,
          basis_mtm_usd: 0,
          net_pnl_usd: 0, // what the API sends for a CTA leg: nobody measures its P&L
          payback_pct: 0,
          carry_per_day_usd: 0,
          live_apr_pct: 0,
          eta_breakeven_hours: null,
          status_code: "flat",
          status_en: "Crisis tail hedge",
          status_ru: "Защитный CTA-рукав",
        },
      ],
    };

    // Simulate /api/v1/trades?status=closed aborting/failing while attribution and open trades succeed
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
      if (url.includes("status=closed")) {
        throw new DOMException("Timed out", "AbortError");
      }
      if (url.includes("/api/v1/autopilot/attribution")) {
        return new Response(
          JSON.stringify({
            window: "24h",
            master_net_pnl_itd_usd: 65.94,
            window_pnl_usd: 429.55,
            lookthrough: { expected_blended_net_apr_pct: 14.22, net_btc_beta: -0.0033 },
            sleeves: [],
            rebalances: [],
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      if (url.includes("status=open")) {
        return new Response(
          JSON.stringify({
            window: "itd",
            status: "open",
            count: 1,
            total_available: 1,
            summary_by_strategy: {},
            trades: [{ strategy_id: "cex_dex_paper", symbol: "ETH", net_pnl_usd: 10.0 }],
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      return new Response("Not found", { status: 404 });
    });

    render(
      <LangProvider>
        <LivePnlBoard data={ov} proMode />
      </LangProvider>,
    );

    const refreshBtn = screen.getByRole("button", { name: /Refresh PnL board/i });
    await waitFor(() => {
      expect(refreshBtn).not.toBeDisabled();
    });
    const strip = screen.getByTestId("live-pnl-strip");
    // Attribution survived closed-trades timeout AND open count = 1 (cex_dex) + 1 (BTC CTA) = 2
    expect(strip.textContent).toContain("+$430");
    expect(strip.textContent).toContain("2 (+$10)");
    const ctaLeg = within(screen.getByTestId("live-pnl-table")).getAllByRole("row").find((r) => /CTA/.test(r.textContent ?? ""));
    const openCell = ctaLeg!.querySelector(".pnl-dual-num strong + span");
    expect(openCell).toHaveTextContent(/^—$/); // the count is known, the P&L is not: no invented $0
  });

  it("maps /portfolio/fund/pnl cleanly in router helpers", () => {
    expect(routeToPath({ workspace: "portfolio", sub: "pnl" })).toBe("/portfolio/fund/pnl");
    expect(pathToRoute("/portfolio/fund/pnl")).toEqual({ workspace: "portfolio", sub: "pnl" });
    expect(pathToRoute("/pnl")).toEqual({ workspace: "portfolio", sub: "pnl" });
  });
});
