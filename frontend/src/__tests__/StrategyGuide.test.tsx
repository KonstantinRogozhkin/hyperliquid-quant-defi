import { fireEvent, render, screen, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { StrategiesWorkspace } from "../components/StrategiesWorkspace";
import { LangProvider } from "../i18n";
import { getStrategyGuide, STRATEGY_GUIDES } from "../strategyGuides";
import type { OverviewPayload } from "../types";

const CANONICAL_BACKEND_STRATEGIES = [
  "autopilot",
  "spot_perp",
  "cross_dex",
  "cex_dex_paper",
  "stat_arb_paper",
  "hip3_paper",
  "boros_paper",
  "micro_alpha_paper",
  "xsec_alpha_paper",
  "xs_funding_shock_paper",
  "xs_session_vol_paper",
  "xs_clv_pressure_paper",
  "xs_funding_vr_paper",
  "listing_short_paper",
  "crisis_cta",
  "metamodel",
  "testnet_alo_live",
  "mm_paper_queue",
];

function makeMinimalOverview(): OverviewPayload {
  return {
    generated_at_utc: "2026-12-05 18:00 UTC",
    autopilot: {
      starting_capital_usd: 250_000,
      gross_equity_usd: 250_600,
      net_equity_usd: 250_515,
      gross_share_price: 1.0024,
      net_share_price: 1.0021,
      hwm_net_share_price: 1.0,
      gross_return_pct: 0.24,
      net_return_pct: 0.21,
      cum_mgmt_fee_usd: 38,
      cum_perf_fee_usd: 0,
      cum_rebalance_cost_usd: 53,
      sleeves: [
        {
          name: "stat_arb_paper",
          category: "Stat-Arb",
          target_weight_pct: 22,
          actual_weight_pct: 22,
          drift_pct: 0,
          allocation_usd: 55_000,
          tick_pnl_usd: 12,
        },
        {
          name: "hlp_savings_reserve",
          category: "Reserve",
          target_weight_pct: 0,
          actual_weight_pct: 31.06,
          drift_pct: 31.06,
          allocation_usd: 77_800,
          tick_pnl_usd: 4,
        },
      ],
    },
    payback: {
      generated_at_utc: "2026-12-05 18:00 UTC",
      primary_strategy_id: "autopilot",
      strategies: [
        {
          strategy_id: "stat_arb_paper",
          label_en: "Stat-Arb Pairs ($100k)",
          label_ru: "Стат-арбитраж пар ($100k)",
          category: "Stat-Arb",
          is_live: false,
          starting_capital_usd: 100_000,
          current_equity_usd: 100_696,
          net_delta_usd: 696,
          net_delta_pct: 0.7,
          gap_to_start_usd: 0,
          profit_above_start_usd: 696,
          sunk_entry_fees_usd: 45,
          est_exit_cost_usd: 0,
          total_fee_budget_usd: 45,
          breakeven_required_usd: 0,
          earned_carry_usd: 741,
          basis_mtm_usd: 0,
          fees_recovered_pct: 100,
          raw_fees_recovered_pct: 100,
          gross_carry_per_day_usd: 86,
          mgmt_fee_per_day_usd: 0,
          net_carry_per_day_usd: 86,
          net_carry_per_month_usd: 2580,
          current_net_apr_pct: 31.6,
          target_working_apr_pct: 20,
          conservative_apr_pct: 10,
          open_positions_count: 2,
          active_notional_usd: 20_000,
          reserve_notional_usd: 80_696,
          eta_breakeven_days: 0,
          eta_breakeven_date_utc: null,
          eta_target_mode_days: 0,
          status_code: "in_profit",
          status_en: "In profit (+$696)",
          status_ru: "В плюсе (+$696)",
          history: [],
          forecast_30d: [],
          forecast_90d: [],
        },
      ],
      open_positions: [],
      churn_detectors: [],
    },
  } as unknown as OverviewPayload;
}

afterEach(() => {
  vi.unstubAllGlobals();
  window.localStorage.clear();
});

describe("strategyGuides catalog", () => {
  it("covers every canonical backend strategy and resolves aliases cleanly", () => {
    for (const id of CANONICAL_BACKEND_STRATEGIES) {
      const g = getStrategyGuide(id);
      expect(g, `missing guide for ${id}`).toBeDefined();
      expect(g?.hasDetailModal).toBe(true);
    }

    expect(getStrategyGuide("spot_perp_paper")?.id).toBe("spot_perp");
    expect(getStrategyGuide("cross_dex_paper")?.id).toBe("cross_dex");
    expect(getStrategyGuide("metamodel_paper")?.id).toBe("metamodel");
    expect(getStrategyGuide("mm_as_sleeve")?.id).toBe("mm_paper_queue");
    expect(getStrategyGuide("unknown_id")).toBeUndefined();
  });

  it("has complete non-empty bilingual (RU + EN) plain-language fields on every guide", () => {
    const ids = new Set<string>();
    for (const g of STRATEGY_GUIDES) {
      expect(ids.has(g.id)).toBe(false);
      ids.add(g.id);
      for (const field of [g.title, g.tagline, g.neutrality, g.howItWorks, g.example, g.whenItShines, g.risksAndGuards]) {
        expect(field.en.trim().length).toBeGreaterThan(10);
        expect(field.ru.trim().length).toBeGreaterThan(10);
      }
      expect(g.howItEarns.en.length).toBeGreaterThanOrEqual(1);
      expect(g.howItEarns.ru.length).toBeGreaterThanOrEqual(1);
      expect(g.howItEarns.en.length).toBe(g.howItEarns.ru.length);
    }
  });
});

describe("StrategiesWorkspace plain-language Strategy Guide", () => {
  it("renders Russian Strategy Guide tab with category filters, search, and live Autopilot weight badges", () => {
    window.localStorage.setItem("hl_desk_lang", "ru");
    render(
      <LangProvider>
        <StrategiesWorkspace data={makeMinimalOverview()} analytics={null} analyticsError={null} proMode={false} />
      </LangProvider>,
    );

    const guideTab = screen.getByRole("button", { name: "Описание стратегий" });
    fireEvent.click(guideTab);

    const section = screen.getByTestId("strategy-guide-section");
    expect(within(section).getByText("Описание стратегий простыми словами")).toBeInTheDocument();

    const statCard = within(section).getByTestId("strategy-guide-card-stat_arb_paper");
    expect(within(statCard).getByText("Автопилот: 22%")).toBeInTheDocument();
    expect(within(statCard).getByText("Как работает простыми словами")).toBeInTheDocument();
    expect(within(statCard).getByText("На чём зарабатывает")).toBeInTheDocument();
    expect(within(statCard).getByText("Простой пример")).toBeInTheDocument();

    // Actual > 0 with target == 0 should display actual weight cleanly rather than "0%"
    const hlpCard = within(section).getByTestId("strategy-guide-card-hlp_savings_reserve");
    expect(within(hlpCard).getByText("Автопилот: 31% (цель 0%)")).toBeInTheDocument();

    // Category filter narrows to Sandbox & R&D
    fireEvent.click(within(section).getByRole("button", { name: /Песочница и R&D/ }));
    expect(within(section).queryByTestId("strategy-guide-card-stat_arb_paper")).not.toBeInTheDocument();
    expect(within(section).getByTestId("strategy-guide-card-mm_paper_queue")).toBeInTheDocument();

    // Reset to All and test text search
    fireEvent.click(within(section).getByRole("button", { name: /Все стратегии/ }));
    fireEvent.change(within(section).getByRole("searchbox", { name: "Поиск по стратегиям" }), {
      target: { value: "Pendle Boros" },
    });
    expect(within(section).getByTestId("strategy-guide-card-boros_paper")).toBeInTheDocument();
    expect(within(section).queryByTestId("strategy-guide-card-stat_arb_paper")).not.toBeInTheDocument();
  });

  it("opens StrategyDetailModal directly on the 'about' tab from the Showcase 'How it works' button", async () => {
    window.localStorage.setItem("hl_desk_lang", "ru");
    vi.stubGlobal(
      "fetch",
      vi.fn(() =>
        Promise.resolve(
          new Response(
            JSON.stringify({
              id: "stat_arb_paper",
              name: "Stat-Arb Pairs (Zero-Beta)",
              summary: { id: "stat_arb_paper", name: "Stat-Arb Pairs (Zero-Beta)", category: "Stat-Arb" },
              mandate: {},
              series: [],
              positions: [],
              liquidity_ladder: null,
              updates: [],
            }),
            { status: 200 },
          ),
        ),
      ),
    );

    render(
      <LangProvider>
        <StrategiesWorkspace data={makeMinimalOverview()} analytics={null} analyticsError={null} proMode={false} />
      </LangProvider>,
    );

    expect(screen.getByText(/На чём зарабатывает:/)).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Как работает" }));

    const dialog = await screen.findByRole("dialog");
    await within(dialog).findByTestId("sd-about-pane");
    expect(within(dialog).getByRole("tab", { name: "Описание" })).toHaveAttribute("aria-selected", "true");
    expect(within(dialog).getByText("На чём зарабатывает")).toBeInTheDocument();
  });
});
