import { render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { NmrHedgeCard } from "../components/NmrHedgeCard";
import { LangProvider } from "../i18n";

afterEach(() => {
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

function mockFetch(payload: unknown) {
  vi.stubGlobal(
    "fetch",
    vi.fn(async () => new Response(JSON.stringify(payload), { status: 200, headers: { "Content-Type": "application/json" } })),
  );
}

describe("NmrHedgeCard", () => {
  it("renders awaiting first tick state when unavailable", async () => {
    mockFetch({
      available: false,
      status: "awaiting_first_tick",
      updated_at_utc: null,
      config_fingerprint: null,
      started_at_ms: null,
      last_bar_ms: null,
      last_bar_utc: null,
      days_tracked: 0,
      forward_gate_days: 30,
      gate_ready: false,
      nmr_total_tokens: 0,
      nmr_eq_usd: 0,
      total_equity_usd: 0,
      bybit: null,
      hyperliquid: null,
      last_decision: null,
      history: [],
      history_count: 0,
    });

    render(
      <LangProvider>
        <NmrHedgeCard />
      </LangProvider>,
    );

    await waitFor(() => {
      expect(screen.getByText(/Awaiting first tick/i)).toBeTruthy();
    });
  });

  it("says that a book with a damaged state is stopped, not that it will fill itself", async () => {
    mockFetch({ available: false, status: "malformed_state", bybit: null, hyperliquid: null, last_decision: null, history: [] });
    render(
      <LangProvider>
        <NmrHedgeCard />
      </LangProvider>,
    );
    await waitFor(() => {
      expect(screen.getByText(/Stopped: damaged state/i)).toBeTruthy();
    });
    expect(screen.queryByText(/Awaiting first tick|automatically/i)).toBeNull();
  });

  it("renders KPI tiles, gate progress, and recent history", async () => {
    mockFetch({
      available: true,
      status: "paper_tracking",
      updated_at_utc: "2026-12-30T16:08:56Z",
      config_fingerprint: "48e7938956339ee5",
      started_at_ms: 1798617600000,
      last_bar_ms: 1798632000000,
      last_bar_utc: "2026-12-30T12:00:00Z",
      days_tracked: 12.5,
      forward_gate_days: 30,
      gate_ready: false,
      nmr_total_tokens: 112.16,
      nmr_eq_usd: 782,
      total_equity_usd: 2992,
      bybit: {
        venue: "bybit",
        equity_usd: 1500,
        positions_qty: { NMR: -84.1 },
        liquidated_bars: 0,
        deleverage_events: 0,
        min_equity_usd: 1499,
        max_mmr_util_pct: 0.59,
        min_headroom_usd: 1486,
        total_fees_usd: 0.29,
        total_funding_usd: 0.03,
        total_price_pnl_usd: 0.67,
        total_earn_usd: 0,
        total_turnover_usd: 587,
      },
      hyperliquid: {
        venue: "hyperliquid",
        equity_usd: 709,
        positions_qty: { BTC: -0.0029, SOL: -2.37 },
        liquidated_bars: 0,
        deleverage_events: 0,
        min_equity_usd: 708,
        max_mmr_util_pct: 0.76,
        min_headroom_usd: 700,
        total_fees_usd: 0.14,
        total_funding_usd: 0.01,
        total_price_pnl_usd: 0.34,
        total_earn_usd: 0,
        total_turnover_usd: 286,
      },
      last_decision: {
        as_of_ms: 1798632000000,
        as_of_utc: "2026-12-30T12:00:00Z",
        nmr_hedge_mode: "funding_gated_proxy",
        nmr_mark_price: 6.976,
        nmr_target_short_qty: 84.1,
        nmr_target_notional_usd: 587,
        nmr_target_ratio: 0.75,
        nmr_raw_ratio: 0.75,
        nmr_capped_by_headroom: false,
        nmr_squeeze_throttled: false,
        nmr_proxy_active: false,
        nmr_proxy_targets_short_qty: {},
        nmr_proxy_targets_notional_usd: {},
        nmr_funding_24h_apr_pct: 10.95,
        nmr_ema20: 7.924,
        nmr_liq_price_usd: 24.45,
        nmr_squeeze_mult_to_liq: 3.5,
        bear_cta_mode: "structural_crisis",
        bear_cta_venue: "hyperliquid",
        bear_regime: "CRISIS_SHORT",
        bear_breadth_count: 2,
        bear_rv30: 0.82,
        bear_tsmom_avg: 0.31,
        bear_targets_short_qty: { BTC: 0.0029, SOL: 2.37 },
        bear_targets_notional_usd: { BTC: 142, SOL: 142 },
      },
      history: [
        {
          bar_utc: "2026-12-30T12:00:00Z",
          tick_utc: "2026-12-30T16:08:56Z",
          nmr_eq_usd: 782,
          bybit_eq_usd: 1500,
          hl_eq_usd: 709,
          total_eq_usd: 2992,
          nmr_short_qty: 84.1,
          bybit_max_mmr_util_pct: 0.59,
          liquidated_bars_total: 0,
          bars_processed: 1,
        },
      ],
      history_count: 1,
    });

    render(
      <LangProvider>
        <NmrHedgeCard />
      </LangProvider>,
    );

    await waitFor(() => {
      expect(screen.getByText("CRISIS_SHORT")).toBeTruthy();
      expect(screen.getByText(/12\.5 \/ 30/)).toBeTruthy();
      expect(screen.getByText(/Numerai Spot/i)).toBeTruthy();
      expect(screen.getByText(/Bybit UTA Hedge/i)).toBeTruthy();
      expect(screen.getByText(/Liquidation Headroom/i)).toBeTruthy();
      expect(screen.getByText(/Hyperliquid Bear CTA/i)).toBeTruthy();
    });
  });
});
