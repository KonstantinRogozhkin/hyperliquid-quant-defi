import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";
import { LiveArbSpreadModal } from "../components/LiveArbSpreadModal";
import { LangProvider } from "../i18n";
import type { LiveArbDepthPayload, LiveArbHistoryPayload, LiveArbSpreadRow } from "../types";

const BASE_MS = 1_796_750_000_000;
const HOUR_MS = 3_600_000;

const SAMPLE_ROW: LiveArbSpreadRow = {
  coin: "XPL",
  venue: "bybit",
  venue_label: "Bybit",
  venue_type: "CEX",
  direction: "Short HL / Long Bybit",
  short_hl: true,
  hl_mark_px: 0.4215,
  venue_mark_px: 0.4214,
  favorable_basis_bps: 2.4,
  hl_apr_pct: 79.2,
  venue_apr_pct: 15.1,
  spread_apr_pct: 64.1,
  rt_cost_bps: 15.0,
  breakeven_hours: 20.5,
  effective_breakeven_hours: 35.1,
  est_bbo_slip_bps: 2.1,
  hl_oracle_dev_bps: 4.5,
  hl_funding_interval_h: 1,
  venue_funding_interval_h: 4,
  next_venue_funding_ms: Date.now() + 90 * 60_000,
  quality_grade: "A",
  quality_score: 90,
  risk_flags: ["INTERVAL_MISMATCH"],
  streak_ticks: 4,
  avg_spread_apr_pct: 61.8,
  hl_vol_m: 7.1,
  venue_vol_m: 12.2,
  hl_oi_m: 3.4,
  venue_oi_m: 5.8,
};

function makeHistory(overrides: Partial<LiveArbHistoryPayload> = {}): LiveArbHistoryPayload {
  const points = Array.from({ length: 24 }, (_, idx) => {
    const ts = BASE_MS - (23 - idx) * HOUR_MS;
    const lp = 0.42 + idx * 0.0001;
    const sp = lp * (1 + (2 + (idx % 4)) / 1e4);
    return {
      ts_ms: ts,
      long_px: lp,
      short_px: sp,
      spread_bps: ((sp - lp) / lp) * 1e4,
    };
  });
  const funding = Array.from({ length: 24 }, (_, idx) => ({
    ts_ms: BASE_MS - (23 - idx) * HOUR_MS,
    short_apr_pct: 72 + (idx % 5),
    long_apr_pct: 14,
    net_apr_pct: 58 + (idx % 5),
  }));
  return {
    coin: "XPL",
    venue: "bybit",
    direction: "Short HL / Long Bybit",
    short_hl: true,
    observed_at_ms: BASE_MS,
    window_start_ms: BASE_MS - 7 * 24 * HOUR_MS,
    legs: [
      {
        side: "long",
        venue: "bybit",
        label: "Bybit",
        symbol: "Bybit:XPL",
        mark_px: 0.4214,
        funding_apr_pct: 15.1,
        funding_interval_h: 4,
        has_history: true,
        has_funding_history: true,
      },
      {
        side: "short",
        venue: "hyperliquid",
        label: "HL",
        symbol: "HL:XPL",
        mark_px: 0.4215,
        funding_apr_pct: 79.2,
        funding_interval_h: 1,
        has_history: true,
        has_funding_history: true,
      },
    ],
    points,
    funding,
    live_ticks: [],
    stats: {
      basis_now_bps: 2.4,
      basis_mean_bps: 3.1,
      basis_std_bps: 1.2,
      basis_min_bps: 1.0,
      basis_max_bps: 5.5,
      realized_net_apr_24h_pct: 60.0,
      realized_net_apr_7d_pct: 59.5,
      funding_positive_share_pct: 96.0,
      funding_hours: 24,
      live_spread_apr_pct: 64.1,
      live_short_apr_pct: 79.2,
      live_long_apr_pct: 15.1,
    },
    sources: ["candles:bybit", "candles:hyperliquid", "funding:bybit", "funding:hyperliquid", "live_marks"],
    warnings: [],
    ...overrides,
  };
}

const SAMPLE_DEPTH: LiveArbDepthPayload = {
  coin: "XPL",
  venue: "bybit",
  venue_label: "Bybit",
  short_hl: true,
  clip_usd: 10000,
  observed_at_utc: "2026-12-08 17:09:16 UTC",
  book_mid_basis_bps: 1.8,
  mark_basis_bps: 2.4,
  spread_apr_pct: 64.1,
  maker_rt_bps: 11.0,
  taker_rt_bps: 15.0,
  clips: [
    {
      clip_usd: 5000,
      exec_basis_bps: 1.2,
      l2_slip_bps: 0.6,
      full_fill_ok: true,
      credited_basis_bps: 1.2,
      net_payback_maker_h: 13.4,
      net_payback_taker_h: 18.8,
    },
    {
      clip_usd: 10000,
      exec_basis_bps: 0.4,
      l2_slip_bps: 1.4,
      full_fill_ok: true,
      credited_basis_bps: 0.4,
      net_payback_maker_h: 14.5,
      net_payback_taker_h: 20.0,
    },
  ],
};

describe("LiveArbSpreadModal", () => {
  afterEach(() => {
    vi.restoreAllMocks();
    window.localStorage.clear();
  });

  it("renders pair details, both spread & funding charts, verdict, risk flags, and L2 depth simulator", async () => {
    const requestedUrls: string[] = [];
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
      requestedUrls.push(url);
      if (url.includes("/api/v1/live/arb-history")) {
        return new Response(JSON.stringify(makeHistory()), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      if (url.includes("/api/v1/live/arb-depth")) {
        return new Response(JSON.stringify(SAMPLE_DEPTH), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      return new Response("Not found", { status: 404 });
    });

    const onClose = vi.fn();
    const onNext = vi.fn();
    const onPrev = vi.fn();
    const user = userEvent.setup();

    render(
      <LangProvider>
        <LiveArbSpreadModal
          row={SAMPLE_ROW}
          onClose={onClose}
          onPrev={onPrev}
          onNext={onNext}
          position={{ index: 1, total: 15 }}
        />
      </LangProvider>,
    );

    const dialog = screen.getByRole("dialog", { name: /XPL — Bybit/i });
    expect(dialog).toBeInTheDocument();
    expect(within(dialog).getByText("Grade A · 90")).toBeInTheDocument();
    expect(within(dialog).getByText("2 / 15")).toBeInTheDocument();
    expect(within(dialog).getByText("Funding Cadence Mismatch")).toBeInTheDocument();

    // Wait for both charts & verdict to load
    expect(await within(dialog).findByText(/Carry edge has been persistent/i)).toBeInTheDocument();
    expect(within(dialog).getByRole("img", { name: /Hourly net funding/i })).toBeInTheDocument();
    expect(within(dialog).getByText(/Realized net funding spread/i)).toBeInTheDocument();

    // L2 depth simulator inside the modal
    const depthBox = within(dialog).getByTestId("arb-depth-drawer");
    expect(within(depthBox).getByText(/L2 Orderbook Depth Simulator: XPL/i)).toBeInTheDocument();
    expect(await within(depthBox).findByText("$10k", { selector: "strong" })).toBeInTheDocument();

    // Switch range to 24h
    const btn24h = within(dialog).getByRole("button", { name: "24h" });
    await user.click(btn24h);
    expect(btn24h).toHaveAttribute("aria-pressed", "true");

    // Switch L2 clip size to $25k -> triggers depth re-fetch
    await user.click(within(depthBox).getByRole("button", { name: "$25k" }));
    expect(requestedUrls.some((u) => u.includes("/api/v1/live/arb-depth") && u.includes("clip_usd=25000"))).toBe(true);

    // Keyboard navigation and Escape close
    await user.keyboard("{ArrowRight}");
    expect(onNext).toHaveBeenCalledTimes(1);
    await user.keyboard("{ArrowLeft}");
    expect(onPrev).toHaveBeenCalledTimes(1);
    await user.keyboard("{Escape}");
    expect(onClose).toHaveBeenCalledTimes(1);
  });

  it("degrades gracefully with live session ticks chart and Russian copy when venue lacks public history", async () => {
    window.localStorage.setItem("hl_desk_lang", "ru");
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
      if (url.includes("/api/v1/live/arb-history")) {
        return new Response(
          JSON.stringify(
            makeHistory({
              venue: "variational",
              points: [{ ts_ms: BASE_MS, long_px: 0.4214, short_px: 0.4215, spread_bps: 2.4 }],
              funding: [],
              live_ticks: [
                { ts_ms: BASE_MS - 30_000, spread_apr_pct: 61.0, basis_bps: 1.9 },
                { ts_ms: BASE_MS - 15_000, spread_apr_pct: 63.2, basis_bps: 2.1 },
                { ts_ms: BASE_MS, spread_apr_pct: 64.1, basis_bps: 2.4 },
              ],
              stats: {
                basis_now_bps: 2.4,
                basis_mean_bps: 2.4,
                basis_std_bps: 0,
                basis_min_bps: 2.4,
                basis_max_bps: 2.4,
                realized_net_apr_24h_pct: null,
                realized_net_apr_7d_pct: null,
                funding_positive_share_pct: null,
                funding_hours: 0,
                live_spread_apr_pct: 64.1,
                live_short_apr_pct: 79.2,
                live_long_apr_pct: 15.1,
              },
              sources: ["live_marks"],
              warnings: ["Variational: no public 1h candle endpoint"],
            }),
          ),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      if (url.includes("/api/v1/live/arb-depth")) {
        return new Response(JSON.stringify(SAMPLE_DEPTH), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      return new Response("Not found", { status: 404 });
    });

    render(
      <LangProvider>
        <LiveArbSpreadModal
          row={{ ...SAMPLE_ROW, venue: "variational", venue_label: "Variational", venue_type: "DEX" }}
          onClose={() => {}}
        />
      </LangProvider>,
    );

    const dialog = screen.getByRole("dialog");
    expect(await within(dialog).findByText(/пока недоступна общая 1ч история цен/i)).toBeInTheDocument();
    expect(within(dialog).getByRole("img", { name: /Живые наблюдения спреда APR/i })).toBeInTheDocument();
    expect(within(dialog).getByText(/Variational: no public 1h candle endpoint/i)).toBeInTheDocument();
    expect(within(dialog).getByText(/Разный цикл фандинга/i)).toBeInTheDocument();
  });

  it("uses leg_a_label and leg_b_label on cross-venue rows (gate:bitget) instead of hardcoding Hyperliquid/HL", async () => {
    vi.spyOn(globalThis, "fetch").mockImplementation(async () =>
      new Response(
        JSON.stringify(
          makeHistory({
            venue: "gate:bitget",
            direction: "Short Gate.io / Long Bitget",
            legs: [
              {
                side: "long",
                venue: "bitget",
                label: "Bitget",
                symbol: "Bitget:XPL",
                mark_px: 0.4214,
                funding_apr_pct: 15.1,
                funding_interval_h: 8,
                has_history: true,
                has_funding_history: true,
              },
              {
                side: "short",
                venue: "gate",
                label: "Gate.io",
                symbol: "Gate.io:XPL",
                mark_px: 0.4215,
                funding_apr_pct: 79.2,
                funding_interval_h: 4,
                has_history: true,
                has_funding_history: true,
              },
            ],
          }),
        ),
        { status: 200, headers: { "Content-Type": "application/json" } },
      ),
    );

    const crossRow: LiveArbSpreadRow = {
      ...SAMPLE_ROW,
      venue: "gate:bitget",
      venue_label: "Gate.io ↔ Bitget",
      venue_type: "CEX×CEX",
      leg_a_venue: "gate",
      leg_a_label: "Gate.io",
      leg_a_type: "CEX",
      leg_b_venue: "bitget",
      leg_b_label: "Bitget",
      leg_b_type: "CEX",
      direction: "Short Gate.io / Long Bitget",
      hl_funding_interval_h: 4,
      venue_funding_interval_h: 8,
      risk_flags: ["ORACLE_DECOUPLING", "LOW_OI", "INTERVAL_MISMATCH"],
    };

    render(
      <LangProvider>
        <LiveArbSpreadModal row={crossRow} onClose={() => {}} />
      </LangProvider>,
    );

    const dialog = screen.getByRole("dialog", { name: /XPL — Gate\.io ↔ Bitget/i });
    expect(within(dialog).getByText(/Gate\.io: \$0\.42150 \(\+79\.2%\) · Bitget: \$0\.42140 \(\+15\.1%\)/)).toBeInTheDocument();
    expect(within(dialog).getByText(/Gate\.io \+79\.2% · Bitget \+15\.1%/)).toBeInTheDocument();
    expect(within(dialog).getByText(/Gate\.io mark deviates/)).toBeInTheDocument();
    expect(within(dialog).getByText(/Gate\.io \$3\.40M \/ Bitget \$5\.80M/)).toBeInTheDocument();
    expect(within(dialog).getByText(/Gate\.io settles every 4h while Bitget settles every 8h/)).toBeInTheDocument();
    expect(within(dialog).queryByText(/Hyperliquid mark deviates/)).toBeNull();
    expect(within(dialog).queryByText(/HL settles every/)).toBeNull();
    expect(within(dialog).queryByText(/HL \$3\.40M/)).toBeNull();
  });
});
