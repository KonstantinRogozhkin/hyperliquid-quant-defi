import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { MarketRadarWorkspace } from "../components/MarketRadarWorkspace";
import { FundingChart, ScannerPairModal, rollingMean } from "../components/ScannerPairModal";
import { LangProvider } from "../i18n";
import { decodeReason, splitReasons } from "../scannerReasons";
import type { Hip3PersistenceRow, OverviewPayload, ScannerPairPayload, SpotPerpOpportunity } from "../types";

/** Polling fetches carry an AbortSignal so closing the modal cancels in-flight requests. */
const SIGNAL_INIT = expect.objectContaining({ signal: expect.any(AbortSignal) });

const H = 3_600_000;
const NOW = 1_796_437_800_000;

function persistRow(over: Partial<Hip3PersistenceRow> = {}): Hip3PersistenceRow {
  return {
    base_symbol: "AAPL",
    short_symbol: "xyz:AAPL",
    long_symbol: "io:AAPL",
    ticks_seen: 12,
    active_in_latest_tick: true,
    raw_apr_streak: 3,
    clean_streak: 2,
    direction_flips: 10,
    latest_apr_pct: 33.3,
    median_apr_pct: 16.7,
    median_oracle_div_bps: 1.7,
    both_growth_mode: true,
    any_only_isolated: true,
    ...over,
  };
}

function spotRow(over: Partial<SpotPerpOpportunity> = {}): SpotPerpOpportunity {
  return {
    base_symbol: "HYPE",
    spot_pair: "@107",
    spot_token: "HYPE",
    asset_tier: "major",
    is_proxy_hedge: false,
    spot_day_vol_usd: 1e7,
    funding_apr_pct: 39.3,
    net_deposit_apr_pct: 31.0,
    exec_basis_bps: 2,
    mark_basis_bps: 5.7,
    entry_l2_slip_bps: 1,
    payback_hours: 18.2,
    boros_fixed_apr_pct: null,
    eligible: false,
    reject_reason: "half_life_ratio<2.5, l2_slip>4.0bps, spot_vol<$200k, weird_code",
    ...over,
  };
}

function payload(over: Partial<ScannerPairPayload> = {}): ScannerPairPayload {
  const hours = Array.from({ length: 48 }, (_, i) => NOW - (47 - i) * H);
  return {
    kind: "hip3",
    base_symbol: "AAPL",
    direction: "Short xyz:AAPL / Long io:AAPL",
    observed_at_ms: NOW,
    window_start_ms: NOW - 7 * 24 * H,
    legs: [
      { side: "long", venue: "io", symbol: "io:AAPL", has_history: true },
      { side: "short", venue: "xyz", symbol: "xyz:AAPL", has_history: true },
    ],
    points: hours.map((ts, i) => ({ ts_ms: ts, long_px: 280 + i * 0.1, short_px: 280.1 + i * 0.1, spread_bps: 3 + (i % 5) })),
    funding: hours.map((ts, i) => ({ ts_ms: ts, short_apr_pct: 10, long_apr_pct: 12, net_apr_pct: i % 3 === 0 ? 5 : -4 })),
    scanner_history: [
      { ts_ms: NOW - 10 * H, spread_apr_pct: 30, oracle_divergence_bps: 1, exec_basis_5k_bps: -2, l2_slip_5k_bps: 2, payback_hours_5k: 20 },
      { ts_ms: NOW - 5 * H, spread_apr_pct: 35, oracle_divergence_bps: 1, exec_basis_5k_bps: -2, l2_slip_5k_bps: 2, payback_hours_5k: 20 },
    ],
    snapshot: { latest_apr_pct: 33.3 },
    stats: {
      basis_now_bps: -6.9,
      basis_mean_bps: -4.4,
      basis_std_bps: 4.76,
      realized_net_apr_24h_pct: -4.1,
      realized_net_apr_7d_pct: -2.79,
      funding_positive_share_pct: 35.5,
      funding_hours: 169,
    },
    warnings: [],
    ...over,
  };
}

function mockFetch(body: unknown, status = 200) {
  const fn = vi.fn((_input: RequestInfo | URL) => Promise.resolve(new Response(JSON.stringify(body), { status })));
  vi.stubGlobal("fetch", fn);
  return fn;
}

afterEach(() => {
  vi.unstubAllGlobals();
});

describe("scanner reason decoder", () => {
  it("translates known codes with thresholds and falls back for unknown ones", () => {
    const codes = splitReasons("half_life_ratio<2.5, l2_slip>4.0bps,  neg_basis<-12bps, payback>168h, spot_vol<$200k, perp_vol<$1.0M, zzz");
    const ru = codes.map((c) => decodeReason(c, "ru"));
    expect(ru.map((r) => r.label)).toEqual([
      "Сигнал короче окупаемости (<2.5×)",
      "Проскальзывание двух ног > 4.0 б.п.",
      "Невыгодный базис < -12 б.п.",
      "Окупаемость > 168 ч",
      "Объём спота < $200 тыс.",
      "Объём перпа < $1.0 млн",
      "zzz",
    ]);
    expect(ru[0].tip).toMatch(/Ставка скорее развернётся/);
    expect(ru[6].tip).toBe("Внутренний код фильтра сканера.");
    expect(decodeReason("thin_l2_book", "en").label).toBe("Thin order book");
    expect(splitReasons("")).toEqual([]);
  });

  it("computes a trailing time-window mean", () => {
    const pts = [0, 1, 2, 3].map((i) => ({ ts_ms: i * H, v: i }));
    expect(rollingMean(pts, 2 * H)).toEqual([0, 0.5, 1.5, 2.5]);
  });
});

describe("ScannerPairModal", () => {
  it("renders KPIs, a warning verdict, both charts and tooltips for a HIP-3 row", async () => {
    const fetchFn = mockFetch(payload());
    render(<ScannerPairModal kind="hip3" base="AAPL" persist={persistRow()} onClose={() => undefined} />);
    expect(fetchFn).toHaveBeenCalledWith("/api/v1/scanner/pair-history?kind=hip3&base=AAPL", SIGNAL_INIT);
    await screen.findByRole("img", { name: "Leg prices and spread over time" });
    expect(screen.getByRole("img", { name: "Hourly net funding" })).toBeInTheDocument();
    const dialog = screen.getByRole("dialog");
    expect(within(dialog).getByText(/looks like a short-lived spike/)).toBeInTheDocument();
    expect(dialog.querySelector(".dm-verdict-warn")).not.toBeNull();
    expect(dialog.querySelectorAll(".dm-kpi .tip-icon").length).toBe(dialog.querySelectorAll(".dm-kpi").length);
    expect(dialog.querySelectorAll(".dm-kpi").length).toBe(10);
    expect(within(dialog).getByText("scanner APR")).toBeInTheDocument();
    expect(within(dialog).getByText(/avg 7d/)).toBeInTheDocument();
  });

  it("lists decoded skip reasons for a spot+perp row and shows an OK verdict for a steady edge", async () => {
    mockFetch(
      payload({
        kind: "spot_perp",
        base_symbol: "HYPE",
        direction: "Long @107 / Short HYPE",
        scanner_history: [],
        stats: { ...payload().stats, realized_net_apr_7d_pct: 30, funding_positive_share_pct: 90 },
      }),
    );
    render(<ScannerPairModal kind="spot_perp" base="HYPE" spot={spotRow()} onClose={() => undefined} />);
    expect(await screen.findByText(/The edge has been steady/)).toBeInTheDocument();
    const dialog = screen.getByRole("dialog");
    const items = dialog.querySelectorAll(".dm-reasons li");
    expect(items).toHaveLength(4);
    expect(within(dialog).getByText("Signal too short (<2.5× payback)")).toBeInTheDocument();
    expect(within(dialog).getByText("weird_code", { selector: ".reason-chip" })).toBeInTheDocument();
    expect(within(dialog).queryByText("scanner APR")).toBeNull();
  });

  it("shows a note when the scanner no longer tracks the market", async () => {
    mockFetch({}, 404);
    render(<ScannerPairModal kind="hip3" base="ZZZ" onClose={() => undefined} />);
    expect(await screen.findByText("The scanner no longer tracks this market.")).toBeInTheDocument();
  });
});

describe("Market Radar scanner rows", () => {
  it("adds cell tooltips and reason chips, and opens the modal from both tables", async () => {
    mockFetch(payload());
    const data = {
      frontier_history: { hip3_persistence: [persistRow(), persistRow({ base_symbol: "NVDA", short_symbol: "xyz:NVDA", long_symbol: "io:NVDA" })] },
      spot_perp_scan: { observed_at_utc: "2026-12-05 03:42 UTC", hlp_apr_pct: 1, hlp_tvl_usd: 1, clip_usd: 1, opportunities: [spotRow()] },
    } as unknown as OverviewPayload;
    render(
      <LangProvider>
        <MarketRadarWorkspace data={data} proMode={false} />
      </LangProvider>,
    );
    fireEvent.click(screen.getByRole("button", { name: /Equities & Fixed Yield/i }));

    const spotCard = screen.getByTestId("spot-perp-scanner-card");
    const chips = spotCard.querySelectorAll(".reason-chip");
    expect(Array.from(chips).map((c) => c.textContent)).toEqual(["Signal too short (<2.5× payback)", "Slippage on both legs > 4.0 bps", "+2"]);

    const persistRows = document.querySelectorAll("tr.deal-row");
    expect(persistRows.length).toBe(3); // 2 HIP-3 + 1 spot
    expect(persistRows[0].querySelectorAll(".badge-tip").length).toBe(4); // status, streak, flips, mode

    fireEvent.click(persistRows[1]);
    const dialog = await screen.findByRole("dialog");
    expect(within(dialog).getByRole("heading", { name: "NVDA" })).toBeInTheDocument();
    expect(within(dialog).getByText("2 / 2")).toBeInTheDocument();
    fireEvent.keyDown(window, { key: "ArrowRight" });
    expect(await screen.findByRole("heading", { name: "AAPL" })).toBeInTheDocument();
    fireEvent.keyDown(window, { key: "Escape" });
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());

    fireEvent.keyDown(persistRows[2], { key: "Enter" });
    const spotDialog = await screen.findByRole("dialog");
    expect(within(spotDialog).getByRole("heading", { name: "HYPE" })).toBeInTheDocument();
    expect(within(spotDialog).getByText("SKIP")).toBeInTheDocument();
  });
});

describe("ScannerPairModal review fixes", () => {
  it("requests the exact clicked pair and source, and shows reverse spot+perp legs", async () => {
    const fetchFn = mockFetch({}, 404);
    const { unmount } = render(
      <ScannerPairModal kind="hip3" base="GOOGL" legs={{ short: "io:GOOGL", long: "xyz:GOOGL" }} source="live" onClose={() => undefined} />,
    );
    expect(fetchFn).toHaveBeenCalledWith(
      "/api/v1/scanner/pair-history?kind=hip3&base=GOOGL&short=io%3AGOOGL&long=xyz%3AGOOGL&source=live",
      SIGNAL_INIT,
    );
    // fallback legs come from the clicked row, not from a stale persistence pair
    const dialog = screen.getByRole("dialog");
    expect(within(dialog).getByText("io:GOOGL").closest(".leg-chip")?.className).toContain("leg-short");
    unmount();

    render(<ScannerPairModal kind="spot_perp" base="FARTCOIN" spot={spotRow({ base_symbol: "FARTCOIN", spot_pair: "@162", direction: "reverse" })} onClose={() => undefined} />);
    const d2 = screen.getByRole("dialog");
    expect(within(d2).getByText("@162").closest(".leg-chip")?.className).toContain("leg-short");
    expect(within(d2).getByText("FARTCOIN", { selector: ".leg-chip-sym" }).closest(".leg-chip")?.className).toContain("leg-long");
  });

  it("opens live L2 rows with their own legs even when the base also has a persistence row", async () => {
    const fetchFn = mockFetch(payload());
    const data = {
      frontier_history: { hip3_persistence: [persistRow({ base_symbol: "GOOGL", short_symbol: "xyz:GOOGL", long_symbol: "io:GOOGL" })] },
      hip3: {
        cross_builder_opps: [
          { base_symbol: "GOOGL", short_symbol: "io:GOOGL", long_symbol: "xyz:GOOGL", spread_apr_pct: 12, net_apr_split_margin_pct: 8, oracle_divergence_bps: 1, oracle_risk_warning: false, l2_slip_5k_bps: 2, payback_hours_5k: 20, min_growth_lock_days_left: 10 },
          { base_symbol: "GOOGL", short_symbol: "para:GOOGL", long_symbol: "xyz:GOOGL", spread_apr_pct: 9, net_apr_split_margin_pct: 5, oracle_divergence_bps: 1, oracle_risk_warning: false, l2_slip_5k_bps: 2, payback_hours_5k: 20, min_growth_lock_days_left: 10 },
        ],
      },
    } as unknown as OverviewPayload;
    render(
      <LangProvider>
        <MarketRadarWorkspace data={data} proMode={false} />
      </LangProvider>,
    );
    fireEvent.click(screen.getByRole("button", { name: /Equities & Fixed Yield/i }));
    fireEvent.click(screen.getByRole("button", { name: /Live L2 Opps/i }));
    const rows = document.querySelectorAll("tr.deal-row");
    fireEvent.click(rows[1]);
    expect(fetchFn).toHaveBeenLastCalledWith(
      "/api/v1/scanner/pair-history?kind=hip3&base=GOOGL&short=para%3AGOOGL&long=xyz%3AGOOGL&source=live",
      SIGNAL_INIT,
    );
    expect(await within(screen.getByRole("dialog")).findByText("2 / 2")).toBeInTheDocument();
  });
});

describe("ScannerPairModal live APR", () => {
  it("uses the live snapshot's spread_apr_pct (not a stale persistence APR) for live rows and builds the verdict", async () => {
    mockFetch(payload({ snapshot: { spread_apr_pct: 12 }, stats: { ...payload().stats, realized_net_apr_7d_pct: 11, funding_positive_share_pct: 80 } }));
    render(
      <ScannerPairModal
        kind="hip3"
        base="GOOGL"
        legs={{ short: "io:GOOGL", long: "xyz:GOOGL" }}
        source="live"
        liveApr={12}
        persist={persistRow({ base_symbol: "GOOGL", latest_apr_pct: 99 })}
        onClose={() => undefined}
      />,
    );
    const dialog = screen.getByRole("dialog");
    expect(within(dialog).getByText("+12%", { selector: ".dm-kpi > .dm-kpi-value" })).toBeInTheDocument();
    expect(await within(dialog).findByText(/The scanner sees \+12% now/)).toBeInTheDocument();
    expect(within(dialog).queryByText("+99%")).toBeNull();
  });

  it("handles reverse spot+perp funding points where short_apr_pct is null without rendering a bogus Short placeholder", async () => {
    mockFetch(
      payload({
        kind: "spot_perp",
        base_symbol: "FARTCOIN",
        direction: "Short @162 / Long FARTCOIN",
        scanner_history: [],
        funding: [
          { ts_ms: NOW - 2 * H, short_apr_pct: null, long_apr_pct: -24.5, net_apr_pct: 24.5 },
          { ts_ms: NOW - H, short_apr_pct: null, long_apr_pct: -20.0, net_apr_pct: 20.0 },
        ],
      }),
    );
    render(
      <ScannerPairModal
        kind="spot_perp"
        base="FARTCOIN"
        spot={spotRow({ base_symbol: "FARTCOIN", spot_pair: "@162", direction: "reverse" })}
        onClose={() => undefined}
      />,
    );
    const fundingSvg = await screen.findByRole("img", { name: "Hourly net funding" });
    fireEvent.mouseMove(fundingSvg, { clientX: 200, clientY: 50 });
    const dialog = screen.getByRole("dialog");
    expect(within(dialog).getByText(/▲ Long -25%|▲ Long -20%/)).toBeInTheDocument();
    expect(within(dialog).queryByText(/▼ Short/)).toBeNull();
  });
});

it("averages funding over a real 24 hours even when only the last 24 hours are visible", () => {
  const hour = 3_600_000;
  const now = Date.UTC(2026, 11, 24, 12);
  const history = Array.from({ length: 168 }, (_, i) => ({
    ts_ms: now - (167 - i) * hour,
    net_apr_pct: i === 144 ? 500 : 10,
    short_apr_pct: null,
    long_apr_pct: null,
  })) as unknown as Parameters<typeof FundingChart>[0]["funding"];
  const visible = history.filter((p) => p.ts_ms >= now - 24 * hour);
  const { container } = render(<FundingChart funding={visible} history={history} scanner={[]} />);
  const svg = container.querySelector("svg")!;
  svg.getBoundingClientRect = () => ({ left: 0, width: 760, top: 0, height: 170 }) as DOMRect;
  const spike = visible.findIndex((p) => p.net_apr_pct === 500);
  fireEvent.mouseMove(svg, { clientX: 64 + (682 * spike) / (visible.length - 1), clientY: 10 });
  const tip = container.querySelector(".dm-tooltip")!;
  // (500 + 23 * 10) / 24, not the mean of the two visible hours
  expect(tip).toHaveTextContent("+30%");
  expect(tip).not.toHaveTextContent("+255%");
  expect(tip).toHaveTextContent("23.12 13:00 UTC");
});

it("explains the maker-cost and borrow reject codes instead of printing them", () => {
  const codes = ["alo_cost>8.0bps", "live_borrow_blocked:borrow_utilization_high:86.0%>=85.0%", "unverified_live_borrow:stale"];
  for (const code of codes) {
    expect(decodeReason(code, "ru").label).not.toBe(code);
    expect(decodeReason(code, "en").tip).not.toBe("Internal scanner filter code.");
  }
  expect(decodeReason(codes[0], "en").label).toBe("Maker entry cost > 8.0 bps");
  expect(decodeReason(codes[1], "en").tip).toContain("borrow_utilization_high:86.0%>=85.0%");
});
