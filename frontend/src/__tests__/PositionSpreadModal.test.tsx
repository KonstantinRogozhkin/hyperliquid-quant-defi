import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { PortfolioWorkspace } from "../components/PortfolioWorkspace";
import { PositionSpreadModal, SPREAD_POLL_MS, fmtPx, isReserveDeal, parseLegs } from "../components/PositionSpreadModal";
import type { OverviewPayload, PaybackOpenPositionRow, PositionSpreadPayload } from "../types";

/** Polling fetches carry an AbortSignal so closing the modal cancels in-flight requests. */
const SIGNAL_INIT = expect.objectContaining({ signal: expect.any(AbortSignal) });

const H = 3_600_000;
const NOW = 1_796_437_800_000;
const OPENED = NOW - 5 * H;

function row(over: Partial<PaybackOpenPositionRow> = {}): PaybackOpenPositionRow {
  return {
    strategy_id: "hip3_paper",
    strategy_label_en: "HIP-3 Cross-Venue",
    strategy_label_ru: "HIP-3 Меж-площадочный",
    symbol: "NATGAS",
    direction: "Short lighter:158 / Long xyz:NATGAS",
    notional_usd: 2413,
    hours_held: 76,
    entry_plus_exit_cost_usd: 2.1,
    earned_carry_usd: 9.1,
    basis_mtm_usd: -0.75,
    net_pnl_usd: 6.55,
    payback_pct: 100,
    carry_per_day_usd: -2.56,
    live_apr_pct: -38.8,
    eta_breakeven_hours: 0,
    status_code: "paid_back",
    status_en: "Paid back",
    status_ru: "Окупилась",
    ...over,
  };
}

function payload(over: Partial<PositionSpreadPayload> = {}): PositionSpreadPayload {
  const points = Array.from({ length: 8 }, (_, i) => {
    const ts = NOW - (7 - i) * H;
    const long = 3.5 + i * 0.002;
    const short = long + 0.004 - i * 0.0003;
    return { ts_ms: ts, long_px: long, short_px: short, spread_bps: ((short - long) / long) * 1e4 };
  });
  return {
    strategy_id: "hip3_paper",
    symbol: "NATGAS",
    kind: "same_asset",
    direction: "Short lighter:158 / Long xyz:NATGAS",
    opened_ms: OPENED,
    observed_at_ms: NOW,
    interval: "1h",
    legs: [
      { side: "long", venue: "xyz", symbol: "xyz:NATGAS", entry_px: 3.5, last_px: 3.52, has_history: true },
      { side: "short", venue: "lighter", symbol: "lighter:158", entry_px: 3.504, last_px: 3.522, has_history: true },
    ],
    points,
    entry_spread_bps: 11.43,
    current_spread_bps: 5.68,
    spread_change_bps: -5.75,
    entry_z: null,
    sources: ["candles:hl", "candles:lighter", "engine_last_mark"],
    warnings: [],
    ...over,
  };
}

function mockFetch(impl: (url: string) => Response | Promise<Response>) {
  const fn = vi.fn((input: RequestInfo | URL, _init?: RequestInit) => Promise.resolve(impl(String(input))));
  vi.stubGlobal("fetch", fn);
  return fn;
}

afterEach(() => {
  vi.useRealTimers();
  vi.unstubAllGlobals();
});

describe("PositionSpreadModal helpers", () => {
  it("parses two-leg directions and classifies reserves", () => {
    expect(parseLegs("Short lighter:158 / Long xyz:NATGAS")).toEqual([
      { side: "short", label: "lighter:158" },
      { side: "long", label: "xyz:NATGAS" },
    ]);
    expect(parseLegs("Short Perp TSMOM")).toBeNull();
    expect(isReserveDeal(row({ strategy_id: "autopilot", symbol: "HLP Savings (31.0%)", direction: "Direct HLP Vault Reserve" }))).toBe(true);
    expect(isReserveDeal(row({ strategy_id: "spot_perp_paper", symbol: "HLP Vault", direction: "Idle USDC Reserve" }))).toBe(true);
    expect(isReserveDeal(row({ strategy_id: "autopilot", symbol: "BTC (CTA)", direction: "Short Perp TSMOM" }))).toBe(false);
    expect(fmtPx(91234.56)).toBe("91\u202F234.56");
    expect(fmtPx(91000)).toBe("91\u202F000");
    expect(fmtPx(3.52)).toBe("3.52");
    expect(fmtPx(0.000012345)).toBe("0.00001234");
  });
});

describe("PositionSpreadModal", () => {
  it("fetches spread history and renders KPIs, both chart panels, leg cards and sources", async () => {
    const fetchFn = mockFetch(() => new Response(JSON.stringify(payload()), { status: 200 }));
    render(<PositionSpreadModal deal={row()} onClose={() => undefined} />);

    expect(fetchFn).toHaveBeenCalledWith("/api/v1/positions/spread-history?strategy_id=hip3_paper&symbol=NATGAS", SIGNAL_INIT);
    const chart = await screen.findByRole("img", { name: "Leg prices and spread over time" });
    expect(chart.querySelectorAll("path").length).toBeGreaterThanOrEqual(4);
    const dialog = screen.getByRole("dialog");
    const kpiValues = Array.from(dialog.querySelectorAll(".dm-kpi-value"));
    const kpiText = kpiValues.map((el) => el.textContent);
    expect(kpiText).toContain("+11bps");
    expect(kpiText).toContain("+5.7bps");
    // narrowing spread on a same-asset deal is favourable → green, with dollar effect
    const move = kpiValues.find((el) => el.textContent === "-5.8bps");
    expect(move?.className).toContain("pos");
    expect(within(dialog).getByText("≈ +$1")).toBeInTheDocument();
    expect(within(dialog).getByText("3.5 → 3.52")).toBeInTheDocument();
    expect(within(dialog).getByText(/candles:hl · candles:lighter · engine_last_mark/)).toBeInTheDocument();
    // every KPI carries a plain-language info tooltip
    expect(dialog.querySelectorAll(".dm-kpi .tip-icon").length).toBe(dialog.querySelectorAll(".dm-kpi").length);

    fireEvent.mouseMove(chart, { clientX: 10, clientY: 10 });
    expect(dialog.querySelector(".dm-tooltip")).not.toBeNull();
  });

  it("does not fetch for reserves and explains them instead", () => {
    const fetchFn = mockFetch(() => new Response("{}", { status: 200 }));
    render(
      <PositionSpreadModal
        deal={row({ strategy_id: "autopilot", symbol: "HLP Savings (31.0%)", direction: "Direct HLP Vault Reserve" })}
        onClose={() => undefined}
      />,
    );
    expect(fetchFn).not.toHaveBeenCalled();
    expect(screen.getByText(/It has no legs and no spread/)).toBeInTheDocument();
  });

  it("shows a friendly note on 404 and closes / navigates with the keyboard", async () => {
    mockFetch(() => new Response("{}", { status: 404 }));
    const onClose = vi.fn();
    const onNext = vi.fn();
    const onPrev = vi.fn();
    render(
      <PositionSpreadModal deal={row()} onClose={onClose} onNext={onNext} onPrev={onPrev} position={{ index: 0, total: 3 }} />,
    );
    expect(await screen.findByText(/no leg history to show/)).toBeInTheDocument();
    expect(screen.getByText("1 / 3")).toBeInTheDocument();
    fireEvent.keyDown(window, { key: "ArrowRight" });
    fireEvent.keyDown(window, { key: "ArrowLeft" });
    fireEvent.keyDown(window, { key: "Escape" });
    expect(onNext).toHaveBeenCalledTimes(1);
    expect(onPrev).toHaveBeenCalledTimes(1);
    expect(onClose).toHaveBeenCalledTimes(1);
  });

  it("renders a single-leg CTA chart without the spread panel", async () => {
    mockFetch(
      () =>
        new Response(
          JSON.stringify(
            payload({
              kind: "single",
              symbol: "BTC (CTA)",
              legs: [{ side: "short", venue: "hl", symbol: "BTC", entry_px: 91000, last_px: 90000, has_history: true }],
              points: [
                { ts_ms: NOW - 2 * H, long_px: null, short_px: 91000, spread_bps: null },
                { ts_ms: NOW - H, long_px: null, short_px: 90500, spread_bps: null },
                { ts_ms: NOW, long_px: null, short_px: 90000, spread_bps: null },
              ],
              entry_spread_bps: null,
              current_spread_bps: null,
              spread_change_bps: null,
            }),
          ),
          { status: 200 },
        ),
    );
    render(
      <PositionSpreadModal
        deal={row({ strategy_id: "autopilot", symbol: "BTC (CTA)", direction: "Short Perp TSMOM" })}
        onClose={() => undefined}
      />,
    );
    await screen.findByRole("img", { name: "Leg prices and spread over time" });
    expect(screen.queryByText("spread, bps")).toBeNull();
    expect(screen.queryByText("Spread now")).toBeNull();
    expect(screen.getByText(/entry 91 000$/)).toBeInTheDocument();
  });
});

describe("Portfolio active deals table", () => {
  it("shows tooltipped headers, leg chips and opens the modal on row click", async () => {
    mockFetch(() => new Response(JSON.stringify(payload()), { status: 200 }));
    const data = {
      payback: {
        strategies: [],
        open_positions: [row(), row({ symbol: "COMP", strategy_id: "cex_dex_paper", direction: "Long BINANCE / Short HL", live_apr_pct: 766.8 })],
      },
    } as unknown as OverviewPayload;
    render(
      <PortfolioWorkspace
        data={data}
        proMode={false}
        accountScope="demo"
        onAccountScopeChange={() => undefined}
        onNavigateRadar={() => undefined}
        onNavigateStrategies={() => undefined}
      />,
    );
    expect(screen.getAllByRole("columnheader").filter((th) => th.querySelector(".th-tip")).length).toBeGreaterThanOrEqual(8);
    const rows = document.querySelectorAll("tr.deal-row");
    expect(rows).toHaveLength(2);
    expect(rows[0].querySelectorAll(".leg-chip")).toHaveLength(2);
    expect(rows[1].querySelector(".apr-spike")).not.toBeNull();

    fireEvent.click(rows[1]);
    const dialog = await screen.findByRole("dialog");
    expect(within(dialog).getByRole("heading", { name: "COMP" })).toBeInTheDocument();
    expect(within(dialog).getByText("2 / 2")).toBeInTheDocument();
    fireEvent.keyDown(window, { key: "ArrowRight" });
    expect(await screen.findByRole("heading", { name: "NATGAS" })).toBeInTheDocument();
    fireEvent.click(within(screen.getByRole("dialog")).getByRole("button", { name: "Close" }));
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
  });
});

describe("PositionSpreadModal review fixes", () => {
  it("re-polls spread history while the modal stays open", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    const fetchFn = mockFetch(() => new Response(JSON.stringify(payload()), { status: 200 }));
    render(<PositionSpreadModal deal={row()} onClose={() => undefined} />);
    await screen.findByRole("img", { name: "Leg prices and spread over time" });
    expect(fetchFn).toHaveBeenCalledTimes(1);
    await vi.advanceTimersByTimeAsync(SPREAD_POLL_MS);
    expect(fetchFn).toHaveBeenCalledTimes(2);
    // still rendered (no flash back to the loading skeleton on refresh)
    expect(screen.getByRole("img", { name: "Leg prices and spread over time" })).toBeInTheDocument();
  });

  it("pauses re-polling while the tab is hidden and aborts the in-flight request on close", async () => {
    const setVisibility = (state: DocumentVisibilityState) => {
      Object.defineProperty(document, "visibilityState", { configurable: true, get: () => state });
      document.dispatchEvent(new Event("visibilitychange"));
    };
    vi.useFakeTimers({ shouldAdvanceTime: true });
    try {
      const fetchFn = mockFetch(() => new Response(JSON.stringify(payload()), { status: 200 }));
      const { unmount } = render(<PositionSpreadModal deal={row()} onClose={() => undefined} />);
      await screen.findByRole("img", { name: "Leg prices and spread over time" });
      expect(fetchFn).toHaveBeenCalledTimes(1);

      setVisibility("hidden");
      await vi.advanceTimersByTimeAsync(3 * SPREAD_POLL_MS);
      expect(fetchFn).toHaveBeenCalledTimes(1);
      setVisibility("visible");
      expect(fetchFn).toHaveBeenCalledTimes(2);

      const firstInit = fetchFn.mock.calls[0][1] as RequestInit | undefined;
      const latestInit = fetchFn.mock.calls[1][1] as RequestInit | undefined;
      expect(firstInit?.signal?.aborted).toBe(true);
      expect(latestInit?.signal?.aborted).toBe(false);
      unmount();
      expect(latestInit?.signal?.aborted).toBe(true);
      await vi.advanceTimersByTimeAsync(2 * SPREAD_POLL_MS);
      expect(fetchFn).toHaveBeenCalledTimes(2);
    } finally {
      Object.defineProperty(document, "visibilityState", { configurable: true, get: () => "visible" });
    }
  });

  it("explains instead of charting a pair whose entry is outside candle history", async () => {
    mockFetch(
      () =>
        new Response(
          JSON.stringify(
            payload({
              kind: "pair",
              legs: [
                { side: "long", venue: "hl", symbol: "xyz:NVDA", entry_px: null, last_px: 133, has_history: true },
                { side: "short", venue: "hl", symbol: "xyz:AVGO", entry_px: null, last_px: 314, has_history: true },
              ],
              entry_spread_bps: null,
              current_spread_bps: null,
              spread_change_bps: null,
            }),
          ),
          { status: 200 },
        ),
    );
    render(<PositionSpreadModal deal={row({ strategy_id: "stat_arb_paper", symbol: "xyz:NVDA/xyz:AVGO" })} onClose={() => undefined} />);
    expect(await screen.findByText(/older than the available candle history/)).toBeInTheDocument();
    expect(screen.queryByRole("img", { name: "Leg prices and spread over time" })).toBeNull();
  });

  it("keeps the selected deal by identity across overview refreshes and closes it when it disappears", async () => {
    mockFetch(() => new Response(JSON.stringify(payload()), { status: 200 }));
    const a = row({ symbol: "AAA", strategy_id: "cex_dex_paper", direction: "Long BYBIT / Short HL" });
    const b = row();
    const mk = (rows: PaybackOpenPositionRow[]) =>
      ({ payback: { strategies: [], open_positions: rows } }) as unknown as OverviewPayload;
    const props = {
      proMode: false,
      accountScope: "demo" as const,
      onAccountScopeChange: () => undefined,
      onNavigateRadar: () => undefined,
      onNavigateStrategies: () => undefined,
    };
    const { rerender } = render(<PortfolioWorkspace data={mk([a, b])} {...props} />);
    fireEvent.click(document.querySelectorAll("tr.deal-row")[1]);
    expect(await screen.findByRole("heading", { name: "NATGAS" })).toBeInTheDocument();

    // AAA closes and drops out of the list: the modal must stay on NATGAS, now as 1 / 1
    rerender(<PortfolioWorkspace data={mk([b])} {...props} />);
    expect(screen.getByRole("heading", { name: "NATGAS" })).toBeInTheDocument();
    expect(screen.queryByText("2 / 2")).toBeNull();

    // NATGAS itself closes: the modal closes instead of jumping to another deal
    rerender(<PortfolioWorkspace data={mk([a])} {...props} />);
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
    // and it does not reopen when NATGAS later comes back
    rerender(<PortfolioWorkspace data={mk([a, b])} {...props} />);
    expect(screen.queryByRole("dialog")).toBeNull();
  });
});
