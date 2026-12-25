import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import type { ReactElement } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { CommandPalette } from "../components/CommandPalette";
import { LiveAccountTab } from "../components/LiveAccountTab";
import { WalletBalancesTable, WalletRecentFillsTable } from "../components/LiveAccountTables";
import { LiveArbSpreadModal } from "../components/LiveArbSpreadModal";
import { MarketRadarWorkspace } from "../components/MarketRadarWorkspace";
import { OpenDealsSection } from "../components/OpenDealsSection";
import { PositionSpreadModal } from "../components/PositionSpreadModal";
import { fundDeals } from "../fundDeals";
import { LangProvider } from "../i18n";
import { arbSpreadsQuery } from "../liveArbSpreads";
import type {
  FundPositionRow,
  LiveAccountPayload,
  LiveArbSpreadRow,
  LiveArbSpreadsPayload,
  OverviewPayload,
  PaybackOpenPositionRow,
} from "../types";

/** Regression tests for the 25 December audit: palette, spreads scanner, wallet, radar and Yield Stack texts. */

const SEP = "\u202F";
const wrap = (ui: ReactElement) => <LangProvider>{ui}</LangProvider>;
const json = (body: unknown, status = 200) =>
  new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } });
const urlOf = (input: RequestInfo | URL) =>
  typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;

beforeEach(() => window.localStorage.setItem("hl_desk_lang", "en"));
afterEach(() => {
  vi.useRealTimers();
  vi.restoreAllMocks();
  window.localStorage.clear();
});

function fundRow(over: Partial<FundPositionRow>): FundPositionRow {
  return {
    strategy_id: "xs_funding_vr_paper", strategy_label_en: "XS Funding-Vol", strategy_label_ru: "XS Funding-Vol",
    category: "leg", symbol: "XRP", direction: "Short Perp", side: "short", notional_usd: 2300, hours_held: 10,
    entry_plus_exit_cost_usd: 1, earned_carry_usd: 1, basis_mtm_usd: -77, net_pnl_usd: -76, payback_pct: null,
    carry_payback_pct: null, carry_per_day_usd: null, live_apr_pct: null, eta_breakeven_hours: null,
    status_code: "recovering", status_en: "Basket leg", status_ru: "Нога корзины", sleeve_weight_pct: 8,
    sleeve_allocation_usd: 20_000, fund_scale: 0.36, ...over,
  };
}

const PT_LOT = fundRow({
  strategy_id: "hyperevm_yield_stack", strategy_label_en: "HyperEVM Yield Stack", strategy_label_ru: "HyperEVM Yield Stack",
  category: "reserve", symbol: "Pendle PT-sUSDx (Ethereum)", direction: "HyperEVM Yield Stack Reserve", side: null,
  notional_usd: 43_709, hours_held: null, net_pnl_usd: null, live_apr_pct: 13.35, carry_per_day_usd: 16,
  entry_plus_exit_cost_usd: 132.35, maturity_ms: 1_805_922_772_251,
});

const accountRow = (over: Partial<PaybackOpenPositionRow>): PaybackOpenPositionRow =>
  ({ ...fundRow({ category: "spread" }), strategy_id: "spot_perp_paper", strategy_label_en: "Spot + Perp",
    strategy_label_ru: "Спот + Перп", symbol: "NEAR", direction: "Long Spot / Short Perp", notional_usd: 6864, ...over }) as PaybackOpenPositionRow;

const overview = (payback: object, rest: object = {}) => ({ payback, ...rest }) as unknown as OverviewPayload;

describe("command palette: positions", () => {
  const data = overview({
    fund_positions: [
      PT_LOT,
      fundRow({}),
      fundRow({ strategy_id: "cex_dex_paper", category: "spread", symbol: "ENA", direction: "Short HL / Long OKX", notional_usd: 500 }),
    ],
    open_positions: [
      accountRow({}),
      accountRow({ strategy_id: "cex_dex_paper", symbol: "ENA", notional_usd: 9000 }),
      accountRow({ strategy_id: "autopilot", symbol: "Tier-0 Lending (12.5%)", direction: "Lending Reserve" }),
    ],
  });
  const group = (title: RegExp) =>
    Array.from(document.querySelectorAll(".cmdk-group")).find((g) => title.test(g.querySelector(".cmdk-group-title")?.textContent ?? ""));
  const items = (title: RegExp) => Array.from(group(title)?.querySelectorAll(".cmdk-item") ?? []).map((x) => x.textContent ?? "");

  function open(payload: OverviewPayload, onSelectDeal = vi.fn()) {
    render(wrap(<CommandPalette open data={payload} proMode onClose={() => {}} onRefresh={() => {}} onNavigate={() => {}} onSelectDeal={onSelectDeal} />));
    return { search: (q: string) => fireEvent.change(screen.getByRole("searchbox"), { target: { value: q } }), onSelectDeal };
  }

  it("lists what the fund holds as fund deals and keeps strategy accounts apart", () => {
    const { search, onSelectDeal } = open(data);
    search("xrp");
    expect(items(/Open Fund Deals/)).toEqual([expect.stringContaining(`$2${SEP}300`)]);
    fireEvent.click(group(/Open Fund Deals/)!.querySelector(".cmdk-item")!);
    expect(onSelectDeal).toHaveBeenCalledWith(expect.objectContaining({ strategy_id: "xs_funding_vr_paper", symbol: "XRP" }));
    search("PT-sUSDx");
    expect(items(/Open Fund Deals/)).toHaveLength(1);
    search("near");
    expect(items(/Open Fund Deals/)).toEqual([]);
    expect(items(/not the fund/)).toEqual([expect.stringContaining(`$6${SEP}864`)]);
    // The fund's share of a pair is listed once, in fund dollars
    search("ena short");
    expect([...items(/Open Fund Deals/), ...items(/not the fund/)]).toEqual([expect.stringContaining("$500")]);
    search("tier-0");
    expect(items(/not the fund/)).toEqual([]);
  });

  it("does not call account positions the fund's when an older backend sends nothing else", () => {
    open(overview({ open_positions: [accountRow({})] })).search("near");
    expect(items(/Open Fund Deals/)).toEqual([]);
    expect(items(/not the fund/)).toHaveLength(1);
  });

  it("keeps strategies in reach when a search matches dozens of basket legs", () => {
    const legs = Array.from({ length: 48 }, (_, i) => fundRow({ symbol: `COIN${i}`, strategy_label_en: "Funding basket" }));
    const accounts = Array.from({ length: 12 }, (_, i) => accountRow({ symbol: `ALT${i}`, strategy_label_en: "Funding carry" }));
    open(overview({ fund_positions: legs, open_positions: accounts })).search("funding");
    expect(items(/^Strategies$/).length).toBeGreaterThan(0);
  });

  it("shows the rows of a basket leg picked in the palette: it has no chart to open", async () => {
    const consumed = vi.fn();
    render(wrap(
      <OpenDealsSection
        data={data} deals={fundDeals(data, null)} simpleFund={false} stratFilter="all" onStratFilterChange={() => {}}
        onNavigateRadar={() => {}} onNavigateStrategies={() => {}} initialDealKey="xs_funding_vr_paper|XRP" onInitialDealConsumed={consumed}
      />,
    ));
    expect(consumed).toHaveBeenCalled();
    expect(await screen.findByRole("searchbox", { name: /Search open deals/ })).toHaveValue("XRP");
    expect(screen.queryByText("Pendle PT-sUSDx (Ethereum)")).toBeNull();
  });
});

function pair(coin: string, apr: number, over: Partial<LiveArbSpreadRow> = {}): LiveArbSpreadRow {
  return {
    coin, venue: "okx", venue_label: "OKX", venue_type: "CEX", direction: "Short HL / Long OKX", short_hl: true,
    hl_mark_px: 1, venue_mark_px: 1, favorable_basis_bps: 1, hl_apr_pct: apr, venue_apr_pct: 0, spread_apr_pct: apr,
    rt_cost_bps: 15, breakeven_hours: 5, hl_vol_m: 10, venue_vol_m: 10, hl_oi_m: 5, venue_oi_m: 5, ...over,
  } as LiveArbSpreadRow;
}

const spreadsPayload = (rows: LiveArbSpreadRow[], over: Partial<LiveArbSpreadsPayload> = {}): LiveArbSpreadsPayload => ({
  observed_at_utc: "2026-12-25 16:00:00 UTC", observed_at_ms: 1, cache_hit: false, cache_age_s: 0, cache_ttl_s: 4,
  hl_markets_count: 200, venues_ok: ["hyperliquid", "okx"], venues_failed: {}, total_candidates: rows.length, count: rows.length, rows, ...over,
});

describe("live spreads scanner", () => {
  const manyPairs = Array.from({ length: 150 }, (_, i) => pair(`C${i}`, 200 - i));
  const tableRows = () => document.querySelectorAll("tbody tr").length;

  it("says how many pairs are hidden and shows more on request", async () => {
    vi.spyOn(globalThis, "fetch").mockImplementation(async () => json(spreadsPayload(manyPairs)));
    render(wrap(<LiveAccountTab viewMode="spreads" proMode />));
    expect(await screen.findByText("Shown 60 of 150 pairs.")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Show more pairs" }));
    expect(tableRows()).toBe(120);
  });

  it("asks the API to filter all venue pairs, which its row limit cuts", async () => {
    const urls: string[] = [];
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = new URL(urlOf(input), "http://desk");
      urls.push(url.search);
      if (url.searchParams.get("include_cross_venue") !== "true") return json(spreadsPayload([pair("BTC", 12)]));
      return url.searchParams.get("coin") === "BTC"
        ? json(spreadsPayload([pair("BTC", 12, { venue: "okx:aster", venue_label: "OKX ↔ Aster", leg_a_venue: "okx", leg_b_venue: "aster" })]))
        : json(spreadsPayload(manyPairs.slice(0, 100), { total_candidates: 2116 }));
    });
    const user = userEvent.setup();
    render(wrap(<LiveAccountTab viewMode="spreads" proMode />));
    await user.click(await screen.findByRole("button", { name: "All venue pairs" }));
    expect(await screen.findByText(/100 pairs with the highest APR out of 2.116/)).toBeInTheDocument();
    await user.type(screen.getByLabelText("Search coin"), "BTC");
    expect(screen.queryByText(/No cross-exchange pairs match/)).toBeNull();
    expect(await screen.findByText("OKX ↔ Aster", undefined, { timeout: 3000 })).toBeInTheDocument();
    expect(urls.at(-1)).toContain("min_spread_apr_pct=10");
    // One request for the typed word, not one per letter
    expect(urls.filter((u) => u.includes("coin="))).toHaveLength(1);
  });

  it("filters Hyperliquid pairs in the browser unless the row limit can cut them too", () => {
    const filters = { scope: "hl" as const, coin: "BTC", venue: "okx", minVolUsd: 0 };
    expect(arbSpreadsQuery({ ...filters, minSpreadApr: 10 })).toBe("limit=500");
    expect(arbSpreadsQuery({ ...filters, minSpreadApr: 0 })).toBe("limit=500&min_spread_apr_pct=0&coin=BTC&venue=okx");
  });

  it("marks a pair that left the scan and offers the reversed one", async () => {
    let gone = false;
    vi.useFakeTimers({ shouldAdvanceTime: true });
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      if (!urlOf(input).includes("arb-spreads")) return json({ detail: "x" }, 503);
      return gone
        ? json(spreadsPayload([pair("INIT", 20, { short_hl: false, direction: "Long HL / Short OKX" })], { observed_at_utc: "2026-12-25 18:00:00 UTC" }))
        : json(spreadsPayload([pair("INIT", 1562), pair("ETH", 15)]));
    });
    render(wrap(<LiveAccountTab viewMode="spreads" proMode />));
    fireEvent.click(await screen.findByText("INIT"));
    const modal = () => screen.getByTestId("live-arb-spread-modal");
    expect(within(modal()).queryByTestId("pair-gone")).toBeNull();
    gone = true;
    await act(async () => { await vi.advanceTimersByTimeAsync(5000); });
    const note = within(modal()).getByTestId("pair-gone");
    expect(note).toHaveTextContent("last seen at 2026-12-25 16:00:00 UTC");
    // In the all-venues scope a pair also leaves the answer when others overtake it
    expect(note).toHaveTextContent("or its spread fell below the rows of the list");
    fireEvent.click(within(note).getByRole("button", { name: "Open the reversed pair" }));
    expect(within(modal()).queryByTestId("pair-gone")).toBeNull();
    expect(modal()).toHaveAccessibleName(/Long HL \/ Short OKX/);
  });

  it("simulates order book depth for a pair without a Hyperliquid leg", async () => {
    const urls: string[] = [];
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => { urls.push(urlOf(input)); return json({ detail: "x" }, 503); });
    render(wrap(<LiveArbSpreadModal row={pair("BTW", 90, { venue: "gate:aster", leg_a_label: "Gate.io", leg_b_label: "Aster" })} onClose={() => {}} />));
    await waitFor(() => expect(urls.some((u) => u.includes("arb-depth") && u.includes("venue=gate%3Aaster"))).toBe(true));
    expect(screen.queryByText(/available for Hyperliquid-anchored/)).toBeNull();
  });
});

describe("wallet", () => {
  const WALLET = "0x71C7656EC7ab88b098defB751B7401B5f6d8976F";
  const account = (over: Partial<LiveAccountPayload>) =>
    ({
      observed_at_utc: "2026-12-25 16:00:00 UTC", observed_at_ms: 1, network: "mainnet", account_address: WALLET, is_unified_account: false,
      degraded_sections: [], cache_hit: false, cache_age_s: 0, cache_ttl_s: 4,
      summary: { total_net_worth_usd: null, perp_equity_usd: null, free_margin_usd: 1, margin_used_usd: 0, gross_notional_usd: 0,
        net_delta_usd: 0, gross_leverage: 0, unrealized_pnl_usd: 0, spot_total_usd: 0, spot_non_usdc_usd: 0, vaults_equity_usd: 0,
        open_positions_count: 0, open_orders_count: null },
      positions: [], open_orders: [], spot_balances: [], vaults: [], subaccounts: [], recent_fills: [], ...over,
    }) as unknown as LiveAccountPayload;

  function openWallet(payload: LiveAccountPayload) {
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) =>
      urlOf(input).includes("/auth/session")
        ? json({ authenticated: true, address: WALLET, is_admin: false, admin_lock_enabled: false, expires_at_utc: null, available_accounts: [] })
        : json(payload));
    render(wrap(<LiveAccountTab viewMode="wallet" proMode />));
  }

  it("does not report zero positions and orders when a HIP-3 dex did not answer", async () => {
    openWallet(account({ degraded_sections: ["hip3", "hip3_orders"] }));
    expect(await screen.findByRole("button", { name: "Positions (—)" })).toBeInTheDocument();
    expect(screen.queryByText(/No open perpetual positions/)).toBeNull();
    fireEvent.click(screen.getByRole("button", { name: "Active Orders (—)" }));
    expect(screen.queryByText(/No active resting orders/)).toBeNull();
    expect(screen.getByText(/did not return this section/)).toBeInTheDocument();
  });

  it("names manual updates when polling is paused", async () => {
    openWallet(account({}));
    fireEvent.change(await screen.findByLabelText("Live poll interval"), { target: { value: "0" } });
    expect(await screen.findByText(/Manual updates/)).toBeInTheDocument();
    expect(document.body.textContent).not.toContain("manuals");
  });

  it("shows a dash for a token without a price and the date of a fill", () => {
    const token = { coin: "NEWTOK", total: 100_000, hold: 0, available: 100_000, mid_px_usd: null, value_usd: null, entry_ntl_usd: 5000 };
    const { unmount } = render(wrap(<WalletBalancesTable account={account({ spot_balances: [token] as never })} />));
    expect(document.querySelector("tbody tr")?.lastElementChild).toHaveTextContent("—");
    unmount();
    const fill = { tid: 1, oid: 1, coin: "BTC", dir: "Open Long", side: "BUY", px: 5, sz: 1, notional_usd: 5, fee_raw: 0, fee_usd: 0,
      fee_token: "USDC", closed_pnl_usd: 0, is_maker: true, time_ms: 1, time_utc: "2026-10-02 14:30:00 UTC" };
    render(wrap(<WalletRecentFillsTable fills={[fill] as never} />));
    expect(screen.getByText("2026-10-02 14:30:00")).toBeInTheDocument();
  });
});

describe("market radar", () => {
  const radar = (data: OverviewPayload | null, activeView: "yield" | "signals") =>
    render(wrap(<MarketRadarWorkspace data={data} proMode activeView={activeView} />));

  it("sorts every Boros market, not only the first ten", () => {
    const markets = Array.from({ length: 23 }, (_, i) => ({
      market_id: i, name: `Market ${i}`, symbol: `M${i}`, best_bid_apr_pct: i, floating_apr_pct: 1, days_to_maturity: 10, is_actionable: true,
    }));
    radar(overview({}, { boros: { markets, hl_and_spread_count: 23 } }), "yield");
    const table = screen.getByText("Market 0").closest("table")!;
    fireEvent.click(table.querySelectorAll("th")[2].querySelector("button")!);
    expect(table.querySelector("tbody tr")).toHaveTextContent("Market 22");
  });

  it("steps through the scanner modal in the order of the sorted table", async () => {
    vi.spyOn(globalThis, "fetch").mockImplementation(async () => json({}, 503));
    const row = (base: string, apr: number) => ({
      base_symbol: base, short_symbol: `xyz:${base}`, long_symbol: `io:${base}`, clean_streak: 2, direction_flips: 0, latest_apr_pct: apr,
      median_apr_pct: apr, median_oracle_div_bps: 1, ticks_seen: 5, raw_apr_streak: 2, active_in_latest_tick: true, both_growth_mode: false,
    });
    radar(overview({}, { frontier_history: { hip3_persistence: [row("NVDA", 40), row("DRAM", 30), row("SKHX", 20), row("NBIS", 10)] } }), "yield");
    const table = screen.getByText("NVDA", { selector: "strong" }).closest("table")!;
    fireEvent.click(table.querySelector("th button")!);
    fireEvent.click(table.querySelector("tbody tr")!);
    const dialog = await screen.findByRole("dialog");
    const seen = [dialog.querySelector("h2")?.textContent];
    for (let i = 0; i < 3; i++) {
      fireEvent.click(within(dialog).getByRole("button", { name: /Next/ }));
      seen.push(screen.getByRole("dialog").querySelector("h2")?.textContent);
    }
    expect(seen).toEqual(["DRAM", "NBIS", "NVDA", "SKHX"]);
  });

  it("calls the market calm only on a fresh scan", () => {
    const calm = /currently calm/;
    const events = { onchain_events: { observed_at_utc: "2026-12-25 04:00 UTC", any_alert: false } };
    const cases: Array<[OverviewPayload | null, RegExp]> = [
      [null, /No signal data/],
      [overview({}, events), calm],
      [overview({}, { ...events, artifact_freshness: { onchain_events: { exists: true, is_stale: true } } }), /out of date \(2026-12-25 04:00 UTC\)/],
    ];
    for (const [data, text] of cases) {
      const view = radar(data, "signals");
      expect(screen.getByText(text)).toBeInTheDocument();
      if (text !== calm) expect(screen.queryByText(calm)).toBeNull();
      view.unmount();
    }
  });
});

describe("Yield Stack lots in the position modal", () => {
  it("describes a Pendle PT as a bond with a maturity date and an exit cost, not as idle cash", () => {
    render(wrap(<PositionSpreadModal deal={PT_LOT} onClose={() => {}} />));
    const note = document.querySelector(".dm-note")!;
    // The lot keeps 24 March 21:12 UTC: whole days added to the time of the scan. The series matures on the 25th at 00:00.
    expect(note).toHaveTextContent("Matures on 25 March 2027");
    expect(note).toHaveTextContent("costs about $132 for the swap by the fund's estimate, plus the discount");
    expect(note).toHaveTextContent("losing its peg");
    expect(note).not.toHaveTextContent(/no trading fees|Idle cash/);
  });

  it("keeps the cash text for lending and tells a floating stablecoin apart", () => {
    const { unmount } = render(wrap(<PositionSpreadModal deal={{ ...PT_LOT, symbol: "Liminal Basis (LIMUSD, Unlevered)", maturity_ms: null }} onClose={() => {}} />));
    expect(document.querySelector(".dm-note")).toHaveTextContent("no maturity date");
    unmount();
    // Hedged staking is in the stack's target mix: neither a dollar token nor a bond in a stablecoin
    for (const symbol of ["kHYPE + Short HYPE Perp (Floating)", "Pendle PT-kHYPE + Short HYPE Perp"]) {
      const hedged = render(wrap(<PositionSpreadModal deal={{ ...PT_LOT, symbol, maturity_ms: null }} onClose={() => {}} />));
      expect(document.querySelector(".dm-note")).toHaveTextContent(/negative funding/);
      expect(document.querySelector(".dm-note")).not.toHaveTextContent(/stablecoin|dollar token/);
      hedged.unmount();
    }
    render(wrap(<PositionSpreadModal deal={{ ...PT_LOT, strategy_id: "tier0_lending_reserve", symbol: "Tier-0 Lending" }} onClose={() => {}} />));
    expect(document.querySelector(".dm-note")).toHaveTextContent("Idle cash");
  });
});
