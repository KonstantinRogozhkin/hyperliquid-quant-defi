import { act, render, screen, waitFor, within } from "@testing-library/react";
import { createElement, type ComponentProps } from "react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";
import { overviewUrl } from "../dataScope";
import App, {
  FETCH_TIMEOUT_MS,
  fmtBeta,
  fmtBps,
  fmtPct,
  fmtPriceUsd,
  fmtPx,
  fmtSignedUsd,
  fmtUsd,
  fx,
  parseUtcTs,
  sameBuildInfo,
  settlementDisplayTStat,
  settlementEffectiveTStat,
  signCls,
  workerLiveness,
} from "../App";
import { fmtGrouped, fmtInt } from "../helpers";
import { signCls as riskSignCls } from "../components/AnalyticsRiskTab";
import { MultiSeriesChart } from "../components/Charts";
import { ErrorBoundary } from "../components/ErrorBoundary";
import { LangProvider, ruPlural } from "../i18n";
import type { BuildInfo, OverviewPayload } from "../types";
import { UI_FEATURES } from "../uiMode";

// Transparent wrapper that counts Simple Home renders (used by the poll re-render regression test).
const simpleHomeRenders = vi.hoisted(() => ({ count: 0 }));
vi.mock("../components/SimpleHome", async (importOriginal) => {
  const actual = await importOriginal<typeof import("../components/SimpleHome")>();
  return {
    ...actual,
    SimpleHome: (props: ComponentProps<typeof actual.SimpleHome>) => {
      simpleHomeRenders.count += 1;
      return createElement(actual.SimpleHome, props);
    },
  };
});

const BASE_SHA = "3b4d8f21aa5fa13082fec5635eedd0252989f3a1";

function makeOverview(overrides: Partial<OverviewPayload> = {}): OverviewPayload {
  return {
    generated_at_utc: "2026-11-26T22:00:00Z",
    build_info: {
      service: "hl-backend",
      sha: BASE_SHA,
      built_at: "2026-11-26T21:55:00Z",
    },
    worker_status: {
      service: "hl-worker",
      build_sha: BASE_SHA,
      started_at_utc: "2026-11-26T20:00:00Z",
      heartbeat_utc: "2026-11-26T21:59:45Z",
      telegram_enabled: true,
      testnet_execution_enabled: false,
      jobs: [
        {
          name: "snapshot",
          description: "Hourly Hyperliquid funding snapshot",
          cron_expr: "50 * * * *",
          readonly: true,
          enabled: true,
          status_reason: "active",
          state: "ok",
          last_started_at_utc: "2026-11-26T21:50:00Z",
          last_finished_at_utc: "2026-11-26T21:50:12Z",
          last_exit_code: 0,
          last_duration_s: 12.4,
          runs_ok: 6,
          runs_failed: 0,
          next_run_utc: "2026-11-26T22:50:00Z",
        },
        {
          name: "testnet_executor",
          description: "Testnet ALO rebalancer",
          cron_expr: "10 */4 * * *",
          readonly: false,
          enabled: false,
          status_reason: "disabled (HL_ENABLE_TESTNET_EXECUTION=false)",
          state: "disabled",
          last_started_at_utc: null,
          last_finished_at_utc: null,
          last_exit_code: null,
          last_duration_s: null,
          runs_ok: 0,
          runs_failed: 0,
          next_run_utc: "2026-11-27T00:10:00Z",
        },
      ],
    },
    artifact_freshness: {
      metamodel_state: {
        exists: true,
        path: "hl_metamodel/state.json",
        updated_at_utc: "2026-11-26T20:05:10Z",
        age_minutes: 114.8,
      },
      testnet_audit: {
        exists: true,
        path: "hl_testnet_audit.jsonl",
        updated_at_utc: "2026-11-26T20:10:15Z",
        age_minutes: 109.7,
      },
    },
    paper: {
      ticks: 48,
      starting_capital_usd: 10000,
      equity_usd: 10245.5,
      return_pct: 2.455,
      active_positions: 2,
    },
    paper_ticks: [
      {
        tick_hour_ms: 1795636800000,
        equity_usd: 10000,
        net_pnl_usd: 0,
        fund_pnl_usd: 0,
        cost_pnl_usd: 0,
        turnover: 0.4,
      },
      {
        tick_hour_ms: 1795651200000,
        equity_usd: 10245.5,
        net_pnl_usd: 245.5,
        fund_pnl_usd: 260.0,
        cost_pnl_usd: -14.5,
        turnover: 0.1,
      },
    ],
    paper_positions: [
      {
        coin: "BTC",
        hl_weight: -0.18,
        cex_weight: 0.18,
        cex_venue: "bybit",
        last_hl_px: 91250.25,
        l2_spread_bps: 0.8,
        cum_pnl_usd: 42.15,
      },
      {
        coin: "SOL",
        hl_weight: 0.12,
        cex_weight: 0,
        cex_venue: "",
        last_hl_px: 214.5,
        l2_spread_bps: 1.9,
        cum_pnl_usd: -5.4,
      },
    ],
    settlement_meta: {
      span_days: 90,
      total_settlement_events: 12450,
      coins_collected: 30,
    },
    settlement_stats: [
      {
        strategy: "fade_post_00",
        bucket: "extreme_pos",
        split: "OOS",
        events: 310,
        mean_gross_bps: 6.4,
        t_stat: 3.85,
        win_rate_pct: 61.2,
        net_maker_bps: 3.4,
        net_taker_bps: -2.6,
      },
      {
        strategy: "fade_post_00",
        bucket: "extreme_pos",
        split: "IS",
        events: 620,
        mean_gross_bps: 7.1,
        t_stat: 4.9,
        win_rate_pct: 63.0,
        net_maker_bps: 4.1,
        net_taker_bps: -1.9,
      },
    ],
    frontier_history: {
      observed_at_utc: "2026-11-26T20:20:00Z",
      ny_session: "RTH",
      hlp_apr_pct: 14.25,
      total_logged: { hip3: 120 },
      hip3_persistence: [
        {
          base_symbol: "AAPL",
          short_symbol: "xyz:AAPL",
          long_symbol: "flx:AAPL",
          ticks_seen: 12,
          active_in_latest_tick: true,
          ticks_since_last_seen: 0,
          raw_apr_streak: 6,
          clean_streak: 5,
          direction_flips: 0,
          latest_apr_pct: 48.2,
          median_apr_pct: 41.5,
          median_oracle_div_bps: 6.4,
          both_growth_mode: true,
          any_only_isolated: false,
        },
        {
          base_symbol: "NVDA",
          short_symbol: "xyz:NVDA",
          long_symbol: "vntl:NVDA",
          ticks_seen: 9,
          active_in_latest_tick: true,
          ticks_since_last_seen: 0,
          raw_apr_streak: 3,
          clean_streak: 1,
          direction_flips: 2,
          latest_apr_pct: 32.0,
          median_apr_pct: 29.1,
          median_oracle_div_bps: 11.2,
          both_growth_mode: false,
          any_only_isolated: false,
        },
        {
          base_symbol: "TSLA",
          short_symbol: "xyz:TSLA",
          long_symbol: "flx:TSLA",
          ticks_seen: 5,
          active_in_latest_tick: false,
          ticks_since_last_seen: 3,
          raw_apr_streak: 0,
          clean_streak: 0,
          direction_flips: 0,
          latest_apr_pct: 25.0,
          median_apr_pct: 24.0,
          median_oracle_div_bps: 8.0,
          both_growth_mode: true,
          any_only_isolated: false,
        },
      ],
    },
    boros: {
      active_markets_count: 10,
      hl_and_spread_count: 2,
      markets: [
        {
          market_id: 1,
          name: "ETH-HL",
          symbol: "ETH-HL-MAR",
          underlying: "ETH",
          is_spread_market: false,
          days_to_maturity: 42,
          best_bid_apr_pct: 12.5,
          best_ask_apr_pct: 13.0,
          floating_apr_pct: 9.2,
          fixed_minus_float_bid_pct: 3.3,
          recommended_action: "SHORT_FIXED",
        },
      ],
    },
    yield_stack: {
      strategies: [
        {
          name: "kHYPE + Perp Short",
          rate_type: "Floating",
          gross_stacked_apr_pct: 19.5,
          capital_efficiency_pct: 85.0,
          net_deposit_apr_pct: 16.58,
          spread_vs_hlp_pct: 2.33,
          perp_leverage: 2,
          liq_buffer_pct: 42,
          key_risks: "LST depeg",
        },
      ],
    },
    cross_dex_paper: {
      starting_capital_usd: 10000,
      equity_usd: 10112.4,
      cum_funding_usd: 128.9,
      cum_basis_mtm_usd: 4.5,
      cum_costs_usd: 21.0,
      positions: {
        ETH: {
          coin: "ETH",
          direction: "SHORT_HL_LONG_LIGHTER",
          leg_notional_usd: 2000,
          hours_held: 14.5,
          entry_spread_apr_pct: 38.0,
          live_spread_apr_pct: 31.2,
          entry_l2_slip_bps: 1.5,
          entry_exec_basis_bps: 2.2,
        },
      },
      closed_pairs_count: 3,
      payback_achieved_count: 2,
    },
    cross_dex_all: [
      {
        coin: "HYPE",
        other_dex: "lighter",
        direction: "SHORT_HL_LONG_OTHER",
        hl_apr_pct: 45.0,
        other_apr_pct: 8.0,
        spread_apr_pct: 37.0,
        favorable_basis_bps: 3.2,
        breakeven_hours: 18.4,
      },
      {
        coin: "ARB",
        other_dex: "extended",
        direction: "LONG_HL_SHORT_OTHER",
        hl_apr_pct: 4.0,
        other_apr_pct: 22.0,
        spread_apr_pct: 18.0,
        favorable_basis_bps: 1.1,
        breakeven_hours: 42.0,
      },
    ],
    onchain_events: {
      observed_at_utc: "2026-11-26T21:45:00Z",
      hlp_tvl_usd: 412_500_000,
      hlp_mm_pnl: {
        pnl_source: "deposit_clean_vault_delta",
        hlp_pnl_delta_usd: 185_200,
        mm_pnl_regime: "CALM",
      },
      any_alert: true,
      active_alert_keys: ["H2_BTC_LIQ_WALL"],
    },
    liq_funding: {
      whales_scanned: 50,
      whales_with_positions: 34,
      clusters: [
        {
          coin: "BTC",
          mark_px: 91250,
          total_0_10_usd: 18_500_000,
          nearest_long_dist_pct: 3.4,
          nearest_short_dist_pct: 6.2,
          cascade_bias: "LONG_SQUEEZE",
        },
      ],
      funding_micro: [],
    },
    hyperevm: {
      chain: {
        block_number: 1842310,
        usdt0_peg_discount_bps: 1.25,
      },
      l1_read_oracles: [
        {
          coin: "HYPE",
          l1read_mark_px: 26.42,
          rest_mark_px: 26.41,
          drift_bps: 3.78,
        },
      ],
    },
    attribution: {
      equity_usd: 1018.45,
      open_positions_count: 7,
      total_fills: 41,
      maker_volume_share_pct: 96.5,
      real_alo_fill_rate_pct: 82.0,
      effective_fee_bps: 1.5,
      net_attributed_pnl_usd: 18.45,
      vw_markout_bps: 2.1,
      api_quota_health: "HEALTHY",
      min_liq_distance_pct: 18.4,
      total_volume_usd: 15240.0,
      per_coin: [
        {
          coin: "BTC",
          position_sz: -0.004,
          position_usd: 365.0,
          entry_px: 91200,
          current_mid: 91250,
          leverage_mode: "cross:3x",
          liq_px: 108000,
          liq_distance_pct: 18.4,
          fills_count: 14,
          fill_volume_usd: 6400,
          maker_share_pct: 100,
          net_pnl_usd: 9.25,
          vw_markout_bps: 1.8,
          adl_rank_score: 2.35,
        },
        {
          coin: "ETH",
          position_sz: 0.12,
          position_usd: 390.0,
          entry_px: 3250,
          current_mid: 3255,
          leverage_mode: "cross:3x",
          liq_px: 2100,
          liq_distance_pct: 35.5,
          fills_count: 9,
          fill_volume_usd: 4100,
          maker_share_pct: 92,
          net_pnl_usd: -2.1,
          vw_markout_bps: -0.4,
          adl_rank_score: 0.85,
        },
      ],
    },
    testnet_audit_recent: [
      {
        ts_ms: 1795651800000,
        observed_at_utc: "2026-11-26T20:10:00Z",
        status: "ok",
        violations: [],
        cancelled_count: 3,
        placed_count: 7,
        total_notional_usd: 380.34,
        high_water_mark_usd: 1020.0,
        blocked_isolated_coins: [],
      },
      {
        ts_ms: 1795637400000,
        observed_at_utc: "2026-11-26T16:10:00Z",
        status: "halted",
        violations: ["drawdown_kill_switch"],
        cancelled_count: 7,
        placed_count: 0,
        total_notional_usd: 0,
        high_water_mark_usd: 1020.0,
        blocked_isolated_coins: ["MEME"],
      },
    ],
    latency_bench: {
      iterations: 10000,
      p50_us: 14.2,
      p95_us: 21.0,
      p99_us: 28.7,
      throughput_ticks_per_sec: 68400,
    },
    mm_calibration: {
      BTC: {
        coin: "BTC",
        trades_count: 250,
        empirical_sigma_tau_bps: 2.8,
        kappa_per_bp: 0.42,
        arrival_a_per_sec: 1.5,
        r2_fit: 0.915,
        implied_min_half_spread_bps: 2.38,
        depth_curve: [
          { delta_bps: 1, lambda_per_sec: 1.1, fitted_lambda: 1.08 },
          { delta_bps: 3, lambda_per_sec: 0.45, fitted_lambda: 0.44 },
        ],
      },
    },
    ...overrides,
  };
}

function mockFetch(overview: OverviewPayload, feBuild?: BuildInfo) {
  const fe: BuildInfo = feBuild ?? {
    service: "hl-frontend",
    sha: BASE_SHA,
    built_at: "2026-11-26T21:55:00Z",
  };
  return vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
    const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
    if (url.includes("/api/v1/overview")) {
      return new Response(JSON.stringify(overview), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      });
    }
    if (url.includes("/build-info.json")) {
      return new Response(JSON.stringify(fe), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      });
    }
    if (url.includes("/api/v1/analytics")) {
      return new Response(
        JSON.stringify({
          generated_at_utc: "2026-11-26T22:00:00Z",
          leaderboard: [],
          curves: {},
          correlation: { ids: [], matrix: [], overlap_days: 0 },
          market_exposure: {},
          risk_exposure: {
            leverage_by_strategy: [],
            venue_concentration: [],
            asset_tier_concentration: [],
            total_nav_guard_triggers: 0,
          },
        }),
        { status: 200, headers: { "Content-Type": "application/json" } },
      );
    }
    if (url.includes("/api/v1/live/arb-spreads")) {
      return new Response(
        JSON.stringify({
          observed_at_utc: "2026-11-26 22:00:00 UTC",
          observed_at_ms: 1795651200000,
          cache_hit: false,
          cache_age_s: 0,
          cache_ttl_s: 4,
          hl_markets_count: 10,
          venues_ok: ["hyperliquid"],
          venues_failed: {},
          total_candidates: 0,
          count: 0,
          rows: [],
        }),
        { status: 200, headers: { "Content-Type": "application/json" } },
      );
    }
    return new Response("Not found", { status: 404 });
  });
}

function enableSimpleMode() {
  UI_FEATURES.simpleMode = true;
  window.localStorage.setItem("hl_desk_ui_mode", "simple");
}

afterEach(() => {
  UI_FEATURES.simpleMode = false;
});

function enableProMode() {
  window.localStorage.setItem("hl_desk_ui_mode", "pro");
}

function getNav() {
  return screen.getByRole("navigation", { name: /Dashboard sections|Разделы дашборда/i });
}

async function openFund(user: ReturnType<typeof userEvent.setup>) {
  await user.click(within(getNav()).getByRole("button", { name: /Autopilot Fund|Автопилот-фонд|My investments|Мои инвестиции/i }));
}

async function openLab(user: ReturnType<typeof userEvent.setup>) {
  await user.click(within(getNav()).getByRole("button", { name: /Testnet & R&D|Полигон и R&D/i }));
  await user.click(await screen.findByRole("button", { name: /R&D Lab|Лаборатория R&D/i }));
}

async function openAnalytics(user: ReturnType<typeof userEvent.setup>) {
  await user.click(within(getNav()).getByRole("button", { name: /Performance & Risk|Доходность и риски|^Returns$|^Доходность$/i }));
}

async function openExecution(user: ReturnType<typeof userEvent.setup>) {
  await user.click(within(getNav()).getByRole("button", { name: /Testnet & R&D|Полигон и R&D/i }));
  await user.click(await screen.findByRole("button", { name: /Testnet & Market Making|Боевой тест/i }));
}

async function openRadarSpreads(user: ReturnType<typeof userEvent.setup>) {
  await user.click(within(getNav()).getByRole("button", { name: /Market Radar|Сканер рынка/i }));
  await user.click(await screen.findByRole("button", { name: /Cross-Exchange Spreads|Межбиржевые спреды/i }));
}

async function openRadarYield(user: ReturnType<typeof userEvent.setup>) {
  await user.click(within(getNav()).getByRole("button", { name: /Market Radar|Сканер рынка/i }));
  await user.click(await screen.findByRole("button", { name: /Equities & Fixed Yield|Акции и фикс/i }));
}

async function openRadarSignals(user: ReturnType<typeof userEvent.setup>) {
  await user.click(within(getNav()).getByRole("button", { name: /Market Radar|Сканер рынка/i }));
  await user.click(await screen.findByRole("button", { name: /Market Signals & Whales|Сигналы рынка/i }));
}

async function openSystem(user: ReturnType<typeof userEvent.setup>) {
  await user.click(within(getNav()).getByRole("button", { name: /System|Система/i }));
}

describe("Formatting helpers", () => {
  it("enforces the Company Zero-Noise Numeric Display Policy (no pennies on $1+, no micro-noise %, no trailing zeros)", () => {
    // Whole dollars on $1+, sub-dollar only for real dust >= $0.05, zero-noise < $0.05 -> $0
    expect(fmtUsd(-5.4)).toBe("-$5");
    expect(fmtUsd(250567)).toBe("$250\u202F567");
    expect(fmtSignedUsd(69.62)).toBe("+$70");
    expect(fmtSignedUsd(0.004)).toBe("$0");
    expect(fmtUsd(-0.45)).toBe("-$0.45");
    expect(fmtUsd(-1_250_000)).toBe("-$1.25M");
    expect(fmtUsd(52_000_000)).toBe("$52M");
    expect(fmtUsd(-1_100_000_000)).toBe("-$1.1B");
    expect(fmtUsd(-0.0001, 2)).toBe("$0");
    expect(fmtUsd(null)).toBe("—");
    expect(fmtUsd(Number.NaN)).toBe("—");
    // Percentages: snap < 0.01% micro-noise to unsigned 0%, whole % >= 20%, strip trailing zeros
    expect(fmtPct(0.000001)).toBe("0%");
    expect(fmtPct(-0.003)).toBe("0%");
    expect(fmtPct(0)).toBe("0%");
    expect(fmtPct(0.04)).toBe("+0.04%");
    expect(fmtPct(6.9)).toBe("+6.9%");
    expect(fmtPct(46.6, 1)).toBe("+47%");
    expect(fx(37.0, 1, "%")).toBe("37%");
    expect(fx(21.8, 1, "%")).toBe("22%");
    // Bps & beta & scalars: strip trailing .0 and micro-noise
    expect(fmtBps(0.004)).toBe("0 bps");
    expect(fmtBps(16.5)).toBe("17 bps");
    expect(fmtBps(4.5)).toBe("4.5 bps");
    expect(fmtBeta(-0.0033)).toBe("0");
    expect(fmtBeta(0.12)).toBe("+0.12");
    expect(fx(null, 1, "h")).toBe("—");
    expect(fx(undefined, 1, "ч")).toBe("—");
    expect(fx(18.0, 1, "h")).toBe("18h");
    expect(fx(18.4, 1, "h")).toBe("18.4h");
    // Unit asset prices preserve precision & scientific-notation exponents when trimming mantissa zeros
    expect(fmtPx(60420)).toBe("60\u202F420");
    expect(fmtPx(59137.4)).toBe("59\u202F137.4");
    expect(fmtPriceUsd(1.234)).toBe("$1.234");
    expect(fmtPriceUsd(0.01234)).toBe("$0.01234");
    expect(fmtPx(0.4215)).toBe("0.4215");
    expect(fmtPx(1.234e-10)).toBe("1.234e-10");
    expect(fmtPx(1.2e-10)).toBe("1.2e-10");
    // Counts, blocks, and quantities use narrow no-break space thousands grouping (never English commas)
    expect(fmtInt(52516174)).toBe("52\u202F516\u202F174");
    expect(fmtInt(125000, " tps")).toBe("125\u202F000 tps");
    expect(fmtGrouped(12345.67, 4)).toBe("12\u202F345.67");
    expect(fmtGrouped(0.00001, 4)).toBe("0");
  });
});

describe("App", () => {
  it("opens in PRO with no way into the switched-off Simple mode, even for a saved Simple choice", async () => {
    window.localStorage.setItem("hl_desk_ui_mode", "simple");
    mockFetch(makeOverview());
    const user = userEvent.setup();
    render(<App />);
    expect(await screen.findByTestId("home-top-portfolios")).toBeInTheDocument();
    expect(screen.queryByTestId("simple-home")).toBeNull();
    expect(screen.queryByRole("button", { name: "Simple" })).toBeNull();
    expect(screen.queryByRole("button", { name: "PRO" })).toBeNull();
    await user.click(screen.getByTestId("cmdk-trigger"));
    const palette = await screen.findByTestId("command-palette");
    await user.type(within(palette).getByRole("searchbox"), "simple");
    expect(within(palette).queryByText("Switch to Simple mode")).toBeNull();
  });

  it("renders overview telemetry, FE/BE SHA badge, -$5.40 signed PnL, and filters Metamodel Open Positions", async () => {
    enableSimpleMode();
    mockFetch(makeOverview());
    const user = userEvent.setup();

    render(<App />);

    expect(await screen.findByRole("heading", { name: /Hyperliquid Quant DeFi/ })).toBeInTheDocument();
    expect(await screen.findByTestId("simple-home")).toHaveTextContent("Market: on-chain alerts");
    expect(screen.getByRole("button", { name: "Simple" })).toHaveAttribute("aria-pressed", "true");
    // Unified header: the same controls render in both modes, so switching Simple/PRO never shifts them.
    const header = screen.getByRole("banner");
    const controlsIn = () =>
      within(header).getAllByRole("button").map((b) => b.getAttribute("aria-label") || b.textContent);
    const simpleControls = controlsIn();
    expect(screen.getByText("FE 3b4d8f21 · BE 3b4d8f21")).toHaveClass("pill-info");

    await user.click(screen.getByRole("button", { name: "PRO" }));
    expect(controlsIn()).toEqual(simpleControls);
    const shaPill = screen.getByText("FE 3b4d8f21 · BE 3b4d8f21");
    expect(shaPill).toHaveClass("pill-info");

    await openLab(user);

    // Metamodel positions table shows both BTC and SOL (with -$5, never $-5)
    const posSection = screen.getByText("Metamodel Open Positions (Live Paper Ledger)").closest("section")!;
    expect(within(posSection).getByText("BTC")).toBeInTheDocument();
    expect(within(posSection).getByText("SOL")).toBeInTheDocument();
    expect(within(posSection).getByText("-$5")).toBeInTheDocument();
    expect(within(posSection).getByText("bybit")).toBeInTheDocument();
    expect(within(posSection).getByText("HL-only")).toBeInTheDocument();

    // Filter by ticker
    const search = screen.getByPlaceholderText(/Filter coin/i);
    await user.type(search, "btc");
    expect(within(posSection).getByText("BTC")).toBeInTheDocument();
    expect(within(posSection).queryByText("SOL")).not.toBeInTheDocument();

    // Settlement split selector switches between OOS (310 events) and IS (620 events)
    const settleSection = screen.getByText(":00 Funding Settlement OOS Study").closest("section")!;
    expect(within(settleSection).getByText("310")).toBeInTheDocument();
    expect(within(settleSection).getByText("OOS")).toHaveClass("badge-ok");
    expect(within(settleSection).queryByText("620")).not.toBeInTheDocument();
    await user.selectOptions(within(settleSection).getByRole("combobox"), "IS");
    expect(within(settleSection).getByText("620")).toBeInTheDocument();
    expect(within(settleSection).getByText("IS")).toHaveClass("badge-cyan");
  });

  it("flags FE/BE SHA mismatch with warning pill including when BE is dev and FE is pinned", async () => {
    mockFetch(makeOverview({ build_info: { service: "hl-backend", sha: "dev", built_at: "" } }), {
      service: "hl-frontend",
      sha: "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
      built_at: "2026-11-26T21:00:00Z",
    });

    render(<App />);

    const shaPill = await screen.findByText("FE aaaaaaaa · BE dev");
    expect(shaPill).toHaveClass("pill-warn");
  });

  it("filters HIP-3 persistence rows by Active only, Only steady (0 flips), and ticker search", async () => {
    mockFetch(
      makeOverview({
        hip3_paper: {
          starting_capital_usd: 50000,
          equity_usd: 50042.5,
          return_pct: 0.085,
          margin_locked_usd: 7500,
          margin_utilization_pct: 15.0,
          cum_funding_usd: 48.2,
          cum_basis_mtm_usd: 1.8,
          cum_costs_usd: 7.5,
          observed_at_utc: "2026-11-27 12:22 UTC",
          ny_session: "US_PREMARKET",
          closed_pairs_count: 1,
          payback_achieved_count: 1,
          positions: {
            MU: {
              base_symbol: "MU",
              short_symbol: "io:MU",
              long_symbol: "xyz:MU",
              short_dex: "io",
              long_dex: "xyz",
              both_growth_mode: true,
              any_only_isolated: true,
              margin_mode: "isolated",
              leg_notional_usd: 2500,
              margin_locked_usd: 2500,
              hours_held: 8.0,
              entry_spread_apr_pct: 80.0,
              live_spread_apr_pct: 106.5,
              live_oracle_div_bps: 4.2,
              entry_l2_slip_bps: 3.1,
              entry_exec_basis_bps: 12.4,
              cum_funding_usd: 4.5,
              cum_basis_mtm_usd: 1.2,
              cum_cost_usd: 1.2,
              net_pnl_usd: 4.5,
              clean_streak: 4,
            },
          },
        },
      }),
    );
    enableProMode();
    const user = userEvent.setup();

    render(<App />);
    await screen.findByRole("heading", { name: /Hyperliquid Quant DeFi/ });

    await openRadarYield(user);

    const hip3PaperSection = screen.getByText("HIP-3 Split-Margin Paper Ledger").closest("section")!;
    expect(within(hip3PaperSection).getByText("$50 043")).toBeInTheDocument();
    expect(within(hip3PaperSection).getByText(/Fees -\$8/)).toBeInTheDocument();
    expect(within(hip3PaperSection).getByText("MU")).toBeInTheDocument();
    expect(within(hip3PaperSection).getByText("Isolated")).toHaveClass("badge-warn");

    const hip3Section = screen.getByText("HIP-3 Cross-Builder Spread Persistence").closest("section")!;
    expect(within(hip3Section).getByText("AAPL")).toBeInTheDocument();
    expect(within(hip3Section).getByText("NVDA")).toBeInTheDocument();
    expect(within(hip3Section).queryByText("TSLA")).not.toBeInTheDocument();

    await user.click(screen.getByLabelText("Active only"));
    expect(within(hip3Section).getByText("TSLA")).toBeInTheDocument();
    expect(within(hip3Section).getByText("Stale (-3t)")).toBeInTheDocument();

    await user.click(screen.getByLabelText("Only steady (0 flips)"));
    expect(within(hip3Section).getByText("AAPL")).toBeInTheDocument();
    expect(within(hip3Section).queryByText("NVDA")).not.toBeInTheDocument();
    expect(within(hip3Section).queryByText("TSLA")).not.toBeInTheDocument();
  });

  it("renders Testnet & MM flat positions as Flat (never L $0.00), 0-fill Maker as —, 15m risk KPIs, and calibration warning", async () => {
    const base = makeOverview();
    mockFetch(
      makeOverview({
        attribution: {
          ...base.attribution,
          mixed_account_warning: "22% fill volume is from non-audited MM orders",
          per_coin: [
            ...(base.attribution?.per_coin as unknown[]),
            {
              coin: "ZRO",
              position_sz: 0,
              position_usd: 0,
              entry_px: 0,
              current_mid: 4.12,
              leverage_mode: "flat",
              liq_px: null,
              liq_distance_pct: null,
              fills_count: 0,
              fill_volume_usd: 0,
              maker_share_pct: 100,
              net_pnl_usd: -0.45,
              vw_markout_bps: null,
              adl_rank_score: null,
            },
          ],
        },
        testnet_risk: {
          equity_usd: 1018.45,
          free_margin_usd: 742.1,
          high_water_mark_usd: 1025.0,
          drawdown_pct: 0.64,
          drawdown_from_peak_pct: 6.9,
          kill_switch_drawdown_pct: 5.0,
          open_positions: 2,
          gross_notional_usd: 755.0,
          gross_leverage: 0.74,
          max_mark_oracle_dev_pct: -16.96,
          max_mark_oracle_dev_coin: "GRAM",
          orphan_positions: {
            GRAM: { szi: -30, notional_usd: -48.5, unrealized_pnl_usd: 0.01, book: "empty" },
          },
          orphan_notional_usd: 48.5,
        },
        mm_calibration: {
          BTC: {
            coin: "BTC",
            trades_count: 12,
            empirical_sigma_tau_bps: 2.8,
            kappa_per_bp: 0.42,
            arrival_a_per_sec: 1.5,
            r2_fit: 0.31,
            implied_min_half_spread_bps: 2.38,
            calibration_ok: false,
            calibration_reject_reason: "low_r2_fit:0.3100<0.50",
            depth_curve: [
              { delta_bps: 1, lambda_per_sec: 1.1, fitted_lambda: 1.08 },
              { delta_bps: 3, lambda_per_sec: 0.45, fitted_lambda: 0.44 },
            ],
          },
        },
      }),
    );
    enableProMode();
    const user = userEvent.setup();

    render(<App />);
    await screen.findByRole("heading", { name: /Hyperliquid Quant DeFi/ });

    await openExecution(user);

    expect(screen.getByText(/22% fill volume is from non-audited MM orders/)).toBeInTheDocument();
    expect(screen.getByText(/Peak DD 6\.9%/)).toBeInTheDocument();
    expect(screen.getByText("$742")).toBeInTheDocument();
    expect(screen.getByText("$49")).toBeInTheDocument();
    expect(screen.getByText("Orphan pos: 1")).toBeInTheDocument();
    expect(screen.getByText("-17%")).toHaveClass("warn");

    const attrSection = screen.getByText("Per-Coin Testnet Attribution, Liq Distance & ADL Rank").closest("section")!;
    const zroRow = within(attrSection).getByText("ZRO").closest("tr")!;
    expect(within(zroRow).getByText("Flat")).toHaveClass("muted");
    expect(within(zroRow).queryByText(/L \$0\.00/)).not.toBeInTheDocument();
    expect(within(zroRow).queryByText("100%")).not.toBeInTheDocument();
    expect(within(zroRow).getByText("-$0.45")).toHaveClass("neg");

    // 12 trades are not a small sample: the badge names the backend's own reason
    expect(screen.getByText("Rejected: the curve fits poorly")).toHaveClass("badge-warn");
    expect(screen.queryByText(/Low sample/)).not.toBeInTheDocument();
  });

  it("renders 5-DEX L2 slippage & depth_be_10k_h (with clean — on null), live 15m H2/H5/H6 events, and failed job last_error", async () => {
    const base = makeOverview();
    mockFetch(
      makeOverview({
        cross_dex_all: [
          {
            coin: "HYPE",
            other_dex: "lighter",
            direction: "SHORT_HL_LONG_OTHER",
            hl_apr_pct: 45.0,
            other_apr_pct: 8.0,
            spread_apr_pct: 37.0,
            favorable_basis_bps: 3.2,
            exec_basis_10k_bps: -1.8,
            l2_slip_10k_bps: 2.4,
            depth_be_10k_h: 11.6,
            breakeven_hours: 8.0,
          },
          {
            coin: "BTC",
            other_dex: "paradex",
            direction: "LONG_HL_SHORT_OTHER",
            hl_apr_pct: 4.0,
            other_apr_pct: 16.5,
            spread_apr_pct: 12.5,
            favorable_basis_bps: -119.0,
            exec_basis_10k_bps: -119.0,
            l2_slip_10k_bps: 88.0,
            depth_be_10k_h: null,
            breakeven_hours: null,
          },
        ],
        onchain_events: {
          observed_at_utc: "2026-11-26T21:45:00Z",
          hlp_tvl_usd: 412_500_000,
          hlp_mm_pnl: {
            pnl_source: "vault_pnlHistory_deposit_clean",
            hlp_pnl_delta_usd: 185_200,
            mm_pnl_regime: "CALM",
          },
          any_alert: true,
          active_alert_keys: ["H2:ETH"],
          h2_events: [
            {
              coin: "ETH",
              mark_px: 3320,
              total_0_5_usd: 14_200_000,
              total_0_10_usd: 52_000_000,
              nearest_wall_pct: 2.1,
              cascade_bias: "downside_cascade",
              alert: true,
            },
          ],
          h5_events: [
            {
              coin: "SOL",
              hlp_side: "HLP_SHORT",
              hlp_net_usd: -420_000,
              hlp_tvl_share_pct: 0.102,
              vaults_holding: 2,
              alert: true,
            },
          ],
          h6_events: [
            {
              coin: "INIT",
              mid_vs_mark_bps: -4.2,
              mark_vs_oracle_bps: -110.9,
              funding_apr_pct: -840.0,
              stress_type: "CROWDED_FUNDING_BASIS",
              alert: false,
            },
          ],
        },
        worker_status: {
          ...base.worker_status!,
          jobs: [
            ...base.worker_status!.jobs,
            {
              name: "cross_dex_scan",
              description: "5-DEX Funding & L2 Depth Scan",
              cron_expr: "25 */4 * * *",
              readonly: true,
              enabled: true,
              status_reason: "active",
              state: "failed",
              last_started_at_utc: "2026-11-26T20:25:00Z",
              last_finished_at_utc: "2026-11-26T20:25:09Z",
              last_exit_code: 1,
              last_duration_s: 9.0,
              last_error: "httpx.ReadTimeout: Paradex orderbook timeout",
              runs_ok: 4,
              runs_failed: 1,
              next_run_utc: "2026-11-27T00:25:00Z",
            },
          ],
        },
      }),
    );
    enableProMode();
    const user = userEvent.setup();

    render(<App />);
    await screen.findByRole("heading", { name: /Hyperliquid Quant DeFi/ });

    // 5-DEX sub-view: shows depth_be_10k_h=11.6h, l2_slip_10k_bps=88 bps, and clean "—" (never "—h") for null breakeven
    await openRadarSpreads(user);
    const dexSection = screen.getByText("5-DEX Live Funding & Basis Opportunities").closest("section")!;
    expect(within(dexSection).getByText("11.6h")).toBeInTheDocument();
    expect(within(dexSection).getByText("88 bps")).toBeInTheDocument();
    expect(dexSection.textContent).not.toContain("—h");

    // Market Signals sub-view: prefers 15m h2_events (ETH $52M) over stale 4h clusters, and renders H5 + H6 tables
    await openRadarSignals(user);
    expect(screen.getByText("$52M")).toBeInTheDocument();
    expect(screen.getByText("HLP_SHORT")).toBeInTheDocument();
    expect(screen.getByText("-$420 000")).toBeInTheDocument();
    expect(screen.getByText("CROWDED_FUNDING_BASIS")).toBeInTheDocument();

    // System workspace: surfaces last_error on failed job
    await openSystem(user);
    expect(await screen.findByText(/Paradex orderbook timeout/)).toBeInTheDocument();
  });

  it("sorts :00 Settlement rows by net_maker_bps descending before slicing so star OOS buckets are top-ranked", async () => {
    const lowRows = Array.from({ length: 12 }, (_, idx) => ({
      strategy: `noise_rule_${idx}`,
      bucket: `bucket_${idx}`,
      split: "holdout",
      events: 100,
      mean_gross_bps: 1.0,
      t_stat: 0.5,
      win_rate_pct: 50,
      net_maker_bps: -2.0 - idx * 0.1,
      net_taker_bps: -8.0,
    }));
    const starRow = {
      strategy: "post_unwind_fade_15m",
      bucket: "APR<=-50% + pre15m>0",
      split: "holdout",
      events: 84,
      mean_gross_bps: 55.37,
      t_stat: 4.08,
      win_rate_pct: 71.4,
      net_maker_bps: 52.37,
      net_taker_bps: 46.37,
    };

    mockFetch(makeOverview({ settlement_stats: [...lowRows, starRow] }));
    const user = userEvent.setup();
    render(<App />);
    await screen.findByRole("heading", { name: /Hyperliquid Quant DeFi/ });
    await openLab(user);

    const settleSection = screen.getByText(":00 Funding Settlement OOS Study").closest("section")!;
    const bodyRows = within(settleSection).getAllByRole("row").slice(1);
    expect(bodyRows[0]).toHaveTextContent("APR<=-50% + pre15m>0");
    expect(bodyRows[0]).toHaveTextContent("52 bps");
  });

  it("surfaces backend error state and recovers on manual Refresh", async () => {
    let calls = 0;
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
      if (url.includes("/api/v1/overview")) {
        calls += 1;
        if (calls === 1) {
          return new Response("upstream down", { status: 503 });
        }
        return new Response(JSON.stringify(makeOverview({ onchain_events: null })), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      return new Response(JSON.stringify({ service: "hl-frontend", sha: BASE_SHA, built_at: "" }), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      });
    });

    const user = userEvent.setup();
    render(<App />);

    expect(await screen.findByText(/Backend \/api\/v1\/overview returned HTTP 503/i)).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: "Refresh" }));
    await waitFor(() => {
      expect(screen.queryByText(/Backend unreachable:/i)).not.toBeInTheDocument();
    });
    // Recovered, but the on-chain collector has nothing to say: that is not a calm market.
    expect(await screen.findByText("Market: no data")).toBeInTheDocument();
  });

  it("sends If-None-Match on subsequent polls and reuses cached overview/analytics on HTTP 304", async () => {
    const seenIfNoneMatch: Record<string, string | null> = {};
    let ovCalls = 0;
    let anCalls = 0;
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
      const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
      const hdrs = (init?.headers ?? {}) as Record<string, string>;
      const inm = hdrs["If-None-Match"] ?? hdrs["if-none-match"] ?? null;
      if (url.includes("/api/v1/overview")) {
        ovCalls += 1;
        seenIfNoneMatch[`ov_${ovCalls}`] = inm;
        if (ovCalls === 1) {
          return new Response(JSON.stringify(makeOverview()), {
            status: 200,
            headers: { "Content-Type": "application/json", ETag: 'W/"ov-tag-1"', "Cache-Control": "no-store" },
          });
        }
        return new Response(null, {
          status: 304,
          headers: { ETag: 'W/"ov-tag-1"', "Cache-Control": "no-store" },
        });
      }
      if (url.includes("/api/v1/analytics")) {
        anCalls += 1;
        seenIfNoneMatch[`an_${anCalls}`] = inm;
        if (anCalls === 1) {
          return new Response(
            JSON.stringify({
              generated_at_utc: "2026-12-05 19:00 UTC",
              leaderboard: [],
              curves: {},
            }),
            {
              status: 200,
              headers: { "Content-Type": "application/json", ETag: 'W/"an-tag-1"', "Cache-Control": "no-store" },
            },
          );
        }
        return new Response(null, {
          status: 304,
          headers: { ETag: 'W/"an-tag-1"', "Cache-Control": "no-store" },
        });
      }
      return new Response(JSON.stringify({ service: "hl-frontend", sha: BASE_SHA, built_at: "" }), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      });
    });

    const user = userEvent.setup();
    render(<App />);
    await screen.findByRole("heading", { name: /Hyperliquid Quant DeFi/ });
    expect(seenIfNoneMatch.ov_1).toBeNull();
    expect(seenIfNoneMatch.an_1).toBeNull();

    await user.click(screen.getByRole("button", { name: "Refresh" }));
    await waitFor(() => {
      expect(ovCalls).toBeGreaterThanOrEqual(2);
      expect(anCalls).toBeGreaterThanOrEqual(2);
    });
    expect(seenIfNoneMatch.ov_2).toBe('W/"ov-tag-1"');
    expect(seenIfNoneMatch.an_2).toBe('W/"an-tag-1"');
    expect(screen.queryByText(/returned HTTP 304/i)).not.toBeInTheDocument();
    expect(screen.getByRole("heading", { name: /Hyperliquid Quant DeFi/ })).toBeInTheDocument();
  });

  it("does not re-render the desk on a poll where overview/analytics are 304 and the build is unchanged", async () => {
    enableSimpleMode();
    let ovCalls = 0;
    let feCalls = 0;
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
      if (url.includes("/api/v1/overview")) {
        ovCalls += 1;
        if (ovCalls === 1) {
          return new Response(JSON.stringify(makeOverview()), {
            status: 200,
            headers: { "Content-Type": "application/json", ETag: 'W/"ov-tag-1"' },
          });
        }
        return new Response(null, { status: 304, headers: { ETag: 'W/"ov-tag-1"' } });
      }
      if (url.includes("/build-info.json")) {
        feCalls += 1;
        // A fresh but identical payload on every poll.
        return new Response(JSON.stringify({ service: "hl-frontend", sha: BASE_SHA, built_at: "2026-12-16T00:00:00Z" }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      return new Response("Not found", { status: 404 });
    });

    render(<App />);
    await screen.findByTestId("simple-home");
    await waitFor(() => expect(feCalls).toBe(1));
    // Let first-load follow-ups (lazy glossary, session restore) finish: wait until renders stop changing.
    let prev = -1;
    while (prev !== simpleHomeRenders.count) {
      prev = simpleHomeRenders.count;
      await act(async () => {
        await new Promise((r) => setTimeout(r, 50));
      });
    }
    const settled = simpleHomeRenders.count;
    expect(settled).toBeGreaterThan(0);

    // Returning to the tab triggers an immediate poll (same path as the 60 s interval).
    await act(async () => {
      document.dispatchEvent(new Event("visibilitychange"));
      await new Promise((r) => setTimeout(r, 50));
    });
    expect(ovCalls).toBe(2);
    expect(feCalls).toBe(2);
    // Identical build-info must not hand App a new object: nothing below it re-renders.
    expect(simpleHomeRenders.count).toBe(settled);
  });

  it("sameBuildInfo compares build-info payloads by content", () => {
    const a: BuildInfo = { service: "hl-frontend", sha: "abc", built_at: "t1" };
    expect(sameBuildInfo(a, { ...a })).toBe(true);
    expect(sameBuildInfo(a, { ...a, sha: "def" })).toBe(false);
    expect(sameBuildInfo(a, { ...a, built_at: "t2" })).toBe(false);
    expect(sameBuildInfo(null, a)).toBe(false);
    expect(sameBuildInfo(null, null)).toBe(true);
  });

  it("renders analyticsError banner on Analytics & Risk tab when /api/v1/analytics returns HTTP 500", async () => {
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
      if (url.includes("/api/v1/analytics")) {
        return new Response("analytics boom", { status: 500 });
      }
      if (url.includes("/api/v1/overview")) {
        return new Response(JSON.stringify(makeOverview()), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      return new Response(JSON.stringify({ service: "hl-frontend", sha: BASE_SHA, built_at: "" }), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      });
    });

    const user = userEvent.setup();
    render(<App />);
    await screen.findByRole("heading", { name: /Hyperliquid Quant DeFi/ });

    await openAnalytics(user);
    expect(await screen.findByText(/Backend \/api\/v1\/analytics returned HTTP 500/i)).toBeInTheDocument();
    expect(screen.queryByText(/No strategy ticks persisted yet/i)).not.toBeInTheDocument();
  });

  it("renders Neutral-style Analytics & Risk tab with Net-mode streaks, Correlation guard, OLS keyboard selection, and 14d APY methodology", async () => {
    enableSimpleMode();
    const overview = makeOverview({
      autopilot: {
        starting_capital_usd: 250000,
        gross_equity_usd: 254200,
        net_equity_usd: 253600,
        gross_share_price: 1.0168,
        net_share_price: 1.0144,
        hwm_net_share_price: 1.0144,
        gross_return_pct: 1.68,
        net_return_pct: 1.44,
        cum_mgmt_fee_usd: 120,
        cum_perf_fee_usd: 480,
        cum_rebalance_cost_usd: 15,
        sleeves: [
          {
            name: "spot_perp_paper",
            category: "Market Neutral",
            target_weight_pct: 35,
            actual_weight_pct: 35.8,
            drift_pct: 0.8,
            allocation_usd: 91000,
            tick_pnl_usd: 45,
          },
        ],
        risk_telemetry: {
          gross_leverage: 1.28,
          leverage_30d_avg: 1.25,
          leverage_30d_max: 1.41,
          net_directional_exposure_pct: -0.6,
          directional_sleeve_pct: 5.0,
          reserve_sleeve_pct: 15.0,
          max_weight_drift_pct: 0.8,
          rebalanced_this_tick: false,
        },
      },
      spot_perp_paper: {
        starting_capital_usd: 100000,
        equity_usd: 101850,
        share_price: 1.0185,
        return_pct: 1.85,
        hlp_reserve_usd: 10185,
        hlp_reserve_share_pct: 10.0,
        hlp_apr_pct: 14.37,
        free_cash_usd: 8000,
        blended_portfolio_apr_pct: 8.65,
        cum_funding_usd: 1650,
        cum_hlp_yield_usd: 240,
        cum_basis_mtm_usd: 10,
        cum_costs_usd: 50,
        positions: {},
        risk_telemetry: {
          gross_leverage: 1.31,
          leverage_30d_avg: 1.34,
          leverage_30d_max: 1.52,
          active_assets: 5,
          net_delta_pct: 0.012,
          min_perp_liq_distance_pct: 44.5,
        },
      },
    });
    const analyticsPayload = {
      generated_at_utc: "2026-11-27 14:30 UTC",
      leaderboard: [
        {
          id: "spot_perp",
          name: "HyperCore Spot+Perp (+10% HLP)",
          category: "Market Neutral",
          is_benchmark: false,
          fee_schedule: "1% mgmt / 20% HWM",
          equity_usd: 101850,
          share_price_gross: 1.0185,
          share_price_net: 1.0145,
          days_tracked: 45,
          gross_returns: { "7d": 0.25, "30d": 1.12, ytd: 1.85, all_time: 1.85 },
          gross_apy: { "7d": null, "30d": 14.5, ytd: 15.1, all_time: 15.1 },
          net_returns: { "7d": 0.19, "30d": 0.88, ytd: 1.45, all_time: 1.45 },
          net_apy: { "7d": null, "30d": 11.2, ytd: 11.8, all_time: 11.8 },
          sharpe_gross: 5.9,
          sortino_gross: 7.4,
          sharpe_net: 5.1,
          sortino_net: 6.5,
          max_dd_gross_pct: 0.21,
          max_dd_net_pct: 0.24,
          dd_recovery_days: 3,
          positive_days_pct: 82.0,
          positive_days_net_pct: 76.5,
          longest_win_streak: 14,
          longest_loss_streak: 2,
          longest_win_streak_net: 11,
          longest_loss_streak_net: 3,
          monthly_gross: [{ year: 2026, months: { "10": 0.95, "11": 0.89 }, ytd: 1.85 }],
          monthly_net: [{ year: 2026, months: { "10": 0.74, "11": 0.70 }, ytd: 1.45 }],
        },
      ],
      curves: {
        spot_perp: {
          id: "spot_perp",
          name: "HyperCore Spot+Perp (+10% HLP)",
          category: "Market Neutral",
          is_benchmark: false,
          dates: ["2026-10-01", "2026-10-15", "2026-11-01"],
          gross_shares: [1.0, 1.009, 1.0185],
          net_shares: [1.0, 1.007, 1.0145],
        },
      },
      correlation: {
        ids: ["spot_perp"],
        labels: { spot_perp: "HyperCore Spot+Perp (+10% HLP)" },
        matrix: [[1.0]],
        overlap_days: 45,
      },
      market_exposure: {
        BTC: {
          factor: "BTC",
          factor_days: 45,
          rows: [
            {
              id: "spot_perp",
              name: "HyperCore Spot+Perp (+10% HLP)",
              beta: 0.001,
              r2_pct: 0.1,
              alpha_ann_pct: 9.8,
              days: 45,
              scatter: [
                { date: "2026-10-01", factor_ret_pct: -2.5, strat_ret_pct: 0.04 },
                { date: "2026-10-02", factor_ret_pct: 1.8, strat_ret_pct: 0.03 },
                { date: "2026-10-03", factor_ret_pct: -1.1, strat_ret_pct: 0.05 },
              ],
            },
            {
              id: "hip3_paper",
              name: "HIP-3 Split-Margin Paper",
              beta: -0.004,
              r2_pct: 0.2,
              alpha_ann_pct: 14.2,
              days: 30,
              scatter: [
                { date: "2026-10-01", factor_ret_pct: -2.5, strat_ret_pct: 0.06 },
                { date: "2026-10-02", factor_ret_pct: 1.8, strat_ret_pct: 0.05 },
                { date: "2026-10-03", factor_ret_pct: -1.1, strat_ret_pct: 0.07 },
              ],
            },
          ],
        },
      },
      risk_exposure: {
        leverage_by_strategy: [
          {
            strategy: "HyperCore Spot+Perp (+10% HLP)",
            current_leverage: 1.31,
            leverage_30d_avg: 1.34,
            leverage_30d_max: 1.52,
            net_exposure_pct: 0.012,
            nav_guard_triggers: 0,
          },
        ],
        venue_concentration: [{ label: "HyperCore Spot", usd: 55000, share_pct: 84.6 }],
        asset_tier_concentration: [{ label: "Gold RWA", usd: 15000, share_pct: 20.0 }],
        total_nav_guard_triggers: 0,
      },
    };

    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
      if (url.includes("/api/v1/analytics")) {
        return new Response(JSON.stringify(analyticsPayload), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      if (url.includes("/api/v1/overview")) {
        return new Response(JSON.stringify(overview), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      return new Response(JSON.stringify({ service: "hl-frontend", sha: BASE_SHA, built_at: "" }), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      });
    });

    const user = userEvent.setup();
    render(<App />);
    await screen.findByRole("heading", { name: /Hyperliquid Quant DeFi/ });

    await openAnalytics(user);
    await user.click(screen.getByRole("button", { name: "Detailed analysis" }));
    expect(screen.getByText("Performance vs Buy & Hold Leaderboard")).toBeInTheDocument();
    // Default Net mode uses net positive days (77%) and net streaks (11d / 3d)
    expect(screen.getByText("77%")).toBeInTheDocument();
    expect(screen.getByText("11d / 3d")).toBeInTheDocument();

    // 1x1 correlation matrix triggers the >= 2 strategies guard instead of rendering self-correlation
    expect(screen.getByText(/Waiting for at least 2 strategies with ≥ 10 overlapping days/i)).toBeInTheDocument();

    // Switch to Gross mode -> shows gross positive days (82%) and gross streaks (14d / 2d)
    await user.click(screen.getByRole("button", { name: "Gross" }));
    expect(screen.getByText("82%")).toBeInTheDocument();
    expect(screen.getByText("14d / 2d")).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: "APY" }));
    expect(screen.getAllByText("+15.1%").length).toBeGreaterThanOrEqual(1);
    await user.click(screen.getByRole("button", { name: "How calculated" }));
    expect(screen.getByText(/apy_min_days = 14/i)).toBeInTheDocument();

    // Keyboard Enter on OLS row switches scatter plot target
    const hip3OlsRow = screen.getByText("HIP-3 Split-Margin Paper").closest("tr")!;
    hip3OlsRow.focus();
    await user.keyboard("{Enter}");
    expect(screen.getByRole("img", { name: /OLS regression scatter HIP-3 Split-Margin Paper vs BTC/i })).toBeInTheDocument();
  });

  it("maps backend holdout/dev settlement splits to OOS/IS filters and renders Testnet orphan positions", async () => {
    const overview = makeOverview({
      settlement_stats: [
        {
          strategy: "post_unwind_fade_15m",
          bucket: "APR>=+50% (pos)",
          split: "holdout",
          events: 215,
          mean_gross_bps: 5.8,
          t_stat: 3.12,
          win_rate_pct: 59.0,
          net_maker_bps: 2.8,
          net_taker_bps: -3.2,
        },
        {
          strategy: "pre_crowding_15m",
          bucket: "|APR|>=25% (all)",
          split: "dev",
          events: 561,
          mean_gross_bps: 3.49,
          t_stat: 1.55,
          win_rate_pct: 53.1,
          net_maker_bps: 0.49,
          net_taker_bps: -5.51,
        },
      ],
      testnet_audit_recent: [
        {
          ts_ms: 1795700000000,
          observed_at_utc: "2026-11-27 16:10 UTC",
          status: "ok",
          violations: [],
          cancelled_count: 2,
          placed_count: 6,
          total_notional_usd: 320,
          high_water_mark_usd: 1006.55,
          blocked_isolated_coins: [],
          skipped_unquoted_coins: ["PONS"],
          orphan_positions: { SKY: -975, VVV: 1.71 },
        },
      ],
    });

    mockFetch(overview);

    const user = userEvent.setup();
    render(<App />);
    await screen.findByRole("heading", { name: /Hyperliquid Quant DeFi/ });
    await openLab(user);

    expect(screen.getByText("post_unwind_fade_15m")).toBeInTheDocument();
    expect(screen.queryByText("pre_crowding_15m")).not.toBeInTheDocument();

    const splitSelect = screen.getByDisplayValue("OOS only");
    await user.selectOptions(splitSelect, "IS");
    expect(screen.getByText("pre_crowding_15m")).toBeInTheDocument();
    expect(screen.queryByText("post_unwind_fade_15m")).not.toBeInTheDocument();

    await openExecution(user);
    expect(screen.getByText(/orphans: SKY, VVV/)).toBeInTheDocument();
  });

  it("rebases benchmarks on 7D window, omits stale curves outside window, renders +0.00% hedged cex_weight, Boros SPREAD badge, and clean HIP-3 leader", async () => {
    enableSimpleMode();
    const overview = makeOverview({
      paper_positions: [
        {
          coin: "ETH",
          hl_weight: 0.1,
          cex_weight: 0,
          cex_venue: "bybit+okx",
          cex_legs: { bybit: -0.05, okx: 0.05 },
          last_hl_px: 3310.0,
          l2_spread_bps: 0.5,
          cum_pnl_usd: 12.0,
        },
      ],
      frontier_history: {
        observed_at_utc: "2026-11-27T12:00:00Z",
        ny_session: "RTH",
        hlp_apr_pct: 14.25,
        total_logged: { hip3: 120 },
        hip3_persistence: [
          {
            base_symbol: "STALE_TOP",
            short_symbol: "xyz:STALE_TOP",
            long_symbol: "io:STALE_TOP",
            ticks_seen: 20,
            active_in_latest_tick: false,
            ticks_since_last_seen: 2,
            raw_apr_streak: 0,
            clean_streak: 0,
            direction_flips: 0,
            latest_apr_pct: 90.0,
            median_apr_pct: 50.0,
            median_oracle_div_bps: 5.0,
            both_growth_mode: true,
            any_only_isolated: false,
          },
          {
            base_symbol: "NVDA",
            short_symbol: "xyz:NVDA",
            long_symbol: "io:NVDA",
            ticks_seen: 14,
            active_in_latest_tick: true,
            ticks_since_last_seen: 0,
            raw_apr_streak: 5,
            clean_streak: 4,
            direction_flips: 0,
            latest_apr_pct: 41.3,
            median_apr_pct: 39.0,
            median_oracle_div_bps: 4.2,
            both_growth_mode: true,
            any_only_isolated: false,
          },
        ],
      },
      boros: {
        active_markets_count: 5,
        hl_and_spread_count: 1,
        markets: [
          {
            market_id: 7,
            name: "Hyperliquid ETH - Gate ETHUSDT",
            symbol: "HL-GATE-ETH-DEC",
            underlying: "ETH",
            is_spread_market: true,
            days_to_maturity: 28,
            best_bid_apr_pct: 2.3,
            best_ask_apr_pct: 2.5,
            floating_apr_pct: -4.1,
            fixed_minus_float_bid_pct: 6.4,
            recommended_action: "SHORT_FIXED",
          },
        ],
      },
    });

    const analyticsPayload = {
      generated_at_utc: "2026-11-27 14:30 UTC",
      leaderboard: [],
      curves: {
        btc: {
          id: "btc",
          name: "BTC Buy & Hold",
          category: "Benchmark",
          is_benchmark: true,
          dates: ["2025-11-27", "2026-11-20", "2026-11-27"],
          // 1.0 -> 2.0 (+100% over 1y), then 2.0 -> 2.02 (+1% over last 7D)
          gross_shares: [1.0, 2.0, 2.02],
          net_shares: [1.0, 2.0, 2.02],
        },
        spot_perp: {
          id: "spot_perp",
          name: "Spot+Perp",
          category: "Market Neutral",
          is_benchmark: false,
          dates: ["2026-11-21", "2026-11-27"],
          gross_shares: [1.0, 1.005],
          net_shares: [1.0, 1.004],
        },
        stale_strat: {
          id: "stale_strat",
          name: "Dormant Old Strat",
          category: "Market Neutral",
          is_benchmark: false,
          dates: ["2026-09-01", "2026-09-05"],
          gross_shares: [1.0, 1.02],
          net_shares: [1.0, 1.02],
        },
      },
      correlation: {
        ids: ["spot_perp", "btc"],
        labels: { spot_perp: "HyperCore Spot+Perp (+10% HLP)", btc: "BTC Buy & Hold" },
        matrix: [
          [1.0, null],
          [0.02, 1.0],
        ],
        overlap_days: 12,
      },
      market_exposure: {},
      risk_exposure: {
        leverage_by_strategy: [],
        venue_concentration: [],
        asset_tier_concentration: [],
        total_nav_guard_triggers: 0,
      },
    };

    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
      if (url.includes("/api/v1/analytics")) {
        return new Response(JSON.stringify(analyticsPayload), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      if (url.includes("/api/v1/overview")) {
        return new Response(JSON.stringify(overview), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      return new Response(JSON.stringify({ service: "hl-frontend", sha: BASE_SHA, built_at: "" }), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      });
    });

    const user = userEvent.setup();
    render(<App />);
    await screen.findByRole("heading", { name: /Hyperliquid Quant DeFi/ });

    // R&D Lab: net-zero multi-venue hedge shows 0% (never "—") and singular "1 active HL × CEX position"
    await openLab(user);
    const posSection = screen.getByText("Metamodel Open Positions (Live Paper Ledger)").closest("section")!;
    expect(within(posSection).getByText(/1 active HL × CEX position sorted/i)).toBeInTheDocument();
    expect(within(posSection).getByText("0%")).toBeInTheDocument();

    // Market Radar -> Equities & Fixed Yield: HIP-3 Clean Leader skips STALE_TOP and picks active NVDA + Boros SPREAD badge
    await openRadarYield(user);
    expect(screen.getByText("NVDA +41%")).toBeInTheDocument();
    const borosSection = screen.getByText("Pendle Boros Fixed vs Floating Markets").closest("section")!;
    expect(within(borosSection).getByText("Hyperliquid ETH - Gate ETHUSDT")).toBeInTheDocument();
    expect(within(borosSection).getByText("SPREAD")).toHaveClass("badge-cyan");

    // Analytics sub-view: 7D window omits stale_strat (2 polylines, not 3) and rebases BTC even if Rebase checkbox is unchecked
    await openAnalytics(user);
    await user.click(screen.getByRole("button", { name: "Detailed analysis" }));
    const chartSection = screen.getByLabelText("Rebase to window").closest("section")!;
    await user.click(within(chartSection).getByRole("button", { name: "7D" }));
    await user.click(screen.getByLabelText("Rebase to window"));
    const chartSvg = screen.getByRole("img", { name: /Multi-strategy cumulative performance chart/i });
    expect(chartSvg.querySelectorAll("polyline")).toHaveLength(2);
    // BTC rebased to 2.0 on 2026-11-20 -> max tick is around +1.0%, NOT +102.0%
    expect(chartSvg.textContent).not.toContain("+102.0%");

    // 2x2 correlation matrix with >= 3 overlap days renders shortened label headers
    const corrSection = screen.getByText("Correlation Between Strategies (Pearson ρ)").closest<HTMLElement>(".card")!;
    expect(within(corrSection).getByText("0.02")).toBeInTheDocument();
  });
});

describe("i18n & tooltips", () => {
  it("switches the UI between EN and RU and remembers the choice", async () => {
    mockFetch(makeOverview());
    const user = userEvent.setup();
    const { unmount } = render(<App />);
    await screen.findByRole("heading", { name: /Hyperliquid Quant DeFi/ });

    expect(screen.getByRole("button", { name: "EN" })).toHaveAttribute("aria-pressed", "true");
    await openLab(user);
    expect(screen.getByText("Metamodel Open Positions (Live Paper Ledger)")).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: "RU" }));
    expect(screen.getByRole("button", { name: "RU" })).toHaveAttribute("aria-pressed", "true");
    expect(screen.getByText("Открытые позиции метамодели (paper-журнал)")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Обновить" })).toBeInTheDocument();
    expect(within(getNav()).getByRole("button", { name: /Каталог стратегий/ })).toBeInTheDocument();
    expect(document.documentElement.lang).toBe("ru");
    expect(window.localStorage.getItem("hl_desk_lang")).toBe("ru");

    unmount();
    render(<App />);
    expect(await within(getNav()).findByRole("button", { name: /Автопилот-фонд/ })).toBeInTheDocument();
    await openLab(user);
    expect(await screen.findByText("Открытые позиции метамодели (paper-журнал)")).toBeInTheDocument();
  });

  it("shows plain-language tooltips for table columns and blocks on hover and focus without adding tabIndex to th", async () => {
    mockFetch(makeOverview());
    const user = userEvent.setup();
    render(<App />);
    await screen.findByRole("heading", { name: /Hyperliquid Quant DeFi/ });
    await openLab(user);

    const posSection = screen.getByText("Metamodel Open Positions (Live Paper Ledger)").closest("section")!;
    const hlWeightHeader = within(posSection).getByText("HL Weight");
    expect(hlWeightHeader).not.toHaveAttribute("tabindex");
    await user.hover(hlWeightHeader);
    expect(screen.getByRole("tooltip")).toHaveTextContent(/Share of capital in the Hyperliquid leg/);
    await user.unhover(hlWeightHeader);
    expect(screen.queryByRole("tooltip")).not.toBeInTheDocument();

    const infoIcons = within(posSection).getAllByLabelText("What is this?");
    infoIcons[0].focus();
    expect(await screen.findByRole("tooltip")).toHaveTextContent(/Positions the metamodel currently holds/);
    infoIcons[0].blur();

    await user.click(screen.getByRole("button", { name: "RU" }));
    await user.hover(within(posSection).getByText("Вес HL"));
    expect(screen.getByRole("tooltip")).toHaveTextContent(/Доля капитала в позиции на Hyperliquid/);
  });

  it("renders venue and per-position PnL columns in 5-DEX open dual-leg paper positions", async () => {
    const overview = makeOverview({
      cross_dex_paper: {
        starting_capital_usd: 50000,
        equity_usd: 49980.25,
        cum_funding_usd: 34.5,
        cum_basis_mtm_usd: -12.25,
        cum_costs_usd: 42.0,
        closed_pairs_count: 2,
        payback_achieved_count: 2,
        positions: {
          ETH: {
            coin: "ETH",
            other_dex: "extended",
            direction: "Short HL / Long extended",
            leg_notional_usd: 5000,
            hours_held: 18.2,
            entry_spread_apr_pct: 29.4,
            live_spread_apr_pct: 24.1,
            entry_l2_slip_bps: 1.5,
            entry_exec_basis_bps: 2.75,
            cum_funding_usd: 19.8,
            cum_basis_mtm_usd: -4.2,
            net_pnl_usd: 11.4,
          },
        },
      },
    });
    enableProMode();
    mockFetch(overview);
    const user = userEvent.setup();
    render(<App />);
    await screen.findByRole("heading", { name: /Hyperliquid Quant DeFi/ });

    await openRadarSpreads(user);
    const dualSec = screen.getByText("Open Dual-Leg Paper Positions").closest("section")!;
    expect(within(dualSec).getByText("extended")).toBeInTheDocument();
    expect(within(dualSec).getByText("+$20")).toBeInTheDocument();
    expect(within(dualSec).getByText("-$4")).toBeInTheDocument();
    expect(within(dualSec).getByText("+$11")).toBeInTheDocument();
  });
});

describe("Audit 2026-11-28 regressions", () => {
  it("signCls treats micro-noise values that display as 0% as neutral (no red/green 0%)", () => {
    expect(signCls(-0.001)).toBe("");
    expect(signCls(0.004)).toBe("");
    expect(signCls(-0.006)).toBe("");
    expect(signCls(-0.02)).toBe("neg");
    expect(signCls(-0.04, 1)).toBe("");
    expect(signCls(-0.4, 0)).toBe("");
    expect(signCls(-0.6, 0)).toBe("neg");
    expect(signCls(0.0004, 3)).toBe("");
    expect(signCls(0.02, 3)).toBe("pos");
    expect(riskSignCls(-0.001)).toBe("");
    expect(riskSignCls(-0.02, 1)).toBe("");
    expect(riskSignCls(-0.2, 1)).toBe("neg");
    expect(fmtPct(-0.001)).toBe("0%");
    expect(fmtPct(0.000001)).toBe("0%");
  });

  it("parses worker heartbeat stamps and classifies liveness with the 300 s hl_worker_up threshold", () => {
    expect(parseUtcTs("2026-11-26 21:59:45 UTC")).toBe(Date.parse("2026-11-26T21:59:45Z"));
    expect(parseUtcTs("2026-11-26 22:00 UTC")).toBe(Date.parse("2026-11-26T22:00:00Z"));
    expect(parseUtcTs("2026-11-26T21:59:45Z")).toBe(Date.parse("2026-11-26T21:59:45Z"));
    expect(parseUtcTs("garbage")).toBeNull();
    expect(workerLiveness("2026-11-26 21:56:00 UTC", "2026-11-26 22:00 UTC")).toBe("online");
    expect(workerLiveness("2026-11-26 21:54:59 UTC", "2026-11-26 22:00 UTC")).toBe("stale");
    expect(workerLiveness(null, "2026-11-26 22:00 UTC")).toBe("stale");
    expect(workerLiveness(undefined, "2026-11-26 22:00 UTC")).toBe("external");
    // Falls back to the browser clock when the API snapshot time is unparseable.
    expect(workerLiveness("2026-11-26 21:59:00 UTC", "", Date.parse("2026-11-26T22:30:00Z"))).toBe("stale");
  });

  it("shows STALE instead of ONLINE when the worker heartbeat is older than 300 s", async () => {
    const base = makeOverview();
    mockFetch(
      makeOverview({
        generated_at_utc: "2026-11-26 22:00 UTC",
        worker_status: { ...base.worker_status!, heartbeat_utc: "2026-11-26 21:40:00 UTC" },
      }),
    );
    const user = userEvent.setup();
    render(<App />);
    await screen.findByRole("heading", { name: /Hyperliquid Quant DeFi/ });
    await openSystem(user);
    expect(await screen.findByText("STALE")).toBeInTheDocument();
    expect(screen.queryByText("ONLINE")).not.toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "RU" }));
    expect(screen.getByText("УСТАРЕЛ")).toBeInTheDocument();
  });

  it("shows ONLINE for a fresh worker heartbeat", async () => {
    mockFetch(makeOverview());
    const user = userEvent.setup();
    render(<App />);
    await screen.findByRole("heading", { name: /Hyperliquid Quant DeFi/ });
    await openSystem(user);
    expect(screen.getByText("ONLINE")).toBeInTheDocument();
  });

  it("ErrorBoundary renders the persisted language (RU) outside LangProvider", () => {
    vi.spyOn(console, "error").mockImplementation(() => undefined);
    window.localStorage.setItem("hl_desk_lang", "ru");
    function Boom(): never {
      throw new Error("kaboom");
    }
    render(
      <ErrorBoundary>
        <Boom />
      </ErrorBoundary>,
    );
    expect(screen.getByRole("alert")).toHaveTextContent("Ошибка отрисовки дашборда");
    expect(screen.getByRole("button", { name: "Повторить" })).toBeInTheDocument();
  });

  it("skips polling while the tab is hidden and refreshes on becoming visible", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    let visibility: DocumentVisibilityState = "visible";
    vi.spyOn(document, "visibilityState", "get").mockImplementation(() => visibility);
    try {
      const fetchSpy = mockFetch(makeOverview());
      render(<App />);
      await screen.findByRole("heading", { name: /Hyperliquid Quant DeFi/ });
      const overviewCalls = () =>
        fetchSpy.mock.calls.filter(([input]) => String(input).includes("/api/v1/overview")).length;
      const initial = overviewCalls();

      visibility = "hidden";
      await act(async () => {
        await vi.advanceTimersByTimeAsync(130_000);
      });
      expect(overviewCalls()).toBe(initial);

      visibility = "visible";
      await act(async () => {
        document.dispatchEvent(new Event("visibilitychange"));
        await vi.advanceTimersByTimeAsync(10);
      });
      expect(overviewCalls()).toBe(initial + 1);
    } finally {
      vi.useRealTimers();
    }
  });

  it("aborts a hung refresh after the fetch timeout and surfaces an error", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    try {
      vi.spyOn(globalThis, "fetch").mockImplementation(
        (_input, init) =>
          new Promise<Response>((_resolve, reject) => {
            init?.signal?.addEventListener("abort", () => reject(new DOMException("Aborted", "AbortError")));
          }),
      );
      render(<App />);
      await act(async () => {
        await vi.advanceTimersByTimeAsync(FETCH_TIMEOUT_MS + 100);
      });
      expect(await screen.findByText(/Request timed out after 25 s/)).toBeInTheDocument();
    } finally {
      vi.useRealTimers();
    }
  });

  it("renders Boros collateral badge, Testnet cancel/oracle block tags, and amber interrupted job warning", async () => {
    const base = makeOverview();
    mockFetch(
      makeOverview({
        boros: {
          active_markets_count: 1,
          hl_and_spread_count: 1,
          markets: [
            {
              market_id: 229,
              name: "Hyperliquid BTC 25 Dec 2026",
              symbol: "HYPERLIQUID-BTC-25DEC2026",
              underlying: "BTC",
              is_spread_market: false,
              days_to_maturity: 28,
              best_bid_apr_pct: 8.94,
              best_ask_apr_pct: 9.3,
              floating_apr_pct: 6.5,
              fixed_minus_float_bid_pct: 2.44,
              recommended_action: "Short Perp + Short Boros (Lock +8.94%)",
              collateral_symbol: "WBTC",
            },
          ],
        },
        testnet_audit_recent: [
          {
            ts_ms: 1795800000000,
            observed_at_utc: "2026-11-28 00:10 UTC",
            status: "ok",
            violations: [],
            cancelled_count: 2,
            placed_count: 1,
            total_notional_usd: 150,
            high_water_mark_usd: 1000,
            blocked_isolated_coins: [],
            cancel_failed_coins: ["SOL"],
            oracle_band_blocked_coins: ["INIT"],
          },
        ],
        worker_status: {
          ...base.worker_status!,
          jobs: [
            {
              ...base.worker_status!.jobs[0],
              name: "settlement_study",
              state: "interrupted",
              last_error: "interrupted_by_worker_shutdown",
            },
          ],
        },
      }),
    );
    const user = userEvent.setup();
    render(<App />);
    await screen.findByRole("heading", { name: /Hyperliquid Quant DeFi/ });

    await openRadarYield(user);
    expect(screen.getByText("WBTC")).toBeInTheDocument();

    await openExecution(user);
    expect(screen.getByText(/cancel failed: SOL/)).toBeInTheDocument();
    expect(screen.getByText(/oracle band blocked: INIT/)).toBeInTheDocument();

    await openSystem(user);
    const errEl = screen.getByText("interrupted_by_worker_shutdown");
    expect(errEl).toHaveClass("warn");
    expect(errEl).not.toHaveClass("neg");
  });
});

describe("Wave 4 UI-01..UI-04 regressions", () => {
  it("UI-01: filters <10-event outliers, ranks verified rows first, suppresses .pos on failed FDR/clustered t, and shows bilingual degraded notice", async () => {
    window.localStorage.setItem("hl_desk_lang", "en");
    mockFetch(
      makeOverview({
        settlement_last_attempt: {
          observed_at_ms: 1795800000000,
          bar_interval: "15m",
          coins_requested: 35,
          coins_collected: 12,
          collection_ratio: 0.3429,
          degraded: true,
        },
        settlement_stats: [
          // Tiny-sample outlier (events < 10) -> must be dropped because >=10-event rows exist
          {
            strategy: "tiny_outlier_15m",
            bucket: "APR>=+50% (pos)",
            split: "holdout",
            events: 5,
            mean_gross_bps: 120.0,
            t_stat: 6.5,
            t_stat_clustered: 5.0,
            fdr_pass: true,
            win_rate_pct: 100,
            net_maker_bps: 117.0,
            net_taker_bps: 111.0,
          },
          // Unverified row 1: high bps, but fdr_pass === false
          {
            strategy: "fdr_fail_15m",
            bucket: "|APR|>=50% (all)",
            split: "holdout",
            events: 40,
            mean_gross_bps: 35.0,
            t_stat: 2.8,
            t_stat_clustered: 2.3,
            net_t_stat_clustered: 2.1,
            fdr_pass: false,
            win_rate_pct: 60,
            net_maker_bps: 32.0,
            net_taker_bps: 26.0,
          },
          // Unverified row 2: clustered t-stat < 2.0
          {
            strategy: "low_cluster_t_15m",
            bucket: "APR>=+25% (pos)",
            split: "holdout",
            events: 55,
            mean_gross_bps: 24.0,
            t_stat: 3.1,
            t_stat_clustered: 1.45,
            net_t_stat_clustered: 1.2,
            fdr_pass: true,
            win_rate_pct: 58,
            net_maker_bps: 21.0,
            net_taker_bps: 15.0,
          },
          // Unverified row 3: Dev split has negative net_maker_bps
          {
            strategy: "dev_loser_15m",
            bucket: "APR<=-25% (neg)",
            split: "dev",
            events: 120,
            mean_gross_bps: 1.5,
            t_stat: 1.2,
            win_rate_pct: 51,
            net_maker_bps: -1.5,
            net_taker_bps: -7.5,
          },
          {
            strategy: "dev_loser_15m",
            bucket: "APR<=-25% (neg)",
            split: "holdout",
            events: 65,
            mean_gross_bps: 28.0,
            t_stat: 3.0,
            t_stat_clustered: 2.5,
            net_t_stat_clustered: 2.3,
            fdr_pass: true,
            win_rate_pct: 62,
            net_maker_bps: 25.0,
            net_taker_bps: 19.0,
          },
          // Statistically verified row: Dev net_maker_bps > 0, clustered net t >= 2.0, fdr_pass !== false
          {
            strategy: "verified_edge_15m",
            bucket: "APR>=+50% (pos)",
            split: "dev",
            events: 180,
            mean_gross_bps: 18.0,
            t_stat: 3.6,
            t_stat_clustered: 2.9,
            net_t_stat_clustered: 2.5,
            win_rate_pct: 64,
            net_maker_bps: 15.0,
            net_taker_bps: 9.0,
          },
          {
            strategy: "verified_edge_15m",
            bucket: "APR>=+50% (pos)",
            split: "holdout",
            events: 95,
            mean_gross_bps: 19.5,
            t_stat: 3.4,
            t_stat_clustered: 2.7,
            net_t_stat_clustered: 2.35,
            fdr_pass: true,
            win_rate_pct: 63,
            net_maker_bps: 16.5,
            net_taker_bps: 10.5,
          },
        ],
      }),
    );

    const user = userEvent.setup();
    const { unmount } = render(<App />);
    await screen.findByRole("heading", { name: /Hyperliquid Quant DeFi/ });
    await openLab(user);

    const settleSection = screen.getByText(":00 Funding Settlement OOS Study").closest("section")!;
    // Degraded badge in EN
    expect(within(settleSection).getByText("Degraded collection")).toHaveClass("badge-warn");
    expect(within(settleSection).getByText(/12\/35 coins/)).toBeInTheDocument();

    // <10-event outlier is filtered out
    expect(within(settleSection).queryByText("tiny_outlier_15m")).not.toBeInTheDocument();

    // Verified row ranks #1 ahead of higher-bps unverified rows
    const bodyRows = within(settleSection).getAllByRole("row").slice(1);
    expect(bodyRows[0]).toHaveTextContent("verified_edge_15m");
    expect(within(bodyRows[0]).getByText("17 bps")).toHaveClass("pos");

    // fdr_pass === false and clustered t < 2.0 do NOT color net_maker_bps bright green (.pos)
    const fdrFailCell = within(settleSection).getByText("32 bps").closest("td")!;
    expect(fdrFailCell).not.toHaveClass("pos");
    const lowClusterCell = within(settleSection).getByText("21 bps").closest("td")!;
    expect(lowClusterCell).not.toHaveClass("pos");

    // Switch to RU -> degraded badge & notice translate cleanly
    await user.click(screen.getByRole("button", { name: "RU" }));
    expect(screen.getByText("Неполный сбор")).toHaveClass("badge-warn");
    expect(screen.getByText(/12\/35 монет/)).toBeInTheDocument();
    window.localStorage.setItem("hl_desk_lang", "en");
    unmount();

    // Small synthetic fixture fallback: when ALL rows have events < 10, rows are preserved
    mockFetch(
      makeOverview({
        settlement_stats: [
          {
            strategy: "synthetic_small_only",
            bucket: "tiny_bucket",
            split: "OOS",
            events: 6,
            mean_gross_bps: 8.0,
            t_stat: 2.5,
            win_rate_pct: 66.7,
            net_maker_bps: 5.0,
            net_taker_bps: -1.0,
          },
        ],
      }),
    );
    render(<App />);
    await screen.findByRole("heading", { name: /Hyperliquid Quant DeFi/ });
    await openLab(user);
    expect(screen.getByText("synthetic_small_only")).toBeInTheDocument();
  });

  it("UI-02: clamps and rebases 370d benchmarks on All when Rebase is unchecked unless all desk strategies are hidden", async () => {
    enableSimpleMode();
    const overview = makeOverview();
    const analyticsPayload = {
      generated_at_utc: "2026-11-28 12:00 UTC",
      leaderboard: [],
      curves: {
        btc: {
          id: "btc",
          name: "BTC Buy & Hold",
          category: "Benchmark",
          is_benchmark: true,
          dates: ["2025-11-20", "2026-06-01", "2026-11-26", "2026-11-28"],
          // +100% prior run-up, then +1% over the 2-day desk strategy window
          gross_shares: [1.0, 1.5, 2.0, 2.02],
          net_shares: [1.0, 1.5, 2.0, 2.02],
        },
        spot_perp: {
          id: "spot_perp",
          name: "Spot+Perp",
          category: "Market Neutral",
          is_benchmark: false,
          dates: ["2026-11-26", "2026-11-28"],
          // Started at 1.02 (e.g. +2.0% inception base=1 vs 0% window-start base=1.02)
          gross_shares: [1.02, 1.0251],
          net_shares: [1.02, 1.0251],
        },
      },
      correlation: { ids: [], matrix: [], overlap_days: 0 },
      market_exposure: {},
      risk_exposure: {
        leverage_by_strategy: [],
        venue_concentration: [],
        asset_tier_concentration: [],
        total_nav_guard_triggers: 0,
      },
    };

    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
      if (url.includes("/api/v1/analytics")) {
        return new Response(JSON.stringify(analyticsPayload), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      if (url.includes("/api/v1/overview")) {
        return new Response(JSON.stringify(overview), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      return new Response(JSON.stringify({ service: "hl-frontend", sha: BASE_SHA, built_at: "" }), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      });
    });

    const user = userEvent.setup();
    render(<App />);
    await screen.findByRole("heading", { name: /Hyperliquid Quant DeFi/ });

    await openAnalytics(user);
    await user.click(screen.getByRole("button", { name: "Detailed analysis" }));
    // Period defaults to "All" (periodDays === 0); uncheck "Rebase to window"
    await user.click(screen.getByLabelText("Rebase to window"));

    const chartSvg = screen.getByRole("img", { name: /Multi-strategy cumulative performance chart/i });
    // BTC stays clamped to 2026-11-26 and rebased (max ~ +2.5% from Spot+Perp inception, never +102.0% from 2025-11-20)
    expect(chartSvg.textContent).toContain("2026-11-26");
    expect(chartSvg.textContent).not.toContain("2025-11-20");
    expect(chartSvg.textContent).not.toContain("+102%");

    // Hide the only desk strategy -> earliestStrategyMs becomes null, revealing full 370d BTC benchmark history
    await user.click(screen.getByRole("button", { name: "Spot+Perp" }));
    expect(chartSvg.textContent).toContain("2025-11-20");
    expect(chartSvg.textContent).toContain("+102%");
  });

  it("UI-04: formats cross_dex_paper costs negative, keeps null oracle drift neutral, and gates maker/orphan KPI classes", async () => {
    const base = makeOverview();
    mockFetch(
      makeOverview({
        cross_dex_paper: {
          ...base.cross_dex_paper!,
          cum_costs_usd: 73.96,
        },
        hyperevm: {
          chain: { block_number: 1842310, usdt0_peg_discount_bps: 1.25 },
          l1_read_oracles: [
            { coin: "NULL_DRIFT", l1read_mark_px: 10.0, rest_mark_px: null, drift_bps: null },
            { coin: "OK_DRIFT", l1read_mark_px: 26.42, rest_mark_px: 26.41, drift_bps: 3.78 },
          ],
        },
        attribution: {
          ...base.attribution,
          maker_volume_share_pct: 0,
        },
        testnet_risk: {
          equity_usd: 1018.45,
          free_margin_usd: 742.1,
          high_water_mark_usd: 1025.0,
          drawdown_pct: 0.64,
          open_positions: 2,
          gross_notional_usd: 755.0,
          gross_leverage: 0.74,
          max_mark_oracle_dev_pct: 0.5,
          orphan_positions: { GRAM: { szi: -30, notional_usd: -48.5, book: "empty" } },
          unmanaged_orphan_positions: 0,
          orphan_notional_usd: 48.5,
        },
      }),
    );

    enableProMode();
    const user = userEvent.setup();
    const { unmount } = render(<App />);
    await screen.findByRole("heading", { name: /Hyperliquid Quant DeFi/ });

    // 1. Cross-DEX cum_costs_usd renders as -$74
    await openRadarSpreads(user);
    expect(screen.getByText("-$74")).toBeInTheDocument();
    expect(screen.queryByText("$74")).not.toBeInTheDocument();

    // 2. Null drift_bps is neutral (never .pos), valid small drift stays .pos
    await openRadarSignals(user);
    const nullRow = screen.getByText("NULL_DRIFT").closest("tr")!;
    const nullDriftCell = within(nullRow).getAllByRole("cell")[3];
    expect(nullDriftCell).toHaveTextContent("—");
    expect(nullDriftCell).not.toHaveClass("pos");
    expect(nullDriftCell).not.toHaveClass("warn");
    const okRow = screen.getByText("OK_DRIFT").closest("tr")!;
    expect(within(okRow).getByText("3.8 bps").closest("td")).toHaveClass("pos");

    // 3. Maker share 0% (<50%) gets .warn (never .pos); managed orphan ($49, unmanaged=0) has no .warn
    await openExecution(user);
    const makerCard0 = screen.getByText("Maker Share & ALO Fill").closest<HTMLElement>(".card")!;
    const makerKpi = within(makerCard0).getByText("0%");
    expect(makerKpi).toHaveClass("warn");
    expect(makerKpi).not.toHaveClass("pos");
    const orphanKpi = screen.getByText("$49");
    expect(orphanKpi).not.toHaveClass("warn");
    unmount();

    // 4. Null maker share is neutral (no .pos/.warn) and unmanaged_orphan_positions > 0 gets .warn
    mockFetch(
      makeOverview({
        attribution: {
          ...base.attribution,
          maker_volume_share_pct: null,
        },
        testnet_risk: {
          equity_usd: 1018.45,
          free_margin_usd: 742.1,
          high_water_mark_usd: 1025.0,
          drawdown_pct: 0.64,
          open_positions: 2,
          gross_notional_usd: 755.0,
          gross_leverage: 0.74,
          max_mark_oracle_dev_pct: 0.5,
          orphan_positions: { GRAM: { szi: -30, notional_usd: -48.5, book: "empty" } },
          unmanaged_orphan_positions: 1,
          orphan_notional_usd: 48.5,
        },
      }),
    );
    render(<App />);
    await screen.findByRole("heading", { name: /Hyperliquid Quant DeFi/ });
    await openExecution(user);
    const makerCard = screen.getByText("Maker Share & ALO Fill").closest(".card")!;
    const nullMakerVal = makerCard.querySelector(".kpi-value")!;
    expect(nullMakerVal).toHaveTextContent("—");
    expect(nullMakerVal).not.toHaveClass("pos");
    expect(nullMakerVal).not.toHaveClass("warn");
    expect(screen.getByText("$49")).toHaveClass("warn");
  });

  it("UI-03: passes paper.ticks as totalTicks to Overview EquityCurveChart for trailing slice % and label", async () => {
    mockFetch(
      makeOverview({
        paper: {
          ticks: 1200,
          starting_capital_usd: 10000,
          equity_usd: 11220,
          return_pct: 12.2,
          active_positions: 2,
        },
        paper_ticks: [
          {
            tick_hour_ms: 1795636800000,
            equity_usd: 11000,
            net_pnl_usd: 0,
            fund_pnl_usd: 0,
            cost_pnl_usd: 0,
            turnover: 0.1,
          },
          {
            tick_hour_ms: 1795651200000,
            equity_usd: 11220,
            net_pnl_usd: 220,
            fund_pnl_usd: 230,
            cost_pnl_usd: -10,
            turnover: 0.1,
          },
        ],
      }),
    );

    const user = userEvent.setup();
    render(<App />);
    await screen.findByRole("heading", { name: /Hyperliquid Quant DeFi/ });
    await openLab(user);
    // Trailing window return is (11220 - 11000) / 11000 = +2% over 2 / 1200 ticks (not +12.2% from 10000)
    expect(screen.getByText("+2% (2 / 1200 ticks)")).toBeInTheDocument();
  });

  it("Pass-5: does not fall back to unclustered t_stat when clustered key is null, gates ex_top1, and suppresses .pos whenever !isVerified", async () => {
    mockFetch(
      makeOverview({
        settlement_stats: [
          // 1. Explicitly null clustered t-stat (< 2 clusters) with huge naive t_stat = 6.0 -> MUST fail verification & suppress .pos!
          {
            strategy: "null_clustered_t_15m",
            bucket: "APR>=+50% (pos)",
            split: "holdout",
            events: 30,
            mean_gross_bps: 45.0,
            t_stat: 6.0,
            net_t_stat: 5.5,
            t_stat_clustered: null,
            net_t_stat_clustered: null,
            fdr_pass: true,
            win_rate_pct: 70,
            net_maker_bps: 42.0,
            net_taker_bps: 36.0,
          },
          // 2. Single-coin outlier (ex_top1_gross_bps - maker_rt = 2.0 - 3.0 = -1.0 <= 0) -> MUST fail verification & suppress .pos!
          {
            strategy: "single_coin_outlier_15m",
            bucket: "|APR|>=50% (all)",
            split: "holdout",
            events: 50,
            mean_gross_bps: 38.0,
            t_stat: 4.5,
            t_stat_clustered: 3.2,
            net_t_stat_clustered: 2.8,
            ex_top1_gross_bps: 2.0,
            fdr_pass: true,
            win_rate_pct: 62,
            net_maker_bps: 35.0,
            net_taker_bps: 29.0,
          },
          // 3. Dev loser with valid clustered t and fdr_pass -> MUST also suppress .pos on net_maker_bps!
          {
            strategy: "dev_neg_suppress_pos",
            bucket: "APR<=-25% (neg)",
            split: "dev",
            events: 90,
            mean_gross_bps: 1.0,
            t_stat: 0.8,
            win_rate_pct: 50,
            net_maker_bps: -2.0,
            net_taker_bps: -8.0,
          },
          {
            strategy: "dev_neg_suppress_pos",
            bucket: "APR<=-25% (neg)",
            split: "holdout",
            events: 45,
            mean_gross_bps: 29.0,
            t_stat: 3.2,
            t_stat_clustered: 2.6,
            net_t_stat_clustered: 2.4,
            ex_top1_gross_bps: 15.0,
            fdr_pass: true,
            win_rate_pct: 60,
            net_maker_bps: 26.0,
            net_taker_bps: 20.0,
          },
          // 4. Fully verified row (lower net_maker_bps = 12.0, but passes all gates -> ranks #1 AND keeps .pos!)
          {
            strategy: "clean_verified_15m",
            bucket: "APR>=+25% (pos)",
            split: "dev",
            events: 150,
            mean_gross_bps: 14.0,
            t_stat: 3.5,
            win_rate_pct: 61,
            net_maker_bps: 11.0,
            net_taker_bps: 5.0,
          },
          {
            strategy: "clean_verified_15m",
            bucket: "APR>=+25% (pos)",
            split: "holdout",
            events: 80,
            mean_gross_bps: 15.0,
            t_stat: 3.3,
            t_stat_clustered: 2.8,
            net_t_stat_clustered: 2.45,
            ex_top1_gross_bps: 11.5,
            fdr_pass: true,
            win_rate_pct: 62,
            net_maker_bps: 12.0,
            net_taker_bps: 6.0,
          },
        ],
      }),
    );

    const user = userEvent.setup();
    render(<App />);
    await screen.findByRole("heading", { name: /Hyperliquid Quant DeFi/ });
    await openLab(user);

    const settleSection = screen.getByText(":00 Funding Settlement OOS Study").closest("section")!;
    const bodyRows = within(settleSection).getAllByRole("row").slice(1);
    expect(bodyRows[0]).toHaveTextContent("clean_verified_15m");
    expect(within(bodyRows[0]).getByText("12 bps").closest("td")).toHaveClass("pos");

    // Null clustered t renders "—" in t-stat column (never naive 6.00/5.50) and has NO .pos class
    const nullClRow = within(settleSection).getByText("null_clustered_t_15m").closest("tr")!;
    expect(within(nullClRow).getAllByRole("cell")[5]).toHaveTextContent("—");
    expect(within(nullClRow).getByText("42 bps").closest("td")).not.toHaveClass("pos");

    // Ex-top1 net <= 0 and Dev loser both suppress .pos
    expect(within(settleSection).getByText("35 bps").closest("td")).not.toHaveClass("pos");
    expect(within(settleSection).getByText("26 bps").closest("td")).not.toHaveClass("pos");
  });

  it("never displays positive gross t-stat on losing net settlement rows and guards NaN tps", async () => {
    const losingNetRow = {
      strategy: "post_unwind_fade_15m",
      bucket: "APR<=-50% + pre15m>0",
      split: "holdout",
      events: 45,
      mean_gross_bps: 2.24,
      t_stat: 2.23,
      t_stat_clustered: 2.15,
      win_rate_pct: 48.0,
      net_maker_bps: -0.76,
      net_taker_bps: -6.76,
    };
    expect(settlementDisplayTStat(losingNetRow)).toBeLessThan(0);
    expect(settlementEffectiveTStat(losingNetRow)).toBeLessThan(0);

    vi.stubGlobal(
      "fetch",
      mockFetch(
        makeOverview({
          latency_bench: { iterations: 3000, p50_us: 5.5, p95_us: 6.2, p99_us: 7.1, throughput_ticks_per_sec: Number.NaN },
          boros: { active_markets_count: 0, hl_and_spread_count: 0, markets: [] },
          yield_stack: { strategies: [] },
        }),
      ),
    );
    enableProMode();
    const user = userEvent.setup();
    render(<App />);
    await screen.findByRole("heading", { name: /Hyperliquid Quant DeFi/ });
    await openFund(user);
    expect(screen.queryByText(/NaN tps/)).toBeNull();
    expect(await screen.findByText(/— tps/)).toBeInTheDocument();
  });

  it("handles fractional Russian plurals, neutral near-zero returns, and tight-span Y-axis ticks", () => {
    expect(ruPlural(21, "тик", "тика", "тиков")).toBe("тик");
    expect(ruPlural(21.5, "день", "дня", "дней")).toBe("дня");
    expect(ruPlural(Number.NaN, "тик", "тика", "тиков")).toBe("тиков");
    expect(riskSignCls(-0.001, 2)).toBe("");

    const { container } = render(
      <LangProvider>
        <MultiSeriesChart
          series={[
            {
              id: "spot_perp",
              name: "Spot+Perp",
              color: "#10b981",
              values: [0.0, 0.08, 0.16],
              dates: ["2026-11-27T16:00:00Z", "2026-11-27T20:00:00Z", "2026-11-28T00:00:00Z"],
            },
          ]}
          dates={["2026-11-27T16:00:00Z", "2026-11-27T20:00:00Z", "2026-11-28T00:00:00Z"]}
        />
      </LangProvider>,
    );
    expect(container.textContent).toContain("+0.16%");
    expect(container.textContent).toContain("+0.08%");
  });

  it("renders Capital & Payback tab, Overview strip, 30D/90D fan, WLFI thin-book guards, and fresher tnRisk equity", async () => {
    enableSimpleMode();
    const user = userEvent.setup();
    vi.stubGlobal(
      "fetch",
      mockFetch(
        makeOverview({
          attribution: {
            observed_at_ms: 1795650000000,
            equity_usd: 1018.45,
            open_positions_count: 7,
            total_fills: 41,
            maker_volume_share_pct: 96.5,
            real_alo_fill_rate_pct: 82.0,
            effective_fee_bps: 1.5,
            net_attributed_pnl_usd: -50.92,
            vw_markout_bps: 2.1,
            api_quota_health: "HEALTHY",
            min_liq_distance_pct: 18.4,
            total_volume_usd: 15240.0,
            per_coin: [],
          },
          testnet_risk: {
            observed_at_ms: 1795653600000,
            equity_usd: 949.08,
            oracle_adjusted_equity_usd: 949.08,
            free_margin_usd: 820.0,
            high_water_mark_usd: 1000.0,
            drawdown_pct: 5.09,
            open_positions: 2,
            gross_notional_usd: 160.0,
            gross_leverage: 0.17,
            max_mark_oracle_dev_pct: 0.4,
            orphan_positions: 0,
            orphan_notional_usd: 0,
          },
          testnet_audit_recent: [
            {
              ts_ms: 1795651800000,
              observed_at_utc: "2026-11-28T20:10:00Z",
              status: "ok",
              violations: [],
              cancelled_count: 1,
              placed_count: 2,
              total_notional_usd: 120.0,
              high_water_mark_usd: 1000.0,
              blocked_isolated_coins: [],
              thin_book_blocked_coins: ["WLFI"],
            },
          ],
          payback: {
            generated_at_utc: "2026-11-28 20:15 UTC",
            primary_strategy_id: "autopilot",
            strategies: [
              {
                strategy_id: "autopilot",
                label_en: "Capital Autopilot ($250k)",
                label_ru: "Автопилот капитала ($250k)",
                category: "Multi-Strategy",
                is_live: false,
                starting_capital_usd: 250000,
                current_equity_usd: 249934.37,
                net_delta_usd: -65.63,
                net_delta_pct: -0.026,
                gap_to_start_usd: 65.63,
                profit_above_start_usd: 0,
                sunk_entry_fees_usd: 85.0,
                est_exit_cost_usd: 12.0,
                total_fee_budget_usd: 97.0,
                breakeven_required_usd: 77.63,
                earned_carry_usd: 54.0,
                basis_mtm_usd: -34.63,
                fees_recovered_pct: 55.7,
                raw_fees_recovered_pct: 55.7,
                gross_carry_per_day_usd: 21.9,
                mgmt_fee_per_day_usd: 6.85,
                net_carry_per_day_usd: 15.05,
                net_carry_per_month_usd: 451.5,
                current_net_apr_pct: 2.2,
                target_working_apr_pct: 10.0,
                conservative_apr_pct: 5.0,
                open_positions_count: 1,
                active_notional_usd: 40000,
                reserve_notional_usd: 60000,
                eta_breakeven_days: 5.2,
                eta_breakeven_date_utc: "2026-12-03",
                eta_target_mode_days: 1.1,
                status_code: "recovering",
                status_en: "~5.2d to breakeven (2026-12-03)",
                status_ru: "~5.2 дн. до нуля (2026-12-03)",
                history: [
                  { date: "2026-11-27", equity_usd: 250000 },
                  { date: "2026-11-28", equity_usd: 249934.37 },
                ],
                forecast_30d: [
                  {
                    day_offset: 0,
                    date: "2026-11-28",
                    current_pace_usd: 249934.37,
                    target_mode_usd: 249934.37,
                    conservative_usd: 249934.37,
                  },
                  {
                    day_offset: 30,
                    date: "2026-12-28",
                    current_pace_usd: 250385.87,
                    target_mode_usd: 251989.16,
                    conservative_usd: 250130.0,
                  },
                ],
                forecast_90d: [
                  {
                    day_offset: 0,
                    date: "2026-11-28",
                    current_pace_usd: 249934.37,
                    target_mode_usd: 249934.37,
                    conservative_usd: 249934.37,
                  },
                  {
                    day_offset: 90,
                    date: "2027-02-26",
                    current_pace_usd: 251288.87,
                    target_mode_usd: 256098.75,
                    conservative_usd: 250520.0,
                  },
                ],
              },
            ],
            open_positions: [
              {
                strategy_id: "spot_perp_paper",
                strategy_label_en: "Spot + Perp + HLP",
                strategy_label_ru: "Спот + Перп + HLP",
                symbol: "PAXG",
                direction: "Long PAXG/USDC / Short Perp",
                notional_usd: 20000,
                hours_held: 36.0,
                entry_plus_exit_cost_usd: 28.0,
                earned_carry_usd: 19.0,
                basis_mtm_usd: 1.0,
                net_pnl_usd: -8.0,
                payback_pct: 0.0,
                carry_payback_pct: 25.0,
                carry_per_day_usd: 6.0,
                live_apr_pct: 10.95,
                eta_breakeven_hours: 32.0,
                status_code: "recovering",
                status_en: "~32h left",
                status_ru: "~32 ч до нуля",
              },
            ],
            churn_detectors: [
              {
                strategy_id: "testnet_alo_live",
                label_en: "Live Testnet ALO ($1k)",
                label_ru: "Живой Testnet ALO ($1k)",
                days_observed: 4.0,
                daily_carry_usd: 0.31,
                daily_fee_burn_usd: 0.6,
                fee_to_carry_ratio: 1.94,
                verdict: "thin_book_outlier",
                note_en: "WLFI caused 70% of drawdown (-$35.49) on thin Testnet book.",
                note_ru: "Монета WLFI дала 70% просадки (-$35.49) на пустом стакане Testnet.",
                worst_coin: "WLFI",
                worst_coin_pnl_usd: -35.49,
                worst_coin_share_pct: 69.7,
                best_coin: "INIT",
                best_coin_pnl_usd: 15.21,
                recovery_days_at_15pct_apr: 124,
                thin_book_guards_active: true,
                thin_book_guards: {
                  max_entry_spread_bps: 45,
                  min_entry_top5_depth_usd: 250,
                  min_entry_depth_order_mult: 5,
                  max_entry_oracle_dev_pct: 1.0,
                  max_alt_coin_weight_pct: 8.0,
                  max_exit_oracle_collar_pct: 3.0,
                },
                recent_blocked_coins: ["WLFI"],
              },
            ],
          },
        }),
      ),
    );

    render(<App />);
    await screen.findByRole("heading", { name: /Hyperliquid Quant DeFi/ });

    // Navigate to Autopilot Fund -> Compare gross and estimated exit results, then open the forecast
    await openFund(user);
    const strip = await screen.findByTestId("overview-payback-strip");
    expect(strip).toHaveTextContent("$249 934");
    expect(strip).toHaveTextContent("-$66");
    expect(strip).toHaveTextContent("-$12");
    expect(strip).toHaveTextContent("-$78");
    await user.click(screen.getByRole("button", { name: /30D \/ 90D Payback & Forecast/i }));

    const pbTab = await screen.findByTestId("capital-payback-tab");
    expect(within(pbTab).getByTestId("payback-breakeven-marker")).toBeInTheDocument();
    expect(pbTab).toHaveTextContent("PAXG");
    expect(pbTab).toHaveTextContent("Funding only: 25%");
    expect(pbTab).toHaveTextContent("WLFI caused 70% of drawdown");

    // Switch horizon 30D -> 90D and switch language EN -> RU
    await user.click(within(pbTab).getByRole("button", { name: "90 Days" }));
    expect(pbTab).toHaveTextContent("+90d projection");

    await user.click(screen.getByRole("button", { name: "RU" }));
    expect(within(getNav()).getByRole("button", { name: /Мои инвестиции|Автопилот-фонд/ })).toHaveAttribute("aria-current", "page");
    expect(screen.getByRole("button", { name: /Окупаемость и прогноз 30\/90д/ })).toHaveClass("subtab-active");
    expect(pbTab).toHaveTextContent("Монета WLFI дала 70% просадки");

    // Switch to Testnet & MM in dedicated Lab section: fresher 15m tnRisk equity ($949) overrides older 4h attribution ($1,018)
    await openExecution(user);
    expect(await screen.findByText("$949")).toBeInTheDocument();
    expect(await screen.findByText(/блок тонкого стакана: WLFI/)).toBeInTheDocument();
  });

  it("renders closed-deals payback hit-rate, Pendle Boros fixed locks, and localized RU on-chain alert banner", async () => {
    const user = userEvent.setup();
    const base = makeOverview();
    mockFetch(
      makeOverview({
        artifact_freshness: {
          ...base.artifact_freshness,
          hyperevm_defi: {
            exists: true,
            path: "hl_hyperevm_defi/snapshot.json",
            updated_at_utc: "2026-11-29 12:32 UTC",
            age_minutes: 30,
          },
        },
        hyperevm: {
          chain: {
            block_number: 52516174,
            usdt0_peg_discount_bps: 7.53,
          },
          l1_read_oracles: [
            { coin: "BTC", l1read_mark_px: 59138.0, rest_mark_px: 59137.4, drift_bps: 0.1 },
          ],
        },
        onchain_events: {
          observed_at_utc: "2026-11-29 02:00 UTC",
          hlp_tvl_usd: 152_160_000,
          any_alert: true,
          active_alert_keys: ["H2:BTC"],
          h2_events: [
            {
              coin: "BTC",
              mark_px: 59227.2,
              total_0_5_usd: 89_900_000,
              total_0_10_usd: 149_330_000,
              nearest_wall_pct: 1.2,
              cascade_bias: "upside_squeeze",
              alert: true,
            },
          ],
        },
        payback: {
          generated_at_utc: "2026-11-29 02:15 UTC",
          primary_strategy_id: "autopilot",
          strategies: [
            {
              strategy_id: "autopilot",
              label_en: "Capital Autopilot ($250k)",
              label_ru: "Автопилот капитала ($250k)",
              category: "Master Portfolio",
              is_live: false,
              starting_capital_usd: 250000,
              current_equity_usd: 249950,
              net_delta_usd: -50,
              net_delta_pct: -0.02,
              gap_to_start_usd: 50,
              sunk_entry_fees_usd: 0,
              est_exit_cost_usd: 15,
              total_fee_budget_usd: 65,
              earned_carry_usd: 42,
              basis_mtm_usd: 0,
              breakeven_required_usd: 65,
              profit_above_start_usd: 0,
              fees_recovered_pct: 64.6,
              raw_fees_recovered_pct: 64.6,
              gross_carry_per_day_usd: 36.8,
              mgmt_fee_per_day_usd: 6.85,
              net_carry_per_day_usd: 29.95,
              net_carry_per_month_usd: 898.5,
              current_net_apr_pct: 4.37,
              target_working_apr_pct: 9.5,
              conservative_apr_pct: 5.0,
              eta_breakeven_days: 2.2,
              eta_breakeven_date_utc: "2026-12-01",
              eta_target_mode_days: 1.0,
              open_positions_count: 1,
              active_notional_usd: 20000,
              reserve_notional_usd: 62500,
              status_code: "recovering",
              status_en: "Recovering (~2.2d left)",
              status_ru: "Окупается (~2.2 дн.)",
              history: [
                { date: "2026-11-26", equity_usd: 250000 },
                { date: "2026-11-29", equity_usd: 249950 },
              ],
              forecast_30d: [
                { day_offset: 0, date: "2026-11-29", current_pace_usd: 249950, target_mode_usd: 249950, conservative_usd: 249950 },
                { day_offset: 30, date: "2026-12-29", current_pace_usd: 250848, target_mode_usd: 251902, conservative_usd: 250977 },
              ],
              forecast_90d: [
                { day_offset: 0, date: "2026-11-29", current_pace_usd: 249950, target_mode_usd: 249950, conservative_usd: 249950 },
                { day_offset: 90, date: "2027-02-27", current_pace_usd: 252645, target_mode_usd: 255806, conservative_usd: 253032 },
              ],
            },
          ],
          open_positions: [],
          churn_detectors: [],
          closed_summary: [
            {
              strategy_id: "spot_perp_paper",
              label_en: "Spot + Perp + HLP ($100k)",
              label_ru: "Спот + Перп + HLP ($100k)",
              closed_count: 2,
              paid_back_count: 1,
              payback_hit_rate_pct: 50.0,
              avg_hold_hours: 18.5,
              realized_net_pnl_usd: 6.4,
            },
          ],
          recent_closed_deals: [
            {
              strategy_id: "spot_perp_paper",
              strategy_label_en: "Spot + Perp + HLP",
              strategy_label_ru: "Спот + Перп + HLP",
              symbol: "PAXG",
              closed_at_utc: "2026-11-28 20:00 UTC",
              hours_held: 28.0,
              round_trip_cost_usd: 14.2,
              net_pnl_usd: 9.8,
              paid_back: true,
              reason: "hlp_opportunity_cost",
            },
          ],
          boros_locks: [
            {
              market_id: 41,
              underlying: "HYPE",
              symbol: "HYPEUSD-HL-261225",
              days_to_maturity: 26.0,
              fixed_bid_apr_pct: 12.4,
              floating_apr_pct: 10.95,
              lock_edge_pct: 1.45,
              held_in_spot_perp: true,
              note_en: "Locks +12.40% fixed APR for 26d (+1.45% vs floating).",
              note_ru: "Фиксирует +12.40% годовых на 26 дн. (+1.45% к плавающей).",
            },
          ],
          go_live_gate: {
            ready_for_mainnet: false,
            passed_count: 2,
            total_count: 6,
            readiness_pct: 33.3,
            summary_en: "2/6 gates passed — keep accumulating paper & Testnet evidence before Mainnet.",
            summary_ru: "Пройдено 2 из 6 критериев — продолжаем набор статистики на Paper и Testnet.",
            criteria: [
              {
                id: "observation_days",
                label_en: "Continuous Observation Window",
                label_ru: "Непрерывное наблюдение",
                target_en: ">= 14 days",
                target_ru: ">= 14 дней",
                actual_en: "3.0 days",
                actual_ru: "3.0 дн.",
                passed: false,
                progress_pct: 21.4,
              },
              {
                id: "worker_reliability",
                label_en: "Worker & Pipeline Reliability",
                label_ru: "Стабильность воркера",
                target_en: "0 failed jobs",
                target_ru: "0 упавших задач",
                actual_en: "0/16 failed",
                actual_ru: "0/16 ошибок",
                passed: true,
                progress_pct: 100.0,
              },
            ],
          },
        },
        worker_status: base.worker_status,
      }),
    );

    enableProMode();
    render(<App />);
    await screen.findByRole("heading", { name: /Hyperliquid Quant DeFi/ });
    await user.click(screen.getByRole("button", { name: "RU" }));

    // Open Autopilot Fund -> 30D/90D Payback sub-tab and check closed-deals hit-rate + Boros fixed-rate locks + Go-Live Gate
    await openFund(user);
    await user.click(await screen.findByRole("button", { name: /Окупаемость и прогноз 30\/90д/ }));
    const closedSec = await screen.findByTestId("closed-payback-section");
    expect(closedSec).toHaveTextContent("1/2 (50%)");
    expect(closedSec).toHaveTextContent("PAXG");
    expect(closedSec).toHaveTextContent("Окупилась");

    const borosSec = screen.getByTestId("boros-locks-section");
    expect(borosSec).toHaveTextContent("HYPEUSD-HL-261225");
    expect(borosSec).toHaveTextContent("+12.40%");

    const gateSec = screen.getByTestId("go-live-gate-section");
    expect(gateSec).toHaveTextContent("2/6 (33%)");
    expect(gateSec).toHaveTextContent("Непрерывное наблюдение");
    expect(gateSec).toHaveTextContent("Стабильность воркера");

    // Open Market Radar -> Signals and check localized H2 alert banner, non-clipped squeeze badge, en-US block commas & 4h EVM scan time
    await openRadarSignals(user);
    expect(screen.getByText(/H2 \(стенка ликвидаций\): BTC/)).toBeInTheDocument();
    expect(screen.getByText("#52 516 174")).toBeInTheDocument();
    expect(screen.getByText("Сквиз вверх (шорты)")).toBeInTheDocument();
    expect(screen.getByText(/4ч EVM скан \(2026-11-29 12:32 UTC\)/)).toBeInTheDocument();
  });

  it("isolates experimental sleeves into Sandbox sections on Payback and Analytics and hides experimental NAV curves by default", async () => {
    enableSimpleMode();
    window.localStorage.setItem("hl_desk_lang", "en");
    const user = userEvent.setup();
    const overview = makeOverview({
      payback: {
        generated_at_utc: "2026-11-30 15:00 UTC",
        primary_strategy_id: "autopilot",
        strategies: [
          {
            strategy_id: "autopilot",
            label_en: "Capital Autopilot ($250k)",
            label_ru: "Автопилот капитала ($250k)",
            category: "Master Portfolio",
            is_live: false,
            is_experimental: false,
            starting_capital_usd: 250000,
            current_equity_usd: 250120,
            net_delta_usd: 120,
            net_delta_pct: 0.05,
            gap_to_start_usd: 0,
            profit_above_start_usd: 100,
            sunk_entry_fees_usd: 40,
            est_exit_cost_usd: 20,
            total_fee_budget_usd: 60,
            breakeven_required_usd: 0,
            earned_carry_usd: 160,
            basis_mtm_usd: 0,
            fees_recovered_pct: 100,
            raw_fees_recovered_pct: 266,
            gross_carry_per_day_usd: 45,
            mgmt_fee_per_day_usd: 6.85,
            net_carry_per_day_usd: 38.15,
            net_carry_per_month_usd: 1144.5,
            current_net_apr_pct: 5.5,
            target_working_apr_pct: 9.5,
            conservative_apr_pct: 5.0,
            open_positions_count: 1,
            active_notional_usd: 20000,
            reserve_notional_usd: 62500,
            eta_breakeven_days: 0,
            eta_breakeven_date_utc: null,
            eta_target_mode_days: 0,
            status_code: "in_profit",
            status_en: "In Profit (+$100)",
            status_ru: "В плюсе (+$100)",
            history: [
              { date: "2026-11-28", equity_usd: 250000 },
              { date: "2026-11-30", equity_usd: 250120 },
            ],
            forecast_30d: [
              { day_offset: 0, date: "2026-11-30", current_pace_usd: 250120, target_mode_usd: 250120, conservative_usd: 250120 },
              { day_offset: 30, date: "2026-12-30", current_pace_usd: 251264, target_mode_usd: 252072, conservative_usd: 251147 },
            ],
            forecast_90d: [],
          },
          {
            strategy_id: "metamodel_paper",
            label_en: "Metamodel 5bps ($100k)",
            label_ru: "Метамодель 5bps ($100k)",
            category: "Multi-Factor",
            is_live: false,
            is_experimental: true,
            starting_capital_usd: 100000,
            current_equity_usd: 99600,
            net_delta_usd: -400,
            net_delta_pct: -0.4,
            gap_to_start_usd: 400,
            profit_above_start_usd: 0,
            sunk_entry_fees_usd: 420,
            est_exit_cost_usd: 30,
            total_fee_budget_usd: 450,
            breakeven_required_usd: 430,
            earned_carry_usd: 20,
            basis_mtm_usd: 0,
            fees_recovered_pct: 4.4,
            raw_fees_recovered_pct: 4.4,
            gross_carry_per_day_usd: 2,
            mgmt_fee_per_day_usd: 0,
            net_carry_per_day_usd: 2,
            net_carry_per_month_usd: 60,
            current_net_apr_pct: 0.73,
            target_working_apr_pct: 8.0,
            conservative_apr_pct: 4.0,
            open_positions_count: 1,
            active_notional_usd: 4000,
            reserve_notional_usd: 0,
            eta_breakeven_days: 215,
            eta_breakeven_date_utc: "2027-07-03",
            eta_target_mode_days: 20,
            status_code: "churn_exceeds_carry",
            status_en: "Fee churn > carry",
            status_ru: "Комиссии > кэри",
            history: [],
            forecast_30d: [],
            forecast_90d: [],
          },
        ],
        open_positions: [
          {
            strategy_id: "spot_perp_paper",
            strategy_label_en: "Spot + Perp + HLP",
            strategy_label_ru: "Спот + Перп + HLP",
            is_experimental: false,
            symbol: "PAXG",
            direction: "Long Spot / Short Perp",
            notional_usd: 20000,
            hours_held: 48,
            entry_plus_exit_cost_usd: 20,
            earned_carry_usd: 28,
            basis_mtm_usd: 0,
            net_pnl_usd: 8,
            payback_pct: 100,
            carry_per_day_usd: 14,
            live_apr_pct: 25.5,
            eta_breakeven_hours: 0,
            status_code: "in_profit",
            status_en: "Paid back",
            status_ru: "Окупилась",
          },
          {
            strategy_id: "metamodel_paper",
            strategy_label_en: "Metamodel 5bps",
            strategy_label_ru: "Метамодель 5bps",
            is_experimental: true,
            symbol: "CASHCAT",
            direction: "Long HL",
            notional_usd: 250,
            hours_held: 72,
            entry_plus_exit_cost_usd: 4,
            earned_carry_usd: -1,
            basis_mtm_usd: -15,
            net_pnl_usd: -20,
            payback_pct: 0,
            carry_per_day_usd: -0.3,
            live_apr_pct: -12,
            eta_breakeven_hours: null,
            status_code: "churn_exceeds_carry",
            status_en: "Sandbox",
            status_ru: "Песочница",
          },
        ],
        churn_detectors: [],
      },
    });

    const analyticsPayload = {
      generated_at_utc: "2026-11-30 15:00 UTC",
      leaderboard: [
        {
          id: "spot_perp",
          name: "HyperCore Spot+Perp (+10% HLP)",
          category: "Market Neutral",
          is_benchmark: false,
          is_experimental: false,
          fee_schedule: "1% mgmt / 20% HWM",
          equity_usd: 100120,
          share_price_gross: 1.0012,
          share_price_net: 1.001,
          days_tracked: 5,
          gross_returns: { "7d": 0.12, "30d": 0.12, ytd: 0.12, all_time: 0.12 },
          gross_apy: { "7d": null, "30d": null, ytd: null, all_time: null },
          net_returns: { "7d": 0.1, "30d": 0.1, ytd: 0.1, all_time: 0.1 },
          net_apy: { "7d": null, "30d": null, ytd: null, all_time: null },
          sharpe_gross: 4.1,
          sortino_gross: 5.2,
          sharpe_net: 3.8,
          sortino_net: 4.9,
          max_dd_gross_pct: 0.05,
          max_dd_net_pct: 0.06,
          dd_recovery_days: 1,
          positive_days_pct: 80,
          longest_win_streak: 4,
          longest_loss_streak: 1,
          monthly_gross: [],
          monthly_net: [],
        },
        {
          id: "testnet_alo_live",
          name: "Live Testnet (Maker ALO)",
          category: "Live Testnet",
          is_benchmark: false,
          is_experimental: true,
          fee_schedule: "Zero fees",
          equity_usd: 943.12,
          share_price_gross: 0.9431,
          share_price_net: 0.9431,
          days_tracked: 5,
          gross_returns: { "7d": -5.69, "30d": -5.69, ytd: -5.69, all_time: -5.69 },
          gross_apy: { "7d": null, "30d": null, ytd: null, all_time: null },
          net_returns: { "7d": -5.69, "30d": -5.69, ytd: -5.69, all_time: -5.69 },
          net_apy: { "7d": null, "30d": null, ytd: null, all_time: null },
          sharpe_gross: -2.1,
          sortino_gross: -2.5,
          sharpe_net: -2.1,
          sortino_net: -2.5,
          max_dd_gross_pct: 5.69,
          max_dd_net_pct: 5.69,
          dd_recovery_days: null,
          positive_days_pct: 20,
          longest_win_streak: 1,
          longest_loss_streak: 4,
          monthly_gross: [],
          monthly_net: [],
        },
      ],
      curves: {
        spot_perp: {
          id: "spot_perp",
          name: "HyperCore Spot+Perp (+10% HLP)",
          category: "Market Neutral",
          is_benchmark: false,
          is_experimental: false,
          dates: ["2026-11-28", "2026-11-30"],
          gross_shares: [1.0, 1.0012],
          net_shares: [1.0, 1.001],
        },
        testnet_alo_live: {
          id: "testnet_alo_live",
          name: "Live Testnet (Maker ALO)",
          category: "Live Testnet",
          is_benchmark: false,
          is_experimental: true,
          dates: ["2026-11-28", "2026-11-30"],
          gross_shares: [1.0, 0.9431],
          net_shares: [1.0, 0.9431],
        },
      },
      correlation: { ids: [], matrix: [], overlap_days: 0 },
      market_exposure: {},
      risk_exposure: {
        leverage_by_strategy: [],
        venue_concentration: [],
        asset_tier_concentration: [],
        total_nav_guard_triggers: 0,
      },
    };

    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
      if (url.includes("/api/v1/analytics")) {
        return new Response(JSON.stringify(analyticsPayload), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      if (url.includes("/api/v1/overview")) {
        return new Response(JSON.stringify(overview), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      return new Response(JSON.stringify({ service: "hl-frontend", sha: BASE_SHA, built_at: "" }), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      });
    });

    render(<App />);
    await screen.findByRole("heading", { name: /Hyperliquid Quant DeFi/ });

    // 0. Autopilot Fund page hides experimental CASHCAT leg from Active Delta-Neutral Deals
    await openFund(user);
    const portWs = await screen.findByTestId("portfolio-workspace");
    expect(within(portWs).getByText("PAXG")).toBeInTheDocument();
    expect(within(portWs).queryByText("CASHCAT")).not.toBeInTheDocument();

    // 1. Capital & Payback sub-tab isolates Metamodel in Sandbox and hides CASHCAT until expanded
    await user.click(screen.getByRole("button", { name: /30D \/ 90D Payback & Forecast/i }));
    const pbTab = await screen.findByTestId("capital-payback-tab");
    const expSec = within(pbTab).getByTestId("experiments-sandbox-section");
    expect(expSec).toHaveTextContent("Metamodel 5bps ($100k)");
    expect(pbTab).toHaveTextContent("PAXG");
    expect(within(pbTab).queryByText("CASHCAT")).not.toBeInTheDocument();

    await user.click(within(expSec).getByRole("button", { name: /Show experimental open positions/i }));
    expect(within(expSec).getByText("CASHCAT")).toBeInTheDocument();

    // 2. Strategies Showcase & Performance/Risk isolate experimental sleeves and hide -5.69% curve on chart by default
    await user.click(within(getNav()).getByRole("button", { name: /Strategy Catalog/i }));
    const showcaseExp = await screen.findByTestId("showcase-experiments-section");
    expect(showcaseExp).toHaveTextContent("Metamodel 5bps ($100k)");

    await openAnalytics(user);
    expect(screen.queryByText("Live Testnet (Maker ALO)")).not.toBeInTheDocument();
    expect(screen.queryByText("-5.69%")).not.toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Detailed analysis" }));
    const anExpSec = await screen.findByTestId("analytics-experiments-section");
    expect(anExpSec).toHaveTextContent("Live Testnet (Maker ALO)");

    const chartSvg = screen.getByRole("img", { name: /Multi-strategy cumulative performance chart/i });
    expect(chartSvg.querySelectorAll("polyline")).toHaveLength(1);

    await user.click(screen.getByRole("button", { name: /Show experiments/i }));
    expect(chartSvg.querySelectorAll("polyline")).toHaveLength(2);
  });

  it("renders Home Overview immediately when /api/v1/overview resolves even while /api/v1/analytics is still pending", async () => {
    let resolveAnalytics!: (res: Response) => void;
    const analyticsDeferred = new Promise<Response>((resolve) => {
      resolveAnalytics = resolve;
    });

    vi.spyOn(globalThis, "fetch").mockImplementation((input) => {
      const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
      if (url.includes("/api/v1/analytics")) {
        return analyticsDeferred;
      }
      if (url.includes("/api/v1/overview")) {
        return Promise.resolve(
          new Response(JSON.stringify(makeOverview()), {
            status: 200,
            headers: { "Content-Type": "application/json" },
          }),
        );
      }
      return Promise.resolve(
        new Response(JSON.stringify({ service: "hl-frontend", sha: BASE_SHA, built_at: "" }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        }),
      );
    });

    const user = userEvent.setup();
    render(<App />);

    // Home Overview renders immediately while /api/v1/analytics is still pending
    expect(await screen.findByTestId("home-workspace")).toBeInTheDocument();
    expect(screen.queryByText(/Loading Hyperliquid live desk telemetry/i)).not.toBeInTheDocument();

    // Resolve analytics later and confirm Performance & Risk renders cleanly without error
    await act(async () => {
      resolveAnalytics(
        new Response(
          JSON.stringify({
            generated_at_utc: "2026-12-05 19:00 UTC",
            leaderboard: [],
            curves: {},
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        ),
      );
    });

    await openAnalytics(user);
    await waitFor(() => {
      expect(screen.queryByText(/Backend \/api\/v1\/analytics returned/i)).not.toBeInTheDocument();
    });
  });

  it("syncs browser URL routes across sidebar sections and restores deep links on load and popstate", async () => {
    mockFetch(makeOverview());
    window.history.replaceState(null, "", "/markets/yield");
    const user = userEvent.setup();

    render(<App />);
    await screen.findByRole("heading", { name: /Hyperliquid Quant DeFi/ });

    // Deep link /markets/yield opens Market Radar directly on Equities & Fixed Yield
    expect(await screen.findByTestId("market-radar-workspace")).toBeInTheDocument();
    expect(screen.getByText("HIP-3 Cross-Builder Spread Persistence")).toBeInTheDocument();

    // Navigating via sidebar updates window.location.pathname
    await openFund(user);
    expect(await screen.findByTestId("portfolio-workspace")).toBeInTheDocument();
    expect(window.location.pathname).toBe("/portfolio/fund");

    await openAnalytics(user);
    expect(await screen.findByTestId("analytics-workspace")).toBeInTheDocument();
    expect(window.location.pathname).toBe("/analytics");

    // Simulating browser Back (popstate) returns to Home Overview cleanly
    await act(async () => {
      window.history.replaceState(null, "", "/");
      window.dispatchEvent(new PopStateEvent("popstate"));
    });
    expect(await screen.findByTestId("home-workspace")).toBeInTheDocument();
  });

  it("renders Promoted Alpha Pool Autopilot graduation ladder and stage badge in R&D Lab", async () => {
    mockFetch(
      makeOverview({
        promoted_alpha_pool_summary: {
          schema: "hl_promoted_alpha_pool_summary_v1",
          source: "live_pool_summary",
          last_replenished_date_utc: "2026-12-10",
          total_models: 10,
          active_models: 10,
          quarantined_models: 0,
          retired_models: 0,
          tier_counts: { shadow: 8, sandbox: 2, core: 0 },
          internal_netting_pct: 50.0,
          models: [
            {
              public_id: "hl_3c17009a",
              name: "persistent_crowding_carry_v5",
              direction: "funding_shock",
              registry_tier: "shadow",
              effective_tier: "sandbox",
              stage_verified: "forward_1d_passed",
              status: "active",
              quarantined: false,
              active_signal: true,
              ensemble_share: 0.12,
              live_hours: 52,
              live_total_return_pct: 1.4,
              live_max_dd_pct: -0.6,
              t0_lag1h_sharpe: 2.63,
              oou_stressed_sharpe: 3.2,
              novelty_deg: 71.6,
            },
          ],
          graduation: {
            stage: "sandbox",
            stage_code: 1,
            cap_weight: 0.06,
            cap_weight_pct: 6.0,
            autopilot_actual_weight_pct: 4.5,
            autopilot_target_weight_pct: 5.0,
            active_models: 10,
            sandbox_or_core_active_models: 2,
            core_active_models: 0,
            quarantined_models: 0,
            sleeve_live_hours: 52.0,
            sleeve_sharpe: 1.15,
            trailing_dd_pct: 0.6,
            net_btc_beta: 0.03,
            equity_usd: 50_700,
            starting_capital_usd: 50_000,
            positions_count: 8,
            next_stage: "core",
            next_stage_cap_weight_pct: 15.0,
            progress_pct: 31.0,
            blocking_reasons: ["live_hours:52.0h<168h", "core_models:0<3"],
            sandbox_thresholds: {
              cap_weight_pct: 6,
              min_active_models: 3,
              min_models: 2,
              min_hours: 48,
              min_sharpe: 0.5,
              max_dd_pct: 4.0,
              max_abs_btc_beta: 0.2,
            },
            core_thresholds: {
              cap_weight_pct: 15,
              min_active_models: 3,
              min_models: 3,
              min_hours: 168,
              min_sharpe: 1.0,
              max_dd_pct: 3.5,
              max_abs_btc_beta: 0.15,
            },
          },
        },
      }),
    );
    window.history.replaceState(null, "", "/strategies/lab");
    render(<App />);
    const panel = await screen.findByTestId("promoted-alpha-pool-panel");
    expect(within(panel).getByTestId("promoted-pool-graduation-badge")).toHaveTextContent(
      "Autopilot: Sandbox (cap 6% · now 4.5%)",
    );
    expect(within(panel).getByTestId("promoted-pool-graduation-strip")).toHaveTextContent(
      /Shadow 0% → Sandbox \(48h\+, up to 6%\) → Core \(168h\+, up to 15%\)/,
    );
    expect(within(panel).getByTestId("promoted-pool-graduation-strip")).toHaveTextContent(
      /Next Core \(up to 15%\): 52h\/168h · tier models 0\/3/,
    );
  });
});

describe("P0.4 scoped data loading", () => {
  type FetchSpy = { mock: { calls: unknown[][] } };
  const fetchedUrls = (spy: FetchSpy): string[] =>
    spy.mock.calls.map(([input]) => {
      const req = input as RequestInfo | URL;
      return typeof req === "string" ? req : req instanceof URL ? req.toString() : req.url;
    });
  const overviewCalls = (spy: FetchSpy) => fetchedUrls(spy).filter((u) => u.startsWith("/api/v1/overview"));
  const analyticsCalls = (spy: FetchSpy) => fetchedUrls(spy).filter((u) => u.startsWith("/api/v1/analytics"));

  it("loads the Home ?include= subset, skips /api/v1/analytics on workspaces that never render it, and refetches on demand", async () => {
    const fetchSpy = mockFetch(makeOverview());
    const user = userEvent.setup();
    render(<App />);
    expect(await screen.findByTestId("home-workspace")).toBeInTheDocument();

    await waitFor(() => expect(analyticsCalls(fetchSpy)).toHaveLength(1));
    const homeCalls = overviewCalls(fetchSpy);
    expect(homeCalls).toHaveLength(1);
    expect(homeCalls[0]).toMatch(/^\/api\/v1\/overview\?include=/);
    expect(homeCalls[0]).toContain("payback");
    expect(homeCalls[0]).toContain("worker_status");

    // Market Radar needs the full overview (fetched right away) but no analytics.
    await openRadarSpreads(user);
    expect(await screen.findByTestId("market-radar-workspace")).toBeInTheDocument();
    await waitFor(() => expect(overviewCalls(fetchSpy)).toContain(overviewUrl("full")));
    await user.click(screen.getByRole("button", { name: "Refresh" }));
    await waitFor(() => expect(overviewCalls(fetchSpy).filter((u) => u === overviewUrl("full"))).toHaveLength(2));
    expect(analyticsCalls(fetchSpy)).toHaveLength(1);

    // Opening an analytics workspace refreshes analytics immediately instead of waiting for the next poll.
    await openFund(user);
    expect(await screen.findByTestId("portfolio-workspace")).toBeInTheDocument();
    await waitFor(() => expect(analyticsCalls(fetchSpy)).toHaveLength(2));
  });

  it("deep-linking to the pipeline fetches only its own overview", async () => {
    window.history.replaceState(null, "", "/strategies/pipeline");
    const fetchSpy = mockFetch(makeOverview());
    render(<App />);
    await screen.findByRole("heading", { name: /Hyperliquid Quant DeFi/ });
    await waitFor(() => expect(overviewCalls(fetchSpy)).toEqual([overviewUrl("pipeline")]));
    expect(analyticsCalls(fetchSpy)).toHaveLength(0);
  });

  it("opens the OOS tracker of the pipeline by its own address", async () => {
    window.history.replaceState(null, "", "/strategies/pipeline/oos");
    mockFetch(makeOverview());
    render(<App />);
    expect(await screen.findByTestId("pipeline-forward-paper-hub")).toBeInTheDocument();
    expect(screen.queryByTestId("pipeline-model-roster")).toBeNull();
    await userEvent.setup().click(screen.getByTestId("pipeline-page-pool"));
    expect(await screen.findByTestId("pipeline-model-roster")).toBeInTheDocument();
    expect(window.location.pathname).toBe("/strategies/pipeline");
  });

  it("never renders a non-Home workspace with the Home subset while the full overview is in flight", async () => {
    let resolveFull!: (res: Response) => void;
    const fullDeferred = new Promise<Response>((resolve) => {
      resolveFull = resolve;
    });
    const json = (body: unknown) =>
      new Response(JSON.stringify(body), { status: 200, headers: { "Content-Type": "application/json" } });
    vi.spyOn(globalThis, "fetch").mockImplementation((input) => {
      const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
      if (url === overviewUrl("full")) return fullDeferred;
      if (url.startsWith("/api/v1/overview?include=")) return Promise.resolve(json(makeOverview()));
      if (url.includes("/api/v1/analytics")) return Promise.resolve(json({ leaderboard: [], curves: {} }));
      return Promise.resolve(json({ service: "hl-frontend", sha: BASE_SHA, built_at: "" }));
    });
    const user = userEvent.setup();
    render(<App />);
    expect(await screen.findByTestId("home-workspace")).toBeInTheDocument();

    await openFund(user);
    expect(screen.getByTestId("boot-skeleton")).toBeInTheDocument();
    expect(screen.queryByTestId("portfolio-workspace")).not.toBeInTheDocument();

    await act(async () => {
      resolveFull(json(makeOverview()));
    });
    expect(await screen.findByTestId("portfolio-workspace")).toBeInTheDocument();
    expect(screen.queryByTestId("boot-skeleton")).not.toBeInTheDocument();
  });

  it("closes PortfolioDetailModal when Cmd+K opens the command palette", async () => {
    const json = (body: unknown) =>
      new Response(JSON.stringify(body), { status: 200, headers: { "Content-Type": "application/json" } });
    vi.spyOn(globalThis, "fetch").mockImplementation((input) => {
      const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
      if (url.startsWith("/api/v1/overview")) return Promise.resolve(json(makeOverview()));
      if (url === "/api/v1/portfolios") {
        return Promise.resolve(
          json({
            generated_at_utc: "2026-12-23T12:00:00Z",
            stale_after_hours: 12,
            summary: { portfolios: 1, running: 1, open_positions: 0, best_id: "autopilot" },
            portfolios: [
              {
                id: "autopilot",
                name: "Autopilot",
                category: "fund",
                group: "fund",
                mode: "paper",
                is_experimental: false,
                status: "running",
                last_update_ms: 0,
                equity_usd: 250000,
                net_equity_usd: 250000,
                starting_capital_usd: 250000,
                pnl_usd: 500,
                return_pct: 0.2,
                return_7d_pct: 0.2,
                apy_pct: 10,
                excess_vs_tier0_pct: 0.1,
                sharpe: 1.5,
                sortino: 2,
                max_drawdown_pct: -0.5,
                current_drawdown_pct: 0,
                positive_days_pct: 60,
                days_tracked: 10,
                fund_weight_pct: 100,
                positions_count: 0,
                gross_exposure_usd: 0,
                net_exposure_usd: 0,
                open_pnl_usd: 0,
                positions: [],
                positions_truncated: false,
                curve: null,
              },
            ],
            benchmarks: [],
            trial: null,
            gaps: [],
          }),
        );
      }
      if (url.startsWith("/api/v1/portfolios/autopilot")) {
        return Promise.resolve(json({ id: "autopilot", portfolio_id: "autopilot", is_primary: true, spec: null, row: null, state: null, risk_watch: null, ticks: [], rebalances: [] }));
      }
      if (url.includes("/api/v1/analytics")) return Promise.resolve(json({ leaderboard: [], curves: {} }));
      return Promise.resolve(json({ service: "hl-frontend", sha: BASE_SHA, built_at: "" }));
    });
    const user = userEvent.setup();
    render(<App />);
    const card = await screen.findByTestId("home-top-portfolios");
    const link = await within(card).findByRole("link", { name: "Autopilot" });
    await user.click(link);
    expect(await screen.findByTestId("portfolio-detail-modal")).toBeInTheDocument();

    await user.keyboard("{Control>}k{/Control}");
    expect(await screen.findByTestId("command-palette")).toBeInTheDocument();
    expect(screen.queryByTestId("portfolio-detail-modal")).not.toBeInTheDocument();
  });
});
