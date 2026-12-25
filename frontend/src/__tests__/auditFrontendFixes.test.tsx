import { act, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { AiArenaInspector } from "../components/AiArenaInspector";
import { AiArenaWorkspace } from "../components/AiArenaWorkspace";
import { AnalyticsRiskTab } from "../components/AnalyticsRiskTab";
import { CapitalPaybackTab } from "../components/CapitalPaybackTab";
import { LiveArbSpreadModal } from "../components/LiveArbSpreadModal";
import { LivePnlBoard } from "../components/LivePnlBoard";
import { PositionSpreadModal, SPREAD_POLL_MS } from "../components/PositionSpreadModal";
import { ScannerPairModal } from "../components/ScannerPairModal";
import { StrategyDetailModal } from "../components/StrategyDetailModal";
import { LangProvider } from "../i18n";
import type {
  AiArenaParticipant,
  AnalyticsPayload,
  LiveArbSpreadRow,
  OverviewPayload,
  PaybackOpenPositionRow,
  PaybackPayload,
  PortfolioComparePayload,
  PositionSpreadPayload,
  StrategyDetailPayload,
} from "../types";

afterEach(() => {
  vi.restoreAllMocks();
  vi.useRealTimers();
});

describe("auditFrontendFixes", () => {
  it("LivePnlBoard preserves previously loaded data and shows stale badge on transient null refresh", async () => {
    let fail = false;
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
      if (fail) return new Response("boom", { status: 500 });
      if (url.includes("/api/v1/autopilot/attribution")) {
        return new Response(
          JSON.stringify({
            window: "24h",
            master_net_pnl_itd_usd: 420,
            window_pnl_usd: 55,
            sleeves: [{ id: "spot_perp_paper", fund_itd_pnl_usd: 420 }],
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      return new Response(
        JSON.stringify({
          trades: [
            {
              trade_id: "t1",
              strategy_id: "spot_perp_paper",
              symbol: "ETH",
              status: "closed",
              net_pnl_usd: 55,
              funding_pnl_usd: 60,
              fees_usd: 5,
            },
          ],
          total_available: 1,
        }),
        { status: 200, headers: { "Content-Type": "application/json" } },
      );
    });

    const ov = (stamp: string): OverviewPayload =>
      ({
        generated_at_utc: stamp,
        autopilot: {
          starting_capital_usd: 250_000,
          net_equity_usd: 250_420,
          sleeves: [{ name: "spot_perp_paper", allocation_usd: 100_000, actual_weight_pct: 40, target_weight_pct: 40, drift_pct: 0, tick_pnl_usd: 0, category: "Carry" }],
        },
      }) as unknown as OverviewPayload;

    const { rerender } = render(
      <LangProvider>
        <LivePnlBoard data={ov("2026-12-23 12:00 UTC")} proMode />
      </LangProvider>,
    );

    await waitFor(() => expect(screen.getAllByText(/\+\$420/).length).toBeGreaterThan(0));
    expect(screen.queryByTestId("pnl-refresh-stale")).toBeNull();

    fail = true;
    rerender(
      <LangProvider>
        <LivePnlBoard data={ov("2026-12-23 12:01 UTC")} proMode />
      </LangProvider>,
    );

    await waitFor(() => expect(screen.getByTestId("pnl-refresh-stale")).toBeInTheDocument());
    expect(screen.getAllByText(/\+\$420/).length).toBeGreaterThan(0);
  });

  it("AnalyticsRiskTab formats beta/bps via shared Zero-Noise helpers and reacts to overview allocation changes", () => {
    const analytics = {
      generated_at_utc: "2026-12-23 12:00 UTC",
      leaderboard: [],
      curves: {
        metamodel_paper: {
          id: "metamodel_paper",
          name: "MetaModel",
          is_experimental: true,
          dates: ["2026-12-20", "2026-12-21"],
          gross_shares: [1, 1.01],
          net_shares: [1, 1.008],
        },
      },
      market_exposure: {
        BTC: {
          factor_days: 20,
          rows: [{ id: "spot_perp_paper", name: "Spot-Perp", beta: 0.004, r2_pct: 0.5, alpha_ann_pct: 12.3, days: 20, scatter: [] }],
        },
      },
      spot_perp_scanner: {
        hlp_apr_pct: 5.5,
        opportunities: [
          {
            base_symbol: "SOL",
            spot_token: "SOL",
            spot_pair: "SOL/USDC",
            asset_tier: "tier1",
            funding_apr_pct: 12.3,
            net_deposit_apr_pct: 9.1,
            exec_basis_bps: 12.34,
            entry_l2_slip_bps: 3.44,
            eligible: true,
          },
        ],
      },
    } as unknown as AnalyticsPayload;

    const spotPerpScan = {
      hlp_apr_pct: 5.5,
      opportunities: [
        {
          base_symbol: "SOL",
          spot_token: "SOL",
          spot_pair: "SOL/USDC",
          asset_tier: "tier1",
          funding_apr_pct: 12.3,
          net_deposit_apr_pct: 9.1,
          exec_basis_bps: 12.34,
          entry_l2_slip_bps: 3.44,
          eligible: true,
        },
      ],
    };

    const unallocatedOv = { autopilot: { sleeves: [] }, spot_perp_scan: spotPerpScan } as unknown as OverviewPayload;
    const allocatedOv = {
      autopilot: {
        sleeves: [{ name: "metamodel_paper", allocation_usd: 25_000, actual_weight_pct: 10, target_weight_pct: 10 }],
      },
      spot_perp_scan: spotPerpScan,
    } as unknown as OverviewPayload;

    const { rerender, container } = render(
      <LangProvider>
        <AnalyticsRiskTab analytics={analytics} overview={unallocatedOv} />
      </LangProvider>,
    );

    expect(screen.queryByText("0.004")).toBeNull();
    expect(screen.getByText("+12 bps")).toBeInTheDocument();
    expect(screen.getByText("3.4 bps")).toBeInTheDocument();
    expect(container.querySelectorAll('svg path[data-series="metamodel_paper"]').length).toBe(0);

    rerender(
      <LangProvider>
        <AnalyticsRiskTab analytics={analytics} overview={allocatedOv} />
      </LangProvider>,
    );
    expect(screen.getByText("MetaModel")).toBeInTheDocument();
  });

  it("StrategyDetailModal renders — for null drawdown and 0% for micro-noise drawdown", async () => {
    const detail = {
      id: "spot_perp_paper",
      name: "Spot-Perp",
      summary: {
        id: "spot_perp_paper",
        name: "Spot-Perp",
        category: "Carry",
        equity_usd: 100_000,
        max_dd_net_pct: null,
        current_dd_net_pct: 0.004,
        net_returns: { "7d": 0, "30d": 0, ytd: 0, all_time: 0 },
        net_apy: { "7d": 0, "30d": 0, ytd: 0, all_time: 0 },
      },
      mandate: {},
      series: [],
      positions: [],
      updates: [],
    } as unknown as StrategyDetailPayload;

    vi.spyOn(globalThis, "fetch").mockResolvedValue(
      new Response(JSON.stringify(detail), { status: 200, headers: { "Content-Type": "application/json" } }),
    );

    render(
      <LangProvider>
        <StrategyDetailModal strategyId="spot_perp_paper" onClose={() => undefined} />
      </LangProvider>,
    );

    const dialog = await screen.findByRole("dialog");
    expect(within(dialog).queryByText(/−0%/)).toBeNull();
    const kpiValues = Array.from(dialog.querySelectorAll(".dm-kpis .dm-kpi-value")).map((el) => el.textContent);
    expect(kpiValues[4]).toBe("—");
    expect(kpiValues[5]).toBe("0%");
  });

  it("CapitalPaybackTab renders At Par ($0) and grouped L2 Top-5 depth", () => {
    const payback = {
      generated_at_utc: "2026-12-23 12:00 UTC",
      primary_strategy_id: "spot_perp_paper",
      strategies: [
        {
          strategy_id: "spot_perp_paper",
          label_en: "Spot-Perp",
          label_ru: "Spot-Perp",
          status_code: "in_cash_waiting",
          status_en: "In Cash",
          status_ru: "В кэше",
          starting_capital_usd: 100_000,
          current_equity_usd: 100_000,
          breakeven_required_usd: 0,
          profit_above_start_usd: 0,
          net_delta_pct: 0,
          net_carry_per_day_usd: 0,
          net_carry_per_month_usd: 0,
          current_net_apr_pct: 0,
          fees_recovered_pct: 0,
          thin_book_guards_active: true,
          thin_book_guards: {
            max_entry_spread_bps: 12,
            min_entry_top5_depth_usd: 25_000,
            min_entry_depth_order_mult: 3,
            max_entry_oracle_dev_pct: 0.5,
            max_alt_coin_weight_pct: 10,
            max_exit_oracle_collar_pct: 1,
          },
          forecast_30d: [],
          forecast_90d: [],
          note_en: "Waiting for setup",
          note_ru: "Ожидание сигнала",
        },
      ],
      churn_detectors: [
        {
          strategy_id: "spot_perp_paper",
          label_en: "Spot-Perp",
          label_ru: "Spot-Perp",
          verdict: "ok",
          daily_carry_usd: 0,
          daily_fee_burn_usd: 0,
          thin_book_guards_active: true,
          thin_book_guards: {
            max_entry_spread_bps: 12,
            min_entry_top5_depth_usd: 25_000,
            min_entry_depth_order_mult: 3,
            max_entry_oracle_dev_pct: 0.5,
            max_alt_coin_weight_pct: 10,
            max_exit_oracle_collar_pct: 1,
          },
          note_en: "Waiting for setup",
          note_ru: "Ожидание сигнала",
        },
      ],
      open_positions: [],
    } as unknown as PaybackPayload;

    render(
      <LangProvider>
        <CapitalPaybackTab payback={payback} overview={null} />
      </LangProvider>,
    );

    expect(screen.getByText("At Par ($0)")).toBeInTheDocument();
    expect(screen.queryByText(/\$0\.00/)).toBeNull();
    expect(screen.getByText(/L2 Top-5/).textContent).toContain("$25\u202F000");
  });

  it("LiveArbSpreadModal guards missing mark/OI and prefers optional leg_a_* fields", () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValue(
      new Response(JSON.stringify({ points: [], stats: null }), { status: 200, headers: { "Content-Type": "application/json" } }),
    );

    const row = {
      coin: "SOL",
      venue: "gate:bitget",
      venue_label: "Gate.io ↔ Bitget",
      venue_type: "CEX×CEX",
      leg_a_venue: "gate",
      leg_a_label: "Gate.io",
      leg_b_venue: "bitget",
      leg_b_label: "Bitget",
      direction: "Short Gate.io / Long Bitget",
      short_hl: true,
      hl_mark_px: 0,
      leg_a_mark_px: 142.5,
      leg_a_apr_pct: 28.4,
      venue_mark_px: 0,
      favorable_basis_bps: 12.3,
      hl_apr_pct: 1.0,
      venue_apr_pct: -4.2,
      spread_apr_pct: 32.6,
      rt_cost_bps: 8,
      breakeven_hours: 12,
      hl_vol_m: 12.4,
      venue_vol_m: 8.1,
      hl_oi_m: null as unknown as number,
      venue_oi_m: 0,
      hl_oi_missing: true,
      hl_oracle_dev_bps: 15.2,
    } as LiveArbSpreadRow & { leg_a_mark_px: number; leg_a_apr_pct: number };

    render(
      <LangProvider>
        <LiveArbSpreadModal row={row} onClose={() => undefined} />
      </LangProvider>,
    );

    const dialog = screen.getByRole("dialog");
    expect(within(dialog).getByText(/Gate\.io: \$142\.5 \(\+28%\) · Bitget: — \(-4\.2%\)/)).toBeInTheDocument();
    expect(within(dialog).queryByText(/\$—/)).toBeNull();
    expect(within(dialog).getByText(/OI — \/ \$0/)).toBeInTheDocument();
    expect(within(dialog).getByText(/Oracle Δ \+15 bps/)).toBeInTheDocument();
    expect(within(dialog).queryByText(/bps bps/)).toBeNull();
  });

  it("PositionSpreadModal and ScannerPairModal abort superseded polls and ignore stale responses", async () => {
    vi.useFakeTimers();
    const signals: AbortSignal[] = [];
    const resolvers: Array<(r: Response) => void> = [];

    vi.spyOn(globalThis, "fetch").mockImplementation((_url, init) => {
      if (init?.signal) signals.push(init.signal);
      return new Promise<Response>((resolve) => {
        resolvers.push(resolve);
      });
    });

    const deal = {
      strategy_id: "hip3_paper",
      strategy_label_en: "HIP-3",
      strategy_label_ru: "HIP-3",
      symbol: "NATGAS",
      direction: "Short a / Long b",
      notional_usd: 1000,
      hours_held: 10,
      entry_plus_exit_cost_usd: 1,
      earned_carry_usd: 2,
      basis_mtm_usd: 0,
      net_pnl_usd: 1,
      payback_pct: 100,
      carry_per_day_usd: 0,
      live_apr_pct: 0,
      eta_breakeven_hours: 0,
      status_code: "paid_back",
      status_en: "Paid back",
      status_ru: "Окупилась",
    } as PaybackOpenPositionRow;

    const { unmount } = render(
      <LangProvider>
        <PositionSpreadModal deal={deal} onClose={() => undefined} />
      </LangProvider>,
    );

    expect(signals.length).toBe(1);
    await act(async () => {
      vi.advanceTimersByTime(SPREAD_POLL_MS);
    });
    expect(signals.length).toBe(2);
    expect(signals[0].aborted).toBe(true);
    expect(signals[1].aborted).toBe(false);

    const makeSpread = (bps: number): PositionSpreadPayload => ({
      strategy_id: "hip3_paper",
      symbol: "NATGAS",
      kind: "same_asset",
      direction: "Short a / Long b",
      opened_ms: 1,
      observed_at_ms: 2,
      interval: "1h",
      legs: [],
      points: [],
      entry_spread_bps: 10,
      current_spread_bps: bps,
      spread_change_bps: bps - 10,
      entry_z: null,
      sources: [],
      warnings: [],
    });

    await act(async () => {
      resolvers[1](new Response(JSON.stringify(makeSpread(22)), { status: 200 }));
      resolvers[0](new Response(JSON.stringify(makeSpread(99)), { status: 200 }));
      await Promise.resolve();
      await Promise.resolve();
    });
    expect(screen.getByText("+22")).toBeInTheDocument();
    expect(screen.queryByText("+99")).toBeNull();
    unmount();

    signals.length = 0;
    render(
      <LangProvider>
        <ScannerPairModal kind="hip3" base="AAPL" onClose={() => undefined} />
      </LangProvider>,
    );
    expect(signals.length).toBe(1);
    await act(async () => {
      vi.advanceTimersByTime(SPREAD_POLL_MS);
    });
    expect(signals.length).toBe(2);
    expect(signals[0].aborted).toBe(true);
  });

  it("AiArenaWorkspace filters non-finite curve points and AiArenaInspector renders — for null latency", async () => {
    const payload: PortfolioComparePayload = {
      generated_at_utc: "2026-12-23 12:00:00 UTC",
      stale_after_hours: 2,
      summary: { portfolios: 1, running: 1, open_positions: 0, best_id: "pf_a" },
      portfolios: [
        {
          id: "pf_a",
          name: "Arm A",
          runner: "virtual",
          allocator: "ai_decision",
          status: "running",
          return_pct: 1.2,
          apy_pct: 12,
          curve: { dates: ["2026-12-20", "2026-12-21", "2026-12-22"], return_pct: [0, Number.NaN, 1.2] },
        } as unknown as PortfolioComparePayload["portfolios"][number],
      ],
      benchmarks: [],
      trial: null,
      gaps: [],
      ai_arena: {
        cohort: "ai_arena",
        status: "collecting",
        days: 2,
        review_days: 30,
        baseline_arm: "A",
        leader_id: "a",
        total_api_cost_usd: 0.1,
        episodes_recorded: 1,
        participants: [
          {
            id: "a",
            row_id: "pf_a",
            arm: "A",
            strategy_kind: "solo",
            allocator: "ai_decision",
            model_id: "m1",
            model_label: "Model 1",
            status: "running",
            return_pct: 1.2,
            apy_pct: 12,
            decisions_count: 1,
            safety_violations: 0,
            latest_decision: {
              generated_at_ms: Date.parse("2026-12-23T12:00:00Z"),
              action: "HOLD",
              confidence: 0.7,
              rationale_summary: "ok",
              expected_net_gain_bps_7d: 5,
              estimated_rebalance_cost_bps: 2,
              total_tokens: 100,
              total_latency_ms: null,
              total_cost_usd: 0.01,
              fallback_reason: null,
              risk_flags: [],
              target_weights: {},
              stages: [
                {
                  stage: "propose",
                  provider: "p",
                  model: "m1",
                  action: "HOLD",
                  valid_constraints: true,
                  fallback_reason: null,
                  tool_calls_count: 0,
                  input_tokens: 50,
                  output_tokens: 50,
                  latency_ms: undefined,
                  estimated_cost_usd: 0.01,
                  rationale_summary: "",
                  target_weights: {},
                  tool_calls: [{ name: "simulate_allocation", arguments: {}, result_summary: {}, precomputed: true }],
                },
              ],
            },
          } as unknown as AiArenaParticipant,
        ],
      },
    };

    vi.spyOn(globalThis, "fetch").mockResolvedValue(
      new Response(JSON.stringify(payload), { status: 200, headers: { "Content-Type": "application/json" } }),
    );

    render(
      <LangProvider>
        <AiArenaWorkspace />
      </LangProvider>,
    );

    await waitFor(() => expect(screen.getByTestId("ai-arena-workspace")).toBeInTheDocument());
    expect(screen.queryByText(/0s/)).toBeNull();

    const p = payload.ai_arena!.participants[0];
    render(
      <LangProvider>
        <AiArenaInspector participant={p} />
      </LangProvider>,
    );
    expect(screen.getAllByText(/100 · —/).length).toBeGreaterThanOrEqual(1);
    expect(screen.queryByText(/100 · 0s/)).toBeNull();
    // A figure the client computed is not shown as a call of the model.
    expect(screen.getAllByText(/precomputed, not called by the model|посчитано заранее, модель не вызывала/).length).toBeGreaterThanOrEqual(1);
  });
});
