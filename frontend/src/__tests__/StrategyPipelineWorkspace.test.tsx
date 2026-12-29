import { fireEvent, render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { StrategyPipelineWorkspace } from "../components/StrategyPipelineWorkspace";
import { LangProvider } from "../i18n";
import { pathToRoute, routeToPath } from "../routes";
import type { ForwardPaperCandidate, OverviewPayload, PromotedAlphaPoolSummary } from "../types";

function makePoolSummary(overrides: Partial<PromotedAlphaPoolSummary> = {}): PromotedAlphaPoolSummary {
  return {
    schema: "hl_promoted_alpha_pool_summary_v1",
    source: "live_pool_summary",
    updated_at_utc: "2026-12-10T16:12:01Z",
    last_replenished_date_utc: "2026-12-10",
    registry_updated_at_utc: "2026-12-10T15:29:47Z",
    total_models: 3,
    active_models: 2,
    capital_eligible_models: 2,
    shadow_isolated_from_capital: false,
    quarantined_models: 1,
    retired_models: 0,
    tier_counts: { shadow: 2, sandbox: 0, core: 0 },
    internal_netting_pct: 47.38,
    integrity_errors: [],
    sleeve_equity_usd: 49685.95,
    sleeve_total_return_pct: -0.6281,
    graduation: {
      stage: "shadow",
      stage_code: 0,
      cap_weight: 0,
      cap_weight_pct: 0,
      autopilot_actual_weight_pct: 0,
      autopilot_target_weight_pct: 0,
      active_models: 2,
      sandbox_or_core_active_models: 0,
      core_active_models: 0,
      quarantined_models: 1,
      sleeve_live_hours: 17,
      sleeve_sharpe: null,
      trailing_dd_pct: 1.2287,
      net_btc_beta: 0.0007,
      equity_usd: 49685.95,
      starting_capital_usd: 50000,
      positions_count: 20,
      next_stage: "sandbox",
      next_stage_cap_weight_pct: 6,
      progress_pct: 35.4,
      blocking_reasons: [
        "sandbox_models:0<2",
        "equity_not_above_start",
        "live_hours:17.0h<48h",
        "clean_obs:17<36",
        "sharpe_unavailable",
      ],
      sandbox_thresholds: {
        cap_weight_pct: 6,
        min_active_models: 3,
        min_models: 2,
        min_hours: 48,
        min_sharpe: 0.5,
        max_dd_pct: 4,
        max_abs_btc_beta: 0.2,
      },
      core_thresholds: {
        cap_weight_pct: 15,
        min_active_models: 3,
        min_models: 3,
        min_hours: 168,
        min_sharpe: 1,
        max_dd_pct: 3.5,
        max_abs_btc_beta: 0.15,
      },
    },
    models: [
      {
        public_id: "hl_3c17009a",
        name: "persistent_crowding_carry_v5",
        direction: "funding_shock",
        registry_tier: "shadow",
        effective_tier: "shadow",
        stage_verified: "forward_1d_passed",
        promoted_at_utc: "2026-12-09T20:57:00Z",
        code_sha256: "11da83f046ae",
        status: "active",
        quarantined: false,
        quarantine_reason: null,
        active_signal: true,
        ensemble_share: 0.5,
        live_hours: 18,
        live_total_return_pct: 1.065,
        live_max_dd_pct: -0.5935,
        live_sharpe: null,
        live_btc_corr: 0.04,
        t0_stressed_sharpe: 2.736,
        t0_lag1h_sharpe: 2.6271,
        oou_stressed_sharpe: 3.1988,
        novelty_deg: 71.6,
      },
      {
        public_id: "hl_dad9f373",
        name: "resmom_trend_pullback_v3",
        direction: "residual_momentum",
        registry_tier: "shadow",
        effective_tier: "shadow",
        stage_verified: "forward_7d_passed",
        promoted_at_utc: "2026-12-10T02:32:50Z",
        code_sha256: "002b9bc98e3d",
        status: "active",
        quarantined: false,
        quarantine_reason: null,
        active_signal: true,
        ensemble_share: 0.5,
        live_hours: 4,
        live_total_return_pct: 0.24,
        live_max_dd_pct: -0.18,
        live_sharpe: null,
        live_btc_corr: -0.02,
        t0_stressed_sharpe: 2.14,
        t0_lag1h_sharpe: 2.5,
        oou_stressed_sharpe: 3.97,
        novelty_deg: 65.9,
      },
      {
        public_id: "hl_bad00001",
        name: "broken_drift_model_v1",
        direction: "xs_reversal",
        registry_tier: "shadow",
        effective_tier: "shadow",
        stage_verified: "forward_1d_passed",
        promoted_at_utc: "2026-12-08T10:00:00Z",
        code_sha256: "deadbeef1234",
        status: "quarantined",
        quarantined: true,
        quarantine_reason: "live_max_dd_breach(-6.4%)",
        active_signal: false,
        ensemble_share: 0,
        live_hours: 76,
        live_total_return_pct: -5.8,
        live_max_dd_pct: -6.4,
        live_sharpe: -0.8,
        live_btc_corr: 0.31,
        t0_stressed_sharpe: 1.5,
        t0_lag1h_sharpe: 1.4,
        oou_stressed_sharpe: 1.8,
        novelty_deg: 51.2,
      },
    ],
    ...overrides,
  };
}

function makeOverview(pool: PromotedAlphaPoolSummary | null = makePoolSummary()): OverviewPayload {
  return {
    generated_at_utc: "2026-12-10T16:12:30Z",
    promoted_alpha_pool_summary: pool,
  } as unknown as OverviewPayload;
}

describe("StrategyPipelineWorkspace", () => {
  it("maps /strategies/pipeline and /pipeline routes cleanly", () => {
    expect(routeToPath({ workspace: "pipeline" })).toBe("/strategies/pipeline");
    expect(pathToRoute("/strategies/pipeline")).toEqual({ workspace: "pipeline" });
    expect(pathToRoute("/pipeline")).toEqual({ workspace: "pipeline" });
    expect(pathToRoute("/lab/pipeline")).toEqual({ workspace: "pipeline" });
    expect(routeToPath({ workspace: "pipeline", sub: "oos" })).toBe("/strategies/pipeline/oos");
    expect(pathToRoute("/strategies/pipeline/oos/")).toEqual({ workspace: "pipeline", sub: "oos" });
  });

  it("renders calm 3-metric summary by default and reveals stage thresholds on click", async () => {
    window.localStorage.setItem("hl_desk_lang", "en");
    const user = userEvent.setup();
    const onNavigate = vi.fn();

    render(
      <LangProvider>
        <StrategyPipelineWorkspace data={makeOverview()} proMode={false} onNavigate={onNavigate} />
      </LangProvider>,
    );

    const root = screen.getByTestId("strategy-pipeline-workspace");
    expect(within(root).getByTestId("pipeline-stage-pill")).toHaveTextContent("Shadow (0%)");

    // Zero-noise formatting: exact U+202F narrow no-break space ($49\u202F686), no pennies, 35% progress
    const metrics = within(root).getByTestId("pipeline-hero-metrics");
    expect(metrics.textContent).toContain("$49\u202F686");
    expect(metrics).toHaveTextContent("-0.63%");
    expect(metrics).toHaveTextContent("35%");
    expect(metrics).toHaveTextContent("17h / 48h");

    // Details panels are closed by default to avoid clutter
    expect(screen.queryByTestId("pipeline-stage-inspector")).not.toBeInTheDocument();
    expect(screen.queryByTestId("pipeline-readiness-checklist")).not.toBeInTheDocument();
    expect(screen.queryByTestId("pipeline-model-modal")).not.toBeInTheDocument();
    expect(screen.queryByTestId("pipeline-schematic")).not.toBeInTheDocument();
    expect(screen.queryByTestId("pipeline-daily-stats")).not.toBeInTheDocument();
    await user.click(screen.getByTestId("pipeline-toggle-stages"));

    // All 7 main stages + safety shield row exist
    for (const id of [
      "discovery",
      "t0_novelty",
      "oos_ladder",
      "ci_airlock",
      "shadow",
      "sandbox",
      "core",
      "safety",
    ]) {
      expect(screen.getByTestId(`pipeline-stage-${id}`)).toBeInTheDocument();
    }

    // Clicking OOS Hold stage opens inspector, and clicking exact thresholds reveals checkpoints
    await user.click(screen.getByTestId("pipeline-stage-oos_ladder"));
    const inspector = screen.getByTestId("pipeline-stage-inspector");
    expect(inspector).toHaveTextContent("Real-Time OOS Hold");
    await user.click(screen.getByTestId("pipeline-stage-tech-toggle"));
    expect(inspector).toHaveTextContent("Checkpoint 1d (Fail-Closed)");
    expect(inspector).toHaveTextContent("Checkpoint 7d (144h OOS)");

    // Clicking Safety Shield switches inspector to auto-quarantine triggers
    await user.click(screen.getByTestId("pipeline-stage-safety"));
    expect(screen.getByTestId("pipeline-stage-inspector")).toHaveTextContent(
      "Auto-Quarantine & Demotion Loop",
    );
    await user.click(screen.getByTestId("pipeline-stage-tech-toggle"));
    expect(screen.getByTestId("pipeline-stage-inspector")).toHaveTextContent("Live Max DD ≥ 6%");

    // Navigation button triggers callback cleanly
    await user.click(screen.getByRole("button", { name: /Open R&D Pool Table/i }));
    expect(onNavigate).toHaveBeenCalledWith("lab", "lab");
  });

  it("reveals readiness checklist and model passport on click with PRO metadata and filters", async () => {
    window.localStorage.setItem("hl_desk_lang", "en");
    const user = userEvent.setup();

    render(
      <LangProvider>
        <StrategyPipelineWorkspace data={makeOverview()} proMode={true} />
      </LangProvider>,
    );

    // Opening readiness disclosure exposes PRO blocker codes
    await user.click(screen.getByTestId("pipeline-toggle-readiness"));
    const checklist = screen.getByTestId("pipeline-readiness-checklist");
    expect(checklist).toHaveTextContent("sandbox_models:0<2");
    expect(checklist).toHaveTextContent("equity_not_above_start");

    // Clicking a specific model opens its passport with SHA & quarantine alert
    await user.click(screen.getByTestId("pipeline-model-row-hl_bad00001"));
    const passport = screen.getByTestId("pipeline-model-modal");
    expect(passport).toHaveTextContent("broken_drift_model_v1");
    expect(passport).toHaveTextContent("live_max_dd_breach(-6.4%)");
    expect(passport).toHaveTextContent("deadbeef1234");

    await user.keyboard("{Escape}");
    expect(screen.queryByTestId("pipeline-model-modal")).not.toBeInTheDocument();

    // Filtering by Quarantine shows only the quarantined strategy
    const roster = screen.getByTestId("pipeline-model-roster");
    await user.click(within(roster).getByRole("button", { name: /Quarantine/i }));
    expect(screen.getByTestId("pipeline-model-row-hl_bad00001")).toBeInTheDocument();
    expect(screen.queryByTestId("pipeline-model-row-hl_3c17009a")).not.toBeInTheDocument();

    // Filtering back to All + search narrows to funding shock strategy
    await user.click(within(roster).getByRole("button", { name: /^All\s*3$/i }));
    const search = screen.getByRole("searchbox", { name: /Filter models/i });
    await user.type(search, "crowding");
    expect(screen.getByTestId("pipeline-model-row-hl_3c17009a")).toBeInTheDocument();
    expect(screen.queryByTestId("pipeline-model-row-hl_dad9f373")).not.toBeInTheDocument();
  });

  it("renders cleanly in Russian and handles null/empty pool telemetry without crashing", async () => {
    window.localStorage.setItem("hl_desk_lang", "ru");
    const user = userEvent.setup();

    render(
      <LangProvider>
        <StrategyPipelineWorkspace data={makeOverview(null)} proMode={false} />
      </LangProvider>,
    );

    expect(screen.getByRole("heading", { name: /Конвейер стратегий/i })).toBeInTheDocument();
    expect(screen.getByText(/В реестре пока нет промоутированных моделей/i)).toBeInTheDocument();

    await user.click(screen.getByTestId("pipeline-toggle-readiness"));
    expect(screen.getByText(/3-ступенчатая защита капитала/i)).toBeInTheDocument();
  });
});

it("separates fund policy, stage cap, retirement and actual admission checks", async () => {
  window.localStorage.setItem("hl_desk_lang", "en");
  const user = userEvent.setup();
  const summary = makePoolSummary({ fund_policy_blocked: true, retired_models: 1, total_models: 4 });
  summary.models.push({ ...summary.models[0], public_id: "retired_one", status: "retired", active_signal: false });
  Object.assign(summary.graduation!, {
    progress_pct: 99, sleeve_live_hours: 100, trailing_dd_pct: null, net_btc_beta: null,
    max_single_model_share: 0.25, max_model_share: 0.3333, obs_count: 55, gate_results: {
      integrity: true, clean_obs: true, positions: true, live_hours: true, active_models: false,
      tier_models: false, concentration: false, equity: false, sharpe: false, drawdown: false, btc_beta: false,
    },
  });
  render(<LangProvider><StrategyPipelineWorkspace data={makeOverview(summary)} proMode /></LangProvider>);
  const metrics = screen.getByTestId("pipeline-hero-metrics");
  expect(metrics).toHaveTextContent("Risk policy excludes this pool");
  expect(metrics).toHaveTextContent("36%");
  await user.click(screen.getByTestId("pipeline-toggle-readiness"));
  const list = screen.getByTestId("pipeline-readiness-checklist");
  expect(list.querySelectorAll(".pipe-ready-pass")).toHaveLength(4);
  expect(list).toHaveTextContent("Largest model share");
  const roster = screen.getByTestId("pipeline-model-roster");
  await user.click(within(roster).getByRole("button", { name: /Retired/ }));
  const rosterRows = within(roster).getAllByRole("row");
  expect(rosterRows).toHaveLength(2);
  expect(screen.getByTestId("pipeline-model-row-retired_one")).toHaveTextContent("Retired");
});

it("keeps a passed first-day risk check distinct from positive performance", async () => {
  window.localStorage.setItem("hl_desk_lang", "en");
  const summary = makePoolSummary();
  summary.models[0].forward_1d_return_pct = -1.25;
  summary.models[1].forward_1d_return_pct = null;
  summary.models[2].forward_1d_return_pct = 0.5; // Inactive, excluded from the denominator.
  render(<LangProvider><StrategyPipelineWorkspace data={makeOverview(summary)} proMode /></LangProvider>);
  expect(screen.getByTestId("pipeline-forward-outcomes")).toHaveTextContent("1 of 1");
  await userEvent.setup().click(screen.getByTestId("pipeline-model-row-hl_3c17009a"));
  expect(screen.getByTestId("pipeline-model-modal")).toHaveTextContent("First day -1.3%");
});

it("shows the fund contribution, research-to-live calibration and evidence thresholds", async () => {
  window.localStorage.setItem("hl_desk_lang", "en");
  const user = userEvent.setup();
  const base = makePoolSummary();
  const summary = makePoolSummary({
    calibration: {
      min_live_hours: 24,
      models: 16,
      mean_live_return_pct: -1.0,
      positive_live_models: 6,
      median_live_hours: 77,
      corr_oou_sharpe_vs_live: -0.28,
      corr_t0_sharpe_vs_live: -0.39,
      corr_forward_1d_vs_live: 0.1,
      research_predicts_live: false,
    },
    evidence_thresholds: {
      sandbox_min_hours: 168,
      sandbox_min_tstat: 1,
      core_min_hours: 336,
      core_min_tstat: 2.878,
      max_direction_share: 0.3,
    },
    fund_contribution: { actual_weight_pct: 0, target_weight_pct: 0, cum_pnl_usd: 0, policy_blocked: true },
    graduation: {
      ...base.graduation!,
      sleeve_tstat: 0.21,
      gate_results: { live_hours: false, evidence: false, integrity: true },
      blocking_reasons: ["live_hours:17.0h<168h", "tstat:0.21<1.50"],
      sandbox_thresholds: { ...base.graduation!.sandbox_thresholds!, min_hours: 168, min_tstat: 1.5 },
    },
  });
  render(<LangProvider><StrategyPipelineWorkspace data={makeOverview(summary)} proMode /></LangProvider>);

  expect(screen.getByTestId("pipeline-fund-contribution")).toHaveTextContent("$0");
  const calibration = screen.getByTestId("pipeline-calibration");
  expect(calibration).toHaveTextContent("16 models");
  expect(calibration).toHaveTextContent("6 of 16");
  expect(calibration).toHaveTextContent("ρ -0.28");
  expect(calibration).toHaveTextContent("do not predict live results");

  await user.click(screen.getByTestId("pipeline-toggle-readiness"));
  const checklist = screen.getByTestId("pipeline-readiness-checklist");
  expect(checklist).toHaveTextContent("Evidence of profit (t-statistic)");
  expect(checklist).toHaveTextContent("0.21");
  expect(checklist).toHaveTextContent("≥1.5");
  expect(checklist).toHaveTextContent("168h");
});

it("displays Pinned badge, curated direction labels, and 540d OOU stage verification", async () => {
  const user = userEvent.setup();
  const curated = makePoolSummary({
    active_models: 1,
    total_models: 1,
    models: [
      {
        public_id: "hl_curated_whale_ats_v1",
        name: "whale_ats_migration_72h_336h_v1",
        direction: "whale_ats_flow",
        pinned: true,
        registry_tier: "shadow",
        effective_tier: "shadow",
        stage_verified: "multi_era_540d_oou_passed",
        status: "active",
        quarantined: false,
        active_signal: true,
        ensemble_share: 0.25,
        live_hours: 12,
        live_total_return_pct: 0.42,
        live_max_dd_pct: -0.15,
      },
    ],
  });
  render(<LangProvider><StrategyPipelineWorkspace data={makeOverview(curated)} proMode /></LangProvider>);

  const row = screen.getByTestId("pipeline-model-row-hl_curated_whale_ats_v1");
  expect(row).toHaveTextContent("Pinned");
  expect(row).toHaveTextContent("Whale Trade Size (ATS)");

  await user.click(row);
  const passport = screen.getByTestId("pipeline-model-modal");
  expect(passport).toHaveTextContent("Pinned");
  expect(passport).toHaveTextContent("540d OOU ✓");
});

it("displays 833d HL+OOU curated direction labels for range expansion, low kurtosis, and funding carry/vol", async () => {
  const user = userEvent.setup();
  const curated = makePoolSummary({
    active_models: 3,
    total_models: 3,
    models: [
      {
        public_id: "hl_curated_range_expand_v1",
        name: "range_expansion_breakout_72h_504h_v1",
        direction: "range_expansion",
        pinned: true,
        registry_tier: "shadow",
        effective_tier: "shadow",
        stage_verified: "multi_era_833d_hl_oou_passed",
        status: "active",
        quarantined: false,
        active_signal: true,
        ensemble_share: 0.14,
        live_hours: 12,
        live_total_return_pct: 0.55,
        live_max_dd_pct: -0.1,
      },
      {
        public_id: "hl_curated_low_kurtosis_v1",
        name: "low_tail_kurtosis_quality_504h_v1",
        direction: "low_tail_kurtosis",
        pinned: true,
        registry_tier: "shadow",
        effective_tier: "shadow",
        stage_verified: "multi_era_833d_hl_oou_passed",
        status: "active",
        quarantined: false,
        active_signal: true,
        ensemble_share: 0.14,
        live_hours: 12,
        live_total_return_pct: 0.38,
        live_max_dd_pct: -0.1,
      },
      {
        public_id: "hl_curated_carry_vol_v1",
        name: "funding_carry_to_vol_168h_336h_v1",
        direction: "funding_carry_vol",
        pinned: true,
        registry_tier: "shadow",
        effective_tier: "shadow",
        stage_verified: "multi_era_833d_hl_oou_passed",
        status: "active",
        quarantined: false,
        active_signal: true,
        ensemble_share: 0.14,
        live_hours: 12,
        live_total_return_pct: 0.31,
        live_max_dd_pct: -0.1,
      },
    ],
  });
  render(<LangProvider><StrategyPipelineWorkspace data={makeOverview(curated)} proMode /></LangProvider>);

  const rowRange = screen.getByTestId("pipeline-model-row-hl_curated_range_expand_v1");
  expect(rowRange).toHaveTextContent("Range Expansion (3d/21d)");
  expect(screen.getByTestId("pipeline-model-row-hl_curated_low_kurtosis_v1")).toHaveTextContent("Low Tail Kurtosis (21d)");
  expect(screen.getByTestId("pipeline-model-row-hl_curated_carry_vol_v1")).toHaveTextContent("Funding Carry / Vol (7d)");

  await user.click(rowRange);
  expect(screen.getByTestId("pipeline-model-modal")).toHaveTextContent("833d HL+OOU ✓");
});

it("renders 50-alpha orthogonal family direction labels cleanly in EN", () => {
  const pool50 = makePoolSummary({
    total_models: 50,
    active_models: 50,
    capital_eligible_models: 50,
    models: [
      {
        public_id: "hl_cur50_wick_sell_168h_v1",
        name: "wick_rejection_pressure_168h_v1",
        direction: "candle_micro",
        pinned: true,
        registry_tier: "shadow",
        effective_tier: "shadow",
        stage_verified: "multi_era_833d_hl_oou_passed",
        status: "active",
        quarantined: false,
        active_signal: true,
        ensemble_share: 0.02,
        live_hours: 12,
        live_total_return_pct: 0.42,
        live_max_dd_pct: -0.1,
      },
      {
        public_id: "hl_cur50_amihud_vn_504h_v1",
        name: "vol_neutral_amihud_illiquidity_504h_v1",
        direction: "liquidity_micro",
        pinned: true,
        registry_tier: "shadow",
        effective_tier: "shadow",
        stage_verified: "multi_era_833d_hl_oou_passed",
        status: "active",
        quarantined: false,
        active_signal: true,
        ensemble_share: 0.02,
        live_hours: 12,
        live_total_return_pct: 0.35,
        live_max_dd_pct: -0.1,
      },
      {
        public_id: "hl_cur50_ve_hype_ondo_v1",
        name: "pair_vol_expand_hype_ondo_72h_336h_v1",
        direction: "pair_vol_defi",
        pinned: true,
        registry_tier: "shadow",
        effective_tier: "shadow",
        stage_verified: "multi_era_833d_hl_oou_passed",
        status: "active",
        quarantined: false,
        active_signal: true,
        ensemble_share: 0.02,
        live_hours: 12,
        live_total_return_pct: 0.61,
        live_max_dd_pct: -0.1,
      },
    ],
  });
  render(<LangProvider><StrategyPipelineWorkspace data={makeOverview(pool50)} proMode /></LangProvider>);
  expect(screen.getByTestId("pipeline-model-row-hl_cur50_wick_sell_168h_v1")).toHaveTextContent("Wick Rejection Flow");
  expect(screen.getByTestId("pipeline-model-row-hl_cur50_amihud_vn_504h_v1")).toHaveTextContent("Vol-Neutral Amihud");
  expect(screen.getByTestId("pipeline-model-row-hl_cur50_ve_hype_ondo_v1")).toHaveTextContent("Pair Vol Expand (DeFi)");
});

it("renders calm pending-tick notice for registry_pending_tick and red alert for real integrity errors", () => {
  const pendingPool = makePoolSummary({
    integrity_errors: ["registry_pending_tick"],
    policy: { max_active_models: 50 },
    registry_active_models: 3,
    capital_eligible_models: 1,
  });
  const { rerender } = render(
    <LangProvider><StrategyPipelineWorkspace data={makeOverview(pendingPool)} proMode={false} /></LangProvider>,
  );
  fireEvent.click(screen.getByTestId("pipeline-toggle-stages"));
  expect(screen.getByText(/Active in registry 3 \/ 3 · With signal 2 · In ensemble 1/)).toBeTruthy();
  expect(screen.getByTestId("pipeline-pending-tick-notice")).toHaveTextContent("registry_pending_tick");
  expect(screen.queryByTestId("pipeline-integrity-alert")).toBeNull();
  expect(screen.getByTestId("pipeline-stage-ci_airlock")).toHaveTextContent("Pending tick");

  const brokenPool = makePoolSummary({ integrity_errors: ["sha256_mismatch", "registry_pending_tick"] });
  rerender(
    <LangProvider><StrategyPipelineWorkspace data={makeOverview(brokenPool)} proMode={false} /></LangProvider>,
  );
  expect(screen.getByTestId("pipeline-integrity-alert")).toHaveTextContent("Admission suspended");
  expect(screen.queryByTestId("pipeline-pending-tick-notice")).toBeNull();
});

it("aggregates daily pipeline cohort statistics and filters the roster on day click", async () => {
  const user = userEvent.setup();
  const cohortPool = makePoolSummary({
    total_models: 4,
    active_models: 3,
    retired_models: 1,
    models: [
      {
        public_id: "hl_d18_shadow",
        name: "day18_shadow_alpha",
        direction: "funding_carry_vol",
        pinned: true,
        registry_tier: "shadow",
        effective_tier: "shadow",
        stage_verified: "multi_era_833d_hl_oou_passed",
        promoted_at_utc: "2026-12-18T16:10:00Z",
        status: "active",
        quarantined: false,
        active_signal: true,
        ensemble_share: 0.5,
        live_hours: 1,
        live_total_return_pct: 0.2,
        live_max_dd_pct: -0.1,
      },
      {
        public_id: "hl_d18_sandbox",
        name: "day18_sandbox_alpha",
        direction: "range_expansion",
        pinned: true,
        registry_tier: "sandbox",
        effective_tier: "sandbox",
        stage_verified: "multi_era_833d_hl_oou_passed",
        promoted_at_utc: "2026-12-18T15:40:00Z",
        status: "active",
        quarantined: false,
        active_signal: true,
        ensemble_share: 0.5,
        live_hours: 180,
        live_total_return_pct: 1.4,
        live_max_dd_pct: -0.3,
      },
      {
        public_id: "hl_d10_retired",
        name: "day10_retired_alpha",
        direction: "xs_reversal",
        registry_tier: "shadow",
        effective_tier: "shadow",
        stage_verified: "forward_7d_passed",
        promoted_at_utc: "2026-12-10T08:39:20Z",
        status: "retired",
        quarantined: false,
        active_signal: false,
        ensemble_share: 0,
        live_hours: 0,
        live_total_return_pct: 0,
        live_max_dd_pct: 0,
      },
      {
        public_id: "hl_d10_quar",
        name: "day10_quarantined_alpha",
        direction: "funding_shock",
        registry_tier: "shadow",
        effective_tier: "shadow",
        stage_verified: "forward_1d_passed",
        promoted_at_utc: "2026-12-10T10:00:00Z",
        status: "quarantined",
        quarantined: true,
        active_signal: false,
        ensemble_share: 0,
        live_hours: 80,
        live_total_return_pct: -3.2,
        live_max_dd_pct: -4.1,
      },
    ],
  });

  render(<LangProvider><StrategyPipelineWorkspace data={makeOverview(cohortPool)} proMode={false} /></LangProvider>);

  await user.click(screen.getByTestId("pipeline-toggle-daily"));
  const table = screen.getByTestId("pipeline-daily-stats");
  expect(table).toHaveTextContent("Daily Pipeline Statistics");

  const row18 = screen.getByTestId("pipeline-daily-row-2026-12-18");
  expect(row18).toHaveTextContent("2026-12-18");
  expect(row18).toHaveTextContent("1 / 0");
  expect(row18).toHaveTextContent("100%");

  const row10 = screen.getByTestId("pipeline-daily-row-2026-12-10");
  expect(row10).toHaveTextContent("2026-12-10");
  expect(row10).toHaveTextContent("0%");

  const totalRow = screen.getByTestId("pipeline-daily-row-total");
  expect(totalRow).toHaveTextContent("Total (2d)");
  expect(totalRow).toHaveTextContent("50%");

  // Click 2026-12-18 row -> filters roster down to 2 models from that day
  await user.click(row18);
  expect(screen.getByTestId("pipeline-model-row-hl_d18_shadow")).toBeInTheDocument();
  expect(screen.queryByTestId("pipeline-model-row-hl_d10_retired")).toBeNull();

  // Clear date filter -> restores all 4 models
  await user.click(screen.getByTestId("pipeline-daily-clear-date"));
  expect(screen.getByTestId("pipeline-model-row-hl_d10_retired")).toBeInTheDocument();
});

it("renders human-readable RU/EN labels for Helium 65 direction tags", async () => {
  const { directionLabel } = await import("../pipelineModelLabels");
  expect(directionLabel("ret_leads_ats_ex_sj", "en")).toBe("XS Lead + ATS (No Jump)");
  expect(directionLabel("ret_leads_ats_ex_sj", "ru")).toBe("Кросс-секц. лидеры + ATS");
  expect(directionLabel("butterfly_vol", "en")).toBe("Butterfly Vol Spread");
  expect(directionLabel("fv_pair_flow_ntl_mom", "ru")).toBe("Пара: импульс оборота");
  expect(directionLabel("idio2f_fip_path_smoothness", "en")).toBe("XS 2F Idio Path Smooth");
  expect(directionLabel("w2_pair_m1_gk_rs_vol_ts", "ru")).toBe("Пара: вол. GK/RS");
  expect(directionLabel("w2_bask_l1_vs_defi", "en")).toBe("Basket L1 vs DeFi");
});

it("sorts pipeline models by columns, keeps nulls last, and toggles direction", async () => {
  window.localStorage.setItem("hl_desk_lang", "en");
  const user = userEvent.setup();
  const base = makePoolSummary();
  const pool = makePoolSummary({
    models: [
      { ...base.models[0], live_hours: 18, live_total_return_pct: 1.07, live_tstat: 0.4 },
      { ...base.models[1], live_hours: 0, live_total_return_pct: 5.0, live_tstat: null },
      { ...base.models[2], live_hours: 76, live_total_return_pct: -5.8, live_tstat: -1.4 },
    ],
  });

  render(<LangProvider><StrategyPipelineWorkspace data={makeOverview(pool)} proMode={false} /></LangProvider>);

  const roster = screen.getByTestId("pipeline-model-roster");
  const rowIds = () =>
    Array.from(roster.querySelectorAll("tbody tr[data-testid^='pipeline-model-row-']")).map((tr) =>
      tr.getAttribute("data-testid"),
    );

  // Return desc by default -> +1.07%, -5.8%, then 0h model (null live return) at the bottom
  const returnTh = within(roster).getByRole("columnheader", { name: /Return/i });
  expect(screen.queryByTestId("pipeline-reset-filters")).not.toBeInTheDocument();
  expect(returnTh).toHaveAttribute("aria-sort", "descending");
  expect(rowIds()).toEqual([
    "pipeline-model-row-hl_3c17009a",
    "pipeline-model-row-hl_bad00001",
    "pipeline-model-row-hl_dad9f373",
  ]);

  // Toggle Return asc -> -5.8%, +1.07%, null still last
  await user.click(within(returnTh).getByRole("button"));
  expect(returnTh).toHaveAttribute("aria-sort", "ascending");
  expect(rowIds()).toEqual([
    "pipeline-model-row-hl_bad00001",
    "pipeline-model-row-hl_3c17009a",
    "pipeline-model-row-hl_dad9f373",
  ]);

  // Sort by Evidence (t) desc -> 0.4, -1.4, null last
  const tstatTh = within(roster).getByRole("columnheader", { name: /Evidence \(t\)/i });
  await user.click(within(tstatTh).getByRole("button"));
  expect(tstatTh).toHaveAttribute("aria-sort", "descending");
  expect(rowIds()).toEqual([
    "pipeline-model-row-hl_3c17009a",
    "pipeline-model-row-hl_bad00001",
    "pipeline-model-row-hl_dad9f373",
  ]);

  // Sort by Model name asc (default for text columns)
  const nameTh = within(roster).getByRole("columnheader", { name: /Model/i });
  await user.click(within(nameTh).getByRole("button"));
  expect(nameTh).toHaveAttribute("aria-sort", "ascending");
  expect(rowIds()).toEqual([
    "pipeline-model-row-hl_bad00001",
    "pipeline-model-row-hl_3c17009a",
    "pipeline-model-row-hl_dad9f373",
  ]);
});

it("filters by family, OOS stage, quick toggles, and resets cleanly including date filter", async () => {
  window.localStorage.setItem("hl_desk_lang", "en");
  const user = userEvent.setup();
  const base = makePoolSummary();
  const pool = makePoolSummary({
    models: [
      { ...base.models[0], pinned: true, live_total_return_pct: 1.5 },
      { ...base.models[1], pinned: false, live_total_return_pct: 0.3 },
      { ...base.models[2], pinned: false, live_total_return_pct: -5.8 },
    ],
  });

  render(<LangProvider><StrategyPipelineWorkspace data={makeOverview(pool)} proMode={false} /></LangProvider>);

  const roster = screen.getByTestId("pipeline-model-roster");

  // Family dropdown
  await user.selectOptions(within(roster).getByLabelText("Filter by direction"), "residual_momentum");
  expect(screen.getByTestId("pipeline-model-row-hl_dad9f373")).toBeInTheDocument();
  expect(screen.queryByTestId("pipeline-model-row-hl_3c17009a")).not.toBeInTheDocument();

  // Reset filters
  await user.click(screen.getByTestId("pipeline-reset-filters"));
  expect(screen.getByTestId("pipeline-model-row-hl_3c17009a")).toBeInTheDocument();

  // OOS stage dropdown
  await user.selectOptions(within(roster).getByLabelText("Filter by OOS verification"), "forward_7d_passed");
  expect(screen.getByTestId("pipeline-model-row-hl_dad9f373")).toBeInTheDocument();
  expect(screen.queryByTestId("pipeline-model-row-hl_3c17009a")).not.toBeInTheDocument();
  await user.click(screen.getByTestId("pipeline-reset-filters"));

  // Pinned toggle
  await user.click(within(roster).getByRole("button", { name: /^Pinned\s*1$/i }));
  expect(screen.getByTestId("pipeline-model-row-hl_3c17009a")).toBeInTheDocument();
  expect(screen.queryByTestId("pipeline-model-row-hl_dad9f373")).not.toBeInTheDocument();
  await user.click(screen.getByTestId("pipeline-reset-filters"));

  // Profitable / Losing toggles
  await user.click(within(roster).getByRole("button", { name: /^Losing\s*1$/i }));
  expect(screen.getByTestId("pipeline-model-row-hl_bad00001")).toBeInTheDocument();
  expect(screen.queryByTestId("pipeline-model-row-hl_3c17009a")).not.toBeInTheDocument();
  await user.click(screen.getByTestId("pipeline-reset-filters"));

  // Live signal toggle
  await user.click(within(roster).getByRole("button", { name: /^Live signal\s*2$/i }));
  expect(screen.queryByTestId("pipeline-model-row-hl_bad00001")).not.toBeInTheDocument();
  expect(screen.getByTestId("pipeline-model-row-hl_3c17009a")).toBeInTheDocument();
});

it("shows portal tooltips on headers/status and reveals PRO columns when proMode is enabled", async () => {
  window.localStorage.setItem("hl_desk_lang", "en");
  const user = userEvent.setup();

  render(<LangProvider><StrategyPipelineWorkspace data={makeOverview()} proMode={true} /></LangProvider>);

  const roster = screen.getByTestId("pipeline-model-roster");
  expect(within(roster).getByRole("columnheader", { name: /OOU Sharpe/i })).toBeInTheDocument();
  expect(within(roster).getByRole("columnheader", { name: /BTC ρ/i })).toBeInTheDocument();
  expect(within(roster).getByRole("columnheader", { name: /Added/i })).toBeInTheDocument();

  // Hover header tip
  const ddHeaderTip = within(within(roster).getByRole("columnheader", { name: /Max DD/i })).getByText("Max DD");
  await user.hover(ddHeaderTip);
  expect(await screen.findByRole("tooltip")).toHaveTextContent(/peak-to-trough drop/i);
  await user.unhover(ddHeaderTip);

  // Hover quarantined status badge
  const quarRow = screen.getByTestId("pipeline-model-row-hl_bad00001");
  const quarBadge = within(quarRow).getByText("Quarantine");
  await user.hover(quarBadge);
  expect(await screen.findByRole("tooltip")).toHaveTextContent("live_max_dd_breach(-6.4%)");
});

it("renders isolated forward-paper C3 OOS tracker with 0% capital badge", () => {
  render(<LangProvider><StrategyPipelineWorkspace data={null} proMode={false} page="oos" /></LangProvider>);
  const section = screen.getByRole("region", { name: /Forward Paper OOS Tracker|Бумажный форвард-трекер OOS/i });
  expect(within(section).getByText(/0% capital · outside PAP|0% капитала · вне реестра PAP/i)).toBeInTheDocument();
  expect(within(section).getByTestId("forward-paper-C3_4v_comp_48h")).toBeInTheDocument();
  expect(within(section).getByTestId("forward-paper-C3_cbkrup_48h")).toBeInTheDocument();
  expect(within(section).getByTestId("forward-paper-UW_gex_beta_tilt_24h")).toBeInTheDocument();
  expect(within(section).getByTestId("forward-paper-Carry_rmom_48h")).toBeInTheDocument();
  expect(within(section).getByTestId("forward-paper-HIP3_pead_opt_10d")).toBeInTheDocument();
  expect(within(section).getByTestId("forward-paper-Xfund_spread_24h")).toBeInTheDocument();
  expect(within(section).getByTestId("forward-paper-Cascade_absorb_24h")).toBeInTheDocument();
  expect(within(section).getByTestId("forward-paper-UW_borrow_tilt_48h")).toBeInTheDocument();
  expect(within(section).getByTestId("forward-paper-MV_carry_48h")).toBeInTheDocument();
  // Zeros of a tracker that has not run yet are not results.
  const rows = within(section).getAllByTestId(/^forward-paper-/).filter((row) => row.tagName === "TR");
  expect(rows).toHaveLength(9);
  for (const row of rows) expect(row).toHaveTextContent(/———Pending|———Ждёт тик|Pending|Ждёт тик/);
  expect(rows[0]).not.toHaveTextContent("0%0%");
});

it("displays live isolated forward-paper metrics on their own page", async () => {
  window.localStorage.setItem("hl_desk_lang", "en");
  const ov = makeOverview();
  ov.uw_feed_summary = {
    schema: "hl_uw_feed_v1",
    status: "ok",
    updated_at_utc: "2026-12-21T21:45:34Z",
    tickers_fetched: 32,
    errors_count: 0,
    crypto_proxy_gex: { as_of_date: "2026-12-20", cp_gex_z: 0.42, cp_gex_ema3: 0.31, n_tickers: 10 },
    etf_gex: {
      crypto_etf_gex_z: -0.55,
      macro_etf_gex_z: 0.18,
      by_etf: {
        IBIT: { as_of_date: "2026-12-20", gex_z: -0.62, gex_ema3: -0.41 },
        SPY: { as_of_date: "2026-12-20", gex_z: 0.18, gex_ema3: 0.12 },
      },
    },
    vintage_audit: {
      greek_exposure: { vintage_days: 3, matched_rows: 300, changed_rows: 0, revision_rate_pct: 0, max_abs_diff: 0 },
      borrow: { vintage_days: 3, matched_rows: 900, changed_rows: 0, revision_rate_pct: 0, max_abs_diff: 0 },
    },
    active_earnings_blackouts: [{ ticker: "NVDA", report_date: "2026-12-22", offset_days: -1 }],
    hard_to_borrow_tickers: [{ ticker: "MSTR", fee_rate_pct: 35, borrow_date: "2026-12-21" }],
    upcoming_earnings: [],
  };
  ov.forward_paper_summary = {
    schema: "hl_forward_paper_v1",
    updated_at_utc: "2026-12-21T16:50:00Z",
    isolated_from_capital: true,
    capital_weight_pct: 0,
    current_market_phase: "P1_CALM_TREND",
    venue_health: { coinbase: { status: "ok", coins_ok: 20 }, upbit: { status: "degraded", coins_ok: 3 } },
    candidates: [
      {
        candidate_id: "C3_4v_comp_48h",
        label_en: "4-Venue Spot Surge (CB+KR+UP+BF · 48h)",
        label_ru: "Спот-всплеск 4 бирж (CB+KR+UP+BF · 48ч)",
        venues: ["coinbase", "kraken", "upbit", "bitfinex"],
        rebalance_hours: 48,
        status: "tracking",
        capital_weight_pct: 0,
        isolated_from_capital: true,
        initial_capital_usd: 25000,
        nav_usd: 25450,
        maker_nav_usd: 25520,
        net_return_pct: 1.8,
        maker_return_pct: 2.08,
        fee_drag_pct: 0.12,
        funding_pnl_usd: 15,
        ann_sharpe: 1.42,
        max_dd_pct: 0.9,
        corr_with_pap: 0.11,
        live_hours: 96,
        rebalance_cycles: 2,
        traded_cycles: 2,
        target_cycles: 15,
        active_positions: 12,
        gross_exposure_pct: 79.5,
        last_rebalance_utc: "2026-12-21T12:50:00Z",
        next_rebalance_utc: "2026-12-23T12:50:00Z",
        gate_ready: false,
      },
      {
        candidate_id: "UW_gex_beta_tilt_24h",
        label_en: "UW Crypto-Proxy GEX Beta Tilt (24h · 50% Gross)",
        label_ru: "UW GEX Beta-Тилт крипто-прокси (24ч · 50% gross)",
        venues: ["unusual_whales", "hyperliquid"],
        rebalance_hours: 24,
        status: "tracking",
        capital_weight_pct: 0,
        isolated_from_capital: true,
        initial_capital_usd: 25000,
        nav_usd: 25120,
        maker_nav_usd: 25140,
        net_return_pct: 0.48,
        maker_return_pct: 0.56,
        fee_drag_pct: 0.04,
        funding_pnl_usd: 3,
        ann_sharpe: 1.15,
        max_dd_pct: 0.3,
        corr_with_pap: -0.04,
        live_hours: 24,
        rebalance_cycles: 1,
        target_cycles: 30,
        active_positions: 10,
        gross_exposure_pct: 49.5,
        last_rebalance_utc: "2026-12-21T12:50:00Z",
        next_rebalance_utc: "2026-12-22T12:50:00Z",
        gate_ready: false,
      },
      {
        candidate_id: "SA2_L1_UNIFIED_CARRY",
        label_en: "SA2 L1 Unified-Margin Funding Carry",
        label_ru: "SA2 L1 Carry с единой маржей",
        venues: ["hyperliquid", "binance"],
        rebalance_hours: 48,
        group: "super_alpha_2",
        rank: 1,
        tier: "T0_SUPER_CORE",
        division: "crypto_perp_onchain",
        pipeline_route: "L1_CARRY_BASE",
        target_phase: "ALL",
        family: "sa2_unified_carry",
        research_sharpe: 9.59,
        status: "tracking",
        capital_weight_pct: 0,
        isolated_from_capital: true,
        initial_capital_usd: 25000,
        nav_usd: 25120,
        maker_nav_usd: 25135,
        net_return_pct: 0.48,
        maker_return_pct: 0.54,
        fee_drag_pct: 0.02,
        funding_pnl_usd: 110,
        ann_sharpe: null,
        max_dd_pct: 0.05,
        corr_with_pap: null,
        live_hours: 24,
        rebalance_cycles: 1,
        target_cycles: 15,
        active_positions: 8,
        gross_exposure_pct: 99.0,
        last_rebalance_utc: "2026-12-21T12:50:00Z",
        next_rebalance_utc: "2026-12-23T12:50:00Z",
        gate_ready: false,
      },
      {
        candidate_id: "W1_W1_A08__rates_bil_bkln_carry",
        label_en: "Ultra-low-duration floating-rate carry (BIL/SHY/BKLN)",
        label_ru: "Короткие ставки и флоатеры (BIL/SHY/BKLN)",
        venues: ["yahoo"],
        rebalance_hours: 240,
        group: "goal_100",
        rank: 5,
        tier: "T1_CORE",
        division: "macro_commod_fx_rates",
        pipeline_route: "forward_paper_multi_market",
        target_phase: "ALL",
        family: "rates_carry",
        research_sharpe: 1.87,
        status: "tracking",
        capital_weight_pct: 0,
        isolated_from_capital: true,
        initial_capital_usd: 25000,
        nav_usd: 25050,
        maker_nav_usd: 25060,
        net_return_pct: 0.2,
        maker_return_pct: 0.24,
        fee_drag_pct: 0.01,
        funding_pnl_usd: 0,
        ann_sharpe: null,
        max_dd_pct: 0.1,
        corr_with_pap: null,
        live_hours: 24,
        rebalance_cycles: 1,
        target_cycles: 8,
        active_positions: 3,
        gross_exposure_pct: 99.5,
        last_rebalance_utc: "2026-12-21T12:50:00Z",
        next_rebalance_utc: "2026-12-31T12:50:00Z",
        gate_ready: false,
      },
    ],
  };
  const user = userEvent.setup();
  render(<LangProvider><StrategyPipelineWorkspace data={ov} proMode={false} page="oos" /></LangProvider>);
  expect(screen.queryByTestId("pipeline-model-roster")).not.toBeInTheDocument();
  expect(screen.getByTestId("forward-paper-market-phase")).toHaveTextContent(/P1_CALM_TREND/);
  await user.click(screen.getByTestId("forward-paper-venues-toggle"));
  expect(screen.getByTestId("forward-paper-venues-drawer")).toBeInTheDocument();

  // One table holds every set, the most profitable first; a set narrows it.
  const table = screen.getByTestId("pipeline-goal100-table");
  const ids = () => within(table).getAllByTestId(/^forward-paper-/).map((row) => row.getAttribute("data-testid")?.slice(14));
  expect(ids()[0]).toBe("C3_4v_comp_48h");
  expect(ids()).toHaveLength(4);
  expect(ids()[3]).toBe("W1_W1_A08__rates_bil_bkln_carry");
  await user.click(within(table).getByRole("button", { name: /Super-Alpha 2\.0\s*1/ }));
  expect(ids()).toEqual(["SA2_L1_UNIFIED_CARRY"]);
  await user.click(screen.getByTestId("forward-paper-SA2_L1_UNIFIED_CARRY"));
  expect(screen.getByRole("dialog", { name: "SA2 L1 Unified-Margin Funding Carry" })).toHaveTextContent(/L1_CARRY_BASE/);
  await user.click(screen.getByRole("button", { name: "Close" }));
  await user.click(screen.getByTestId("pipeline-oos-reset"));
  expect(ids()).toHaveLength(4);

  // A base strategy opens in the same dialog: its former card is a row now.
  const row = screen.getByTestId("forward-paper-C3_4v_comp_48h");
  expect(row).toHaveTextContent("2/15");
  expect(row).toHaveTextContent("1.42");
  expect(row).toHaveTextContent("0.11");
  await user.click(row);
  const dialog = screen.getByTestId("pipeline-candidate-modal");
  expect(dialog).toHaveTextContent("Coinbase, Kraken, Upbit, Bitfinex");
  expect(dialog).toHaveTextContent(/\$25\s*450/);
  expect(dialog).toHaveTextContent("+$450");
  expect(dialog).toHaveTextContent("every 48h");
  expect(dialog).toHaveTextContent("12-23 12:50 UTC");

  const uwStrip = screen.getByTestId("uw-feed-guards-strip");
  expect(within(uwStrip).getByText(/cp_gex_z 0\.42/)).toBeInTheDocument();
  expect(within(uwStrip).getByText(/IBIT GEX -0\.62/)).toBeInTheDocument();
  expect(within(uwStrip).getByText(/SPY GEX 0\.18/)).toBeInTheDocument();
  expect(within(uwStrip).getByText(/NVDA/)).toBeInTheDocument();
  expect(within(uwStrip).getByText(/MSTR 35%/)).toBeInTheDocument();
});

it("toggles stage thresholds in PRO mode and shows the technical metrics of a model", async () => {
  window.localStorage.setItem("hl_desk_lang", "en");
  const user = userEvent.setup();

  render(
    <LangProvider>
      <StrategyPipelineWorkspace data={makeOverview()} proMode={true} />
    </LangProvider>,
  );

  await user.click(screen.getByTestId("pipeline-toggle-stages"));
  // Stage inspector tech toggle starts expanded under PRO mode and actually collapses on click
  await user.click(screen.getByTestId("pipeline-stage-oos_ladder"));
  const inspector = screen.getByTestId("pipeline-stage-inspector");
  const stageToggle = within(inspector).getByTestId("pipeline-stage-tech-toggle");
  expect(stageToggle).toHaveAttribute("aria-expanded", "true");
  expect(inspector).toHaveTextContent("Checkpoint 1d (Fail-Closed)");

  await user.click(stageToggle);
  expect(stageToggle).toHaveAttribute("aria-expanded", "false");
  expect(inspector).not.toHaveTextContent("Checkpoint 1d (Fail-Closed)");

  await user.click(stageToggle);
  expect(stageToggle).toHaveAttribute("aria-expanded", "true");
  expect(inspector).toHaveTextContent("Checkpoint 1d (Fail-Closed)");

  await user.click(screen.getByTestId("pipeline-model-row-hl_bad00001"));
  const modal = screen.getByTestId("pipeline-model-modal");
  expect(modal).toHaveTextContent("deadbeef1234");
  expect(modal).toHaveTextContent("76h / 168h");
  expect(screen.getByTestId("pipeline-modal-tstat")).toHaveTextContent("Sandbox needs ≥1");
});

it("opens a model in a dialog that Escape, the button and the backdrop close, and returns the focus to the row", async () => {
  window.localStorage.setItem("hl_desk_lang", "en");
  const user = userEvent.setup();
  render(<LangProvider><StrategyPipelineWorkspace data={makeOverview()} proMode /></LangProvider>);
  const row = screen.getByTestId("pipeline-model-row-hl_3c17009a");
  const dialog = () => screen.queryByRole("dialog");

  await user.click(row);
  expect(dialog()).toHaveAttribute("aria-modal", "true");
  expect(screen.getByRole("button", { name: "Close" })).toHaveFocus();
  await user.keyboard("{Escape}");
  expect(dialog()).toBeNull();
  expect(row).toHaveFocus();

  await user.keyboard("{Enter}");
  await user.click(screen.getByRole("button", { name: "Close" }));
  expect(dialog()).toBeNull();

  await user.click(row);
  await user.click(within(dialog()!).getByText("Research before admission")); // inside: stays open
  expect(dialog()).not.toBeNull();
  await user.click(dialog()!.parentElement as HTMLElement);
  expect(dialog()).toBeNull();
});

it("keeps one table per page, links the pages and opens one side panel at a time", async () => {
  window.localStorage.setItem("hl_desk_lang", "en");
  const user = userEvent.setup();
  const onNavigate = vi.fn();
  const { rerender } = render(
    <LangProvider><StrategyPipelineWorkspace data={makeOverview()} proMode onNavigate={onNavigate} /></LangProvider>,
  );
  expect(screen.getAllByRole("table")).toHaveLength(1);
  expect(screen.queryByTestId("pipeline-forward-paper-hub")).toBeNull();
  expect(screen.getByTestId("pipeline-page-pool")).toHaveAttribute("aria-current", "page");

  await user.click(screen.getByTestId("pipeline-toggle-daily"));
  expect(screen.getByTestId("pipeline-daily-stats")).toBeInTheDocument();
  await user.click(screen.getByTestId("pipeline-toggle-stages"));
  expect(screen.queryByTestId("pipeline-daily-stats")).toBeNull();
  expect(screen.getByTestId("pipeline-schematic")).toBeInTheDocument();

  const oosLink = screen.getByTestId("pipeline-page-oos");
  expect(oosLink).toHaveAttribute("href", "/strategies/pipeline/oos");
  await user.click(oosLink);
  expect(onNavigate).toHaveBeenCalledWith("pipeline", "oos");
  rerender(
    <LangProvider><StrategyPipelineWorkspace data={makeOverview()} proMode page="oos" onNavigate={onNavigate} /></LangProvider>,
  );
  expect(screen.getAllByRole("table")).toHaveLength(1);
  expect(screen.queryByTestId("pipeline-model-roster")).toBeNull();
  await user.click(screen.getByTestId("pipeline-page-pool"));
  expect(onNavigate).toHaveBeenLastCalledWith("pipeline", undefined);
});

it("uses actual loaded counts (no 14/123 fallback), unsigned pct values, and null guards", async () => {
  window.localStorage.setItem("hl_desk_lang", "en");
  const { buildReadinessRows } = await import("../pipelineReadiness");
  const rows = buildReadinessRows(
    {
      ...makePoolSummary().graduation!,
      trailing_dd_pct: -1.25,
      net_btc_beta: -0.15,
      max_model_share: 0.3333,
      max_single_model_share: 0.25,
      gate_results: { drawdown: true, btc_beta: true, concentration: false },
    },
    "en",
  );
  const ddRow = rows.find((r) => r.id === "drawdown")!;
  expect(ddRow.currentText).toBe("1.3%");
  expect(ddRow.targetText).toBe("<4%");
  const betaRow = rows.find((r) => r.id === "btc_beta")!;
  expect(betaRow.currentText).toBe("0.15");
  expect(betaRow.currentText).not.toContain("+");
  const concRow = rows.find((r) => r.id === "concentration")!;
  expect(concRow.currentText).toBe("33%");
  expect(concRow.targetText).toBe("≤25%");

  // Two models split the pool equally: the row names the limit the gate applied, not the usual one.
  const equalSplit = {
    ...makePoolSummary().graduation!,
    max_model_share: 0.500001, max_single_model_share: 0.25, effective_model_share_limit: 0.5,
    gate_results: { concentration: true },
  };
  const row = (grad = equalSplit) => buildReadinessRows(grad, "en").find((r) => r.id === "concentration")!;
  expect(row().targetText).toBe("≤50%");
  expect(row().labelEn).toBe("Largest model share (2–3 models split equally, usually ≤25%)");
  expect(row().labelRu).toBe("Макс. доля модели (2–3 модели делят поровну, обычно ≤25%)");
  expect(row({ ...equalSplit, effective_model_share_limit: 0.25 })).toMatchObject({ targetText: "≤25%", labelEn: "Largest model share" });

  const smallBetaRows = buildReadinessRows(
    { ...makePoolSummary().graduation!, net_btc_beta: 0.004 },
    "en",
  );
  expect(smallBetaRows.find((r) => r.id === "btc_beta")!.currentText).toBe("0");

  // Empty forward_paper_summary must show actual 0 counts rather than hardcoded 14 / 123
  const emptyOv = makeOverview();
  emptyOv.forward_paper_summary = {
    schema: "hl_forward_paper_v1",
    updated_at_utc: "2026-12-21T16:50:00Z",
    isolated_from_capital: true,
    capital_weight_pct: 0,
    venue_health: {},
    candidates: [],
  };
  const { unmount } = render(
    <LangProvider>
      <StrategyPipelineWorkspace data={emptyOv} proMode={false} />
    </LangProvider>,
  );
  expect(screen.getByTestId("pipeline-page-oos")).toHaveTextContent("0 strategies · 0 tracking");
  unmount();

  // Null/undefined arrays & unsigned percentages in forward paper card and OOS detail
  const ov = makeOverview();
  ov.uw_feed_summary = {
    schema: "hl_uw_feed_v1",
    status: "ok",
    updated_at_utc: "2026-12-21T21:45:34Z",
    tickers_fetched: 10,
    errors_count: 0,
    vintage_audit: {
      greek_exposure: { vintage_days: 3, matched_rows: 100, changed_rows: 2, revision_rate_pct: 2, max_abs_diff: 1 },
      borrow: { vintage_days: 3, matched_rows: 100, changed_rows: 1, revision_rate_pct: 1.5, max_abs_diff: 1 },
    },
    active_earnings_blackouts: undefined as unknown as [],
    hard_to_borrow_tickers: undefined as unknown as [],
    upcoming_earnings: [],
  };
  ov.forward_paper_summary = {
    schema: "hl_forward_paper_v1",
    updated_at_utc: "2026-12-21T16:50:00Z",
    isolated_from_capital: true,
    capital_weight_pct: 0,
    venue_health: {},
    candidates: [
      {
        candidate_id: "CORE_NULL_VENUES",
        label_en: "Core Null Venues",
        venues: undefined as unknown as string[],
        rebalance_hours: 24,
        status: "tracking",
        capital_weight_pct: 0,
        isolated_from_capital: true,
        initial_capital_usd: 25000,
        nav_usd: 25000,
        maker_nav_usd: 25000,
        net_return_pct: 1.2,
        maker_return_pct: 1.4,
        fee_drag_pct: 0.25,
        funding_pnl_usd: 5,
        ann_sharpe: 1.1,
        max_dd_pct: 2.5,
        corr_with_pap: 0.1,
        live_hours: 24,
        rebalance_cycles: 1,
        target_cycles: 10,
        active_positions: 4,
        gross_exposure_pct: 55,
        gate_ready: false,
      },
      {
        candidate_id: "G100_NULL_VENUES",
        label_en: "G100 Null Venues",
        venues: undefined as unknown as string[],
        rebalance_hours: 24,
        group: "goal_100",
        rank: 1,
        tier: "T1_CORE",
        division: "crypto_perp_onchain",
        status: "tracking",
        capital_weight_pct: 0,
        isolated_from_capital: true,
        initial_capital_usd: 25000,
        nav_usd: 25000,
        maker_nav_usd: 25000,
        net_return_pct: 0.8,
        maker_return_pct: 0.9,
        fee_drag_pct: 0.18,
        funding_pnl_usd: 2,
        ann_sharpe: 0.9,
        max_dd_pct: 1.7,
        corr_with_pap: 0.05,
        live_hours: 24,
        rebalance_cycles: 1,
        target_cycles: 10,
        active_positions: 2,
        gross_exposure_pct: 40,
        gate_ready: false,
      },
    ],
  };
  const user = userEvent.setup();
  render(
    <LangProvider>
      <StrategyPipelineWorkspace data={ov} proMode={false} page="oos" />
    </LangProvider>,
  );
  const coreCard = screen.getByTestId("forward-paper-CORE_NULL_VENUES");
  expect(coreCard).toHaveTextContent("2.5%");
  expect(coreCard).not.toHaveTextContent("+2.5%");
  expect(coreCard).toHaveTextContent("55%");
  expect(coreCard).not.toHaveTextContent("+55%");
  const uwStrip = screen.getByTestId("uw-feed-guards-strip");
  expect(uwStrip).toHaveTextContent("rev 2%");
  expect(uwStrip).not.toHaveTextContent("+2%");
  expect(uwStrip).toHaveTextContent("rev 1.5%");
  expect(uwStrip).not.toHaveTextContent("+1.5%");
  expect(uwStrip).toHaveTextContent("Earnings blackout: none");
  expect(uwStrip).toHaveTextContent("Hard-to-borrow: none");
  const g100 = screen.getByTestId("pipeline-goal100-table");
  expect(g100).toHaveTextContent("1.7%");
  expect(g100).not.toHaveTextContent("+1.7%");
  expect(g100).toHaveTextContent("40%");
  expect(g100).not.toHaveTextContent("+40%");
  await user.click(within(g100).getByText(/G100_NULL_VENUES/));
  const passport = screen.getByTestId("pipeline-candidate-modal");
  expect(passport).toHaveTextContent("0.18%");
  expect(passport).not.toHaveTextContent("+0.18%");
});

it("distinguishes phase-wait from in-phase flat signals, normalizes phases, and clarifies shadow_models_unisolated", async () => {
  const { buildReadinessRows } = await import("../pipelineReadiness");
  const { goal100DisplayState, normalizeTargetPhase } = await import("../forwardPaperPhase");

  expect(normalizeTargetPhase("P1_CALM_TREND")).toBe("P1");
  expect(normalizeTargetPhase("P1_P2")).toBe("P1+P2");
  expect(normalizeTargetPhase("P2+P4")).toBe("P2+P4");
  expect(normalizeTargetPhase("ALL")).toBe("ALL");
  expect(
    goal100DisplayState({ status: "tracking", active_positions: 0, target_phase: "P1_CALM_TREND", gate_ready: false }, "P2_HIGHVOL_CHOP"),
  ).toBe("phase_wait");
  expect(
    goal100DisplayState({ status: "tracking", active_positions: 0, target_phase: "P2_HIGHVOL_CHOP", gate_ready: false }, "P2_HIGHVOL_CHOP"),
  ).toBe("flat");
  expect(
    goal100DisplayState({ status: "tracking", active_positions: 0, target_phase: "ALL", gate_ready: false }, "P2_HIGHVOL_CHOP"),
  ).toBe("flat");

  const readiness = buildReadinessRows(
    {
      ...makePoolSummary().graduation!,
      max_model_share: 0.114,
      max_single_model_share: 0.25,
      blocking_reasons: ["shadow_models_unisolated"],
      gate_results: { concentration: false },
    },
    "ru",
  );
  const concRow = readiness.find((r) => r.id === "concentration")!;
  expect(concRow.passed).toBe(false);
  expect(concRow.code).toBe("shadow_models_unisolated");
  expect(concRow.labelRu).toContain("Shadow не изолирован");

  window.localStorage.setItem("hl_desk_lang", "ru");
  const mkCand = (id: string, rank: number, target_phase: string, active_positions: number): ForwardPaperCandidate => ({
    candidate_id: id,
    label_en: id,
    label_ru: id,
    venues: ["hyperliquid"],
    rebalance_hours: 24,
    group: "goal_100",
    rank,
    tier: "T1_CORE",
    division: "crypto_perp_onchain",
    target_phase,
    status: "tracking",
    capital_weight_pct: 0,
    isolated_from_capital: true,
    initial_capital_usd: 25000,
    nav_usd: 25000,
    maker_nav_usd: 25000,
    net_return_pct: 0,
    maker_return_pct: 0,
    fee_drag_pct: 0,
    funding_pnl_usd: 0,
    ann_sharpe: null,
    max_dd_pct: 0,
    corr_with_pap: null,
    live_hours: 12,
    rebalance_cycles: 1,
    traded_cycles: 1,
    target_cycles: 10,
    active_positions,
    gross_exposure_pct: active_positions > 0 ? 50 : 0,
    gate_ready: false,
  });

  const cands: ForwardPaperCandidate[] = [
    mkCand("PHASE_WAIT_P1", 1, "P1_CALM_TREND", 0),
    mkCand("FLAT_IN_P2", 2, "P2_HIGHVOL_CHOP", 0),
    mkCand("MULTI_P1_P2", 3, "P1_P2", 2),
    ...Array.from({ length: 24 }, (_, idx) => mkCand(`FILL_${idx + 4}`, idx + 4, "ALL", 1)),
  ];

  const ov = makeOverview();
  ov.forward_paper_summary = {
    schema: "hl_forward_paper_v1",
    updated_at_utc: "2026-12-23T16:50:00Z",
    isolated_from_capital: true,
    capital_weight_pct: 0,
    current_market_phase: "P2_HIGHVOL_CHOP",
    venue_health: {},
    candidates: cands,
  };

  const user = userEvent.setup();
  render(
    <LangProvider>
      <StrategyPipelineWorkspace data={ov} proMode={false} page="oos" />
    </LangProvider>,
  );
  const g100 = screen.getByTestId("pipeline-goal100-table");
  expect(within(g100).getByText(/Ожид\. фазы · 1\/10/)).toBeInTheDocument();
  expect(within(g100).getByText(/Вне позиции · 1\/10/)).toBeInTheDocument();
  expect(within(g100).getByText("P1+P2")).toBeInTheDocument();
  expect(within(g100).getAllByTestId(/^forward-paper-/)).toHaveLength(27);

  await user.click(screen.getByTestId("forward-paper-PHASE_WAIT_P1"));
  expect(screen.getByRole("dialog")).toHaveTextContent("Торгует только в фазе рынка P1. Сейчас P2, поэтому позиций нет.");
  await user.keyboard("{Escape}");

  await user.selectOptions(within(g100).getByLabelText("Фильтр по статусу"), "flat");
  expect(within(g100).getAllByText("FLAT_IN_P2").length).toBeGreaterThan(0);
  expect(within(g100).queryAllByText("PHASE_WAIT_P1")).toHaveLength(0);

  await user.selectOptions(within(g100).getByLabelText("Фильтр по статусу"), "phase_wait");
  expect(within(g100).getAllByText("PHASE_WAIT_P1").length).toBeGreaterThan(0);
  expect(within(g100).queryAllByText("FLAT_IN_P2")).toHaveLength(0);
});

it("formats quarantine reasons in Simple/PRO modes and shows quarantined count in PoolCounts", async () => {
  const { formatQuarantineReason } = await import("../pipelineReasonLabels");
  expect(formatQuarantineReason("live_btc_corr_drift:-0.332", "ru")).toBe("Корреляция с BTC выше лимита (-0.332)");
  expect(formatQuarantineReason("live_btc_corr_drift:-0.332", "en")).toBe("BTC correlation above limit (-0.332)");
  expect(formatQuarantineReason("live_max_dd_breach(-6.4%)", "en")).toBe("Live drawdown limit breached (-6.4%)");
  expect(formatQuarantineReason("live_dd_breach:-6.10%<=-6.00%", "ru")).toBe("Превышен лимит просадки (-6.10%<=-6.00%)");
  expect(formatQuarantineReason("live_sharpe_decay:-0.80<-0.50", "en")).toBe("Rolling Sharpe below limit (-0.80<-0.50)");
  expect(formatQuarantineReason("runtime_errors:3", "ru")).toBe("Повторные ошибки расчёта (3)");
  expect(formatQuarantineReason("insolvent", "en")).toBe("Paper equity depleted");
  expect(formatQuarantineReason("registry_quarantined", "ru")).toBe("Переведена в карантин в реестре");

  window.localStorage.setItem("hl_desk_lang", "ru");
  const user = userEvent.setup();
  const { unmount } = render(
    <LangProvider>
      <StrategyPipelineWorkspace data={makeOverview()} proMode={false} />
    </LangProvider>,
  );
  expect(screen.getByText(/В карантине 1/)).toBeInTheDocument();
  await user.click(screen.getByTestId("pipeline-model-row-hl_bad00001"));
  const simplePassport = screen.getByTestId("pipeline-model-modal");
  expect(simplePassport).toHaveTextContent("Превышен лимит просадки (-6.4%)");
  expect(simplePassport).not.toHaveTextContent("live_max_dd_breach(-6.4%)");
  unmount();

  window.localStorage.setItem("hl_desk_lang", "en");
  render(
    <LangProvider>
      <StrategyPipelineWorkspace data={makeOverview()} proMode={true} />
    </LangProvider>,
  );
  await user.click(screen.getByTestId("pipeline-model-row-hl_bad00001"));
  const proPassport = screen.getByTestId("pipeline-model-modal");
  expect(proPassport).toHaveTextContent("Live drawdown limit breached (-6.4%)");
  expect(proPassport).toHaveTextContent("live_max_dd_breach(-6.4%)");
});
