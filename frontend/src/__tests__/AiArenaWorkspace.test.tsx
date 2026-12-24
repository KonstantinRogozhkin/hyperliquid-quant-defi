import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { AiArenaWorkspace } from "../components/AiArenaWorkspace";
import { LangProvider } from "../i18n";
import { pathToRoute, routeToPath } from "../routes";
import type { PortfolioComparePayload } from "../types";

const MOCK_PAYLOAD: PortfolioComparePayload = {
  generated_at_utc: "2026-12-19 01:00:00 UTC",
  stale_after_hours: 2,
  summary: { portfolios: 3, running: 3, open_positions: 2, best_id: "pf_arena_council_3stage_6h" },
  portfolios: [
    {
      id: "pf_arena_fixed_v2",
      name: "Arena A · Fixed V2",
      runner: "virtual",
      allocator: "fixed",
      status: "running",
      return_pct: 0.12,
      apy_pct: 12.4,
      curve: { dates: ["2026-12-18", "2026-12-19"], return_pct: [0.0, 0.12] },
    } as unknown as PortfolioComparePayload["portfolios"][number],
    {
      id: "pf_arena_llm_gpt",
      name: "Arena G · Solo GPT",
      runner: "virtual",
      allocator: "ai_decision",
      status: "running",
      return_pct: 0.25,
      apy_pct: 18.2,
      curve: { dates: ["2026-12-18", "2026-12-19"], return_pct: [0.0, 0.25] },
    } as unknown as PortfolioComparePayload["portfolios"][number],
    {
      id: "pf_arena_council_3stage_6h",
      name: "Arena I · Council 6h",
      runner: "virtual",
      allocator: "ai_decision",
      status: "running",
      return_pct: 0.41,
      apy_pct: 22.5,
      curve: { dates: ["2026-12-18", "2026-12-19"], return_pct: [0.0, 0.41] },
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
    leader_id: "arena_council_3stage_6h",
    total_api_cost_usd: 0.56,
    episodes_recorded: 126,
    participants: [
      {
        id: "arena_fixed_v2",
        row_id: "pf_arena_fixed_v2",
        arm: "A",
        name: "Arena A · Fixed V2",
        allocator: "fixed",
        strategy_kind: "fixed",
        model_label: "Fixed V2 (static)",
        is_baseline: true,
        status: "running",
        apy_pct: 12.4,
        return_pct: 0.12,
        excess_vs_tier0_pct: 0.08,
        excess_usd: 200,
        delta_vs_baseline_usd: 0,
        delta_ci95_usd: null,
        sharpe: 1.8,
        max_drawdown_pct: 0.15,
        double_cost_excess_usd: 190,
        hold_rate_pct: 100,
        decisions_count: 0,
        fallbacks: 0,
        safety_violations: 0,
        api_cost_usd: 0,
        promotion_ready: false,
        promotion_days: 2,
        latest_decision: null,
        recent_decisions: [],
      },
      {
        id: "arena_llm_gpt",
        row_id: "pf_arena_llm_gpt",
        arm: "G",
        name: "Arena G · Solo GPT",
        allocator: "ai_decision",
        strategy_kind: "solo",
        model_id: "gpt",
        model_label: "gpt-6.3-astra",
        cadence_hours: 6,
        is_baseline: false,
        status: "running",
        apy_pct: 18.2,
        return_pct: 0.25,
        excess_vs_tier0_pct: 0.18,
        excess_usd: 450,
        delta_vs_baseline_usd: 250,
        delta_ci95_usd: null,
        sharpe: 2.4,
        max_drawdown_pct: 0.22,
        double_cost_excess_usd: 410,
        hold_rate_pct: 60,
        decisions_count: 5,
        fallbacks: 0,
        safety_violations: 0,
        api_cost_usd: 0.18,
        promotion_ready: false,
        promotion_days: 2,
        latest_decision: {
          generated_at_ms: 1766105280000,
          valid_until_ms: 1766170080000,
          packet_hash: "abc123",
          action: "REBALANCE",
          expected_net_gain_bps_7d: 14.5,
          estimated_rebalance_cost_bps: 3.2,
          confidence: 0.82,
          rationale_summary: "Shifting 10% into higher Sharpe carry.",
          risk_flags: [],
          weights: { hyperevm_yield_stack: 0.45, cex_dex_paper: 0.35, tier0_lending_reserve: 0.2 },
          total_latency_ms: 4200,
          total_tokens: 6800,
          total_cost_usd: 0.036,
          safety_passed: true,
          fallback_reason: null,
          stages: [
            {
              stage: "gpt",
              provider: "gpt",
              model: "gpt-6.3-astra",
              action: "REBALANCE",
              confidence: 0.82,
              rationale_summary: "Verified 2x cost gain.",
              valid_constraints: true,
              fallback_reason: null,
              tool_calls_count: 1,
              tool_calls: [
                {
                  name: "simulate_allocation",
                  arguments: { candidate_weights: { cex_dex_paper: 0.35 } },
                  result_summary: { valid: true },
                },
              ],
              input_tokens: 5500,
              output_tokens: 1300,
              latency_ms: 4200,
              estimated_cost_usd: 0.036,
            },
          ],
        },
        recent_decisions: [
          {
            generated_at_ms: 1766105280000,
            action: "REBALANCE",
            models: ["gpt-6.3-astra"],
            safety_passed: true,
            fallback_reason: null,
            expected_net_gain_bps_7d: 14.5,
            estimated_rebalance_cost_bps: 3.2,
            total_latency_ms: 4200,
            total_tokens: 6800,
            total_cost_usd: 0.036,
            tool_calls_total: 1,
            rationale_summary: "Shifting 10% into higher Sharpe carry.",
          },
        ],
      },
      {
        id: "arena_council_3stage_6h",
        row_id: "pf_arena_council_3stage_6h",
        arm: "I",
        name: "Arena I · Council 6h",
        allocator: "ai_decision",
        strategy_kind: "council_3stage",
        model_label: "gemini-2.5-pro → claude-sonnet-5-5 → gpt-6.3-astra",
        cadence_hours: 6,
        is_baseline: false,
        status: "running",
        apy_pct: 22.5,
        return_pct: 0.41,
        excess_vs_tier0_pct: 0.31,
        excess_usd: 780,
        delta_vs_baseline_usd: 580,
        delta_ci95_usd: null,
        sharpe: 3.1,
        max_drawdown_pct: 0.19,
        double_cost_excess_usd: 720,
        hold_rate_pct: 50,
        decisions_count: 4,
        fallbacks: 0,
        safety_violations: 0,
        api_cost_usd: 0.38,
        promotion_ready: false,
        promotion_days: 2,
        latest_decision: {
          generated_at_ms: 1766105280000,
          valid_until_ms: 1766170080000,
          packet_hash: "def456",
          action: "HOLD",
          expected_net_gain_bps_7d: 0,
          estimated_rebalance_cost_bps: 0,
          confidence: 0.9,
          rationale_summary: "Auditor kept current balanced allocation.",
          risk_flags: [],
          weights: { hyperevm_yield_stack: 0.45, cex_dex_paper: 0.25, tier0_lending_reserve: 0.3 },
          total_latency_ms: 12000,
          total_tokens: 18500,
          total_cost_usd: 0.095,
          safety_passed: true,
          fallback_reason: null,
          stages: [
            {
              stage: "proposer",
              provider: "gemini",
              model: "gemini-2.5-pro",
              action: "REBALANCE",
              confidence: 0.7,
              rationale_summary: "Proposed tilt.",
              valid_constraints: true,
              fallback_reason: null,
              tool_calls_count: 2,
              latency_ms: 4000,
              estimated_cost_usd: 0.02,
            },
            {
              stage: "auditor",
              provider: "claude",
              model: "claude-sonnet-5-5",
              action: "HOLD",
              confidence: 0.85,
              rationale_summary: "Critiqued fee drag.",
              valid_constraints: true,
              fallback_reason: null,
              tool_calls_count: 3,
              latency_ms: 5000,
              estimated_cost_usd: 0.045,
            },
            {
              stage: "judge",
              provider: "gpt",
              model: "gpt-6.3-astra",
              action: "HOLD",
              confidence: 0.9,
              rationale_summary: "Enforced HOLD.",
              valid_constraints: true,
              fallback_reason: null,
              tool_calls_count: 0,
              latency_ms: 3000,
              estimated_cost_usd: 0.03,
            },
          ],
        },
        recent_decisions: [],
      },
    ],
  },
};

afterEach(() => {
  vi.restoreAllMocks();
});

describe("AiArenaWorkspace", () => {
  it("routes /ai-arena cleanly", () => {
    expect(routeToPath({ workspace: "ai_arena" })).toBe("/ai-arena");
    expect(pathToRoute("/ai-arena")).toEqual({ workspace: "ai_arena" });
    expect(pathToRoute("/portfolio/ai-arena")).toEqual({ workspace: "ai_arena" });
    expect(pathToRoute("/arena")).toEqual({ workspace: "ai_arena" });
  });

  it("shows exact model labels in the leaderboard and updates inspector on click", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue({
        ok: true,
        status: 200,
        json: async () => MOCK_PAYLOAD,
      }),
    );

    render(
      <LangProvider>
        <AiArenaWorkspace />
      </LangProvider>,
    );

    await waitFor(() => expect(screen.getByTestId("ai-arena-table")).toBeTruthy());
    expect(screen.getAllByText(/gemini-2.5-pro → claude-sonnet-5-5 → gpt-6.3-astra/).length).toBeGreaterThan(0);
    expect(screen.getAllByText("gpt-6.3-astra").length).toBeGreaterThan(0);
    expect(screen.getAllByText("Fixed V2 (static)").length).toBeGreaterThan(0);
    expect(screen.getByTestId("ai-arena-inspector-model").textContent).toContain("claude-sonnet-5-5");

    fireEvent.click(screen.getByTestId("ai-arena-row-arena_llm_gpt"));
    expect(screen.getByTestId("ai-arena-inspector-model").textContent).toBe("gpt-6.3-astra");
    expect(screen.getAllByText("simulate_allocation").length).toBeGreaterThan(0);
    expect(screen.getAllByText("Shifting 10% into higher Sharpe carry.").length).toBeGreaterThan(0);

    fireEvent.click(screen.getByTestId("ai-arena-row-arena_fixed_v2"));
    expect(screen.getByTestId("ai-arena-inspector-empty")).toBeTruthy();
  });

  it("shows API 402 badge when a provider returns HTTP 402", async () => {
    const baseArena = MOCK_PAYLOAD.ai_arena;
    if (!baseArena) throw new Error("missing ai_arena fixture");
    const withError = {
      ...MOCK_PAYLOAD,
      ai_arena: {
        ...baseArena,
        participants: baseArena.participants.map((p) =>
          p.id === "arena_llm_gpt"
            ? { ...p, last_fallback_reason: "provider_error:HTTPStatusError:402:RESOURCE_EXHAUSTED" }
            : p,
        ),
      },
    };
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue({ ok: true, status: 200, json: async () => withError }),
    );

    render(
      <LangProvider>
        <AiArenaWorkspace />
      </LangProvider>,
    );

    await waitFor(() => expect(screen.getByText("API 402")).toBeTruthy());
  });

  it("renders styled filters, stable legend colors, parse error badge, exclusion badge, and tool truncation notice", async () => {
    const baseArena = MOCK_PAYLOAD.ai_arena;
    if (!baseArena) throw new Error("missing ai_arena fixture");
    const richPayload = {
      ...MOCK_PAYLOAD,
      portfolios: MOCK_PAYLOAD.portfolios.map((pf) => ({
        ...pf,
        curve: { dates: ["2026-12-18", "2026-12-19", "2026-12-20"], return_pct: [0, 0.1, 0.2] },
      })),
      ai_arena: {
        ...baseArena,
        participants: baseArena.participants.map((p) => {
          if (p.id === "arena_llm_gpt") {
            return {
              ...p,
              leader_eligible: false,
              leader_block_reason: "majority_fallbacks",
              last_fallback_reason: "empty_or_invalid_json",
              latest_decision: p.latest_decision
                ? {
                    ...p.latest_decision,
                    action: "HOLD",
                    fallback_reason: "empty_or_invalid_json",
                    stages: p.latest_decision.stages.map((st) => ({
                      ...st,
                      tool_calls_count: 19,
                      tool_calls: Array.from({ length: 12 }, (_, i) => ({
                        name: `tool_${i}`,
                        arguments: {},
                        result_summary: {},
                      })),
                    })),
                  }
                : null,
            };
          }
          return p;
        }),
      },
    };
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue({ ok: true, status: 200, json: async () => richPayload }),
    );

    render(
      <LangProvider>
        <AiArenaWorkspace />
      </LangProvider>,
    );

    await waitFor(() => expect(screen.getByTestId("ai-arena-chart-legend")).toBeTruthy());
    // Filter buttons use shared .btn .btn-sm .tab-active styles.
    const allTab = screen.getByRole("tab", { name: /All/i });
    expect(allTab.className).toContain("tab-active");

    const colorBefore = screen.getByTestId("ai-arena-legend-dot-arena_llm_gpt").getAttribute("style");
    fireEvent.click(screen.getByRole("tab", { name: /LLM & Councils/i }));
    const colorAfter = screen.getByTestId("ai-arena-legend-dot-arena_llm_gpt").getAttribute("style");
    expect(colorAfter).toBe(colorBefore);

    // Parse error and exclusion badges shown cleanly.
    expect(screen.getByText("parse err")).toBeTruthy();
    expect(screen.getByTestId("ai-arena-excluded-arena_llm_gpt")).toBeTruthy();

    // Truncated tool calls note is shown in the inspector.
    fireEvent.click(screen.getByTestId("ai-arena-row-arena_llm_gpt"));
    expect(screen.getByText(/showing 12 of 19/i)).toBeTruthy();
  });

  it("does not call arms that are still collecting data failures, and tells an AI arm from a formula baseline", async () => {
    const baseArena = MOCK_PAYLOAD.ai_arena!;
    const reasons = ["collecting", "no_decisions", "provider_errors_only"];
    const payload = {
      ...MOCK_PAYLOAD,
      ai_arena: {
        ...baseArena,
        participants: baseArena.participants.map((p, i) => ({
          ...p,
          leader_eligible: false,
          leader_block_reason: reasons[Math.min(i, 2)],
          latest_decision: null,
        })),
      },
    };
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue({ ok: true, status: 200, json: async () => payload }));
    render(
      <LangProvider>
        <AiArenaWorkspace />
      </LangProvider>,
    );
    const failed = baseArena.participants.length - 2;
    const table = await screen.findByTestId("ai-arena-table");
    expect(screen.queryByText(/arm\(s\) excluded/)?.textContent ?? "0").toMatch(new RegExp(`^${failed}`));

    const ai = baseArena.participants.find((p) => p.allocator === "ai_decision")!;
    const row = within(table).getByTestId(`ai-arena-row-${ai.id}`);
    fireEvent.click(within(row).getByRole("button"));
    expect(screen.getByTestId("ai-arena-inspector-empty")).toHaveTextContent(/no recorded decision yet/);
    const formula = baseArena.participants.find((p) => p.allocator !== "ai_decision");
    if (formula) {
      fireEvent.click(screen.getByTestId(`ai-arena-row-${formula.id}`));
      expect(screen.getByTestId("ai-arena-inspector-empty")).toHaveTextContent(/deterministic formula baseline/);
    }
  });
});
