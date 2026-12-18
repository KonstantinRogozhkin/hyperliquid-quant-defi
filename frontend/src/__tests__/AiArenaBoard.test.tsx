import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { AiArenaBoard } from "../components/AiArenaBoard";
import { LangProvider } from "../i18n";
import type { AiArenaPayload } from "../types";

const SAMPLE_ARENA: AiArenaPayload = {
  cohort: "ai_arena",
  status: "collecting",
  days: 14,
  review_days: 30,
  baseline_arm: "A",
  leader_id: "arena_council_3stage_6h",
  total_api_cost_usd: 1.45,
  episodes_recorded: 42,
  participants: [
    {
      id: "arena_fixed_v2",
      row_id: "pf_arena_fixed_v2",
      arm: "A",
      name: "Arena A · Fixed V2",
      allocator: "fixed",
      strategy_kind: "fixed",
      is_baseline: true,
      status: "running",
      apy_pct: 12.4,
      return_pct: 0.48,
      excess_vs_tier0_pct: 0.31,
      excess_usd: 775,
      delta_vs_baseline_usd: 0,
      delta_ci95_usd: null,
      sharpe: 2.1,
      max_drawdown_pct: 0.18,
      double_cost_excess_usd: 690,
      hold_rate_pct: null,
      fallbacks: 0,
      safety_violations: 0,
      api_cost_usd: 0,
      promotion_ready: false,
      promotion_days: 14,
      latest_decision: null,
    },
    {
      id: "arena_council_3stage_6h",
      row_id: "pf_arena_council_3stage_6h",
      arm: "I",
      name: "Arena I · Council 3-Stage 6h",
      allocator: "ai_decision",
      strategy_kind: "council_3stage",
      is_baseline: false,
      status: "running",
      apy_pct: 14.8,
      return_pct: 0.57,
      excess_vs_tier0_pct: 0.4,
      excess_usd: 1005,
      delta_vs_baseline_usd: 230,
      delta_ci95_usd: [12, 410],
      sharpe: 2.6,
      max_drawdown_pct: 0.15,
      double_cost_excess_usd: 880,
      hold_rate_pct: 75,
      fallbacks: 0,
      safety_violations: 0,
      api_cost_usd: 1.45,
      promotion_ready: false,
      promotion_days: 14,
      latest_decision: {
        generated_at_ms: 1765021600000,
        valid_until_ms: 1765086400000,
        packet_hash: "deadbeef1234",
        action: "HOLD",
        expected_net_gain_bps_7d: 1.5,
        estimated_rebalance_cost_bps: 2.1,
        confidence: 0.78,
        rationale_summary: "Expected gain did not clear 2.5x rebalance cost.",
        risk_flags: ["asymmetry_rule_hold"],
        weights: { hyperevm_yield_stack: 0.45, tier0_lending_reserve: 0.15 },
        total_latency_ms: 1200,
        total_tokens: 4200,
        total_cost_usd: 0.04,
        safety_passed: true,
        fallback_reason: "asymmetry_rule_hold",
        stages: [
          {
            stage: "proposer",
            provider: "gemini",
            model: "gemini-2.5-pro",
            action: "REBALANCE",
            confidence: 0.72,
            rationale_summary: "Proposed small tilt into higher Sharpe sleeve.",
            valid_constraints: true,
            fallback_reason: null,
            tool_calls_count: 3,
            latency_ms: 400,
            estimated_cost_usd: 0.015,
          },
          {
            stage: "judge",
            provider: "gpt",
            model: "gpt-4.1",
            action: "HOLD",
            confidence: 0.78,
            rationale_summary: "Kept HOLD after 2.5x cost check.",
            valid_constraints: true,
            fallback_reason: "asymmetry_rule_hold",
            tool_calls_count: 1,
            latency_ms: 350,
            estimated_cost_usd: 0.012,
          },
        ],
      },
    },
  ],
};

function renderWithLang(lang: "en" | "ru") {
  window.localStorage.setItem("hl_desk_lang", lang);
  return render(
    <LangProvider>
      <AiArenaBoard arena={SAMPLE_ARENA} />
    </LangProvider>,
  );
}

describe("AiArenaBoard", () => {
  it("renders benchmark leaderboard and 3-stage decision inspector in EN and RU", () => {
    renderWithLang("en");
    expect(screen.getByTestId("ai-arena-board")).toBeTruthy();
    expect(screen.getAllByText(/Arena I · Council 3-Stage 6h/).length).toBeGreaterThanOrEqual(1);
    expect(screen.getByTestId("ai-arena-decision-inspector")).toBeTruthy();
    expect(screen.getByText(/PROPOSER/)).toBeTruthy();
    fireEvent.click(screen.getAllByText(/Arena I · Council 3-Stage 6h/)[0]);
    expect(screen.getByText(/Kept HOLD after 2.5x cost check/)).toBeTruthy();
  });

  it("renders Russian labels when language is ru", () => {
    renderWithLang("ru");
    expect(screen.getByText(/AI Arena — бенчмарки/)).toBeTruthy();
  });
});
