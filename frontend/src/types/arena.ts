// AI Arena: participants of the allocator competition and their decisions.

export interface AiArenaToolCall {
  name: string;
  arguments: Record<string, unknown>;
  result_summary: Record<string, unknown>;
  /** Computed by the client and put into the prompt: the model did not call the tool. */
  precomputed?: boolean;
}

export interface AiArenaRecentDecision {
  generated_at_ms: number | null;
  action: string;
  models: string[];
  safety_passed: boolean;
  fallback_reason: string | null;
  expected_net_gain_bps_7d: number | null;
  estimated_rebalance_cost_bps: number | null;
  total_latency_ms: number;
  total_tokens: number;
  total_cost_usd: number;
  tool_calls_total: number;
  rationale_summary: string;
}

export interface AiArenaStageTrace {
  stage: string;
  provider: string;
  model: string;
  action: string;
  confidence: number | null;
  expected_net_gain_bps_7d?: number | null;
  estimated_rebalance_cost_bps?: number | null;
  risk_flags?: string[];
  target_weights?: Record<string, number>;
  rationale_summary: string;
  valid_constraints: boolean;
  fallback_reason: string | null;
  tool_calls_count: number;
  tool_calls?: AiArenaToolCall[];
  input_tokens?: number;
  output_tokens?: number;
  latency_ms: number;
  estimated_cost_usd: number;
}

export interface AiArenaLatestDecision {
  generated_at_ms: number | null;
  valid_until_ms: number | null;
  packet_hash: string | null;
  action: string;
  expected_net_gain_bps_7d: number | null;
  estimated_rebalance_cost_bps: number | null;
  confidence: number | null;
  rationale_summary: string;
  risk_flags: string[];
  weights: Record<string, number>;
  total_latency_ms: number;
  total_tokens: number;
  total_cost_usd: number;
  safety_passed: boolean;
  fallback_reason: string | null;
  stages: AiArenaStageTrace[];
  champion_meta?: Record<string, unknown> | null;
}

export interface AiArenaParticipant {
  id: string;
  row_id: string;
  arm: string;
  name: string;
  description?: string;
  allocator: string;
  strategy_kind: string;
  model_id?: string | null;
  model_label?: string;
  cadence_hours?: number | null;
  is_baseline: boolean;
  status: string;
  apy_pct: number | null;
  return_pct: number | null;
  excess_vs_tier0_pct: number | null;
  excess_usd: number | null;
  delta_vs_baseline_usd: number | null;
  delta_ci95_usd: [number, number] | null;
  sharpe: number | null;
  max_drawdown_pct: number | null;
  double_cost_excess_usd: number | null;
  hold_rate_pct: number | null;
  decisions_count?: number;
  fallbacks: number;
  /** Decisions that fell back to HOLD because the LLM provider call failed. */
  provider_errors?: number;
  /** Latest fallback, e.g. `provider_error:HTTPStatusError:429:RESOURCE_EXHAUSTED`. */
  last_fallback_reason?: string | null;
  /** False when the arm can't lead the board (`provider_errors_only`, `no_decisions`, `collecting`). */
  leader_eligible?: boolean;
  leader_block_reason?: string | null;
  safety_violations: number;
  api_cost_usd: number;
  promotion_ready: boolean;
  promotion_days: number;
  latest_decision: AiArenaLatestDecision | null;
  recent_decisions?: AiArenaRecentDecision[];
}

export interface AiArenaPayload {
  cohort: string;
  /** Start of the compared period; every column of the leaderboard counts from here. */
  cohort_reset_ms?: number;
  status: string;
  days: number;
  review_days: number;
  baseline_arm: string;
  leader_id: string | null;
  /** Leader's excess over the days all eligible arms share (USD). */
  leader_score_usd?: number | null;
  leader_window_days?: number;
  total_api_cost_usd: number;
  episodes_recorded: number;
  participants: AiArenaParticipant[];
}
