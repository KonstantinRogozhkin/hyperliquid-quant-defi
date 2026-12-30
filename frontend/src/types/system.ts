// Navigation, circuit breaker, reconciliation, worker jobs and artifact freshness.

export type WorkspaceId =
  | "home"
  | "wallet"
  | "portfolio"
  | "portfolios"
  | "ai_arena"
  | "wiki"
  | "radar"
  | "strategies"
  | "pipeline"
  | "analytics"
  | "lab"
  | "changelog"
  | "activity"
  | "api"
  | "system";

export interface CircuitBreakerReason {
  source?: string;
  code?: string;
  detail?: string;
}

export interface FundBreakerState {
  tripped: boolean;
  reasons?: CircuitBreakerReason[];
  tripped_at_ms?: number;
  cooldown_until_ms?: number;
}

export interface CircuitBreakerState {
  tripped: boolean;
  severity: "ok" | "degraded" | "halted" | string;
  manual_ack_required?: boolean;
  reasons?: CircuitBreakerReason[];
  tripped_at_ms?: number;
  cooldown_until_ms?: number;
  market_cooldown_until_ms?: number;
  market_cooldown_reasons?: CircuitBreakerReason[];
  /** The same trip without the reasons of the Testnet account; absent in payloads before Dec 24, 2026. */
  fund?: FundBreakerState;
  evaluated_at_ms?: number;
  evaluated_at_utc?: string;
  config_hash?: string;
}

export interface ReconciliationSummary {
  ok: boolean;
  breaches?: string[];
  total_pos_drift_usd?: number;
  local_equity_usd?: number;
  exchange_equity_usd?: number;
  equity_drift_usd?: number;
  equity_drift_pct?: number;
  observed_at_ms?: number;
  observed_at_utc?: string;
}

export interface ArtifactFreshness {
  exists: boolean;
  path: string;
  updated_at_utc: string | null;
  age_minutes: number | null;
  expected_sla_minutes?: number;
  is_stale?: boolean;
  disabled?: boolean;
}

export interface WorkerJobStatus {
  name: string;
  job_id?: string;
  strategy_id?: string;
  mode?: string;
  plane?: string;
  in_process?: boolean;
  detail?: Record<string, unknown> | string | null;
  description: string;
  cron_expr: string;
  readonly: boolean;
  enabled: boolean;
  status_reason: string;
  state: string;
  process_status?: string;
  domain_sla_status?: "ok" | "violated" | "idle" | "disabled" | string;
  expected_cron_window?: string;
  last_run_utc?: string | null;
  phase_lag_sec?: number | null;
  /** True when the last run started off-slot by design, so its phase lag is informational only. */
  phase_check_exempt?: boolean;
  /** Why the last run started: "cron" | "risk_watch" | "deferred_retry" | "bootstrap" | "manual" | "live_stop". */
  last_trigger?: string | null;
  noop_consecutive_runs?: number;
  last_started_at_utc: string | null;
  last_finished_at_utc: string | null;
  last_exit_code: number | null;
  last_duration_s: number | null;
  last_error?: string | null;
  runs_ok: number;
  runs_failed: number;
  alerted_failed?: boolean;
  last_failure_alert_utc?: string | null;
  /** Runs of only a part of the job (one book's stops, one portfolio), by label; they never change the fields above. */
  partial_runs?: Record<string, Partial<WorkerJobStatus>>;
  next_run_utc: string;
}

export interface WorkerPlaneStatus {
  started_at_utc?: string;
  heartbeat_utc?: string;
  in_process_heartbeat_utc?: string | null;
  build_sha?: string | null;
  jobs_count?: number;
  [key: string]: unknown;
}

export interface WorkerStatus {
  service: string;
  plane?: string;
  planes?: Record<string, WorkerPlaneStatus>;
  env_profile?: string | null;
  build_sha: string;
  started_at_utc: string;
  heartbeat_utc: string;
  telegram_enabled: boolean;
  testnet_execution_enabled: boolean;
  jobs: WorkerJobStatus[];
}
