// `/api/v1/activity`: the feed of recorded system actions.

/** `/api/v1/activity` — unified chronological feed of every recorded system action. */
export type ActivityLevel = "error" | "warn" | "success" | "info";

export type ActivityCategory = "execution" | "mm" | "risk" | "scheduler" | "trade" | "rebalance" | "deploy";

export type ActivityMode = "testnet" | "paper" | "dry_run" | "system";

export interface ActivityEvent {
  id: string;
  ts_ms: number;
  observed_at_utc: string;
  level: ActivityLevel | string;
  category: ActivityCategory | string;
  strategy_id: string | null;
  mode: ActivityMode | string;
  title_en: string;
  title_ru: string;
  detail_en: string;
  detail_ru: string;
  source: string;
  context: Record<string, unknown>;
}

export interface ActivityLogPayload {
  generated_at_ms: number;
  limit: number;
  total_available: number;
  truncated: boolean;
  events: ActivityEvent[];
  counts: {
    level: Record<string, number>;
    category: Record<string, number>;
    mode: Record<string, number>;
  };
  sources: Array<{ source: string; category: string; ok: boolean; events: number }>;
  /** Current breaker state, independent of the bounded event history (absent on older backends). */
  circuit_breaker?: {
    tripped: boolean;
    severity: string;
    manual_ack_required: boolean;
    reasons: string[];
    tripped_at_ms: number | null;
    evaluated_at_ms: number | null;
  } | null;
}
