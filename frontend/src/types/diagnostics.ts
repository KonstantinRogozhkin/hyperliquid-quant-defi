// Doctor invariants, active anomalies, reconciliation completeness and entry-gate rejections.
import type { DeployEpochInfo } from "../types.generated";

export interface SystemInvariantItem {
  id: string;
  code: string;
  name?: string;
  status: "PASS" | "WARN" | "FAIL" | string;
  severity: "critical" | "warning" | "info" | string;
  component: string;
  formula: string;
  message: string;
  metric_value: number | string | null;
  threshold: number | string | null;
  evidence: Record<string, unknown>;
}

export interface InvariantsSummary {
  total: number;
  pass: number;
  warn: number;
  fail: number;
  critical: number;
  warning: number;
}

export interface ActiveAnomaly {
  id?: string | null;
  code: string;
  severity: "critical" | "warning" | string;
  component: string;
  message: string;
  metric_value?: number | string | null;
  threshold?: number | string | null;
  uncalibrated_active?: string[];
  calibrated_but_halted?: string[];
}

export interface BridgeDataCompleteness {
  has_attribution: boolean;
  has_paper_comparison: boolean;
  has_testnet_risk: boolean;
  windowed_paper_components_available?: boolean;
  comparable_sources?: boolean;
  has_window_fills?: boolean;
}

export interface GateRejectionEvent {
  strategy?: string;
  strategy_id?: string;
  mode?: string;
  symbol?: string;
  venue?: string;
  apr_pct?: number | null;
  entry_apr_pct?: number | null;
  realized_24h_apr_pct?: number | null;
  reason?: string;
  reason_raw?: string;
  gate_class?: "safety" | "economics" | "liquidity" | "timing" | string | null;
  detail?: string;
  failed_gates?: string[];
  shadow_net_pnl_24h_bps?: number | null;
  shadow_outcome_24h?: Record<string, unknown> | null;
  ts_ms?: number;
  observed_at_utc?: string | null;
}

export interface GatesDiagnosticsPayload {
  window?: string;
  deploy_epoch?: DeployEpochInfo;
  total_rejections?: number;
  top_rejected?: GateRejectionEvent[];
  shadow_items?: GateRejectionEvent[];
  [key: string]: unknown;
}
