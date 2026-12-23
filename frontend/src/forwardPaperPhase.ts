import type { ForwardPaperCandidate } from "./types";

const PHASE_ORDER = ["P1", "P2", "P3", "P4"] as const;

export type Goal100DisplayState = "gate_ready" | "active" | "phase_wait" | "flat" | "pending";

/** Normalize raw market/target phase identifiers into compact tokens (e.g. `P1`, `P1+P2`, `ALL`). */
export function normalizeTargetPhase(phase: string | null | undefined): string {
  const raw = (phase ?? "").trim();
  if (!raw) return "ALL";
  const upper = raw.toUpperCase();
  if (upper === "ALL") return "ALL";
  const found = PHASE_ORDER.filter((code) => new RegExp(`(?:^|[^A-Z0-9])${code}(?:[^A-Z0-9]|$)`).test(upper));
  if (found.length === 0) return raw;
  return found.join("+");
}

/** True when a strategy has an explicit phase gate that excludes the active market phase. */
export function isWaitingForPhase(
  targetPhase: string | null | undefined,
  currentPhase: string | null | undefined,
): boolean {
  if (!currentPhase) return false;
  const cur = normalizeTargetPhase(currentPhase);
  const tgt = normalizeTargetPhase(targetPhase);
  if (cur === "ALL" || tgt === "ALL") return false;
  const tokens = tgt.split("+");
  return !tokens.includes(cur);
}

/** Classify a Goal-100 / SA2 candidate's display status, separating phase-gated strategies from flat signals. */
export function goal100DisplayState(
  c: Pick<ForwardPaperCandidate, "gate_ready" | "status" | "active_positions" | "target_phase">,
  currentPhase: string | null | undefined,
): Goal100DisplayState {
  if (c.gate_ready || c.status === "gate_ready") return "gate_ready";
  if (c.status !== "tracking") return "pending";
  if ((c.active_positions ?? 0) > 0) return "active";
  return isWaitingForPhase(c.target_phase, currentPhase) ? "phase_wait" : "flat";
}
