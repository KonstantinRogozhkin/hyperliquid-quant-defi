"""Read-only projection of the ``ai_arena`` cohort for ``/api/v1/portfolios`` and Live Desk UI."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from hl_quant.autopilot.portfolios.spec import PortfolioSpec
from hl_quant.common.degradation import note_degraded
from hl_quant.common.io import dict_or_empty, read_json_safe
from hl_quant.common.num import opt_finite_float
from hl_quant.common.portfolio_store import VIRTUAL_PREFIX, cohort_summary_path

AI_ARENA_COHORT = "ai_arena"
BASELINE_ARM = "A"
REVIEW_DAYS = 30


def _read_audit_stats(data_root: Path, portfolio_id: str) -> dict[str, Any]:
    path = Path(data_root) / "hl_ai_council" / "decisions" / portfolio_id / "audit.jsonl"
    if not path.is_file():
        return {"decisions": 0, "holds": 0, "fallbacks": 0, "safety_violations": 0, "api_cost_usd": 0.0}
    decisions = 0
    holds = 0
    fallbacks = 0
    violations = 0
    cost = 0.0
    for line in path.read_text(encoding="utf-8").splitlines()[-500:]:
        raw = line.strip()
        if not raw:
            continue
        try:
            doc = json.loads(raw)
        except json.JSONDecodeError as exc:
            note_degraded(__name__, "read_audit_line", exc)
            continue
        if not isinstance(doc, dict):
            continue
        decisions += 1
        if str(doc.get("action") or "") == "HOLD":
            holds += 1
        if doc.get("fallback_reason"):
            fallbacks += 1
        if not bool(doc.get("safety_passed", True)):
            violations += 1
        cost += float(opt_finite_float(doc.get("total_cost_usd")) or 0.0)
    return {
        "decisions": decisions,
        "holds": holds,
        "hold_rate_pct": round(holds / decisions * 100.0, 1) if decisions > 0 else None,
        "fallbacks": fallbacks,
        "safety_violations": violations,
        "api_cost_usd": round(cost, 4),
    }


def _count_episodes(data_root: Path) -> int:
    ep_dir = Path(data_root) / "hl_ai_council" / "episodes"
    if not ep_dir.is_dir():
        return 0
    return sum(1 for _ in ep_dir.rglob("*.json"))


def _sanitize_decision(doc: Any) -> dict[str, Any] | None:
    if not isinstance(doc, dict):
        return None
    stages_out: list[dict[str, Any]] = []
    for st in doc.get("stages") or []:
        if not isinstance(st, dict):
            continue
        dec = dict_or_empty(st.get("decision"))
        stages_out.append(
            {
                "stage": str(st.get("stage") or ""),
                "provider": str(st.get("provider") or ""),
                "model": str(st.get("model") or ""),
                "action": str(dec.get("action") or "HOLD"),
                "confidence": opt_finite_float(dec.get("confidence")),
                "rationale_summary": str(dec.get("rationale_summary") or "")[:600],
                "valid_constraints": bool(st.get("valid_constraints", True)),
                "fallback_reason": st.get("fallback_reason"),
                "tool_calls_count": len(st.get("tool_calls") or []),
                "latency_ms": int(opt_finite_float(st.get("latency_ms")) or 0),
                "estimated_cost_usd": round(float(opt_finite_float(st.get("estimated_cost_usd")) or 0.0), 6),
            }
        )
    dec_root = dict_or_empty(doc.get("decision"))
    return {
        "generated_at_ms": int(opt_finite_float(doc.get("generated_at_ms")) or 0) or None,
        "valid_until_ms": int(opt_finite_float(doc.get("valid_until_ms")) or 0) or None,
        "packet_hash": str(doc.get("packet_hash") or "")[:16] or None,
        "action": str(doc.get("action") or "HOLD"),
        "expected_net_gain_bps_7d": opt_finite_float(dec_root.get("expected_net_gain_bps_7d")),
        "estimated_rebalance_cost_bps": opt_finite_float(dec_root.get("estimated_rebalance_cost_bps")),
        "confidence": opt_finite_float(dec_root.get("confidence")),
        "rationale_summary": str(dec_root.get("rationale_summary") or "")[:600],
        "risk_flags": [str(f) for f in (dec_root.get("risk_flags") or [])][:10],
        "weights": {
            str(k): round(float(v), 4)
            for k, v in dict_or_empty(doc.get("weights")).items()
            if opt_finite_float(v) is not None
        },
        "total_latency_ms": int(opt_finite_float(doc.get("total_latency_ms")) or 0),
        "total_tokens": int(opt_finite_float(doc.get("total_tokens")) or 0),
        "total_cost_usd": round(float(opt_finite_float(doc.get("total_cost_usd")) or 0.0), 6),
        "safety_passed": bool(doc.get("safety_passed", True)),
        "fallback_reason": doc.get("fallback_reason"),
        "stages": stages_out,
    }


def build_ai_arena_payload(
    data_root: Path,
    portfolios: list[dict[str, Any]],
    specs: list[PortfolioSpec],
) -> dict[str, Any] | None:
    """Build compact ``ai_arena`` leaderboard + 3-stage debate traces for ``/api/v1/portfolios``."""
    arena_specs = [s for s in specs if s.cohort == AI_ARENA_COHORT and not s.is_primary]
    if not arena_specs:
        return None
    summary_doc = read_json_safe(cohort_summary_path(data_root, AI_ARENA_COHORT))
    summary_doc = summary_doc if isinstance(summary_doc, dict) else {}
    raw_profiles = dict_or_empty(summary_doc.get("profiles"))
    paired = dict_or_empty(summary_doc.get("paired"))
    by_row_id = {str(p.get("id") or ""): p for p in portfolios if isinstance(p, dict)}

    participants: list[dict[str, Any]] = []
    total_api_cost = 0.0
    leader_id: str | None = None
    leader_excess: float | None = None

    for spec in sorted(arena_specs, key=lambda s: str(s.arm or s.id)):
        row_id = VIRTUAL_PREFIX + spec.id
        row = by_row_id.get(row_id) or {}
        arm = str(spec.arm or "")
        prof = dict_or_empty(raw_profiles.get(arm))
        pair_key = f"{arm}-{BASELINE_ARM}"
        pair_test = dict_or_empty(paired.get(pair_key))
        ci = pair_test.get("simultaneous_ci95_usd")
        audit = _read_audit_stats(data_root, spec.id)
        total_api_cost += float(audit.get("api_cost_usd") or 0.0)
        latest_doc = read_json_safe(Path(data_root) / "hl_ai_council" / "decisions" / spec.id / "latest.json")
        latest_decision = _sanitize_decision(latest_doc) if spec.allocator == "ai_decision" else None
        excess_usd = opt_finite_float(prof.get("excess_usd"))
        if excess_usd is not None and (leader_excess is None or excess_usd > leader_excess):
            leader_excess = excess_usd
            leader_id = spec.id
        base_excess = opt_finite_float(dict_or_empty(raw_profiles.get(BASELINE_ARM)).get("excess_usd"))
        delta_vs_base = (
            round(excess_usd - base_excess, 2) if excess_usd is not None and base_excess is not None else None
        )
        promo = dict_or_empty(row.get("promotion"))
        participants.append(
            {
                "id": spec.id,
                "row_id": row_id,
                "arm": arm,
                "name": spec.name,
                "allocator": spec.allocator,
                "strategy_kind": getattr(spec.policy, "strategy_kind", spec.allocator),
                "is_baseline": arm == BASELINE_ARM,
                "status": str(row.get("status") or ("enabled" if spec.enabled else "paused")),
                "apy_pct": opt_finite_float(row.get("apy_pct")),
                "return_pct": opt_finite_float(row.get("return_pct")),
                "excess_vs_tier0_pct": opt_finite_float(row.get("excess_vs_tier0_pct")),
                "excess_usd": round(excess_usd, 2) if excess_usd is not None else None,
                "delta_vs_baseline_usd": delta_vs_base,
                "delta_ci95_usd": [round(float(v), 2) for v in ci] if isinstance(ci, list) and len(ci) == 2 else None,
                "sharpe": opt_finite_float(row.get("sharpe")),
                "max_drawdown_pct": opt_finite_float(prof.get("max_drawdown_pct"))
                if prof.get("max_drawdown_pct") is not None
                else opt_finite_float(row.get("max_drawdown_pct")),
                "double_cost_excess_usd": opt_finite_float(prof.get("double_cost_excess_usd")),
                "hold_rate_pct": audit.get("hold_rate_pct"),
                "fallbacks": audit.get("fallbacks", 0),
                "safety_violations": audit.get("safety_violations", 0),
                "api_cost_usd": audit.get("api_cost_usd", 0.0),
                "promotion_ready": bool(promo.get("ready", False)),
                "promotion_days": int(opt_finite_float(promo.get("days")) or 0),
                "latest_decision": latest_decision,
            }
        )

    return {
        "cohort": AI_ARENA_COHORT,
        "status": str(summary_doc.get("status") or "collecting"),
        "days": int(opt_finite_float(paired.get("days")) or 0),
        "review_days": REVIEW_DAYS,
        "baseline_arm": BASELINE_ARM,
        "leader_id": leader_id,
        "total_api_cost_usd": round(total_api_cost, 4),
        "episodes_recorded": _count_episodes(data_root),
        "participants": participants,
    }
