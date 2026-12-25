"""Read-only projection of the ``ai_arena`` cohort for ``/api/v1/portfolios`` and Live Desk UI."""

from __future__ import annotations

from itertools import islice
from math import sqrt
from pathlib import Path
from statistics import fmean, stdev
from typing import Any

from hl_quant.autopilot.ai_council.providers import (
    DEFAULT_MODELS,
    _estimate_cost_usd,
    parse_model_spec_with_effort,
)
from hl_quant.autopilot.portfolios.spec import PortfolioSpec
from hl_quant.common.env import env_str
from hl_quant.common.io import dict_or_empty, read_json_safe
from hl_quant.common.jsonl_log import iter_jsonl_reverse, jsonl_generations
from hl_quant.common.num import opt_finite_float
from hl_quant.common.portfolio_store import VIRTUAL_PREFIX, cohort_summary_path

AI_ARENA_COHORT = "ai_arena"
BASELINE_ARM = "A"
REVIEW_DAYS = 30
_MAX_RECENT_DECISIONS = 12
_MAX_TOOL_CALLS_PER_STAGE = 12
_DAY_MS = 86_400_000
_MIN_RATE_DAYS = 7
PROVIDER_ERROR_PREFIX = "provider_error"

_FORMULA_LABELS: dict[str, str] = {
    "fixed": "Fixed V2 (static)",
    "evidence": "Evidence Sharpe-tilt",
    "max_sharpe": "Max Sharpe (tangency)",
    "risk_parity": "Risk Parity (inv-vol)",
}

_PROVIDER_MODEL_ENV: dict[str, str] = {
    "gemini": "HL_AI_COUNCIL_GEMINI_MODEL",
    "claude": "HL_AI_COUNCIL_CLAUDE_MODEL",
    "gpt": "HL_AI_COUNCIL_GPT_MODEL",
}


def _configured_model_for(model_id: str | None) -> str:
    if not model_id:
        return "LLM"
    prov, explicit, effort = parse_model_spec_with_effort(model_id)
    if explicit:
        return f"{explicit}@{effort}" if effort else explicit
    env_name = _PROVIDER_MODEL_ENV.get(prov)
    default_model = DEFAULT_MODELS.get(prov, prov)
    resolved = (env_str(env_name, default_model) or default_model) if env_name else default_model
    return f"{resolved}@{effort}" if effort else resolved


def _resolve_model_label(
    spec: PortfolioSpec,
    latest_decision: dict[str, Any] | None,
    solo_model_map: dict[str, str],
    solo_labels: list[str] | None = None,
) -> str:
    if spec.allocator != "ai_decision":
        return _FORMULA_LABELS.get(spec.allocator, spec.allocator)
    kind = str(getattr(spec.policy, "strategy_kind", "solo") or "solo")
    stages = (latest_decision or {}).get("stages") or []
    stage_models = [str(st.get("model") or "").strip() for st in stages if isinstance(st, dict) and str(st.get("model") or "").strip()]
    if kind == "solo":
        if stage_models:
            return stage_models[0]
        return _configured_model_for(getattr(spec.policy, "model_id", None))
    if kind == "council_3stage":
        if stage_models:
            return " → ".join(stage_models)
        configured = getattr(spec.policy, "stage_models", ()) or ()
        if configured:
            return " → ".join(_configured_model_for(m) for m in configured)
        fallback_models = [solo_model_map.get(p) or _configured_model_for(p) for p in ("gemini", "claude", "gpt")]
        return " → ".join(fallback_models)
    if kind == "median":
        if stage_models:
            return f"Median ({', '.join(stage_models)})"
        if solo_labels:
            return f"Median ({', '.join(solo_labels)})"
        if solo_model_map:
            ordered = [solo_model_map[k] for k in ("gemini", "claude", "gpt") if k in solo_model_map]
            if ordered:
                return f"Median ({', '.join(ordered)})"
        return "Median Blend"
    if kind == "champion":
        meta = dict_or_empty((latest_decision or {}).get("champion_meta"))
        if meta.get("selected_portfolio_id") and meta.get("selected_model_label"):
            return f"Auto → {meta['selected_model_label']}"
        return "Auto Champion (Base V2)"
    return kind


def _truncate_text(text: str, max_chars: int) -> str:
    """Truncate text at a clean word boundary with an ellipsis instead of cutting mid-word."""
    cleaned = " ".join(str(text or "").split())
    if len(cleaned) <= max_chars:
        return cleaned
    if max_chars <= 1:
        return cleaned[:max_chars]
    cutoff = max_chars - 1
    min_cut = int(max_chars * 0.6)
    space_idx = cleaned.rfind(" ", 0, cutoff + 1)
    if space_idx >= min_cut:
        head = cleaned[:space_idx]
    else:
        head = cleaned[:cutoff]
    head = head.rstrip(" ,;:-")
    return f"{head}…"


def _stage_cost_usd(st: dict[str, Any]) -> float:
    """Reprice paid API stages at current official rates; keep free CLI stages at $0."""
    recorded = float(opt_finite_float(st.get("estimated_cost_usd")) or 0.0)
    in_tok = int(opt_finite_float(st.get("input_tokens")) or 0)
    cached_in = int(opt_finite_float(st.get("cached_input_tokens")) or 0)
    out_tok = int(opt_finite_float(st.get("output_tokens")) or 0)
    provider = str(st.get("provider") or "").strip()
    model = str(st.get("model") or "").strip()
    if recorded > 0.0 and provider and (in_tok > 0 or out_tok > 0):
        return _estimate_cost_usd(provider, in_tok, out_tok, model=model, cached_input_tokens=cached_in)
    return round(recorded, 6)


def _decision_cost_usd(doc: dict[str, Any]) -> float:
    stages = [st for st in (doc.get("stages") or []) if isinstance(st, dict)]
    if stages and any((opt_finite_float(st.get("estimated_cost_usd")) or 0.0) > 0.0 for st in stages):
        return round(sum(_stage_cost_usd(st) for st in stages), 6)
    return round(float(opt_finite_float(doc.get("total_cost_usd")) or 0.0), 6)


def _model_calls(stage: dict[str, Any]) -> int:
    """Tool calls the model made itself: a client without tools precomputes some and puts them into the prompt."""
    calls = [tc for tc in stage.get("tool_calls") or [] if isinstance(tc, dict)]
    return sum(1 for tc in calls if not tc.get("precomputed"))


def _read_audit_stats(data_root: Path, portfolio_id: str, *, min_ts_ms: int | None = None) -> dict[str, Any]:
    path = Path(data_root) / "hl_ai_council" / "decisions" / portfolio_id / "audit.jsonl"
    if not jsonl_generations(path):
        return {
            "decisions": 0,
            "holds": 0,
            "hold_rate_pct": None,
            "fallbacks": 0,
            "provider_errors": 0,
            "last_fallback_reason": None,
            "safety_violations": 0,
            "api_cost_usd": 0.0,
            "recent_decisions": [],
        }
    decisions = 0
    valid_decisions = 0
    holds = 0
    voluntary_holds = 0
    fallbacks = 0
    provider_errors = 0
    violations = 0
    cost = 0.0
    parsed_docs: list[dict[str, Any]] = []
    # The rotated file counts too, or a rotation would reset the counters.
    for doc in reversed(list(islice(iter_jsonl_reverse(path), 500))):
        if min_ts_ms is not None:
            doc_ts = int(opt_finite_float(doc.get("generated_at_ms")) or 0)
            if doc_ts < min_ts_ms:
                continue
        parsed_docs.append(doc)
        decisions += 1
        has_fallback = bool(doc.get("fallback_reason"))
        if str(doc.get("action") or "") == "HOLD":
            holds += 1
            if not has_fallback:
                voluntary_holds += 1
        if has_fallback:
            fallbacks += 1
            if str(doc.get("fallback_reason")).startswith(PROVIDER_ERROR_PREFIX):
                provider_errors += 1
        else:
            valid_decisions += 1
        if not bool(doc.get("safety_passed", True)):
            violations += 1
        cost += _decision_cost_usd(doc)

    recent: list[dict[str, Any]] = []
    for doc in reversed(parsed_docs[-_MAX_RECENT_DECISIONS:]):
        dec_root = dict_or_empty(doc.get("decision"))
        stages = [st for st in (doc.get("stages") or []) if isinstance(st, dict)]
        models = [str(st.get("model") or "") for st in stages if str(st.get("model") or "").strip()]
        tools_total = sum(_model_calls(st) for st in stages)
        recent.append(
            {
                "generated_at_ms": int(opt_finite_float(doc.get("generated_at_ms")) or 0) or None,
                "action": str(doc.get("action") or "HOLD"),
                "models": models,
                "safety_passed": bool(doc.get("safety_passed", True)),
                "fallback_reason": doc.get("fallback_reason"),
                "expected_net_gain_bps_7d": opt_finite_float(dec_root.get("expected_net_gain_bps_7d")),
                "estimated_rebalance_cost_bps": opt_finite_float(dec_root.get("estimated_rebalance_cost_bps")),
                "total_latency_ms": int(opt_finite_float(doc.get("total_latency_ms")) or 0),
                "total_tokens": int(opt_finite_float(doc.get("total_tokens")) or 0),
                "total_cost_usd": _decision_cost_usd(doc),
                "tool_calls_total": tools_total,
                "rationale_summary": _truncate_text(str(dec_root.get("rationale_summary") or ""), 300),
            }
        )

    return {
        "decisions": decisions,
        "holds": holds,
        "hold_rate_pct": round(voluntary_holds / valid_decisions * 100.0, 1) if valid_decisions > 0 else None,
        "fallbacks": fallbacks,
        "provider_errors": provider_errors,
        "last_fallback_reason": (parsed_docs[-1].get("fallback_reason") or None) if parsed_docs else None,
        "safety_violations": violations,
        "api_cost_usd": round(cost, 4),
        "recent_decisions": recent,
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
        raw_tools = [tc for tc in (st.get("tool_calls") or []) if isinstance(tc, dict)]
        tool_calls_out = [
            {
                "name": str(tc.get("name") or ""),
                "arguments": dict_or_empty(tc.get("arguments")),
                "result_summary": dict_or_empty(tc.get("result_summary")),
                "precomputed": bool(tc.get("precomputed")),
            }
            for tc in raw_tools[:_MAX_TOOL_CALLS_PER_STAGE]
        ]
        stages_out.append(
            {
                "stage": str(st.get("stage") or ""),
                "provider": str(st.get("provider") or ""),
                "model": str(st.get("model") or ""),
                "action": str(dec.get("action") or "HOLD"),
                "confidence": opt_finite_float(dec.get("confidence")),
                "expected_net_gain_bps_7d": opt_finite_float(dec.get("expected_net_gain_bps_7d")),
                "estimated_rebalance_cost_bps": opt_finite_float(dec.get("estimated_rebalance_cost_bps")),
                "risk_flags": [str(f) for f in (dec.get("risk_flags") or [])][:8],
                "target_weights": {
                    str(k): round(float(v), 4)
                    for k, v in dict_or_empty(dec.get("target_weights")).items()
                    if opt_finite_float(v) is not None
                },
                "rationale_summary": _truncate_text(str(dec.get("rationale_summary") or ""), 1200),
                "valid_constraints": bool(st.get("valid_constraints", True)),
                "fallback_reason": st.get("fallback_reason"),
                "tool_calls_count": _model_calls(st),
                "tool_calls": tool_calls_out,
                "input_tokens": int(opt_finite_float(st.get("input_tokens")) or 0),
                "output_tokens": int(opt_finite_float(st.get("output_tokens")) or 0),
                "latency_ms": int(opt_finite_float(st.get("latency_ms")) or 0),
                "estimated_cost_usd": _stage_cost_usd(st),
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
        "rationale_summary": _truncate_text(str(dec_root.get("rationale_summary") or ""), 1200),
        "risk_flags": [str(f) for f in (dec_root.get("risk_flags") or [])][:10],
        "weights": {
            str(k): round(float(v), 4)
            for k, v in dict_or_empty(doc.get("weights")).items()
            if opt_finite_float(v) is not None
        },
        "total_latency_ms": int(opt_finite_float(doc.get("total_latency_ms")) or 0),
        "total_tokens": int(opt_finite_float(doc.get("total_tokens")) or 0),
        "total_cost_usd": _decision_cost_usd(doc),
        "safety_passed": bool(doc.get("safety_passed", True)),
        "fallback_reason": doc.get("fallback_reason"),
        "stages": stages_out,
        **({"champion_meta": dict(doc["champion_meta"])} if isinstance(doc.get("champion_meta"), dict) else {}),
    }


def _leader_block_reason(spec: PortfolioSpec, audit: dict[str, Any], daily: dict[int, float] | None) -> str | None:
    """Why an arm cannot be the arena leader, or ``None`` when it can.

    An AI/champion arm whose recorded decisions are missing, all provider errors, all fallbacks, or
    majority fallbacks did not earn its weights on its own, so it must not lead the board.
    """
    if spec.allocator == "ai_decision":
        decisions = int(audit.get("decisions") or 0)
        if decisions <= 0:
            return "no_decisions"
        if int(audit.get("provider_errors") or 0) >= decisions:
            return "provider_errors_only"
        fallbacks = int(audit.get("fallbacks") or 0)
        if fallbacks >= decisions:
            return "fallbacks_only"
        if fallbacks * 2 > decisions:
            return "majority_fallbacks"
    if daily is not None and not daily:
        return "collecting"
    return None


def _daily_excess_by_day(prof: dict[str, Any]) -> dict[int, float] | None:
    """Covered daily excess (USD) keyed by UTC day number, or ``None`` when the profile has no daily data."""
    values = prof.get("daily_excess_usd")
    intervals = prof.get("daily_intervals")
    if not isinstance(values, list) or not isinstance(intervals, list) or len(values) != len(intervals):
        return None
    out: dict[int, float] = {}
    for val, interval in zip(values, intervals, strict=True):
        v = opt_finite_float(val)
        if v is None or not isinstance(interval, list | tuple) or len(interval) != 2:
            continue
        close_ms = opt_finite_float(interval[1])
        if close_ms is None:
            continue
        out[int(close_ms // _DAY_MS)] = v
    return out


def _period_stats(prof: dict[str, Any], row: dict[str, Any]) -> dict[str, float | None]:
    """Return, excess, APY and Sharpe of an arm over the cohort's own period.

    The page row covers the portfolio's whole life. After a cohort reset the dollar columns start at the reset, so
    percentages from the row would describe another period, and could even have the opposite sign. APY and Sharpe
    (of the daily excess over Tier-0) need a week of data.
    """
    capital = opt_finite_float(prof.get("capital_usd"))
    pnl, excess = opt_finite_float(prof.get("net_pnl_usd")), opt_finite_float(prof.get("excess_usd"))
    if not capital or capital <= 0.0 or pnl is None or excess is None:
        return {k: opt_finite_float(row.get(k)) for k in ("return_pct", "excess_vs_tier0_pct", "apy_pct", "sharpe")}
    days = ((opt_finite_float(prof.get("last_ms")) or 0.0) - (opt_finite_float(prof.get("first_ms")) or 0.0)) / _DAY_MS
    daily = [v for v in (opt_finite_float(x) for x in prof.get("daily_excess_usd") or []) if v is not None]
    spread = stdev(daily) if len(daily) >= _MIN_RATE_DAYS else 0.0
    growth = 1.0 + pnl / capital
    return {
        "return_pct": round(pnl / capital * 100.0, 4),
        "excess_vs_tier0_pct": round(excess / capital * 100.0, 4),
        "apy_pct": round((growth ** (365.0 / days) - 1.0) * 100.0, 2) if days >= _MIN_RATE_DAYS and growth > 0 else None,
        "sharpe": round(fmean(daily) / spread * sqrt(365.0), 2) if spread > 1e-9 else None,
    }


def _pick_leader(
    candidates: list[tuple[str, float | None, dict[int, float] | None]],
) -> tuple[str | None, float | None, int]:
    """Pick the leader on the days every eligible arm has in common, so a late starter can't win by
    skipping an early losing day. Falls back to total excess when any arm lacks daily data."""
    if not candidates:
        return None, None, 0
    if all(daily for _id, _ex, daily in candidates):
        common = set.intersection(*(set(daily) for _id, _ex, daily in candidates if daily))
        if common:
            scored = [(pid, sum(daily[d] for d in common)) for pid, _ex, daily in candidates if daily]
            pid, score = max(scored, key=lambda t: t[1])
            return pid, round(score, 2), len(common)
    totals = [(pid, ex) for pid, ex, _daily in candidates if ex is not None]
    if not totals:
        return None, None, 0
    pid, score = max(totals, key=lambda t: t[1])
    return pid, round(score, 2), 0


def build_ai_arena_payload(
    data_root: Path,
    portfolios: list[dict[str, Any]],
    specs: list[PortfolioSpec],
) -> dict[str, Any] | None:
    """Build ``ai_arena`` leaderboard + full model names, tool traces, and recent decision history."""
    arena_specs = [s for s in specs if s.cohort == AI_ARENA_COHORT and not s.is_primary]
    if not arena_specs:
        return None
    summary_doc = read_json_safe(cohort_summary_path(data_root, AI_ARENA_COHORT))
    summary_doc = summary_doc if isinstance(summary_doc, dict) else {}
    reset_ms_raw = opt_finite_float(summary_doc.get("cohort_reset_ms"))
    cohort_reset_ms = int(reset_ms_raw) if reset_ms_raw is not None and reset_ms_raw > 0 else None
    raw_profiles = dict_or_empty(summary_doc.get("profiles"))
    paired = dict_or_empty(summary_doc.get("paired"))
    by_row_id = {str(p.get("id") or ""): p for p in portfolios if isinstance(p, dict)}

    # Pre-read decisions so median & council labels can reference actual executed solo models.
    latest_by_id: dict[str, dict[str, Any] | None] = {}
    solo_model_map: dict[str, str] = {}
    solo_labels: list[str] = []
    for spec in arena_specs:
        if spec.allocator == "ai_decision":
            latest_doc = read_json_safe(Path(data_root) / "hl_ai_council" / "decisions" / spec.id / "latest.json")
            sanitized = _sanitize_decision(latest_doc)
            latest_by_id[spec.id] = sanitized
            if getattr(spec.policy, "strategy_kind", "") == "solo":
                mid = str(getattr(spec.policy, "model_id", "") or "")
                st_models = [str(st.get("model") or "") for st in (sanitized or {}).get("stages") or [] if st.get("model")]
                if mid:
                    label = st_models[0] if st_models else _configured_model_for(mid)
                    solo_model_map[mid] = label
                    prov = parse_model_spec_with_effort(mid)[0]
                    solo_model_map.setdefault(prov, label)
                    solo_labels.append(label)
        else:
            latest_by_id[spec.id] = None

    participants: list[dict[str, Any]] = []
    total_api_cost = 0.0
    leader_candidates: list[tuple[str, float | None, dict[int, float] | None]] = []
    base_prof = dict_or_empty(raw_profiles.get(BASELINE_ARM))
    base_excess = opt_finite_float(base_prof.get("excess_usd"))
    base_daily = _daily_excess_by_day(base_prof)

    for spec in sorted(arena_specs, key=lambda s: str(s.arm or s.id)):
        row_id = VIRTUAL_PREFIX + spec.id
        row = by_row_id.get(row_id) or {}
        arm = str(spec.arm or "")
        prof = dict_or_empty(raw_profiles.get(arm))
        pair_key = f"{arm}-{BASELINE_ARM}"
        pair_test = dict_or_empty(paired.get(pair_key))
        ci = pair_test.get("simultaneous_ci95_usd")
        audit = _read_audit_stats(data_root, spec.id, min_ts_ms=cohort_reset_ms)
        total_api_cost += float(audit.get("api_cost_usd") or 0.0)
        latest_decision = latest_by_id.get(spec.id)
        excess_usd = opt_finite_float(prof.get("excess_usd"))
        daily_by_day = _daily_excess_by_day(prof)
        block_reason = _leader_block_reason(spec, audit, daily_by_day)
        if block_reason is None and excess_usd is not None:
            leader_candidates.append((spec.id, excess_usd, daily_by_day))
        if arm == BASELINE_ARM:
            delta_vs_base = 0.0 if excess_usd is not None else None
        elif daily_by_day and base_daily:
            common_days = set(daily_by_day) & set(base_daily)
            if common_days:
                delta_vs_base = round(sum(daily_by_day[d] - base_daily[d] for d in common_days), 2)
            else:
                delta_vs_base = (
                    round(excess_usd - base_excess, 2) if excess_usd is not None and base_excess is not None else None
                )
        else:
            delta_vs_base = (
                round(excess_usd - base_excess, 2) if excess_usd is not None and base_excess is not None else None
            )
        promo = dict_or_empty(row.get("promotion"))
        raw_model_id = getattr(spec.policy, "model_id", None) if spec.allocator == "ai_decision" else None
        participants.append(
            {
                "id": spec.id,
                "row_id": row_id,
                "arm": arm,
                "name": spec.name,
                "description": spec.description,
                "allocator": spec.allocator,
                "strategy_kind": getattr(spec.policy, "strategy_kind", spec.allocator),
                "model_id": str(raw_model_id) if raw_model_id else None,
                "model_label": _resolve_model_label(spec, latest_decision, solo_model_map, solo_labels),
                "cadence_hours": opt_finite_float(getattr(spec.policy, "cadence_hours", None)),
                "is_baseline": arm == BASELINE_ARM,
                "status": str(row.get("status") or ("enabled" if spec.enabled else "paused")),
                **_period_stats(prof, row),
                "excess_usd": round(excess_usd, 2) if excess_usd is not None else None,
                "delta_vs_baseline_usd": delta_vs_base,
                "delta_ci95_usd": [round(float(v), 2) for v in ci] if isinstance(ci, list) and len(ci) == 2 else None,
                "max_drawdown_pct": opt_finite_float(prof.get("max_drawdown_pct"))
                if prof.get("max_drawdown_pct") is not None
                else opt_finite_float(row.get("max_drawdown_pct")),
                "double_cost_excess_usd": opt_finite_float(prof.get("double_cost_excess_usd")),
                "hold_rate_pct": audit.get("hold_rate_pct"),
                "decisions_count": int(audit.get("decisions") or 0),
                "fallbacks": audit.get("fallbacks", 0),
                "provider_errors": audit.get("provider_errors", 0),
                "last_fallback_reason": audit.get("last_fallback_reason"),
                "leader_eligible": block_reason is None,
                "leader_block_reason": block_reason,
                "safety_violations": audit.get("safety_violations", 0),
                "api_cost_usd": audit.get("api_cost_usd", 0.0),
                "promotion_ready": bool(promo.get("ready", False)),
                "promotion_days": int(opt_finite_float(promo.get("days")) or 0),
                "latest_decision": latest_decision,
                "recent_decisions": audit.get("recent_decisions", []),
            }
        )

    leader_id, leader_score_usd, leader_window_days = _pick_leader(leader_candidates)
    return {
        "cohort": AI_ARENA_COHORT,
        **({"cohort_reset_ms": cohort_reset_ms} if cohort_reset_ms is not None else {}),
        "status": str(summary_doc.get("status") or "collecting"),
        "days": int(opt_finite_float(paired.get("days")) or 0),
        "review_days": REVIEW_DAYS,
        "baseline_arm": BASELINE_ARM,
        "leader_id": leader_id,
        "leader_score_usd": leader_score_usd,
        "leader_window_days": leader_window_days,
        "total_api_cost_usd": round(total_api_cost, 4),
        "episodes_recorded": _count_episodes(data_root),
        "participants": participants,
    }
