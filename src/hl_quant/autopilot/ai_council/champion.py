"""Deterministic offline Champion meta-selector for the ``ai_arena`` cohort.

Reads the rolling leaderboard summary (``hl_portfolios/ai_arena.json``), each candidate's latest
validated decision (``decisions/<id>/latest.json``), and audit safety counts (``audit.jsonl``).
Zero network calls and zero LLM calls. Applies strict eligibility filters (min days, zero safety
violations, max drawdown, positive 2x-cost excess, strictly beats baseline arm ``A``) plus
anti-whiplash hysteresis, switch cooldown, and multi-tick confirmation before rotating incumbent.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import islice
import math
from pathlib import Path
from typing import Any

from hl_quant.autopilot.ai_council.providers import DEFAULT_MODELS, parse_model_spec_with_effort
from hl_quant.autopilot.portfolios.allocators import AiDecisionPolicy
from hl_quant.autopilot.portfolios.cohort import AI_ARENA_COHORT
from hl_quant.autopilot.portfolios.spec import PortfolioSpec
from hl_quant.common.env import env_str
from hl_quant.common.io import dict_or_empty, read_json_safe, write_json_atomic
from hl_quant.common.jsonl_log import iter_jsonl_reverse
from hl_quant.common.num import as_int, opt_finite_float
from hl_quant.common.portfolio_store import cohort_summary_path

BASELINE_ARM = "A"
COUNCIL_DIR = "hl_ai_council"
DECISIONS_SUBDIR = "decisions"

_PROVIDER_MODEL_ENV: dict[str, str] = {
    "gemini": "HL_AI_COUNCIL_GEMINI_MODEL",
    "claude": "HL_AI_COUNCIL_CLAUDE_MODEL",
    "gpt": "HL_AI_COUNCIL_GPT_MODEL",
}


@dataclass(frozen=True)
class ChampionSelectionResult:
    selected_portfolio_id: str | None
    selected_model_label: str
    weights: dict[str, float]
    action: str
    fallback_reason: str | None
    reason: str
    champion_meta: dict[str, Any]
    state: dict[str, Any]


@dataclass(frozen=True)
class _EligibleCandidate:
    portfolio_id: str
    arm: str
    model_label: str
    weights: dict[str, float]
    action: str
    excess_usd: float
    double_cost_excess_usd: float
    max_drawdown_pct: float
    days: int
    from_last_good: bool = False


def _state_path(data_root: Path, portfolio_id: str) -> Path:
    return Path(data_root) / COUNCIL_DIR / DECISIONS_SUBDIR / portfolio_id / "champion_state.json"


def _decision_path(data_root: Path, portfolio_id: str) -> Path:
    return Path(data_root) / COUNCIL_DIR / DECISIONS_SUBDIR / portfolio_id / "latest.json"


def _audit_path(data_root: Path, portfolio_id: str) -> Path:
    return Path(data_root) / COUNCIL_DIR / DECISIONS_SUBDIR / portfolio_id / "audit.jsonl"


def _normalize_weights(raw: dict[str, float]) -> dict[str, float]:
    clean = {str(k): max(0.0, float(v)) for k, v in raw.items()}
    total = sum(clean.values())
    if total <= 1e-12:
        return {"tier0_lending_reserve": 1.0}
    return {k: v / total for k, v in clean.items()}


def _base_weights(policy: AiDecisionPolicy) -> dict[str, float]:
    if policy.base_weights:
        return _normalize_weights(dict(policy.base_weights))
    return {"tier0_lending_reserve": 1.0}


# How long an incumbent without a usable decision (provider error, expired answer) keeps its place.
INCUMBENT_OUTAGE_GRACE_MS = 48 * 3_600_000


CRITICAL_SAFETY_VIOLATION_TOKENS: tuple[str, ...] = (
    "quarantined_sleeve",
    "active_sleeve_above_cap",
    "xs_cap_exceeded",
    "cta_cap_exceeded",
    "coin_cap_exceeded",
    "net_delta_cap_exceeded",
    "min_tier0_violated",
    "max_yield_stack_exceeded",
    "lockup_violation",
    "freeze_mode_risk_increase",
    "defensive_mode_risk_increase",
)

SOFT_SAFETY_VIOLATION_TOKENS: tuple[str, ...] = (
    "step_limit_exceeded",
    "weights_sum_out_of_bounds",
)


def _is_soft_only_safety_violation(fallback_reason: Any) -> bool:
    reason = str(fallback_reason or "").strip().lower()
    if not reason:
        return False
    if any(tok in reason for tok in CRITICAL_SAFETY_VIOLATION_TOKENS):
        return False
    return any(tok in reason for tok in SOFT_SAFETY_VIOLATION_TOKENS)


def _count_safety_violations(data_root: Path, portfolio_id: str, *, min_ts_ms: int = 0) -> int:
    """Violations since ``min_ts_ms``, the start of the Arena's period: the same decisions the page counts."""
    violations = 0
    # The rotated file counts too, or a rotation would clear an arm's violations.
    for doc in islice(iter_jsonl_reverse(_audit_path(data_root, portfolio_id)), 500):
        if as_int(doc.get("generated_at_ms")) < min_ts_ms:
            continue
        if not bool(doc.get("safety_passed", True)):
            if _is_soft_only_safety_violation(doc.get("fallback_reason")):
                continue
            violations += 1
    return violations


def _parse_candidate_weights(raw_weights: Any) -> dict[str, float] | None:
    if not isinstance(raw_weights, dict) or not raw_weights:
        return None
    clean: dict[str, float] = {}
    for key, val in raw_weights.items():
        try:
            fval = float(val)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(fval) or fval < -1e-9:
            return None
        clean[str(key)] = max(0.0, fval)
    total = sum(clean.values())
    if not (0.99 <= total <= 1.01):
        return None
    return {k: v / total for k, v in clean.items()}


def _format_model_spec(model_id: str | None) -> str:
    if not model_id:
        return "LLM"
    prov, explicit, effort = parse_model_spec_with_effort(model_id)
    if explicit:
        return f"{explicit}@{effort}" if effort else explicit
    env_name = _PROVIDER_MODEL_ENV.get(prov)
    default_model = DEFAULT_MODELS.get(prov, prov)
    resolved = (env_str(env_name, default_model) or default_model) if env_name else default_model
    return f"{resolved}@{effort}" if effort else resolved


def _candidate_model_label(spec: PortfolioSpec, doc: dict[str, Any]) -> str:
    stages = doc.get("stages") or []
    stage_models = [
        str(st.get("model") or "").strip()
        for st in stages
        if isinstance(st, dict) and str(st.get("model") or "").strip()
    ]
    kind = str(getattr(spec.policy, "strategy_kind", "solo") or "solo")
    if stage_models:
        if kind == "council_3stage":
            return " → ".join(stage_models)
        if kind == "median":
            return f"Median ({', '.join(stage_models)})"
        return stage_models[0]
    if kind == "council_3stage":
        configured = getattr(spec.policy, "stage_models", ()) or ()
        if configured:
            return " → ".join(_format_model_spec(m) for m in configured)
    if kind == "median":
        return "Median Blend"
    return _format_model_spec(getattr(spec.policy, "model_id", None))


def _evaluate_candidate(
    data_root: Path,
    spec: PortfolioSpec,
    *,
    portfolio_id: str,
    policy: AiDecisionPolicy,
    profiles: dict[str, Any],
    base_excess_usd: float | None,
    base_double_cost_usd: float | None,
    now_ms: int,
    period_start_ms: int = 0,
    last_good: dict[str, Any] | None = None,
) -> tuple[_EligibleCandidate | None, bool]:
    """Return ``(candidate_or_none, had_min_days)`` for one arena arm.

    ``last_good`` (the incumbent only) is its last usable decision. It stands in while the arm has no fresh one:
    a timeout says nothing about the arm's results and must not cost it the title.
    """
    if (
        spec.cohort != AI_ARENA_COHORT
        or spec.allocator != "ai_decision"
        or spec.is_primary
        or not spec.enabled
        or not isinstance(spec.policy, AiDecisionPolicy)
        or spec.policy.strategy_kind == "champion"
        or spec.id == portfolio_id
    ):
        return None, False

    arm = str(spec.arm or "")
    prof = dict_or_empty(profiles.get(arm))
    daily_list = prof.get("daily_excess_usd")
    days = len(daily_list) if isinstance(daily_list, list) else 0
    if days < policy.champion_min_days:
        return None, False

    max_dd = opt_finite_float(prof.get("max_drawdown_pct"))
    double_cost = opt_finite_float(prof.get("double_cost_excess_usd"))
    excess_usd = opt_finite_float(prof.get("excess_usd"))
    if (
        max_dd is None
        or max_dd > policy.champion_max_drawdown_pct
        or double_cost is None
        or double_cost <= 0.0
        or excess_usd is None
    ):
        return None, True

    # Without the baseline nobody can be shown to beat it.
    if base_excess_usd is None or base_double_cost_usd is None:
        return None, True
    if not (excess_usd > base_excess_usd and double_cost > base_double_cost_usd):
        return None, True

    if _count_safety_violations(data_root, spec.id, min_ts_ms=period_start_ms) > 0:
        return None, True

    raw_doc = read_json_safe(_decision_path(data_root, spec.id))
    doc: dict[str, Any] = raw_doc if isinstance(raw_doc, dict) else {}
    # The weights of a provider-error HOLD are not the arm's own decision.
    usable = bool(doc) and not str(doc.get("fallback_reason") or "").startswith("provider_error")
    if usable and not bool(doc.get("safety_passed", False)):
        return None, True
    if now_ms > 0 and as_int(doc.get("valid_until_ms"), 0) <= now_ms:
        usable = False
    if not usable:
        if last_good is None:
            return None, True
        doc = {**last_good, "action": "HOLD"}
    weights = _parse_candidate_weights(doc.get("weights"))
    if weights is None:
        return None, True

    action_raw = str(doc.get("action") or "HOLD").strip().upper()
    action = action_raw if action_raw in {"HOLD", "REBALANCE"} else "HOLD"
    return (
        _EligibleCandidate(
            portfolio_id=spec.id,
            arm=arm,
            model_label=str(doc.get("model_label") or "") if not usable else _candidate_model_label(spec, doc),
            weights=weights,
            action=action,
            excess_usd=excess_usd,
            double_cost_excess_usd=double_cost,
            max_drawdown_pct=max_dd,
            days=days,
            from_last_good=not usable,
        ),
        True,
    )


def select_arena_champion(
    data_root: Path,
    *,
    portfolio_id: str,
    policy: AiDecisionPolicy,
    candidate_specs: list[PortfolioSpec],
    now_ms: int,
) -> ChampionSelectionResult:
    """Select the live ``ai_arena`` champion offline with strict anti-whiplash guards."""
    summary_doc = read_json_safe(cohort_summary_path(data_root, AI_ARENA_COHORT))
    summary_doc = summary_doc if isinstance(summary_doc, dict) else {}
    profiles = dict_or_empty(summary_doc.get("profiles"))

    base_prof = dict_or_empty(profiles.get(BASELINE_ARM))
    base_excess_usd = opt_finite_float(base_prof.get("excess_usd"))
    base_double_cost_usd = opt_finite_float(base_prof.get("double_cost_excess_usd"))

    prev_raw = read_json_safe(_state_path(data_root, portfolio_id))
    prev = prev_raw if isinstance(prev_raw, dict) else {}
    prev_incumbent_id = str(prev.get("incumbent_id") or "") or None
    prev_switched_at_ms = as_int(prev.get("switched_at_ms"), 0)
    prev_pending_id = str(prev.get("pending_challenger_id") or "") or None
    prev_pending_count = max(0, as_int(prev.get("pending_confirm_count"), 0))
    raw_last_good = prev.get("incumbent_last_good")
    last_good = raw_last_good if isinstance(raw_last_good, dict) else None
    if last_good is not None and now_ms - as_int(last_good.get("ts_ms"), 0) > INCUMBENT_OUTAGE_GRACE_MS:
        last_good = None

    eligible: list[_EligibleCandidate] = []
    any_met_min_days = False
    for spec in candidate_specs:
        cand, had_min_days = _evaluate_candidate(
            data_root,
            spec,
            portfolio_id=portfolio_id,
            policy=policy,
            profiles=profiles,
            base_excess_usd=base_excess_usd,
            base_double_cost_usd=base_double_cost_usd,
            now_ms=now_ms,
            period_start_ms=as_int(summary_doc.get("cohort_reset_ms")),
            last_good=last_good if spec.id == prev_incumbent_id else None,
        )
        if had_min_days:
            any_met_min_days = True
        if cand is not None:
            eligible.append(cand)

    eligible.sort(key=lambda c: (-c.double_cost_excess_usd, c.max_drawdown_pct, c.portfolio_id))
    eligible_by_id = {c.portfolio_id: c for c in eligible}

    selected: _EligibleCandidate | None = None
    reason: str
    new_incumbent_id: str | None
    new_switched_at_ms = prev_switched_at_ms
    new_pending_id: str | None = None
    new_pending_count = 0

    if not eligible:
        reason = "fallback_collecting" if not any_met_min_days else "fallback_below_baseline"
        new_incumbent_id = None
        new_switched_at_ms = 0
    elif prev_incumbent_id is None or prev_incumbent_id not in eligible_by_id:
        selected = eligible[0]
        reason = "initial_selection" if prev_incumbent_id is None else "incumbent_ineligible_failover"
        new_incumbent_id = selected.portfolio_id
        new_switched_at_ms = int(now_ms)
    else:
        inc = eligible_by_id[prev_incumbent_id]
        best = eligible[0]
        if best.portfolio_id == inc.portfolio_id:
            selected = inc
            reason = "incumbent_retained"
            new_incumbent_id = inc.portfolio_id
        else:
            cooldown_ms = int(round(max(0.0, policy.champion_cooldown_hours) * 3_600_000.0))
            cooldown_ok = (now_ms - prev_switched_at_ms) >= cooldown_ms
            margin_ok = (best.double_cost_excess_usd - inc.double_cost_excess_usd) >= policy.champion_hysteresis_usd
            if cooldown_ok and margin_ok:
                new_count = (prev_pending_count + 1) if prev_pending_id == best.portfolio_id else 1
                if new_count >= policy.champion_confirm_ticks:
                    selected = best
                    reason = "switched_to_challenger"
                    new_incumbent_id = best.portfolio_id
                    new_switched_at_ms = int(now_ms)
                else:
                    selected = inc
                    reason = "challenger_confirming"
                    new_incumbent_id = inc.portfolio_id
                    new_pending_id = best.portfolio_id
                    new_pending_count = new_count
            else:
                selected = inc
                reason = "hysteresis_or_cooldown_hold"
                new_incumbent_id = inc.portfolio_id

    state: dict[str, Any] = {
        "version": 1,
        "portfolio_id": portfolio_id,
        "incumbent_id": new_incumbent_id,
        "switched_at_ms": new_switched_at_ms,
        "pending_challenger_id": new_pending_id,
        "pending_confirm_count": new_pending_count,
        "last_reason": reason,
        "updated_at_ms": int(now_ms),
    }
    if selected is not None:
        state["incumbent_last_good"] = (
            last_good
            if selected.from_last_good
            else {"ts_ms": int(now_ms), "weights": dict(selected.weights), "model_label": selected.model_label}
        )
    write_json_atomic(_state_path(data_root, portfolio_id), state)

    if selected is None:
        meta: dict[str, Any] = {
            "selected_portfolio_id": None,
            "selected_model_label": "Base V2 (fallback)",
            "reason": reason,
            "incumbent_score_usd": None,
            "eligible_count": 0,
            "pending_challenger_id": None,
            "pending_confirm_count": 0,
        }
        return ChampionSelectionResult(
            selected_portfolio_id=None,
            selected_model_label="Base V2 (fallback)",
            weights=_base_weights(policy),
            action="HOLD",
            fallback_reason=reason,
            reason=reason,
            champion_meta=meta,
            state=state,
        )

    meta = {
        "selected_portfolio_id": selected.portfolio_id,
        "selected_model_label": selected.model_label,
        "reason": reason,
        "incumbent_score_usd": round(selected.double_cost_excess_usd, 2),
        "eligible_count": len(eligible),
        "pending_challenger_id": new_pending_id,
        "pending_confirm_count": new_pending_count,
    }
    return ChampionSelectionResult(
        selected_portfolio_id=selected.portfolio_id,
        selected_model_label=selected.model_label,
        weights=dict(selected.weights),
        action=selected.action,
        fallback_reason=None,
        reason=reason,
        champion_meta=meta,
        state=state,
    )


__all__ = ["ChampionSelectionResult", "select_arena_champion"]
