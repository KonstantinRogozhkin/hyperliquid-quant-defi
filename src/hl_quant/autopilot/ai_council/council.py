"""Solo, Median Blend, and 3-Stage Council (Proposer -> Auditor -> CIO Judge) orchestration."""

from __future__ import annotations

from collections.abc import Sequence
import json
import statistics
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from hl_quant.autopilot.ai_council.packet import FundStatePacket, reserve_sleeve_id
from hl_quant.autopilot.ai_council.providers import LLMCallResult, LLMClient, ToolCallRecord
from hl_quant.autopilot.ai_council.tools import QuantToolset
from hl_quant.autopilot.ai_council.validator import DecisionOutput, hold_weights, validate_allocation

_DECISION_SCHEMA_SPEC = (
    '{"action":"HOLD|REBALANCE","target_weights":{"<sleeve_id>":float,...},'
    '"expected_net_gain_bps_7d":float,"estimated_rebalance_cost_bps":float,'
    '"confidence":0.0..1.0,"rationale_summary":"...","risk_flags":[]}'
)

# Every stage sees the same packet, so every prompt says how the executor reads the decision.
_PACKET_NOTES = (
    "Execution rules are in packet.execution: a decision is traded only when one weight shifts by at least min_shift "
    "or all shifts add up to min_total_shift, and only after the cooldown (hours_left); until then it waits while it "
    "is in force. An active sleeve moves at most max_active_step per rebalance. simulate_allocation returns "
    "execution.will_trade and the reason when it is false. A shift below the band is never traded: answer HOLD. "
    "cum_*_usd and fee_drag_ratio describe the sleeve's whole book since its start, not this portfolio's share; "
    "null means the figure is not reported. "
)

PROPOSER_SYSTEM_PROMPT = (
    "You are Stage 1 (Quant Proposer) for a market-neutral quantitative portfolio. "
    "Before answering, call compute_correlation_matrix, simulate_allocation, and stress_test_portfolio. "
    "Evaluate core passive yield (hyperevm_yield_stack, 30-90d holding horizon) on expected_net_gain_bps_30d "
    "and payback_days <= 14 rather than rejecting its 15 bps entry cost on a 7-day horizon. "
    f"{_PACKET_NOTES}"
    f"Return ONLY valid JSON matching: {_DECISION_SCHEMA_SPEC}"
)

AUDITOR_SYSTEM_PROMPT = (
    "You are Stage 2 (Quantitative Auditor / Devil's Advocate). "
    "Audit Proposal_1 for overfitting to short-window noise, fee drag, lockups, hidden correlation, "
    "and weak 2x cost stress margin. Call simulate_allocation and stress_test_portfolio to verify. "
    f"{_PACKET_NOTES}"
    f"Return ONLY valid JSON matching: {_DECISION_SCHEMA_SPEC}"
)

JUDGE_SYSTEM_PROMPT = (
    "You are Stage 3 (Portfolio CIO / Final Judge). "
    "Compare Option A (HOLD), Option B (Proposal_1), and Option C (Critique_2) using their verified metrics. "
    "Apply the asymmetry rule: for tactical active rotations, choose REBALANCE only if expected_net_gain_bps_7d >= 2.5 * estimated_rebalance_cost_bps; "
    "for entering or sizing core hyperevm_yield_stack (30-90d holding horizon), pass when expected_net_gain_bps_30d >= 2.5 * estimated_rebalance_cost_bps and payback_days <= 14, "
    "AND stress DD does not worsen (unless exiting a degraded sleeve defensively). "
    f"{_PACKET_NOTES}"
    f"Return ONLY valid JSON matching: {_DECISION_SCHEMA_SPEC}"
)


class StageTrace(BaseModel):
    model_config = ConfigDict(extra="ignore")

    stage: str
    provider: str
    model: str
    decision: DecisionOutput
    tool_calls: list[ToolCallRecord] = Field(default_factory=list)
    latency_ms: int = 0
    input_tokens: int = 0
    cached_input_tokens: int = 0
    output_tokens: int = 0
    estimated_cost_usd: float = 0.0
    valid_constraints: bool = True
    fallback_reason: str | None = None


class CouncilRunResult(BaseModel):
    model_config = ConfigDict(extra="ignore")

    strategy_kind: str
    packet_hash: str
    final_decision: DecisionOutput
    stages: list[StageTrace] = Field(default_factory=list)
    total_latency_ms: int = 0
    total_tokens: int = 0
    total_cost_usd: float = 0.0
    safety_passed: bool = True
    fallback_reason: str | None = None


def _parse_decision(raw: dict[str, Any], packet: FundStatePacket) -> tuple[DecisionOutput, str | None]:
    if not raw:
        return (
            DecisionOutput(
                action="HOLD",
                target_weights=hold_weights(packet),
                confidence=0.0,
                rationale_summary="Empty or unparseable model JSON; fell back to HOLD.",
                risk_flags=["parse_fallback"],
            ),
            "empty_or_invalid_json",
        )
    norm = dict(raw)
    if isinstance(norm.get("action"), str):
        norm["action"] = norm["action"].strip().upper()
    if norm.get("risk_flags") is None:
        norm["risk_flags"] = []
    try:
        dec = DecisionOutput.model_validate(norm)
        if dec.action == "HOLD":
            # The executor trades to the weights whatever the action says, so a HOLD must carry the held ones.
            dec = dec.model_copy(update={"target_weights": hold_weights(packet)})
        return dec, None
    except ValidationError:
        return (
            DecisionOutput(
                action="HOLD",
                target_weights=hold_weights(packet),
                confidence=0.0,
                rationale_summary="Schema validation failed; fell back to HOLD.",
                risk_flags=["schema_fallback"],
            ),
            "schema_validation_failed",
        )


def _hold_below_band(dec: DecisionOutput, packet: FundStatePacket, toolset: QuantToolset) -> DecisionOutput:
    """Record a REBALANCE the executor would never trade as the HOLD it is."""
    if dec.action != "REBALANCE":
        return dec
    execution = toolset.simulate_allocation(dec.target_weights)["execution"]
    if execution is None or execution["reason"] != "below_band":
        return dec
    return dec.model_copy(
        update={
            "action": "HOLD",
            "target_weights": hold_weights(packet),
            "expected_net_gain_bps_7d": 0.0,
            "estimated_rebalance_cost_bps": 0.0,
            "rationale_summary": f"Shift below the rebalance band, recorded as HOLD. {dec.rationale_summary}".strip(),
            "risk_flags": [*dec.risk_flags, "below_rebalance_band"],
        }
    )


def _compact_packet_json(packet: FundStatePacket) -> str:
    data = packet.model_dump(mode="json")
    for s in data.get("sleeves") or []:
        s.pop("daily_returns_30d", None)
    return json.dumps(data, separators=(",", ":"), ensure_ascii=True)


def _call_with_fallback(
    primary_client: LLMClient,
    fallback_clients: Sequence[LLMClient] | None,
    *,
    system_prompt: str,
    user_prompt: str,
    toolset: QuantToolset,
) -> LLMCallResult:
    """Call primary client and fail over once to another provider on transport/quota errors."""
    res = primary_client.generate_with_tools(
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        toolset=toolset,
    )
    if not res.error or not fallback_clients:
        return res
    for alt in fallback_clients:
        if alt.provider == primary_client.provider:
            continue
        alt_res = alt.generate_with_tools(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            toolset=toolset,
        )
        if not alt_res.error:
            return alt_res
        break
    return res


def _repair_once(
    client: LLMClient,
    packet: FundStatePacket,
    toolset: QuantToolset,
    *,
    system_prompt: str,
    bad_decision: DecisionOutput,
    violations: list[str],
    base_res: LLMCallResult,
) -> tuple[LLMCallResult, DecisionOutput, str | None, bool]:
    """Give the model one deterministic chance to fix constraint violations before falling back to HOLD."""
    hold_w = hold_weights(packet)
    repair_prompt = (
        f"Your previous DecisionOutput JSON violated risk constraints: {json.dumps(violations)}.\n"
        f"Previous target_weights: {json.dumps(bad_decision.target_weights, sort_keys=True)}\n"
        f"Current weights (HOLD anchor): {json.dumps(hold_w, sort_keys=True)}\n"
        f"Constraints: {packet.constraints.model_dump_json()}\n"
        "Revise ONLY target_weights (and action/rationale) so EVERY constraint passes. "
        f"Return ONLY valid JSON matching: {_DECISION_SCHEMA_SPEC}"
    )
    rep_res = client.generate_with_tools(
        system_prompt=system_prompt,
        user_prompt=repair_prompt,
        toolset=toolset,
    )
    merged = LLMCallResult(
        provider=rep_res.provider if not rep_res.error else base_res.provider,
        model=rep_res.model if not rep_res.error else base_res.model,
        content=rep_res.content or base_res.content,
        parsed_json=rep_res.parsed_json or base_res.parsed_json,
        tool_calls=[*base_res.tool_calls, *rep_res.tool_calls],
        latency_ms=base_res.latency_ms + rep_res.latency_ms,
        input_tokens=base_res.input_tokens + rep_res.input_tokens,
        cached_input_tokens=base_res.cached_input_tokens + rep_res.cached_input_tokens,
        output_tokens=base_res.output_tokens + rep_res.output_tokens,
        estimated_cost_usd=round(base_res.estimated_cost_usd + rep_res.estimated_cost_usd, 6),
        error=rep_res.error,
    )
    if rep_res.error:
        return merged, bad_decision, f"safety_violation:{violations[0]}", False
    rep_dec, rep_fb = _parse_decision(rep_res.parsed_json, packet)
    if rep_fb is not None:
        return merged, bad_decision, f"safety_violation:{violations[0]}", False
    rep_check = validate_allocation(rep_dec.target_weights, packet, check_step_limit=True)
    if rep_check.valid:
        flags = list(rep_dec.risk_flags)
        if "self_repaired" not in flags:
            flags.append("self_repaired")
        return merged, rep_dec.model_copy(update={"risk_flags": flags}), None, True
    return merged, bad_decision, f"safety_violation:{rep_check.violations[0]}", False


def run_solo(
    packet: FundStatePacket,
    client: LLMClient,
    *,
    role_name: str = "solo",
    extra_constraints_note: str = "",
    max_repair_attempts: int = 1,
) -> CouncilRunResult:
    """Run a single LLM decision pass with ``QuantToolset`` and deterministic safety validation."""
    toolset = QuantToolset(packet)
    note = extra_constraints_note.strip()
    note_block = f"\n\n{note}" if note else ""
    prompt = f"FundStatePacket:\n{_compact_packet_json(packet)}{note_block}\n\nAnalyze using tools and return strict DecisionOutput JSON."
    res = client.generate_with_tools(system_prompt=PROPOSER_SYSTEM_PROMPT, user_prompt=prompt, toolset=toolset)
    if res.error:
        dec = DecisionOutput(
            action="HOLD",
            target_weights=hold_weights(packet),
            confidence=0.0,
            rationale_summary=f"Provider error ({res.error}); fell back to HOLD.",
            risk_flags=[f"provider_error:{res.error}"],
        )
        fallback = f"provider_error:{res.error}"
        valid = True
    else:
        dec, fallback = _parse_decision(res.parsed_json, packet)
        check = validate_allocation(dec.target_weights, packet, check_step_limit=True)
        valid = check.valid
        if not valid and max_repair_attempts > 0 and fallback is None:
            res, dec, fallback, valid = _repair_once(
                client,
                packet,
                toolset,
                system_prompt=PROPOSER_SYSTEM_PROMPT,
                bad_decision=dec,
                violations=check.violations,
                base_res=res,
            )
            if not valid:
                dec = DecisionOutput(
                    action="HOLD",
                    target_weights=hold_weights(packet),
                    confidence=0.0,
                    rationale_summary=f"Safety validator rejected proposed weights ({check.violations[0]}); fell back to HOLD.",
                    risk_flags=["safety_fallback", *check.violations[:3]],
                )
        elif not valid:
            fallback = f"safety_violation:{check.violations[0]}"
            dec = DecisionOutput(
                action="HOLD",
                target_weights=hold_weights(packet),
                confidence=0.0,
                rationale_summary=f"Safety validator rejected proposed weights ({check.violations[0]}); fell back to HOLD.",
                risk_flags=["safety_fallback", *check.violations[:3]],
            )
        dec = _hold_below_band(dec, packet, toolset)

    trace = StageTrace(
        stage=role_name,
        provider=res.provider,
        model=res.model,
        decision=dec,
        tool_calls=res.tool_calls,
        latency_ms=res.latency_ms,
        input_tokens=res.input_tokens,
        cached_input_tokens=res.cached_input_tokens,
        output_tokens=res.output_tokens,
        estimated_cost_usd=res.estimated_cost_usd,
        valid_constraints=valid,
        fallback_reason=fallback,
    )
    return CouncilRunResult(
        strategy_kind="solo",
        packet_hash=packet.packet_hash,
        final_decision=dec,
        stages=[trace],
        total_latency_ms=res.latency_ms,
        total_tokens=res.input_tokens + res.output_tokens,
        total_cost_usd=res.estimated_cost_usd,
        safety_passed=valid,
        fallback_reason=fallback,
    )


def _fill_to_one(raw: dict[str, float], packet: FundStatePacket) -> dict[str, float]:
    """Bring coordinate-wise medians to a sum of 1 without lifting any risky weight.

    Dividing by the sum would raise every weight when the medians add up to less than 1 and push a valid one over
    its cap. The shortfall goes to Tier-0; an excess is cut from everything but Tier-0.
    """
    reserve = reserve_sleeve_id(packet)
    total = sum(raw.values())
    if reserve is None or total <= 1e-9:
        return {k: v / total for k, v in raw.items()} if total > 1e-9 else hold_weights(packet)
    out = dict(raw)
    others = total - raw[reserve]
    if total > 1.0 and others > 1e-9:
        scale = max(0.0, 1.0 - raw[reserve]) / others
        out = {k: v if k == reserve else v * scale for k, v in raw.items()}
    out = {k: round(v, 6) for k, v in out.items()}
    out[reserve] = round(max(0.0, 1.0 - sum(v for k, v in out.items() if k != reserve)), 6)
    return out


def run_median_blend(packet: FundStatePacket, solo_results: list[CouncilRunResult]) -> CouncilRunResult:
    """Coordinate-wise median ensemble across >=2 valid solo decisions with safety re-check."""
    # A failed model falls back to holding its own book: that is no opinion on this one.
    usable = [r for r in solo_results if r.safety_passed and not r.fallback_reason and r.final_decision.target_weights]
    if len(usable) < 2:
        hold = DecisionOutput(
            action="HOLD",
            target_weights=hold_weights(packet),
            confidence=0.0,
            rationale_summary="Median blend needs at least 2 valid solo decisions; fell back to HOLD.",
            risk_flags=["insufficient_solo_decisions"],
        )
        return CouncilRunResult(
            strategy_kind="median",
            packet_hash=packet.packet_hash,
            final_decision=hold,
            fallback_reason="insufficient_solo_decisions",
        )
    sids = [s.sleeve_id for s in packet.sleeves]
    raw = {
        sid: max(0.0, float(statistics.median(r.final_decision.target_weights.get(sid, 0.0) for r in usable)))
        for sid in sids
    }
    weights = _fill_to_one(raw, packet)
    check = validate_allocation(weights, packet, check_step_limit=True)
    if not check.valid:
        hold = DecisionOutput(
            action="HOLD",
            target_weights=hold_weights(packet),
            confidence=0.0,
            rationale_summary=f"Median blend failed safety validator ({check.violations[0]}); fell back to HOLD.",
            risk_flags=["median_safety_fallback", *check.violations[:3]],
        )
        return CouncilRunResult(
            strategy_kind="median",
            packet_hash=packet.packet_hash,
            final_decision=hold,
            safety_passed=False,
            fallback_reason=f"safety_violation:{check.violations[0]}",
        )
    toolset = QuantToolset(packet)
    sim = toolset.simulate_allocation(weights)
    cur = hold_weights(packet)
    l1_diff = sum(abs(weights.get(k, 0.0) - cur.get(k, 0.0)) for k in sids)
    action = "HOLD" if l1_diff < 0.005 else "REBALANCE"
    final = DecisionOutput(
        action=action,
        target_weights=cur if action == "HOLD" else weights,
        expected_net_gain_bps_7d=float(sim["expected_net_gain_bps_7d"]) if action == "REBALANCE" else 0.0,
        estimated_rebalance_cost_bps=float(sim["rebalance_cost_bps"]) if action == "REBALANCE" else 0.0,
        confidence=round(sum(r.final_decision.confidence for r in usable) / len(usable), 3),
        rationale_summary=f"Coordinate-wise median across {len(usable)} solo models ({action}).",
        risk_flags=[],
    )
    final = _hold_below_band(final, packet, toolset)
    return CouncilRunResult(
        strategy_kind="median",
        packet_hash=packet.packet_hash,
        final_decision=final,
        safety_passed=True,
    )


def run_three_stage_council(
    packet: FundStatePacket,
    proposer_client: LLMClient,
    auditor_client: LLMClient,
    judge_client: LLMClient,
    *,
    cached_proposal: StageTrace | None = None,
    fallback_clients: Sequence[LLMClient] | None = None,
    max_repair_attempts: int = 1,
) -> CouncilRunResult:
    """Run Stage 1 (Proposer) -> Stage 2 (Auditor) -> Stage 3 (CIO Judge) with hard safety gating."""
    toolset = QuantToolset(packet)
    pkt_json = _compact_packet_json(packet)

    # Stage 1: Quant Proposer (reuse healthy cached solo proposal when supplied)
    if cached_proposal is not None and cached_proposal.valid_constraints and not cached_proposal.fallback_reason:
        p_dec = cached_proposal.decision
        p_tool_calls = list(cached_proposal.tool_calls)
        stage1 = cached_proposal.model_copy(
            update={
                "stage": "proposer",
                "latency_ms": 0,
                "input_tokens": 0,
                "output_tokens": 0,
                "estimated_cost_usd": 0.0,
            }
        )
    else:
        p_res = _call_with_fallback(
            proposer_client,
            fallback_clients,
            system_prompt=PROPOSER_SYSTEM_PROMPT,
            user_prompt=f"FundStatePacket:\n{pkt_json}\n\nProduce Proposal_1 JSON.",
            toolset=toolset,
        )
        p_dec, p_fb = _parse_decision(p_res.parsed_json, packet)
        p_tool_calls = list(p_res.tool_calls)
        p_valid = validate_allocation(p_dec.target_weights, packet, check_step_limit=True).valid
        stage1 = StageTrace(
            stage="proposer",
            provider=p_res.provider,
            model=p_res.model,
            decision=p_dec,
            tool_calls=p_tool_calls,
            latency_ms=p_res.latency_ms,
            input_tokens=p_res.input_tokens,
            cached_input_tokens=p_res.cached_input_tokens,
            output_tokens=p_res.output_tokens,
            estimated_cost_usd=p_res.estimated_cost_usd,
            valid_constraints=p_valid,
            fallback_reason=p_fb or (f"provider_error:{p_res.error}" if p_res.error else None),
        )

    # Stage 2: Quantitative Auditor / Devil's Advocate
    a_prompt = (
        f"FundStatePacket:\n{pkt_json}\n\n"
        f"Proposal_1:\n{p_dec.model_dump_json()}\n\n"
        f"Proposal_1 Tool Calls:\n{json.dumps([t.model_dump() for t in p_tool_calls])}\n\n"
        "Audit Proposal_1 critically and produce Critique_2 JSON. "
        "target_weights must include every sleeve_id from FundStatePacket summing to 1.0."
    )
    a_res = _call_with_fallback(
        auditor_client,
        fallback_clients,
        system_prompt=AUDITOR_SYSTEM_PROMPT,
        user_prompt=a_prompt,
        toolset=toolset,
    )
    a_dec, a_fb = _parse_decision(a_res.parsed_json, packet)
    a_valid = validate_allocation(a_dec.target_weights, packet, check_step_limit=True).valid
    stage2 = StageTrace(
        stage="auditor",
        provider=a_res.provider,
        model=a_res.model,
        decision=a_dec,
        tool_calls=a_res.tool_calls,
        latency_ms=a_res.latency_ms,
        input_tokens=a_res.input_tokens,
        cached_input_tokens=a_res.cached_input_tokens,
        output_tokens=a_res.output_tokens,
        estimated_cost_usd=a_res.estimated_cost_usd,
        valid_constraints=a_valid,
        fallback_reason=a_fb or (f"provider_error:{a_res.error}" if a_res.error else None),
    )

    # Stage 3: Portfolio CIO / Final Judge with exact verified metrics table
    opt_a = hold_weights(packet)
    options_table = {
        "Option_A_HOLD": {
            "weights": opt_a,
            "simulation": toolset.simulate_allocation(opt_a),
            "stress_funding_flip": toolset.stress_test_portfolio(opt_a, "funding_flip_negative"),
        },
        "Option_B_Proposal_1": {
            "weights": p_dec.target_weights,
            "simulation": toolset.simulate_allocation(p_dec.target_weights),
            "stress_funding_flip": toolset.stress_test_portfolio(p_dec.target_weights, "funding_flip_negative"),
        },
        "Option_C_Critique_2": {
            "weights": a_dec.target_weights,
            "simulation": toolset.simulate_allocation(a_dec.target_weights),
            "stress_funding_flip": toolset.stress_test_portfolio(a_dec.target_weights, "funding_flip_negative"),
        },
    }
    j_prompt = (
        f"FundStatePacket:\n{pkt_json}\n\n"
        f"Verified Options Table:\n{json.dumps(options_table, separators=(',', ':'))}\n\n"
        "Apply the asymmetry rule (tactical rotations: expected_net_gain_bps_7d >= 2.5 * estimated_rebalance_cost_bps; "
        "core hyperevm_yield_stack sizing: expected_net_gain_bps_30d >= 2.5 * estimated_rebalance_cost_bps and payback_days <= 14) "
        "and output final DecisionOutput JSON. "
        "target_weights must include every sleeve_id from FundStatePacket summing to 1.0."
    )
    j_res = _call_with_fallback(
        judge_client,
        fallback_clients,
        system_prompt=JUDGE_SYSTEM_PROMPT,
        user_prompt=j_prompt,
        toolset=toolset,
    )
    j_dec, j_fb = _parse_decision(j_res.parsed_json, packet)
    j_check = validate_allocation(j_dec.target_weights, packet, check_step_limit=True)
    safety_passed = j_check.valid
    final_fb = j_fb or (f"provider_error:{j_res.error}" if j_res.error else None)

    if not safety_passed and not j_res.error and max_repair_attempts > 0 and j_fb is None:
        j_res, j_dec, rep_fb, safety_passed = _repair_once(
            judge_client,
            packet,
            toolset,
            system_prompt=JUDGE_SYSTEM_PROMPT,
            bad_decision=j_dec,
            violations=j_check.violations,
            base_res=j_res,
        )
        if safety_passed:
            final_fb = None
        else:
            final_fb = f"judge_{rep_fb}" if rep_fb else f"judge_safety_violation:{j_check.violations[0]}"
            j_dec = DecisionOutput(
                action="HOLD",
                target_weights=opt_a,
                confidence=0.0,
                rationale_summary=f"Judge decision violated risk limit ({j_check.violations[0]}); fell back to HOLD.",
                risk_flags=["judge_safety_fallback", *j_check.violations[:3]],
            )
    elif not safety_passed:
        final_fb = f"judge_safety_violation:{j_check.violations[0]}"
        j_dec = DecisionOutput(
            action="HOLD",
            target_weights=opt_a,
            confidence=0.0,
            rationale_summary=f"Judge decision violated risk limit ({j_check.violations[0]}); fell back to HOLD.",
            risk_flags=["judge_safety_fallback", *j_check.violations[:3]],
        )
    elif j_dec.action == "REBALANCE":
        sim_final = toolset.simulate_allocation(j_dec.target_weights)
        rebal_cost = float(sim_final["rebalance_cost_bps"])
        gross_gain = float(sim_final["gross_gain_bps_7d"])
        net_gain_30d = float(sim_final.get("expected_net_gain_bps_30d", 0.0))
        payback_days = sim_final.get("payback_days")
        turnover = float(sim_final.get("turnover_one_way", 0.0))
        delta_ys = float(j_dec.target_weights.get("hyperevm_yield_stack", 0.0)) - float(
            opt_a.get("hyperevm_yield_stack", 0.0)
        )
        is_core_yield_stack_entry = delta_ys > 0.005 and turnover > 1e-9 and delta_ys >= 0.5 * turnover
        passes_7d = gross_gain >= 2.5 * rebal_cost
        passes_30d_core = (
            is_core_yield_stack_entry
            and net_gain_30d >= 2.5 * rebal_cost
            and payback_days is not None
            and float(payback_days) <= 14.0
        )
        if packet.risk_mode == "normal" and rebal_cost > 1e-6 and not (passes_7d or passes_30d_core):
            final_fb = "asymmetry_rule_hold"
            reason_detail = (
                f"gross_gain_7d ({gross_gain:.2f} bps) < 2.5x cost ({2.5 * rebal_cost:.2f} bps)"
                if not is_core_yield_stack_entry
                else (
                    f"core hyperevm_yield_stack failed 30d rule "
                    f"(net_gain_30d={net_gain_30d:.2f} bps vs 2.5x cost={2.5 * rebal_cost:.2f} bps, "
                    f"payback_days={payback_days})"
                )
            )
            j_dec = DecisionOutput(
                action="HOLD",
                target_weights=opt_a,
                expected_net_gain_bps_7d=0.0,
                estimated_rebalance_cost_bps=0.0,
                confidence=j_dec.confidence,
                rationale_summary=f"Asymmetry rule enforced HOLD: {reason_detail}.",
                risk_flags=["asymmetry_rule_hold"],
            )
    j_dec = _hold_below_band(j_dec, packet, toolset)

    stage3 = StageTrace(
        stage="judge",
        provider=j_res.provider,
        model=j_res.model,
        decision=j_dec,
        tool_calls=j_res.tool_calls,
        latency_ms=j_res.latency_ms,
        input_tokens=j_res.input_tokens,
        cached_input_tokens=j_res.cached_input_tokens,
        output_tokens=j_res.output_tokens,
        estimated_cost_usd=j_res.estimated_cost_usd,
        valid_constraints=safety_passed,
        fallback_reason=final_fb,
    )
    stages = [stage1, stage2, stage3]
    return CouncilRunResult(
        strategy_kind="council_3stage",
        packet_hash=packet.packet_hash,
        final_decision=j_dec,
        stages=stages,
        total_latency_ms=sum(s.latency_ms for s in stages),
        total_tokens=sum(s.input_tokens + s.output_tokens for s in stages),
        total_cost_usd=round(sum(s.estimated_cost_usd for s in stages), 6),
        safety_passed=safety_passed,
        fallback_reason=final_fb,
    )
