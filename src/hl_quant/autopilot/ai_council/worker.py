"""Async worker runner for ``ai_council_tick`` (completely decoupled from live portfolio ticks)."""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any, Literal

from hl_quant.autopilot.ai_council.champion import (
    ChampionSelectionResult,
    select_arena_champion,
)
from hl_quant.autopilot.ai_council.council import (
    CouncilRunResult,
    run_median_blend,
    run_solo,
    run_three_stage_council,
)
from hl_quant.autopilot.ai_council.packet import (
    build_fund_state_packet,
    read_book_ledgers,
    record_episode_snapshot,
)
from hl_quant.autopilot.ai_council.providers import (
    LLMClient,
    build_client_for_spec,
    build_configured_clients,
    parse_model_spec,
)
from hl_quant.autopilot.ai_council.validator import DecisionOutput
from hl_quant.autopilot.portfolios.allocators import AiDecisionPolicy
from hl_quant.autopilot.portfolios.cohort import AI_ARENA_COHORT
from hl_quant.autopilot.portfolios.runner import frozen_inputs, read_tick_snapshot
from hl_quant.autopilot.portfolios.spec import PortfolioSpec, load_portfolio_specs
from hl_quant.autopilot.tick_inputs import _read_tick_sleeves
from hl_quant.common.config_loader import default_config_root
from hl_quant.common.env import env_bool
from hl_quant.common.io import dict_or_empty, read_json_safe, write_json_atomic
from hl_quant.common.jsonl_log import append_jsonl
from hl_quant.common.num import as_int
from hl_quant.common.portfolio_store import portfolio_store
from hl_quant.hl_portfolio_netting import extract_sleeve_exposures_per_usd

COUNCIL_DIR = "hl_ai_council"
DECISIONS_SUBDIR = "decisions"


def _decision_path(data_root: Path, portfolio_id: str) -> Path:
    return Path(data_root) / COUNCIL_DIR / DECISIONS_SUBDIR / portfolio_id / "latest.json"


def _audit_path(data_root: Path, portfolio_id: str) -> Path:
    return Path(data_root) / COUNCIL_DIR / DECISIONS_SUBDIR / portfolio_id / "audit.jsonl"


_AUDIT_MAX_BYTES = 10 * 1024 * 1024


def _append_audit(path: Path, record: dict[str, Any]) -> None:
    append_jsonl(
        path,
        [json.dumps(record, ensure_ascii=True, separators=(",", ":"))],
        max_bytes=_AUDIT_MAX_BYTES,
        keep=2,
    )


def _packet_summary(packet: Any) -> dict[str, Any]:
    sleeve_apr_7d: dict[str, float] = {}
    sleeve_dd: dict[str, float] = {}
    for s in getattr(packet, "sleeves", ()) or ():
        w7 = (getattr(s, "windows", {}) or {}).get("7d")
        if w7 is not None:
            sleeve_apr_7d[s.sleeve_id] = round(float(getattr(w7, "apr_pct", 0.0)), 3)
            sleeve_dd[s.sleeve_id] = round(float(getattr(w7, "current_dd_pct", 0.0)), 3)
    return {
        "risk_mode": str(getattr(packet, "risk_mode", "normal")),
        "current_drawdown_pct": round(float(getattr(packet, "current_drawdown_pct", 0.0)), 4),
        "sleeve_apr_7d": sleeve_apr_7d,
        "sleeve_dd": sleeve_dd,
    }


def _should_skip_calm_tick(
    prev_doc: Any,
    packet: Any,
    *,
    now_ms: int,
    max_silent_hours: float = 24.0,
) -> bool:
    """Return True when a valid recent decision can be extended at zero API cost during calm markets."""
    if not isinstance(prev_doc, dict):
        return False
    if not bool(prev_doc.get("safety_passed", False)) or prev_doc.get("fallback_reason"):
        return False
    prev_ms = as_int(prev_doc.get("generated_at_ms"), 0)
    if prev_ms <= 0 or (now_ms - prev_ms) >= int(round(max_silent_hours * 3_600_000.0)):
        return False
    if str(getattr(packet, "risk_mode", "normal")) != "normal":
        return False
    vrp = getattr(getattr(packet, "cross_structure", None), "btc_dvol_vrp_pct", None)
    if vrp is not None and float(vrp) < 0.0:
        return False
    if float(getattr(packet, "current_drawdown_pct", 0.0)) >= 0.5:
        return False
    prev_sum = prev_doc.get("packet_summary")
    if not isinstance(prev_sum, dict) or prev_sum.get("risk_mode") != "normal":
        return False
    cur_sum = _packet_summary(packet)
    prev_aprs = prev_sum.get("sleeve_apr_7d") or {}
    prev_dds = prev_sum.get("sleeve_dd") or {}
    for sid, apr in cur_sum["sleeve_apr_7d"].items():
        if sid in prev_aprs and abs(apr - float(prev_aprs[sid])) > 5.0:
            return False
    for sid, dd in cur_sum["sleeve_dd"].items():
        if sid in prev_dds and (dd - float(prev_dds[sid])) > 0.5:
            return False
    return True


def _extend_decision_ttl(data_root: Path, portfolio_id: str, policy: AiDecisionPolicy, prev_doc: dict[str, Any], *, now_ms: int) -> dict[str, Any]:
    ttl_ms = int(round(max(1.0, policy.decision_ttl_hours) * 3_600_000.0))
    doc = {**prev_doc, "valid_until_ms": int(now_ms + ttl_ms), "extended_at_ms": int(now_ms)}
    write_json_atomic(_decision_path(data_root, portfolio_id), doc)
    return doc


def _write_decision(
    data_root: Path,
    portfolio_id: str,
    policy: AiDecisionPolicy,
    result: CouncilRunResult,
    *,
    now_ms: int,
    packet_summary: dict[str, Any] | None = None,
) -> dict[str, Any]:
    ttl_ms = int(round(max(1.0, policy.decision_ttl_hours) * 3_600_000.0))
    doc: dict[str, Any] = {
        "version": 1,
        "portfolio_id": portfolio_id,
        "strategy_kind": policy.strategy_kind,
        "model_id": policy.model_id,
        "generated_at_ms": int(now_ms),
        "valid_until_ms": int(now_ms + ttl_ms),
        "packet_hash": result.packet_hash,
        "action": result.final_decision.action,
        "weights": result.final_decision.target_weights,
        "decision": result.final_decision.model_dump(mode="json"),
        "stages": [s.model_dump(mode="json") for s in result.stages],
        "total_latency_ms": result.total_latency_ms,
        "total_tokens": result.total_tokens,
        "total_cost_usd": result.total_cost_usd,
        "safety_passed": result.safety_passed,
        "fallback_reason": result.fallback_reason,
    }
    if packet_summary is not None:
        doc["packet_summary"] = packet_summary
    write_json_atomic(_decision_path(data_root, portfolio_id), doc)
    _append_audit(_audit_path(data_root, portfolio_id), doc)
    return doc


def _write_champion_decision(
    data_root: Path,
    portfolio_id: str,
    policy: AiDecisionPolicy,
    sel: ChampionSelectionResult,
    *,
    packet_hash: str,
    now_ms: int,
) -> dict[str, Any]:
    ttl_ms = int(round(max(1.0, policy.decision_ttl_hours) * 3_600_000.0))
    rationale = (
        f"Champion selector ({sel.reason}): {sel.selected_model_label}"
        if sel.selected_portfolio_id
        else f"Champion fallback ({sel.reason}): Base V2 weights"
    )
    decision = DecisionOutput(
        action=sel.action,  # type: ignore[arg-type]
        target_weights=sel.weights,
        rationale_summary=rationale,
        risk_flags=[sel.fallback_reason] if sel.fallback_reason else [],
    )
    doc: dict[str, Any] = {
        "version": 1,
        "portfolio_id": portfolio_id,
        "strategy_kind": policy.strategy_kind,
        "model_id": policy.model_id,
        "generated_at_ms": int(now_ms),
        "valid_until_ms": int(now_ms + ttl_ms),
        "packet_hash": packet_hash,
        "action": decision.action,
        "weights": decision.target_weights,
        "decision": decision.model_dump(mode="json"),
        "stages": [],
        "total_latency_ms": 0,
        "total_tokens": 0,
        "total_cost_usd": 0.0,
        "safety_passed": True,
        "fallback_reason": sel.fallback_reason,
        "champion_meta": sel.champion_meta,
    }
    write_json_atomic(_decision_path(data_root, portfolio_id), doc)
    _append_audit(_audit_path(data_root, portfolio_id), doc)
    return doc


def _resolve_client(
    model_spec: str,
    eff_clients: dict[str, LLMClient],
    *,
    injected: bool,
) -> LLMClient | None:
    client = eff_clients.get(model_spec)
    if client is None and (":" in model_spec or "@" in model_spec):
        if not injected:
            return build_client_for_spec(model_spec)
        return eff_clients.get(parse_model_spec(model_spec)[0])
    return client


def _spec_state(data_root: Path, spec: PortfolioSpec, primary_state: dict[str, Any]) -> dict[str, Any]:
    own = portfolio_store(data_root, spec.id).read_state() or {}
    raw_actual = own.get("actual_weights")
    if isinstance(raw_actual, dict) and sum(max(0.0, float(v)) for v in raw_actual.values()) > 0.0:
        return own
    out = dict(primary_state)
    if isinstance(spec.policy, AiDecisionPolicy) and spec.policy.base_weights:
        base_map = dict(spec.policy.base_weights)
        out["actual_weights"] = dict(base_map)
        out["target_weights"] = dict(base_map)
        out.pop("sleeve_allocations_usd", None)
    return out


def _bounded_tilt_note(policy: AiDecisionPolicy) -> str:
    if policy.bounded_tilt_max is not None and policy.base_weights:
        tilt_pp = policy.bounded_tilt_max * 100.0
        anchor_json = json.dumps(dict(policy.base_weights), sort_keys=True)
        return (
            f"Bounded Tilt Policy: keep every sleeve within +/-{tilt_pp:.1f}pp of anchor base_weights "
            f"{anchor_json}."
        )
    return ""


def _is_due(data_root: Path, portfolio_id: str, cadence_hours: float, now_ms: int, force: bool) -> bool:
    if force:
        return True
    prev = read_json_safe(_decision_path(data_root, portfolio_id))
    if not isinstance(prev, dict):
        return True
    last_ms = as_int(prev.get("generated_at_ms"), 0)
    return (now_ms - last_ms) >= int(round(max(0.5, cadence_hours) * 3_600_000.0)) - 60_000


def run_ai_council_tick(
    data_root: Path,
    *,
    config_root: Path | None = None,
    now_ms: int | None = None,
    force: bool = False,
    clients: dict[str, LLMClient] | None = None,
) -> dict[str, Any]:
    """Run one decoupled AI Council tick: record episode snapshot and update due AI portfolio decisions."""
    ts_ms = int(now_ms if now_ms is not None else time.time() * 1000)
    snap = read_tick_snapshot(data_root, now_ms=ts_ms)
    if snap is None:
        return {"status": "no_snapshot", "ts_ms": ts_ms}
    snap_ts_ms, market, cfg = snap

    allow_primary = env_bool("HL_AI_COUNCIL_ALLOW_PRIMARY", False)
    all_specs = load_portfolio_specs(config_root or default_config_root())
    specs = [
        s
        for s in all_specs
        if (allow_primary or not s.is_primary) and s.enabled and isinstance(s.policy, AiDecisionPolicy)
    ]
    primary_state = portfolio_store(data_root).read_state() or {}

    with frozen_inputs(data_root, dict(market)) as frozen:
        sleeves = _read_tick_sleeves(frozen, cfg)
        books = read_book_ledgers(frozen)
        btc_dvol_val = market.get("btc_dvol") if isinstance(market, dict) else None
        closes_map_val = (market.get("closes") or market.get("closes_map")) if isinstance(market, dict) else None
        spec_packets: dict[str, Any] = {}
        for spec in specs:
            policy = spec.policy
            if not isinstance(policy, AiDecisionPolicy):
                continue
            spec_cfg = policy.configure(cfg)
            spec_state = _spec_state(data_root, spec, primary_state)
            allowed = policy.selection.allowed or None
            # Each arm is shown the coins of its own book, never those of the live fund.
            exposures, _ = extract_sleeve_exposures_per_usd(
                frozen, cta_state=dict_or_empty(spec_state.get("cta_state")), include_hedges=True
            )
            spec_packets[spec.id] = build_fund_state_packet(
                sleeves=sleeves,
                state=spec_state,
                cfg=spec_cfg,
                policy=policy,
                ts_ms=snap_ts_ms,
                allowed_sleeves=allowed,
                sleeve_exposures=exposures,
                btc_dvol=btc_dvol_val,
                daily_closes=closes_map_val,
                books=books,
            )
        canonical_spec = next(
            (s for s in specs if s.cohort == AI_ARENA_COHORT and s.id in spec_packets),
            specs[0] if specs and specs[0].id in spec_packets else None,
        )
        if canonical_spec is not None:
            episode_packet = spec_packets[canonical_spec.id]
        else:
            exposures, _ = extract_sleeve_exposures_per_usd(
                frozen, cta_state=dict_or_empty(primary_state.get("cta_state")), include_hedges=True
            )
            episode_packet = build_fund_state_packet(
                sleeves=sleeves,
                state=primary_state,
                cfg=cfg,
                policy=None,
                ts_ms=snap_ts_ms,
                allowed_sleeves=None,
                sleeve_exposures=exposures,
                btc_dvol=btc_dvol_val,
                daily_closes=closes_map_val,
                books=books,
            )
    episode_path = record_episode_snapshot(data_root, episode_packet, ts_ms=snap_ts_ms)

    eff_clients = build_configured_clients() if clients is None else clients
    if not eff_clients:
        out = {
            "status": "no_keys_episode_recorded",
            "ts_ms": ts_ms,
            "packet_hash": episode_packet.packet_hash,
            "episode_path": str(episode_path),
            "portfolios": {},
        }
        write_json_atomic(Path(data_root) / COUNCIL_DIR / "last_run.json", out)
        return out

    event_driven = env_bool("HL_AI_COUNCIL_EVENT_DRIVEN", False)
    solo_cache_by_cohort: dict[str | None, dict[str, CouncilRunResult]] = {}
    solo_model_trace_by_cohort: dict[str | None, dict[str, tuple[Any, Any]]] = {}
    results: dict[str, Any] = {}
    injected = clients is not None

    # Pass 1: solo models (keyed by cohort then spec.id so cohorts never cross-contaminate medians)
    for spec in specs:
        policy = spec.policy
        if not isinstance(policy, AiDecisionPolicy) or policy.strategy_kind != "solo":
            continue
        if not _is_due(data_root, spec.id, policy.cadence_hours, ts_ms, force):
            results[spec.id] = {"status": "not_due"}
            continue
        pkt = spec_packets[spec.id]
        if event_driven and not force:
            prev_doc = read_json_safe(_decision_path(data_root, spec.id))
            if isinstance(prev_doc, dict) and _should_skip_calm_tick(prev_doc, pkt, now_ms=ts_ms):
                _extend_decision_ttl(data_root, spec.id, policy, prev_doc, now_ms=ts_ms)
                results[spec.id] = {"status": "event_gate_extended", "cost_usd": 0.0}
                continue
        client = _resolve_client(policy.model_id, eff_clients, injected=injected)
        if client is None:
            results[spec.id] = {"status": "provider_unconfigured", "model_id": policy.model_id}
            continue
        run_res = run_solo(
            pkt,
            client,
            role_name=policy.model_id,
            extra_constraints_note=_bounded_tilt_note(policy),
        )
        solo_cache_by_cohort.setdefault(spec.cohort, {})[spec.id] = run_res
        if run_res.stages and run_res.safety_passed and not run_res.fallback_reason:
            solo_model_trace_by_cohort.setdefault(spec.cohort, {})[policy.model_id] = (pkt, run_res.stages[0])
        _write_decision(data_root, spec.id, policy, run_res, now_ms=ts_ms, packet_summary=_packet_summary(pkt))
        results[spec.id] = {
            "status": "ok",
            "action": run_res.final_decision.action,
            "safety_passed": run_res.safety_passed,
            "cost_usd": run_res.total_cost_usd,
        }

    # Pass 2: ensembles (median & 3-stage council)
    ordered_providers = [eff_clients[k] for k in ("gemini", "claude", "gpt") if k in eff_clients]
    if not ordered_providers:
        ordered_providers = list(eff_clients.values())

    for spec in specs:
        policy = spec.policy
        if not isinstance(policy, AiDecisionPolicy) or policy.strategy_kind in {"solo", "champion"}:
            continue
        if not _is_due(data_root, spec.id, policy.cadence_hours, ts_ms, force):
            results[spec.id] = {"status": "not_due"}
            continue
        pkt = spec_packets[spec.id]
        if event_driven and not force:
            prev_doc = read_json_safe(_decision_path(data_root, spec.id))
            if isinstance(prev_doc, dict) and _should_skip_calm_tick(prev_doc, pkt, now_ms=ts_ms):
                _extend_decision_ttl(data_root, spec.id, policy, prev_doc, now_ms=ts_ms)
                results[spec.id] = {"status": "event_gate_extended", "cost_usd": 0.0}
                continue
        if policy.strategy_kind == "median":
            cohort_solos = solo_cache_by_cohort.setdefault(spec.cohort, {})
            for solo_spec in specs:
                if (
                    solo_spec.cohort != spec.cohort
                    or not isinstance(solo_spec.policy, AiDecisionPolicy)
                    or solo_spec.policy.strategy_kind != "solo"
                    or solo_spec.id in cohort_solos
                ):
                    continue
                prev_solo = read_json_safe(_decision_path(data_root, solo_spec.id))
                if (
                    isinstance(prev_solo, dict)
                    and prev_solo.get("safety_passed") is True
                    and not prev_solo.get("fallback_reason")
                    and as_int(prev_solo.get("valid_until_ms"), 0) > ts_ms
                    and isinstance(prev_solo.get("weights"), dict)
                    and prev_solo["weights"]
                ):
                    solo_action: Literal["HOLD", "REBALANCE"] = (
                        "REBALANCE" if str(prev_solo.get("action") or "").upper() == "REBALANCE" else "HOLD"
                    )
                    cohort_solos[solo_spec.id] = CouncilRunResult(
                        strategy_kind="solo",
                        packet_hash=str(prev_solo.get("packet_hash") or pkt.packet_hash),
                        final_decision=DecisionOutput(
                            action=solo_action,
                            target_weights={str(k): float(v) for k, v in prev_solo["weights"].items()},
                            confidence=float((prev_solo.get("decision") or {}).get("confidence") or 0.5),
                        ),
                        safety_passed=True,
                        fallback_reason=None,
                    )
            if not cohort_solos:
                for mid, client in eff_clients.items():
                    cohort_solos[mid] = run_solo(pkt, client, role_name=mid)
            run_res = run_median_blend(pkt, list(cohort_solos.values()))
        else:
            stage_clients: list[LLMClient] = []
            for idx in range(3):
                cli: LLMClient | None = None
                if idx < len(policy.stage_models):
                    cli = _resolve_client(policy.stage_models[idx], eff_clients, injected=injected)
                if cli is None:
                    cli = ordered_providers[idx % len(ordered_providers)]
                stage_clients.append(cli)
            cached_prop = None
            if policy.stage_models:
                pair = solo_model_trace_by_cohort.get(spec.cohort, {}).get(policy.stage_models[0])
                if pair is not None:
                    solo_pkt, solo_trace = pair
                    same_ids = [s.sleeve_id for s in solo_pkt.sleeves] == [s.sleeve_id for s in pkt.sleeves]
                    same_w = same_ids and all(
                        abs(a.current_weight - b.current_weight) <= 1e-3
                        for a, b in zip(solo_pkt.sleeves, pkt.sleeves, strict=True)
                    )
                    if same_w:
                        cached_prop = solo_trace
            run_res = run_three_stage_council(
                pkt,
                stage_clients[0],
                stage_clients[1],
                stage_clients[2],
                cached_proposal=cached_prop,
                fallback_clients=ordered_providers,
            )
        _write_decision(data_root, spec.id, policy, run_res, now_ms=ts_ms, packet_summary=_packet_summary(pkt))
        results[spec.id] = {
            "status": "ok",
            "action": run_res.final_decision.action,
            "safety_passed": run_res.safety_passed,
            "cost_usd": run_res.total_cost_usd,
        }

    # Pass 3: deterministic offline champion meta-selector (zero LLM calls, zero cost)
    candidate_specs = [
        s
        for s in all_specs
        if s.cohort == AI_ARENA_COHORT
        and not s.is_primary
        and s.enabled
        and isinstance(s.policy, AiDecisionPolicy)
        and s.policy.strategy_kind != "champion"
    ]
    for spec in specs:
        policy = spec.policy
        if not isinstance(policy, AiDecisionPolicy) or policy.strategy_kind != "champion":
            continue
        if not _is_due(data_root, spec.id, policy.cadence_hours, ts_ms, force):
            results[spec.id] = {"status": "not_due"}
            continue
        sel = select_arena_champion(
            data_root,
            portfolio_id=spec.id,
            policy=policy,
            candidate_specs=candidate_specs,
            now_ms=ts_ms,
        )
        _write_champion_decision(
            data_root,
            spec.id,
            policy,
            sel,
            packet_hash=spec_packets[spec.id].packet_hash,
            now_ms=ts_ms,
        )
        results[spec.id] = {
            "status": "ok",
            "action": sel.action,
            "safety_passed": True,
            "cost_usd": 0.0,
            "selected_portfolio_id": sel.selected_portfolio_id,
            "reason": sel.reason,
        }

    summary = {
        "status": "ok",
        "ts_ms": ts_ms,
        "packet_hash": episode_packet.packet_hash,
        "episode_path": str(episode_path),
        "portfolios": results,
    }
    write_json_atomic(Path(data_root) / COUNCIL_DIR / "last_run.json", summary)
    return summary
