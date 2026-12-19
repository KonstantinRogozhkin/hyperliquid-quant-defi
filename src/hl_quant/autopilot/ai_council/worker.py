"""Async worker runner for ``ai_council_tick`` (completely decoupled from live portfolio ticks)."""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any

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
from hl_quant.autopilot.portfolios.spec import load_portfolio_specs
from hl_quant.autopilot.tick_inputs import _read_tick_sleeves
from hl_quant.common.config_loader import default_config_root
from hl_quant.common.env import env_bool
from hl_quant.common.io import read_json_safe, write_json_atomic
from hl_quant.common.num import as_int
from hl_quant.common.portfolio_store import portfolio_store

COUNCIL_DIR = "hl_ai_council"
DECISIONS_SUBDIR = "decisions"


def _decision_path(data_root: Path, portfolio_id: str) -> Path:
    return Path(data_root) / COUNCIL_DIR / DECISIONS_SUBDIR / portfolio_id / "latest.json"


def _audit_path(data_root: Path, portfolio_id: str) -> Path:
    return Path(data_root) / COUNCIL_DIR / DECISIONS_SUBDIR / portfolio_id / "audit.jsonl"


def _append_audit(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=True, separators=(",", ":")) + "\n")


def _write_decision(
    data_root: Path,
    portfolio_id: str,
    policy: AiDecisionPolicy,
    result: CouncilRunResult,
    *,
    now_ms: int,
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
    netting_snap = read_json_safe(portfolio_store(data_root).netting_snapshot)

    with frozen_inputs(data_root, dict(market)) as frozen:
        sleeves = _read_tick_sleeves(frozen, cfg)
        allowed = None
        if specs and isinstance(specs[0].policy, AiDecisionPolicy) and specs[0].policy.selection.allowed:
            allowed = specs[0].policy.selection.allowed
        packet = build_fund_state_packet(
            sleeves=sleeves,
            state=primary_state,
            cfg=cfg,
            policy=specs[0].policy if specs else None,
            ts_ms=snap_ts_ms,
            allowed_sleeves=allowed,
            netting_snapshot=netting_snap if isinstance(netting_snap, dict) else None,
        )
    episode_path = record_episode_snapshot(data_root, packet, ts_ms=snap_ts_ms)

    eff_clients = build_configured_clients() if clients is None else clients
    if not eff_clients:
        out = {
            "status": "no_keys_episode_recorded",
            "ts_ms": ts_ms,
            "packet_hash": packet.packet_hash,
            "episode_path": str(episode_path),
            "portfolios": {},
        }
        write_json_atomic(Path(data_root) / COUNCIL_DIR / "last_run.json", out)
        return out

    solo_cache: dict[str, CouncilRunResult] = {}
    results: dict[str, Any] = {}
    injected = clients is not None

    # Pass 1: solo models (keyed by spec.id so multiple models per provider do not collide)
    for spec in specs:
        policy = spec.policy
        if not isinstance(policy, AiDecisionPolicy) or policy.strategy_kind != "solo":
            continue
        if not _is_due(data_root, spec.id, policy.cadence_hours, ts_ms, force):
            results[spec.id] = {"status": "not_due"}
            continue
        client = _resolve_client(policy.model_id, eff_clients, injected=injected)
        if client is None:
            results[spec.id] = {"status": "provider_unconfigured", "model_id": policy.model_id}
            continue
        run_res = run_solo(packet, client, role_name=policy.model_id)
        solo_cache[spec.id] = run_res
        _write_decision(data_root, spec.id, policy, run_res, now_ms=ts_ms)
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
        if policy.strategy_kind == "median":
            if not solo_cache:
                for mid, client in eff_clients.items():
                    solo_cache[mid] = run_solo(packet, client, role_name=mid)
            run_res = run_median_blend(packet, list(solo_cache.values()))
        else:
            stage_clients: list[LLMClient] = []
            for idx in range(3):
                cli: LLMClient | None = None
                if idx < len(policy.stage_models):
                    cli = _resolve_client(policy.stage_models[idx], eff_clients, injected=injected)
                if cli is None:
                    cli = ordered_providers[idx % len(ordered_providers)]
                stage_clients.append(cli)
            run_res = run_three_stage_council(packet, stage_clients[0], stage_clients[1], stage_clients[2])
        _write_decision(data_root, spec.id, policy, run_res, now_ms=ts_ms)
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
            packet_hash=packet.packet_hash,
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
        "packet_hash": packet.packet_hash,
        "episode_path": str(episode_path),
        "portfolios": results,
    }
    write_json_atomic(Path(data_root) / COUNCIL_DIR / "last_run.json", summary)
    return summary
