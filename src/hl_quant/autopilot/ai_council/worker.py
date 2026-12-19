"""Async worker runner for ``ai_council_tick`` (completely decoupled from live portfolio ticks)."""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any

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
from hl_quant.autopilot.portfolios.allocators import AiDecisionPolicy
from hl_quant.autopilot.portfolios.runner import frozen_inputs, read_tick_snapshot
from hl_quant.autopilot.portfolios.spec import load_portfolio_specs
from hl_quant.autopilot.tick_inputs import _read_tick_sleeves
from hl_quant.common.config_loader import default_config_root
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

    specs = [
        s
        for s in load_portfolio_specs(config_root or default_config_root())
        if not s.is_primary and s.enabled and isinstance(s.policy, AiDecisionPolicy)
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

    # Pass 1: solo models (reused by median blend)
    for spec in specs:
        policy = spec.policy
        if not isinstance(policy, AiDecisionPolicy) or policy.strategy_kind != "solo":
            continue
        if not _is_due(data_root, spec.id, policy.cadence_hours, ts_ms, force):
            results[spec.id] = {"status": "not_due"}
            continue
        client = eff_clients.get(policy.model_id)
        if client is None and ":" in policy.model_id:
            if clients is None:
                client = build_client_for_spec(policy.model_id)
            else:
                client = eff_clients.get(parse_model_spec(policy.model_id)[0])
        if client is None:
            results[spec.id] = {"status": "provider_unconfigured", "model_id": policy.model_id}
            continue
        run_res = run_solo(packet, client, role_name=policy.model_id)
        solo_cache[policy.model_id] = run_res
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
        if not isinstance(policy, AiDecisionPolicy) or policy.strategy_kind == "solo":
            continue
        if not _is_due(data_root, spec.id, policy.cadence_hours, ts_ms, force):
            results[spec.id] = {"status": "not_due"}
            continue
        if policy.strategy_kind == "median":
            for mid, client in eff_clients.items():
                if mid not in solo_cache:
                    solo_cache[mid] = run_solo(packet, client, role_name=mid)
            run_res = run_median_blend(packet, list(solo_cache.values()))
        else:
            p_cli = ordered_providers[0]
            a_cli = ordered_providers[1 % len(ordered_providers)]
            j_cli = ordered_providers[2 % len(ordered_providers)]
            run_res = run_three_stage_council(packet, p_cli, a_cli, j_cli)
        _write_decision(data_root, spec.id, policy, run_res, now_ms=ts_ms)
        results[spec.id] = {
            "status": "ok",
            "action": run_res.final_decision.action,
            "safety_passed": run_res.safety_passed,
            "cost_usd": run_res.total_cost_usd,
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
