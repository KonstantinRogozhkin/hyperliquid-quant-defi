"""``/api/v1/diagnostics/gates`` payload builder.

The parts live in :mod:`hl_quant.diagnostics.telemetry.gate_report`; the gate classification helpers of
``gate_rules`` are re-exported here."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from hl_quant.diagnostics.safety_audit_report import build_safety_gate_audit
from hl_quant.diagnostics.standards import resolve_deploy_epoch, resolve_window_cutoff_ms
from hl_quant.diagnostics.telemetry._shared import _f
from hl_quant.diagnostics.telemetry.gate_report.shadow import (
    rejected_window_events,
    shadow_outcomes,
    shadow_scorecard,
)
from hl_quant.diagnostics.telemetry.gate_report.sources import load_gate_sources
from hl_quant.diagnostics.telemetry.gate_report.strategies import summarize_strategies
from hl_quant.diagnostics.telemetry.gate_rules import (
    _SAFETY_GATE_CANONICAL as _SAFETY_GATE_CANONICAL,
    _SAFETY_GATE_RAW_TOKENS as _SAFETY_GATE_RAW_TOKENS,
    _classify_gate_class as _classify_gate_class,
    _extract_boros_gate_state as _extract_boros_gate_state,
    _resolve_event_gate_reason as _resolve_event_gate_reason,
)
from hl_quant.diagnostics.telemetry.trade_extraction import (
    _load_counterfactual_lookup,
    _parse_window_ms,
    _TradeHistory,
)


def build_gates_diagnostics_payload(
    data_root: Path,
    *,
    window: str = "24h",
    limit: int = 10,
    build_sha: str | None = None,
    built_at: str | None = None,
    epoch_id: str | None = None,
    histories: dict[str, _TradeHistory] | None = None,
) -> dict[str, Any]:
    """Build ``GET /api/v1/diagnostics/gates`` opportunity-cost report across all 9 sleeves."""
    deploy_epoch = resolve_deploy_epoch(data_root, build_sha=build_sha, built_at=built_at, epoch_id=epoch_id)
    norm_window, abs_cutoff_ms = resolve_window_cutoff_ms(window, deploy_epoch=deploy_epoch)
    window_ms = _parse_window_ms(window, default_hours=24.0)
    eff_limit = 10 if limit is None else max(1, min(int(limit), 100))
    _, cf_gates = _load_counterfactual_lookup(data_root)

    # First pass: load all 9 sleeve state/summary docs to establish latest_ts_ms, earliest_ts_ms, and consistent cutoff_ms
    raw_sources, bounds = load_gate_sources(
        data_root, norm_window=norm_window, abs_cutoff_ms=abs_cutoff_ms, window_ms=window_ms
    )
    latest_ts_ms = bounds.latest_ts_ms
    if norm_window in {"since_deploy", "itd"}:
        cutoff_ms = abs_cutoff_ms
    else:
        cutoff_ms = (latest_ts_ms - window_ms) if latest_ts_ms > 0 else abs_cutoff_ms

    totals = summarize_strategies(
        data_root, raw_sources, cutoff_ms=cutoff_ms, latest_ts_ms=latest_ts_ms, histories=histories
    )
    window_events = rejected_window_events(totals.recent_events, cf_gates, cutoff_ms=cutoff_ms)
    shadow_items = shadow_outcomes(window_events, totals.recent_events, cf_gates, cutoff_ms=cutoff_ms)
    end_ts_ms = latest_ts_ms if latest_ts_ms > 0 else int(datetime.now(tz=timezone.utc).timestamp() * 1000.0)
    earliest_ts_ms = bounds.earliest_ts_ms
    if norm_window == "since_deploy":
        eff_window_hours = (
            round(max(0.0, (end_ts_ms - abs_cutoff_ms) / 3_600_000.0), 2)
            if (abs_cutoff_ms > 0 and end_ts_ms >= abs_cutoff_ms)
            else 0.0
        )
    elif norm_window == "itd":
        if earliest_ts_ms <= 0:
            ep_c = int(_f(deploy_epoch.get("cutoff_ms")))
            if ep_c > 0:
                earliest_ts_ms = ep_c
        eff_window_hours = (
            round(max(0.0, (end_ts_ms - earliest_ts_ms) / 3_600_000.0), 2)
            if (earliest_ts_ms > 0 and end_ts_ms >= earliest_ts_ms)
            else 0.0
        )
    else:
        eff_window_hours = round(window_ms / 3_600_000.0, 2)

    missed = [e for e in window_events if _f(e.get("apr_pct")) > 0.0 and e.get("gate_class") != "safety"]

    return {
        "window": norm_window,
        "deploy_epoch": deploy_epoch,
        "window_hours": eff_window_hours,
        "breakdown_window_applied": bool(cutoff_ms > 0),
        "truncated": totals.truncated,
        "total_rejections": totals.total_rejections,
        "window_events_count": len(window_events),
        "counts_by_strategy_reason": totals.counts_by_strategy_reason,
        "first_hit_rejections": totals.first_hit,
        "marginal_blocking_rejections": totals.marginal,
        "gate_breakdown": totals.breakdown,
        "by_strategy": totals.by_strategy,
        "top_rejected": window_events[:eff_limit],
        "top_missed_opportunities": missed[:eff_limit],
        "rejected_counterfactual_24h": shadow_scorecard(shadow_items, limit=eff_limit),
        "safety_gate_audit_24h": build_safety_gate_audit(data_root, cutoff_ms=cutoff_ms, limit=eff_limit),
    }
