"""Quantitative System Invariants (INV-01..INV-12), Overview Diagnostics & Domain SLA Checks.

Evaluates 12 strict mathematical business invariants in-memory over existing JSON/Parquet
snapshots (<20 ms, zero external HTTP/DB calls) so silent alpha leaks, autopilot ping-pong
churn, cron phase drift, dormant ML models, and trapped testnet collateral surface immediately
in ``GET /api/v1/diagnostics/doctor``, ``GET /api/v1/overview``, ``GET /api/v1/scheduler/status``,
and ``GET /api/v1/metrics``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from hl_quant.diagnostics.data_gaps import find_data_gaps, mark_unverified
from hl_quant.diagnostics.health_sla import (
    _ALL_PAPER_SLEEVE_FOLDERS as _ALL_PAPER_SLEEVE_FOLDERS,
    _CARRY_SLEEVE_FOLDERS as _CARRY_SLEEVE_FOLDERS,
    _DIRECTIONAL_OR_RV_SLEEVES as _DIRECTIONAL_OR_RV_SLEEVES,
    _JOB_ARTIFACT_KEY as _JOB_ARTIFACT_KEY,
    _MARKET_NEUTRAL_SLEEVES as _MARKET_NEUTRAL_SLEEVES,
    _f as _f,
    _get_job_specs_by_name as _get_job_specs_by_name,
    _opt_f as _opt_f,
    _parse_cron_expr_minutes_hours as _parse_cron_expr_minutes_hours,
    _parse_cron_field as _parse_cron_field,
    _parse_utc_dt as _parse_utc_dt,
    build_mm_feature_health as build_mm_feature_health,
    build_testnet_alo_diagnostics as build_testnet_alo_diagnostics,
    compute_job_phase_sla as compute_job_phase_sla,
)
from hl_quant.diagnostics.invariants import INVARIANT_CHECKS, build_invariant_context


def _to_anomaly_entry(inv: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {
        "id": inv["id"],
        "code": inv["code"],
        "severity": inv["severity"],
        "component": inv["component"],
        "message": inv["message"],
        "metric_value": inv["metric_value"],
        "threshold": inv["threshold"],
    }
    for extra_k in ("uncalibrated_active", "calibrated_but_halted", "metric_name", "metric_unit", "sample_scope"):
        if extra_k in inv:
            out[extra_k] = inv[extra_k]
    return out


def anomaly_from_check(check: dict[str, Any], *, code: str, component: str) -> dict[str, Any]:
    """The ``active_anomalies`` entry of a Doctor check in WARN."""
    return {
        "id": check["check_id"],
        "code": code,
        "severity": "warning",
        "component": component,
        "message": check["summary"],
        **{key: check[key] for key in ("metric_value", "threshold", "category", "summary", "affected_strategies")},
    }


def complete_anomaly_entries(entries: list[Any]) -> list[dict[str, Any]]:
    """Entries that always fit ``api.schemas.ActiveAnomalyModel``.

    One entry without a required text would turn the whole Doctor answer into HTTP 500, so a missing or
    non-text field is filled in here and the anomaly stays visible.
    """
    out: list[dict[str, Any]] = []
    for raw in entries:
        entry = dict(raw) if isinstance(raw, dict) else {"message": str(raw)}
        code = str(entry.get("code") or entry.get("id") or "UNKNOWN_ANOMALY")
        out.append(
            {
                **entry,
                "id": str(entry["id"]) if entry.get("id") is not None else None,
                "code": code,
                "severity": str(entry.get("severity") or "warning"),
                "component": str(entry.get("component") or entry.get("category") or "unknown"),
                "message": str(entry.get("message") or entry.get("summary") or code),
            }
        )
    return out


def utf8_safe(value: Any) -> Any:
    """``value`` without lone surrogates: half of an emoji in a vendor's name fails the encoding of the whole answer."""
    if isinstance(value, str):
        return value if value.isascii() else value.encode("utf-8", "replace").decode("utf-8")
    if isinstance(value, dict):
        return {utf8_safe(k): utf8_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [utf8_safe(v) for v in value]
    return value


def evaluate_system_invariants(
    data_root: Path,
    *,
    window: str = "24h",
    build_sha: str | None = None,
    built_at: str | None = None,
    epoch_id: str | None = None,
    overview: dict[str, Any] | None = None,
    analytics: dict[str, Any] | None = None,
    trades_payload: dict[str, Any] | None = None,
    autopilot_attr: dict[str, Any] | None = None,
    mm_diag: dict[str, Any] | None = None,
    now_ms: int | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any], list[dict[str, Any]]]:
    """Evaluate all 12 mathematical System Invariants (INV-01..INV-12).

    Returns ``(invariants, invariants_summary, active_anomalies)``.
    """
    ctx = build_invariant_context(
        data_root,
        window=window,
        build_sha=build_sha,
        built_at=built_at,
        epoch_id=epoch_id,
        overview=overview,
        analytics=analytics,
        trades_payload=trades_payload,
        autopilot_attr=autopilot_attr,
        now_ms=now_ms,
    )
    invariants = [item.run(ctx) for item in INVARIANT_CHECKS]
    # The inputs of a check that failed may fail here too, and it is UNKNOWN already.
    testnet_checked = any(inv["id"] == "INV-12" and inv["status"] != "UNKNOWN" for inv in invariants)
    mark_unverified(
        invariants,
        find_data_gaps(data_root, overview, now_ms=ctx.now_ms, has_trades=ctx.has_trades),
        testnet_enforced=testnet_checked and ctx.testnet.enforced,
    )

    pass_cnt = sum(1 for inv in invariants if inv["status"] == "PASS")
    warn_cnt = sum(1 for inv in invariants if inv["status"] == "WARN")
    unknown_cnt = sum(1 for inv in invariants if inv["status"] == "UNKNOWN")
    fail_cnt = sum(1 for inv in invariants if inv["status"] == "FAIL")
    crit_sev_cnt = sum(1 for inv in invariants if inv["severity"] == "critical")
    warn_sev_cnt = sum(1 for inv in invariants if inv["severity"] == "warning")

    summary = {
        "total": len(invariants),
        "pass": pass_cnt,
        "warn": warn_cnt,
        "fail": fail_cnt,
        "critical": crit_sev_cnt,
        "warning": warn_sev_cnt,
        **({"unknown": unknown_cnt} if unknown_cnt else {}),
    }
    active_anomalies = [
        _to_anomaly_entry(inv)
        for inv in invariants
        if inv["status"] != "PASS"
    ]
    return invariants, summary, active_anomalies
