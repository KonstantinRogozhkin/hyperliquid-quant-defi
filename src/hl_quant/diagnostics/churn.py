"""INV-06 compares exit timing and economics over the same closed trades."""

from __future__ import annotations

from collections import Counter
from math import fsum
from typing import Any

from hl_quant.common.io import dict_or_empty
from hl_quant.common.num import as_float
from hl_quant.diagnostics.telemetry._shared import normalize_exit_reason

_MIN_CLOSED = 5
_MAX_PREMATURE_PCT = 40.0
_MAX_COST_RATIO = 0.8
_MIN_GROSS_USD = 1e-4


def _exit_cause(row: dict[str, Any]) -> str:
    reason = str(row.get("exit_reason_raw") or row.get("exit_reason") or "").partition("(")[0].strip()
    # Keep these distinct even though the aggregate Prometheus labels group them.
    if reason in {"apr_decay", "edge_inverted", "underwater_roe_below_tier0"}:
        return reason
    return normalize_exit_reason(reason)


def _entry_periods(rows: list[dict[str, Any]], start_ms: int) -> dict[str, Any]:
    """Split the exact INV-06 sample by opening time. Closing config may belong to a later release."""
    periods: dict[str, list[dict[str, Any]]] = {"before_start": [], "since_start": [], "unknown": []}
    for row in rows:
        opened = as_float(row.get("opened_at_ms"))
        closed = as_float(row.get("closed_at_ms"))
        if not 0 < opened <= closed:
            periods["unknown"].append(row)
        else:
            periods["before_start" if opened < start_ms else "since_start"].append(row)
    return {
        key: {
            "closed_count": len(items),
            "round_trip_cost_usd": round(fsum(abs(as_float(r.get("round_trip_cost_usd"))) for r in items), 4),
            "net_pnl_usd": (
                round(fsum(as_float(r["net_pnl_usd"]) for r in items), 4)
                if items and all(r.get("net_pnl_usd") is not None for r in items)
                else None
            ),
        }
        for key, items in periods.items()
    }


def _breach(
    sid: str,
    rows: list[dict[str, Any]],
    scope: str,
    *,
    directional: bool,
    historical_warning: bool,
) -> dict[str, Any] | None:
    premature = sum(dict_or_empty(r.get("exit_diagnostics")).get("premature_exit_flag") is True for r in rows)
    rate = 100 * premature / len(rows)
    # The portfolio bridge includes open positions and cannot explain a closed-trade cohort.
    costs = fsum(abs(as_float(r.get("round_trip_cost_usd"))) for r in rows)
    gross = fsum(as_float(r.get("gross_alpha_usd")) for r in rows)
    ratio = costs / gross if gross > _MIN_GROSS_USD else None
    triggers = []
    if rate >= _MAX_PREMATURE_PCT:
        triggers.append("premature_exit_rate_pct")
    if costs > 0 and ratio is None:
        triggers.append("gross_alpha_usd")
    elif ratio is not None and ratio >= _MAX_COST_RATIO:
        triggers.append("cost_to_gross_alpha_ratio")
    if not triggers:
        return None

    notional = fsum(abs(as_float(r.get("notional_usd"))) for r in rows)
    cost_bps = costs / notional * 1e4 if notional > 1e-6 else None
    soft = directional and premature == 0 and (cost_bps is None or cost_bps < 30.0)
    evidence: dict[str, Any] = {
        "strategy_id": sid,
        "window": scope,
        "severity": "warning" if historical_warning or soft else "critical",
        "triggers": triggers,
        "closed_count": len(rows),
        "premature_exit_count": premature,
        "premature_exit_rate_pct": round(rate, 1),
        "cost_to_gross_alpha_ratio": round(ratio, 4) if ratio is not None else None,
        "gross_alpha_usd": round(gross, 4),
        "round_trip_cost_usd": round(costs, 4),
        "exit_reasons": dict(Counter(_exit_cause(r) for r in rows)),
    }
    for field in ("funding_pnl_usd", "basis_pnl_usd", "net_pnl_usd"):
        evidence[field] = (
            round(fsum(as_float(r.get(field)) for r in rows), 4)
            if all(r.get(field) is not None for r in rows)
            else None
        )
    if cost_bps is not None:
        evidence["cost_to_notional_bps"] = round(cost_bps, 2)
    if soft:
        evidence.update(soft_warning=True, downgraded_reason="directional_zero_churn_low_cost")
    return evidence


def _describe(row: dict[str, Any]) -> str:
    ratio = row["cost_to_gross_alpha_ratio"]
    economics = f"gross ${row['gross_alpha_usd']}, costs ${row['round_trip_cost_usd']}"
    if ratio is not None:
        economics += f", cost/alpha {ratio}x"
    periods = row.get("by_entry_time")
    if periods:
        economics += f", opened since policy start {periods['since_start']['closed_count']}/{row['closed_count']}"
    return (
        f"{row['strategy_id']} [{row['window']}] ({row['severity']}, "
        f"premature {row['premature_exit_count']}/{row['closed_count']}, {economics})"
    )


def evaluate_churn(
    window: str,
    closed: dict[str, list[dict[str, Any]]],
    history: dict[str, list[dict[str, Any]]],
    directional_ids: frozenset[str],
    *,
    carry_starts: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Build INV-06, ranking current critical breaches ahead of historical warnings."""
    offenders = []
    for sid, all_rows in history.items():
        current = closed.get(sid, [])
        fallback = len(current) < _MIN_CLOSED and window not in {"itd", "since_deploy"}
        rows = all_rows if fallback else current
        if len(rows) < _MIN_CLOSED:
            continue
        breach = _breach(
            sid,
            rows,
            "itd_fallback" if fallback else window,
            directional=sid in directional_ids,
            historical_warning=fallback and window in {"24h", "7d"},
        )
        if breach:
            start = (carry_starts or {}).get(sid, 0)
            if start > 0:
                breach["policy_start_ms"] = start
                breach["by_entry_time"] = _entry_periods(rows, start)
            breach["window_closed_count"] = len(current)
            offenders.append(breach)

    offenders.sort(
        key=lambda r: (
            r["severity"] != "critical",
            r["window"] == "itd_fallback",
            -r["premature_exit_rate_pct"],
            -r["round_trip_cost_usd"],
            r["strategy_id"],
        )
    )
    primary = offenders[0] if offenders else None
    severity = primary["severity"] if primary else "ok"
    historical_only = severity == "warning" and all(r["window"] == "itd_fallback" for r in offenders)
    soft_only = severity == "warning" and not historical_only
    code = "EXCESSIVE_PREMATURE_EXIT_OR_COST_BURN"
    if historical_only:
        code = "LEGACY_ITD_CHURN_OR_COST_BURN"
        summary = f"Legacy ITD fallback, 0 active breaches in {window} window"
    elif soft_only:
        code = "DIRECTIONAL_NEGATIVE_GROSS_LOW_COST"
        summary = f"Low-cost directional/RV warning in {window}"
    elif primary:
        summary = f"Churn or cost burn in {window}"
    else:
        summary = f"No breaches among sleeves with >=5 closed trades in {window}"

    metric = primary["triggers"][0] if primary else "premature_exit_rate_pct"
    threshold, unit = {
        "premature_exit_rate_pct": (_MAX_PREMATURE_PCT, "pct"),
        "gross_alpha_usd": (_MIN_GROSS_USD, "USD"),
        "cost_to_gross_alpha_ratio": (_MAX_COST_RATIO, "ratio"),
    }[metric]
    return {
        "code": code,
        "status": {"critical": "FAIL", "warning": "WARN", "ok": "PASS"}[severity],
        "severity": severity,
        "component": primary["strategy_id"] if primary else "execution",
        "formula": "closed >= 5 => premature_exit_rate < 40% and (costs = 0 or (gross > 0.0001 and costs / gross < 0.8))",
        "message": ". ".join([summary, *map(_describe, offenders)]),
        "metric_value": primary[metric] if primary else 0.0,
        "threshold": threshold,
        "extra": {"metric_name": metric, "metric_unit": unit, "sample_scope": primary["window"] if primary else window},
        "evidence": {
            "requested_window": window,
            "legacy_itd_fallback_only": historical_only,
            "directional_zero_churn_soft_only": soft_only,
            "offenders": offenders,
        },
    }
