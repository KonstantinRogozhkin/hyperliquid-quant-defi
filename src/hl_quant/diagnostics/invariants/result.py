"""Shape of one invariant in the Doctor payload."""

from __future__ import annotations

from typing import Any


def make_invariant(
    inv_id: str,
    *,
    code: str,
    status: str,
    severity: str,
    component: str,
    formula: str,
    message: str,
    metric_value: Any,
    threshold: Any,
    evidence: dict[str, Any] | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    item: dict[str, Any] = {
        "id": inv_id,
        "code": code,
        "status": status,
        "severity": severity,
        "component": component,
        "formula": formula,
        "message": message,
        "metric_value": metric_value,
        "threshold": threshold,
        "evidence": evidence or {},
    }
    if extra:
        item.update(extra)
    return item
