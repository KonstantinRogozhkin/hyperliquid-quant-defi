"""Shape of one invariant in the Doctor payload, and a check that cannot take the other invariants down."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from hl_quant.common.degradation import warn_degraded
from hl_quant.diagnostics.invariants.context import InvariantContext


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


@dataclass(frozen=True)
class InvariantCheck:
    """One entry of ``INVARIANT_CHECKS``.

    ``code``, ``component`` and ``formula`` repeat what the check reports when it passes: they are needed only for
    the check that raised, because then there is no item to take them from.
    """

    inv_id: str
    check: Callable[[InvariantContext], dict[str, Any]]
    code: str
    component: str
    formula: str

    def run(self, ctx: InvariantContext) -> dict[str, Any]:
        """The item of the check; ``UNKNOWN`` when it raised, as for a source without current data."""
        try:
            return self.check(ctx)
        except Exception as exc:
            warn_degraded(__name__, self.inv_id, exc)
            error = type(exc).__name__
            return make_invariant(
                self.inv_id,
                code=self.code,
                status="UNKNOWN",
                severity="warning",
                component=self.component,
                formula=self.formula,
                message=f"Not verified, the check itself failed: {error}",
                metric_value=None,
                threshold=None,
                evidence={"check_error": error},
            )
