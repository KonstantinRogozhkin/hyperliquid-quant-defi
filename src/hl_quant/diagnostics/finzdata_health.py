"""Conditional FinzData feed freshness check for Doctor diagnostics."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from hl_quant.diagnostics.standards import _f, _make_check


def append_finzdata_health_check(
    data_root: Path,
    checks: list[dict[str, Any]],
    active_anomalies: list[dict[str, Any]],
    *,
    anomaly_from_check: Callable[..., dict[str, Any]],
) -> None:
    """Append conditional FinzData freshness check without altering legacy baseline snapshots."""
    if not (data_root / "hl_finzdata_feed" / "snapshot.json").is_file():
        return
    from hl_quant.data.finzdata_feed import build_finzdata_feed_view

    fz_view = build_finzdata_feed_view(data_root)
    fz_status = str(fz_view.get("status") or "unknown")
    fz_age_raw = fz_view.get("age_hours")
    fz_age = _f(fz_age_raw, 0.0) if fz_age_raw is not None else None
    fz_errs = int(_f(fz_view.get("errors_count"), 0.0))
    fz_warn = fz_status in ("error", "unavailable") or fz_errs > 0 or fz_age is None or fz_age > 36.0
    fz_summary = (
        f"FinzData feed {fz_status}: age={fz_age:.1f}h errors={fz_errs}"
        if fz_age is not None
        else f"FinzData feed {fz_status}: errors={fz_errs}"
    )
    checks.append(
        _make_check(
            "finzdata_feed_health",
            category="data_quality",
            status="WARN" if fz_warn else "OK",
            summary=fz_summary,
            metric_value=round(fz_age, 2) if fz_age is not None else 0.0,
            threshold=36.0,
            affected_strategies=["finzdata_feed_daily", "lab_v5_finzdata_macro", "hip3_paper"],
            hint="Inspect hl_finzdata_feed/snapshot.json and confirm FINZDATA_API_KEY + HL_FINZDATA_FEED_ENABLED=true.",
            evidence={"status": fz_status, "age_hours": fz_age, "errors_count": fz_errs},
        )
    )
    if fz_warn:
        active_anomalies.append(
            anomaly_from_check(checks[-1], code="FINZDATA_FEED_STALE_OR_ERROR", component="finzdata_feed")
        )


__all__ = ["append_finzdata_health_check"]
