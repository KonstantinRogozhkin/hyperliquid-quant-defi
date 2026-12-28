"""``return_evidence``: how much of a strategy's readiness its history really supports.

The readiness score takes the Sharpe ratio at face value and calls 14 days a full track record, so a lucky month
scores like a proven strategy. Here the Sharpe axis uses the 95% lower bound and the track record needs 90 days.

Display only. The Autopilot takes its weight caps from ``readiness``, so this lives in a separate field.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from hl_quant.common.num import as_float, opt_finite_float

# Normal quantile of a one-sided 95% bound.
Z_95_ONE_SIDED = 1.6448536269514722
EVIDENCE_MIN_DAYS = 90
FULL_SCORE_SHARPE = 2.0
# The weights of ``readiness.score_pct``.
AXIS_WEIGHTS: dict[str, float] = {
    "sharpe": 0.25,
    "drawdown": 0.20,
    "neutrality": 0.15,
    "execution": 0.15,
    "payback": 0.15,
    "track_record": 0.10,
}


def _score(value: float, full: float) -> float:
    return round(max(0.0, min(1.0, value / full)) * 100.0, 1)


def return_evidence(row: Mapping[str, Any], readiness: Mapping[str, Any]) -> dict[str, Any]:
    """Evidence behind a leaderboard ``row``: ``unproven`` (the 95% bound of the net Sharpe is not above zero),
    ``early`` (above zero, under 90 days of history) or ``proven``."""
    low95 = opt_finite_float(row.get("sharpe_net_low95"))
    days = int(as_float(row.get("days_tracked"), 0.0))
    raw_axes = readiness.get("axes") or {}
    axes = {k: as_float(raw_axes.get(k), 0.0) for k in AXIS_WEIGHTS}
    axes["sharpe"] = min(axes["sharpe"], _score(low95, FULL_SCORE_SHARPE) if low95 is not None else 0.0)
    axes["track_record"] = min(axes["track_record"], _score(days, EVIDENCE_MIN_DAYS))
    if low95 is None or low95 <= 0.0:
        status = "unproven"
    else:
        status = "early" if days < EVIDENCE_MIN_DAYS else "proven"
    return {
        "status": status,
        "sharpe_low95": low95,
        "days": days,
        "min_days": EVIDENCE_MIN_DAYS,
        "score_pct": round(sum(w * axes[k] for k, w in AXIS_WEIGHTS.items()), 1),
        "axes": axes,
    }
