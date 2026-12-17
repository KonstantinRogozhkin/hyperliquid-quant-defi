"""Public scoreboard of the Autopilot forward trial: compact, read-only, no ledger internals.

Kept free of the tick/allocator imports so the API and the metrics exporter can read it cheaply.
"""

from __future__ import annotations

from typing import Any

from hl_quant.common.io import dict_or_empty
from hl_quant.common.num import opt_finite_float

# Pre-registered comparisons (candidate, baseline): risk limits against the unconstrained model,
# then the allocation rule (D), the coin limit (E) and the doubled risk budget (F) against B,
# and the market-neutral profile (N) against F, the profile it replaced in production.
COMPARISONS = (("B", "A"), ("C", "A"), ("D", "B"), ("E", "B"), ("F", "B"), ("N", "F"))
# The trial profile closest to the live paper fund. Since 2026-12-17 the fund runs portfolio V1
# (config/portfolios/autopilot.yaml): N's limits with fixed weights, which the trial does not replay.
LIVE_PROFILE = "N"
# The trial reaches its pre-registered review after this many aligned UTC days.
REVIEW_DAYS = 30

_CAP_FIELDS = ("cta_cap", "xs_cap", "coin_cap", "freeze_loss", "defensive_loss", "defensive_drawdown")


def _round(raw: Any, digits: int = 2) -> float | None:
    value = opt_finite_float(raw)
    return None if value is None else round(value, digits)


def _cumulative(daily: Any) -> list[float]:
    total = 0.0
    out: list[float] = []
    for raw in daily if isinstance(daily, list) else []:
        value = opt_finite_float(raw)
        if value is None:
            return []
        total += value
        out.append(round(total, 2))
    return out


def trial_scoreboard(summary: dict[str, Any] | None) -> dict[str, Any] | None:
    """Reduce ``forward_trial/summary.json`` to what the desk shows: P&L, excess over Tier-0, evidence."""
    if not isinstance(summary, dict) or not isinstance(summary.get("profiles"), dict):
        return None
    raw_profiles: dict[str, Any] = summary["profiles"]
    manifest = dict_or_empty(summary.get("manifest"))
    policies = dict_or_empty(manifest.get("profiles"))
    paired = dict_or_empty(summary.get("paired"))

    profiles: dict[str, Any] = {}
    for key in sorted(raw_profiles):
        row = raw_profiles[key]
        if not isinstance(row, dict):
            continue
        stats = dict_or_empty(row.get("statistics"))
        raw_policy = policies.get(key)
        policy = raw_policy if isinstance(raw_policy, dict) else None
        ci = stats.get("mean_daily_excess_ci95_usd")
        profiles[key] = {
            "is_live": key == LIVE_PROFILE,
            "caps": {f: opt_finite_float(policy.get(f)) for f in _CAP_FIELDS} if policy else None,
            "allocator": (policy or {}).get("allocator") or "model",
            "net_pnl_usd": _round(row.get("net_pnl_usd")),
            "excess_usd": _round(row.get("excess_usd")),
            "double_cost_excess_usd": _round(row.get("double_cost_excess_usd")),
            "max_drawdown_pct": _round(row.get("max_drawdown_pct"), 4),
            "coverage": bool(row.get("coverage", False)),
            "days": int(opt_finite_float(stats.get("days")) or 0),
            "evidence_sufficient": bool(stats.get("evidence_sufficient", False)),
            "mean_daily_excess_ci95_usd": [_round(v, 4) for v in ci] if isinstance(ci, list) and len(ci) == 2 else None,
            "cum_daily_excess_usd": _cumulative(row.get("daily_excess_usd")),
        }

    comparisons: list[dict[str, Any]] = []
    for key, ref in COMPARISONS:
        if key not in profiles or ref not in profiles:
            continue
        a, b = profiles[key]["excess_usd"], profiles[ref]["excess_usd"]
        test = dict_or_empty(paired.get(f"{key}-{ref}"))
        ci = test.get("simultaneous_ci95_usd")
        comparisons.append(
            {
                "id": f"{key}-{ref}",
                "candidate": key,
                "baseline": ref,
                "delta_excess_usd": None if a is None or b is None else round(a - b, 2),
                "mean_daily_delta_usd": _round(test.get("mean_daily_delta_usd"), 4),
                "simultaneous_ci95_usd": [_round(v, 4) for v in ci] if isinstance(ci, list) and len(ci) == 2 else None,
                "evidence_sufficient": bool(test.get("evidence_sufficient", False)),
            }
        )

    return {
        "status": summary.get("status") or "collecting",
        "live_profile": LIVE_PROFILE,
        "start_ms": opt_finite_float(summary.get("start_ms")),
        "last_ms": opt_finite_float(summary.get("last_ms")),
        "days": int(opt_finite_float(paired.get("days")) or 0),
        "review_days": REVIEW_DAYS,
        "aligned": bool(paired.get("aligned", False)),
        "complete": bool(summary.get("complete", False)),
        "benchmark": manifest.get("benchmark"),
        "starting_capital_usd": opt_finite_float(manifest.get("starting_capital_usd")),
        "environment_revision_count": int(opt_finite_float(summary.get("environment_revision_count")) or 0),
        "profiles": profiles,
        "comparisons": comparisons,
    }
