"""Promotion Gate: is a virtual portfolio's live track good enough to replace the live fund's policy?

Pure functions: tick ledgers (DataFrames) in, a dict out; no file is read here. Read only. Nothing here switches the fund: ``ready`` only says the evidence for a one-line change of
``config/portfolios/autopilot.yaml`` exists. The fund owner still makes that change in a reviewed PR.

Both tick ledgers (``hl_autopilot/ticks.parquet`` and ``hl_portfolios/<id>/ticks.parquet``) are reduced to
the daily excess return over Tier-0 on completed UTC days, the way the forward trial counts them: a day runs
from the last tick of the previous UTC day to the last tick of the day, the day of the latest tick is still
open, and a day with a gap of more than 6 hours between ticks is not covered. On the days both portfolios
cover, the daily delta (candidate minus live fund) is valued on the live fund's NAV at the day's open and
scored with the forward trial's own rule (``excess.score_excess``, shared with the trial cohort):

Only the days both ran the policies they run now are counted: the comparison starts at the last ``config_hash``
change of either ledger, and for an AI Arena arm not before the Arena's current period. Days against a policy the
fund has already replaced say nothing about replacing the one it runs.

* at least 30 aligned days;
* the stationary-bootstrap 95% CI of the mean daily delta lies above 0;
* the summed delta stays above 0 without the candidate's best day;
* the candidate's drawdown over the window is at most 0.5%;
* the summed delta stays above 0 with the candidate's fund-level costs (rebalance costs, fees, CTA turnover)
  charged a second time (the 2x cost stress). Child-book costs are already inside both portfolios' returns.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from hl_quant.autopilot.portfolios.cohort import AI_ARENA_COHORT, arena_period_start_ms
from hl_quant.autopilot.portfolios.excess import (
    LEDGER_COLUMNS as EXCESS_COLUMNS,
    MAX_DRAWDOWN_PCT,
    MIN_DAYS,
    daily_excess,
    day_iso,
    latest_epoch,
    max_drawdown_pct,
    paired_delta_usd,
    score_excess,
    virtual_excess_pct,
)
from hl_quant.autopilot.portfolios.spec import PRIMARY_ID

# What the gate reads from a tick ledger: the excess over Tier-0 and the policy each tick ran on.
LEDGER_COLUMNS = (*EXCESS_COLUMNS, "config_hash")


def _policy_start_ms(ticks: pd.DataFrame | None) -> int | None:
    """First tick of the policy this ledger runs now, or ``None`` when the ledger does not name its policies."""
    if ticks is None or ticks.empty or not {"tick_ms", "config_hash"} <= set(ticks.columns):
        return None
    current = latest_epoch(ticks)
    # Without a hash on its last tick the current policy is unknown: nothing before it can be counted.
    return int(ticks["tick_ms"].max() if current.empty else current["tick_ms"].iloc[0])


def promotion_gate(
    candidate_ticks: pd.DataFrame | None,
    primary_ticks: pd.DataFrame | None,
    *,
    has_limits: bool = True,
    since_ms: int | None = None,
) -> dict[str, Any]:
    """Score a virtual portfolio's track against the live fund's on their aligned days. Read only.

    ``has_limits=False`` marks a portfolio without risk limits (the forward trial's unconstrained control, profile
    A): it is scored like any other but never ``ready``, since the live fund's file must list every limit.
    ``since_ms`` starts the comparison no earlier than that (a cohort's own period).
    """
    starts = [ms for ms in (since_ms, _policy_start_ms(candidate_ticks), _policy_start_ms(primary_ticks)) if ms]
    since = max(starts, default=None)
    if since is not None:
        candidate_ticks, primary_ticks = (
            None if ticks is None or "tick_ms" not in ticks.columns else ticks[ticks["tick_ms"] >= since]
            for ticks in (candidate_ticks, primary_ticks)
        )
    candidate = daily_excess(candidate_ticks)
    primary = daily_excess(primary_ticks)
    aligned = [
        day
        for day in sorted(candidate.keys() & primary.keys())
        if candidate[day]["covered"] and primary[day]["covered"]
    ]
    delta = paired_delta_usd(candidate, primary, aligned)
    extra_costs = sum(candidate[d]["cost"] * primary[d]["open_usd"] for d in aligned)
    total = float(sum(delta))
    stressed = total - extra_costs
    drawdown = (
        max_drawdown_pct(candidate_ticks, candidate[aligned[0]]["open_ms"], candidate[aligned[-1]]["close_ms"])
        if aligned
        else 0.0
    )
    stats = score_excess(delta, max_drawdown_pct=drawdown, stressed_excess=stressed)
    ci = stats.get("mean_daily_excess_ci95_usd")
    without_best = stats.get("excess_without_best_day_usd")
    blockers: list[str] = []
    if len(delta) < MIN_DAYS:
        blockers.append("collecting")
    else:
        if not ci or ci[0] <= 0:
            blockers.append("ci_not_above_zero")
        if without_best is None or without_best <= 0:
            blockers.append("depends_on_best_day")
        if drawdown > MAX_DRAWDOWN_PCT:
            blockers.append("drawdown")
        if stressed <= 0:
            blockers.append("fails_double_costs")
    if not has_limits:
        blockers.append("no_risk_limits")
    ready = bool(stats.get("evidence_sufficient", False)) and has_limits
    return {
        "baseline": PRIMARY_ID,
        "days": len(delta),
        "min_days": MIN_DAYS,
        "first_day": day_iso(aligned[0]) if aligned else None,
        "last_day": day_iso(aligned[-1]) if aligned else None,
        "delta_excess_usd": round(total, 2),
        "mean_daily_delta_usd": round(total / len(delta), 4) if delta else None,
        "ci95_usd": [round(float(v), 4) for v in ci] if ci else None,
        "delta_without_best_day_usd": None if without_best is None else round(float(without_best), 2),
        "stressed_delta_usd": round(stressed, 2),
        "max_drawdown_pct": round(drawdown, 4),
        "ready": ready,
        "blockers": blockers,
    }


def promotion_field(spec: Any, candidate_ticks: pd.DataFrame | None, primary_ticks: pd.DataFrame | None) -> dict[str, Any]:
    """``{"promotion": ...}`` for a virtual portfolio's compare row; a portfolio without limits is never ready."""
    since_ms: int | None = None
    if spec.cohort == AI_ARENA_COHORT and candidate_ticks is not None and len(candidate_ticks.get("tick_ms", ())):
        since_ms = arena_period_start_ms(int(candidate_ticks["tick_ms"].max()))
    gate = promotion_gate(candidate_ticks, primary_ticks, has_limits=spec.policy is not None, since_ms=since_ms)
    return {"promotion": gate}


__all__ = ["LEDGER_COLUMNS", "MIN_DAYS", "daily_excess", "promotion_field", "promotion_gate", "virtual_excess_pct"]
