"""Promotion Gate: is a virtual portfolio's live track good enough to replace the live fund's policy?

Read only. Nothing here switches the fund: ``ready`` only says the evidence for a one-line change of
``config/portfolios/autopilot.yaml`` exists. The fund owner still makes that change in a reviewed PR.

Both tick ledgers (``hl_autopilot/ticks.parquet`` and ``hl_portfolios/<id>/ticks.parquet``) are reduced to
the daily excess return over Tier-0 on completed UTC days, the way the forward trial counts them: a day runs
from the last tick of the previous UTC day to the last tick of the day, the day of the latest tick is still
open, and a day with a gap of more than 6 hours between ticks is not covered. On the days both portfolios
cover, the daily delta (candidate minus live fund) is valued on the live fund's NAV at the day's open and
scored with the forward trial's own rule (``score_trial``):

* at least 30 aligned days;
* the stationary-bootstrap 95% CI of the mean daily delta lies above 0;
* the summed delta stays above 0 without the candidate's best day;
* the candidate's drawdown over the window is at most 0.5%;
* the summed delta stays above 0 with the candidate's fund-level costs (rebalance costs, fees, CTA turnover)
  charged a second time (the 2x cost stress). Child-book costs are already inside both portfolios' returns.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from hl_quant.autopilot.portfolios.spec import PRIMARY_ID
from hl_quant.autopilot.risk_budget import DAY_MS
from hl_quant.autopilot.trial import score_trial

# score_trial's own thresholds, repeated here only to name the blockers.
MIN_DAYS = 30
MAX_DRAWDOWN_PCT = 0.5
# A gap between two ticks longer than this leaves the day uncovered (the forward trial's coverage rule).
MAX_TICK_GAP_MS = 6 * 3_600_000
COST_COLUMNS = (
    "rebalance_cost_usd",
    "fund_mgmt_fee_usd",
    "fund_crystallized_fee_usd",
    "fund_cta_turnover_usd",
    "overlay_rebal_cost_usd",
)
LEDGER_COLUMNS = ("tick_ms", "net_equity_usd", "tier0_lending_apr_pct", *COST_COLUMNS)
YEAR_MS = 365 * DAY_MS


def _clean(ticks: pd.DataFrame | None) -> pd.DataFrame:
    """Ticks sorted by time with a positive, finite net equity; one row per tick time."""
    if ticks is None or len(ticks) == 0 or not {"tick_ms", "net_equity_usd"} <= set(ticks.columns):
        return pd.DataFrame(columns=list(LEDGER_COLUMNS))
    df = pd.DataFrame({col: pd.to_numeric(ticks[col], errors="coerce") for col in LEDGER_COLUMNS if col in ticks})
    df = df[np.isfinite(df["tick_ms"]) & np.isfinite(df["net_equity_usd"]) & (df["net_equity_usd"] > 0)]
    df = df.sort_values("tick_ms", kind="stable").drop_duplicates("tick_ms", keep="last")
    for col in LEDGER_COLUMNS:
        if col not in df:
            df[col] = 0.0
    costs = df[list(COST_COLUMNS)].fillna(0.0).clip(lower=0.0)
    df[list(COST_COLUMNS)] = costs
    return df.reset_index(drop=True)


def daily_excess(ticks: pd.DataFrame | None) -> dict[int, dict[str, Any]]:
    """Completed UTC days of one ledger: excess return over Tier-0, fund costs and coverage, by day number."""
    df = _clean(ticks)
    if len(df) < 2:
        return {}
    ts = df["tick_ms"].to_numpy(dtype=float)
    equity = df["net_equity_usd"].to_numpy(dtype=float)
    costs = df[list(COST_COLUMNS)].to_numpy(dtype=float).sum(axis=1)
    raw_apr = df["tier0_lending_apr_pct"].to_numpy(dtype=float)
    apr = np.zeros_like(raw_apr)
    last = 0.0
    for i, value in enumerate(raw_apr):
        if math.isfinite(value) and value > 0.0:
            last = value
        apr[i] = last
    days = (ts // DAY_MS).astype(np.int64)
    # Index of the last tick of each UTC day; the latest day is still open.
    closes = {int(day): int(np.flatnonzero(days == day)[-1]) for day in np.unique(days)}
    ordered = sorted(closes)
    out: dict[int, dict[str, Any]] = {}
    for prev_day, day in zip(ordered[:-2], ordered[1:-1], strict=True):
        if day != prev_day + 1:
            continue  # no tick on the previous calendar day: the day has no opening mark
        a, b = closes[prev_day], closes[day]
        steps = range(a + 1, b + 1)
        tier0 = 1.0
        for i in steps:
            tier0 *= 1.0 + apr[i] / 100.0 * (ts[i] - ts[i - 1]) / YEAR_MS
        gaps = np.diff(ts[a : b + 1])
        out[day] = {
            "open_ms": int(ts[a]),
            "close_ms": int(ts[b]),
            "open_usd": float(equity[a]),
            "excess": float(equity[b] / equity[a] - tier0),
            "cost": float(costs[a + 1 : b + 1].sum() / equity[a]),
            "covered": bool(gaps.size and gaps.max() <= MAX_TICK_GAP_MS),
        }
    return out


def _max_drawdown_pct(ticks: pd.DataFrame | None, start_ms: int, end_ms: int) -> float:
    df = _clean(ticks)
    curve = df.loc[(df["tick_ms"] >= start_ms) & (df["tick_ms"] <= end_ms), "net_equity_usd"].to_numpy(dtype=float)
    if curve.size < 2:
        return 0.0
    peak = np.maximum.accumulate(curve)
    return float(np.max(1.0 - curve / peak) * 100.0)


def _day_iso(day: int) -> str:
    return pd.Timestamp(day * DAY_MS, unit="ms", tz="UTC").strftime("%Y-%m-%d")


def promotion_gate(candidate_ticks: pd.DataFrame | None, primary_ticks: pd.DataFrame | None) -> dict[str, Any]:
    """Score a virtual portfolio's track against the live fund's on their aligned days. Read only."""
    candidate = daily_excess(candidate_ticks)
    primary = daily_excess(primary_ticks)
    aligned = [
        day
        for day in sorted(candidate.keys() & primary.keys())
        if candidate[day]["covered"] and primary[day]["covered"]
    ]
    delta = [(candidate[d]["excess"] - primary[d]["excess"]) * primary[d]["open_usd"] for d in aligned]
    extra_costs = sum(candidate[d]["cost"] * primary[d]["open_usd"] for d in aligned)
    total = float(sum(delta))
    stressed = total - extra_costs
    drawdown = (
        _max_drawdown_pct(candidate_ticks, candidate[aligned[0]]["open_ms"], candidate[aligned[-1]]["close_ms"])
        if aligned
        else 0.0
    )
    stats = score_trial(delta, max_drawdown_pct=drawdown, stressed_excess=stressed)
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
    ready = bool(stats.get("evidence_sufficient", False))
    return {
        "baseline": PRIMARY_ID,
        "days": len(delta),
        "min_days": MIN_DAYS,
        "first_day": _day_iso(aligned[0]) if aligned else None,
        "last_day": _day_iso(aligned[-1]) if aligned else None,
        "delta_excess_usd": round(total, 2),
        "mean_daily_delta_usd": round(total / len(delta), 4) if delta else None,
        "ci95_usd": [round(float(v), 4) for v in ci] if ci else None,
        "delta_without_best_day_usd": None if without_best is None else round(float(without_best), 2),
        "stressed_delta_usd": round(stressed, 2),
        "max_drawdown_pct": round(drawdown, 4),
        "ready": ready,
        "blockers": blockers,
    }


def read_ledger(path: Any) -> pd.DataFrame | None:
    """The columns of a tick ledger the gate needs, or None when it cannot be read."""
    try:
        frame = pd.read_parquet(path)
    except Exception:  # noqa: BLE001 - a missing or unreadable ledger only leaves the gate collecting
        return None
    return frame[[c for c in LEDGER_COLUMNS if c in frame.columns]]


__all__ = ["MIN_DAYS", "daily_excess", "promotion_gate", "read_ledger"]
