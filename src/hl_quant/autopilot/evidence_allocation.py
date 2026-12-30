"""Forward-trial profile D: allocate active capital only on live evidence of excess over Tier-0.

The production allocator blends fixed priors, quote-based carry estimates, floors and tilts. Profile D
replaces only the model targets of market-neutral sleeves with one explicit rule and keeps the rest of
the risk machinery (EWMA, step limits, hard caps, coin and cluster limits) shared with the other
profiles, so ``D - B`` in the forward trial measures the allocation rule itself:

* passive core, Crisis-CTA and HLP keep the base model weights;
* only sleeves the base model admits (weight > 0) are sized: admission gates (sandbox, readiness,
  graduation, quarantine) stay with the shared machinery, profile D changes sizing only;
* a sleeve with fewer than ``min_evidence_days`` of live history, or with an inconclusive record,
  gets a fixed incubation weight (no backtest, prior or quoted carry);
* a sleeve whose daily excess over Tier-0 has ``t <= max_loss_t_stat`` gets nothing;
* sleeves with ``t >= min_t_stat`` share ``active_budget`` in proportion to ``t`` (signal to noise),
  capped per sleeve;
* everything left goes to the Tier-0 reserve, which never drops below the shared
  ``min_tier0_reserve_weight`` liquidity floor (the active part shrinks instead).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

import numpy as np

from hl_quant.autopilot.expected_returns import _select_payback_return_series
from hl_quant.autopilot.risk_budget import RESERVE, PaperRiskPolicy
from hl_quant.common.num import as_float

# Kept at the base model weight: reserves, the passive yield core and the directional hedge.
BASE_KEYS = frozenset({"hyperevm_yield_stack", "hlp_savings_reserve", "crisis_cta"})
NON_SLEEVE_KEYS = BASE_KEYS | {RESERVE, "uninvested_cash", "cash"}
# Finite stand-in for a zero-variance record: its sign decides, its size passes any threshold.
ZERO_VARIANCE_T_STAT = 50.0
# Below this |excess| (APR %) a zero-variance record decides nothing: compounding a Tier-0 accrual
# hourly already beats the simple daily benchmark by ~0.001% APR.
ZERO_VARIANCE_MIN_EXCESS_APR_PCT = 0.1


def _complete_daily_returns(rets: list[float], dts: list[float] | None) -> list[float]:
    """Compounded returns over exact 24h buckets of elapsed time; an unfinished last bucket is dropped.

    Tick returns are measured against the previous equity, so they compound: a day is the product of
    its ``1 + r`` (summing would credit volatility as return). A tick interval that crosses midnight
    is split between the two days geometrically, pro rata to time, so every kept bucket spans exactly
    24h and matches the one day of Tier-0 it is compared with. A partial day would be charged a full
    day of Tier-0 and weigh as a full observation.
    """
    log_sums: dict[int, float] = {}
    hours: dict[int, float] = {}
    elapsed = 0.0
    for i, r in enumerate(rets):
        dt_h = max(0.05, float(dts[i])) if dts is not None else 4.0
        log_growth = math.log1p(max(float(r), -0.999999))
        start, end = elapsed, elapsed + dt_h
        while end - start > 1e-9:
            day = int((start + 1e-9) // 24.0)
            seg_end = min(end, (day + 1) * 24.0)
            log_sums[day] = log_sums.get(day, 0.0) + log_growth * (seg_end - start) / dt_h
            hours[day] = hours.get(day, 0.0) + (seg_end - start)
            start = seg_end
        elapsed = end
    return [math.expm1(log_sums[d]) for d in sorted(log_sums) if hours[d] >= 24.0 - 1e-6]


def tier0_apr_by_day(sleeves: Mapping[str, Mapping[str, Any]]) -> dict[str, float]:
    """Tier-0 rate (APR %) per UTC day the fund's journal recorded, from the reserve's sleeve record."""
    known = (sleeves.get(RESERVE) or {}).get("apr_by_day")
    return dict(known) if isinstance(known, dict) else {}


def tier0_daily_returns(days: Sequence[str], by_day: Mapping[str, float], *, tier0_apr_pct: float) -> np.ndarray:
    """What Tier-0 paid on each of ``days``, as a daily return at the rate of that day.

    Idle capital earns the reserve rate of its day. Against today's rate its past days turn into an excess as
    soon as the rate falls, and a sleeve that has not traded for weeks reads as the best one. A day the journal
    has no rate for takes the last known one before it, or the first known one; an empty journal means today's.
    """
    known = sorted(by_day)
    rates: list[float] = []
    for day in days:
        before = [d for d in known if d <= day]
        rates.append(float(by_day[before[-1] if before else known[0]]) if known else float(tier0_apr_pct))
    return np.maximum(np.asarray(rates, dtype=float), 0.0) / 100.0 / 365.0


def elapsed_days_utc(s_info: Mapping[str, Any], n: int) -> list[str]:
    """UTC dates of the first ``n`` elapsed 24h buckets of ``full_returns``; empty without timestamps."""
    ends, dts = s_info.get("full_returns_end_ms"), s_info.get("full_returns_dt_hours")
    if not (isinstance(ends, list) and isinstance(dts, list) and ends and len(ends) == len(dts)):
        return []
    # The middle of a bucket names its day: most of the 24h fall on it.
    middle = float(ends[0]) / 1000.0 - float(dts[0]) * 3600.0 + 43_200.0
    return [datetime.fromtimestamp(middle + i * 86_400.0, tz=timezone.utc).strftime("%Y-%m-%d") for i in range(n)]


@dataclass(frozen=True)
class EvidencePolicy(PaperRiskPolicy):
    """Paper risk limits of profile B plus the evidence allocation rule."""

    allocator: str = "evidence_v1"
    min_evidence_days: float = 10.0
    min_t_stat: float = 2.0
    max_loss_t_stat: float = -1.0
    active_budget: float = 0.25
    max_sleeve_weight: float = 0.10
    incubation_weight: float = 0.01
    max_incubation_total: float = 0.05

    def allocate(
        self,
        sleeves: dict[str, dict[str, Any]],
        base: dict[str, float],
        *,
        tier0_apr_pct: float,
        min_tier0_weight: float = 0.0,
    ) -> tuple[dict[str, float], dict[str, Any]]:
        return evidence_target_weights(
            sleeves, base, policy=self, tier0_apr_pct=tier0_apr_pct, min_tier0_weight=min_tier0_weight
        )


def sleeve_evidence(
    s_info: dict[str, Any], *, tier0_apr_pct: float, tier0_by_day: Mapping[str, float] | None = None
) -> dict[str, float]:
    """Daily excess over Tier-0 on the sleeve's whole live track (config epochs are not cut)."""
    full = s_info.get("full_returns")
    if isinstance(full, list) and len(full) >= 2:
        rets = [float(r) for r in full if isinstance(r, (int, float)) and math.isfinite(float(r))]
        raw_dts = s_info.get("full_returns_dt_hours")
        dts = [float(d) for d in raw_dts] if isinstance(raw_dts, list) and len(raw_dts) == len(rets) else None
    else:
        rets, dts = _select_payback_return_series(s_info)
    hours = sum(max(0.05, d) for d in dts) if dts is not None else float(len(rets)) * 4.0
    days = hours / 24.0
    daily = np.asarray(_complete_daily_returns(rets, dts), dtype=float)
    dates = elapsed_days_utc(s_info, int(daily.size)) if tier0_by_day else []
    excess = daily - (
        tier0_daily_returns(dates, tier0_by_day or {}, tier0_apr_pct=tier0_apr_pct)
        if dates
        else max(0.0, tier0_apr_pct) / 100.0 / 365.0
    )
    n = int(excess.size)
    if n < 2:
        return {"days": round(days, 2), "n_days": n, "t_stat": 0.0, "excess_apr_pct": 0.0}
    sd = float(np.std(excess, ddof=1))
    mean = float(np.mean(excess))
    if sd > 1e-12:
        t_stat = mean / (sd / math.sqrt(n))
    else:
        # A constant record is as conclusive as it gets: keep its direction.
        material = abs(mean) * 365.0 * 100.0 >= ZERO_VARIANCE_MIN_EXCESS_APR_PCT
        t_stat = math.copysign(ZERO_VARIANCE_T_STAT, mean) if material else 0.0
    return {
        "days": round(days, 2),
        "n_days": n,
        "t_stat": round(t_stat, 3),
        "excess_apr_pct": round(mean * 365.0 * 100.0, 3),
    }


def evidence_target_weights(
    sleeves: dict[str, dict[str, Any]],
    base: dict[str, float],
    *,
    policy: EvidencePolicy,
    tier0_apr_pct: float,
    min_tier0_weight: float = 0.0,
) -> tuple[dict[str, float], dict[str, Any]]:
    """Profile D weights (sum to 1) and a per-sleeve decision record for telemetry."""
    out = {k: max(0.0, as_float(base.get(k), 0.0)) for k in sorted(BASE_KEYS) if k in base}
    decisions: dict[str, dict[str, Any]] = {}
    proven: dict[str, float] = {}
    incubating: list[str] = []
    by_day = tier0_apr_by_day(sleeves)
    for name in sorted(k for k in base if k not in NON_SLEEVE_KEYS):
        info = sleeves.get(name) or {}
        if not info.get("active") or as_float(base.get(name), 0.0) <= 1e-6:
            out[name] = 0.0
            continue
        ev = sleeve_evidence(info, tier0_apr_pct=tier0_apr_pct, tier0_by_day=by_day)
        if ev["days"] < policy.min_evidence_days:
            decision = "incubating"
            incubating.append(name)
        elif ev["t_stat"] >= policy.min_t_stat:
            decision = "proven"
            proven[name] = ev["t_stat"]
        elif ev["t_stat"] <= policy.max_loss_t_stat:
            decision = "losing"
            out[name] = 0.0
        else:
            decision = "inconclusive"
            incubating.append(name)
        decisions[name] = {**ev, "decision": decision}

    incubation = policy.incubation_weight
    if incubating and incubation * len(incubating) > policy.max_incubation_total:
        incubation = policy.max_incubation_total / len(incubating)
    for name in incubating:
        out[name] = incubation

    # Water-fill the active budget in proportion to t, never above the per-sleeve cap.
    remaining = dict(proven)
    budget = max(0.0, policy.active_budget)
    while remaining and budget > 1e-9:
        total_t = sum(remaining.values())
        capped = {k for k, t in remaining.items() if budget * t / total_t >= policy.max_sleeve_weight}
        if not capped:
            for k, t in remaining.items():
                out[k] = budget * t / total_t
            break
        for k in capped:
            out[k] = policy.max_sleeve_weight
            budget -= policy.max_sleeve_weight
            remaining.pop(k)

    # The active part fits in what the passive core and the Tier-0 liquidity floor leave; it shrinks
    # pro rata, never the core or the floor.
    active_keys = [k for k in out if k not in BASE_KEYS and k != RESERVE]
    active_total = sum(out[k] for k in active_keys)
    room = max(0.0, 1.0 - max(0.0, min_tier0_weight) - sum(out[k] for k in sorted(BASE_KEYS) if k in out))
    active_scale = 1.0
    if active_total > room + 1e-12:
        active_scale = room / active_total if active_total > 1e-12 else 0.0
        for k in active_keys:
            out[k] *= active_scale
    for name in decisions:
        decisions[name]["weight"] = round(out.get(name, 0.0), 6)
    out[RESERVE] = max(0.0, 1.0 - sum(v for k, v in out.items() if k != RESERVE))
    telemetry = {
        "allocator": policy.allocator,
        "tier0_apr_pct": round(tier0_apr_pct, 4),
        "active_budget": policy.active_budget,
        "incubation_weight": round(incubation, 6),
        "min_tier0_weight": round(max(0.0, min_tier0_weight), 6),
        "active_scale": round(active_scale, 6),
        "sleeves": decisions,
    }
    return out, telemetry
