"""Excess over Tier-0 from a portfolio's tick ledger, and its statistics.

One implementation for the two readers that judge a portfolio's live track: the forward-trial cohort
(:mod:`.cohort`, each profile against Tier-0 and the pre-registered paired comparisons) and the Promotion
Gate (:mod:`.promotion`, a virtual portfolio against the live fund).

* :func:`daily_excess` reduces a tick ledger to completed UTC days: a day runs from the last tick of the
  previous UTC day to the last tick of the day, the day of the latest tick is still open, and a day with a
  gap of more than 6 hours between ticks is not covered.
* :func:`score_excess` is the evidence rule on a series of daily excess (USD): at least 30 days, the
  stationary-bootstrap 95% CI of the mean above 0, the sum above 0 without the best day, a drawdown of at most
  0.5% and a positive result with costs charged twice.
* :func:`paired_test` gives simultaneous (Bonferroni) bootstrap intervals for several paired daily deltas.

Pure functions: DataFrames and lists in, dicts out; nothing is read or written here.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
import math
from typing import Any

import numpy as np
import pandas as pd

from hl_quant.autopilot.risk_budget import DAY_MS

MIN_DAYS = 30
MAX_DRAWDOWN_PCT = 0.5
# A gap between two ticks longer than this leaves the day uncovered.
MAX_TICK_GAP_MS = 6 * 3_600_000
# Fund-level costs of one tick (rebalance costs, fees, CTA turnover). Child-book costs are inside the returns.
COST_COLUMNS = (
    "rebalance_cost_usd",
    "fund_mgmt_fee_usd",
    "fund_crystallized_fee_usd",
    "fund_cta_turnover_usd",
)
LEDGER_COLUMNS = ("tick_ms", "net_equity_usd", "tier0_lending_apr_pct", *COST_COLUMNS, "overlay_rebal_cost_usd")
YEAR_MS = 365 * DAY_MS
# Seed of every bootstrap here: the same track always gets the same interval.
SEED = 73


def clean_ledger(ticks: pd.DataFrame | None) -> pd.DataFrame:
    """Ticks sorted by time with a positive, finite net equity; one row per tick time."""
    if ticks is None or len(ticks) == 0 or not {"tick_ms", "net_equity_usd"} <= set(ticks.columns):
        return pd.DataFrame(columns=list(LEDGER_COLUMNS))
    df = pd.DataFrame({col: pd.to_numeric(ticks[col], errors="coerce") for col in LEDGER_COLUMNS if col in ticks})
    if "reserve_accrual_paused" in ticks.columns:
        df["reserve_accrual_paused"] = ticks["reserve_accrual_paused"].fillna(False).astype(bool)
    df = df[np.isfinite(df["tick_ms"]) & np.isfinite(df["net_equity_usd"]) & (df["net_equity_usd"] > 0)]
    df = df.sort_values("tick_ms", kind="stable").drop_duplicates("tick_ms", keep="last")
    for col in LEDGER_COLUMNS:
        if col not in df:
            df[col] = 0.0
    costs = df[list(COST_COLUMNS)].fillna(0.0).clip(lower=0.0)
    # GrossSettlement already folds the overlay into rebalance_cost_usd. Older / partial
    # ledgers may only report the component. Charge at least that amount, never both.
    costs["rebalance_cost_usd"] = np.maximum(
        costs["rebalance_cost_usd"], df["overlay_rebal_cost_usd"].fillna(0.0)
    )
    df[list(COST_COLUMNS)] = costs
    return df.reset_index(drop=True)


def _tier0_apr(df: pd.DataFrame) -> np.ndarray:
    """Tier-0 APR (%) per tick, the last positive reading carried forward over missing ones.

    Ticks with ``reserve_accrual_paused=True`` earn 0% in the benchmark without erasing the last
    observed positive APR for subsequent unpaused ticks.
    """
    raw = df["tier0_lending_apr_pct"].to_numpy(dtype=float)
    paused = (
        df["reserve_accrual_paused"].fillna(False).astype(bool).to_numpy()
        if "reserve_accrual_paused" in df.columns
        else np.zeros(len(raw), dtype=bool)
    )
    apr = np.zeros_like(raw)
    last = 0.0
    for i, value in enumerate(raw):
        if paused[i]:
            apr[i] = 0.0
            continue
        if math.isfinite(value) and value > 0.0:
            last = value
        apr[i] = last
    return apr


def _tier0_growth(ts: np.ndarray, apr: np.ndarray, a: int, b: int) -> float:
    """Growth of Tier-0 lending from tick ``a`` to tick ``b``; each step earns the rate read at its end."""
    growth = 1.0
    for i in range(a + 1, b + 1):
        growth *= 1.0 + apr[i] / 100.0 * (ts[i] - ts[i - 1]) / YEAR_MS
    return growth


def latest_epoch(ticks: pd.DataFrame) -> pd.DataFrame:
    """Ticks since the last change of ``config_hash``: the days the portfolio ran the policy it runs now."""
    frame = ticks.sort_values("tick_ms", kind="stable").drop_duplicates("tick_ms", keep="last")
    if frame.empty or pd.isna(frame.config_hash.iloc[-1]) or not frame.config_hash.iloc[-1]:
        return frame.iloc[:0]
    changed = frame.config_hash.ne(frame.config_hash.shift()).fillna(True)
    return frame[changed.cumsum() == changed.sum()]


def common_ticks(ledgers: Iterable[pd.DataFrame | None]) -> frozenset[int]:
    """Tick times every ledger has. An out-of-cycle tick of one arm is in none of the others."""
    sets = [set(clean_ledger(df)["tick_ms"].astype("int64")) for df in ledgers]
    return frozenset(set.intersection(*sets)) if sets else frozenset()


def daily_excess(ticks: pd.DataFrame | None, *, marks: frozenset[int] | None = None) -> dict[int, dict[str, Any]]:
    """Completed UTC days of one ledger: excess return over Tier-0, fund costs and coverage, by day number.

    ``marks`` limits which ticks may close a day, so arms compared with each other are valued at the same moments.
    The ticks in between still count: their costs and Tier-0 accrual belong to the day.
    """
    df = clean_ledger(ticks)
    if len(df) < 2:
        return {}
    ts = df["tick_ms"].to_numpy(dtype=float)
    equity = df["net_equity_usd"].to_numpy(dtype=float)
    costs = df[list(COST_COLUMNS)].to_numpy(dtype=float).sum(axis=1)
    apr = _tier0_apr(df)
    days = (ts // DAY_MS).astype(np.int64)
    # Index of the last tick of each UTC day; the latest day is still open.
    usable = np.ones(len(ts), dtype=bool) if marks is None else np.isin(ts.astype(np.int64), list(marks))
    closes = {int(day): int(np.flatnonzero((days == day) & usable)[-1]) for day in np.unique(days[usable])}
    ordered = sorted(closes)
    out: dict[int, dict[str, Any]] = {}
    for prev_day, day in zip(ordered[:-2], ordered[1:-1], strict=True):
        if day != prev_day + 1:
            continue  # no tick on the previous calendar day: the day has no opening mark
        a, b = closes[prev_day], closes[day]
        gaps = np.diff(ts[a : b + 1])
        out[day] = {
            "open_ms": int(ts[a]),
            "close_ms": int(ts[b]),
            "open_usd": float(equity[a]),
            "excess": float(equity[b] / equity[a] - _tier0_growth(ts, apr, a, b)),
            "cost": float(costs[a + 1 : b + 1].sum() / equity[a]),
            "covered": bool(gaps.size and gaps.max() <= MAX_TICK_GAP_MS),
        }
    return out


def track_totals(ticks: pd.DataFrame | None, capital: float) -> dict[str, float] | None:
    """Whole-track totals of one ledger against its starting capital, or ``None`` without a tick.

    ``excess_usd`` is the net equity over the capital compounded at Tier-0 since the first tick; ``fund_costs_usd``
    sums the fund-level costs of every tick; the drawdown is measured from the higher of capital and the peak.
    """
    df = clean_ledger(ticks)
    if len(df) == 0:
        return None
    ts = df["tick_ms"].to_numpy(dtype=float)
    equity = df["net_equity_usd"].to_numpy(dtype=float)
    peak = np.maximum.accumulate(np.maximum(equity, capital))
    return {
        "first_ms": int(ts[0]),
        "last_ms": int(ts[-1]),
        "net_pnl_usd": float(equity[-1] - capital),
        "excess_usd": float(equity[-1] - capital * _tier0_growth(ts, _tier0_apr(df), 0, len(ts) - 1)),
        "fund_costs_usd": float(df[list(COST_COLUMNS)].to_numpy(dtype=float).sum()),
        "max_drawdown_pct": float(np.max(1.0 - equity / peak) * 100.0),
    }


def virtual_excess_pct(own: Mapping[str, Any] | None, start_cap: float | None) -> float | None:
    """Compute exact virtual portfolio excess (%) over Tier-0 from its tick ledger."""
    if own is None or own.get("ticks") is None or not start_cap or start_cap <= 0.0:
        return None
    totals = track_totals(own["ticks"], start_cap)
    return (totals["excess_usd"] / start_cap) * 100.0 if totals is not None else None


def max_drawdown_pct(ticks: pd.DataFrame | None, start_ms: int, end_ms: int) -> float:
    """Peak-to-trough drawdown (%) of the ledger's net equity between two tick times."""
    df = clean_ledger(ticks)
    curve = df.loc[(df["tick_ms"] >= start_ms) & (df["tick_ms"] <= end_ms), "net_equity_usd"].to_numpy(dtype=float)
    if curve.size < 2:
        return 0.0
    peak = np.maximum.accumulate(curve)
    return float(np.max(1.0 - curve / peak) * 100.0)


def stationary_bootstrap_indices(n_obs: int, *, n_bootstrap: int, rng: np.random.Generator) -> np.ndarray:
    """Politis-Romano (1994) stationary bootstrap: ``n_bootstrap`` rows of indices into ``range(n_obs)``.

    Blocks have a geometric length of mean ``n_obs ** (1/3)`` (at most a third of the sample) and wrap around the
    end, so the serial correlation of consecutive days survives the resampling. At least 100 rows.
    """
    n_boot = max(100, int(n_bootstrap))
    if n_obs <= 1:
        return np.zeros((n_boot, max(1, n_obs)), dtype=np.int64)
    block_len = max(1.0, min(n_obs / 3.0, float(n_obs) ** (1.0 / 3.0)))
    idx = np.empty((n_boot, n_obs), dtype=np.int64)
    idx[:, 0] = rng.integers(0, n_obs, size=n_boot)
    restart = rng.random(size=(n_boot, n_obs - 1)) < 1.0 / block_len
    fresh_starts = rng.integers(0, n_obs, size=(n_boot, n_obs - 1))
    for col in range(1, n_obs):
        idx[:, col] = np.where(restart[:, col - 1], fresh_starts[:, col - 1], (idx[:, col - 1] + 1) % n_obs)
    return idx


def score_excess(excess: Sequence[float], *, max_drawdown_pct: float, stressed_excess: float) -> dict[str, Any]:
    """Evidence rule on consecutive completed UTC days (daily USD), not on correlated intraday ticks."""
    stats: dict[str, Any] = {"days": len(excess), "evidence_sufficient": False}
    if len(excess) < MIN_DAYS:
        return stats
    idx = stationary_bootstrap_indices(len(excess), n_bootstrap=2000, rng=np.random.default_rng(SEED))
    means = np.asarray(excess)[idx].mean(axis=1)
    low, high = np.quantile(means, [0.025, 0.975])
    ex_best = sum(excess) - max(excess)
    stats.update(
        mean_daily_excess_ci95_usd=[round(float(low), 4), round(float(high), 4)],
        excess_without_best_day_usd=round(ex_best, 4),
        evidence_sufficient=bool(
            low > 0 and ex_best > 0 and max_drawdown_pct <= MAX_DRAWDOWN_PCT and stressed_excess > 0
        ),
    )
    return stats


def paired_delta_usd(
    candidate: Mapping[int, Mapping[str, Any]], baseline: Mapping[int, Mapping[str, Any]], days: Sequence[int]
) -> list[float]:
    """Daily excess of the candidate minus the baseline's, valued on the baseline's NAV at the day's open."""
    return [(candidate[d]["excess"] - baseline[d]["excess"]) * baseline[d]["open_usd"] for d in days]


def paired_test(
    deltas: Mapping[str, Sequence[float]], *, candidate_sufficient: Mapping[str, bool]
) -> dict[str, dict[str, Any]] | None:
    """Simultaneous 95% intervals (Bonferroni over ``deltas``) of the mean daily delta of each comparison.

    Every delta series covers the same days. A comparison is supported when its candidate passed the evidence
    rule on its own, the lower bound is above 0 and the summed delta survives without its best day. ``None``
    when a delta is not finite: the comparison cannot be scored at all.
    """
    if not deltas:
        return {}
    n = len(next(iter(deltas.values())))
    indices = stationary_bootstrap_indices(n, n_bootstrap=4000, rng=np.random.default_rng(SEED))
    tail = 0.025 / len(deltas)
    out: dict[str, dict[str, Any]] = {}
    for key, raw in deltas.items():
        delta = np.asarray(raw, dtype=float)
        if not np.all(np.isfinite(delta)):
            return None
        low, high = np.quantile(delta[indices].mean(axis=1), [tail, 1.0 - tail])
        out[key] = {
            "mean_daily_delta_usd": float(delta.mean()),
            "simultaneous_ci95_usd": [float(low), float(high)],
            "evidence_sufficient": bool(candidate_sufficient.get(key) and low > 0 and delta.sum() > delta.max()),
        }
    return out


def day_iso(day: int) -> str:
    return pd.Timestamp(day * DAY_MS, unit="ms", tz="UTC").strftime("%Y-%m-%d")


__all__ = [
    "COST_COLUMNS",
    "LEDGER_COLUMNS",
    "MAX_DRAWDOWN_PCT",
    "MAX_TICK_GAP_MS",
    "MIN_DAYS",
    "clean_ledger",
    "common_ticks",
    "daily_excess",
    "day_iso",
    "latest_epoch",
    "max_drawdown_pct",
    "paired_delta_usd",
    "paired_test",
    "score_excess",
    "stationary_bootstrap_indices",
    "track_totals",
]
