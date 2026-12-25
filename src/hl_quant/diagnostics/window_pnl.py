"""Per-sleeve P&L of the fund over a time window, on the capital each sleeve held at the time.

Each fund tick journals what every sleeve earned in it (``sleeve_pnl_json``). Ticks without that record are
rebuilt from the rebalance log: between two rebalances a sleeve's money grows with the sleeve's own equity from the
weight the first one left.
Applying the whole window's return to today's allocation instead hides a sleeve that was cut after its loss.
"""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import pandas as pd

from hl_quant.common.frames import string_records
from hl_quant.common.num import opt_finite_float
from hl_quant.common.parquet import read_parquet_cached
from hl_quant.diagnostics.telemetry._shared import _STRATEGY_FOLDERS, _f, _row_ts_ms

HOUR_MS = 3_600_000.0
HOURS_PER_YEAR = 8_760.0
TIER0 = "tier0_lending_reserve"
YIELD_STACK = "hyperevm_yield_stack"
CTA = "crisis_cta"


class _Curve:
    """A sleeve's equity as the fund saw it: the last sleeve tick at or before a moment."""

    def __init__(self, path: Path) -> None:
        self.ts: list[float] = []
        self.eq: list[float] = []
        df = read_parquet_cached(path)
        if df is None or df.empty:
            return
        ts_col = next((c for c in ("tick_ms", "ts_ms") if c in df.columns), None)
        eq_col = next((c for c in ("equity_usd", "gross_equity_usd", "share_price") if c in df.columns), None)
        if ts_col is None or eq_col is None:
            return
        work = df[[ts_col, eq_col]].apply(pd.to_numeric, errors="coerce").dropna().sort_values(ts_col)
        work = work[work[eq_col] > 0.0]
        self.ts = [float(v) for v in work[ts_col]]
        self.eq = [float(v) for v in work[eq_col]]

    def at(self, t_ms: float) -> float | None:
        if not self.ts:
            return None
        return self.eq[max(0, bisect_right(self.ts, t_ms) - 1)]


def _segments(
    rebalances: pd.DataFrame | None,
    parse_weights: Callable[[Any], dict[str, float]],
    cutoff_ms: float,
    end_ms: float,
    allocations_now: Mapping[str, float],
) -> list[tuple[float, float, float, dict[str, float]]]:
    """``(anchor, start, end, sleeve USD at the anchor)`` pieces that cover the window between rebalances."""
    log = [] if rebalances is None or rebalances.empty else sorted(
        ((float(_row_ts_ms(r)), r) for r in string_records(rebalances) if _row_ts_ms(r) > 0), key=lambda x: x[0]
    )
    log = [(t, r) for t, r in log if t <= end_ms]
    out: list[tuple[float, float, float, dict[str, float]]] = []

    def usd(record: Mapping[str, Any], key: str) -> dict[str, float]:
        equity = _f(record.get("gross_equity_usd"))
        return {k: w * equity for k, w in parse_weights(record.get(key)).items() if w > 0.0}

    before = [x for x in log if x[0] <= cutoff_ms]
    inside = [x for x in log if x[0] > cutoff_ms]
    first_end = inside[0][0] if inside else end_ms
    if before and (held := usd(before[-1][1], "after_weights_json")):
        out.append((before[-1][0], cutoff_ms, first_end, held))
    elif inside and (held := usd(inside[0][1], "before_weights_json")):
        out.append((first_end, cutoff_ms, first_end, held))
    elif not inside:
        out.append((end_ms, cutoff_ms, end_ms, {k: v for k, v in allocations_now.items() if v > 0.0}))
    for i, (t, record) in enumerate(inside):
        nxt = inside[i + 1][0] if i + 1 < len(inside) else end_ms
        if nxt > t and (held := usd(record, "after_weights_json")):
            out.append((t, t, nxt, held))
    return out


def window_sleeve_pnl(
    data_root: Path,
    fund_ticks: pd.DataFrame | None,
    rebalances: pd.DataFrame | None,
    *,
    cutoff_ms: float,
    allocations_now: Mapping[str, float],
    parse_weights: Callable[[Any], dict[str, float]],
    yield_stack_apr_pct: float = 0.0,
) -> dict[str, float]:
    """USD each sleeve earned for the fund after ``cutoff_ms``; a sleeve that cannot be priced is left out."""
    if fund_ticks is None or fund_ticks.empty or "tick_ms" not in fund_ticks.columns:
        return {}
    ticks = fund_ticks.assign(tick_ms=pd.to_numeric(fund_ticks["tick_ms"], errors="coerce")).dropna(subset=["tick_ms"])
    ticks = ticks.sort_values("tick_ms")
    end_ms = float(ticks["tick_ms"].iloc[-1])
    # As the fund's own window P&L does, start from the last tick before the cutoff.
    earlier = ticks.loc[ticks["tick_ms"] < cutoff_ms, "tick_ms"]
    start_ms = float(earlier.iloc[-1]) if not earlier.empty else float(ticks["tick_ms"].iloc[0])
    if end_ms <= start_ms:
        return {}

    curves: dict[str, _Curve] = {}
    out: dict[str, float] = {}
    # Runs of ticks without a record of their own are rebuilt: older ones, and those old code wrote during a rollback.
    runs: list[list[float]] = []
    mark = start_ms
    records = ticks["sleeve_pnl_json"] if "sleeve_pnl_json" in ticks.columns else [None] * len(ticks)
    for tick_ms, record in zip(ticks["tick_ms"], records, strict=True):
        if tick_ms <= start_ms:
            continue
        if isinstance(record, str):
            for sleeve, usd in parse_weights(record).items():
                out[sleeve] = out.get(sleeve, 0.0) + usd
        elif runs and runs[-1][1] == mark:
            runs[-1][1] = float(tick_ms)
        else:
            runs.append([mark, float(tick_ms)])
        mark = float(tick_ms)
    segments = [seg for lo, hi in runs for seg in _segments(rebalances, parse_weights, lo, hi, allocations_now)]
    for anchor, seg_start, seg_end, held in segments:
        for sleeve, usd in held.items():
            if sleeve in _STRATEGY_FOLDERS:
                curve = curves.setdefault(sleeve, _Curve(data_root / _STRATEGY_FOLDERS[sleeve] / "ticks.parquet"))
                base, first, last = curve.at(anchor), curve.at(seg_start), curve.at(seg_end)
                if base and first and last:
                    out[sleeve] = out.get(sleeve, 0.0) + usd * (last - first) / base
        rows = ticks[(ticks["tick_ms"] > seg_start) & (ticks["tick_ms"] <= seg_end)]
        prev = seg_start
        for row in rows.to_dict("records"):
            years = (float(row["tick_ms"]) - prev) / HOUR_MS / HOURS_PER_YEAR
            prev = float(row["tick_ms"])
            if TIER0 in held and not row.get("reserve_accrual_paused") is True:
                rate = opt_finite_float(row.get("tier0_lending_apr_pct")) or 0.0
                out[TIER0] = out.get(TIER0, 0.0) + held[TIER0] * rate / 100.0 * years
            if YIELD_STACK in held:
                booked = opt_finite_float(row.get("yield_stack_pnl_usd"))
                earned = held[YIELD_STACK] * yield_stack_apr_pct / 100.0 * years if booked is None else booked
                out[YIELD_STACK] = out.get(YIELD_STACK, 0.0) + earned
            if CTA in held:
                ret = opt_finite_float(row.get("cta_net_ret_pct")) or 0.0
                out[CTA] = out.get(CTA, 0.0) + held[CTA] * ret / 100.0
    return {k: round(v, 2) for k, v in out.items()}
