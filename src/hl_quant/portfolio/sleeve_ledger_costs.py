"""Observed span and rotation cost of a sleeve, read from its loaded tick ledger (no I/O)."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import pandas as pd

from hl_quant.common.num import as_float as _sf

_TS_COL_CANDIDATES: tuple[str, ...] = ("tick_ms", "ts_ms", "tick_hour_ms", "hour_ms", "observed_at_ms")


def _parse_utc_ms(raw: Any) -> int:
    if not raw:
        return 0
    s = str(raw).strip()
    for fmt in ("%Y-%m-%d %H:%M:%S UTC", "%Y-%m-%d %H:%M UTC", "%Y-%m-%dT%H:%M:%SZ"):
        try:
            dt = datetime.strptime(s, fmt).replace(tzinfo=timezone.utc)
            return int(dt.timestamp() * 1000)
        except ValueError:
            continue
    return 0


def _ticks_observed_days(df: pd.DataFrame | None) -> float:
    if df is None or df.empty:
        return 1.0
    ts_col = next((c for c in _TS_COL_CANDIDATES if c in df.columns), None)
    if ts_col is None:
        return max(1.0 / 24.0, len(df) / 24.0)
    vals = pd.to_numeric(df[ts_col], errors="coerce").dropna()
    if len(vals) < 2:
        return 1.0 / 24.0
    span_days = (float(vals.max()) - float(vals.min())) / 86_400_000.0
    return max(1.0 / 24.0, span_days)


def _post_bootstrap_cost_usd(df: pd.DataFrame | None, cost_col: str, fallback_total_cost: float) -> float:
    """Exclude tick-0 cold-start initial portfolio build fee when >= 2 ticks exist."""
    if df is None or df.empty or cost_col not in df.columns or len(df) < 2:
        return max(0.0, fallback_total_cost)
    ts_col = next((c for c in _TS_COL_CANDIDATES if c in df.columns), None)
    ordered = df.sort_values(ts_col) if ts_col is not None else df
    vals = pd.to_numeric(ordered[cost_col], errors="coerce").fillna(0.0).abs()
    return float(vals.iloc[1:].sum())


def _observed_rotation(ticks: pd.DataFrame | None, daily_cost: float) -> float:
    """One cumulative snapshot cannot distinguish opening costs from recurring turnover."""
    if ticks is None or len(ticks) < 2:
        return 0.0
    ts_col = next((key for key in _TS_COL_CANDIDATES if key in ticks.columns), None)
    if ts_col is None or pd.to_numeric(ticks[ts_col], errors="coerce").nunique() < 2:
        return 0.0
    return daily_cost


def _sleeve_churn_cost_usd(
    df: pd.DataFrame | None,
    cost_col: str,
    *,
    total_costs_usd: float,
    open_entry_costs_usd: float,
    open_positions: list[tuple[str, dict[str, Any]]] | None = None,
) -> float:
    """Compute ongoing rotation/churn costs without double-subtracting open entry fees.

    - When ``df`` lacks ``cost_col`` or has ``< 2`` ticks, returns ``max(0, total_costs_usd - open_entry_costs_usd)``
      so ``open_entry_costs_usd`` is never subtracted twice from the fallback.
    - When slicing ``df.iloc[1:]`` (excluding tick-0 cold-start fees), subtracts ONLY entry fees of
      currently open positions opened strictly after tick-0 (``opened_ms > tick0_ts``), because positions
      opened at/before tick-0 already had their entry costs excluded by ``iloc[1:]``.
    """
    if df is None or df.empty or cost_col not in df.columns or len(df) < 2:
        return max(0.0, total_costs_usd - open_entry_costs_usd)
    ts_col = next((c for c in _TS_COL_CANDIDATES if c in df.columns), None)
    ordered = df.sort_values(ts_col) if ts_col is not None else df
    post_costs = _post_bootstrap_cost_usd(ordered, cost_col, 0.0)
    tick0_ts = _sf(ordered[ts_col].iloc[0], 0.0) if ts_col is not None else 0.0
    if open_positions is not None and tick0_ts > 0.0:
        post_tick0_open_entry = 0.0
        for _sym, pos in open_positions:
            if not isinstance(pos, dict):
                continue
            opened_ms = int(_sf(pos.get("opened_ms"), 0.0))
            if opened_ms <= 0:
                opened_ms = _parse_utc_ms(pos.get("opened_at_utc"))
            if opened_ms > tick0_ts:
                post_tick0_open_entry += abs(_sf(pos.get("cum_cost_usd"), _sf(pos.get("entry_cost_usd"), 0.0)))
        return max(0.0, post_costs - post_tick0_open_entry)
    return max(0.0, post_costs)
