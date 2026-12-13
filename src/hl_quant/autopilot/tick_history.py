"""Column and timestamp handling shared by Autopilot's Parquet readers."""

from __future__ import annotations

import pandas as pd


def _numeric_column(frame: pd.DataFrame, name: str) -> pd.Series:
    """Preserve the original index and mark invalid numeric cells as missing."""
    series = pd.to_numeric(frame[name], errors="coerce")
    if not isinstance(series, pd.Series):
        raise ValueError(f"Expected a single numeric column {name}")
    return series


def _ordered_ticks(frame: pd.DataFrame) -> pd.DataFrame:
    """Keep the last row per millisecond. Legacy series without dates retain row order."""
    name = next((key for key in ("ts_ms", "tick_ms", "timestamp_ms") if key in frame.columns), None)
    if name is None:
        return frame
    timestamps = _numeric_column(frame, name)
    valid = timestamps.notna()
    if not valid.any():
        return frame
    # Sort indices separately so no scratch column leaks into caller-supplied data.
    times = timestamps.loc[valid].astype("int64")
    ordered = frame.loc[valid].copy()
    ordered.index = times
    ordered = ordered.sort_index(kind="stable")
    return ordered.loc[~ordered.index.duplicated(keep="last")].reset_index(drop=True)


def _accepted_ticks(frame: pd.DataFrame) -> pd.DataFrame:
    """Exclude clamped NAV observations without dropping valid rows from legacy histories."""
    if "nav_guard_triggered" not in frame.columns:
        return frame
    clamped = frame["nav_guard_triggered"].fillna(False).astype(bool)
    return frame.loc[~clamped]
