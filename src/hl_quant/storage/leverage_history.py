"""Gross leverage history of a paper book, read back from its persisted ticks."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from hl_quant.common.degradation import note_degraded


def leverage_stats_30d(ticks_path: Path, current_leverage: float, now_ms: int) -> tuple[float, float]:
    """Compute Neutral-style ``(leverage_30d_avg, leverage_30d_max)`` from persisted tick history."""
    vals = [current_leverage]
    if ticks_path.is_file():
        try:
            df = pd.read_parquet(ticks_path)
            if not df.empty and "gross_leverage" in df.columns and "tick_ms" in df.columns:
                if "nav_guard_triggered" in df.columns:
                    ng = df["nav_guard_triggered"].map(lambda v: bool(v) if pd.notna(v) else False)
                    if bool((~ng).any()):
                        df = df.loc[~ng]
                cutoff = now_ms - 30 * 24 * 3_600_000
                recent = df.loc[df["tick_ms"] >= cutoff, "gross_leverage"].dropna().astype(float).tolist()
                vals = recent + [current_leverage]
        except Exception as exc:  # noqa: BLE001 - a torn tick file: the current leverage alone
            note_degraded(__name__, "leverage_stats_30d", exc)
    avg_lev = sum(vals) / len(vals)
    max_lev = max(vals)
    return round(avg_lev, 3), round(max_lev, 3)
