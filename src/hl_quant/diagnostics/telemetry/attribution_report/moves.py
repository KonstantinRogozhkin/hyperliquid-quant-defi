"""Daily moves of the sleeves: the largest one of the last 24h and their correlation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from hl_quant.common.io import dict_or_empty
from hl_quant.diagnostics.telemetry._shared import _STRATEGY_FOLDERS, _f
from hl_quant.diagnostics.telemetry.lookthrough import _sleeve_daily_returns, _sleeve_intraday_nav_move_24h_pct


def sleeve_moves(data_root: Path, ap: dict[str, Any] | None) -> tuple[float, dict[str, dict[str, float]], float | None]:
    """``(max 24h sleeve NAV move pct, correlation matrix, its shrinkage)``; Ledoit-Wolf shrunk for short windows."""
    series_map: dict[str, pd.Series] = {}
    max_nav_move_24h_pct = 0.0
    # Only a sleeve the fund holds can explain a move of the fund's weights.
    ap_doc = dict_or_empty(ap)
    held = {
        name
        for key in ("sleeve_allocations_usd", "portable_alpha_overlay_usd")
        for name, usd in dict_or_empty(ap_doc.get(key)).items()
        if _f(usd) > 1.0
    } | {
        str(s.get("name"))
        for s in (ap_doc.get("sleeves") or [])
        if isinstance(s, dict) and _f(s.get("allocation_usd")) > 1.0
    }
    for sname, folder in _STRATEGY_FOLDERS.items():
        ticks_f = data_root / folder / "ticks.parquet"
        intraday_move = _sleeve_intraday_nav_move_24h_pct(ticks_f) if sname in held else 0.0
        if intraday_move > max_nav_move_24h_pct:
            max_nav_move_24h_pct = intraday_move
        ser = _sleeve_daily_returns(ticks_f)
        if ser is not None:
            series_map[sname] = ser
            if len(ser) >= 1 and sname in held:
                max_nav_move_24h_pct = max(max_nav_move_24h_pct, abs(float(ser.iloc[-1])) * 100.0)
    corr_matrix: dict[str, dict[str, float]] = {}
    corr_shrinkage_delta: float | None = None
    if len(series_map) >= 2:
        from hl_quant.portfolio.projection import ledoit_wolf_shrink_corr

        aligned = pd.DataFrame(series_map).dropna(how="all")
        corr_matrix, corr_shrinkage_delta = ledoit_wolf_shrink_corr(aligned)
    return max_nav_move_24h_pct, corr_matrix, corr_shrinkage_delta
