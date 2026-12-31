"""P&L, turnover and rebalance cost of a window shorter than the whole history."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from hl_quant.diagnostics.telemetry._shared import _f
from hl_quant.diagnostics.telemetry.attribution_report.rebalances import RebalanceJournal
from hl_quant.diagnostics.telemetry.legacy_attribution import _parse_weight_json
from hl_quant.diagnostics.window_pnl import window_sleeve_pnl
from hl_quant.domain.share_history import fund_ledger


@dataclass(frozen=True)
class WindowResult:
    pnl_usd: float
    turnover_usd: float
    rebalance_cost_usd: float
    reconciliation: dict[str, Any]


def window_result(
    data_root: Path,
    ap_raw: dict[str, Any] | None,
    ap_ticks_df: pd.DataFrame | None,
    rebal_df: pd.DataFrame | None,
    sleeve_rows: list[dict[str, Any]],
    journal: RebalanceJournal,
    *,
    norm_window: str,
    cutoff_ms: int,
    rt_ap: dict[str, Any],
    reconciliation: dict[str, Any],
) -> WindowResult:
    """Adds ``pnl_window_usd`` to every sleeve row and the ``window_*`` lines to the reconciliation."""
    window_turnover_usd = round(journal.turnover_usd, 2)
    window_rebalance_cost_usd = round(journal.cost_usd, 2)
    ledger = fund_ledger(ap_ticks_df, ap_raw or {})
    bounds = ledger.bounds(cutoff_ms) if ledger else None
    window_pnl_usd = round(bounds[1] - bounds[0], 2) if bounds else 0.0
    if ap_ticks_df is not None and not ap_ticks_df.empty and "rebalance_cost_usd" in ap_ticks_df.columns:
        t_col_rc = next((c for c in ("tick_ms", "ts_ms") if c in ap_ticks_df.columns), None)
        if t_col_rc:
            in_rc = ap_ticks_df[ap_ticks_df[t_col_rc].astype(float) >= float(cutoff_ms)]
            if not in_rc.empty:
                ticks_win_rc = float(in_rc["rebalance_cost_usd"].fillna(0.0).abs().sum())
                window_rebalance_cost_usd = round(max(window_rebalance_cost_usd, ticks_win_rc), 2)
    # Per-sleeve P&L on the capital each sleeve held at the time, not on today's allocation.
    win_by_sleeve = window_sleeve_pnl(
        data_root,
        ap_ticks_df,
        rebal_df,
        cutoff_ms=float(cutoff_ms),
        allocations_now={str(r.get("sleeve") or ""): _f(r.get("allocation_usd")) for r in sleeve_rows},
        parse_weights=_parse_weight_json,
        yield_stack_apr_pct=_f(rt_ap.get("yield_stack_apr_pct")),
    )
    for s_row in sleeve_rows:
        s_row["pnl_window_usd"] = win_by_sleeve.get(str(s_row.get("sleeve") or ""))
    any_win_sleeve = bool(win_by_sleeve)
    win_sleeve_sum = sum(win_by_sleeve.values())
    if any_win_sleeve or window_rebalance_cost_usd > 0.0 or window_pnl_usd != 0.0:
        reconciliation = {
            **reconciliation,
            "window": norm_window,
            "window_pnl_usd": window_pnl_usd,
            "window_sum_sleeve_pnl_usd": round(win_sleeve_sum, 2) if any_win_sleeve else None,
            "window_rebalance_costs_usd": round(-abs(window_rebalance_cost_usd), 2)
            if window_rebalance_cost_usd > 0
            else 0.0,
            # Fund fees, overlay legs and marks between sleeve ticks: what the rebuilt sleeve P&L does not cover.
            "window_unattributed_pnl_usd": (
                round(window_pnl_usd - win_sleeve_sum + abs(window_rebalance_cost_usd), 2) if any_win_sleeve else None
            ),
        }
    return WindowResult(window_pnl_usd, window_turnover_usd, window_rebalance_cost_usd, reconciliation)
