"""Idle cash seen through the sleeves, and the netting of their orders."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from hl_quant.analytics.lookthrough import extract_sleeve_cash_and_sweep
from hl_quant.common.portfolio_store import portfolio_store
from hl_quant.diagnostics.telemetry._shared import _STRATEGY_FOLDERS, _f, _read_json
from hl_quant.diagnostics.telemetry.lookthrough import (
    _autopilot_allocation_map,
    _compute_sleeve_locked_usd,
)
from hl_quant.portfolio.cta_idle_cash import cta_idle_cash_and_swept_tier0


def netting_diagnostics(data_root: Path) -> dict[str, Any]:
    """Netting diagnostics from ``hl_autopilot/netting_snapshot.json``."""
    net_snap = _read_json(portfolio_store(data_root).netting_snapshot) or {}
    sum_abs_deltas = _f(net_snap.get("gross_order_notional_usd"))
    netted_offset_two_way = _f(net_snap.get("netted_offset_usd"))
    matched_internal = _f(net_snap.get("matched_internal_volume_usd"), round(0.5 * netted_offset_two_way, 2))
    net_deltas = round(max(0.0, sum_abs_deltas - netted_offset_two_way), 2)
    net_eff_pct = _f(net_snap.get("netting_efficiency_pct"))
    why_zero = None
    if matched_internal <= 0.0:
        why_zero = (
            "sleeves_execute_in_isolated_paper_ledgers"
            if sum_abs_deltas > 0.0
            else "no_overlapping_coin_exposures_across_sleeves"
        )
    return {
        "sum_abs_sleeve_deltas_usd": round(sum_abs_deltas, 2),
        "net_portfolio_deltas_usd": net_deltas,
        "matched_internal_volume_usd": round(matched_internal, 2),
        "netting_efficiency_pct": round(net_eff_pct, 2),
        "pretrade_netting_efficiency_pct": round(_f(net_snap.get("pretrade_netting_efficiency_pct")), 2),
        "pretrade_estimated_fee_savings_usd": round(_f(net_snap.get("pretrade_estimated_fee_savings_usd")), 4),
        "standing_freed_margin_usd": round(_f(net_snap.get("standing_freed_margin_usd")), 2),
        "standing_margin_recycle_apr_pct": round(_f(net_snap.get("standing_margin_recycle_apr_pct")), 4),
        "why_zero_reason": why_zero,
    }


def idle_cash_by_sleeve(
    data_root: Path,
    ap: dict[str, Any] | None,
    sleeve_rows: list[dict[str, Any]],
    *,
    overview: dict[str, Any] | None,
    tier0_apr: float,
) -> dict[str, float]:
    """Idle cash of each sleeve scaled to the fund's actual allocation, using the unified locked-capital helper."""
    idle_by_sleeve: dict[str, float] = {}
    alloc_map = _autopilot_allocation_map(ap)
    seen_idle_sleeves: set[str] = set()
    idle_candidates: list[tuple[str, float]] = []
    for s_row in sleeve_rows:
        sn = str(s_row.get("sleeve") or "")
        if not sn:
            continue
        seen_idle_sleeves.add(sn)
        idle_candidates.append((sn, max(0.0, _f(s_row.get("allocation_usd"), _f(alloc_map.get(sn))))))
    for sn, alloc_val in alloc_map.items():
        if sn not in seen_idle_sleeves:
            idle_candidates.append((sn, max(0.0, _f(alloc_val))))

    for sname, alloc_u in idle_candidates:
        if alloc_u <= 0.0:
            continue
        if sname == "crisis_cta":
            _, cta_unswept = cta_idle_cash_and_swept_tier0(ap, alloc_u)
            if cta_unswept > 0.01:
                idle_by_sleeve["crisis_cta"] = round(cta_unswept, 2)
            continue
        if sname not in _STRATEGY_FOLDERS:
            continue
        folder = _STRATEGY_FOLDERS[sname]
        s_doc = (
            (overview or {}).get(sname)
            if isinstance((overview or {}).get(sname), dict)
            else _read_json(data_root / folder / "state.json")
        )
        if isinstance(s_doc, dict):
            s_eq = max(_f(s_doc.get("equity_usd")), 1.0)
            s_locked = _compute_sleeve_locked_usd(sname, s_doc)
            cash_info = extract_sleeve_cash_and_sweep(s_doc, eq=s_eq, locked=s_locked, tier0_apr=tier0_apr)
            unallocated_in_sleeve = float(cash_info["uninvested_cash_usd"])
            scaled_idle = round(alloc_u * min(1.0, unallocated_in_sleeve / s_eq), 2)
            if scaled_idle > 0.0:
                idle_by_sleeve[sname] = scaled_idle
    return idle_by_sleeve
