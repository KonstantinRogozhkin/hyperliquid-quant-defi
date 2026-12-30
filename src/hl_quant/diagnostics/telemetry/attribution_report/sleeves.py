"""P&L and weights per sleeve of the fund."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from hl_quant.common.num import round_shown
from hl_quant.diagnostics.standards import canonical_strategy_id, strategy_mode
from hl_quant.diagnostics.telemetry._shared import _f
from hl_quant.diagnostics.telemetry.legacy_attribution import (
    LEGACY_PRE_SCHEMA_SLEEVE_KEY,
    LEGACY_PRE_SCHEMA_SLEEVE_LABEL,
    _reconstruct_historical_sleeve_pnl,
    _reconstruct_legacy_null_weight_attribution,
)


def state_sleeve_pnl(ap: dict[str, Any] | None) -> dict[str, float]:
    """``sleeve_cum_pnl_usd`` of the state, completed from the counters of the internal sleeves."""
    sleeve_pnl_itd: dict[str, float] = {}
    if isinstance(ap, dict):
        raw_spnl = ap.get("sleeve_cum_pnl_usd")
        if isinstance(raw_spnl, dict):
            for k, v in raw_spnl.items():
                sleeve_pnl_itd[str(k)] = round(_f(v), 2)
        cta_pnl = _f((ap.get("cta_state") or {}).get("cum_pnl_usd"))
        if "crisis_cta" not in sleeve_pnl_itd and cta_pnl != 0.0:
            sleeve_pnl_itd["crisis_cta"] = round(cta_pnl, 2)
        t0_yield = _f(ap.get("cum_tier0_lending_yield_usd"))
        if "tier0_lending_reserve" not in sleeve_pnl_itd and t0_yield != 0.0:
            sleeve_pnl_itd["tier0_lending_reserve"] = round(t0_yield, 2)
        hlp_yield = _f(ap.get("cum_hlp_savings_yield_usd"))
        if "hlp_savings_reserve" not in sleeve_pnl_itd and hlp_yield != 0.0:
            sleeve_pnl_itd["hlp_savings_reserve"] = round(hlp_yield, 2)
    return sleeve_pnl_itd


def backfill_missing_pnl(
    data_root: Path, ap: dict[str, Any] | None, rebal_df: pd.DataFrame | None, sleeve_pnl_itd: dict[str, float]
) -> None:
    """Rebuild the sleeves a state older than ``sleeve_pnl_backfill_v1`` reports as zero."""
    if isinstance(ap, dict) and not ap.get("sleeve_pnl_backfill_v1"):
        reconstructed_pnl = _reconstruct_historical_sleeve_pnl(data_root, ap, rebal_df)
        for sname, rval in reconstructed_pnl.items():
            if abs(_f(sleeve_pnl_itd.get(sname))) < 1e-6 and abs(rval) >= 1e-6:
                sleeve_pnl_itd[sname] = round(rval, 2)


def build_sleeve_rows(
    ap: dict[str, Any] | None, sleeve_pnl_itd: dict[str, float]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """``(rows, residual dust)``: held sleeves in the order of the state, then the retired ones that left a P&L."""
    sleeve_rows: list[dict[str, Any]] = []
    seen_row_sleeves: set[str] = set()
    residual_dust_sleeves: list[dict[str, Any]] = []
    if isinstance(ap, dict):
        for s in ap.get("sleeves") or []:
            if not isinstance(s, dict) or not s.get("name"):
                continue
            sname = str(s["name"])
            seen_row_sleeves.add(sname)
            tw = round(_f(s.get("target_weight_pct")), 2)
            aw = round(_f(s.get("actual_weight_pct")), 2)
            alloc_u = round(_f(s.get("allocation_usd")), 2)
            sleeve_rows.append(
                {
                    "sleeve": sname,
                    "strategy_id": canonical_strategy_id(sname),
                    "mode": strategy_mode(sname),
                    "label": str(s.get("label") or sname),
                    "target_weight_pct": tw,
                    "actual_weight_pct": aw,
                    "allocation_usd": alloc_u,
                    "pnl_itd_usd": sleeve_pnl_itd.get(sname, 0.0),
                }
            )
            if tw <= 0.0 and aw > 0.1 and alloc_u > 1.0:
                residual_dust_sleeves.append(
                    {
                        "sleeve": sname,
                        "strategy_id": canonical_strategy_id(sname),
                        "target_weight_pct": tw,
                        "actual_weight_pct": aw,
                        "allocation_usd": alloc_u,
                    }
                )
    for hist_sname, hist_pnl in sorted(sleeve_pnl_itd.items()):
        if hist_sname not in seen_row_sleeves and abs(hist_pnl) >= 0.01:
            seen_row_sleeves.add(hist_sname)
            hist_label = (
                LEGACY_PRE_SCHEMA_SLEEVE_LABEL
                if hist_sname == LEGACY_PRE_SCHEMA_SLEEVE_KEY
                else f"{hist_sname} (retired)"
            )
            sleeve_rows.append(
                {
                    "sleeve": hist_sname,
                    "strategy_id": canonical_strategy_id(hist_sname),
                    "mode": strategy_mode(hist_sname),
                    "label": hist_label,
                    "target_weight_pct": 0.0,
                    "actual_weight_pct": 0.0,
                    "allocation_usd": 0.0,
                    "pnl_itd_usd": round(hist_pnl, 2),
                }
            )
    return sleeve_rows, residual_dust_sleeves


def settle_sleeve_rows(
    data_root: Path,
    ap: dict[str, Any] | None,
    rebal_df: pd.DataFrame | None,
    sleeve_rows: list[dict[str, Any]],
    *,
    master_net_pnl: float,
    eff_rebal_cost: float,
    cum_fees_usd: float,
) -> tuple[float, float]:
    """``(sum of sleeve P&L, unattributed P&L)``; rewrites ``sleeve_rows`` when a rebuilt history explains more."""
    attributed_sleeve_sum = sum(_f(r.get("pnl_itd_usd")) for r in sleeve_rows)
    unattributed_pnl = round(master_net_pnl - (attributed_sleeve_sum - eff_rebal_cost - cum_fees_usd), 2)

    # Reconcile pre-v2 states that stamped sleeve_pnl_backfill_v1=True without backfilling pre-upgrade sleeve PnL
    if isinstance(ap, dict) and not ap.get("sleeve_pnl_backfill_v2") and abs(unattributed_pnl) > 0.50:
        reconstructed_v2 = _reconstruct_historical_sleeve_pnl(data_root, ap, rebal_df)
        if reconstructed_v2:
            merged_pnl_by_sleeve: dict[str, float] = {str(r["sleeve"]): _f(r.get("pnl_itd_usd")) for r in sleeve_rows}
            for sname, rval in reconstructed_v2.items():
                if sname in merged_pnl_by_sleeve or abs(rval) >= 0.01:
                    merged_pnl_by_sleeve[sname] = round(rval, 2)
            rec_sum = sum(merged_pnl_by_sleeve.values())
            rec_unattr = round(master_net_pnl - (rec_sum - eff_rebal_cost - cum_fees_usd), 2)
            if abs(rec_unattr) < abs(unattributed_pnl):
                row_by_name = {r["sleeve"]: r for r in sleeve_rows}
                for sname, rval in reconstructed_v2.items():
                    if sname in row_by_name:
                        row_by_name[sname]["pnl_itd_usd"] = round(rval, 2)
                    elif abs(rval) >= 0.01:
                        sleeve_rows.append(
                            {
                                "sleeve": sname,
                                "strategy_id": canonical_strategy_id(sname),
                                "mode": strategy_mode(sname),
                                "label": f"{sname} (retired)",
                                "target_weight_pct": 0.0,
                                "actual_weight_pct": 0.0,
                                "allocation_usd": 0.0,
                                "pnl_itd_usd": round(rval, 2),
                            }
                        )
                attributed_sleeve_sum = sum(_f(r.get("pnl_itd_usd")) for r in sleeve_rows)
                unattributed_pnl = round(master_net_pnl - (attributed_sleeve_sum - eff_rebal_cost - cum_fees_usd), 2)

    # Reconcile pre-v3 legacy states whose early rebalances lacked weight snapshots without
    # fabricating pre-upgrade external sleeve PnL by extrapolating later weights backward.
    if isinstance(ap, dict) and not ap.get("sleeve_pnl_backfill_v3") and abs(unattributed_pnl) > 0.50:
        target_gross_sleeve_v3 = round(master_net_pnl + eff_rebal_cost + cum_fees_usd, 2)
        rec_v3 = _reconstruct_legacy_null_weight_attribution(
            data_root,
            ap,
            rebal_df,
            target_gross_sleeve_usd=target_gross_sleeve_v3,
        )
        if rec_v3:
            rec_v3_sum = sum(_f(v) for v in rec_v3.values())
            rec_v3_unattr = round(master_net_pnl - (rec_v3_sum - eff_rebal_cost - cum_fees_usd), 2)
            if abs(rec_v3_unattr) < abs(unattributed_pnl):
                row_by_name = {r["sleeve"]: r for r in sleeve_rows}
                for row in sleeve_rows:
                    sname_r = str(row["sleeve"])
                    row["pnl_itd_usd"] = round(_f(rec_v3.get(sname_r), 0.0), 2)
                for sname_v3, rval_v3 in rec_v3.items():
                    if sname_v3 not in row_by_name and abs(rval_v3) >= 0.01:
                        lbl_v3 = (
                            LEGACY_PRE_SCHEMA_SLEEVE_LABEL
                            if sname_v3 == LEGACY_PRE_SCHEMA_SLEEVE_KEY
                            else f"{sname_v3} (retired)"
                        )
                        sleeve_rows.append(
                            {
                                "sleeve": sname_v3,
                                "strategy_id": canonical_strategy_id(sname_v3),
                                "mode": strategy_mode(sname_v3),
                                "label": lbl_v3,
                                "target_weight_pct": 0.0,
                                "actual_weight_pct": 0.0,
                                "allocation_usd": 0.0,
                                "pnl_itd_usd": round(rval_v3, 2),
                            }
                        )
                attributed_sleeve_sum = sum(_f(r.get("pnl_itd_usd")) for r in sleeve_rows)
                unattributed_pnl = round(master_net_pnl - (attributed_sleeve_sum - eff_rebal_cost - cum_fees_usd), 2)
    return attributed_sleeve_sum, round_shown(unattributed_pnl, 2)
