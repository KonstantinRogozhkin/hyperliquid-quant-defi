"""Sleeves held above their target weight, and what keeps them there."""

from __future__ import annotations

from typing import Any

from hl_quant.diagnostics.telemetry._shared import _f


def active_weight_constraints(
    ap: dict[str, Any] | None, sleeve_rows: list[dict[str, Any]], rt_ap: dict[str, Any]
) -> list[dict[str, Any]]:
    weight_constraints_active: list[dict[str, Any]] = []
    raw_wc = (ap or {}).get("weight_constraints_active") if isinstance(ap, dict) else None
    if isinstance(raw_wc, list) and raw_wc:
        weight_constraints_active = [dict(x) for x in raw_wc if isinstance(x, dict)]
    else:
        deficits_s = [
            (
                str(r["sleeve"]),
                (_f(r.get("target_weight_pct")) - _f(r.get("actual_weight_pct"))) / 100.0,
            )
            for r in sleeve_rows
            if (_f(r.get("target_weight_pct")) - _f(r.get("actual_weight_pct"))) > 0.2
        ]
        deficits_s.sort(key=lambda kv: -kv[1])
        top_dest = deficits_s[0][0] if deficits_s else None
        hlp_locked_flag = bool(rt_ap.get("hlp_lockup_active"))
        skip_rsn = str(rt_ap.get("rebalance_skip_reason") or "").strip()
        for r in sleeve_rows:
            sn = str(r.get("sleeve") or "")
            tw_f = round(_f(r.get("target_weight_pct")) / 100.0, 4)
            aw_f = round(_f(r.get("actual_weight_pct")) / 100.0, 4)
            if aw_f - tw_f > 0.002:
                if sn == "hlp_savings_reserve" and hlp_locked_flag:
                    cl_rsn = "hlp_96h_lockup_active"
                elif skip_rsn:
                    cl_rsn = skip_rsn
                elif tw_f <= 1e-6 and aw_f > 0.002:
                    # Legacy state without ``weight_constraints_active`` carries no unwind/step config,
                    # so name the observed condition instead of guessing a cap percentage.
                    cl_rsn = "zero_target_unwind_in_progress"
                else:
                    cl_rsn = "deadband_or_step_constraint"
                weight_constraints_active.append(
                    {
                        "sleeve": sn,
                        "target_weight": tw_f,
                        "actual_weight": aw_f,
                        "clamp_reason": cl_rsn,
                        "blocked_destination_sleeve": top_dest if top_dest != sn else None,
                    }
                )
    return weight_constraints_active
