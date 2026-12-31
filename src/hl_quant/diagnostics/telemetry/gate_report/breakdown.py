"""Which gates failed together and which one alone blocked the signal."""

from __future__ import annotations

from typing import Any

from hl_quant.diagnostics.telemetry._shared import _f, normalize_gate_reason
from hl_quant.diagnostics.telemetry.gate_rules import _resolve_event_gate_reason


def breakdown_from_events(
    events: list[dict[str, Any]],
    fallback_map: dict[str, int],
    *,
    allow_maskless_events: bool = False,
) -> dict[str, dict[str, Any]]:
    bd: dict[str, dict[str, Any]] = {}
    has_masks = any(isinstance(ev.get("failed_gates"), list) and ev["failed_gates"] for ev in events)
    if has_masks or (allow_maskless_events and events):
        for ev in events:
            canon_ev, _raw_ev, detail_ev = _resolve_event_gate_reason(ev)
            raw_fg = ev.get("failed_gates")
            if not isinstance(raw_fg, list) or not raw_fg:
                norm_fg = [canon_ev]
            else:
                if (
                    len(raw_fg) == 1
                    and str(raw_fg[0] or "").strip().lower() == str(ev.get("reason") or "").strip().lower()
                ):
                    norm_fg = [canon_ev]
                else:
                    norm_fg = list(
                        dict.fromkeys(
                            normalize_gate_reason(
                                str(x),
                                detail=detail_ev if str(x).strip().lower() == "other" else None,
                            )
                            for x in raw_fg
                        )
                    )
            is_sole = len(norm_fg) == 1
            for fg in norm_fg:
                dst = bd.setdefault(fg, {"failed_total": 0, "sole_blocker_count": 0})
                dst["failed_total"] += 1
                if is_sole:
                    dst["sole_blocker_count"] += 1
                else:
                    for og in norm_fg:
                        if og != fg:
                            co_key = f"co_failed_with_{og}"
                            dst[co_key] = int(dst.get(co_key, 0)) + 1
    elif fallback_map:
        single_reason_only = len(fallback_map) == 1
        for g_k, g_cnt in fallback_map.items():
            bd[g_k] = {
                "failed_total": g_cnt,
                "sole_blocker_count": g_cnt if single_reason_only else None,
            }
    return bd


def persisted_breakdown(raw_gb: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """``gate_breakdown`` written by the sleeve itself, with canonical gate names."""
    strat_breakdown: dict[str, dict[str, Any]] = {}
    for g_k, g_v in raw_gb.items():
        if not isinstance(g_v, dict):
            continue
        cg = normalize_gate_reason(str(g_k))
        dst = strat_breakdown.setdefault(cg, {"failed_total": 0, "sole_blocker_count": 0})
        dst["failed_total"] += max(0, int(_f(g_v.get("failed_total"))))
        dst["sole_blocker_count"] += max(0, int(_f(g_v.get("sole_blocker_count"))))
        for sub_k, sub_v in g_v.items():
            if str(sub_k).startswith("co_failed_with_"):
                other_c = normalize_gate_reason(str(sub_k)[len("co_failed_with_") :])
                co_key = f"co_failed_with_{other_c}"
                c_n = max(0, int(_f(sub_v)))
                if c_n > 0:
                    dst[co_key] = int(dst.get(co_key, 0)) + c_n
    return strat_breakdown
