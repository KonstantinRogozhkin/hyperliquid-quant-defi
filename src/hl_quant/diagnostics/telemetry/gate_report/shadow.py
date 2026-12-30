"""What the rejected signals would have earned: events of the window and matured counterfactuals."""

from __future__ import annotations

from typing import Any

from hl_quant.diagnostics.counterfactual_coverage import SLOW_PAYBACK_VERDICT, pays_back_after_24h
from hl_quant.diagnostics.standards import canonical_strategy_id, strategy_mode
from hl_quant.diagnostics.telemetry._shared import _clean_str, _f, _first_opt_f, _fmt_utc, _opt_f, normalize_gate_reason
from hl_quant.diagnostics.telemetry.gate_rules import _classify_gate_class, _resolve_event_gate_reason
from hl_quant.diagnostics.telemetry.trade_extraction import _gate_counterfactual_key


def _build_shadow_outcome(
    cf_obj: dict[str, Any] | None, *, fallback_bps: float | None = None, inline: Any = None
) -> dict[str, Any] | None:
    if isinstance(inline, dict) and inline.get("verdict"):
        return dict(inline)
    if isinstance(cf_obj, dict):
        sh_bps_c = _opt_f(cf_obj.get("shadow_net_pnl_24h_bps"))
        r24 = _opt_f(cf_obj.get("avg_apr_24h_pct"))
        r6 = _opt_f(cf_obj.get("avg_apr_6h_pct"))
        if sh_bps_c is not None or r24 is not None:
            paid_ok = (
                bool(cf_obj["would_have_paid_back"])
                if isinstance(cf_obj.get("would_have_paid_back"), bool)
                else bool(sh_bps_c is not None and sh_bps_c > 0.0)
            )
            verdict = str(cf_obj.get("verdict") or ("true_missed_alpha" if paid_ok else "saved_from_funding_mirage"))
            if not paid_ok and pays_back_after_24h(cf_obj):
                verdict = SLOW_PAYBACK_VERDICT
            return {
                "realized_mean_apr_6h": round(r6, 2) if r6 is not None else None,
                "realized_mean_apr_24h": round(r24, 2) if r24 is not None else None,
                "would_have_paid_back": paid_ok,
                "verdict": verdict,
            }
    if fallback_bps is not None:
        paid_ok = fallback_bps > 0.0
        return {
            "realized_mean_apr_6h": None,
            "realized_mean_apr_24h": None,
            "would_have_paid_back": paid_ok,
            "verdict": "true_missed_alpha" if paid_ok else "saved_from_funding_mirage",
        }
    return None


def _events_by_counterfactual_key(recent_events: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    recent_by_cf_key: dict[str, dict[str, Any]] = {}
    for ev in recent_events:
        ev_ts_k = int(_f(ev.get("ts_ms")))
        sym_k = _clean_str(ev.get("symbol"), ev.get("coin"), ev.get("pair"), default="")
        ven_k = _clean_str(ev.get("venue"), default="")
        if ev_ts_k > 0 and sym_k:
            recent_by_cf_key[_gate_counterfactual_key(str(ev.get("strategy_id") or ""), sym_k, ven_k, ev_ts_k)] = ev
    return recent_by_cf_key


def rejected_window_events(
    recent_events: list[dict[str, Any]], cf_gates: dict[str, dict[str, Any]], *, cutoff_ms: int
) -> list[dict[str, Any]]:
    """Rejections inside the window with their shadow outcome, highest advertised APR first."""
    window_events: list[dict[str, Any]] = []
    for ev in recent_events:
        ev_ts = int(_f(ev.get("ts_ms")))
        if cutoff_ms > 0 and ev_ts > 0 and ev_ts < cutoff_ms:
            continue
        canon_reason, raw_reason, detail_s = _resolve_event_gate_reason(ev)
        sym_s = _clean_str(ev.get("symbol"), ev.get("coin"), ev.get("pair"), default="")
        ven_s = _clean_str(ev.get("venue"), default="")
        fg_list = (
            ev["failed_gates"] if isinstance(ev.get("failed_gates"), list) and ev["failed_gates"] else [canon_reason]
        )
        gate_cls = _classify_gate_class(canon_reason, raw_reason, fg_list, detail_s)
        shadow_bps = _first_opt_f(ev.get("shadow_net_pnl_24h_bps"), ev.get("counterfactual_24h_bps"))
        cf_g = (
            cf_gates.get(_gate_counterfactual_key(str(ev.get("strategy_id") or ""), sym_s, ven_s, ev_ts))
            if ev_ts > 0
            else None
        )
        if shadow_bps is None and isinstance(cf_g, dict):
            shadow_bps = _opt_f(cf_g.get("shadow_net_pnl_24h_bps"))
        shadow_outcome = _build_shadow_outcome(
            cf_g if isinstance(cf_g, dict) else None, fallback_bps=shadow_bps, inline=ev.get("shadow_outcome_24h")
        )
        window_events.append(
            {
                "strategy": ev.get("strategy"),
                "strategy_id": ev.get("strategy_id"),
                "mode": ev.get("mode"),
                "symbol": sym_s,
                "venue": ven_s,
                "apr_pct": round(_f(ev.get("apr_pct")), 2),
                "reason": canon_reason,
                "reason_raw": raw_reason,
                "gate_class": gate_cls,
                "detail": detail_s,
                "failed_gates": fg_list,
                "shadow_net_pnl_24h_bps": shadow_bps,
                "shadow_outcome_24h": shadow_outcome,
                "ts_ms": ev_ts,
                "observed_at_utc": _fmt_utc(ev_ts),
            }
        )

    window_events.sort(key=lambda r: (-_f(r.get("apr_pct")), -int(r.get("ts_ms") or 0)))
    return window_events


def _matured_item(cf_v: dict[str, Any], orig_ev: dict[str, Any], *, sh_bps: float, ev_ts: int) -> dict[str, Any]:
    """A matured evaluation in the shape of a window event; the reason may only be known from the original event."""
    sid_cf = str(cf_v.get("strategy_id") or "")
    orig_reason_raw = _clean_str(
        cf_v.get("reason_raw"),
        cf_v.get("reason"),
        orig_ev.get("reason_raw"),
        orig_ev.get("reason"),
        default="",
    )
    cf_detail = _clean_str(cf_v.get("detail"), orig_ev.get("detail"), cf_v.get("direction"), default="")
    orig_reason_canon = (
        normalize_gate_reason(orig_reason_raw, detail=cf_detail) if orig_reason_raw else "counterfactual_matured"
    )
    if orig_reason_canon == "other" and orig_reason_raw:
        orig_reason_canon = normalize_gate_reason(
            _clean_str(cf_v.get("reason"), orig_reason_raw, default=""), detail=cf_detail
        )
    orig_reason_raw_out = orig_reason_raw or "counterfactual_matured"
    orig_failed_gates = (
        list(cf_v["failed_gates"])
        if isinstance(cf_v.get("failed_gates"), list) and cf_v["failed_gates"]
        else (
            list(orig_ev["failed_gates"])
            if isinstance(orig_ev.get("failed_gates"), list) and orig_ev["failed_gates"]
            else ([orig_reason_canon] if orig_reason_raw else [])
        )
    )
    entry_apr_cf = _first_opt_f(cf_v.get("entry_apr_pct"), cf_v.get("apr_pct"), orig_ev.get("apr_pct"))
    realized_24h_apr_cf = _opt_f(cf_v.get("avg_apr_24h_pct"))
    eff_apr_cf = entry_apr_cf if entry_apr_cf is not None else _f(realized_24h_apr_cf)
    return {
        "strategy": sid_cf,
        "strategy_id": canonical_strategy_id(sid_cf),
        "mode": strategy_mode(sid_cf),
        "symbol": str(cf_v.get("symbol") or ""),
        "venue": str(cf_v.get("venue") or ""),
        "apr_pct": round(eff_apr_cf, 2),
        "entry_apr_pct": round(entry_apr_cf, 2) if entry_apr_cf is not None else None,
        "realized_24h_apr_pct": round(realized_24h_apr_cf, 2) if realized_24h_apr_cf is not None else None,
        "reason": orig_reason_canon,
        "reason_raw": orig_reason_raw_out,
        "failed_gates": orig_failed_gates,
        "gate_class": _classify_gate_class(orig_reason_canon, orig_reason_raw_out, orig_failed_gates, cf_detail),
        "detail": cf_detail,
        "shadow_net_pnl_24h_bps": sh_bps,
        "shadow_outcome_24h": _build_shadow_outcome(cf_v, fallback_bps=sh_bps),
        "ts_ms": ev_ts,
        "observed_at_utc": _fmt_utc(ev_ts),
    }


def shadow_outcomes(
    window_events: list[dict[str, Any]],
    recent_events: list[dict[str, Any]],
    cf_gates: dict[str, dict[str, Any]],
    *,
    cutoff_ms: int,
) -> list[dict[str, Any]]:
    """Latest matured outcome per strategy, instrument and venue, newest first."""
    recent_by_cf_key = _events_by_counterfactual_key(recent_events)
    # Table pagination and the ordering of advertised APRs must not define the evaluation sample.
    shadow_items = [e for e in window_events if e.get("shadow_net_pnl_24h_bps") is not None]
    seen_shadow_keys = {
        _gate_counterfactual_key(
            str(e.get("strategy_id") or ""),
            str(e.get("symbol") or ""),
            str(e.get("venue") or ""),
            int(_f(e.get("ts_ms"))),
        )
        for e in shadow_items
    }
    # Also surface matured evaluations from durable hl_counterfactual/latest.json even if source ring rotated
    for cf_k, cf_v in sorted(
        ((cf_k, cf_v) for cf_k, cf_v in cf_gates.items() if isinstance(cf_v, dict)),
        key=lambda kv: int(_f(kv[1].get("evaluated_at_ms") or kv[1].get("ts_ms"))),
        reverse=True,
    ):
        if cf_k in seen_shadow_keys:
            continue
        sh_bps = _opt_f(cf_v.get("shadow_net_pnl_24h_bps"))
        if sh_bps is None:
            continue
        ev_ts = int(_f(cf_v.get("ts_ms")))
        eval_ts = int(_f(cf_v.get("evaluated_at_ms"), ev_ts))
        if cutoff_ms > 0 and eval_ts > 0 and eval_ts < cutoff_ms and ev_ts < cutoff_ms:
            continue
        orig_ev = recent_by_cf_key.get(cf_k) or {}
        shadow_items.append(_matured_item(cf_v, orig_ev, sh_bps=sh_bps, ev_ts=ev_ts))
        seen_shadow_keys.add(cf_k)
    # A repeated scanner hit is not an independent observation. Keep one latest matured
    # outcome per strategy, instrument and venue, including results outside the ring buffer.
    latest: dict[tuple[str, str, str], dict[str, Any]] = {}
    for event in shadow_items:
        triple = (
            canonical_strategy_id(str(event.get("strategy_id") or event.get("strategy") or "")),
            str(event.get("symbol") or "").strip().upper(),
            str(event.get("venue") or "").strip().lower(),
        )
        if triple not in latest or _f(event.get("ts_ms")) > _f(latest[triple].get("ts_ms")):
            latest[triple] = event
    return sorted(latest.values(), key=lambda e: -_f(e.get("ts_ms")))


def shadow_scorecard(shadow_items: list[dict[str, Any]], *, limit: int) -> dict[str, Any]:
    """``rejected_counterfactual_24h``: how often the tunable gates were wrong."""
    decided = [e for e in shadow_items if (e.get("shadow_outcome_24h") or {}).get("verdict") != SLOW_PAYBACK_VERDICT]
    false_rej = sum(1 for e in decided if _f(e.get("shadow_net_pnl_24h_bps")) > 0.0)
    saved_cnt = max(0, len(decided) - false_rej)
    saved_loss_bps = round(
        sum(abs(_f(e.get("shadow_net_pnl_24h_bps"))) for e in decided if _f(e.get("shadow_net_pnl_24h_bps")) < 0.0), 2
    )
    return {
        "items": shadow_items[:limit],
        "evaluated_count": len(shadow_items),
        # Neither saved nor missed after one day, so both shares below leave them out.
        "pays_back_after_24h_count": len(shadow_items) - len(decided),
        "false_rejection_rate_pct": round((false_rej / len(decided)) * 100.0, 1) if decided else None,
        "gate_precision_pct": round((saved_cnt / len(decided)) * 100.0, 1) if decided else None,
        "saved_loss_bps": saved_loss_bps,
    }
