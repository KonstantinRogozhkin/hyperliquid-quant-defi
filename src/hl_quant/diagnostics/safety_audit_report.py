"""``safety_gate_audit_24h`` on ``/api/v1/diagnostics/gates``: +24h shadow outcomes of audited safety gates.

``hl_counterfactual`` scores policy-type safety rejections (re-entry cooldown / TTL blacklist, OI & volume
floors) into ``hl_counterfactual/latest.json -> safety_audit_gates``; this module summarizes them. They stay
apart from ``rejected_counterfactual_24h`` so the tunable-gate precision keeps its meaning.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from hl_quant.common.io import dict_or_empty
from hl_quant.diagnostics.standards import canonical_strategy_id, strategy_mode
from hl_quant.diagnostics.telemetry._shared import _f, _fmt_utc, _opt_f, _read_json

# Safety-class gates whose thresholds are a policy choice rather than a hard guard.
AUDITED_SAFETY_GATES: frozenset[str] = frozenset({"cooldown", "liquidity_gate"})


def _audit_bucket(items: list[dict[str, Any]]) -> dict[str, Any]:
    bps = [_f(e.get("shadow_net_pnl_24h_bps")) for e in items]
    missed = [b for b in bps if b > 0.0]
    return {
        "evaluated_count": len(bps),
        "missed_alpha_count": len(missed),
        "missed_alpha_rate_pct": round(len(missed) / len(bps) * 100.0, 1) if bps else None,
        "avg_shadow_net_pnl_24h_bps": round(sum(bps) / len(bps), 2) if bps else None,
        "missed_alpha_bps": round(sum(missed), 2),
        "saved_loss_bps": round(sum(-b for b in bps if b < 0.0), 2),
    }


def build_safety_gate_audit(data_root: Path, *, cutoff_ms: int, limit: int) -> dict[str, Any]:
    """Summarize +24h shadow outcomes of audited safety gates (cooldown / TTL blacklist, liquidity floors).

    Kept apart from ``rejected_counterfactual_24h``: these gates are safety-class, so their outcomes
    must not move the tunable-gate precision. A liquidity verdict is scored without an illiquidity
    premium (``cost_model``), so its missed alpha is an upper bound.
    """
    doc = _read_json(data_root / "hl_counterfactual" / "latest.json") or {}
    latest: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    for rec in dict_or_empty(doc.get("safety_audit_gates")).values():
        if not isinstance(rec, dict) or _opt_f(rec.get("shadow_net_pnl_24h_bps")) is None:
            continue
        ev_ts = int(_f(rec.get("ts_ms")))
        eval_ts = int(_f(rec.get("evaluated_at_ms"), ev_ts))
        if cutoff_ms > 0 and eval_ts < cutoff_ms and ev_ts < cutoff_ms:
            continue
        sid = canonical_strategy_id(str(rec.get("strategy_id") or ""))
        reason = str(rec.get("reason") or "other")
        # A repeated scanner hit is not an independent observation: one latest outcome per instrument and gate.
        triple = (sid, str(rec.get("symbol") or "").strip().upper(), str(rec.get("venue") or "").strip().lower(), reason)
        if triple not in latest or ev_ts > _f(latest[triple].get("ts_ms")):
            latest[triple] = {**rec, "strategy_id": sid, "reason": reason}
    items = sorted(latest.values(), key=lambda e: -_f(e.get("ts_ms")))

    by_reason: dict[str, Any] = {}
    by_strategy: dict[str, Any] = {}
    for reason in sorted({str(e["reason"]) for e in items}):
        r_items = [e for e in items if e["reason"] == reason]
        subs = sorted({str(e.get("audit_subreason") or "") for e in r_items})
        by_reason[reason] = {
            **_audit_bucket(r_items),
            "subreasons": {sub: _audit_bucket([e for e in r_items if str(e.get("audit_subreason") or "") == sub]) for sub in subs},
        }
    for sid in sorted({str(e["strategy_id"]) for e in items}):
        s_items = [e for e in items if e["strategy_id"] == sid]
        by_strategy[sid] = {
            reason: _audit_bucket([e for e in s_items if e["reason"] == reason])
            for reason in sorted({str(e["reason"]) for e in s_items})
        }

    out_items: list[dict[str, Any]] = []
    for e in items[:limit]:
        sh = _f(e.get("shadow_net_pnl_24h_bps"))
        ev_ts = int(_f(e.get("ts_ms")))
        out_items.append(
            {
                "strategy_id": e["strategy_id"],
                "mode": strategy_mode(e["strategy_id"]),
                "symbol": str(e.get("symbol") or ""),
                "venue": str(e.get("venue") or ""),
                "reason": e["reason"],
                "audit_subreason": str(e.get("audit_subreason") or ""),
                "reason_raw": str(e.get("reason_raw") or ""),
                "detail": str(e.get("detail") or ""),
                "entry_apr_pct": _opt_f(e.get("entry_apr_pct")),
                "realized_24h_apr_pct": _opt_f(e.get("avg_apr_24h_pct")),
                "shadow_net_pnl_24h_bps": round(sh, 2),
                "verdict": str(e.get("verdict") or ("true_missed_alpha" if sh > 0.0 else "saved_from_funding_mirage")),
                "cost_model": str(e.get("cost_model") or "base_rt"),
                "coverage_quality": e.get("coverage_quality"),
                "ts_ms": ev_ts,
                "observed_at_utc": _fmt_utc(ev_ts),
            }
        )
    return {
        "gates": sorted(AUDITED_SAFETY_GATES),
        "evaluated_count": len(items),
        "by_reason": by_reason,
        "by_strategy": by_strategy,
        "items": out_items,
    }
