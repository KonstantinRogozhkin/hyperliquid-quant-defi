"""Rejected-gate selection, direction tagging and the safety-gate audit queue for ``hl_counterfactual``.

``hl_counterfactual`` keeps the rate store and the +24h scoring; this module decides which rejections
enter its queues. Tunable rejections go to ``pending_gates``. Policy-type safety rejections (re-entry
cooldown / TTL blacklist, OI & volume floors) go to a separate ``pending_safety_audit`` queue whose
outcomes feed ``safety_gate_audit_24h`` and never the tunable-gate precision.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from hl_quant.common.io import read_json_safe
from hl_quant.diagnostics.safety_audit_report import AUDITED_SAFETY_GATES
from hl_quant.diagnostics.standards import canonical_strategy_id
from hl_quant.diagnostics.telemetry._shared import _STRATEGY_FOLDERS, _clean_str, _f, _opt_f, normalize_gate_reason
from hl_quant.diagnostics.telemetry.gates import _classify_gate_class, _resolve_event_gate_reason
from hl_quant.diagnostics.telemetry.trade_extraction import _gate_counterfactual_key


def _is_safety_gate_event(ev: dict[str, Any]) -> bool:
    """Return True when a rejected gate event is a non-tunable safety guard."""
    if not isinstance(ev, dict):
        return False
    canon_r, raw_r, det_s = _resolve_event_gate_reason(ev)
    raw_fg = ev.get("failed_gates")
    fg_list = [str(x).strip() for x in raw_fg if str(x).strip()] if isinstance(raw_fg, (list, tuple)) else None
    return _classify_gate_class(canon_r, raw_r, fg_list, det_s) == "safety"


# Safety-class gates whose thresholds are a policy choice rather than a hard guard. Their rejections are
# scored in a separate audit queue so the tunable-gate precision (``rejected_gates``) keeps its meaning.
# Canonical ``cooldown`` also covers TTL blacklists (``blacklisted_pair``, ``blocked_coin``); the raw
# reason is kept as ``audit_subreason`` so a reader can tell a re-entry cooldown from a blacklist hit.
_AUDITED_SAFETY_GATES: frozenset[str] = AUDITED_SAFETY_GATES


# Raw tokens that mean the market itself was unusable (no quote, delisted, stale), not that a threshold bit.
_AUDIT_EXCLUDED_RAW_TOKENS: tuple[str, ...] = (
    "not_actionable",
    "missing",
    "delist",
    "stale",
    "off_hours",
    "closed",
    "oracle",
    "circuit_breaker",
    "kill_switch",
    "halt",
)
SAFETY_AUDIT_PER_STRATEGY_LIMIT = 10
SAFETY_AUDIT_MAX_PENDING = 120
SAFETY_AUDIT_MAX_EVALUATED = 100


def _safety_audit_subreason(canon_reason: str, raw_reason: str, detail: str) -> str:
    txt = f"{raw_reason} {detail}".lower()
    if canon_reason == "cooldown":
        if "blacklist" in txt or "blocked_coin" in txt:
            return "blacklist"
        return "reentry_cooldown"
    if "oi" in txt:
        return "min_oi"
    if "min_vol" in txt:
        return "min_volume"
    return "liquidity"


def _safety_audit_reason(ev: dict[str, Any]) -> tuple[str, str] | None:
    """Return ``(canon_reason, subreason)`` when a safety-class rejection belongs to the audited set.

    The event qualifies only when every gate it failed normalizes into ``_AUDITED_SAFETY_GATES``:
    a cooldown that co-failed with an off-hours or oracle guard is not an audit candidate.
    """
    if not isinstance(ev, dict) or not _is_safety_gate_event(ev):
        return None
    canon_r, raw_r, det_s = _resolve_event_gate_reason(ev)
    if canon_r not in _AUDITED_SAFETY_GATES:
        return None
    txt = f"{raw_r} {det_s}".lower()
    if any(tok in txt for tok in _AUDIT_EXCLUDED_RAW_TOKENS):
        return None
    raw_fg = ev.get("failed_gates")
    if isinstance(raw_fg, (list, tuple)):
        for g in raw_fg:
            g_s = str(g or "").strip()
            if g_s and normalize_gate_reason(g_s) not in _AUDITED_SAFETY_GATES:
                return None
    return canon_r, _safety_audit_subreason(canon_r, raw_r, det_s)


def _select_top_rejections_fair(raw_rej: list[dict[str, Any]], *, limit: int = 20) -> list[dict[str, Any]]:
    """Select up to ``limit`` tunable rejections using per-(symbol, venue) round-robin by highest APR."""
    if len(raw_rej) <= limit:
        return sorted(raw_rej, key=lambda e: (-_f(e.get("apr_pct")), -int(_f(e.get("ts_ms")))))
    by_sym: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for ev in raw_rej:
        sym = _clean_str(ev.get("symbol"), ev.get("coin"), ev.get("pair")).upper()
        ven = _clean_str(ev.get("venue")).lower()
        by_sym.setdefault((sym, ven), []).append(ev)
    for lst in by_sym.values():
        lst.sort(key=lambda e: (-_f(e.get("apr_pct")), -int(_f(e.get("ts_ms")))))
    ordered = sorted(
        by_sym.values(),
        key=lambda lst: (_f(lst[0].get("apr_pct")), int(_f(lst[0].get("ts_ms")))),
        reverse=True,
    )
    out: list[dict[str, Any]] = []
    idx = 0
    while len(out) < limit:
        added = False
        for lst in ordered:
            if idx < len(lst):
                out.append(lst[idx])
                added = True
                if len(out) >= limit:
                    break
        if not added:
            break
        idx += 1
    return out


def _bound_pending_gates_fair(
    pending_gates: dict[str, dict[str, Any]],
    *,
    max_total: int = 200,
) -> dict[str, dict[str, Any]]:
    """Bound ``pending_gates`` to ``max_total`` via fair per-strategy & per-symbol round-robin.

    Prevents high-APR funding mirages (e.g. ``ZETA``/``AZTEC`` on one strategy) from
    monopolizing all 200 slots and starving other strategies out of counterfactual scoring.
    """
    if len(pending_gates) <= max_total:
        return pending_gates

    by_strat: dict[str, list[tuple[str, dict[str, Any]]]] = {}
    for key, val in pending_gates.items():
        if not isinstance(val, dict):
            continue
        sid = str(val.get("strategy_id") or "unknown")
        by_strat.setdefault(sid, []).append((key, val))

    strat_queues: dict[str, list[tuple[str, dict[str, Any]]]] = {}
    for sid, items in by_strat.items():
        by_sym: dict[tuple[str, str], list[tuple[str, dict[str, Any]]]] = {}
        for kv in items:
            v = kv[1]
            sk = (str(v.get("symbol") or "").upper(), str(v.get("venue") or "").lower())
            by_sym.setdefault(sk, []).append(kv)
        for sk_items in by_sym.values():
            sk_items.sort(
                key=lambda kv: (_f(kv[1].get("apr_pct")), int(_f(kv[1].get("ts_ms")))),
                reverse=True,
            )
        ordered_syms = sorted(
            by_sym.values(),
            key=lambda lst: (_f(lst[0][1].get("apr_pct")), int(_f(lst[0][1].get("ts_ms")))),
            reverse=True,
        )
        interleaved: list[tuple[str, dict[str, Any]]] = []
        idx_s = 0
        while True:
            added = False
            for lst in ordered_syms:
                if idx_s < len(lst):
                    interleaved.append(lst[idx_s])
                    added = True
            if not added:
                break
            idx_s += 1
        strat_queues[sid] = interleaved

    selected: list[tuple[str, dict[str, Any]]] = []
    strat_order = sorted(strat_queues.keys())
    cursors = {sid: 0 for sid in strat_order}
    while len(selected) < max_total:
        progressed = False
        for sid in strat_order:
            q = strat_queues[sid]
            c = cursors[sid]
            if c < len(q):
                selected.append(q[c])
                cursors[sid] = c + 1
                progressed = True
                if len(selected) >= max_total:
                    break
        if not progressed:
            break
    return dict(selected)


def _infer_short_hl(rec: dict[str, Any]) -> bool | None:
    raw = rec.get("short_hl")
    if isinstance(raw, bool):
        return raw
    d_str = str(rec.get("direction") or rec.get("detail") or "").strip().lower()
    if "short hl" in d_str or "short_hl" in d_str:
        return True
    if "long hl" in d_str or "long_hl" in d_str:
        return False
    return None


def _gate_direction_tag(strategy_id: str, ev: dict[str, Any]) -> str:
    sid = canonical_strategy_id(strategy_id)
    if sid == "spot_perp_paper":
        d_raw = str(ev.get("direction") or "").strip().lower()
        if "reverse" in d_raw or "long_perp" in d_raw:
            return "long_perp"
        return "short_perp"
    if sid in {"cex_dex_paper", "cross_dex_paper"}:
        is_short_hl = _infer_short_hl(ev)
        if is_short_hl is True:
            return "short_hl"
        if is_short_hl is False:
            return "long_hl"
        return ""
    if sid == "hip3_paper":
        d_raw = str(ev.get("direction") or "").strip()
        if "/" in d_raw:
            left, right = d_raw.split("/", 1)
            if left.strip() and right.strip():
                return f"{left.strip().upper()}/{right.strip().upper()}"
        s_sym = _clean_str(ev.get("short_symbol")).upper()
        l_sym = _clean_str(ev.get("long_symbol")).upper()
        if s_sym and l_sym:
            return f"{s_sym}/{l_sym}"
        return ""
    if sid == "boros_paper":
        d_raw = str(ev.get("direction") or ev.get("side") or ev.get("detail") or "").strip().lower()
        if "short_yu" in d_raw:
            return "short_yu"
        if "long_yu" in d_raw:
            return "long_yu"
        return ""
    return ""


def update_safety_audit(
    data_root: Path,
    *,
    prev_latest: dict[str, Any],
    min_keep_ms: int,
    score: Callable[[dict[str, Any]], tuple[str, dict[str, Any] | None]],
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Queue new audited safety rejections and score matured ones; return ``(pending, evaluated)``.

    These go through the same +24h scoring as tunable rejections (``score``) but never enter
    ``rejected_gates``, so the tunable-gate precision on ``/diagnostics/gates`` keeps its meaning.
    """
    pending_safety_audit: dict[str, dict[str, Any]] = {
        str(k): dict(v)
        for k, v in (prev_latest.get("pending_safety_audit") or {}).items()
        if isinstance(v, dict) and int(_f(v.get("ts_ms"))) >= min_keep_ms
    }
    safety_audit_gates: dict[str, dict[str, Any]] = {
        str(k): dict(v) for k, v in (prev_latest.get("safety_audit_gates") or {}).items() if isinstance(v, dict)
    }
    for strat, folder in _STRATEGY_FOLDERS.items():
        st = read_json_safe(data_root / folder / "state.json") or {}
        tagged: list[dict[str, Any]] = []
        for e in st.get("recent_gate_rejections") or []:
            audit = _safety_audit_reason(e) if isinstance(e, dict) else None
            if audit is not None:
                tagged.append({**e, "_audit": audit})
        sid = canonical_strategy_id(strat)
        for ev in _select_top_rejections_fair(tagged, limit=SAFETY_AUDIT_PER_STRATEGY_LIMIT):
            ev_ts = int(_f(ev.get("ts_ms")))
            sym = _clean_str(ev.get("symbol"), ev.get("coin"), ev.get("pair"))
            ven = _clean_str(ev.get("venue"))
            if ev_ts <= 0 or not sym or ev_ts < min_keep_ms:
                continue
            key = _gate_counterfactual_key(sid, sym, ven, ev_ts)
            if key in safety_audit_gates or key in pending_safety_audit:
                continue
            canon_a, sub_a = ev["_audit"]
            _, raw_a, det_a = _resolve_event_gate_reason(ev)
            ev_borrow = _opt_f(ev.get("borrow_apr_pct"))
            ev_l2_slip = _opt_f(ev.get("l2_slip_bps"))
            ev_exec_basis = _opt_f(ev.get("exec_basis_bps"))
            ev_entry_apr = _opt_f(ev.get("entry_apr_pct"))
            pending_safety_audit[key] = {
                "strategy_id": sid,
                "symbol": sym,
                "venue": ven,
                "apr_pct": round(_f(ev.get("apr_pct")), 2),
                "entry_apr_pct": round(ev_entry_apr if ev_entry_apr is not None else _f(ev.get("apr_pct")), 2),
                "direction": _gate_direction_tag(sid, ev) or None,
                "reason": canon_a,
                "reason_raw": raw_a,
                "audit_subreason": sub_a,
                **({"detail": det_a} if det_a else {}),
                **({"borrow_apr_pct": round(max(0.0, ev_borrow), 4)} if ev_borrow is not None else {}),
                **({"l2_slip_bps": round(max(0.0, ev_l2_slip), 3)} if ev_l2_slip is not None else {}),
                **({"exec_basis_bps": round(ev_exec_basis, 3)} if ev_exec_basis is not None else {}),
                "ts_ms": ev_ts,
            }

    # Score matured entries with the tunable-gate cost model.
    for key, pev in list(pending_safety_audit.items()):
        if int(_f(pev.get("ts_ms"))) < min_keep_ms:
            pending_safety_audit.pop(key, None)
            continue
        status, record = score(pev)
        if status == "drop":
            pending_safety_audit.pop(key, None)
        elif status == "done" and record is not None:
            canon_p = str(pev.get("reason") or "")
            record["gate_class"] = "safety"
            record["audit_subreason"] = str(pev.get("audit_subreason") or "")
            # A liquidity rejection means the book was thin: the base round-trip cost understates the real
            # entry/exit cost, so a positive verdict is an upper bound on the missed carry.
            record["cost_model"] = "base_rt_no_illiquidity_premium" if canon_p == "liquidity_gate" else "base_rt"
            safety_audit_gates[key] = record
            pending_safety_audit.pop(key, None)

    if len(pending_safety_audit) > SAFETY_AUDIT_MAX_PENDING:
        pending_safety_audit = _bound_pending_gates_fair(pending_safety_audit, max_total=SAFETY_AUDIT_MAX_PENDING)
    if len(safety_audit_gates) > SAFETY_AUDIT_MAX_EVALUATED:
        safety_audit_gates = dict(
            sorted(
                safety_audit_gates.items(),
                key=lambda kv: int(_f((kv[1] or {}).get("ts_ms"))),
                reverse=True,
            )[:SAFETY_AUDIT_MAX_EVALUATED]
        )
    return pending_safety_audit, safety_audit_gates
