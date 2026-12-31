"""Gate reasons: Boros counters derived from the scan snapshot, canonical reason and safety / tunable class.

The names are part of the ``hl_quant.hl_telemetry_diagnostics`` facade; ``gates`` re-exports them.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from hl_quant.common.io import dict_or_empty
from hl_quant.common.num import signed_shown
from hl_quant.diagnostics.telemetry._shared import _clean_str, _f, _opt_f, _read_json, normalize_gate_reason
from hl_quant.hl_boros_fixed_funding import DEFAULT_PERP_ROUND_TRIP_COST_BPS, compute_boros_ttm_lock_hurdle_apr


def _extract_boros_gate_state(data_root: Path, st: dict[str, Any] | None) -> dict[str, Any] | None:
    """Resolve Boros gate rejections from persisted state counters or derive from ``hl_boros/snapshot.json``."""
    if not isinstance(st, dict):
        return None
    raw_counts = st.get("gate_rejections") or st.get("gate_rejection_counts") or st.get("rejection_counts")
    if isinstance(raw_counts, dict) and any(int(_f(v)) > 0 for v in raw_counts.values()):
        return st

    snap = _read_json(data_root / "hl_boros" / "snapshot.json")
    markets = snap["markets"] if isinstance(snap, dict) and isinstance(snap.get("markets"), list) else None
    if snap is None or not markets:
        return st

    positions = dict_or_empty(st.get("positions"))
    open_ids = {str(k) for k in positions.keys()}
    open_syms = {str(p.get("symbol") or "").strip().upper() for p in positions.values() if isinstance(p, dict) and p.get("symbol")}
    snap_obs_ms = int(_f(snap.get("observed_at_ms"), _f(st.get("last_tick_ms"))))
    synth_counts: dict[str, int] = {}
    synth_breakdown: dict[str, dict[str, int]] = {}
    synth_recent: list[dict[str, Any]] = []
    rt_cost_bps = float(DEFAULT_PERP_ROUND_TRIP_COST_BPS) + 10.0

    for mkt in markets:
        if not isinstance(mkt, dict):
            continue
        mid = str(mkt.get("market_id") or mkt.get("symbol") or mkt.get("name") or "")
        sym = str(mkt.get("symbol") or mkt.get("name") or mid)
        sym_u = sym.strip().upper()
        if mid in open_ids or (sym_u and sym_u in open_syms):
            continue

        from hl_quant.hl_boros_fixed_funding import is_boros_spread_market_meta

        days = _f(mkt.get("days_to_maturity"), 0.0)
        is_spread = is_boros_spread_market_meta(
            explicit_flag=mkt.get("is_spread_market"),
            name=mkt.get("name"),
            symbol=sym_u,
        )
        ref_source = str(mkt.get("floating_reference_source") or "boros_api")
        spread_flt = _opt_f(mkt.get("spread_floating_apr_pct"))
        flt = _opt_f(mkt.get("floating_apr_pct"))
        if is_spread and spread_flt is not None and (flt is None or ref_source == "hl_minus_gate_live"):
            flt = spread_flt
        bid = _opt_f(mkt.get("best_bid_apr_pct"))
        ask = _opt_f(mkt.get("best_ask_apr_pct"))

        reason_raw = ""
        detail = ""
        cand_apr = 0.0
        failed_raw: list[str] = []
        if not bool(mkt.get("is_actionable", True)):
            reason_raw = "not_actionable"
            detail = "illiquid or unquoted Boros market"
            failed_raw = [reason_raw]
        elif days < 7.0:
            reason_raw = "min_days_to_maturity"
            detail = f"ttm={days:.1f}d < 7.0d"
            failed_raw = [reason_raw]
        elif flt is None or (bid is None and ask is None):
            reason_raw = "missing_quote"
            detail = "missing floating or bid/ask APR"
            failed_raw = [reason_raw]
        else:
            hurdle = compute_boros_ttm_lock_hurdle_apr(days, perp_rt_cost_bps=DEFAULT_PERP_ROUND_TRIP_COST_BPS, boros_fee_bps=10.0)
            long_e = (flt - ask) if ask is not None else -math.inf
            short_e = (bid - flt) if bid is not None else -math.inf
            best_e = max(long_e, short_e)
            entry_fixed = ask if (long_e >= short_e and ask is not None) else (bid if bid is not None else 0.0)
            cand_apr = round(max(0.0, best_e), 2) if math.isfinite(best_e) else 0.0
            fails: list[tuple[str, str]] = []
            if best_e < hurdle:
                fails.append(("below_ttm_hurdle", f"edge={signed_shown(best_e, 2)}% < hurdle={hurdle:.2f}%"))
            if abs(float(entry_fixed)) < 1.0:
                fails.append(("min_abs_fixed_apr", f"|fixed|={abs(float(entry_fixed)):.2f}% < 1.0%"))
            if abs(float(entry_fixed) - flt) < 4.0:
                fails.append(("min_spread_apr", f"|spread|={abs(float(entry_fixed) - flt):.2f}% < 4.0%"))
            breakeven_days = ((rt_cost_bps / 100.0) / best_e) * 365.0 if best_e > 1e-9 else math.inf
            if breakeven_days > 0.40 * days:
                fails.append(("breakeven_ttm_ratio", f"breakeven={breakeven_days:.1f}d > 0.40*ttm({days:.1f}d)"))
            if len(open_ids) >= 4:
                fails.append(("slot_cap", f"open_slots={len(open_ids)} >= 4"))
            if not fails:
                continue
            reason_raw, detail = fails[0]
            failed_raw = [r for r, _ in fails]

        canon = normalize_gate_reason(reason_raw)
        synth_counts[canon] = synth_counts.get(canon, 0) + 1
        norm_fg: list[str] = []
        for fr in failed_raw:
            cf = normalize_gate_reason(fr)
            if cf not in norm_fg:
                norm_fg.append(cf)
        if not norm_fg:
            norm_fg = [canon]
        is_sole = len(norm_fg) == 1
        for fg in norm_fg:
            be = synth_breakdown.setdefault(fg, {"failed_total": 0, "sole_blocker_count": 0})
            be["failed_total"] += 1
            if is_sole:
                be["sole_blocker_count"] += 1
            else:
                for og in norm_fg:
                    if og != fg:
                        co_k = f"co_failed_with_{og}"
                        be[co_k] = be.get(co_k, 0) + 1
        synth_recent.append(
            {
                "ts_ms": snap_obs_ms,
                "symbol": sym,
                "venue": "boros",
                "apr_pct": cand_apr,
                "reason": canon,
                "reason_raw": reason_raw,
                "detail": detail,
                "failed_gates": norm_fg,
            }
        )

    if not synth_counts:
        return st
    merged = dict(st)
    merged["gate_rejections"] = synth_counts
    merged["gate_breakdown"] = synth_breakdown
    existing_recent = st["recent_gate_rejections"] if isinstance(st.get("recent_gate_rejections"), list) else []
    merged["recent_gate_rejections"] = existing_recent if existing_recent else synth_recent[:100]
    merged["last_tick_ms"] = max(int(_f(st.get("last_tick_ms"))), snap_obs_ms)
    if merged.get("signals_passed_count") is None and merged.get("opened_count") is None:
        merged["signals_passed_count"] = len(open_ids)
    merged["_boros_snapshot_derived"] = True
    return merged


_SAFETY_GATE_RAW_TOKENS: tuple[str, ...] = (
    "blacklisted_pair",
    "blacklisted",
    "blacklist",
    "blocked_coin",
    "toxic_asset",
    "underlying_cash_closed",
    "cash_closed",
    "off_hours",
    "market_closed",
    "weekend",
    "stale_snapshot",
    "stale_quote",
    "stale_oracle",
    "circuit_breaker",
    "kill_switch",
    "drawdown_halt",
    "entries_halted",
    "nav_guard",
    "oracle_div",
    "oracle_band",
    "book_mark",
    "delist",
    "missing_market",
    "missing_quote",
    "not_actionable",
    "post_settlement",
    "entry_window",
    "neg_funding_blocked",
    "isolated_margin_unsafe",
    "cooldown",
    "beta_hedge",
    "wide_spread_hard_cap",
    "wide_spread",
    "missing_bbo_spread",
    "min_oi",
    "min_other_oi",
    "illiquid",
    "interval_mismatch_squeeze",
    "funding_interval_mismatch",
    "earnings_blackout",
    "hard_to_borrow",
)

_SAFETY_GATE_CANONICAL: frozenset[str] = frozenset(
    {
        "circuit_breaker",
        "book_mark_div",
        "cooldown",
        "timing_gate",
        "hedge_gate",
        "wide_spread",
        "liquidity_gate",
    }
)


def _resolve_event_gate_reason(ev: dict[str, Any]) -> tuple[str, str, str]:
    """Return ``(canon_reason, raw_reason, detail)`` recovering canonical reason from ``reason_raw`` / ``detail``."""
    raw_reason = _clean_str(ev.get("reason_raw"), ev.get("reason"), default="other")
    detail_s = _clean_str(ev.get("detail"), default="")
    canon_reason = normalize_gate_reason(raw_reason, detail=detail_s)
    if canon_reason == "other":
        canon_reason = normalize_gate_reason(_clean_str(ev.get("reason"), default="other"), detail=detail_s)
    return canon_reason, raw_reason, detail_s


def _classify_gate_class(
    canon_reason: str,
    raw_reason: str,
    failed_gates: list[str] | None = None,
    detail: str = "",
) -> str:
    """Classify a gate rejection as ``'safety'`` (hard compliance/blacklist/off-hours/risk guard) or ``'tunable'``."""
    canon_l = str(canon_reason or "").strip().lower()
    raw_l = str(raw_reason or "").strip().lower()
    det_l = str(detail or "").strip().lower()
    if canon_l in _SAFETY_GATE_CANONICAL:
        return "safety"
    if any(tok in raw_l or tok in det_l for tok in _SAFETY_GATE_RAW_TOKENS):
        return "safety"
    if isinstance(failed_gates, list) and failed_gates:
        norm_fgs = [str(g or "").strip().lower() for g in failed_gates if g]
        if any(g in _SAFETY_GATE_CANONICAL for g in norm_fgs) or any(
            any(tok in g for tok in _SAFETY_GATE_RAW_TOKENS) for g in norm_fgs
        ):
            return "safety"
    return "tunable"
