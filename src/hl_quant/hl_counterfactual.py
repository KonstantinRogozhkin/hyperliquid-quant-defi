"""Post-Exit Trade & Rejected-Signal Counterfactual Evaluator (4h / 24h Markouts).

Pure-local, zero-HTTP evaluator running from persisted worker snapshots and trade logs:
1. Harvests signed, direction-preserving spread/funding APR observations from persisted
   strategy snapshots into a bounded 72h rolling store (``hl_counterfactual/rate_observations.json``).
2. Scores closed paper trades at +4h and +24h after exit (``would_have_earned_4h_usd``,
   ``would_have_earned_24h_usd``) strictly along the closed trade's original leg direction.
3. Persists top rejected gate signals into a durable ``pending_gates`` queue on first observation
   (so signals survive 100-item source-ring rotation) and scores matured (+24h) entries
   (``shadow_net_pnl_24h_bps``) for ``/api/v1/diagnostics/gates``.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import math
from pathlib import Path
from typing import Any

from hl_quant.hl_diagnostics_doctor import _parse_utc_to_ms, canonical_strategy_id
from hl_quant.hl_telemetry_diagnostics import (
    _STRATEGY_FOLDERS,
    _classify_gate_class,
    _clean_str,
    _extract_strategy_trades,
    _gate_counterfactual_key,
    _resolve_event_gate_reason,
    _trade_counterfactual_key,
)

FOUR_HOURS_MS = 4 * 3_600_000
SIX_HOURS_MS = 6 * 3_600_000
TWENTY_FOUR_HOURS_MS = 24 * 3_600_000
MAX_OBSERVATION_AGE_MS = 72 * 3_600_000

_BIDIRECTIONAL_STRATEGIES = frozenset({"cex_dex_paper", "cross_dex_paper", "hip3_paper", "boros_paper"})
_VENUE_SCOPED_STRATEGIES = frozenset({"cex_dex_paper", "cross_dex_paper"})

_DEFAULT_SHADOW_RT_COST_BPS: dict[str, float] = {
    "spot_perp_paper": 8.0,
    "cross_dex_paper": 12.0,
    "cex_dex_paper": 12.0,
    "hip3_paper": 10.0,
    "boros_paper": 10.0,
    "stat_arb_paper": 10.0,
    "micro_alpha_paper": 8.0,
}


def _f(value: Any, default: float = 0.0) -> float:
    if value is None or isinstance(value, bool):
        return default
    try:
        x = float(value)
    except (TypeError, ValueError):
        return default
    return x if math.isfinite(x) else default


def _opt_f(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        x = float(value)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def _is_safety_gate_event(ev: dict[str, Any]) -> bool:
    """Return True when a rejected gate event is a non-tunable safety guard."""
    if not isinstance(ev, dict):
        return False
    canon_r, raw_r, det_s = _resolve_event_gate_reason(ev)
    raw_fg = ev.get("failed_gates")
    fg_list = [str(x).strip() for x in raw_fg if str(x).strip()] if isinstance(raw_fg, (list, tuple)) else None
    return _classify_gate_class(canon_r, raw_r, fg_list, det_s) == "safety"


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


def _first_opt_f(*values: Any) -> float | None:
    for v in values:
        parsed = _opt_f(v)
        if parsed is not None:
            return parsed
    return None


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(path)


def _obs_key(strategy_id: str, symbol: str, venue: str = "", *, dir_tag: str = "") -> str:
    s_norm = canonical_strategy_id(strategy_id)
    sym_u = str(symbol or "").strip().upper()
    ven_l = str(venue or "").strip().lower()
    dir_l = str(dir_tag or "").strip().lower()
    base = f"{s_norm}|{sym_u}|{ven_l}" if ven_l else f"{s_norm}|{sym_u}"
    return f"{base}|dir:{dir_l}" if dir_l else base


def _snapshot_ts_ms(doc: dict[str, Any], path: Path) -> int:
    for key in ("observed_at_ms", "ts_ms", "last_tick_ms"):
        v = _opt_f(doc.get(key))
        if v is not None and v > 0:
            return int(v)
    parsed = _parse_utc_to_ms(doc.get("observed_at_utc"))
    if parsed > 0:
        return parsed
    try:
        return int(path.stat().st_mtime * 1000.0)
    except OSError:
        return 0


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


def _emit_short_hl_pair_rates(
    out: list[tuple[str, int, float]],
    *,
    strategy_id: str,
    sym: str,
    ven: str,
    ts: int,
    signed_short_hl_apr: float,
) -> None:
    """Emit venue-scoped signed directional rates for ``short_hl`` and ``long_hl`` orientations."""
    if not ven:
        return
    for d_tag, val in (("short_hl", signed_short_hl_apr), ("long_hl", -signed_short_hl_apr)):
        out.append((_obs_key(strategy_id, sym, ven, dir_tag=d_tag), ts, val))
        out.append((_obs_key(strategy_id, f"{sym}@{ven}", dir_tag=d_tag), ts, val))


def _harvest_current_rates(data_root: Path, *, min_keep_ms: int) -> list[tuple[str, int, float]]:
    """Collect signed, direction-preserving spread/funding APRs from persisted snapshots on disk."""
    out: list[tuple[str, int, float]] = []

    # 1. Spot+Perp snapshot: emit both forward (short_perp = +funding) and reverse (long_perp = -funding)
    sp_path = data_root / "hl_spot_perp_paper" / "snapshot.json"
    if not sp_path.is_file():
        sp_path = data_root / "hl_spot_perp_arb" / "snapshot.json"
    sp_snap = _read_json(sp_path)
    if isinstance(sp_snap, dict):
        ts = _snapshot_ts_ms(sp_snap, sp_path)
        for opp in sp_snap.get("opportunities") or []:
            if not isinstance(opp, dict):
                continue
            sym = _clean_str(opp.get("base_symbol"), opp.get("symbol"), opp.get("coin"))
            apr = _first_opt_f(opp.get("funding_apr_pct"), opp.get("live_funding_apr_pct"))
            if sym and apr is not None and ts >= min_keep_ms:
                out.append((_obs_key("spot_perp_paper", sym, dir_tag="short_perp"), ts, apr))
                out.append((_obs_key("spot_perp_paper", sym, dir_tag="long_perp"), ts, -apr))
                out.append((_obs_key("spot_perp_paper", sym), ts, apr))

    # 2. CEXxDEX snapshot (preserve signed short_hl vs long_hl spread; never credit free flips)
    cx_path = data_root / "hl_cex_dex_paper" / "snapshot.json"
    cx_snap = _read_json(cx_path)
    if isinstance(cx_snap, dict):
        ts = _snapshot_ts_ms(cx_snap, cx_path)
        seen_cx_obs: set[tuple[str, str]] = set()
        for src_key in ("candidates", "all_spread_rates"):
            for cand in cx_snap.get(src_key) or []:
                if not isinstance(cand, dict) or ts < min_keep_ms:
                    continue
                sym = _clean_str(cand.get("coin"), cand.get("symbol"))
                ven = _clean_str(cand.get("cex_venue"), cand.get("venue"))
                if not sym or (sym.upper(), ven.lower()) in seen_cx_obs:
                    continue
                seen_cx_obs.add((sym.upper(), ven.lower()))
                hl_apr = _first_opt_f(cand.get("hl_apr_pct"), cand.get("hl_funding_apr_pct"))
                cex_apr = _first_opt_f(cand.get("cex_apr_pct"), cand.get("cex_funding_apr_pct"))
                raw_spr = _first_opt_f(cand.get("spread_apr_pct"), cand.get("gross_spread_apr_pct"))
                is_short_hl = _infer_short_hl(cand)
                signed_short_hl: float | None = None
                if hl_apr is not None and cex_apr is not None:
                    signed_short_hl = hl_apr - cex_apr
                elif raw_spr is not None and is_short_hl is not None:
                    signed_short_hl = raw_spr if is_short_hl else -raw_spr
                if signed_short_hl is not None:
                    _emit_short_hl_pair_rates(
                        out,
                        strategy_id="cex_dex_paper",
                        sym=sym,
                        ven=ven,
                        ts=ts,
                        signed_short_hl_apr=signed_short_hl,
                    )

    # 3. Cross-DEX snapshot (JSON or hl_cross_dex_v2/opportunities.parquet)
    def _ingest_cross_dex_row(rec: dict[str, Any], ts: int) -> None:
        if ts < min_keep_ms:
            return
        sym = _clean_str(rec.get("coin"), rec.get("symbol"))
        ven = _clean_str(rec.get("other_dex"), rec.get("venue"))
        if not sym:
            return
        hl_apr = _first_opt_f(rec.get("hl_funding_apr_pct"), rec.get("hl_apr_pct"))
        oth_apr = _first_opt_f(rec.get("other_funding_apr_pct"), rec.get("other_apr_pct"))
        raw_spr = _opt_f(rec.get("spread_apr_pct"))
        is_short_hl = _infer_short_hl(rec)
        signed_short_hl: float | None = None
        if hl_apr is not None and oth_apr is not None:
            signed_short_hl = hl_apr - oth_apr
        elif raw_spr is not None and is_short_hl is not None:
            signed_short_hl = raw_spr if is_short_hl else -raw_spr
        if signed_short_hl is not None:
            _emit_short_hl_pair_rates(
                out,
                strategy_id="cross_dex_paper",
                sym=sym,
                ven=ven,
                ts=ts,
                signed_short_hl_apr=signed_short_hl,
            )

    cd_path = data_root / "hl_cross_dex_paper" / "snapshot.json"
    if not cd_path.is_file():
        cd_path = data_root / "hl_cross_dex" / "snapshot.json"
    cd_snap = _read_json(cd_path)
    if isinstance(cd_snap, dict):
        ts = _snapshot_ts_ms(cd_snap, cd_path)
        rows = cd_snap.get("opportunities") or cd_snap.get("all_opportunities") or cd_snap.get("candidates") or []
        for cand in rows:
            if isinstance(cand, dict):
                _ingest_cross_dex_row(cand, ts)
    cd_pq = data_root / "hl_cross_dex_v2" / "opportunities.parquet"
    if cd_pq.is_file():
        try:
            import pandas as pd

            df_cd = pd.read_parquet(cd_pq)
            pq_ts = int(cd_pq.stat().st_mtime * 1000.0)
            for rec in df_cd.to_dict(orient="records"):
                r_ts = int(_f(rec.get("observed_at_ms") or rec.get("ts_ms"), pq_ts))
                _ingest_cross_dex_row(rec, r_ts)
        except Exception:
            pass

    # 4. HIP-3 snapshot & frontier history parquet (keyed by signed short_symbol/long_symbol pair)
    def _ingest_hip3_row(rec: dict[str, Any], ts: int) -> None:
        if ts < min_keep_ms:
            return
        sym = _clean_str(rec.get("base_symbol"), rec.get("symbol"))
        s_sym = _clean_str(rec.get("short_symbol")).upper()
        l_sym = _clean_str(rec.get("long_symbol")).upper()
        apr = _first_opt_f(rec.get("spread_apr_pct"), rec.get("gross_spread_apr_pct"), rec.get("apr_pct"))
        if sym and s_sym and l_sym and apr is not None:
            out.append((_obs_key("hip3_paper", sym, dir_tag=f"{s_sym}/{l_sym}"), ts, apr))
            out.append((_obs_key("hip3_paper", sym, dir_tag=f"{l_sym}/{s_sym}"), ts, -apr))

    hip3_path = data_root / "hl_hip3_arb" / "snapshot.json"
    hip3_snap = _read_json(hip3_path)
    if isinstance(hip3_snap, dict):
        ts = _snapshot_ts_ms(hip3_snap, hip3_path)
        for opp in hip3_snap.get("cross_builder_opps") or []:
            if isinstance(opp, dict):
                _ingest_hip3_row(opp, ts)
    hip3_hist = data_root / "hl_frontier_history" / "hip3_history.parquet"
    if hip3_hist.is_file():
        try:
            import pandas as pd

            df_h = pd.read_parquet(hip3_hist)
            if not df_h.empty:
                for rec in df_h.tail(400).to_dict(orient="records"):
                    r_ts = int(_f(rec.get("ts_ms") or rec.get("observed_at_ms")))
                    _ingest_hip3_row(rec, r_ts)
        except Exception:
            pass

    # 5. Boros snapshot:
    #    - Harvest live floating rate (dir_tag="floating_apr") so closed-trade post-exit counterfactuals
    #      accrue side_sign * (live_float - entry_fixed_apr_pct) using the closed position's locked rate.
    #    - Also harvest entry-edge quotes (short_yu / long_yu) for rejected-signal shadow PnL.
    bo_path = data_root / "hl_boros" / "snapshot.json"
    bo_snap = _read_json(bo_path)
    if isinstance(bo_snap, dict):
        ts = _snapshot_ts_ms(bo_snap, bo_path)
        for mkt in bo_snap.get("markets") or []:
            if not isinstance(mkt, dict) or ts < min_keep_ms:
                continue
            sym = _clean_str(mkt.get("symbol"), mkt.get("market_id"))
            mid = _clean_str(mkt.get("market_id"))
            from hl_quant.hl_boros_fixed_funding import is_boros_spread_market_meta

            is_spread_mkt = is_boros_spread_market_meta(
                explicit_flag=mkt.get("is_spread_market"),
                name=mkt.get("name"),
                symbol=mkt.get("symbol"),
            )
            spread_flt = _opt_f(mkt.get("spread_floating_apr_pct"))
            floating_apr = (
                spread_flt
                if (is_spread_mkt and spread_flt is not None)
                else _opt_f(mkt.get("floating_apr_pct"))
            )
            if floating_apr is not None:
                if sym:
                    out.append((_obs_key("boros_paper", sym, dir_tag="floating_apr"), ts, floating_apr))
                if mid and mid.upper() != sym.upper():
                    out.append((_obs_key("boros_paper", mid, dir_tag="floating_apr"), ts, floating_apr))
            signed_short_yu = _opt_f(mkt.get("fixed_minus_float_bid_pct"))
            if signed_short_yu is not None:
                if sym:
                    out.append((_obs_key("boros_paper", sym, dir_tag="short_yu"), ts, signed_short_yu))
                    out.append((_obs_key("boros_paper", sym, dir_tag="long_yu"), ts, -signed_short_yu))
                if mid and mid.upper() != sym.upper():
                    out.append((_obs_key("boros_paper", mid, dir_tag="short_yu"), ts, signed_short_yu))
                    out.append((_obs_key("boros_paper", mid, dir_tag="long_yu"), ts, -signed_short_yu))

    return out


def _trade_direction_tag(strategy_id: str, tr: dict[str, Any]) -> str:
    sid = canonical_strategy_id(strategy_id)
    if sid == "spot_perp_paper":
        d_raw = str(tr.get("direction") or "").strip().lower()
        if "reverse" in d_raw or "long_perp" in d_raw:
            return "long_perp"
        return "short_perp"
    if sid in {"cex_dex_paper", "cross_dex_paper"}:
        is_short_hl = _infer_short_hl(tr)
        if is_short_hl is True:
            return "short_hl"
        if is_short_hl is False:
            return "long_hl"
        return ""
    if sid == "hip3_paper":
        legs = tr.get("legs") if isinstance(tr.get("legs"), list) else []
        if len(legs) >= 2 and legs[0] and legs[1]:
            return f"{str(legs[0]).strip().upper()}/{str(legs[1]).strip().upper()}"
        return ""
    if sid == "boros_paper":
        d_raw = str(tr.get("direction") or tr.get("side") or "").strip().lower()
        if "short_yu" in d_raw:
            return "short_yu"
        if "long_yu" in d_raw:
            return "long_yu"
        legs = tr.get("legs") if isinstance(tr.get("legs"), list) else []
        for lg in legs:
            lg_l = str(lg or "").lower()
            if ":short_yu" in lg_l:
                return "short_yu"
            if ":long_yu" in lg_l:
                return "long_yu"
        return ""
    return ""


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


def _window_stats(
    series: list[list[float]],
    *,
    start_ms: int,
    end_ms: int,
) -> tuple[float | None, int, float]:
    pts = [(int(ts), float(apr)) for ts, apr in series if start_ms <= int(ts) <= end_ms]
    if not pts:
        return None, 0, 0.0
    pts.sort(key=lambda p: p[0])
    avg_v = sum(p[1] for p in pts) / len(pts)
    span_h = max(0.0, (pts[-1][0] - pts[0][0]) / 3_600_000.0)
    return avg_v, len(pts), round(span_h, 2)


def _avg_apr_in_window(
    series: list[list[float]],
    *,
    start_ms: int,
    end_ms: int,
) -> float | None:
    avg_v, _, _ = _window_stats(series, start_ms=start_ms, end_ms=end_ms)
    return avg_v


def _lookup_series(
    obs_store: dict[str, list[list[float]]],
    *,
    strategy_id: str,
    symbol: str,
    venue: str = "",
    dir_tag: str = "",
) -> list[list[float]]:
    sid = canonical_strategy_id(strategy_id)
    if sid in _BIDIRECTIONAL_STRATEGIES and not dir_tag:
        # Never credit unsigned abs() spread to a bidirectional strategy when direction is unknown
        return []

    candidates: list[str] = []
    if sid in _VENUE_SCOPED_STRATEGIES:
        if "@" in symbol:
            base_s, ven_s = symbol.split("@", 1)
            eff_ven = venue or ven_s
        else:
            base_s, eff_ven = symbol, venue
        if not eff_ven:
            # Never substitute another venue's funding spread when the original venue is missing
            return []
        candidates.append(_obs_key(sid, base_s, eff_ven, dir_tag=dir_tag))
        candidates.append(_obs_key(sid, f"{base_s}@{eff_ven}", dir_tag=dir_tag))
    else:
        if dir_tag:
            if venue:
                candidates.append(_obs_key(sid, symbol, venue, dir_tag=dir_tag))
            if "@" in symbol:
                base_s, ven_s = symbol.split("@", 1)
                candidates.append(_obs_key(sid, symbol, dir_tag=dir_tag))
                candidates.append(_obs_key(sid, base_s, ven_s, dir_tag=dir_tag))
                candidates.append(_obs_key(sid, base_s, dir_tag=dir_tag))
            else:
                candidates.append(_obs_key(sid, symbol, dir_tag=dir_tag))

        # Only allow untagged fallback for non-bidirectional forward series (never reverse long_perp!)
        if sid not in _BIDIRECTIONAL_STRATEGIES and dir_tag != "long_perp":
            if venue:
                candidates.append(_obs_key(sid, symbol, venue))
            if "@" in symbol:
                base_s, ven_s = symbol.split("@", 1)
                candidates.append(_obs_key(sid, symbol))
                candidates.append(_obs_key(sid, base_s, ven_s))
                candidates.append(_obs_key(sid, base_s))
            else:
                candidates.append(_obs_key(sid, symbol))

    for k in candidates:
        ser = obs_store.get(k)
        if isinstance(ser, list) and ser:
            return ser
    return []


def evaluate_counterfactuals(
    data_root: Path,
    *,
    now_ms: int | None = None,
) -> dict[str, Any]:
    """Update rolling rate observations and evaluate 4h/24h trade & gate counterfactuals."""
    eff_now = int(now_ms if now_ms and now_ms > 0 else datetime.now(tz=timezone.utc).timestamp() * 1000.0)
    out_dir = data_root / "hl_counterfactual"
    obs_path = out_dir / "rate_observations.json"
    latest_path = out_dir / "latest.json"

    obs_doc = _read_json(obs_path) or {}
    obs_store: dict[str, list[list[float]]] = {}
    raw_obs = obs_doc.get("series") if isinstance(obs_doc.get("series"), dict) else {}
    min_keep_ms = eff_now - MAX_OBSERVATION_AGE_MS
    for k, pts in raw_obs.items():
        if not isinstance(pts, list):
            continue
        cleaned = [
            [int(p[0]), round(float(p[1]), 4)]
            for p in pts
            if isinstance(p, (list, tuple)) and len(p) == 2 and int(_f(p[0])) >= min_keep_ms
        ]
        if cleaned:
            obs_store[str(k)] = cleaned[-200:]

    # Append fresh signed observations from persisted snapshots (dedup same timestamp)
    for key, ts, apr in _harvest_current_rates(data_root, min_keep_ms=min_keep_ms):
        if ts < min_keep_ms:
            continue
        ser = obs_store.setdefault(key, [])
        if any(int(p[0]) == int(ts) for p in ser):
            for p in ser:
                if int(p[0]) == int(ts):
                    p[1] = round(apr, 4)
                    break
        else:
            ser.append([int(ts), round(apr, 4)])
            ser.sort(key=lambda p: int(p[0]))
            if len(ser) > 200:
                del ser[: len(ser) - 200]

    # Load previous evaluated entries and durable pending rejected-signal queue
    prev_latest = _read_json(latest_path) or {}
    post_exit_trades: dict[str, dict[str, Any]] = dict(prev_latest.get("post_exit_trades") or {})
    rejected_gates: dict[str, dict[str, Any]] = dict(prev_latest.get("rejected_gates") or {})
    pending_gates: dict[str, dict[str, Any]] = {
        str(k): dict(v)
        for k, v in (prev_latest.get("pending_gates") or {}).items()
        if isinstance(v, dict) and int(_f(v.get("ts_ms"))) >= min_keep_ms
    }

    # 1. Evaluate closed paper trades at +4h and +24h post-exit along original trade direction
    for strat in _STRATEGY_FOLDERS:
        closed_rows, _ = _extract_strategy_trades(data_root, strat)
        for tr in closed_rows:
            closed_ms = int(_f(tr.get("closed_at_ms")))
            notional = _f(tr.get("notional_usd"))
            pair = str(tr.get("pair") or "").strip()
            sid = canonical_strategy_id(tr.get("strategy_id") or strat)
            if closed_ms <= 0 or notional <= 0.0 or not pair or closed_ms < min_keep_ms:
                continue
            dir_tag = _trade_direction_tag(sid, tr)
            key = _trade_counterfactual_key(sid, pair, closed_ms)
            entry = dict(post_exit_trades.get(key) or {})

            boros_locked_fixed: float | None = None
            boros_side_sign = 1.0
            borrow_drag_apr = 0.0
            accr_4h_hours = 4.0
            accr_24h_hours = 24.0
            if sid == "boros_paper":
                if dir_tag not in {"short_yu", "long_yu"}:
                    continue
                boros_locked_fixed = _first_opt_f(tr.get("entry_fixed_apr_pct"), tr.get("entry_spread_apr"))
                if boros_locked_fixed is None:
                    continue
                boros_side_sign = 1.0 if dir_tag == "long_yu" else -1.0
                rem_days = _opt_f(tr.get("days_to_maturity"))
                if rem_days is not None:
                    accr_4h_hours = min(4.0, max(0.0, rem_days * 24.0))
                    accr_24h_hours = min(24.0, max(0.0, rem_days * 24.0))
                mid = str(tr.get("market_id") or "").strip()
                ser = (
                    _lookup_series(obs_store, strategy_id=sid, symbol=mid, dir_tag="floating_apr")
                    if mid
                    else []
                )
                if not ser:
                    ser = _lookup_series(obs_store, strategy_id=sid, symbol=pair, dir_tag="floating_apr")
            else:
                if sid == "spot_perp_paper" and dir_tag == "long_perp":
                    borrow_drag_apr = max(0.0, _f(tr.get("borrow_apr_pct"), 0.0))
                ser = _lookup_series(obs_store, strategy_id=sid, symbol=pair, dir_tag=dir_tag)
            if not ser:
                continue

            changed = False
            if entry.get("would_have_earned_4h_usd") is None and eff_now >= closed_ms + FOUR_HOURS_MS:
                avg_4h = _avg_apr_in_window(ser, start_ms=closed_ms + 1, end_ms=closed_ms + FOUR_HOURS_MS)
                if avg_4h is not None:
                    eff_4h_apr = (
                        boros_side_sign * (avg_4h - boros_locked_fixed)
                        if boros_locked_fixed is not None
                        else (avg_4h - borrow_drag_apr)
                    )
                    entry["would_have_earned_4h_usd"] = round(
                        notional * (eff_4h_apr / 100.0) * (accr_4h_hours / 8760.0), 4
                    )
                    entry["avg_post_exit_apr_4h_pct"] = round(eff_4h_apr, 2)
                    changed = True

            if entry.get("would_have_earned_24h_usd") is None and eff_now >= closed_ms + TWENTY_FOUR_HOURS_MS:
                avg_24h = _avg_apr_in_window(ser, start_ms=closed_ms + 1, end_ms=closed_ms + TWENTY_FOUR_HOURS_MS)
                if avg_24h is not None:
                    eff_24h_apr = (
                        boros_side_sign * (avg_24h - boros_locked_fixed)
                        if boros_locked_fixed is not None
                        else (avg_24h - borrow_drag_apr)
                    )
                    entry["would_have_earned_24h_usd"] = round(
                        notional * (eff_24h_apr / 100.0) * (accr_24h_hours / 8760.0), 4
                    )
                    entry["avg_post_exit_apr_24h_pct"] = round(eff_24h_apr, 2)
                    changed = True

            if changed:
                entry.update(
                    {
                        "strategy_id": sid,
                        "pair": pair,
                        "direction": dir_tag or None,
                        **({"entry_fixed_apr_pct": round(boros_locked_fixed, 4)} if boros_locked_fixed is not None else {}),
                        **({"borrow_apr_pct": round(borrow_drag_apr, 4)} if borrow_drag_apr > 0.0 else {}),
                        "closed_at_ms": closed_ms,
                        "evaluated_at_ms": eff_now,
                    }
                )
                post_exit_trades[key] = entry

    # 2a. Persist newly observed top tunable rejected signals into durable pending_gates before source ring rotates
    for strat, folder in _STRATEGY_FOLDERS.items():
        st = _read_json(data_root / folder / "state.json") or {}
        raw_rej = [
            e
            for e in (st.get("recent_gate_rejections") or [])
            if isinstance(e, dict) and not _is_safety_gate_event(e)
        ]
        sid = canonical_strategy_id(strat)
        for ev in _select_top_rejections_fair(raw_rej, limit=20):
            ev_ts = int(_f(ev.get("ts_ms")))
            sym = _clean_str(ev.get("symbol"), ev.get("coin"), ev.get("pair"))
            ven = _clean_str(ev.get("venue"))
            if ev_ts <= 0 or not sym or ev_ts < min_keep_ms:
                continue
            key = _gate_counterfactual_key(sid, sym, ven, ev_ts)
            ev_dir = _gate_direction_tag(sid, ev) or None
            ev_borrow = _opt_f(ev.get("borrow_apr_pct"))
            ev_l2_slip = _opt_f(ev.get("l2_slip_bps"))
            ev_exec_basis = _opt_f(ev.get("exec_basis_bps"))
            ev_canon_reason, ev_raw_resolved, ev_detail_resolved = _resolve_event_gate_reason(ev)
            ev_reason_orig = _clean_str(ev.get("reason")) or None
            ev_reason = (
                ev_canon_reason
                if (not ev_reason_orig or ev_reason_orig == "other") and ev_canon_reason != "other"
                else (ev_reason_orig or (ev_canon_reason if ev_canon_reason != "other" else None))
            )
            ev_reason_raw = _clean_str(ev.get("reason_raw"), ev.get("reason")) or (
                ev_raw_resolved if ev_raw_resolved != "other" else None
            )
            raw_fg = ev.get("failed_gates")
            ev_failed_gates = (
                [str(x).strip() for x in raw_fg if str(x).strip()]
                if isinstance(raw_fg, (list, tuple))
                else ([ev_reason] if ev_reason else None)
            )
            ev_detail = ev_detail_resolved or None
            ev_apr_rounded = round(_f(ev.get("apr_pct")), 2)
            ev_entry_apr_opt = _opt_f(ev.get("entry_apr_pct"))
            ev_entry_apr_rounded = round(ev_entry_apr_opt, 2) if ev_entry_apr_opt is not None else ev_apr_rounded
            if key in rejected_gates:
                rg_item = rejected_gates[key]
                if isinstance(rg_item, dict):
                    if not rg_item.get("reason") and ev_reason:
                        rg_item["reason"] = ev_reason
                    if not rg_item.get("reason_raw") and ev_reason_raw:
                        rg_item["reason_raw"] = ev_reason_raw
                    if not rg_item.get("failed_gates") and ev_failed_gates:
                        rg_item["failed_gates"] = ev_failed_gates
                    if not rg_item.get("detail") and ev_detail:
                        rg_item["detail"] = ev_detail
                    if rg_item.get("entry_apr_pct") is None:
                        rg_item["entry_apr_pct"] = ev_entry_apr_rounded
                continue
            if key in pending_gates:
                if not pending_gates[key].get("direction") and ev_dir:
                    pending_gates[key]["direction"] = ev_dir
                if not pending_gates[key].get("reason") and ev_reason:
                    pending_gates[key]["reason"] = ev_reason
                if not pending_gates[key].get("reason_raw") and ev_reason_raw:
                    pending_gates[key]["reason_raw"] = ev_reason_raw
                if not pending_gates[key].get("failed_gates") and ev_failed_gates:
                    pending_gates[key]["failed_gates"] = ev_failed_gates
                if not pending_gates[key].get("detail") and ev_detail:
                    pending_gates[key]["detail"] = ev_detail
                if pending_gates[key].get("entry_apr_pct") is None:
                    pending_gates[key]["entry_apr_pct"] = ev_entry_apr_rounded
                if pending_gates[key].get("borrow_apr_pct") is None and ev_borrow is not None:
                    pending_gates[key]["borrow_apr_pct"] = round(max(0.0, ev_borrow), 4)
                if pending_gates[key].get("l2_slip_bps") is None and ev_l2_slip is not None:
                    pending_gates[key]["l2_slip_bps"] = round(max(0.0, ev_l2_slip), 3)
                if pending_gates[key].get("exec_basis_bps") is None and ev_exec_basis is not None:
                    pending_gates[key]["exec_basis_bps"] = round(ev_exec_basis, 3)
                continue
            pending_gates[key] = {
                "strategy_id": sid,
                "symbol": sym,
                "venue": ven,
                "apr_pct": ev_apr_rounded,
                "entry_apr_pct": ev_entry_apr_rounded,
                "direction": ev_dir,
                **({"reason": ev_reason} if ev_reason else {}),
                **({"reason_raw": ev_reason_raw} if ev_reason_raw else {}),
                **({"failed_gates": ev_failed_gates} if ev_failed_gates else {}),
                **({"detail": ev_detail} if ev_detail else {}),
                **({"borrow_apr_pct": round(max(0.0, ev_borrow), 4)} if ev_borrow is not None else {}),
                **({"l2_slip_bps": round(max(0.0, ev_l2_slip), 3)} if ev_l2_slip is not None else {}),
                **({"exec_basis_bps": round(ev_exec_basis, 3)} if ev_exec_basis is not None else {}),
                "ts_ms": ev_ts,
            }

    # 2b. Evaluate intermediate (+6h) and matured (+24h) pending rejected signals from durable queue
    for key, pev in list(pending_gates.items()):
        ev_ts = int(_f(pev.get("ts_ms")))
        if ev_ts < min_keep_ms or _is_safety_gate_event(pev):
            pending_gates.pop(key, None)
            continue
        sid = str(pev.get("strategy_id") or "")
        sym = str(pev.get("symbol") or "")
        ven = str(pev.get("venue") or "")
        dir_tag = str(pev.get("direction") or "")
        gate_borrow_drag = max(0.0, _f(pev.get("borrow_apr_pct"), 0.0)) if (sid == "spot_perp_paper" and dir_tag == "long_perp") else 0.0
        base_rt_cost_bps = _DEFAULT_SHADOW_RT_COST_BPS.get(sid, 10.0)
        entry_l2_slip = _opt_f(pev.get("l2_slip_bps"))
        entry_exec_basis = _opt_f(pev.get("exec_basis_bps"))
        # exec_basis from VWAP L2 simulation already embeds entry l2_slip_bps; use max(l2_slip, -exec_basis)
        # so adverse mid-price basis beyond slippage is captured without double-counting entry slippage.
        slip_pen = max(0.0, entry_l2_slip) if entry_l2_slip is not None else 0.0
        adverse_basis_pen = max(0.0, -entry_exec_basis) if entry_exec_basis is not None else 0.0
        rt_cost_bps = round(base_rt_cost_bps + max(slip_pen, adverse_basis_pen), 2)
        ser = _lookup_series(obs_store, strategy_id=sid, symbol=sym, venue=ven, dir_tag=dir_tag)

        # Intermediate 6h shadow check
        if pev.get("avg_apr_6h_pct") is None and eff_now >= ev_ts + SIX_HOURS_MS and ser:
            avg_6h_raw = _avg_apr_in_window(ser, start_ms=ev_ts + 1, end_ms=ev_ts + SIX_HOURS_MS)
            if avg_6h_raw is not None:
                pev["avg_apr_6h_pct"] = round(avg_6h_raw - gate_borrow_drag, 2)

        if eff_now < ev_ts + TWENTY_FOUR_HOURS_MS:
            continue
        if not ser:
            # Drop expired pending items that never acquired rate observations within 48h past maturity
            if eff_now >= ev_ts + 2 * TWENTY_FOUR_HOURS_MS:
                pending_gates.pop(key, None)
            continue
        avg_24h, samples_24h, coverage_h_24h = _window_stats(
            ser, start_ms=ev_ts + 1, end_ms=ev_ts + TWENTY_FOUR_HOURS_MS
        )
        if avg_24h is None:
            if eff_now >= ev_ts + 2 * TWENTY_FOUR_HOURS_MS:
                pending_gates.pop(key, None)
            continue
        avg_6h = _opt_f(pev.get("avg_apr_6h_pct"))
        if avg_6h is None:
            avg_6h_raw = _avg_apr_in_window(ser, start_ms=ev_ts + 1, end_ms=ev_ts + SIX_HOURS_MS)
            if avg_6h_raw is not None:
                avg_6h = round(avg_6h_raw - gate_borrow_drag, 2)
        eff_gate_apr = avg_24h - gate_borrow_drag
        gross_24h_bps = (eff_gate_apr * 100.0) / 365.0
        shadow_net_bps = round(gross_24h_bps - rt_cost_bps, 2)
        would_have_paid_back = shadow_net_bps > 0.0
        coverage_quality = "full" if (samples_24h >= 4 and coverage_h_24h >= 6.0) else "sparse"
        verdict = "true_missed_alpha" if would_have_paid_back else "saved_from_funding_mirage"
        pev_reason = _clean_str(pev.get("reason")) or None
        pev_reason_raw = _clean_str(pev.get("reason_raw"), pev.get("reason")) or None
        pev_raw_fg = pev.get("failed_gates")
        pev_failed_gates = (
            [str(x).strip() for x in pev_raw_fg if str(x).strip()]
            if isinstance(pev_raw_fg, (list, tuple))
            else ([pev_reason] if pev_reason else None)
        )
        pev_detail = _clean_str(pev.get("detail")) or None
        pev_entry_apr = _opt_f(pev.get("entry_apr_pct"))
        if pev_entry_apr is None:
            pev_entry_apr = _opt_f(pev.get("apr_pct"))
        rejected_gates[key] = {
            "strategy_id": sid,
            "symbol": sym,
            "venue": ven,
            "direction": dir_tag or None,
            **({"reason": pev_reason} if pev_reason else {}),
            **({"reason_raw": pev_reason_raw} if pev_reason_raw else {}),
            **({"failed_gates": pev_failed_gates} if pev_failed_gates else {}),
            **({"detail": pev_detail} if pev_detail else {}),
            **({"entry_apr_pct": round(pev_entry_apr, 2)} if pev_entry_apr is not None else {}),
            "ts_ms": ev_ts,
            "avg_apr_6h_pct": avg_6h,
            "avg_apr_24h_pct": round(eff_gate_apr, 2),
            "modeled_rt_cost_bps": rt_cost_bps,
            **({"entry_l2_slip_bps": round(entry_l2_slip, 3)} if entry_l2_slip is not None else {}),
            **({"entry_exec_basis_bps": round(entry_exec_basis, 3)} if entry_exec_basis is not None else {}),
            "samples_24h": samples_24h,
            "coverage_hours_24h": coverage_h_24h,
            "coverage_quality": coverage_quality,
            "shadow_net_pnl_24h_bps": shadow_net_bps,
            "would_have_paid_back": would_have_paid_back,
            "verdict": verdict,
            "evaluated_at_ms": eff_now,
        }
        pending_gates.pop(key, None)

    # Bound stored dictionaries with fair per-strategy round-robin quota for pending_gates
    if len(pending_gates) > 200:
        pending_gates = _bound_pending_gates_fair(pending_gates, max_total=200)
    if len(post_exit_trades) > 200:
        keep_tr = sorted(
            post_exit_trades.items(),
            key=lambda kv: int(_f((kv[1] or {}).get("closed_at_ms"))),
            reverse=True,
        )[:200]
        post_exit_trades = dict(keep_tr)
    if len(rejected_gates) > 100:
        keep_g = sorted(
            rejected_gates.items(),
            key=lambda kv: int(_f((kv[1] or {}).get("ts_ms"))),
            reverse=True,
        )[:100]
        rejected_gates = dict(keep_g)

    obs_utc = datetime.fromtimestamp(eff_now / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    _write_json_atomic(
        obs_path,
        {
            "observed_at_ms": eff_now,
            "observed_at_utc": obs_utc,
            "series": obs_store,
        },
    )
    latest_payload = {
        "observed_at_ms": eff_now,
        "observed_at_utc": obs_utc,
        "post_exit_trades_count": len(post_exit_trades),
        "rejected_gates_count": len(rejected_gates),
        "pending_gates_count": len(pending_gates),
        "post_exit_trades": post_exit_trades,
        "rejected_gates": rejected_gates,
        "pending_gates": pending_gates,
    }
    _write_json_atomic(latest_path, latest_payload)
    return latest_payload
