"""Post-Exit Trade & Rejected-Signal Counterfactual Evaluator (4h / 24h Markouts).

Pure-local, zero-HTTP evaluator running from persisted worker snapshots and trade logs:
1. Harvests current live spread/funding APR observations from persisted strategy snapshots
   into a bounded 72h rolling store (``hl_counterfactual/rate_observations.json``).
2. Scores closed paper trades at +4h and +24h after exit (``would_have_earned_4h_usd``,
   ``would_have_earned_24h_usd``) from real post-exit market observations only.
3. Scores top rejected gate signals at +24h after rejection (``shadow_net_pnl_24h_bps``)
   subtracting conservative round-trip execution cost so ``/api/v1/diagnostics/gates``
   can report ``false_rejection_rate_pct`` and ``saved_loss_bps``.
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
    _clean_str,
    _extract_strategy_trades,
    _gate_counterfactual_key,
    _trade_counterfactual_key,
)

FOUR_HOURS_MS = 4 * 3_600_000
TWENTY_FOUR_HOURS_MS = 24 * 3_600_000
MAX_OBSERVATION_AGE_MS = 72 * 3_600_000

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


def _obs_key(strategy_id: str, symbol: str, venue: str = "") -> str:
    s_norm = canonical_strategy_id(strategy_id)
    sym_u = str(symbol or "").strip().upper()
    ven_l = str(venue or "").strip().lower()
    return f"{s_norm}|{sym_u}|{ven_l}" if ven_l else f"{s_norm}|{sym_u}"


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


def _harvest_current_rates(data_root: Path, *, min_keep_ms: int) -> list[tuple[str, int, float]]:
    """Collect current observed spread/funding APRs from persisted snapshots on disk."""
    out: list[tuple[str, int, float]] = []

    # 1. Spot+Perp snapshot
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
            apr = _opt_f(opp.get("funding_apr_pct") or opp.get("live_funding_apr_pct"))
            if sym and apr is not None and ts >= min_keep_ms:
                out.append((_obs_key("spot_perp_paper", sym), ts, apr))

    # 2. CEXxDEX snapshot
    cx_path = data_root / "hl_cex_dex_paper" / "snapshot.json"
    cx_snap = _read_json(cx_path)
    if isinstance(cx_snap, dict):
        ts = _snapshot_ts_ms(cx_snap, cx_path)
        for cand in cx_snap.get("candidates") or []:
            if not isinstance(cand, dict):
                continue
            sym = _clean_str(cand.get("coin"), cand.get("symbol"))
            ven = _clean_str(cand.get("cex_venue"), cand.get("venue"))
            apr = _opt_f(cand.get("spread_apr_pct") or cand.get("gross_spread_apr_pct"))
            if sym and apr is not None and ts >= min_keep_ms:
                if ven:
                    out.append((_obs_key("cex_dex_paper", sym, ven), ts, apr))
                    out.append((_obs_key("cex_dex_paper", f"{sym}@{ven}"), ts, apr))
                out.append((_obs_key("cex_dex_paper", sym), ts, apr))

    # 3. Cross-DEX snapshot (JSON or hl_cross_dex_v2/opportunities.parquet)
    cd_path = data_root / "hl_cross_dex_paper" / "snapshot.json"
    if not cd_path.is_file():
        cd_path = data_root / "hl_cross_dex" / "snapshot.json"
    cd_snap = _read_json(cd_path)
    if isinstance(cd_snap, dict):
        ts = _snapshot_ts_ms(cd_snap, cd_path)
        rows = cd_snap.get("opportunities") or cd_snap.get("all_opportunities") or cd_snap.get("candidates") or []
        for cand in rows:
            if not isinstance(cand, dict):
                continue
            sym = _clean_str(cand.get("coin"), cand.get("symbol"))
            ven = _clean_str(cand.get("other_dex"), cand.get("venue"))
            apr = _opt_f(cand.get("spread_apr_pct"))
            if sym and apr is not None and ts >= min_keep_ms:
                if ven:
                    out.append((_obs_key("cross_dex_paper", sym, ven), ts, apr))
                    out.append((_obs_key("cross_dex_paper", f"{sym}@{ven}"), ts, apr))
                out.append((_obs_key("cross_dex_paper", sym), ts, apr))
    cd_pq = data_root / "hl_cross_dex_v2" / "opportunities.parquet"
    if cd_pq.is_file():
        try:
            import pandas as pd

            df_cd = pd.read_parquet(cd_pq)
            pq_ts = int(cd_pq.stat().st_mtime * 1000.0)
            for rec in df_cd.to_dict(orient="records"):
                sym = _clean_str(rec.get("coin"), rec.get("symbol"))
                ven = _clean_str(rec.get("other_dex"), rec.get("venue"))
                apr = _opt_f(rec.get("spread_apr_pct"))
                r_ts = int(_f(rec.get("observed_at_ms") or rec.get("ts_ms"), pq_ts))
                if sym and apr is not None and r_ts >= min_keep_ms:
                    if ven:
                        out.append((_obs_key("cross_dex_paper", sym, ven), r_ts, apr))
                        out.append((_obs_key("cross_dex_paper", f"{sym}@{ven}"), r_ts, apr))
                    out.append((_obs_key("cross_dex_paper", sym), r_ts, apr))
        except Exception:
            pass

    # 4. HIP-3 snapshot & frontier history parquet
    hip3_path = data_root / "hl_hip3_arb" / "snapshot.json"
    hip3_snap = _read_json(hip3_path)
    if isinstance(hip3_snap, dict):
        ts = _snapshot_ts_ms(hip3_snap, hip3_path)
        for opp in hip3_snap.get("cross_builder_opps") or []:
            if not isinstance(opp, dict):
                continue
            sym = _clean_str(opp.get("base_symbol"), opp.get("symbol"))
            apr = _opt_f(opp.get("spread_apr_pct") or opp.get("gross_spread_apr_pct"))
            if sym and apr is not None and ts >= min_keep_ms:
                out.append((_obs_key("hip3_paper", sym), ts, apr))
    hip3_hist = data_root / "hl_frontier_history" / "hip3_history.parquet"
    if hip3_hist.is_file():
        try:
            import pandas as pd

            df_h = pd.read_parquet(hip3_hist)
            if not df_h.empty:
                for rec in df_h.tail(400).to_dict(orient="records"):
                    r_ts = int(_f(rec.get("ts_ms") or rec.get("observed_at_ms")))
                    sym = _clean_str(rec.get("base_symbol"), rec.get("symbol"))
                    apr = _opt_f(rec.get("spread_apr_pct") or rec.get("apr_pct"))
                    if r_ts >= min_keep_ms and sym and apr is not None:
                        out.append((_obs_key("hip3_paper", sym), r_ts, apr))
        except Exception:
            pass

    # 5. Boros snapshot
    bo_path = data_root / "hl_boros" / "snapshot.json"
    bo_snap = _read_json(bo_path)
    if isinstance(bo_snap, dict):
        ts = _snapshot_ts_ms(bo_snap, bo_path)
        for mkt in bo_snap.get("markets") or []:
            if not isinstance(mkt, dict):
                continue
            sym = _clean_str(mkt.get("symbol"), mkt.get("market_id"))
            apr = _opt_f(mkt.get("fixed_minus_float_bid_pct") or mkt.get("best_bid_apr_pct") or mkt.get("mark_apr_pct"))
            if sym and apr is not None and ts >= min_keep_ms:
                out.append((_obs_key("boros_paper", sym), ts, apr))

    return out


def _avg_apr_in_window(
    series: list[list[float]],
    *,
    start_ms: int,
    end_ms: int,
) -> float | None:
    vals = [float(apr) for ts, apr in series if start_ms <= int(ts) <= end_ms]
    if not vals:
        return None
    return sum(vals) / len(vals)


def _lookup_series(
    obs_store: dict[str, list[list[float]]],
    *,
    strategy_id: str,
    symbol: str,
    venue: str = "",
) -> list[list[float]]:
    candidates: list[str] = []
    if venue:
        candidates.append(_obs_key(strategy_id, symbol, venue))
    if "@" in symbol:
        base_s, ven_s = symbol.split("@", 1)
        candidates.append(_obs_key(strategy_id, symbol))
        candidates.append(_obs_key(strategy_id, base_s, ven_s))
        candidates.append(_obs_key(strategy_id, base_s))
    else:
        candidates.append(_obs_key(strategy_id, symbol))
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

    # Append fresh observations from persisted snapshots (dedup same timestamp)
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

    # Load previous evaluated entries so completed 4h/24h outcomes stay preserved
    prev_latest = _read_json(latest_path) or {}
    post_exit_trades: dict[str, dict[str, Any]] = dict(prev_latest.get("post_exit_trades") or {})
    rejected_gates: dict[str, dict[str, Any]] = dict(prev_latest.get("rejected_gates") or {})

    # 1. Evaluate closed paper trades at +4h and +24h post-exit
    for strat in _STRATEGY_FOLDERS:
        closed_rows, _ = _extract_strategy_trades(data_root, strat)
        for tr in closed_rows:
            closed_ms = int(_f(tr.get("closed_at_ms")))
            notional = _f(tr.get("notional_usd"))
            pair = str(tr.get("pair") or "").strip()
            sid = canonical_strategy_id(tr.get("strategy_id") or strat)
            if closed_ms <= 0 or notional <= 0.0 or not pair or closed_ms < min_keep_ms:
                continue
            key = _trade_counterfactual_key(sid, pair, closed_ms)
            entry = dict(post_exit_trades.get(key) or {})
            ser = _lookup_series(obs_store, strategy_id=sid, symbol=pair)
            if not ser:
                continue

            changed = False
            if entry.get("would_have_earned_4h_usd") is None and eff_now >= closed_ms + FOUR_HOURS_MS:
                avg_4h = _avg_apr_in_window(ser, start_ms=closed_ms + 1, end_ms=closed_ms + FOUR_HOURS_MS)
                if avg_4h is not None:
                    entry["would_have_earned_4h_usd"] = round(notional * (avg_4h / 100.0) * (4.0 / 8760.0), 4)
                    entry["avg_post_exit_apr_4h_pct"] = round(avg_4h, 2)
                    changed = True

            if entry.get("would_have_earned_24h_usd") is None and eff_now >= closed_ms + TWENTY_FOUR_HOURS_MS:
                avg_24h = _avg_apr_in_window(ser, start_ms=closed_ms + 1, end_ms=closed_ms + TWENTY_FOUR_HOURS_MS)
                if avg_24h is not None:
                    entry["would_have_earned_24h_usd"] = round(notional * (avg_24h / 100.0) * (24.0 / 8760.0), 4)
                    entry["avg_post_exit_apr_24h_pct"] = round(avg_24h, 2)
                    changed = True

            if changed:
                entry.update(
                    {
                        "strategy_id": sid,
                        "pair": pair,
                        "closed_at_ms": closed_ms,
                        "evaluated_at_ms": eff_now,
                    }
                )
                post_exit_trades[key] = entry

    # 2. Evaluate top rejected gate signals at +24h post-rejection
    for strat, folder in _STRATEGY_FOLDERS.items():
        st = _read_json(data_root / folder / "state.json") or {}
        raw_rej = [e for e in (st.get("recent_gate_rejections") or []) if isinstance(e, dict)]
        raw_rej.sort(key=lambda e: (-_f(e.get("apr_pct")), -int(_f(e.get("ts_ms")))))
        sid = canonical_strategy_id(strat)
        rt_cost_bps = _DEFAULT_SHADOW_RT_COST_BPS.get(sid, 10.0)
        for ev in raw_rej[:10]:
            ev_ts = int(_f(ev.get("ts_ms")))
            sym = _clean_str(ev.get("symbol"), ev.get("coin"), ev.get("pair"))
            ven = _clean_str(ev.get("venue"))
            if ev_ts <= 0 or not sym or ev_ts < min_keep_ms:
                continue
            if eff_now < ev_ts + TWENTY_FOUR_HOURS_MS:
                continue
            key = _gate_counterfactual_key(sid, sym, ven, ev_ts)
            if isinstance(rejected_gates.get(key), dict) and rejected_gates[key].get("shadow_net_pnl_24h_bps") is not None:
                continue
            ser = _lookup_series(obs_store, strategy_id=sid, symbol=sym, venue=ven)
            if not ser:
                continue
            avg_24h = _avg_apr_in_window(ser, start_ms=ev_ts + 1, end_ms=ev_ts + TWENTY_FOUR_HOURS_MS)
            if avg_24h is None:
                continue
            gross_24h_bps = (avg_24h * 100.0) / 365.0
            shadow_net_bps = round(gross_24h_bps - rt_cost_bps, 2)
            rejected_gates[key] = {
                "strategy_id": sid,
                "symbol": sym,
                "venue": ven,
                "ts_ms": ev_ts,
                "avg_apr_24h_pct": round(avg_24h, 2),
                "modeled_rt_cost_bps": rt_cost_bps,
                "shadow_net_pnl_24h_bps": shadow_net_bps,
                "evaluated_at_ms": eff_now,
            }

    # Bound stored dictionaries to recent entries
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
        "post_exit_trades": post_exit_trades,
        "rejected_gates": rejected_gates,
    }
    _write_json_atomic(latest_path, latest_payload)
    return latest_payload
