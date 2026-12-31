"""Write path used by sleeve processes: gate counters, trade timeline snapshots, closed-trade finalisation and tick stamps.

Extracted verbatim from ``hl_quant.hl_telemetry_diagnostics`` (now a re-export facade)."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import math
from pathlib import Path
from typing import Any

from hl_quant.common.frames import string_records
from hl_quant.common.io import dict_or_empty
from hl_quant.common.parquet import read_parquet_cached as _read_parquet_cached
from hl_quant.diagnostics.standards import canonical_strategy_id
from hl_quant.diagnostics.telemetry._shared import (
    _clean_str,
    _f,
    _first_opt_f,
    _fmt_utc,
    _opt_f,
    _read_json,
    _row_ts_ms,
    make_trade_id,
    normalize_gate_reason,
)
from hl_quant.diagnostics.telemetry.trade_extraction import _trade_pair_and_legs
from hl_quant.domain.strategy_registry import xsec_engine_ids


def _increment_gate_hourly_bucket(
    state: dict[str, Any],
    *,
    ts_ms: int,
    field: str,
    max_hours: int = 168,
) -> None:
    """Maintain bounded per-hour aggregate gate counts (up to 7d) immune to 100-item ring truncation."""
    if ts_ms <= 0:
        return
    hour_idx = int(ts_ms) // 3_600_000
    buckets = state.setdefault("gate_hourly_buckets", {})
    if not isinstance(buckets, dict):
        return
    hk = str(hour_idx)
    entry = buckets.get(hk)
    if not isinstance(entry, dict):
        entry = {"rejected": 0, "passed": 0}
        buckets[hk] = entry
    entry[field] = int(entry.get(field, 0) or 0) + 1
    if len(buckets) > max_hours:
        min_keep_hour = hour_idx - max_hours
        for old_k in list(buckets.keys()):
            try:
                if int(old_k) < min_keep_hour:
                    del buckets[old_k]
            except ValueError:
                del buckets[old_k]


def _init_gate_bucket_coverage_marker(state: dict[str, Any], *, ts_ms: int) -> None:
    """Record when hourly-bucket aggregation began so legacy upgrades never drop pre-upgrade events.

    Fresh states with zero prior events get ``gate_hourly_buckets_since_ms = 1`` (complete coverage
    from inception); pre-existing states with prior rejections/passes get ``int(ts_ms)``.
    """
    if int(_f(state.get("gate_hourly_buckets_since_ms"))) > 0 or ts_ms <= 0:
        return
    counts = state.get("gate_rejections")
    prior_rej = sum(max(0, int(_f(v))) for v in counts.values()) if isinstance(counts, dict) else 0
    prior_pass = max(0, int(_f(state.get("signals_passed_count"))))
    prior_ring = len(state.get("recent_gate_rejections") or []) + len(state.get("recent_gate_passes") or [])
    state["gate_hourly_buckets_since_ms"] = int(ts_ms) if (prior_rej > 0 or prior_pass > 0 or prior_ring > 0) else 1


def record_gate_rejection(
    state: dict[str, Any],
    *,
    ts_ms: int,
    symbol: str,
    venue: str = "",
    apr_pct: float | None = 0.0,
    reason: str,
    detail: str = "",
    direction: str = "",
    short_hl: bool | None = None,
    borrow_apr_pct: float | None = None,
    l2_slip_bps: float | None = None,
    exec_basis_bps: float | None = None,
    failed_gates: list[str] | tuple[str, ...] | set[str] | None = None,
    max_recent: int = 100,
) -> None:
    """Increment low-cardinality gate rejection counter, multi-gate breakdown, hourly bucket, and bounded recent log."""
    _init_gate_bucket_coverage_marker(state, ts_ms=int(ts_ms))
    canon = normalize_gate_reason(reason, detail=detail)
    counts = state.setdefault("gate_rejections", {})
    if isinstance(counts, dict):
        counts[canon] = int(counts.get(canon, 0) or 0) + 1

    # Multi-gate failure mask tracking (sole_blocker_count vs co-failed pairs)
    norm_failed: list[str] = [canon]
    if failed_gates:
        for fg in failed_gates:
            fg_str = str(fg)
            c_fg = normalize_gate_reason(fg_str, detail=detail if fg_str.strip().lower() == "other" else None)
            if c_fg not in norm_failed:
                norm_failed.append(c_fg)
    breakdown = state.setdefault("gate_breakdown", {})
    if isinstance(breakdown, dict):
        is_sole = len(norm_failed) == 1
        for fg in norm_failed:
            entry = breakdown.get(fg)
            if not isinstance(entry, dict):
                entry = {"failed_total": 0, "sole_blocker_count": 0}
                breakdown[fg] = entry
            entry["failed_total"] = int(entry.get("failed_total", 0) or 0) + 1
            if is_sole:
                entry["sole_blocker_count"] = int(entry.get("sole_blocker_count", 0) or 0) + 1
            else:
                for other_g in norm_failed:
                    if other_g != fg:
                        co_k = f"co_failed_with_{other_g}"
                        entry[co_k] = int(entry.get(co_k, 0) or 0) + 1

    _increment_gate_hourly_bucket(state, ts_ms=int(ts_ms), field="rejected")
    recent = state.setdefault("recent_gate_rejections", [])
    if isinstance(recent, list):
        ev_row: dict[str, Any] = {
            "ts_ms": int(ts_ms),
            "symbol": str(symbol),
            "venue": str(venue),
            "apr_pct": round(_f(apr_pct), 2),
            "reason": canon,
            "reason_raw": str(reason),
            "detail": str(detail),
            "failed_gates": norm_failed,
        }
        if direction:
            ev_row["direction"] = str(direction)
        if isinstance(short_hl, bool):
            ev_row["short_hl"] = short_hl
        if borrow_apr_pct is not None and math.isfinite(float(borrow_apr_pct)):
            ev_row["borrow_apr_pct"] = round(max(0.0, float(borrow_apr_pct)), 4)
        if l2_slip_bps is not None and math.isfinite(float(l2_slip_bps)):
            ev_row["l2_slip_bps"] = round(max(0.0, float(l2_slip_bps)), 3)
        if exec_basis_bps is not None and math.isfinite(float(exec_basis_bps)):
            ev_row["exec_basis_bps"] = round(float(exec_basis_bps), 3)
        recent.append(ev_row)
        if len(recent) > max_recent:
            del recent[: len(recent) - max_recent]


def record_gate_pass(
    state: dict[str, Any],
    *,
    ts_ms: int,
    symbol: str,
    venue: str = "",
    apr_pct: float | None = 0.0,
    max_recent: int = 100,
) -> None:
    """Increment passed-signal counter, hourly bucket, and timestamped pass log for period-matched pass rates."""
    _init_gate_bucket_coverage_marker(state, ts_ms=int(ts_ms))
    state["signals_passed_count"] = int(state.get("signals_passed_count", 0) or 0) + 1
    _increment_gate_hourly_bucket(state, ts_ms=int(ts_ms), field="passed")
    recent = state.setdefault("recent_gate_passes", [])
    if isinstance(recent, list):
        recent.append(
            {
                "ts_ms": int(ts_ms),
                "symbol": str(symbol),
                "venue": str(venue),
                "apr_pct": round(_f(apr_pct), 2),
            }
        )
        if len(recent) > max_recent:
            del recent[: len(recent) - max_recent]


def append_trade_timeline_snapshot(
    pos: dict[str, Any],
    *,
    ts_ms: int,
    spot_1h_apr: float | None = None,
    ewma_24h_apr: float | None = None,
    fixed_yu_apr: float | None = None,
    cum_funding_usd: float = 0.0,
    cum_fees_usd: float = 0.0,
    net_pnl_usd: float = 0.0,
    event: str | None = None,
    max_points: int = 168,
    px_long: float | None = None,
    px_short: float | None = None,
) -> dict[str, Any]:
    """Append an hourly black-box snapshot onto an open position's bounded ring buffer.

    ``px_long`` / ``px_short`` (optional) are the engine's leg marks; the deal modal's spread chart prefers
    them over public candles for the same hour.
    """
    opened_ms = int(_f(pos.get("opened_ms") or pos.get("settle_hour_ms"), ts_ms))
    if opened_ms <= 0:
        opened_ms = int(ts_ms)
    elapsed_h = round(max(0.0, (int(ts_ms) - opened_ms) / 3_600_000.0), 2)
    snap: dict[str, Any] = {
        "t_plus_h": elapsed_h,
        "ts_ms": int(ts_ms),
        "observed_at_utc": _fmt_utc(int(ts_ms)),
        "spot_1h_apr": round(float(spot_1h_apr), 2) if (spot_1h_apr is not None and math.isfinite(float(spot_1h_apr))) else None,
        "ewma_24h_apr": round(float(ewma_24h_apr), 2) if (ewma_24h_apr is not None and math.isfinite(float(ewma_24h_apr))) else None,
        "fixed_yu_apr": round(float(fixed_yu_apr), 2) if (fixed_yu_apr is not None and math.isfinite(float(fixed_yu_apr))) else None,
        "cum_funding_usd": round(_f(cum_funding_usd), 4),
        "cum_fees_usd": round(-abs(_f(cum_fees_usd)), 4),
        "net_pnl_usd": round(_f(net_pnl_usd), 4),
    }
    for key, px in (("px_long", px_long), ("px_short", px_short)):
        if px is not None and math.isfinite(float(px)) and float(px) > 0.0:
            snap[key] = round(float(px), 8)
    if event:
        snap["event"] = str(event)

    ring = pos.setdefault("timeline_snapshots", [])
    if not isinstance(ring, list):
        ring = []
        pos["timeline_snapshots"] = ring

    if ring and not event:
        last = ring[-1] if isinstance(ring[-1], dict) else None
        if last is not None:
            last_h_bucket = int(_f(last.get("t_plus_h"), -1.0))
            cur_h_bucket = int(elapsed_h)
            if last_h_bucket == cur_h_bucket and not last.get("event"):
                ring[-1] = snap
                return snap
    ring.append(snap)
    if len(ring) > max_points:
        del ring[: len(ring) - max_points]
    return snap


_XSEC_STRATEGIES: frozenset[str] = frozenset(xsec_engine_ids())


def _load_lifecycle_partial_trims(
    trades_path: Path,
    strategy: str,
    match_key: str,
    *,
    open_ms: int = 0,
    end_ms: int | None = None,
) -> list[dict[str, float]]:
    """Return chronological realized partial-trim records belonging to one trade lifecycle."""
    df = _read_parquet_cached(trades_path)
    if df is None or df.empty or "action" not in df.columns:
        return []
    key_norm = str(match_key or "").strip()
    if not key_norm:
        return []
    active_trims: list[dict[str, float]] = []
    for rec in string_records(df):
        act = str(rec.get("action") or "").upper()
        if not act:
            continue
        pair, _ = _trade_pair_and_legs(strategy, rec)
        if strategy == "micro_alpha_paper" and _clean_str(rec.get("sleeve"), default=""):
            rec_key = f"{pair}:{_clean_str(rec.get('sleeve'), default='')}"
        elif strategy == "boros_paper" and _clean_str(rec.get("market_id"), default=""):
            rec_key = _clean_str(rec.get("market_id"), default="")
        else:
            rec_key = pair
        if rec_key != key_norm:
            continue
        ts_ms = _row_ts_ms(rec)
        if end_ms is not None and end_ms > 0 and ts_ms > end_ms + 60_000:
            break
        if act in {"OPEN", "SETTLEMENT_OPEN", "FILL"}:
            if end_ms is not None and end_ms > 0 and ts_ms > end_ms:
                break
            active_trims = []
            continue
        if act in {"CLOSE", "SETTLEMENT_CLOSE", "CLOSE_SHORT"}:
            if end_ms is not None and end_ms > 0 and abs(ts_ms - end_ms) <= 120_000:
                break
            if open_ms > 0 and ts_ms > 0 and ts_ms < open_ms - 60_000:
                active_trims = []
                continue
            if end_ms is None:
                active_trims = []
                continue
            break
        if act in {"PARTIAL_CLOSE", "REBALANCE"}:
            p_net = _first_opt_f(rec.get("final_net_pnl_usd"), rec.get("net_pnl_usd"))
            is_trim = (act == "PARTIAL_CLOSE") or (p_net is not None)
            if not is_trim:
                continue
            if open_ms > 0 and ts_ms > 0 and ts_ms < open_ms - 60_000:
                continue
            p_exit_c = abs(_f(rec.get("cost_usd")))
            p_rt_c = abs(_f(rec.get("round_trip_cost_usd"), p_exit_c))
            p_fund = _f(rec.get("funding_pnl_usd"))
            p_basis_opt = _first_opt_f(rec.get("basis_pnl_usd"), rec.get("pair_pnl_usd"), rec.get("price_pnl_usd"))
            active_trims.append(
                {
                    "ts_ms": float(ts_ms),
                    "net_pnl": float(p_net or 0.0),
                    "funding_pnl": float(p_fund),
                    "basis_pnl": float(p_basis_opt) if p_basis_opt is not None else float((p_net or 0.0) + p_rt_c - p_fund),
                    "rt_cost": float(p_rt_c),
                }
            )
    return active_trims


def _apply_partial_trims_to_snapshots(
    snaps: list[dict[str, Any]],
    trims: list[dict[str, float]],
    *,
    matched_trade: dict[str, Any] | None = None,
    reconcile_exit: bool = True,
) -> list[dict[str, Any]]:
    """Fold cumulative realized partial trims into timeline snapshots so curves and terminal PnL match ``/api/v1/trades``."""
    out = [dict(s) for s in snaps if isinstance(s, dict)]
    if not out:
        return out
    if trims:
        for snap in out:
            if snap.get("partials_included") is True:
                continue
            ev_s = str(snap.get("event") or "").strip().lower()
            if ev_s in {"open", "partial_close"}:
                continue
            is_exit = ev_s.startswith("exit:")
            if is_exit and not reconcile_exit:
                continue
            s_ts = int(_f(snap.get("ts_ms"), 0.0))
            rel_trims = [t for t in trims if s_ts <= 0 or int(t["ts_ms"]) <= s_ts]
            if not rel_trims:
                continue
            add_net = sum(t["net_pnl"] for t in rel_trims)
            add_fund = sum(t["funding_pnl"] for t in rel_trims)
            add_fees = sum(t["rt_cost"] for t in rel_trims)
            snap["cum_funding_usd"] = round(_f(snap.get("cum_funding_usd")) + add_fund, 4)
            snap["cum_fees_usd"] = round(-(abs(_f(snap.get("cum_fees_usd"))) + add_fees), 4)
            snap["net_pnl_usd"] = round(_f(snap.get("net_pnl_usd")) + add_net, 4)
    if reconcile_exit and isinstance(matched_trade, dict) and matched_trade.get("net_pnl_usd") is not None:
        last_snap = out[-1]
        last_ev = str(last_snap.get("event") or "").strip().lower()
        if last_ev.startswith("exit:") or (str(matched_trade.get("status") or "").lower() == "open" and trims):
            tr_net = round(_f(matched_trade.get("net_pnl_usd")), 4)
            tr_fund = round(_f(matched_trade.get("funding_pnl_usd")), 4)
            tr_fees = round(-abs(_f(matched_trade.get("round_trip_cost_usd"))), 4)
            last_snap["net_pnl_usd"] = tr_net
            last_snap["cum_funding_usd"] = tr_fund
            last_snap["cum_fees_usd"] = tr_fees
    return out


def persist_closed_trade_timeline(
    state_dir: Path,
    *,
    trade_id: str,
    strategy_id: str,
    pair: str,
    snapshots: list[dict[str, Any]],
    max_trades: int = 200,
    partials_reconciled: bool = False,
    saved_at_ms: int | None = None,
) -> None:
    """Persist closed trade timeline ring buffer atomically into ``state_dir/trade_timelines.json``.

    ``saved_at_ms`` is the strategy tick that closed the trade, not the wall clock: replaying or
    retrying the same tick must write the same bytes. Without it the last snapshot's ``ts_ms``
    (the exit event) is used; the wall clock is only a last resort for snapshots without time.
    """
    if not trade_id or not snapshots:
        return
    if saved_at_ms is None:
        stamps = (int(_f(snap.get("ts_ms"))) for snap in reversed(snapshots) if isinstance(snap, dict))
        saved_at_ms = next((ts for ts in stamps if ts > 0), None) or int(datetime.now(tz=timezone.utc).timestamp() * 1000.0)
    path = state_dir / "trade_timelines.json"
    doc = _read_json(path) or {}
    trades_map = dict_or_empty(doc.get("trades"))
    trades_map = dict(trades_map)
    trades_map[str(trade_id)] = {
        "trade_id": str(trade_id),
        "strategy_id": canonical_strategy_id(strategy_id) or str(strategy_id),
        "pair": str(pair),
        "status": "closed",
        "saved_at_ms": int(saved_at_ms),
        **({"partials_reconciled": True} if partials_reconciled else {}),
        "snapshots": list(snapshots)[-168:],
    }
    if len(trades_map) > max_trades:
        ordered = sorted(
            trades_map.items(),
            key=lambda kv: int(_f((kv[1] or {}).get("saved_at_ms"))),
            reverse=True,
        )[:max_trades]
        trades_map = dict(ordered)
    out = {"trades": trades_map}
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(out, indent=2), encoding="utf-8")
    tmp.replace(path)


def finalize_closed_position_timeline(
    state_dir: Path,
    *,
    strategy_id: str,
    pair: str,
    pos: dict[str, Any],
    ts_ms: int,
    exit_reason: str,
    spot_1h_apr: float | None = None,
    ewma_24h_apr: float | None = None,
    fixed_yu_apr: float | None = None,
    cum_funding_usd: float = 0.0,
    cum_fees_usd: float = 0.0,
    net_pnl_usd: float = 0.0,
    qualifier: str | None = None,
) -> None:
    """Append exit event onto a position's timeline ring buffer and persist to ``trade_timelines.json``."""
    try:
        from hl_quant.portfolio.leg_marks import extract_leg_marks

        leg_marks = extract_leg_marks(pos) or {}
        append_trade_timeline_snapshot(
            pos,
            ts_ms=int(ts_ms),
            spot_1h_apr=spot_1h_apr,
            ewma_24h_apr=ewma_24h_apr,
            fixed_yu_apr=fixed_yu_apr,
            cum_funding_usd=cum_funding_usd,
            cum_fees_usd=cum_fees_usd,
            net_pnl_usd=net_pnl_usd,
            event=f"exit:{exit_reason or 'closed'}",
            px_long=leg_marks.get("px_long"),
            px_short=leg_marks.get("px_short"),
        )
        opened_ms = int(_f(pos.get("opened_ms") or pos.get("settle_hour_ms"), ts_ms))
        eff_qual = qualifier
        canon_s = canonical_strategy_id(strategy_id)
        if not eff_qual and canon_s == "boros_paper":
            eff_qual = _clean_str(pos.get("market_id"), default="") or None
        elif not eff_qual and canon_s == "micro_alpha_paper":
            eff_qual = (
                _clean_str(pos.get("sleeve"), default="")
                or ("settlement_00" if (pos.get("settlement_hour_ms") or pos.get("settle_hour_ms")) else "h2_bounce")
            )
        tid = make_trade_id(strategy_id, pair, opened_ms, fallback_ts_ms=ts_ms, qualifier=eff_qual)
        raw_snaps = list(pos.get("timeline_snapshots") or [])
        reconciled_flag = False
        # Reconcile prior realized PARTIAL_CLOSE trims for positions whose exit args cover only the remaining slice
        # (e.g. XSec sleeves, which do not maintain partial_realized_cost_usd on pos like stat_arb_paper does).
        pos_already_tracks_partials = (
            pos.get("partial_realized_cost_usd") is not None
            or pos.get("partial_realized_gross_pnl_usd") is not None
            or pos.get("partial_realized_pnl_usd") is not None
        )
        if pos_already_tracks_partials:
            reconciled_flag = True
        elif canon_s in _XSEC_STRATEGIES:
            trims = _load_lifecycle_partial_trims(
                state_dir / "trades.parquet",
                canon_s,
                pair,
                open_ms=opened_ms,
                end_ms=int(ts_ms),
            )
            if trims:
                raw_snaps = _apply_partial_trims_to_snapshots(raw_snaps, trims, reconcile_exit=True)
                reconciled_flag = True
        persist_closed_trade_timeline(
            state_dir,
            trade_id=tid,
            strategy_id=strategy_id,
            pair=pair,
            snapshots=raw_snaps,
            partials_reconciled=reconciled_flag,
            saved_at_ms=int(ts_ms),
        )
    except Exception:
        pass


def stamp_strategy_tick_artifacts(
    state: dict[str, Any],
    trade_rows: list[dict[str, Any]],
    *,
    cfg: Any = None,
    build_sha: str | None = None,
    ts_ms: int | None = None,
    tick_rows: list[dict[str, Any]] | None = None,
) -> None:
    """Stamp ``build_sha`` & ``config_hash`` onto strategy state, positions, ticks, and trades, log OPEN passes, and append hourly timelines."""
    from hl_quant.diagnostics.standards import compute_config_hash, current_build_sha
    from hl_quant.portfolio.leg_marks import extract_leg_marks

    sha = str(build_sha or current_build_sha()).strip() or "dev"
    cfg_h = compute_config_hash(cfg)
    state["build_sha"] = sha
    state["config_hash"] = cfg_h
    eff_ts = int(ts_ms if ts_ms and ts_ms > 0 else _f(state.get("last_tick_ms"), 0.0))
    for pos_key in ("positions", "settlement_positions"):
        p_map = state.get(pos_key)
        if isinstance(p_map, dict):
            for pos in p_map.values():
                if isinstance(pos, dict):
                    pos.setdefault("build_sha", sha)
                    pos.setdefault("config_hash", cfg_h)
                    if eff_ts > 0:
                        spot_apr = _opt_f(
                            pos.get("live_spot_spread_apr_pct")
                            or pos.get("live_funding_apr_pct")
                            or pos.get("last_floating_apr_pct")
                            or pos.get("live_spread_apr_pct")
                        )
                        ewma_apr = _opt_f(
                            pos.get("ewma_24h_apr_pct")
                            or pos.get("ewma_spread_apr_pct")
                            or pos.get("ewma_floating_apr_pct")
                            or pos.get("live_spread_apr_pct")
                        )
                        fixed_apr = _opt_f(pos.get("entry_fixed_apr_pct"))
                        if fixed_apr is None and pos.get("rate_mode") == "boros_fixed":
                            fixed_apr = _opt_f(pos.get("boros_locked_apr_pct"))
                        pos_open_ms = int(_f(pos.get("opened_ms") or pos.get("settle_hour_ms") or pos.get("entry_ms"), 0.0))
                        pos_hold_h = _opt_f(pos.get("hours_held"))
                        is_new_open = (
                            not pos.get("timeline_snapshots")
                            and (
                                (pos_open_ms > 0 and abs(eff_ts - pos_open_ms) <= 120_000)
                                or (pos_open_ms <= 0 and (pos_hold_h is None or pos_hold_h <= 0.05))
                            )
                        )
                        leg_marks = extract_leg_marks(pos) or {}
                        part_fund = _f(pos.get("partial_realized_funding_usd"))
                        part_cost = abs(
                            _f(
                                pos.get("partial_realized_cost_usd"),
                                _f(pos.get("partial_realized_fees_usd")),
                            )
                        )
                        if pos.get("partial_realized_pnl_usd") is not None:
                            part_net = _f(pos.get("partial_realized_pnl_usd"))
                        elif pos.get("partial_realized_gross_pnl_usd") is not None:
                            part_net = _f(pos.get("partial_realized_gross_pnl_usd")) - part_cost
                        else:
                            part_net = 0.0
                        has_pos_partials = (
                            abs(part_net) > 1e-9 or abs(part_fund) > 1e-9 or part_cost > 1e-9
                        )
                        append_trade_timeline_snapshot(
                            pos,
                            ts_ms=eff_ts,
                            spot_1h_apr=spot_apr,
                            ewma_24h_apr=ewma_apr,
                            fixed_yu_apr=fixed_apr,
                            cum_funding_usd=_f(pos.get("cum_funding_usd")) + part_fund,
                            cum_fees_usd=abs(_f(pos.get("cum_cost_usd"))) + part_cost,
                            net_pnl_usd=_f(pos.get("net_pnl_usd")) + part_net,
                            event="open" if is_new_open else None,
                            px_long=leg_marks.get("px_long"),
                            px_short=leg_marks.get("px_short"),
                        )
                        if has_pos_partials and isinstance(pos.get("timeline_snapshots"), list) and pos["timeline_snapshots"]:
                            pos["timeline_snapshots"][-1]["partials_included"] = True
    for row in trade_rows:
        if not isinstance(row, dict):
            continue
        row["build_sha"] = sha
        row["config_hash"] = cfg_h
        act = str(row.get("action") or "").upper()
        if act in {"OPEN", "SETTLEMENT_OPEN", "FILL"}:
            ev_ts = int(ts_ms if ts_ms and ts_ms > 0 else _row_ts_ms(row))
            sym = _clean_str(
                row.get("pair"),
                row.get("base_symbol"),
                row.get("symbol"),
                row.get("coin"),
                row.get("market_id"),
                default="",
            )
            ven = _clean_str(row.get("cex_venue"), row.get("other_dex"), row.get("sleeve"), default="")
            apr = _f(
                row.get("spread_apr_pct")
                or row.get("entry_spread_apr_pct")
                or row.get("entry_fixed_apr_pct")
                or row.get("funding_apr_pct")
            )
            record_gate_pass(state, ts_ms=ev_ts, symbol=sym, venue=ven, apr_pct=apr)
    for tick_row in tick_rows or ():
        if isinstance(tick_row, dict):
            tick_row["build_sha"] = sha
            tick_row["config_hash"] = cfg_h


def update_position_excursion(pos: dict[str, Any], *, notional_usd: float, pnl_usd: float) -> None:
    """Track running MAE and MFE in bps on an open paper position."""
    if notional_usd <= 0.0:
        return
    ret_bps = (pnl_usd / notional_usd) * 1e4
    prev_mae = _opt_f(pos.get("mae_bps"))
    prev_mfe = _opt_f(pos.get("mfe_bps"))
    pos["mae_bps"] = round(min(prev_mae, ret_bps) if prev_mae is not None else min(0.0, ret_bps), 2)
    pos["mfe_bps"] = round(max(prev_mfe, ret_bps) if prev_mfe is not None else max(0.0, ret_bps), 2)
