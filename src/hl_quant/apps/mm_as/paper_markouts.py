"""Realized 60s markouts of paper fills and the shadow model challengers."""

from __future__ import annotations

from bisect import bisect_left
import json
import logging
import math
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import httpx

from hl_quant.common.io import dict_or_empty
from hl_quant.log_safety import safe_exc_summary

logger = logging.getLogger(__name__)


def _extract_price_points_from_records(records: Sequence[Any]) -> list[tuple[int, float]]:
    """Normalize ``(ts_ms, px)`` tuples, trade dicts, or 1m candle dicts into sorted ``(ts_ms, px)`` points."""
    pts: list[tuple[int, float]] = []
    for item in records:
        if isinstance(item, (tuple, list)) and len(item) >= 2:
            try:
                ts_v = int(item[0])
                px_v = float(item[1])
            except (TypeError, ValueError):
                continue
        elif isinstance(item, Mapping):
            # Candle dict: {"t": open_ms, "T": close_ms, "c": close_px}
            if "c" in item and ("T" in item or "t" in item):
                try:
                    raw_t = item.get("T")
                    ts_v = int(raw_t) if raw_t is not None else (int(item["t"]) + 60_000)
                    px_v = float(item["c"])
                except (TypeError, ValueError):
                    continue
            # Trade or price point dict: {"time": ts_ms, "px": px} or {"ts_ms": ..., "mid_px": ...}
            elif ("px" in item or "mid_px" in item or "price" in item) and (
                "time" in item or "ts_ms" in item or "ts" in item
            ):
                try:
                    raw_ts = item.get("time")
                    if raw_ts is None:
                        raw_ts = item.get("ts_ms")
                    if raw_ts is None:
                        raw_ts = item.get("ts")
                    raw_px = item.get("px")
                    if raw_px is None:
                        raw_px = item.get("mid_px")
                    if raw_px is None:
                        raw_px = item.get("price")
                    ts_v = int(raw_ts)  # type: ignore[arg-type]
                    px_v = float(raw_px)  # type: ignore[arg-type]
                except (TypeError, ValueError):
                    continue
            else:
                continue
        else:
            continue
        if ts_v > 0 and math.isfinite(px_v) and px_v > 0.0:
            pts.append((ts_v, px_v))
    pts.sort(key=lambda pair: pair[0])
    return pts


def _make_historical_price_lookup_from_points(
    points: Sequence[tuple[int, float]],
    *,
    max_forward_slack_ms: int = 120_000,
) -> Callable[[int], float | None] | None:
    """Return a strictly causal lookup finding earliest price in ``[target_ts, target_ts + max_forward_slack_ms]``."""
    clean = sorted((int(ts), float(px)) for ts, px in points if int(ts) > 0 and math.isfinite(float(px)) and float(px) > 0.0)
    if not clean:
        return None
    ts_list = [p[0] for p in clean]
    px_list = [p[1] for p in clean]
    slack = max(0, int(max_forward_slack_ms))

    def _lookup(target_ts_ms: int) -> float | None:
        idx = bisect_left(ts_list, int(target_ts_ms))
        if idx < len(ts_list) and ts_list[idx] <= int(target_ts_ms) + slack:
            return px_list[idx]
        return None

    return _lookup


def _build_historical_60s_price_lookup(
    prev_s: Mapping[str, Any],
    *,
    coin: str,
    now_ms: int,
    data_root: Path | None,
    http_client: httpx.Client | None,
    info_url: str,
    explicit_history: Sequence[Any] | None = None,
    bus_trades_cache: dict[str, list[tuple[int, float]]] | None = None,
    horizon_ms: int = 60_000,
    max_age_ms: int = 75_000,
    max_historical_age_ms: int = 3_600_000,
    max_forward_slack_ms: int = 120_000,
) -> Callable[[int], float | None] | None:
    """Build a ``target_ts_ms -> px`` lookup for aged pending fills (> ``max_age_ms``) from local bus or 1m candles."""
    raw_pending = prev_s.get("pending_60s_markouts")
    if not isinstance(raw_pending, list) or not raw_pending:
        return None

    aged_targets: list[int] = []
    for item in raw_pending:
        if not isinstance(item, Mapping):
            continue
        try:
            f_ts = int(item.get("ts_ms") or 0)
        except (TypeError, ValueError):
            continue
        if f_ts <= 0:
            continue
        age_ms = int(now_ms) - f_ts
        if max_age_ms < age_ms <= max_historical_age_ms:
            aged_targets.append(f_ts + int(horizon_ms))
    if not aged_targets:
        return None

    pts: list[tuple[int, float]] = []
    if explicit_history:
        pts.extend(_extract_price_points_from_records(explicit_history))

    # Check local MarketDataBus snapshot.json recent_trades_by_coin (zero network overhead)
    if data_root is not None:
        cached_pts: list[tuple[int, float]] | None = None
        if bus_trades_cache is not None and coin in bus_trades_cache:
            cached_pts = bus_trades_cache[coin]
        elif bus_trades_cache is None or "__loaded__" not in bus_trades_cache:
            snap_path = Path(data_root) / "hl_market_data_bus" / "snapshot.json"
            if snap_path.is_file():
                try:
                    snap_doc = json.loads(snap_path.read_text(encoding="utf-8"))
                    trades_map = snap_doc.get("recent_trades_by_coin") if isinstance(snap_doc, dict) else None
                    if isinstance(trades_map, dict):
                        if bus_trades_cache is not None:
                            for c_k, tr_list in trades_map.items():
                                if isinstance(tr_list, list):
                                    bus_trades_cache[str(c_k)] = _extract_price_points_from_records(tr_list)
                        elif isinstance(trades_map.get(coin), list):
                            cached_pts = _extract_price_points_from_records(trades_map[coin])
                except (OSError, ValueError, TypeError, AttributeError) as exc:
                    logger.warning("mm_bus_snapshot_trades_read_failed path=%s: %s", snap_path, safe_exc_summary(exc))
            if bus_trades_cache is not None:
                bus_trades_cache["__loaded__"] = []
                cached_pts = bus_trades_cache.get(coin)
        if cached_pts:
            pts.extend(cached_pts)

    lookup = _make_historical_price_lookup_from_points(pts, max_forward_slack_ms=max_forward_slack_ms)
    missing_targets = [t for t in aged_targets if lookup is None or lookup(t) is None]

    # Fetch 1m candles from Hyperliquid /info only for targets not yet covered by local data
    if missing_targets and http_client is not None:
        start_ms = max(0, min(missing_targets) - 60_000)
        end_ms = min(int(now_ms), max(missing_targets) + max(180_000, int(max_forward_slack_ms) + 60_000))
        if end_ms > start_ms:
            try:
                resp = http_client.post(
                    info_url,
                    json={
                        "type": "candleSnapshot",
                        "req": {
                            "coin": coin,
                            "interval": "1m",
                            "startTime": start_ms,
                            "endTime": end_ms,
                        },
                    },
                )
                if resp.status_code == 200:
                    candles = resp.json()
                    if isinstance(candles, list) and candles:
                        pts.extend(_extract_price_points_from_records(candles))
                        lookup = _make_historical_price_lookup_from_points(
                            pts, max_forward_slack_ms=max_forward_slack_ms
                        )
            except (httpx.HTTPError, ValueError, TypeError) as exc:
                logger.warning("mm_candle_snapshot_fetch_failed coin=%s: %s", coin, safe_exc_summary(exc))

    return lookup


# How the fills behind the realized 60s markout were priced; rows with another mark start over. Without a mark: at
# the quote of the previous run, up to 15 minutes old. ``live_quote_v2``: after the adverse move that caused the fill.
MARKOUT_60S_BASIS = "live_quote_v3"


def _restart_incomparable_60s_markouts(summaries: Mapping[str, Any], *, now_ms: int) -> None:
    """Start the realized 60s markout over for rows measured on another basis (telemetry only, no P&L).

    The old aggregate cannot be corrected (the individual fills are gone) nor mixed with the new one. It is kept
    in ``realized_60s_superseded`` (one set aside before it, under ``earlier``); until new fills mature the row
    shows the synthetic estimate.
    """
    for row in summaries.values():
        if not isinstance(row, dict) or row.get("markout_60s_basis") == MARKOUT_60S_BASIS:
            continue
        if int(row.get("realized_60s_fills_count") or 0) > 0:
            earlier = row.get("realized_60s_superseded")
            after_the_move = row.get("markout_60s_basis") == "live_quote_v2"
            row["realized_60s_superseded"] = {
                "reason": f"fills priced {'after the adverse move that caused them' if after_the_move else 'at the quote of the previous run'}",
                "vw_markout_60s_bps": row.get("realized_vw_markout_60s_bps"),
                "fills_count": row.get("realized_60s_fills_count"),
                "fill_notional_usd": row.get("realized_60s_fill_notional_usd"),
                "superseded_at_ms": int(now_ms),
                **({"earlier": earlier} if earlier else {}),
            }
            row["vw_markout_60s_bps"] = row.get("synthetic_vw_markout_60s_bps")
            row["markout_60s_source"] = "synthetic_sqrt_fallback"
            row["realized_vw_markout_60s_bps"] = None
            row["realized_60s_fills_count"] = 0
            row["realized_60s_fill_notional_usd"] = 0.0
        row["pending_60s_markouts"] = []
        row["markout_60s_basis"] = MARKOUT_60S_BASIS


def _resolve_and_record_pending_60s_markouts(
    prev_s: dict[str, Any],
    *,
    now_ms: int,
    mid_px: float,
    new_fills: list[tuple[str, float, float, float, int]],
    synthetic_vw_60s_bps: float,
    horizon_ms: int = 60_000,
    max_age_ms: int = 75_000,
    max_pending: int = 200,
    historical_price_lookup: Callable[[int], float | None] | None = None,
    max_historical_age_ms: int = 3_600_000,
    total_fills_count: int | None = None,
) -> dict[str, Any]:
    """Resolve matured real ``+60s`` post-fill markouts against live ``mid_px`` or historical ``+60s`` prices.

    Aggregates pending fills into exact 1-second ``(bucket_sec, side)`` harmonic-mean buckets so
    high-frequency WebSocket bursts (>1 fill/s) NEVER evict older fills before they mature at ``+60s``,
    while keeping state strictly bounded (<= ``2 * (max_age_ms/1000 + 2)`` buckets). Enforces a bounded
    ``[horizon_ms, max_age_ms]`` live tolerance window (default ``60s..75s``); for sparse cron ticks
    (e.g. 15m cadence where ``age_ms > max_age_ms``), resolves strictly via ``historical_price_lookup``
    at ``fill_ts + horizon_ms`` (never substituting ``now``'s stale ``mid_px``!) and expires truly stale
    unresolvable fills cleanly.
    """
    real_vol = max(0.0, float(prev_s.get("realized_60s_fill_notional_usd") or 0.0))
    real_cnt = max(0, int(prev_s.get("realized_60s_fills_count") or 0))
    real_vw = float(prev_s.get("realized_vw_markout_60s_bps") or 0.0) if real_cnt > 0 else 0.0
    raw_pending = prev_s.get("pending_60s_markouts")
    # Exact 1-second (bucket_sec, side) aggregation: harmonic-mean fill_px makes mid_px/fill_px linear!
    buckets: dict[tuple[int, str], dict[str, Any]] = {}

    def _add_bucket(ts_v: int, side_v: str, px_v: float, ntl_v: float, fee_v: float, cnt_v: int) -> None:
        key = (int(ts_v) // 1_000, side_v)
        cur = buckets.get(key)
        if cur is None:
            buckets[key] = {
                "ts_ms": int(ts_v),
                "side": side_v,
                "notional_usd": float(ntl_v),
                "inv_px_sum": float(ntl_v) / float(px_v),
                "fee_ntl_sum": float(fee_v) * float(ntl_v),
                "count": int(cnt_v),
            }
        else:
            cur["ts_ms"] = min(int(cur["ts_ms"]), int(ts_v))
            cur["notional_usd"] += float(ntl_v)
            cur["inv_px_sum"] += float(ntl_v) / float(px_v)
            cur["fee_ntl_sum"] += float(fee_v) * float(ntl_v)
            cur["count"] += int(cnt_v)

    if isinstance(raw_pending, list):
        for item in raw_pending:
            if not isinstance(item, dict):
                continue
            try:
                f_ts = int(item.get("ts_ms") or 0)
                f_px = float(item.get("fill_px") or 0.0)
                f_ntl = float(item.get("notional_usd") or 0.0)
                f_fee = float(item.get("fee_bps") or 0.0)
                f_cnt = max(1, int(item.get("count") or 1))
                f_side = str(item.get("side") or "")
            except (TypeError, ValueError):
                continue
            if f_ts <= 0 or f_px <= 0.0 or f_ntl <= 0.0 or f_side not in {"bid", "ask"}:
                continue
            age_ms = now_ms - f_ts
            if age_ms < 0:
                continue
            if age_ms > max_age_ms:
                if historical_price_lookup is None or age_ms > max_historical_age_ms:
                    continue
                eval_px = historical_price_lookup(f_ts + horizon_ms)
                if eval_px is None or not (math.isfinite(eval_px) and eval_px > 0.0):
                    continue
                side_sgn = 1.0 if f_side == "bid" else -1.0
                mk_real = side_sgn * ((eval_px - f_px) / f_px) * 1e4 - f_fee
                if math.isfinite(mk_real):
                    new_vol = real_vol + f_ntl
                    real_vw = ((real_vw * real_vol) + (mk_real * f_ntl)) / max(new_vol, 1e-9)
                    real_vol = new_vol
                    real_cnt += f_cnt
            elif age_ms >= horizon_ms and mid_px > 0.0 and math.isfinite(mid_px):
                side_sgn = 1.0 if f_side == "bid" else -1.0
                mk_real = side_sgn * ((mid_px - f_px) / f_px) * 1e4 - f_fee
                if math.isfinite(mk_real):
                    new_vol = real_vol + f_ntl
                    real_vw = ((real_vw * real_vol) + (mk_real * f_ntl)) / max(new_vol, 1e-9)
                    real_vol = new_vol
                    real_cnt += f_cnt
            else:
                _add_bucket(f_ts, f_side, f_px, f_ntl, f_fee, f_cnt)

    for f_side, f_px, f_ntl, f_fee, f_cnt in new_fills:
        if f_side in {"bid", "ask"} and f_px > 0.0 and f_ntl > 0.0 and f_cnt > 0 and math.isfinite(f_px) and math.isfinite(f_ntl):
            _add_bucket(int(now_ms), f_side, float(f_px), float(f_ntl), float(f_fee), int(f_cnt))

    still_pending: list[dict[str, Any]] = []
    for _, b in sorted(buckets.items(), key=lambda kv: (kv[1]["ts_ms"], kv[0][1])):
        b_ntl = float(b["notional_usd"])
        b_inv = float(b["inv_px_sum"])
        if b_ntl <= 0.0 or b_inv <= 0.0:
            continue
        still_pending.append(
            {
                "ts_ms": int(b["ts_ms"]),
                "side": str(b["side"]),
                "fill_px": round(b_ntl / b_inv, 6),
                "notional_usd": round(b_ntl, 4),
                "fee_bps": round(float(b["fee_ntl_sum"]) / b_ntl, 4),
                "count": int(b["count"]),
            }
        )
    if len(still_pending) > max_pending:
        # Retain the oldest maturing buckets first so pending fills always reach their +60s deadline.
        still_pending = still_pending[:max_pending]

    if real_cnt > 0:
        eff_60s = round(real_vw, 3)
        synth_out = round(float(synthetic_vw_60s_bps), 3)
        source = "realized_60s"
    elif total_fills_count is not None and int(total_fills_count) == 0:
        eff_60s = 0.0
        synth_out = 0.0
        source = "no_fills"
    else:
        eff_60s = round(float(synthetic_vw_60s_bps), 3)
        synth_out = round(float(synthetic_vw_60s_bps), 3)
        source = "synthetic_sqrt_fallback"

    return {
        "vw_markout_60s_bps": eff_60s,
        "realized_vw_markout_60s_bps": round(real_vw, 3) if real_cnt > 0 else None,
        "synthetic_vw_markout_60s_bps": synth_out,
        "realized_60s_fills_count": real_cnt,
        "realized_60s_fill_notional_usd": round(real_vol, 4),
        "markout_60s_source": source,
        "markout_60s_basis": MARKOUT_60S_BASIS,
        "pending_60s_markouts": still_pending,
        **({"realized_60s_superseded": old} if (old := prev_s.get("realized_60s_superseded")) else {}),
    }


def _update_model_challengers(
    prev_s: dict[str, Any],
    *,
    mid_px: float,
    microprice_px: float,
    tkan_tilt_bps: float,
    half_sp_bps: float,
    eff_maker_fee: float,
    move_bps: float,
    adverse_cost_bps: float,
    order_usd: float,
    non_adverse_fills_delta: int,
    active_quoting: bool,
    had_resting_quote: bool | None = None,
    quote_replaced: bool = True,
) -> dict[str, dict[str, Any]]:
    """Track lightweight O(1) causal champion/challenger net-PnL for zero-ML vs linear-microprice vs T-KAN.

    Persists each challenger's resting limit prices (``resting_bid_px``, ``resting_ask_px``) from quote
    placement until replacement/fill/cancel so cumulative multi-tick drifts inside a WS deadband are
    evaluated accurately. Evaluates resting fills BEFORE installing or pausing the next quote, uses
    exact fill-to-current-mid sweep markout without double-crediting the spread, and accounts for
    explicit ``non_adverse_fills_delta`` net of bounded ``adverse_cost_bps``.
    """
    prev_ch = dict_or_empty(prev_s.get("model_challengers"))
    linear_tilt = (
        max(-15.0, min(15.0, ((microprice_px - mid_px) / mid_px) * 1e4))
        if (mid_px > 0.0 and microprice_px > 0.0 and math.isfinite(mid_px) and math.isfinite(microprice_px))
        else 0.0
    )
    tkan_tilt_c = max(-15.0, min(15.0, float(tkan_tilt_bps))) if math.isfinite(float(tkan_tilt_bps)) else 0.0
    cur_half_sp = float(half_sp_bps) if math.isfinite(float(half_sp_bps)) and float(half_sp_bps) > 0.0 else 0.0
    bounded_non_adv_cost = (
        max(0.0, min(50.0, float(adverse_cost_bps))) if math.isfinite(float(adverse_cost_bps)) else 0.0
    )
    variants = (
        ("zero_ml", 0.0),
        ("linear_microprice", linear_tilt),
        ("tkan", linear_tilt + tkan_tilt_c),
    )
    out: dict[str, dict[str, Any]] = {}
    for name, cur_tilt in variants:
        cur = dict(prev_ch.get(name) or {}) if isinstance(prev_ch.get(name), dict) else {}
        p_fills = max(0, int(cur.get("fills") or 0))
        p_pnl = float(cur.get("net_pnl_usd") or 0.0)
        p_mk = float(cur.get("avg_markout_bps") or 0.0)
        prev_tilt = 0.0 if name == "zero_ml" else float(cur.get("last_tilt_bps") or 0.0)
        prev_half_sp = float(cur.get("last_half_sp_bps") or cur_half_sp)
        eval_half_sp = prev_half_sp if (math.isfinite(prev_half_sp) and prev_half_sp > 0.0) else cur_half_sp
        r_bid_raw = cur.get("resting_bid_px")
        r_ask_raw = cur.get("resting_ask_px")
        r_bid = float(r_bid_raw) if isinstance(r_bid_raw, (int, float)) and math.isfinite(float(r_bid_raw)) and float(r_bid_raw) > 0.0 else None
        r_ask = float(r_ask_raw) if isinstance(r_ask_raw, (int, float)) and math.isfinite(float(r_ask_raw)) and float(r_ask_raw) > 0.0 else None
        had_quote = (
            bool(had_resting_quote)
            if had_resting_quote is not None
            else bool(cur.get("was_quoting", False))
        )
        v_fills_d = 0
        v_mk = 0.0
        challenger_crossed = False
        if had_quote and order_usd > 0.0 and mid_px > 0.0 and math.isfinite(mid_px):
            if r_bid is not None and mid_px <= r_bid + 1e-12:
                v_fills_d = 1
                raw_mk = ((mid_px - r_bid) / r_bid) * 1e4
                v_mk = max(-50.0, min(0.0, raw_mk)) - eff_maker_fee
                challenger_crossed = True
            elif r_ask is not None and mid_px >= r_ask - 1e-12:
                v_fills_d = 1
                raw_mk = ((r_ask - mid_px) / r_ask) * 1e4
                v_mk = max(-50.0, min(0.0, raw_mk)) - eff_maker_fee
                challenger_crossed = True
            elif r_bid is None and r_ask is None and eval_half_sp > 0.0:
                # Legacy state fallback when resting limit prices were not yet stored.
                bid_dist = max(0.25, eval_half_sp - prev_tilt)
                ask_dist = max(0.25, eval_half_sp + prev_tilt)
                if move_bps < -1e-9 and abs(move_bps) >= bid_dist:
                    v_fills_d = 1
                    v_mk = -min(50.0, max(abs(move_bps) - bid_dist, 0.0)) - eff_maker_fee
                    challenger_crossed = True
                elif move_bps > 1e-9 and abs(move_bps) >= ask_dist:
                    v_fills_d = 1
                    v_mk = -min(50.0, max(abs(move_bps) - ask_dist, 0.0)) - eff_maker_fee
                    challenger_crossed = True
            if not challenger_crossed and non_adverse_fills_delta > 0 and eval_half_sp > 0.0:
                v_fills_d = int(non_adverse_fills_delta)
                v_mk = eval_half_sp - eff_maker_fee - bounded_non_adv_cost

        n_fills = p_fills + v_fills_d
        pnl_d = (order_usd * v_fills_d * (v_mk / 1e4)) if v_fills_d > 0 else 0.0
        avg_mk = ((p_mk * p_fills) + (v_mk * v_fills_d)) / n_fills if (v_fills_d > 0 and n_fills > 0) else p_mk

        # Update resting quote for next observation: keep resting limits untouched while inside deadband.
        if active_quoting and mid_px > 0.0 and math.isfinite(mid_px) and cur_half_sp > 0.0:
            if quote_replaced or challenger_crossed or (r_bid is None and r_ask is None):
                n_bid_dist = max(0.25, cur_half_sp - cur_tilt)
                n_ask_dist = max(0.25, cur_half_sp + cur_tilt)
                next_bid_px: float | None = round(mid_px * (1.0 - n_bid_dist / 1e4), 6)
                next_ask_px: float | None = round(mid_px * (1.0 + n_ask_dist / 1e4), 6)
                next_tilt = round(cur_tilt, 4)
                next_half_sp = round(cur_half_sp, 4)
            else:
                next_bid_px = r_bid
                next_ask_px = r_ask
                next_tilt = round(prev_tilt, 4)
                next_half_sp = round(eval_half_sp, 4)
        else:
            next_bid_px = None
            next_ask_px = None
            next_tilt = round(cur_tilt, 4)
            next_half_sp = round(cur_half_sp, 4)

        out[name] = {
            "fills": n_fills,
            "net_pnl_usd": round(p_pnl + pnl_d, 4),
            "avg_markout_bps": round(avg_mk, 3),
            "last_tilt_bps": next_tilt,
            "last_half_sp_bps": next_half_sp,
            "resting_bid_px": next_bid_px,
            "resting_ask_px": next_ask_px,
            "was_quoting": bool(active_quoting),
        }
    return out
