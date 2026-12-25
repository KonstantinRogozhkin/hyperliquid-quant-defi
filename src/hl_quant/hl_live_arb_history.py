"""Historical price basis & funding carry assembly for Live Cross-Exchange Arbitrage rows.

Reuses public, read-only market-data endpoints (hourly candles from ``hl_position_spread`` and
realized funding history from ``hl_scanner_pair_history`` / ``hl_cex_dex_paper``) with bounded
in-process caching. Never signs, trades, or touches credentials.
"""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import math
import statistics
import threading
import time
from typing import Any
from urllib.parse import quote

import httpx
from hl_quant.common.http import make_client

from hl_quant import cross_dex_scanner as cds
from hl_quant import hl_cex_dex_paper as cex_paper
from hl_quant.hl_position_spread import (
    HOUR_MS,
    HTTP_TIMEOUT_S,
    SUPPORTED_CANDLE_VENUES,
    _hour,
    _rescale_to_reference,
    fetch_hourly_closes,
)
from hl_quant.hl_scanner_pair_history import (
    HOURS_PER_YEAR,
    LOOKBACK_MS,
    fetch_hourly_funding as fetch_hl_hourly_funding,
)

FUNDING_CACHE_TTL_S = 300.0
FUNDING_CACHE_MAX = 256
ASTER_FUNDING_HISTORY_URL = "https://fapi.asterdex.com/fapi/v1/fundingRate"
DYDX_FUNDING_HISTORY_URL = "https://indexer.dydx.trade/v4/historicalFunding"

_CEX_FUNDING_VENUES = frozenset(
    {
        "binance",
        "bybit",
        "okx",
        "gate",
        "bitget",
        "mexc",
        "kraken_futures",
        "deribit_usdc",
        "phemex",
    }
)
_HOURLY_RATE_VENUES = frozenset({"kraken_futures", "deribit_usdc", "dydx"})
SUPPORTED_FUNDING_VENUES = frozenset({"hl", "hyperliquid", "aster", "dydx"} | _CEX_FUNDING_VENUES)

FetchCloses = Callable[[str, str, int, int], dict[int, float]]
FetchVenueFunding = Callable[[str, str, int, int, float | None], dict[int, float]]

_funding_lock = threading.Lock()
_funding_cache: dict[tuple[str, str, int], tuple[float, dict[int, float]]] = {}


def _f(v: Any) -> float | None:
    try:
        out = float(v)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def clear_venue_funding_cache() -> None:
    with _funding_lock:
        _funding_cache.clear()


def _fetch_aster_funding_events(
    client: httpx.Client,
    raw_symbol: str,
    start_ms: int,
    end_ms: int,
) -> list[tuple[int, float]] | None:
    try:
        resp = client.get(
            ASTER_FUNDING_HISTORY_URL,
            params={"symbol": raw_symbol, "startTime": int(start_ms), "endTime": int(end_ms), "limit": 500},
        )
        if resp.status_code != 200 or not isinstance(resp.json(), list):
            return None
        out: list[tuple[int, float]] = []
        for item in resp.json():
            if not isinstance(item, dict):
                continue
            t_val = _f(item.get("fundingTime"))
            r_val = _f(item.get("fundingRate"))
            if t_val is not None and r_val is not None and start_ms <= int(t_val) <= end_ms + HOUR_MS:
                out.append((int(t_val), r_val))
        out.sort(key=lambda kv: kv[0])
        return out or None
    except Exception:
        return None


def _fetch_dydx_funding_events(
    client: httpx.Client,
    raw_symbol: str,
    start_ms: int,
    end_ms: int,
) -> list[tuple[int, float]] | None:
    try:
        resp = client.get(f"{DYDX_FUNDING_HISTORY_URL}/{quote(raw_symbol, safe='')}", params={"limit": 200})
        if resp.status_code != 200 or not isinstance(resp.json(), dict):
            return None
        rows = resp.json().get("historicalFunding")
        if not isinstance(rows, list):
            return None
        out: list[tuple[int, float]] = []
        for item in rows:
            if not isinstance(item, dict):
                continue
            ts_raw = str(item.get("effectiveAt") or "").strip()
            r_val = _f(item.get("rate"))
            if not ts_raw or r_val is None:
                continue
            try:
                t_ms = int(datetime.fromisoformat(ts_raw.replace("Z", "+00:00")).timestamp() * 1000)
            except ValueError:
                continue
            if start_ms <= t_ms <= end_ms + HOUR_MS:
                out.append((t_ms, r_val))
        out.sort(key=lambda kv: kv[0])
        return out or None
    except Exception:
        return None


def _expand_events_to_hourly_rates(
    events: list[tuple[int, float]],
    *,
    start_ms: int,
    end_ms: int,
    is_hourly_rate: bool,
    interval_h_hint: float | None,
) -> dict[int, float]:
    """Convert discrete venue funding settlement coupons into an hourly-rate map ``{hour_ms: rate_per_h}``.

    Computes each coupon's settlement cadence individually from ``(t_i - t_{i-1})`` (clamped to
    ``[1, 24]`` hours, with outage gaps ``> 24h`` inferred from immediate neighbor cadence or
    ``interval_h_hint``) so mid-window cadence switches (e.g. ``1h <-> 4h <-> 8h``) never
    divide a multi-hour coupon by ``1h`` or leave uncovered hours.
    """
    if not events:
        return {}
    sorted_events = sorted(events, key=lambda kv: kv[0])
    # Round near-boundary settlement timestamps (e.g. :59:59.999) to their nearest hour and
    # deduplicate same-hour rows (keeping the latest event) so duplicate API rows never yield 0h gaps.
    dedup_by_hour: dict[int, float] = {}
    for t_ms, coupon_rate in sorted_events:
        settle_h = int(round(t_ms / HOUR_MS)) * HOUR_MS
        dedup_by_hour[settle_h] = float(coupon_rate)
    dedup_events = sorted(dedup_by_hour.items(), key=lambda kv: kv[0])
    n_ev = len(dedup_events)

    hint_h = (
        max(1, min(24, int(round(interval_h_hint))))
        if (interval_h_hint is not None and math.isfinite(interval_h_hint) and interval_h_hint >= 1.0)
        else None
    )

    gaps_h: list[float] = [0.0] * n_ev
    valid_all_gaps: list[float] = []
    for idx in range(1, n_ev):
        dt_h = (dedup_events[idx][0] - dedup_events[idx - 1][0]) / HOUR_MS
        gaps_h[idx] = dt_h
        if 0.5 <= dt_h <= 24.5:
            valid_all_gaps.append(dt_h)

    fallback_h = (
        hint_h
        if hint_h is not None
        else (max(1, min(24, int(round(statistics.median(valid_all_gaps))))) if valid_all_gaps else 8)
    )

    def _infer_event_coupon_h(idx: int) -> int:
        if is_hourly_rate:
            return 1
        if idx == 0:
            first_neighbors = [gaps_h[j] for j in range(1, min(n_ev, 4)) if 0.5 <= gaps_h[j] <= 24.5]
            if first_neighbors:
                return max(1, min(24, int(round(statistics.median(first_neighbors)))))
            return fallback_h
        dt_h = gaps_h[idx]
        if 0.5 <= dt_h <= 24.5:
            return max(1, min(24, int(round(dt_h))))
        # Outlier gap (> 24h outage): infer from immediate post-outage or pre-outage neighbors
        post_neighbors = [gaps_h[j] for j in range(idx + 1, min(n_ev, idx + 4)) if 0.5 <= gaps_h[j] <= 24.5]
        if post_neighbors:
            return max(1, min(24, int(round(statistics.median(post_neighbors)))))
        pre_neighbors = [gaps_h[j] for j in range(max(1, idx - 3), idx) if 0.5 <= gaps_h[j] <= 24.5]
        if pre_neighbors:
            return max(1, min(24, int(round(statistics.median(pre_neighbors)))))
        return fallback_h

    floor_ms = _hour(start_ms)
    ceil_ms = _hour(end_ms)
    out: dict[int, float] = {}
    last_settle_h = dedup_events[-1][0]
    last_coupon = dedup_events[-1][1]
    last_coupon_h = 1

    for idx, (settle_h, coupon_rate) in enumerate(dedup_events):
        ev_coupon_h = _infer_event_coupon_h(idx)
        last_coupon_h = ev_coupon_h
        hourly_rate = float(coupon_rate) / float(ev_coupon_h)
        for step in range(ev_coupon_h):
            bucket = settle_h - step * HOUR_MS
            if floor_ms <= bucket <= ceil_ms:
                out[bucket] = hourly_rate

    # Forward-fill the most recent settled coupon up to one settlement cycle so the current
    # open interval before the next settlement renders continuously up to now.
    last_hourly = float(last_coupon) / float(last_coupon_h)
    for step in range(1, last_coupon_h + 1):
        bucket = last_settle_h + step * HOUR_MS
        if bucket > ceil_ms:
            break
        if bucket >= floor_ms and bucket not in out:
            out[bucket] = last_hourly
    return out


def fetch_venue_hourly_funding(
    venue: str,
    raw_symbol: str,
    start_ms: int,
    end_ms: int,
    interval_h_hint: float | None = None,
) -> dict[int, float]:
    """Fetch realized hourly-equivalent funding rate (fraction/hour) for a venue market, cached in-process."""
    v_low = str(venue or "").strip().lower()
    if not raw_symbol or v_low not in SUPPORTED_FUNDING_VENUES:
        return {}
    if v_low in ("hl", "hyperliquid"):
        return fetch_hl_hourly_funding(raw_symbol, start_ms, end_ms)

    key = (v_low, raw_symbol, _hour(start_ms))
    now_s = time.monotonic()
    with _funding_lock:
        hit = _funding_cache.get(key)
        if hit is not None and hit[0] > now_s:
            return dict(hit[1])

    events: list[tuple[int, float]] | None = None
    with make_client(timeout=HTTP_TIMEOUT_S, retries=2) as client:
        if v_low in _CEX_FUNDING_VENUES:
            events = cex_paper._fetch_cex_settled_funding_events(
                client,
                v_low,
                raw_symbol,
                int(start_ms),
                int(end_ms),
                now_ms=int(end_ms),
            )
        elif v_low == "aster":
            events = _fetch_aster_funding_events(client, raw_symbol, int(start_ms), int(end_ms))
        elif v_low == "dydx":
            events = _fetch_dydx_funding_events(client, raw_symbol, int(start_ms), int(end_ms))

    hourly = _expand_events_to_hourly_rates(
        events or [],
        start_ms=start_ms,
        end_ms=end_ms,
        is_hourly_rate=v_low in _HOURLY_RATE_VENUES,
        interval_h_hint=interval_h_hint,
    )
    ttl_s = FUNDING_CACHE_TTL_S if hourly else 15.0
    with _funding_lock:
        if len(_funding_cache) >= FUNDING_CACHE_MAX:
            for stale in sorted(_funding_cache, key=lambda k: _funding_cache[k][0])[: FUNDING_CACHE_MAX // 4]:
                _funding_cache.pop(stale, None)
        _funding_cache[key] = (time.monotonic() + ttl_s, hourly)
    return dict(hourly)


def _basis_stats(vals: list[float]) -> tuple[float | None, float | None, float | None, float | None]:
    if len(vals) < 2:
        return None, None, None, None
    mean_v = round(statistics.fmean(vals), 3)
    std_v = round(statistics.pstdev(vals), 3)
    return mean_v, std_v, round(min(vals), 3), round(max(vals), 3)


def build_live_arb_history_payload(
    *,
    coin: str,
    venue_key: str,
    leg_a_venue: str,
    leg_a_label: str,
    leg_a_quote: cds.DexMarketQuote,
    leg_b_venue: str,
    leg_b_label: str,
    leg_b_quote: cds.DexMarketQuote,
    short_a: bool,
    live_ticks: list[dict[str, Any]] | None = None,
    now_ms: int | None = None,
    fetch_closes: FetchCloses | None = None,
    fetch_funding: FetchVenueFunding | None = None,
) -> dict[str, Any]:
    """Assemble 7-day price basis + realized funding spread history for a Live Arbitrage table row."""
    now = int(now_ms if now_ms is not None else time.time() * 1000)
    start_ms = _hour(now - LOOKBACK_MS)
    closes_fn = fetch_closes or fetch_hourly_closes
    funding_fn = fetch_funding or fetch_venue_hourly_funding

    if short_a:
        short_v, short_lbl, short_q = leg_a_venue, leg_a_label, leg_a_quote
        long_v, long_lbl, long_q = leg_b_venue, leg_b_label, leg_b_quote
        direction = f"Short {leg_a_label} / Long {leg_b_label}"
    else:
        long_v, long_lbl, long_q = leg_a_venue, leg_a_label, leg_a_quote
        short_v, short_lbl, short_q = leg_b_venue, leg_b_label, leg_b_quote
        direction = f"Long {leg_a_label} / Short {leg_b_label}"

    legs_spec = [
        {"side": "long", "venue": long_v, "label": long_lbl, "quote": long_q},
        {"side": "short", "venue": short_v, "label": short_lbl, "quote": short_q},
    ]
    warnings: list[str] = []
    sources: list[str] = []

    def _load_closes(spec: dict[str, Any]) -> tuple[dict[int, float], str | None]:
        v_name = str(spec["venue"])
        q: cds.DexMarketQuote = spec["quote"]
        if v_name not in SUPPORTED_CANDLE_VENUES:
            return {}, f"{spec['label']}: no public 1h candle endpoint"
        try:
            raw = closes_fn(v_name, q.raw_symbol, start_ms, now)
        except Exception as exc:  # noqa: BLE001 - degrade cleanly to live snapshot
            return {}, f"{spec['label']}: candles unavailable ({type(exc).__name__})"
        if not raw:
            return {}, f"{spec['label']}: empty 1h candle history"
        return _rescale_to_reference(raw, q.mark_px), None

    def _load_funding(spec: dict[str, Any]) -> tuple[dict[int, float], str | None]:
        v_name = str(spec["venue"])
        q: cds.DexMarketQuote = spec["quote"]
        if v_name not in SUPPORTED_FUNDING_VENUES:
            return {}, f"{spec['label']}: no public funding history endpoint"
        try:
            rates = funding_fn(v_name, q.raw_symbol, start_ms, now, q.funding_interval_h)
        except Exception as exc:  # noqa: BLE001 - degrade cleanly
            return {}, f"{spec['label']}: funding history unavailable ({type(exc).__name__})"
        if not rates:
            return {}, f"{spec['label']}: empty funding history"
        return rates, None

    with ThreadPoolExecutor(max_workers=4) as pool:
        f_closes = [pool.submit(_load_closes, spec) for spec in legs_spec]
        f_funding = [pool.submit(_load_funding, spec) for spec in legs_spec]
        close_results = [f.result() for f in f_closes]
        funding_results = [f.result() for f in f_funding]

    close_maps: list[dict[int, float]] = []
    funding_maps: list[dict[int, float]] = []
    for spec, (c_map, c_warn) in zip(legs_spec, close_results, strict=True):
        close_maps.append(c_map)
        if c_warn:
            warnings.append(c_warn)
        elif c_map:
            sources.append(f"candles:{spec['venue']}")
    for spec, (f_map, f_warn) in zip(legs_spec, funding_results, strict=True):
        funding_maps.append(f_map)
        if f_warn:
            warnings.append(f_warn)
        elif f_map:
            sources.append(f"funding:{spec['venue']}")

    long_c, short_c = close_maps
    points: list[dict[str, Any]] = []
    basis_vals: list[float] = []
    for t in sorted(set(long_c) & set(short_c)):
        lp, sp = long_c[t], short_c[t]
        if lp <= 0.0 or sp <= 0.0:
            continue
        basis = (sp - lp) / lp * 1e4
        # Drop extreme bad ticks (>15% discrepancy) from mismatched/corrupt bars
        if abs(basis) > 1500.0:
            continue
        basis_vals.append(basis)
        points.append(
            {
                "ts_ms": int(t),
                "long_px": round(lp, 8),
                "short_px": round(sp, 8),
                "spread_bps": round(basis, 3),
            }
        )

    # Anchor the right edge on the live mark prices so the chart matches the table row.
    live_basis_bps: float | None = None
    if long_q.mark_px > 0.0 and short_q.mark_px > 0.0:
        live_basis_bps = (short_q.mark_px - long_q.mark_px) / long_q.mark_px * 1e4
        points = [p for p in points if now - p["ts_ms"] >= 60_000]  # the bar still open ends at ``now`` too
        points.append(
            {
                "ts_ms": now,
                "long_px": round(long_q.mark_px, 8),
                "short_px": round(short_q.mark_px, 8),
                "spread_bps": round(live_basis_bps, 3),
            }
        )
        sources.append("live_marks")

    long_f, short_f = funding_maps
    funding: list[dict[str, Any]] = []
    for t in sorted(set(long_f) & set(short_f)):
        l_rate = long_f[t]
        s_rate = short_f[t]
        net = s_rate - l_rate
        funding.append(
            {
                "ts_ms": int(t),
                "short_apr_pct": round(s_rate * HOURS_PER_YEAR * 100.0, 3),
                "long_apr_pct": round(l_rate * HOURS_PER_YEAR * 100.0, 3),
                "net_apr_pct": round(net * HOURS_PER_YEAR * 100.0, 3),
            }
        )

    def _realized(window_h: int) -> float | None:
        recent = [p["net_apr_pct"] for p in funding if p["ts_ms"] >= now - window_h * HOUR_MS]
        return round(statistics.fmean(recent), 2) if recent else None

    basis_mean, basis_std, basis_min, basis_max = _basis_stats(basis_vals)
    positive_share = (
        round(100.0 * sum(1 for p in funding if p["net_apr_pct"] > 0.0) / len(funding), 1)
        if funding
        else None
    )

    live_short_apr = round(short_q.funding_apr_pct, 2)
    live_long_apr = round(long_q.funding_apr_pct, 2)
    live_spread_apr = round(live_short_apr - live_long_apr, 2)

    return {
        "coin": coin,
        "venue": venue_key,
        "direction": direction,
        "short_hl": bool(short_a),
        "observed_at_ms": now,
        "window_start_ms": start_ms,
        "legs": [
            {
                "side": spec["side"],
                "venue": spec["venue"],
                "label": spec["label"],
                "symbol": f"{spec['label']}:{coin}",
                "mark_px": round(spec["quote"].mark_px, 8),
                "funding_apr_pct": round(spec["quote"].funding_apr_pct, 2),
                "funding_interval_h": spec["quote"].funding_interval_h,
                "has_history": bool(close_maps[idx]),
                "has_funding_history": bool(funding_maps[idx]),
            }
            for idx, spec in enumerate(legs_spec)
        ],
        "points": points,
        "funding": funding,
        "live_ticks": list(live_ticks or []),
        "stats": {
            "basis_now_bps": round(live_basis_bps, 3) if live_basis_bps is not None else (round(basis_vals[-1], 3) if basis_vals else None),
            "basis_mean_bps": basis_mean,
            "basis_std_bps": basis_std,
            "basis_min_bps": basis_min,
            "basis_max_bps": basis_max,
            "realized_net_apr_24h_pct": _realized(24),
            "realized_net_apr_7d_pct": _realized(7 * 24),
            "funding_positive_share_pct": positive_share,
            "funding_hours": len(funding),
            "live_spread_apr_pct": live_spread_apr,
            "live_short_apr_pct": live_short_apr,
            "live_long_apr_pct": live_long_apr,
        },
        "sources": sorted(set(sources)),
        "warnings": warnings,
    }
