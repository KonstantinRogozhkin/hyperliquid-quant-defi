from __future__ import annotations

import json
import os
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
from hl_quant.common.http import make_client

from hl_quant.alpha.xsec.config import (
    DEFAULT_XSEC_CACHE_FRESH_TTL_MS,
    HL_INFO_URL,
    MS_PER_HOUR,
    XSecAlphaConfig,
    _int_safe,
)
from hl_quant.common.io import read_json_safe
from hl_quant.common.num import as_float
from hl_quant.portfolio.pool_models import MODEL_UNIVERSE_FILE

# Every caller of the shared cache trims it to this. It must exceed the longest request (the promoted pool, 864 h):
# a cache that starts later than the request is never used, and each tick reloads the whole history of each coin.
HISTORY_CACHE_HOURS = 40 * 24


def _safe_cache_coin_name(coin: str) -> str:
    return "".join(ch for ch in coin if ch.isalnum() or ch in ("_", "-")) or "coin"


def _candle_row_ts_ms(row: dict[str, Any]) -> int:
    return _int_safe(row.get("t") if "t" in row else row.get("ts_ms"), 0)


def _funding_row_ts_ms(row: dict[str, Any]) -> int:
    return _int_safe(row.get("time"), 0)


def _load_ts_cache(
    cache_path: Path,
    *,
    keep_min_ms: int,
    ts_extractor: Callable[[dict[str, Any]], int],
) -> tuple[dict[int, dict[str, Any]], int, int]:
    """Load an on-disk timestamped cache (supports both legacy list and envelope dict formats)."""
    by_ts: dict[int, dict[str, Any]] = {}
    fetched_start_ms = 0
    fetched_end_ms = 0
    if not cache_path.is_file():
        return by_ts, fetched_start_ms, fetched_end_ms
    try:
        raw = json.loads(cache_path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            rows = raw.get("rows")
            fetched_start_ms = _int_safe(raw.get("fetched_start_ms"), 0)
            fetched_end_ms = _int_safe(raw.get("fetched_end_ms"), 0)
            if fetched_start_ms > 0:
                fetched_start_ms = max(fetched_start_ms, keep_min_ms)
        elif isinstance(raw, list):
            rows = raw
        else:
            rows = None
        if isinstance(rows, list):
            for row in rows:
                if isinstance(row, dict):
                    ts = ts_extractor(row)
                    if ts >= keep_min_ms:
                        by_ts[ts] = row
    except Exception:
        return {}, 0, 0
    return by_ts, fetched_start_ms, fetched_end_ms


def _write_ts_cache_atomic(
    cache_path: Path,
    *,
    rows: list[dict[str, Any]],
    fetched_start_ms: int,
    fetched_end_ms: int,
) -> None:
    """Atomically write timestamped cache using a PID+TID-unique temp file."""
    tmp = cache_path.with_name(f"{cache_path.name}.tmp.{os.getpid()}.{threading.get_ident()}")
    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "fetched_start_ms": int(fetched_start_ms),
            "fetched_end_ms": int(fetched_end_ms),
            "rows": rows,
        }
        tmp.write_text(json.dumps(payload), encoding="utf-8")
        tmp.replace(cache_path)
    except Exception:
        pass
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def _fetch_paginated_funding_history(
    client: httpx.Client,
    coin: str,
    start_ms: int,
    end_ms: int,
    *,
    info_url: str = HL_INFO_URL,
    cache_dir: Path | None = None,
    fresh_ttl_ms: int = DEFAULT_XSEC_CACHE_FRESH_TTL_MS,
    retry_from_ms: int | None = None,
) -> list[dict[str, Any]]:
    """Fetch HyperCore hourly fundingHistory across arbitrary windows with incremental 40d disk cache."""
    start_i = int(start_ms)
    end_i = int(end_ms)
    keep_min_ms = max(0, end_i - HISTORY_CACHE_HOURS * MS_PER_HOUR)
    if retry_from_ms is not None:
        start_i = min(start_i, max(keep_min_ms, retry_from_ms))
        fresh_ttl_ms = 0
    cache_path: Path | None = None
    by_ts: dict[int, dict[str, Any]] = {}
    prev_start_ms = 0
    prev_end_ms = 0
    if cache_dir is not None:
        cache_path = cache_dir / f"{_safe_cache_coin_name(coin)}.json"
        by_ts, prev_start_ms, prev_end_ms = _load_ts_cache(
            cache_path, keep_min_ms=keep_min_ms, ts_extractor=_funding_row_ts_ms
        )

    covers_start = False
    max_cached = 0
    known_start_ms = 0
    if by_ts:
        max_cached = max(by_ts.keys())
        # The recorded start, not the oldest row: rows before it may be a page of a load that never reached the rest.
        known_start_ms = prev_start_ms or min(by_ts.keys())
        covers_start = known_start_ms <= start_i + 6 * MS_PER_HOUR
        fresh_ref = max(max_cached, prev_end_ms)
        if covers_start and int(fresh_ttl_ms) > 0 and fresh_ref >= end_i - int(fresh_ttl_ms):
            return [by_ts[t] for t in sorted(by_ts.keys()) if start_i <= t <= end_i]

    # If cache already spans start_ms (within 6h tolerance), only fetch incremental tail!
    fetch_cursor = start_i
    if by_ts and covers_start and max_cached >= end_i - 48 * MS_PER_HOUR:
        fetch_cursor = max(start_i, max_cached - 2 * MS_PER_HOUR)
        if retry_from_ms is not None:
            fetch_cursor = max(start_i, min(fetch_cursor, retry_from_ms))

    first_cursor = fetch_cursor
    fetched_ok = False
    complete = False
    for _ in range(3):
        if fetch_cursor >= end_i:
            complete = True
            break
        try:
            f_resp = client.post(
                info_url,
                json={"type": "fundingHistory", "coin": coin, "startTime": fetch_cursor, "endTime": end_i},
                timeout=8.0,
            )
            if f_resp.status_code != 200:
                break
            chunk = f_resp.json()
            if not isinstance(chunk, list):
                break
            fetched_ok = True
            if not chunk:
                complete = True
                break
            max_ts_chunk = 0
            for row in chunk:
                if isinstance(row, dict):
                    ts = _funding_row_ts_ms(row)
                    if ts >= keep_min_ms:
                        by_ts[ts] = row
                    if ts > max_ts_chunk:
                        max_ts_chunk = ts
            if len(chunk) < 450 or max_ts_chunk <= fetch_cursor:
                complete = True
                break
            fetch_cursor = max_ts_chunk + 1
        except Exception:
            break

    merged = [by_ts[t] for t in sorted(by_ts.keys())]
    if cache_path is not None and merged and fetched_ok:
        # The cache may claim the older rows only when this load touched them: a short window after a long pause, or
        # after a longer window that broke off early, leaves hours between that nobody loaded.
        joined = prev_start_ms > 0 and covers_start and first_cursor <= max(max_cached, prev_end_ms) + MS_PER_HOUR
        new_start_ms = min(prev_start_ms, start_i) if joined else start_i
        if not complete and not covers_start and known_start_ms > fetch_cursor + MS_PER_HOUR:
            # The load broke off before the rows cached earlier: the hours between are missing, the next call asks again.
            new_start_ms = known_start_ms
        _write_ts_cache_atomic(
            cache_path,
            rows=merged,
            fetched_start_ms=max(keep_min_ms, new_start_ms),
            # Pages come oldest first: without the last one the history ends early and must not pass for fresh.
            fetched_end_ms=max(prev_end_ms, end_i if complete else max(by_ts)),
        )
    return [row for row in merged if start_i <= _funding_row_ts_ms(row) <= end_i]


fetch_hypercore_funding_history_paginated = _fetch_paginated_funding_history


def fetch_hypercore_candles_cached(
    client: httpx.Client,
    coin: str,
    start_ms: int,
    end_ms: int,
    *,
    cache_dir: Path | None = None,
    info_url: str = HL_INFO_URL,
    fresh_ttl_ms: int = DEFAULT_XSEC_CACHE_FRESH_TTL_MS,
) -> list[dict[str, Any]]:
    """Fetch HyperCore 1h candleSnapshot with shared incremental 40d disk cache and freshness TTL."""
    start_i = int(start_ms)
    end_i = int(end_ms)
    keep_min_ms = max(0, end_i - HISTORY_CACHE_HOURS * MS_PER_HOUR)
    cache_path: Path | None = None
    by_ts: dict[int, dict[str, Any]] = {}
    prev_start_ms = 0
    prev_end_ms = 0
    if cache_dir is not None:
        cache_path = cache_dir / f"{_safe_cache_coin_name(coin)}.json"
        by_ts, prev_start_ms, prev_end_ms = _load_ts_cache(
            cache_path, keep_min_ms=keep_min_ms, ts_extractor=_candle_row_ts_ms
        )

    covers_start = False
    max_cached = 0
    if by_ts:
        max_cached = max(by_ts.keys())
        covers_start = (prev_start_ms or min(by_ts.keys())) <= start_i + 6 * MS_PER_HOUR  # as for funding
        fresh_ref = max(max_cached, prev_end_ms)
        # A cache of the previous hour ends with a bar that was still open: its close is not the hour's close.
        same_hour = fresh_ref // MS_PER_HOUR >= end_i // MS_PER_HOUR
        if covers_start and same_hour and int(fresh_ttl_ms) > 0 and fresh_ref >= end_i - int(fresh_ttl_ms):
            return [by_ts[t] for t in sorted(by_ts.keys()) if t + MS_PER_HOUR > start_i and t <= end_i]

    fetch_cursor = start_i
    if by_ts and covers_start and max_cached >= end_i - 48 * MS_PER_HOUR:
        fetch_cursor = max(start_i, max_cached - 2 * MS_PER_HOUR)

    first_cursor = fetch_cursor
    fetched_ok = False
    fetched_ts: set[int] = set()
    for _ in range(2):
        if fetch_cursor >= end_i:
            break
        try:
            c_resp = client.post(
                info_url,
                json={
                    "type": "candleSnapshot",
                    "req": {"coin": coin, "interval": "1h", "startTime": fetch_cursor, "endTime": end_i},
                },
                timeout=8.0,
            )
            if c_resp.status_code != 200:
                break
            chunk = c_resp.json()
            if not isinstance(chunk, list):
                break
            fetched_ok = True
            if not chunk:
                break
            max_ts_chunk = 0
            for row in chunk:
                if isinstance(row, dict):
                    ts = _candle_row_ts_ms(row)
                    if ts >= keep_min_ms:
                        by_ts[ts] = row
                        fetched_ts.add(ts)
                    if ts > max_ts_chunk:
                        max_ts_chunk = ts
            if len(chunk) < 4500 or max_ts_chunk <= fetch_cursor:
                break
            fetch_cursor = max_ts_chunk + 1
        except Exception:
            break

    # A cached bar that was still open when it was loaded holds a price of the middle of its hour. Once the hour is
    # over and the bar was not loaded again, its close is unknown: leave the hour out instead of passing it as closed.
    loaded_until_ms = prev_end_ms or max_cached + 1
    for ts in [t for t in by_ts if t not in fetched_ts and loaded_until_ms < t + MS_PER_HOUR <= end_i]:
        del by_ts[ts]

    merged = [by_ts[t] for t in sorted(by_ts.keys())]
    if cache_path is not None and merged and fetched_ok:
        # The cache may claim the older rows only when this load touched them: a short window after a long pause, or
        # after a longer window that broke off early, leaves hours between that nobody loaded.
        joined = prev_start_ms > 0 and covers_start and first_cursor <= max(max_cached, prev_end_ms) + MS_PER_HOUR
        new_start_ms = min(prev_start_ms, start_i) if joined else start_i
        _write_ts_cache_atomic(
            cache_path,
            rows=merged,
            fetched_start_ms=max(keep_min_ms, new_start_ms),
            # An empty reply confirms nothing: the cache must not pass for fresh.
            fetched_end_ms=max(prev_end_ms, end_i if fetched_ts else 0),
        )
    return [row for row in merged if _candle_row_ts_ms(row) + MS_PER_HOUR > start_i and _candle_row_ts_ms(row) <= end_i]


def _parse_meta_and_asset_ctxs(body: Any) -> dict[str, dict[str, Any]]:
    if not (isinstance(body, list) and len(body) >= 2 and isinstance(body[0], dict) and isinstance(body[1], list)):
        return {}
    universe = body[0].get("universe") or []
    ctxs = body[1]
    live_ctxs: dict[str, dict[str, Any]] = {}
    for u_row, ctx in zip(universe, ctxs, strict=False):
        if not isinstance(u_row, dict) or not isinstance(ctx, dict):
            continue
        if u_row.get("isDelisted"):
            continue
        coin = str(u_row.get("name") or "").strip()
        if not coin or ":" in coin:
            continue
        mark_px = as_float(ctx.get("markPx"), 0.0)
        oracle_px = as_float(ctx.get("oraclePx"), mark_px)
        oi_coins = as_float(ctx.get("openInterest"), 0.0)
        oi_usd = oi_coins * mark_px
        day_vol = as_float(ctx.get("dayNtlVlm"), 0.0)
        fund_h = as_float(ctx.get("funding"), 0.0)
        imp_pxs = ctx.get("impactPxs")
        imp_bps: float | None = None
        if isinstance(imp_pxs, list) and len(imp_pxs) >= 2:
            ib = as_float(imp_pxs[0], 0.0)
            ia = as_float(imp_pxs[1], 0.0)
            if ib > 0.0 and ia >= ib and mark_px > 0.0:
                imp_bps = round(((ia - ib) / mark_px) * 1e4, 3)
        if mark_px > 0.0:
            live_ctxs[coin] = {
                "mark_px": mark_px,
                "oracle_px": oracle_px,
                "oi_usd": oi_usd,
                "day_vol_usd": day_vol,
                "funding_hourly": fund_h,
                "funding_apr_pct": fund_h * 8760.0 * 100.0,
                "impact_spread_bps": imp_bps,
            }
    return live_ctxs


@dataclass
class StopFunding:
    """Shared diagnostic-only history, kept out of the tradable signal panel."""

    now_ms: int
    starts: dict[str, int] = field(default_factory=dict)
    rows: dict[str, list[dict[str, Any]]] = field(default_factory=dict)

    def include(self, state: dict[str, Any]) -> None:
        from hl_quant.apps.xsec.stop_validation import HORIZON

        for item in state.get("stop_forward_pending") or []:
            # Only the terminal observation needs rates. Retrieve the whole window
            # once, even if the coin left the liquid universe immediately after exit.
            hour = int(item["start_ms"]) // MS_PER_HOUR
            if self.now_ms // MS_PER_HOUR - hour == HORIZON:
                coin = str(item["coin"])
                start = (hour + 1) * MS_PER_HOUR - 300_000
                self.starts[coin] = min(self.starts.get(coin, start), start)


def funding_fetch_requirements(
    state: dict[str, Any], directory: Path, cfg: XSecAlphaConfig, *, stop_funding: StopFunding | None = None
) -> tuple[list[str], dict[str, int]]:
    """A late settlement needs the original hour even after the asset leaves the book."""
    if stop_funding is not None:
        stop_funding.include(state)
    books = [state]
    if cfg.use_promoted_alpha_pool:
        tracker = read_json_safe(directory / "model_tracker.json") or {}
        books.extend((tracker.get("models") or {}).values())
    coins = set(state.get("positions") or {})
    if cfg.use_promoted_alpha_pool:
        # Every coin that passed since the previous midnight, not only the coins of the day: the first tick after
        # midnight already ranks the new ones.
        coins.update((read_json_safe(directory / MODEL_UNIVERSE_FILE) or {}).get("last_passed_ms") or ())
    retries: dict[str, int] = {}
    for book in books:
        coins.update(book.get("last_weights") or {})
        for coin, unpaid in (book.get("pending_funding") or {}).items():
            if unpaid:
                start = min(int(row["hour"]) for row in unpaid) * MS_PER_HOUR - 300_000
                retries[coin] = min(retries.get(coin, start), start)
    return sorted(coins | retries.keys()), retries


def fetch_xsec_live_inputs(
    client: httpx.Client | None,
    *,
    now_ms: int,
    cfg: XSecAlphaConfig,
    info_url: str = HL_INFO_URL,
    max_fetch_coins: int = 45,
    lookback_hours: int = 192,
    extra_coins: list[str] | tuple[str, ...] | set[str] | None = None,
    funding_cache_dir: Path | None = None,
    candle_cache_dir: Path | None = None,
    fresh_ttl_ms: int = DEFAULT_XSEC_CACHE_FRESH_TTL_MS,
    max_workers: int = 6,
    funding_retry_ms: dict[str, int] | None = None,
    stop_funding: StopFunding | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, list[dict[str, Any]]], dict[str, list[dict[str, Any]]]]:
    """Fetch public read-only HyperCore meta, 1h candles, and 1h funding history.

    When ``client is None``, opens a pooled thread-safe ``httpx.Client`` and fetches per-coin
    candles + funding concurrently with bounded ``ThreadPoolExecutor(max_workers=6)``.
    When an explicit ``client`` is provided (e.g. unit test mocks), runs strictly sequentially.
    """
    start_ms = max(0, int(now_ms) - max(72, int(lookback_hours)) * MS_PER_HOUR)

    history_only: set[str] = set()
    retries = dict(funding_retry_ms or {})
    if stop_funding:
        for symbol, start in stop_funding.starts.items():
            retries[symbol] = min(retries.get(symbol, start), start)

    def _fetch_one_coin(http_client: httpx.Client, coin: str) -> tuple[str, list[dict[str, Any]], list[dict[str, Any]]]:
        rows_c = [] if coin in history_only or coin not in live_ctxs else fetch_hypercore_candles_cached(
            http_client,
            coin,
            start_ms,
            int(now_ms),
            cache_dir=candle_cache_dir,
            info_url=info_url,
            fresh_ttl_ms=fresh_ttl_ms,
        )
        rows_f = _fetch_paginated_funding_history(
            http_client,
            coin,
            start_ms,
            int(now_ms),
            info_url=info_url,
            cache_dir=funding_cache_dir,
            fresh_ttl_ms=fresh_ttl_ms,
            retry_from_ms=retries.get(coin),
        )
        return coin, rows_c, rows_f

    def _select_coins(live_ctxs: dict[str, dict[str, Any]]) -> list[str]:
        cand_coins = sorted(
            [
                c
                for c, d in live_ctxs.items()
                if c == "BTC" or (d["oi_usd"] >= 0.5 * cfg.min_oi_usd and d["day_vol_usd"] >= 0.5 * cfg.min_day_vol_usd)
            ],
            key=lambda c: (0 if c == "BTC" else 1, -live_ctxs[c]["oi_usd"]),
        )[: max(12, int(max_fetch_coins))]
        for ec in sorted(extra_coins or ()):
            if ec in live_ctxs and ec not in cand_coins:
                cand_coins.append(ec)
        # Delisted symbols are eligible only for historical cash settlements.
        cand_coins.extend(sorted(set(funding_retry_ms or {}) - set(cand_coins)))
        if stop_funding:
            history_only.update(set(stop_funding.starts) - set(cand_coins))
            cand_coins.extend(sorted(history_only))
        return cand_coins

    def store_history(coin: str, rows: list[dict[str, Any]]) -> None:
        if not rows:
            return
        if stop_funding and coin in history_only:
            stop_funding.rows[coin] = rows
        else:
            funding_by_coin[coin] = rows

    candles_by_coin: dict[str, list[dict[str, Any]]] = {}
    funding_by_coin: dict[str, list[dict[str, Any]]] = {}

    if client is None:
        workers = max(1, min(int(max_workers), 6))
        with make_client(
            timeout=12.0, max_connections=workers + 4, max_keepalive_connections=workers + 2, retries=2
        ) as own_client:
            resp = own_client.post(info_url, json={"type": "metaAndAssetCtxs"}, timeout=10.0)
            resp.raise_for_status()
            live_ctxs = _parse_meta_and_asset_ctxs(resp.json())
            if not live_ctxs:
                return {}, {}, {}
            cand_coins = _select_coins(live_ctxs)
            eff_workers = max(1, min(workers, len(cand_coins)))
            if eff_workers > 1:
                with ThreadPoolExecutor(max_workers=eff_workers) as pool:
                    futures = [pool.submit(_fetch_one_coin, own_client, coin) for coin in cand_coins]
                    for fut in futures:
                        coin, rows_c, rows_f = fut.result()
                        if rows_c:
                            candles_by_coin[coin] = rows_c
                        store_history(coin, rows_f)
            else:
                for coin in cand_coins:
                    _, rows_c, rows_f = _fetch_one_coin(own_client, coin)
                    if rows_c:
                        candles_by_coin[coin] = rows_c
                    store_history(coin, rows_f)
        return live_ctxs, candles_by_coin, funding_by_coin

    resp = client.post(info_url, json={"type": "metaAndAssetCtxs"}, timeout=10.0)
    resp.raise_for_status()
    live_ctxs = _parse_meta_and_asset_ctxs(resp.json())
    if not live_ctxs:
        return {}, {}, {}
    cand_coins = _select_coins(live_ctxs)
    for coin in cand_coins:
        _, rows_c, rows_f = _fetch_one_coin(client, coin)
        if rows_c:
            candles_by_coin[coin] = rows_c
        store_history(coin, rows_f)
    return live_ctxs, candles_by_coin, funding_by_coin


fetch_hypercore_xsec_panel = fetch_xsec_live_inputs
