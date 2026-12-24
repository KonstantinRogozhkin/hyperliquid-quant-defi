"""Hourly candle closes (Hyperliquid, extended history cache)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import httpx

from hl_quant.apps.stat_arb.config import _XSEC_CACHE_SAFE_LOOKBACK_HOURS, HL_INFO_URL
from hl_quant.common.http import make_client
from hl_quant.common.num import as_float
from hl_quant.hl_xsec_alpha_paper import (
    _candle_row_ts_ms,
    _load_ts_cache,
    _safe_cache_coin_name,
    _write_ts_cache_atomic,
    DEFAULT_XSEC_CACHE_FRESH_TTL_MS,
    fetch_hypercore_candles_cached,
)


def _fetch_extended_hist_candles(
    client: httpx.Client,
    coin: str,
    *,
    start_ms: int,
    recent_floor_ms: int,
    recent_rows: list[dict[str, Any]],
    cache_dir: Path,
    info_url: str = HL_INFO_URL,
) -> list[dict[str, Any]]:
    """Fetch/cache immutable older 1h candles ``[start_ms, recent_floor_ms]`` beyond the shared cache window."""
    ms_per_hour = 3_600_000
    hist_path = cache_dir / f"{_safe_cache_coin_name(coin)}.statarb_hist.json"
    keep_min_ms = max(0, int(start_ms) - 24 * ms_per_hour)
    overlap_cap_ms = int(recent_floor_ms) + 72 * ms_per_hour
    hist_by_ts, prev_start_ms, prev_end_ms = _load_ts_cache(
        hist_path, keep_min_ms=keep_min_ms, ts_extractor=_candle_row_ts_ms
    )

    folded_recent = False
    for row in recent_rows:
        if not isinstance(row, dict):
            continue
        ts = _candle_row_ts_ms(row)
        if keep_min_ms <= ts <= overlap_cap_ms and ts not in hist_by_ts:
            hist_by_ts[ts] = row
            folded_recent = True

    covers_start = bool(hist_by_ts) and (
        min(hist_by_ts.keys()) <= int(start_ms) + 6 * ms_per_hour
        or (prev_start_ms > 0 and prev_start_ms <= int(start_ms))
    )
    covers_end = bool(hist_by_ts) and (
        max(hist_by_ts.keys()) >= int(recent_floor_ms) - 6 * ms_per_hour
        or prev_end_ms >= int(recent_floor_ms) - 6 * ms_per_hour
    )

    fetched_ok = False
    fetch_start = int(start_ms)
    fetch_end = int(recent_floor_ms) + 24 * ms_per_hour
    if not (covers_start and covers_end):
        if hist_by_ts and covers_start:
            fetch_start = max(int(start_ms), max(hist_by_ts.keys()) - 2 * ms_per_hour)
        try:
            resp = client.post(
                info_url,
                json={
                    "type": "candleSnapshot",
                    "req": {"coin": coin, "interval": "1h", "startTime": fetch_start, "endTime": fetch_end},
                },
                timeout=8.0,
            )
            if resp.status_code == 200:
                chunk = resp.json()
                if isinstance(chunk, list):
                    fetched_ok = True
                    for row in chunk:
                        if isinstance(row, dict):
                            ts = _candle_row_ts_ms(row)
                            if keep_min_ms <= ts <= overlap_cap_ms:
                                hist_by_ts[ts] = row
        except Exception:
            pass

    merged = [hist_by_ts[t] for t in sorted(hist_by_ts.keys())]
    if merged and (
        fetched_ok
        or (folded_recent and max(hist_by_ts.keys()) > prev_end_ms + 24 * ms_per_hour)
    ):
        new_start_ms = (
            min(prev_start_ms, int(start_ms))
            if (prev_start_ms > 0 and (covers_start or fetch_start <= prev_start_ms))
            else int(start_ms)
        )
        new_end_ms = max(prev_end_ms, max(hist_by_ts.keys()))
        _write_ts_cache_atomic(
            hist_path,
            rows=merged,
            fetched_start_ms=max(keep_min_ms, new_start_ms),
            fetched_end_ms=new_end_ms,
        )
    return merged


def _fetch_hourly_closes_by_ts(
    client: httpx.Client | None,
    coins: set[str],
    *,
    lookback_bars: int,
    now_ms: int,
    info_url: str = HL_INFO_URL,
    candle_cache_dir: Path | None = None,
    fresh_ttl_ms: int = DEFAULT_XSEC_CACHE_FRESH_TTL_MS,
    max_workers: int = 6,
) -> dict[str, dict[int, float]]:
    """Fetch closed hourly bars keyed by open timestamp ``t`` (excluding the incomplete current hour).

    Reuses the shared incremental ``xsec_candle_cache`` via :func:`fetch_hypercore_candles_cached`
    so warm 1h candles are shared across all XS sleeves and Stat-Arb with zero redundant HTTP calls.
    When ``client is None``, opens a pooled ``httpx.Client`` and fetches cold/tail per-coin candles
    concurrently with a bounded ``ThreadPoolExecutor(max_workers=6)`` while preserving deterministic
    sorted coin ordering. When an explicit ``client`` is provided (e.g. unit test mocks), runs
    strictly sequentially on that ``client`` without spawning threads.
    """
    current_hour_ms = (int(now_ms) // 3_600_000) * 3_600_000
    req_bars = max(1, int(lookback_bars))
    start_ms = max(0, current_hour_ms - (req_bars + 8) * 3_600_000)
    recent_floor_ms = max(0, current_hour_ms - _XSEC_CACHE_SAFE_LOOKBACK_HOURS * 3_600_000)
    ordered_coins = sorted(coins)
    if not ordered_coins:
        return {}

    def _parse_rows(rows: list[dict[str, Any]]) -> dict[int, float]:
        by_ts: dict[int, float] = {}
        for b in rows:
            if not isinstance(b, dict):
                continue
            t_val = int(as_float(b.get("t"), -1.0))
            c_val = as_float(b.get("c"))
            if 0 <= t_val < current_hour_ms and c_val > 0.0:
                by_ts[t_val] = c_val
        if not by_ts:
            return {}
        sorted_ts = sorted(by_ts.keys())[-req_bars:]
        return {t: by_ts[t] for t in sorted_ts}

    def _fetch_one_coin(http_client: httpx.Client, coin: str) -> tuple[str, dict[int, float]]:
        try:
            if start_ms >= recent_floor_ms:
                rows = fetch_hypercore_candles_cached(
                    http_client,
                    coin,
                    start_ms,
                    int(now_ms),
                    cache_dir=candle_cache_dir,
                    info_url=info_url,
                    fresh_ttl_ms=int(fresh_ttl_ms),
                )
            elif candle_cache_dir is None:
                resp = http_client.post(
                    info_url,
                    json={
                        "type": "candleSnapshot",
                        "req": {"coin": coin, "interval": "1h", "startTime": start_ms, "endTime": int(now_ms)},
                    },
                )
                body = resp.json() if resp.status_code == 200 else None
                rows = body if isinstance(body, list) else []
            else:
                recent_rows = fetch_hypercore_candles_cached(
                    http_client,
                    coin,
                    recent_floor_ms,
                    int(now_ms),
                    cache_dir=candle_cache_dir,
                    info_url=info_url,
                    fresh_ttl_ms=int(fresh_ttl_ms),
                )
                hist_rows = _fetch_extended_hist_candles(
                    http_client,
                    coin,
                    start_ms=start_ms,
                    recent_floor_ms=recent_floor_ms,
                    recent_rows=recent_rows,
                    cache_dir=candle_cache_dir,
                    info_url=info_url,
                )
                rows = [*hist_rows, *recent_rows]
            return coin, _parse_rows(rows)
        except Exception:
            return coin, {}

    out: dict[str, dict[int, float]] = {}
    if client is None:
        workers = max(1, min(int(max_workers), 6))
        eff_workers = max(1, min(workers, len(ordered_coins)))
        with make_client(
            timeout=12.0, max_connections=workers + 4, max_keepalive_connections=workers + 2, retries=2
        ) as own_client:
            if eff_workers > 1:
                with ThreadPoolExecutor(max_workers=eff_workers) as pool:
                    futures = [pool.submit(_fetch_one_coin, own_client, coin) for coin in ordered_coins]
                    for fut in futures:
                        coin, ts_map = fut.result()
                        if ts_map:
                            out[coin] = ts_map
            else:
                for coin in ordered_coins:
                    _, ts_map = _fetch_one_coin(own_client, coin)
                    if ts_map:
                        out[coin] = ts_map
        return out

    for coin in ordered_coins:
        _, ts_map = _fetch_one_coin(client, coin)
        if ts_map:
            out[coin] = ts_map
    return out


def _fetch_hourly_closes(
    client: httpx.Client | None,
    coins: set[str],
    *,
    lookback_bars: int,
    now_ms: int,
    info_url: str = HL_INFO_URL,
    candle_cache_dir: Path | None = None,
    fresh_ttl_ms: int = DEFAULT_XSEC_CACHE_FRESH_TTL_MS,
    max_workers: int = 6,
) -> dict[str, list[float]]:
    by_ts = _fetch_hourly_closes_by_ts(
        client,
        coins,
        lookback_bars=lookback_bars,
        now_ms=now_ms,
        info_url=info_url,
        candle_cache_dir=candle_cache_dir,
        fresh_ttl_ms=fresh_ttl_ms,
        max_workers=max_workers,
    )
    return {coin: [ts_map[t] for t in sorted(ts_map.keys())] for coin, ts_map in by_ts.items()}
