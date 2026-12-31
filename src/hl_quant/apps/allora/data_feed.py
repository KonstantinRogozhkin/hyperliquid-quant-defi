"""Incremental public REST data feed fetchers for Allora 15m Volatility models.

Uses Binance public market endpoints only (zero API keys, zero private endpoints).
All writes are atomic; recoverable futures-microstructure failures degrade via
``note_degraded`` and return empty DataFrames so the spot HAR-SHAR model keeps running.
"""

from __future__ import annotations

import math
import os
from pathlib import Path
import threading
import time

import httpx
import numpy as np
import pandas as pd

from hl_quant.common.degradation import note_degraded
from hl_quant.common.http import make_client

BINANCE_SPOT_BASE = "https://api.binance.com"
BINANCE_FUTURES_BASE = "https://fapi.binance.com"
DERIBIT_PUBLIC_BASE = "https://www.deribit.com"
MS_PER_MINUTE = 60_000
MS_PER_5M = 300_000
MS_PER_HOUR = 3_600_000
MS_PER_DAY = 86_400_000


def _write_parquet_atomic(df: pd.DataFrame, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}.{threading.get_ident()}.{time.time_ns()}")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)
    return path


def _fetch_klines_paginated(
    client: httpx.Client,
    url: str,
    symbol: str,
    interval: str,
    start_ms: int,
    end_ms: int,
    *,
    limit: int = 1000,
    max_pages: int = 80,
) -> pd.DataFrame:
    rows: list[list[object]] = []
    cursor = start_ms
    for _ in range(max_pages):
        if cursor >= end_ms:
            break
        resp = client.get(
            url,
            params={"symbol": symbol, "interval": interval, "startTime": cursor, "endTime": end_ms, "limit": limit},
            timeout=20.0,
        )
        resp.raise_for_status()
        batch = resp.json()
        if not isinstance(batch, list) or not batch:
            break
        rows.extend(batch)
        last_open = int(batch[-1][0])
        if last_open <= cursor or len(batch) < limit:
            break
        cursor = last_open + 1
    if not rows:
        return pd.DataFrame(columns=["open_ms", "open", "high", "low", "close", "volume"])
    out = pd.DataFrame(
        [
            {
                "open_ms": int(r[0]),  # type: ignore[arg-type]
                "open": float(r[1]),  # type: ignore[arg-type]
                "high": float(r[2]),  # type: ignore[arg-type]
                "low": float(r[3]),  # type: ignore[arg-type]
                "close": float(r[4]),  # type: ignore[arg-type]
                "volume": float(r[5]),  # type: ignore[arg-type]
            }
            for r in rows
        ]
    )
    return out.sort_values("open_ms").drop_duplicates("open_ms", keep="last").reset_index(drop=True)


def _merge_and_trim(cached: pd.DataFrame | None, fresh: pd.DataFrame, min_ms: int) -> pd.DataFrame:
    if cached is not None and not cached.empty and not fresh.empty:
        merged = pd.concat([cached, fresh], ignore_index=True)
    elif fresh.empty and cached is not None:
        merged = cached.copy()
    else:
        merged = fresh.copy()
    if merged.empty:
        return merged
    merged = merged.sort_values("open_ms").drop_duplicates("open_ms", keep="last")
    return merged[merged["open_ms"] >= min_ms].reset_index(drop=True)


def fetch_binance_spot_1m(
    symbol: str,
    *,
    cache_path: Path,
    lookback_days: int = 45,
    retain_days: int | None = None,
    client: httpx.Client | None = None,
    now_ms: int | None = None,
) -> pd.DataFrame:
    """Incrementally fetch and cache completed Binance Spot 1m OHLCV bars."""
    end_ms = int(time.time() * 1000) if now_ms is None else int(now_ms)
    return_min_ms = end_ms - lookback_days * MS_PER_DAY
    cache_min_ms = end_ms - max(lookback_days, retain_days or lookback_days) * MS_PER_DAY
    cached: pd.DataFrame | None = None
    if cache_path.is_file():
        try:
            cached = pd.read_parquet(cache_path)
        except (OSError, ValueError) as exc:
            note_degraded(__name__, f"read_spot_cache_{symbol}", exc)
            cached = None
    start_ms = return_min_ms
    if cached is not None and not cached.empty and "open_ms" in cached.columns:
        cached_max = int(cached["open_ms"].max())
        cached_min = int(cached["open_ms"].min())
        if cached_min <= return_min_ms + 60 * MS_PER_MINUTE:
            start_ms = max(return_min_ms, cached_max - 5 * MS_PER_MINUTE)

    owns_client = client is None
    http = make_client(timeout=20.0) if owns_client else client
    needed_pages = max(1, math.ceil(max(0, end_ms - start_ms) / (1000 * MS_PER_MINUTE)) + 2)
    try:
        fresh = _fetch_klines_paginated(
            http,
            f"{BINANCE_SPOT_BASE}/api/v3/klines",
            symbol,
            "1m",
            start_ms,
            end_ms,
            limit=1000,
            max_pages=needed_pages,
        )
    finally:
        if owns_client:
            http.close()

    # Drop the currently forming 1m candle to prevent train/serve mismatch.
    if not fresh.empty:
        fresh = fresh[fresh["open_ms"] + MS_PER_MINUTE <= end_ms].reset_index(drop=True)
    merged = _merge_and_trim(cached, fresh, cache_min_ms)
    if not merged.empty:
        merged = merged[merged["open_ms"] + MS_PER_MINUTE <= end_ms].reset_index(drop=True)
        _write_parquet_atomic(merged, cache_path)
    return merged[merged["open_ms"] >= return_min_ms].reset_index(drop=True) if not merged.empty else merged


def _fetch_futures_series(
    client: httpx.Client,
    url: str,
    symbol: str,
    start_ms: int,
    end_ms: int,
    *,
    value_parser: str,
    max_pages: int = 25,
) -> pd.DataFrame:
    """Paginate backward via ``endTime`` because Binance ``/futures/data/*`` returns the tail ``limit`` rows."""
    rows: list[dict[str, float | int]] = []
    end_cursor = end_ms
    for _ in range(max_pages):
        if end_cursor <= start_ms:
            break
        resp = client.get(
            url,
            params={"symbol": symbol, "period": "5m", "startTime": start_ms, "endTime": end_cursor, "limit": 500},
            timeout=20.0,
        )
        resp.raise_for_status()
        batch = resp.json()
        if not isinstance(batch, list) or not batch:
            break
        for item in batch:
            ts = int(item.get("timestamp", 0))
            if value_parser == "oi":
                rows.append({"open_ms": ts, "open_interest": float(item.get("sumOpenInterest", 0.0))})
            else:
                buy = float(item.get("buyVol", 0.0))
                sell = float(item.get("sellVol", 0.0))
                denom = buy + sell
                imb = (buy - sell) / denom if denom > 0.0 else 0.0
                rows.append({"open_ms": ts, "taker_imbalance": imb})
        first_ts = min(int(item.get("timestamp", end_cursor)) for item in batch)
        if first_ts >= end_cursor or len(batch) < 500:
            break
        end_cursor = first_ts - MS_PER_5M
    col = "open_interest" if value_parser == "oi" else "taker_imbalance"
    if not rows:
        return pd.DataFrame(columns=["open_ms", col])
    return pd.DataFrame(rows).sort_values("open_ms").drop_duplicates("open_ms", keep="last").reset_index(drop=True)


def fetch_binance_futures_5m_bundle(
    symbol: str,
    *,
    cache_dir: Path,
    lookback_days: int = 30,
    retain_days: int | None = None,
    client: httpx.Client | None = None,
    now_ms: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Incrementally fetch completed Binance Futures 5m perp klines, Open Interest, and Taker Imbalance."""
    end_ms = int(time.time() * 1000) if now_ms is None else int(now_ms)
    # Binance /futures/data/* rejects startTime older than 30 days (HTTP 400 -1130); cap at 29d.
    return_min_ms = end_ms - min(lookback_days, 29) * MS_PER_DAY
    cache_min_ms = end_ms - min(max(lookback_days, retain_days or lookback_days), 29) * MS_PER_DAY
    cache_dir.mkdir(parents=True, exist_ok=True)
    perp_path = cache_dir / f"{symbol}_perp_5m.parquet"
    oi_path = cache_dir / f"{symbol}_oi_5m.parquet"
    taker_path = cache_dir / f"{symbol}_taker_5m.parquet"

    def _read_opt(p: Path) -> pd.DataFrame | None:
        if not p.is_file():
            return None
        try:
            return pd.read_parquet(p)
        except (OSError, ValueError) as exc:
            note_degraded(__name__, f"read_futures_cache_{p.name}", exc)
            return None

    c_perp, c_oi, c_taker = _read_opt(perp_path), _read_opt(oi_path), _read_opt(taker_path)
    owns_client = client is None
    http = make_client(timeout=20.0) if owns_client else client
    try:
        try:
            s_perp = return_min_ms
            if c_perp is not None and not c_perp.empty and int(c_perp["open_ms"].min()) <= return_min_ms + 3600_000:
                s_perp = max(return_min_ms, int(c_perp["open_ms"].max()) - 2 * MS_PER_5M)
            perp_pages = max(1, math.ceil(max(0, end_ms - s_perp) / (1000 * MS_PER_5M)) + 2)
            f_perp = _fetch_klines_paginated(
                http,
                f"{BINANCE_FUTURES_BASE}/fapi/v1/klines",
                symbol,
                "5m",
                s_perp,
                end_ms,
                limit=1000,
                max_pages=perp_pages,
            )
            if not f_perp.empty:
                f_perp = f_perp[f_perp["open_ms"] + MS_PER_5M <= end_ms].reset_index(drop=True)
            c_perp = _merge_and_trim(c_perp, f_perp, cache_min_ms)
            if not c_perp.empty:
                c_perp = c_perp[c_perp["open_ms"] + MS_PER_5M <= end_ms].reset_index(drop=True)
                _write_parquet_atomic(c_perp, perp_path)
        except (httpx.HTTPError, ValueError, OSError) as exc:
            note_degraded(__name__, f"fetch_perp_5m_{symbol}", exc)
            c_perp = c_perp if c_perp is not None else pd.DataFrame()

        try:
            s_oi = return_min_ms
            if c_oi is not None and not c_oi.empty and int(c_oi["open_ms"].min()) <= return_min_ms + 3600_000:
                s_oi = max(return_min_ms, int(c_oi["open_ms"].max()) - 2 * MS_PER_5M)
            f_oi = _fetch_futures_series(
                http, f"{BINANCE_FUTURES_BASE}/futures/data/openInterestHist", symbol, s_oi, end_ms, value_parser="oi"
            )
            c_oi = _merge_and_trim(c_oi, f_oi, cache_min_ms)
            if not c_oi.empty:
                _write_parquet_atomic(c_oi, oi_path)
        except (httpx.HTTPError, ValueError, OSError) as exc:
            note_degraded(__name__, f"fetch_oi_5m_{symbol}", exc)
            c_oi = c_oi if c_oi is not None else pd.DataFrame()

        try:
            s_tk = return_min_ms
            if c_taker is not None and not c_taker.empty and int(c_taker["open_ms"].min()) <= return_min_ms + 3600_000:
                s_tk = max(return_min_ms, int(c_taker["open_ms"].max()) - 2 * MS_PER_5M)
            f_tk = _fetch_futures_series(
                http,
                f"{BINANCE_FUTURES_BASE}/futures/data/takerlongshortRatio",
                symbol,
                s_tk,
                end_ms,
                value_parser="taker",
            )
            c_taker = _merge_and_trim(c_taker, f_tk, cache_min_ms)
            if not c_taker.empty:
                _write_parquet_atomic(c_taker, taker_path)
        except (httpx.HTTPError, ValueError, OSError) as exc:
            note_degraded(__name__, f"fetch_taker_5m_{symbol}", exc)
            c_taker = c_taker if c_taker is not None else pd.DataFrame()
    finally:
        if owns_client:
            http.close()

    def _slice(df: pd.DataFrame | None) -> pd.DataFrame:
        if df is None or df.empty:
            return pd.DataFrame()
        return df[df["open_ms"] >= return_min_ms].reset_index(drop=True)

    return _slice(c_perp), _slice(c_oi), _slice(c_taker)


def _df_to_utc_series(df: pd.DataFrame | None, value_col: str, *, floor_freq: str) -> pd.Series:
    if df is None or df.empty or "open_ms" not in df.columns or value_col not in df.columns:
        return pd.Series(dtype=np.float64)
    ts = pd.DatetimeIndex(pd.to_datetime(df["open_ms"], unit="ms", utc=True)).floor(floor_freq)
    s = pd.Series(pd.to_numeric(df[value_col], errors="coerce").to_numpy(dtype=np.float64), index=ts)
    s = s.dropna().sort_index()
    return s.groupby(level=0).last()


def fetch_deribit_dvol_daily(
    currency: str,
    *,
    cache_path: Path,
    lookback_days: int = 365,
    retain_days: int | None = None,
    client: httpx.Client | None = None,
    now_ms: int | None = None,
) -> pd.Series:
    """Incrementally fetch and cache daily Deribit DVOL index (``close / 100.0``)."""
    ccy = currency.strip().upper()
    end_ms = int(time.time() * 1000) if now_ms is None else int(now_ms)
    return_min_ms = end_ms - lookback_days * MS_PER_DAY
    cache_min_ms = end_ms - max(lookback_days, retain_days or lookback_days) * MS_PER_DAY
    cached: pd.DataFrame | None = None
    if cache_path.is_file():
        try:
            cached = pd.read_parquet(cache_path)
        except (OSError, ValueError) as exc:
            note_degraded(__name__, f"read_dvol_cache_{ccy}", exc)
            cached = None

    start_ms = return_min_ms
    if cached is not None and not cached.empty and "open_ms" in cached.columns:
        if int(cached["open_ms"].min()) <= return_min_ms + 2 * MS_PER_DAY:
            start_ms = max(return_min_ms, int(cached["open_ms"].max()) - MS_PER_DAY)

    owns_client = client is None
    http = make_client(timeout=15.0, retries=2) if owns_client else client
    fresh = pd.DataFrame(columns=["open_ms", "dvol"])
    try:
        resp = http.get(
            f"{DERIBIT_PUBLIC_BASE}/api/v2/public/get_volatility_index_data",
            params={
                "currency": ccy,
                "start_timestamp": start_ms,
                "end_timestamp": end_ms,
                "resolution": "1D",
            },
            timeout=15.0,
        )
        resp.raise_for_status()
        payload = resp.json()
        result_obj = payload.get("result") if isinstance(payload, dict) else None
        rows_raw = result_obj.get("data") if isinstance(result_obj, dict) else None
        if isinstance(rows_raw, list) and rows_raw:
            parsed: list[dict[str, float | int]] = []
            for row in rows_raw:
                if isinstance(row, list) and len(row) >= 5:
                    parsed.append({"open_ms": int(row[0]), "dvol": float(row[4]) / 100.0})
            if parsed:
                fresh = pd.DataFrame(parsed).sort_values("open_ms").drop_duplicates("open_ms", keep="last")
    except (httpx.HTTPError, ValueError, OSError) as exc:
        note_degraded(__name__, f"fetch_deribit_dvol_{ccy}", exc)
        if cached is None or cached.empty:
            return pd.Series(dtype=np.float64)
    finally:
        if owns_client:
            http.close()

    merged = _merge_and_trim(cached, fresh, cache_min_ms)
    if not merged.empty:
        try:
            _write_parquet_atomic(merged, cache_path)
        except OSError as exc:
            note_degraded(__name__, f"write_dvol_cache_{ccy}", exc)
    sliced = merged[merged["open_ms"] >= return_min_ms] if not merged.empty else merged
    return _df_to_utc_series(sliced, "dvol", floor_freq="D")


def fetch_binance_funding_series(
    symbol: str,
    *,
    cache_path: Path,
    lookback_days: int = 365,
    retain_days: int | None = None,
    client: httpx.Client | None = None,
    now_ms: int | None = None,
) -> pd.Series:
    """Incrementally fetch and cache Binance Futures historical funding rates."""
    sym = symbol.strip().upper()
    end_ms = int(time.time() * 1000) if now_ms is None else int(now_ms)
    return_min_ms = end_ms - lookback_days * MS_PER_DAY
    cache_min_ms = end_ms - max(lookback_days, retain_days or lookback_days) * MS_PER_DAY
    cached: pd.DataFrame | None = None
    if cache_path.is_file():
        try:
            cached = pd.read_parquet(cache_path)
        except (OSError, ValueError) as exc:
            note_degraded(__name__, f"read_funding_cache_{sym}", exc)
            cached = None

    start_ms = return_min_ms
    if cached is not None and not cached.empty and "open_ms" in cached.columns:
        if int(cached["open_ms"].min()) <= return_min_ms + MS_PER_DAY:
            start_ms = max(return_min_ms, int(cached["open_ms"].max()) - MS_PER_HOUR)

    owns_client = client is None
    http = make_client(timeout=15.0, retries=2) if owns_client else client
    rows: list[dict[str, float | int]] = []
    cursor = start_ms
    limit = 1000
    max_pages = max(1, math.ceil(max(0, end_ms - start_ms) / (limit * 8 * MS_PER_HOUR)) + 2)
    try:
        for _ in range(max_pages):
            if cursor >= end_ms:
                break
            resp = http.get(
                f"{BINANCE_FUTURES_BASE}/fapi/v1/fundingRate",
                params={"symbol": sym, "startTime": cursor, "endTime": end_ms, "limit": limit},
                timeout=15.0,
            )
            resp.raise_for_status()
            batch = resp.json()
            if not isinstance(batch, list) or not batch:
                break
            for item in batch:
                if not isinstance(item, dict):
                    continue
                rows.append(
                    {
                        "open_ms": int(item.get("fundingTime", 0)),
                        "funding_rate": float(item.get("fundingRate", 0.0)),
                    }
                )
            last_ts = int(batch[-1].get("fundingTime", 0)) if isinstance(batch[-1], dict) else 0
            if last_ts <= cursor or len(batch) < limit:
                break
            cursor = last_ts + 1
    except (httpx.HTTPError, ValueError, OSError) as exc:
        note_degraded(__name__, f"fetch_binance_funding_{sym}", exc)
        if cached is None or cached.empty:
            return pd.Series(dtype=np.float64)
    finally:
        if owns_client:
            http.close()

    fresh = (
        pd.DataFrame(rows).sort_values("open_ms").drop_duplicates("open_ms", keep="last").reset_index(drop=True)
        if rows
        else pd.DataFrame(columns=["open_ms", "funding_rate"])
    )
    merged = _merge_and_trim(cached, fresh, cache_min_ms)
    if not merged.empty:
        try:
            _write_parquet_atomic(merged, cache_path)
        except OSError as exc:
            note_degraded(__name__, f"write_funding_cache_{sym}", exc)
    sliced = merged[merged["open_ms"] >= return_min_ms] if not merged.empty else merged
    return _df_to_utc_series(sliced, "funding_rate", floor_freq="h")
