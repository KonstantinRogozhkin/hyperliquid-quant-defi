"""Strictly causal hourly HyperCore feature engineering for CrowdCent ``hyperliquid-ranking``.

Extracts the exact horizon-matched signals used by our live XS sleeves:
- ``hl_nfrc_30d``: 30d spot-vs-perp funding decoupling (``-corr_720h(resid_8h, fund_8h)``)
- ``hl_vr_14d``: 14d multi-horizon variance ratio on BTC-residual hourly returns (4h & 8h)
- ``hl_clv_14d``: 14d mean hourly Close-Location-Value ``(2C - H - L) / (H - L)``
- ``hl_us_session_14d``: 14d US-session (13:00–21:00 UTC) BTC-residual momentum / vol_72h
- ``hl_vol_surge_12_168``: ``log((MA_12h(vol_usd) + 1) / max(1, MA_168h(vol_usd)))``
- ``hl_funding_level_14d``: ``-sum_336h(funding_1h)`` (inverted carry / crowding pressure)
- ``hl_funding_shock_8_168``: ``-(MA_8h(funding_1h) - MA_168h(funding_1h))``
- ``hl_btc_beta_7d``: 168h rolling OLS beta vs BTC (clipped ``[0, 3]``)
- ``hl_rvol_14d``: 336h rolling std of hourly log-returns
- ``hl_amihud_14d``: ``-mean_336h(|ret_1h| / log1p(vol_usd))`` (inverted Amihud illiquidity)
- ``hl_skew_14d``: 336h rolling skewness of hourly log-returns
- ``hl_upside_vol_ratio_14d``: ``0.5 * log((mean_336h(r+^2) + 1e-10) / (mean_336h(r-^2) + 1e-10))``
- ``hl_funding_pos_frac_14d``: ``-mean_336h(funding_1h > 0)`` (inverted positive-funding persistence)
- ``hl_fip_14d``: Frog-in-the-Pan smooth drift ``sign(sum_336h(resid)) * (mean(resid>0) - mean(resid<0))``
- ``hl_drawdown_30d``: ``close / rolling_max_720h(close) - 1.0``
- ``hl_ret_30d_resid``: ``sum_720h(resid_1h)`` (30d idiosyncratic momentum)
- ``hl_listing_age_log``: ``log1p((open_ms - first_valid_open_ms) / 86_400_000)``
- ``hl_funding_trend_30d``: ``-(MA_72h(funding_1h) - MA_720h(funding_1h))``
"""

from __future__ import annotations

import math
import os
import threading
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pandas as pd

from hl_quant.apps.crowdcent.config import DEFAULT_HL_INFO_URL, CrowdCentConfig
from hl_quant.common.degradation import note_degraded
from hl_quant.common.http import make_client

__all__ = [
    "HYPERCORE_FEATURE_COLS",
    "MS_PER_HOUR",
    "build_hypercore_feature_panel",
    "compute_coin_daily_features",
    "fetch_hypercore_candles_1h",
    "fetch_hypercore_funding_1h",
    "fetch_hypercore_universe_panel",
    "rank_normalize_feature_panel",
]

MS_PER_HOUR = 3_600_000
MS_PER_DAY = 86_400_000

HYPERCORE_FEATURE_COLS: tuple[str, ...] = (
    "hl_nfrc_30d",
    "hl_vr_14d",
    "hl_clv_14d",
    "hl_us_session_14d",
    "hl_vol_surge_12_168",
    "hl_funding_level_14d",
    "hl_funding_shock_8_168",
    "hl_btc_beta_7d",
    "hl_rvol_14d",
    "hl_amihud_14d",
    "hl_skew_14d",
    "hl_upside_vol_ratio_14d",
    "hl_funding_pos_frac_14d",
    "hl_fip_14d",
    "hl_drawdown_30d",
    "hl_ret_30d_resid",
    "hl_listing_age_log",
    "hl_funding_trend_30d",
)


def _safe_coin_filename(coin: str) -> str:
    return "".join(ch for ch in coin if ch.isalnum() or ch in ("_", "-")) or "coin"


def _write_parquet_atomic(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}.{threading.get_ident()}")
    try:
        df.to_parquet(tmp, index=False)
        tmp.replace(path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError as exc:
                note_degraded(__name__, "tmp_unlink", exc)


def _post_hl_info(
    client: httpx.Client,
    info_url: str,
    payload: dict[str, Any],
    *,
    max_retries: int = 5,
    base_delay: float = 0.6,
) -> Any:
    for attempt in range(max_retries + 1):
        try:
            resp = client.post(info_url, json=payload, timeout=20.0)
        except (httpx.TimeoutException, httpx.NetworkError):
            if attempt >= max_retries:
                return None
            time.sleep(base_delay * (2**attempt))
            continue

        if resp.status_code == 429 or resp.status_code >= 500:
            if attempt >= max_retries:
                return None
            time.sleep(base_delay * (2**attempt))
            continue
        if resp.status_code != 200:
            return None
        try:
            return resp.json()
        except ValueError:
            return None
    return None


def _normalize_candles_df(rows: Sequence[dict[str, Any]] | pd.DataFrame) -> pd.DataFrame:
    if isinstance(rows, pd.DataFrame):
        df = rows.copy()
    else:
        parsed: list[dict[str, float | int]] = []
        for r in rows:
            if not isinstance(r, dict):
                continue
            try:
                t_open = int(r["t"] if "t" in r else r["open_ms"])
                t_close_raw = r.get("T") if "T" in r else r.get("close_ms")
                t_close = int(t_close_raw) if t_close_raw is not None else (t_open + MS_PER_HOUR - 1)
                c_px = float(r["c"] if "c" in r else r["close"])
                h_raw = r.get("h") if "h" in r else r.get("high")
                h_px = float(h_raw) if h_raw is not None else c_px
                l_raw = r.get("l") if "l" in r else r.get("low")
                l_px = float(l_raw) if l_raw is not None else c_px
                o_raw = r.get("o") if "o" in r else r.get("open")
                o_px = float(o_raw) if o_raw is not None else c_px
                v_raw = r.get("v") if "v" in r else r.get("volume")
                vol = float(v_raw) if v_raw is not None else 0.0
            except (KeyError, TypeError, ValueError) as exc:
                note_degraded(__name__, "parse_candle_row", exc)
                continue
            if t_open <= 0 or c_px <= 0.0 or h_px <= 0.0 or l_px <= 0.0 or h_px < l_px:
                continue
            parsed.append(
                {
                    "open_ms": t_open,
                    "close_ms": t_close,
                    "open": o_px,
                    "high": h_px,
                    "low": l_px,
                    "close": c_px,
                    "volume": max(0.0, vol),
                }
            )
        df = pd.DataFrame(parsed)

    if df.empty:
        return pd.DataFrame(columns=["open_ms", "close_ms", "open", "high", "low", "close", "volume"])
    if "close_ms" not in df.columns:
        df["close_ms"] = df["open_ms"].astype(np.int64) + MS_PER_HOUR - 1
    df = df.drop_duplicates(subset=["open_ms"], keep="last").sort_values("open_ms").reset_index(drop=True)
    return df[["open_ms", "close_ms", "open", "high", "low", "close", "volume"]]


def _normalize_funding_df(rows: Sequence[dict[str, Any]] | pd.DataFrame) -> pd.DataFrame:
    if isinstance(rows, pd.DataFrame):
        df = rows.copy()
    else:
        parsed: list[dict[str, float | int]] = []
        for r in rows:
            if not isinstance(r, dict):
                continue
            try:
                ts = int(r["time"] if "time" in r else r["ts_ms"])
                fr = float(r["fundingRate"] if "fundingRate" in r else r["funding_rate"])
            except (KeyError, TypeError, ValueError) as exc:
                note_degraded(__name__, "parse_funding_row", exc)
                continue
            if ts <= 0 or not math.isfinite(fr):
                continue
            nearest_h = int(round(ts / MS_PER_HOUR)) * MS_PER_HOUR
            hour_ms = nearest_h if abs(ts - nearest_h) <= 300_000 else (ts // MS_PER_HOUR) * MS_PER_HOUR
            parsed.append({"ts_ms": hour_ms, "funding_rate": fr})
        df = pd.DataFrame(parsed)

    if df.empty:
        return pd.DataFrame(columns=["ts_ms", "funding_rate"])
    df = df.drop_duplicates(subset=["ts_ms"], keep="last").sort_values("ts_ms").reset_index(drop=True)
    return df[["ts_ms", "funding_rate"]]


def fetch_hypercore_candles_1h(
    client: httpx.Client,
    coin: str,
    start_ms: int,
    end_ms: int,
    *,
    cache_dir: Path | None = None,
    info_url: str = DEFAULT_HL_INFO_URL,
    fresh_ttl_ms: int = 4 * MS_PER_HOUR,
    tail_only: bool = False,
) -> pd.DataFrame:
    """Fetch HyperCore 1h candles with incremental per-coin parquet caching."""
    cache_path = cache_dir / "candles" / f"{_safe_coin_filename(coin)}.parquet" if cache_dir else None
    cached = _normalize_candles_df(pd.read_parquet(cache_path)) if (cache_path and cache_path.is_file()) else _normalize_candles_df([])

    fetch_start = int(start_ms)
    if not cached.empty:
        min_ts = int(cached["open_ms"].min())
        max_ts = int(cached["open_ms"].max())
        covers_start = True if tail_only else (min_ts <= fetch_start + 24 * MS_PER_HOUR)
        is_fresh = max_ts >= int(end_ms) - fresh_ttl_ms
        if covers_start and is_fresh:
            return cached[(cached["open_ms"] >= start_ms) & (cached["open_ms"] <= end_ms)].reset_index(drop=True)
        if covers_start:
            fetch_start = max(fetch_start, max_ts - 6 * MS_PER_HOUR)

    raw = _post_hl_info(
        client,
        info_url,
        {
            "type": "candleSnapshot",
            "req": {"coin": coin, "interval": "1h", "startTime": fetch_start, "endTime": int(end_ms)},
        },
    )
    if isinstance(raw, list) and raw:
        fetched = _normalize_candles_df(raw)
        combined = _normalize_candles_df(pd.concat([cached, fetched], ignore_index=True)) if not cached.empty else fetched
        if cache_path is not None and not combined.empty:
            _write_parquet_atomic(combined, cache_path)
    else:
        combined = cached
    if combined.empty:
        return combined
    return combined[(combined["open_ms"] >= start_ms) & (combined["open_ms"] <= end_ms)].reset_index(drop=True)


def fetch_hypercore_funding_1h(
    client: httpx.Client,
    coin: str,
    start_ms: int,
    end_ms: int,
    *,
    cache_dir: Path | None = None,
    info_url: str = DEFAULT_HL_INFO_URL,
    fresh_ttl_ms: int = 4 * MS_PER_HOUR,
    max_pages: int = 16,
    tail_only: bool = False,
) -> pd.DataFrame:
    """Fetch paginated HyperCore hourly fundingHistory with incremental parquet caching.

    Pages come oldest first, so a page that fails cuts off the newest hours. Such a history is returned for this run,
    marked in ``attrs["incomplete"]``, and never cached: the next run would take it for a full one.
    """
    cache_path = cache_dir / "funding" / f"{_safe_coin_filename(coin)}.parquet" if cache_dir else None
    cached = _normalize_funding_df(pd.read_parquet(cache_path)) if (cache_path and cache_path.is_file()) else _normalize_funding_df([])

    cursor = int(start_ms)
    effective_max_pages = max(1, int(max_pages))
    if not cached.empty:
        min_ts = int(cached["ts_ms"].min())
        max_ts = int(cached["ts_ms"].max())
        covers_start = True if tail_only else (min_ts <= cursor + 24 * MS_PER_HOUR)
        is_fresh = max_ts >= int(end_ms) - fresh_ttl_ms
        if tail_only:
            holes = np.empty(0, dtype=np.int64)
            tail_cursor = max(cursor, max_ts - 6 * MS_PER_HOUR)
            gap_hours = max(0, (int(end_ms) - tail_cursor) // MS_PER_HOUR + 1)
            needed_pages = max(2, math.ceil(gap_hours / 500))
            effective_max_pages = min(effective_max_pages, needed_pages)
        else:
            # Caches written before this check hold cut-off histories with a hole behind the last page: fill it.
            hours = cached.loc[cached["ts_ms"] >= cursor, "ts_ms"].to_numpy(dtype=np.int64)
            holes = np.flatnonzero(np.diff(hours) > 24 * MS_PER_HOUR)
        if covers_start and is_fresh and not len(holes):
            return cached[(cached["ts_ms"] >= start_ms) & (cached["ts_ms"] <= end_ms)].reset_index(drop=True)
        if covers_start:
            if not tail_only and len(holes):
                hours = cached.loc[cached["ts_ms"] >= cursor, "ts_ms"].to_numpy(dtype=np.int64)
                cursor = max(cursor, int(hours[holes[0]]) - 6 * MS_PER_HOUR)
            else:
                cursor = max(cursor, max_ts - 6 * MS_PER_HOUR)

    incomplete = False
    new_rows: list[dict[str, Any]] = []
    for page_idx in range(effective_max_pages):
        if cursor >= int(end_ms):
            break
        chunk = _post_hl_info(
            client,
            info_url,
            {"type": "fundingHistory", "coin": coin, "startTime": cursor, "endTime": int(end_ms)},
        )
        if not isinstance(chunk, list):
            incomplete = True
            note_degraded(__name__, "funding_history_page", RuntimeError(f"{coin}: no answer, newest hours are missing"))
            break
        if not chunk:
            break
        new_rows.extend(r for r in chunk if isinstance(r, dict))
        last_ts = max(int(r.get("time", 0)) for r in chunk if isinstance(r, dict))
        if len(chunk) < 500 or last_ts <= cursor:
            break
        cursor = last_ts + 1
        if page_idx == effective_max_pages - 1 and cursor < int(end_ms) - fresh_ttl_ms:
            incomplete = True
            note_degraded(__name__, "funding_history_exhausted", RuntimeError(f"{coin}: page budget exhausted before end_ms"))

    if new_rows:
        fetched = _normalize_funding_df(new_rows)
        combined = _normalize_funding_df(pd.concat([cached, fetched], ignore_index=True)) if not cached.empty else fetched
        if cache_path is not None and not combined.empty and not incomplete:
            _write_parquet_atomic(combined, cache_path)
    else:
        combined = cached
    out = combined[(combined["ts_ms"] >= start_ms) & (combined["ts_ms"] <= end_ms)].reset_index(drop=True)
    out.attrs["incomplete"] = incomplete
    return out


def fetch_hypercore_universe_panel(
    coins: Sequence[str],
    *,
    start_ms: int,
    end_ms: int,
    cfg: CrowdCentConfig,
    http_client: httpx.Client | None = None,
    max_workers: int = 4,
    include_funding: bool = True,
    tail_only: bool = False,
) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame]]:
    """Concurrently fetch BTC plus all target coins' 1h candles and optional funding history."""
    unique_coins = list(dict.fromkeys(["BTC", *(str(c).strip() for c in coins if str(c).strip())]))
    owns_client = http_client is None
    client = http_client if http_client is not None else make_client(timeout=20.0)
    candles_by_coin: dict[str, pd.DataFrame] = {}
    funding_by_coin: dict[str, pd.DataFrame] = {}

    def _fetch_one(coin: str) -> tuple[str, pd.DataFrame, pd.DataFrame]:
        c_df = fetch_hypercore_candles_1h(
            client,
            coin,
            start_ms,
            end_ms,
            cache_dir=cfg.hypercore_cache_dir,
            info_url=cfg.hl_info_url,
            tail_only=tail_only,
        )
        f_df = (
            fetch_hypercore_funding_1h(
                client,
                coin,
                start_ms,
                end_ms,
                cache_dir=cfg.hypercore_cache_dir,
                info_url=cfg.hl_info_url,
                tail_only=tail_only,
            )
            if include_funding
            else _normalize_funding_df([])
        )
        return coin, c_df, f_df

    try:
        workers = max(1, min(int(max_workers), len(unique_coins)))
        if workers == 1:
            for coin in unique_coins:
                c, c_df, f_df = _fetch_one(coin)
                if not c_df.empty:
                    candles_by_coin[c] = c_df
                if not f_df.empty:
                    funding_by_coin[c] = f_df
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = {pool.submit(_fetch_one, coin): coin for coin in unique_coins}
                for fut in as_completed(futures):
                    c, c_df, f_df = fut.result()
                    if not c_df.empty:
                        candles_by_coin[c] = c_df
                    if not f_df.empty:
                        funding_by_coin[c] = f_df
    finally:
        if owns_client:
            client.close()
    return candles_by_coin, funding_by_coin


def _build_btc_hourly_returns(btc_candles: pd.DataFrame) -> pd.Series:
    if btc_candles.empty:
        return pd.Series(dtype=np.float64)
    c = _normalize_candles_df(btc_candles)
    ts = c["open_ms"].to_numpy(dtype=np.int64)
    close = c["close"].to_numpy(dtype=np.float64)
    log_c = np.log(close)
    ret = np.full(len(c), np.nan, dtype=np.float64)
    if len(c) > 1:
        contiguous = (ts[1:] - ts[:-1]) == MS_PER_HOUR
        ret[1:] = np.where(contiguous, log_c[1:] - log_c[:-1], np.nan)
    return pd.Series(ret, index=pd.Index(ts, name="open_ms"), name="btc_ret")


def compute_coin_daily_features(
    coin: str,
    candles_df: pd.DataFrame,
    funding_df: pd.DataFrame | None,
    btc_hourly_ret: pd.Series,
    dates_utc: Sequence[pd.Timestamp],
    cfg: CrowdCentConfig,
) -> pd.DataFrame:
    """Compute strictly causal daily features for ``coin`` at each UTC 00:00 cutoff.

    Strict causality invariant: for each date ``d``, only closed hourly candles with
    ``open_ms + MS_PER_HOUR <= cutoff_ms`` (equivalently ``close_ms <= cutoff_ms``)
    and funding settlements with ``ts_ms <= cutoff_ms`` are visible.
    """
    empty_cols = ["id", "date", *HYPERCORE_FEATURE_COLS]
    if candles_df.empty or not dates_utc:
        return pd.DataFrame(columns=empty_cols)

    c = _normalize_candles_df(candles_df)
    if c.empty:
        return pd.DataFrame(columns=empty_cols)

    cutoff_dates = [pd.Timestamp(d).tz_localize(None).normalize() for d in dates_utc]
    cutoff_ms_list = [int(d.value // 1_000_000) for d in cutoff_dates]

    # Build contiguous hourly grid up to max cutoff so rolling windows are exact
    min_open = int(c["open_ms"].min())
    max_open = max(int(c["open_ms"].max()), max(cutoff_ms_list) - MS_PER_HOUR)
    if min_open > max_open:
        return pd.DataFrame(columns=empty_cols)

    idx_ms = pd.Index(np.arange(min_open, max_open + 1, MS_PER_HOUR, dtype=np.int64), name="open_ms")
    df = c.set_index("open_ms").reindex(idx_ms)

    close = df["close"].astype(np.float64)
    high = df["high"].astype(np.float64)
    low = df["low"].astype(np.float64)
    vol_usd = df["volume"].astype(np.float64) * close

    log_close = pd.Series(np.log(close.where(close > 0.0).to_numpy(dtype=np.float64)), index=idx_ms)
    ret_1h = log_close.diff()

    # Align BTC returns
    btc_r = btc_hourly_ret.reindex(idx_ms).astype(np.float64)
    if coin == "BTC":
        beta_7d = pd.Series(1.0, index=idx_ms, dtype=np.float64)
        resid_1h = pd.Series(0.0, index=idx_ms, dtype=np.float64)
    else:
        lb_beta = max(48, int(cfg.beta_lookback_hours))
        cov_rb = ret_1h.rolling(lb_beta, min_periods=24).cov(btc_r)
        var_b = btc_r.rolling(lb_beta, min_periods=24).var()
        beta_raw = cov_rb / var_b.replace(0.0, np.nan)
        beta_7d = beta_raw.clip(lower=0.0, upper=3.0).fillna(1.0)
        resid_1h = ret_1h - beta_7d * btc_r

    lb_rvol = max(48, int(cfg.rvol_lookback_hours))
    min_rvol = max(48, lb_rvol // 3)
    rvol_14d = ret_1h.rolling(lb_rvol, min_periods=48).std()
    vol_72h = ret_1h.rolling(72, min_periods=24).std().clip(lower=0.002)

    # Inverted Amihud illiquidity: -mean_336h(|ret_1h| / log1p(vol_usd))
    log_vol = pd.Series(np.log1p(vol_usd.clip(lower=0.0).to_numpy(dtype=np.float64)), index=idx_ms)
    amihud_bar = ret_1h.abs() / log_vol.replace(0.0, np.nan)
    amihud_14d = -amihud_bar.rolling(lb_rvol, min_periods=min_rvol).mean()

    # 14d hourly return skewness
    skew_14d = ret_1h.rolling(lb_rvol, min_periods=min_rvol).skew().clip(-10.0, 10.0)

    # 14d upside/downside hourly semivariance ratio
    pos_r2 = ret_1h.clip(lower=0.0).pow(2)
    neg_r2 = ret_1h.clip(upper=0.0).pow(2)
    up_sv = pos_r2.rolling(lb_rvol, min_periods=min_rvol).mean()
    dn_sv = neg_r2.rolling(lb_rvol, min_periods=min_rvol).mean()
    upside_vol_ratio_14d = 0.5 * np.log((up_sv + 1e-10) / (dn_sv + 1e-10))

    # Frog-in-the-Pan (FIP) smooth residual drift over 14d
    ret336_resid = resid_1h.rolling(lb_rvol, min_periods=min_rvol).sum()
    pos_frac_r = (resid_1h > 0.0).astype(np.float64).where(resid_1h.notna()).rolling(lb_rvol, min_periods=min_rvol).mean()
    neg_frac_r = (resid_1h < 0.0).astype(np.float64).where(resid_1h.notna()).rolling(lb_rvol, min_periods=min_rvol).mean()
    fip_14d = np.sign(ret336_resid) * (pos_frac_r - neg_frac_r)

    # 30d drawdown, 30d idiosyncratic residual return, and strictly causal listing-age proxy
    lb_30d = 720
    min_30d = 240
    roll_max_30d = close.rolling(lb_30d, min_periods=min_30d).max()
    drawdown_30d = (close / roll_max_30d.replace(0.0, np.nan)) - 1.0
    ret_30d_resid = resid_1h.rolling(lb_30d, min_periods=min_30d).sum()
    age_days = np.maximum(0.0, (idx_ms.to_numpy(dtype=np.int64) - min_open) / float(MS_PER_DAY))
    listing_age_log = pd.Series(np.log1p(age_days), index=idx_ms, dtype=np.float64)

    # 1. CLV pressure (14d mean of hourly (2C - H - L) / (H - L))
    rng = high - low
    clv_bar = ((2.0 * close - high - low) / rng.where(rng > 1e-12)).clip(-1.0, 1.0)
    lb_clv = max(48, int(cfg.clv_lookback_hours))
    clv_14d = clv_bar.rolling(lb_clv, min_periods=max(48, lb_clv // 3)).mean()

    # 2. US Institutional Session Momentum (13:00-21:00 UTC residual returns / vol_72h)
    hours_utc = ((idx_ms.to_numpy(dtype=np.int64) // MS_PER_HOUR) % 24).astype(np.int32)
    us_mask = (hours_utc >= int(cfg.us_session_start_utc)) & (hours_utc < int(cfg.us_session_end_utc))
    us_resid = resid_1h.where(us_mask, 0.0)
    us_cnt = pd.Series(us_mask.astype(np.float64), index=idx_ms) * resid_1h.notna().astype(np.float64)
    lb_us = max(48, int(cfg.us_session_lookback_hours))
    min_us = max(16, int((lb_us * (cfg.us_session_end_utc - cfg.us_session_start_utc) / 24.0) * 0.5))
    us_sum = us_resid.rolling(lb_us, min_periods=min_us).sum()
    us_valid = us_cnt.rolling(lb_us, min_periods=1).sum() >= min_us
    us_session_14d = (us_sum / vol_72h).where(us_valid)

    # 3. Vol-Surge: log((MA_12h(vol_usd) + 1) / max(1, MA_168h(vol_usd)))
    vs_short = max(2, int(cfg.vol_surge_short_hours))
    vs_long = max(vs_short * 2, int(cfg.vol_surge_long_hours))
    ma_vs_s = vol_usd.rolling(vs_short, min_periods=max(3, vs_short // 2)).mean()
    ma_vs_l = vol_usd.rolling(vs_long, min_periods=max(24, vs_long // 2)).mean()
    vol_surge = np.log((ma_vs_s + 1.0) / ma_vs_l.clip(lower=1.0))

    # 4. Multi-Horizon Variance Ratio on BTC-residual hourly returns
    lb_vr = max(48, int(cfg.vr_lookback_hours))
    min_vr = max(48, lb_vr // 3)
    var_1h = resid_1h.rolling(lb_vr, min_periods=min_vr).var()
    vr_parts: list[pd.Series] = []
    for k_h in cfg.vr_horizons:
        k = int(k_h)
        if k < 2:
            continue
        r_k = resid_1h.rolling(k, min_periods=k).sum()
        var_k = r_k.rolling(lb_vr, min_periods=min_vr).var()
        ratio_k = (var_k / (float(k) * var_1h.replace(0.0, np.nan))).clip(lower=0.1, upper=4.0)
        vr_parts.append(np.log(ratio_k))
    vr_14d = (sum(vr_parts) / float(len(vr_parts))) if vr_parts else pd.Series(np.nan, index=idx_ms)

    # 5. Funding-derived features (NFRC_30d, Level 14d, Shock 8h-168h, Pos Frac 14d, Trend 72h-720h)
    nfrc_30d = pd.Series(np.nan, index=idx_ms, dtype=np.float64)
    funding_level_14d = pd.Series(np.nan, index=idx_ms, dtype=np.float64)
    funding_shock = pd.Series(np.nan, index=idx_ms, dtype=np.float64)
    funding_pos_frac_14d = pd.Series(np.nan, index=idx_ms, dtype=np.float64)
    funding_trend_30d = pd.Series(np.nan, index=idx_ms, dtype=np.float64)

    if funding_df is not None and not funding_df.empty:
        f_norm = _normalize_funding_df(funding_df)
        if not f_norm.empty:
            # Map closing-hour funding settlement (ts_ms = open_ms + 1h) onto candle open_ms index
            f_series = pd.Series(
                f_norm["funding_rate"].to_numpy(dtype=np.float64),
                index=pd.Index(f_norm["ts_ms"].to_numpy(dtype=np.int64) - MS_PER_HOUR, name="open_ms"),
            ).reindex(idx_ms)

            lb_fl = max(48, int(cfg.funding_level_lookback_hours))
            min_fl = max(48, lb_fl // 3)
            funding_level_14d = -f_series.rolling(lb_fl, min_periods=min_fl).sum()
            funding_pos_frac_14d = -(f_series > 0.0).astype(np.float64).where(f_series.notna()).rolling(
                lb_fl, min_periods=min_fl
            ).mean()
            ma_f_72h = f_series.rolling(72, min_periods=24).mean()
            ma_f_720h = f_series.rolling(720, min_periods=240).mean()
            funding_trend_30d = -(ma_f_72h - ma_f_720h)

            fs_s = max(2, int(cfg.funding_shock_short_hours))
            fs_l = max(fs_s * 2, int(cfg.funding_shock_long_hours))
            ma_fs_s = f_series.rolling(fs_s, min_periods=max(2, fs_s // 2)).mean()
            ma_fs_l = f_series.rolling(fs_l, min_periods=24).mean()
            funding_shock = -(ma_fs_s - ma_fs_l)

            if coin != "BTC":
                nfrc_h = max(2, int(cfg.nfrc_horizon_hours))
                lb_nfrc = max(120, int(cfg.nfrc_lookback_hours))
                min_nfrc = max(120, lb_nfrc // 3)
                r_win = resid_1h.rolling(nfrc_h, min_periods=nfrc_h).sum()
                f_win = f_series.rolling(nfrc_h, min_periods=nfrc_h).sum()
                corr_rf = r_win.rolling(lb_nfrc, min_periods=min_nfrc).corr(f_win)
                nfrc_30d = -corr_rf.clip(-1.0, 1.0)

    feat_frame = pd.DataFrame(
        {
            "hl_nfrc_30d": nfrc_30d,
            "hl_vr_14d": vr_14d,
            "hl_clv_14d": clv_14d,
            "hl_us_session_14d": us_session_14d,
            "hl_vol_surge_12_168": vol_surge,
            "hl_funding_level_14d": funding_level_14d,
            "hl_funding_shock_8_168": funding_shock,
            "hl_btc_beta_7d": beta_7d,
            "hl_rvol_14d": rvol_14d,
            "hl_amihud_14d": amihud_14d,
            "hl_skew_14d": skew_14d,
            "hl_upside_vol_ratio_14d": upside_vol_ratio_14d,
            "hl_funding_pos_frac_14d": funding_pos_frac_14d,
            "hl_fip_14d": fip_14d,
            "hl_drawdown_30d": drawdown_30d,
            "hl_ret_30d_resid": ret_30d_resid,
            "hl_listing_age_log": listing_age_log,
            "hl_funding_trend_30d": funding_trend_30d,
        },
        index=idx_ms,
    )

    # Sample strictly at last closed hour before cutoff UTC 00:00 (open_ms == cutoff_ms - MS_PER_HOUR)
    sample_open_ms = [cm - MS_PER_HOUR for cm in cutoff_ms_list]
    sampled = feat_frame.reindex(sample_open_ms).reset_index(drop=True)
    sampled.insert(0, "date", cutoff_dates)
    sampled.insert(0, "id", coin)
    return sampled


def rank_normalize_feature_panel(
    df: pd.DataFrame,
    feature_cols: Sequence[str] = HYPERCORE_FEATURE_COLS,
    *,
    date_col: str = "date",
) -> pd.DataFrame:
    """Cross-sectional percentile rank into ``[0, 1]`` per date with neutral ``0.5`` NaN fill."""
    out = df.copy()
    cols = [c for c in feature_cols if c in out.columns]
    if out.empty or not cols:
        return out
    ranked = out.groupby(date_col)[cols].rank(pct=True, method="average")
    out[cols] = ranked.fillna(0.5).clip(0.0, 1.0)
    return out


def build_hypercore_feature_panel(
    coins: Sequence[str],
    dates_utc: Sequence[pd.Timestamp],
    *,
    cfg: CrowdCentConfig,
    candles_by_coin: dict[str, pd.DataFrame],
    funding_by_coin: dict[str, pd.DataFrame],
    normalize: bool = True,
) -> pd.DataFrame:
    """Build cross-sectional daily feature panel for all coins across ``dates_utc``."""
    btc_ret = _build_btc_hourly_returns(candles_by_coin.get("BTC", pd.DataFrame()))
    frames: list[pd.DataFrame] = []
    for coin in coins:
        c_df = candles_by_coin.get(coin)
        if c_df is None or c_df.empty:
            continue
        f_df = funding_by_coin.get(coin)
        one = compute_coin_daily_features(coin, c_df, f_df, btc_ret, dates_utc, cfg)
        if not one.empty:
            frames.append(one)
    if not frames:
        return pd.DataFrame(columns=["id", "date", *HYPERCORE_FEATURE_COLS])
    panel = pd.concat(frames, ignore_index=True)
    panel["date"] = pd.to_datetime(panel["date"]).dt.tz_localize(None).dt.normalize()
    if normalize:
        panel = rank_normalize_feature_panel(panel, HYPERCORE_FEATURE_COLS, date_col="date")
    return panel.sort_values(["date", "id"]).reset_index(drop=True)
