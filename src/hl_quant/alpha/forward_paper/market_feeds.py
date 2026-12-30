"""Cached read-only public market data collectors for Goal-100 multi-market forward paper.

- Yahoo Finance v8 daily chart OHLCV cache (``yf_daily_cache.parquet``), refreshed after every
  UTC midnight and every 16h with a hard wall-clock budget so worker ticks never time out.
- Hyperliquid extended 1D & 4H caches (``hl_perp_1d_ext_cache.parquet``,
  ``hl_perp_4h_ext_cache.parquet``) refreshed after every closed daily / 4h bar.
- DeFiLlama LST staking APY snapshot (``lst_yields_cache.json``) refreshed every 12h UTC.

Uses ``hl_quant.common.http.make_client`` exclusively.
"""

from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import logging
import os
from pathlib import Path
import threading
from typing import Any
from urllib.parse import quote
import uuid

import pandas as pd

from hl_quant.common.degradation import note_degraded
from hl_quant.common.env import finzdata_api_key, finzdata_primary_market_feed
from hl_quant.common.http import make_client
from hl_quant.common.io import read_json_safe, write_json_atomic
from hl_quant.data.defillama import resolve_defillama_request
from hl_quant.data.finzdata_feed import fetch_finzdata_daily_bars_for_yf_tickers

logger = logging.getLogger("hl_quant.alpha.forward_paper.market_feeds")

HL_INFO_URL = "https://api.hyperliquid.xyz/info"
YF_CHART_URL = "https://query1.finance.yahoo.com/v8/finance/chart/{sym}"
DEFILLAMA_POOLS_URL = "https://yields.llama.fi/pools"
_YF_HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; HLQuantPaper/1.0)"}

YF_CACHE_NAME = "yf_daily_cache.parquet"
YF_META_NAME = "yf_daily_meta.json"
HL_EXT_1D_CACHE_NAME = "hl_perp_1d_ext_cache.parquet"
HL_EXT_1D_META_NAME = "hl_perp_1d_ext_meta.json"
HL_EXT_4H_CACHE_NAME = "hl_perp_4h_ext_cache.parquet"
HL_EXT_4H_META_NAME = "hl_perp_4h_ext_meta.json"
LST_CACHE_NAME = "lst_yields_cache.json"

_YF_COLS = ["day", "ticker", "open", "high", "low", "close", "volume"]
_HL1D_COLS = ["day", "coin", "open", "high", "low", "close", "volume", "quote_vol", "num_trades"]
_HL4H_COLS = ["bar_utc", "coin", "open", "high", "low", "close", "volume", "quote_vol"]


def write_parquet_atomic(df: pd.DataFrame, path: Path) -> None:
    """Write a DataFrame to parquet atomically via same-directory temp file + fsync + os.replace."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex}.tmp.parquet")
    try:
        df.to_parquet(tmp, index=False)
        with open(tmp, "rb+") as fh:
            os.fsync(fh.fileno())
        os.replace(tmp, target)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)


def _is_meta_fresh(meta_path: Path, now_utc: datetime, max_age_hours: float, *, bar: str | None = None) -> bool:
    """Whether the last refresh is younger than ``max_age_hours`` and, with ``bar``, saw the last closed bar closed.

    The age alone does not tell it: a cache of 20:50 is four hours old at 00:50 and holds yesterday's bar three hours
    short of its close, and the signals would read that bar as the finished day.
    """
    if not meta_path.is_file():
        return False
    doc = read_json_safe(meta_path)
    if not isinstance(doc, dict):
        return False
    raw = doc.get("last_refresh_utc")
    if not raw:
        return False
    try:
        last_dt = pd.Timestamp(str(raw))
        if last_dt.tzinfo is None:
            last_dt = last_dt.tz_localize("UTC")
        else:
            last_dt = last_dt.tz_convert("UTC")
        now_ts = pd.Timestamp(now_utc).tz_convert("UTC")
        if bar is not None and last_dt < now_ts.floor(bar):
            return False
        return (now_ts - last_dt).total_seconds() / 3600.0 < float(max_age_hours)
    except (TypeError, ValueError) as exc:
        logger.debug("Invalid meta timestamp in %s: %s", meta_path, exc)
        return False


def _write_meta(meta_path: Path, now_utc: datetime, extra: dict[str, Any]) -> None:
    payload = {"last_refresh_utc": now_utc.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), **extra}
    write_json_atomic(meta_path, payload)


def _fresh_symbols(df: pd.DataFrame, key: str, wanted: Sequence[str], now_utc: datetime, *, max_age_days: int) -> int:
    """Number of ``wanted`` symbols with at least five daily bars and the last one no older than ``max_age_days``."""
    if df.empty:
        return 0
    per_symbol = df.groupby(key)["day"].agg(["nunique", "max"]).reindex(list(wanted))
    oldest = pd.Timestamp(now_utc).tz_convert("UTC").floor("D") - pd.Timedelta(days=max_age_days)
    return int(((per_symbol["nunique"] >= 5) & (per_symbol["max"] >= oldest)).sum())


def _extract_yf_marks(df: pd.DataFrame) -> dict[str, float]:
    if df.empty or not {"day", "ticker", "close"}.issubset(df.columns):
        return {}
    latest = df.sort_values("day").groupby("ticker")["close"].last()
    out: dict[str, float] = {}
    for tk, val in latest.items():
        try:
            px = float(val)
        except (TypeError, ValueError) as exc:
            logger.debug("Skipping invalid YF mark for %s: %s", tk, exc)
            continue
        if px > 0.0:
            out[f"yf:{tk}"] = px
    return out


# Yahoo re-adjusts the whole history on a split or a dividend; a bar that moved more than this was re-adjusted.
_YF_READJUST_TOL = 1e-5


def _fetch_yf_consistent(client: Any, ticker: str, *, cold: bool, cached: pd.Series | None) -> tuple[list[dict[str, Any]], bool]:
    """Return ``(rows, full_history)`` for one ticker on a single price adjustment.

    The warm request covers ten days only. When its completed bars disagree with the cached ones (split, dividend) or
    do not overlap them, the cached tail belongs to another adjustment, and mixing both would leave a false jump in
    the series. The full history is loaded instead and replaces the cached one.
    """
    rows = _fetch_one_yf(client, ticker, cold=cold)
    if cold or not rows or cached is None:
        return rows, cold
    # The newest cached bar may have been written while the market was open: it changes without any adjustment.
    overlap = [(float(r["close"]), float(cached[r["day"]])) for r in rows if r["day"] in cached.index[:-1]]
    if overlap and all(abs(new / old - 1.0) <= _YF_READJUST_TOL for new, old in overlap):
        return rows, False
    return _fetch_one_yf(client, ticker, cold=True), True


def _fetch_one_yf(client: Any, ticker: str, *, cold: bool) -> list[dict[str, Any]]:
    url = YF_CHART_URL.format(sym=quote(ticker, safe=""))
    params = {"range": "2y" if cold else "10d", "interval": "1d"}
    resp = client.get(url, params=params, headers=_YF_HEADERS)
    if resp.status_code == 404:
        return []
    resp.raise_for_status()
    body = resp.json() or {}
    results = (body.get("chart") or {}).get("result") or []
    if not results:
        return []
    res = results[0]
    ts_list = res.get("timestamp") or []
    quote_list = ((res.get("indicators") or {}).get("quote") or [{}])[0]
    opens = quote_list.get("open") or []
    highs = quote_list.get("high") or []
    lows = quote_list.get("low") or []
    closes = quote_list.get("close") or []
    vols = quote_list.get("volume") or []
    adj_list = ((res.get("indicators") or {}).get("adjclose") or [{}])
    adjcloses = adj_list[0].get("adjclose") if adj_list and isinstance(adj_list[0], dict) else None

    rows: list[dict[str, Any]] = []
    for i, ts in enumerate(ts_list):
        if ts is None:
            continue
        c_raw = adjcloses[i] if (adjcloses is not None and i < len(adjcloses) and adjcloses[i] is not None) else (
            closes[i] if i < len(closes) else None
        )
        if c_raw is None:
            continue
        c_val = float(c_raw)
        if c_val <= 0.0:
            continue
        o_val = float(opens[i]) if i < len(opens) and opens[i] is not None else c_val
        h_val = float(highs[i]) if i < len(highs) and highs[i] is not None else c_val
        l_val = float(lows[i]) if i < len(lows) and lows[i] is not None else c_val
        v_val = float(vols[i]) if i < len(vols) and vols[i] is not None else 0.0
        rows.append(
            {
                "day": pd.Timestamp(int(ts), unit="s", tz="UTC").floor("D"),
                "ticker": ticker,
                "open": o_val,
                "high": h_val,
                "low": l_val,
                "close": c_val,
                "volume": max(0.0, v_val),
            }
        )
    return rows


def fetch_yf_daily_cached(
    cache_dir: Path,
    tickers: Sequence[str],
    *,
    now_utc: datetime,
    refresh_hours: float = 16.0,
    max_fetch_s: float = 45.0,
    max_workers: int = 12,
    timeout_s: float = 10.0,
) -> tuple[pd.DataFrame, dict[str, float], dict[str, Any]]:
    """Return ``(yf_daily_df, yf_marks, health)`` using a daily parquet cache and bounded parallel fetch."""
    cache_path = cache_dir / YF_CACHE_NAME
    meta_path = cache_dir / YF_META_NAME
    wanted = sorted({str(t) for t in tickers if t and str(t) != "CL=F"})
    cached_df = pd.DataFrame(columns=_YF_COLS)
    if cache_path.is_file():
        try:
            cached_df = pd.read_parquet(cache_path)
            if not cached_df.empty:
                cached_df["day"] = pd.to_datetime(cached_df["day"], utc=True, errors="coerce").dt.floor("D")
        except Exception as exc:
            logger.warning("Failed reading YF daily cache %s: %s", cache_path, exc)
            cached_df = pd.DataFrame(columns=_YF_COLS)

    counts = cached_df.groupby("ticker")["day"].nunique().to_dict() if not cached_df.empty else {}
    present = sum(1 for t in wanted if int(counts.get(t, 0)) >= 120)
    coverage_ok = bool(wanted) and (present / len(wanted)) >= 0.90
    todo = wanted
    if coverage_ok and _is_meta_fresh(meta_path, now_utc, refresh_hours, bar="D"):
        # A ticker that ends before most others was lost by the last refresh or is new in the list: its price is old.
        last_day = cached_df.groupby("ticker")["day"].max().reindex(wanted)
        usual = last_day.mode().iloc[0]
        todo = [t for t in wanted if not last_day[t] >= usual]
        if not todo:
            return (
                cached_df,
                _extract_yf_marks(cached_df),
                {"status": "ok", "tickers_ok": present, "tickers_total": len(wanted), "cached": True},
            )

    # Fetch missing/cold tickers first, then warm refresh for the rest within wall-clock budget.
    cold_set = {t for t in wanted if int(counts.get(t, 0)) < 120}
    ordered = sorted(todo, key=lambda t: (0 if t in cold_set else 1, t))
    history = {
        str(t): g.set_index("day")["close"].astype(float)
        for t, g in cached_df.dropna(subset=["day"]).drop_duplicates(["day", "ticker"], keep="last").sort_values("day").groupby("ticker")
    }
    new_rows: list[dict[str, Any]] = []
    reloaded: set[str] = set()
    ok_n = 0
    err_n = 0
    last_err: str | None = None
    finzdata_tickers_ok = 0

    fz_key = finzdata_api_key()
    budget_s = max(5.0, float(max_fetch_s))
    remaining_s = budget_s
    if ordered and finzdata_primary_market_feed(False) and fz_key:
        now_day = pd.Timestamp(now_utc).tz_convert("UTC").floor("D")
        start_fz = (now_day - pd.Timedelta(days=760)).strftime("%Y-%m-%d")
        end_fz = now_day.strftime("%Y-%m-%d")
        oldest_fresh = now_day - pd.Timedelta(days=5)
        fz_budget = min(budget_s * 0.5, 25.0)
        remaining_s = max(5.0, budget_s - fz_budget)
        try:
            fz_df = fetch_finzdata_daily_bars_for_yf_tickers(
                ordered,
                start_date=start_fz,
                end_date=end_fz,
                api_key=fz_key,
                timeout_s=min(timeout_s, fz_budget),
                max_total_s=fz_budget,
            )
        except Exception as exc:
            note_degraded(__name__, "fetch_finzdata_daily_bars", exc)
            fz_df = pd.DataFrame(columns=_YF_COLS)
        if not fz_df.empty:
            fz_df = fz_df.copy()
            fz_df["day"] = pd.to_datetime(fz_df["day"], utc=True, errors="coerce").dt.floor("D")
            fz_covered: set[str] = set()
            for tk, grp in fz_df.dropna(subset=["day"]).groupby("ticker"):
                tk_s = str(tk)
                max_day = grp["day"].max()
                n_days = int(grp["day"].nunique())
                cached_days = int(counts.get(tk_s, 0))
                if max_day < oldest_fresh:
                    continue
                if cached_days >= 120 and n_days < min(120, cached_days):
                    continue
                if cached_days > 0 and n_days < cached_days:
                    continue
                fz_covered.add(tk_s)
            if fz_covered:
                accepted = fz_df[fz_df["ticker"].astype(str).isin(fz_covered)]
                new_rows.extend({str(k): v for k, v in rec.items()} for rec in accepted.to_dict(orient="records"))
                reloaded.update(fz_covered)
                finzdata_tickers_ok = len(fz_covered)
                ok_n += finzdata_tickers_ok
                ordered = [tk for tk in ordered if tk not in fz_covered]

    with make_client(timeout=timeout_s, retries=1) as client:
        pool = ThreadPoolExecutor(max_workers=max(1, int(max_workers)))
        timed_out = False
        futs: dict[Any, str] = {
            pool.submit(_fetch_yf_consistent, client, tk, cold=(tk in cold_set), cached=history.get(tk)): tk
            for tk in ordered
        }
        try:
            for fut in as_completed(futs, timeout=remaining_s):
                tk = futs[fut]
                try:
                    rows, full_history = fut.result()
                    if rows:
                        new_rows.extend(rows)
                        ok_n += 1
                        if full_history:
                            reloaded.add(tk)
                except Exception as exc:
                    err_n += 1
                    code = getattr(getattr(exc, "response", None), "status_code", None)
                    last_err = f"{type(exc).__name__}({code})" if code is not None else type(exc).__name__
                    logger.debug("YF fetch skipped for %s: %s", tk, last_err)
        except TimeoutError as exc:
            timed_out = True
            logger.warning("YF daily fetch hit wall-clock budget (%.1fs): %s", max_fetch_s, exc)
            for fut in futs:
                if not fut.done():
                    fut.cancel()
        finally:
            pool.shutdown(wait=not timed_out, cancel_futures=timed_out)

    if new_rows:
        fresh = pd.DataFrame(new_rows, columns=_YF_COLS)
        fresh["day"] = pd.to_datetime(fresh["day"], utc=True, errors="coerce").dt.floor("D")
        kept_df = cached_df[~cached_df["ticker"].isin(reloaded)]
        combined = pd.concat([kept_df, fresh], ignore_index=True) if not kept_df.empty else fresh
        combined = combined.drop_duplicates(subset=["day", "ticker"], keep="last").sort_values(["day", "ticker"])
        keep_from = pd.Timestamp(now_utc).tz_convert("UTC").floor("D") - pd.Timedelta(days=760)
        combined = combined[combined["day"] >= keep_from].reset_index(drop=True)
        try:
            write_parquet_atomic(combined, cache_path)
        except Exception as exc:
            logger.warning("Failed writing YF daily cache %s: %s", cache_path, exc)
    else:
        combined = cached_df

    # A long history in the cache says nothing about this refresh: count tickers whose last bar is recent, and mark
    # the refresh as done only when the download itself went through, otherwise the next tick retries.
    # Five days cover a weekend with a holiday next to it.
    total_ok = _fresh_symbols(combined, "ticker", wanted, now_utc, max_age_days=5)
    complete = bool(wanted) and not timed_out and (ok_n / len(wanted)) >= 0.85 and (total_ok / len(wanted)) >= 0.85
    if complete:
        meta_extra: dict[str, Any] = {"tickers_ok": total_ok, "tickers_total": len(wanted)}
        if finzdata_tickers_ok > 0:
            meta_extra["finzdata_tickers"] = finzdata_tickers_ok
        _write_meta(meta_path, now_utc, meta_extra)

    status = "ok" if (wanted and total_ok / len(wanted) >= 0.80) else ("degraded" if total_ok > 0 else "down")
    health: dict[str, Any] = {
        "status": status,
        "tickers_ok": total_ok,
        "tickers_total": len(wanted),
        "fetched": ok_n,
        "errors": err_n,
        "last_error": last_err,
        "cached": False,
    }
    if finzdata_tickers_ok > 0:
        health["finzdata_tickers"] = finzdata_tickers_ok
    return (combined, _extract_yf_marks(combined), health)


def _fetch_one_hl_candle(
    client: Any,
    coin: str,
    interval: str,
    start_ms: int,
    end_ms: int,
) -> list[dict[str, Any]]:
    resp = client.post(
        HL_INFO_URL,
        json={"type": "candleSnapshot", "req": {"coin": coin, "interval": interval, "startTime": start_ms, "endTime": end_ms}},
    )
    resp.raise_for_status()
    candles = resp.json() or []
    out: list[dict[str, Any]] = []
    time_col = "day" if interval == "1d" else "bar_utc"
    floor_unit = "D" if interval == "1d" else "4h"
    for c in candles:
        c_val = float(c.get("c") or 0.0)
        if c_val <= 0.0:
            continue
        v_val = float(c.get("v") or 0.0)
        row: dict[str, Any] = {
            time_col: pd.Timestamp(int(c["t"]), unit="ms", tz="UTC").floor(floor_unit),
            "coin": coin,
            "open": float(c.get("o") or c_val),
            "high": float(c.get("h") or c_val),
            "low": float(c.get("l") or c_val),
            "close": c_val,
            "volume": v_val,
            "quote_vol": v_val * c_val,
        }
        if interval == "1d":
            row["num_trades"] = float(c.get("n") or 0.0)
        out.append(row)
    return out


def fetch_hl_ext_daily_cached(
    cache_dir: Path,
    coins: Sequence[str],
    *,
    now_utc: datetime,
    refresh_hours: float = 12.0,
    cold_days: int = 180,
    warm_days: int = 7,
    max_fetch_s: float = 45.0,
    max_workers: int = 3,
    timeout_s: float = 10.0,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Fetch extended Hyperliquid 1D OHLCV cache for Goal-100 crypto universes."""
    cache_path = cache_dir / HL_EXT_1D_CACHE_NAME
    meta_path = cache_dir / HL_EXT_1D_META_NAME
    wanted = sorted({str(c) for c in coins if c})
    cached_df = pd.DataFrame(columns=_HL1D_COLS)
    if cache_path.is_file():
        try:
            cached_df = pd.read_parquet(cache_path)
            if not cached_df.empty:
                cached_df["day"] = pd.to_datetime(cached_df["day"], utc=True, errors="coerce").dt.floor("D")
        except Exception as exc:
            logger.warning("Failed reading HL ext 1D cache %s: %s", cache_path, exc)
            cached_df = pd.DataFrame(columns=_HL1D_COLS)

    counts = cached_df.groupby("coin")["day"].nunique().to_dict() if not cached_df.empty else {}
    present = sum(1 for c in wanted if int(counts.get(c, 0)) >= 60)
    last_day = cached_df.groupby("coin")["day"].max().to_dict() if not cached_df.empty else {}
    today = pd.Timestamp(now_utc).tz_convert("UTC").floor("D")
    todo = wanted
    if wanted and (present / len(wanted)) >= 0.80 and _is_meta_fresh(meta_path, now_utc, refresh_hours, bar="D"):
        # The meta file speaks for most coins. One lost to a rate limit still ends on a bar read before its close.
        todo = [c for c in wanted if c not in last_day or last_day[c] < today]
        if not todo:
            return cached_df, {"status": "ok", "coins_ok": present, "coins_total": len(wanted), "cached": True}

    end_ms = int(now_utc.timestamp() * 1000.0)
    cold_start_ms = int((now_utc.timestamp() - cold_days * 86400.0) * 1000.0)
    warm_start_ms = int((now_utc.timestamp() - warm_days * 86400.0) * 1000.0)
    cold_set = {c for c in wanted if int(counts.get(c, 0)) < 60}
    # Oldest bars first: a refresh cut by the time budget or by 429 resumes where the last one stopped.
    ordered = sorted(todo, key=lambda c: (0 if c in cold_set else 1, last_day.get(c, pd.Timestamp.min.tz_localize("UTC")), c))
    new_rows: list[dict[str, Any]] = []
    loaded: set[str] = set()
    err_n = 0
    timed_out = False

    with make_client(timeout=timeout_s, retries=1) as client:
        # The second, short pass is for coins that a rate limit took out of the first one.
        for budget_s in (max(5.0, float(max_fetch_s)), 10.0):
            left = [c for c in ordered if c not in loaded]
            if not left or timed_out:
                break
            pool = ThreadPoolExecutor(max_workers=max(1, int(max_workers)))
            err_n = 0
            futs: dict[Any, str] = {
                pool.submit(
                    _fetch_one_hl_candle,
                    client,
                    coin,
                    "1d",
                    cold_start_ms if coin in cold_set else warm_start_ms,
                    end_ms,
                ): coin
                for coin in left
            }
            try:
                for fut in as_completed(futs, timeout=budget_s):
                    coin = futs[fut]
                    try:
                        rows = fut.result()
                        if rows:
                            new_rows.extend(rows)
                            loaded.add(coin)
                    except Exception as exc:
                        err_n += 1
                        logger.debug("HL ext 1D skipped for %s: %s", coin, type(exc).__name__)
            except TimeoutError as exc:
                timed_out = True
                logger.warning("HL ext 1D fetch hit wall-clock budget (%.1fs): %s", budget_s, exc)
                for fut in futs:
                    if not fut.done():
                        fut.cancel()
            finally:
                pool.shutdown(wait=not timed_out, cancel_futures=timed_out)
    ok_n = len(loaded)

    if new_rows:
        fresh = pd.DataFrame(new_rows, columns=_HL1D_COLS)
        fresh["day"] = pd.to_datetime(fresh["day"], utc=True, errors="coerce").dt.floor("D")
        combined = pd.concat([cached_df, fresh], ignore_index=True) if not cached_df.empty else fresh
        combined = combined.drop_duplicates(subset=["day", "coin"], keep="last").sort_values(["day", "coin"])
        keep_from = pd.Timestamp(now_utc).tz_convert("UTC").floor("D") - pd.Timedelta(days=240)
        combined = combined[combined["day"] >= keep_from].reset_index(drop=True)
        try:
            write_parquet_atomic(combined, cache_path)
        except Exception as exc:
            logger.warning("Failed writing HL ext 1D cache %s: %s", cache_path, exc)
    else:
        combined = cached_df

    # Perps trade around the clock, so a refreshed coin has today's bar. The refresh is done when most coins have it;
    # a failed download must not reset the clock on the strength of the cached history.
    total_ok = _fresh_symbols(combined, "coin", wanted, now_utc, max_age_days=1)
    refreshed = _fresh_symbols(combined, "coin", wanted, now_utc, max_age_days=0)
    if wanted and ok_n > 0 and refreshed / len(wanted) >= 0.70:
        _write_meta(meta_path, now_utc, {"coins_ok": total_ok, "coins_total": len(wanted)})

    status = "ok" if (wanted and total_ok / len(wanted) >= 0.70) else ("degraded" if total_ok > 0 else "down")
    return combined, {"status": status, "coins_ok": total_ok, "coins_total": len(wanted), "fetched": ok_n, "errors": err_n, "cached": False}


def fetch_hl_ext_4h_cached(
    cache_dir: Path,
    coins: Sequence[str],
    *,
    now_utc: datetime,
    refresh_hours: float = 4.0,
    cold_days: int = 25,
    warm_days: int = 3,
    max_fetch_s: float = 20.0,
    max_workers: int = 2,
    timeout_s: float = 10.0,
) -> pd.DataFrame:
    """Fetch extended Hyperliquid 4H OHLCV cache for Goal-100 session/microstructure alphas."""
    cache_path = cache_dir / HL_EXT_4H_CACHE_NAME
    meta_path = cache_dir / HL_EXT_4H_META_NAME
    wanted = sorted({str(c) for c in coins if c})[:40]
    cached_df = pd.DataFrame(columns=_HL4H_COLS)
    if cache_path.is_file():
        try:
            cached_df = pd.read_parquet(cache_path)
            if not cached_df.empty:
                cached_df["bar_utc"] = pd.to_datetime(cached_df["bar_utc"], utc=True, errors="coerce").dt.floor("4h")
        except Exception as exc:
            logger.warning("Failed reading HL ext 4H cache %s: %s", cache_path, exc)
            cached_df = pd.DataFrame(columns=_HL4H_COLS)

    if _is_meta_fresh(meta_path, now_utc, refresh_hours, bar="4h") and not cached_df.empty:
        return cached_df

    end_ms = int(now_utc.timestamp() * 1000.0)
    counts = cached_df.groupby("coin")["bar_utc"].nunique().to_dict() if not cached_df.empty else {}
    cold_set = {c for c in wanted if int(counts.get(c, 0)) < 60}
    new_rows: list[dict[str, Any]] = []

    with make_client(timeout=timeout_s, retries=1) as client:
        pool = ThreadPoolExecutor(max_workers=max(1, int(max_workers)))
        timed_out = False
        futs: dict[Any, str] = {
            pool.submit(
                _fetch_one_hl_candle,
                client,
                coin,
                "4h",
                int((now_utc.timestamp() - (cold_days if coin in cold_set else warm_days) * 86400.0) * 1000.0),
                end_ms,
            ): coin
            for coin in wanted
        }
        try:
            for fut in as_completed(futs, timeout=max(5.0, float(max_fetch_s))):
                coin = futs[fut]
                try:
                    rows = fut.result()
                    if rows:
                        new_rows.extend(rows)
                except Exception as exc:
                    logger.debug("HL ext 4H skipped for %s: %s", coin, type(exc).__name__)
        except TimeoutError as exc:
            timed_out = True
            logger.warning("HL ext 4H fetch hit wall-clock budget (%.1fs): %s", max_fetch_s, exc)
            for fut in futs:
                if not fut.done():
                    fut.cancel()
        finally:
            pool.shutdown(wait=not timed_out, cancel_futures=timed_out)

    if new_rows:
        fresh = pd.DataFrame(new_rows, columns=_HL4H_COLS)
        fresh["bar_utc"] = pd.to_datetime(fresh["bar_utc"], utc=True, errors="coerce").dt.floor("4h")
        combined = pd.concat([cached_df, fresh], ignore_index=True) if not cached_df.empty else fresh
        combined = combined.drop_duplicates(subset=["bar_utc", "coin"], keep="last").sort_values(["bar_utc", "coin"])
        keep_from = pd.Timestamp(now_utc).tz_convert("UTC").floor("D") - pd.Timedelta(days=30)
        combined = combined[combined["bar_utc"] >= keep_from].reset_index(drop=True)
        try:
            write_parquet_atomic(combined, cache_path)
            _write_meta(meta_path, now_utc, {"coins": len(wanted)})
        except Exception as exc:
            logger.warning("Failed writing HL ext 4H cache %s: %s", cache_path, exc)
        return combined
    return cached_df


def fetch_lst_carry_snapshot(
    cache_dir: Path,
    *,
    now_utc: datetime,
    refresh_hours: float = 12.0,
    timeout_s: float = 10.0,
) -> dict[str, float]:
    """Return annualized LST staking APYs (decimal, e.g. 0.032) for ETH (WBETH) and SOL (BNSOL)."""
    cache_path = cache_dir / LST_CACHE_NAME
    if _is_meta_fresh(cache_path, now_utc, refresh_hours):
        doc = read_json_safe(cache_path)
        if isinstance(doc, dict) and isinstance(doc.get("apy"), dict):
            return {str(k): float(v) for k, v in doc["apy"].items()}

    apy: dict[str, float] = {}
    try:
        with make_client(timeout=timeout_s, retries=1) as client:
            req_url, req_headers = resolve_defillama_request(DEFILLAMA_POOLS_URL)
            resp = client.get(req_url, headers=req_headers or None)
            resp.raise_for_status()
            pools = (resp.json() or {}).get("data") or []
            for p in pools:
                if not isinstance(p, dict):
                    continue
                proj = str(p.get("project") or "").lower()
                sym = str(p.get("symbol") or "").upper()
                val = p.get("apy")
                if val is None:
                    continue
                fval = float(val) / 100.0
                if not (0.0 <= fval <= 0.30):
                    continue
                if sym == "WBETH" and "binance" in proj and "ETH" not in apy:
                    apy["ETH"] = round(fval, 6)
                elif sym == "BNSOL" and "binance" in proj and "SOL" not in apy:
                    apy["SOL"] = round(fval, 6)
    except Exception as exc:
        logger.debug("DeFiLlama LST APY fetch skipped: %s", type(exc).__name__)

    if apy:
        try:
            cache_dir.mkdir(parents=True, exist_ok=True)
            _write_meta(cache_path, now_utc, {"apy": apy})
        except Exception as exc:
            logger.debug("Failed writing LST APY cache: %s", exc)
    return apy
