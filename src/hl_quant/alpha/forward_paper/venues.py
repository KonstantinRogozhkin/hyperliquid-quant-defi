"""Read-only public market-data collectors for C3 4-venue forward paper tracker.

Uses ``hl_quant.common.http.make_client`` exclusively and degrades gracefully per venue
without failing the tick if one external exchange is temporarily unavailable.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
import logging
from pathlib import Path
import time
from typing import Any

import pandas as pd

from hl_quant.alpha.forward_paper.c3_signal import C3_4V_VENUES, DEFAULT_UNIVERSE
from hl_quant.alpha.forward_paper.goal100_catalog import all_required_hl_coins, all_required_yf_tickers
from hl_quant.alpha.forward_paper.market_feeds import (
    fetch_hl_ext_4h_cached,
    fetch_hl_ext_daily_cached,
    fetch_lst_carry_snapshot,
    fetch_yf_daily_cached,
    write_parquet_atomic,
)
from hl_quant.cex_perp_public import fetch_bybit_live_quotes
from hl_quant.common.degradation import note_degraded
from hl_quant.common.http import make_client
from hl_quant.data.uw_feed import NON_US_EQUITY_COLLISIONS

logger = logging.getLogger("hl_quant.alpha.forward_paper.venues")

HL_INFO_URL = "https://api.hyperliquid.xyz/info"
# 0.005% an hour is 44% a year. Below it the rate barely moves between two ticks and the last one stands for all hours.
HOT_FUNDING_HOURLY = 5e-5
MAX_HOT_FUNDING_COINS = 25  # one ``fundingHistory`` request each, on the rate limit shared by the whole worker
_KRAKEN_ALIASES: dict[str, str] = {"BTC": "XXBTZUSD", "ETH": "XETHZUSD", "LTC": "XLTCZUSD", "DOGE": "XDGUSD", "ETC": "XETCZUSD"}


@dataclass(frozen=True, slots=True)
class MarketSnapshot:
    """Point-in-time read-only bundle fetched once per 4h forward-paper tick."""

    marks: dict[str, float]
    funding_hourly: dict[str, float]
    perp_daily: pd.DataFrame
    venue_daily: pd.DataFrame
    venue_health: dict[str, dict[str, Any]]
    hl_funding_hourly: pd.DataFrame = field(
        default_factory=lambda: pd.DataFrame(columns=["hour_utc", "coin", "funding_rate", "premium"])
    )
    hl_perp_4h: pd.DataFrame = field(
        default_factory=lambda: pd.DataFrame(columns=["bar_utc", "coin", "close", "volume", "quote_vol"])
    )
    cex_funding_8h: pd.DataFrame = field(
        default_factory=lambda: pd.DataFrame(columns=["time_utc", "coin", "funding_rate", "venue"])
    )
    deribit_dvol: pd.DataFrame = field(
        default_factory=lambda: pd.DataFrame(columns=["day", "currency", "close"])
    )
    hip3_marks: dict[str, float] = field(default_factory=dict)
    hip3_funding_hourly: dict[str, float] = field(default_factory=dict)
    yf_daily: pd.DataFrame = field(
        default_factory=lambda: pd.DataFrame(columns=["day", "ticker", "open", "high", "low", "close", "volume"])
    )
    yf_marks: dict[str, float] = field(default_factory=dict)
    hl_ext_daily: pd.DataFrame = field(
        default_factory=lambda: pd.DataFrame(columns=["day", "coin", "open", "high", "low", "close", "volume", "quote_vol", "num_trades"])
    )
    hl_all_marks: dict[str, float] = field(default_factory=dict)
    hl_all_funding_hourly: dict[str, float] = field(default_factory=dict)
    bybit_marks: dict[str, float] = field(default_factory=dict)
    bybit_funding_hourly: dict[str, float] = field(default_factory=dict)
    lst_apy: dict[str, float] = field(default_factory=dict)
    # Funding settlements of held coins outside the core list. Only the accrual reads them: signals built on
    # ``hl_funding_hourly`` must not depend on what the book happens to hold.
    held_funding_hourly: pd.DataFrame = field(
        default_factory=lambda: pd.DataFrame(columns=["hour_utc", "coin", "funding_rate", "premium"])
    )


def _utc_day(ts_ms: int | float) -> pd.Timestamp:
    return pd.Timestamp(int(ts_ms), unit="ms", tz="UTC").floor("D")


def _fetch_hl_all_contexts(client: Any) -> tuple[dict[str, float], dict[str, float], dict[str, float]]:
    resp = client.post(HL_INFO_URL, json={"type": "metaAndAssetCtxs"})
    resp.raise_for_status()
    payload = resp.json()
    universe = payload[0].get("universe", [])
    ctxs = payload[1] if len(payload) > 1 else []
    marks: dict[str, float] = {}
    funding: dict[str, float] = {}
    day_vols: dict[str, float] = {}
    for meta, ctx in zip(universe, ctxs, strict=False):
        name = str(meta.get("name") or "")
        if not name:
            continue
        px = float(ctx.get("markPx") or ctx.get("midPx") or 0.0)
        if px > 0.0:
            marks[name] = px
        funding[name] = float(ctx.get("funding") or 0.0)
        day_vols[name] = float(ctx.get("dayNtlVlm") or 0.0)
    return marks, funding, day_vols


def _fetch_bybit_perp_snapshot(client: Any) -> tuple[dict[str, float], dict[str, float], dict[str, Any]]:
    """Fetch zero-key Bybit v5 linear perp marks and 1h-normalized funding keyed by ``bybit:<COIN>``."""
    try:
        quotes = fetch_bybit_live_quotes(client)
        marks = {f"bybit:{coin}": float(q.mark_px) for coin, q in quotes.items() if q.mark_px > 0.0}
        funding = {f"bybit:{coin}": float(q.funding_rate_h) for coin, q in quotes.items()}
        return marks, funding, {"status": "ok" if marks else "degraded", "coins": len(marks)}
    except Exception as exc:
        note_degraded(__name__, "fetch_bybit_perp_snapshot", exc)
        return {}, {}, {"status": "error", "error": type(exc).__name__}


def _fetch_hl_contexts(client: Any, coins: Sequence[str]) -> tuple[dict[str, float], dict[str, float]]:
    all_marks, all_funding, _ = _fetch_hl_all_contexts(client)
    wanted = set(coins)
    return {k: v for k, v in all_marks.items() if k in wanted}, {k: v for k, v in all_funding.items() if k in wanted}


def _fetch_hl_perp_daily(client: Any, coins: Sequence[str], start_ms: int, end_ms: int) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for coin in coins:
        try:
            resp = client.post(
                HL_INFO_URL,
                json={"type": "candleSnapshot", "req": {"coin": coin, "interval": "1d", "startTime": start_ms, "endTime": end_ms}},
            )
            resp.raise_for_status()
            candles = resp.json() or []
            for c in candles:
                close_px = float(c.get("c") or 0.0)
                vol = float(c.get("v") or 0.0)
                if close_px <= 0.0:
                    continue
                rows.append({"day": _utc_day(c["t"]), "coin": coin, "close": close_px, "volume": vol, "quote_vol": vol * close_px})
        except Exception as exc:
            logger.debug("HL daily candle skipped for %s: %s", coin, exc)
    return pd.DataFrame(rows, columns=["day", "coin", "close", "volume", "quote_vol"])


def _fetch_coinbase_coin(client: Any, coin: str, start_iso: str, end_iso: str) -> list[dict[str, Any]]:
    resp = client.get(
        f"https://api.exchange.coinbase.com/products/{coin}-USD/candles",
        params={"granularity": 86400, "start": start_iso, "end": end_iso},
    )
    if resp.status_code == 404:
        return []
    resp.raise_for_status()
    out: list[dict[str, Any]] = []
    for row in resp.json() or []:
        if len(row) < 6:
            continue
        ts_s, _low, _high, _open, close_px, vol = row[:6]
        c_val = float(close_px)
        v_val = float(vol)
        if v_val > 0.0 and c_val > 0.0:
            out.append({"day": _utc_day(float(ts_s) * 1000.0), "venue": "coinbase", "coin": coin, "volume": v_val, "quote_vol": v_val * c_val})
    return out


def _fetch_kraken_coin(client: Any, coin: str, since_s: int) -> list[dict[str, Any]]:
    pair = _KRAKEN_ALIASES.get(coin, f"{coin}USD")
    resp = client.get("https://api.kraken.com/0/public/OHLC", params={"pair": pair, "interval": 1440, "since": since_s})
    resp.raise_for_status()
    body = resp.json() or {}
    if body.get("error"):
        return []
    result = body.get("result") or {}
    key = next((k for k in result if k != "last"), None)
    if not key:
        return []
    out: list[dict[str, Any]] = []
    for row in result.get(key) or []:
        if len(row) < 7:
            continue
        ts_s = float(row[0])
        c_val = float(row[4])
        v_val = float(row[6])
        if v_val > 0.0 and c_val > 0.0:
            out.append({"day": _utc_day(ts_s * 1000.0), "venue": "kraken", "coin": coin, "volume": v_val, "quote_vol": v_val * c_val})
    return out


def _fetch_upbit_coin(client: Any, coin: str, count: int) -> list[dict[str, Any]]:
    resp = client.get(
        "https://api.upbit.com/v1/candles/days",
        params={"market": f"KRW-{coin}", "count": max(1, min(200, count))},
    )
    if resp.status_code == 404:
        return []
    resp.raise_for_status()
    out: list[dict[str, Any]] = []
    for row in resp.json() or []:
        dt_str = str(row.get("candle_date_time_utc") or "")
        if not dt_str:
            continue
        day = pd.Timestamp(dt_str[:10], tz="UTC")
        v_val = float(row.get("candle_acc_trade_volume") or 0.0)
        q_val = float(row.get("candle_acc_trade_price") or 0.0)
        if v_val > 0.0 and q_val > 0.0:
            out.append({"day": day, "venue": "upbit", "coin": coin, "volume": v_val, "quote_vol": q_val})
    return out


def _retry_after_seconds(resp: Any, default: float = 2.0) -> float:
    raw = (getattr(resp, "headers", None) or {}).get("Retry-After")
    if raw is None:
        return default
    try:
        val = float(str(raw).strip())
    except (TypeError, ValueError):
        return default
    return min(5.0, max(0.5, val))


def _fetch_bitfinex_coin(
    client: Any,
    coin: str,
    start_ms: int,
    end_ms: int,
    limit: int,
    *,
    retry_sleep: Callable[[float], None] = time.sleep,
) -> list[dict[str, Any]]:
    sym = f"t{coin}USD" if len(coin) <= 3 else f"t{coin}:USD"
    url = f"https://api-pub.bitfinex.com/v2/candles/trade:1D:{sym}/hist"
    params = {"start": start_ms, "end": end_ms, "limit": max(1, min(100, limit)), "sort": 1}
    resp = client.get(url, params=params)
    if resp.status_code == 429:
        retry_sleep(_retry_after_seconds(resp))
        resp = client.get(url, params=params)
    if resp.status_code in (400, 404):
        return []
    resp.raise_for_status()
    out: list[dict[str, Any]] = []
    for row in resp.json() or []:
        if not isinstance(row, list) or len(row) < 6:
            continue
        ts_ms, _open, close_px, _high, _low, vol = row[:6]
        c_val = float(close_px)
        v_val = float(vol)
        if v_val > 0.0 and c_val > 0.0:
            out.append({"day": _utc_day(ts_ms), "venue": "bitfinex", "coin": coin, "volume": v_val, "quote_vol": v_val * c_val})
    return out


def _fetch_hl_funding_history(
    client: Any,
    coins: Sequence[str],
    start_ms: int,
    end_ms: int,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    ok_coins = 0
    err_coins = 0
    last_err: str | None = None
    for coin in coins:
        try:
            resp = client.post(
                HL_INFO_URL,
                json={"type": "fundingHistory", "coin": coin, "startTime": start_ms, "endTime": end_ms},
            )
            resp.raise_for_status()
            items = resp.json() or []
            coin_rows = 0
            for item in items:
                if not isinstance(item, dict):
                    continue
                t_ms = item.get("time")
                fr = item.get("fundingRate")
                if t_ms is None or fr is None:
                    continue
                prem_raw = item.get("premium")
                prem_val = float(prem_raw) if prem_raw is not None else float("nan")
                rows.append(
                    {
                        "hour_utc": pd.Timestamp(int(t_ms), unit="ms", tz="UTC").floor("h"),
                        "coin": coin,
                        "funding_rate": float(fr),
                        "premium": prem_val,
                    }
                )
                coin_rows += 1
            if coin_rows > 0:
                ok_coins += 1
        except Exception as exc:
            err_coins += 1
            status_code = getattr(getattr(exc, "response", None), "status_code", None)
            last_err = f"{type(exc).__name__}({status_code})" if status_code is not None else type(exc).__name__
    df = pd.DataFrame(rows, columns=["hour_utc", "coin", "funding_rate", "premium"])
    status = "ok" if ok_coins >= 8 else ("degraded" if ok_coins > 0 else "down")
    return df, {"status": status, "coins_ok": ok_coins, "coins_err": err_coins, "last_error": last_err}


def _fetch_hl_perp_4h(
    client: Any,
    coins: Sequence[str],
    start_ms: int,
    end_ms: int,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    ok_coins = 0
    err_coins = 0
    last_err: str | None = None
    for coin in coins:
        try:
            resp = client.post(
                HL_INFO_URL,
                json={"type": "candleSnapshot", "req": {"coin": coin, "interval": "4h", "startTime": start_ms, "endTime": end_ms}},
            )
            resp.raise_for_status()
            candles = resp.json() or []
            coin_rows = 0
            for c in candles:
                close_px = float(c.get("c") or 0.0)
                vol = float(c.get("v") or 0.0)
                if close_px <= 0.0:
                    continue
                rows.append(
                    {
                        "bar_utc": pd.Timestamp(int(c["t"]), unit="ms", tz="UTC").floor("4h"),
                        "coin": coin,
                        "close": close_px,
                        "volume": vol,
                        "quote_vol": vol * close_px,
                    }
                )
                coin_rows += 1
            if coin_rows > 0:
                ok_coins += 1
        except Exception as exc:
            err_coins += 1
            status_code = getattr(getattr(exc, "response", None), "status_code", None)
            last_err = f"{type(exc).__name__}({status_code})" if status_code is not None else type(exc).__name__
    df = pd.DataFrame(rows, columns=["bar_utc", "coin", "close", "volume", "quote_vol"])
    status = "ok" if ok_coins >= 8 else ("degraded" if ok_coins > 0 else "down")
    return df, {"status": status, "coins_ok": ok_coins, "coins_err": err_coins, "last_error": last_err}


def _fetch_cex_funding_8h(
    client: Any,
    coins: Sequence[str],
    start_ms: int,
    end_ms: int,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    ok_coins = 0
    err_coins = 0
    last_err: str | None = None
    venue_used = "binance"
    for coin in coins:
        sym = f"{coin}USDT"
        fetched = False
        try:
            resp = client.get(
                "https://fapi.binance.com/fapi/v1/fundingRate",
                params={"symbol": sym, "startTime": start_ms, "endTime": end_ms, "limit": 20},
            )
            if resp.status_code not in (403, 451):
                resp.raise_for_status()
                items = resp.json() or []
                for item in items:
                    if isinstance(item, dict) and item.get("fundingTime") is not None and item.get("fundingRate") is not None:
                        rows.append(
                            {
                                "time_utc": pd.Timestamp(int(item["fundingTime"]), unit="ms", tz="UTC"),
                                "coin": coin,
                                "funding_rate": float(item["fundingRate"]),
                                "venue": "binance",
                            }
                        )
                        fetched = True
        except Exception as exc:
            status_code = getattr(getattr(exc, "response", None), "status_code", None)
            last_err = f"{type(exc).__name__}({status_code})" if status_code is not None else type(exc).__name__

        if not fetched:
            try:
                resp = client.get(
                    "https://api.bybit.com/v5/market/funding/history",
                    params={"category": "linear", "symbol": sym, "limit": 10},
                )
                resp.raise_for_status()
                items = ((resp.json() or {}).get("result") or {}).get("list") or []
                for item in items:
                    if isinstance(item, dict) and item.get("fundingRateTimestamp") and item.get("fundingRate") is not None:
                        t_ms = int(item["fundingRateTimestamp"])
                        if start_ms <= t_ms <= end_ms:
                            rows.append(
                                {
                                    "time_utc": pd.Timestamp(t_ms, unit="ms", tz="UTC"),
                                    "coin": coin,
                                    "funding_rate": float(item["fundingRate"]),
                                    "venue": "bybit",
                                }
                            )
                            fetched = True
                            venue_used = "bybit"
            except Exception as exc:
                err_coins += 1
                status_code = getattr(getattr(exc, "response", None), "status_code", None)
                last_err = f"{type(exc).__name__}({status_code})" if status_code is not None else type(exc).__name__
        if fetched:
            ok_coins += 1
    df = pd.DataFrame(rows, columns=["time_utc", "coin", "funding_rate", "venue"])
    status = "ok" if ok_coins >= 8 else ("degraded" if ok_coins > 0 else "down")
    return df, {"status": status, "coins_ok": ok_coins, "coins_err": err_coins, "venue": venue_used, "last_error": last_err}


def _fetch_deribit_dvol(
    client: Any,
    start_ms: int,
    end_ms: int,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    last_err: str | None = None
    try:
        resp = client.get(
            "https://www.deribit.com/api/v2/public/get_volatility_index_data",
            params={"currency": "BTC", "start_timestamp": start_ms, "end_timestamp": end_ms, "resolution": "1D"},
        )
        resp.raise_for_status()
        data = ((resp.json() or {}).get("result") or {}).get("data") or []
        for bar in data:
            if isinstance(bar, list) and len(bar) >= 5:
                rows.append({"day": _utc_day(bar[0]), "currency": "BTC", "close": float(bar[4])})
    except Exception as exc:
        status_code = getattr(getattr(exc, "response", None), "status_code", None)
        last_err = f"{type(exc).__name__}({status_code})" if status_code is not None else type(exc).__name__
    df = pd.DataFrame(rows, columns=["day", "currency", "close"])
    return df, {"status": "ok" if not df.empty else "down", "rows": len(df), "last_error": last_err}


def _fetch_hl_hip3_contexts(client: Any) -> tuple[dict[str, float], dict[str, float], dict[str, Any]]:
    marks: dict[str, float] = {}
    funding: dict[str, float] = {}
    last_err: str | None = None
    try:
        resp = client.post(HL_INFO_URL, json={"type": "metaAndAssetCtxs", "dex": "xyz"})
        resp.raise_for_status()
        payload = resp.json()
        universe = payload[0].get("universe", []) if isinstance(payload, list) and payload else []
        ctxs = payload[1] if isinstance(payload, list) and len(payload) > 1 else []
        for meta, ctx in zip(universe, ctxs, strict=False):
            raw_name = str(meta.get("name") or "")
            base = raw_name.split(":", 1)[1].upper() if ":" in raw_name else raw_name.upper()
            if not base or base in NON_US_EQUITY_COLLISIONS:
                continue
            px = float(ctx.get("markPx") or ctx.get("midPx") or 0.0)
            if px <= 0.0:
                continue
            sym = f"xyz:{base}"
            marks[sym] = px
            funding[sym] = float(ctx.get("funding") or 0.0)
    except Exception as exc:
        status_code = getattr(getattr(exc, "response", None), "status_code", None)
        last_err = f"{type(exc).__name__}({status_code})" if status_code is not None else type(exc).__name__
    status = "ok" if len(marks) >= 6 else ("degraded" if marks else "down")
    return marks, funding, {"status": status, "symbols_ok": len(marks), "last_error": last_err}


def _merge_parquet_cache(
    cache_file: Path,
    new_df: pd.DataFrame,
    *,
    time_col: str,
    dedup_cols: list[str],
    keep_days: int,
    now_utc: datetime,
    empty_cols: list[str],
) -> pd.DataFrame:
    cached_df = pd.DataFrame(columns=empty_cols)
    if cache_file.is_file():
        try:
            cached_df = pd.read_parquet(cache_file)
            if not cached_df.empty and time_col in cached_df.columns:
                cached_df[time_col] = pd.to_datetime(cached_df[time_col], utc=True)
        except Exception as exc:
            logger.warning("Failed reading forward-paper cache %s: %s", cache_file, exc)
            cached_df = pd.DataFrame(columns=empty_cols)
    if new_df.empty:
        return cached_df
    fresh = new_df.copy()
    fresh[time_col] = pd.to_datetime(fresh[time_col], utc=True)
    combined = pd.concat([cached_df, fresh], ignore_index=True) if not cached_df.empty else fresh
    combined = combined.drop_duplicates(subset=dedup_cols, keep="last").sort_values(dedup_cols)
    keep_from = pd.Timestamp(now_utc).floor("D") - pd.Timedelta(days=keep_days)
    combined = combined[combined[time_col] >= keep_from].reset_index(drop=True)
    try:
        write_parquet_atomic(combined, cache_file)
    except Exception as exc:
        logger.warning("Failed writing forward-paper cache %s: %s", cache_file, exc)
    return combined


def fetch_market_snapshot(
    cache_path: Path,
    *,
    now_utc: datetime,
    coins: Sequence[str] = DEFAULT_UNIVERSE,
    cold_lookback_days: int = 60,
    warm_lookback_days: int = 7,
    timeout_s: float = 12.0,
    bitfinex_delay_s: float = 0.25,
    held_funding: Mapping[str, float] | None = None,
) -> MarketSnapshot:
    """Fetch HL contexts/daily/4h/funding + CEX funding + Deribit DVOL + HIP-3 + 4 spot venues.

    ``held_funding`` maps the held perps to their funding rate on the previous tick.
    """
    now = now_utc.astimezone(timezone.utc)
    cached_df = pd.DataFrame(columns=["day", "venue", "coin", "volume", "quote_vol"])
    if cache_path.is_file():
        try:
            cached_df = pd.read_parquet(cache_path)
            if not cached_df.empty:
                cached_df["day"] = pd.to_datetime(cached_df["day"], utc=True).dt.floor("D")
        except Exception as exc:
            logger.warning("Failed reading forward-paper venue cache %s: %s", cache_path, exc)
            cached_df = pd.DataFrame(columns=["day", "venue", "coin", "volume", "quote_vol"])

    cache_dir = cache_path.parent
    lookback_days = warm_lookback_days if len(cached_df) >= 200 else cold_lookback_days
    fund_lookback_days = 2 if (cache_dir / "hl_funding_cache.parquet").is_file() else 16
    bar4h_lookback_days = 3 if (cache_dir / "hl_perp_4h_cache.parquet").is_file() else 14
    start_dt = (now - timedelta(days=lookback_days)).replace(hour=0, minute=0, second=0, microsecond=0)
    hl_start_dt = (now - timedelta(days=max(lookback_days, 75))).replace(hour=0, minute=0, second=0, microsecond=0)
    fund_start_ms = int((now - timedelta(days=fund_lookback_days)).timestamp() * 1000.0)
    bar4h_start_ms = int((now - timedelta(days=bar4h_lookback_days)).timestamp() * 1000.0)
    cex_start_ms = int((now - timedelta(hours=48)).timestamp() * 1000.0)
    dvol_start_ms = int((now - timedelta(days=45)).timestamp() * 1000.0)
    start_ms = int(start_dt.timestamp() * 1000.0)
    hl_start_ms = int(hl_start_dt.timestamp() * 1000.0)
    end_ms = int(now.timestamp() * 1000.0)
    since_s = int(start_dt.timestamp())
    start_iso = start_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    end_iso = now.strftime("%Y-%m-%dT%H:%M:%SZ")

    new_rows: list[dict[str, Any]] = []
    venue_health: dict[str, dict[str, Any]] = {}
    hl_fund_new = pd.DataFrame(columns=["hour_utc", "coin", "funding_rate", "premium"])
    hl_4h_new = pd.DataFrame(columns=["bar_utc", "coin", "close", "volume", "quote_vol"])
    cex_fund_new = pd.DataFrame(columns=["time_utc", "coin", "funding_rate", "venue"])
    dvol_new = pd.DataFrame(columns=["day", "currency", "close"])
    hip3_marks: dict[str, float] = {}
    hip3_funding: dict[str, float] = {}
    hl_all_marks: dict[str, float] = {}
    hl_all_funding: dict[str, float] = {}
    hl_day_vols: dict[str, float] = {}

    with make_client(timeout=timeout_s, retries=1) as client:
        hl_all_marks, hl_all_funding, hl_day_vols = _fetch_hl_all_contexts(client)
        wanted_core = set(coins)
        marks = {k: v for k, v in hl_all_marks.items() if k in wanted_core}
        funding = {k: v for k, v in hl_all_funding.items() if k in wanted_core}

        def _run_spot_venue(venue: str) -> tuple[str, list[dict[str, Any]], dict[str, Any]]:
            v_rows: list[dict[str, Any]] = []
            ok_coins = 0
            err_coins = 0
            last_err: str | None = None
            for idx, coin in enumerate(coins):
                try:
                    if venue == "coinbase":
                        rows = _fetch_coinbase_coin(client, coin, start_iso, end_iso)
                    elif venue == "kraken":
                        rows = _fetch_kraken_coin(client, coin, since_s)
                    elif venue == "upbit":
                        rows = _fetch_upbit_coin(client, coin, lookback_days + 2)
                    else:
                        if idx > 0 and bitfinex_delay_s > 0.0:
                            time.sleep(bitfinex_delay_s)
                        rows = _fetch_bitfinex_coin(client, coin, start_ms, end_ms, lookback_days + 5)
                    if rows:
                        v_rows.extend(rows)
                        ok_coins += 1
                except Exception as exc:
                    err_coins += 1
                    status_code = getattr(getattr(exc, "response", None), "status_code", None)
                    last_err = f"{type(exc).__name__}({status_code})" if status_code is not None else type(exc).__name__
            status = "ok" if ok_coins >= 5 else ("degraded" if ok_coins > 0 else "down")
            return venue, v_rows, {"status": status, "coins_ok": ok_coins, "coins_err": err_coins, "last_error": last_err}

        top_active = [k for k, _ in sorted(hl_day_vols.items(), key=lambda kv: kv[1], reverse=True)[:155]]
        ext_hl_coins = sorted((set(all_required_hl_coins()) | set(top_active)) & set(hl_all_marks)) if hl_all_marks else list(all_required_hl_coins())
        ext_4h_coins = top_active[:36] if top_active else list(coins)[:36]
        rate_now_or_before = {
            c: max(abs(prev), abs(hl_all_funding[c])) for c, prev in (held_funding or {}).items() if c in hl_all_funding and c not in wanted_core
        }
        hot_coins = sorted((c for c, r in rate_now_or_before.items() if r >= HOT_FUNDING_HOURLY), key=lambda c: -rate_now_or_before[c])

        def _run_hl_lane() -> tuple[
            pd.DataFrame,
            tuple[pd.DataFrame, dict[str, Any]],
            tuple[pd.DataFrame, dict[str, Any]],
            tuple[dict[str, float], dict[str, float], dict[str, Any]],
            tuple[pd.DataFrame, dict[str, Any]],
            pd.DataFrame,
            pd.DataFrame,
        ]:
            # Keep all api.hyperliquid.xyz requests in one lane to avoid per-IP 429 rate limits.
            p_d = _fetch_hl_perp_daily(client, coins, hl_start_ms, end_ms)
            hf = _fetch_hl_funding_history(client, coins, fund_start_ms, end_ms)
            h4 = _fetch_hl_perp_4h(client, coins, bar4h_start_ms, end_ms)
            h3 = _fetch_hl_hip3_contexts(client)
            h1e = fetch_hl_ext_daily_cached(cache_dir, ext_hl_coins, now_utc=now)
            h4e = fetch_hl_ext_4h_cached(cache_dir, ext_4h_coins, now_utc=now)
            hot = _fetch_hl_funding_history(client, hot_coins[:MAX_HOT_FUNDING_COINS], cex_start_ms, end_ms)[0]
            return p_d, hf, h4, h3, h1e, h4e, hot

        with ThreadPoolExecutor(max_workers=9) as pool:
            f_hl = pool.submit(_run_hl_lane)
            f_cex = pool.submit(_fetch_cex_funding_8h, client, coins, cex_start_ms, end_ms)
            f_bybit = pool.submit(_fetch_bybit_perp_snapshot, client)
            f_dvol = pool.submit(_fetch_deribit_dvol, client, dvol_start_ms, end_ms)
            f_spots = [pool.submit(_run_spot_venue, v) for v in C3_4V_VENUES]
            f_yf = pool.submit(fetch_yf_daily_cached, cache_dir, all_required_yf_tickers(), now_utc=now)
            f_lst = pool.submit(fetch_lst_carry_snapshot, cache_dir, now_utc=now)

            perp_daily, (hl_fund_new, hl_health), (hl_4h_new, _), (hip3_marks, hip3_funding, hip3_health), (hl_ext_daily, hlext_health), hl_ext_4h, hot_funding = f_hl.result()
            venue_health["hyperliquid"] = hl_health
            venue_health["hip3"] = hip3_health
            venue_health["hl_ext"] = hlext_health
            cex_fund_new, venue_health["binance"] = f_cex.result()
            bybit_marks, bybit_funding, venue_health["bybit"] = f_bybit.result()
            dvol_new, venue_health["deribit"] = f_dvol.result()
            for fs in f_spots:
                v_name, v_rows, v_health = fs.result()
                new_rows.extend(v_rows)
                venue_health[v_name] = v_health
            yf_daily, yf_marks, venue_health["yahoo"] = f_yf.result()
            lst_apy = f_lst.result()

    if new_rows:
        new_df = pd.DataFrame(new_rows)
        new_df["day"] = pd.to_datetime(new_df["day"], utc=True).dt.floor("D")
        combined = pd.concat([cached_df, new_df], ignore_index=True) if not cached_df.empty else new_df
        combined = combined.drop_duplicates(subset=["day", "venue", "coin"], keep="last").sort_values(["day", "venue", "coin"])
        keep_from = pd.Timestamp(now).floor("D") - pd.Timedelta(days=120)
        combined = combined[combined["day"] >= keep_from].reset_index(drop=True)
        write_parquet_atomic(combined, cache_path)
    else:
        combined = cached_df

    hl_funding_hourly = _merge_parquet_cache(
        cache_dir / "hl_funding_cache.parquet",
        hl_fund_new,
        time_col="hour_utc",
        dedup_cols=["hour_utc", "coin"],
        keep_days=21,
        now_utc=now,
        empty_cols=["hour_utc", "coin", "funding_rate", "premium"],
    )
    hl_perp_4h = _merge_parquet_cache(
        cache_dir / "hl_perp_4h_cache.parquet",
        hl_4h_new,
        time_col="bar_utc",
        dedup_cols=["bar_utc", "coin"],
        keep_days=21,
        now_utc=now,
        empty_cols=["bar_utc", "coin", "close", "volume", "quote_vol"],
    )
    cex_funding_8h = _merge_parquet_cache(
        cache_dir / "cex_funding_cache.parquet",
        cex_fund_new,
        time_col="time_utc",
        dedup_cols=["time_utc", "coin"],
        keep_days=60,
        now_utc=now,
        empty_cols=["time_utc", "coin", "funding_rate", "venue"],
    )
    deribit_dvol = _merge_parquet_cache(
        cache_dir / "deribit_dvol_cache.parquet",
        dvol_new,
        time_col="day",
        dedup_cols=["day", "currency"],
        keep_days=90,
        now_utc=now,
        empty_cols=["day", "currency", "close"],
    )

    # Merge Goal-100 cached 4H candles & record LST APY health. The candles downloaded on this tick come last: the
    # cached copy of the same bar may have been written before the bar closed.
    if not hl_ext_4h.empty:
        ext_4h = hl_ext_4h[["bar_utc", "coin", "close", "volume", "quote_vol"]]
        hl_perp_4h = (
            pd.concat([df for df in (hl_perp_4h, ext_4h, hl_4h_new) if not df.empty], ignore_index=True)
            .drop_duplicates(subset=["bar_utc", "coin"], keep="last")
            .sort_values(["bar_utc", "coin"])
            .reset_index(drop=True)
        )
    if lst_apy:
        venue_health["defillama"] = {"status": "ok", "pools_ok": len(lst_apy)}

    return MarketSnapshot(
        marks=marks,
        funding_hourly=funding,
        perp_daily=perp_daily,
        venue_daily=combined,
        venue_health=venue_health,
        hl_funding_hourly=hl_funding_hourly,
        hl_perp_4h=hl_perp_4h,
        cex_funding_8h=cex_funding_8h,
        deribit_dvol=deribit_dvol,
        hip3_marks=hip3_marks,
        hip3_funding_hourly=hip3_funding,
        yf_daily=yf_daily,
        yf_marks=yf_marks,
        hl_ext_daily=hl_ext_daily,
        hl_all_marks=hl_all_marks,
        hl_all_funding_hourly=hl_all_funding,
        bybit_marks=bybit_marks,
        bybit_funding_hourly=bybit_funding,
        lst_apy=lst_apy,
        held_funding_hourly=hot_funding,
    )
