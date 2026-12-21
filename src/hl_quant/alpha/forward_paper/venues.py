"""Read-only public market-data collectors for C3 4-venue forward paper tracker.

Uses ``hl_quant.common.http.make_client`` exclusively and degrades gracefully per venue
without failing the tick if one external exchange is temporarily unavailable.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import logging
from pathlib import Path
import time
from typing import Any

import pandas as pd

from hl_quant.alpha.forward_paper.c3_signal import C3_4V_VENUES, DEFAULT_UNIVERSE
from hl_quant.common.http import make_client

logger = logging.getLogger("hl_quant.alpha.forward_paper.venues")

HL_INFO_URL = "https://api.hyperliquid.xyz/info"
_KRAKEN_ALIASES: dict[str, str] = {"BTC": "XXBTZUSD", "ETH": "XETHZUSD", "LTC": "XLTCZUSD", "DOGE": "XDGUSD", "ETC": "XETCZUSD"}


@dataclass(frozen=True, slots=True)
class MarketSnapshot:
    """Point-in-time read-only bundle fetched once per 4h forward-paper tick."""

    marks: dict[str, float]
    funding_hourly: dict[str, float]
    perp_daily: pd.DataFrame
    venue_daily: pd.DataFrame
    venue_health: dict[str, dict[str, Any]]


def _utc_day(ts_ms: int | float) -> pd.Timestamp:
    return pd.Timestamp(int(ts_ms), unit="ms", tz="UTC").floor("D")


def _fetch_hl_contexts(client: Any, coins: Sequence[str]) -> tuple[dict[str, float], dict[str, float]]:
    resp = client.post(HL_INFO_URL, json={"type": "metaAndAssetCtxs"})
    resp.raise_for_status()
    payload = resp.json()
    universe = payload[0].get("universe", [])
    ctxs = payload[1] if len(payload) > 1 else []
    wanted = set(coins)
    marks: dict[str, float] = {}
    funding: dict[str, float] = {}
    for meta, ctx in zip(universe, ctxs, strict=False):
        name = str(meta.get("name") or "")
        if name not in wanted:
            continue
        px = float(ctx.get("markPx") or ctx.get("midPx") or 0.0)
        if px > 0.0:
            marks[name] = px
        funding[name] = float(ctx.get("funding") or 0.0)
    return marks, funding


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


def fetch_market_snapshot(
    cache_path: Path,
    *,
    now_utc: datetime,
    coins: Sequence[str] = DEFAULT_UNIVERSE,
    cold_lookback_days: int = 60,
    warm_lookback_days: int = 7,
    timeout_s: float = 12.0,
    bitfinex_delay_s: float = 0.25,
) -> MarketSnapshot:
    """Fetch HL contexts/daily candles + 4 external spot venues with incremental parquet cache."""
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

    lookback_days = warm_lookback_days if len(cached_df) >= 200 else cold_lookback_days
    start_dt = (now - timedelta(days=lookback_days)).replace(hour=0, minute=0, second=0, microsecond=0)
    hl_start_dt = (now - timedelta(days=max(lookback_days, 75))).replace(hour=0, minute=0, second=0, microsecond=0)
    start_ms = int(start_dt.timestamp() * 1000.0)
    hl_start_ms = int(hl_start_dt.timestamp() * 1000.0)
    end_ms = int(now.timestamp() * 1000.0)
    since_s = int(start_dt.timestamp())
    start_iso = start_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    end_iso = now.strftime("%Y-%m-%dT%H:%M:%SZ")

    new_rows: list[dict[str, Any]] = []
    venue_health: dict[str, dict[str, Any]] = {}

    with make_client(timeout=timeout_s, retries=1) as client:
        marks, funding = _fetch_hl_contexts(client, coins)
        perp_daily = _fetch_hl_perp_daily(client, coins, hl_start_ms, end_ms)

        for venue in C3_4V_VENUES:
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
                        new_rows.extend(rows)
                        ok_coins += 1
                except Exception as exc:
                    err_coins += 1
                    status_code = getattr(getattr(exc, "response", None), "status_code", None)
                    last_err = f"{type(exc).__name__}({status_code})" if status_code is not None else type(exc).__name__
            status = "ok" if ok_coins >= 5 else ("degraded" if ok_coins > 0 else "down")
            venue_health[venue] = {"status": status, "coins_ok": ok_coins, "coins_err": err_coins, "last_error": last_err}

    if new_rows:
        new_df = pd.DataFrame(new_rows)
        new_df["day"] = pd.to_datetime(new_df["day"], utc=True).dt.floor("D")
        combined = pd.concat([cached_df, new_df], ignore_index=True) if not cached_df.empty else new_df
        combined = combined.drop_duplicates(subset=["day", "venue", "coin"], keep="last").sort_values(["day", "venue", "coin"])
        # Keep trailing 120 days in cache to keep disk usage tiny.
        keep_from = pd.Timestamp(now).floor("D") - pd.Timedelta(days=120)
        combined = combined[combined["day"] >= keep_from].reset_index(drop=True)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        combined.to_parquet(cache_path, index=False)
    else:
        combined = cached_df

    return MarketSnapshot(
        marks=marks,
        funding_hourly=funding,
        perp_daily=perp_daily,
        venue_daily=combined,
        venue_health=venue_health,
    )
