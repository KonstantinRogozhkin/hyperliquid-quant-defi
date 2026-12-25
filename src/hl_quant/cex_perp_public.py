"""Read-only collectors for public CEX perpetual funding and 1h klines (Binance, Bybit).

Same publication contract as :mod:`hl_quant.hyperliquid`
(raw pages + ``rows.parquet`` + hash manifest, atomic, idempotent). No keys,
no account endpoints. Rows use one schema across venues so the funding-arb
panel can join them:

* funding: ``venue, symbol, time_ms, time, funding_rate, available_at``
* klines:  ``venue, symbol, interval, open_time_ms, close_time_ms, open, high,
  low, close, volume, open_time, available_at``
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field, replace
import json
import math
import os
from pathlib import Path
import threading
import time
from typing import Any, Callable, Iterable

import httpx
from hl_quant.common.http import make_client
import pandas as pd

from hl_quant import cross_dex_scanner as cds

from hl_quant.common.io import dict_or_empty
from hl_quant.common.num import opt_finite_float
from hl_quant.data.phemex_public import DEFAULT_INTERVAL_H, funding_intervals_h
from hl_quant.hyperliquid import (
    RETRYABLE_STATUS,
    STATUS_COMPLETE,
    STATUS_EMPTY,
    STATUS_PARTIAL_HISTORY,
    Collected,
    HyperliquidError,
    current_time_ms,
)
from hl_quant.common.degradation import note_degraded

BINANCE_FAPI = "https://fapi.binance.com"
BYBIT_API = "https://api.bybit.com"
OKX_API = "https://www.okx.com"
GATE_API = "https://api.gateio.ws/api/v4/futures/usdt"
BITGET_API = "https://api.bitget.com/api/v2/mix/market"
MEXC_API = "https://contract.mexc.com/api/v1/contract"
KRAKEN_FUTURES_API = "https://futures.kraken.com/derivatives/api"
DERIBIT_API = "https://www.deribit.com/api/v2/public"
PHEMEX_API = "https://api.phemex.com"
HOUR_MS = 3_600_000
VENUES = ("binance", "bybit", "okx")
ALL_CEX_VENUES = (
    "binance",
    "bybit",
    "okx",
    "gate",
    "bitget",
    "mexc",
    "kraken_futures",
    "deribit_usdc",
    "phemex",
)

_GATE_QUANTO_LOCK = threading.Lock()
_GATE_QUANTO_CACHE: dict[Any, dict[str, float]] = {}
_MEXC_CSZ_LOCK = threading.Lock()
_MEXC_CSZ_CACHE: dict[Any, dict[str, float]] = {}

BINANCE_FUNDING_LIMIT = 1000
BINANCE_KLINE_LIMIT = 1500
BYBIT_FUNDING_LIMIT = 200
BYBIT_KLINE_LIMIT = 1000
OKX_FUNDING_LIMIT = 100
OKX_KLINE_LIMIT = 100


class CexDataError(HyperliquidError):
    """Terminal public CEX collector failure."""


@dataclass(slots=True)
class PublicGetClient:
    """Retrying GET client for public market-data endpoints."""

    base_url: str
    timeout_s: float = 20.0
    max_retries: int = 4
    backoff_s: float = 1.0
    transport: httpx.BaseTransport | None = None
    sleep: Callable[[float], None] = time.sleep
    _client: httpx.Client | None = field(default=None, init=False, repr=False)

    def __enter__(self) -> "PublicGetClient":
        return self

    def __exit__(self, *_exc: object) -> None:
        if self._client is not None:
            self._client.close()
            self._client = None

    def get(self, path: str, params: dict[str, Any]) -> Any:
        if self._client is None:
            self._client = make_client(base_url=self.base_url, timeout=self.timeout_s, transport=self.transport, retries=0)
        last_error = ""
        for attempt in range(self.max_retries + 1):
            try:
                response = self._client.get(path, params=params)
            except httpx.TransportError as exc:
                last_error = f"{type(exc).__name__}: {exc}"
            else:
                if response.status_code == 200:
                    try:
                        return response.json()
                    except ValueError as exc:
                        raise CexDataError(f"non-JSON response from {path}") from exc
                if response.status_code not in RETRYABLE_STATUS:
                    raise CexDataError(f"{path} rejected with HTTP {response.status_code}: {response.text[:200]}")
                last_error = f"HTTP {response.status_code}"
            if attempt < self.max_retries:
                self.sleep(self.backoff_s * (2**attempt))
        raise CexDataError(f"{path} failed after {self.max_retries + 1} attempts: {last_error}")


def default_client(venue: str) -> PublicGetClient:
    if venue == "binance":
        return PublicGetClient(BINANCE_FAPI)
    if venue == "bybit":
        return PublicGetClient(BYBIT_API)
    if venue == "okx":
        return PublicGetClient(OKX_API)
    raise CexDataError(f"unknown venue {venue!r}")


# --------------------------------------------------------------------------- funding


def collect_funding(
    client: PublicGetClient,
    venue: str,
    symbol: str,
    start_ms: int,
    end_ms: int,
    *,
    now_ms: int | None = None,
    max_pages: int = 10_000,
) -> Collected:
    observed = now_ms if now_ms is not None else current_time_ms()
    _check_window(start_ms, end_ms, observed)
    if venue == "binance":
        pages, events = _binance_funding(client, symbol, start_ms, end_ms, max_pages, observed_ms=observed)
    elif venue == "bybit":
        pages, events = _bybit_funding(client, symbol, start_ms, end_ms, max_pages)
    elif venue == "okx":
        pages, events = _okx_funding(client, symbol, start_ms, end_ms, max_pages)
    else:
        raise CexDataError(f"unknown venue {venue!r}")
    rows = pd.DataFrame(
        [{"venue": venue, "symbol": symbol, "time_ms": t, "funding_rate": r} for t, r in sorted(events.items())],
        columns=["venue", "symbol", "time_ms", "funding_rate"],
    )
    rows["time"] = pd.to_datetime(rows["time_ms"].astype("int64"), unit="ms", utc=True)
    rows["available_at"] = rows["time"]
    if rows.empty:
        status = STATUS_EMPTY
        truncated_start = False
    else:
        oldest_ms = int(rows["time_ms"].min())
        # Funding settles every 1h-8h; a gap > 24h after requested start_ms indicates provider history truncation (e.g. OKX).
        truncated_start = oldest_ms > start_ms + 24 * HOUR_MS
        status = STATUS_PARTIAL_HISTORY if truncated_start else STATUS_COMPLETE
    return Collected(
        dataset=f"{venue}_funding",
        params={"coin": symbol, "start_ms": start_ms, "end_ms": end_ms},
        pages=pages,
        rows=rows,
        status=status,
        observed_at_ms=observed,
        notes={"page_count": len(pages), "truncated_start": truncated_start},
        provider=venue,
    )


def _binance_funding(client, symbol, start_ms, end_ms, max_pages, *, observed_ms: int | None = None):
    pages: list[Any] = []
    events: dict[int, float] = {}
    cursor = start_ms
    query_end_ms = (
        min(observed_ms, end_ms + 59_999)
        if (observed_ms is not None and end_ms % HOUR_MS == 0 and observed_ms > end_ms)
        else end_ms
    )
    while True:
        _page_guard(pages, max_pages, symbol)
        page = client.get(
            "/fapi/v1/fundingRate",
            {"symbol": symbol, "startTime": cursor, "endTime": query_end_ms, "limit": BINANCE_FUNDING_LIMIT},
        )
        if not isinstance(page, list):
            raise CexDataError(f"binance fundingRate returned {type(page).__name__}")
        pages.append(page)
        for item in page:
            if item.get("symbol") != symbol:
                raise CexDataError(f"binance fundingRate returned {item.get('symbol')!r} for {symbol!r}")
            t = int(item["fundingTime"])
            canon_hour = (t // HOUR_MS) * HOUR_MS
            if start_ms <= t <= query_end_ms and start_ms <= canon_hour <= end_ms:
                events[t] = float(item["fundingRate"])
        if len(page) < BINANCE_FUNDING_LIMIT:
            break
        last = max(int(item["fundingTime"]) for item in page)
        if last >= query_end_ms or last < cursor:
            break
        cursor = last + 1
    return pages, events


def _bybit_funding(client, symbol, start_ms, end_ms, max_pages):
    # Bybit returns newest first; page backwards by moving endTime.
    pages: list[Any] = []
    events: dict[int, float] = {}
    cursor_end = end_ms
    while True:
        _page_guard(pages, max_pages, symbol)
        body = client.get(
            "/v5/market/funding/history",
            {"category": "linear", "symbol": symbol, "startTime": start_ms, "endTime": cursor_end, "limit": BYBIT_FUNDING_LIMIT},
        )
        page = _bybit_list(body, "funding/history")
        pages.append(body)
        for item in page:
            if item.get("symbol") != symbol:
                raise CexDataError(f"bybit funding returned {item.get('symbol')!r} for {symbol!r}")
            t = int(item["fundingRateTimestamp"])
            if start_ms <= t <= end_ms:
                events[t] = float(item["fundingRate"])
        if len(page) < BYBIT_FUNDING_LIMIT:
            break
        oldest = min(int(item["fundingRateTimestamp"]) for item in page)
        if oldest <= start_ms or oldest > cursor_end:
            break
        cursor_end = oldest - 1
    return pages, events


# --------------------------------------------------------------------------- klines


def collect_klines_1h(
    client: PublicGetClient,
    venue: str,
    symbol: str,
    start_ms: int,
    end_ms: int,
    *,
    now_ms: int | None = None,
    max_pages: int = 10_000,
    price_scale: float | None = None,
    hl_coin: str | None = None,
) -> Collected:
    """Closed 1h perp klines; the still-open bar is dropped."""
    observed = now_ms if now_ms is not None else current_time_ms()
    _check_window(start_ms, end_ms, observed)
    if venue == "binance":
        pages, bars = _binance_klines(client, symbol, start_ms, end_ms, max_pages)
    elif venue == "bybit":
        pages, bars = _bybit_klines(client, symbol, start_ms, end_ms, max_pages)
    elif venue == "okx":
        pages, bars = _okx_klines(client, symbol, start_ms, end_ms, max_pages, price_scale=price_scale, hl_coin=hl_coin)
    else:
        raise CexDataError(f"unknown venue {venue!r}")
    closed = [b for t, b in sorted(bars.items()) if start_ms <= t <= end_ms and b["close_time_ms"] < observed]
    rows = pd.DataFrame(
        [{"venue": venue, "symbol": symbol, "interval": "1h", **b} for b in closed],
        columns=["venue", "symbol", "interval", "open_time_ms", "close_time_ms", "open", "high", "low", "close", "volume"],
    )
    rows["open_time"] = pd.to_datetime(rows["open_time_ms"].astype("int64"), unit="ms", utc=True)
    rows["available_at"] = pd.to_datetime((rows["close_time_ms"] + 1).astype("int64"), unit="ms", utc=True)
    first_open = int(rows["open_time_ms"].iloc[0]) if not rows.empty else None
    if rows.empty:
        status = STATUS_EMPTY
    elif first_open is not None and first_open - start_ms >= HOUR_MS:
        status = STATUS_PARTIAL_HISTORY
    else:
        status = STATUS_COMPLETE
    return Collected(
        dataset=f"{venue}_klines",
        params={"coin": symbol, "interval": "1h", "start_ms": start_ms, "end_ms": end_ms},
        pages=pages,
        rows=rows,
        status=status,
        observed_at_ms=observed,
        notes={"page_count": len(pages), "first_open_ms": first_open},
        provider=venue,
    )


def _bar(t, o, h, low, c, v):
    return {
        "open_time_ms": int(t),
        "close_time_ms": int(t) + HOUR_MS - 1,
        "open": float(o),
        "high": float(h),
        "low": float(low),
        "close": float(c),
        "volume": float(v),
    }


def _binance_klines(client, symbol, start_ms, end_ms, max_pages):
    pages: list[Any] = []
    bars: dict[int, dict[str, Any]] = {}
    cursor = start_ms
    while cursor <= end_ms:
        _page_guard(pages, max_pages, symbol)
        page = client.get(
            "/fapi/v1/klines",
            {"symbol": symbol, "interval": "1h", "startTime": cursor, "endTime": end_ms, "limit": BINANCE_KLINE_LIMIT},
        )
        if not isinstance(page, list):
            raise CexDataError(f"binance klines returned {type(page).__name__}")
        pages.append(page)
        if not page:
            break
        for k in page:
            bars[int(k[0])] = _bar(k[0], k[1], k[2], k[3], k[4], k[5])
        last = max(int(k[0]) for k in page)
        if len(page) < BINANCE_KLINE_LIMIT or last < cursor:
            break
        cursor = last + HOUR_MS
    return pages, bars


def _bybit_klines(client, symbol, start_ms, end_ms, max_pages):
    pages: list[Any] = []
    bars: dict[int, dict[str, Any]] = {}
    cursor_end = end_ms
    while cursor_end >= start_ms:
        _page_guard(pages, max_pages, symbol)
        body = client.get(
            "/v5/market/kline",
            {"category": "linear", "symbol": symbol, "interval": "60", "start": start_ms, "end": cursor_end, "limit": BYBIT_KLINE_LIMIT},
        )
        page = _bybit_list(body, "kline")
        pages.append(body)
        if not page:
            break
        for k in page:
            bars[int(k[0])] = _bar(k[0], k[1], k[2], k[3], k[4], k[5])
        oldest = min(int(k[0]) for k in page)
        if len(page) < BYBIT_KLINE_LIMIT or oldest <= start_ms or oldest > cursor_end:
            break
        cursor_end = oldest - 1
    return pages, bars


# --------------------------------------------------------------------------- helpers


def _bybit_list(body: Any, what: str) -> list[Any]:
    if not isinstance(body, dict) or body.get("retCode") != 0:
        code = body.get("retCode") if isinstance(body, dict) else None
        msg = body.get("retMsg") if isinstance(body, dict) else None
        raise CexDataError(f"bybit {what} retCode={code} retMsg={msg}")
    page = (body.get("result") or {}).get("list")
    if not isinstance(page, list):
        raise CexDataError(f"bybit {what} result.list missing")
    return page


def _okx_data(body: Any, what: str) -> list[Any]:
    if not isinstance(body, dict) or str(body.get("code")) != "0":
        code = body.get("code") if isinstance(body, dict) else None
        msg = body.get("msg") if isinstance(body, dict) else None
        raise CexDataError(f"okx {what} code={code} msg={msg}")
    page = body.get("data")
    if not isinstance(page, list):
        raise CexDataError(f"okx {what} data missing")
    return page


def _okx_funding(client, symbol, start_ms, end_ms, max_pages):
    pages: list[Any] = []
    events: dict[int, float] = {}
    after_cursor: int | None = end_ms + 1
    while True:
        _page_guard(pages, max_pages, symbol)
        params: dict[str, Any] = {"instId": symbol, "limit": OKX_FUNDING_LIMIT}
        if after_cursor is not None:
            params["after"] = str(after_cursor)
        body = client.get("/api/v5/public/funding-rate-history", params)
        page = _okx_data(body, "funding-rate-history")
        pages.append(body)
        if not page:
            break
        oldest = None
        for item in page:
            t = int(item["fundingTime"])
            if start_ms <= t <= end_ms:
                events[t] = float(item["fundingRate"])
            oldest = t if oldest is None else min(oldest, t)
        if oldest is None or oldest <= start_ms or len(page) < OKX_FUNDING_LIMIT:
            break
        if after_cursor is not None and oldest >= after_cursor:
            break  # cursor did not advance; avoid looping until max_pages
        after_cursor = oldest
    return pages, events


# Immutable Hyperliquid k*-listed bases (kPEPE, kSHIB, kBONK, kFLOKI, kLUNC, kNEIRO).
# 1-token HL coins such as DOGS, CAT, or MOG are intentionally excluded and okx_symbol NEVER mutates this!
OKX_DEFAULT_HL_KILO_BASES: frozenset[str] = frozenset({"PEPE", "SHIB", "BONK", "FLOKI", "LUNC", "NEIRO"})
OKX_KILO_BASES: frozenset[str] = OKX_DEFAULT_HL_KILO_BASES


def is_hl_kilo_coin(coin: str) -> bool:
    """True for Hyperliquid 1,000-unit perp symbols such as ``kPEPE`` or ``kFloki``."""
    return len(coin) > 1 and coin.startswith("k") and coin[1].isupper()


def okx_price_scale(symbol: str, *, hl_coin: str | None = None) -> float:
    """Price multiplier aligning OKX 1-token swaps (``PEPE-USDT-SWAP``) to HL 1,000-token ``k*`` perps.

    When ``hl_coin`` (or a raw HL coin symbol such as ``"kPEPE"`` vs ``"CAT"``) is supplied,
    scaling is determined strictly by :func:`is_hl_kilo_coin` so 1-token HL coins (``"CAT"``,
    ``"MOG"``) are never scaled by 1,000x.
    """
    if hl_coin is not None:
        return 1_000.0 if is_hl_kilo_coin(str(hl_coin).strip()) else 1.0
    raw = str(symbol or "").strip()
    if not raw:
        return 1.0
    sym_u = raw.upper()
    if not sym_u.endswith("-USDT-SWAP"):
        return 1_000.0 if is_hl_kilo_coin(raw) else 1.0
    base = sym_u[: -len("-USDT-SWAP")]
    return 1_000.0 if base in OKX_DEFAULT_HL_KILO_BASES else 1.0


def _okx_klines(client, symbol, start_ms, end_ms, max_pages, *, price_scale: float | None = None, hl_coin: str | None = None):
    pages: list[Any] = []
    bars: dict[int, dict[str, Any]] = {}
    after_cursor: int | None = end_ms + 1
    px_scale = (
        float(price_scale)
        if (price_scale is not None and price_scale > 0.0)
        else okx_price_scale(symbol, hl_coin=hl_coin)
    )
    while True:
        _page_guard(pages, max_pages, symbol)
        params: dict[str, Any] = {"instId": symbol, "bar": "1H", "limit": OKX_KLINE_LIMIT}
        if after_cursor is not None:
            params["after"] = str(after_cursor)
        body = client.get("/api/v5/market/history-candles", params)
        page = _okx_data(body, "history-candles")
        pages.append(body)
        if not page:
            break
        oldest = None
        for k in page:
            t = int(k[0])
            # OKX candle: [ts, o, h, l, c, vol_contracts, volCcy, volCcyQuote, confirm]
            if start_ms <= t <= end_ms:
                vol_ccy = (float(k[6]) if len(k) > 6 and k[6] else float(k[5])) / px_scale
                bars[t] = _bar(
                    t,
                    float(k[1]) * px_scale,
                    float(k[2]) * px_scale,
                    float(k[3]) * px_scale,
                    float(k[4]) * px_scale,
                    vol_ccy,
                )
            oldest = t if oldest is None else min(oldest, t)
        if oldest is None or oldest <= start_ms or len(page) < OKX_KLINE_LIMIT:
            break
        if after_cursor is not None and oldest >= after_cursor:
            break  # cursor did not advance; avoid looping until max_pages
        after_cursor = oldest
    return pages, bars


def okx_symbol(coin: str) -> str:
    """Map Hyperliquid perp coin name to OKX USDT linear swap ``instId`` (pure, side-effect-free)."""
    base = coin[1:].upper() if is_hl_kilo_coin(coin) else coin.upper()
    return f"{base}-USDT-SWAP"


def _pos_float(val: Any) -> float:
    try:
        x = float(val)
    except (TypeError, ValueError):
        return 0.0
    return x if x > 0.0 and x == x and x != float("inf") else 0.0


def fetch_live_mid_prices(
    client: Any,
    venue: str,
    symbols: list[str] | set[str] | tuple[str, ...] | dict[str, str] | None = None,
    *,
    hl_coins: list[str] | set[str] | tuple[str, ...] | None = None,
) -> dict[str, float]:
    """Fetch synchronous live BBO mid prices (``symbol -> mid_px``) for a CEX linear perp venue.

    Used by ``run_hl_metamodel_paper_tick`` so CEX hedge legs are marked to market at the same
    wall-clock instant as Hyperliquid's live L2 quotes rather than a stale ``:00`` candle close.
    When ``symbols`` is a ``{hl_coin: inst_id}`` dict or ``hl_coins`` is provided on OKX, scaling
    is keyed directly off :func:`is_hl_kilo_coin` per HL coin.
    """
    v = venue.lower()
    scale_by_sym: dict[str, float] = {}
    if isinstance(symbols, dict):
        want: set[str] | None = {str(val) for val in symbols.values()}
        if v == "okx":
            for hc, inst in symbols.items():
                scale_by_sym[str(inst)] = 1_000.0 if is_hl_kilo_coin(str(hc)) else 1.0
    elif symbols is not None:
        if v == "okx":
            want = set()
            for raw_s in symbols:
                s_str = str(raw_s)
                if s_str.upper().endswith("-USDT-SWAP"):
                    want.add(s_str)
                else:
                    inst = okx_symbol(s_str)
                    want.add(inst)
                    scale_by_sym[inst] = 1_000.0 if is_hl_kilo_coin(s_str) else 1.0
        else:
            want = {str(s) for s in symbols}
    else:
        want = None
    if v == "okx" and hl_coins is not None:
        for hc in hl_coins:
            hc_str = str(hc)
            scale_by_sym[okx_symbol(hc_str)] = 1_000.0 if is_hl_kilo_coin(hc_str) else 1.0

    out: dict[str, float] = {}
    if v == "binance":
        body = client.get("/fapi/v1/ticker/bookTicker", {})
        rows = body if isinstance(body, list) else ([body] if isinstance(body, dict) else [])
        for item in rows:
            if not isinstance(item, dict):
                continue
            sym = str(item.get("symbol") or "")
            if not sym or (want is not None and sym not in want):
                continue
            bid = _pos_float(item.get("bidPrice"))
            ask = _pos_float(item.get("askPrice"))
            if ask >= bid > 0.0:
                out[sym] = 0.5 * (bid + ask)
    elif v == "bybit":
        body = client.get("/v5/market/tickers", {"category": "linear"})
        for item in _bybit_list(body, "tickers"):
            if not isinstance(item, dict):
                continue
            sym = str(item.get("symbol") or "")
            if not sym or (want is not None and sym not in want):
                continue
            bid = _pos_float(item.get("bid1Price"))
            ask = _pos_float(item.get("ask1Price"))
            if bid > 0.0 and ask > 0.0:
                mid = 0.5 * (bid + ask) if ask >= bid else 0.0
            else:
                mid = _pos_float(item.get("markPrice")) or _pos_float(item.get("lastPrice"))
            if mid > 0.0:
                out[sym] = mid
    elif v == "okx":
        body = client.get("/api/v5/market/tickers", {"instType": "SWAP"})
        for item in _okx_data(body, "tickers"):
            if not isinstance(item, dict):
                continue
            sym = str(item.get("instId") or "")
            if not sym or (want is not None and sym not in want):
                continue
            px_scale = scale_by_sym.get(sym, okx_price_scale(sym))
            bid = _pos_float(item.get("bidPx"))
            ask = _pos_float(item.get("askPx"))
            if bid > 0.0 and ask > 0.0:
                mid = (0.5 * (bid + ask) * px_scale) if ask >= bid else 0.0
            else:
                mid = _pos_float(item.get("last")) * px_scale
            if mid > 0.0:
                out[sym] = mid
    else:
        raise ValueError(f"unsupported venue: {venue}")
    return out


def _page_guard(pages: list[Any], max_pages: int, symbol: str) -> None:
    if len(pages) >= max_pages:
        raise CexDataError(f"pagination exceeded {max_pages} pages for {symbol}")


def _check_window(start_ms: int, end_ms: int, observed_ms: int) -> None:
    if start_ms < 0 or end_ms < start_ms:
        raise CexDataError(f"invalid window {start_ms}..{end_ms}")
    if end_ms > observed_ms:
        raise CexDataError("window end is in the future; history must end at or before now")


def _parse_book_levels(
    raw_levels: Any,
    *,
    px_scale: float = 1.0,
    sz_scale: float = 1.0,
) -> list[tuple[float, float]]:
    out: list[tuple[float, float]] = []
    if not isinstance(raw_levels, list):
        return out
    for lvl in raw_levels:
        if not isinstance(lvl, (list, tuple)) or len(lvl) < 2:
            continue
        px = _pos_float(lvl[0]) * px_scale
        sz = _pos_float(lvl[1]) * sz_scale / px_scale if px_scale > 0 else 0.0
        if px > 0.0 and sz > 0.0:
            out.append((px, sz))
    return out


_BINANCE_FUNDING_INFO_LOCK = threading.Lock()
_BINANCE_FUNDING_INFO_CACHE: dict[Any, tuple[float, dict[str, float]]] = {}
_BINANCE_FUNDING_INFO_TTL_S = 1800.0
_BINANCE_OI_LOCK = threading.Lock()
_BINANCE_OI_CACHE: dict[Any, dict[str, tuple[float, float]]] = {}
_BINANCE_OI_TTL_S = 300.0


def fetch_binance_live_quotes(
    client: httpx.Client,
    *,
    fetch_oi_limit: int = 30,
    oi_min_abs_apr_pct: float = 18.0,
    oi_budget_sec: float = 2.0,
    oi_priority_coins: Iterable[str] | None = None,
) -> dict[str, cds.DexMarketQuote]:
    """Fetch zero-key live USD-M perpetual quotes & 1h-normalized funding from Binance Futures."""
    prem_r = client.get(f"{BINANCE_FAPI}/fapi/v1/premiumIndex")
    prem_r.raise_for_status()
    prem_rows = prem_r.json() if isinstance(prem_r.json(), list) else []

    transport = getattr(client, "_transport", None)
    cache_key: Any = "live" if isinstance(transport, httpx.HTTPTransport) else ("mock", id(transport or client))
    now_mono = time.monotonic()
    with _BINANCE_FUNDING_INFO_LOCK:
        cached_ts, cached_map = _BINANCE_FUNDING_INFO_CACHE.get(cache_key, (0.0, {}))
        cache_fresh = bool(cached_map) and (now_mono - cached_ts) < _BINANCE_FUNDING_INFO_TTL_S
        interval_map: dict[str, float] = dict(cached_map)
    # The endpoint lists only the symbols that left the default 8h, so without it every interval is a guess.
    intervals_known = bool(interval_map)
    if not cache_fresh:
        try:
            fi_r = client.get(f"{BINANCE_FAPI}/fapi/v1/fundingInfo")
            if fi_r.status_code == 200 and isinstance(fi_r.json(), list):
                intervals_known = True
                fresh_map: dict[str, float] = {}
                for row in fi_r.json():
                    if isinstance(row, dict) and row.get("symbol"):
                        iv = _pos_float(row.get("fundingIntervalHours"))
                        if iv > 0.0:
                            fresh_map[str(row["symbol"])] = iv
                if fresh_map:
                    interval_map = fresh_map
                    with _BINANCE_FUNDING_INFO_LOCK:
                        if len(_BINANCE_FUNDING_INFO_CACHE) > 64 and cache_key not in _BINANCE_FUNDING_INFO_CACHE:
                            _BINANCE_FUNDING_INFO_CACHE.clear()
                        _BINANCE_FUNDING_INFO_CACHE[cache_key] = (now_mono, dict(fresh_map))
        except Exception as exc:
            note_degraded(__name__, "binance.funding_info", exc)

    vol_map: dict[str, float] = {}
    vol_ok = False
    try:
        t24_r = client.get(f"{BINANCE_FAPI}/fapi/v1/ticker/24hr")
        if t24_r.status_code == 200 and isinstance(t24_r.json(), list):
            vol_ok = True
            for row in t24_r.json():
                if isinstance(row, dict) and row.get("symbol"):
                    vol_map[str(row["symbol"])] = _pos_float(row.get("quoteVolume"))
    except Exception as exc:
        note_degraded(__name__, "binance.ticker_24hr", exc)

    bbo_map: dict[str, float] = {}
    try:
        bt_r = client.get(f"{BINANCE_FAPI}/fapi/v1/ticker/bookTicker")
        if bt_r.status_code == 200 and isinstance(bt_r.json(), list):
            for row in bt_r.json():
                if isinstance(row, dict) and row.get("symbol"):
                    bid = _pos_float(row.get("bidPrice"))
                    ask = _pos_float(row.get("askPrice"))
                    if bid > 0.0 and ask >= bid:
                        bbo_map[str(row["symbol"])] = (ask - bid) / (0.5 * (ask + bid)) * 1e4
    except Exception as exc:
        note_degraded(__name__, "binance.book_ticker", exc)

    out: dict[str, cds.DexMarketQuote] = {}
    for item in prem_rows:
        if not isinstance(item, dict):
            continue
        raw_sym = str(item.get("symbol") or "").strip()
        if not raw_sym.endswith("USDT"):
            continue
        base_raw = raw_sym[:-4]
        coin = cds._normalize_coin(base_raw)
        if not coin:
            continue
        mark = _pos_float(item.get("markPrice"))
        if mark <= 0.0:
            continue
        item_iv_h = _pos_float(item.get("fundingIntervalHours"))
        interval_h = max(1.0, interval_map.get(raw_sym) or item_iv_h or 8.0)
        try:
            rate_raw = float(item.get("lastFundingRate") or 0.0)
        except (TypeError, ValueError):
            rate_raw = 0.0
        rate_h = rate_raw / interval_h
        next_ms = int(_pos_float(item.get("nextFundingTime"))) or None
        out[coin] = cds.DexMarketQuote(
            dex="binance",
            coin=coin,
            raw_symbol=raw_sym,
            mark_px=mark,
            funding_rate_h=rate_h,
            funding_apr_pct=rate_h * cds.HOURS_PER_YEAR * 100.0,
            day_vol_usd=vol_map.get(raw_sym, 0.0),
            oi_usd=0.0,
            spread_bps=bbo_map.get(raw_sym),
            funding_interval_h=interval_h,
            next_funding_ms=next_ms,
            vol_missing=not vol_ok,
            interval_verified=intervals_known or item_iv_h > 0.0,
            oi_missing=True,
        )

    # Populate real Binance USD open interest for priority, high-funding & top-volume candidates
    # (bounded parallel batch + 300s TTL cache). Unfetched coins keep oi_missing=True (open_interest_usd=None).
    if fetch_oi_limit > 0 and out:
        prio_set = {str(c).strip().upper() for c in (oi_priority_coins or ()) if str(c).strip()}
        cands = [
            q
            for q in out.values()
            if (q.coin in prio_set)
            or (
                abs(q.funding_apr_pct) >= max(0.0, float(oi_min_abs_apr_pct))
                and (not vol_ok or q.day_vol_usd >= 250_000.0)
            )
        ]
        cands.sort(key=lambda q: (0 if q.coin in prio_set else 1, -abs(q.funding_apr_pct), -q.day_vol_usd))
        if len(cands) < int(fetch_oi_limit):
            seen_c = {q.coin for q in cands}
            vol_backfill = [
                q
                for q in out.values()
                if q.coin not in seen_c and (not vol_ok or q.day_vol_usd >= 5_000_000.0)
            ]
            vol_backfill.sort(key=lambda q: (-q.day_vol_usd, -abs(q.funding_apr_pct)))
            cands.extend(vol_backfill[: max(0, int(fetch_oi_limit) - len(cands))])
        oi_deadline = time.monotonic() + max(0.25, float(oi_budget_sec))
        with _BINANCE_OI_LOCK:
            cached_oi = dict(_BINANCE_OI_CACHE.get(cache_key) or {})
        updated_oi: dict[str, tuple[float, float]] = {}
        resolved_oi: dict[str, tuple[cds.DexMarketQuote, float]] = {}
        to_fetch: list[cds.DexMarketQuote] = []
        for q in cands[: int(fetch_oi_limit)]:
            c_entry = cached_oi.get(q.raw_symbol)
            if c_entry is not None and (now_mono - c_entry[0]) < _BINANCE_OI_TTL_S:
                if c_entry[1] >= 0.0:
                    resolved_oi[q.coin] = (q, c_entry[1])
            else:
                to_fetch.append(q)

        def _fetch_one_binance_oi(q_item: cds.DexMarketQuote) -> tuple[cds.DexMarketQuote, float | None]:
            rem_sec = oi_deadline - time.monotonic()
            if rem_sec <= 0.05:
                return q_item, None
            req_timeout = min(1.2, rem_sec)
            try:
                try:
                    oi_r = client.get(
                        f"{BINANCE_FAPI}/fapi/v1/openInterest",
                        params={"symbol": q_item.raw_symbol},
                        timeout=req_timeout,
                    )
                except TypeError:
                    oi_r = client.get(f"{BINANCE_FAPI}/fapi/v1/openInterest", params={"symbol": q_item.raw_symbol})
                if oi_r.status_code == 200 and isinstance(oi_r.json(), dict) and oi_r.json().get("openInterest") is not None:
                    raw_oi = oi_r.json().get("openInterest")
                    try:
                        oi_qty = float(raw_oi)
                    except (TypeError, ValueError):
                        return q_item, None
                    if math.isfinite(oi_qty) and oi_qty >= 0.0 and q_item.mark_px > 0.0:
                        return q_item, round(oi_qty * q_item.mark_px, 2)
            except Exception:
                return q_item, None
            return q_item, None

        if to_fetch:
            workers = min(6, len(to_fetch))
            if workers <= 1:
                q_item, oi_opt = _fetch_one_binance_oi(to_fetch[0])
                if oi_opt is not None:
                    resolved_oi[q_item.coin] = (q_item, oi_opt)
                    if oi_opt > 0.0:
                        updated_oi[q_item.raw_symbol] = (now_mono, oi_opt)
            else:
                pool = ThreadPoolExecutor(max_workers=workers)
                try:
                    fut_map = {pool.submit(_fetch_one_binance_oi, q_item): q_item for q_item in to_fetch}
                    rem_total = max(0.1, oi_deadline - time.monotonic())
                    try:
                        for fut in as_completed(fut_map, timeout=rem_total):
                            try:
                                q_item, oi_opt = fut.result()
                                if oi_opt is not None:
                                    resolved_oi[q_item.coin] = (q_item, oi_opt)
                                    if oi_opt > 0.0:
                                        updated_oi[q_item.raw_symbol] = (now_mono, oi_opt)
                            except Exception as exc:
                                note_degraded(__name__, "binance.open_interest", exc)
                    except TimeoutError:
                        pass
                finally:
                    pool.shutdown(wait=False, cancel_futures=True)

        for coin_k, (q, oi_val) in resolved_oi.items():
            out[coin_k] = replace(q, oi_usd=oi_val, oi_missing=False)
        if updated_oi:
            with _BINANCE_OI_LOCK:
                if len(_BINANCE_OI_CACHE) > 64 and cache_key not in _BINANCE_OI_CACHE:
                    _BINANCE_OI_CACHE.clear()
                bucket = _BINANCE_OI_CACHE.setdefault(cache_key, {})
                bucket.update(updated_oi)
    return out


def fetch_binance_l2_book(
    client: httpx.Client,
    raw_symbol: str,
    *,
    limit: int = 20,
) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    resp = client.get(f"{BINANCE_FAPI}/fapi/v1/depth", params={"symbol": raw_symbol, "limit": int(limit)})
    resp.raise_for_status()
    data = resp.json() or {}
    return _parse_book_levels(data.get("bids")), _parse_book_levels(data.get("asks"))


def fetch_bybit_live_quotes(client: httpx.Client) -> dict[str, cds.DexMarketQuote]:
    """Fetch zero-key live linear perpetual quotes & 1h-normalized funding from Bybit v5."""
    resp = client.get(f"{BYBIT_API}/v5/market/tickers", params={"category": "linear"})
    resp.raise_for_status()
    rows = _bybit_list(resp.json(), "tickers")
    out: dict[str, cds.DexMarketQuote] = {}
    for item in rows:
        if not isinstance(item, dict):
            continue
        raw_sym = str(item.get("symbol") or "").strip()
        if not raw_sym.endswith("USDT"):
            continue
        coin = cds._normalize_coin(raw_sym[:-4])
        if not coin:
            continue
        mark = _pos_float(item.get("markPrice")) or _pos_float(item.get("lastPrice"))
        if mark <= 0.0:
            continue
        interval_h = max(1.0, _pos_float(item.get("fundingIntervalHour")) or 8.0)
        try:
            rate_raw = float(item.get("fundingRate") or 0.0)
        except (TypeError, ValueError):
            rate_raw = 0.0
        rate_h = rate_raw / interval_h
        bid = _pos_float(item.get("bid1Price"))
        ask = _pos_float(item.get("ask1Price"))
        sp_bps = ((ask - bid) / (0.5 * (ask + bid)) * 1e4) if (bid > 0.0 and ask >= bid) else None
        next_ms = int(_pos_float(item.get("nextFundingTime"))) or None
        out[coin] = cds.DexMarketQuote(
            dex="bybit",
            coin=coin,
            raw_symbol=raw_sym,
            mark_px=mark,
            funding_rate_h=rate_h,
            funding_apr_pct=rate_h * cds.HOURS_PER_YEAR * 100.0,
            day_vol_usd=_pos_float(item.get("turnover24h")),
            oi_usd=_pos_float(item.get("openInterestValue")),
            spread_bps=sp_bps,
            funding_interval_h=interval_h,
            next_funding_ms=next_ms,
        )
    return out


def fetch_bybit_l2_book(
    client: httpx.Client,
    raw_symbol: str,
    *,
    limit: int = 25,
) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    resp = client.get(
        f"{BYBIT_API}/v5/market/orderbook",
        params={"category": "linear", "symbol": raw_symbol, "limit": int(limit)},
    )
    resp.raise_for_status()
    res = (resp.json() or {}).get("result") or {}
    return _parse_book_levels(res.get("b")), _parse_book_levels(res.get("a"))


def fetch_okx_swap_ct_vals(client: httpx.Client) -> dict[str, float]:
    """Fetch OKX SWAP contract values (base units per contract, ``ctVal``) keyed by ``instId``."""
    out: dict[str, float] = {}
    try:
        resp = client.get(f"{OKX_API}/api/v5/public/instruments", params={"instType": "SWAP"})
        if resp.status_code != 200:
            return out
        for row in _okx_data(resp.json(), "instruments"):
            if not isinstance(row, dict):
                continue
            inst_id = str(row.get("instId") or "").strip()
            ct_val = _pos_float(row.get("ctVal"))
            if inst_id and ct_val > 0.0:
                out[inst_id] = ct_val
    except Exception:
        return {}
    return out


def fetch_okx_live_quotes(
    client: httpx.Client,
    *,
    coins: Iterable[str] | None = None,
    held_coins: Iterable[str] | None = None,
    max_funding_requests: int = 25,
) -> dict[str, cds.DexMarketQuote]:
    """Fetch zero-key live SWAP quotes & 1h-normalized funding from OKX."""
    resp = client.get(f"{OKX_API}/api/v5/market/tickers", params={"instType": "SWAP"})
    resp.raise_for_status()
    rows = _okx_data(resp.json(), "tickers")
    want = {str(c) for c in coins} if coins is not None else None
    held = {str(c) for c in (held_coins or ())}
    held_candidates: list[tuple[str, str, dict[str, Any], float]] = []
    other_candidates: list[tuple[str, str, dict[str, Any], float]] = []
    for item in rows:
        if not isinstance(item, dict):
            continue
        inst_id = str(item.get("instId") or "").strip()
        if not inst_id.endswith("-USDT-SWAP"):
            continue
        base_raw = inst_id.split("-", 1)[0]
        norm = cds._normalize_coin(base_raw)
        if not norm:
            continue
        k_coin = f"k{norm}"
        if (
            (want is not None and k_coin in want and norm not in want)
            or (k_coin in held and norm not in held)
            or (want is None and norm in cds.K_PREFIX_BASES and norm not in held)
        ):
            coin = k_coin
        else:
            coin = norm
        if want is not None and coin not in want and coin not in held:
            continue
        scale = okx_price_scale(inst_id, hl_coin=coin)
        last_px = _pos_float(item.get("last")) * scale
        if last_px <= 0.0:
            continue
        vol_usd = _pos_float(item.get("volCcy24h")) * last_px / scale if scale > 0 else 0.0
        entry = (coin, inst_id, item, vol_usd)
        if coin in held:
            held_candidates.append(entry)
        else:
            other_candidates.append(entry)

    held_candidates.sort(key=lambda x: -x[3])
    other_candidates.sort(key=lambda x: -x[3])

    funding_by_inst: dict[str, dict[str, Any]] = {}
    try:
        bulk_r = client.get(f"{OKX_API}/api/v5/public/funding-rate", params={"instId": "ANY"})
        if bulk_r.status_code == 200:
            for row in _okx_data(bulk_r.json(), "funding-rate"):
                if isinstance(row, dict) and row.get("instId"):
                    funding_by_inst[str(row["instId"])] = row
    except Exception:
        funding_by_inst = {}

    oi_ccy_by_inst: dict[str, float] = {}
    try:
        oi_r = client.get(f"{OKX_API}/api/v5/public/open-interest", params={"instType": "SWAP"})
        if oi_r.status_code == 200:
            for row in _okx_data(oi_r.json(), "open-interest"):
                if isinstance(row, dict) and row.get("instId"):
                    oi_ccy = _pos_float(row.get("oiCcy"))
                    if oi_ccy > 0.0:
                        oi_ccy_by_inst[str(row["instId"])] = oi_ccy
    except Exception:
        oi_ccy_by_inst = {}

    if funding_by_inst:
        selected = held_candidates + other_candidates
    else:
        selected = held_candidates + other_candidates[: max(1, int(max_funding_requests))]

    out: dict[str, cds.DexMarketQuote] = {}
    for coin, inst_id, item, vol_usd in selected:
        f_row = funding_by_inst.get(inst_id)
        if f_row is None:
            if funding_by_inst:
                continue
            try:
                fr_r = client.get(f"{OKX_API}/api/v5/public/funding-rate", params={"instId": inst_id})
                fr_rows = _okx_data(fr_r.json(), "funding-rate") if fr_r.status_code == 200 else []
            except Exception:
                fr_rows = []
            if not fr_rows or not isinstance(fr_rows[0], dict):
                continue
            f_row = fr_rows[0]
        try:
            rate_raw = float(f_row.get("fundingRate") or 0.0)
        except (TypeError, ValueError):
            rate_raw = 0.0
        f_ts = _pos_float(f_row.get("fundingTime"))
        n_ts = _pos_float(f_row.get("nextFundingTime"))
        interval_h = max(1.0, (n_ts - f_ts) / 3_600_000.0) if (n_ts > f_ts > 0.0) else 8.0
        rate_h = rate_raw / interval_h
        scale = okx_price_scale(inst_id, hl_coin=coin)
        bid = _pos_float(item.get("bidPx")) * scale
        ask = _pos_float(item.get("askPx")) * scale
        mark = 0.5 * (bid + ask) if (bid > 0.0 and ask >= bid) else _pos_float(item.get("last")) * scale
        sp_bps = ((ask - bid) / mark * 1e4) if (bid > 0.0 and ask >= bid and mark > 0.0) else None
        oi_ccy = oi_ccy_by_inst.get(inst_id, 0.0)
        oi_usd = (oi_ccy * mark / scale) if (oi_ccy > 0.0 and scale > 0.0) else 0.0
        next_ms = int(f_ts if f_ts > time.time() * 1000.0 or n_ts <= 0.0 else n_ts) or None  # n_ts is the one after f_ts
        out[coin] = cds.DexMarketQuote(
            dex="okx",
            coin=coin,
            raw_symbol=inst_id,
            mark_px=mark,
            funding_rate_h=rate_h,
            funding_apr_pct=rate_h * cds.HOURS_PER_YEAR * 100.0,
            day_vol_usd=vol_usd,
            oi_usd=oi_usd,
            spread_bps=sp_bps,
            funding_interval_h=interval_h,
            next_funding_ms=next_ms,
        )
    return out


def fetch_okx_l2_book(
    client: httpx.Client,
    inst_id: str,
    *,
    hl_coin: str | None = None,
    sz: int = 20,
    ct_val: float | None = None,
) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    resp = client.get(f"{OKX_API}/api/v5/market/books", params={"instId": inst_id, "sz": int(sz)})
    resp.raise_for_status()
    rows = _okx_data(resp.json(), "books")
    if not rows or not isinstance(rows[0], dict):
        return [], []
    eff_ct_val = _pos_float(ct_val) if ct_val is not None else 0.0
    if eff_ct_val <= 0.0:
        try:
            inst_r = client.get(
                f"{OKX_API}/api/v5/public/instruments",
                params={"instType": "SWAP", "instId": inst_id},
            )
            if inst_r.status_code == 200:
                inst_rows = _okx_data(inst_r.json(), "instruments")
                if inst_rows and isinstance(inst_rows[0], dict):
                    eff_ct_val = _pos_float(inst_rows[0].get("ctVal"))
        except Exception:
            eff_ct_val = 0.0
    if eff_ct_val <= 0.0:
        eff_ct_val = 1.0
    scale = okx_price_scale(inst_id, hl_coin=hl_coin)
    return (
        _parse_book_levels(rows[0].get("bids"), px_scale=scale, sz_scale=eff_ct_val),
        _parse_book_levels(rows[0].get("asks"), px_scale=scale, sz_scale=eff_ct_val),
    )


def _resolve_kilo_coin_and_scale(
    raw_base: str,
    *,
    want: set[str] | None,
    held: set[str],
) -> tuple[str, float]:
    """Map a 1-token CEX base symbol (e.g. ``PEPE``) to HL ``kPEPE`` (scale=1000) when appropriate."""
    norm = cds._normalize_coin(raw_base)
    if not norm:
        return "", 1.0
    if norm.startswith("k"):
        return norm, 1.0
    k_coin = f"k{norm}"
    if (
        (want is not None and k_coin in want and norm not in want)
        or (k_coin in held and norm not in held)
        or (want is None and norm in cds.K_PREFIX_BASES and norm not in held)
    ):
        return k_coin, 1_000.0
    return norm, 1.0


def fetch_gate_live_quotes(
    client: httpx.Client,
    *,
    coins: Iterable[str] | None = None,
    held_coins: Iterable[str] | None = None,
) -> dict[str, cds.DexMarketQuote]:
    """Fetch zero-key live USDT linear perpetual quotes & 1h-normalized funding from Gate.io v4."""
    c_resp = client.get(f"{GATE_API}/contracts")
    c_resp.raise_for_status()
    contracts = c_resp.json() if isinstance(c_resp.json(), list) else []

    vol_map: dict[str, float] = {}
    bbo_map: dict[str, float] = {}
    try:
        t_resp = client.get(f"{GATE_API}/tickers")
        if t_resp.status_code == 200 and isinstance(t_resp.json(), list):
            for trow in t_resp.json():
                if not isinstance(trow, dict):
                    continue
                cname = str(trow.get("contract") or "").strip()
                if not cname:
                    continue
                vol_map[cname] = _pos_float(trow.get("volume_24h_settle")) or _pos_float(trow.get("volume_24h_quote"))
                bid = _pos_float(trow.get("highest_bid"))
                ask = _pos_float(trow.get("lowest_ask"))
                if bid > 0.0 and ask >= bid:
                    bbo_map[cname] = (ask - bid) / (0.5 * (ask + bid)) * 1e4
    except Exception as exc:
        note_degraded(__name__, "gate.tickers", exc)

    want = {str(c) for c in coins} if coins is not None else None
    held = {str(c) for c in (held_coins or ())}
    transport = getattr(client, "_transport", None)
    cache_key: Any = "live" if isinstance(transport, httpx.HTTPTransport) else ("mock", id(transport or client))
    quanto_updates: dict[str, float] = {}

    out: dict[str, cds.DexMarketQuote] = {}
    for item in contracts:
        if not isinstance(item, dict):
            continue
        if item.get("in_delisting") is True:
            continue
        status_raw = str(item.get("status") or "").strip().lower()
        if status_raw and status_raw != "trading":
            continue
        cname = str(item.get("name") or "").strip()
        if not cname.endswith("_USDT"):
            continue
        base_raw = cname[:-5]
        coin, px_scale = _resolve_kilo_coin_and_scale(base_raw, want=want, held=held)
        if not coin:
            continue
        if want is not None and coin not in want and coin not in held:
            continue
        raw_mark = _pos_float(item.get("mark_price")) or _pos_float(item.get("last_price"))
        if raw_mark <= 0.0:
            continue
        mark = raw_mark * px_scale
        quanto = _pos_float(item.get("quanto_multiplier")) or 1.0
        quanto_updates[cname] = quanto
        iv_sec = _pos_float(item.get("funding_interval"))
        interval_h = max(1.0, iv_sec / 3600.0) if iv_sec > 0.0 else 8.0
        try:
            rate_raw = float(item.get("funding_rate") or 0.0)
        except (TypeError, ValueError):
            rate_raw = 0.0
        rate_h = rate_raw / interval_h
        next_sec = _pos_float(item.get("funding_next_apply"))
        next_ms = int(next_sec * 1000.0) if next_sec > 0.0 else None
        pos_sz = abs(float(item.get("position_size") or 0.0))
        oi_usd = round(pos_sz * quanto * raw_mark, 2) if pos_sz > 0.0 else 0.0
        out[coin] = cds.DexMarketQuote(
            dex="gate",
            coin=coin,
            raw_symbol=cname,
            mark_px=mark,
            funding_rate_h=rate_h,
            funding_apr_pct=rate_h * cds.HOURS_PER_YEAR * 100.0,
            day_vol_usd=vol_map.get(cname, 0.0),
            oi_usd=oi_usd,
            spread_bps=bbo_map.get(cname),
            funding_interval_h=interval_h,
            next_funding_ms=next_ms,
        )

    if quanto_updates:
        with _GATE_QUANTO_LOCK:
            if len(_GATE_QUANTO_CACHE) > 64 and cache_key not in _GATE_QUANTO_CACHE:
                _GATE_QUANTO_CACHE.clear()
            bucket = _GATE_QUANTO_CACHE.setdefault(cache_key, {})
            bucket.update(quanto_updates)
    return out


def fetch_gate_l2_book(
    client: httpx.Client,
    contract: str,
    *,
    hl_coin: str | None = None,
    limit: int = 25,
    quanto_multiplier: float | None = None,
) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    """Fetch Gate.io USDT perp L2 book, converting contract counts ``s`` via ``quanto_multiplier``."""
    resp = client.get(f"{GATE_API}/order_book", params={"contract": contract, "limit": int(limit)})
    resp.raise_for_status()
    body = resp.json() or {}
    eff_quanto = _pos_float(quanto_multiplier) if quanto_multiplier is not None else 0.0
    transport = getattr(client, "_transport", None)
    cache_key: Any = "live" if isinstance(transport, httpx.HTTPTransport) else ("mock", id(transport or client))
    if eff_quanto <= 0.0:
        with _GATE_QUANTO_LOCK:
            eff_quanto = float((_GATE_QUANTO_CACHE.get(cache_key) or {}).get(contract, 0.0))
    if eff_quanto <= 0.0:
        try:
            c_r = client.get(f"{GATE_API}/contracts/{contract}")
            if c_r.status_code == 200 and isinstance(c_r.json(), dict):
                eff_quanto = _pos_float(c_r.json().get("quanto_multiplier"))
                if eff_quanto > 0.0:
                    with _GATE_QUANTO_LOCK:
                        _GATE_QUANTO_CACHE.setdefault(cache_key, {})[contract] = eff_quanto
        except Exception:
            eff_quanto = 0.0
    if eff_quanto <= 0.0:
        eff_quanto = 1.0
    base_raw = contract[:-5] if contract.endswith("_USDT") else contract
    is_1000_contract = base_raw.upper().startswith("1000")
    px_scale = 1_000.0 if (hl_coin and is_hl_kilo_coin(str(hl_coin)) and not is_1000_contract) else 1.0

    def _parse_gate_side(raw_side: Any, *, reverse: bool) -> list[tuple[float, float]]:
        levels: list[tuple[float, float]] = []
        if not isinstance(raw_side, list):
            return levels
        for item in raw_side:
            if isinstance(item, dict):
                raw_p, raw_s = item.get("p"), item.get("s")
            elif isinstance(item, (list, tuple)) and len(item) >= 2:
                raw_p, raw_s = item[0], item[1]
            else:
                continue
            px = _pos_float(raw_p) * px_scale
            sz = _pos_float(raw_s) * eff_quanto / px_scale
            if px > 0.0 and sz > 0.0:
                levels.append((px, sz))
        levels.sort(key=lambda t: t[0], reverse=reverse)
        return levels

    return (
        _parse_gate_side(body.get("bids"), reverse=True),
        _parse_gate_side(body.get("asks"), reverse=False),
    )


def fetch_bitget_live_quotes(
    client: httpx.Client,
    *,
    coins: Iterable[str] | None = None,
    held_coins: Iterable[str] | None = None,
) -> dict[str, cds.DexMarketQuote]:
    """Fetch zero-key live USDT-FUTURES quotes & 1h-normalized funding from Bitget v2."""
    t_resp = client.get(f"{BITGET_API}/tickers", params={"productType": "USDT-FUTURES"})
    t_resp.raise_for_status()
    t_body = t_resp.json() or {}
    t_rows = t_body["data"] if isinstance(t_body, dict) and isinstance(t_body.get("data"), list) else []

    fund_map: dict[str, dict[str, Any]] = {}
    try:
        f_resp = client.get(f"{BITGET_API}/current-fund-rate", params={"productType": "USDT-FUTURES"})
        if f_resp.status_code == 200 and isinstance(f_resp.json(), dict):
            for frow in f_resp.json().get("data") or []:
                if isinstance(frow, dict) and frow.get("symbol"):
                    fund_map[str(frow["symbol"]).strip()] = frow
    except Exception as exc:
        note_degraded(__name__, "bitget.funding_rate", exc)

    want = {str(c) for c in coins} if coins is not None else None
    held = {str(c) for c in (held_coins or ())}
    out: dict[str, cds.DexMarketQuote] = {}
    for item in t_rows:
        if not isinstance(item, dict):
            continue
        raw_sym = str(item.get("symbol") or "").strip()
        if not raw_sym.endswith("USDT"):
            continue
        base_raw = raw_sym[:-4]
        coin, px_scale = _resolve_kilo_coin_and_scale(base_raw, want=want, held=held)
        if not coin:
            continue
        if want is not None and coin not in want and coin not in held:
            continue
        raw_mark = _pos_float(item.get("markPrice")) or _pos_float(item.get("lastPr"))
        if raw_mark <= 0.0:
            continue
        mark = raw_mark * px_scale
        f_row = fund_map.get(raw_sym) or {}
        row_iv_h = _pos_float(f_row.get("fundingRateInterval"))
        interval_h = max(1.0, row_iv_h or 8.0)
        try:
            rate_raw = float(f_row["fundingRate"] if f_row.get("fundingRate") is not None else (item.get("fundingRate") or 0.0))
        except (TypeError, ValueError):
            rate_raw = 0.0
        rate_h = rate_raw / interval_h
        next_ms = int(_pos_float(f_row.get("nextUpdate"))) or None
        bid = _pos_float(item.get("bidPr")) * px_scale
        ask = _pos_float(item.get("askPr")) * px_scale
        sp_bps = ((ask - bid) / (0.5 * (ask + bid)) * 1e4) if (bid > 0.0 and ask >= bid) else None
        oi_base = _pos_float(item.get("holdingAmount"))
        oi_usd = round(oi_base * raw_mark, 2) if oi_base > 0.0 else 0.0
        vol_usd = _pos_float(item.get("usdtVolume")) or _pos_float(item.get("quoteVolume"))
        out[coin] = cds.DexMarketQuote(
            dex="bitget",
            coin=coin,
            raw_symbol=raw_sym,
            mark_px=mark,
            funding_rate_h=rate_h,
            funding_apr_pct=rate_h * cds.HOURS_PER_YEAR * 100.0,
            day_vol_usd=vol_usd,
            oi_usd=oi_usd,
            spread_bps=sp_bps,
            funding_interval_h=interval_h,
            next_funding_ms=next_ms,
            interval_verified=row_iv_h > 0.0,
        )
    return out


def fetch_bitget_l2_book(
    client: httpx.Client,
    raw_symbol: str,
    *,
    hl_coin: str | None = None,
    limit: int = 20,
) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    """Fetch Bitget USDT-FUTURES L2 orderbook levels."""
    resp = client.get(
        f"{BITGET_API}/merge-depth",
        params={"productType": "USDT-FUTURES", "symbol": raw_symbol, "limit": int(limit)},
    )
    resp.raise_for_status()
    body = resp.json() or {}
    data = body["data"] if isinstance(body, dict) and isinstance(body.get("data"), dict) else {}
    base_raw = raw_symbol[:-4] if raw_symbol.endswith("USDT") else raw_symbol
    is_1000_sym = base_raw.upper().startswith("1000")
    px_scale = 1_000.0 if (hl_coin and is_hl_kilo_coin(str(hl_coin)) and not is_1000_sym) else 1.0
    bids = sorted(_parse_book_levels(data.get("bids"), px_scale=px_scale), key=lambda t: -t[0])
    asks = sorted(_parse_book_levels(data.get("asks"), px_scale=px_scale), key=lambda t: t[0])
    return bids, asks


_MEXC_FUNDING_META_LOCK = threading.Lock()
_MEXC_FUNDING_META_CACHE: dict[Any, dict[str, tuple[float, int | None, float | None, float]]] = {}
_MEXC_FUNDING_META_TTL_SEC = 600.0


def _fetch_mexc_symbol_funding_meta(
    client: httpx.Client,
    raw_sym: str,
    *,
    deadline_mono: float | None = None,
) -> tuple[float, int | None, float | None] | None:
    """Fetch per-symbol MEXC ``/funding_rate/{symbol}`` returning ``(collect_cycle_h, next_settle_ms, funding_rate)``."""
    req_timeout = 1.5
    if deadline_mono is not None:
        rem = deadline_mono - time.monotonic()
        if rem <= 0.02:
            return None
        req_timeout = min(1.5, rem)
    try:
        try:
            r_fr = client.get(f"{MEXC_API}/funding_rate/{raw_sym}", timeout=req_timeout)
        except TypeError:
            r_fr = client.get(f"{MEXC_API}/funding_rate/{raw_sym}")
        if r_fr.status_code != 200:
            return None
        body = r_fr.json() or {}
    except Exception:
        return None
    data = body.get("data") if isinstance(body, dict) else None
    row: dict[str, Any] | None = None
    if isinstance(data, dict):
        row = data
    elif isinstance(data, list):
        for item in data:
            if isinstance(item, dict) and str(item.get("symbol") or "").strip() == raw_sym:
                row = item
                break
    if not isinstance(row, dict):
        return None
    cycle = _pos_float(row.get("collectCycle"))
    if cycle <= 0.0:
        return None
    next_ms_val = int(_pos_float(row.get("nextSettleTime")))
    next_ms = next_ms_val if next_ms_val > 0 else None
    fr_val: float | None = None
    if row.get("fundingRate") is not None:
        try:
            f_parsed = float(row["fundingRate"])
            if math.isfinite(f_parsed):
                fr_val = f_parsed
        except (TypeError, ValueError):
            fr_val = None
    return (max(1.0, cycle), next_ms, fr_val)


_MEXC_DISK_CACHE_TTL_SEC = 86_400.0


def _load_mexc_disk_cycle_cache(cache_path: Path | None, now_wall_s: float) -> dict[str, tuple[float, int | None]]:
    if cache_path is None or not cache_path.is_file():
        return {}
    try:
        doc = json.loads(cache_path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    if not isinstance(doc, dict):
        return {}
    out: dict[str, tuple[float, int | None]] = {}
    for sym, ent in doc.items():
        if not isinstance(ent, dict):
            continue
        ts_s = _pos_float(ent.get("saved_at_s"))
        cyc = _pos_float(ent.get("collect_cycle_h"))
        if ts_s > 0.0 and (now_wall_s - ts_s) < _MEXC_DISK_CACHE_TTL_SEC and cyc > 0.0:
            nxt_v = int(_pos_float(ent.get("next_settle_ms")))
            out[str(sym)] = (max(1.0, cyc), nxt_v if nxt_v > 0 else None)
    return out


def _save_mexc_disk_cycle_cache(
    cache_path: Path | None,
    existing: dict[str, tuple[float, int | None]],
    updates: dict[str, tuple[float, int | None, float | None, float]],
    now_wall_s: float,
) -> None:
    if cache_path is None or not updates:
        return
    try:
        doc: dict[str, dict[str, Any]] = {}
        if cache_path.is_file():
            raw = json.loads(cache_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                for k, v in raw.items():
                    if isinstance(v, dict) and (now_wall_s - _pos_float(v.get("saved_at_s"))) < _MEXC_DISK_CACHE_TTL_SEC:
                        doc[str(k)] = v
        for sym, (cyc, nxt_ms, _fr, _mono) in updates.items():
            doc[sym] = {"collect_cycle_h": float(cyc), "next_settle_ms": int(nxt_ms) if nxt_ms else None, "saved_at_s": round(now_wall_s, 1)}
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache_path.with_name(f"{cache_path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        tmp.write_text(json.dumps(doc, indent=2), encoding="utf-8")
        os.replace(tmp, cache_path)
    except (OSError, TypeError, ValueError) as exc:  # disk I/O or a non-serialisable cache entry
        note_degraded(__name__, "mexc.disk_cache_write", exc)


def fetch_mexc_live_quotes(
    client: httpx.Client,
    *,
    coins: Iterable[str] | None = None,
    held_coins: Iterable[str] | None = None,
    hl_coins: Iterable[str] | None = None,
    funding_meta_limit: int = 40,
    funding_meta_budget_sec: float = 2.5,
    cache_path: Path | None = None,
    require_verified_interval: bool = False,
) -> dict[str, cds.DexMarketQuote]:
    """Fetch zero-key live USDT linear perpetual quotes & exact per-symbol normalized funding from MEXC Futures."""
    init_timeout = max(1.5, min(3.0, float(funding_meta_budget_sec)))
    det_map: dict[str, dict[str, Any]] = {}
    try:
        try:
            r_dt = client.get(f"{MEXC_API}/detail", timeout=init_timeout)
        except TypeError:
            r_dt = client.get(f"{MEXC_API}/detail")
        if r_dt.status_code == 200 and isinstance(r_dt.json(), dict):
            for drow in r_dt.json().get("data") or []:
                if isinstance(drow, dict) and drow.get("symbol"):
                    det_map[str(drow["symbol"]).strip()] = drow
    except Exception as exc:
        note_degraded(__name__, "mexc.contract_detail", exc)

    try:
        r_tk = client.get(f"{MEXC_API}/ticker", timeout=init_timeout)
    except TypeError:
        r_tk = client.get(f"{MEXC_API}/ticker")
    r_tk.raise_for_status()
    t_body = r_tk.json() or {}
    t_rows = t_body["data"] if isinstance(t_body, dict) and isinstance(t_body.get("data"), list) else []

    want = {str(c) for c in coins} if coins is not None else None
    held = {name for c in (held_coins or ()) for name in (str(c), cds._normalize_coin(str(c)))}  # "KPEPE" holds kPEPE
    transport = getattr(client, "_transport", None)
    cache_key: Any = "live" if isinstance(transport, httpx.HTTPTransport) else ("mock", id(transport or client))
    csz_updates: dict[str, float] = {}

    parsed_rows: list[tuple[str, str, float, dict[str, Any], float, float, float, float, float]] = []
    for item in t_rows:
        if not isinstance(item, dict):
            continue
        raw_sym = str(item.get("symbol") or "").strip()
        if not raw_sym.endswith("_USDT"):
            continue
        det = det_map.get(raw_sym) or {}
        if det.get("state") not in (None, 0):
            continue
        base_raw = raw_sym[:-5]
        coin, px_scale = _resolve_kilo_coin_and_scale(base_raw, want=want, held=held)
        if not coin:
            continue
        if want is not None and coin not in want and coin not in held:
            continue
        raw_mark = _pos_float(item.get("fairPrice")) or _pos_float(item.get("lastPrice"))
        if raw_mark <= 0.0:
            continue
        csz = _pos_float(det.get("contractSize")) or 1.0
        csz_updates[raw_sym] = csz
        try:
            tk_fr = float(item.get("fundingRate") or 0.0)
        except (TypeError, ValueError):
            tk_fr = 0.0
        if not math.isfinite(tk_fr):
            tk_fr = 0.0
        hold_vol = _pos_float(item.get("holdVol"))
        oi_usd = round(hold_vol * csz * raw_mark, 2) if hold_vol > 0.0 else 0.0
        vol_usd = _pos_float(item.get("amount24"))
        parsed_rows.append((raw_sym, coin, px_scale, item, raw_mark, csz, tk_fr, oi_usd, vol_usd))

    # Fetch exact per-symbol collectCycle & nextSettleTime via documented /funding_rate/{symbol}.
    # Prioritize held coins and HL-overlap coins sorted by |raw_rate| + persist 24h on-disk collectCycle cache.
    now_mono = time.monotonic()
    now_wall_s = time.time()
    now_wall_ms = int(now_wall_s * 1000)
    hl_overlap_set = (
        {str(c).strip().upper() for c in hl_coins if str(c).strip()}
        if hl_coins is not None
        else ({c.upper() for c in want} if want is not None else None)
    )
    disk_cache = _load_mexc_disk_cycle_cache(cache_path, now_wall_s) if cache_key == "live" else {}
    with _MEXC_FUNDING_META_LOCK:
        cached_bucket = dict(_MEXC_FUNDING_META_CACHE.get(cache_key) or {})
    meta_by_sym: dict[str, tuple[float, int | None, float | None]] = {}
    need_meta: list[tuple[int, int, int, int, float, str]] = []
    for raw_sym, coin, _px_s, _it, _rm, _csz, tk_fr, oi_usd, _vol in parsed_rows:
        ent = cached_bucket.get(raw_sym)
        if ent is not None:
            c_cyc, c_next, _c_fr, c_mono = ent
            fresh = (now_mono - c_mono) < _MEXC_FUNDING_META_TTL_SEC and (
                c_next is None or now_wall_ms < c_next
            )
            if fresh:
                meta_by_sym[raw_sym] = (c_cyc, c_next, None)  # the rate is no longer fresh: this call's /ticker has it
                continue
        d_ent = disk_cache.get(raw_sym)
        if d_ent is not None:
            # Verified collectCycle from 24h disk cache combined with live ticker fundingRate
            meta_by_sym[raw_sym] = (d_ent[0], d_ent[1], None)
            if d_ent[1] is None or now_wall_ms < d_ent[1]:
                continue  # the cycle may change at a settlement: past it, read the symbol again when the budget allows
        is_held = 0 if coin in held else 1
        is_hl = 0 if (hl_overlap_set is None or coin.upper() in hl_overlap_set) else 1
        liq_bucket = 0 if oi_usd >= 500_000.0 else 1
        need_meta.append((is_held, int(raw_sym in meta_by_sym), is_hl, liq_bucket, -abs(tk_fr), raw_sym))

    if need_meta and funding_meta_limit > 0 and funding_meta_budget_sec > 0.0:
        need_meta.sort()
        batch_syms = [row[5] for row in need_meta[: int(funding_meta_limit)]]
        deadline = time.monotonic() + float(funding_meta_budget_sec)
        fetched_updates: dict[str, tuple[float, int | None, float | None, float]] = {}
        if len(batch_syms) == 1:
            res_one = _fetch_mexc_symbol_funding_meta(client, batch_syms[0], deadline_mono=deadline)
            if res_one is not None:
                meta_by_sym[batch_syms[0]] = res_one
                fetched_updates[batch_syms[0]] = (*res_one, time.monotonic())
        else:
            max_workers = min(6, len(batch_syms))
            pool = ThreadPoolExecutor(max_workers=max_workers)
            futs: dict[Any, str] = {}
            try:
                futs = {
                    pool.submit(_fetch_mexc_symbol_funding_meta, client, s, deadline_mono=deadline): s
                    for s in batch_syms
                }
                rem = max(0.01, deadline - time.monotonic())
                try:
                    for fut in as_completed(futs, timeout=rem):
                        sym_k = futs[fut]
                        try:
                            res_m = fut.result()
                        except Exception:
                            res_m = None
                        if res_m is not None:
                            meta_by_sym[sym_k] = res_m
                            fetched_updates[sym_k] = (*res_m, time.monotonic())
                except Exception as exc:
                    note_degraded(__name__, "mexc.meta_fanout", exc)
                # Harvest any futures that completed right at the deadline without waiting on stragglers.
                for fut, sym_k in futs.items():
                    if sym_k in fetched_updates or not fut.done() or fut.cancelled():
                        continue
                    try:
                        res_m = fut.result()
                    except Exception:
                        res_m = None
                    if res_m is not None:
                        meta_by_sym[sym_k] = res_m
                        fetched_updates[sym_k] = (*res_m, time.monotonic())
            finally:
                pool.shutdown(wait=False, cancel_futures=True)
        if fetched_updates:
            with _MEXC_FUNDING_META_LOCK:
                if len(_MEXC_FUNDING_META_CACHE) > 64 and cache_key not in _MEXC_FUNDING_META_CACHE:
                    _MEXC_FUNDING_META_CACHE.clear()
                bkt = _MEXC_FUNDING_META_CACHE.setdefault(cache_key, {})
                bkt.update(fetched_updates)
            if cache_key == "live":
                _save_mexc_disk_cycle_cache(cache_path, disk_cache, fetched_updates, now_wall_s)

    out: dict[str, cds.DexMarketQuote] = {}
    for raw_sym, coin, px_scale, item, raw_mark, _csz, tk_fr, oi_usd, vol_usd in parsed_rows:
        mark = raw_mark * px_scale
        f_meta = meta_by_sym.get(raw_sym)
        interval_verified = f_meta is not None
        if not interval_verified and require_verified_interval and coin not in held:
            continue
        if f_meta is not None:
            interval_h, next_ms, meta_fr = f_meta
            rate_raw = meta_fr if meta_fr is not None else tk_fr
        else:
            interval_h = 8.0
            next_ms = None
            rate_raw = tk_fr
        rate_h = rate_raw / interval_h
        bid = _pos_float(item.get("bid1")) * px_scale
        ask = _pos_float(item.get("ask1")) * px_scale
        sp_bps = ((ask - bid) / (0.5 * (ask + bid)) * 1e4) if (bid > 0.0 and ask >= bid) else None
        out[coin] = cds.DexMarketQuote(
            dex="mexc",
            coin=coin,
            raw_symbol=raw_sym,
            mark_px=mark,
            funding_rate_h=rate_h,
            funding_apr_pct=rate_h * cds.HOURS_PER_YEAR * 100.0,
            day_vol_usd=vol_usd,
            oi_usd=oi_usd,
            spread_bps=sp_bps,
            funding_interval_h=interval_h,
            next_funding_ms=next_ms,
            interval_verified=interval_verified,
        )

    if csz_updates:
        with _MEXC_CSZ_LOCK:
            if len(_MEXC_CSZ_CACHE) > 64 and cache_key not in _MEXC_CSZ_CACHE:
                _MEXC_CSZ_CACHE.clear()
            bucket = _MEXC_CSZ_CACHE.setdefault(cache_key, {})
            bucket.update(csz_updates)
    return out


def fetch_mexc_l2_book(
    client: httpx.Client,
    raw_symbol: str,
    *,
    hl_coin: str | None = None,
    limit: int = 20,
    contract_size: float | None = None,
) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    """Fetch MEXC Futures L2 depth, scaling contract counts via ``contractSize``."""
    resp = client.get(f"{MEXC_API}/depth/{raw_symbol}", params={"limit": int(limit)})
    resp.raise_for_status()
    body = resp.json() or {}
    data = body["data"] if isinstance(body, dict) and isinstance(body.get("data"), dict) else {}
    eff_csz = _pos_float(contract_size) if contract_size is not None else 0.0
    transport = getattr(client, "_transport", None)
    cache_key: Any = "live" if isinstance(transport, httpx.HTTPTransport) else ("mock", id(transport or client))
    if eff_csz <= 0.0:
        with _MEXC_CSZ_LOCK:
            eff_csz = float((_MEXC_CSZ_CACHE.get(cache_key) or {}).get(raw_symbol, 0.0))
    if eff_csz <= 0.0:
        try:
            d_r = client.get(f"{MEXC_API}/detail", params={"symbol": raw_symbol})
            if d_r.status_code == 200 and isinstance(d_r.json(), dict):
                d_data = d_r.json().get("data")
                if isinstance(d_data, dict):
                    eff_csz = _pos_float(d_data.get("contractSize"))
                elif isinstance(d_data, list):
                    for d_item in d_data:
                        if isinstance(d_item, dict) and str(d_item.get("symbol") or "") == raw_symbol:
                            eff_csz = _pos_float(d_item.get("contractSize"))
                            break
                if eff_csz > 0.0:
                    with _MEXC_CSZ_LOCK:
                        _MEXC_CSZ_CACHE.setdefault(cache_key, {})[raw_symbol] = eff_csz
        except Exception:
            eff_csz = 0.0
    if eff_csz <= 0.0:
        eff_csz = 1.0
    base_raw = raw_symbol[:-5] if raw_symbol.endswith("_USDT") else raw_symbol
    is_1000_sym = base_raw.upper().startswith("1000")
    px_scale = 1_000.0 if (hl_coin and is_hl_kilo_coin(str(hl_coin)) and not is_1000_sym) else 1.0
    bids = sorted(_parse_book_levels(data.get("bids"), px_scale=px_scale, sz_scale=eff_csz), key=lambda t: -t[0])
    asks = sorted(_parse_book_levels(data.get("asks"), px_scale=px_scale, sz_scale=eff_csz), key=lambda t: t[0])
    return bids, asks


def fetch_kraken_futures_live_quotes(
    client: httpx.Client,
    *,
    coins: Iterable[str] | None = None,
    held_coins: Iterable[str] | None = None,
) -> dict[str, cds.DexMarketQuote]:
    """Fetch zero-key live linear USD perpetual quotes & 1h funding from Kraken Futures (``PF_*USD``)."""
    resp = client.get(f"{KRAKEN_FUTURES_API}/v3/tickers")
    resp.raise_for_status()
    body = resp.json() or {}
    tickers = body["tickers"] if isinstance(body, dict) and isinstance(body.get("tickers"), list) else []

    want = {str(c) for c in coins} if coins is not None else None
    held = {str(c) for c in (held_coins or ())}
    out: dict[str, cds.DexMarketQuote] = {}
    for item in tickers:
        if not isinstance(item, dict):
            continue
        raw_sym = str(item.get("symbol") or "").strip()
        if not raw_sym.startswith("PF_") or not raw_sym.endswith("USD"):
            continue
        if item.get("suspended") is True:
            continue
        base_raw = raw_sym[3:-3]
        if base_raw.upper() == "XBT":
            base_raw = "BTC"
        coin, px_scale = _resolve_kilo_coin_and_scale(base_raw, want=want, held=held)
        if not coin:
            continue
        if want is not None and coin not in want and coin not in held:
            continue
        raw_mark = _pos_float(item.get("markPrice")) or _pos_float(item.get("last"))
        if raw_mark <= 0.0:
            continue
        mark = raw_mark * px_scale
        rel_fr = item.get("relativeFundingRate")
        rate_h = 0.0
        if rel_fr is not None:
            try:
                rv = float(rel_fr)
                if math.isfinite(rv):
                    rate_h = rv
            except (TypeError, ValueError):
                rate_h = 0.0
        else:
            # Kraken Futures v3 ticker.fundingRate on PF_* linear perps is absolute USD per 1h -> divide by markPrice.
            try:
                abs_fr = float(item.get("fundingRate") or 0.0)
                if math.isfinite(abs_fr) and raw_mark > 0.0:
                    rate_h = abs_fr / raw_mark
            except (TypeError, ValueError):
                rate_h = 0.0
        bid = _pos_float(item.get("bid")) * px_scale
        ask = _pos_float(item.get("ask")) * px_scale
        sp_bps = ((ask - bid) / (0.5 * (ask + bid)) * 1e4) if (bid > 0.0 and ask >= bid) else None
        oi_base = _pos_float(item.get("openInterest"))
        oi_usd = round(oi_base * raw_mark, 2) if oi_base > 0.0 else 0.0
        vol_usd = _pos_float(item.get("volumeQuote")) or (_pos_float(item.get("vol24h")) * raw_mark)
        out[coin] = cds.DexMarketQuote(
            dex="kraken_futures",
            coin=coin,
            raw_symbol=raw_sym,
            mark_px=mark,
            funding_rate_h=rate_h,
            funding_apr_pct=rate_h * cds.HOURS_PER_YEAR * 100.0,
            day_vol_usd=vol_usd,
            oi_usd=oi_usd,
            spread_bps=sp_bps,
            funding_interval_h=1.0,
            next_funding_ms=None,
        )
    return out


def fetch_kraken_futures_l2_book(
    client: httpx.Client,
    raw_symbol: str,
    *,
    hl_coin: str | None = None,
) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    """Fetch Kraken Futures L2 orderbook for linear ``PF_*USD`` perpetuals."""
    sym_u = str(raw_symbol or "").strip().upper()
    resp = client.get(f"{KRAKEN_FUTURES_API}/v3/orderbook", params={"symbol": sym_u})
    resp.raise_for_status()
    body = resp.json() or {}
    ob = body["orderBook"] if isinstance(body, dict) and isinstance(body.get("orderBook"), dict) else {}
    base_raw = sym_u[3:-3] if (sym_u.startswith("PF_") and sym_u.endswith("USD")) else sym_u
    is_1000_sym = base_raw.startswith("1000")
    px_scale = 1_000.0 if (hl_coin and is_hl_kilo_coin(str(hl_coin)) and not is_1000_sym) else 1.0
    bids = sorted(_parse_book_levels(ob.get("bids"), px_scale=px_scale), key=lambda t: -t[0])
    asks = sorted(_parse_book_levels(ob.get("asks"), px_scale=px_scale), key=lambda t: t[0])
    return bids, asks


def fetch_deribit_usdc_live_quotes(
    client: httpx.Client,
    *,
    coins: Iterable[str] | None = None,
    held_coins: Iterable[str] | None = None,
) -> dict[str, cds.DexMarketQuote]:
    """Fetch zero-key live USDC linear perpetual quotes from Deribit (0.0 bps maker / 5.0 bps taker).

    Filters strictly to ``*_USDC-PERPETUAL`` linear contracts (skipping dated futures and inverse
    coin-margined contracts). Uses ``funding_8h`` (8h decimal rate, ``* 109500`` APR) for persistence
    stability, while cross-checking ``current_funding`` (live 8h-equivalent rate) so a live sign
    reversal immediately reflects the reversed funding direction instead of lagging on 8h history.
    Continuous streaming settlement is tagged ``funding_interval_h=1.0`` (exempt from 8h CEX clock).
    """
    resp = client.get(
        f"{DERIBIT_API}/get_book_summary_by_currency",
        params={"currency": "USDC", "kind": "future"},
    )
    resp.raise_for_status()
    body = resp.json() or {}
    rows = body["result"] if isinstance(body, dict) and isinstance(body.get("result"), list) else []

    want = {str(c) for c in coins} if coins is not None else None
    held = {str(c) for c in (held_coins or ())}
    out: dict[str, cds.DexMarketQuote] = {}
    for item in rows:
        if not isinstance(item, dict):
            continue
        raw_sym = str(item.get("instrument_name") or "").strip()
        if not raw_sym.endswith("_USDC-PERPETUAL"):
            continue
        base_raw = str(item.get("base_currency") or raw_sym[:-15]).strip()
        coin, px_scale = _resolve_kilo_coin_and_scale(base_raw, want=want, held=held)
        if not coin:
            continue
        if want is not None and coin not in want and coin not in held:
            continue
        raw_mark = _pos_float(item.get("mark_price")) or _pos_float(item.get("mid_price")) or _pos_float(item.get("last"))
        if raw_mark <= 0.0:
            continue
        mark = raw_mark * px_scale
        f8_raw = item.get("funding_8h")
        cur_f_raw = item.get("current_funding")
        try:
            f8 = float(f8_raw) if f8_raw is not None else 0.0
            if not math.isfinite(f8):
                f8 = 0.0
        except (TypeError, ValueError):
            f8 = 0.0
        cur_f: float | None = None
        if cur_f_raw is not None:
            try:
                cf_v = float(cur_f_raw)
                if math.isfinite(cf_v):
                    cur_f = cf_v
            except (TypeError, ValueError):
                cur_f = None
        # Both funding_8h and current_funding on get_book_summary_by_currency are 8-hour decimal rates.
        # If current_funding flipped sign vs trailing funding_8h, reflect the live reversal immediately.
        eff_8h = cur_f if (cur_f is not None and f8 != 0.0 and (f8 * cur_f) < 0.0) else f8
        rate_h = eff_8h / 8.0
        apr_pct = eff_8h * 109_500.0
        bid = _pos_float(item.get("bid_price")) * px_scale
        ask = _pos_float(item.get("ask_price")) * px_scale
        sp_bps = ((ask - bid) / (0.5 * (ask + bid)) * 1e4) if (bid > 0.0 and ask >= bid) else None
        oi_base = _pos_float(item.get("open_interest"))
        oi_usd = round(oi_base * raw_mark, 2) if oi_base > 0.0 else 0.0
        vol_usd = _pos_float(item.get("volume_usd")) or (_pos_float(item.get("volume")) * raw_mark)
        oracle_raw = _pos_float(item.get("estimated_delivery_price"))
        out[coin] = cds.DexMarketQuote(
            dex="deribit_usdc",
            coin=coin,
            raw_symbol=raw_sym,
            mark_px=mark,
            funding_rate_h=rate_h,
            funding_apr_pct=apr_pct,
            day_vol_usd=round(vol_usd, 2),
            oi_usd=oi_usd,
            spread_bps=sp_bps,
            oracle_px=(oracle_raw * px_scale) if oracle_raw > 0.0 else None,
            funding_interval_h=1.0,  # Continuous streaming settlement (exempt from 8h CEX clock)
            next_funding_ms=None,
        )
    return out


def fetch_deribit_usdc_l2_book(
    client: httpx.Client,
    raw_symbol: str,
    *,
    hl_coin: str | None = None,
    depth: int = 20,
) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    """Fetch Deribit USDC linear perpetual L2 orderbook."""
    resp = client.get(
        f"{DERIBIT_API}/get_order_book",
        params={"instrument_name": raw_symbol, "depth": int(depth)},
    )
    resp.raise_for_status()
    body = resp.json() or {}
    res = body["result"] if isinstance(body, dict) and isinstance(body.get("result"), dict) else {}
    base_raw = raw_symbol[:-15] if raw_symbol.endswith("_USDC-PERPETUAL") else raw_symbol
    is_1000_sym = base_raw.upper().startswith("1000")
    px_scale = 1_000.0 if (hl_coin and is_hl_kilo_coin(str(hl_coin)) and not is_1000_sym) else 1.0
    bids = sorted(_parse_book_levels(res.get("bids"), px_scale=px_scale), key=lambda t: -t[0])
    asks = sorted(_parse_book_levels(res.get("asks"), px_scale=px_scale), key=lambda t: t[0])
    return bids, asks


def fetch_phemex_live_quotes(
    client: httpx.Client,
    *,
    coins: Iterable[str] | None = None,
    held_coins: Iterable[str] | None = None,
) -> dict[str, cds.DexMarketQuote]:
    """Fetch zero-key live USDT linear perpetual quotes from Phemex (1.0 bps maker / 6.0 bps taker)."""
    intervals = funding_intervals_h(client, PHEMEX_API)
    resp = client.get(f"{PHEMEX_API}/md/v3/ticker/24hr/all")
    resp.raise_for_status()
    body = resp.json() or {}
    rows = body["result"] if isinstance(body, dict) and isinstance(body.get("result"), list) else []

    want = {str(c) for c in coins} if coins is not None else None
    held = {str(c) for c in (held_coins or ())}
    out: dict[str, cds.DexMarketQuote] = {}
    for item in rows:
        if not isinstance(item, dict):
            continue
        raw_sym = str(item.get("symbol") or "").strip()
        if not raw_sym.endswith("USDT"):
            continue
        base_raw = raw_sym[:-4]
        coin, px_scale = _resolve_kilo_coin_and_scale(base_raw, want=want, held=held)
        if not coin:
            continue
        if want is not None and coin not in want and coin not in held:
            continue
        raw_mark = _pos_float(item.get("markRp")) or _pos_float(item.get("lastRp"))
        if raw_mark <= 0.0:
            continue
        mark = raw_mark * px_scale
        # ``fundingRateRr`` is the rate of one settlement, every 4 or 8 hours depending on the contract.
        interval_h = intervals.get(raw_sym, DEFAULT_INTERVAL_H)
        rate_h = (opt_finite_float(item.get("fundingRateRr")) or 0.0) / interval_h
        apr_pct = rate_h * 876_000.0
        bid = _pos_float(item.get("bidRp")) * px_scale
        ask = _pos_float(item.get("askRp")) * px_scale
        sp_bps = ((ask - bid) / (0.5 * (ask + bid)) * 1e4) if (bid > 0.0 and ask >= bid) else None
        oi_base = _pos_float(item.get("openInterestRv"))
        oi_usd = round(oi_base * raw_mark, 2) if oi_base > 0.0 else 0.0
        vol_usd = _pos_float(item.get("turnoverRv"))
        idx_raw = _pos_float(item.get("indexRp"))
        out[coin] = cds.DexMarketQuote(
            dex="phemex",
            coin=coin,
            raw_symbol=raw_sym,
            mark_px=mark,
            funding_rate_h=rate_h,
            funding_apr_pct=apr_pct,
            day_vol_usd=round(vol_usd, 2),
            oi_usd=oi_usd,
            spread_bps=sp_bps,
            oracle_px=(idx_raw * px_scale) if idx_raw > 0.0 else None,
            funding_interval_h=interval_h,
            next_funding_ms=None,
            interval_verified=raw_sym in intervals,
        )
    return out


def fetch_phemex_l2_book(
    client: httpx.Client,
    raw_symbol: str,
    *,
    hl_coin: str | None = None,
) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    """Fetch Phemex USDT linear perpetual L2 orderbook (``result.orderbook_p``)."""
    resp = client.get(f"{PHEMEX_API}/md/v2/orderbook", params={"symbol": raw_symbol})
    resp.raise_for_status()
    body = resp.json() or {}
    res = body["result"] if isinstance(body, dict) and isinstance(body.get("result"), dict) else {}
    ob = res["orderbook_p"] if isinstance(res.get("orderbook_p"), dict) else dict_or_empty(res.get("book"))
    base_raw = raw_symbol[:-4] if raw_symbol.endswith("USDT") else raw_symbol
    is_1000_sym = base_raw.upper().startswith("1000")
    px_scale = 1_000.0 if (hl_coin and is_hl_kilo_coin(str(hl_coin)) and not is_1000_sym) else 1.0
    bids = sorted(_parse_book_levels(ob.get("bids"), px_scale=px_scale), key=lambda t: -t[0])
    asks = sorted(_parse_book_levels(ob.get("asks"), px_scale=px_scale), key=lambda t: t[0])
    return bids, asks


def fetch_cex_l2_book(
    client: httpx.Client,
    venue: str,
    raw_symbol: str,
    *,
    hl_coin: str | None = None,
    ct_val: float | None = None,
) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    v = str(venue or "").strip().lower()
    if v == "binance":
        return fetch_binance_l2_book(client, raw_symbol)
    if v == "bybit":
        return fetch_bybit_l2_book(client, raw_symbol)
    if v == "okx":
        return fetch_okx_l2_book(client, raw_symbol, hl_coin=hl_coin, ct_val=ct_val)
    if v == "gate":
        return fetch_gate_l2_book(client, raw_symbol, hl_coin=hl_coin)
    if v == "bitget":
        return fetch_bitget_l2_book(client, raw_symbol, hl_coin=hl_coin)
    if v == "mexc":
        return fetch_mexc_l2_book(client, raw_symbol, hl_coin=hl_coin)
    if v == "kraken_futures":
        return fetch_kraken_futures_l2_book(client, raw_symbol, hl_coin=hl_coin)
    if v == "deribit_usdc":
        return fetch_deribit_usdc_l2_book(client, raw_symbol, hl_coin=hl_coin)
    if v == "phemex":
        return fetch_phemex_l2_book(client, raw_symbol, hl_coin=hl_coin)
    raise ValueError(f"unsupported CEX venue: {venue}")
