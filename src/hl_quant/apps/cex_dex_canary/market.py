"""Public market data of both venues behind a transport that cannot carry an order.

``PublicDataTransport`` lets through two kinds of requests: Hyperliquid ``/info`` queries from a fixed list and
Bybit ``GET /v5/market/*``. Everything else raises before a byte leaves the process, so a later change that tried
to place an order through this client would fail instead of trading.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from decimal import Decimal
import json
from typing import Any

import httpx

from hl_quant.common.http import make_client
from hl_quant.common.num import as_float

HL_HOST = "api.hyperliquid.xyz"
BYBIT_HOST = "api.bybit.com"
HL_INFO_TYPES = frozenset({"meta", "l2Book", "recentTrades"})
BYBIT_PATHS = frozenset({"/v5/market/orderbook", "/v5/market/recent-trade", "/v5/market/instruments-info"})
CREDENTIAL_HEADERS = ("authorization", "x-bapi-api-key", "x-bapi-sign")

HYPERLIQUID = "hyperliquid"
BYBIT = "bybit"


class OrderSendingDisabled(RuntimeError):
    """A request that is not public market data was attempted."""


class MarketDataGap(RuntimeError):
    """A venue did not return a usable answer."""


class PublicDataTransport(httpx.BaseTransport):
    def __init__(self, inner: httpx.BaseTransport) -> None:
        self._inner = inner

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        if not self._is_public(request):
            raise OrderSendingDisabled(f"dry run: {request.method} {request.url.host}{request.url.path} is not public market data")
        return self._inner.handle_request(request)

    def close(self) -> None:
        self._inner.close()

    @staticmethod
    def _is_public(request: httpx.Request) -> bool:
        if request.url.scheme != "https" or any(h in request.headers for h in CREDENTIAL_HEADERS):
            return False
        host, path = request.url.host, request.url.path
        if host == BYBIT_HOST:
            return request.method == "GET" and path in BYBIT_PATHS
        if host != HL_HOST or request.method != "POST" or path != "/info":
            return False
        try:
            body = json.loads(request.read())
        except ValueError:
            return False
        return isinstance(body, dict) and body.get("type") in HL_INFO_TYPES and "signature" not in body


@dataclass(frozen=True, slots=True)
class Book:
    bids: tuple[tuple[float, float], ...]  # (price, size), best first
    asks: tuple[tuple[float, float], ...]

    @property
    def bid(self) -> float:
        return self.bids[0][0]

    @property
    def ask(self) -> float:
        return self.asks[0][0]

    @property
    def mid(self) -> float:
        return 0.5 * (self.bid + self.ask)

    def cross(self, side: int, qty: float) -> tuple[float, bool]:
        """Average price of taking ``qty`` now (side +1 buys, -1 sells) and whether the visible depth was enough."""
        left, cost, last = qty, 0.0, 0.0
        for px, size in self.asks if side > 0 else self.bids:
            take = min(left, size)
            cost += take * px
            left -= take
            last = px
            if left <= 1e-12:
                break
        # The part beyond the visible book is priced at its last level; the caller sees the flag.
        return (cost + max(0.0, left) * last) / qty, left <= 1e-12


@dataclass(frozen=True, slots=True)
class Trade:
    price: float
    ts_ms: int


@dataclass(frozen=True, slots=True)
class LotRules:
    step: Decimal
    min_notional_usd: float


def _levels(rows: Any) -> tuple[tuple[float, float], ...]:
    out = []
    for row in rows or ():
        px, size = (row.get("px"), row.get("sz")) if isinstance(row, dict) else (row[0], row[1])
        if as_float(px) > 0.0 and as_float(size) > 0.0:
            out.append((as_float(px), as_float(size)))
    return tuple(out)


class PublicMarket:
    """Books, prints and lot rules of the two venues. ``transport`` is the real network unless a test passes one."""

    def __init__(self, transport: httpx.BaseTransport | None = None, *, clock_ms: Callable[[], int]) -> None:
        inner = transport if transport is not None else httpx.HTTPTransport(retries=1)
        self._http = make_client(timeout=8.0, transport=PublicDataTransport(inner))
        self._clock_ms = clock_ms

    def __enter__(self) -> PublicMarket:
        return self

    def __exit__(self, *_: object) -> None:
        self._http.close()

    def _hl(self, payload: dict[str, Any]) -> Any:
        return self._json(lambda: self._http.post(f"https://{HL_HOST}/info", json=payload), payload["type"])

    def _bybit(self, path: str, **params: Any) -> dict[str, Any]:
        doc = self._json(lambda: self._http.get(f"https://{BYBIT_HOST}{path}", params={"category": "linear", **params}), path)
        if not isinstance(doc, dict) or doc.get("retCode") != 0 or not isinstance(doc.get("result"), dict):
            raise MarketDataGap(f"bybit {path}")
        return doc["result"]

    @staticmethod
    def _json(call: Callable[[], httpx.Response], what: str) -> Any:
        try:
            response = call()
            response.raise_for_status()
            return response.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise MarketDataGap(f"{what}: {type(exc).__name__}") from exc

    def book(self, venue: str, symbol: str) -> Book:
        if venue == BYBIT:
            raw = self._bybit("/v5/market/orderbook", symbol=symbol, limit=50)
            bids, asks = _levels(raw.get("b")), _levels(raw.get("a"))
        else:
            doc = self._hl({"type": "l2Book", "coin": symbol})
            sides = (doc.get("levels") if isinstance(doc, dict) else None) or [[], []]
            bids, asks = _levels(sides[0]), _levels(sides[1])
        if not bids or not asks or bids[0][0] >= asks[0][0]:
            raise MarketDataGap(f"{venue} {symbol}: no two-sided book")
        return Book(bids, asks)

    def trades(self, venue: str, symbol: str, *, since_ms: int) -> list[Trade]:
        """Prints after ``since_ms`` among the latest ones the venue returns."""
        if venue == BYBIT:
            rows = [(r.get("price"), r.get("time")) for r in self._bybit("/v5/market/recent-trade", symbol=symbol, limit=200).get("list") or ()]
        else:
            doc = self._hl({"type": "recentTrades", "coin": symbol})
            rows = [(r.get("px"), r.get("time")) for r in doc if isinstance(r, dict)] if isinstance(doc, list) else []
        trades = [Trade(as_float(px), int(as_float(ts))) for px, ts in rows]
        return [t for t in trades if t.price > 0.0 and t.ts_ms > since_ms]

    def lot_rules(self, coin: str, bybit_symbol: str) -> dict[str, LotRules]:
        meta = self._hl({"type": "meta"})
        universe = meta.get("universe") if isinstance(meta, dict) else None
        spec = next((u for u in universe or () if u.get("name") == coin and not u.get("isDelisted")), None)
        rows = self._bybit("/v5/market/instruments-info", symbol=bybit_symbol).get("list") or []
        lot = rows[0].get("lotSizeFilter") if rows and rows[0].get("status") == "Trading" else None
        if spec is None or not isinstance(lot, dict):
            raise MarketDataGap(f"{coin}: not tradable on both venues")
        return {
            HYPERLIQUID: LotRules(Decimal(1).scaleb(-int(spec["szDecimals"])), 10.0),
            BYBIT: LotRules(Decimal(str(lot["qtyStep"])), as_float(lot.get("minNotionalValue"), 5.0)),
        }

    def now_ms(self) -> int:
        return self._clock_ms()
