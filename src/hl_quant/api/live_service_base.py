"""Shared base of the on-demand live desk readers: pools, single-flight, TTL cache, HTTP client.

Moved verbatim from ``hl_quant.live_desk`` (a re-export facade). Zero background polling when idle:
every upstream read happens on request and is cached for a few seconds. The readers are
:class:`hl_quant.api.live_arb_service.LiveArbService` (cross-venue spreads/depth/history) and
:class:`hl_quant.api.live_account_service.LiveDeskService` (the public service, adds the account).
"""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from collections import deque
from datetime import datetime, timezone
import logging
import math
import os
import sys
import threading
import time
from typing import Any, Callable, TypeVar

import httpx

from hl_quant import cex_perp_public as cex
from hl_quant import cross_dex_scanner as cds
from hl_quant.data.ticker_order import ticker_order

# Log records keep the historical ``hl_quant.live_desk`` logger name (operators' log filters).
logger = logging.getLogger("hl_quant.live_desk")

_T = TypeVar("_T")


class MarketNotFoundError(LookupError):
    """Raised when a requested (coin, venue) market pair is unavailable on upstream venues."""

HL_MAINNET_INFO_URL = "https://api.hyperliquid.xyz/info"
HL_TESTNET_INFO_URL = "https://api.hyperliquid-testnet.xyz/info"
HLP_VAULT_ADDRESS = "0xdfc24b077bc1425ad1dea75bcb6f8158e10df303"

_USD_STABLES: frozenset[str] = frozenset({"USDC", "USDH", "USDE", "USDT", "USDT0"})

VENUE_LABELS: dict[str, str] = {
    "binance": "Binance",
    "bybit": "Bybit",
    "okx": "OKX",
    "gate": "Gate.io",
    "bitget": "Bitget",
    "mexc": "MEXC",
    "kraken_futures": "Kraken Futures",
    "deribit_usdc": "Deribit USDC",
    "phemex": "Phemex",
    "lighter": "Lighter",
    "extended": "Extended",
    "aster": "Aster",
    "dydx": "dYdX v4",
    "paradex": "Paradex",
    "variational": "Variational",
    "grvt": "GRVT",
}

VENUE_TYPES: dict[str, str] = {
    "binance": "CEX",
    "bybit": "CEX",
    "okx": "CEX",
    "gate": "CEX",
    "bitget": "CEX",
    "mexc": "CEX",
    "kraken_futures": "CEX",
    "deribit_usdc": "CEX",
    "phemex": "CEX",
    "lighter": "DEX",
    "extended": "DEX",
    "aster": "DEX",
    "dydx": "DEX",
    "paradex": "DEX",
    "variational": "DEX",
    "grvt": "DEX",
}

# Round-trip two-leg cost assumption (bps): HL passive ALO (1.5 bps) + counter-venue taker + rebalance drag
LIVE_ARB_RT_COST_BPS: dict[str, float] = {
    "binance": 15.0,
    "bybit": 15.0,
    "okx": 15.0,
    "gate": 15.0,
    "bitget": 17.0,
    "mexc": 9.0,
    "kraken_futures": 15.0,
    "deribit_usdc": 13.0,
    "phemex": 15.0,
    "lighter": 11.0,
    "extended": 15.0,
    "aster": 11.0,
    "paradex": 17.0,
    "dydx": 17.0,
    "variational": 9.0,
    "grvt": 12.0,
}



def _f(v: object, default: float = 0.0) -> float:
    try:
        x = float(v)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default
    return x if math.isfinite(x) else default


def _opt_f(v: object) -> float | None:
    if v is None or isinstance(v, bool):
        return None
    try:
        x = float(v)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def _fmt_utc_sec(ts_s: float) -> str:
    return datetime.fromtimestamp(ts_s, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def live_cache_ttl_s() -> float:
    raw = os.environ.get("HL_LIVE_CACHE_TTL_S", "").strip()
    if not raw:
        return 4.0
    try:
        val = float(raw)
    except ValueError:
        return 4.0
    if not math.isfinite(val):
        return 4.0
    return min(max(val, 1.0), 30.0)


def cache_ttl_s() -> float:
    """``live_cache_ttl_s()`` resolved through the ``hl_quant.live_desk`` facade when it is loaded.

    ``hl_quant.live_desk.live_cache_ttl_s`` stays the monkeypatch point it was before the split.
    """
    facade = sys.modules.get("hl_quant.live_desk")
    resolve: Callable[[], float] = getattr(facade, "live_cache_ttl_s", live_cache_ttl_s)
    return resolve()


def _parse_perp_meta_ctxs(payload: Any) -> dict[str, dict[str, float]]:
    if not (isinstance(payload, list) and len(payload) == 2 and isinstance(payload[0], dict)):
        return {}
    universe = payload[0].get("universe") or []
    ctxs = payload[1] or []
    out: dict[str, dict[str, float]] = {}
    for u, ctx in zip(universe, ctxs, strict=False):
        if not (isinstance(u, dict) and isinstance(ctx, dict)):
            continue
        coin = str(u.get("name") or "").strip()
        if not coin:
            continue
        mark = _f(ctx.get("markPx"))
        oracle = _f(ctx.get("oraclePx"))
        funding_h = _f(ctx.get("funding"))
        out[coin] = {
            "mark_px": mark,
            "oracle_px": oracle,
            "funding_apr_pct": funding_h * 8760.0 * 100.0,
            "day_vol_usd": _f(ctx.get("dayNtlVlm")),
            "oi_usd": _f(ctx.get("openInterest")) * (mark if mark > 0 else oracle),
        }
    return out


def _parse_spot_px_map(payload: Any) -> dict[str, float]:
    out: dict[str, float] = {s: 1.0 for s in _USD_STABLES}
    if not (isinstance(payload, list) and len(payload) == 2 and isinstance(payload[0], dict)):
        return out
    tokens = payload[0].get("tokens") or []
    u_pairs = payload[0].get("universe") or []
    s_ctxs = payload[1] or []
    tok_idx_to_name = {
        int(t["index"]): str(t.get("name") or "").strip()
        for t in tokens
        if isinstance(t, dict) and t.get("index") is not None
    }
    # ``ctxs`` also carries delisted pairs, so the two lists are not index-aligned: join on the pair name.
    ctx_by_coin = {str(c.get("coin") or "").strip(): c for c in s_ctxs if isinstance(c, dict)}
    for pair_u in u_pairs:
        if not isinstance(pair_u, dict):
            continue
        pair_name = str(pair_u.get("name") or "").strip()
        s_ctx = ctx_by_coin.get(pair_name) if pair_name else None
        if s_ctx is None:
            continue
        p_toks = pair_u.get("tokens") or []
        if len(p_toks) == 2 and int(p_toks[1]) == 0:
            b_name = tok_idx_to_name.get(int(p_toks[0]), "")
            m_px = _f(s_ctx.get("midPx")) or _f(s_ctx.get("markPx"))
            if b_name and m_px > 0:
                out[b_name] = m_px
    return out


class LiveDeskServiceBase:
    """Pools, single-flight, TTL cache and HTTP client shared by the live account and arb readers."""

    def __init__(
        self,
        *,
        http_client: httpx.Client | None = None,
        pool_workers: int = 24,
        arb_deadline_s: float = 4.5,
        account_workers: int | None = None,
        arb_workers: int | None = None,
    ) -> None:
        self._injected_client = http_client
        self._shared_client: httpx.Client | None = None
        self._client_lock = threading.Lock()
        self._cache_lock = threading.Lock()
        self._cache: dict[str, tuple[float, Any]] = {}
        self._depth_book_cache: dict[str, tuple[float, Any]] = {}
        self._venue_cache: dict[str, tuple[float, dict[str, cds.DexMarketQuote]]] = {}
        self._venue_slow_until: dict[str, tuple[float, str]] = {}
        self._arb_bg_refreshing: dict[str, bool] = {}
        self._spread_history: dict[tuple[str, str], deque[tuple[bool, float, int, float | None]]] = {}
        self._spread_legs: dict[tuple[str, str], tuple[object, object]] = {}  # quotes of the last counted observation
        self._history_lock = threading.Lock()
        self._arb_deadline_s = max(0.2, float(arb_deadline_s))
        self._inflight_lock = threading.RLock()
        self._inflight_venues: dict[str, Future[dict[str, cds.DexMarketQuote]]] = {}
        # Monotonic start time of each in-flight venue fetch (None while still queued in the arb pool),
        # so a poll deadline only penalizes venues that actually ran, not ones starved by a busy pool.
        self._venue_fetch_started: dict[Future[dict[str, cds.DexMarketQuote]], list[float]] = {}
        # Per-key singleflight: concurrent cache misses for one key share a single upstream computation.
        self._singleflight_lock = threading.Lock()
        self._singleflight_inflight: dict[str, Future[Any]] = {}
        # Separate executors so account fan-out (8+ calls per address) cannot starve arb venue fetchers, and the
        # SWR background refresh never blocks inside the pool whose tasks it waits on.
        total_workers = max(4, int(pool_workers))
        acct_n = int(account_workers) if account_workers is not None else min(8, max(2, total_workers // 3))
        arb_n = (
            int(arb_workers)
            if arb_workers is not None
            else max(total_workers - acct_n, len(self._venue_fetchers()) + 3)
        )
        self._account_pool = ThreadPoolExecutor(max_workers=max(1, acct_n), thread_name_prefix="hl-live-desk-acct")
        self._arb_pool = ThreadPoolExecutor(max_workers=max(1, arb_n), thread_name_prefix="hl-live-desk-arb")
        self._bg_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="hl-live-desk-bg")

    def close(self) -> None:
        """Shut down all worker pools (queued tasks are cancelled) and the owned shared HTTP client."""
        for pool in (self._bg_pool, self._arb_pool, self._account_pool):
            pool.shutdown(wait=False, cancel_futures=True)
        with self._client_lock:
            client, self._shared_client = self._shared_client, None
        if client is not None:
            client.close()

    def _singleflight(self, key: str, compute: Callable[[], _T]) -> _T:
        """Run ``compute`` once per ``key`` across concurrent callers; waiters share its result or exception."""
        with self._singleflight_lock:
            inflight = self._singleflight_inflight.get(key)
            if inflight is None:
                leader_fut: Future[Any] = Future()
                self._singleflight_inflight[key] = leader_fut
        if inflight is not None:
            return inflight.result()
        try:
            result = compute()
        except BaseException as exc:
            with self._singleflight_lock:
                self._singleflight_inflight.pop(key, None)
            leader_fut.set_exception(exc)
            raise
        with self._singleflight_lock:
            self._singleflight_inflight.pop(key, None)
        leader_fut.set_result(result)
        return result

    def _client(self) -> httpx.Client:
        if self._injected_client is not None:
            return self._injected_client
        with self._client_lock:
            if self._shared_client is None:
                self._shared_client = httpx.Client(
                    timeout=httpx.Timeout(6.5, connect=3.5),
                    limits=httpx.Limits(max_connections=64, max_keepalive_connections=32),
                )
            return self._shared_client

    def _fetch_grvt_quotes(self, client: httpx.Client) -> dict[str, cds.DexMarketQuote]:
        """GRVT takes one request per ticker, so it quotes a bounded number: the ones that matter on Hyperliquid.

        They are ranked by the last Hyperliquid quotes; the first poll after a start has none and goes by name.
        """
        with self._cache_lock:
            hl_hit = self._venue_cache.get("hyperliquid")
        if hl_hit is None:
            return cds.fetch_grvt_quotes(client)
        return cds.fetch_grvt_quotes(client, hl_coins=ticker_order(hl_hit[1]))

    def _venue_fetchers(self) -> dict[str, Callable[[httpx.Client], dict[str, cds.DexMarketQuote]]]:
        return {
            "hyperliquid": cds.fetch_hyperliquid_quotes,
            "binance": cex.fetch_binance_live_quotes,
            "bybit": cex.fetch_bybit_live_quotes,
            "okx": cex.fetch_okx_live_quotes,
            "gate": cex.fetch_gate_live_quotes,
            "bitget": cex.fetch_bitget_live_quotes,
            "mexc": lambda c: cex.fetch_mexc_live_quotes(c, require_verified_interval=True),
            "kraken_futures": cex.fetch_kraken_futures_live_quotes,
            "deribit_usdc": cex.fetch_deribit_usdc_live_quotes,
            "phemex": cex.fetch_phemex_live_quotes,
            "lighter": cds.fetch_lighter_quotes,
            "extended": cds.fetch_extended_quotes,
            "aster": cds.fetch_aster_quotes,
            "dydx": cds.fetch_dydx_quotes,
            "paradex": cds.fetch_paradex_quotes,
            "variational": cds.fetch_variational_quotes,
            "grvt": self._fetch_grvt_quotes,
        }

    def _cache_get(self, key: str, ttl_s: float, now_mono: float) -> tuple[bool, Any, float]:
        with self._cache_lock:
            hit = self._cache.get(key)
            if hit is None:
                return False, None, 0.0
            age = max(0.0, now_mono - hit[0])
            if age <= ttl_s:
                return True, hit[1], age
            return False, None, age

    def _cache_put(self, key: str, value: Any, now_mono: float) -> None:
        protected = ("arb_spreads:", "perp_meta:", "perp_dexs:", "spot_meta:")
        with self._cache_lock:
            if len(self._cache) >= 128 and key not in self._cache:
                evictable = [k for k in self._cache if not k.startswith(protected)]
                pool = evictable if evictable else list(self._cache.keys())
                oldest_key = min(pool, key=lambda k: self._cache[k][0])
                self._cache.pop(oldest_key, None)
            self._cache[key] = (now_mono, value)

    def _depth_book_cache_get(self, key: str, ttl_s: float, now_mono: float) -> tuple[bool, Any]:
        with self._cache_lock:
            hit = self._depth_book_cache.get(key)
            if hit is None:
                return False, None
            if max(0.0, now_mono - hit[0]) <= ttl_s:
                return True, hit[1]
            return False, None

    def _depth_book_cache_put(self, key: str, value: Any, now_mono: float) -> None:
        with self._cache_lock:
            if len(self._depth_book_cache) >= 128 and key not in self._depth_book_cache:
                oldest_key = min(self._depth_book_cache, key=lambda k: self._depth_book_cache[k][0])
                self._depth_book_cache.pop(oldest_key, None)
            self._depth_book_cache[key] = (now_mono, value)

    def _post_hl_info(self, info_url: str, body: dict[str, Any]) -> Any:
        resp = self._client().post(info_url, json=body)
        resp.raise_for_status()
        return resp.json()

    def _get_perp_meta(
        self, network: str, info_url: str, ttl_s: float, now_mono: float, dex: str = ""
    ) -> dict[str, dict[str, float]]:
        cache_key = f"perp_meta:{network}:{dex}" if dex else f"perp_meta:{network}"
        ok, cached, _ = self._cache_get(cache_key, ttl_s, now_mono)
        if ok and isinstance(cached, dict):
            return cached
        raw = self._post_hl_info(info_url, {"type": "metaAndAssetCtxs", **({"dex": dex} if dex else {})})
        parsed = _parse_perp_meta_ctxs(raw)
        self._cache_put(cache_key, parsed, time.monotonic())
        return parsed

    def _get_spot_px_map(self, network: str, info_url: str, ttl_s: float, now_mono: float) -> dict[str, float]:
        cache_key = f"spot_meta:{network}"
        ok, cached, _ = self._cache_get(cache_key, max(ttl_s, 15.0), now_mono)
        if ok and isinstance(cached, dict):
            return cached
        raw = self._post_hl_info(info_url, {"type": "spotMetaAndAssetCtxs"})
        parsed = _parse_spot_px_map(raw)
        self._cache_put(cache_key, parsed, time.monotonic())
        return parsed

