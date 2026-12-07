"""Unified live USDT/USDC cross-rate normalization for CEX x Hyperliquid basis pricing.

Hyperliquid perpetuals quote in USDC while major CEX linear perpetuals (Binance, OKX,
Bybit, Gate, Bitget, MEXC, Phemex) quote in USDT. When USDT trades at 0.9985-1.0015 USDC,
raw unadjusted price comparisons create 10-15 bps phantom spreads.

Strictly read-only (zero API keys, public spot ticker queries only).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
import math
import statistics
import time
from typing import Any

import httpx

BINANCE_USDCUSDT_URL = "https://api.binance.com/api/v3/ticker/bookTicker"
OKX_USDCUSDT_URL = "https://www.okx.com/api/v5/market/ticker"
BYBIT_USDCUSDT_URL = "https://api.bybit.com/v5/market/tickers"

FX_SANITY_MIN = 0.98
FX_SANITY_MAX = 1.02

USDT_QUOTED_CEX_VENUES: frozenset[str] = frozenset(
    {"binance", "bybit", "okx", "gate", "bitget", "mexc", "phemex"}
)

_FX_CACHE: dict[str, tuple[int, UsdtUsdcFxQuote]] = {}


@dataclass(frozen=True, slots=True)
class UsdtUsdcFxQuote:
    """Consensus USDT/USDC cross-rate quote.

    Convention:
    * ``usdt_per_usdc`` is the ``USDCUSDT`` spot rate (USDT received per 1 USDC).
    * ``usdc_per_usdt`` is ``1.0 / usdt_per_usdc`` (USDC received per 1 USDT).
    * ``peg_deviation_bps`` is ``(usdt_per_usdc - 1.0) * 1e4`` (positive when USDC
      trades at a premium to USDT).
    """

    usdt_per_usdc: float
    usdc_per_usdt: float
    peg_deviation_bps: float
    sources: dict[str, float]
    is_fallback: bool
    ts_ms: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def clear_fx_cache() -> None:
    """Clear the process-level in-memory USDT/USDC FX TTL cache."""
    _FX_CACHE.clear()


def _opt_float(val: object) -> float | None:
    if val is None or isinstance(val, bool) or type(val).__name__ in ("bool", "bool_"):
        return None
    try:
        x = float(val)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def _valid_fx(rate: float | None) -> float | None:
    if rate is None or not math.isfinite(rate):
        return None
    if FX_SANITY_MIN <= rate <= FX_SANITY_MAX:
        return float(rate)
    return None


def _parse_binance_usdcusdt(payload: Any) -> float | None:
    if not isinstance(payload, dict):
        return None
    bid = _opt_float(payload.get("bidPrice"))
    ask = _opt_float(payload.get("askPrice"))
    if bid is not None and ask is not None and bid > 0.0 and ask > 0.0:
        return _valid_fx(0.5 * (bid + ask))
    return _valid_fx(_opt_float(payload.get("price") or payload.get("lastPrice")))


def _parse_okx_usdcusdt(payload: Any) -> float | None:
    if not isinstance(payload, dict):
        return None
    rows = payload.get("data")
    if not isinstance(rows, list) or not rows or not isinstance(rows[0], dict):
        return None
    row = rows[0]
    bid = _opt_float(row.get("bidPx"))
    ask = _opt_float(row.get("askPx"))
    if bid is not None and ask is not None and bid > 0.0 and ask > 0.0:
        return _valid_fx(0.5 * (bid + ask))
    return _valid_fx(_opt_float(row.get("last")))


def _parse_bybit_usdcusdt(payload: Any) -> float | None:
    if not isinstance(payload, dict):
        return None
    result = payload.get("result")
    rows = result.get("list") if isinstance(result, dict) else None
    if not isinstance(rows, list) or not rows or not isinstance(rows[0], dict):
        return None
    row = rows[0]
    bid = _opt_float(row.get("bid1Price"))
    ask = _opt_float(row.get("ask1Price"))
    if bid is not None and ask is not None and bid > 0.0 and ask > 0.0:
        return _valid_fx(0.5 * (bid + ask))
    return _valid_fx(_opt_float(row.get("lastPrice")))


def build_fx_quote_from_sources(
    raw_sources: dict[str, float],
    *,
    ts_ms: int | None = None,
) -> UsdtUsdcFxQuote:
    """Build a consensus ``UsdtUsdcFxQuote`` via median across ``[0.98, 1.02]``-filtered venues."""
    now_ts = int(ts_ms if ts_ms is not None else time.time() * 1000)
    clean: dict[str, float] = {}
    for venue, val in raw_sources.items():
        v = _valid_fx(_opt_float(val))
        if v is not None:
            clean[str(venue).strip().lower()] = round(v, 8)
    if not clean:
        return UsdtUsdcFxQuote(
            usdt_per_usdc=1.0,
            usdc_per_usdt=1.0,
            peg_deviation_bps=0.0,
            sources={},
            is_fallback=True,
            ts_ms=now_ts,
        )
    med = float(statistics.median(clean.values()))
    usdc_per_usdt = 1.0 / med
    peg_dev_bps = (med - 1.0) * 1e4
    return UsdtUsdcFxQuote(
        usdt_per_usdc=round(med, 8),
        usdc_per_usdt=round(usdc_per_usdt, 8),
        peg_deviation_bps=round(peg_dev_bps, 4),
        sources=clean,
        is_fallback=False,
        ts_ms=now_ts,
    )


def fetch_usdt_usdc_fx_rate(
    *,
    client: httpx.Client | None = None,
    timeout_s: float = 3.0,
    cache_ttl_s: float = 60.0,
    now_ms: int | None = None,
    use_cache: bool | None = None,
) -> UsdtUsdcFxQuote:
    """Fetch median live ``USDCUSDT`` spot rate across Binance, OKX, and Bybit.

    Filters out venues outside ``[0.98, 1.02]`` and falls back cleanly to ``1.0``
    (``is_fallback=True``) when offline or when all venues fail.
    """
    ts_now = int(now_ms if now_ms is not None else time.time() * 1000)
    cache_enabled = (client is None) if use_cache is None else bool(use_cache)
    cache_key = "usdt_usdc_fx"

    if cache_enabled and cache_ttl_s > 0.0:
        cached = _FX_CACHE.get(cache_key)
        if cached is not None and (ts_now - cached[0]) <= float(cache_ttl_s) * 1000.0:
            return cached[1]

    own_client = client is None
    http_client = client or httpx.Client(timeout=timeout_s)
    collected: dict[str, float] = {}
    try:
        queries = (
            ("binance", BINANCE_USDCUSDT_URL, {"symbol": "USDCUSDT"}, _parse_binance_usdcusdt),
            ("okx", OKX_USDCUSDT_URL, {"instId": "USDC-USDT"}, _parse_okx_usdcusdt),
            ("bybit", BYBIT_USDCUSDT_URL, {"category": "spot", "symbol": "USDCUSDT"}, _parse_bybit_usdcusdt),
        )
        for venue, url, params, parser in queries:
            try:
                resp = http_client.get(url, params=params)
                if resp.status_code != 200:
                    continue
                rate = parser(resp.json())
                if rate is not None:
                    collected[venue] = rate
            except Exception:
                continue
    finally:
        if own_client:
            http_client.close()

    quote = build_fx_quote_from_sources(collected, ts_ms=ts_now)
    if cache_enabled and cache_ttl_s > 0.0 and not quote.is_fallback:
        _FX_CACHE[cache_key] = (ts_now, quote)
    return quote


def resolve_usdt_per_usdc(fx: UsdtUsdcFxQuote | float | None) -> float:
    """Extract validated ``usdt_per_usdc`` scalar from a quote or float (defaulting to ``1.0``)."""
    if fx is None:
        return 1.0
    if isinstance(fx, UsdtUsdcFxQuote):
        val = _valid_fx(fx.usdt_per_usdc)
        return val if val is not None else 1.0
    val = _valid_fx(_opt_float(fx))
    if val is not None:
        return val
    raw = _opt_float(fx)
    if raw is not None and raw > 0.0:
        return raw
    return 1.0


def normalize_usdt_price_to_usdc(
    price_usdt: float,
    fx: UsdtUsdcFxQuote | float,
) -> float:
    """Convert a USDT-quoted price to USDC using ``price_usdc = price_usdt / usdt_per_usdc``."""
    px = _opt_float(price_usdt)
    if px is None or px <= 0.0:
        return float(price_usdt)
    rate = resolve_usdt_per_usdc(fx)
    if abs(rate - 1.0) <= 1e-12:
        return px
    return px / rate


def compute_fx_adjusted_basis_bps(
    hl_usdc_price: float,
    cex_usdt_price: float,
    fx: UsdtUsdcFxQuote | float,
    *,
    short_hl: bool = True,
) -> float:
    """Compute basis in bps after normalizing the CEX USDT price into USDC.

    * ``short_hl=True`` (short HL / long CEX): ``(hl_usdc - cex_usdc) / cex_usdc * 1e4``.
    * ``short_hl=False`` (long HL / short CEX): ``(cex_usdc - hl_usdc) / hl_usdc * 1e4``.
    """
    hl_px = _opt_float(hl_usdc_price)
    cex_usdc = normalize_usdt_price_to_usdc(cex_usdt_price, fx)
    if hl_px is None or hl_px <= 0.0 or not math.isfinite(cex_usdc) or cex_usdc <= 0.0:
        return 0.0
    if short_hl:
        return (hl_px - cex_usdc) / cex_usdc * 1e4
    return (cex_usdc - hl_px) / hl_px * 1e4


def normalize_cex_l2_book_to_usdc(
    bids: Sequence[tuple[float, float]] | Any,
    asks: Sequence[tuple[float, float]] | Any,
    fx: UsdtUsdcFxQuote | float,
) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    """Scale CEX USDT L2 orderbook prices ``(px, sz)`` into USDC while preserving base size ``sz``."""
    rate = resolve_usdt_per_usdc(fx)

    def _scale_side(levels: Any) -> list[tuple[float, float]]:
        if not isinstance(levels, (list, tuple)):
            return []
        out: list[tuple[float, float]] = []
        for lv in levels:
            if isinstance(lv, (list, tuple)) and len(lv) >= 2:
                px = _opt_float(lv[0])
                sz = _opt_float(lv[1])
                if px is not None and sz is not None and px > 0.0 and sz >= 0.0:
                    out.append((px / rate if abs(rate - 1.0) > 1e-12 else px, sz))
        return out

    return _scale_side(bids), _scale_side(asks)


__all__ = [
    "BINANCE_USDCUSDT_URL",
    "OKX_USDCUSDT_URL",
    "BYBIT_USDCUSDT_URL",
    "FX_SANITY_MIN",
    "FX_SANITY_MAX",
    "USDT_QUOTED_CEX_VENUES",
    "UsdtUsdcFxQuote",
    "clear_fx_cache",
    "build_fx_quote_from_sources",
    "fetch_usdt_usdc_fx_rate",
    "resolve_usdt_per_usdc",
    "normalize_usdt_price_to_usdc",
    "compute_fx_adjusted_basis_bps",
    "normalize_cex_l2_book_to_usdc",
]
