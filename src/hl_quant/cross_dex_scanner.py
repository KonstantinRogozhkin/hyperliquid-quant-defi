"""Read-only Cross-DEX perpetual arbitrage scanner v2 (5 Perp DEXs + L2 Depth VWAP).

Zero auth, zero orders. Normalizes live public perpetual snapshots & L2 orderbooks from:
* **Hyperliquid** (``metaAndAssetCtxs`` + ``l2Book`` — 1h funding)
* **Lighter** (``mainnet.zklighter.elliot.ai`` — 8h-normalized funding + ``orderBookOrders``)
* **Extended** (``api.starknet.extended.exchange`` — 1h funding + ``/orderbook``)
* **dYdX v4** (``indexer.dydx.trade`` — 1h funding + ``/orderbooks/perpetualMarket``)
* **Paradex** (``api.prod.paradex.trade`` — interval-normalized funding + ``/orderbook``)

Computes both headline funding spreads and **true L2 depth-weighted VWAP executable spreads**
for ``$10k`` and ``$50k`` clip sizes plus bridge/rebalancing drag.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
import math
import threading
import time
from typing import Any, Iterable

import httpx
import pandas as pd

from hl_quant.common.io import dict_or_empty
from hl_quant.common.num import as_float, strict_float
from hl_quant.common.degradation import note_degraded

HL_INFO_URL = "https://api.hyperliquid.xyz/info"
DYDX_MARKETS_URL = "https://indexer.dydx.trade/v4/perpetualMarkets"
DYDX_BOOK_URL = "https://indexer.dydx.trade/v4/orderbooks/perpetualMarket"
PARADEX_SUMMARY_URL = "https://api.prod.paradex.trade/v1/markets/summary"
PARADEX_BOOK_URL = "https://api.prod.paradex.trade/v1/orderbook"
LIGHTER_BASE_URL = "https://mainnet.zklighter.elliot.ai/api/v1"
EXTENDED_MARKETS_URL = "https://api.starknet.extended.exchange/api/v1/info/markets"
ASTER_FAPI = "https://fapi.asterdex.com"
VARIATIONAL_STATS_URL = "https://omni-client-api.prod.ap-northeast-1.variational.io/metadata/v2/stats"
GRVT_MARKET_DATA_URL = "https://market-data.grvt.io/full/v1"
HOURS_PER_YEAR = 8760.0

_ASTER_FUNDING_INFO_LOCK = threading.Lock()
_ASTER_FUNDING_INFO_CACHE: dict[Any, tuple[float, dict[str, float]]] = {}
_ASTER_FUNDING_INFO_TTL_S = 1800.0
_ASTER_OI_LOCK = threading.Lock()
_ASTER_OI_CACHE: dict[Any, dict[str, tuple[float, float]]] = {}
_ASTER_OI_TTL_S = 300.0
_VARIATIONAL_BOOK_LOCK = threading.Lock()
_VARIATIONAL_BOOK_CACHE: dict[Any, tuple[float, dict[str, tuple[list[tuple[float, float]], list[tuple[float, float]]]]]] = {}
_VARIATIONAL_BOOK_TTL_S = 120.0
_GRVT_INST_LOCK = threading.Lock()
_GRVT_INST_CACHE: dict[Any, tuple[float, dict[str, tuple[str, float]]]] = {}
_GRVT_INST_TTL_S = 1800.0


@dataclass(frozen=True, slots=True)
class DexMarketQuote:
    dex: str
    coin: str
    raw_symbol: str
    mark_px: float
    funding_rate_h: float
    funding_apr_pct: float
    day_vol_usd: float
    oi_usd: float
    spread_bps: float | None
    oracle_px: float | None = None
    funding_interval_h: float | None = None
    next_funding_ms: int | None = None
    vol_missing: bool = False
    interval_verified: bool = True
    oi_missing: bool = False
    max_leverage: int | None = None  # Hyperliquid only: maintenance margin is half the initial margin at it

    @property
    def open_interest_usd(self) -> float | None:
        """Return USD open interest, or ``None`` when OI was not fetched/available."""
        return None if self.oi_missing else float(self.oi_usd)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["open_interest_usd"] = self.open_interest_usd
        return d


def is_mark_price_parity_ok(
    px_a: float,
    px_b: float,
    *,
    min_ratio: float = 0.85,
    max_ratio: float = 1.15,
) -> bool:
    """Return True iff two cross-venue mark prices are finite, positive, and within ``[min_ratio, max_ratio]``.

    Blocks cross-venue ticker collisions (e.g. Bybit ``PURRUSDT`` vs Hyperliquid ``PURR`` at 120x ratio).
    """
    if not (math.isfinite(px_a) and math.isfinite(px_b) and px_a > 0.0 and px_b > 0.0):
        return False
    ratio = px_a / px_b
    return float(min_ratio) <= ratio <= float(max_ratio)


K_PREFIX_BASES: frozenset[str] = frozenset({"PEPE", "BONK", "SHIB", "FLOKI", "DOGS", "NEIRO", "LUNC"})

DEFAULT_VENUE_RT_FEE_BPS: dict[str, float] = {
    "lighter": 9.0,  # 2 * (4.5 HL + 0.0 Lighter)
    "aster": 9.0,  # 2 * (4.5 HL + 0.0 Aster maker)
    "variational": 9.0,  # 2 * (4.5 HL + 0.0 Variational RFQ fee; RFQ spread modeled via L2 tiers)
    "grvt": 18.0,  # 2 * (4.5 HL + 4.5 GRVT taker; GRVT maker is -0.1 bps rebate)
    "extended": 13.0,  # 2 * (4.5 HL + 2.0 Extended)
    "paradex": 15.0,  # 2 * (4.5 HL + 3.0 Paradex)
    "dydx": 15.0,  # 2 * (4.5 HL + 3.0 dYdX)
}


def default_round_trip_fee_bps(other_dex: str, *, bridge_drag_bps: float = 0.0) -> float:
    """Return conservative two-leg round-trip fee (plus optional bridge drag) for ``other_dex``."""
    base = DEFAULT_VENUE_RT_FEE_BPS.get(str(other_dex or "").strip().lower(), 13.0)
    return base + float(bridge_drag_bps)


def _normalize_coin(raw_base: str) -> str:
    raw = raw_base.strip()
    if not raw:
        return ""
    if len(raw) > 1 and raw[0] == "k" and raw[1:] == raw[1:].upper() and any(ch.isalpha() for ch in raw[1:]):
        return "k" + raw[1:].upper()
    s = raw.upper()
    if s.startswith("1000") and len(s) > 4 and not s[4].isdigit():
        return "k" + s[4:]
    if s.endswith("1000") and len(s) > 4 and s[:-4] in K_PREFIX_BASES:
        return "k" + s[:-4]
    if s.startswith("K") and s[1:] in K_PREFIX_BASES:
        return "k" + s[1:]
    return s


# --------------------------------------------------------------------------- 5-DEX Public Readers


def fetch_hyperliquid_quotes(
    client: httpx.Client,
    *,
    info_url: str = HL_INFO_URL,
) -> dict[str, DexMarketQuote]:
    resp = client.post(info_url, json={"type": "metaAndAssetCtxs"})
    resp.raise_for_status()
    payload = resp.json()
    universe, ctxs = payload[0]["universe"], payload[1]
    out: dict[str, DexMarketQuote] = {}
    for asset, ctx in zip(universe, ctxs, strict=False):
        if asset.get("isDelisted"):
            continue
        raw_coin = str(asset.get("name") or "").strip()
        if not raw_coin:
            continue
        coin = _normalize_coin(raw_coin)
        mark = as_float(ctx.get("markPx"))
        if mark <= 0:
            continue
        rate_h = as_float(ctx.get("funding"))
        oi_usd = as_float(ctx.get("openInterest")) * mark
        vol_usd = as_float(ctx.get("dayNtlVlm"))
        imp = ctx.get("impactPxs")
        sp_bps = None
        if isinstance(imp, list) and len(imp) == 2:
            b, a = as_float(imp[0]), as_float(imp[1])
            if b > 0 and a >= b:
                sp_bps = (a - b) / (0.5 * (a + b)) * 1e4
        out[coin] = DexMarketQuote(
            dex="hyperliquid",
            coin=coin,
            raw_symbol=raw_coin,
            mark_px=mark,
            funding_rate_h=rate_h,
            funding_apr_pct=rate_h * HOURS_PER_YEAR * 100.0,
            day_vol_usd=vol_usd,
            oi_usd=oi_usd,
            spread_bps=sp_bps,
            oracle_px=as_float(ctx.get("oraclePx")) or None,
            funding_interval_h=1.0,
            next_funding_ms=((int(time.time()) // 3600) + 1) * 3_600_000,
            max_leverage=int(as_float(asset.get("maxLeverage"))) or None,
        )
    return out


def fetch_dydx_quotes(client: httpx.Client) -> dict[str, DexMarketQuote]:
    resp = client.get(DYDX_MARKETS_URL)
    resp.raise_for_status()
    markets = (resp.json() or {}).get("markets") or {}
    out: dict[str, DexMarketQuote] = {}
    for ticker, item in markets.items():
        if not isinstance(item, dict) or item.get("status") != "ACTIVE":
            continue
        if not str(ticker).endswith("-USD"):
            continue
        coin = _normalize_coin(str(ticker).split("-")[0])
        px = as_float(item.get("oraclePrice"))
        if px <= 0:
            continue
        rate_h = as_float(item.get("nextFundingRate"))
        vol_usd = as_float(item.get("volume24H"))
        oi_usd = as_float(item.get("openInterest")) * px
        out[coin] = DexMarketQuote(
            dex="dydx",
            coin=coin,
            raw_symbol=str(ticker),
            mark_px=px,
            funding_rate_h=rate_h,
            funding_apr_pct=rate_h * HOURS_PER_YEAR * 100.0,
            day_vol_usd=vol_usd,
            oi_usd=oi_usd,
            spread_bps=None,
            funding_interval_h=1.0,
        )
    return out


def fetch_paradex_quotes(client: httpx.Client) -> dict[str, DexMarketQuote]:
    resp = client.get(PARADEX_SUMMARY_URL, params={"market": "ALL"})
    resp.raise_for_status()
    rows = (resp.json() or {}).get("results") or []
    out: dict[str, DexMarketQuote] = {}
    for item in rows:
        if not isinstance(item, dict):
            continue
        sym = str(item.get("symbol") or "")
        if not sym.endswith("-USD-PERP"):
            continue
        coin = _normalize_coin(sym.split("-")[0])
        px = as_float(item.get("mark_price"))
        if px <= 0:
            continue
        raw_iv = as_float(item.get("funding_interval_minutes"), default=480.0)
        interval_min = raw_iv if raw_iv > 0 else 480.0
        interval_h = max(1.0, interval_min / 60.0)
        rate_h = as_float(item.get("funding_rate")) / interval_h
        vol_usd = as_float(item.get("volume_24h"))
        oi_usd = as_float(item.get("open_interest")) * px
        bid, ask = as_float(item.get("bid")), as_float(item.get("ask"))
        sp_bps = (ask - bid) / (0.5 * (ask + bid)) * 1e4 if bid > 0 and ask >= bid else None
        out[coin] = DexMarketQuote(
            dex="paradex",
            coin=coin,
            raw_symbol=sym,
            mark_px=px,
            funding_rate_h=rate_h,
            funding_apr_pct=rate_h * HOURS_PER_YEAR * 100.0,
            day_vol_usd=vol_usd,
            oi_usd=oi_usd,
            spread_bps=sp_bps,
            funding_interval_h=interval_h,
        )
    return out


def fetch_lighter_quotes(client: httpx.Client) -> dict[str, DexMarketQuote]:
    """Fetch Lighter perp markets & 8h-normalized funding rates (divided by 8 -> 1h rate)."""
    ob_r = client.get(f"{LIGHTER_BASE_URL}/orderBookDetails")
    ob_r.raise_for_status()
    fr_r = client.get(f"{LIGHTER_BASE_URL}/funding-rates")
    fr_r.raise_for_status()

    fund_by_mid: dict[int, float] = {}
    for item in (fr_r.json() or {}).get("funding_rates") or []:
        if str(item.get("exchange")) == "lighter" and item.get("market_id") is not None:
            # Verified against HL/Binance in the same endpoint: rates are 8-hour funding fractions.
            fund_by_mid[int(item["market_id"])] = as_float(item.get("rate")) / 8.0

    out: dict[str, DexMarketQuote] = {}
    for item in (ob_r.json() or {}).get("order_book_details") or []:
        if item.get("market_type") != "perp" or item.get("status") != "active":
            continue
        sym = str(item.get("symbol") or "").strip()
        mid = item.get("market_id")
        if not sym or mid is None or int(mid) not in fund_by_mid:
            continue
        bid = next(
            (v for v in (as_float(item.get(k)) for k in ("best_bid_price", "best_bid", "bid_price", "bid")) if v > 0),
            0.0,
        )
        ask = next(
            (v for v in (as_float(item.get(k)) for k in ("best_ask_price", "best_ask", "ask_price", "ask")) if v > 0),
            0.0,
        )
        mark_cand = as_float(item.get("mark_price"))
        index_px = next(
            (v for v in (as_float(item.get(k)) for k in ("index_price", "oracle_price")) if v > 0),
            0.0,
        )
        oracle_px = index_px if index_px > 0 else None
        sp_bps: float | None = None
        if bid > 0 and ask >= bid and (ask - bid) / (0.5 * (ask + bid)) <= 0.20:
            px = 0.5 * (bid + ask)
            sp_bps = (ask - bid) / px * 1e4
        elif mark_cand > 0:
            px = mark_cand
        elif index_px > 0:
            px = index_px
        else:
            px = as_float(item.get("last_trade_price"))
        if px <= 0:
            continue
        coin = _normalize_coin(sym)
        rate_h = fund_by_mid[int(mid)]
        vol_usd = as_float(item.get("daily_quote_token_volume"))
        oi_usd = as_float(item.get("open_interest")) * px
        out[coin] = DexMarketQuote(
            dex="lighter",
            coin=coin,
            raw_symbol=str(int(mid)),  # market_id needed by orderBookOrders
            mark_px=px,
            funding_rate_h=rate_h,
            funding_apr_pct=rate_h * HOURS_PER_YEAR * 100.0,
            day_vol_usd=vol_usd,
            oi_usd=oi_usd,
            spread_bps=sp_bps,
            funding_interval_h=1.0,
            oracle_px=oracle_px,
        )
    return out


def fetch_extended_quotes(client: httpx.Client) -> dict[str, DexMarketQuote]:
    """Fetch Extended (Starknet) perp markets & 1h funding rates."""
    resp = client.get(EXTENDED_MARKETS_URL)
    resp.raise_for_status()
    rows = (resp.json() or {}).get("data") or []
    out: dict[str, DexMarketQuote] = {}
    for item in rows:
        if not isinstance(item, dict) or item.get("type") != "PERPETUAL":
            continue
        if item.get("status") not in (None, "ACTIVE") or item.get("active") is False:
            continue
        name = str(item.get("name") or "")
        if not name.endswith("-USD"):
            continue
        st = item.get("marketStats") or {}
        px = as_float(st.get("markPrice")) if as_float(st.get("markPrice")) > 0 else as_float(st.get("lastPrice"))
        if px <= 0:
            continue
        coin = _normalize_coin(name.split("-")[0])
        rate_h = as_float(st.get("fundingRate"))
        vol_usd = as_float(st.get("dailyVolume"))
        oi_usd = as_float(st.get("openInterest"))
        bid, ask = as_float(st.get("bidPrice")), as_float(st.get("askPrice"))
        sp_bps = (ask - bid) / (0.5 * (ask + bid)) * 1e4 if bid > 0 and ask >= bid else None
        out[coin] = DexMarketQuote(
            dex="extended",
            coin=coin,
            raw_symbol=name,
            mark_px=px,
            funding_rate_h=rate_h,
            funding_apr_pct=rate_h * HOURS_PER_YEAR * 100.0,
            day_vol_usd=vol_usd,
            oi_usd=oi_usd,
            spread_bps=sp_bps,
            funding_interval_h=1.0,
        )
    return out


def fetch_aster_quotes(
    client: httpx.Client,
    *,
    fetch_oi_limit: int = 35,
    oi_min_abs_apr_pct: float = 18.0,
    oi_budget_sec: float = 2.5,
    oi_priority_coins: Iterable[str] | None = None,
    hl_coins: Iterable[str] | None = None,
    hl_quotes: dict[str, DexMarketQuote] | None = None,
) -> dict[str, DexMarketQuote]:
    """Fetch zero-key live USDT-M perpetual quotes & 1h-normalized funding from Aster DEX (0.0 bps maker)."""
    prem_r = client.get(f"{ASTER_FAPI}/fapi/v1/premiumIndex")
    prem_r.raise_for_status()
    prem_body = prem_r.json()
    prem_rows = prem_body if isinstance(prem_body, list) else []

    transport = getattr(client, "_transport", None)
    cache_key: Any = "live" if isinstance(transport, httpx.HTTPTransport) else ("mock", id(transport or client))
    now_mono = time.monotonic()
    with _ASTER_FUNDING_INFO_LOCK:
        cached_ts, cached_map = _ASTER_FUNDING_INFO_CACHE.get(cache_key, (0.0, {}))
        cache_fresh = bool(cached_map) and (now_mono - cached_ts) < _ASTER_FUNDING_INFO_TTL_S
        interval_map: dict[str, float] = dict(cached_map)
    if not cache_fresh:
        try:
            fi_r = client.get(f"{ASTER_FAPI}/fapi/v1/fundingInfo")
            if fi_r.status_code == 200 and isinstance(fi_r.json(), list):
                fresh_map: dict[str, float] = {}
                for row in fi_r.json():
                    if isinstance(row, dict) and row.get("symbol"):
                        iv = as_float(row.get("fundingIntervalHours"), 0.0)
                        if iv > 0.0:
                            fresh_map[str(row["symbol"])] = iv
                if fresh_map:
                    interval_map = fresh_map
                    with _ASTER_FUNDING_INFO_LOCK:
                        if len(_ASTER_FUNDING_INFO_CACHE) > 64 and cache_key not in _ASTER_FUNDING_INFO_CACHE:
                            _ASTER_FUNDING_INFO_CACHE.clear()
                        _ASTER_FUNDING_INFO_CACHE[cache_key] = (now_mono, dict(fresh_map))
        except Exception as exc:
            note_degraded(__name__, "aster.funding_info", exc)

    vol_map: dict[str, float] = {}
    vol_ok = False
    try:
        t24_r = client.get(f"{ASTER_FAPI}/fapi/v1/ticker/24hr")
        if t24_r.status_code == 200 and isinstance(t24_r.json(), list):
            vol_ok = True
            for row in t24_r.json():
                if isinstance(row, dict) and row.get("symbol"):
                    vol_map[str(row["symbol"])] = max(0.0, as_float(row.get("quoteVolume"), 0.0))
    except Exception as exc:
        note_degraded(__name__, "aster.ticker_24hr", exc)

    bbo_map: dict[str, float] = {}
    try:
        bt_r = client.get(f"{ASTER_FAPI}/fapi/v1/ticker/bookTicker")
        if bt_r.status_code == 200 and isinstance(bt_r.json(), list):
            for row in bt_r.json():
                if isinstance(row, dict) and row.get("symbol"):
                    bid = as_float(row.get("bidPrice"), 0.0)
                    ask = as_float(row.get("askPrice"), 0.0)
                    if bid > 0.0 and ask >= bid:
                        bbo_map[str(row["symbol"])] = (ask - bid) / (0.5 * (ask + bid)) * 1e4
    except Exception as exc:
        note_degraded(__name__, "aster.book_ticker", exc)

    out: dict[str, DexMarketQuote] = {}
    for item in prem_rows:
        if not isinstance(item, dict):
            continue
        raw_sym = str(item.get("symbol") or "").strip()
        if not raw_sym.endswith("USDT"):
            continue
        coin = _normalize_coin(raw_sym[:-4])
        if not coin:
            continue
        mark = as_float(item.get("markPrice"), 0.0)
        if mark <= 0.0:
            continue
        interval_h = max(1.0, interval_map.get(raw_sym) or as_float(item.get("fundingIntervalHours"), 0.0) or 8.0)
        rate_raw = as_float(item.get("lastFundingRate"), 0.0)
        rate_h = rate_raw / interval_h
        next_ms = int(as_float(item.get("nextFundingTime"), 0.0)) or None
        oracle_px = as_float(item.get("indexPrice"), 0.0) or None
        out[coin] = DexMarketQuote(
            dex="aster",
            coin=coin,
            raw_symbol=raw_sym,
            mark_px=mark,
            funding_rate_h=rate_h,
            funding_apr_pct=rate_h * HOURS_PER_YEAR * 100.0,
            day_vol_usd=vol_map.get(raw_sym, 0.0),
            oi_usd=0.0,
            spread_bps=bbo_map.get(raw_sym),
            oracle_px=oracle_px,
            funding_interval_h=interval_h,
            next_funding_ms=next_ms,
            vol_missing=not vol_ok,
            oi_missing=True,
        )

    if fetch_oi_limit > 0 and out:
        prio_set = {str(c).strip().upper() for c in (oi_priority_coins or ()) if str(c).strip()}
        hl_apr_by_upper: dict[str, float] = {}
        if hl_quotes:
            for hc, hq in hl_quotes.items():
                hl_apr_by_upper[str(hc).strip().upper()] = as_float(getattr(hq, "funding_apr_pct", 0.0), 0.0)
        hl_coin_set: set[str] | None = None
        if hl_coins is not None:
            hl_coin_set = {str(c).strip().upper() for c in hl_coins if str(c).strip()}
        elif hl_apr_by_upper:
            hl_coin_set = set(hl_apr_by_upper.keys())

        def _aster_spread_score(q_item: DexMarketQuote) -> float:
            cu = q_item.coin.upper()
            if cu in hl_apr_by_upper:
                return abs(hl_apr_by_upper[cu] - q_item.funding_apr_pct)
            return abs(q_item.funding_apr_pct)

        cands = [
            q
            for q in out.values()
            if (q.coin.upper() in prio_set)
            or (
                (hl_coin_set is None or q.coin.upper() in hl_coin_set)
                and _aster_spread_score(q) >= max(0.0, float(oi_min_abs_apr_pct))
                and (not vol_ok or q.day_vol_usd >= 250_000.0)
            )
        ]
        cands.sort(
            key=lambda q: (
                0 if q.coin.upper() in prio_set else (1 if (hl_coin_set and q.coin.upper() in hl_coin_set) else 2),
                -_aster_spread_score(q),
                -q.day_vol_usd,
            )
        )
        # Backfill remaining OI slots up to fetch_oi_limit with top-volume coins (still scoped to hl_coin_set if given)
        if len(cands) < int(fetch_oi_limit):
            seen_c = {q.coin for q in cands}
            vol_backfill = [
                q
                for q in out.values()
                if q.coin not in seen_c
                and (hl_coin_set is None or q.coin.upper() in hl_coin_set)
                and (not vol_ok or q.day_vol_usd >= 1_000_000.0)
            ]
            vol_backfill.sort(key=lambda q: (-q.day_vol_usd, -_aster_spread_score(q)))
            cands.extend(vol_backfill[: max(0, int(fetch_oi_limit) - len(cands))])
        oi_deadline = time.monotonic() + max(0.25, float(oi_budget_sec))
        with _ASTER_OI_LOCK:
            cached_oi = dict(_ASTER_OI_CACHE.get(cache_key) or {})
        updated_oi: dict[str, tuple[float, float]] = {}
        resolved_oi: dict[str, tuple[DexMarketQuote, float]] = {}
        to_fetch: list[DexMarketQuote] = []
        for q in cands[: int(fetch_oi_limit)]:
            c_entry = cached_oi.get(q.raw_symbol)
            if c_entry is not None and (now_mono - c_entry[0]) < _ASTER_OI_TTL_S:
                if c_entry[1] > 0.0:
                    resolved_oi[q.coin] = (q, c_entry[1])
            else:
                to_fetch.append(q)

        def _fetch_one_oi(q_item: DexMarketQuote) -> tuple[DexMarketQuote, float]:
            rem_sec = oi_deadline - time.monotonic()
            if rem_sec <= 0.05:
                return q_item, 0.0
            try:
                try:
                    oi_r = client.get(
                        f"{ASTER_FAPI}/fapi/v1/openInterest",
                        params={"symbol": q_item.raw_symbol},
                        timeout=min(1.2, rem_sec),
                    )
                except TypeError:
                    oi_r = client.get(f"{ASTER_FAPI}/fapi/v1/openInterest", params={"symbol": q_item.raw_symbol})
                if oi_r.status_code == 200 and isinstance(oi_r.json(), dict):
                    oi_qty = max(0.0, as_float(oi_r.json().get("openInterest"), 0.0))
                    if oi_qty > 0.0 and q_item.mark_px > 0.0:
                        return q_item, round(oi_qty * q_item.mark_px, 2)
            except Exception:
                return q_item, 0.0
            return q_item, 0.0

        if to_fetch:
            workers = min(6, len(to_fetch))
            if workers <= 1:
                q_item, oi_val = _fetch_one_oi(to_fetch[0])
                if oi_val > 0.0:
                    resolved_oi[q_item.coin] = (q_item, oi_val)
                    updated_oi[q_item.raw_symbol] = (now_mono, oi_val)
            else:
                pool = ThreadPoolExecutor(max_workers=workers)
                try:
                    fut_map = {pool.submit(_fetch_one_oi, q_item): q_item for q_item in to_fetch}
                    rem_total = max(0.1, oi_deadline - time.monotonic())
                    try:
                        for fut in as_completed(fut_map, timeout=rem_total):
                            try:
                                q_item, oi_val = fut.result()
                                if oi_val > 0.0:
                                    resolved_oi[q_item.coin] = (q_item, oi_val)
                                    updated_oi[q_item.raw_symbol] = (now_mono, oi_val)
                            except Exception as exc:
                                note_degraded(__name__, "aster.open_interest", exc)
                    except TimeoutError:
                        pass
                finally:
                    pool.shutdown(wait=False, cancel_futures=True)

        for coin_k, (q, oi_val) in resolved_oi.items():
            out[coin_k] = DexMarketQuote(
                dex=q.dex,
                coin=q.coin,
                raw_symbol=q.raw_symbol,
                mark_px=q.mark_px,
                funding_rate_h=q.funding_rate_h,
                funding_apr_pct=q.funding_apr_pct,
                day_vol_usd=q.day_vol_usd,
                oi_usd=oi_val,
                spread_bps=q.spread_bps,
                oracle_px=q.oracle_px,
                funding_interval_h=q.funding_interval_h,
                next_funding_ms=q.next_funding_ms,
                vol_missing=q.vol_missing,
                oi_missing=False,
            )
        if updated_oi:
            with _ASTER_OI_LOCK:
                if len(_ASTER_OI_CACHE) > 64 and cache_key not in _ASTER_OI_CACHE:
                    _ASTER_OI_CACHE.clear()
                bucket = _ASTER_OI_CACHE.setdefault(cache_key, {})
                bucket.update(updated_oi)
    return out


def estimate_variational_rfq_spread_bps(
    quotes_obj: dict[str, Any] | None,
    *,
    clip_usd: float = 10_000.0,
    fallback_base_spread_bps: float | None = None,
) -> float | None:
    """Linear-in-size Variational Omni RFQ full spread (bps) interpolated between ``size_1k`` and ``size_100k``."""
    if not isinstance(quotes_obj, dict):
        return fallback_base_spread_bps

    def _sp_bps(tier_key: str) -> float | None:
        t_obj = quotes_obj.get(tier_key)
        if not isinstance(t_obj, dict):
            return None
        b = as_float(t_obj.get("bid"), 0.0)
        a = as_float(t_obj.get("ask"), 0.0)
        if b > 0.0 and a >= b:
            return (a - b) / (0.5 * (a + b)) * 1e4
        return None

    sp_base = _sp_bps("base")
    sp_1k = _sp_bps("size_1k")
    sp_100k = _sp_bps("size_100k")
    c_u = max(0.0, float(clip_usd))
    if sp_1k is not None and sp_100k is not None:
        if c_u <= 1_000.0:
            if sp_base is not None and c_u < 1_000.0:
                frac = c_u / 1_000.0
                return round(sp_base + frac * (sp_1k - sp_base), 3)
            return round(sp_1k, 3)
        frac = min(1.0, (c_u - 1_000.0) / 99_000.0)
        return round(sp_1k + frac * (sp_100k - sp_1k), 3)
    if sp_1k is not None:
        return round(sp_1k, 3)
    if sp_base is not None:
        return round(sp_base, 3)
    return round(float(fallback_base_spread_bps), 3) if fallback_base_spread_bps is not None else None


def _build_variational_rfq_book(
    quotes_obj: dict[str, Any] | None,
    mark_px: float,
) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    """Build a synthetic multi-tier L2 ladder from Variational RFQ quotes (``base``, ``size_1k``, ``size_100k``).

    Constructs incremental dollar tranches so ``compute_book_vwap(book, clip_usd)`` reproduces the
    linear-in-size RFQ execution price accurately across ``$1k–$100k`` clips.
    """
    if not isinstance(quotes_obj, dict) or not (math.isfinite(mark_px) and mark_px > 0.0):
        return [], []

    def _pair(tier_key: str) -> tuple[float, float] | None:
        t_obj = quotes_obj.get(tier_key)
        if not isinstance(t_obj, dict):
            return None
        b = as_float(t_obj.get("bid"), 0.0)
        a = as_float(t_obj.get("ask"), 0.0)
        if b > 0.0 and a >= b:
            return b, a
        return None

    p_base = _pair("base")
    p_1k = _pair("size_1k") or p_base
    p_100k = _pair("size_100k") or p_1k
    if p_1k is None or p_100k is None:
        return [], []
    if p_base is None:
        p_base = p_1k

    # Marginal pricing tiers derived from cumulative RFQ execution costs:
    # At cumulative notional k in [$1k, $100k], linear RFQ execution price is P_cum(k) = P_1 + ((k - 1k)/99k) * (P_100 - P_1),
    # requiring cumulative base quantity U(k) = k / P_cum(k). Setting each marginal tranche's base size to
    # dU = U(k_i) - U(k_{i-1}) and price to (k_i - k_{i-1}) / dU ensures compute_book_vwap(book, k_i) reproduces P_cum(k_i) exactly!
    bids: list[tuple[float, float]] = []
    asks: list[tuple[float, float]] = []
    b1, a1 = min(p_base[0], p_1k[0]), max(p_base[1], p_1k[1])
    b100, a100 = min(b1, p_100k[0]), max(a1, p_100k[1])
    # Top-of-book $1,000 tranche
    u_bid_prev = 1_000.0 / b1
    u_ask_prev = 1_000.0 / a1
    bids.append((b1, u_bid_prev))
    asks.append((a1, u_ask_prev))
    # 5 marginal tranches covering ($1k..$100k]
    knots = (5_000.0, 10_000.0, 25_000.0, 50_000.0, 100_000.0)
    prev_k = 1_000.0
    for k_usd in knots:
        frac = min(1.0, max(0.0, (k_usd - 1_000.0) / 99_000.0))
        b_cum = b1 + frac * (b100 - b1)
        a_cum = a1 + frac * (a100 - a1)
        tranche_usd = k_usd - prev_k
        if b_cum > 0.0 and a_cum >= b_cum and tranche_usd > 0.0:
            u_bid_cur = k_usd / b_cum
            u_ask_cur = k_usd / a_cum
            du_bid = u_bid_cur - u_bid_prev
            du_ask = u_ask_cur - u_ask_prev
            if du_bid > 0.0 and du_ask > 0.0:
                bk = tranche_usd / du_bid
                ak = tranche_usd / du_ask
                if bk > 0.0 and ak >= bk:
                    bids.append((bk, du_bid))
                    asks.append((ak, du_ask))
                    u_bid_prev = u_bid_cur
                    u_ask_prev = u_ask_cur
            else:
                bids.append((b_cum, tranche_usd / b_cum))
                asks.append((a_cum, tranche_usd / a_cum))
                u_bid_prev += tranche_usd / b_cum
                u_ask_prev += tranche_usd / a_cum
        prev_k = k_usd
    bids.sort(key=lambda t: -t[0])
    asks.sort(key=lambda t: t[0])
    return bids, asks


def fetch_variational_quotes(
    client: httpx.Client,
    *,
    stats_url: str = VARIATIONAL_STATS_URL,
) -> dict[str, DexMarketQuote]:
    """Fetch zero-key live perpetual quotes & RFQ spread tiers from Variational Omni (0.0 bps fee)."""
    resp = client.get(stats_url)
    resp.raise_for_status()
    body = resp.json() or {}
    listings = body["listings"] if isinstance(body, dict) and isinstance(body.get("listings"), list) else []

    transport = getattr(client, "_transport", None)
    cache_key: Any = "live" if isinstance(transport, httpx.HTTPTransport) else ("mock", id(transport or client))
    book_updates: dict[str, tuple[list[tuple[float, float]], list[tuple[float, float]]]] = {}
    out: dict[str, DexMarketQuote] = {}

    for item in listings:
        if not isinstance(item, dict):
            continue
        if str(item.get("contract_type") or "perpetual").strip().lower() != "perpetual":
            continue
        raw_ticker = str(item.get("ticker") or "").strip()
        if not raw_ticker:
            continue
        base_raw = raw_ticker[:-5] if raw_ticker.upper().endswith("-PERP") else raw_ticker
        coin = _normalize_coin(base_raw)
        if not coin:
            continue
        mark = as_float(item.get("mark_price"), 0.0)
        if mark <= 0.0:
            continue
        vol_usd = max(0.0, as_float(item.get("volume_24h"), 0.0))
        oi_obj = item.get("open_interest")
        if isinstance(oi_obj, dict):
            long_oi = max(0.0, as_float(oi_obj.get("long_open_interest"), 0.0))
            short_oi = max(0.0, as_float(oi_obj.get("short_open_interest"), 0.0))
            oi_usd = round(0.5 * (long_oi + short_oi), 2) if (long_oi > 0.0 and short_oi > 0.0) else round(max(long_oi, short_oi), 2)
        else:
            oi_usd = round(max(0.0, as_float(oi_obj, 0.0)), 2)

        f_obj = dict_or_empty(item.get("funding"))
        iv_sec = as_float(f_obj.get("interval_seconds"), 28_800.0)
        interval_h = max(1.0, iv_sec / 3600.0) if iv_sec > 0.0 else 8.0
        next_ts_s = as_float(f_obj.get("next_timestamp"), 0.0)
        next_ms = int(next_ts_s * 1000.0) if next_ts_s > 1e9 else (int(next_ts_s) if next_ts_s > 0.0 else None)
        next_f = dict_or_empty(f_obj.get("next"))
        last_f = dict_or_empty(f_obj.get("last"))
        ann_dec = next_f.get("annualized_rate")
        if ann_dec is None:
            ann_dec = last_f.get("annualized_rate")
        if ann_dec is not None:
            ann_rate_pct = as_float(ann_dec, 0.0) * 100.0
            rate_h = (ann_rate_pct / 100.0) / HOURS_PER_YEAR
        else:
            iv_rate = as_float(next_f.get("interval_rate"), as_float(last_f.get("interval_rate"), 0.0))
            rate_h = iv_rate / interval_h
            ann_rate_pct = rate_h * HOURS_PER_YEAR * 100.0

        quotes_obj = item["quotes"] if isinstance(item.get("quotes"), dict) else None
        base_sp_fallback = as_float(item.get("base_spread_bps"), 0.0) or None
        sp_10k = estimate_variational_rfq_spread_bps(
            quotes_obj, clip_usd=10_000.0, fallback_base_spread_bps=base_sp_fallback
        )
        rfq_b, rfq_a = _build_variational_rfq_book(quotes_obj, mark)
        if rfq_b and rfq_a:
            book_updates[raw_ticker] = (rfq_b, rfq_a)

        out[coin] = DexMarketQuote(
            dex="variational",
            coin=coin,
            raw_symbol=raw_ticker,
            mark_px=mark,
            funding_rate_h=rate_h,
            funding_apr_pct=ann_rate_pct,
            day_vol_usd=vol_usd,
            oi_usd=oi_usd,
            spread_bps=sp_10k,
            oracle_px=mark,
            funding_interval_h=interval_h,
            next_funding_ms=next_ms,
        )

    with _VARIATIONAL_BOOK_LOCK:
        if len(_VARIATIONAL_BOOK_CACHE) > 64 and cache_key not in _VARIATIONAL_BOOK_CACHE:
            _VARIATIONAL_BOOK_CACHE.clear()
        # Always replace cache entry (even when empty) so expired RFQ books never survive an empty refresh.
        _VARIATIONAL_BOOK_CACHE[cache_key] = (time.monotonic(), book_updates)
    return out


def fetch_grvt_l2_book(
    client: httpx.Client,
    raw_symbol: str,
    *,
    depth: int = 10,
    base_url: str = GRVT_MARKET_DATA_URL,
) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    """Fetch GRVT L2 CLOB book (``POST /full/v1/book`` with allowed depth ``10`` or ``50``)."""
    eff_depth = 50 if int(depth) >= 50 else 10
    r = client.post(f"{base_url}/book", json={"instrument": raw_symbol, "depth": eff_depth})
    r.raise_for_status()
    res = (r.json() or {}).get("result") or {}
    bids: list[tuple[float, float]] = []
    asks: list[tuple[float, float]] = []
    for row in res.get("bids") or []:
        if isinstance(row, dict):
            px, sz = as_float(row.get("price"), 0.0), as_float(row.get("size"), 0.0)
            if px > 0.0 and sz > 0.0:
                bids.append((px, sz))
    for row in res.get("asks") or []:
        if isinstance(row, dict):
            px, sz = as_float(row.get("price"), 0.0), as_float(row.get("size"), 0.0)
            if px > 0.0 and sz > 0.0:
                asks.append((px, sz))
    bids.sort(key=lambda t: -t[0])
    asks.sort(key=lambda t: t[0])
    return bids, asks


def fetch_grvt_quotes(
    client: httpx.Client,
    *,
    hl_coins: Iterable[str] | None = None,
    max_tickers: int = 60,  # one request per ticker: only the first ones in the order of hl_coins (else by name)
    budget_sec: float = 2.8,
    base_url: str = GRVT_MARKET_DATA_URL,
) -> dict[str, DexMarketQuote]:
    """Fetch zero-key live USDT perpetual quotes from GRVT (-0.1 bps maker / 4.5 bps taker).

    CRITICAL UNIT NOTE: GRVT ``funding_rate_8h_curr`` is in **percentage points per 8h**
    (e.g. ``0.01`` = ``0.01%`` per 8h = ``0.0001 / 8`` hourly = ``10.95%`` APR, i.e. ``* 1095.0``).
    ``next_funding_time`` is in nanoseconds (divided by ``1_000_000`` for milliseconds).
    """
    transport = getattr(client, "_transport", None)
    cache_key: Any = "live" if isinstance(transport, httpx.HTTPTransport) else ("mock", id(transport or client))
    now_mono = time.monotonic()

    with _GRVT_INST_LOCK:
        c_ts, c_map = _GRVT_INST_CACHE.get(cache_key, (0.0, {}))
        inst_fresh = bool(c_map) and (now_mono - c_ts) < _GRVT_INST_TTL_S
        inst_meta: dict[str, tuple[str, float]] = dict(c_map)

    if not inst_fresh:
        try:
            ri = client.post(
                f"{base_url}/all_instruments",
                json={"is_active": True},
                timeout=min(2.0, max(0.25, float(budget_sec))),
            )
        except TypeError:
            ri = client.post(f"{base_url}/all_instruments", json={"is_active": True})
        ri.raise_for_status()
        inst_rows = (ri.json() or {}).get("result") or []
        fresh_inst: dict[str, tuple[str, float]] = {}
        for item in inst_rows:
            if not isinstance(item, dict):
                continue
            if str(item.get("kind") or "").upper() != "PERPETUAL":
                continue
            if str(item.get("quote") or "").upper() != "USDT":
                continue
            inst_name = str(item.get("instrument") or "").strip()
            base_raw = str(item.get("base") or "").strip()
            if not inst_name or not base_raw:
                continue
            coin = _normalize_coin(base_raw)
            if not coin:
                continue
            iv_h = max(1.0, as_float(item.get("funding_interval_hours"), 8.0))
            fresh_inst[inst_name] = (coin, iv_h)
        if fresh_inst:
            inst_meta = fresh_inst
            with _GRVT_INST_LOCK:
                if len(_GRVT_INST_CACHE) > 64 and cache_key not in _GRVT_INST_CACHE:
                    _GRVT_INST_CACHE.clear()
                _GRVT_INST_CACHE[cache_key] = (now_mono, dict(fresh_inst))

    if not inst_meta:
        return {}

    hl_rank = {str(c).strip().upper(): i for i, c in enumerate(hl_coins)} if hl_coins is not None else None
    targets = [
        (inst_name, coin, iv_h)
        for inst_name, (coin, iv_h) in inst_meta.items()
        if hl_rank is None or coin.upper() in hl_rank
    ]
    targets.sort(key=lambda t: (hl_rank[t[1].upper()] if hl_rank is not None else 0, t[1]))
    targets = targets[: int(max_tickers) if max_tickers > 0 else None]
    if not targets:
        return {}

    deadline = time.monotonic() + max(0.25, float(budget_sec))

    def _fetch_one_ticker(spec: tuple[str, str, float]) -> DexMarketQuote | None:
        inst_name, coin, iv_h = spec
        rem = deadline - time.monotonic()
        if rem <= 0.05:
            return None
        try:
            try:
                rt = client.post(f"{base_url}/ticker", json={"instrument": inst_name}, timeout=min(1.5, rem))
            except TypeError:
                rt = client.post(f"{base_url}/ticker", json={"instrument": inst_name})
            if rt.status_code != 200:
                return None
            res = (rt.json() or {}).get("result")
            if not isinstance(res, dict):
                return None
            mark = as_float(res.get("mark_price"), 0.0) or as_float(res.get("mid_price"), 0.0) or as_float(res.get("last_price"), 0.0)
            if mark <= 0.0:
                return None
            oracle_px = as_float(res.get("index_price"), 0.0) or None
            # funding_rate_8h_curr is in percentage points per 8h: 0.01 -> 0.01% per 8h = 10.95% APR
            raw_pct_8h = res.get("funding_rate_8h_curr")
            if raw_pct_8h is None:
                raw_pct_8h = res.get("funding_rate")
            pct_8h = as_float(raw_pct_8h, 0.0)
            rate_h = (pct_8h / 100.0) / 8.0
            apr_pct = pct_8h * 1095.0
            vol_q = max(0.0, as_float(res.get("buy_volume_24h_q"), 0.0)) + max(0.0, as_float(res.get("sell_volume_24h_q"), 0.0))
            if vol_q <= 0.0:
                vol_b = max(0.0, as_float(res.get("buy_volume_24h_b"), 0.0)) + max(0.0, as_float(res.get("sell_volume_24h_b"), 0.0))
                vol_q = vol_b * mark
            oi_base = max(0.0, as_float(res.get("open_interest"), 0.0))
            oi_usd = round(oi_base * mark, 2)
            bid = as_float(res.get("best_bid_price"), 0.0)
            ask = as_float(res.get("best_ask_price"), 0.0)
            sp_bps = ((ask - bid) / (0.5 * (ask + bid)) * 1e4) if (bid > 0.0 and ask >= bid) else None
            nxt_raw = as_float(res.get("next_funding_time"), 0.0)
            next_ms: int | None = None
            if nxt_raw > 1e15:
                next_ms = int(nxt_raw / 1_000_000.0)
            elif nxt_raw > 1e12:
                next_ms = int(nxt_raw)
            elif nxt_raw > 1e9:
                next_ms = int(nxt_raw * 1000.0)
            return DexMarketQuote(
                dex="grvt",
                coin=coin,
                raw_symbol=inst_name,
                mark_px=mark,
                funding_rate_h=rate_h,
                funding_apr_pct=apr_pct,
                day_vol_usd=round(vol_q, 2),
                oi_usd=oi_usd,
                spread_bps=sp_bps,
                oracle_px=oracle_px,
                funding_interval_h=iv_h,
                next_funding_ms=next_ms,
            )
        except Exception:
            return None

    out: dict[str, DexMarketQuote] = {}
    if len(targets) == 1:
        q_one = _fetch_one_ticker(targets[0])
        if q_one is not None:
            out[q_one.coin] = q_one
        return out

    workers = min(8, len(targets))
    pool = ThreadPoolExecutor(max_workers=workers)
    try:
        futs = [pool.submit(_fetch_one_ticker, spec) for spec in targets]
        rem_all = max(0.1, deadline - time.monotonic())
        try:
            for fut in as_completed(futs, timeout=rem_all):
                try:
                    q_res = fut.result()
                    if q_res is not None:
                        out[q_res.coin] = q_res
                except Exception as exc:
                    note_degraded(__name__, "grvt.quote", exc)
        except TimeoutError:
            pass
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
    return out


# --------------------------------------------------------------------------- L2 Depth VWAP Engine


def _parse_cds_level(lvl: object) -> tuple[float, float] | None:
    if not isinstance(lvl, (tuple, list)) or len(lvl) != 2:
        return None
    raw_px, raw_sz = lvl
    if (
        raw_px is None
        or raw_sz is None
        or isinstance(raw_px, bool)
        or isinstance(raw_sz, bool)
        or type(raw_px).__name__ in ("bool", "bool_")
        or type(raw_sz).__name__ in ("bool", "bool_")
    ):
        return None
    try:
        px = float(raw_px)  # type: ignore[arg-type]
        sz = float(raw_sz)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(px) and math.isfinite(sz)) or px <= 0.0 or sz <= 0.0:
        return None
    return px, sz


def compute_book_vwap(levels: list[tuple[float, float]], clip_usd: float) -> tuple[float | None, float]:
    """Walk sorted ``(px, base_sz)`` levels and return ``(vwap_px, filled_usd)`` for ``clip_usd``."""
    if not isinstance(levels, (list, tuple)) or not levels or clip_usd <= 0 or not math.isfinite(clip_usd):
        return None, 0.0
    rem = float(clip_usd)
    tot_usd = 0.0
    tot_base = 0.0
    for lvl in levels:
        parsed = _parse_cds_level(lvl)
        if parsed is None:
            return None, 0.0
        px, sz = parsed
        lvl_usd = px * sz
        if not math.isfinite(lvl_usd) or lvl_usd <= 0.0:
            return None, 0.0
        take_usd = min(rem, lvl_usd)
        tot_usd += take_usd
        tot_base += take_usd / px
        rem -= take_usd
        if rem <= 1e-6:
            break
    if tot_base <= 0 or not math.isfinite(tot_usd) or not math.isfinite(tot_base):
        return None, 0.0
    vwap = tot_usd / tot_base
    return (vwap if math.isfinite(vwap) and vwap > 0.0 else None), (round(tot_usd, 2) if math.isfinite(vwap) else 0.0)


def fetch_dex_l2_book(
    client: httpx.Client,
    dex: str,
    raw_symbol: str,
    *,
    info_url: str = HL_INFO_URL,
) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    """Fetch normalized ``(bids_desc, asks_asc)`` L2 orderbook levels ``[(px, base_sz), ...]``."""
    try:
        if dex == "hyperliquid":
            r = client.post(info_url, json={"type": "l2Book", "coin": raw_symbol})
            r.raise_for_status()
            lv = (r.json() or {}).get("levels") or [[], []]
            bids = sorted([(as_float(x["px"]), as_float(x["sz"])) for x in lv[0]], key=lambda t: -t[0])
            asks = sorted([(as_float(x["px"]), as_float(x["sz"])) for x in lv[1]], key=lambda t: t[0])
            return bids, asks
        if dex == "lighter":
            r = client.get(f"{LIGHTER_BASE_URL}/orderBookOrders", params={"market_id": raw_symbol, "limit": 50})
            r.raise_for_status()
            body = r.json() or {}
            bids = sorted([(as_float(x["price"]), as_float(x["remaining_base_amount"])) for x in (body.get("bids") or [])], key=lambda t: -t[0])
            asks = sorted([(as_float(x["price"]), as_float(x["remaining_base_amount"])) for x in (body.get("asks") or [])], key=lambda t: t[0])
            return bids, asks
        if dex == "extended":
            r = client.get(f"{EXTENDED_MARKETS_URL}/{raw_symbol}/orderbook")
            r.raise_for_status()
            data = (r.json() or {}).get("data") or {}
            bids = sorted([(as_float(x["price"]), as_float(x["qty"])) for x in (data.get("bid") or [])], key=lambda t: -t[0])
            asks = sorted([(as_float(x["price"]), as_float(x["qty"])) for x in (data.get("ask") or [])], key=lambda t: t[0])
            return bids, asks
        if dex == "dydx":
            r = client.get(f"{DYDX_BOOK_URL}/{raw_symbol}")
            r.raise_for_status()
            body = r.json() or {}
            bids = sorted([(as_float(x["price"]), as_float(x["size"])) for x in (body.get("bids") or [])], key=lambda t: -t[0])
            asks = sorted([(as_float(x["price"]), as_float(x["size"])) for x in (body.get("asks") or [])], key=lambda t: t[0])
            return bids, asks
        if dex == "paradex":
            r = client.get(f"{PARADEX_BOOK_URL}/{raw_symbol}")
            r.raise_for_status()
            body = r.json() or {}
            bids = sorted([(as_float(x[0]), as_float(x[1])) for x in (body.get("bids") or []) if len(x) >= 2], key=lambda t: -t[0])
            asks = sorted([(as_float(x[0]), as_float(x[1])) for x in (body.get("asks") or []) if len(x) >= 2], key=lambda t: t[0])
            return bids, asks
        if dex == "aster":
            r = client.get(f"{ASTER_FAPI}/fapi/v1/depth", params={"symbol": raw_symbol, "limit": 20})
            r.raise_for_status()
            body = r.json() or {}
            bids = sorted(
                [(as_float(x[0]), as_float(x[1])) for x in (body.get("bids") or []) if len(x) >= 2 and as_float(x[0]) > 0 and as_float(x[1]) > 0],
                key=lambda t: -t[0],
            )
            asks = sorted(
                [(as_float(x[0]), as_float(x[1])) for x in (body.get("asks") or []) if len(x) >= 2 and as_float(x[0]) > 0 and as_float(x[1]) > 0],
                key=lambda t: t[0],
            )
            return bids, asks
        if dex == "grvt":
            return fetch_grvt_l2_book(client, raw_symbol, depth=10)
        if dex == "variational":
            transport = getattr(client, "_transport", None)
            c_key: Any = "live" if isinstance(transport, httpx.HTTPTransport) else ("mock", id(transport or client))
            with _VARIATIONAL_BOOK_LOCK:
                c_ts, c_books = _VARIATIONAL_BOOK_CACHE.get(c_key, (0.0, {}))
                if c_books and (time.monotonic() - c_ts) < _VARIATIONAL_BOOK_TTL_S and raw_symbol in c_books:
                    return c_books[raw_symbol]
            fetch_variational_quotes(client)
            with _VARIATIONAL_BOOK_LOCK:
                c_ts2, c_books2 = _VARIATIONAL_BOOK_CACHE.get(c_key, (0.0, {}))
                if c_books2 and (time.monotonic() - c_ts2) < _VARIATIONAL_BOOK_TTL_S and raw_symbol in c_books2:
                    return c_books2[raw_symbol]
            return [], []
    except Exception:
        return [], []
    return [], []


def compute_executable_cross_dex_entry_bps(
    hl_bids: list[tuple[float, float]],
    hl_asks: list[tuple[float, float]],
    other_bids: list[tuple[float, float]],
    other_asks: list[tuple[float, float]],
    *,
    short_hl: bool,
    clip_usd: float,
) -> tuple[float | None, float | None, bool]:
    """Return ``(exec_basis_bps, total_l2_slip_bps, full_fill_ok)`` for entering ``clip_usd`` on both DEXs."""
    if not (
        isinstance(hl_bids, (list, tuple))
        and isinstance(hl_asks, (list, tuple))
        and isinstance(other_bids, (list, tuple))
        and isinstance(other_asks, (list, tuple))
        and hl_bids
        and hl_asks
        and other_bids
        and other_asks
    ):
        return None, None, False
    hb0 = _parse_cds_level(hl_bids[0])
    ha0 = _parse_cds_level(hl_asks[0])
    ob0 = _parse_cds_level(other_bids[0])
    oa0 = _parse_cds_level(other_asks[0])
    if hb0 is None or ha0 is None or ob0 is None or oa0 is None:
        return None, None, False
    if hb0[0] > ha0[0] or ob0[0] > oa0[0]:
        return None, None, False
    hl_mid = 0.5 * (hb0[0] + ha0[0])
    oth_mid = 0.5 * (ob0[0] + oa0[0])
    if not (math.isfinite(hl_mid) and math.isfinite(oth_mid)) or hl_mid <= 0.0 or oth_mid <= 0.0:
        return None, None, False

    if short_hl:
        # Sell HL (hit HL bids), Buy Other (lift Other asks)
        hl_exec, hl_filled = compute_book_vwap(hl_bids, clip_usd)
        oth_exec, oth_filled = compute_book_vwap(other_asks, clip_usd)
        if hl_exec is None or oth_exec is None:
            return None, None, False
        exec_basis = (hl_exec - oth_exec) / oth_exec * 1e4
        slip_hl = (hl_mid - hl_exec) / hl_mid * 1e4
        slip_oth = (oth_exec - oth_mid) / oth_mid * 1e4
    else:
        # Buy HL (lift HL asks), Sell Other (hit Other bids)
        hl_exec, hl_filled = compute_book_vwap(hl_asks, clip_usd)
        oth_exec, oth_filled = compute_book_vwap(other_bids, clip_usd)
        if hl_exec is None or oth_exec is None:
            return None, None, False
        exec_basis = (oth_exec - hl_exec) / hl_exec * 1e4
        slip_hl = (hl_exec - hl_mid) / hl_mid * 1e4
        slip_oth = (oth_mid - oth_exec) / oth_mid * 1e4

    if not (math.isfinite(exec_basis) and math.isfinite(slip_hl) and math.isfinite(slip_oth)):
        return None, None, False
    full_ok = hl_filled >= clip_usd * 0.98 and oth_filled >= clip_usd * 0.98
    return round(exec_basis, 2), round(max(0.0, slip_hl) + max(0.0, slip_oth), 2), full_ok


def compute_book_mid_basis_bps(
    hl_bids: list[tuple[float, float]],
    hl_asks: list[tuple[float, float]],
    other_bids: list[tuple[float, float]],
    other_asks: list[tuple[float, float]],
    *,
    short_hl: bool,
) -> float | None:
    """Directional top-of-book mid basis (same sign convention as ``favorable_basis_bps``).

    An executable VWAP basis can never beat this mid basis; if it beats the *mark* basis by a
    wide margin the two price sources (mark/oracle vs. L2 book) disagree and the L2 edge is not
    something the mark-to-market ledger will ever realize.
    """
    if not (
        isinstance(hl_bids, (list, tuple))
        and isinstance(hl_asks, (list, tuple))
        and isinstance(other_bids, (list, tuple))
        and isinstance(other_asks, (list, tuple))
        and hl_bids
        and hl_asks
        and other_bids
        and other_asks
    ):
        return None
    hb0 = _parse_cds_level(hl_bids[0])
    ha0 = _parse_cds_level(hl_asks[0])
    ob0 = _parse_cds_level(other_bids[0])
    oa0 = _parse_cds_level(other_asks[0])
    if hb0 is None or ha0 is None or ob0 is None or oa0 is None:
        return None
    if hb0[0] > ha0[0] or ob0[0] > oa0[0]:
        return None
    hl_mid = 0.5 * (hb0[0] + ha0[0])
    oth_mid = 0.5 * (ob0[0] + oa0[0])
    if not (math.isfinite(hl_mid) and math.isfinite(oth_mid)) or hl_mid <= 0.0 or oth_mid <= 0.0:
        return None
    mid_basis = ((hl_mid - oth_mid) / oth_mid * 1e4) if short_hl else ((oth_mid - hl_mid) / hl_mid * 1e4)
    return round(mid_basis, 2) if math.isfinite(mid_basis) else None


def credited_entry_basis_bps(exec_basis_bps: float | None, mark_basis_bps: float | None) -> float:
    """Basis edge that may be credited against costs: never more than the mark basis.

    Positions are marked on ``mark_px``; a favorable L2 book basis that is not also present in the
    mark basis (stale/async book, venue mark offset) cannot converge into realized PnL.
    """
    if exec_basis_bps is None:
        return 0.0 if mark_basis_bps is None else min(0.0, float(mark_basis_bps))
    if mark_basis_bps is None:
        return float(exec_basis_bps)
    return float(min(exec_basis_bps, mark_basis_bps))


def scan_cross_dex_opportunities(
    hl_quotes: dict[str, DexMarketQuote],
    other_quotes: dict[str, DexMarketQuote],
    *,
    min_day_vol_usd: float = 500_000.0,
    max_price_log_diff: float = 0.05,
    round_trip_fee_bps: float | None = None,
    bridge_rebalance_drag_bps: float = 2.0,
) -> pd.DataFrame:
    """Compare Hyperliquid against another Perp DEX and rank cross-DEX funding opportunities.

    ``breakeven_hours`` uses the same per-venue round-trip fee table as ``depth_be_10k_h``
    (``DEFAULT_VENUE_RT_FEE_BPS``) unless an explicit ``round_trip_fee_bps`` override is passed.
    """
    rows: list[dict[str, Any]] = []
    common = sorted(set(hl_quotes.keys()) & set(other_quotes.keys()))
    for coin in common:
        h = hl_quotes[coin]
        o = other_quotes[coin]
        if min(h.day_vol_usd, o.day_vol_usd) < min_day_vol_usd:
            continue
        if not (
            math.isfinite(h.mark_px)
            and h.mark_px > 0.0
            and math.isfinite(o.mark_px)
            and o.mark_px > 0.0
            and math.isfinite(h.funding_apr_pct)
            and math.isfinite(o.funding_apr_pct)
            and math.isfinite(h.funding_rate_h)
            and math.isfinite(o.funding_rate_h)
        ):
            continue
        if abs(math.log(h.mark_px / o.mark_px)) > max_price_log_diff:
            continue
        diff_apr = h.funding_apr_pct - o.funding_apr_pct
        abs_apr = abs(diff_apr)
        if diff_apr >= 0:
            direction = f"Short HL / Long {o.dex}"
            favorable_basis_bps = (h.mark_px - o.mark_px) / o.mark_px * 1e4
        else:
            direction = f"Long HL / Short {o.dex}"
            favorable_basis_bps = (o.mark_px - h.mark_px) / h.mark_px * 1e4

        hourly_spread_bps = abs(h.funding_rate_h - o.funding_rate_h) * 1e4
        total_cost_bps = (
            float(round_trip_fee_bps) + float(bridge_rebalance_drag_bps)
            if round_trip_fee_bps is not None
            else default_round_trip_fee_bps(o.dex, bridge_drag_bps=bridge_rebalance_drag_bps)
        )
        breakeven_h = (total_cost_bps / hourly_spread_bps) if hourly_spread_bps > 1e-9 else float("inf")
        rows.append(
            {
                "coin": coin,
                "hl_raw_symbol": h.raw_symbol,
                "other_dex": o.dex,
                "other_raw_symbol": o.raw_symbol,
                "direction": direction,
                "hl_apr_pct": round(h.funding_apr_pct, 2),
                "other_apr_pct": round(o.funding_apr_pct, 2),
                "spread_apr_pct": round(abs_apr, 2),
                "favorable_basis_bps": round(favorable_basis_bps, 2),
                "breakeven_hours": round(breakeven_h, 1) if math.isfinite(breakeven_h) else float("inf"),
                "hl_vol_m": round(h.day_vol_usd / 1e6, 2),
                "other_vol_m": round(o.day_vol_usd / 1e6, 2),
                "hl_oi_m": round(h.oi_usd / 1e6, 2),
                "other_oi_m": round(o.oi_usd / 1e6, 2),
            }
        )
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    return df.sort_values(by=["spread_apr_pct", "favorable_basis_bps"], ascending=[False, False]).reset_index(drop=True)


def enrich_opportunities_with_l2_depth(
    client: httpx.Client,
    df: pd.DataFrame,
    *,
    top_n: int = 12,
    round_trip_fee_bps: float | None = None,
    bridge_drag_bps: float = 2.0,
    info_url: str = HL_INFO_URL,
) -> pd.DataFrame:
    """Fetch live L2 books on both venues for top-N rows and compute $10k/$50k executable entry & slippage."""
    if df.empty:
        return df
    sub = df.head(top_n).copy()
    hl_cache: dict[str, tuple[list[tuple[float, float]], list[tuple[float, float]]]] = {}
    exec_10k: list[float | None] = []
    slip_10k: list[float | None] = []
    slip_50k: list[float | None] = []
    depth_ok_50k: list[bool] = []
    be_10k_h: list[float] = []
    funding_only_be_10k_h: list[float] = []
    honest_be_h: list[float] = []
    book_mid: list[float | None] = []
    credited: list[float] = []
    rt_cost_list: list[float] = []

    for r in sub.itertuples(index=False):
        coin = str(r.coin)
        raw_hl = str(getattr(r, "hl_raw_symbol", "") or "")
        hl_sym = raw_hl or ("k" + coin[1:] if coin.startswith("k") else coin)
        if hl_sym not in hl_cache:
            hl_cache[hl_sym] = fetch_dex_l2_book(client, "hyperliquid", hl_sym, info_url=info_url)
        hb, ha = hl_cache[hl_sym]
        ob, oa = fetch_dex_l2_book(client, str(r.other_dex), str(r.other_raw_symbol), info_url=info_url)
        short_hl = str(r.direction).startswith("Short HL")
        eb10, sl10, ok10 = compute_executable_cross_dex_entry_bps(hb, ha, ob, oa, short_hl=short_hl, clip_usd=10_000.0)
        _, sl50, ok50 = compute_executable_cross_dex_entry_bps(hb, ha, ob, oa, short_hl=short_hl, clip_usd=50_000.0)
        slip_50k.append(sl50 if ok50 else None)
        depth_ok_50k.append(ok50)
        hourly_bps = strict_float(r.spread_apr_pct) / (HOURS_PER_YEAR * 100.0) * 1e4
        mid_b = compute_book_mid_basis_bps(hb, ha, ob, oa, short_hl=short_hl)
        book_mid.append(mid_b)
        mark_b = strict_float(r.favorable_basis_bps) if hasattr(r, "favorable_basis_bps") else None
        row_rt_bps = (
            float(round_trip_fee_bps)
            if round_trip_fee_bps is not None
            else default_round_trip_fee_bps(str(r.other_dex), bridge_drag_bps=bridge_drag_bps)
        )
        rt_cost_list.append(round(row_rt_bps, 2))
        if ok10 and sl10 is not None and eb10 is not None:
            exec_10k.append(eb10)
            slip_10k.append(sl10)
            raw_credit = credited_entry_basis_bps(eb10, mark_b)
            eff_credit = (0.5 * raw_credit) if raw_credit > 0 else raw_credit
            credit = min(max(float(eff_credit), -50.0), 0.5 * row_rt_bps)
            credited.append(round(credit, 2))
            # Treat favorable entry basis as a free option in funding_only_be_10k_h & breakeven_hours;
            # depth_be_10k_h keeps the capped credit formula for backward compatibility.
            funding_only_cost = max(1.0, row_rt_bps + 2.0 * sl10)
            f_be = round(funding_only_cost / hourly_bps, 1) if hourly_bps > 1e-9 else float("inf")
            eff_cost = max(1.0, row_rt_bps + sl10 - credit)
            d_be = round(eff_cost / hourly_bps, 1) if hourly_bps > 1e-9 else float("inf")
            funding_only_be_10k_h.append(f_be)
            be_10k_h.append(d_be)
            honest_be_h.append(f_be)
        else:
            exec_10k.append(None)
            slip_10k.append(None)
            credited.append(0.0)
            funding_only_be_10k_h.append(float("nan"))
            be_10k_h.append(float("nan"))
            honest_be_h.append(float("inf"))

    sub["round_trip_fee_bps"] = rt_cost_list
    sub["exec_basis_10k_bps"] = exec_10k
    sub["l2_slip_10k_bps"] = slip_10k
    sub["l2_slip_50k_bps"] = slip_50k
    sub["depth_50k_ok"] = depth_ok_50k
    sub["book_mid_basis_bps"] = book_mid
    sub["credited_basis_10k_bps"] = credited
    sub["funding_only_be_10k_h"] = funding_only_be_10k_h
    sub["depth_be_10k_h"] = be_10k_h
    sub["breakeven_hours"] = honest_be_h
    return sub
