"""Parsing of L2 / BBO payloads into ``L2BookSnapshot``."""

from __future__ import annotations

import math
import time
from typing import Any

import httpx

from hl_quant.alpha.mm.quoting import L2BookSnapshot
from hl_quant.hl_testnet_executor import TESTNET_INFO_URL


def parse_l2_snapshot(coin: str, book: dict[str, Any], *, now_ms: int | None = None) -> L2BookSnapshot | None:
    """Parse Hyperliquid REST ``l2Book`` JSON into an ``L2BookSnapshot`` with microprice & OBI5."""
    levels = book.get("levels") if isinstance(book, dict) else None
    if not (isinstance(levels, list) and len(levels) == 2 and levels[0] and levels[1]):
        return None
    bids, asks = levels[0][:5], levels[1][:5]
    best_bid = float(bids[0]["px"])
    best_ask = float(asks[0]["px"])
    if not (math.isfinite(best_bid) and math.isfinite(best_ask) and best_bid > 0 and best_ask >= best_bid):
        return None
    bid_sz1 = max(0.0, float(bids[0]["sz"]))
    ask_sz1 = max(0.0, float(asks[0]["sz"]))
    mid = 0.5 * (best_bid + best_ask)
    tot1 = bid_sz1 + ask_sz1
    # Standard Stoikov microprice: weighted toward the thinner side
    microprice = (best_bid * ask_sz1 + best_ask * bid_sz1) / tot1 if tot1 > 0 else mid
    bid_usd5 = sum(float(lv["px"]) * float(lv["sz"]) for lv in bids)
    ask_usd5 = sum(float(lv["px"]) * float(lv["sz"]) for lv in asks)
    tot5 = bid_usd5 + ask_usd5
    imb5 = (bid_usd5 - ask_usd5) / tot5 if tot5 > 0 else 0.0
    book_ms = book.get("time")
    obs_ms = int(book_ms) if isinstance(book_ms, (int, float)) and book_ms > 0 else int(now_ms or time.time() * 1000)
    spread_bps = (best_ask - best_bid) / mid * 1e4
    return L2BookSnapshot(
        coin=coin,
        observed_ms=obs_ms,
        best_bid=best_bid,
        best_ask=best_ask,
        bid_sz1=bid_sz1,
        ask_sz1=ask_sz1,
        imbalance5=imb5,
        mid_px=mid,
        microprice=microprice,
        book_spread_bps=spread_bps,
    )


def fetch_testnet_l2_snapshot(client: httpx.Client, coin: str) -> L2BookSnapshot | None:
    resp = client.post(TESTNET_INFO_URL, json={"type": "l2Book", "coin": coin})
    resp.raise_for_status()
    return parse_l2_snapshot(coin, resp.json() or {}, now_ms=int(time.time() * 1000))


def parse_bbo_snapshot(
    coin: str,
    data: dict[str, Any],
    *,
    prev_imbalance5: float = 0.0,
    now_ms: int | None = None,
) -> L2BookSnapshot | None:
    """Parse Hyperliquid sub-second ``bbo`` WS payload into an ``L2BookSnapshot``."""
    bbo = data.get("bbo") if isinstance(data, dict) else None
    if not (isinstance(bbo, list) and len(bbo) == 2 and isinstance(bbo[0], dict) and isinstance(bbo[1], dict)):
        return None
    best_bid = float(bbo[0]["px"])
    best_ask = float(bbo[1]["px"])
    if not (math.isfinite(best_bid) and math.isfinite(best_ask) and best_bid > 0 and best_ask >= best_bid):
        return None
    bid_sz1 = max(0.0, float(bbo[0].get("sz", 0.0)))
    ask_sz1 = max(0.0, float(bbo[1].get("sz", 0.0)))
    mid = 0.5 * (best_bid + best_ask)
    tot1 = bid_sz1 + ask_sz1
    microprice = (best_bid * ask_sz1 + best_ask * bid_sz1) / tot1 if tot1 > 0 else mid
    book_ms = data.get("time")
    obs_ms = int(book_ms) if isinstance(book_ms, (int, float)) and book_ms > 0 else int(now_ms or time.time() * 1000)
    return L2BookSnapshot(
        coin=coin,
        observed_ms=obs_ms,
        best_bid=best_bid,
        best_ask=best_ask,
        bid_sz1=bid_sz1,
        ask_sz1=ask_sz1,
        imbalance5=float(prev_imbalance5),
        mid_px=mid,
        microprice=microprice,
        book_spread_bps=(best_ask - best_bid) / mid * 1e4,
    )


def _append_monotonic_mid(mids_series: list[tuple[int, float]], ts_ms: int, mid_px: float) -> None:
    """Keep ``mids_series`` strictly non-decreasing in timestamp for ``np.searchsorted`` markout lookups."""
    if not (math.isfinite(mid_px) and mid_px > 0):
        return
    t = int(ts_ms)
    if mids_series:
        last_t = mids_series[-1][0]
        if t < last_t:
            return
        if t == last_t:
            mids_series[-1] = (t, float(mid_px))
            return
    mids_series.append((t, float(mid_px)))
