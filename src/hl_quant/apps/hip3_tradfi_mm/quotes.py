"""Resting maker quotes of the TradFi MM paper sleeve: a quote is filled only when the market traded through it."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import httpx

from hl_quant.common.degradation import note_degraded
from hl_quant.common.num import as_float

CANDLE_MS = 60_000


@dataclass(frozen=True, slots=True)
class QuoteFill:
    """One filled quote, with its result split into the captured edge and what the market did afterwards."""

    qty: float  # signed
    price: float
    edge_usd: float  # distance from the reference price at the time the quote was placed
    drift_usd: float  # move of the reference price since then: this is where adverse selection shows


def make_quote(*, delta_ntl: float, ref_px: float, half_spread_bps: float, placed_ms: int) -> dict[str, Any]:
    """Quote ``delta_ntl`` (signed USD) ``half_spread_bps`` away from the reference price, on the passive side."""
    side = 1.0 if delta_ntl > 0.0 else -1.0
    return {
        "qty": round(delta_ntl / ref_px, 6),
        "limit_px": round(ref_px * (1.0 - side * half_spread_bps / 1e4), 8),
        "ref_px": round(ref_px, 8),
        "placed_ms": int(placed_ms),
    }


def match_quote(quote: Mapping[str, Any], *, low_px: float, high_px: float, mark_px: float) -> QuoteFill | None:
    """Fill a resting quote when the price went strictly beyond its limit.

    A touch is not enough: the place in the queue is unknown, so a paper quote cannot claim it was first.
    """
    qty, limit_px, ref_px = (as_float(quote.get(k)) for k in ("qty", "limit_px", "ref_px"))
    if qty == 0.0 or min(limit_px, ref_px, low_px, high_px, mark_px) <= 0.0:
        return None
    if not (low_px < limit_px if qty > 0.0 else high_px > limit_px):
        return None
    return QuoteFill(
        qty=qty, price=limit_px, edge_usd=qty * (ref_px - limit_px), drift_usd=qty * (mark_px - ref_px)
    )


def fetch_traded_range(
    client: httpx.Client, info_url: str, coin: str, *, since_ms: int, now_ms: int
) -> tuple[float, float] | None:
    """Lowest and highest trade since ``since_ms`` from 1m candles; ``None`` when it is unknown.

    Only candles that opened after the quote was placed count, so an earlier print cannot fill it.
    """
    req = {"coin": coin, "interval": "1m", "startTime": int(since_ms), "endTime": int(now_ms)}
    try:
        resp = client.post(info_url, json={"type": "candleSnapshot", "req": req}, timeout=8.0)
        rows = resp.json() if resp.status_code == 200 else None
    except (httpx.HTTPError, ValueError) as exc:
        note_degraded(__name__, f"candles.{coin}", exc)
        return None
    if not isinstance(rows, list):
        return None
    bars = [b for b in rows if isinstance(b, dict) and as_float(b.get("t")) >= since_ms and as_float(b.get("n")) > 0]
    lows = [as_float(b.get("l")) for b in bars]
    highs = [as_float(b.get("h")) for b in bars]
    return (min(lows), max(highs)) if bars and min(lows) > 0.0 else None
