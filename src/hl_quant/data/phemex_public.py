"""Funding interval of Phemex USDT perpetuals.

The ticker reports the rate of one settlement but not how often it settles: most contracts settle every
8 hours, about a quarter every 4. The product list is large, so it is read once an hour.
"""

from __future__ import annotations

import threading
import time

import httpx

from hl_quant.common.degradation import note_degraded
from hl_quant.common.num import opt_finite_float

DEFAULT_INTERVAL_H = 8.0
_TTL_SEC = 3600.0
_LOCK = threading.Lock()
_CACHE: dict[str, tuple[float, dict[str, float]]] = {}


def _read(client: httpx.Client, api_url: str) -> dict[str, float]:
    resp = client.get(f"{api_url}/public/products")
    resp.raise_for_status()
    out: dict[str, float] = {}
    for row in resp.json()["data"]["perpProductsV2"]:
        seconds = opt_finite_float(row.get("fundingInterval"))
        if row.get("symbol") and seconds is not None and seconds >= 3600.0:
            out[str(row["symbol"])] = seconds / 3600.0
    return out


def funding_intervals_h(client: httpx.Client, api_url: str) -> dict[str, float]:
    """``symbol -> hours between settlements``; the last known list when the read fails, else empty."""
    live = isinstance(getattr(client, "_transport", None), httpx.HTTPTransport)
    now = time.monotonic()
    with _LOCK:
        read_at, known = _CACHE.get(api_url, (0.0, {})) if live else (0.0, {})
    if known and now - read_at < _TTL_SEC:
        return known
    try:
        fresh = _read(client, api_url)
    except (httpx.HTTPError, ValueError, KeyError, TypeError, AttributeError) as exc:
        note_degraded(__name__, "products", exc)
        return known
    if live and fresh:
        with _LOCK:
            _CACHE[api_url] = (now, fresh)
    return fresh or known
