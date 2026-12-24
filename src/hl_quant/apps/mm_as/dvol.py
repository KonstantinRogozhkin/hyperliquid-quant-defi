"""Deribit BTC DVOL (cached) for the MM volatility guard."""

from __future__ import annotations

import math
import threading
import time
from typing import Any

DERIBIT_BTC_DVOL_URL = "https://www.deribit.com/api/v2/public/get_volatility_index_data"
_DVOL_CACHE_LOCK = threading.Lock()
_DVOL_CACHE: dict[str, Any] = {"fetched_mono": 0.0, "dvol": None, "ratio_24h": None}


def fetch_deribit_btc_dvol(
    client: Any,
    *,
    now_ms: int | None = None,
    cache_ttl_s: float = 900.0,
    url: str = DERIBIT_BTC_DVOL_URL,
    timeout_s: float = 2.5,
) -> tuple[float | None, float | None]:
    """Fetch Deribit BTC DVOL level and 24h ratio (cached ``cache_ttl_s``, strictly fail-open)."""
    now_mono = time.monotonic()
    if cache_ttl_s > 0.0:
        with _DVOL_CACHE_LOCK:
            age = now_mono - float(_DVOL_CACHE.get("fetched_mono") or 0.0)
            if _DVOL_CACHE.get("dvol") is not None and age < cache_ttl_s:
                return _DVOL_CACHE.get("dvol"), _DVOL_CACHE.get("ratio_24h")
    end_ms = int(now_ms if now_ms is not None else time.time() * 1000)
    start_ms = end_ms - 30 * 3_600_000
    try:
        resp = client.get(
            url,
            params={
                "currency": "BTC",
                "resolution": "3600",
                "start_timestamp": start_ms,
                "end_timestamp": end_ms,
            },
            timeout=timeout_s,
        )
        if getattr(resp, "status_code", 0) != 200:
            return None, None
        doc = resp.json()
    except Exception:
        return None, None
    rows = ((doc.get("result") or {}).get("data") or []) if isinstance(doc, dict) else []
    parsed: list[tuple[int, float]] = []
    for row in rows:
        if not isinstance(row, (list, tuple)) or len(row) < 5:
            continue
        try:
            r_ts = int(row[0])
            r_close = float(row[4])
        except (TypeError, ValueError):
            continue
        if r_ts > 0 and math.isfinite(r_close) and r_close > 0.0:
            parsed.append((r_ts, r_close))
    if not parsed:
        return None, None
    parsed.sort(key=lambda x: x[0])
    latest_ts, latest_dvol = parsed[-1]
    ratio_24h: float | None = None
    target_ts = latest_ts - 24 * 3_600_000
    ref_row = min(parsed, key=lambda x: abs(x[0] - target_ts))
    if ref_row[0] <= latest_ts - 6 * 3_600_000 and ref_row[1] > 0.0:
        ratio_24h = round(latest_dvol / ref_row[1], 4)
    dvol_out = round(latest_dvol, 2)
    if cache_ttl_s > 0.0:
        with _DVOL_CACHE_LOCK:
            _DVOL_CACHE["fetched_mono"] = time.monotonic()
            _DVOL_CACHE["dvol"] = dvol_out
            _DVOL_CACHE["ratio_24h"] = ratio_24h
    return dvol_out, ratio_24h
