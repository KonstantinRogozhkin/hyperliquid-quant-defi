"""Guards of the public routes that fan out to exchanges: per-IP rate limit and a short failure cache.

The backend shares its IP, and so the Hyperliquid request budget, with the worker's strategy ticks.
"""

from __future__ import annotations

import os
import threading
import time
from typing import Any

from fastapi import HTTPException, Request

FAILURE_TTL_S = 20.0
FAILURE_MAX_ENTRIES = 64


class FanoutRateLimiter:
    """Sliding one-minute per-IP limit: ``HL_LIVE_FANOUT_RATE_LIMIT_PER_MIN`` (default 30) over ``cost``."""

    def __init__(self, *, cost: int = 1) -> None:
        self._cost = max(1, int(cost))
        self._lock = threading.Lock()
        self._hits: dict[str, list[float]] = {}

    def enforce(self, request: Request) -> None:
        raw_lim = os.environ.get("HL_LIVE_FANOUT_RATE_LIMIT_PER_MIN", "").strip()
        try:
            limit_per_min = max(1, int(raw_lim)) if raw_lim else 30
        except ValueError:
            limit_per_min = 30
        limit_per_min = max(1, limit_per_min // self._cost)
        client_ip = (request.client.host if request.client and request.client.host else "unknown")[:64]
        now_m = time.monotonic()
        cutoff_m = now_m - 60.0
        with self._lock:
            hits = self._hits
            if len(hits) >= 4096 and client_ip not in hits:
                stale_ips = [ip for ip, ts_list in hits.items() if not ts_list or ts_list[-1] < cutoff_m]
                for ip in stale_ips:
                    hits.pop(ip, None)
                if len(hits) >= 4096:
                    oldest_ip = min(hits, key=lambda ip: hits[ip][-1] if hits[ip] else 0.0)
                    hits.pop(oldest_ip, None)
            recent = [t for t in hits.get(client_ip, []) if t >= cutoff_m]
            if len(recent) >= limit_per_min:
                hits[client_ip] = recent
                raise HTTPException(
                    status_code=429,
                    detail="Rate limit exceeded for live market fan-out",
                    headers={"Retry-After": "60"},
                )
            recent.append(now_m)
            hits[client_ip] = recent


class FailedPayloadCache:
    """Remembers payloads whose upstream fetch failed, so repeated clicks do not retry a throttled exchange."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._entries: dict[tuple[Any, ...], tuple[float, dict[str, Any]]] = {}

    def get(self, key: tuple[Any, ...]) -> dict[str, Any] | None:
        with self._lock:
            hit = self._entries.get(key)
            return hit[1] if hit is not None and hit[0] > time.monotonic() else None

    def remember_if_failed(self, key: tuple[Any, ...], payload: dict[str, Any] | None) -> None:
        """Store ``payload`` when a warning reports an unavailable upstream; ``None`` (404) is never stored."""
        if payload is None or not any(" unavailable (" in str(w) for w in payload.get("warnings") or ()):
            return
        now_m = time.monotonic()
        with self._lock:
            for stale in [k for k, v in self._entries.items() if v[0] <= now_m]:
                self._entries.pop(stale, None)
            if len(self._entries) >= FAILURE_MAX_ENTRIES and key not in self._entries:
                self._entries.pop(next(iter(self._entries)), None)
            self._entries[key] = (now_m + FAILURE_TTL_S, payload)
