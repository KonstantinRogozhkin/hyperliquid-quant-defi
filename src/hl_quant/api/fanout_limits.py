"""Guards of the public routes that fan out to exchanges: per-IP rate limit and a short failure cache.

The backend shares its IP, and so the Hyperliquid request budget, with the worker's strategy ticks. The per-IP limit
counts requests; what the history routes may take from that budget is capped for the whole process by
:mod:`hl_quant.common.hl_weight`.
"""

from __future__ import annotations

import threading
import time
from typing import Any

from fastapi import HTTPException, Request

from hl_quant.common.env import env_int

# What an answer from the cache costs of the per-IP limit: it reaches no exchange, only this process.
CACHED_REQUEST_COST = 0.25
FAILURE_TTL_S = 20.0
FAILURE_MAX_ENTRIES = 64


class FanoutRateLimiter:
    """Sliding one-minute per-IP limit: ``HL_LIVE_FANOUT_RATE_LIMIT_PER_MIN`` (default 30) over ``cost``."""

    def __init__(self, *, cost: int = 1) -> None:
        self._cost = max(1, int(cost))
        self._lock = threading.Lock()
        # Per IP: ``[time, cost]`` of each request of the last minute, oldest first.
        self._hits: dict[str, list[list[float]]] = {}

    def enforce(self, request: Request) -> list[float]:
        """Count the request or refuse it with 429; returns its entry for :meth:`served_from_cache`."""
        limit_per_min = max(self._cost, env_int("HL_LIVE_FANOUT_RATE_LIMIT_PER_MIN", 30, min=1))
        client_ip = (request.client.host if request.client and request.client.host else "unknown")[:64]
        now_m = time.monotonic()
        cutoff_m = now_m - 60.0
        with self._lock:
            hits = self._hits
            if len(hits) >= 4096 and client_ip not in hits:
                stale_ips = [ip for ip, ts_list in hits.items() if not ts_list or ts_list[-1][0] < cutoff_m]
                for ip in stale_ips:
                    hits.pop(ip, None)
                if len(hits) >= 4096:
                    oldest_ip = min(hits, key=lambda ip: hits[ip][-1][0] if hits[ip] else 0.0)
                    hits.pop(oldest_ip, None)
            recent = [hit for hit in hits.get(client_ip, []) if hit[0] >= cutoff_m]
            if sum(cost for _, cost in recent) + self._cost > limit_per_min:
                hits[client_ip] = recent
                raise HTTPException(
                    status_code=429,
                    detail="Rate limit exceeded for live market fan-out",
                    headers={"Retry-After": "60"},
                )
            entry = [now_m, float(self._cost)]
            recent.append(entry)
            hits[client_ip] = recent
            return entry

    def served_from_cache(self, entry: list[float]) -> None:
        """Lower the cost of a counted request that a cache answered."""
        with self._lock:
            entry[1] = CACHED_REQUEST_COST


def hyperliquid_budget_error() -> HTTPException:
    """429 of a history route whose Hyperliquid reads were refused (see :mod:`hl_quant.common.hl_weight`)."""
    return HTTPException(
        status_code=429,
        detail="Hyperliquid history budget of this site is used up for the minute",
        headers={"Retry-After": "60"},
    )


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
