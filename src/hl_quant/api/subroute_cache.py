"""Bounded per-app cache of sanitized sub-route payloads (split out of ``build_api_context``).

A route payload is cached under the fingerprint of its inputs (see
:meth:`hl_quant.api.freshness.FreshnessEvaluator.subroute_fingerprint`) until that fingerprint changes.
Entries live in a bounded LRU, so a burst of per-ID keys (trade timelines) evicts the least recently
used route instead of flushing hot ones. Routes may opt into remembering a ``None`` result (a 404) under
the same fingerprint; those misses live in a separate LRU, so a stream of unknown IDs never evicts
positive entries. Concurrent misses of one route key share one build (striped locks).

:meth:`SubrouteCache.last_built` returns an outdated payload for stale-while-revalidate. Every entry keeps the
``scope`` it was built under (address exposure and deploy epoch), and one from another scope is never returned.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable
import hashlib
import threading
import time
from typing import Any

# Sanitized sub-route payloads kept per app (LRU) and remembered 404s for opted-in routes.
SUBROUTE_CACHE_MAX = 128
SUBROUTE_MISS_CACHE_MAX = 256
_LOCK_STRIPES = 64
# Oldest payload a heavy route may answer with while its rebuild runs in the background.
STALE_MAX_AGE_S = 300.0


def lru_put(cache: OrderedDict[str, Any], key: str, value: Any, limit: int) -> None:
    """Insert as most recently used and evict the oldest entries beyond ``limit`` (caller holds the lock)."""
    cache[key] = value
    cache.move_to_end(key)
    while len(cache) > limit:
        cache.popitem(last=False)


class SubrouteCache:
    """LRU of ``route_key -> (fingerprint, payload, scope, built at)`` plus an LRU of remembered misses."""

    def __init__(
        self,
        *,
        lock: threading.Lock | threading.RLock,
        sanitize: Callable[[Any], Any],
        scope: Callable[[], Any] = lambda: None,
        max_entries: int = SUBROUTE_CACHE_MAX,
        max_misses: int = SUBROUTE_MISS_CACHE_MAX,
        lock_stripes: int = _LOCK_STRIPES,
    ) -> None:
        # ``lock`` is the app-wide ``cache_lock`` shared with the overview/worker-signature caches.
        self._lock = lock
        self._sanitize = sanitize
        self._scope = scope
        self._max_entries = int(max_entries)
        self._max_misses = int(max_misses)
        self._stripes: tuple[threading.RLock, ...] = tuple(threading.RLock() for _ in range(max(1, lock_stripes)))
        self.entries: OrderedDict[str, tuple[Any, Any, Any, float]] = OrderedDict()
        self.misses: OrderedDict[str, Any] = OrderedDict()

    def stripe_lock(self, route_key: str) -> threading.RLock:
        """Build lock of ``route_key`` (one of a fixed set, by a stable hash of the key)."""
        digest = hashlib.blake2b(route_key.encode("utf-8"), digest_size=4).digest()
        return self._stripes[int.from_bytes(digest, "big") % len(self._stripes)]

    def _lookup(self, route_key: str, fp: Any, cache_none: bool) -> tuple[bool, Any]:
        # Caller holds ``self._lock``.
        hit = self.entries.get(route_key)
        if hit is not None and hit[0] == fp:
            self.entries.move_to_end(route_key)
            return True, hit[1]
        if cache_none and route_key in self.misses and self.misses[route_key] == fp:
            self.misses.move_to_end(route_key)
            return True, None
        return False, None

    def last_built(self, route_key: str, fp: Any, *, max_age_s: float = STALE_MAX_AGE_S) -> tuple[bool, Any]:
        """``(True, payload)`` when ``route_key`` holds an outdated payload that may still be served.

        ``(False, None)`` when the entry is current for ``fp`` (use :meth:`get_or_build`), too old, missing, or
        built under another scope.
        """
        with self._lock:
            hit = self.entries.get(route_key)
        if hit is None or hit[0] == fp or time.monotonic() - hit[3] > max_age_s or hit[2] != self._scope():
            return False, None
        return True, hit[1]

    def get_or_build(
        self,
        route_key: str,
        fp: Any,
        builder: Callable[[], Any],
        *,
        cache_none: bool = False,
    ) -> Any:
        """Return the cached payload of ``route_key`` for ``fp``, else build, sanitize and cache it.

        ``builder`` returning ``None`` is not cached unless ``cache_none`` is set, in which case the miss
        is remembered for the same ``fp`` (and any positive entry of the key is dropped).
        """
        with self._lock:
            found, cached = self._lookup(route_key, fp, cache_none)
        if found:
            return cached
        with self.stripe_lock(route_key):
            with self._lock:
                found, cached = self._lookup(route_key, fp, cache_none)
            if found:
                return cached
            scope = self._scope()  # before the build: an epoch that changes meanwhile outdates the result
            raw_built = builder()
            if raw_built is None:
                if cache_none:
                    with self._lock:
                        self.entries.pop(route_key, None)
                        lru_put(self.misses, route_key, fp, self._max_misses)
                return None
            built = self._sanitize(raw_built)
            with self._lock:
                self.misses.pop(route_key, None)
                lru_put(self.entries, route_key, (fp, built, scope, time.monotonic()), self._max_entries)
            return built


__all__ = ["STALE_MAX_AGE_S", "SUBROUTE_CACHE_MAX", "SUBROUTE_MISS_CACHE_MAX", "SubrouteCache", "lru_put"]
