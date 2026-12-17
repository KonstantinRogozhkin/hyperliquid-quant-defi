"""Liveness and build metadata.

``/healthz`` and ``/build-info.json`` (plus ``/api/v1/*`` aliases).

Both are ``async def``: they run on the event loop, not in the AnyIO threadpool shared with the heavy
sync builds (``/overview``, ``/analytics``, ``/portfolios``, ``/metrics``) and the blocking ``/live/*``
waits, so a saturated pool can never fail the container liveness probe. They must stay non-blocking:
the only filesystem touch is a ``data_root`` stat, done at most once per :data:`DATA_ROOT_PROBE_TTL_S`.

Part of the ``create_app()`` split; see ``hl_quant.api.routers`` for the shared conventions.
"""

from __future__ import annotations

from pathlib import Path
import threading
import time
from typing import Any

from fastapi import APIRouter, Response

from hl_quant.api.context import ApiContext


# Seconds a ``data_root`` existence check is reused by ``/healthz``.
DATA_ROOT_PROBE_TTL_S = 5.0


class DataRootProbe:
    """``data_root.is_dir()`` cached for ``ttl_s`` seconds, so liveness costs at most one stat per TTL."""

    def __init__(self, data_root: Path, *, ttl_s: float = DATA_ROOT_PROBE_TTL_S, clock: Any = time.monotonic) -> None:
        self._data_root = data_root
        self._ttl_s = float(ttl_s)
        self._clock = clock
        self._lock = threading.Lock()
        self._checked_at: float | None = None
        self._exists = False

    def exists(self) -> bool:
        now = self._clock()
        with self._lock:
            if self._checked_at is not None and now - self._checked_at < self._ttl_s:
                return self._exists
        exists = self._data_root.is_dir()
        with self._lock:
            self._checked_at, self._exists = now, exists
        return exists


def register_system_routes(router: APIRouter, ctx: ApiContext) -> None:
    """Register the ``system`` routes on ``router`` (handlers moved verbatim from ``create_app``)."""
    api = ctx.api
    build_payload = ctx.build_payload
    resolved_data_root = ctx.data_root
    resolved_sha = ctx.build_sha
    data_root_probe = DataRootProbe(resolved_data_root)

    @router.get("/healthz")
    @router.get("/api/v1/healthz")
    async def healthz(response: Response) -> dict[str, Any]:
        api._no_store(response)
        data_root_exists = data_root_probe.exists()
        # Stays HTTP 200 (container liveness); "degraded" tells deploy/cutover checks that no data is mounted.
        return {
            "status": "ok" if data_root_exists else "degraded",
            "service": "hl-backend",
            "sha": resolved_sha,
            "data_root_exists": data_root_exists,
        }

    @router.get("/build-info.json")
    @router.get("/api/v1/build-info.json")
    async def build_info(response: Response) -> dict[str, Any]:
        api._no_store(response)
        return dict(build_payload)
