"""Desk analytics & risk.

``/api/v1/analytics`` with ETag/304 and SWR background refresh.

Part of the ``create_app()`` split; see ``hl_quant.api.routers`` for the shared conventions.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Request, Response

from hl_quant.api.analytics_cache import AnalyticsCache
from hl_quant.api.context import ApiContext
from hl_quant.api.responses import prevalidated_json
from hl_quant.api.schemas import AnalyticsResponse

# Bounded windows served with stale-while-revalidate like the default ``itd`` snapshot.
# Requests pinned to an ``epoch_id`` stay on the plain subroute cache to keep memory bounded.
_SWR_WINDOWS = ("24h", "7d", "since_deploy")


def register_analytics_routes(router: APIRouter, ctx: ApiContext) -> None:
    """Register the ``analytics`` routes on ``router`` (handlers moved verbatim from ``create_app``)."""
    api = ctx.api
    _cached_subroute = ctx.cached_subroute
    _maybe_not_modified = ctx.maybe_not_modified
    analytics_cache = ctx.analytics_cache
    resolved_built_at = ctx.built_at
    resolved_data_root = ctx.data_root
    resolved_sha = ctx.build_sha
    should_warmup = ctx.should_warmup

    def _window_cache(w: str) -> AnalyticsCache:
        return AnalyticsCache(
            version=lambda _w, _e: analytics_cache.version(w, None),
            build=lambda: api.build_desk_analytics_payload(
                resolved_data_root,
                window=w,
                build_sha=resolved_sha,
                built_at=resolved_built_at,
                epoch_id=None,
            ),
            sanitize=lambda raw: api.sanitize_json(raw),
            refresher=ctx.refresher,
        )

    window_caches: dict[str, AnalyticsCache] = {w: _window_cache(w) for w in _SWR_WINDOWS}

    @router.get("/api/v1/analytics", response_model=AnalyticsResponse)
    def analytics_risk(
        request: Request,
        response: Response,
        window: str = "itd",
        epoch_id: str | None = None,
    ) -> Any:
        api._no_store(response)
        w_clean = api._validate_window(window, default="itd")
        e_clean = api._validate_epoch_id(epoch_id)
        e_key = api._resolve_epoch_cache_key(resolved_data_root, e_clean, build_sha=resolved_sha)
        snapshot_cache = (
            analytics_cache if w_clean == "itd" else window_caches.get(w_clean)
        ) if e_key is None else None
        if snapshot_cache is not None:
            if request.headers.get("if-none-match"):
                # The client can already hold a newer version than this process's warm copy.
                not_mod = _maybe_not_modified(request, response, snapshot_cache.version().etag)
                if not_mod is not None:
                    return not_mod
            # A stale snapshot is returned with its own validator while a background rebuild runs.
            snapshot = snapshot_cache.get(allow_stale=should_warmup)
            etag = snapshot.version.etag
            not_mod = _maybe_not_modified(request, response, etag)
            if not_mod is not None:
                return not_mod
            return Response(
                content=snapshot.json_bytes,
                media_type="application/json",
                headers={"Cache-Control": "no-store", "ETag": etag},
            )

        version = analytics_cache.version(w_clean, e_key)
        not_mod = _maybe_not_modified(request, response, version.etag)
        if not_mod is not None:
            return not_mod
        payload = _cached_subroute(
            f"analytics:{w_clean}:{e_key or ''}",
            lambda: api.build_desk_analytics_payload(
                resolved_data_root,
                window=w_clean,
                build_sha=resolved_sha,
                built_at=resolved_built_at,
                epoch_id=e_key,
            ),
            source_version=version,
        )
        return prevalidated_json(payload, response)
