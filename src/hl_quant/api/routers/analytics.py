"""Desk analytics & risk.

``/api/v1/analytics`` with ETag/304 and SWR background refresh.

Part of the ``create_app()`` split; see ``hl_quant.api.routers`` for the shared conventions.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Request, Response

from hl_quant.api.context import ApiContext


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

    @router.get("/api/v1/analytics")
    def analytics_risk(
        request: Request,
        response: Response,
        window: str = "itd",
        epoch_id: str | None = None,
    ) -> Any:
        api._no_store(response)
        w_clean = api._validate_window(window, default="itd")
        e_clean = api._validate_epoch_id(epoch_id)
        if w_clean == "itd" and e_clean is None:
            if request.headers.get("if-none-match"):
                # The client can already hold a newer version than this process's warm copy.
                not_mod = _maybe_not_modified(request, response, analytics_cache.version().etag)
                if not_mod is not None:
                    return not_mod
            snapshot = analytics_cache.get(allow_stale=should_warmup)
            etag = snapshot.version.etag
            not_mod = _maybe_not_modified(request, response, etag)
            if not_mod is not None:
                return not_mod
            return Response(
                content=snapshot.json_bytes,
                media_type="application/json",
                headers={"Cache-Control": "no-store", "ETag": etag},
            )

        version = analytics_cache.version(w_clean, e_clean)
        not_mod = _maybe_not_modified(request, response, version.etag)
        if not_mod is not None:
            return not_mod
        return _cached_subroute(
            f"analytics:{w_clean}:{e_clean or ''}",
            lambda: api.build_desk_analytics_payload(
                resolved_data_root,
                window=w_clean,
                build_sha=resolved_sha,
                built_at=resolved_built_at,
                epoch_id=e_clean,
            ),
            source_version=version,
        )
