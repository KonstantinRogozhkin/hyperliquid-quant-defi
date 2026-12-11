"""Desk analytics & risk.

``/api/v1/analytics`` with ETag/304 and SWR background refresh.

Part of the ``create_app()`` split; see ``hl_quant.api.routers`` for the shared conventions.
"""

from __future__ import annotations

import threading
import time
from typing import Any

from fastapi import APIRouter, Request, Response

from hl_quant.api.context import ApiContext


def register_analytics_routes(router: APIRouter, ctx: ApiContext) -> None:
    """Register the ``analytics`` routes on ``router`` (handlers moved verbatim from ``create_app``)."""
    api = ctx.api
    _artifact_fingerprint = ctx.artifact_fingerprint
    _build_analytics_cached = ctx.build_analytics_cached
    _cached_subroute = ctx.cached_subroute
    _maybe_not_modified = ctx.maybe_not_modified
    _weak_etag = ctx.weak_etag
    analytics_cache = ctx.analytics_cache
    cache_lock = ctx.cache_lock
    resolved_built_at = ctx.built_at
    resolved_data_root = ctx.data_root
    resolved_sha = ctx.build_sha
    should_warmup = ctx.should_warmup

    analytics_bg_refreshing: dict[str, bool] = {"active": False}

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
        use_base_an = (w_clean == "itd") and (e_clean is None)
        has_deploy_epoch = (resolved_data_root / "deploy_epoch.json").is_file()
        an_etag = _weak_etag(
            f"analytics:{w_clean}:{e_clean or ''}",
            _artifact_fingerprint(
                id(api.build_desk_analytics_payload),
                ttl_seconds=300 if use_base_an else 30,
                include_worker_status=(w_clean == "since_deploy") and (not has_deploy_epoch),
                include_ttl_bucket=False,
            ),
            extra=int(time.time() // (300 if use_base_an else 120)),
        )
        not_mod = _maybe_not_modified(request, response, an_etag)
        if not_mod is not None:
            return not_mod
        if use_base_an:
            if should_warmup:
                with cache_lock:
                    cached_an_bytes = analytics_cache.get("json_bytes")
                    cached_an_etag = analytics_cache.get("etag")
                    cached_an_age = time.monotonic() - float(analytics_cache.get("built_mono") or 0.0)
                if cached_an_bytes is not None and cached_an_etag == an_etag:
                    return Response(
                        content=cached_an_bytes,
                        media_type="application/json",
                        headers={"Cache-Control": "no-store", "ETag": an_etag},
                    )
                if cached_an_bytes is not None and cached_an_etag and cached_an_age <= 600.0:
                    with cache_lock:
                        should_spawn = not analytics_bg_refreshing["active"]
                        if should_spawn:
                            analytics_bg_refreshing["active"] = True
                    if should_spawn:
                        def _refresh_an(target_etag: str = an_etag) -> None:
                            try:
                                _build_analytics_cached(sanitized=True)
                                with cache_lock:
                                    analytics_cache["etag"] = target_etag
                            except Exception:
                                api.logger.debug("background analytics refresh failed", exc_info=True)
                            finally:
                                with cache_lock:
                                    analytics_bg_refreshing["active"] = False

                        threading.Thread(target=_refresh_an, name="hl-api-an-swr", daemon=True).start()
                    swr_an_not_mod = _maybe_not_modified(request, response, str(cached_an_etag))
                    if swr_an_not_mod is not None:
                        return swr_an_not_mod
                    return Response(
                        content=cached_an_bytes,
                        media_type="application/json",
                        headers={"Cache-Control": "no-store", "ETag": str(cached_an_etag)},
                    )
            base_an = _build_analytics_cached(sanitized=True)
            with cache_lock:
                cached_bytes = analytics_cache.get("json_bytes")
                if cached_bytes is not None:
                    analytics_cache["etag"] = an_etag
            if cached_bytes is not None:
                return Response(
                    content=cached_bytes,
                    media_type="application/json",
                    headers={"Cache-Control": "no-store", "ETag": an_etag},
                )
            return base_an
        return _cached_subroute(
            f"analytics:{w_clean}:{e_clean or ''}",
            lambda: api.build_desk_analytics_payload(
                resolved_data_root,
                window=w_clean,
                build_sha=resolved_sha,
                built_at=resolved_built_at,
                epoch_id=e_clean,
            ),
        )
