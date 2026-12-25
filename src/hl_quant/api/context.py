"""Shared per-app state of the read-only FastAPI backend (caches, ETag/freshness helpers, warmup).

``create_app()`` builds exactly one :class:`ApiContext` per application via :func:`build_api_context`
and hands it to every ``hl_quant.api.routers`` factory. :func:`build_api_context` only resolves the
config and wires testable units together:

* :class:`hl_quant.api.freshness.FreshnessEvaluator` - artifact fingerprints, SLA freshness
  validators, weak ETags, sub-route and analytics versions;
* :class:`hl_quant.api.subroute_cache.SubrouteCache` - bounded LRU of sanitized sub-route payloads;
* :class:`hl_quant.api.overview_payload.OverviewBuilder` - the cached ``/overview`` payload and bytes;
* :func:`make_lifespan` - the warmup loop and the shutdown of resources the app owns (the
  ``LiveDeskService`` it created itself; an injected service is never closed).

Module-level helpers, constants and payload builders are still resolved through the
``hl_quant.api.app`` namespace (``ctx.api`` / ``api.<name>``) at call time, exactly like the former
``create_app()`` closure resolved them as ``app.py`` globals. This keeps ``hl_quant.api.app.<name>``
the single patch point (``monkeypatch.setattr(hl_quant.api.app, "build_desk_analytics_payload", ...)``)
and keeps function-identity cache fingerprints (``id(api.collect_dashboard_payload)``) unchanged.
"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
import logging
import os
from pathlib import Path
import threading
import time
from types import ModuleType
from typing import Any

from fastapi import FastAPI, Request, Response

from hl_quant.common.env import build_sha as env_build_sha, data_root as env_data_root, env_bool
from hl_quant.api.analytics_cache import AnalyticsCache
from hl_quant.api.background_refresh import BackgroundRefresher
from hl_quant.api.freshness import FreshnessEvaluator, maybe_not_modified
from hl_quant.api.live_account_service import LiveDeskService
from hl_quant.api.overview_payload import OverviewBuilder, overview_health_flags, strip_overview_internal_bloat
from hl_quant.api.siwe_auth import SiweAuthManager
from hl_quant.api.subroute_cache import SubrouteCache

# Seconds the lifespan waits for the warmup thread after signalling it to stop.
WARMUP_JOIN_TIMEOUT_S = 2.0


@dataclass(frozen=True)
class ApiContext:
    """Per-app shared state handed to every router factory (built once by :func:`build_api_context`)."""

    api: ModuleType
    data_root: Path
    build_sha: str
    built_at: str
    build_payload: dict[str, Any]
    should_warmup: bool
    siwe_auth: SiweAuthManager
    live_desk: LiveDeskService
    allowed_cors_set: set[str]
    api_http_telemetry: Any
    lifespan: Callable[[FastAPI], Any]
    cache_lock: threading.Lock | threading.RLock
    overview_response_cache: dict[str, Any]
    analytics_cache: AnalyticsCache
    artifact_fingerprint: Callable[..., tuple[Any, ...]]
    freshness_validator: Callable[..., tuple[Any, ...]]
    weak_etag: Callable[..., str]
    maybe_not_modified: Callable[[Request, Response, str], Response | None]
    realtime_v2_stat_sig: Callable[[], tuple[tuple[str, int, int, int], ...]]
    build_overview_payload: Callable[..., dict[str, Any]]
    build_analytics_cached: Callable[..., dict[str, Any]]
    doctor_checks: Callable[..., dict[str, Any]]
    overview_health: Callable[..., tuple[dict[str, Any], list[Any]]]
    build_overview_response_bytes: Callable[[str], bytes]
    trigger_overview_bg_refresh: Callable[[str], None]
    strip_overview_internal_bloat: Callable[[dict[str, Any]], dict[str, Any]]
    cached_subroute: Callable[..., Any]
    worker_state_signature: Callable[[], tuple[Any, ...]]
    refresher: BackgroundRefresher
    serving_scope: Callable[[], tuple[Any, ...]]
    warmers: list[Callable[[], Any]]


def make_lifespan(
    *,
    warm_once: Callable[[], None] | None,
    logger: logging.Logger,
    on_shutdown: Callable[[], None] | None = None,
    interval_s: float = 15.0,
    join_timeout_s: float = WARMUP_JOIN_TIMEOUT_S,
) -> Callable[[FastAPI], Any]:
    """App lifespan: optional ``hl-api-warmup`` loop (``warm_once`` now, then every ``interval_s``).

    On shutdown the loop is stopped and joined for at most ``join_timeout_s`` (it is a daemon, so a
    long build in flight never blocks exit), then ``on_shutdown`` runs (closing resources the app owns).
    """

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        stop_event = threading.Event()
        warm_thread: threading.Thread | None = None
        if warm_once is not None:
            warm = warm_once

            def _run_warmup_loop() -> None:
                try:
                    warm()
                except Exception:
                    logger.exception("startup warmup failed; continuing with lazy cache")
                while not stop_event.wait(interval_s):
                    try:
                        warm()
                    except Exception:
                        logger.debug("background cache refresh iteration failed", exc_info=True)

            warm_thread = threading.Thread(target=_run_warmup_loop, name="hl-api-warmup", daemon=True)
            warm_thread.start()
        try:
            yield
        finally:
            stop_event.set()
            if warm_thread is not None:
                warm_thread.join(timeout=join_timeout_s)
            if on_shutdown is not None:
                try:
                    on_shutdown()
                except Exception:
                    logger.warning("api shutdown hook failed", exc_info=True)

    return lifespan


def build_api_context(
    *,
    api: ModuleType,
    data_root: Path | None,
    build_sha: str | None,
    built_at: str | None,
    auth_manager: SiweAuthManager | None,
    live_service: LiveDeskService | None,
    warmup: bool | None,
    allowed_cors_set: set[str],
    api_http_telemetry: Any,
) -> ApiContext:
    """Resolve config and wire the per-app caches/helpers (see the module docstring)."""
    resolved_data_root = Path(
        data_root if data_root is not None else (env_data_root() or "data/paper")
    )
    resolved_sha = (build_sha if build_sha is not None else env_build_sha()).strip() or "dev"
    resolved_built_at = (built_at if built_at is not None else os.environ.get("HL_BUILT_AT", "")).strip()
    siwe_auth = auth_manager if auth_manager is not None else api.SiweAuthManager()
    # Only a service created here is owned (and closed on shutdown); an injected one belongs to the caller.
    owns_live_desk = live_service is None
    live_desk = live_service if live_service is not None else api.LiveDeskService()

    if warmup is None:
        should_warmup = (
            resolved_data_root.is_dir()
            and not os.environ.get("PYTEST_CURRENT_TEST")
            and env_bool("HL_WARMUP_ON_STARTUP", True)
        )
    else:
        should_warmup = bool(warmup)

    build_payload = {
        "service": "hl-backend",
        "sha": resolved_sha,
        "built_at": resolved_built_at,
    }
    # Read once here: patching ``hl_quant.api.context.time`` before ``create_app()`` pins every cache clock.
    clock = time
    cache_lock = threading.RLock()
    freshness = FreshnessEvaluator(
        api=api, data_root=resolved_data_root, build_sha=resolved_sha, cache_lock=cache_lock, clock=clock
    )
    refresher = BackgroundRefresher()
    subroutes = SubrouteCache(
        lock=cache_lock, sanitize=lambda raw: api.sanitize_json(raw), scope=freshness.serving_scope
    )

    def _cached_subroute(
        route_key: str,
        builder: Any,
        *,
        cache_none: bool = False,
        stale_for: Response | None = None,
        **fingerprint_opts: Any,
    ) -> Any:
        """Cache a sanitized route payload until its input artifacts change or its time bucket rolls.

        ``fingerprint_opts`` are those of :meth:`FreshnessEvaluator.subroute_fingerprint`;
        ``cache_none=True`` also remembers a ``None`` result (a 404) for the same fingerprint.
        ``stale_for`` is the response of a heavy route: in server mode it gets the previous payload at once
        while one background rebuild runs, without an ``ETag``, which describes the current files.
        """
        fp = freshness.subroute_fingerprint(route_key, **fingerprint_opts)
        if stale_for is not None and should_warmup:
            is_stale, payload = subroutes.last_built(route_key, fp)
            if is_stale:
                refresher.start(
                    f"route:{route_key}",
                    lambda: _cached_subroute(route_key, builder, cache_none=cache_none, **fingerprint_opts),
                )
                del stale_for.headers["ETag"]
                return payload
        return subroutes.get_or_build(route_key, fp, builder, cache_none=cache_none)

    analytics_cache = AnalyticsCache(
        version=freshness.analytics_version,
        build=lambda: api.build_desk_analytics_payload(resolved_data_root),
        sanitize=lambda raw: api.sanitize_json(raw),
        refresher=refresher,
    )

    def _doctor_checks(
        window: str,
        epoch_id: str | None,
        overview: dict[str, Any] | None = None,
        stale_for: Response | None = None,
    ) -> dict[str, Any]:
        e_key = api._resolve_epoch_cache_key(resolved_data_root, epoch_id, build_sha=resolved_sha)
        return _cached_subroute(
            f"doctor:{window}:{e_key or ''}",
            lambda: api.build_doctor_diagnostics_payload(
                resolved_data_root,
                window=window,
                build_sha=resolved_sha,
                built_at=resolved_built_at,
                epoch_id=e_key,
                overview=overview if overview is not None else overview_builder.payload(sanitized=True),
                # Serve the last good analytics while a background rebuild runs (server mode, same
                # SWR rule as /api/v1/analytics) so a doctor miss never blocks on a full rebuild.
                analytics=analytics_cache.get(allow_stale=should_warmup).sanitized,
                include_deploy_epochs=False,
            ),
            include_freshness=True,
            stale_for=stale_for,
        )

    def _overview_health(full: dict[str, Any] | None = None) -> tuple[dict[str, Any], list[Any]]:
        # ``full`` must be the sanitized overview; ``None`` builds it only on a doctor cache miss.
        return overview_health_flags(_doctor_checks("24h", None, full))

    overview_builder = OverviewBuilder(
        api=api,
        data_root=resolved_data_root,
        build_payload=build_payload,
        freshness=freshness,
        cache_lock=cache_lock,
        health=_overview_health,
        clock=clock,
        turn=refresher.turn,
    )

    # Routes of the home page that a router keeps built between visits, next to the overview and the analytics.
    warmers: list[Callable[[], Any]] = []

    def _warm_once() -> None:
        ov_fp = freshness.artifact_fingerprint(id(api.collect_dashboard_payload), ttl_seconds=30, include_ttl_bucket=False)
        ov_etag = freshness.weak_etag(
            "overview:all", ov_fp, extra=freshness.freshness_validator(ov_fp, max_age_bucket_s=120)
        )
        if not overview_builder.is_hot(ov_etag):
            with refresher.turn:
                overview_builder.response_bytes(ov_etag)
        for warm in (analytics_cache.get, *warmers):
            with refresher.turn:
                warm()

    def _close_owned_live_desk() -> None:
        close = getattr(live_desk, "close", None)
        if callable(close):
            close()

    lifespan = make_lifespan(
        warm_once=_warm_once if should_warmup else None,
        logger=api.logger,
        on_shutdown=_close_owned_live_desk if owns_live_desk else None,
    )

    return ApiContext(
        api=api,
        data_root=resolved_data_root,
        build_sha=resolved_sha,
        built_at=resolved_built_at,
        build_payload=build_payload,
        should_warmup=should_warmup,
        siwe_auth=siwe_auth,
        live_desk=live_desk,
        allowed_cors_set=allowed_cors_set,
        api_http_telemetry=api_http_telemetry,
        lifespan=lifespan,
        cache_lock=cache_lock,
        overview_response_cache=overview_builder.response_cache,
        analytics_cache=analytics_cache,
        artifact_fingerprint=freshness.artifact_fingerprint,
        freshness_validator=freshness.freshness_validator,
        weak_etag=freshness.weak_etag,
        maybe_not_modified=maybe_not_modified,
        realtime_v2_stat_sig=freshness.realtime_v2_stat_sig,
        build_overview_payload=overview_builder.payload,
        build_analytics_cached=analytics_cache.payload,
        doctor_checks=_doctor_checks,
        overview_health=_overview_health,
        build_overview_response_bytes=overview_builder.response_bytes,
        trigger_overview_bg_refresh=overview_builder.trigger_bg_refresh,
        strip_overview_internal_bloat=strip_overview_internal_bloat,
        cached_subroute=_cached_subroute,
        worker_state_signature=freshness.worker_state_signature,
        refresher=refresher,
        serving_scope=freshness.serving_scope,
        warmers=warmers,
    )
