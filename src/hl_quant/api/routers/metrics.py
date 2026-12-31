"""Prometheus/OpenMetrics scrape endpoint.

``/metrics`` and ``/api/v1/metrics``: bearer auth (``HL_METRICS_BEARER_TOKEN`` /
``HL_REQUIRE_METRICS_AUTH``), split slow/realtime render caches and render-error gauge.

Part of the ``create_app()`` split; see ``hl_quant.api.routers`` for the shared conventions.
"""

from __future__ import annotations

import hmac
import os
import threading
import time
from typing import Any

from fastapi import APIRouter, Request
from fastapi.responses import PlainTextResponse

from hl_quant.api.context import ApiContext
from hl_quant.common.env import FALSY
from hl_quant.metrics import AUTOPILOT_WATCH_METRIC_FAMILIES, render_worker_health_metrics

# Oldest slow body a scrape may get while its rebuild runs in the background: two 60s scrape intervals.
SLOW_BODY_MAX_AGE_S = 120.0


def _metrics_auth_required() -> bool:
    """Off only when unset, blank or an explicit 0/false/no/off: a value nobody can read requires auth."""
    return os.environ.get("HL_REQUIRE_METRICS_AUTH", "").strip().lower() not in {"", *FALSY}


def register_metrics_routes(router: APIRouter, ctx: ApiContext) -> None:
    """Register the ``metrics`` routes on ``router`` (handlers moved verbatim from ``create_app``)."""
    api = ctx.api
    _artifact_fingerprint = ctx.artifact_fingerprint
    _build_analytics_cached = ctx.build_analytics_cached
    _build_overview_payload = ctx.build_overview_payload
    _cached_subroute = ctx.cached_subroute
    _freshness_validator = ctx.freshness_validator
    _realtime_v2_stat_sig = ctx.realtime_v2_stat_sig
    api_http_telemetry = ctx.api_http_telemetry
    cache_lock = ctx.cache_lock
    resolved_data_root = ctx.data_root

    metrics_diag_build_lock = threading.Lock()
    metrics_build_lock = threading.Lock()
    metrics_realtime_build_lock = threading.Lock()

    metrics_diag_cache: dict[str, Any] = {"fp": None, "bundle": None}
    metrics_slow_cache: dict[str, Any] = {
        "fp": None, "body": None, "metric_names": frozenset(), "scope": None, "built_mono": 0.0,
    }
    metrics_realtime_cache: dict[str, Any] = {"fp": None, "body": None}
    metrics_response_cache: dict[str, Any] = {"fp": None, "body": None}

    @router.get("/metrics")
    @router.get("/api/v1/metrics")
    def prometheus_metrics(request: Request) -> PlainTextResponse:
        expected_token = os.environ.get("HL_METRICS_BEARER_TOKEN", "").strip()
        require_auth = _metrics_auth_required()
        if expected_token:
            auth_raw = request.headers.get("authorization", "").strip()
            scheme, _, supplied = auth_raw.partition(" ")
            supplied_b = supplied.strip().encode("utf-8", errors="surrogateescape")
            expected_b = expected_token.encode("utf-8", errors="surrogateescape")
            if scheme.lower() != "bearer" or not hmac.compare_digest(supplied_b, expected_b):
                return PlainTextResponse(
                    content="Unauthorized\n",
                    status_code=401,
                    headers={"WWW-Authenticate": "Bearer", "Cache-Control": "no-store"},
                )
        elif require_auth:
            return PlainTextResponse(
                content="Metrics authentication not configured\n",
                status_code=403,
                headers={"Cache-Control": "no-store"},
            )
        sanitize_metrics_inputs = not bool(expected_token)
        ov_full_fp = _artifact_fingerprint(id(api.collect_dashboard_payload), include_ttl_bucket=False)
        overview_fp = (ov_full_fp, _freshness_validator(ov_full_fp, max_age_bucket_s=120))
        # The split render keys its slow body on the worker's job states instead of the 15s status
        # rewrite; the heartbeat and artifact-age families are re-rendered fresh on every scrape.
        ov_data_fp = _artifact_fingerprint(
            id(api.collect_dashboard_payload),
            include_worker_status=False,
            include_ttl_bucket=False,
        )
        slow_overview_fp = (
            (ov_data_fp, ctx.worker_state_signature()),
            _freshness_validator(ov_data_fp, max_age_bucket_s=120),
        )
        # The diagnostics bundle reads only strategy/testnet artifacts (never the worker heartbeat or
        # risk-watch snapshot), so the 15s heartbeat rewrite must not force a full trade-history rebuild.
        diag_data_fp = _artifact_fingerprint(
            id(api.build_metrics_diagnostics_bundle),
            include_worker_status=False,
            include_ttl_bucket=False,
        )
        diag_source_fp = (diag_data_fp, _freshness_validator(diag_data_fp, max_age_bucket_s=120))
        analytics_fp = ctx.analytics_cache.version()
        realtime_stat_sig = _realtime_v2_stat_sig()
        split_ok, render_rt_fn = api._supports_split_metrics_render(api.render_prometheus_metrics)

        def _load_slow_metrics_inputs() -> tuple[dict[str, Any], dict[str, Any] | None, dict[str, Any] | None, int]:
            errs = 0
            try:
                ov_payload = _build_overview_payload(sanitized=sanitize_metrics_inputs)
            except Exception:
                api.logger.exception("metrics: _build_overview_payload failed; emitting fallback empty overview")
                ov_payload = {}
                errs += 1
            # Analytics-derived gauges are best-effort: a failure there must not turn the whole scrape into a 500
            # (that would also fire HLWorkerDown via absent(hl_worker_up)).
            try:
                an_payload: dict[str, Any] | None = _build_analytics_cached(sanitized=sanitize_metrics_inputs)
            except Exception:
                api.logger.exception("metrics: build_desk_analytics_payload failed; emitting overview-only metrics")
                an_payload = None
                errs += 1
            try:
                diag_fp = (
                    diag_source_fp,
                    analytics_fp,
                    sanitize_metrics_inputs,
                    id(api.build_metrics_diagnostics_bundle),
                )
                diag_bundle: dict[str, Any] | None = None
                if errs == 0:
                    with cache_lock:
                        if metrics_diag_cache["fp"] == diag_fp:
                            diag_bundle = metrics_diag_cache["bundle"]
                if diag_bundle is None:
                    with metrics_diag_build_lock:
                        if errs == 0:
                            with cache_lock:
                                if metrics_diag_cache["fp"] == diag_fp:
                                    diag_bundle = metrics_diag_cache["bundle"]
                        if diag_bundle is None:
                            diag_bundle = api.build_metrics_diagnostics_bundle(
                                resolved_data_root,
                                overview=ov_payload,
                                analytics=an_payload,
                            )
                            if errs == 0:
                                with cache_lock:
                                    metrics_diag_cache["fp"] = diag_fp
                                    metrics_diag_cache["bundle"] = diag_bundle
            except Exception:
                api.logger.exception("metrics: build_metrics_diagnostics_bundle failed; omitting extended diagnostics")
                diag_bundle = None
                errs += 1
            return ov_payload, an_payload, diag_bundle, errs

        if split_ok and render_rt_fn is not None:
            slow_metrics_fp = (
                slow_overview_fp,
                analytics_fp,
                sanitize_metrics_inputs,
                id(api.build_metrics_diagnostics_bundle),
                id(api.render_prometheus_metrics),
            )
            # Only a body built for the same reader (bearer or public), address exposure and epoch may stand in.
            slow_scope = (*slow_metrics_fp[2:], ctx.serving_scope())

            def _build_slow_body() -> tuple[str, frozenset[str], int]:
                with metrics_build_lock:
                    with cache_lock:
                        if metrics_slow_cache["fp"] == slow_metrics_fp and metrics_slow_cache["body"] is not None:
                            return metrics_slow_cache["body"], metrics_slow_cache["metric_names"], 0
                    overview_payload, analytics_payload, diagnostics_bundle, errors = _load_slow_metrics_inputs()
                    try:
                        built_body = api.render_prometheus_metrics(
                            overview_payload,
                            analytics=analytics_payload,
                            diagnostics=diagnostics_bundle,
                            v2_architecture=None,
                            data_root=resolved_data_root,
                            include_v2_architecture=False,
                        )
                    except Exception:
                        if analytics_payload is None and diagnostics_bundle is None:
                            raise
                        api.logger.exception("metrics: analytics-derived rendering failed; emitting overview-only metrics")
                        errors += 1
                        built_body = api.render_prometheus_metrics(
                            overview_payload,
                            analytics=None,
                            diagnostics=None,
                            v2_architecture=None,
                            data_root=resolved_data_root,
                            include_v2_architecture=False,
                        )
                    names = api._extract_prometheus_metric_names(built_body)
                    if errors == 0:
                        with cache_lock:
                            metrics_slow_cache.update(
                                fp=slow_metrics_fp, body=built_body, metric_names=names, scope=slow_scope,
                                built_mono=time.monotonic(),
                            )
                    return built_body, names, errors

            with cache_lock:
                slow_hit = dict(metrics_slow_cache)
            if slow_hit["body"] is not None and slow_hit["fp"] == slow_metrics_fp:
                slow_body, slow_metric_names, slow_render_errors = slow_hit["body"], slow_hit["metric_names"], 0
            elif (
                ctx.should_warmup
                and slow_hit["body"] is not None
                and slow_hit["scope"] == slow_scope
                and time.monotonic() - slow_hit["built_mono"] <= SLOW_BODY_MAX_AGE_S
            ):
                # A scrape never waits for the rebuild; heartbeat and artifact age are rendered fresh below.
                ctx.refresher.start("metrics", _build_slow_body)
                slow_body, slow_metric_names, slow_render_errors = slow_hit["body"], slow_hit["metric_names"], 0
            else:
                slow_body, slow_metric_names, slow_render_errors = _build_slow_body()

            http_metrics_snap = api_http_telemetry.snapshot()
            http_metrics_key = (
                http_metrics_snap["requests_total"],
                http_metrics_snap["errors_5xx_total"],
                http_metrics_snap["latency_p95_ms"],
                http_metrics_snap["metrics_latency_p95_ms"],
            )
            realtime_fp = (
                realtime_stat_sig,
                ov_full_fp,
                id(api.build_v2_architecture_payload),
                id(render_rt_fn),
                http_metrics_key,
            )
            realtime_body: str | None = None
            rt_render_errors = 0
            with cache_lock:
                if metrics_realtime_cache["fp"] == realtime_fp and metrics_realtime_cache["body"] is not None:
                    realtime_body = metrics_realtime_cache["body"]

            if realtime_body is None:
                with metrics_realtime_build_lock:
                    with cache_lock:
                        if metrics_realtime_cache["fp"] == realtime_fp and metrics_realtime_cache["body"] is not None:
                            realtime_body = metrics_realtime_cache["body"]
                    if realtime_body is None:
                        try:
                            v2_arch_payload: dict[str, Any] | None = _cached_subroute(
                                "v2_architecture",
                                lambda: api.build_v2_architecture_payload(resolved_data_root),
                                include_realtime_v2=True,
                            )
                        except Exception:
                            api.logger.exception("metrics: build_v2_architecture_payload failed; emitting default v2 gauges")
                            v2_arch_payload = None
                            rt_render_errors += 1
                        try:
                            rt_kwargs: dict[str, Any] = {"data_root": resolved_data_root}
                            if api._accepts_kwarg(render_rt_fn, "api_http_metrics"):
                                rt_kwargs["api_http_metrics"] = http_metrics_snap
                            realtime_body = render_rt_fn(v2_arch_payload, **rt_kwargs)
                        except Exception:
                            api.logger.exception("metrics: render_realtime_v2_metrics failed; omitting realtime v2 gauges")
                            realtime_body = ""
                            rt_render_errors += 1
                        if rt_render_errors == 0:
                            with cache_lock:
                                metrics_realtime_cache["fp"] = realtime_fp
                                metrics_realtime_cache["body"] = realtime_body

            worker_render_errors = 0
            try:
                worker_doc = api._read_json(resolved_data_root / api.ARTIFACT_FILES["worker_status"])
                freshness_now: Any = api.collect_artifact_freshness(resolved_data_root)
                if sanitize_metrics_inputs:
                    worker_doc = api.sanitize_json(worker_doc)
                    freshness_now = api.sanitize_json(freshness_now)
                worker_body = render_worker_health_metrics(
                    worker_doc, freshness_now, data_root=resolved_data_root
                )
            except Exception:
                # The cached slow body still carries these families from its own build.
                api.logger.exception("metrics: worker health render failed; keeping cached worker gauges")
                worker_body = ""
                worker_render_errors += 1
            if worker_body and not worker_body.endswith("\n"):
                worker_body += "\n"
            if worker_body and slow_body:
                # A risk-watch family the fresh block omits (watch no longer current) must not
                # survive from the cached body either.
                stale_watch = set(AUTOPILOT_WATCH_METRIC_FAMILIES & slow_metric_names)
                if stale_watch:
                    slow_body = api._strip_prometheus_families(slow_body, stale_watch)

            total_render_errors = slow_render_errors + rt_render_errors + worker_render_errors
            body = api._merge_prometheus_blocks(
                slow_body or "",
                slow_metric_names,
                worker_body + (realtime_body or ""),
            )
            if body and not body.endswith("\n"):
                body += "\n"
            body += (
                "# HELP hl_metrics_render_errors Analytics sections that failed during this /metrics render\n"
                "# TYPE hl_metrics_render_errors gauge\n"
                f"hl_metrics_render_errors {total_render_errors}\n"
            )
            return PlainTextResponse(
                content=body,
                media_type=api.PROMETHEUS_CONTENT_TYPE,
                headers={"Cache-Control": "no-store"},
            )

        metrics_fp = (
            overview_fp,
            analytics_fp,
            sanitize_metrics_inputs,
            realtime_stat_sig,
            id(api.build_metrics_diagnostics_bundle),
            id(api.build_v2_architecture_payload),
            id(api.render_prometheus_metrics),
        )
        with cache_lock:
            if metrics_response_cache["fp"] == metrics_fp and metrics_response_cache["body"] is not None:
                return PlainTextResponse(
                    content=metrics_response_cache["body"],
                    media_type=api.PROMETHEUS_CONTENT_TYPE,
                    headers={"Cache-Control": "no-store"},
                )

        with metrics_build_lock:
            with cache_lock:
                if metrics_response_cache["fp"] == metrics_fp and metrics_response_cache["body"] is not None:
                    return PlainTextResponse(
                        content=metrics_response_cache["body"],
                        media_type=api.PROMETHEUS_CONTENT_TYPE,
                        headers={"Cache-Control": "no-store"},
                    )

            overview_payload, analytics_payload, diagnostics_bundle, render_errors = _load_slow_metrics_inputs()
            try:
                v2_arch_payload = _cached_subroute(
                    "v2_architecture",
                    lambda: api.build_v2_architecture_payload(resolved_data_root),
                    include_realtime_v2=True,
                )
            except Exception:
                api.logger.exception("metrics: build_v2_architecture_payload failed; emitting default v2 gauges")
                v2_arch_payload = None
                render_errors += 1
            try:
                render_kwargs: dict[str, Any] = {
                    "analytics": analytics_payload,
                    "diagnostics": diagnostics_bundle,
                    "v2_architecture": v2_arch_payload,
                    "data_root": resolved_data_root,
                }
                if api._has_explicit_param(api.render_prometheus_metrics, "api_http_metrics"):
                    render_kwargs["api_http_metrics"] = api_http_telemetry.snapshot()
                body = api.render_prometheus_metrics(overview_payload, **render_kwargs)
            except Exception:
                if analytics_payload is None and diagnostics_bundle is None and v2_arch_payload is None:
                    raise
                api.logger.exception("metrics: analytics-derived rendering failed; emitting overview-only metrics")
                render_errors += 1
                body = api.render_prometheus_metrics(
                    overview_payload,
                    analytics=None,
                    diagnostics=None,
                    v2_architecture=None,
                    data_root=resolved_data_root,
                )
            if body and not body.endswith("\n"):
                body += "\n"
            body += (
                "# HELP hl_metrics_render_errors Analytics sections that failed during this /metrics render\n"
                "# TYPE hl_metrics_render_errors gauge\n"
                f"hl_metrics_render_errors {render_errors}\n"
            )
            if render_errors == 0:
                with cache_lock:
                    metrics_response_cache["fp"] = metrics_fp
                    metrics_response_cache["body"] = body
            return PlainTextResponse(
                content=body,
                media_type=api.PROMETHEUS_CONTENT_TYPE,
                headers={"Cache-Control": "no-store"},
            )
