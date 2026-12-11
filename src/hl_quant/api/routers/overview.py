"""Portfolio overview.

``/api/v1/overview`` with ETag/304, SWR snapshot and ``include=`` filtering.

Part of the ``create_app()`` split; see ``hl_quant.api.routers`` for the shared conventions.
"""

from __future__ import annotations

import time
from typing import Any

from fastapi import APIRouter, Request, Response

from hl_quant.api.context import ApiContext


def register_overview_routes(router: APIRouter, ctx: ApiContext) -> None:
    """Register the ``overview`` routes on ``router`` (handlers moved verbatim from ``create_app``)."""
    api = ctx.api
    _artifact_fingerprint = ctx.artifact_fingerprint
    _build_analytics_cached = ctx.build_analytics_cached
    _build_overview_payload = ctx.build_overview_payload
    _build_overview_response_bytes = ctx.build_overview_response_bytes
    _cached_subroute = ctx.cached_subroute
    _freshness_validator = ctx.freshness_validator
    _maybe_not_modified = ctx.maybe_not_modified
    _strip_overview_internal_bloat = ctx.strip_overview_internal_bloat
    _trigger_overview_bg_refresh = ctx.trigger_overview_bg_refresh
    _weak_etag = ctx.weak_etag
    cache_lock = ctx.cache_lock
    overview_response_cache = ctx.overview_response_cache
    resolved_built_at = ctx.built_at
    resolved_data_root = ctx.data_root
    resolved_sha = ctx.build_sha
    should_warmup = ctx.should_warmup

    @router.get("/api/v1/overview")
    def overview(request: Request, response: Response, include: str | None = None) -> Any:
        api._no_store(response)
        inc_raw = str(include or "").strip().lower()
        ov_fp = _artifact_fingerprint(id(api.collect_dashboard_payload), ttl_seconds=30, include_ttl_bucket=False)
        ov_etag = _weak_etag(
            f"overview:{inc_raw or 'all'}",
            ov_fp,
            extra=_freshness_validator(ov_fp, max_age_bucket_s=120),
        )
        not_mod = _maybe_not_modified(request, response, ov_etag)
        if not_mod is not None:
            return not_mod
        if not inc_raw or inc_raw == "all":
            with cache_lock:
                cached_etag = overview_response_cache["etag"]
                cached_bytes = overview_response_cache["json_bytes"]
                cached_age_s = time.monotonic() - float(overview_response_cache["built_mono"] or 0.0)
            if cached_etag == ov_etag and cached_bytes is not None:
                return Response(
                    content=cached_bytes,
                    media_type="application/json",
                    headers={"Cache-Control": "no-store", "ETag": ov_etag},
                )
            # In server mode (should_warmup=True), serve a recent snapshot immediately (SWR)
            # and refresh asynchronously so worker heartbeats never stall browser initial load.
            if should_warmup and cached_bytes is not None and cached_etag and cached_age_s <= 120.0:
                _trigger_overview_bg_refresh(ov_etag)
                swr_not_mod = _maybe_not_modified(request, response, str(cached_etag))
                if swr_not_mod is not None:
                    return swr_not_mod
                return Response(
                    content=cached_bytes,
                    media_type="application/json",
                    headers={"Cache-Control": "no-store", "ETag": str(cached_etag)},
                )
            serialized = _build_overview_response_bytes(ov_etag)
            return Response(
                content=serialized,
                media_type="application/json",
                headers={"Cache-Control": "no-store", "ETag": ov_etag},
            )
        full = _build_overview_payload(sanitized=True)
        doc_flags = _cached_subroute(
            "doctor:24h:",
            lambda: api.build_doctor_diagnostics_payload(
                resolved_data_root,
                window="24h",
                build_sha=resolved_sha,
                built_at=resolved_built_at,
                epoch_id=None,
                overview=full,
                analytics=_build_analytics_cached(sanitized=True),
            ),
            include_freshness=True,
        )
        health_flags = {
            "overall_status": (doc_flags or {}).get("overall_status", "OK"),
            "summary": (doc_flags or {}).get("summary", {"total_checks": 0, "ok": 0, "warn": 0, "crit": 0}),
            "invariants_summary": (doc_flags or {}).get("invariants_summary") or {},
            "active_alerts": [
                {"check_id": c["check_id"], "status": c["status"], "summary": c["summary"]}
                for c in ((doc_flags or {}).get("checks") or [])
                if isinstance(c, dict) and c.get("status") != "OK"
            ],
        }
        active_anomalies = list((doc_flags or {}).get("active_anomalies") or [])
        slim_full = _strip_overview_internal_bloat(full)
        requested = {part.strip() for part in inc_raw.split(",") if part.strip()}
        filtered: dict[str, Any] = {
            "build_info": slim_full.get("build_info"),
            "system_health_flags": health_flags,
        }
        if "summary" in requested:
            for k in (
                "generated_at_utc",
                "autopilot",
                "hlp_metrics",
                "spot_perp_paper",
                "cross_dex_paper",
                "cex_dex_paper",
                "hip3_paper",
                "stat_arb_paper",
                "boros_paper",
                "micro_alpha_paper",
                "xsec_alpha_paper",
                "xs_funding_shock_paper",
                "xs_session_vol_paper",
                "xs_clv_pressure_paper",
                "xs_funding_vr_paper",
                "listing_short_paper",
                "promoted_alpha_pool_paper",
                "promoted_alpha_pool_summary",
                "paper",
            ):
                if k in slim_full:
                    filtered[k] = slim_full[k]
        if "anomalies" in requested:
            filtered["active_anomalies"] = active_anomalies
            for k in ("circuit_breaker", "reconciliation", "testnet_risk", "testnet_alo_live"):
                if k in slim_full:
                    filtered[k] = slim_full[k]
        if "scheduler" in requested:
            for k in ("worker_status", "artifact_freshness"):
                if k in slim_full:
                    filtered[k] = slim_full[k]
        if "payback" in requested and "payback" in slim_full:
            filtered["payback"] = slim_full["payback"]
        for extra_k in requested - {"summary", "anomalies", "scheduler", "payback"}:
            if extra_k in slim_full:
                filtered[extra_k] = slim_full[extra_k]
        return filtered
