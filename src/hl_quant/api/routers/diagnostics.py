"""Diagnostics.

``/api/v1/diagnostics/gates``, ``/autopilot/attribution``, ``/diagnostics/doctor``,
``/live/reconciliation-bridge``, ``/mm/diagnostics``, ``/risk/stress``.

Part of the ``create_app()`` split; see ``hl_quant.api.routers`` for the shared conventions.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Query, Request, Response

from hl_quant.api.context import ApiContext
from hl_quant.api.schemas import DoctorDiagnosticsResponse, MmDiagnosticsResponse, ReconciliationBridgeResponse


_GATES_MAX_LIMIT = 100


def cut_gates_lists(payload: dict[str, Any], limit: int) -> dict[str, Any]:
    """The gates payload with each of its lists cut to ``limit`` rows; every total covers all rows anyway."""
    out = dict(payload)
    for key in ("top_rejected", "top_missed_opportunities"):
        if isinstance(out.get(key), list):
            out[key] = out[key][:limit]
    for key in ("rejected_counterfactual_24h", "safety_gate_audit_24h"):
        block = out.get(key)
        if isinstance(block, dict) and isinstance(block.get("items"), list):
            out[key] = {**block, "items": block["items"][:limit]}
    return out


def register_diagnostics_routes(router: APIRouter, ctx: ApiContext) -> None:
    """Register the ``diagnostics`` routes on ``router`` (handlers moved verbatim from ``create_app``)."""
    api = ctx.api
    _artifact_fingerprint = ctx.artifact_fingerprint
    _build_analytics_cached = ctx.build_analytics_cached
    _build_overview_payload = ctx.build_overview_payload
    _cached_subroute = ctx.cached_subroute
    _freshness_validator = ctx.freshness_validator
    _maybe_not_modified = ctx.maybe_not_modified
    _weak_etag = ctx.weak_etag
    resolved_built_at = ctx.built_at
    resolved_data_root = ctx.data_root
    resolved_sha = ctx.build_sha

    @router.get("/api/v1/diagnostics/gates")
    def diagnostics_gates(
        response: Response,
        window: str = "24h",
        limit: int = Query(default=10, ge=1),
        epoch_id: str | None = None,
    ) -> dict[str, Any]:
        api._no_store(response)
        w_clean = api._validate_window(window, default="24h")
        e_clean = api._validate_epoch_id(epoch_id)
        e_key = api._resolve_epoch_cache_key(resolved_data_root, e_clean, build_sha=resolved_sha)
        # One cache entry for every ``limit``: a build reads 20 files, about 9 MB.
        payload = _cached_subroute(
            f"gates:{w_clean}:{e_key or ''}",
            lambda: api.build_gates_diagnostics_payload(
                resolved_data_root,
                window=w_clean,
                limit=_GATES_MAX_LIMIT,
                build_sha=resolved_sha,
                built_at=resolved_built_at,
                epoch_id=e_key,
            ),
        )
        return cut_gates_lists(payload, min(int(limit), _GATES_MAX_LIMIT))

    @router.get("/api/v1/autopilot/attribution")
    def autopilot_attribution(
        request: Request,
        response: Response,
        window: str = "itd",
        epoch_id: str | None = None,
    ) -> Any:
        api._no_store(response)
        w_clean = api._validate_window(window, default="itd")
        e_clean = api._validate_epoch_id(epoch_id)
        e_key = api._resolve_epoch_cache_key(resolved_data_root, e_clean, build_sha=resolved_sha)
        attr_etag = _weak_etag(
            f"autopilot_attribution:{w_clean}:{e_key or ''}",
            _artifact_fingerprint(
                id(api.build_autopilot_attribution_payload),
                ttl_seconds=60,
                include_worker_status=False,
            ),
        )
        not_mod = _maybe_not_modified(request, response, attr_etag)
        if not_mod is not None:
            return not_mod

        def _build() -> dict[str, Any]:
            ov = _build_overview_payload(sanitized=True)
            an = _build_analytics_cached(sanitized=True)
            return api.build_autopilot_attribution_payload(
                resolved_data_root,
                overview=ov,
                analytics=an,
                window=w_clean,
                build_sha=resolved_sha,
                built_at=resolved_built_at,
                epoch_id=e_key,
            )

        return _cached_subroute(f"autopilot_attribution:{w_clean}:{e_key or ''}", _build, stale_for=response)

    @router.get("/api/v1/diagnostics/doctor", response_model=DoctorDiagnosticsResponse)
    def diagnostics_doctor(
        request: Request,
        response: Response,
        window: str = "24h",
        epoch_id: str | None = None,
    ) -> Any:
        api._no_store(response)
        w_clean = api._validate_window(window, default="24h")
        e_clean = api._validate_epoch_id(epoch_id)
        e_key = api._resolve_epoch_cache_key(resolved_data_root, e_clean, build_sha=resolved_sha)
        doc_fp = _artifact_fingerprint(id(api.build_doctor_diagnostics_payload), ttl_seconds=30)
        doc_etag = _weak_etag(
            f"doctor:{w_clean}:{e_key or ''}",
            doc_fp,
            extra=_freshness_validator(doc_fp, max_age_bucket_s=120),
        )
        not_mod = _maybe_not_modified(request, response, doc_etag)
        if not_mod is not None:
            return not_mod

        from hl_quant.hl_telemetry_diagnostics import compute_deploy_epoch_comparison

        checks = ctx.doctor_checks(w_clean, e_key, stale_for=response)
        # Epoch comparison always spans the entire ledger, independent of the
        # checks' window. Cache and sanitize it separately from the health summary.
        epochs = _cached_subroute(
            "doctor:deploy_epochs",
            lambda: compute_deploy_epoch_comparison(resolved_data_root, build_sha=resolved_sha),
            include_freshness=True,
            stale_for=response,
        )
        return {**checks, "deploy_epochs": epochs}

    @router.get("/api/v1/live/reconciliation-bridge", response_model=ReconciliationBridgeResponse)
    def live_reconciliation_bridge(
        response: Response,
        window: str = "7d",
        epoch_id: str | None = None,
    ) -> dict[str, Any]:
        api._no_store(response)
        w_clean = api._validate_window(window, default="7d")
        e_clean = api._validate_epoch_id(epoch_id)
        e_key = api._resolve_epoch_cache_key(resolved_data_root, e_clean, build_sha=resolved_sha)
        return _cached_subroute(
            f"recon_bridge:{w_clean}:{e_key or ''}",
            lambda: api.build_live_reconciliation_bridge_payload(
                resolved_data_root,
                window=w_clean,
                build_sha=resolved_sha,
                built_at=resolved_built_at,
                epoch_id=e_key,
            ),
        )

    @router.get("/api/v1/mm/diagnostics", response_model=MmDiagnosticsResponse)
    def mm_diagnostics(response: Response) -> dict[str, Any]:
        api._no_store(response)
        return _cached_subroute(
            "mm_diagnostics",
            lambda: api.build_mm_diagnostics_payload(resolved_data_root),
        )

    @router.get("/api/v1/risk/stress")
    def risk_stress(response: Response) -> dict[str, Any]:
        api._no_store(response)

        def _build() -> dict[str, Any]:
            ov = _build_overview_payload(sanitized=True)
            an = _build_analytics_cached(sanitized=True)
            return api.build_risk_stress_payload(resolved_data_root, overview=ov, analytics=an)

        return _cached_subroute("risk_stress", _build, stale_for=response)
