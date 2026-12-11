"""Liveness and build metadata.

``/healthz`` and ``/build-info.json`` (plus ``/api/v1/*`` aliases).

Part of the ``create_app()`` split; see ``hl_quant.api.routers`` for the shared conventions.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Response

from hl_quant.api.context import ApiContext


def register_system_routes(router: APIRouter, ctx: ApiContext) -> None:
    """Register the ``system`` routes on ``router`` (handlers moved verbatim from ``create_app``)."""
    api = ctx.api
    build_payload = ctx.build_payload
    resolved_data_root = ctx.data_root
    resolved_sha = ctx.build_sha

    @router.get("/healthz")
    @router.get("/api/v1/healthz")
    def healthz(response: Response) -> dict[str, Any]:
        api._no_store(response)
        data_root_exists = resolved_data_root.is_dir()
        # Stays HTTP 200 (container liveness); "degraded" tells deploy/cutover checks that no data is mounted.
        return {
            "status": "ok" if data_root_exists else "degraded",
            "service": "hl-backend",
            "sha": resolved_sha,
            "data_root_exists": data_root_exists,
        }

    @router.get("/build-info.json")
    @router.get("/api/v1/build-info.json")
    def build_info(response: Response) -> dict[str, Any]:
        api._no_store(response)
        return dict(build_payload)
