"""Promoted alpha registry.

``/api/v1/promoted-alphas``.

Part of the ``create_app()`` split; see ``hl_quant.api.routers`` for the shared conventions.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Response

from hl_quant.api.context import ApiContext


def register_alphas_routes(router: APIRouter, ctx: ApiContext) -> None:
    """Register the ``alphas`` routes on ``router`` (handlers moved verbatim from ``create_app``)."""
    api = ctx.api
    _cached_subroute = ctx.cached_subroute
    resolved_data_root = ctx.data_root

    @router.get("/api/v1/promoted-alphas")
    def promoted_alphas(response: Response) -> dict[str, Any]:
        """Read-only promoted neutral alpha registry and live pool tracker status."""
        from hl_quant.hl_promoted_alpha_pool import build_promoted_alphas_view

        api._no_store(response)
        return _cached_subroute(
            "promoted_alphas",
            lambda: build_promoted_alphas_view(resolved_data_root),
            stale_for=response,
        )
