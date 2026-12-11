"""Domain route modules of the read-only FastAPI backend (split out of ``create_app()``).

Conventions shared by every module:

* Each module exposes ``register_<domain>_routes(router: APIRouter, ctx: ApiContext) -> None``.
  ``create_app()`` passes ``app.router`` and one :class:`~hl_quant.api.context.ApiContext` per app
  (caches, locks, SIWE manager, live-desk service, build metadata) in place of the former closure
  scope. Handler bodies, decorators and inline auth/CSRF/IDOR/rate-limit checks were moved verbatim.
* Routes are registered directly on ``app.router`` (``app.get`` is a pure pass-through to
  ``app.router.get``) rather than through ``app.include_router``: since FastAPI 0.16x
  ``include_router`` keeps a lazy ``_IncludedRouter`` wrapper in ``app.routes`` instead of the flat
  ``APIRoute`` list, which would change route introspection and the matching path.
* Module-level helpers, constants and payload builders of ``hl_quant.api.app`` are read as
  ``api.<name>`` (``api = ctx.api``) at call time, so ``hl_quant.api.app.<name>`` stays the single
  monkeypatch point, exactly as when the handlers resolved them as ``app.py`` globals.
* :data:`ROUTE_REGISTRARS` order is the route registration order: it fixes path matching and the
  OpenAPI document (``tests/invariants/test_api_openapi_snapshot.py`` pins both).
"""

from __future__ import annotations

from collections.abc import Callable

from fastapi import APIRouter

from hl_quant.api.context import ApiContext
from hl_quant.api.routers.alphas import register_alphas_routes
from hl_quant.api.routers.analytics import register_analytics_routes
from hl_quant.api.routers.auth import register_auth_routes
from hl_quant.api.routers.diagnostics import register_diagnostics_routes
from hl_quant.api.routers.live import register_live_routes
from hl_quant.api.routers.metrics import register_metrics_routes
from hl_quant.api.routers.overview import register_overview_routes
from hl_quant.api.routers.portfolio import register_portfolio_routes
from hl_quant.api.routers.strategies import register_strategies_routes
from hl_quant.api.routers.system import register_system_routes
from hl_quant.api.routers.telemetry import register_telemetry_routes
from hl_quant.api.routers.trades import register_trades_routes

ROUTE_REGISTRARS: tuple[Callable[[APIRouter, ApiContext], None], ...] = (
    register_system_routes,
    register_metrics_routes,
    register_overview_routes,
    register_portfolio_routes,
    register_analytics_routes,
    register_telemetry_routes,
    register_trades_routes,
    register_diagnostics_routes,
    register_strategies_routes,
    register_auth_routes,
    register_live_routes,
    register_alphas_routes,
)


def register_routes(router: APIRouter, ctx: ApiContext) -> None:
    """Register every domain's routes on ``router`` (``app.router``) in route registration order."""
    for register in ROUTE_REGISTRARS:
        register(router, ctx)


__all__ = ["ROUTE_REGISTRARS", "register_routes"]
