"""Live account and live market fan-out.

``/api/v1/live/account`` (SIWE session or read-only bearer + ``can_access_address`` IDOR check) and
``/live/arb-spreads``, ``/live/arb-depth``, ``/live/arb-history`` (per-IP fan-out rate limit;
``force`` honoured only for authenticated callers).

Part of the ``create_app()`` split; see ``hl_quant.api.routers`` for the shared conventions.
"""

from __future__ import annotations

import math
from typing import Any

from fastapi import APIRouter, HTTPException, Query, Request, Response

from hl_quant.api.context import ApiContext
from hl_quant.api.fanout_limits import FanoutRateLimiter, hyperliquid_budget_error
from hl_quant.api.live_service_base import MarketNotFoundError
from hl_quant.api.siwe_auth import SessionClaims
from hl_quant.common.hl_weight import HyperliquidWeightExceeded


def register_live_routes(router: APIRouter, ctx: ApiContext) -> None:
    """Register the ``live`` routes on ``router`` (handlers moved verbatim from ``create_app``)."""
    api = ctx.api
    live_desk = ctx.live_desk
    siwe_auth = ctx.siwe_auth

    live_fanout_limiter = FanoutRateLimiter()
    _enforce_live_fanout_rate_limit = live_fanout_limiter.enforce

    def _resolve_read_auth_claims(request: Request) -> SessionClaims | None:
        cookie_tok = request.cookies.get(api.SESSION_COOKIE_NAME)
        claims = siwe_auth.verify_session_token(cookie_tok)
        if claims is not None:
            return claims
        bearer_tok = api.extract_bearer_token(request.headers.get("authorization"))
        api_claims = siwe_auth.verify_api_token(bearer_tok)
        if api_claims is None:
            return None
        return SessionClaims(
            address=api_claims.address,
            issued_at_s=api_claims.issued_at_s,
            expires_at_s=api_claims.expires_at_s,
            is_admin=api_claims.is_admin,
            admin_lock_enabled=api_claims.admin_lock_enabled,
        )

    @router.get("/api/v1/live/account")
    def live_account(
        request: Request,
        response: Response,
        network: str = "mainnet",
        address: str | None = None,
        force: bool = False,
    ) -> dict[str, Any]:
        api._no_store(response)
        claims = _resolve_read_auth_claims(request)
        if claims is None:
            raise HTTPException(status_code=401, detail="Wallet SIWE authentication required")

        target_addr = api.normalize_evm_address(address) if address else claims.address
        if not target_addr:
            raise HTTPException(status_code=400, detail="Invalid Ethereum wallet address")
        if not api.can_access_address(claims, target_addr):
            raise HTTPException(status_code=403, detail="Wallet session is not authorized for this address")

        net = (network or "mainnet").strip().lower()
        if net not in {"mainnet", "testnet"}:
            raise HTTPException(status_code=400, detail="network must be 'mainnet' or 'testnet'")

        _enforce_live_fanout_rate_limit(request)
        try:
            payload = live_desk.get_live_account(target_addr, network=net, force=bool(force))
        except Exception as exc:
            api.logger.warning(
                "live_account fetch failed (%s, %s): %s", net, api._mask_evm_address(target_addr), type(exc).__name__
            )
            raise HTTPException(status_code=502, detail="Upstream Hyperliquid API temporarily unavailable") from exc
        return api._sanitize_json_inner(payload, expose_addr=True)

    @router.get("/api/v1/live/arb-spreads")
    def live_arb_spreads(
        request: Request,
        response: Response,
        min_day_vol_usd: float = Query(default=250_000.0, allow_inf_nan=False),
        min_oi_usd: float = Query(default=0.0, allow_inf_nan=False),
        limit: int = Query(default=80, ge=1),
        include_cross_venue: bool = False,
        coin: str = Query(default="", max_length=32),
        venue: str = Query(default="", max_length=32),
        min_spread_apr_pct: float = Query(default=0.0, allow_inf_nan=False),
        force: bool = False,
    ) -> dict[str, Any]:
        api._no_store(response)
        if not (math.isfinite(min_day_vol_usd) and math.isfinite(min_oi_usd) and math.isfinite(min_spread_apr_pct)):
            raise HTTPException(status_code=422, detail="Numeric filters must be finite")
        rate_entry = _enforce_live_fanout_rate_limit(request)
        claims = _resolve_read_auth_claims(request)
        eff_force = bool(force) and (claims is not None)
        clamped_limit = min(int(limit), 500)
        clamped_vol = min(max(float(min_day_vol_usd), 0.0), 100_000_000.0)
        clamped_oi = min(max(float(min_oi_usd), 0.0), 1_000_000_000.0)
        try:
            payload = live_desk.get_live_arb_spreads(
                min_day_vol_usd=clamped_vol,
                min_oi_usd=clamped_oi,
                limit=clamped_limit,
                include_cross_venue=bool(include_cross_venue),
                coin=coin,
                venue=venue,
                min_spread_apr_pct=float(min_spread_apr_pct),
                force=eff_force,
            )
        except Exception as exc:
            api.logger.warning("live_arb_spreads fetch failed: %s", type(exc).__name__)
            raise HTTPException(status_code=502, detail="Upstream market feeds temporarily unavailable") from exc
        if payload.get("cache_hit") is True:
            live_fanout_limiter.served_from_cache(rate_entry)  # the table polls every 4s and must leave room for pairs
        return api._sanitize_json_inner(payload, expose_addr=False)

    @router.get("/api/v1/live/arb-depth")
    def live_arb_depth(
        request: Request,
        response: Response,
        coin: str,
        venue: str,
        clip_usd: float = Query(default=10_000.0, allow_inf_nan=False),
        short_hl: bool = True,
        force: bool = False,
    ) -> dict[str, Any]:
        api._no_store(response)
        if not math.isfinite(clip_usd):
            raise HTTPException(status_code=422, detail="clip_usd must be finite")
        _enforce_live_fanout_rate_limit(request)
        claims = _resolve_read_auth_claims(request)
        eff_force = bool(force) and (claims is not None)
        clean_coin = str(coin or "").strip()
        if not api._ARB_DEPTH_COIN_RE.match(clean_coin):
            raise HTTPException(status_code=422, detail="Invalid coin parameter")
        clean_venue = api._validate_arb_venue_param(venue, allow_cross_venue=True)
        clamped_clip = min(max(float(clip_usd), 100.0), 500_000.0)
        try:
            depth_kwargs: dict[str, Any] = {
                "clip_usd": clamped_clip,
                "short_hl": bool(short_hl),
            }
            if eff_force:
                depth_kwargs["force"] = True
            payload = live_desk.get_live_arb_depth(
                clean_coin,
                clean_venue,
                **depth_kwargs,
            )
        except MarketNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            api.logger.warning("live_arb_depth fetch failed (%s/%s): %s", clean_coin, clean_venue, type(exc).__name__)
            raise HTTPException(status_code=502, detail="Upstream orderbook feed temporarily unavailable") from exc
        return api._sanitize_json_inner(payload, expose_addr=False)

    @router.get("/api/v1/live/arb-history")
    def live_arb_history(
        request: Request,
        response: Response,
        coin: str,
        venue: str,
        short_hl: bool = True,
        force: bool = False,
    ) -> dict[str, Any]:
        api._no_store(response)
        _enforce_live_fanout_rate_limit(request)
        claims = _resolve_read_auth_claims(request)
        eff_force = bool(force) and (claims is not None)
        clean_coin = str(coin or "").strip()
        if not api._ARB_DEPTH_COIN_RE.match(clean_coin):
            raise HTTPException(status_code=422, detail="Invalid coin parameter")
        clean_venue = api._validate_arb_venue_param(venue, allow_cross_venue=True)
        try:
            hist_kwargs: dict[str, Any] = {"short_hl": bool(short_hl)}
            if eff_force:
                hist_kwargs["force"] = True
            payload = live_desk.get_live_arb_history(
                clean_coin,
                clean_venue,
                **hist_kwargs,
            )
        except MarketNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except HyperliquidWeightExceeded as exc:
            raise hyperliquid_budget_error() from exc
        except Exception as exc:
            api.logger.warning("live_arb_history fetch failed (%s/%s): %s", clean_coin, clean_venue, type(exc).__name__)
            raise HTTPException(status_code=502, detail="Upstream spread history temporarily unavailable") from exc
        return api._sanitize_json_inner(payload, expose_addr=False)
