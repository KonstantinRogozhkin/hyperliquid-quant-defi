"""SIWE wallet sessions and read-only API tokens.

``/api/v1/auth/*``: nonce, verify (same-origin CSRF check), session, API-token mint/current/verify,
logout. Cookie flags (HttpOnly, SameSite=Strict, Path, Secure on HTTPS) are unchanged.

Part of the ``create_app()`` split; see ``hl_quant.api.routers`` for the shared conventions.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from fastapi import APIRouter, HTTPException, Query, Request, Response
from pydantic import BaseModel

from hl_quant.api.context import ApiContext
from hl_quant.api.siwe_auth import DEFAULT_API_TOKEN_TTL_DAYS, ApiTokenClaims


class SiweVerifyBody(BaseModel):
    address: str
    message: str
    signature: str


class ApiTokenCreateBody(BaseModel):
    ttl_days: int = DEFAULT_API_TOKEN_TTL_DAYS


def register_auth_routes(router: APIRouter, ctx: ApiContext) -> None:
    """Register the ``auth`` routes on ``router`` (handlers moved verbatim from ``create_app``)."""
    api = ctx.api
    allowed_cors_set = ctx.allowed_cors_set
    resolved_data_root = ctx.data_root
    siwe_auth = ctx.siwe_auth

    @router.get("/api/v1/auth/nonce")
    def auth_nonce(request: Request, response: Response, chain_id: int = Query(default=1, ge=1)) -> dict[str, Any]:
        api._no_store(response)
        host, origin_uri, _ = api._request_origin_context(request)
        return siwe_auth.issue_nonce(domain=host, uri=origin_uri, chain_id=chain_id)

    @router.post("/api/v1/auth/verify")
    def auth_verify(body: SiweVerifyBody, request: Request, response: Response) -> dict[str, Any]:
        api._no_store(response)
        host, _, is_https = api._request_origin_context(request)
        api._enforce_same_origin(request, host, allowed_cors_set)
        try:
            claims, token, max_age_s = siwe_auth.verify_siwe_and_mint_session(
                address=body.address,
                message=body.message,
                signature=body.signature,
                expected_domain=host,
            )
        except api.AuthError as exc:
            raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc

        response.set_cookie(
            key=api.SESSION_COOKIE_NAME,
            value=token,
            max_age=max_age_s,
            path="/api/v1",
            secure=is_https,
            httponly=True,
            samesite="strict",
        )
        return {
            "authenticated": True,
            "address": claims.address,
            "is_admin": claims.is_admin,
            "admin_lock_enabled": claims.admin_lock_enabled,
            "expires_at_utc": datetime.fromtimestamp(claims.expires_at_s, tz=timezone.utc).strftime(
                "%Y-%m-%d %H:%M UTC"
            ),
            "available_accounts": api.list_authorized_accounts(claims, resolved_data_root),
        }

    @router.get("/api/v1/auth/session")
    def auth_session(request: Request, response: Response) -> dict[str, Any]:
        api._no_store(response)
        token = request.cookies.get(api.SESSION_COOKIE_NAME)
        claims = siwe_auth.verify_session_token(token)
        admin_lock = bool(api.get_admin_wallets())
        if claims is None:
            return {
                "authenticated": False,
                "address": None,
                "is_admin": False,
                "admin_lock_enabled": admin_lock,
                "expires_at_utc": None,
                "available_accounts": [],
            }
        return {
            "authenticated": True,
            "address": claims.address,
            "is_admin": claims.is_admin,
            "admin_lock_enabled": claims.admin_lock_enabled,
            "expires_at_utc": datetime.fromtimestamp(claims.expires_at_s, tz=timezone.utc).strftime(
                "%Y-%m-%d %H:%M UTC"
            ),
            "available_accounts": api.list_authorized_accounts(claims, resolved_data_root),
        }


    @router.post("/api/v1/auth/api-token")
    def auth_mint_api_token(
        request: Request,
        response: Response,
        body: ApiTokenCreateBody | None = None,
    ) -> dict[str, Any]:
        api._no_store(response)
        host, _, is_https = api._request_origin_context(request)
        api._enforce_same_origin(request, host, allowed_cors_set)
        cookie_tok = request.cookies.get(api.SESSION_COOKIE_NAME)
        claims = siwe_auth.verify_session_token(cookie_tok)
        if claims is None:
            raise HTTPException(status_code=401, detail="Wallet SIWE authentication required")
        req_days = body.ttl_days if body is not None else api.DEFAULT_API_TOKEN_TTL_DAYS
        clamped_days = max(1, min(int(req_days), api.MAX_API_TOKEN_TTL_DAYS))
        api_claims, raw_token = siwe_auth.mint_api_token(claims, ttl_days=clamped_days)
        # Keep the token in an HttpOnly cookie (never JS-readable storage) so the same signed-in wallet
        # can view it again after a reload via GET /api/v1/auth/api-token/current.
        response.set_cookie(
            key=api.API_TOKEN_COOKIE_NAME,
            value=raw_token,
            max_age=max(60, int(api_claims.expires_at_s - api_claims.issued_at_s)),
            path=api.API_TOKEN_COOKIE_PATH,
            secure=is_https,
            httponly=True,
            samesite="strict",
        )
        return _api_token_payload(raw_token, api_claims)

    def _api_token_payload(raw_token: str, api_claims: ApiTokenClaims) -> dict[str, Any]:
        ttl_days = max(1, round((api_claims.expires_at_s - api_claims.issued_at_s) / 86_400))
        return {
            "token": raw_token,
            "token_preview": f"{raw_token[:12]}...{raw_token[-6:]}",
            "jti": api_claims.jti,
            "scope": api_claims.scope,
            "address": api_claims.address,
            "is_admin": api_claims.is_admin,
            "ttl_days": ttl_days,
            "issued_at_utc": datetime.fromtimestamp(api_claims.issued_at_s, tz=timezone.utc).strftime(
                "%Y-%m-%d %H:%M UTC"
            ),
            "expires_at_utc": datetime.fromtimestamp(api_claims.expires_at_s, tz=timezone.utc).strftime(
                "%Y-%m-%d %H:%M UTC"
            ),
        }

    @router.get("/api/v1/auth/api-token/current")
    def auth_current_api_token(request: Request, response: Response) -> dict[str, Any]:
        """Return the last minted token from its HttpOnly cookie, only to a SIWE session of the same wallet."""
        api._no_store(response)
        claims = siwe_auth.verify_session_token(request.cookies.get(api.SESSION_COOKIE_NAME))
        if claims is None:
            raise HTTPException(status_code=401, detail="Wallet SIWE authentication required")
        raw_token = request.cookies.get(api.API_TOKEN_COOKIE_NAME)
        api_claims = siwe_auth.verify_api_token(raw_token)
        if raw_token is None or api_claims is None or api_claims.address.lower() != claims.address.lower():
            return {"present": False}
        return {"present": True, **_api_token_payload(raw_token, api_claims)}

    @router.get("/api/v1/auth/api-token/verify")
    def auth_verify_api_token(request: Request, response: Response) -> dict[str, Any]:
        api._no_store(response)
        bearer_tok = api.extract_bearer_token(request.headers.get("authorization"))
        api_claims = siwe_auth.verify_api_token(bearer_tok)
        if api_claims is None:
            raise HTTPException(
                status_code=401,
                detail="Invalid or expired read-only API token",
                headers={"WWW-Authenticate": "Bearer"},
            )
        return {
            "valid": True,
            "scope": api_claims.scope,
            "address": api_claims.address,
            "is_admin": api_claims.is_admin,
            "expires_at_utc": datetime.fromtimestamp(api_claims.expires_at_s, tz=timezone.utc).strftime(
                "%Y-%m-%d %H:%M UTC"
            ),
        }

    @router.post("/api/v1/auth/logout")
    def auth_logout(request: Request, response: Response) -> dict[str, Any]:
        api._no_store(response)
        host, _, is_https = api._request_origin_context(request)
        api._enforce_same_origin(request, host, allowed_cors_set)
        response.delete_cookie(
            key=api.SESSION_COOKIE_NAME,
            path="/api/v1",
            secure=is_https,
            httponly=True,
            samesite="strict",
        )
        response.delete_cookie(
            key=api.API_TOKEN_COOKIE_NAME,
            path=api.API_TOKEN_COOKIE_PATH,
            secure=is_https,
            httponly=True,
            samesite="strict",
        )
        return {"ok": True}
