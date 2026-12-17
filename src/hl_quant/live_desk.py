"""Compatibility facade: SIWE wallet auth and the cached live Hyperliquid + cross-venue desk service.

The implementation moved into the read-only API package:

* :mod:`hl_quant.api.siwe_auth` - EIP-4361 SIWE nonces/verification, HMAC session cookies, read-only
  ``hlro_`` API tokens, ``HL_ADMIN_WALLETS`` and the ``can_access_address`` IDOR guard;
* :mod:`hl_quant.api.live_account_service` - :class:`LiveDeskService` (live account snapshot), built on
  :mod:`hl_quant.api.live_arb_service` (cross-venue arb spreads/depth/history) and
  :mod:`hl_quant.api.live_service_base` (pools, single-flight, TTL cache, HTTP client).

Every name importable from here before the split still is, with the same object identity, so
``monkeypatch.setattr(ld.LiveDeskService, ...)`` keeps working. ``live_cache_ttl_s`` stays the patch
point of the live cache TTL: the service resolves it through this module at call time
(:func:`hl_quant.api.live_service_base.cache_ttl_s`). ``ld.time`` is the ``time`` module itself.
"""

from __future__ import annotations

import time as time

from hl_quant import cex_perp_public as cex
from hl_quant import cross_dex_scanner as cds
from hl_quant import hl_live_arb_history as arb_hist
from hl_quant.api.live_account_service import LiveDeskService
from hl_quant.api.live_arb_service import LiveArbService
from hl_quant.api.live_service_base import (
    _T,
    _USD_STABLES,
    HL_MAINNET_INFO_URL,
    HL_TESTNET_INFO_URL,
    HLP_VAULT_ADDRESS,
    LIVE_ARB_RT_COST_BPS,
    VENUE_LABELS,
    VENUE_TYPES,
    LiveDeskServiceBase,
    _f,
    _fmt_utc_sec,
    _opt_f,
    _parse_perp_meta_ctxs,
    _parse_spot_px_map,
    live_cache_ttl_s,
    logger,
)
from hl_quant.api.siwe_auth import (
    _EVM_ADDR_EXACT_RE,
    API_TOKEN_COOKIE_NAME,
    API_TOKEN_COOKIE_PATH,
    API_TOKEN_PREFIX,
    API_TOKEN_SCOPE,
    DEFAULT_API_TOKEN_TTL_DAYS,
    DEFAULT_SESSION_TTL_S,
    MAX_ACTIVE_NONCES,
    MAX_API_TOKEN_TTL_DAYS,
    NONCE_TTL_S,
    SESSION_COOKIE_NAME,
    ApiTokenClaims,
    AuthError,
    NonceRecord,
    SessionClaims,
    SiweAuthManager,
    _fmt_iso_z,
    _parse_iso_ts,
    can_access_address,
    discover_desk_testnet_wallet,
    extract_bearer_token,
    get_admin_wallets,
    get_mainnet_watch_wallets,
    get_revoked_api_token_jtis,
    list_authorized_accounts,
    normalize_evm_address,
    parse_siwe_message,
    parse_wallet_env_list,
)

__all__ = [
    "API_TOKEN_COOKIE_NAME",
    "API_TOKEN_COOKIE_PATH",
    "API_TOKEN_PREFIX",
    "API_TOKEN_SCOPE",
    "DEFAULT_API_TOKEN_TTL_DAYS",
    "DEFAULT_SESSION_TTL_S",
    "HLP_VAULT_ADDRESS",
    "HL_MAINNET_INFO_URL",
    "HL_TESTNET_INFO_URL",
    "LIVE_ARB_RT_COST_BPS",
    "MAX_ACTIVE_NONCES",
    "MAX_API_TOKEN_TTL_DAYS",
    "NONCE_TTL_S",
    "SESSION_COOKIE_NAME",
    "VENUE_LABELS",
    "VENUE_TYPES",
    "ApiTokenClaims",
    "AuthError",
    "LiveArbService",
    "LiveDeskService",
    "LiveDeskServiceBase",
    "NonceRecord",
    "SessionClaims",
    "SiweAuthManager",
    "arb_hist",
    "can_access_address",
    "cds",
    "cex",
    "discover_desk_testnet_wallet",
    "extract_bearer_token",
    "get_admin_wallets",
    "get_mainnet_watch_wallets",
    "get_revoked_api_token_jtis",
    "list_authorized_accounts",
    "live_cache_ttl_s",
    "logger",
    "normalize_evm_address",
    "parse_siwe_message",
    "parse_wallet_env_list",
    "time",
    # Private helpers kept importable for existing callers.
    "_EVM_ADDR_EXACT_RE",
    "_T",
    "_USD_STABLES",
    "_f",
    "_fmt_iso_z",
    "_fmt_utc_sec",
    "_opt_f",
    "_parse_iso_ts",
    "_parse_perp_meta_ctxs",
    "_parse_spot_px_map",
]
