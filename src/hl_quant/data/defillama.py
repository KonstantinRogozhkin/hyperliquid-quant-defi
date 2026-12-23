"""Shared DefiLlama endpoint routing for optional Pro API key authentication.

When ``DEFILLAMA_API_KEY`` is unset, requests continue hitting the configured free URLs
unchanged with no extra headers. When set, deprecated/pro ``yields.llama.fi`` endpoints are
rewritten to ``https://pro-api.llama.fi/yields/v1/*`` with the key passed solely via the
``x-api-key`` header (never in the query string, and never sent to non-DefiLlama hosts).
"""

from __future__ import annotations

from urllib.parse import urlsplit

import httpx

from hl_quant.common.env import env_str

DEFILLAMA_API_KEY_ENV = "DEFILLAMA_API_KEY"
DEFILLAMA_PRO_BASE_URL = "https://pro-api.llama.fi"
DEFILLAMA_POOLS_URL = "https://yields.llama.fi/pools"
DEFILLAMA_BORROW_POOLS_URL = "https://yields.llama.fi/poolsBorrow"
DEFILLAMA_LEND_BORROW_URL = "https://yields.llama.fi/lendBorrow"

_FREE_YIELDS_TO_PRO_PATH: dict[str, str] = {
    "/pools": "/yields/v1/pools",
    "/poolsBorrow": "/yields/v1/poolsBorrow",
    "/lendBorrow": "/yields/v1/poolsBorrow",
}


def resolve_defillama_request(
    url: str,
    *,
    api_key: str | None = None,
) -> tuple[str, dict[str, str]]:
    """Return ``(effective_url, headers)`` for a DefiLlama HTTP request.

    - Without a non-empty API key, returns ``(url, {})`` unchanged.
    - With a key, rewrites HTTPS ``yields.llama.fi`` paths in ``_FREE_YIELDS_TO_PRO_PATH``
      to ``https://pro-api.llama.fi/yields/v1/...`` and attaches ``{"x-api-key": key}``.
    - For direct HTTPS ``pro-api.llama.fi`` URLs, preserves the URL and attaches ``x-api-key``.
    - For any other scheme, host, or path, returns ``(url, {})`` without leaking the key.
    """
    raw_key = api_key if api_key is not None else env_str(DEFILLAMA_API_KEY_ENV)
    key = raw_key.strip()
    if not key:
        return url, {}

    parsed = urlsplit(url)
    if parsed.scheme.lower() != "https":
        return url, {}

    host = parsed.netloc.lower()
    if host == "yields.llama.fi":
        pro_path = _FREE_YIELDS_TO_PRO_PATH.get(parsed.path)
        if pro_path is None:
            return url, {}
        query_suffix = f"?{parsed.query}" if parsed.query else ""
        return f"{DEFILLAMA_PRO_BASE_URL}{pro_path}{query_suffix}", {"x-api-key": key}

    if host == "pro-api.llama.fi":
        return url, {"x-api-key": key}

    return url, {}


def get_defillama(
    client: httpx.Client,
    url: str,
    *,
    timeout: float | None = None,
    api_key: str | None = None,
) -> httpx.Response:
    """Issue a GET request via ``resolve_defillama_request`` with optional Pro routing."""
    req_url, req_headers = resolve_defillama_request(url, api_key=api_key)
    if timeout is None:
        return client.get(req_url, headers=req_headers or None)
    return client.get(req_url, headers=req_headers or None, timeout=timeout)


__all__ = [
    "DEFILLAMA_API_KEY_ENV",
    "DEFILLAMA_PRO_BASE_URL",
    "DEFILLAMA_POOLS_URL",
    "DEFILLAMA_BORROW_POOLS_URL",
    "DEFILLAMA_LEND_BORROW_URL",
    "get_defillama",
    "resolve_defillama_request",
]
