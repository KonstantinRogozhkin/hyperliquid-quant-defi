"""Bounded retries for a read-only Hyperliquid ``/info`` query on the execution path."""

from __future__ import annotations

import time
from typing import Any

import httpx


def post_info_with_retries(
    client: httpx.Client,
    url: str,
    payload: dict[str, Any],
    *,
    max_attempts: int = 3,
    retry_delay_s: float = 0.5,
    attempt_timeout_s: float = 5.0,
) -> httpx.Response:
    """POST a read-only query; transport errors (timeouts included), 429 and 5xx are retried.

    The per-attempt timeout is short because the Testnet quotes read before this call go stale after
    ``RiskLimits.max_stale_feed_sec`` (30 s).
    """
    if not url.endswith("/info"):
        raise ValueError(f"only read-only /info queries may be repeated, got {url!r}")
    for attempt in range(1, max_attempts + 1):
        try:
            resp = client.post(url, json=payload, timeout=attempt_timeout_s)
            resp.raise_for_status()
            return resp
        except httpx.HTTPError as exc:
            status = exc.response.status_code if isinstance(exc, httpx.HTTPStatusError) else None
            if attempt == max_attempts or (status is not None and status < 500 and status != 429):
                raise
            time.sleep(retry_delay_s * attempt)
    raise ValueError("max_attempts must be positive")
