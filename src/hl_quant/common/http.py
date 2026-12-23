"""Shared ``httpx.Client`` factory with an opt-in, fail-closed retry policy for read-only fetchers.

Every external read (market data, scanners, HyperEVM/DeFi reads, funding/borrow rates) builds its
client through :func:`make_client` so timeouts and connection limits are explicit and transient
failures (HTTP 429/502/503/504, connect errors) are retried with exponential backoff plus jitter,
honouring ``Retry-After`` up to a cap.

Retry safety (hard rule): only idempotent reads are ever retried.

* ``GET`` / ``HEAD`` / ``OPTIONS`` are retried.
* ``POST`` is retried only when the URL path is on the explicit read-only allowlist
  (:data:`READ_ONLY_POST_PATHS`, by default the Hyperliquid ``/info`` endpoint). Every other POST
  (and PUT/PATCH/DELETE) is sent exactly once: the policy fails closed.
* A path ending in ``/exchange`` (Hyperliquid order placement, cancels, modifications and transfers)
  is never retried, even if a caller put it on the allowlist.

Retries are opt-in per client: ``make_client(retries=0)`` (the default) builds a plain client with
no retry layer. Execution paths (``hl_testnet_executor``, the MM live loop, ``cross_usdc_micro_execution``,
``execution/adapters/*``, the Testnet SDK adapters) do not use the retry layer at all.

Only ``httpx`` and the stdlib are imported here.
"""

from __future__ import annotations

import email.utils
import random
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Self

import httpx

DEFAULT_TIMEOUT_S = 20.0
DEFAULT_MAX_CONNECTIONS = 100  # httpx's own default, so migrated call sites keep their pool size
DEFAULT_MAX_KEEPALIVE = 20
RETRY_STATUSES: frozenset[int] = frozenset({429, 502, 503, 504})
IDEMPOTENT_METHODS: frozenset[str] = frozenset({"GET", "HEAD", "OPTIONS"})
# POST paths that are read-only queries and therefore safe to repeat. Hyperliquid's ``POST /info``
# is a pure read; ``POST /exchange`` signs actions (orders, cancels, transfers) and is never listed.
READ_ONLY_POST_PATHS: frozenset[str] = frozenset({"/info"})
# Defence in depth: a path whose last segment is one of these is never retried, whatever the method
# or allowlist says.
NEVER_RETRY_PATH_SUFFIXES: tuple[str, ...] = ("/exchange",)
_RETRY_CONNECT_ERRORS: tuple[type[Exception], ...] = (httpx.ConnectError, httpx.ConnectTimeout)


@dataclass(frozen=True, slots=True)
class RetryPolicy:
    """Backoff schedule for :class:`RetryTransport`.

    Wait before retry ``n`` (0-based) is ``min(max_backoff_s, backoff_s * 2**n)`` plus up to
    ``jitter_ratio`` of that, raised to ``Retry-After`` when the server sends one, and never above
    ``max_retry_after_s``.
    """

    max_retries: int = 2
    backoff_s: float = 0.5
    max_backoff_s: float = 8.0
    jitter_ratio: float = 0.25
    max_retry_after_s: float = 10.0
    retry_statuses: frozenset[int] = RETRY_STATUSES
    post_path_allowlist: frozenset[str] = READ_ONLY_POST_PATHS

    def wait_s(self, attempt: int, retry_after_s: float | None, rng: Callable[[], float]) -> float:
        base = min(self.max_backoff_s, self.backoff_s * (2**attempt))
        wait = base + (base * self.jitter_ratio * rng() if self.jitter_ratio > 0 else 0.0)
        if retry_after_s is not None:
            wait = max(wait, retry_after_s)
        return max(0.0, min(wait, self.max_retry_after_s))


def _normalized_path(url: httpx.URL) -> str:
    path = url.path.rstrip("/")
    return path or "/"


def is_retryable_request(request: httpx.Request, policy: RetryPolicy) -> bool:
    """True only for idempotent reads: GET/HEAD/OPTIONS, or POST to an allowlisted read-only path."""
    path = _normalized_path(request.url)
    if any(path.endswith(suffix) for suffix in NEVER_RETRY_PATH_SUFFIXES):
        return False
    method = request.method.upper()
    if method in IDEMPOTENT_METHODS:
        return True
    if method == "POST":
        return path in policy.post_path_allowlist
    return False


def parse_retry_after(value: str | None, *, now: Callable[[], float] = time.time) -> float | None:
    """Seconds to wait from a ``Retry-After`` header (delta-seconds or HTTP-date); ``None`` if absent/invalid."""
    if not value:
        return None
    raw = value.strip()
    try:
        seconds = float(raw)
    except ValueError:
        try:
            parsed = email.utils.parsedate_to_datetime(raw)
        except (TypeError, ValueError, IndexError):
            return None
        if parsed is None:
            return None
        seconds = parsed.timestamp() - now()
    if seconds != seconds:  # NaN
        return None
    return max(0.0, seconds)


def send_with_retry(
    send: Callable[[httpx.Request], httpx.Response],
    request: httpx.Request,
    policy: RetryPolicy,
    *,
    sleep: Callable[[float], None] = time.sleep,
    rng: Callable[[], float] = random.random,
) -> httpx.Response:
    """Send ``request`` once, or (idempotent reads only) retry on 429/502/503/504 and connect errors."""
    if policy.max_retries <= 0 or not is_retryable_request(request, policy):
        return send(request)
    if not isinstance(request.stream, httpx.ByteStream):
        # A streamed (non-replayable) body cannot be sent twice.
        return send(request)
    attempt = 0
    while True:
        retry_after_s: float | None = None
        try:
            response = send(request)
        except _RETRY_CONNECT_ERRORS:
            # The request never reached the server, so repeating a read is safe.
            if attempt >= policy.max_retries:
                raise
        else:
            if response.status_code not in policy.retry_statuses or attempt >= policy.max_retries:
                return response
            retry_after_s = parse_retry_after(response.headers.get("Retry-After"))
            response.close()
        sleep(policy.wait_s(attempt, retry_after_s, rng))
        attempt += 1


class RetryTransport(httpx.BaseTransport):
    """Wraps any transport (e.g. a test ``MockTransport``) with :func:`send_with_retry`."""

    def __init__(
        self,
        wrapped: httpx.BaseTransport,
        policy: RetryPolicy | None = None,
        *,
        sleep: Callable[[float], None] = time.sleep,
        rng: Callable[[], float] = random.random,
    ) -> None:
        self.wrapped = wrapped
        self.policy = policy or RetryPolicy()
        self._sleep = sleep
        self._rng = rng

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        return send_with_retry(self.wrapped.handle_request, request, self.policy, sleep=self._sleep, rng=self._rng)

    def close(self) -> None:
        self.wrapped.close()


class RetryingHTTPTransport(httpx.HTTPTransport):
    """The network transport with :func:`send_with_retry`.

    Subclassing ``httpx.HTTPTransport`` keeps ``isinstance(client._transport, httpx.HTTPTransport)``
    true, which several scanners use to tell a live client from a test double (parallel fetches,
    process-wide caches).
    """

    def __init__(
        self,
        *,
        policy: RetryPolicy,
        limits: httpx.Limits,
        sleep: Callable[[float], None] = time.sleep,
        rng: Callable[[], float] = random.random,
    ) -> None:
        super().__init__(limits=limits)
        self.policy = policy
        self._sleep = sleep
        self._rng = rng

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        return send_with_retry(super().handle_request, request, self.policy, sleep=self._sleep, rng=self._rng)


def make_client(
    *,
    timeout: float | httpx.Timeout = DEFAULT_TIMEOUT_S,
    max_connections: int = DEFAULT_MAX_CONNECTIONS,
    max_keepalive_connections: int | None = None,
    limits: httpx.Limits | None = None,
    retries: int = 0,
    retry_policy: RetryPolicy | None = None,
    post_path_allowlist: Iterable[str] | None = None,
    user_agent: str | None = None,
    base_url: str | httpx.URL = "",
    headers: dict[str, str] | None = None,
    transport: httpx.BaseTransport | None = None,
    sleep: Callable[[float], None] = time.sleep,
    rng: Callable[[], float] = random.random,
) -> httpx.Client:
    """Build an ``httpx.Client`` with explicit ``Timeout``/``Limits`` and an optional retry layer.

    ``retries`` (default 0: no retry layer) opts this client into :class:`RetryTransport`. Only
    idempotent reads are retried (see the module docstring); POSTs only when their path is in
    ``post_path_allowlist`` (default ``{"/info"}``), and ``/exchange`` never. ``retry_policy``
    overrides the backoff schedule; its ``max_retries`` is replaced by ``retries``.

    ``user_agent=None`` keeps httpx's default ``User-Agent``. ``transport`` (tests) is wrapped by
    the retry layer when ``retries > 0``; ``limits`` then apply only to the default transport.
    """
    eff_timeout = timeout if isinstance(timeout, httpx.Timeout) else httpx.Timeout(float(timeout))
    eff_limits = limits or httpx.Limits(
        max_connections=max_connections,
        max_keepalive_connections=(
            max_keepalive_connections
            if max_keepalive_connections is not None
            else min(DEFAULT_MAX_KEEPALIVE, max_connections)
        ),
    )
    eff_headers = dict(headers or {})
    if user_agent:
        eff_headers["User-Agent"] = user_agent
    n_retries = max(0, int(retries))
    if n_retries > 0:
        base_policy = retry_policy or RetryPolicy()
        allowlist = (
            frozenset(_normalize_allowlist(post_path_allowlist))
            if post_path_allowlist is not None
            else base_policy.post_path_allowlist
        )
        policy = RetryPolicy(
            max_retries=n_retries,
            backoff_s=base_policy.backoff_s,
            max_backoff_s=base_policy.max_backoff_s,
            jitter_ratio=base_policy.jitter_ratio,
            max_retry_after_s=base_policy.max_retry_after_s,
            retry_statuses=base_policy.retry_statuses,
            post_path_allowlist=allowlist,
        )
        if transport is None:
            transport = RetryingHTTPTransport(policy=policy, limits=eff_limits, sleep=sleep, rng=rng)
        else:
            transport = RetryTransport(transport, policy, sleep=sleep, rng=rng)
    return httpx.Client(
        timeout=eff_timeout,
        limits=eff_limits,
        transport=transport,
        base_url=base_url,
        headers=eff_headers or None,
    )


def _normalize_allowlist(paths: Iterable[str]) -> list[str]:
    out: list[str] = []
    for raw in paths:
        p = "/" + str(raw).strip().strip("/")
        if any(p.endswith(suffix) for suffix in NEVER_RETRY_PATH_SUFFIXES):
            raise ValueError(f"{p!r} moves funds or places orders and can never be on the retry allowlist")
        out.append(p)
    return out


class OwnedHttpClientMixin:
    """Context manager closing ``self.client`` only when constructed internally."""

    _owns_client: bool
    client: httpx.Client

    def close(self) -> None:
        if self._owns_client:
            self.client.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


__all__ = [
    "DEFAULT_TIMEOUT_S",
    "IDEMPOTENT_METHODS",
    "NEVER_RETRY_PATH_SUFFIXES",
    "OwnedHttpClientMixin",
    "READ_ONLY_POST_PATHS",
    "RETRY_STATUSES",
    "RetryPolicy",
    "RetryTransport",
    "RetryingHTTPTransport",
    "is_retryable_request",
    "make_client",
    "parse_retry_after",
    "send_with_retry",
]
