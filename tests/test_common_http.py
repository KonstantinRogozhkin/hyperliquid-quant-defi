"""``hl_quant.common.http``: opt-in, fail-closed retries of idempotent reads only.

The key safety property: ``POST /exchange`` (orders, cancels, transfers) and any POST off the
read-only allowlist are sent exactly once, whatever the response or connect error.
"""

from __future__ import annotations

import logging

import httpx
import pytest

from hl_quant.common import degradation as deg
from hl_quant.common.http import (
    READ_ONLY_POST_PATHS,
    RetryingHTTPTransport,
    RetryPolicy,
    RetryTransport,
    is_retryable_request,
    make_client,
    parse_retry_after,
)

FAKE_KEY = "ab" * 32


class _Recorder:
    """MockTransport handler that replays ``statuses`` (or raises ``exc``) and records every call."""

    def __init__(self, statuses: list[int] | None = None, *, exc: Exception | None = None, headers=None) -> None:
        self.statuses = list(statuses or [200])
        self.exc = exc
        self.headers = headers or {}
        self.calls: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.calls.append(request)
        if self.exc is not None:
            raise self.exc
        status = self.statuses.pop(0) if len(self.statuses) > 1 else self.statuses[0]
        return httpx.Response(status, json={"ok": status == 200}, headers=self.headers)


def _client(rec: _Recorder, *, retries: int = 3, **kw):
    sleeps: list[float] = []
    client = make_client(
        timeout=5.0, retries=retries, transport=httpx.MockTransport(rec), sleep=sleeps.append, rng=lambda: 0.0, **kw
    )
    return client, sleeps


# --------------------------------------------------------------------------- what is retried


@pytest.mark.parametrize("status", [429, 502, 503, 504])
def test_get_is_retried_on_transient_status_then_succeeds(status: int) -> None:
    rec = _Recorder([status, status, 200])
    client, sleeps = _client(rec)
    with client:
        resp = client.get("https://api.example.com/v1/ticker")
    assert resp.status_code == 200
    assert len(rec.calls) == 3
    assert sleeps == [0.5, 1.0]  # exponential backoff, jitter pinned to 0


def test_post_info_is_retried() -> None:
    rec = _Recorder([503, 200])
    client, _ = _client(rec)
    with client:
        resp = client.post("https://api.hyperliquid.xyz/info", json={"type": "meta"})
    assert resp.status_code == 200
    assert len(rec.calls) == 2
    assert rec.calls[1].content == rec.calls[0].content  # the same body is replayed


@pytest.mark.parametrize(
    "url",
    [
        "https://api.hyperliquid.xyz/exchange",
        "https://api.hyperliquid-testnet.xyz/exchange",
        "https://api.hyperliquid.xyz/exchange/",
    ],
)
@pytest.mark.parametrize("status", [429, 502, 503, 504])
def test_post_exchange_is_never_retried(url: str, status: int) -> None:
    rec = _Recorder([status, 200])
    client, sleeps = _client(rec, retries=5)
    with client:
        resp = client.post(url, json={"action": {"type": "order"}, "nonce": 1, "signature": {}})
    assert resp.status_code == status
    assert len(rec.calls) == 1
    assert sleeps == []


def test_post_exchange_connect_error_is_raised_after_one_attempt() -> None:
    rec = _Recorder(exc=httpx.ConnectError("refused"))
    client, sleeps = _client(rec, retries=5)
    with client, pytest.raises(httpx.ConnectError):
        client.post("https://api.hyperliquid-testnet.xyz/exchange", json={"action": {}})
    assert len(rec.calls) == 1
    assert sleeps == []


@pytest.mark.parametrize(
    "url",
    [
        "https://rpc.hyperliquid.xyz/evm",  # JSON-RPC: also carries eth_sendRawTransaction
        "https://api.example.com/",
        "https://api.example.com/v1/order",
        "https://api.example.com/info/extra",
        "https://api.example.com/infox",
    ],
)
def test_arbitrary_post_is_never_retried(url: str) -> None:
    rec = _Recorder([503, 200])
    client, sleeps = _client(rec)
    with client:
        resp = client.post(url, json={"x": 1})
    assert resp.status_code == 503
    assert len(rec.calls) == 1
    assert sleeps == []


@pytest.mark.parametrize("method", ["PUT", "PATCH", "DELETE"])
def test_non_idempotent_methods_are_never_retried(method: str) -> None:
    rec = _Recorder([503, 200])
    client, _ = _client(rec)
    with client:
        resp = client.request(method, "https://api.example.com/info")
    assert resp.status_code == 503
    assert len(rec.calls) == 1


def test_exchange_cannot_be_put_on_the_allowlist() -> None:
    with pytest.raises(ValueError, match="exchange"):
        make_client(retries=2, post_path_allowlist=["/info", "/exchange"])
    # Even a hand-built policy that lists /exchange is overridden by the never-retry suffix rule.
    policy = RetryPolicy(post_path_allowlist=frozenset({"/info", "/exchange"}))
    req = httpx.Request("POST", "https://api.hyperliquid.xyz/exchange", json={})
    assert not is_retryable_request(req, policy)
    assert READ_ONLY_POST_PATHS == frozenset({"/info"})


def test_custom_allowlist_is_honoured() -> None:
    rec = _Recorder([503, 200, 503])
    client, _ = _client(rec, post_path_allowlist=["v2/query"])
    with client:
        assert client.post("https://api.example.com/v2/query", json={}).status_code == 200
        assert client.post("https://api.example.com/info", json={}).status_code == 503  # replaced, not merged
    assert len(rec.calls) == 3


def test_retries_are_opt_in() -> None:
    rec = _Recorder([503, 200])
    client = make_client(timeout=5.0, transport=httpx.MockTransport(rec))
    with client:
        assert client.get("https://api.example.com/x").status_code == 503
    assert len(rec.calls) == 1
    assert not isinstance(client._transport, RetryTransport)


def test_non_retryable_status_is_returned_immediately() -> None:
    rec = _Recorder([500, 200])  # 500 is not in the retry set
    client, _ = _client(rec)
    with client:
        assert client.get("https://api.example.com/x").status_code == 500
    assert len(rec.calls) == 1


def test_exhausted_retries_return_the_last_response() -> None:
    rec = _Recorder([503])
    client, sleeps = _client(rec, retries=2)
    with client:
        assert client.get("https://api.example.com/x").status_code == 503
    assert len(rec.calls) == 3
    assert len(sleeps) == 2


def test_get_connect_error_is_retried_then_raised() -> None:
    rec = _Recorder(exc=httpx.ConnectError("refused"))
    client, sleeps = _client(rec, retries=2)
    with client, pytest.raises(httpx.ConnectError):
        client.get("https://api.example.com/x")
    assert len(rec.calls) == 3
    assert len(sleeps) == 2


def test_read_timeout_is_not_retried() -> None:
    rec = _Recorder(exc=httpx.ReadTimeout("slow"))
    client, _ = _client(rec)
    with client, pytest.raises(httpx.ReadTimeout):
        client.get("https://api.example.com/x")
    assert len(rec.calls) == 1


def test_streamed_body_is_not_replayed() -> None:
    rec = _Recorder([503, 200])
    client, _ = _client(rec)

    def gen():
        yield b'{"type": "meta"}'

    with client:
        assert client.post("https://api.hyperliquid.xyz/info", content=gen()).status_code == 503
    assert len(rec.calls) == 1


# --------------------------------------------------------------------------- Retry-After and backoff


def test_retry_after_is_honoured_within_the_cap() -> None:
    rec = _Recorder([429, 200], headers={"Retry-After": "3"})
    client, sleeps = _client(rec)
    with client:
        client.get("https://api.example.com/x")
    assert sleeps == [3.0]

    rec = _Recorder([429, 200], headers={"Retry-After": "999"})
    client, sleeps = _client(rec)
    with client:
        client.get("https://api.example.com/x")
    assert sleeps == [RetryPolicy().max_retry_after_s]


def test_parse_retry_after_formats() -> None:
    assert parse_retry_after(None) is None
    assert parse_retry_after("") is None
    assert parse_retry_after("2.5") == 2.5
    assert parse_retry_after("-4") == 0.0
    assert parse_retry_after("nan") is None
    assert parse_retry_after("garbage") is None
    assert parse_retry_after("Wed, 21 Oct 2015 07:28:00 GMT", now=lambda: 1445412470.0) == pytest.approx(10.0)


def test_backoff_is_exponential_capped_and_jittered() -> None:
    policy = RetryPolicy(backoff_s=1.0, max_backoff_s=4.0, jitter_ratio=0.5, max_retry_after_s=100.0)
    assert [policy.wait_s(n, None, lambda: 0.0) for n in range(4)] == [1.0, 2.0, 4.0, 4.0]
    assert policy.wait_s(1, None, lambda: 1.0) == 3.0  # 2.0 + 50% jitter
    assert policy.wait_s(0, 7.0, lambda: 0.0) == 7.0  # Retry-After wins over a shorter backoff


# --------------------------------------------------------------------------- client shape


def test_live_client_keeps_an_http_transport_and_explicit_limits() -> None:
    client = make_client(timeout=7.5, max_connections=8, retries=2, user_agent="hl-quant-test")
    try:
        # Scanners detect a live client with isinstance(client._transport, httpx.HTTPTransport).
        assert isinstance(client._transport, httpx.HTTPTransport)
        assert isinstance(client._transport, RetryingHTTPTransport)
        assert client.timeout == httpx.Timeout(7.5)
        assert client.headers["User-Agent"] == "hl-quant-test"
        pool = client._transport._pool
        assert pool._max_connections == 8
        assert pool._max_keepalive_connections == 8
    finally:
        client.close()


def test_plain_client_keeps_timeout_object_and_default_user_agent() -> None:
    timeout = httpx.Timeout(12.0, connect=5.0)
    with make_client(timeout=timeout) as client:
        assert client.timeout == timeout
        assert client.headers["User-Agent"].startswith("python-httpx/")
        assert type(client._transport) is httpx.HTTPTransport


def test_common_package_exports_are_lazy() -> None:
    import hl_quant.common as common

    assert common.make_client is make_client
    assert common.note_degraded is deg.note_degraded
    assert common.warn_degraded is deg.warn_degraded


# --------------------------------------------------------------------------- degradation registry


def test_note_degraded_counts_and_logs_redacted_summary(caplog: pytest.LogCaptureFixture) -> None:
    deg.reset_degradations()
    caplog.set_level(logging.DEBUG, logger="hl_quant.some_module")
    try:
        raise RuntimeError(f"upstream echoed key={FAKE_KEY}")
    except RuntimeError as exc:
        deg.note_degraded("hl_quant.some_module", "venue.fetch", exc)
        deg.note_degraded("hl_quant.some_module", "venue.fetch", exc)
    deg.warn_degraded("hl_quant.some_module", "other.op")
    assert deg.degradation_counts() == {("some_module", "venue.fetch"): 2, ("some_module", "other.op"): 1}
    texts = [r.getMessage() for r in caplog.records]
    assert any("degraded some_module.venue.fetch: RuntimeError" in t for t in texts)
    assert all(FAKE_KEY not in t for t in texts)
    assert all(r.exc_info is None for r in caplog.records)  # never a traceback
    assert [r.levelno for r in caplog.records] == [logging.DEBUG, logging.DEBUG, logging.WARNING]
    deg.reset_degradations()
    assert deg.degradation_counts() == {}
