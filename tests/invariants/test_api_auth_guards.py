"""Every credential-guarded FastAPI route rejects anonymous / cross-origin callers.

Pins the authorization surface independently of how ``create_app()`` is structured (closure or
``APIRouter`` modules): each guarded route returns ``401``/``403`` without credentials, every
registered route is explicitly classified as guarded or public (a new route must be classified
here), credential-gated flags (``force``) on the public fan-out routes are ignored for anonymous
callers, the per-IP fan-out rate limit holds, and the SIWE ``/live/account`` IDOR check still
returns ``403`` for a foreign address.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from eth_account import Account
from eth_account.messages import encode_defunct
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient
import pytest

from hl_quant.api.app import create_app
from hl_quant.live_desk import SiweAuthManager

FOREIGN_ORIGIN = {"origin": "https://evil.example.test"}

# (method, path) -> how the route is guarded.
GUARDED_ROUTES: dict[tuple[str, str], str] = {
    ("GET", "/metrics"): "metrics bearer (HL_METRICS_BEARER_TOKEN / HL_REQUIRE_METRICS_AUTH)",
    ("GET", "/api/v1/metrics"): "metrics bearer (HL_METRICS_BEARER_TOKEN / HL_REQUIRE_METRICS_AUTH)",
    ("GET", "/api/v1/live/account"): "SIWE session cookie or read-only bearer + can_access_address",
    ("POST", "/api/v1/auth/api-token"): "SIWE session cookie + same-origin",
    ("GET", "/api/v1/auth/api-token/current"): "SIWE session cookie",
    ("GET", "/api/v1/auth/api-token/verify"): "read-only bearer",
    ("POST", "/api/v1/auth/verify"): "same-origin (CSRF) + SIWE signature",
    ("POST", "/api/v1/auth/logout"): "same-origin (CSRF)",
}

# Intentionally unauthenticated read-only routes (SECURITY.md "Accepted risks" #1).
PUBLIC_ROUTES: frozenset[tuple[str, str]] = frozenset(
    {
        ("GET", "/healthz"),
        ("GET", "/api/v1/healthz"),
        ("GET", "/build-info.json"),
        ("GET", "/api/v1/build-info.json"),
        ("GET", "/api/v1/overview"),
        ("GET", "/api/v1/v2/architecture"),
        ("GET", "/api/v1/metamodel/positions"),
        ("GET", "/api/v1/hip3/persistence"),
        ("GET", "/api/v1/spot-perp"),
        ("GET", "/api/v1/autopilot"),
        ("GET", "/api/v1/portfolios"),
        ("GET", "/api/v1/portfolios/live"),
        ("GET", "/api/v1/portfolios/{portfolio_id}"),
        ("GET", "/api/v1/analytics"),
        ("GET", "/api/v1/payback"),
        ("GET", "/api/v1/events/latest"),
        ("GET", "/api/v1/attribution"),
        ("GET", "/api/v1/scheduler/status"),
        ("GET", "/api/v1/trades/{trade_id:path}/timeline"),
        ("GET", "/api/v1/positions/spread-history"),
        ("GET", "/api/v1/scanner/pair-history"),
        ("GET", "/api/v1/trades"),
        ("GET", "/api/v1/diagnostics/gates"),
        ("GET", "/api/v1/autopilot/attribution"),
        ("GET", "/api/v1/diagnostics/doctor"),
        ("GET", "/api/v1/live/reconciliation-bridge"),
        ("GET", "/api/v1/mm/diagnostics"),
        ("GET", "/api/v1/risk/stress"),
        ("GET", "/api/v1/strategies/{strategy_id}"),
        ("GET", "/api/v1/strategies/{strategy_id}/export.csv"),
        ("GET", "/api/v1/updates"),
        ("GET", "/api/v1/activity"),
        ("GET", "/api/v1/auth/nonce"),
        ("GET", "/api/v1/auth/session"),
        # Public market fan-out: ``force`` is honoured only for authenticated callers (see below).
        ("GET", "/api/v1/live/arb-spreads"),
        ("GET", "/api/v1/live/arb-depth"),
        ("GET", "/api/v1/live/arb-history"),
        ("GET", "/api/v1/promoted-alphas"),
        ("GET", "/api/v1/nmr-hedge"),
        ("GET", "/api/v1/allora/status"),
    }
)


class _RecordingLiveService:
    """Offline stand-in for ``LiveDeskService`` that records the kwargs each call received."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, tuple[Any, ...], dict[str, Any]]] = []

    def get_live_account(self, address: str, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(("account", (address,), kwargs))
        return {"address": address}

    def get_live_arb_spreads(self, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(("spreads", (), kwargs))
        return {"rows": []}

    def get_live_arb_depth(self, coin: str, venue: str, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(("depth", (coin, venue), kwargs))
        return {"coin": coin}

    def get_live_arb_history(self, coin: str, venue: str, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(("history", (coin, venue), kwargs))
        return {"coin": coin}


@pytest.fixture()
def guarded_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in (
        "HL_METRICS_BEARER_TOKEN",
        "HL_REQUIRE_METRICS_AUTH",
        "HL_ADMIN_WALLETS",
        "HL_CORS_ORIGINS",
        "HL_ENABLE_API_DOCS",
        "HL_LIVE_FANOUT_RATE_LIMIT_PER_MIN",
    ):
        monkeypatch.delenv(key, raising=False)


def _client(tmp_path: Path, live: _RecordingLiveService | None = None) -> TestClient:
    app = create_app(
        data_root=tmp_path,
        build_sha="authguard",
        warmup=False,
        auth_manager=SiweAuthManager(secret="auth-guard-test-secret"),
        live_service=live or _RecordingLiveService(),
    )
    return TestClient(app)


def _sign_in(client: TestClient, acct: Any) -> None:
    n = client.get("/api/v1/auth/nonce").json()
    msg = "\n".join(
        [
            f"{n['domain']} wants you to sign in with your Ethereum account:",
            acct.address,
            "",
            "Sign in to Hyperliquid Quant DeFi Live Desk (read-only).",
            "",
            f"URI: {n['uri']}",
            "Version: 1",
            f"Chain ID: {n['chain_id']}",
            f"Nonce: {n['nonce']}",
            f"Issued At: {n['issued_at']}",
            f"Expiration Time: {n['expiration_time']}",
        ]
    )
    sig = acct.sign_message(encode_defunct(text=msg)).signature.hex()
    res = client.post(
        "/api/v1/auth/verify",
        json={"address": acct.address, "message": msg, "signature": sig},
        headers={"origin": "http://testserver"},
    )
    assert res.status_code == 200, res.text


def test_every_route_is_classified_as_guarded_or_public(tmp_path: Path, guarded_env: None) -> None:
    app = _client(tmp_path).app
    registered = {
        (method, route.path)
        for route in app.routes  # type: ignore[attr-defined]
        if isinstance(route, APIRoute)
        for method in route.methods
    }
    assert not (set(GUARDED_ROUTES) & PUBLIC_ROUTES)
    unclassified = registered - set(GUARDED_ROUTES) - PUBLIC_ROUTES
    assert not unclassified, f"Classify new routes as guarded or public: {sorted(unclassified)}"
    stale = (set(GUARDED_ROUTES) | PUBLIC_ROUTES) - registered
    assert not stale, f"Classified routes no longer registered: {sorted(stale)}"


@pytest.mark.parametrize("path", ["/metrics", "/api/v1/metrics"])
def test_metrics_routes_require_bearer_when_configured(
    tmp_path: Path, guarded_env: None, monkeypatch: pytest.MonkeyPatch, path: str
) -> None:
    client = _client(tmp_path)
    monkeypatch.setenv("HL_METRICS_BEARER_TOKEN", "guard-metrics-token")
    for headers in ({}, {"authorization": "Bearer wrong-token"}, {"authorization": "Basic guard-metrics-token"}):
        res = client.get(path, headers=headers)
        assert res.status_code == 401, (path, headers)
        assert res.headers.get("www-authenticate") == "Bearer"
        assert res.headers.get("cache-control") == "no-store"
    assert client.get(path, headers={"authorization": "Bearer guard-metrics-token"}).status_code == 200

    monkeypatch.delenv("HL_METRICS_BEARER_TOKEN")
    monkeypatch.setenv("HL_REQUIRE_METRICS_AUTH", "true")
    res = client.get(path)
    assert res.status_code == 403
    assert res.headers.get("cache-control") == "no-store"


@pytest.mark.parametrize(
    ("method", "path", "kwargs", "expected"),
    [
        ("GET", "/api/v1/live/account", {}, 401),
        ("GET", "/api/v1/live/account", {"headers": {"authorization": "Bearer hlro_forged.token"}}, 401),
        ("POST", "/api/v1/auth/api-token", {"json": {"ttl_days": 7}}, 401),
        ("POST", "/api/v1/auth/api-token", {"json": {"ttl_days": 7}, "headers": FOREIGN_ORIGIN}, 403),
        ("GET", "/api/v1/auth/api-token/current", {}, 401),
        ("GET", "/api/v1/auth/api-token/verify", {}, 401),
        ("GET", "/api/v1/auth/api-token/verify", {"headers": {"authorization": "Bearer hlro_forged.token"}}, 401),
        (
            "POST",
            "/api/v1/auth/verify",
            {"json": {"address": "0x" + "1" * 40, "message": "m", "signature": "0x00"}, "headers": FOREIGN_ORIGIN},
            403,
        ),
        ("POST", "/api/v1/auth/logout", {"headers": FOREIGN_ORIGIN}, 403),
    ],
)
def test_guarded_routes_reject_missing_credentials(
    tmp_path: Path, guarded_env: None, method: str, path: str, kwargs: dict[str, Any], expected: int
) -> None:
    assert (method, path) in GUARDED_ROUTES
    live = _RecordingLiveService()
    res = _client(tmp_path, live).request(method, path, **kwargs)
    assert res.status_code == expected, res.text
    assert res.headers.get("cache-control") == "no-store"
    assert "set-cookie" not in res.headers
    assert live.calls == []


def test_live_account_enforces_session_and_idor(tmp_path: Path, guarded_env: None) -> None:
    live = _RecordingLiveService()
    client = _client(tmp_path, live)
    acct = Account.create()
    other = Account.create()
    _sign_in(client, acct)

    assert client.get("/api/v1/live/account").status_code == 200
    assert live.calls[-1][1][0].lower() == acct.address.lower()
    n_calls = len(live.calls)
    res = client.get("/api/v1/live/account", params={"address": other.address})
    assert res.status_code == 403
    assert len(live.calls) == n_calls

    assert client.post("/api/v1/auth/logout", headers={"origin": "http://testserver"}).status_code == 200
    client.cookies.clear()
    assert client.get("/api/v1/live/account").status_code == 401


def test_fanout_force_flag_requires_credentials_and_rate_limit_holds(
    tmp_path: Path, guarded_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    live = _RecordingLiveService()
    client = _client(tmp_path, live)
    assert client.get("/api/v1/live/arb-spreads", params={"force": "true"}).status_code == 200
    depth_params = {"coin": "BTC", "venue": "binance", "force": "true"}
    assert client.get("/api/v1/live/arb-depth", params=depth_params).status_code == 200
    assert (
        client.get("/api/v1/live/arb-history", params={"coin": "BTC", "venue": "binance", "force": "true"}).status_code
        == 200
    )
    kinds = [c[0] for c in live.calls]
    assert kinds == ["spreads", "depth", "history"]
    assert live.calls[0][2]["force"] is False
    assert "force" not in live.calls[1][2]
    assert "force" not in live.calls[2][2]

    _sign_in(client, Account.create())
    assert client.get("/api/v1/live/arb-spreads", params={"force": "true"}).status_code == 200
    assert live.calls[-1][2]["force"] is True

    monkeypatch.setenv("HL_LIVE_FANOUT_RATE_LIMIT_PER_MIN", "1")
    limited = _client(tmp_path, _RecordingLiveService())
    assert limited.get("/api/v1/live/arb-spreads").status_code == 200
    res = limited.get("/api/v1/live/arb-spreads")
    assert res.status_code == 429
    assert res.headers.get("retry-after") == "60"
