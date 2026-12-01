"""Tests for stateless read-only API tokens minted after SIWE authentication."""

from __future__ import annotations

from pathlib import Path
import time

from eth_account import Account
from eth_account.messages import encode_defunct
from fastapi.testclient import TestClient

from hl_quant.api.app import create_app
from hl_quant.live_desk import API_TOKEN_PREFIX, API_TOKEN_SCOPE, SiweAuthManager


def _sign_siwe(client: TestClient, acct: Account, *, host: str = "testserver") -> None:
    nonce_res = client.get("/api/v1/auth/nonce", headers={"host": host})
    assert nonce_res.status_code == 200
    n = nonce_res.json()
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
    ver = client.post(
        "/api/v1/auth/verify",
        json={"address": acct.address, "message": msg, "signature": sig},
        headers={"host": host, "origin": f"http://{host}"},
    )
    assert ver.status_code == 200


def test_api_token_mint_verify_csrf_idor_and_admin_lock(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("HL_AUTH_SECRET", "test-secret-for-ro-api-tokens-0123456789")
    acct = Account.create()
    other_acct = Account.create()

    app = create_app(data_root=tmp_path)
    client = TestClient(app)

    # 1. Unauthenticated mint is rejected with 401
    unauth = client.post(
        "/api/v1/auth/api-token",
        json={"ttl_days": 30},
        headers={"host": "testserver", "origin": "http://testserver"},
    )
    assert unauth.status_code == 401

    # 2. Sign in via SIWE
    _sign_siwe(client, acct)

    # 3. Cross-origin mint is blocked by CSRF check (403)
    csrf_bad = client.post(
        "/api/v1/auth/api-token",
        json={"ttl_days": 30},
        headers={"host": "testserver", "origin": "https://evil.example"},
    )
    assert csrf_bad.status_code == 403

    # 4. Same-origin mint succeeds with clamped TTL & no-store
    minted = client.post(
        "/api/v1/auth/api-token",
        json={"ttl_days": 365},
        headers={"host": "testserver", "origin": "http://testserver"},
    )
    assert minted.status_code == 200
    assert minted.headers.get("cache-control") == "no-store"
    body = minted.json()
    raw_tok = body["token"]
    assert raw_tok.startswith(API_TOKEN_PREFIX)
    assert body["scope"] == API_TOKEN_SCOPE
    assert body["address"] == acct.address
    assert body["ttl_days"] == 90

    # 5. Verify endpoint accepts valid bearer token
    ver_res = client.get(
        "/api/v1/auth/api-token/verify",
        headers={"Authorization": f"Bearer {raw_tok}"},
    )
    assert ver_res.status_code == 200
    assert ver_res.headers.get("cache-control") == "no-store"
    assert ver_res.json()["valid"] is True
    assert ver_res.json()["address"] == acct.address

    # 6. Tampered or missing bearer token is rejected (401)
    assert client.get("/api/v1/auth/api-token/verify").status_code == 401
    assert (
        client.get(
            "/api/v1/auth/api-token/verify",
            headers={"Authorization": f"Bearer {raw_tok}x"},
        ).status_code
        == 401
    )

    # 7. Bearer token cannot be used to mint another token (cookie-only minting)
    bearer_only_client = TestClient(app)
    assert (
        bearer_only_client.post(
            "/api/v1/auth/api-token",
            json={"ttl_days": 7},
            headers={
                "host": "testserver",
                "origin": "http://testserver",
                "Authorization": f"Bearer {raw_tok}",
            },
        ).status_code
        == 401
    )

    # 8. Bearer token works on /api/v1/live/account and enforces IDOR (403 on other address)
    idor_res = bearer_only_client.get(
        f"/api/v1/live/account?address={other_acct.address}",
        headers={"Authorization": f"Bearer {raw_tok}"},
    )
    assert idor_res.status_code == 403

    # 9. HL_ADMIN_WALLETS allowlist is enforced on token verification too
    monkeypatch.setenv("HL_ADMIN_WALLETS", other_acct.address)
    assert (
        bearer_only_client.get(
            "/api/v1/auth/api-token/verify",
            headers={"Authorization": f"Bearer {raw_tok}"},
        ).status_code
        == 401
    )


def test_api_token_domain_separation_and_expiry(monkeypatch) -> None:
    monkeypatch.delenv("HL_ADMIN_WALLETS", raising=False)
    mgr = SiweAuthManager(secret="domain-sep-secret")
    now = time.time()
    # Session cookie token cannot be verified as API token and vice versa
    from hl_quant.live_desk import SessionClaims

    sc = SessionClaims(
        address="0x1111111111111111111111111111111111111111",
        issued_at_s=int(now),
        expires_at_s=int(now) + 3600,
        is_admin=False,
        admin_lock_enabled=False,
    )
    sess_tok = mgr._encode_token(sc)
    assert mgr.verify_api_token(sess_tok, now_s=now) is None
    assert mgr.verify_api_token(f"{API_TOKEN_PREFIX}{sess_tok}", now_s=now) is None

    _, api_tok = mgr.mint_api_token(sc, ttl_days=1, now_s=now)
    assert mgr.verify_session_token(api_tok, now_s=now) is None
    assert mgr.verify_api_token(api_tok, now_s=now + 60) is not None
    assert mgr.verify_api_token(api_tok, now_s=now + 86_400 + 5) is None
