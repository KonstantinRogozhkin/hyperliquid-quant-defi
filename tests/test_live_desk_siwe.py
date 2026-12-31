from __future__ import annotations

import json
from pathlib import Path
import threading
import time
from typing import Any

from eth_account import Account
from eth_account.messages import encode_defunct
from fastapi.testclient import TestClient
import httpx
import pytest

from hl_quant import cross_dex_scanner as cds
from hl_quant.api.app import create_app
from hl_quant.live_desk import HLP_VAULT_ADDRESS, LiveDeskService, SiweAuthManager


def _build_siwe_msg(nonce_payload: dict[str, Any], address: str) -> str:
    return "\n".join(
        [
            f"{nonce_payload['domain']} wants you to sign in with your Ethereum account:",
            address,
            "",
            "Sign in to Hyperliquid Quant DeFi Live Desk (read-only portfolio session, zero gas).",
            "",
            f"URI: {nonce_payload['uri']}",
            "Version: 1",
            f"Chain ID: {nonce_payload['chain_id']}",
            f"Nonce: {nonce_payload['nonce']}",
            f"Issued At: {nonce_payload['issued_at']}",
            f"Expiration Time: {nonce_payload['expiration_time']}",
        ]
    )


def _sign_siwe(acct: Any, msg: str) -> str:
    signed = Account.sign_message(encode_defunct(text=msg), private_key=acct.key)
    sig_hex = signed.signature.hex()
    return sig_hex if sig_hex.startswith("0x") else f"0x{sig_hex}"


def _mock_hl_transport(call_counter: dict[str, int], *, unified: bool = True) -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        req_type = body.get("type")
        call_counter[req_type] = call_counter.get(req_type, 0) + 1

        if req_type == "clearinghouseState":
            return httpx.Response(
                200,
                json={
                    "marginSummary": {
                        "accountValue": "10000.0",
                        "totalMarginUsed": "2500.0",
                        "totalNtlPos": "15000.0",
                    },
                    "crossMaintenanceMarginUsed": "750.0",
                    "withdrawable": "0.0" if unified else "7500.0",
                    "assetPositions": [
                        {
                            "position": {
                                "coin": "ETH",
                                "szi": "-2.5",
                                "entryPx": "3000.0",
                                "positionValue": "7625.0",
                                "marginUsed": "1525.0",
                                "unrealizedPnl": "-125.0",
                                "returnOnEquity": "-0.082",
                                "liquidationPx": "6500.0",
                                "leverage": {"type": "cross", "value": 5},
                                "cumFunding": {"allTime": "-42.5", "sinceOpen": "-18.25"},
                            }
                        }
                    ],
                },
            )
        if req_type == "spotClearinghouseState":
            return httpx.Response(
                200,
                json={
                    "balances": [
                        {"coin": "USDC", "total": "10000.0" if unified else "500.0", "hold": "2500.0" if unified else "0.0"},
                        {"coin": "HYPE", "total": "100.0", "hold": "0.0"},
                    ]
                },
            )
        if req_type == "userAbstraction":
            return httpx.Response(200, json="unifiedAccount" if unified else "default")
        if req_type == "metaAndAssetCtxs":
            return httpx.Response(
                200,
                json=[
                    {"universe": [{"name": "ETH"}, {"name": "BTC"}]},
                    [
                        {"markPx": "3050.0", "oraclePx": "3048.5", "funding": "0.00005", "dayNtlVlm": "50000000", "openInterest": "20000"},
                        {"markPx": "95000.0", "oraclePx": "94990.0", "funding": "0.00002", "dayNtlVlm": "90000000", "openInterest": "5000"},
                    ],
                ],
            )
        if req_type == "spotMetaAndAssetCtxs":
            return httpx.Response(
                200,
                json=[
                    {
                        "tokens": [{"index": 0, "name": "USDC"}, {"index": 1, "name": "HYPE"}],
                        "universe": [{"tokens": [1, 0], "name": "@107"}],
                    },
                    # As on the exchange: ``ctxs`` also carries a delisted pair, so the lists are not index-aligned.
                    [
                        {"coin": "@3", "midPx": "0.001", "markPx": "0.001"},
                        {"coin": "@107", "midPx": "25.0", "markPx": "25.0"},
                    ],
                ],
            )
        if req_type == "perpDexs":
            return httpx.Response(200, json=[None])
        if req_type == "frontendOpenOrders":
            return httpx.Response(
                200,
                json=[
                    {
                        "oid": 987654,
                        "coin": "ETH",
                        "side": "B",
                        "limitPx": "2980.0",
                        "sz": "0.5",
                        "origSz": "1.0",
                        "tif": "Alo",
                        "orderType": "Limit",
                        "reduceOnly": True,
                        "isTrigger": False,
                        "timestamp": 1_795_800_000_000,
                    }
                ],
            )
        if req_type == "userFills":
            return httpx.Response(
                200,
                json=[
                    {
                        "tid": 111222,
                        "oid": 987650,
                        "coin": "ETH",
                        "dir": "Open Short",
                        "side": "A",
                        "px": "3000.0",
                        "sz": "2.5",
                        "fee": "1.125",
                        "feeToken": "USDC",
                        "closedPnl": "0.0",
                        "crossed": False,
                        "time": 1_795_799_000_000,
                    }
                ],
            )
        if req_type == "userVaultEquities":
            return httpx.Response(
                200,
                json=[{"vaultAddress": HLP_VAULT_ADDRESS, "equity": "1200.0", "lockedUntilTimestamp": 1_795_900_000_000}],
            )
        if req_type == "subAccounts":
            return httpx.Response(
                200,
                json=[
                    {
                        "name": "MM Sub",
                        "subAccountUser": "0x1111111111111111111111111111111111111111",
                        "clearinghouseState": {"marginSummary": {"accountValue": "450.0"}},
                    }
                ],
            )
        return httpx.Response(200, json={})

    return httpx.MockTransport(handler)


def test_siwe_nonce_replay_protection_and_self_wallet_scope(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("HL_ADMIN_WALLETS", raising=False)
    monkeypatch.delenv("HL_TESTNET_ACCOUNT_ADDRESS", raising=False)
    monkeypatch.setenv("HL_AUTH_SECRET", "unit-test-hmac-secret-32-bytes-ok")

    wallet_a = Account.create()
    wallet_b = Account.create()
    calls: dict[str, int] = {}
    mock_http = httpx.Client(transport=_mock_hl_transport(calls, unified=True))
    auth_mgr = SiweAuthManager(secret="unit-test-hmac-secret-32-bytes-ok")
    live_svc = LiveDeskService(http_client=mock_http)

    app = create_app(data_root=tmp_path, auth_manager=auth_mgr, live_service=live_svc)
    client = TestClient(app, base_url="https://hl-quant.example.com")

    # Unauthenticated /live/account returns 401; /auth/session returns 200 authenticated=False
    assert client.get("/api/v1/live/account").status_code == 401
    s0 = client.get("/api/v1/auth/session").json()
    assert s0["authenticated"] is False

    # Issue nonce behind simulated HTTPS proxy
    headers = {"X-Forwarded-Proto": "https", "Host": "hl-quant.example.com"}
    nonce_res = client.get("/api/v1/auth/nonce?chain_id=42161", headers=headers)
    assert nonce_res.status_code == 200
    nonce_body = nonce_res.json()
    assert nonce_body["domain"] == "hl-quant.example.com"
    assert nonce_body["uri"] == "https://hl-quant.example.com"

    msg = _build_siwe_msg(nonce_body, wallet_a.address)
    sig = _sign_siwe(wallet_a, msg)

    # Cross-origin Origin header must be blocked (CSRF guard)
    bad_origin = client.post(
        "/api/v1/auth/verify",
        headers={**headers, "Origin": "https://evil.example.org"},
        json={"address": wallet_a.address, "message": msg, "signature": sig},
    )
    assert bad_origin.status_code == 403

    # Valid SIWE verify sets Secure + HttpOnly + SameSite=strict session cookie
    ver_res = client.post(
        "/api/v1/auth/verify",
        headers={**headers, "Origin": "https://hl-quant.example.com"},
        json={"address": wallet_a.address, "message": msg, "signature": sig},
    )
    assert ver_res.status_code == 200
    set_cookie = ver_res.headers.get("set-cookie", "").lower()
    assert "httponly" in set_cookie
    assert "secure" in set_cookie
    assert "samesite=strict" in set_cookie
    ver_body = ver_res.json()
    assert ver_body["authenticated"] is True
    assert ver_body["address"].lower() == wallet_a.address.lower()
    assert ver_body["is_admin"] is False

    # Replaying the exact same nonce a second time must fail with 401
    replay = client.post(
        "/api/v1/auth/verify",
        headers=headers,
        json={"address": wallet_a.address, "message": msg, "signature": sig},
    )
    assert replay.status_code == 401

    # Self-wallet mode allows reading own wallet, blocks reading wallet_b
    forbidden_other = client.get(f"/api/v1/live/account?address={wallet_b.address}", headers=headers)
    assert forbidden_other.status_code == 403

    own_res = client.get("/api/v1/live/account?network=mainnet", headers=headers)
    assert own_res.status_code == 200
    acct_data = own_res.json()
    assert acct_data["cache_hit"] is False
    assert acct_data["is_unified_account"] is True
    # Unified account: $10,000 USDC spot total + 100 HYPE * $25 ($2,500) + $1,200 HLP = $13,700 (no double-count!)
    assert acct_data["summary"]["perp_equity_usd"] == pytest.approx(12500.0)
    assert acct_data["summary"]["vaults_equity_usd"] == pytest.approx(1200.0)
    assert acct_data["summary"]["total_net_worth_usd"] == pytest.approx(13700.0)
    assert acct_data["summary"]["free_margin_usd"] == pytest.approx(7500.0)
    assert len(acct_data["positions"]) == 1
    assert acct_data["positions"][0]["coin"] == "ETH"
    assert acct_data["positions"][0]["side"] == "SHORT"
    assert acct_data["positions"][0]["cum_funding_since_open_usd"] == pytest.approx(18.25)
    assert len(acct_data["open_orders"]) == 1
    assert acct_data["open_orders"][0]["is_alo"] is True
    assert acct_data["open_orders"][0]["reduce_only"] is True
    assert acct_data["vaults"][0]["is_hlp"] is True
    assert acct_data["recent_fills"][0]["is_maker"] is True

    # Immediate second request hits the 4s TTL cache with zero extra Hyperliquid RPCs
    prev_ch_calls = calls["clearinghouseState"]
    cached_res = client.get("/api/v1/live/account?network=mainnet", headers=headers)
    assert cached_res.status_code == 200
    assert cached_res.json()["cache_hit"] is True
    assert calls["clearinghouseState"] == prev_ch_calls

    # Logout invalidates cookie
    out_res = client.post("/api/v1/auth/logout", headers=headers)
    assert out_res.status_code == 200
    assert client.get("/api/v1/live/account", headers=headers).status_code == 401


def test_siwe_admin_allowlist_and_desk_account_discovery(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    admin_wallet = Account.create()
    stranger_wallet = Account.create()
    watch_wallet = Account.create()
    desk_testnet_wallet = Account.create()

    (tmp_path / "hl_testnet_attribution").mkdir(parents=True)
    (tmp_path / "hl_testnet_attribution" / "attribution.json").write_text(
        json.dumps({"account_address": desk_testnet_wallet.address, "equity_usd": 943.12}),
        encoding="utf-8",
    )

    monkeypatch.delenv("HL_TESTNET_ACCOUNT_ADDRESS", raising=False)
    monkeypatch.setenv("HL_ADMIN_WALLETS", admin_wallet.address)
    monkeypatch.setenv("HL_MAINNET_WATCH_ADDRESSES", watch_wallet.address)
    monkeypatch.setenv("HL_AUTH_SECRET", "admin-secret-key-for-testing-1234")

    calls: dict[str, int] = {}
    mock_http = httpx.Client(transport=_mock_hl_transport(calls, unified=False))
    app = create_app(
        data_root=tmp_path,
        auth_manager=SiweAuthManager(secret="admin-secret-key-for-testing-1234"),
        live_service=LiveDeskService(http_client=mock_http),
    )
    client = TestClient(app)

    # Stranger wallet is rejected with 403 when HL_ADMIN_WALLETS is set
    n1 = client.get("/api/v1/auth/nonce").json()
    m1 = _build_siwe_msg(n1, stranger_wallet.address)
    r_denied = client.post(
        "/api/v1/auth/verify",
        json={"address": stranger_wallet.address, "message": m1, "signature": _sign_siwe(stranger_wallet, m1)},
    )
    assert r_denied.status_code == 403

    # Admin wallet succeeds and discovers Watch + Desk Testnet accounts
    n2 = client.get("/api/v1/auth/nonce").json()
    m2 = _build_siwe_msg(n2, admin_wallet.address)
    r_ok = client.post(
        "/api/v1/auth/verify",
        json={"address": admin_wallet.address, "message": m2, "signature": _sign_siwe(admin_wallet, m2)},
    )
    assert r_ok.status_code == 200
    body = r_ok.json()
    assert body["is_admin"] is True
    listed_addrs = {a["address"].lower() for a in body["available_accounts"]}
    assert admin_wallet.address.lower() in listed_addrs
    assert watch_wallet.address.lower() in listed_addrs
    assert desk_testnet_wallet.address.lower() in listed_addrs

    # Admin can inspect the desk Testnet account (Standard mode accounting check)
    r_tn = client.get(f"/api/v1/live/account?network=testnet&address={desk_testnet_wallet.address}")
    assert r_tn.status_code == 200
    tn_data = r_tn.json()
    assert tn_data["is_unified_account"] is False
    # Standard account: $10,000 perp + ($500 USDC + $2,500 HYPE) spot + $1,200 HLP = $14,200
    assert tn_data["summary"]["total_net_worth_usd"] == pytest.approx(14200.0)

    # Dynamic revocation: changing HL_ADMIN_WALLETS immediately invalidates the active session
    monkeypatch.setenv("HL_ADMIN_WALLETS", stranger_wallet.address)
    assert client.get("/api/v1/auth/session").json()["authenticated"] is False
    assert client.get("/api/v1/live/account").status_code == 401


def test_live_arb_spreads_ranking_collision_guard_and_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    hl_map = {
        "ETH": cds.DexMarketQuote("hyperliquid", "ETH", "ETH", 3003.0, 0.00010, 87.6, 80_000_000.0, 120_000_000.0, 0.8),
        "SOL": cds.DexMarketQuote("hyperliquid", "SOL", "SOL", 199.5, -0.00005, -43.8, 40_000_000.0, 50_000_000.0, 1.0),
        "FAKE": cds.DexMarketQuote("hyperliquid", "FAKE", "FAKE", 10.0, 0.0005, 438.0, 5_000_000.0, 2_000_000.0, 2.0),
    }
    binance_map = {
        "ETH": cds.DexMarketQuote("binance", "ETH", "ETHUSDT", 3000.0, 0.00001, 8.76, 200_000_000.0, 300_000_000.0, 0.4),
        # > 5% price discrepancy must be rejected as symbol collision
        "FAKE": cds.DexMarketQuote("binance", "FAKE", "FAKEUSDT", 0.02, 0.00001, 8.76, 10_000_000.0, 5_000_000.0, 1.0),
    }
    lighter_map = {
        "SOL": cds.DexMarketQuote("lighter", "SOL", "SOL", 200.0, 0.00008, 70.08, 15_000_000.0, 12_000_000.0, 0.9),
    }

    fetch_calls = {"n": 0}

    def fake_hl(_c: Any) -> dict[str, cds.DexMarketQuote]:
        fetch_calls["n"] += 1
        return hl_map

    monkeypatch.setattr(cds, "fetch_hyperliquid_quotes", fake_hl)
    monkeypatch.setattr("hl_quant.cex_perp_public.fetch_binance_live_quotes", lambda _c: binance_map)
    monkeypatch.setattr("hl_quant.cex_perp_public.fetch_bybit_live_quotes", lambda _c: {})
    monkeypatch.setattr("hl_quant.cex_perp_public.fetch_okx_live_quotes", lambda _c, **_kw: {})
    monkeypatch.setattr(cds, "fetch_lighter_quotes", lambda _c: lighter_map)
    monkeypatch.setattr(cds, "fetch_extended_quotes", lambda _c: {})
    monkeypatch.setattr(cds, "fetch_dydx_quotes", lambda _c: {})
    monkeypatch.setattr(cds, "fetch_paradex_quotes", lambda _c: {})

    svc = LiveDeskService(http_client=httpx.Client(transport=httpx.MockTransport(lambda _r: httpx.Response(200, json={}))))
    app = create_app(data_root=tmp_path, live_service=svc)
    client = TestClient(app)

    r1 = client.get("/api/v1/live/arb-spreads?limit=20")
    assert r1.status_code == 200
    b1 = r1.json()
    assert b1["cache_hit"] is False
    coins = [row["coin"] for row in b1["rows"]]
    assert "FAKE" not in coins
    assert coins == ["SOL", "ETH"]  # SOL spread |-43.8 - 70.08| = 113.88% > ETH |87.6 - 8.76| = 78.84%
    assert b1["rows"][0]["direction"] == "Long HL / Short Lighter"
    assert b1["rows"][1]["direction"] == "Short HL / Long Binance"
    assert b1["rows"][1]["favorable_basis_bps"] == pytest.approx(10.0, abs=0.1)

    # Second call hits 4s TTL cache
    r2 = client.get("/api/v1/live/arb-spreads?limit=20")
    assert r2.status_code == 200
    assert r2.json()["cache_hit"] is True
    assert fetch_calls["n"] == 1


def test_review_fixes_port_origin_degraded_feeds_token_fees_and_stalled_venue(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.delenv("HL_ADMIN_WALLETS", raising=False)
    monkeypatch.delenv("HL_TESTNET_ACCOUNT_ADDRESS", raising=False)
    monkeypatch.setenv("HL_AUTH_SECRET", "review-regression-secret-123456")

    wallet = Account.create()
    spot_should_fail = {"fail": True}
    vaults_should_fail = {"fail": True}

    def custom_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        req_type = body.get("type")
        if req_type == "clearinghouseState":
            return httpx.Response(
                200,
                json={
                    "marginSummary": {"accountValue": "5000.0", "totalMarginUsed": "0.0", "totalNtlPos": "0.0"},
                    "withdrawable": "5000.0",
                    "assetPositions": [],
                },
            )
        if req_type == "spotClearinghouseState":
            if spot_should_fail["fail"]:
                return httpx.Response(503, text="upstream unavailable")
            return httpx.Response(200, json={"balances": [{"coin": "USDC", "total": "200.0", "hold": "0.0"}]})
        if req_type == "userVaultEquities":
            if vaults_should_fail["fail"]:
                return httpx.Response(502, text="bad gateway")
            return httpx.Response(200, json=[])
        if req_type == "spotMetaAndAssetCtxs":
            return httpx.Response(
                200,
                json=[
                    {
                        "tokens": [{"index": 0, "name": "USDC"}, {"index": 1, "name": "HYPE"}],
                        "universe": [{"tokens": [1, 0], "name": "@107"}],
                    },
                    [{"coin": "@3", "midPx": "0.001"}, {"coin": "@107", "midPx": "25.0"}],
                ],
            )
        if req_type == "userFills":
            return httpx.Response(
                200,
                json=[
                    {
                        "tid": 1,
                        "oid": 10,
                        "coin": "@1",
                        "dir": "Buy",
                        "side": "B",
                        "px": "25.0",
                        "sz": "10.0",
                        "fee": "0.5",
                        "feeToken": "HYPE",
                        "closedPnl": "0.0",
                        "crossed": True,
                        "time": 1_795_800_000_000,
                    },
                    {
                        "tid": 2,
                        "oid": 11,
                        "coin": "@99",
                        "dir": "Buy",
                        "side": "B",
                        "px": "1.2",
                        "sz": "5.0",
                        "fee": "0.25",
                        "feeToken": "UNPRICED",
                        "closedPnl": "0.0",
                        "crossed": True,
                        "time": 1_795_799_000_000,
                    },
                ],
            )
        return httpx.Response(200, json=[])

    svc = LiveDeskService(http_client=httpx.Client(transport=httpx.MockTransport(custom_handler)), arb_deadline_s=0.2)
    app = create_app(
        data_root=tmp_path,
        auth_manager=SiweAuthManager(secret="review-regression-secret-123456"),
        live_service=svc,
    )
    client = TestClient(app, base_url="http://localhost:8080")

    # 1. Local Docker Nginx forwards Host: localhost + X-Forwarded-Host: localhost:8080 + Origin: http://localhost:8080
    proxy_headers = {
        "Host": "localhost",
        "X-Forwarded-Host": "localhost:8080",
        "Origin": "http://localhost:8080",
    }
    n_res = client.get("/api/v1/auth/nonce", headers=proxy_headers)
    assert n_res.status_code == 200
    n_body = n_res.json()
    assert n_body["domain"] == "localhost:8080"
    msg = _build_siwe_msg(n_body, wallet.address)
    v_res = client.post(
        "/api/v1/auth/verify",
        headers=proxy_headers,
        json={"address": wallet.address, "message": msg, "signature": _sign_siwe(wallet, msg)},
    )
    assert v_res.status_code == 200

    # 2. Failed equity-critical spotClearinghouseState returns 502 instead of fabricating empty spot balance
    r_spot_err = client.get("/api/v1/live/account", headers=proxy_headers)
    assert r_spot_err.status_code == 502

    # 3. Failed vaults marks degraded_sections=["vaults"], sets vaults/total_net_worth_usd to None, and skips cache
    spot_should_fail["fail"] = False
    r_deg = client.get("/api/v1/live/account", headers=proxy_headers)
    assert r_deg.status_code == 200
    deg_body = r_deg.json()
    assert "vaults" in deg_body["degraded_sections"]
    assert deg_body["summary"]["vaults_equity_usd"] is None
    assert deg_body["summary"]["total_net_worth_usd"] is None

    # 4. Token-denominated fill fees convert HYPE -> USD ($12.50) and keep unpriced tokens as fee_usd=None + fee_raw
    fills_by_tid = {f["tid"]: f for f in deg_body["recent_fills"]}
    assert fills_by_tid[1]["fee_usd"] == pytest.approx(12.5)
    assert fills_by_tid[2]["fee_usd"] is None
    assert fills_by_tid[2]["fee_raw"] == pytest.approx(0.25)

    # Next call immediately recovers once vaults succeed (proving degraded snapshot was not cached)
    vaults_should_fail["fail"] = False
    r_recovered = client.get("/api/v1/live/account", headers=proxy_headers)
    assert r_recovered.status_code == 200
    assert r_recovered.json()["degraded_sections"] == []
    assert r_recovered.json()["summary"]["total_net_worth_usd"] == pytest.approx(5200.0)

    # 5. Stalled OKX venue is bounded by arb_deadline_s and deduplicated across polls
    release_stall = threading.Event()
    okx_starts = {"count": 0}

    def stalled_okx(_c: Any, **_kw: Any) -> dict[str, cds.DexMarketQuote]:
        okx_starts["count"] += 1
        release_stall.wait(timeout=30.0)
        return {}

    hl_fast = {"BTC": cds.DexMarketQuote("hyperliquid", "BTC", "BTC", 95000.0, 0.0001, 87.6, 50_000_000.0, 80_000_000.0, 0.5)}
    bin_fast = {"BTC": cds.DexMarketQuote("binance", "BTC", "BTCUSDT", 94990.0, 0.00001, 8.76, 100_000_000.0, 200_000_000.0, 0.3)}
    monkeypatch.setattr(cds, "fetch_hyperliquid_quotes", lambda _c: hl_fast)
    monkeypatch.setattr("hl_quant.cex_perp_public.fetch_binance_live_quotes", lambda _c: bin_fast)
    monkeypatch.setattr("hl_quant.cex_perp_public.fetch_bybit_live_quotes", lambda _c: {})
    monkeypatch.setattr("hl_quant.cex_perp_public.fetch_okx_live_quotes", stalled_okx)
    monkeypatch.setattr(cds, "fetch_lighter_quotes", lambda _c: {})
    monkeypatch.setattr(cds, "fetch_extended_quotes", lambda _c: {})
    monkeypatch.setattr(cds, "fetch_dydx_quotes", lambda _c: {})
    monkeypatch.setattr(cds, "fetch_paradex_quotes", lambda _c: {})

    try:
        t0 = time.monotonic()
        sp1 = client.get("/api/v1/live/arb-spreads?force=true").json()
        elapsed = time.monotonic() - t0
        assert elapsed < 10.0  # the 0.2 s deadline, not the 30 s stall
        assert sp1["venues_failed"].get("okx") == "TimeoutError"
        assert sp1["rows"][0]["coin"] == "BTC"

        # Force-bypassing cache while OKX is still stalled reuses the existing in-flight task (no pile-up)
        svc._cache.clear()
        sp2 = client.get("/api/v1/live/arb-spreads?force=true").json()
        assert sp2["venues_failed"].get("okx") == "TimeoutError"
        assert okx_starts["count"] == 1
    finally:
        release_stall.set()


def test_live_arb_upgrades_risk_flags_stale_cache_cross_venue_and_depth(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    hl_map = {
        "RISKY": cds.DexMarketQuote(
            "hyperliquid",
            "RISKY",
            "RISKY",
            100.0,
            0.0002,
            175.2,
            10_000_000.0,
            200_000.0,
            20.0,
            oracle_px=99.0,  # +101 bps oracle decoupling
            funding_interval_h=1.0,
        ),
        "ZERO": cds.DexMarketQuote("hyperliquid", "ZERO", "ZERO", 10.0, 0.0001, 87.6, 5_000_000.0, 2_000_000.0, 1.0),
        "NOMISS": cds.DexMarketQuote("hyperliquid", "NOMISS", "NOMISS", 50.0, 0.0001, 87.6, 5_000_000.0, 2_000_000.0, 1.0),
    }
    binance_map = {
        "RISKY": cds.DexMarketQuote(
            "binance",
            "RISKY",
            "RISKYUSDT",
            100.4,  # -39.84 bps adverse basis when short HL
            0.00001,
            8.76,
            20_000_000.0,
            300_000.0,
            16.0,
            funding_interval_h=8.0,
        ),
        # day_vol_usd == 0.0 with vol_missing=False must be filtered out when min_day_vol_usd > 0
        "ZERO": cds.DexMarketQuote("binance", "ZERO", "ZEROUSDT", 10.0, 0.0, 0.0, 0.0, 1_000_000.0, 1.0, vol_missing=False),
        # day_vol_usd == 0.0 with vol_missing=True must pass volume filter
        "NOMISS": cds.DexMarketQuote("binance", "NOMISS", "NOMISSUSDT", 50.0, 0.0, 0.0, 0.0, 1_000_000.0, 1.0, vol_missing=True),
    }
    bybit_map = {
        "NOMISS": cds.DexMarketQuote("bybit", "NOMISS", "NOMISSUSDT", 50.0, -0.0001, -87.6, 8_000_000.0, 4_000_000.0, 1.0, funding_interval_h=8.0),
    }

    bin_fail = {"fail": False}

    def fetch_bin(_c: Any) -> dict[str, cds.DexMarketQuote]:
        if bin_fail["fail"]:
            raise RuntimeError("boom")
        return binance_map

    monkeypatch.setattr(cds, "fetch_hyperliquid_quotes", lambda _c: hl_map)
    monkeypatch.setattr("hl_quant.cex_perp_public.fetch_binance_live_quotes", fetch_bin)
    monkeypatch.setattr("hl_quant.cex_perp_public.fetch_bybit_live_quotes", lambda _c: bybit_map)
    monkeypatch.setattr("hl_quant.cex_perp_public.fetch_okx_live_quotes", lambda _c, **_kw: {})
    monkeypatch.setattr(cds, "fetch_lighter_quotes", lambda _c: {})
    monkeypatch.setattr(cds, "fetch_extended_quotes", lambda _c: {})
    monkeypatch.setattr(cds, "fetch_dydx_quotes", lambda _c: {})
    monkeypatch.setattr(cds, "fetch_paradex_quotes", lambda _c: {})

    svc = LiveDeskService(http_client=httpx.Client(transport=httpx.MockTransport(lambda _r: httpx.Response(200, json={}))))
    app = create_app(data_root=tmp_path, live_service=svc)
    client = TestClient(app)

    r1 = client.get("/api/v1/live/arb-spreads?min_day_vol_usd=250000&limit=500")
    assert r1.status_code == 200
    b1 = r1.json()
    coins = [row["coin"] for row in b1["rows"]]
    assert "ZERO" not in coins
    assert "NOMISS" in coins
    risky = next(row for row in b1["rows"] if row["coin"] == "RISKY")
    assert set(risky["risk_flags"]) == {"ADVERSE_BASIS", "ORACLE_DECOUPLING", "LOW_OI", "INTERVAL_MISMATCH", "WIDE_BBO"}
    assert risky["quality_score"] == 0
    assert risky["quality_grade"] == "D"
    assert risky["streak_ticks"] == 1
    assert risky["leg_a_venue"] == "hyperliquid"
    assert risky["leg_b_venue"] == "binance"

    # A failed binance is served from its last read: one fresh leg is no new observation of the pair.
    bin_fail["fail"] = True
    svc._cache.clear()
    r2 = client.get("/api/v1/live/arb-spreads?min_day_vol_usd=250000&force=true")
    assert r2.status_code == 200
    b2 = r2.json()
    assert "binance" in b2["venues_stale"]
    assert "binance" not in b2["venues_failed"]
    risky2 = next(row for row in b2["rows"] if row["coin"] == "RISKY")
    assert risky2["streak_ticks"] == 1

    # include_cross_venue=true returns binance:bybit pair
    r_cross = client.get("/api/v1/live/arb-spreads?min_day_vol_usd=250000&include_cross_venue=true")
    assert r_cross.status_code == 200
    assert any(row["venue"] == "binance:bybit" for row in r_cross.json()["rows"])

    # Depth endpoint validation & clip evaluation
    assert client.get("/api/v1/live/arb-depth?coin=BAD!COIN&venue=binance").status_code == 422
    assert client.get("/api/v1/live/arb-depth?coin=RISKY&venue=unknown").status_code == 422

    monkeypatch.setattr(cds, "fetch_dex_l2_book", lambda _c, _d, _s: ([(100.0, 1000.0)], [(100.02, 1000.0)]))
    monkeypatch.setattr("hl_quant.cex_perp_public.fetch_cex_l2_book", lambda _c, _v, _s, **_kw: ([(100.38, 1000.0)], [(100.40, 1000.0)]))

    r_depth = client.get("/api/v1/live/arb-depth?coin=RISKY&venue=binance&clip_usd=10000&short_hl=true")
    assert r_depth.status_code == 200
    bd = r_depth.json()
    assert [c["clip_usd"] for c in bd["clips"]] == [5000.0, 10000.0, 25000.0, 50000.0]
    assert all(c["full_fill_ok"] is True for c in bd["clips"])
    assert bd["taker_rt_bps"] == 15.0
