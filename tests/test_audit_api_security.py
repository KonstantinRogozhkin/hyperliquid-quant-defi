"""Regression tests for API security, caching, sanitization, SIWE, and telemetry audit fixes."""

from __future__ import annotations

import json
from pathlib import Path
import threading
import time
from typing import Any
from unittest.mock import MagicMock

from eth_account import Account
from eth_account.messages import encode_defunct
from fastapi import HTTPException
from fastapi.testclient import TestClient
import httpx
import pandas as pd
import pytest

from hl_quant import cross_dex_scanner as cds
from hl_quant.api import app as api_app
from hl_quant.api.app import ARTIFACT_FILES, _enforce_same_origin, create_app
from hl_quant.api.live_account_service import LiveDeskService
from hl_quant.api.live_service_base import MarketNotFoundError
from hl_quant.api.overview_payload import OverviewBuilder
from hl_quant.api.sanitization import sanitize_json
from hl_quant.api.siwe_auth import AuthError, SiweAuthManager
from hl_quant.api.subroute_cache import SubrouteCache
from hl_quant.hl_strategy_updates import render_strategy_csv
from hl_quant.telemetry.core import _read_optional_jsonl_tail


def _write_json(path: Path, doc: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc), encoding="utf-8")


def _q(venue: str, coin: str, raw_symbol: str, mark_px: float, apr_pct: float) -> cds.DexMarketQuote:
    return cds.DexMarketQuote(
        dex=venue,
        coin=coin,
        raw_symbol=raw_symbol,
        mark_px=mark_px,
        oracle_px=mark_px,
        funding_rate_h=(apr_pct / 100.0) / 8760.0,
        funding_apr_pct=apr_pct,
        oi_usd=5_000_000.0,
        day_vol_usd=10_000_000.0,
        spread_bps=1.0,
        funding_interval_h=1.0,
        next_funding_ms=None,
        interval_verified=True,
    )


def _sign_siwe(wallet: Any, msg: str) -> str:
    sig = Account.sign_message(encode_defunct(text=msg), private_key=wallet.key).signature.hex()
    return sig if sig.startswith("0x") else f"0x{sig}"


def _build_siwe_message(nonce_payload: dict[str, Any], address: str, *, uri_line: str | None = None) -> str:
    lines = [
        f"{nonce_payload['domain']} wants you to sign in with your Ethereum account:",
        address,
        "",
        "Sign in.",
        "",
    ]
    if uri_line is not None:
        if uri_line:
            lines.append(uri_line)
    else:
        lines.append(f"URI: {nonce_payload['uri']}")
    lines.extend(
        [
            "Version: 1",
            f"Chain ID: {nonce_payload['chain_id']}",
            f"Nonce: {nonce_payload['nonce']}",
            f"Issued At: {nonce_payload['issued_at']}",
            f"Expiration Time: {nonce_payload['expiration_time']}",
        ]
    )
    return "\n".join(lines)


# --------------------------------------------------------------------------- 1. SubrouteCache epoch/limit DoS & RLock


def test_unknown_epochs_collapse_and_current_epoch_routes_to_primary_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_json(
        tmp_path / "deploy_epoch.json",
        {
            "epoch_id": "cur_ep",
            "build_sha": "abc123",
            "cutoff_ms": 1_796_000_000_000,
            "history": [
                {"epoch_id": "hist_1", "build_sha": "h1sha", "cutoff_ms": 1_795_000_000_000},
            ],
        },
    )

    analytics_calls: list[str | None] = []
    monkeypatch.setattr(
        api_app,
        "build_desk_analytics_payload",
        lambda _root, **kw: (analytics_calls.append(kw.get("epoch_id")) or {"epoch_id": kw.get("epoch_id")}),
    )
    gates_calls: list[str | None] = []
    monkeypatch.setattr(
        api_app,
        "build_gates_diagnostics_payload",
        lambda _root, **kw: (gates_calls.append(kw.get("epoch_id")) or {"epoch_id": kw.get("epoch_id")}),
    )

    from types import SimpleNamespace

    monkeypatch.setattr("hl_quant.api.context.time", SimpleNamespace(time=lambda: 1_796_000_100.0, monotonic=time.monotonic))
    client = TestClient(create_app(data_root=tmp_path, build_sha="abc123", warmup=False))

    # Flood with unknown epoch IDs -> only 1 canonical build for analytics and gates
    for i in range(40):
        r_an = client.get(f"/api/v1/analytics?window=since_deploy&epoch_id=rand-{i}")
        assert r_an.status_code == 200
        assert r_an.json()["epoch_id"] == "__unknown__"
        r_g = client.get(f"/api/v1/diagnostics/gates?window=24h&epoch_id=rand-{i}")
        assert r_g.status_code == 200
        assert r_g.json()["epoch_id"] == "__unknown__"

    assert analytics_calls == ["__unknown__"]
    assert gates_calls == ["__unknown__"]

    # Current epoch routes back to primary snapshot cache (epoch_id=None)
    r_cur = client.get("/api/v1/analytics?window=itd&epoch_id=cur_ep")
    assert r_cur.status_code == 200
    assert r_cur.json()["epoch_id"] is None

    # Historical epoch in deploy_epoch.json is kept distinct
    r_hist = client.get("/api/v1/analytics?window=since_deploy&epoch_id=hist_1")
    assert r_hist.status_code == 200
    assert r_hist.json()["epoch_id"] == "hist_1"


def test_activity_and_trades_cache_independent_of_limit_and_slice_accurately(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    activity_builds = 0
    monkeypatch.setattr(
        "hl_quant.hl_activity_log.build_activity_log_payload",
        lambda _root, **kw: _fake_activity(kw["limit"]),
    )

    def _fake_activity(limit: int) -> dict[str, Any]:
        nonlocal activity_builds
        activity_builds += 1
        events = [
            {
                "id": f"e{i}",
                "ts_ms": 1_796_000_000_000 - i,
                "level": "error" if i < 2 else "info",
                "category": "execution",
                "mode": "testnet",
                "title_en": f"ev {i}",
                "title_ru": f"ev {i}",
                "detail_en": "",
                "detail_ru": "",
            }
            for i in range(10)
        ][:limit]
        return {
            "generated_at_ms": 1_796_000_000_000,
            "limit": limit,
            "total_available": 10,
            "truncated": 10 > limit,
            "events": events,
            "counts": {"level": {}, "category": {}, "mode": {}},
            "sources": [],
            "circuit_breaker": None,
        }

    trades_builds = 0

    def _fake_trades(_root: Path, **kw: Any) -> dict[str, Any]:
        nonlocal trades_builds
        trades_builds += 1
        all_t = [{"trade_id": f"t{i}", "net_pnl_usd": float(i)} for i in range(8)]
        lim = int(kw["limit"])
        return {
            "window": kw["window"],
            "deploy_epoch": {"epoch_id": "cur", "epoch_found": True},
            "status": kw["status"],
            "strategy": kw["strategy"],
            "count": len(all_t[:lim]),
            "total_available": len(all_t),
            "duplicate_trade_ids_disambiguated": 0,
            "summary_by_strategy": {},
            "trades": all_t[:lim],
        }

    monkeypatch.setattr(api_app, "build_trades_payload", _fake_trades)

    client = TestClient(create_app(data_root=tmp_path, build_sha="limsha", warmup=False))

    a3 = client.get("/api/v1/activity?limit=3").json()
    a1 = client.get("/api/v1/activity?limit=1").json()
    assert activity_builds == 1
    assert len(a3["events"]) == 3 and a3["limit"] == 3 and a3["truncated"] is True
    assert a3["counts"]["level"] == {"error": 2, "info": 1}
    assert len(a1["events"]) == 1 and a1["limit"] == 1 and a1["counts"]["level"] == {"error": 1}

    t5 = client.get("/api/v1/trades?limit=5").json()
    t2 = client.get("/api/v1/trades?limit=2").json()
    assert trades_builds == 1
    assert t5["count"] == 5 and len(t5["trades"]) == 5 and t5["total_available"] == 8
    assert t2["count"] == 2 and len(t2["trades"]) == 2 and t2["total_available"] == 8


def test_subroute_cache_accepts_rlock_and_portfolios_live_hoists_base(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache = SubrouteCache(lock=threading.RLock(), sanitize=lambda x: x)
    out = cache.get_or_build(
        "outer",
        "fp1",
        lambda: cache.get_or_build("inner", "fp1", lambda: {"ok": True}),
    )
    assert out == {"ok": True}

    calls = {"compare": 0, "live": 0}
    monkeypatch.setattr(
        api_app,
        "build_desk_analytics_payload",
        lambda _root, **_kw: {"leaderboard": [], "curves": {}},
    )
    monkeypatch.setattr(
        "hl_quant.hl_portfolio_compare.build_portfolio_compare_payload",
        lambda _root, **_kw: (calls.__setitem__("compare", calls["compare"] + 1) or {"portfolios": []}),
    )
    monkeypatch.setattr(
        "hl_quant.hl_live_marks.build_live_overlay",
        lambda _root, base: (calls.__setitem__("live", calls["live"] + 1) or {"marks": {"live": False}, "base": base}),
    )
    client = TestClient(create_app(data_root=tmp_path, build_sha="pfsha", warmup=False))
    r = client.get("/api/v1/portfolios/live")
    assert r.status_code == 200
    assert calls["compare"] == 1 and calls["live"] == 1


def test_promoted_alphas_uses_subroute_cache_and_scanner_uses_parquet_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = 0
    monkeypatch.setattr(
        "hl_quant.hl_promoted_alpha_pool.build_promoted_alphas_view",
        lambda _root: (_ for _ in ()).throw(AssertionError("unexpected")) if calls > 99 else _inc(),
    )

    def _inc() -> dict[str, Any]:
        nonlocal calls
        calls += 1
        return {"alphas": [], "count": 0}

    client = TestClient(create_app(data_root=tmp_path, build_sha="alpha1", warmup=False))
    assert client.get("/api/v1/promoted-alphas").status_code == 200
    assert client.get("/api/v1/promoted-alphas").status_code == 200
    assert calls == 1

    pq_dir = tmp_path / "hl_frontier_history"
    pq_dir.mkdir(parents=True)
    pd.DataFrame([{"ts_ms": 1, "base_symbol": "BTC"}]).to_parquet(pq_dir / "hip3_history.parquet")
    used = {"cached": 0}
    monkeypatch.setattr(
        "hl_quant.hl_analytics_risk._read_parquet_cached",
        lambda p: (used.__setitem__("cached", used["cached"] + 1) or pd.DataFrame()),
    )
    from hl_quant.hl_scanner_pair_history import _hip3_history_frame

    _hip3_history_frame(tmp_path)
    assert used["cached"] == 1


# --------------------------------------------------------------------------- 2. Sanitization redaction gaps


def test_sanitization_redacts_secrets_in_address_fields_and_masks_error_keys(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("HL_EXPOSE_ACCOUNT_ADDRESS", raising=False)
    addr = "0x1234567890abcdef1234567890abcdef12345678"
    priv = "0x" + "a1" * 32
    payload = {
        "account_address": priv,
        "wallet_address": "sk-proj-1234567890abcdefghijklmnop",
        "user_address": addr,
        "circuit_breaker": {
            "reasons": [{"code": "X", "detail": f"bad wallet {addr} key=AIzaSyDummyKeyValue1234567890abcdef"}],
        },
        "reconciliation": {
            "breaches": [f"mismatch for {addr} with Bearer tok_secret_value_12345"],
        },
        "message": f"UW_API_KEY=supersecret123 hlro_deadbeefcafebabe.sig123 addr={addr}",
        "summary": f"summary for {addr}",
        "hint": f"check {addr}",
        "status_reason": f"halted {addr}",
        "fallback_reason": f"fallback {addr}",
        "last_fallback_reason": f"last {addr}",
    }
    clean = sanitize_json(payload)
    assert clean["account_address"] == "0x[REDACTED_KEY]"
    assert clean["wallet_address"] == "sk-[REDACTED]"
    assert clean["user_address"] == "0x1234...5678"
    detail = clean["circuit_breaker"]["reasons"][0]["detail"]
    assert addr not in detail and "0x1234...5678" in detail and "AIzaSy" not in detail
    breach = clean["reconciliation"]["breaches"][0]
    assert addr not in breach and "tok_secret_value_12345" not in breach
    assert "supersecret123" not in clean["message"] and "hlro_deadbeef" not in clean["message"]
    for key in ("summary", "hint", "status_reason", "fallback_reason", "last_fallback_reason"):
        assert addr not in clean[key]
        assert "0x1234...5678" in clean[key]


# --------------------------------------------------------------------------- 3. _enforce_same_origin CSRF / 500


def test_enforce_same_origin_handles_invalid_origin_scheme_cors_and_sec_fetch_site() -> None:
    def _req(headers: dict[str, str], scheme: str = "https") -> Any:
        r = MagicMock()
        r.headers = {k.lower(): v for k, v in headers.items()}
        r.url.scheme = scheme
        r.url.netloc = "desk.example.com"
        return r

    # Malformed Origin -> 403 instead of ValueError / 500
    with pytest.raises(HTTPException) as exc_bad:
        _enforce_same_origin(_req({"Origin": "http://[invalid"}), "desk.example.com", set())
    assert exc_bad.value.status_code == 403

    # CORS allowlist must NOT bypass same-origin CSRF check for auth POSTs
    with pytest.raises(HTTPException) as exc_cors:
        _enforce_same_origin(
            _req({"Origin": "https://other.example.com"}),
            "desk.example.com",
            {"https://other.example.com"},
        )
    assert exc_cors.value.status_code == 403

    # Scheme mismatch rejected (http Origin on https request)
    with pytest.raises(HTTPException) as exc_scheme:
        _enforce_same_origin(
            _req({"Origin": "http://desk.example.com", "X-Forwarded-Proto": "https"}),
            "desk.example.com",
            set(),
        )
    assert exc_scheme.value.status_code == 403

    # Sec-Fetch-Site: cross-site rejected when Origin is absent
    with pytest.raises(HTTPException) as exc_sfs:
        _enforce_same_origin(_req({"Sec-Fetch-Site": "cross-site"}), "desk.example.com", set())
    assert exc_sfs.value.status_code == 403

    # Matching scheme + host passes
    _enforce_same_origin(
        _req({"Origin": "https://desk.example.com", "X-Forwarded-Proto": "https"}),
        "desk.example.com",
        set(),
    )


# --------------------------------------------------------------------------- 4. Live Arb & Account fixes


def test_live_arb_depth_book_cache_ignores_clip_usd_and_protects_meta_keys(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    book_calls = 0

    def _book(*_a: Any, **_kw: Any) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
        nonlocal book_calls
        book_calls += 1
        return ([(99.9, 1000.0)], [(100.1, 1000.0)])

    monkeypatch.setattr(cds, "fetch_hyperliquid_quotes", lambda _c: {"BTC": _q("hyperliquid", "BTC", "BTC", 100.0, 20.0)})
    monkeypatch.setattr("hl_quant.cex_perp_public.fetch_binance_live_quotes", lambda _c: {"BTC": _q("binance", "BTC", "BTCUSDT", 100.0, 5.0)})
    monkeypatch.setattr(cds, "fetch_dex_l2_book", _book)
    monkeypatch.setattr("hl_quant.cex_perp_public.fetch_cex_l2_book", _book)

    svc = LiveDeskService(http_client=httpx.Client(transport=httpx.MockTransport(lambda _r: httpx.Response(200, json={}))))
    now_m = time.monotonic()
    svc._cache_put("arb_spreads:hl", {"kept": True}, now_m)
    svc._cache_put("perp_meta:mainnet", {"kept": True}, now_m)
    # Fill general cache past 128 non-protected keys -> protected keys survive
    for i in range(140):
        svc._cache_put(f"arb_history:COIN{i}:binance:1", {"i": i}, now_m + i)
    assert "arb_spreads:hl" in svc._cache
    assert "perp_meta:mainnet" in svc._cache

    r1 = svc.get_live_arb_depth("BTC", "binance", clip_usd=5_000.0, short_hl=True)
    r2 = svc.get_live_arb_depth("BTC", "binance", clip_usd=17_500.0, short_hl=False)
    assert book_calls == 2  # 1 HL leg + 1 Binance leg, NOT refetched for different clip_usd / short_hl
    assert r1["clip_usd"] == 5_000.0 and r2["clip_usd"] == 17_500.0
    assert any(c["clip_usd"] == 17_500.0 for c in r2["clips"])
    assert "arb_depth:BTC:binance:5000.0:1" not in svc._cache


def test_live_arb_error_mapping_and_live_account_rate_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HL_LIVE_FANOUT_RATE_LIMIT_PER_MIN", "1")
    monkeypatch.setenv("HL_AUTH_SECRET", "audit-sec-secret-32-bytes-minimum!")
    mgr = SiweAuthManager(secret="audit-sec-secret-32-bytes-minimum!")
    wallet = Account.create()
    ch = mgr.issue_nonce(domain="localhost", uri="http://localhost")
    msg = _build_siwe_message(ch, wallet.address)
    claims, token, _ = mgr.verify_siwe_and_mint_session(
        address=wallet.address, message=msg, signature=_sign_siwe(wallet, msg), expected_domain="localhost"
    )
    _api_claims, raw_ro = mgr.mint_api_token(claims)

    svc = MagicMock()
    svc.get_live_account.return_value = {"address": wallet.address}
    svc.get_live_arb_depth.side_effect = [
        MarketNotFoundError("Market XYZ not found on hyperliquid and binance"),
        json.JSONDecodeError("Expecting value", "bad-secret-body", 0),
    ]

    app = create_app(data_root=tmp_path, auth_manager=mgr, live_service=svc, warmup=False)
    client = TestClient(app)

    # First /live/account succeeds, second hits rate limit 429
    hdrs = {"Authorization": f"Bearer {raw_ro}"}
    assert client.get("/api/v1/live/account", headers=hdrs).status_code == 200
    assert client.get("/api/v1/live/account", headers=hdrs).status_code == 429

    # Test MarketNotFoundError -> 404 vs JSONDecodeError (subclass of ValueError!) -> 502 generic
    monkeypatch.setenv("HL_LIVE_FANOUT_RATE_LIMIT_PER_MIN", "100")
    r_404 = client.get("/api/v1/live/arb-depth?coin=XYZ&venue=binance")
    assert r_404.status_code == 404
    r_502 = client.get("/api/v1/live/arb-depth?coin=XYZ&venue=binance")
    assert r_502.status_code == 502
    assert "bad-secret-body" not in r_502.text


def test_live_arb_cross_venue_includes_leg_a_mark_and_apr() -> None:
    svc = LiveDeskService(http_client=httpx.Client(transport=httpx.MockTransport(lambda _r: httpx.Response(200, json={}))))
    row = svc._build_arb_row(
        coin="ETH",
        q_a=_q("okx", "ETH", "ETH-USDT-SWAP", 3000.0, 25.0),
        q_b=_q("bybit", "ETH", "ETHUSDT", 3001.0, 5.0),
        leg_a_venue="okx",
        leg_a_label="OKX",
        leg_a_type="CEX",
        leg_b_venue="bybit",
        leg_b_label="Bybit",
        leg_b_type="CEX",
        venue_key="okx:bybit",
        venue_label="OKX ↔ Bybit",
        venue_type="CEX×CEX",
        rt_cost_bps=15.0,
    )
    assert row["leg_a_mark_px"] == 3000.0
    assert row["leg_a_apr_pct"] == 25.0
    # Backward compatibility preserved
    assert row["hl_mark_px"] == 3000.0
    assert row["hl_apr_pct"] == 25.0


# --------------------------------------------------------------------------- 5. Metrics auth "on"


def test_metrics_require_auth_accepts_on(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HL_METRICS_BEARER_TOKEN", raising=False)
    monkeypatch.setenv("HL_REQUIRE_METRICS_AUTH", "on")
    client = TestClient(create_app(data_root=tmp_path, warmup=False))
    assert client.get("/metrics").status_code == 403


# --------------------------------------------------------------------------- 6. SIWE URI validation & JTI


def test_siwe_uri_validation_and_api_token_exposes_jti(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    mgr = SiweAuthManager(secret="siwe-uri-audit-secret-32-bytes!!")
    wallet = Account.create()

    for bad_uri in ("", "URI: ftp://hl.example.com", "URI: https:///no-host", "URI: https://evil.example.com"):
        ch = mgr.issue_nonce(domain="hl.example.com", uri="https://hl.example.com")
        msg = _build_siwe_message(ch, wallet.address, uri_line=bad_uri)
        with pytest.raises(AuthError):
            mgr.verify_siwe_and_mint_session(
                address=wallet.address,
                message=msg,
                signature=_sign_siwe(wallet, msg),
                expected_domain="hl.example.com",
            )

    monkeypatch.setenv("HL_AUTH_SECRET", "siwe-uri-audit-secret-32-bytes!!")
    app = create_app(data_root=tmp_path, auth_manager=mgr, warmup=False)
    client = TestClient(app, base_url="https://hl.example.com")
    hdrs = {"Host": "hl.example.com", "X-Forwarded-Proto": "https", "Origin": "https://hl.example.com"}
    ch_ok = client.get("/api/v1/auth/nonce", headers=hdrs).json()
    msg_ok = _build_siwe_message(ch_ok, wallet.address)
    assert (
        client.post(
            "/api/v1/auth/verify",
            headers=hdrs,
            json={"address": wallet.address, "message": msg_ok, "signature": _sign_siwe(wallet, msg_ok)},
        ).status_code
        == 200
    )
    minted = client.post("/api/v1/auth/api-token", headers=hdrs, json={"ttl_days": 7}).json()
    assert isinstance(minted.get("jti"), str) and len(minted["jti"]) >= 8


# --------------------------------------------------------------------------- 7. Freshness & reliability edge cases


def test_ai_council_tick_in_artifact_files() -> None:
    assert ARTIFACT_FILES["ai_council_tick"] == "hl_ai_council/last_run.json"


def test_telemetry_jsonl_tail_skips_corrupt_lines(tmp_path: Path) -> None:
    p = tmp_path / "events.jsonl"
    p.write_text(
        "\n".join(
            [
                json.dumps({"n": 1}),
                "{corrupt json line",
                "",
                json.dumps({"n": 2}),
                "not-json",
                json.dumps({"n": 3}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    rows = _read_optional_jsonl_tail(p, limit=10)
    assert [r["n"] for r in rows] == [1, 2, 3]


def test_overview_bg_refresh_resets_flag_when_thread_start_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    builder = OverviewBuilder(
        api=api_app,
        data_root=tmp_path,
        build_payload={},
        freshness=MagicMock(),
        cache_lock=threading.Lock(),
        health=lambda: ({}, []),
    )

    def _boom(self: threading.Thread) -> None:
        raise RuntimeError("can't start new thread")

    monkeypatch.setattr(threading.Thread, "start", _boom)
    with pytest.raises(RuntimeError):
        builder.trigger_bg_refresh('W/"test"')
    assert builder._bg_refreshing is False


def test_render_strategy_csv_sanitizes_formulas_and_non_finite(tmp_path: Path) -> None:
    analytics = {
        "curves": {
            "autopilot": {
                "dates": ["=cmd|' /C calc'!A0", "2026-12-23"],
                "gross_shares": [float("nan"), 1.05],
                "net_shares": [float("inf"), 0.98],
            }
        }
    }
    csv_text = render_strategy_csv(tmp_path, "autopilot", analytics=analytics)
    assert csv_text is not None
    assert "'=cmd" in csv_text
    assert "nan" not in csv_text.lower()
    assert "inf" not in csv_text.lower()
    assert "2026-12-23,1.05,0.98,5.0,-2.0,paper" in csv_text
