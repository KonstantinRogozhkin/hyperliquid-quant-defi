"""Regression tests for API contract, validation, caching, SLA freshness, and security fixes.

Covers:
- M1: Cache-Control: no-store middleware on every response (200/401/403/404/422/500/openapi),
  WWW-Authenticate: Bearer on /api/v1/auth/api-token/verify 401,
  NaN/Inf rejection on clip_usd/min_day_vol_usd/min_oi_usd,
  window allowlist + epoch_id regex validation + pre-cache normalization/clamping.
- L2: chain_id >= 1 validation on /api/v1/auth/nonce; 422 on invalid window/epoch_id/limit<=0.
- H9: /api/v1/analytics?window=24h|7d calls & caches build_desk_analytics_payload(window=...) per window.
- H12 & M6: v2 SLA registration (xs_meta_combiner, unified_portfolio_shadow, shadow_runner_eval,
  carry_risk_monitor) and ARTIFACT_TO_JOB_NAME disabled mapping for all 5 testnet artifacts and
  optional v2 jobs.
- H13: /api/v1/strategies/mm_as and /api/v1/strategies/mm_as/export.csv resolve to mm_paper_queue (200).
- M2: _audit_record preserves surveillance_meta via sanitize_json.
- L1: schemas.py models accept px_long/px_short and new MmDiagnosticsResponse / ReconciliationBridgeResponse fields.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import time
from typing import Any

from fastapi.testclient import TestClient
import pytest

from hl_quant.api import app as api_app_mod
from hl_quant.api import context as api_context_mod
from hl_quant.api.app import (
    ARTIFACT_FILES,
    ARTIFACT_SLA_MINUTES,
    ARTIFACT_TO_JOB_NAME,
    _audit_record,
    collect_artifact_freshness,
    create_app,
)
from hl_quant.api.schemas import (
    MmDiagnosticsResponse,
    ReconciliationBridgeResponse,
    TradeTimelineSnapshotModel,
)


class _DummyLiveDesk:
    def get_live_arb_spreads(self, **kwargs: Any) -> dict[str, Any]:
        return {"ok": True, "kwargs": kwargs, "rows": []}

    def get_live_arb_depth(self, coin: str, venue: str, **kwargs: Any) -> dict[str, Any]:
        return {"coin": coin, "venue": venue, "kwargs": kwargs, "clips": []}


# --------------------------------------------------------------------------- M1: Cache-Control & WWW-Authenticate


def test_cache_control_no_store_on_all_error_codes_and_openapi(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("HL_ENABLE_API_DOCS", "true")
    app = create_app(data_root=tmp_path, build_sha="secsha", warmup=False)

    @app.get("/_test_boom")
    def _boom() -> dict[str, Any]:
        raise RuntimeError("synthetic failure")

    client = TestClient(app, raise_server_exceptions=False)

    # 401 unauthorized (verify token without header) + WWW-Authenticate: Bearer
    r_401 = client.get("/api/v1/auth/api-token/verify")
    assert r_401.status_code == 401
    assert r_401.headers.get("cache-control") == "no-store"
    assert r_401.headers.get("www-authenticate") == "Bearer"

    # 403 forbidden (cross-origin auth POST)
    r_403 = client.post(
        "/api/v1/auth/logout",
        headers={"host": "desk.example.com", "origin": "https://evil.example.net"},
    )
    assert r_403.status_code == 403
    assert r_403.headers.get("cache-control") == "no-store"

    # 404 not found (both unmatched path and unknown strategy)
    r_404_path = client.get("/api/v1/does-not-exist")
    assert r_404_path.status_code == 404
    assert r_404_path.headers.get("cache-control") == "no-store"

    r_404_strat = client.get("/api/v1/strategies/no_such_strategy")
    assert r_404_strat.status_code == 404
    assert r_404_strat.headers.get("cache-control") == "no-store"

    # 422 validation error
    r_422 = client.get("/api/v1/auth/nonce?chain_id=-1")
    assert r_422.status_code == 422
    assert r_422.headers.get("cache-control") == "no-store"

    # 500 internal server error
    r_500 = client.get("/_test_boom")
    assert r_500.status_code == 500
    assert r_500.headers.get("cache-control") == "no-store"

    # OpenAPI schema response
    r_openapi = client.get("/api/openapi.json")
    assert r_openapi.status_code == 200
    assert r_openapi.headers.get("cache-control") == "no-store"


# --------------------------------------------------------------------------- M1 & L2: Input validation


@pytest.mark.parametrize("bad_val", ["nan", "NaN", "inf", "-inf", "Infinity", "-Infinity"])
def test_live_arb_endpoints_reject_non_finite_floats_with_422(tmp_path: Path, bad_val: str) -> None:
    app = create_app(data_root=tmp_path, live_service=_DummyLiveDesk(), warmup=False)  # type: ignore[arg-type]
    client = TestClient(app)

    r_vol = client.get(f"/api/v1/live/arb-spreads?min_day_vol_usd={bad_val}")
    assert r_vol.status_code == 422
    assert r_vol.headers.get("cache-control") == "no-store"

    r_oi = client.get(f"/api/v1/live/arb-spreads?min_oi_usd={bad_val}")
    assert r_oi.status_code == 422

    r_clip = client.get(f"/api/v1/live/arb-depth?coin=BTC&venue=bybit&clip_usd={bad_val}")
    assert r_clip.status_code == 422


@pytest.mark.parametrize("bad_chain", [0, -1, -999])
def test_auth_nonce_rejects_non_positive_chain_id_with_422(tmp_path: Path, bad_chain: int) -> None:
    app = create_app(data_root=tmp_path, warmup=False)
    client = TestClient(app)

    r = client.get(f"/api/v1/auth/nonce?chain_id={bad_chain}")
    assert r.status_code == 422
    assert r.headers.get("cache-control") == "no-store"

    r_ok = client.get("/api/v1/auth/nonce?chain_id=999")
    assert r_ok.status_code == 200
    assert r_ok.json()["chain_id"] == 999


@pytest.mark.parametrize(
    "path",
    [
        "/api/v1/analytics",
        "/api/v1/trades",
        "/api/v1/diagnostics/doctor",
        "/api/v1/diagnostics/gates",
        "/api/v1/autopilot/attribution",
        "/api/v1/live/reconciliation-bridge",
    ],
)
def test_window_and_epoch_id_validated_before_cache_on_all_windowed_routes(tmp_path: Path, path: str) -> None:
    app = create_app(data_root=tmp_path, warmup=False)
    client = TestClient(app)

    # Invalid window -> 422
    r_win = client.get(f"{path}?window=invalid_win")
    assert r_win.status_code == 422
    assert r_win.headers.get("cache-control") == "no-store"

    # Path traversal and disallowed characters in epoch_id -> 422
    for bad_ep in ("../../etc/passwd", "../secret", "ep/1", "ep 1", "a" * 65, "..", "foo..bar"):
        r_ep = client.get(path, params={"window": "itd", "epoch_id": bad_ep})
        assert r_ep.status_code == 422, f"{path} accepted bad epoch_id={bad_ep!r}"
        assert r_ep.headers.get("cache-control") == "no-store"


def test_limit_validation_and_pre_cache_canonicalization_prevent_cache_eviction(tmp_path: Path, monkeypatch) -> None:
    trades_calls: list[dict[str, Any]] = []
    gates_calls: list[dict[str, Any]] = []

    def _fake_trades(_root: Path, **kwargs: Any) -> dict[str, Any]:
        trades_calls.append(kwargs)
        return {
            "window": kwargs["window"],
            "status": kwargs["status"],
            "strategy": kwargs["strategy"],
            "count": 0,
            "total_available": 0,
            "trades": [],
        }

    def _fake_gates(_root: Path, **kwargs: Any) -> dict[str, Any]:
        gates_calls.append(kwargs)
        return {"window": kwargs["window"], "limit": kwargs["limit"], "total_rejections": 0}

    monkeypatch.setattr(api_app_mod, "build_trades_payload", _fake_trades)
    monkeypatch.setattr(api_app_mod, "build_gates_diagnostics_payload", _fake_gates)

    # Route caches also roll on wall-clock buckets (120 s / 300 s). Start the clock 1 s into a fresh
    # 600 s window (a common multiple) so 150 requests on a slow CI runner never straddle a boundary
    # and trigger a legitimate second build; time still advances at the real rate.
    real_time, started = time.time, time.time()
    epoch = (started // 600 + 1) * 600 + 1

    class _AlignedClock:
        def __getattr__(self, name: str) -> Any:
            return getattr(time, name)

        def time(self) -> float:
            return epoch + (real_time() - started)

    monkeypatch.setattr(api_context_mod, "time", _AlignedClock())

    app = create_app(data_root=tmp_path, warmup=False)
    client = TestClient(app)

    # limit <= 0 rejected with 422 on trades, gates, updates, activity, live arb-spreads
    assert client.get("/api/v1/trades?limit=0").status_code == 422
    assert client.get("/api/v1/trades?limit=-5").status_code == 422
    assert client.get("/api/v1/diagnostics/gates?limit=0").status_code == 422
    assert client.get("/api/v1/updates?limit=0").status_code == 422
    assert client.get("/api/v1/activity?limit=0").status_code == 422

    # 150 requests with distinct garbage status / limit>1000 / unknown strategy must collapse
    # onto a single canonical cache entry and NEVER recompute 150 times or evict subroute_cache!
    for i in range(150):
        r = client.get(f"/api/v1/trades?status=junk_{i}&limit={2000 + i}&strategy=bogus_{i}&window=itd")
        assert r.status_code == 200
    assert len(trades_calls) == 1
    assert trades_calls[0]["status"] == "closed"
    assert trades_calls[0]["limit"] == 1000
    assert trades_calls[0]["strategy"] == "__unknown__"

    # Alias normalization before cache key: cex_dex and cex_dex_paper share the exact same cached build
    r_alias1 = client.get("/api/v1/trades?strategy=cex_dex&status=OPEN&limit=50")
    r_alias2 = client.get("/api/v1/trades?strategy=cex_dex_paper&status=open&limit=50")
    assert r_alias1.status_code == 200 and r_alias2.status_code == 200
    assert len(trades_calls) == 2
    assert trades_calls[1]["strategy"] == "cex_dex_paper"
    assert trades_calls[1]["status"] == "open"

    # Gates limit clamping before cache key: 150 distinct limits > 100 share 1 cache entry
    # Pin wall clock inside a single 30s TTL bucket so slow CI runners never flake across a bucket boundary.
    monkeypatch.setattr(api_app_mod.time, "time", lambda: 1_800_000_005.0)
    for i in range(150):
        rg = client.get(f"/api/v1/diagnostics/gates?window=24h&limit={101 + i}")
        assert rg.status_code == 200
    assert len(gates_calls) == 1
    assert gates_calls[0]["limit"] == 100


# --------------------------------------------------------------------------- H9: /api/v1/analytics window dispatch


def test_analytics_24h_and_7d_invoke_and_cache_windowed_builder(tmp_path: Path, monkeypatch) -> None:
    seen: list[tuple[str, str | None]] = []

    def _fake_analytics(_root: Path, **kwargs: Any) -> dict[str, Any]:
        win = str(kwargs.get("window", "itd"))
        ep = kwargs.get("epoch_id")
        seen.append((win, ep))
        return {
            "window": win,
            "epoch_id": ep,
            "marker": f"built_for_{win}_{ep or 'none'}",
            "leaderboard": [],
            "curves": {},
            "correlation": {"ids": [], "matrix": [], "overlap_days": 0},
            "market_exposure": {},
            "risk_exposure": {},
        }

    monkeypatch.setattr(api_app_mod, "build_desk_analytics_payload", _fake_analytics)

    app = create_app(data_root=tmp_path, build_sha="winsha", warmup=False)
    client = TestClient(app)

    r_itd = client.get("/api/v1/analytics?window=itd")
    r_24h_1 = client.get("/api/v1/analytics?window=24h")
    r_24h_2 = client.get("/api/v1/analytics?window=24h")
    r_7d = client.get("/api/v1/analytics?window=7d")

    assert r_itd.status_code == 200 and r_itd.json()["marker"] == "built_for_itd_none"
    assert r_24h_1.status_code == 200 and r_24h_1.json()["marker"] == "built_for_24h_none"
    assert r_24h_2.status_code == 200 and r_24h_2.json()["marker"] == "built_for_24h_none"
    assert r_7d.status_code == 200 and r_7d.json()["marker"] == "built_for_7d_none"

    # Must actually call builder separately for itd, 24h, 7d (NOT mutate base itd payload), and cache repeat 24h
    assert seen == [("itd", None), ("24h", None), ("7d", None)]


# --------------------------------------------------------------------------- H12 & M6: v2 SLA & disabled mapping


def test_v2_and_carry_risk_monitor_registered_with_expected_slas() -> None:
    expected = {
        "xs_meta_combiner": ("hl_xs_meta_combiner/state.json", 120),
        "unified_portfolio_shadow": ("hl_unified_portfolio/state.json", 45),
        "shadow_runner_eval": ("hl_shadow/report.json", 90),
        "carry_risk_monitor": ("hl_carry_risk_monitor/latest.json", 60),
    }
    for key, (rel_path, sla_min) in expected.items():
        assert ARTIFACT_FILES[key] == rel_path
        assert ARTIFACT_SLA_MINUTES[key] == sla_min

    assert ARTIFACT_TO_JOB_NAME["testnet_audit"] == "testnet_executor"
    assert ARTIFACT_TO_JOB_NAME["testnet_risk"] == "testnet_risk_probe"
    assert ARTIFACT_TO_JOB_NAME["reconciliation"] == "testnet_reconciliation"
    assert ARTIFACT_TO_JOB_NAME["circuit_breaker"] == "testnet_executor"
    assert ARTIFACT_TO_JOB_NAME["testnet_attribution"] == "testnet_attribution"


def test_collect_artifact_freshness_marks_all_5_testnet_and_inactive_v2_disabled(tmp_path: Path) -> None:
    (tmp_path / "hl_worker_status.json").write_text(
        json.dumps(
            {
                "service": "hl-worker",
                "testnet_execution_enabled": False,
                "jobs": [
                    {"name": "testnet_executor", "enabled": False, "state": "disabled"},
                    {"name": "testnet_risk_probe", "enabled": False, "state": "disabled"},
                    {"name": "testnet_reconciliation", "enabled": False, "state": "disabled"},
                    {"name": "testnet_attribution", "enabled": False, "state": "disabled"},
                    {"name": "carry_risk_monitor", "enabled": True, "state": "ok"},
                ],
            }
        ),
        encoding="utf-8",
    )

    fresh = collect_artifact_freshness(tmp_path)

    # All 5 testnet artifacts must be disabled and NOT stale when HL_ENABLE_TESTNET_EXECUTION=false
    for key in ("testnet_audit", "testnet_risk", "reconciliation", "circuit_breaker", "testnet_attribution"):
        assert fresh[key]["disabled"] is True, f"{key} should be disabled"
        assert fresh[key]["is_stale"] is False, f"{key} should not be stale when disabled"

    # Optional v2 artifacts not present in active worker jobs must also be disabled and not stale
    for v2_key in ("xs_meta_combiner", "unified_portfolio_shadow", "shadow_runner_eval"):
        assert fresh[v2_key]["disabled"] is True, f"{v2_key} should be disabled when optional job inactive"
        assert fresh[v2_key]["is_stale"] is False

    # Active carry_risk_monitor missing its artifact IS stale
    assert fresh["carry_risk_monitor"].get("disabled") is not True
    assert fresh["carry_risk_monitor"]["is_stale"] is True
    assert fresh["carry_risk_monitor"]["expected_sla_minutes"] == 60

    # When optional v2 job IS enabled in worker_status, staleness is enforced
    (tmp_path / "hl_worker_status.json").write_text(
        json.dumps(
            {
                "service": "hl-worker",
                "testnet_execution_enabled": False,
                "jobs": [
                    {"name": "unified_portfolio_shadow", "enabled": True, "state": "ok"},
                    {"name": "shadow_runner_eval", "enabled": True, "state": "ok"},
                ],
            }
        ),
        encoding="utf-8",
    )
    fresh_v2 = collect_artifact_freshness(tmp_path)
    assert fresh_v2["unified_portfolio_shadow"].get("disabled") is not True
    assert fresh_v2["unified_portfolio_shadow"]["is_stale"] is True
    assert fresh_v2["shadow_runner_eval"].get("disabled") is not True
    assert fresh_v2["shadow_runner_eval"]["is_stale"] is True
    # Even when testnet jobs aren't individually listed, testnet_execution_enabled=False disables all 5
    for key in ("testnet_audit", "testnet_risk", "reconciliation", "circuit_breaker", "testnet_attribution"):
        assert fresh_v2[key]["disabled"] is True
        assert fresh_v2[key]["is_stale"] is False


# --------------------------------------------------------------------------- H13: mm_as strategy alias


def test_strategy_detail_and_csv_resolve_mm_as_alias_to_mm_paper_queue(tmp_path: Path) -> None:
    app = create_app(data_root=tmp_path, warmup=False)
    client = TestClient(app)

    r_detail = client.get("/api/v1/strategies/mm_as")
    assert r_detail.status_code == 200
    body = r_detail.json()
    assert body["id"] == "mm_paper_queue"
    assert "Paper MM Queue" in body["name"]

    r_csv = client.get("/api/v1/strategies/mm_as/export.csv")
    assert r_csv.status_code == 200
    assert r_csv.headers["content-type"].startswith("text/csv")
    assert "gross_share_price" in r_csv.text


# --------------------------------------------------------------------------- M2: surveillance_meta in _audit_record


def test_audit_record_preserves_and_sanitizes_surveillance_meta() -> None:
    rec = {
        "ts_ms": 1_796_000_000_000,
        "status": "ok",
        "placed_count": 2,
        "surveillance_meta": {
            "algo_id": "hl_testnet_alo_executor",
            "code_version": "abc1234",
            "decision_reason": "rebalance",
            "stp_prevented_coins": ["ETH"],
            "pre_trade_bbo": {"BTC": {"bid": 95000.0, "ask": math.nan}},
            "account_address": "0x1234567890abcdef1234567890abcdef12345678",
        },
    }
    parsed = _audit_record(rec)
    assert "surveillance_meta" in parsed
    meta = parsed["surveillance_meta"]
    assert meta["algo_id"] == "hl_testnet_alo_executor"
    assert meta["stp_prevented_coins"] == ["ETH"]
    assert meta["pre_trade_bbo"]["BTC"]["ask"] is None  # NaN sanitized
    assert meta["account_address"] == "0x1234...5678"  # EVM address masked

    # Pre-field records without surveillance_meta stay backward compatible
    legacy = _audit_record({"ts_ms": 1_796_000_000_000, "status": "ok"})
    assert "surveillance_meta" not in legacy


# --------------------------------------------------------------------------- L1: Pydantic schemas


def test_schemas_accept_timeline_prices_and_extended_mm_diagnostics() -> None:
    snap = TradeTimelineSnapshotModel(
        t_plus_h=2.0,
        px_long=100.5,
        px_short=100.8,
        cum_funding_usd=1.25,
        cum_fees_usd=0.5,
        net_pnl_usd=0.75,
    )
    assert snap.px_long == 100.5
    assert snap.px_short == 100.8

    mm = MmDiagnosticsResponse(
        strategy_id="mm_as",
        mode="paper",
        total_coins=4,
        universe_coins_count=4,
        active_coins_count=3,
        paused_coins_count=1,
        dominant_pause_reason="wide_spread",
        pause_reasons_breakdown={"wide_spread": 1},
        active_quoting_ratio=0.75,
        tkan_health={
            "weights_artifact_loaded": True,
            "warmup_progress_pct": 100.0,
            "rolling_ic_1s": 0.05,
            "rolling_ic_5s": 0.04,
            "active_tilt_p90_bps": 1.2,
            "tilt_std_bps": 0.3,
        },
        horizon_calibration_audit={"status": "OK"},
    )
    assert mm.universe_coins_count == 4
    assert mm.dominant_pause_reason == "wide_spread"
    assert mm.pause_reasons_breakdown == {"wide_spread": 1}

    recon = ReconciliationBridgeResponse(
        window="7d",
        requested_window="7d",
        effective_window="7d",
        window_applied=True,
        paper_source="stat_arb_paper",
        deploy_epoch={"build_sha": "abc", "epoch_id": "ep-1"},
        strategy_id="testnet_alo",
        mode="testnet",
        paper_return_bps=10.0,
        live_return_bps=8.0,
        total_tracking_diff_bps=-2.0,
        bridge_components_bps={
            "universe_mismatch_bps": 0.0,
            "partial_alo_unhedged_delta_bps": -2.0,
            "adverse_markout_vs_paper_fill_bps": 0.0,
            "orphan_or_illiquid_book_gaps_bps": 0.0,
            "fee_and_rebate_diff_bps": 0.0,
            "funding_timing_diff_bps": 0.0,
        },
    )
    assert recon.paper_source == "stat_arb_paper"
