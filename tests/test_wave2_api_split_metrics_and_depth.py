"""Regression tests for Wave 1-3 API fixes:
- M8 + Opportunity #8: Cross-venue ``v1:v2`` validation in ``GET /api/v1/live/arb-depth``
  via shared ``_validate_arb_venue_param`` helper.
- Opportunity #10: Split-cache ``/metrics`` (slow block cached across 1s v2 daemon writes +
  fast realtime v2 block + overlap deduplication + monkeypatch defensive fallback) and
  lightweight lock-guarded in-process API HTTP telemetry middleware.
- L4: OpenAPI Pydantic schema (``schemas.py``) <-> TypeScript (``frontend/src/types.ts``)
  optional field contract parity across all Wave 1-3 additive fields.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import time
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

from fastapi import HTTPException
from fastapi.testclient import TestClient
import httpx
import pytest

from hl_quant import cross_dex_scanner as cds
from hl_quant import live_desk as ld
from hl_quant import metrics as hl_metrics
from hl_quant.api import app as api_app_mod
from hl_quant.api import context as api_context_mod
from hl_quant.api.app import (
    _ApiHttpTelemetry,
    _merge_prometheus_blocks,
    _validate_arb_venue_param,
    create_app,
)
from hl_quant.api.schemas import (
    AlphaPaperStateModel,
    AutopilotAttributionResponse,
    AutopilotStateModel,
    DoctorDiagnosticsResponse,
    EvmPoolArbOpportunityModel,
    GatesDiagnosticsResponse,
    LiveArbDepthResponse,
    LiveArbSpreadRowModel,
    PaybackStrategyRowModel,
    WorkerPlaneStatusModel,
)

ROOT = Path(__file__).resolve().parents[1]


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _assert_no_duplicate_prom_headers(prom_text: str) -> None:
    seen_help: set[str] = set()
    seen_type: set[str] = set()
    for line in prom_text.splitlines():
        if line.startswith("# HELP "):
            name = line.split(" ", 3)[2]
            assert name not in seen_help, f"Duplicate # HELP for {name}"
            seen_help.add(name)
        elif line.startswith("# TYPE "):
            name = line.split(" ", 3)[2]
            assert name not in seen_type, f"Duplicate # TYPE for {name}"
            seen_type.add(name)


def _q(
    venue: str,
    coin: str,
    raw_symbol: str,
    mark_px: float,
    funding_apr_pct: float,
    *,
    interval_h: float = 1.0,
) -> cds.DexMarketQuote:
    return cds.DexMarketQuote(
        dex=venue,
        coin=coin,
        raw_symbol=raw_symbol,
        mark_px=mark_px,
        funding_rate_h=funding_apr_pct / 100.0 / 8760.0,
        funding_apr_pct=funding_apr_pct,
        day_vol_usd=25_000_000.0,
        oi_usd=10_000_000.0,
        spread_bps=1.5,
        oracle_px=mark_px,
        funding_interval_h=interval_h,
    )


# --------------------------------------------------------------------------- 1. M8 + Opp #8: Cross-venue arb-depth


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("okx", "okx"),
        ("  BINANCE  ", "binance"),
        ("aster", "aster"),
        ("lighter", "lighter"),
        ("okx:aster", "okx:aster"),
        ("BINANCE:Lighter", "binance:lighter"),
        ("hyperliquid:okx", "hyperliquid:okx"),
        ("okx:hyperliquid", "okx:hyperliquid"),
        (" okx : aster ", "okx:aster"),
    ],
)
def test_validate_arb_venue_param_accepts_valid_single_and_cross_venue(raw: str, expected: str) -> None:
    assert _validate_arb_venue_param(raw, allow_cross_venue=True) == expected


@pytest.mark.parametrize(
    "bad_venue",
    [
        "",
        "   ",
        "hyperliquid",
        "evil_exchange",
        "okx:okx",
        "hyperliquid:hyperliquid",
        "okx:evil_exchange",
        "evil_exchange:okx",
        ":okx",
        "okx:",
        ":",
        "okx:aster:binance",
    ],
)
def test_validate_arb_venue_param_rejects_invalid_venues_with_422(bad_venue: str) -> None:
    with pytest.raises(HTTPException) as exc_info:
        _validate_arb_venue_param(bad_venue, allow_cross_venue=True)
    assert exc_info.value.status_code == 422


def test_validate_arb_venue_param_respects_allow_cross_venue_false() -> None:
    assert _validate_arb_venue_param("okx", allow_cross_venue=False) == "okx"
    with pytest.raises(HTTPException) as exc_info:
        _validate_arb_venue_param("okx:aster", allow_cross_venue=False)
    assert exc_info.value.status_code == 422


def test_live_arb_depth_and_history_accept_cross_venue_pairs_and_reject_invalid(tmp_path: Path) -> None:
    mock_desk = MagicMock(spec=ld.LiveDeskService)
    mock_desk.get_live_arb_depth.return_value = {
        "coin": "BTC",
        "venue": "okx:aster",
        "venue_label": "OKX ↔ Aster",
        "leg_a_venue": "okx",
        "leg_a_label": "OKX",
        "leg_b_venue": "aster",
        "leg_b_label": "Aster",
        "direction": "Short OKX / Long Aster",
        "short_hl": True,
        "clip_usd": 10_000.0,
        "observed_at_utc": "2026-12-08 21:00:00 UTC",
        "book_mid_basis_bps": 2.5,
        "mark_basis_bps": 2.1,
        "hl_spread_apr_pct": 45.0,
        "venue_spread_apr_pct": 10.0,
        "leg_a_spread_apr_pct": 45.0,
        "leg_b_spread_apr_pct": 10.0,
        "spread_apr_pct": 35.0,
        "maker_rt_bps": 11.0,
        "taker_rt_bps": 15.0,
        "clips": [],
    }
    mock_desk.get_live_arb_history.return_value = {
        "coin": "BTC",
        "venue": "hyperliquid:okx",
        "direction": "Short HL / Long OKX",
        "short_hl": True,
        "observed_at_ms": 1_796_750_000_000,
        "window_start_ms": 1_796_145_200_000,
        "legs": [],
        "points": [],
        "funding": [],
        "live_ticks": [],
        "stats": {},
        "sources": [],
        "warnings": [],
    }

    app = create_app(data_root=tmp_path, live_service=mock_desk, warmup=False)
    client = TestClient(app)

    # Cross-venue depth pairs accepted
    for venue_pair in ("okx:aster", "binance:lighter", "hyperliquid:okx"):
        r = client.get(f"/api/v1/live/arb-depth?coin=BTC&venue={venue_pair}&clip_usd=10000&short_hl=true")
        assert r.status_code == 200, f"Expected 200 for {venue_pair}, got {r.status_code}"
        assert r.headers.get("cache-control") == "no-store"
        body = r.json()
        assert body["leg_a_venue"] == "okx"
        assert body["leg_b_venue"] == "aster"
        assert body["leg_a_spread_apr_pct"] == 45.0
        assert body["leg_b_spread_apr_pct"] == 10.0
        mock_desk.get_live_arb_depth.assert_called_with("BTC", venue_pair, clip_usd=10_000.0, short_hl=True)

    # Cross-venue history with hyperliquid leg accepted
    rh = client.get("/api/v1/live/arb-history?coin=BTC&venue=hyperliquid:okx&short_hl=true")
    assert rh.status_code == 200
    mock_desk.get_live_arb_history.assert_called_with("BTC", "hyperliquid:okx", short_hl=True)

    # Invalid venues return 422 on both depth and history
    for bad in ("hyperliquid", "okx:okx", "hyperliquid:hyperliquid", "unknown:okx", "okx:unknown", "a:b:c"):
        rd_bad = client.get(f"/api/v1/live/arb-depth?coin=BTC&venue={bad}")
        assert rd_bad.status_code == 422, f"arb-depth accepted bad venue {bad}"
        assert rd_bad.headers.get("cache-control") == "no-store"
        rh_bad = client.get(f"/api/v1/live/arb-history?coin=BTC&venue={bad}")
        assert rh_bad.status_code == 422, f"arb-history accepted bad venue {bad}"
        assert rh_bad.headers.get("cache-control") == "no-store"


def test_live_arb_depth_cross_venue_end_to_end_with_live_desk_service(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    okx_q = {"SOL": _q("okx", "SOL", "SOL-USDT-SWAP", 150.06, 65.0, interval_h=8.0)}
    aster_q = {"SOL": _q("aster", "SOL", "SOLUSDT", 150.00, 15.0, interval_h=1.0)}
    monkeypatch.setattr("hl_quant.cex_perp_public.fetch_okx_live_quotes", lambda _c: okx_q)
    monkeypatch.setattr(cds, "fetch_aster_quotes", lambda _c: aster_q)
    monkeypatch.setattr(
        "hl_quant.cex_perp_public.fetch_cex_l2_book",
        lambda _c, _v, _s, **_kw: ([(150.05, 5000.0)], [(150.07, 5000.0)]),
    )
    monkeypatch.setattr(
        cds,
        "fetch_dex_l2_book",
        lambda _c, _v, _s: ([(149.99, 5000.0)], [(150.01, 5000.0)]),
    )

    svc = ld.LiveDeskService(http_client=httpx.Client(transport=httpx.MockTransport(lambda _r: httpx.Response(200, json={}))))
    app = create_app(data_root=tmp_path, live_service=svc, warmup=False)
    client = TestClient(app)

    r = client.get("/api/v1/live/arb-depth?coin=SOL&venue=okx:aster&clip_usd=10000&short_hl=true")
    assert r.status_code == 200
    payload = r.json()
    validated = LiveArbDepthResponse.model_validate(payload)
    assert validated.venue == "okx:aster"
    assert validated.leg_a_venue == "okx"
    assert validated.leg_b_venue == "aster"
    assert validated.leg_a_spread_apr_pct == pytest.approx(65.0)
    assert validated.leg_b_spread_apr_pct == pytest.approx(15.0)
    assert validated.spread_apr_pct == pytest.approx(50.0)
    assert validated.direction == "Short OKX / Long Aster"
    assert len(validated.clips) >= 3


# --------------------------------------------------------------------------- 2. Opp #10: Split-Cache /metrics & HTTP Telemetry


def test_split_cache_metrics_reuses_slow_block_across_realtime_v2_updates(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data_root = tmp_path / "paper"
    data_root.mkdir(parents=True)
    _write_json(
        data_root / "hl_worker_status.json",
        {"service": "hl-worker", "heartbeat_utc": "2026-12-08T21:00:00Z", "jobs": []},
    )
    _write_json(
        data_root / "hl_market_data_bus" / "snapshot.json",
        {
            "seq": 10,
            "ts_ms": 1_796_100_000_000,
            "ws_connected": True,
            "stale_coins": [],
            "dropped_messages": 3,
            "bbo_by_coin": {"BTC": [100_000.0, 100_001.0, 1_796_100_000_000]},
        },
    )

    slow_calls: list[dict[str, Any]] = []
    rt_calls: list[dict[str, Any]] = []

    def _split_slow_render(
        overview: dict[str, Any],
        *,
        analytics: dict[str, Any] | None = None,
        diagnostics: dict[str, Any] | None = None,
        v2_architecture: dict[str, Any] | None = None,
        data_root: Path | str | None = None,
        include_v2_architecture: bool = True,
        api_http_metrics: dict[str, Any] | None = None,
    ) -> str:
        slow_calls.append(
            {
                "include_v2_architecture": include_v2_architecture,
                "v2_architecture": v2_architecture,
                "has_overview": isinstance(overview, dict),
                "has_analytics": analytics is not None,
                "has_diagnostics": diagnostics is not None,
            }
        )
        return (
            "# HELP hl_slow_test_gauge Slow block test gauge\n"
            "# TYPE hl_slow_test_gauge gauge\n"
            f"hl_slow_test_gauge {len(slow_calls)}\n"
        )

    def _split_rt_render(
        v2_architecture: dict[str, Any] | None,
        *,
        data_root: Path | None = None,
        api_http_metrics: dict[str, Any] | None = None,
    ) -> str:
        rt_calls.append({"v2": v2_architecture, "http": api_http_metrics})
        md = (v2_architecture or {}).get("market_data_bus") or {}
        dropped = int(md.get("dropped_messages") or 0)
        ws_up = 1 if md.get("ws_connected") else 0
        req_tot = int((api_http_metrics or {}).get("requests_total") or 0)
        err_5xx = int((api_http_metrics or {}).get("errors_5xx_total") or 0)
        lat_p95 = float((api_http_metrics or {}).get("latency_p95_ms") or 0.0)
        met_p95 = float((api_http_metrics or {}).get("metrics_latency_p95_ms") or 0.0)
        return (
            "# HELP hl_v2_market_data_ws_connected WS connected\n"
            "# TYPE hl_v2_market_data_ws_connected gauge\n"
            f"hl_v2_market_data_ws_connected {ws_up}\n"
            "# HELP hl_v2_market_data_dropped_messages Dropped msgs\n"
            "# TYPE hl_v2_market_data_dropped_messages gauge\n"
            f"hl_v2_market_data_dropped_messages {dropped}\n"
            "# HELP hl_api_http_requests_total Total HTTP requests\n"
            "# TYPE hl_api_http_requests_total counter\n"
            f"hl_api_http_requests_total {req_tot}\n"
            "# HELP hl_api_http_errors_5xx_total Total 5xx responses\n"
            "# TYPE hl_api_http_errors_5xx_total counter\n"
            f"hl_api_http_errors_5xx_total {err_5xx}\n"
            "# HELP hl_api_http_latency_p95_ms Rolling p95 latency ms\n"
            "# TYPE hl_api_http_latency_p95_ms gauge\n"
            f"hl_api_http_latency_p95_ms {lat_p95}\n"
            "# HELP hl_api_metrics_latency_p95_ms Rolling /metrics p95 latency ms\n"
            "# TYPE hl_api_metrics_latency_p95_ms gauge\n"
            f"hl_api_metrics_latency_p95_ms {met_p95}\n"
        )

    monkeypatch.setattr(api_app_mod, "render_prometheus_metrics", _split_slow_render)
    monkeypatch.setattr(hl_metrics, "render_realtime_v2_metrics", _split_rt_render, raising=False)

    # The slow block also expires on a 120 s wall-clock bucket; a run that crossed its edge re-rendered it.
    pinned = time.time() // 120 * 120 + 60
    monkeypatch.setattr(api_context_mod, "time", SimpleNamespace(time=lambda: pinned, monotonic=time.monotonic))
    app = create_app(data_root=data_root, build_sha="splitsha", warmup=False)
    client = TestClient(app)

    # 1. Cold scrape renders slow block once (with include_v2_architecture=False) + realtime block once
    r1 = client.get("/api/v1/metrics")
    assert r1.status_code == 200
    assert r1.headers.get("cache-control") == "no-store"
    assert "hl_slow_test_gauge 1" in r1.text
    assert "hl_v2_market_data_dropped_messages 3" in r1.text
    assert "hl_v2_market_data_ws_connected 1" in r1.text
    assert "hl_metrics_render_errors 0" in r1.text
    _assert_no_duplicate_prom_headers(r1.text)
    assert len(slow_calls) == 1
    assert slow_calls[0]["include_v2_architecture"] is False
    assert slow_calls[0]["v2_architecture"] is None
    assert len(rt_calls) == 1

    # 2. Mutate realtime 1s v2 daemon files multiple times -> slow block stays 100% CACHED!
    for step in range(1, 5):
        _write_json(
            data_root / "hl_market_data_bus" / "snapshot.json",
            {
                "seq": 100 + step,
                "ts_ms": 1_796_100_000_000 + step * 1000,
                "ws_connected": (step % 2 == 0),
                "stale_coins": [],
                "dropped_messages": 10 * step,
                "pad": "z" * (step * 19),
            },
        )
        _write_json(
            data_root / "hl_low_latency_runner" / "state.json",
            {"observed_at_ms": 1_796_100_000_000 + step * 500, "status": "ok", "halted": False, "pad": "q" * step},
        )
        rn = client.get("/api/v1/metrics")
        assert rn.status_code == 200
        assert "hl_slow_test_gauge 1" in rn.text
        assert f"hl_v2_market_data_dropped_messages {10 * step}" in rn.text
        assert f"hl_v2_market_data_ws_connected {1 if (step % 2 == 0) else 0}" in rn.text
        assert "hl_metrics_render_errors 0" in rn.text
        _assert_no_duplicate_prom_headers(rn.text)
        assert len(slow_calls) == 1, "Realtime v2 writes must NOT invalidate metrics_slow_cache"
    assert len(rt_calls) == 5

    # 3. Mutating a batch artifact DOES invalidate metrics_slow_cache
    _write_json(
        data_root / "hl_hip3_paper" / "state.json",
        {"starting_capital_usd": 50_000.0, "equity_usd": 50_100.0, "positions": {}},
    )
    r_batch = client.get("/api/v1/metrics")
    assert r_batch.status_code == 200
    assert "hl_slow_test_gauge 2" in r_batch.text
    assert len(slow_calls) == 2
    _assert_no_duplicate_prom_headers(r_batch.text)


def test_split_cache_metrics_overlap_deduplication_and_error_resilience(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Direct unit test of _merge_prometheus_blocks when a metric overlaps
    slow = (
        "# HELP hl_a Slow metric A\n"
        "# TYPE hl_a gauge\n"
        "hl_a 1\n"
        "# HELP hl_overlap Overlap gauge\n"
        "# TYPE hl_overlap gauge\n"
        "hl_overlap 10\n"
    )
    rt = (
        "# HELP hl_overlap Overlap gauge\n"
        "# TYPE hl_overlap gauge\n"
        "hl_overlap 99\n"
        "# HELP hl_b Realtime metric B\n"
        "# TYPE hl_b gauge\n"
        "hl_b 2\n"
    )
    merged = _merge_prometheus_blocks(slow, frozenset({"hl_a", "hl_overlap"}), rt)
    _assert_no_duplicate_prom_headers(merged)
    assert "hl_a 1\n" in merged
    assert "hl_overlap 99\n" in merged
    assert "hl_overlap 10\n" not in merged
    assert "hl_b 2\n" in merged

    # Error resilience in split-cache mode: realtime builder failure degrades to render_errors=1 without 500
    data_root = tmp_path / "paper"
    data_root.mkdir(parents=True)

    def _slow_ok(
        overview: dict[str, Any],
        *,
        analytics: dict[str, Any] | None = None,
        diagnostics: dict[str, Any] | None = None,
        v2_architecture: dict[str, Any] | None = None,
        data_root: Path | str | None = None,
        include_v2_architecture: bool = True,
    ) -> str:
        return "# HELP hl_ok Ok\n# TYPE hl_ok gauge\nhl_ok 1\n"

    def _rt_boom(
        v2_architecture: dict[str, Any] | None,
        *,
        data_root: Path | None = None,
        api_http_metrics: dict[str, Any] | None = None,
    ) -> str:
        raise RuntimeError("synthetic realtime render failure")

    monkeypatch.setattr(api_app_mod, "render_prometheus_metrics", _slow_ok)
    monkeypatch.setattr(hl_metrics, "render_realtime_v2_metrics", _rt_boom, raising=False)

    app = create_app(data_root=data_root, build_sha="errsha", warmup=False)
    client = TestClient(app)
    r = client.get("/metrics")
    assert r.status_code == 200
    assert "hl_ok 1" in r.text
    assert "hl_metrics_render_errors 1" in r.text
    _assert_no_duplicate_prom_headers(r.text)


def test_metrics_graceful_fallback_when_stubbed_or_realtime_fn_missing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, Any]] = []

    def _legacy_stub(
        overview: dict[str, Any],
        *,
        analytics: Any = None,
        diagnostics: Any = None,
        v2_architecture: Any = None,
        data_root: Any = None,
    ) -> str:
        calls.append({"overview": overview, "v2": v2_architecture})
        return "# HELP hl_legacy_stub Stub\n# TYPE hl_legacy_stub gauge\nhl_legacy_stub 7\n"

    # Even if render_realtime_v2_metrics exists on hl_metrics, a monkeypatched render_prometheus_metrics
    # without `include_v2_architecture` MUST fall back gracefully to single-call mode without TypeError.
    monkeypatch.setattr(api_app_mod, "render_prometheus_metrics", _legacy_stub)
    monkeypatch.setattr(
        hl_metrics,
        "render_realtime_v2_metrics",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("Should not invoke realtime fn on legacy stub")),
        raising=False,
    )

    app = create_app(data_root=tmp_path, build_sha="stubsha", warmup=False)
    client = TestClient(app)
    r1 = client.get("/metrics")
    assert r1.status_code == 200
    assert "hl_legacy_stub 7" in r1.text
    assert "hl_metrics_render_errors 0" in r1.text
    assert len(calls) == 1

    # Also verify fallback when render_realtime_v2_metrics is absent (None)
    monkeypatch.setattr(hl_metrics, "render_realtime_v2_metrics", None, raising=False)
    r2 = client.get("/api/v1/metrics")
    assert r2.status_code == 200
    assert "hl_legacy_stub 7" in r2.text


def test_split_cache_metrics_preserves_bearer_auth_and_sanitization_isolation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("HL_METRICS_BEARER_TOKEN", raising=False)
    monkeypatch.setenv("HL_REQUIRE_METRICS_AUTH", "true")

    seen_slow_calls: list[str] = []

    def _slow_auth(
        overview: dict[str, Any],
        *,
        analytics: Any = None,
        diagnostics: Any = None,
        v2_architecture: Any = None,
        data_root: Any = None,
        include_v2_architecture: bool = True,
    ) -> str:
        addr = str(((overview.get("attribution") or {}).get("account_address")) or "")
        seen_slow_calls.append(addr)
        return "# HELP hl_auth_ok Ok\n# TYPE hl_auth_ok gauge\nhl_auth_ok 1\n"

    monkeypatch.setattr(api_app_mod, "render_prometheus_metrics", _slow_auth)
    monkeypatch.setattr(
        hl_metrics,
        "render_realtime_v2_metrics",
        lambda _v2, **_kw: "# HELP hl_rt_ok Ok\n# TYPE hl_rt_ok gauge\nhl_rt_ok 1\n",
        raising=False,
    )

    _write_json(
        tmp_path / "hl_testnet_attribution" / "attribution.json",
        {"account_address": "0x1111222233334444555566667777888899990000", "equity_usd": 100.0},
    )
    app = create_app(data_root=tmp_path, build_sha="authsha", warmup=False)
    client = TestClient(app)

    # Fail-closed 403 when HL_REQUIRE_METRICS_AUTH=true and token unset
    r_403 = client.get("/metrics")
    assert r_403.status_code == 403
    assert r_403.headers.get("cache-control") == "no-store"

    # Bearer token enforced (401 without / wrong, 200 with exact match)
    monkeypatch.setenv("HL_METRICS_BEARER_TOKEN", "top-secret-prom-token")
    assert client.get("/metrics").status_code == 401
    assert client.get("/metrics", headers={"Authorization": "Bearer wrong"}).status_code == 401
    r_auth = client.get("/metrics", headers={"Authorization": "Bearer top-secret-prom-token"})
    assert r_auth.status_code == 200
    assert seen_slow_calls[-1] == "0x1111222233334444555566667777888899990000"

    # Unauthenticated mode must NOT reuse unsanitized authenticated slow cache!
    monkeypatch.delenv("HL_METRICS_BEARER_TOKEN", raising=False)
    monkeypatch.setenv("HL_REQUIRE_METRICS_AUTH", "false")
    r_pub = client.get("/metrics")
    assert r_pub.status_code == 200
    assert seen_slow_calls[-1] == "0x1111...0000"
    assert len(seen_slow_calls) == 2


def test_api_http_telemetry_middleware_tracks_requests_5xx_and_p95_latencies(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured_http_snapshots: list[dict[str, Any]] = []

    def _slow_stub(
        overview: dict[str, Any],
        *,
        analytics: Any = None,
        diagnostics: Any = None,
        v2_architecture: Any = None,
        data_root: Any = None,
        include_v2_architecture: bool = True,
    ) -> str:
        return "# HELP hl_stub Stub\n# TYPE hl_stub gauge\nhl_stub 1\n"

    def _rt_capture(
        v2_architecture: dict[str, Any] | None,
        *,
        data_root: Path | None = None,
        api_http_metrics: dict[str, Any] | None = None,
    ) -> str:
        if api_http_metrics is not None:
            captured_http_snapshots.append(dict(api_http_metrics))
        return "# HELP hl_rt Stub\n# TYPE hl_rt gauge\nhl_rt 1\n"

    monkeypatch.setattr(api_app_mod, "render_prometheus_metrics", _slow_stub)
    monkeypatch.setattr(hl_metrics, "render_realtime_v2_metrics", _rt_capture, raising=False)
    monkeypatch.setenv("HL_CORS_ORIGINS", "https://desk.example.com")

    app = create_app(data_root=tmp_path, build_sha="telsha", warmup=False)

    @app.get("/_test_500")
    def _boom() -> dict[str, Any]:
        raise RuntimeError("boom")

    @app.get("/_test_502")
    def _bad_gw() -> dict[str, Any]:
        raise HTTPException(status_code=502, detail="upstream error")

    client = TestClient(app, raise_server_exceptions=False)

    # 200 + CORS header preserved
    r_ok = client.get("/healthz", headers={"Origin": "https://desk.example.com"})
    assert r_ok.status_code == 200
    assert r_ok.headers.get("cache-control") == "no-store"
    assert r_ok.headers.get("access-control-allow-origin") == "https://desk.example.com"

    # 404 (not 5xx)
    r_404 = client.get("/api/v1/does-not-exist")
    assert r_404.status_code == 404
    assert r_404.headers.get("cache-control") == "no-store"

    # 500 (unhandled exception) + 502 (HTTPException) -> both counted in errors_5xx_total
    r_500 = client.get("/_test_500")
    assert r_500.status_code == 500
    assert r_500.headers.get("cache-control") == "no-store"

    r_502 = client.get("/_test_502")
    assert r_502.status_code == 502
    assert r_502.headers.get("cache-control") == "no-store"

    # First /metrics scrape sees 4 prior completed requests (2 of which were 5xx)
    r_m1 = client.get("/api/v1/metrics")
    assert r_m1.status_code == 200
    assert len(captured_http_snapshots) == 1
    snap1 = captured_http_snapshots[0]
    assert set(snap1.keys()) == {"requests_total", "errors_5xx_total", "latency_p95_ms", "metrics_latency_p95_ms"}
    assert snap1["requests_total"] == 4
    assert snap1["errors_5xx_total"] == 2
    assert math.isfinite(snap1["latency_p95_ms"]) and snap1["latency_p95_ms"] >= 0.0
    assert snap1["metrics_latency_p95_ms"] == 0.0

    # Second /metrics scrape sees the first /metrics request recorded in metrics_latency_p95_ms > 0
    r_m2 = client.get("/metrics")
    assert r_m2.status_code == 200
    assert len(captured_http_snapshots) == 2
    snap2 = captured_http_snapshots[1]
    assert snap2["requests_total"] == 5
    assert snap2["errors_5xx_total"] == 2
    assert math.isfinite(snap2["metrics_latency_p95_ms"]) and snap2["metrics_latency_p95_ms"] >= 0.0


def test_api_http_telemetry_ring_buffer_bounds_and_p95_math() -> None:
    tel = _ApiHttpTelemetry(maxlen=100)
    for i in range(1, 301):
        tel.record(path="/api/v1/overview", status_code=200, duration_ms=float(i))
    tel.record(path="/metrics", status_code=503, duration_ms=12.5)
    snap = tel.snapshot()
    assert snap["requests_total"] == 301
    assert snap["errors_5xx_total"] == 1
    # Ring buffer retained the most recent 100 samples: [12.5, 202..300] -> 95th percentile (idx 94) is 295.0
    assert snap["latency_p95_ms"] == pytest.approx(295.0)
    assert snap["metrics_latency_p95_ms"] == pytest.approx(12.5)


def test_split_cache_metrics_real_end_to_end_with_metrics_module(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Real end-to-end check against hl_quant.metrics (zero render mocks): split-cache + HTTP gauges + zero dupes."""
    data_root = tmp_path / "paper"
    data_root.mkdir(parents=True)
    _write_json(
        data_root / "hl_worker_status.json",
        {"service": "hl-worker", "heartbeat_utc": "2026-12-08T21:00:00Z", "jobs": []},
    )
    _write_json(
        data_root / "hl_market_data_bus" / "snapshot.json",
        {
            "seq": 10,
            "ts_ms": 1_796_100_000_000,
            "ws_connected": True,
            "stale_coins": [],
            "dropped_messages": 7,
            "bbo_by_coin": {"BTC": [100_000.0, 100_001.0, 1_796_100_000_000]},
        },
    )

    analytics_calls = 0
    diag_calls = 0
    orig_analytics = api_app_mod.build_desk_analytics_payload
    orig_diag = api_app_mod.build_metrics_diagnostics_bundle

    def _counted_analytics(root: Path, **kwargs: Any) -> dict[str, Any]:
        nonlocal analytics_calls
        analytics_calls += 1
        return orig_analytics(root, **kwargs)

    def _counted_diag(root: Path, **kwargs: Any) -> dict[str, Any]:
        nonlocal diag_calls
        diag_calls += 1
        return orig_diag(root, **kwargs)

    monkeypatch.setattr(api_app_mod, "build_desk_analytics_payload", _counted_analytics)
    monkeypatch.setattr(api_app_mod, "build_metrics_diagnostics_bundle", _counted_diag)

    # The diagnostics cache key includes a 120s freshness bucket: freeze the API clocks so a bucket
    # boundary between the scrapes on a slow CI runner cannot force a second diagnostics build.
    import importlib
    import time as _real_time
    import types

    frozen = types.SimpleNamespace(**{k: getattr(_real_time, k) for k in dir(_real_time) if not k.startswith("_")})
    frozen.time = lambda: 1_800_000_000.0
    frozen.monotonic = lambda: 100_000.0
    for mod_name in ("hl_quant.api.app", "hl_quant.api.context", "hl_quant.api.freshness",
                     "hl_quant.api.analytics_cache", "hl_quant.api.subroute_cache", "hl_quant.api.routers.overview"):
        try:
            mod = importlib.import_module(mod_name)
        except ImportError:
            continue
        if getattr(mod, "time", None) is _real_time:
            monkeypatch.setattr(mod, "time", frozen)

    app = create_app(data_root=data_root, build_sha="realsplit", warmup=False)
    client = TestClient(app)

    assert client.get("/healthz").status_code == 200
    r1 = client.get("/api/v1/metrics")
    assert r1.status_code == 200
    assert r1.headers.get("cache-control") == "no-store"
    _assert_no_duplicate_prom_headers(r1.text)
    assert "hl_v2_market_data_dropped_messages 7" in r1.text
    assert "hl_api_requests_total 1" in r1.text
    assert "hl_api_errors_5xx_total 0" in r1.text
    assert "hl_api_request_latency_p95_ms " in r1.text
    assert "hl_api_metrics_latency_p95_ms " in r1.text
    assert "hl_order_ledger_dir_size_mb " in r1.text
    assert "hl_metrics_render_errors 0" in r1.text
    assert analytics_calls == 1
    assert diag_calls == 1

    # Mutate 1s realtime bus file -> reflected immediately while slow analytics/diag stay cached
    _write_json(
        data_root / "hl_market_data_bus" / "snapshot.json",
        {
            "seq": 99,
            "ts_ms": 1_796_100_002_000,
            "ws_connected": False,
            "stale_coins": ["ETH"],
            "dropped_messages": 21,
            "bbo_by_coin": {"BTC": [100_000.0, 100_001.0, 1_796_100_002_000]},
            "pad": "changed_size_for_stat_sig",
        },
    )
    r2 = client.get("/api/v1/metrics")
    assert r2.status_code == 200
    _assert_no_duplicate_prom_headers(r2.text)
    assert "hl_v2_market_data_dropped_messages 21" in r2.text
    assert "hl_v2_market_data_ws_connected 0" in r2.text
    assert "hl_v2_market_data_stale_coins 1" in r2.text
    assert "hl_api_requests_total 2" in r2.text
    assert analytics_calls == 1
    assert diag_calls == 1


# --------------------------------------------------------------------------- 3. L4: OpenAPI Pydantic <-> TS Contract Parity


L4_OPTIONAL_FIELDS: tuple[str, ...] = (
    "deploy_epochs",
    "build_sha",
    "in_process_heartbeat_utc",
    "alpha_price_pnl_usd",
    "alpha_price_pnl_by_sleeve_usd",
    "overlay_rebal_cost_usd",
    "standalone_sleeves_swept_usd",
    "reconstructed_cum_rebalance_cost_usd",
    "rebalance_cost_reconciliation_adj_usd",
    "execution_blocked_reason",
    "entry_apr_pct",
    "gate_class",
    "oi_missing",
    "hl_oi_missing",
    "venue_oi_missing",
    "hl_open_interest_usd",
    "venue_open_interest_usd",
    "leg_a_venue",
    "leg_a_label",
    "leg_b_venue",
    "leg_b_label",
    "leg_a_spread_apr_pct",
    "leg_b_spread_apr_pct",
    "unattributed_pnl_threshold_usd",
    "max_sleeve_nav_move_24h_pct",
    "cum_price_pnl_usd",
    "policy_floor_cold_start_payback_override",
)


def test_l4_all_wave2_optional_fields_present_in_schemas_and_frontend_types() -> None:
    schemas_src = (ROOT / "src" / "hl_quant" / "api" / "schemas.py").read_text(encoding="utf-8")
    frontend_src = ROOT / "frontend" / "src"  # types.ts re-exports the generated and the hand-written files
    ts_files = [frontend_src / "types.generated.ts", *sorted((frontend_src / "types").glob("*.ts"))]
    ts_src = "\n".join(path.read_text(encoding="utf-8") for path in ts_files)

    missing_py = [f for f in L4_OPTIONAL_FIELDS if f not in schemas_src]
    missing_ts = [f for f in L4_OPTIONAL_FIELDS if f not in ts_src]
    assert not missing_py, f"Missing fields in schemas.py: {missing_py}"
    assert not missing_ts, f"Missing fields in frontend/src/types.ts: {missing_ts}"


def test_l4_pydantic_models_accept_both_legacy_and_extended_wave2_payloads() -> None:
    # DoctorDiagnosticsResponse: legacy (no deploy_epochs) & extended (with deploy_epochs)
    doc_legacy = DoctorDiagnosticsResponse(
        generated_at_utc="2026-12-08 21:00:00 UTC",
        window="24h",
        deploy_epoch={"build_sha": "abc", "epoch_id": "ep1"},
        overall_status="OK",
        summary={"total_checks": 1, "ok": 1, "warn": 0, "crit": 0},
    )
    assert doc_legacy.deploy_epochs is None

    doc_ext = DoctorDiagnosticsResponse(
        generated_at_utc="2026-12-08 21:00:00 UTC",
        window="24h",
        deploy_epoch={"build_sha": "abc", "epoch_id": "ep1"},
        deploy_epochs={
            "current_build_sha": "abc",
            "min_epoch_hours": 1.0,
            "current_epoch_hours": 36.0,
            "current_epoch_net_pnl_usd": 42.5,
            "prior_epochs_net_pnl_usd": -10.0,
            "is_clean_post_deploy_sample": True,
            "sleeves": {},
        },
        overall_status="OK",
        summary={"total_checks": 1, "ok": 1, "warn": 0, "crit": 0},
        unattributed_pnl_threshold_usd=7.5,
    )
    assert doc_ext.deploy_epochs is not None
    assert doc_ext.deploy_epochs.is_clean_post_deploy_sample is True
    assert doc_ext.unattributed_pnl_threshold_usd == 7.5

    # WorkerPlaneStatusModel
    wp = WorkerPlaneStatusModel(
        build_sha="deadbeef1234",
        in_process_heartbeat_utc="2026-12-08 21:00:00 UTC",
        jobs_count=12,
    )
    assert wp.build_sha == "deadbeef1234"
    assert wp.in_process_heartbeat_utc == "2026-12-08 21:00:00 UTC"

    # PaybackStrategyRowModel
    pb = PaybackStrategyRowModel(
        strategy_id="autopilot",
        alpha_price_pnl_usd=123.45,
        alpha_price_pnl_by_sleeve_usd={"stat_arb_paper": 80.0, "xsec_alpha_paper": 43.45},
    )
    assert pb.alpha_price_pnl_usd == 123.45
    assert pb.alpha_price_pnl_by_sleeve_usd == {"stat_arb_paper": 80.0, "xsec_alpha_paper": 43.45}

    # AutopilotStateModel & AutopilotAttributionResponse
    ap = AutopilotStateModel(
        overlay_rebal_cost_usd=1.25,
        reconstructed_cum_rebalance_cost_usd=48.5,
        rebalance_cost_reconciliation_adj_usd=0.12,
        treasury_pool={"standalone_sleeves_swept_usd": 12_500.0},
        risk_telemetry={"policy_floor_cold_start_payback_override": True},
    )
    assert ap.treasury_pool is not None and ap.treasury_pool.standalone_sleeves_swept_usd == 12_500.0
    assert ap.risk_telemetry is not None and ap.risk_telemetry.policy_floor_cold_start_payback_override is True

    ap_attr = AutopilotAttributionResponse(
        unattributed_pnl_threshold_usd=5.4,
        max_sleeve_nav_move_24h_pct=1.85,
        overlay_rebal_cost_usd=0.75,
    )
    assert ap_attr.max_sleeve_nav_move_24h_pct == 1.85

    # EvmPoolArbOpportunityModel, GatesDiagnosticsResponse, LiveArbSpreadRowModel
    evm = EvmPoolArbOpportunityModel(executable=False, execution_blocked_reason="high_rpc_latency")
    assert evm.execution_blocked_reason == "high_rpc_latency"

    gates = GatesDiagnosticsResponse(
        window="24h",
        top_rejected=[{"symbol": "SOL", "entry_apr_pct": 25.0, "gate_class": "safety"}],
    )
    assert gates.top_rejected[0].gate_class == "safety"
    assert gates.top_rejected[0].entry_apr_pct == 25.0

    spread_row = LiveArbSpreadRowModel(
        coin="ETH",
        venue="okx:aster",
        leg_a_venue="okx",
        leg_a_label="OKX",
        leg_b_venue="aster",
        leg_b_label="Aster",
        oi_missing=False,
        hl_oi_missing=False,
        venue_oi_missing=True,
        hl_open_interest_usd=50_000_000.0,
        venue_open_interest_usd=None,
    )
    assert spread_row.venue_oi_missing is True
    assert spread_row.venue_open_interest_usd is None

    # AlphaPaperStateModel
    alpha = AlphaPaperStateModel(cum_price_pnl_usd=312.5)
    assert alpha.cum_price_pnl_usd == 312.5
