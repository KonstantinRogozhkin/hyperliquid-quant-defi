"""Regression tests for fast /api/v1/overview boot, payload slimming, YAML caching, and SWR."""

from __future__ import annotations

import json
from pathlib import Path
import time

from fastapi.testclient import TestClient

from hl_quant.api.app import create_app
from hl_quant.common.config_loader import load_yaml_config


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_overview_strips_engine_internal_ring_buffers_preserving_contract(tmp_path: Path) -> None:
    _write_json(
        tmp_path / "hl_cex_dex_paper" / "state.json",
        {
            "equity_usd": 50_123.45,
            "spread_history_by_key": {"SOL@bybit:short_hl": [12.3] * 100},
            "recent_gate_rejections": [{"reason": "payback_gate"}],
            "positions": {
                "SOL@bybit": {
                    "coin": "SOL",
                    "notional_usd": 5000.0,
                    "timeline_snapshots": [{"ts_ms": 1, "px_long": 100.0, "px_short": 100.1}] * 50,
                }
            },
        },
    )
    _write_json(
        tmp_path / "hl_spot_perp_paper" / "state.json",
        {
            "equity_usd": 40_000.0,
            "funding_history_by_symbol": {"BTC": [0.0001] * 100},
            "positions": {},
        },
    )
    _write_json(
        tmp_path / "hl_mm_paper_queue" / "summary.json",
        {
            "mode": "paper",
            "equity_usd": 10_000.0,
            "summaries": {
                "BTC": {
                    "coin": "BTC",
                    "fills_count": 5,
                    "quote_lifetimes_ms": [120] * 50,
                    "tkan_inference_latencies_us": [42] * 50,
                    "pending_60s_markouts": [{"ts": 1}] * 10,
                    "tkan_state": {"buf": [0.1] * 20},
                    "model_challengers": {"ridge": {"ic": 0.01}},
                }
            },
        },
    )
    app = create_app(data_root=tmp_path, warmup=False)
    client = TestClient(app)

    res = client.get("/api/v1/overview")
    assert res.status_code == 200
    body = res.json()

    cx = body["cex_dex_paper"]
    assert cx["equity_usd"] == 50_123.45
    assert "spread_history_by_key" not in cx
    assert cx["recent_gate_rejections"] == [{"reason": "payback_gate"}]
    assert cx["positions"]["SOL@bybit"]["notional_usd"] == 5000.0
    assert "timeline_snapshots" not in cx["positions"]["SOL@bybit"]

    sp = body["spot_perp_paper"]
    assert sp["equity_usd"] == 40_000.0
    assert "funding_history_by_symbol" not in sp

    assert "hip3_paper_ticks" not in body
    assert "spot_perp_paper_ticks" not in body

    mm_btc = body["mm_paper_queue"]["summaries"]["BTC"]
    assert mm_btc["fills_count"] == 5
    for heavy_k in ("quote_lifetimes_ms", "tkan_inference_latencies_us", "pending_60s_markouts", "tkan_state", "model_challengers"):
        assert heavy_k not in mm_btc


def test_overview_and_doctor_share_cached_24h_payload(tmp_path: Path, monkeypatch) -> None:
    import hl_quant.api.app as api_app

    calls = 0
    orig = api_app.build_doctor_diagnostics_payload

    def counting_doctor(*args, **kwargs):
        nonlocal calls
        calls += 1
        return orig(*args, **kwargs)

    from hl_quant import hl_telemetry_diagnostics as telemetry
    from hl_quant.diagnostics.telemetry import deploy_epochs

    epoch_calls = 0
    compare = telemetry.compute_deploy_epoch_comparison

    def counting_comparison(*args, **kwargs):
        nonlocal epoch_calls
        epoch_calls += 1
        return compare(*args, **kwargs)

    from types import SimpleNamespace
    import time as _time

    monkeypatch.setattr("hl_quant.api.context.time", SimpleNamespace(time=lambda: 1_796_000_100.0, monotonic=_time.monotonic))
    # The API router resolves the name on the facade, the Doctor payload in the owning module.
    monkeypatch.setattr(telemetry, "compute_deploy_epoch_comparison", counting_comparison)
    monkeypatch.setattr(deploy_epochs, "compute_deploy_epoch_comparison", counting_comparison)
    monkeypatch.setattr(api_app, "build_doctor_diagnostics_payload", counting_doctor)
    app = create_app(data_root=tmp_path, warmup=False)
    client = TestClient(app)

    overview = client.get("/api/v1/overview").raise_for_status().json()
    filtered = client.get("/api/v1/overview?include=scheduler").raise_for_status().json()
    metrics = client.get("/api/v1/metrics").raise_for_status()
    assert "hl_metrics_render_errors 0" in metrics.text
    assert filtered["system_health_flags"] == overview["system_health_flags"]
    assert (calls, epoch_calls) == (1, 0)

    doctor = client.get("/api/v1/diagnostics/doctor").raise_for_status().json()
    assert doctor["summary"] == overview["system_health_flags"]["summary"]
    assert isinstance(doctor["deploy_epochs"], dict)
    assert (calls, epoch_calls) == (1, 1)
    other = client.get("/api/v1/diagnostics/doctor?window=7d").raise_for_status().json()
    assert other["deploy_epochs"] == doctor["deploy_epochs"]
    assert (calls, epoch_calls) == (2, 1)


def test_yaml_config_cache_returns_isolated_copies_and_invalidates_on_change(tmp_path: Path) -> None:
    cfg = tmp_path / "sample.yaml"
    cfg.write_text("alpha:\n  value: 1\n", encoding="utf-8")

    first = load_yaml_config(cfg)
    assert first == {"alpha": {"value": 1}}
    # Mutating the returned dict must never corrupt the cache
    first["alpha"]["value"] = 999
    second = load_yaml_config(cfg)
    assert second == {"alpha": {"value": 1}}

    # Modifying the file (different size/mtime) invalidates the cache
    cfg.write_text("alpha:\n  value: 222\n", encoding="utf-8")
    third = load_yaml_config(cfg)
    assert third == {"alpha": {"value": 222}}


def test_overview_swr_serves_warm_snapshot_and_refreshes_in_background(tmp_path: Path) -> None:
    ws_path = tmp_path / "hl_worker_status.json"
    _write_json(ws_path, {"status": "ok", "heartbeat_ts": 1000, "jobs": []})

    app = create_app(data_root=tmp_path, warmup=True)
    with TestClient(app) as client:
        # Wait briefly for startup warmup to populate overview_response_cache
        r1 = client.get("/api/v1/overview")
        assert r1.status_code == 200
        etag1 = r1.headers["etag"]
        assert r1.json()["worker_status"]["heartbeat_ts"] == 1000

        # Mutate hl_worker_status.json (different size + mtime)
        time.sleep(0.02)
        _write_json(ws_path, {"status": "ok", "heartbeat_ts": 200000, "jobs": []})

        # Immediate SWR request returns 200 without blocking (either warm etag1 or refreshed etag2)
        r2 = client.get("/api/v1/overview")
        assert r2.status_code == 200

        # Background refresh converges to new heartbeat_ts quickly
        deadline = time.monotonic() + 5.0
        refreshed = False
        while time.monotonic() < deadline:
            r3 = client.get("/api/v1/overview")
            if r3.json()["worker_status"]["heartbeat_ts"] == 200000 and r3.headers["etag"] != etag1:
                refreshed = True
                break
            time.sleep(0.05)
        assert refreshed, "background SWR refresh did not converge to updated worker_status"
