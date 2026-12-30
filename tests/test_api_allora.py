"""Unit tests for read-only Allora status API builder and ``GET /api/v1/allora/status``."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
import pytest

from hl_quant.api import allora as allora_api
from hl_quant.api.app import create_app


@pytest.fixture(autouse=True)
def _reset_allora_cache_and_env(monkeypatch: pytest.MonkeyPatch) -> None:
    allora_api.clear_allora_status_cache()
    for key in (
        "HL_ALLORA_NETWORK",
        "HL_ALLORA_REST_URL",
        "HL_ALLORA_WATCH_ADDRESSES",
        "HL_ALLORA_CACHE_TTL_S",
    ):
        monkeypatch.delenv(key, raising=False)


def test_parse_watch_addresses_formats() -> None:
    per_topic, default_addr = allora_api.parse_watch_addresses(
        "allo1defaultworker00001, BTC=allo1btcworker00001, ETH_15M_VOL=allo1ethworker00001"
    )
    assert default_addr == "allo1defaultworker00001"
    assert per_topic == {
        "BTC_15M_VOL": "allo1btcworker00001",
        "ETH_15M_VOL": "allo1ethworker00001",
    }

    per_topic_json, default_json = allora_api.parse_watch_addresses(
        json.dumps(
            {
                "BTC": "allo1btcjson000001",
                "SOL_15M_VOL": "allo1soljson000001",
                "default": "allo1defjson000001",
                "bad": "not-an-allora-address'; DROP TABLE",
            }
        )
    )
    assert default_json == "allo1defjson000001"
    assert per_topic_json == {
        "BTC_15M_VOL": "allo1btcjson000001",
        "SOL_15M_VOL": "allo1soljson000001",
    }


def test_unconfigured_returns_available_false(tmp_path: Path) -> None:
    payload = allora_api.build_allora_status_payload(tmp_path, hours=12.0)
    assert payload["available"] is False
    assert payload["status"] == "unconfigured"
    assert payload["network"] == "testnet"
    assert len(payload["topics"]) == 4
    assert payload["summary"]["topics_watched"] == 0


def test_local_state_only_returns_forecasts_without_onchain_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    called = False

    def _boom(*args: Any, **kwargs: Any) -> dict[str, Any]:
        nonlocal called
        called = True
        raise AssertionError("should not query onchain without watch address")

    monkeypatch.setattr(allora_api, "query_onchain_submissions", _boom)

    state_dir = tmp_path / "hl_allora"
    models_dir = state_dir / "models"
    models_dir.mkdir(parents=True)
    (state_dir / "state.json").write_text(
        json.dumps(
            {
                "topics": {
                    "BTC_15M_VOL": {
                        "pred_15m_vol": 0.0042,
                        "predicted_at_utc": "2026-12-30T12:00:00Z",
                        "model_r2_oos": 0.31,
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    (models_dir / "ETH_15M_VOL.json").write_text(
        json.dumps({"nonlinear_backend": "lightgbm", "oos_metrics": {"r2": 0.24, "qlike": 0.12}}),
        encoding="utf-8",
    )

    payload = allora_api.build_allora_status_payload(tmp_path, hours=12.0)
    assert not called
    assert payload["available"] is True
    assert payload["status"] == "local_only"
    assert payload["local_state_present"] is True
    by_asset = {t["asset"]: t for t in payload["topics"]}
    assert by_asset["BTC"]["pred_15m_vol"] == pytest.approx(0.0042)
    assert by_asset["BTC"]["model_r2_oos"] == pytest.approx(0.31)
    assert by_asset["ETH"]["model_r2_oos"] == pytest.approx(0.24)
    assert by_asset["ETH"]["nonlinear_backend"] == "lightgbm"


def test_watch_addresses_ttl_cache_and_stale_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HL_ALLORA_WATCH_ADDRESSES", "BTC=allo1btcworker00001")
    monkeypatch.setenv("HL_ALLORA_CACHE_TTL_S", "30")

    calls = 0
    fake_now = [1000.0]
    monkeypatch.setattr(allora_api.time, "monotonic", lambda: fake_now[0])

    def _fake_query(cfg: Any, specs: Any, **kwargs: Any) -> dict[str, Any]:
        nonlocal calls
        calls += 1
        assert kwargs["max_pages"] == 2
        assert kwargs["timeout_s"] == 4.0
        assert kwargs["retries"] == 0
        if calls == 1:
            return {
                "queried_at_utc": "2026-12-30T12:00:00Z",
                "topics": [
                    {
                        "name": "BTC_15M_VOL",
                        "asset": "BTC",
                        "topic_id": 79,
                        "worker_address": "allo1btcworker00001",
                        "confirmed_txs": 10,
                        "failed_txs": 1,
                        "confirmed_unique_nonces": 10,
                        "latest_confirmed_nonce": 555001,
                        "latest_confirmed_at_utc": "2026-12-30T11:58:00Z",
                        "confirmed_per_hour": 0.83,
                        "truncated": False,
                    }
                ],
            }
        raise TimeoutError("upstream timeout")

    monkeypatch.setattr(allora_api, "query_onchain_submissions", _fake_query)

    first = allora_api.build_allora_status_payload(tmp_path, hours=12.0)
    assert calls == 1
    assert first["available"] is True
    assert first["status"] == "ok"
    assert first["stale"] is False
    assert first["summary"]["confirmed_txs"] == 10
    assert first["summary"]["failed_txs"] == 1

    # Within TTL -> cache hit, no extra REST call.
    fake_now[0] = 1015.0
    second = allora_api.build_allora_status_payload(tmp_path, hours=12.0)
    assert calls == 1
    assert second["summary"]["confirmed_txs"] == 10

    # Past TTL but within stale fallback window -> upstream fails, serves stale degraded copy.
    fake_now[0] = 1045.0
    third = allora_api.build_allora_status_payload(tmp_path, hours=12.0)
    assert calls == 2
    assert third["available"] is True
    assert third["status"] == "degraded"
    assert third["stale"] is True
    assert third["summary"]["confirmed_txs"] == 10

    # Immediate follow-up 1s later hits retry-after backoff -> zero extra upstream call.
    fake_now[0] = 1046.0
    fourth = allora_api.build_allora_status_payload(tmp_path, hours=12.0)
    assert calls == 2
    assert fourth["status"] == "degraded"
    assert fourth["stale"] is True
    assert fourth["summary"]["confirmed_txs"] == 10

    # After backoff window (min(ttl=30, 60) = 30s) expires, upstream is retried once.
    fake_now[0] = 1080.0
    fifth = allora_api.build_allora_status_payload(tmp_path, hours=12.0)
    assert calls == 3
    assert fifth["status"] == "degraded"
    assert fifth["stale"] is True


def test_endpoint_route_serves_allora_status_and_no_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HL_ALLORA_WATCH_ADDRESSES", "allo1watchworker0001")

    def _timeout_query(cfg: Any, specs: Any, **kwargs: Any) -> dict[str, Any]:
        return {
            "queried_at_utc": "2026-12-30T12:00:00Z",
            "topics": [
                {
                    "name": spec.name,
                    "asset": spec.asset,
                    "topic_id": spec.topic_id_for(cfg.network),
                    "worker_address": "allo1watchworker0001",
                    "confirmed_txs": 0,
                    "failed_txs": 0,
                    "confirmed_unique_nonces": 0,
                    "confirmed_per_hour": 0.0,
                    "query_error": "secret internal error",
                }
                for spec in specs
            ],
        }

    monkeypatch.setattr(allora_api, "query_onchain_submissions", _timeout_query)

    app = create_app(data_root=tmp_path, build_sha="test-allora", warmup=False)
    client = TestClient(app)
    resp = client.get("/api/v1/allora/status?hours=12")
    assert resp.status_code == 200
    assert resp.headers.get("cache-control") == "no-store"
    body = resp.json()
    assert body["available"] is True
    assert body["status"] == "degraded"
    assert all(t["query_error"] == "onchain_query_failed" for t in body["topics"])


def test_single_flight_coalesces_concurrent_cold_requests(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from concurrent.futures import ThreadPoolExecutor
    import threading
    import time as real_time

    monkeypatch.setenv("HL_ALLORA_WATCH_ADDRESSES", "BTC=allo1btcworker00001")
    monkeypatch.setenv("HL_ALLORA_CACHE_TTL_S", "60")

    calls = 0
    calls_lock = threading.Lock()
    entered = threading.Event()

    def _slow_query(cfg: Any, specs: Any, **kwargs: Any) -> dict[str, Any]:
        nonlocal calls
        with calls_lock:
            calls += 1
        entered.set()
        real_time.sleep(0.15)
        return {
            "queried_at_utc": "2026-12-30T12:00:00Z",
            "topics": [
                {
                    "name": "BTC_15M_VOL",
                    "asset": "BTC",
                    "topic_id": 79,
                    "worker_address": "allo1btcworker00001",
                    "confirmed_txs": 4,
                    "failed_txs": 0,
                    "confirmed_unique_nonces": 4,
                    "confirmed_per_hour": 0.33,
                    "truncated": False,
                }
            ],
        }

    monkeypatch.setattr(allora_api, "query_onchain_submissions", _slow_query)

    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [
            pool.submit(allora_api.build_allora_status_payload, tmp_path, hours=12.0)
            for _ in range(4)
        ]
        results = [f.result(timeout=5.0) for f in futures]

    assert entered.is_set()
    assert calls == 1
    assert all(r["available"] is True and r["summary"]["confirmed_txs"] == 4 for r in results)


def test_hung_onchain_refresh_hits_deadline_and_returns_stale_degraded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import threading

    monkeypatch.setenv("HL_ALLORA_WATCH_ADDRESSES", "BTC=allo1btcworker00001")
    monkeypatch.setenv("HL_ALLORA_CACHE_TTL_S", "30")
    monkeypatch.setattr(allora_api, "DEFAULT_REFRESH_DEADLINE_S", 0.08)

    fake_now = [1000.0]
    monkeypatch.setattr(allora_api.time, "monotonic", lambda: fake_now[0])

    release = threading.Event()
    calls = 0

    def _query(cfg: Any, specs: Any, **kwargs: Any) -> dict[str, Any]:
        nonlocal calls
        calls += 1
        if calls == 1:
            return {
                "queried_at_utc": "2026-12-30T12:00:00Z",
                "topics": [
                    {
                        "name": "BTC_15M_VOL",
                        "asset": "BTC",
                        "topic_id": 79,
                        "worker_address": "allo1btcworker00001",
                        "confirmed_txs": 7,
                        "failed_txs": 0,
                        "confirmed_unique_nonces": 7,
                        "confirmed_per_hour": 0.58,
                        "truncated": False,
                    }
                ],
            }
        release.wait(timeout=2.0)
        return {"queried_at_utc": "2026-12-30T12:05:00Z", "topics": []}

    monkeypatch.setattr(allora_api, "query_onchain_submissions", _query)

    try:
        first = allora_api.build_allora_status_payload(tmp_path, hours=12.0)
        assert first["status"] == "ok"
        assert first["summary"]["confirmed_txs"] == 7

        fake_now[0] = 1040.0
        second = allora_api.build_allora_status_payload(tmp_path, hours=12.0)
        assert calls == 2
        assert second["available"] is True
        assert second["status"] == "degraded"
        assert second["stale"] is True
        assert second["summary"]["confirmed_txs"] == 7
    finally:
        release.set()
