"""Regression tests for bounded-window analytics SWR and heartbeat-independent /metrics diagnostics."""

from __future__ import annotations

import json
from pathlib import Path
import threading
from typing import Any

from fastapi.testclient import TestClient

import hl_quant.api.app as api_app_mod
from hl_quant.api.app import create_app


def _fake_analytics_factory(calls: list[str], gate: threading.Event | None = None):
    def _fake(_root: Path, **kwargs: Any) -> dict[str, Any]:
        win = str(kwargs.get("window", "itd"))
        calls.append(win)
        if gate is not None and len(calls) > 1:
            assert gate.wait(5.0)
        return {"window": win, "generation": len(calls), "leaderboard": [], "curves": {}}

    return _fake


def test_bounded_analytics_window_serves_stale_snapshot_while_refreshing(tmp_path: Path, monkeypatch) -> None:
    now = {"t": 1_800_000_000.0}
    monkeypatch.setattr(api_app_mod.time, "time", lambda: now["t"])
    calls: list[str] = []
    gate = threading.Event()
    monkeypatch.setattr(api_app_mod, "build_desk_analytics_payload", _fake_analytics_factory(calls, gate))

    # warmup=True enables stale-while-revalidate; the lifespan warm loop does not run without a context manager.
    client = TestClient(create_app(data_root=tmp_path, build_sha="swr", warmup=True))
    first = client.get("/api/v1/analytics?window=24h")
    assert first.status_code == 200
    assert first.json() == {"window": "24h", "generation": 1, "leaderboard": [], "curves": {}}
    assert calls == ["24h"]

    # The 120s window version expires: the request must not block on the rebuild.
    now["t"] += 125.0
    stale = client.get("/api/v1/analytics?window=24h")
    assert stale.status_code == 200
    assert stale.json()["generation"] == 1
    # A stale body keeps its own validator, never the newer version's ETag.
    assert stale.headers["etag"] == first.headers["etag"]

    gate.set()
    for t in threading.enumerate():
        if t.name == "hl-api-an-swr":
            t.join(5.0)
    assert calls == ["24h", "24h"]
    fresh = client.get("/api/v1/analytics?window=24h", headers={"If-None-Match": first.headers["etag"]})
    assert fresh.status_code == 200
    assert fresh.json()["generation"] == 2
    assert fresh.headers["etag"] != first.headers["etag"]
    assert client.get("/api/v1/analytics?window=24h", headers={"If-None-Match": fresh.headers["etag"]}).status_code == 304


def test_bounded_analytics_windows_are_independent_and_epoch_requests_bypass_swr(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(api_app_mod.time, "time", lambda: 1_800_000_000.0)
    calls: list[str] = []
    monkeypatch.setattr(api_app_mod, "build_desk_analytics_payload", _fake_analytics_factory(calls))
    client = TestClient(create_app(data_root=tmp_path, build_sha="swr", warmup=True))

    for path in (
        "/api/v1/analytics?window=7d",
        "/api/v1/analytics?window=since_deploy",
        "/api/v1/analytics?window=7d",
        "/api/v1/analytics?window=since_deploy&epoch_id=ep-1",
    ):
        r = client.get(path)
        assert r.status_code == 200
        assert r.headers["cache-control"] == "no-store"
    assert calls == ["7d", "since_deploy", "since_deploy"]


def _write_json(path: Path, doc: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc), encoding="utf-8")


def test_metrics_diagnostics_bundle_survives_worker_heartbeat_rewrites(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(api_app_mod.time, "time", lambda: 1_800_000_005.0)
    _write_json(tmp_path / "hl_worker_status.json", {"service": "hl-worker", "heartbeat_utc": "2027-01-15T08:00:00Z"})
    diag_calls = 0
    orig_diag = api_app_mod.build_metrics_diagnostics_bundle

    def _counted_diag(root: Path, **kwargs: Any) -> dict[str, Any]:
        nonlocal diag_calls
        diag_calls += 1
        return orig_diag(root, **kwargs)

    monkeypatch.setattr(api_app_mod, "build_metrics_diagnostics_bundle", _counted_diag)
    client = TestClient(create_app(data_root=tmp_path, build_sha="diag", warmup=False))

    assert client.get("/api/v1/metrics").status_code == 200
    assert diag_calls == 1
    for i in range(3):
        _write_json(
            tmp_path / "hl_worker_status.json",
            {"service": "hl-worker", "heartbeat_utc": f"2027-01-15T08:00:{15 * (i + 1):02d}Z", "pad": "x" * (i + 1)},
        )
        r = client.get("/api/v1/metrics")
        assert r.status_code == 200
        assert "hl_metrics_render_errors 0" in r.text
    assert diag_calls == 1

    # A strategy artifact change still invalidates the bundle.
    _write_json(tmp_path / "hl_boros_paper" / "state.json", {"equity_usd": 1000.0, "cum_costs_usd": 1.0})
    assert client.get("/api/v1/metrics").status_code == 200
    assert diag_calls == 2
