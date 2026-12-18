"""Liveness must not queue behind the AnyIO threadpool that runs the heavy sync routes."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import inspect
from pathlib import Path
import threading
import time
from typing import Any

from fastapi.routing import APIRoute
from fastapi.testclient import TestClient
import pytest

import hl_quant.api.app as api_app
from hl_quant.api.app import create_app
from hl_quant.api.routers.system import DataRootProbe

# AnyIO's default thread limiter admits 40 concurrent sync handlers per event loop.
_POOL_TOKENS = 40


def test_liveness_and_build_info_handlers_are_coroutines(tmp_path: Path) -> None:
    app = create_app(data_root=tmp_path, warmup=False)
    endpoints = {r.path: r.endpoint for r in app.routes if isinstance(r, APIRoute)}
    for path in ("/healthz", "/api/v1/healthz", "/build-info.json", "/api/v1/build-info.json"):
        assert inspect.iscoroutinefunction(endpoints[path]), path


def test_healthz_answers_while_the_threadpool_is_saturated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    release = threading.Event()
    entered = threading.Semaphore(0)

    def _blocked(_root: Path) -> dict[str, Any]:
        entered.release()
        release.wait(30)
        return {"blocked": False}

    # One request blocks in the builder; the others wait on its single-flight lock, each holding a pool thread.
    monkeypatch.setattr(api_app, "build_v2_architecture_payload", _blocked)
    app = create_app(data_root=tmp_path, warmup=False)
    hog_count = _POOL_TOKENS + 5
    with TestClient(app) as client, ThreadPoolExecutor(max_workers=hog_count + 2) as callers:
        try:
            hogs = [callers.submit(client.get, "/api/v1/v2/architecture") for _ in range(hog_count)]
            # Wait until the pool is full: the first request reaches the builder and the rest queue
            # behind its single-flight lock or the limiter.
            assert entered.acquire(timeout=10)
            time.sleep(0.3)
            # A sync route now cannot get a thread...
            sync_probe = callers.submit(client.get, "/api/v1/metamodel/positions")
            time.sleep(0.5)
            assert not sync_probe.done(), "threadpool was not saturated; the test would prove nothing"
            # ...while liveness and build info still answer promptly on the event loop.
            for path in ("/api/v1/healthz", "/healthz", "/api/v1/build-info.json"):
                started = time.monotonic()
                resp = callers.submit(client.get, path).result(timeout=5)
                assert resp.status_code == 200
                # Generous bound for loaded CI runners; with a sync handler the call never returns before release.
                assert time.monotonic() - started < 2.0, path
        finally:
            release.set()
        assert all(f.result(timeout=30).status_code == 200 for f in hogs)
        assert sync_probe.result(timeout=30).status_code == 200


def test_data_root_probe_caches_the_stat_for_its_ttl(tmp_path: Path) -> None:
    now = {"t": 0.0}
    root = tmp_path / "data"
    probe = DataRootProbe(root, ttl_s=5.0, clock=lambda: now["t"])
    assert probe.exists() is False
    root.mkdir()
    now["t"] = 4.9
    assert probe.exists() is False
    now["t"] = 5.0
    assert probe.exists() is True


def test_healthz_payload_is_unchanged(tmp_path: Path) -> None:
    client = TestClient(create_app(data_root=tmp_path, build_sha="hz", warmup=False))
    resp = client.get("/api/v1/healthz")
    assert resp.headers["cache-control"] == "no-store"
    assert resp.json() == {"status": "ok", "service": "hl-backend", "sha": "hz", "data_root_exists": True}
    missing = TestClient(create_app(data_root=tmp_path / "nope", build_sha="hz", warmup=False))
    assert missing.get("/healthz").json()["status"] == "degraded"
