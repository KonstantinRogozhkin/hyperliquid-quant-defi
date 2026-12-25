"""Regression tests of the 2026-12-25 audit: latency and caching of the read-only API."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import threading
import time
from typing import Any

from fastapi.testclient import TestClient
import pytest

from hl_quant import hl_promoted_alpha_pool as pool
from hl_quant.api import app as api_app
from hl_quant.api.app import create_app
from hl_quant.api.background_refresh import BackgroundRefresher
from hl_quant.common import strategy_guard

_MODEL = "def generate_weights(market, config):\n    return market.close * 0.0\n"


def _write_json(path: Path, doc: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc), encoding="utf-8")


def _server(root: Path) -> TestClient:
    """An app in server mode (stale copies allowed). Without ``with`` its warmup loop never starts."""
    return TestClient(create_app(data_root=root, build_sha="dec25", warmup=True))


def _wait_refreshed() -> None:
    for t in threading.enumerate():
        if t.name.startswith("hl-api-"):
            t.join(10.0)


# --------------------------------------------------------------------------- api-1: model registry


def _registry(base: Path, source: str) -> None:
    sha = hashlib.sha256(source.encode()).hexdigest()
    (base / "models" / "hl_aaaa1111").mkdir(parents=True, exist_ok=True)
    (base / "models" / "hl_aaaa1111" / "strategy.py").write_text(source, encoding="utf-8")
    _write_json(base / "registry.json", {"models": [{"public_id": "hl_aaaa1111", "code_sha256": sha, "status": "retired"}]})


def test_registry_reload_checks_an_unchanged_model_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    checked: list[str] = []
    real = strategy_guard.validate_strategy_source
    monkeypatch.setattr(strategy_guard, "validate_strategy_source", lambda src: (checked.append(src), real(src))[1])
    strategy_guard.validate_strategy_source_once.cache_clear()
    _registry(tmp_path, _MODEL)
    for _ in range(3):
        reg = pool.load_promoted_alpha_registry(tmp_path)
        assert [m.public_id for m in reg.models] == ["hl_aaaa1111"] and reg.integrity_errors == ()
    assert checked == [_MODEL]

    # New code is a new check, and a rejected model stays rejected on every reload.
    _registry(tmp_path, "import os\n" + _MODEL)
    for _ in range(2):
        reg = pool.load_promoted_alpha_registry(tmp_path)
        assert reg.models == () and "ast_rejected" in reg.integrity_errors[0]
    strategy_guard.validate_strategy_source_once.cache_clear()


# --------------------------------------------------------------------------- ext:P1-1: stale copies, one rebuild at a time


def test_background_rebuilds_run_one_at_a_time_and_once_per_key() -> None:
    refresher = BackgroundRefresher()
    running: list[str] = []
    overlap: list[list[str]] = []
    runs: list[str] = []
    release = threading.Event()

    def job(key: str) -> None:
        running.append(key)
        overlap.append(list(running))
        assert release.wait(5.0)
        runs.append(key)
        running.remove(key)

    for key in ("a", "b", "a", "b", "c"):
        refresher.start(key, lambda key=key: job(key))
    release.set()
    _wait_refreshed()
    assert sorted(runs) == ["a", "b", "c"]
    assert all(len(seen) == 1 for seen in overlap)
    refresher.start("a", lambda: job("a"))
    _wait_refreshed()
    assert runs.count("a") == 2


class _Slow:
    """A payload builder that counts its builds and blocks from the second one on."""

    def __init__(self) -> None:
        self.calls = 0
        self.gate = threading.Event()

    def __call__(self, *_args: Any, **_kwargs: Any) -> dict[str, Any]:
        self.calls += 1
        if self.calls > 1:
            assert self.gate.wait(10.0)
        return {"generation": self.calls}


@pytest.mark.parametrize(
    ("path", "builder"),
    [
        ("/api/v1/autopilot/attribution", "build_autopilot_attribution_payload"),
        ("/api/v1/risk/stress", "build_risk_stress_payload"),
        ("/api/v1/payback", "build_payback_payload"),
    ],
)
def test_heavy_route_answers_with_the_last_copy_while_it_rebuilds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, path: str, builder: str
) -> None:
    slow = _Slow()
    monkeypatch.setattr(api_app, builder, slow)
    client = _server(tmp_path)
    first = client.get(path)
    assert first.json()["generation"] == 1

    _write_json(tmp_path / "hl_boros" / "snapshot.json", {"markets": []})
    result: dict[str, Any] = {}
    caller = threading.Thread(target=lambda: result.update(r=client.get(path)), daemon=True)
    caller.start()
    caller.join(5.0)
    slow.gate.set()
    assert "r" in result, "the request waited for the rebuild"
    # An older body never carries the validator of the current files.
    assert result["r"].json()["generation"] == 1 and "etag" not in result["r"].headers
    _wait_refreshed()
    assert client.get(path).json()["generation"] == 2


def test_doctor_serves_only_its_own_window_and_epoch_from_the_last_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    built: list[str] = []
    real = api_app.build_doctor_diagnostics_payload

    def doctor(*args: Any, **kwargs: Any) -> dict[str, Any]:
        built.append(kwargs["window"])
        return {**real(*args, **kwargs), "generated_at_utc": f"build-{len(built)}"}

    monkeypatch.setattr(api_app, "build_doctor_diagnostics_payload", doctor)
    epoch = tmp_path / "deploy_epoch.json"
    _write_json(epoch, {"epoch_id": "e1", "build_sha": "e1", "cutoff_ms": 1_000})
    client = _server(tmp_path)
    url = "/api/v1/diagnostics/doctor?window="
    day = client.get(url + "24h").json()
    week = client.get(url + "7d").json()
    assert (day["window"], week["window"]) == ("24h", "7d")

    _write_json(tmp_path / "hl_boros" / "snapshot.json", {"markets": []})
    stale = client.get(url + "24h")
    assert stale.json()["generated_at_utc"] == day["generated_at_utc"]
    _wait_refreshed()
    assert client.get(url + "24h").json()["generated_at_utc"] != day["generated_at_utc"]

    # A new release is another epoch: its first answer is built, whatever copy is left.
    before = client.get(url + "24h").json()["generated_at_utc"]
    _write_json(epoch, {"epoch_id": "e2", "build_sha": "e2", "cutoff_ms": 2_000})
    assert client.get(url + "24h").json()["generated_at_utc"] != before


def test_analytics_of_a_past_epoch_is_never_served_as_the_current_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    epoch = tmp_path / "deploy_epoch.json"

    def analytics(_root: Path, **_kwargs: Any) -> dict[str, Any]:
        return {"epoch": json.loads(epoch.read_text(encoding="utf-8"))["epoch_id"]}

    monkeypatch.setattr(api_app, "build_desk_analytics_payload", analytics)
    _write_json(epoch, {"epoch_id": "e1", "cutoff_ms": 1_000})
    client = _server(tmp_path)
    url = "/api/v1/analytics?window=since_deploy"
    assert client.get(url).json() == {"epoch": "e1"}
    _write_json(epoch, {"epoch_id": "e2", "cutoff_ms": 2_000})
    assert client.get(url).json() == {"epoch": "e2"}


def test_last_copy_is_not_served_after_its_limit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from hl_quant.api import subroute_cache

    calls = [0]

    def stress(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        calls[0] += 1
        return {"generation": calls[0]}

    monkeypatch.setattr(api_app, "build_risk_stress_payload", stress)
    client = _server(tmp_path)
    assert client.get("/api/v1/risk/stress").json()["generation"] == 1
    real = time.monotonic
    monkeypatch.setattr(
        subroute_cache, "time", type("_T", (), {"monotonic": staticmethod(lambda: real() + 301.0)})
    )
    _write_json(tmp_path / "hl_boros" / "snapshot.json", {"markets": []})
    assert client.get("/api/v1/risk/stress").json()["generation"] == 2


# --------------------------------------------------------------------------- prod-api-9: /overview?include=


def test_overview_subset_is_cut_from_the_last_full_copy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    gate = threading.Event()
    builds = [0]
    real = api_app.collect_dashboard_payload

    def collect(*args: Any, **kwargs: Any) -> dict[str, Any]:
        builds[0] += 1
        if builds[0] > 1:
            assert gate.wait(10.0)
        return {**real(*args, **kwargs), "generation": builds[0]}

    monkeypatch.setattr(api_app, "collect_dashboard_payload", collect)
    client = _server(tmp_path)
    url = "/api/v1/overview?include=summary,generation"
    assert client.get("/api/v1/overview").json()["generation"] == 1
    first = client.get(url)
    assert first.json()["generation"] == 1 and first.headers["etag"] != client.get("/api/v1/overview").headers["etag"]

    _write_json(tmp_path / "hl_boros" / "snapshot.json", {"markets": []})
    result: dict[str, Any] = {}

    def call() -> None:
        result["subset"] = client.get(url)
        result["repeat"] = client.get(url, headers={"If-None-Match": first.headers["etag"]})

    caller = threading.Thread(target=call, daemon=True)
    caller.start()
    caller.join(5.0)
    gate.set()
    assert "repeat" in result, "the home page waited for the rebuild"
    # The older subset keeps its own validator, so a page that holds it gets a 304.
    assert result["subset"].json()["generation"] == 1
    assert result["subset"].headers["etag"] == first.headers["etag"]
    assert result["repeat"].status_code == 304
    _wait_refreshed()
    fresh = client.get(url, headers={"If-None-Match": first.headers["etag"]})
    assert fresh.status_code == 200 and fresh.json()["generation"] == 2


# --------------------------------------------------------------------------- prod-host-5 / api-1: /metrics


def _metric(body: str, name: str) -> str:
    return next(line for line in body.splitlines() if line.startswith(name + " ") or line.startswith(name + "{"))


def test_metrics_scrape_does_not_wait_for_the_rebuild(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    gate = threading.Event()
    renders = [0]
    real = api_app.render_prometheus_metrics

    def render(*args: Any, include_v2_architecture: bool = True, **kwargs: Any) -> str:
        renders[0] += 1
        if renders[0] > 1:
            assert gate.wait(10.0)
        body = real(*args, include_v2_architecture=include_v2_architecture, **kwargs)
        return body + f"# TYPE hl_test_generation gauge\nhl_test_generation {renders[0]}\n"

    monkeypatch.setattr(api_app, "render_prometheus_metrics", render)
    status = tmp_path / "hl_worker_status.json"
    _write_json(status, {"service": "hl-worker", "heartbeat_utc": "2026-12-25 10:00:00 UTC", "jobs": []})
    client = _server(tmp_path)
    assert _metric(client.get("/metrics").text, "hl_test_generation").endswith(" 1")

    _write_json(tmp_path / "hl_boros" / "snapshot.json", {"markets": []})
    _write_json(status, {"service": "hl-worker", "heartbeat_utc": "2026-12-25 10:00:15 UTC", "jobs": [], "pad": 1})
    result: dict[str, str] = {}
    caller = threading.Thread(target=lambda: result.update(body=client.get("/metrics").text), daemon=True)
    caller.start()
    caller.join(5.0)
    gate.set()
    assert "body" in result, "the scrape waited for the rebuild"
    assert _metric(result["body"], "hl_test_generation").endswith(" 1")
    assert _metric(result["body"], "hl_metrics_render_errors") == "hl_metrics_render_errors 0"
    _wait_refreshed()
    assert _metric(client.get("/metrics").text, "hl_test_generation").endswith(" 2")


def test_public_scrape_never_gets_the_body_of_an_authorized_one(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[bool] = []
    real = api_app.render_prometheus_metrics

    def render(overview: Any, *args: Any, include_v2_architecture: bool = True, **kwargs: Any) -> str:
        seen.append(include_v2_architecture)
        return real(overview, *args, include_v2_architecture=include_v2_architecture, **kwargs)

    monkeypatch.setattr(api_app, "render_prometheus_metrics", render)
    client = _server(tmp_path)
    monkeypatch.setenv("HL_METRICS_BEARER_TOKEN", "t")
    assert client.get("/metrics", headers={"Authorization": "Bearer t"}).status_code == 200
    monkeypatch.delenv("HL_METRICS_BEARER_TOKEN")
    _write_json(tmp_path / "hl_boros" / "snapshot.json", {"markets": []})
    assert client.get("/metrics").status_code == 200
    assert len(seen) == 2  # built for the public reader, not taken from the unsanitized copy
