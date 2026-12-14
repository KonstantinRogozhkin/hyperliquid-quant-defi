"""Regression tests: the worker's 15s heartbeat rewrite must not rebuild derived API caches.

Covers the doctor/subroute cache, the split ``/metrics`` slow body (with fresh worker gauges
overlaid per scrape) and the ``/overview`` response path, which strips engine ring buffers
before the recursive redaction pass while still redacting everything it emits.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import functools
import json
from pathlib import Path
import re
from typing import Any

from fastapi.testclient import TestClient

import hl_quant.api.app as api_app_mod
from hl_quant.api.app import create_app

_FROZEN_NOW = 1_800_000_005.0
_BOT_TOKEN = "bot123456:" + "A" * 30


def _write_json(path: Path, doc: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc), encoding="utf-8")


def _write_worker(root: Path, heartbeat: datetime, *, state: str = "ok", pad: str = "") -> None:
    _write_json(
        root / "hl_worker_status.json",
        {
            "service": "hl-worker",
            "build_sha": "worker-sha",
            "started_at_utc": "2027-01-15T07:00:00Z",
            "heartbeat_utc": heartbeat.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "pad": pad,
            "jobs": [{"name": "cex_dex_paper", "state": state, "enabled": True, "runs_ok": 3}],
        },
    )


def _count_calls(monkeypatch, name: str) -> list[int]:
    calls = [0]
    orig = getattr(api_app_mod, name)

    @functools.wraps(orig)
    def _counted(*args: Any, **kwargs: Any) -> Any:
        calls[0] += 1
        return orig(*args, **kwargs)

    monkeypatch.setattr(api_app_mod, name, _counted)
    return calls


def test_doctor_cache_ignores_heartbeat_but_follows_job_state(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(api_app_mod.time, "time", lambda: _FROZEN_NOW)
    hb = datetime.now(tz=timezone.utc)
    _write_worker(tmp_path, hb)
    doctor_calls = _count_calls(monkeypatch, "build_doctor_diagnostics_payload")
    client = TestClient(create_app(data_root=tmp_path, build_sha="hb", warmup=False))

    first = client.get("/api/v1/overview")
    assert first.status_code == 200
    assert doctor_calls[0] == 1

    for i in range(3):
        _write_worker(tmp_path, hb + timedelta(seconds=15 * (i + 1)), pad="x" * (i + 1))
        res = client.get("/api/v1/overview")
        assert res.status_code == 200
        # The response itself still carries the new heartbeat.
        assert res.json()["worker_status"]["pad"] == "x" * (i + 1)
    assert doctor_calls[0] == 1

    # A job failing is a real input: the doctor is rebuilt at once.
    _write_worker(tmp_path, hb + timedelta(seconds=60), state="failed")
    assert client.get("/api/v1/overview").status_code == 200
    assert doctor_calls[0] == 2


def test_scheduler_status_still_follows_every_heartbeat(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(api_app_mod.time, "time", lambda: _FROZEN_NOW)
    hb = datetime.now(tz=timezone.utc)
    _write_worker(tmp_path, hb)
    client = TestClient(create_app(data_root=tmp_path, build_sha="hb", warmup=False))

    assert client.get("/api/v1/scheduler/status").json()["worker_status"]["pad"] == ""
    _write_worker(tmp_path, hb + timedelta(seconds=15), pad="next")
    assert client.get("/api/v1/scheduler/status").json()["worker_status"]["pad"] == "next"


def _gauge(body: str, name: str) -> float:
    match = re.search(rf"^{name} ([0-9.eE+-]+)$", body, flags=re.MULTILINE)
    assert match is not None, name
    return float(match.group(1))


def test_metrics_reuse_slow_body_across_heartbeats_with_fresh_worker_gauges(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(api_app_mod.time, "time", lambda: _FROZEN_NOW)
    now = datetime.now(tz=timezone.utc)
    _write_worker(tmp_path, now - timedelta(seconds=200))
    render_calls = _count_calls(monkeypatch, "render_prometheus_metrics")
    client = TestClient(create_app(data_root=tmp_path, build_sha="hb", warmup=False))

    first = client.get("/api/v1/metrics")
    assert first.status_code == 200
    assert render_calls[0] == 1
    assert _gauge(first.text, "hl_worker_heartbeat_age_seconds") >= 199.0

    # Heartbeat-only rewrite: the slow body is reused, the worker gauges are not.
    _write_worker(tmp_path, now - timedelta(seconds=5), pad="x")
    second = client.get("/api/v1/metrics")
    assert second.status_code == 200
    assert render_calls[0] == 1
    assert _gauge(second.text, "hl_worker_heartbeat_age_seconds") < 100.0
    assert _gauge(second.text, "hl_worker_up") == 1.0
    assert "hl_metrics_render_errors 0" in second.text
    # Overlaying the fresh block never duplicates a metric family.
    type_lines = [line for line in second.text.splitlines() if line.startswith("# TYPE ")]
    assert len(type_lines) == len(set(type_lines))
    assert second.text.count("\nhl_worker_up ") + second.text.startswith("hl_worker_up ") == 1

    # Worker down (stale heartbeat) shows up on the very next scrape.
    _write_worker(tmp_path, now - timedelta(seconds=900), pad="xx")
    third = client.get("/api/v1/metrics")
    assert render_calls[0] == 1
    assert _gauge(third.text, "hl_worker_up") == 0.0

    # A job state change rebuilds the slow body.
    _write_worker(tmp_path, now, state="failed")
    assert client.get("/api/v1/metrics").status_code == 200
    assert render_calls[0] == 2


def test_overview_response_redacts_without_scanning_ring_buffers(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(api_app_mod.time, "time", lambda: _FROZEN_NOW)
    hb = datetime.now(tz=timezone.utc)
    _write_worker(tmp_path, hb)
    _write_json(
        tmp_path / "hl_cex_dex_paper" / "state.json",
        {
            "equity_usd": 50_000.0,
            "last_error": f"telegram {_BOT_TOKEN} rejected",
            "spread_history_by_key": {"SOL@bybit:short_hl": [12.3] * 100},
        },
    )
    seen_ring_buffers: list[bool] = []
    orig_sanitize = api_app_mod.sanitize_json

    def _recording_sanitize(value: Any) -> Any:
        seen_ring_buffers.append("spread_history_by_key" in json.dumps(value, default=str))
        return orig_sanitize(value)

    monkeypatch.setattr(api_app_mod, "sanitize_json", _recording_sanitize)
    client = TestClient(create_app(data_root=tmp_path, build_sha="hb", warmup=False))

    assert client.get("/api/v1/overview").status_code == 200
    # Heartbeat-only refresh: the doctor stays cached, so nothing scans the ring buffers.
    _write_worker(tmp_path, hb + timedelta(seconds=15), pad="x")
    seen_ring_buffers.clear()
    res = client.get("/api/v1/overview")
    assert res.status_code == 200
    assert seen_ring_buffers and not any(seen_ring_buffers)

    body = res.json()
    assert body["worker_status"]["pad"] == "x"
    assert "spread_history_by_key" not in body["cex_dex_paper"]
    assert _BOT_TOKEN not in res.text
    assert "bot[REDACTED]" in body["cex_dex_paper"]["last_error"]

    # The filtered ``include=`` path redacts the same way.
    summary = client.get("/api/v1/overview?include=summary")
    assert summary.status_code == 200
    assert _BOT_TOKEN not in summary.text


def _write_risk_watch(root: Path, *, ts_ms: int, tick_ms: int, mode: str, daily_pnl: float) -> None:
    _write_json(
        root / "hl_autopilot" / "risk_watch.json",
        {
            "ts_ms": ts_ms,
            "base_tick_ms": tick_ms,
            "has_mids": True,
            "estimated_net_usd": 250_000.0,
            "budget": {"day_utc": ts_ms // 86_400_000, "mode": mode, "daily_pnl_usd": daily_pnl},
        },
    )


def test_autopilot_route_follows_risk_watch_between_job_runs(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(api_app_mod.time, "time", lambda: _FROZEN_NOW)
    _write_worker(tmp_path, datetime.now(tz=timezone.utc))
    _write_risk_watch(tmp_path, ts_ms=1_000, tick_ms=500, mode="normal", daily_pnl=5.0)
    client = TestClient(create_app(data_root=tmp_path, build_sha="hb", warmup=False))

    assert client.get("/api/v1/autopilot").json()["risk_watch"]["budget"]["daily_pnl_usd"] == 5.0
    # The risk watcher samples apart from any job run: no job state changes here.
    _write_risk_watch(tmp_path, ts_ms=61_000, tick_ms=500, mode="freeze", daily_pnl=-42.0)
    watch = client.get("/api/v1/autopilot").json()["risk_watch"]
    assert watch["budget"] == {"day_utc": 0, "mode": "freeze", "daily_pnl_usd": -42.0}


def test_metrics_render_risk_watch_gauges_fresh_without_slow_rebuild(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(api_app_mod.time, "time", lambda: _FROZEN_NOW)
    now_ms = int(datetime.now(tz=timezone.utc).timestamp() * 1000)
    tick_ms = now_ms - 120_000
    _write_worker(tmp_path, datetime.now(tz=timezone.utc))
    _write_json(tmp_path / "hl_autopilot" / "state.json", {"last_tick_ms": tick_ms})
    _write_risk_watch(tmp_path, ts_ms=now_ms - 60_000, tick_ms=tick_ms, mode="normal", daily_pnl=10.0)
    render_calls = _count_calls(monkeypatch, "render_prometheus_metrics")
    client = TestClient(create_app(data_root=tmp_path, build_sha="hb", warmup=False))

    first = client.get("/api/v1/metrics").text
    assert render_calls[0] == 1
    assert _gauge(first, "hl_autopilot_daily_pnl_estimate_usd") == 10.0
    assert _gauge(first, "hl_autopilot_loss_mode") == 0.0

    _write_risk_watch(tmp_path, ts_ms=now_ms - 1_000, tick_ms=tick_ms, mode="defensive", daily_pnl=-75.0)
    second = client.get("/api/v1/metrics").text
    assert render_calls[0] == 1
    assert _gauge(second, "hl_autopilot_daily_pnl_estimate_usd") == -75.0
    assert _gauge(second, "hl_autopilot_loss_mode") == 2.0
    assert _gauge(second, "hl_autopilot_watch_timestamp_seconds") == (now_ms - 1_000) / 1000
    type_lines = [line for line in second.splitlines() if line.startswith("# TYPE ")]
    assert len(type_lines) == len(set(type_lines))

    # A watch that is no longer current drops its gauges instead of keeping the cached ones.
    _write_risk_watch(tmp_path, ts_ms=now_ms - 400_000, tick_ms=tick_ms, mode="normal", daily_pnl=1.0)
    third = client.get("/api/v1/metrics").text
    assert render_calls[0] == 1
    assert "hl_autopilot_daily_pnl_estimate_usd" not in third
    assert "hl_autopilot_loss_mode" not in third
    assert "hl_autopilot_watch_timestamp_seconds" in third
