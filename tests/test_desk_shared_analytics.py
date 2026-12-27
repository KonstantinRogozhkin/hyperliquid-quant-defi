"""Strategy cards, exports, and analytics share one consistent application snapshot."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import csv
import io
import os
from pathlib import Path
from threading import Event
import time
from typing import Any

from fastapi.testclient import TestClient
import pandas as pd

from hl_quant import hl_analytics_risk as risk
from hl_quant import hl_strategy_updates as updates
from hl_quant.api import app
from hl_quant.domain.strategy_registry import PAPER_SLEEVE_ENGINES, STRATEGY_REGISTRY


def _snapshot(value: float) -> dict[str, Any]:
    return {
        "leaderboard": [{"id": "spot_perp", "equity_usd": value * 100}],
        "curves": {"spot_perp": {"dates": ["2026-12-01"], "gross_shares": [value], "net_shares": [1.0]}},
    }


def test_all_cards_and_csv_reuse_one_build_and_only_read_matching_trades(tmp_path: Path, monkeypatch) -> None:
    calls = []
    reads = []

    def build(root: Path) -> dict[str, Any]:
        calls.append(root)
        return _snapshot(1.25)

    def read(path: Path) -> pd.DataFrame:
        reads.append(path.relative_to(tmp_path).as_posix())
        return pd.DataFrame([{"tick_ms": 1000, "coin": "ETH"}])

    monkeypatch.setattr(app, "build_desk_analytics_payload", build)
    monkeypatch.setattr(risk, "build_desk_analytics_payload", build)
    monkeypatch.setattr(risk, "_read_parquet_cached", read)
    monkeypatch.setattr(app.time, "time", lambda: 1_790_000_000.0)
    with TestClient(app.create_app(data_root=tmp_path, warmup=False)) as client:
        base = "/api/v1/strategies/"
        assert client.get(base + "unknown").status_code == 404
        assert client.get(base + "unknown/export.csv").status_code == 404
        assert not calls
        assert client.get("/api/v1/analytics").status_code == 200
        for spec in STRATEGY_REGISTRY:
            if spec.engine not in PAPER_SLEEVE_ENGINES:
                continue
            reads.clear()
            path = base + str(spec.analytics_id)
            export = client.get(path + "/export.csv")
            assert export.status_code == 200 and not reads
            card = client.get(path)
            assert card.status_code == 200
            assert card.headers["cache-control"] == export.headers["cache-control"] == "no-store"
            assert reads == [f"{spec.artifact_dir}/trades.parquet"]
            assert card.json()["updates"][0]["strategy_id"] == spec.id
            rows = list(csv.DictReader(io.StringIO(export.text)))
            if spec.analytics_id == "spot_perp":
                assert rows == [
                    {
                        "date": "2026-12-01",
                        "gross_share_price": "1.25",
                        "net_share_price": "1.0",
                        "gross_return_pct": "25.0",
                        "net_return_pct": "0.0",
                        "phase": "paper",
                    }
                ]
            else:
                assert rows == card.json()["series"] == []
        reads.clear()
        (tmp_path / "hl_worker_status.json").write_text('{"heartbeat_utc":"new"}')
        assert client.get(base + "spot_perp_paper").json()["summary"]["equity_usd"] == 125
        assert not reads and calls == [tmp_path]


def test_filtered_feed_skips_other_ledgers_and_preserves_canonical_aliases(tmp_path: Path, monkeypatch) -> None:
    reads = []

    def read(path: Path) -> pd.DataFrame:
        reads.append(path.parent.name)
        return pd.DataFrame([{"tick_ms": 1000, "coin": "ETH"}])

    monkeypatch.setattr(risk, "_read_parquet_cached", read)
    assert updates.build_strategy_updates_feed(tmp_path, strategy_id="unknown") == []
    assert reads == []
    subset = updates.build_strategy_updates_feed(tmp_path, strategy_id="spot_perp_hlp")
    assert reads == ["hl_spot_perp_paper"]
    all_events = updates.build_strategy_updates_feed(tmp_path)
    assert subset == [e for e in all_events if e["strategy_id"] == "spot_perp_paper"]


def test_replaced_tick_file_invalidates_curve_card_export_and_etag(tmp_path: Path) -> None:
    root = tmp_path / "hl_spot_perp_paper"
    root.mkdir()
    (root / "state.json").write_text('{"starting_capital_usd":100}')
    ticks = root / "ticks.parquet"

    def write(path: Path, equity: float) -> None:
        pd.DataFrame({"tick_ms": [1_790_000_000_000], "equity_usd": [equity]}).to_parquet(
            path, index=False, compression=None, write_statistics=False
        )

    write(ticks, 110.0)
    with TestClient(app.create_app(data_root=tmp_path, warmup=False)) as client:
        path = "/api/v1/strategies/spot_perp"
        before = client.get("/api/v1/analytics")
        assert client.get(path).json()["series"][-1]["gross_share_price"] == 1.1
        assert ",1.1," in client.get(path + "/export.csv").text
        replacement = root / "next.parquet"
        write(replacement, 120.0)
        old = ticks.stat()
        os.utime(replacement, ns=(old.st_atime_ns, old.st_mtime_ns))
        replacement.replace(ticks)
        assert ticks.stat().st_size == old.st_size and ticks.stat().st_mtime_ns == old.st_mtime_ns
        assert client.get(path).json()["series"][-1]["gross_share_price"] == 1.2
        assert ",1.2," in client.get(path + "/export.csv").text
        after = client.get("/api/v1/analytics", headers={"If-None-Match": before.headers["etag"]})
        assert after.status_code == 200 and after.headers["etag"] != before.headers["etag"]
        assert after.json()["curves"]["spot_perp"]["gross_shares"][-1] == 1.2
        assert client.get("/api/v1/analytics", headers={"If-None-Match": after.headers["etag"]}).status_code == 304


def test_concurrent_cold_cards_and_exports_share_one_build(tmp_path: Path, monkeypatch) -> None:
    entered, finish = Event(), Event()
    calls = []

    def build(root: Path) -> dict[str, Any]:
        calls.append(root)
        entered.set()
        assert finish.wait(5)
        return _snapshot(1.25)

    monkeypatch.setattr(app, "build_desk_analytics_payload", build)
    monkeypatch.setattr(app.time, "time", lambda: 1_790_000_000.0)
    with TestClient(app.create_app(data_root=tmp_path, warmup=False)) as client, ThreadPoolExecutor(4) as pool:
        paths = ["strategies/spot_perp", "analytics", "strategies/spot_perp/export.csv", "strategies/cross_dex"]
        tasks = [pool.submit(client.get, "/api/v1/" + path) for path in paths]
        assert entered.wait(5)
        finish.set()
        card, analytics, export, other = [task.result(timeout=5) for task in tasks]
        assert calls == [tmp_path]
        assert card.json()["summary"] == analytics.json()["leaderboard"][0]
        assert ",1.25," in export.text and other.json()["id"] == "cross_dex"


def test_background_refresh_cannot_relabel_an_old_response(tmp_path: Path, monkeypatch) -> None:
    entered, finish = Event(), Event()
    source = tmp_path / "deploy_epoch.json"

    def build(root: Path) -> dict[str, Any]:
        if not source.exists():
            return _snapshot(1.0)
        entered.set()
        assert finish.wait(5)
        return _snapshot(1.25)

    monkeypatch.setattr(app, "build_desk_analytics_payload", build)
    # Enable stale-while-revalidate without the periodic lifespan warmup thread.
    client = TestClient(app.create_app(data_root=tmp_path, warmup=True))
    first = client.get("/api/v1/analytics")
    source.write_text("{}")
    try:
        stale = client.get("/api/v1/analytics")
        assert entered.wait(5)
        assert (stale.content, stale.headers["etag"]) == (first.content, first.headers["etag"])
    finally:
        finish.set()
    # The rebuild runs in its own thread: until it is stored, the old copy is still the right answer.
    deadline = time.monotonic() + 5.0
    while (equity := client.get("/api/v1/strategies/spot_perp").json()["summary"]["equity_usd"]) != 125 and time.monotonic() < deadline:
        time.sleep(0.01)
    assert equity == 125
    fresh = client.get("/api/v1/analytics", headers={"If-None-Match": first.headers["etag"]})
    assert fresh.status_code == 200 and fresh.headers["etag"] != first.headers["etag"]
    assert fresh.json() == _snapshot(1.25)


def test_address_visibility_change_never_reuses_unmasked_public_snapshot(tmp_path: Path, monkeypatch) -> None:
    wallet = "0x" + "a" * 40
    payload = _snapshot(1.0)
    payload["leaderboard"][0]["wallet_address"] = wallet
    monkeypatch.setattr(app, "build_desk_analytics_payload", lambda root: payload)
    monkeypatch.setenv("HL_EXPOSE_ACCOUNT_ADDRESS", "true")
    client = TestClient(app.create_app(data_root=tmp_path, warmup=True))
    paths = ["/api/v1/analytics", "/api/v1/strategies/spot_perp"]
    assert all(wallet in client.get(path).text for path in paths)
    monkeypatch.delenv("HL_EXPOSE_ACCOUNT_ADDRESS")
    for path in paths:
        raw = client.get(path).text
        assert "0xaaaa...aaaa" in raw and wallet not in raw
    assert payload["leaderboard"][0]["wallet_address"] == wallet


def test_tick_arriving_during_build_refreshes_snapshot_before_serving_card(tmp_path: Path, monkeypatch) -> None:
    source = tmp_path / "hl_spot_perp_paper" / "state.json"
    source.parent.mkdir()
    calls = []

    def build(root: Path) -> dict[str, Any]:
        calls.append(root)
        if not source.exists():
            source.write_text('{"equity_usd":125}')
            return _snapshot(1.0)
        return _snapshot(1.25)

    monkeypatch.setattr(app, "build_desk_analytics_payload", build)
    with TestClient(app.create_app(data_root=tmp_path, warmup=False)) as client:
        response = client.get("/api/v1/strategies/spot_perp")
        assert response.json()["summary"]["equity_usd"] == 125
        assert client.get("/api/v1/analytics").json() == _snapshot(1.25)
        assert calls == [tmp_path, tmp_path]


def test_strategy_projection_expires_with_parent_even_within_its_own_bucket(tmp_path: Path, monkeypatch) -> None:
    clock = [899.0]
    monkeypatch.setattr(app.time, "time", lambda: clock[0])
    monkeypatch.setattr(app, "build_desk_analytics_payload", lambda root: _snapshot(clock[0]))
    with TestClient(app.create_app(data_root=tmp_path, warmup=False)) as client:
        card = "/api/v1/strategies/spot_perp"
        assert client.get(card).json()["series"][0]["gross_share_price"] == 899
        clock[0] = 900.0  # The 300s snapshot expires inside the 840..959s subroute window.
        assert client.get(card).json()["series"][0]["gross_share_price"] == 900


def test_partial_epoch_uses_worker_restart_but_ignores_heartbeat(tmp_path: Path, monkeypatch) -> None:
    from hl_quant.diagnostics.standards import resolve_deploy_epoch

    worker = tmp_path / "hl_worker_status.json"
    (tmp_path / "deploy_epoch.json").write_text('{"build_sha":"desk"}')
    worker.write_text('{"started_at_utc":"2026-12-01T00:00:00Z"}')
    calls = []

    def build(root, **kwargs):
        calls.append(kwargs.get("window", "itd"))
        return {"deploy_epoch": resolve_deploy_epoch(root)}

    monkeypatch.setattr(app.time, "time", lambda: 1_790_000_000.0)
    monkeypatch.setattr(app, "build_desk_analytics_payload", build)
    paths = ["/api/v1/analytics", "/api/v1/analytics?window=since_deploy"]
    with TestClient(app.create_app(data_root=tmp_path, warmup=False)) as client:
        previous = {path: client.get(path) for path in paths}
        worker.write_text('{"started_at_utc":"2026-12-01T00:00:00Z","heartbeat_utc":"2026-12-01T00:01:00Z"}')
        for path in paths:
            assert client.get(path, headers={"If-None-Match": previous[path].headers["etag"]}).status_code == 304
            assert client.get(path).content == previous[path].content
        assert calls == ["itd", "since_deploy"]
        worker.write_text('{"started_at_utc":"2026-12-02T00:00:00Z"}')
        for path in paths:
            fresh = client.get(path, headers={"If-None-Match": previous[path].headers["etag"]})
            assert fresh.status_code == 200
            assert (
                fresh.json()["deploy_epoch"]["cutoff_ms"]
                == previous[path].json()["deploy_epoch"]["cutoff_ms"] + 86_400_000
            )
        assert calls == ["itd", "since_deploy"] * 2


def test_real_heartbeat_updates_overview_without_expiring_epoch(tmp_path: Path, monkeypatch) -> None:
    from datetime import datetime, timedelta, timezone
    import json
    from unittest.mock import Mock

    from hl_quant.scheduler import WorkerScheduler

    worker = WorkerScheduler(data_dir=tmp_path, telegram_enabled=False)
    root = worker.paper_dir
    epoch = root / "deploy_epoch.json"
    now = datetime(2026, 12, 13, 12, tzinfo=timezone.utc)
    monkeypatch.setattr(app.time, "time", now.timestamp)
    collect = Mock(wraps=app.collect_dashboard_payload)
    analytics = Mock(wraps=app.build_desk_analytics_payload)
    monkeypatch.setattr(app, "collect_dashboard_payload", collect)
    monkeypatch.setattr(app, "build_desk_analytics_payload", analytics)
    worker.publish_status(now)
    with TestClient(app.create_app(data_root=root, warmup=False)) as client:
        first = client.get("/api/v1/overview").raise_for_status()
        original = client.get("/api/v1/analytics").raise_for_status()
        headers = {"If-None-Match": original.headers["etag"]}
        second = worker.publish_status(now + timedelta(seconds=15))
        latest = client.get("/api/v1/overview", headers={"If-None-Match": first.headers["etag"]})
        assert latest.status_code == 200
        assert latest.json()["worker_status"]["heartbeat_utc"] == second["heartbeat_utc"]
        assert client.get("/api/v1/analytics", headers=headers).status_code == 304
        assert collect.call_count == analytics.call_count == 1

        # Even an in-place, equal-size correction to epoch history must expire returns.
        doc = json.loads(epoch.read_text())
        doc["history"] = [{"epoch_id": "prior", "cutoff_ms": 1780000000000}]
        epoch.write_text(json.dumps(doc))
        changed = client.get("/api/v1/analytics", headers=headers)
        assert changed.status_code == 200
        st = epoch.stat()
        doc["cutoff_ms"] += 1000
        epoch.write_text(json.dumps(doc))
        os.utime(epoch, ns=(st.st_atime_ns, st.st_mtime_ns))
        fresh = client.get("/api/v1/analytics", headers={"If-None-Match": changed.headers["etag"]})
        assert fresh.status_code == 200
        assert fresh.json()["deploy_epoch"]["cutoff_ms"] == doc["cutoff_ms"]
        assert analytics.call_count == 3
