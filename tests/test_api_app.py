from __future__ import annotations

import json
import math
from pathlib import Path
import shlex

from fastapi.testclient import TestClient
import pandas as pd
import pytest

from hl_quant.api.app import create_app, sanitize_json


def test_sanitize_json_strips_nan_and_inf():
    raw = {
        "a": float("nan"),
        "b": float("inf"),
        "c": float("-inf"),
        "d": 12.5,
        "nat": pd.NaT,
        "ts": pd.Timestamp("2026-11-26T20:00:00Z"),
        "nested": [{"x": float("nan"), "y": "ok", "z": pd.NaT}],
    }
    clean = sanitize_json(raw)
    assert clean == {
        "a": None,
        "b": None,
        "c": None,
        "d": 12.5,
        "nat": None,
        "ts": "2026-11-26T20:00:00+00:00",
        "nested": [{"x": None, "y": "ok", "z": None}],
    }


def test_api_health_and_build_info(tmp_path: Path):
    app = create_app(data_root=tmp_path, build_sha="abc123def456", built_at="2026-11-26T20:00:00Z")
    client = TestClient(app)

    r_health = client.get("/healthz")
    assert r_health.status_code == 200
    assert r_health.headers["cache-control"] == "no-store"
    assert r_health.json() == {
        "status": "ok",
        "service": "hl-backend",
        "sha": "abc123def456",
        "data_root_exists": True,
    }

    for path in ("/build-info.json", "/api/v1/build-info.json"):
        r_info = client.get(path)
        assert r_info.status_code == 200
        assert r_info.headers["cache-control"] == "no-store"
        assert r_info.json()["sha"] == "abc123def456"
        assert r_info.json()["service"] == "hl-backend"


def test_api_endpoints_handle_empty_and_populated_data_root(tmp_path: Path):
    # 1. Empty data root must return clean 200 payloads without crashing
    app = create_app(data_root=tmp_path, build_sha="deadbeef")
    client = TestClient(app)
    r_empty = client.get("/api/v1/overview")
    assert r_empty.status_code == 200
    body_empty = r_empty.json()
    assert body_empty["build_info"]["sha"] == "deadbeef"
    assert body_empty["artifact_freshness"]["frontier_history"]["exists"] is False

    # 2. Populate synthetic frontier, events, attribution, and parquet with NaN
    (tmp_path / "hl_frontier_history").mkdir(parents=True)
    (tmp_path / "hl_frontier_history" / "latest_summary.json").write_text(
        json.dumps(
            {
                "observed_at_utc": "2026-11-26 22:42 UTC",
                "ny_session": "US_AFTERHOURS",
                "hlp_apr_pct": 15.7,
                "total_logged": {"hip3_rows": 2, "boros_rows": 1, "yield_rows": 1},
                "hip3_persistence": [
                    {
                        "base_symbol": "AAPL",
                        "short_symbol": "xyz:AAPL",
                        "long_symbol": "io:AAPL",
                        "clean_streak": 2,
                        "direction_flips": 0,
                        "latest_apr_pct": 29.6,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    pd.DataFrame([{"ts_ms": 1, "base_symbol": "AAPL", "spread_apr_pct": math.nan}]).to_parquet(
        tmp_path / "hl_frontier_history" / "hip3_history.parquet", index=False
    )

    (tmp_path / "hl_onchain_events").mkdir(parents=True)
    (tmp_path / "hl_onchain_events" / "latest_snapshot.json").write_text(
        json.dumps({"observed_at_utc": "2026-11-26 22:45 UTC", "alerts_count": 1, "any_alert": True}),
        encoding="utf-8",
    )

    (tmp_path / "hl_testnet_attribution").mkdir(parents=True)
    (tmp_path / "hl_testnet_attribution" / "attribution.json").write_text(
        json.dumps(
            {
                "account_address": "0x2222222222222222222222222222222222222222",
                "equity_usd": 995.5,
                "total_fills": 14,
                "maker_volume_share_pct": 92.3,
            }
        ),
        encoding="utf-8",
    )

    (tmp_path / "hl_worker_status.json").write_text(
        json.dumps({"service": "hl-worker", "heartbeat_utc": "2026-11-26 22:45:00 UTC", "jobs": []}),
        encoding="utf-8",
    )
    (tmp_path / "hl_metamodel").mkdir(parents=True)
    (tmp_path / "hl_metamodel" / "state.json").write_text(
        json.dumps(
            {
                "starting_capital_usd": 100000.0,
                "equity_usd": 99800.0,
                "positions": {
                    "ETH": {"hl_weight": -0.12, "cex_weight": 0.12, "cex_venue": "bybit", "last_hl_px": 3000.0, "l2_spread_bps": 0.5, "cum_pnl_usd": 12.5},
                    "BTC": {"hl_weight": 0.05, "cex_weight": 0.0, "cex_venue": "", "last_hl_px": 60000.0, "l2_spread_bps": 0.2, "cum_pnl_usd": -4.0},
                },
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "hl_hip3_paper").mkdir(parents=True)
    (tmp_path / "hl_hip3_paper" / "state.json").write_text(
        json.dumps(
            {
                "starting_capital_usd": 50000.0,
                "equity_usd": 50012.5,
                "return_pct": 0.025,
                "margin_locked_usd": 5000.0,
                "margin_utilization_pct": 10.0,
                "cum_funding_usd": 15.0,
                "cum_basis_mtm_usd": 0.0,
                "cum_costs_usd": 2.5,
                "positions": {},
                "closed_pairs_count": 0,
                "payback_achieved_count": 0,
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "hl_testnet_audit.jsonl").write_text(
        json.dumps({"ts_ms": 1_795_734_634_563, "status": "ok", "violations": [], "cancelled_count": 1, "placed_count": 7, "total_notional_usd": 380.34, "high_water_mark_usd": 999.0, "skipped_unquoted_coins": ["JUP", "PONS"], "equity_usd": 990.0, "drawdown_pct": 0.9009, "orphan_notional_usd": 21.0}) + "\n",
        encoding="utf-8",
    )
    (tmp_path / "hl_testnet_risk").mkdir()
    (tmp_path / "hl_testnet_risk" / "latest.json").write_text(
        json.dumps({"observed_at_ms": 1_795_806_081_453, "equity_usd": 992.76, "drawdown_pct": 1.37, "orphan_positions": {"SKY": {"szi": -975.0}}, "orphan_notional_usd": 45.5}),
        encoding="utf-8",
    )

    r_hip3 = client.get("/api/v1/hip3/persistence")
    assert r_hip3.status_code == 200
    hip3_body = r_hip3.json()
    assert hip3_body["frontier_history"]["hip3_persistence"][0]["base_symbol"] == "AAPL"
    assert hip3_body["hip3_paper"]["equity_usd"] == 50012.5
    assert hip3_body["history_tail"][0]["spread_apr_pct"] is None

    (tmp_path / "hl_spot_perp_paper").mkdir(parents=True)
    (tmp_path / "hl_spot_perp_paper" / "state.json").write_text(
        json.dumps({"equity_usd": 100125.0, "hlp_reserve_usd": 10012.5, "positions": {}}),
        encoding="utf-8",
    )
    r_sp = client.get("/api/v1/spot-perp")
    assert r_sp.status_code == 200
    assert r_sp.json()["state"]["equity_usd"] == 100125.0

    (tmp_path / "hl_autopilot").mkdir(parents=True)
    (tmp_path / "hl_autopilot" / "state.json").write_text(
        json.dumps({"gross_equity_usd": 250420.0, "net_equity_usd": 250360.0, "sleeves": []}),
        encoding="utf-8",
    )
    r_ap = client.get("/api/v1/autopilot")
    assert r_ap.status_code == 200
    assert r_ap.json()["state"]["gross_equity_usd"] == 250420.0

    r_an = client.get("/api/v1/analytics")
    assert r_an.status_code == 200
    an_body = r_an.json()
    assert "leaderboard" in an_body
    assert "correlation" in an_body
    assert "risk_exposure" in an_body

    r_events = client.get("/api/v1/events/latest")
    assert r_events.status_code == 200
    assert r_events.json()["onchain_events"]["alerts_count"] == 1

    r_attr = client.get("/api/v1/attribution")
    assert r_attr.status_code == 200
    assert r_attr.json()["attribution"]["total_fills"] == 14
    assert r_attr.json()["attribution"]["account_address"] == "0x2222...2222"
    assert client.get("/api/v1/overview").json()["attribution"]["account_address"] == "0x2222...2222"
    assert r_attr.json()["testnet_audit_recent"][0]["placed_count"] == 7
    assert r_attr.json()["testnet_audit_recent"][0]["skipped_unquoted_coins"] == ["JUP", "PONS"]
    assert r_attr.json()["testnet_audit_recent"][0]["drawdown_pct"] == pytest.approx(0.9009)
    assert r_attr.json()["testnet_risk"]["orphan_notional_usd"] == 45.5

    r_pos = client.get("/api/v1/metamodel/positions")
    assert r_pos.status_code == 200
    assert r_pos.json()["count"] == 2
    assert r_pos.json()["positions"][0]["coin"] == "ETH"

    r_sched = client.get("/api/v1/scheduler/status")
    assert r_sched.status_code == 200
    sched_body = r_sched.json()
    assert sched_body["worker_status"]["service"] == "hl-worker"
    assert sched_body["artifact_freshness"]["frontier_history"]["exists"] is True
    assert sched_body["artifact_freshness"]["testnet_audit"]["exists"] is True
    assert sched_body["artifact_freshness"]["testnet_risk"]["exists"] is True
    for expected_key in ("hip3_paper", "liq_funding_alpha", "mm_calibration", "settlement_study"):
        assert expected_key in sched_body["artifact_freshness"]

    for metrics_path in ("/metrics", "/api/v1/metrics"):
        r_m = client.get(metrics_path)
        assert r_m.status_code == 200
        assert r_m.headers["content-type"].startswith("text/plain")
        assert r_m.headers["cache-control"] == "no-store"
        assert 'hl_build_info{service="hl-backend",sha="deadbeef"} 1' in r_m.text
        assert "hl_hip3_paper_equity_usd 50012.5" in r_m.text
        assert "hl_testnet_equity_usd 995.5" in r_m.text


def test_overview_heartbeat_only_update_reuses_base_cache_and_job_failure_invalidates(tmp_path: Path, monkeypatch):
    import concurrent.futures
    import time

    from hl_quant.api import app as api_app_mod

    data_root = tmp_path / "paper"
    data_root.mkdir(parents=True)

    def _write_ws(heartbeat: str, state: str = "ok") -> None:
        (data_root / "hl_worker_status.json").write_text(
            json.dumps(
                {
                    "service": "hl-worker",
                    "heartbeat_utc": heartbeat,
                    "jobs": [
                        {"name": "snapshot", "state": state, "enabled": True},
                    ],
                }
            ),
            encoding="utf-8",
        )

    _write_ws("2026-12-05T20:00:00Z", state="ok")

    dashboard_calls = 0
    orig_collect = api_app_mod.collect_dashboard_payload

    def _counted_collect(root: Path):
        nonlocal dashboard_calls
        dashboard_calls += 1
        return orig_collect(root)

    monkeypatch.setattr(api_app_mod, "collect_dashboard_payload", _counted_collect)

    analytics_calls = 0
    orig_analytics = api_app_mod.build_desk_analytics_payload

    def _counted_analytics(root: Path, **kwargs):
        nonlocal analytics_calls
        analytics_calls += 1
        time.sleep(0.05)
        return orig_analytics(root, **kwargs)

    monkeypatch.setattr(api_app_mod, "build_desk_analytics_payload", _counted_analytics)

    app = create_app(data_root=data_root, build_sha="perfsha", warmup=False)
    client = TestClient(app)

    # Concurrent cold requests to /overview and /analytics should trigger single-flight analytics build (1 call)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futs = [
            pool.submit(client.get, "/api/v1/overview"),
            pool.submit(client.get, "/api/v1/analytics"),
            pool.submit(client.get, "/api/v1/analytics"),
        ]
        results = [f.result() for f in futs]
    assert all(r.status_code == 200 for r in results)
    assert dashboard_calls == 1
    assert analytics_calls == 1
    assert results[0].json()["worker_status"]["heartbeat_utc"] == "2026-12-05T20:00:00Z"

    # Heartbeat-only update (different size/mtime, same job states) updates overlay without recomputing base
    _write_ws("2026-12-05T20:01:00.123Z", state="ok")
    r_hb = client.get("/api/v1/overview")
    assert r_hb.status_code == 200
    assert r_hb.json()["worker_status"]["heartbeat_utc"] == "2026-12-05T20:01:00.123Z"
    assert dashboard_calls == 1

    # A new minute mark must reach Home without rebuilding either heavy snapshot.
    folder = data_root / "hl_autopilot"
    folder.mkdir(exist_ok=True)
    watch = folder / "risk_watch.json"
    watch.write_text(json.dumps({"ts_ms": 1, "price_checkpoints": {"internal": 5}}))
    first = client.get("/api/v1/overview?include=autopilot_watch")
    assert first.json()["autopilot_watch"] == {"ts_ms": 1}
    assert client.get("/api/v1/autopilot").json()["risk_watch"] == {"ts_ms": 1}
    watch.write_text(json.dumps({"ts_ms": 123}))
    refreshed = client.get("/api/v1/overview?include=autopilot_watch", headers={"If-None-Match": first.headers["etag"]})
    assert refreshed.status_code == 200
    assert refreshed.json()["autopilot_watch"]["ts_ms"] == 123
    assert client.get("/api/v1/analytics").status_code == 200
    assert dashboard_calls == analytics_calls == 1

    # Job state transition ("ok" -> "failed") MUST invalidate base cache so payback/status stay accurate
    _write_ws("2026-12-05T20:02:00Z", state="failed")
    r_fail = client.get("/api/v1/overview")
    assert r_fail.status_code == 200
    assert r_fail.json()["worker_status"]["jobs"][0]["state"] == "failed"
    assert dashboard_calls == 2


def test_nginx_conf_enables_gzip_for_proxied_api_responses(tmp_path: Path):
    nginx_conf = (Path(__file__).resolve().parents[1] / "docker" / "nginx.conf").read_text(encoding="utf-8")
    assert "gzip on;" in nginx_conf
    assert "gzip_proxied any;" in nginx_conf
    assert "gzip_vary on;" in nginx_conf
    directive = next(line.strip() for line in nginx_conf.splitlines() if line.strip().startswith("gzip_types "))
    types = shlex.split(directive.removesuffix(";"))[1:]
    client = TestClient(create_app(data_root=tmp_path, warmup=False))
    for path in ("/metrics", "/api/v1/metrics", "/api/v1/analytics", "/api/v1/strategies/hip3_paper/export.csv"):
        response = client.get(path)
        assert response.status_code == 200
        assert response.headers["content-type"].partition("; charset=")[0] in types, path
        assert response.headers["cache-control"] == "no-store"


def test_scheduler_status_refreshes_freshness_when_wall_clock_advances_past_sla(tmp_path: Path, monkeypatch):
    import os

    from hl_quant.api import app as api_app_mod

    data_root = tmp_path / "paper"
    data_root.mkdir(parents=True)
    ws_path = data_root / "hl_worker_status.json"
    ws_path.write_text(
        json.dumps({"service": "hl-worker", "heartbeat_utc": "2026-12-05T20:00:00Z", "jobs": []}),
        encoding="utf-8",
    )
    base_time = 1_796_500_000.0
    os.utime(ws_path, (base_time, base_time))

    now_holder = {"t": base_time + 60.0}
    monkeypatch.setattr(api_app_mod.time, "time", lambda: now_holder["t"])

    app = create_app(data_root=data_root, build_sha="schedsha", warmup=False)
    client = TestClient(app)

    r1 = client.get("/api/v1/scheduler/status")
    assert r1.status_code == 200
    f1 = r1.json()["artifact_freshness"]["worker_status"]
    assert f1["is_stale"] is False
    assert f1["age_minutes"] == pytest.approx(1.0)

    # Advance wall clock by 15 minutes (worker_status SLA is 10m) without touching any file on disk
    now_holder["t"] = base_time + 15 * 60.0
    r2 = client.get("/api/v1/scheduler/status")
    assert r2.status_code == 200
    f2 = r2.json()["artifact_freshness"]["worker_status"]
    assert f2["is_stale"] is True
    assert f2["age_minutes"] == pytest.approx(15.0)


def test_analytics_many_distinct_epoch_ids_stay_bounded(tmp_path: Path, monkeypatch):
    from hl_quant.api import app as api_app_mod

    data_root = tmp_path / "paper"
    data_root.mkdir(parents=True)
    monkeypatch.setattr(
        api_app_mod,
        "build_desk_analytics_payload",
        lambda root, **kwargs: {"window": kwargs.get("window"), "epoch_id": kwargs.get("epoch_id")},
    )

    app = create_app(data_root=data_root, build_sha="boundsha", warmup=False)
    client = TestClient(app)

    for idx in range(150):
        r = client.get(f"/api/v1/analytics?window=since_deploy&epoch_id=ep-{idx}")
        assert r.status_code == 200
        assert r.json()["epoch_id"] == "__unknown__"


def test_overview_base_payback_revalidates_after_wall_clock_ttl_without_file_changes(tmp_path: Path, monkeypatch):
    from hl_quant.api import app as api_app_mod

    data_root = tmp_path / "paper"
    data_root.mkdir(parents=True)

    now_holder = {"t": 1_796_500_000.0}
    monkeypatch.setattr(api_app_mod.time, "time", lambda: now_holder["t"])

    payback_calls = 0
    orig_payback = api_app_mod.build_payback_payload

    def _counted_payback(root: Path, **kwargs):
        nonlocal payback_calls
        payback_calls += 1
        return orig_payback(root, **kwargs)

    monkeypatch.setattr(api_app_mod, "build_payback_payload", _counted_payback)

    app = create_app(data_root=data_root, build_sha="paybackttl", warmup=False)
    client = TestClient(app)

    assert client.get("/api/v1/overview").status_code == 200
    assert payback_calls == 1

    # Within the same 300s bucket, base payback stays cached
    now_holder["t"] += 30.0
    assert client.get("/api/v1/overview").status_code == 200
    assert payback_calls == 1

    # After 300s wall-clock TTL elapses, time-dependent payback calculations refresh without file edits
    now_holder["t"] += 301.0
    assert client.get("/api/v1/overview").status_code == 200
    assert payback_calls == 2


def test_rolling_window_subroute_revalidates_after_wall_clock_ttl(tmp_path: Path, monkeypatch):
    from hl_quant.api import app as api_app_mod

    data_root = tmp_path / "paper"
    data_root.mkdir(parents=True)

    now_holder = {"t": 1_796_500_000.0}
    monkeypatch.setattr(api_app_mod.time, "time", lambda: now_holder["t"])

    bridge_calls = 0
    orig_bridge = api_app_mod.build_live_reconciliation_bridge_payload

    def _counted_bridge(root: Path, **kwargs):
        nonlocal bridge_calls
        bridge_calls += 1
        res = orig_bridge(root, **kwargs)
        res["call_seq"] = bridge_calls
        return res

    monkeypatch.setattr(api_app_mod, "build_live_reconciliation_bridge_payload", _counted_bridge)

    app = create_app(data_root=data_root, build_sha="rollttl", warmup=False)
    client = TestClient(app)

    assert client.get("/api/v1/live/reconciliation-bridge?window=7d").status_code == 200
    assert bridge_calls == 1

    # Within the same 120s bucket, rolling-window subroute stays cached
    now_holder["t"] += 30.0
    assert client.get("/api/v1/live/reconciliation-bridge?window=7d").status_code == 200
    assert bridge_calls == 1

    # After 120s wall-clock TTL elapses, rolling-window cutoff refreshes without file edits
    now_holder["t"] += 121.0
    assert client.get("/api/v1/live/reconciliation-bridge?window=7d").status_code == 200
    assert bridge_calls == 2
