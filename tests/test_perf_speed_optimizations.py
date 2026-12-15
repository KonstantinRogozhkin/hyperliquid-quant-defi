"""Regression tests for Speed Optimizations (#1 Backend Cache Thrash & Metrics Cache,
#2 MarketDataBus Dirty-Seq & Hot Snapshot, #3 LowLatencyRunner Hot Snapshot Fast Path).
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from fastapi.testclient import TestClient
import pytest

from hl_quant.api import app as api_app_mod
from hl_quant.api import context as api_context_mod
from hl_quant.api.app import (
    _BATCH_EXTRA_CACHE_PATHS,
    _EXTRA_CACHE_PATHS,
    _REALTIME_V2_CACHE_PATHS,
    create_app,
)
from hl_quant.apps.low_latency_runner import (
    LowLatencyExecutionRunner,
    LowLatencyRunnerConfig,
)
from hl_quant.data.market_data_bus import (
    BookSnapshot,
    MarketDataBus,
    MarketDataDaemon,
    MarketDataSnapshot,
    SharedMarketSnapshotStore,
    default_hot_market_snapshot_path,
    default_market_snapshot_path,
)
from hl_quant.domain.instruments import InstrumentRegistry, InstrumentSpec
from hl_quant.market_data_bus import (
    default_hot_market_snapshot_path as shim_hot_snapshot_path,
)

ROOT = Path(__file__).resolve().parents[1]


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _make_l2_msg(coin: str, bid: float, ask: float, *, ts_ms: int) -> dict[str, Any]:
    return {
        "channel": "l2Book",
        "data": {
            "coin": coin,
            "time": ts_ms,
            "levels": [
                [{"px": f"{bid}", "sz": "10.0"}, {"px": f"{bid * 0.999}", "sz": "20.0"}],
                [{"px": f"{ask}", "sz": "10.0"}, {"px": f"{ask * 1.001}", "sz": "20.0"}],
            ],
        },
    }


def _make_trade_msg(coin: str, px: float, sz: float, *, ts_ms: int, tid: int) -> dict[str, Any]:
    return {
        "channel": "trades",
        "data": [{"coin": coin, "side": "B", "px": f"{px}", "sz": f"{sz}", "time": ts_ms, "tid": tid}],
    }


def _load_script_module(rel_path: str, mod_name: str) -> Any:
    spec = importlib.util.spec_from_file_location(mod_name, ROOT / rel_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# --------------------------------------------------------------------------- 1. Backend Cache Thrash & Metrics Cache


def test_realtime_v2_paths_separated_from_batch_cache_fingerprint() -> None:
    assert "hl_market_data_bus/snapshot.json" in _REALTIME_V2_CACHE_PATHS
    assert "hl_low_latency_runner/state.json" in _REALTIME_V2_CACHE_PATHS
    for rel in _REALTIME_V2_CACHE_PATHS:
        assert rel not in _BATCH_EXTRA_CACHE_PATHS
        assert rel in _EXTRA_CACHE_PATHS


@pytest.fixture
def frozen_api_cache_clock(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pin the API cache clocks so a request pair never straddles a 30/120/300s cache bucket.

    The overview/doctor caches key on ``time.time() // 120`` and ``// 300`` (and ``time.monotonic() // 30``),
    so on a slow runner two requests a second apart can land in different buckets and rebuild the
    payload, which these call-count assertions would misread as a cache invalidation.
    """
    wall, mono = time.time(), time.monotonic()
    monkeypatch.setattr(api_context_mod, "time", SimpleNamespace(time=lambda: wall, monotonic=lambda: mono))


@pytest.mark.usefixtures("frozen_api_cache_clock")
def test_bus_and_runner_mutations_do_not_invalidate_overview_analytics_or_doctor(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data_root = tmp_path / "paper"
    data_root.mkdir(parents=True)
    _write_json(
        data_root / "hl_worker_status.json",
        {
            "service": "hl-worker",
            "heartbeat_utc": "2026-12-06T12:00:00Z",
            "jobs": [{"name": "autopilot", "state": "ok", "enabled": True}],
        },
    )
    _write_json(
        data_root / "hl_market_data_bus" / "snapshot.json",
        {"seq": 1, "ts_ms": 1_796_100_000_000, "ws_connected": True, "dropped_messages": 1, "bbo_by_coin": {}},
    )
    _write_json(
        data_root / "hl_low_latency_runner" / "state.json",
        {"observed_at_ms": 1_796_100_000_000, "status": "ok", "halted": False, "cycle_latency_us": 12.0},
    )

    analytics_calls = 0
    orig_analytics = api_app_mod.build_desk_analytics_payload

    def _counted_analytics(root: Path, **kwargs: Any) -> dict[str, Any]:
        nonlocal analytics_calls
        analytics_calls += 1
        return orig_analytics(root, **kwargs)

    dashboard_calls = 0
    orig_collect = api_app_mod.collect_dashboard_payload

    def _counted_collect(root: Path) -> dict[str, Any]:
        nonlocal dashboard_calls
        dashboard_calls += 1
        return orig_collect(root)

    monkeypatch.setattr(api_app_mod, "build_desk_analytics_payload", _counted_analytics)
    monkeypatch.setattr(api_app_mod, "collect_dashboard_payload", _counted_collect)

    app = create_app(data_root=data_root, build_sha="perf-test", warmup=False)
    client = TestClient(app)

    assert client.get("/api/v1/overview").status_code == 200
    assert client.get("/api/v1/analytics").status_code == 200
    assert client.get("/api/v1/diagnostics/doctor").status_code == 200
    assert analytics_calls == 1
    assert dashboard_calls == 1

    # Repeatedly mutate both sub-second v2 daemon files with different sizes/mtimes
    for step in range(2, 6):
        _write_json(
            data_root / "hl_market_data_bus" / "snapshot.json",
            {
                "seq": step * 100,
                "ts_ms": 1_796_100_000_000 + step * 500,
                "ws_connected": True,
                "dropped_messages": step,
                "bbo_by_coin": {"BTC": [100_000.0 + step, 100_001.0 + step, 1_796_100_000_000 + step * 500]},
                "pad": "x" * (step * 17),
            },
        )
        _write_json(
            data_root / "hl_low_latency_runner" / "state.json",
            {
                "observed_at_ms": 1_796_100_000_000 + step * 250,
                "status": "ok",
                "halted": False,
                "mm_quotes_refreshed": step * 3,
                "cycle_latency_us": 10.0 + step,
                "pad": "y" * (step * 13),
            },
        )
        assert client.get("/api/v1/overview").status_code == 200
        assert client.get("/api/v1/analytics").status_code == 200
        assert client.get("/api/v1/diagnostics/doctor").status_code == 200

    assert analytics_calls == 1
    assert dashboard_calls == 1

    # Meanwhile /api/v1/v2/architecture MUST still observe the latest realtime values immediately
    v2_resp = client.get("/api/v1/v2/architecture")
    assert v2_resp.status_code == 200
    v2_body = v2_resp.json()
    assert v2_body["market_data_bus"]["seq"] == 500
    assert v2_body["market_data_bus"]["dropped_messages"] == 5
    assert v2_body["low_latency_runner"]["mm_quotes_refreshed"] == 15


@pytest.mark.usefixtures("frozen_api_cache_clock")
def test_metrics_caches_analytics_and_diagnostics_while_reflecting_bus_mutations_immediately(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data_root = tmp_path / "paper"
    data_root.mkdir(parents=True)
    _write_json(
        data_root / "hl_market_data_bus" / "snapshot.json",
        {
            "seq": 10,
            "ts_ms": 1_796_100_000_000,
            "ws_connected": True,
            "stale_coins": [],
            "dropped_messages": 5,
            "bbo_by_coin": {"BTC": [100_000.0, 100_001.0, 1_796_100_000_000]},
        },
    )

    analytics_calls = 0
    diag_calls = 0
    render_calls = 0

    orig_analytics = api_app_mod.build_desk_analytics_payload
    orig_diag = api_app_mod.build_metrics_diagnostics_bundle
    orig_render = api_app_mod.render_prometheus_metrics

    def _counted_analytics(root: Path, **kwargs: Any) -> dict[str, Any]:
        nonlocal analytics_calls
        analytics_calls += 1
        return orig_analytics(root, **kwargs)

    def _counted_diag(root: Path, **kwargs: Any) -> dict[str, Any]:
        nonlocal diag_calls
        diag_calls += 1
        return orig_diag(root, **kwargs)

    def _counted_render(*args: Any, **kwargs: Any) -> str:
        nonlocal render_calls
        render_calls += 1
        return orig_render(*args, **kwargs)

    monkeypatch.setattr(api_app_mod, "build_desk_analytics_payload", _counted_analytics)
    monkeypatch.setattr(api_app_mod, "build_metrics_diagnostics_bundle", _counted_diag)
    monkeypatch.setattr(api_app_mod, "render_prometheus_metrics", _counted_render)

    app = create_app(data_root=data_root, build_sha="metrics-cache", warmup=False)
    client = TestClient(app)

    r1 = client.get("/api/v1/metrics")
    assert r1.status_code == 200
    assert "hl_v2_market_data_dropped_messages 5" in r1.text
    assert "hl_v2_market_data_ws_connected 1" in r1.text
    assert analytics_calls == 1
    assert diag_calls == 1
    assert render_calls == 1

    # Repeated scrape with unchanged files hits full metrics_response_cache (0 extra renders!)
    r2 = client.get("/api/v1/metrics")
    assert r2.status_code == 200
    assert r2.text == r1.text
    assert analytics_calls == 1
    assert diag_calls == 1
    assert render_calls == 1

    # Mutate hl_market_data_bus/snapshot.json -> /api/v1/metrics reflects it IMMEDIATELY
    # while analytics & diagnostics_bundle stay 100% cached!
    _write_json(
        data_root / "hl_market_data_bus" / "snapshot.json",
        {
            "seq": 99,
            "ts_ms": 1_796_100_005_000,
            "ws_connected": False,
            "stale_coins": ["BTC", "ETH"],
            "dropped_messages": 42,
            "bbo_by_coin": {"BTC": [99_990.0, 99_995.0, 1_796_100_005_000]},
            "extra_padding_for_distinct_size": "updated_payload",
        },
    )
    r3 = client.get("/api/v1/metrics")
    assert r3.status_code == 200
    assert "hl_v2_market_data_dropped_messages 42" in r3.text
    assert "hl_v2_market_data_ws_connected 0" in r3.text
    assert "hl_v2_market_data_stale_coins 2" in r3.text
    assert analytics_calls == 1
    assert diag_calls == 1
    assert render_calls == 2


# --------------------------------------------------------------------------- 2. MarketDataBus Dirty-Seq, Hot Snapshot & Mid Filter


def test_market_data_bus_dirty_seq_hot_snapshot_and_spot_mid_filter(tmp_path: Path) -> None:
    assert default_hot_market_snapshot_path(tmp_path) == tmp_path / "hl_market_data_bus" / "hot_snapshot.json"
    assert shim_hot_snapshot_path(tmp_path) == default_hot_market_snapshot_path(tmp_path)

    store = SharedMarketSnapshotStore(tmp_path)
    bus = MarketDataBus(snapshot_store=store, max_stale_ms=10_000, ignore_spot_index_mids=True)
    bus.ws_connected = True
    t0 = 1_760_000_000_000

    # Subscribe book for BTC + xyz:NVDA, add trades + many allMids (including @-prefixed spot tokens)
    assert bus.ingest_ws_message(_make_l2_msg("BTC", 99_995.0, 100_005.0, ts_ms=t0), now_ms=t0)
    assert bus.ingest_ws_message(_make_l2_msg("xyz:NVDA", 130.0, 130.1, ts_ms=t0), now_ms=t0)
    for i in range(50):
        assert bus.ingest_ws_message(_make_trade_msg("BTC", 100_000.0 + i, 0.25, ts_ms=t0 + i, tid=1 + i), now_ms=t0 + i)

    mids_payload = {
        "channel": "allMids",
        "data": {
            "mids": {
                "BTC": "100000.0",
                "ETH": "3200.5",
                "xyz:NVDA": "130.05",
                "xyz:TSLA": "250.25",
                "@107": "1.234",
                "@142": "0.0056",
                **{f"ALT{i}": f"{10.0 + i}" for i in range(60)},
            }
        },
    }
    assert bus.ingest_ws_message(mids_payload, now_ms=t0 + 100)
    snap_full = bus.snapshot(now_ms=t0 + 100)
    assert "@107" not in snap_full.oracle_by_coin
    assert "@142" not in snap_full.oracle_by_coin
    assert snap_full.oracle_by_coin["BTC"] == pytest.approx(100_000.0)
    assert snap_full.oracle_by_coin["ETH"] == pytest.approx(3200.5)
    assert snap_full.oracle_by_coin["xyz:NVDA"] == pytest.approx(130.05)
    assert snap_full.oracle_by_coin["xyz:TSLA"] == pytest.approx(250.25)

    # Identical allMids payload skips unchanged prices without bumping seq
    seq_before_dup = bus.seq
    assert not bus.ingest_ws_message(mids_payload, now_ms=t0 + 150)
    assert bus.seq == seq_before_dup

    # Default ignore_spot_index_mids=False preserves backward compatibility for @-prefixed keys
    bus_default = MarketDataBus()
    assert bus_default.ingest_ws_message({"channel": "allMids", "data": {"mids": {"@107": "1.23", "BTC": "100000"}}})
    assert "@107" in bus_default.snapshot().oracle_by_coin

    # Dirty-seq flush: first flush writes both snapshot.json and hot_snapshot.json
    p1 = bus.flush_to_store(now_ms=t0 + 200)
    assert p1 == store.path
    assert store.path.is_file()
    assert store.hot_path.is_file()
    stat_full_1 = store.path.stat()
    stat_hot_1 = store.hot_path.stat()

    # Compact hot_snapshot.json contains ONLY subscribed book coins and zero trade-array bloat
    hot_raw = json.loads(store.hot_path.read_text(encoding="utf-8"))
    assert set(hot_raw["books_by_coin"].keys()) == {"BTC", "xyz:NVDA"}
    assert set(hot_raw["oracle_by_coin"].keys()) == {"BTC", "xyz:NVDA"}
    assert hot_raw["recent_trades_by_coin"] == {}
    assert store.hot_path.stat().st_size < store.path.stat().st_size

    # Second flush with unchanged seq skips redundant serialization & disk write
    assert bus.flush_to_store(now_ms=t0 + 250) is None
    assert bus.flush_hot_to_store(now_ms=t0 + 250) is None
    assert store.path.stat().st_ino == stat_full_1.st_ino
    assert store.hot_path.stat().st_ino == stat_hot_1.st_ino

    # force=True bypasses dirty-seq check
    assert bus.flush_to_store(now_ms=t0 + 300, force=True) == store.path

    # New WS message bumps seq -> hot flush updates hot_snapshot.json without rewriting full snapshot.json
    assert bus.ingest_ws_message(_make_l2_msg("BTC", 100_010.0, 100_020.0, ts_ms=t0 + 400), now_ms=t0 + 400)
    stat_full_before_hot = store.path.stat()
    hot_out = bus.flush_hot_to_store(now_ms=t0 + 400)
    assert hot_out == store.hot_path
    assert store.path.stat().st_ino == stat_full_before_hot.st_ino
    hot_snap = SharedMarketSnapshotStore(tmp_path, prefer_hot=True).read_latest(max_age_ms=5_000, now_ms=t0 + 450)
    assert hot_snap is not None
    assert hot_snap.books_by_coin["BTC"].best_bid == pytest.approx(100_010.0)


def test_market_data_daemon_flushes_hot_frequently_and_full_on_interval_startup_shutdown(tmp_path: Path) -> None:
    store = SharedMarketSnapshotStore(tmp_path)
    bus = MarketDataBus(snapshot_store=store, max_stale_ms=10_000, ignore_spot_index_mids=True)
    stop_event = asyncio.Event()
    t0 = 1_760_000_000_000

    class _FakeWS:
        def __init__(self) -> None:
            self.step = 0

        async def __aenter__(self) -> _FakeWS:
            return self

        async def __aexit__(self, *_args: Any) -> bool:
            return False

        async def send(self, _raw: str) -> None:
            return None

        async def recv(self) -> str:
            self.step += 1
            if self.step <= 4:
                await asyncio.sleep(0.025)
                return json.dumps(_make_l2_msg("BTC", 99_990.0 + self.step, 100_010.0 + self.step, ts_ms=t0 + self.step * 25))
            stop_event.set()
            raise asyncio.TimeoutError

    full_calls = 0
    hot_calls = 0
    orig_full = bus.flush_to_store
    orig_hot = bus.flush_hot_to_store

    def _spy_full(*args: Any, **kwargs: Any) -> Path | None:
        nonlocal full_calls
        res = orig_full(*args, **kwargs)
        if res is not None:
            full_calls += 1
        return res

    def _spy_hot(*args: Any, **kwargs: Any) -> Path | None:
        nonlocal hot_calls
        res = orig_hot(*args, **kwargs)
        if res is not None:
            hot_calls += 1
        return res

    bus.flush_to_store = _spy_full  # type: ignore[method-assign]
    bus.flush_hot_to_store = _spy_hot  # type: ignore[method-assign]

    daemon = MarketDataDaemon(
        bus,
        ["BTC"],
        flush_interval_sec=0.05,
        full_snapshot_interval_sec=10.0,
        ws_connect_fn=lambda _u, **_kw: _FakeWS(),
    )
    summary = asyncio.run(daemon.run(stop_event=stop_event, duration_sec=2.0))
    assert summary["messages_ingested"] == 4
    # Startup + shutdown = 2 full flushes; intermediate ticks flushed hot_snapshot.json without rewriting snapshot.json
    assert full_calls == 2
    assert hot_calls >= 3  # startup (via include_hot) + intermediate hot flush(es) + shutdown
    assert store.path.is_file()
    assert store.hot_path.is_file()


# --------------------------------------------------------------------------- 3. LowLatencyRunner Hot Snapshot Fast Path


def test_low_latency_runner_reads_fresh_hot_snapshot_and_falls_back_to_full(tmp_path: Path) -> None:
    ll_cli = _load_script_module("scripts/ops/run_hl_low_latency_runner.py", "run_hl_low_latency_runner_perf")
    t0 = 1_760_000_000_000

    store = SharedMarketSnapshotStore(default_market_snapshot_path(tmp_path), prefer_hot=True)
    full_book = BookSnapshot(
        coin="xyz:NVDA",
        best_bid=120.0,
        best_ask=120.1,
        bid_sz1=10.0,
        ask_sz1=10.0,
        bid_usd1=1200.0,
        ask_usd1=1201.0,
        top5_depth_usd=10_000.0,
        mid_px=120.05,
        spread_bps=8.33,
        imbalance5=0.0,
        ts_ms=t0,
    )
    hot_book = BookSnapshot(
        coin="xyz:NVDA",
        best_bid=130.0,
        best_ask=130.1,
        bid_sz1=15.0,
        ask_sz1=15.0,
        bid_usd1=1950.0,
        ask_usd1=1951.5,
        top5_depth_usd=15_000.0,
        mid_px=130.05,
        spread_bps=7.69,
        imbalance5=0.0,
        ts_ms=t0 + 400,
    )
    full_snap = MarketDataSnapshot(
        seq=10,
        ts_ms=t0,
        bbo_by_coin={"xyz:NVDA": (120.0, 120.1, t0)},
        books_by_coin={"xyz:NVDA": full_book},
        recent_trades_by_coin={},
        oracle_by_coin={"xyz:NVDA": 120.05},
        funding_by_coin={},
        stale_coins=(),
        ws_connected=True,
        reconnect_count=0,
        dropped_messages=0,
    )
    hot_snap = MarketDataSnapshot(
        seq=25,
        ts_ms=t0 + 400,
        bbo_by_coin={"xyz:NVDA": (130.0, 130.1, t0 + 400)},
        books_by_coin={"xyz:NVDA": hot_book},
        recent_trades_by_coin={},
        oracle_by_coin={"xyz:NVDA": 130.05},
        funding_by_coin={},
        stale_coins=(),
        ws_connected=True,
        reconnect_count=0,
        dropped_messages=0,
    )

    store.publish(full_snap)
    store.publish_hot(hot_snap)

    cfg = LowLatencyRunnerConfig(max_quote_age_ms=1_500.0, max_feed_stale_ms=5_000.0, hip3_growth_only=True, dry_run=True)
    reg = InstrumentRegistry()
    reg.register(
        InstrumentSpec(
            symbol="xyz:NVDA",
            dex="xyz",
            base_symbol="NVDA",
            is_crypto_dvol_sensitive=False,
            is_us_equity=True,
            growth_mode=True,
            deployer_fee_scale=1.0,
            maker_fee_bps=0.30,
            taker_fee_bps=0.90,
            only_isolated=True,
            sz_decimals=2,
            max_leverage=20,
            oi_usd=10_000_000.0,
            day_vol_usd=25_000_000.0,
            impact_spread_bps=3.0,
        )
    )
    runner = LowLatencyExecutionRunner(config=cfg, data_root=tmp_path, registry=reg, mm_coins=["xyz:NVDA"])

    # 1. Fresh hot_snapshot.json is preferred over snapshot.json (seq=25 vs seq=10)
    loaded = runner.read_latest_snapshot(store, now_ms=t0 + 500)
    assert loaded is not None
    assert loaded.seq == 25
    assert loaded.books_by_coin["xyz:NVDA"].best_bid == pytest.approx(130.0)

    state_hot = ll_cli.run_low_latency_once(
        tmp_path,
        coins=["xyz:NVDA"],
        config=cfg,
        now_ms=t0 + 500,
        runner=runner,
        snapshot_store=store,
    )
    assert state_hot["status"] == "ok"
    assert state_hot["seq"] == 25

    # Per-coin params cache returns identical objects on repeated ticks
    spec1, params1 = runner._resolve_coin_spec_and_params("xyz:NVDA")
    spec2, params2 = runner._resolve_coin_spec_and_params("xyz:NVDA")
    assert spec1 is spec2
    assert params1 is params2

    # 2. Stale hot_snapshot.json seamlessly falls back to fresh snapshot.json
    stale_hot = MarketDataSnapshot(
        seq=5,
        ts_ms=t0 - 20_000,
        bbo_by_coin=hot_snap.bbo_by_coin,
        books_by_coin=hot_snap.books_by_coin,
        recent_trades_by_coin={},
        oracle_by_coin=hot_snap.oracle_by_coin,
        funding_by_coin={},
        stale_coins=(),
        ws_connected=True,
        reconnect_count=0,
        dropped_messages=0,
    )
    store.publish_hot(stale_hot)
    state_fallback_stale = ll_cli.run_low_latency_once(
        tmp_path,
        coins=["xyz:NVDA"],
        config=cfg,
        now_ms=t0 + 1_000,
        runner=runner,
        snapshot_store=store,
    )
    assert state_fallback_stale["status"] == "ok"
    assert state_fallback_stale["seq"] == 10

    # 3. Missing hot_snapshot.json seamlessly falls back to snapshot.json
    store.hot_path.unlink()
    state_fallback_missing = ll_cli.run_low_latency_once(
        tmp_path,
        coins=["xyz:NVDA"],
        config=cfg,
        now_ms=t0 + 1_200,
        runner=runner,
        snapshot_store=store,
    )
    assert state_fallback_missing["status"] == "ok"
    assert state_fallback_missing["seq"] == 10
