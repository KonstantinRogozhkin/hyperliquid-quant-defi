"""Comprehensive tests for Architecture v2.2 Pillar 1 (ADR-002):
- Shared async WebSocket MarketDataBus & SharedMarketSnapshotStore
- MarketDataDaemon offline reconnect/subscribe/flush + CLI entrypoint
- LowLatencyExecutionRunner (fail-closed circuit breaker/staleness, sub-2s quote age,
  HIP-3 Growth Mode, BTC DVOL TradFi isolation, INV-07 :00 pre-settlement window)
- Backward-compatible process plane split (all|execution|batch) in scheduler.py
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from hl_quant.execution_core import ExecutionCore, L2TopBook, PaperL2QueueAdapter
from hl_quant.hl_testnet_executor import AssetSpec, PlannedOrder
from hl_quant.instrument_registry import FactorStore, InstrumentRegistry, InstrumentSpec
from hl_quant.low_latency_runner import (
    LowLatencyExecutionRunner,
    LowLatencyRunnerConfig,
    is_in_pre_settlement_window,
)
from hl_quant.market_data_bus import (
    HL_PUBLIC_WS_URL,
    BookSnapshot,
    MarketDataBus,
    MarketDataDaemon,
    MarketDataSnapshot,
    SharedMarketSnapshotStore,
    default_market_snapshot_path,
)
from hl_quant.scheduler import (
    VALID_WORKER_PLANES,
    JobSpec,
    ScheduledJob,
    WorkerScheduler,
    app as scheduler_app,
    build_job_specs,
    filter_jobs_by_plane,
)

ROOT = Path(__file__).resolve().parents[1]


def _make_l2_msg(
    coin: str,
    bid: float,
    ask: float,
    *,
    bid_sz: float = 10.0,
    ask_sz: float = 12.0,
    ts_ms: int = 1_750_000_000_000,
) -> dict[str, Any]:
    return {
        "channel": "l2Book",
        "data": {
            "coin": coin,
            "time": ts_ms,
            "levels": [
                [
                    {"px": f"{bid}", "sz": f"{bid_sz}"},
                    {"px": f"{bid * 0.999}", "sz": f"{bid_sz * 2}"},
                    {"px": f"{bid * 0.998}", "sz": f"{bid_sz * 3}"},
                ],
                [
                    {"px": f"{ask}", "sz": f"{ask_sz}"},
                    {"px": f"{ask * 1.001}", "sz": f"{ask_sz * 2}"},
                    {"px": f"{ask * 1.002}", "sz": f"{ask_sz * 3}"},
                ],
            ],
        },
    }


def _make_bbo_msg(
    coin: str,
    bid: float,
    ask: float,
    *,
    bid_sz: float = 5.0,
    ask_sz: float = 5.0,
    ts_ms: int = 1_750_000_000_500,
) -> dict[str, Any]:
    return {
        "channel": "bbo",
        "data": {
            "coin": coin,
            "time": ts_ms,
            "bbo": [
                {"px": f"{bid}", "sz": f"{bid_sz}"},
                {"px": f"{ask}", "sz": f"{ask_sz}"},
            ],
        },
    }


def _make_trade_msg(
    coin: str,
    px: float,
    sz: float,
    *,
    side: str = "A",
    ts_ms: int = 1_750_000_000_600,
    tid: int = 101,
) -> dict[str, Any]:
    return {
        "channel": "trades",
        "data": [
            {
                "coin": coin,
                "side": side,
                "px": f"{px}",
                "sz": f"{sz}",
                "time": ts_ms,
                "tid": tid,
            }
        ],
    }


def _make_registry_with_nvda_and_btc() -> InstrumentRegistry:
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
    reg.register(
        InstrumentSpec(
            symbol="BTC",
            dex=None,
            base_symbol="BTC",
            is_crypto_dvol_sensitive=True,
            is_us_equity=False,
            growth_mode=False,
            deployer_fee_scale=0.0,
            maker_fee_bps=1.5,
            taker_fee_bps=4.5,
            only_isolated=False,
            sz_decimals=4,
            max_leverage=40,
            oi_usd=500_000_000.0,
            day_vol_usd=2_000_000_000.0,
            impact_spread_bps=1.0,
        )
    )
    return reg


# --------------------------------------------------------------------------- 1. BookSnapshot & SharedMarketSnapshotStore


def test_book_and_market_snapshot_roundtrip_and_l2_conversion():
    bk = BookSnapshot(
        coin="xyz:NVDA",
        best_bid=130.0,
        best_ask=130.10,
        bid_sz1=20.0,
        ask_sz1=25.0,
        bid_usd1=2600.0,
        ask_usd1=3252.5,
        top5_depth_usd=25_000.0,
        mid_px=130.05,
        spread_bps=7.68935,
        imbalance5=-0.12,
        ts_ms=1_750_000_000_000,
    )
    l2_top = bk.to_l2_top_book()
    assert isinstance(l2_top, L2TopBook)
    assert l2_top.coin == "xyz:NVDA"
    assert l2_top.best_bid == pytest.approx(130.0)
    assert l2_top.best_ask == pytest.approx(130.10)
    assert l2_top.top5_depth_usd == pytest.approx(25_000.0)

    bk2 = BookSnapshot.from_dict(bk.to_dict())
    assert bk2 == bk

    snap = MarketDataSnapshot(
        seq=7,
        ts_ms=1_750_000_001_000,
        bbo_by_coin={"xyz:NVDA": (130.0, 130.10, 1_750_000_000_000)},
        books_by_coin={"xyz:NVDA": bk},
        recent_trades_by_coin={"xyz:NVDA": [{"coin": "xyz:NVDA", "px": 130.05, "sz": 2.0, "side": "buy", "time": 1_750_000_000_500}]},
        oracle_by_coin={"xyz:NVDA": 130.04},
        funding_by_coin={"xyz:NVDA": 0.0001},
        stale_coins=("SOL",),
        ws_connected=True,
        reconnect_count=2,
        dropped_messages=3,
    )
    snap2 = MarketDataSnapshot.from_dict(snap.to_dict())
    assert snap2 == snap
    assert isinstance(snap2.bbo_by_coin["xyz:NVDA"], tuple)
    assert snap2.stale_coins == ("SOL",)


def test_shared_market_snapshot_store_atomic_cache_staleness_and_corrupt(tmp_path: Path):
    assert default_market_snapshot_path(tmp_path) == tmp_path / "hl_market_data_bus" / "snapshot.json"
    store = SharedMarketSnapshotStore(tmp_path)
    assert store.read_latest() is None

    bus = MarketDataBus(snapshot_store=store, max_stale_ms=5_000)
    bus.ws_connected = True
    t0 = 1_750_000_000_000
    assert bus.ingest_ws_message(_make_l2_msg("BTC", 99_990.0, 100_010.0, ts_ms=t0), now_ms=t0)
    out_path = bus.flush_to_store(now_ms=t0)
    assert out_path == store.path
    assert out_path.is_file()

    # Cross-process reader sees published snapshot and caches via stat()
    reader = SharedMarketSnapshotStore(tmp_path)
    s1 = reader.read_latest(max_age_ms=2_000, now_ms=t0 + 1_000)
    assert s1 is not None
    assert s1.seq == 1
    assert s1.books_by_coin["BTC"].best_bid == pytest.approx(99_990.0)

    s2 = reader.read_latest(max_age_ms=2_000, now_ms=t0 + 1_500)
    assert s2 is s1  # stat() cache hit

    # Stale past max_age_ms returns None
    assert reader.read_latest(max_age_ms=2_000, now_ms=t0 + 2_500) is None

    # Corrupt JSON fails soft (returns None, never raises)
    store.path.write_text("{corrupt json", encoding="utf-8")
    assert reader.read_latest() is None


# --------------------------------------------------------------------------- 2. MarketDataBus Channels, Backpressure & Paper Sync


def test_market_data_bus_channels_factor_store_staleness_and_non_finite():
    fs = FactorStore()
    bus = MarketDataBus(factor_store=fs, max_stale_ms=5_000, max_trades_per_coin=3)
    bus.ws_connected = True
    t0 = 1_750_000_000_000

    # 1. l2Book updates book + FactorStore
    assert bus.ingest_ws_message(_make_l2_msg("BTC", 100_000.0, 100_020.0, bid_sz=2.0, ask_sz=2.0, ts_ms=t0), now_ms=t0)
    f_btc = fs.get("BTC")
    assert f_btc is not None
    assert f_btc.bbo_spread_bps == pytest.approx(2.0, rel=1e-3)
    assert f_btc.top5_depth_usd is not None and f_btc.top5_depth_usd > 200_000.0

    # 2. bbo preserves 5-level depth from prior l2Book while updating touch
    assert bus.ingest_ws_message(_make_bbo_msg("BTC", 100_005.0, 100_015.0, bid_sz=1.0, ask_sz=1.0, ts_ms=t0 + 500), now_ms=t0 + 500)
    snap = bus.snapshot(now_ms=t0 + 500)
    assert snap.books_by_coin["BTC"].best_bid == pytest.approx(100_005.0)
    assert snap.books_by_coin["BTC"].top5_depth_usd > 200_000.0

    # 3. trades bounded ring buffer (maxlen=3)
    for i in range(5):
        assert bus.ingest_ws_message(
            _make_trade_msg("BTC", 100_010.0 + i, 0.5, side="B", ts_ms=t0 + 600 + i, tid=10 + i),
            now_ms=t0 + 600 + i,
        )
    snap_tr = bus.snapshot(now_ms=t0 + 700)
    assert len(snap_tr.recent_trades_by_coin["BTC"]) == 3
    assert [t["tid"] for t in snap_tr.recent_trades_by_coin["BTC"]] == [12, 13, 14]

    # 4. allMids + activeAssetCtx update oracle, funding, and FactorStore impact_spread_bps
    assert bus.ingest_ws_message({"channel": "allMids", "data": {"mids": {"ETH": "2500.5", "BAD": "nan"}}}, now_ms=t0 + 800)
    assert bus.ingest_ws_message(
        {
            "channel": "activeAssetCtx",
            "data": {
                "coin": "BTC",
                "ctx": {
                    "oraclePx": "100012.5",
                    "funding": "0.000125",
                    "impactPxs": ["100000.0", "100025.0"],
                },
            },
        },
        now_ms=t0 + 900,
    )
    snap_ctx = bus.snapshot(now_ms=t0 + 900)
    assert snap_ctx.oracle_by_coin["ETH"] == pytest.approx(2500.5)
    assert "BAD" not in snap_ctx.oracle_by_coin
    assert snap_ctx.oracle_by_coin["BTC"] == pytest.approx(100_012.5)
    assert snap_ctx.funding_by_coin["BTC"] == pytest.approx(0.000125)
    assert fs.get("BTC").impact_spread_bps == pytest.approx(2.5, abs=0.05)

    # 5. Non-finite / invalid / crossed messages are cleanly ignored
    seq_before = bus.seq
    assert not bus.ingest_ws_message(_make_bbo_msg("BTC", float("nan"), 100_020.0), now_ms=t0 + 1_000)
    assert not bus.ingest_ws_message(_make_bbo_msg("BTC", 100_050.0, 100_010.0), now_ms=t0 + 1_000)  # crossed
    assert not bus.ingest_ws_message(_make_trade_msg("BTC", float("inf"), 1.0), now_ms=t0 + 1_000)
    assert not bus.ingest_ws_message({"channel": "unknown", "data": {}}, now_ms=t0 + 1_000)
    assert bus.seq == seq_before

    # 6. Staleness computation
    stale_snap = bus.snapshot(now_ms=t0 + 10_000)
    assert stale_snap.stale_coins == ("BTC",)


def test_market_data_bus_drop_oldest_backpressure():
    bus = MarketDataBus(max_stale_ms=10_000)
    bus.ws_connected = True
    q = bus.subscribe(maxsize=2)
    t0 = 1_750_000_000_000

    for i in range(6):
        assert bus.ingest_ws_message(_make_bbo_msg("BTC", 100_000.0 + i, 100_010.0 + i, ts_ms=t0 + i), now_ms=t0 + i)

    assert bus.dropped_messages == 4
    assert q.qsize() == 2
    first = q.get_nowait()
    second = q.get_nowait()
    # Oldest 4 were dropped; newest 2 (seq 5 and seq 6) remain
    assert first.seq == 5
    assert second.seq == 6
    bus.unsubscribe(q)


def test_market_data_bus_sync_paper_adapter_fifo_and_dedup():
    bus = MarketDataBus()
    bus.ws_connected = True
    t0 = 1_750_000_000_000
    bus.ingest_ws_message(_make_l2_msg("ETH", 2500.0, 2502.0, bid_sz=1.0, ask_sz=1.0, ts_ms=t0), now_ms=t0)

    adapter = PaperL2QueueAdapter(
        initial_equity_usd=50_000.0,
        meta={"ETH": AssetSpec(coin="ETH", sz_decimals=3, max_leverage=20)},
    )
    bus.sync_paper_adapter(adapter)
    assert "ETH" in adapter.books

    # Place resting ALO buy at 2500.0 (queue_ahead = 2500 USD)
    env = adapter.place_alo_order(
        PlannedOrder(coin="ETH", side="buy", sz=1.0, limit_px=2500.0, notional_usd=2500.0, tif="Alo")
    )
    assert env["response"]["response"]["data"]["statuses"][0]["resting"]["oid"] == 1

    # Aggressive sell print at 2500.0 for 2.0 ETH ($5000 -> clears $2500 queue + fills our 1.0 ETH!)
    bus.ingest_ws_message(_make_trade_msg("ETH", 2500.0, 2.0, side="A", ts_ms=t0 + 100, tid=77), now_ms=t0 + 100)
    fills1 = bus.sync_paper_adapter(adapter, since_trade_ts_ms=t0)
    assert len(fills1) == 1
    assert adapter.positions["ETH"] == pytest.approx(1.0)

    # Re-syncing with watermark t0 + 100 skips already-processed trades
    fills2 = bus.sync_paper_adapter(adapter, since_trade_ts_ms=t0 + 100)
    assert fills2 == []


# --------------------------------------------------------------------------- 3. MarketDataDaemon (Offline Async WS) & CLI


def test_market_data_daemon_offline_subscribe_reconnect_and_flush(tmp_path: Path):
    assert HL_PUBLIC_WS_URL == "wss://api.hyperliquid.xyz/ws"

    store = SharedMarketSnapshotStore(tmp_path)
    bus = MarketDataBus(snapshot_store=store, max_stale_ms=10_000)
    with pytest.raises(ValueError, match="wss://"):
        MarketDataDaemon(bus, ["BTC"], ws_url="http://api.hyperliquid.xyz/ws")

    sent_payloads: list[dict[str, Any]] = []
    attempts = {"n": 0}
    stop_event = asyncio.Event()

    class _FakeWS:
        def __init__(self, attempt: int) -> None:
            self.attempt = attempt
            self.idx = 0
            self.msgs = [
                json.dumps(_make_l2_msg("BTC", 99_990.0, 100_010.0, ts_ms=1_750_000_000_000)),
                json.dumps(_make_bbo_msg("BTC", 99_995.0, 100_005.0, ts_ms=1_750_000_000_200)),
            ]

        async def __aenter__(self) -> _FakeWS:
            return self

        async def __aexit__(self, *_args: Any) -> bool:
            return False

        async def send(self, raw: str) -> None:
            sent_payloads.append(json.loads(raw))

        async def recv(self) -> str:
            if self.attempt == 1:
                raise ConnectionResetError("simulated drop")
            if self.idx < len(self.msgs):
                m = self.msgs[self.idx]
                self.idx += 1
                return m
            stop_event.set()
            await asyncio.sleep(0.01)
            raise asyncio.TimeoutError

    def fake_connect(_url: str, **_kwargs: Any) -> _FakeWS:
        attempts["n"] += 1
        return _FakeWS(attempts["n"])

    daemon = MarketDataDaemon(
        bus,
        ["BTC", "xyz:NVDA"],
        flush_interval_sec=0.05,
        reconnect_base_sec=0.01,
        reconnect_max_sec=0.05,
        ws_connect_fn=fake_connect,
    )
    summary = asyncio.run(daemon.run(stop_event=stop_event, duration_sec=2.0))

    assert attempts["n"] >= 2
    assert summary["reconnect_count"] == 1
    assert summary["messages_ingested"] == 2
    assert summary["flushes"] >= 1
    sub_types = {(p.get("subscription") or {}).get("type") for p in sent_payloads if p.get("method") == "subscribe"}
    assert {"allMids", "bbo", "l2Book", "trades"}.issubset(sub_types)

    persisted = store.read_latest()
    assert persisted is not None
    assert persisted.books_by_coin["BTC"].best_bid == pytest.approx(99_995.0)


def test_market_data_daemon_cli_smoke(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    script_path = ROOT / "scripts/ops/run_hl_market_data_daemon.py"
    spec = importlib.util.spec_from_file_location("run_hl_market_data_daemon", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    async def fake_run(self: Any, stop_event: Any = None, *, duration_sec: float | None = None) -> dict[str, Any]:
        _ = stop_event
        return {
            "ws_url": self.ws_url,
            "coins": list(self.coins),
            "duration_sec": duration_sec or 0.0,
            "seq": 3,
            "messages_ingested": 3,
            "reconnect_count": 0,
            "dropped_messages": 0,
            "flushes": 1,
        }

    monkeypatch.setattr(mod.MarketDataDaemon, "run", fake_run)
    runner = CliRunner()
    res = runner.invoke(
        mod.app,
        [
            "--data-root",
            str(tmp_path),
            "--coins",
            "BTC,xyz:NVDA",
            "--duration-sec",
            "1.0",
            "--flush-interval-sec",
            "0.2",
            "--max-stale-ms",
            "5000",
        ],
    )
    assert res.exit_code == 0, res.output
    out = json.loads(res.output.strip())
    assert out["ws_url"] == HL_PUBLIC_WS_URL
    assert out["coins"] == ["BTC", "xyz:NVDA"]
    assert out["snapshot_path"] == str(tmp_path / "hl_market_data_bus" / "snapshot.json")

    bad = runner.invoke(mod.app, ["--coins", " , "])
    assert bad.exit_code == 2


# --------------------------------------------------------------------------- 4. LowLatencyExecutionRunner


def test_low_latency_runner_fail_closed_circuit_breaker_and_staleness(tmp_path: Path):
    reg = _make_registry_with_nvda_and_btc()
    adapter = PaperL2QueueAdapter(
        initial_equity_usd=50_000.0,
        meta={"xyz:NVDA": AssetSpec(coin="xyz:NVDA", sz_decimals=2, max_leverage=20, only_isolated=True, growth_mode=True)},
    )
    core = ExecutionCore(adapter=adapter, registry=reg)
    runner = LowLatencyExecutionRunner(
        config=LowLatencyRunnerConfig(max_quote_age_ms=1_500.0, max_feed_stale_ms=5_000.0, hip3_growth_only=True, dry_run=False),
        data_root=tmp_path,
        execution_core=core,
        mm_coins=["xyz:NVDA"],
    )

    t0 = int(datetime(2026, 12, 6, 14, 30, 0, tzinfo=timezone.utc).timestamp() * 1000)
    bus = MarketDataBus(max_stale_ms=5_000)
    bus.ws_connected = True
    bus.ingest_ws_message(_make_l2_msg("xyz:NVDA", 130.00, 130.10, bid_sz=20.0, ask_sz=20.0, ts_ms=t0), now_ms=t0)
    bus.sync_paper_adapter(adapter)

    # Healthy tick places resting ALO quotes on PaperL2QueueAdapter
    rep_ok = runner.on_snapshot(bus.snapshot(now_ms=t0), now_ms=t0)
    assert rep_ok.halted is False
    assert rep_ok.mm_quotes_refreshed == 1
    assert rep_ok.orders_submitted == 2
    assert len(adapter.resting_orders) == 2

    # 1. Tripped circuit_breaker.json halts and cancels resting quotes immediately
    (tmp_path / "circuit_breaker.json").write_text(
        json.dumps({"tripped": True, "severity": "halted", "reasons": [{"code": "drawdown_kill_switch"}]}),
        encoding="utf-8",
    )
    rep_cb = runner.on_snapshot(bus.snapshot(now_ms=t0 + 200), now_ms=t0 + 200)
    assert rep_cb.halted is True
    assert rep_cb.halt_reason == "circuit_breaker:drawdown_kill_switch"
    assert rep_cb.stale_quotes_cancelled == 1
    assert len(adapter.resting_orders) == 0

    # Clear circuit breaker and re-quote
    (tmp_path / "circuit_breaker.json").write_text(json.dumps({"tripped": False, "severity": "ok"}), encoding="utf-8")
    rep_re = runner.on_snapshot(bus.snapshot(now_ms=t0 + 400), now_ms=t0 + 400)
    assert rep_re.halted is False
    assert len(adapter.resting_orders) == 2

    # 2. Disconnected WS fails closed and cancels resting quotes
    bus.ws_connected = False
    rep_ws = runner.on_snapshot(bus.snapshot(now_ms=t0 + 600), now_ms=t0 + 600)
    assert rep_ws.halted is True
    assert rep_ws.halt_reason == "ws_disconnected"
    assert rep_ws.stale_quotes_cancelled == 1
    assert len(adapter.resting_orders) == 0

    # 3. Stale book fails closed
    bus.ws_connected = True
    rep_stale = runner.on_snapshot(bus.snapshot(now_ms=t0 + 6_500), now_ms=t0 + 6_500)
    assert rep_stale.halted is True
    assert rep_stale.halt_reason is not None and "stale_feed" in rep_stale.halt_reason


def test_low_latency_runner_sub_2s_quote_refresh_growth_mode_and_dvol_tradfi_isolation():
    reg = _make_registry_with_nvda_and_btc()
    fs = FactorStore()
    fs.update("xyz:NVDA", ts_ms=1_750_000_000_000, sigma_1s_bps=1.2)
    fs.update("BTC", ts_ms=1_750_000_000_000, sigma_1s_bps=1.5)

    # With hip3_growth_only=True, only xyz:NVDA is quoted; BTC is filtered out
    runner_growth = LowLatencyExecutionRunner(
        config=LowLatencyRunnerConfig(max_quote_age_ms=1_500.0, hip3_growth_only=True, dry_run=True),
        registry=reg,
        factor_store=fs,
        mm_coins=["xyz:NVDA", "BTC"],
    )
    t0 = int(datetime(2026, 12, 6, 14, 30, 0, tzinfo=timezone.utc).timestamp() * 1000)
    bus = MarketDataBus(max_stale_ms=10_000)
    bus.ws_connected = True
    bus.ingest_ws_message(_make_l2_msg("xyz:NVDA", 130.00, 130.10, bid_sz=20.0, ask_sz=20.0, ts_ms=t0), now_ms=t0)
    bus.ingest_ws_message(_make_l2_msg("BTC", 100_000.0, 100_050.0, bid_sz=2.0, ask_sz=2.0, ts_ms=t0), now_ms=t0)

    r0 = runner_growth.on_snapshot(bus.snapshot(now_ms=t0), now_ms=t0)
    assert r0.halted is False
    assert r0.mm_quotes_refreshed == 1
    assert "xyz:NVDA" in runner_growth.active_quotes
    assert "BTC" not in runner_growth.active_quotes
    assert runner_growth.last_decisions["BTC"].halt_reason is not None
    assert "non_hip3_growth_fee_excluded" in runner_growth.last_decisions["BTC"].halt_reason
    assert runner_growth.last_decisions["xyz:NVDA"].halt_reason is None

    # At +500ms (< 1500ms max_quote_age_ms) with identical prices -> deadband keeps existing quote
    r1 = runner_growth.on_snapshot(bus.snapshot(now_ms=t0 + 500), now_ms=t0 + 500)
    assert r1.stale_quotes_cancelled == 0
    assert r1.mm_quotes_refreshed == 0

    # At +1600ms (> 1500ms max_quote_age_ms) -> cancels stale quote and refreshes immediately!
    bus.ingest_ws_message(_make_bbo_msg("xyz:NVDA", 130.00, 130.10, bid_sz=20.0, ask_sz=20.0, ts_ms=t0 + 1_600), now_ms=t0 + 1_600)
    bus.ingest_ws_message(_make_bbo_msg("BTC", 100_000.0, 100_050.0, bid_sz=2.0, ask_sz=2.0, ts_ms=t0 + 1_600), now_ms=t0 + 1_600)
    r2 = runner_growth.on_snapshot(bus.snapshot(now_ms=t0 + 1_600), now_ms=t0 + 1_600)
    assert r2.stale_quotes_cancelled == 1
    assert r2.mm_quotes_refreshed == 1
    assert runner_growth.active_quotes["xyz:NVDA"]["quoted_ts_ms"] == t0 + 1_600

    # High BTC DVOL (85.0 > 75.0) must halt BTC but NEVER halt TradFi HIP-3 xyz:NVDA
    runner_both = LowLatencyExecutionRunner(
        config=LowLatencyRunnerConfig(max_quote_age_ms=1_500.0, hip3_growth_only=False, dry_run=True),
        registry=reg,
        factor_store=fs,
        mm_coins=["xyz:NVDA", "BTC"],
    )
    r_dvol = runner_both.on_snapshot(bus.snapshot(now_ms=t0 + 1_600), now_ms=t0 + 1_600, btc_dvol=85.0)
    assert r_dvol.halted is False
    assert r_dvol.mm_quotes_refreshed == 1
    assert "xyz:NVDA" in runner_both.active_quotes
    assert "BTC" not in runner_both.active_quotes
    assert runner_both.last_decisions["BTC"].halt_reason is not None
    assert "btc_dvol_halt" in runner_both.last_decisions["BTC"].halt_reason
    assert runner_both.last_decisions["xyz:NVDA"].halt_reason is None


def test_low_latency_runner_pre_settlement_window_inv07_and_async_loop():
    # Direct boundary checks for [-300s, -5s] before UTC :00:00
    t_before = int(datetime(2026, 12, 6, 14, 54, 59, tzinfo=timezone.utc).timestamp() * 1000)  # -301s
    t_start = int(datetime(2026, 12, 6, 14, 55, 0, tzinfo=timezone.utc).timestamp() * 1000)   # -300s
    t_mid = int(datetime(2026, 12, 6, 14, 56, 30, tzinfo=timezone.utc).timestamp() * 1000)    # -210s
    t_end = int(datetime(2026, 12, 6, 14, 59, 55, tzinfo=timezone.utc).timestamp() * 1000)    # -5s
    t_late = int(datetime(2026, 12, 6, 14, 59, 56, tzinfo=timezone.utc).timestamp() * 1000)   # -4s
    t_top = int(datetime(2026, 12, 6, 15, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)      # 0s
    t_next_hr = int(datetime(2026, 12, 6, 15, 56, 30, tzinfo=timezone.utc).timestamp() * 1000)

    assert not is_in_pre_settlement_window(t_before)
    assert is_in_pre_settlement_window(t_start)
    assert is_in_pre_settlement_window(t_mid)
    assert is_in_pre_settlement_window(t_end)
    assert not is_in_pre_settlement_window(t_late)
    assert not is_in_pre_settlement_window(t_top)

    triggered_seqs: list[int] = []
    runner = LowLatencyExecutionRunner(
        config=LowLatencyRunnerConfig(hip3_growth_only=True, dry_run=True),
        on_pre_settlement=lambda snap: triggered_seqs.append(snap.seq) or 1,
    )
    bus = MarketDataBus(max_stale_ms=10_000)
    bus.ws_connected = True

    # Outside window -> no trigger
    bus.ingest_ws_message(_make_l2_msg("xyz:NVDA", 130.0, 130.1, ts_ms=t_before), now_ms=t_before)
    r_out = runner.on_snapshot(bus.snapshot(now_ms=t_before), now_ms=t_before)
    assert r_out.pre_settlement_triggered is False
    assert triggered_seqs == []

    # Inside window -> triggers once for 15:00 UTC epoch
    bus.ingest_ws_message(_make_bbo_msg("xyz:NVDA", 130.0, 130.1, ts_ms=t_mid), now_ms=t_mid)
    r_in1 = runner.on_snapshot(bus.snapshot(now_ms=t_mid), now_ms=t_mid)
    assert r_in1.pre_settlement_triggered is True
    assert r_in1.orders_submitted == 1
    assert len(triggered_seqs) == 1

    # Second tick in same hour does NOT re-trigger
    bus.ingest_ws_message(_make_bbo_msg("xyz:NVDA", 130.0, 130.1, ts_ms=t_mid + 5_000), now_ms=t_mid + 5_000)
    r_in2 = runner.on_snapshot(bus.snapshot(now_ms=t_mid + 5_000), now_ms=t_mid + 5_000)
    assert r_in2.pre_settlement_triggered is False
    assert len(triggered_seqs) == 1

    # Next UTC hour pre-settlement window triggers cleanly
    bus.ingest_ws_message(_make_bbo_msg("xyz:NVDA", 130.0, 130.1, ts_ms=t_next_hr), now_ms=t_next_hr)
    r_hr2 = runner.on_snapshot(bus.snapshot(now_ms=t_next_hr), now_ms=t_next_hr)
    assert r_hr2.pre_settlement_triggered is True
    assert len(triggered_seqs) == 2

    # Async bus consumption loop
    async def _exercise_async() -> list[Any]:
        async_bus = MarketDataBus(max_stale_ms=60_000)
        async_bus.ws_connected = True
        async_runner = LowLatencyExecutionRunner(config=LowLatencyRunnerConfig(dry_run=True))
        stop_ev = asyncio.Event()

        async def _producer() -> None:
            await asyncio.sleep(0.01)
            async_bus.ingest_ws_message(_make_l2_msg("xyz:NVDA", 130.0, 130.1, ts_ms=t_before), now_ms=t_before)
            async_bus.ingest_ws_message(_make_bbo_msg("xyz:NVDA", 130.02, 130.12, ts_ms=t_before + 100), now_ms=t_before + 100)

        task = asyncio.create_task(async_runner.run(async_bus, stop_event=stop_ev, max_ticks=2))
        await _producer()
        return await asyncio.wait_for(task, timeout=2.0)

    reports = asyncio.run(_exercise_async())
    assert len(reports) == 2
    assert all(not r.halted for r in reports)


# --------------------------------------------------------------------------- 5. Scheduler Plane Separation (Backward-Compatible)


def test_scheduler_plane_separation_and_backward_compatibility(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    assert VALID_WORKER_PLANES == ("all", "execution", "batch")
    assert ScheduledJob is JobSpec

    # Backward compat: constructing JobSpec without `plane` defaults to "batch"
    legacy_job = JobSpec(
        name="legacy_test_job",
        description="legacy",
        cron_expr="0 * * * *",
        minutes=(0,),
        hours=None,
        timeout_s=30,
        readonly=True,
        bootstrap_eligible=False,
        build_command=lambda _r, _d, _t: ["echo"],
        is_enabled=lambda: (True, "active"),
        has_required_credentials=lambda: (True, "ok"),
    )
    assert legacy_job.plane == "batch"

    all_jobs = build_job_specs()
    assert len(all_jobs) == 32
    exec_jobs = filter_jobs_by_plane(all_jobs, "execution")
    batch_jobs = filter_jobs_by_plane(all_jobs, "batch")
    all_filtered = filter_jobs_by_plane(all_jobs, "all")

    assert len(all_filtered) == 32
    exec_names = {j.name for j in exec_jobs}
    batch_names = {j.name for j in batch_jobs}
    assert exec_names.isdisjoint(batch_names)
    assert len(exec_names | batch_names) == 32

    # Execution plane includes latency-critical & live risk jobs
    assert {
        "testnet_executor",
        "testnet_orphan_watchdog",
        "testnet_risk_probe",
        "testnet_reconciliation",
        "mm_paper_queue",
        "micro_alpha_paper",
        "stat_arb_exit_monitor",
        "carry_risk_monitor",
    }.issubset(exec_names)

    # Batch plane includes heavy calibration/study/allocator/analytics jobs
    assert {
        "mm_calibration",
        "settlement_study",
        "autopilot_allocator",
        "testnet_attribution",
        "onchain_events",
        "market_snapshot",
    }.issubset(batch_names)

    # Default WorkerScheduler with no HL_WORKER_PLANE runs all 32 jobs
    monkeypatch.delenv("HL_WORKER_PLANE", raising=False)
    sched_all = WorkerScheduler(data_dir=tmp_path, telegram_enabled=False)
    assert sched_all.plane == "all"
    assert len(sched_all.jobs) == 32

    # Env var HL_WORKER_PLANE=execution filters cleanly
    monkeypatch.setenv("HL_WORKER_PLANE", "execution")
    sched_exec = WorkerScheduler(data_dir=tmp_path, telegram_enabled=False)
    assert sched_exec.plane == "execution"
    assert {j.name for j in sched_exec.jobs} == exec_names
    status_doc = sched_exec.publish_status()
    assert status_doc["plane"] == "execution"
    assert all(j["plane"] == "execution" for j in status_doc["jobs"])

    # Invalid plane raises ValueError
    with pytest.raises(ValueError, match="Invalid worker plane"):
        filter_jobs_by_plane(all_jobs, "invalid_plane")

    # CLI --plane flag works and rejects invalid values
    cli = CliRunner()
    res_exec = cli.invoke(scheduler_app, ["--data-dir", str(tmp_path), "--plane", "execution", "--list"])
    assert res_exec.exit_code == 0, res_exec.output
    assert "mm_paper_queue" in res_exec.output
    assert "mm_calibration" not in res_exec.output

    res_batch = cli.invoke(scheduler_app, ["--data-dir", str(tmp_path), "--plane", "batch", "--list"])
    assert res_batch.exit_code == 0, res_batch.output
    assert "mm_calibration" in res_batch.output
    assert "testnet_executor" not in res_batch.output

    res_bad = cli.invoke(scheduler_app, ["--data-dir", str(tmp_path), "--plane", "bogus", "--list"])
    assert res_bad.exit_code == 2


def test_scheduler_multi_plane_status_merge_and_v2_opt_in_jobs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Running execution and batch schedulers on the same data_dir merges hl_worker_status.json cleanly."""
    monkeypatch.setenv("HL_USE_XS_META_COMBINER", "true")
    monkeypatch.setenv("HL_ENABLE_V2_SHADOW_JOBS", "true")

    sched_exec = WorkerScheduler(data_dir=tmp_path, telegram_enabled=False, plane="execution")
    sched_batch = WorkerScheduler(data_dir=tmp_path, telegram_enabled=False, plane="batch")

    batch_names = {j.name for j in sched_batch.jobs}
    assert "xs_meta_combiner" in batch_names
    assert "xsec_alpha_paper" not in batch_names
    assert "unified_portfolio_shadow" in batch_names
    assert "shadow_runner_eval" in batch_names

    st1 = sched_exec.publish_status()
    assert st1["plane"] == "execution"
    assert len(st1["jobs"]) == len(sched_exec.jobs)

    st2 = sched_batch.publish_status()
    assert st2["plane"] == "multi"
    assert set(st2["planes"].keys()) == {"execution", "batch"}
    merged_names = {j["name"] for j in st2["jobs"]}
    assert {j.name for j in sched_exec.jobs}.issubset(merged_names)
    assert batch_names.issubset(merged_names)


def test_all_scheduler_job_cli_flags_match_target_typer_scripts(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every CLI flag passed by scheduler.py must exist on its target Typer CLI command."""
    import importlib.util
    import typer.main
    from hl_quant.scheduler import _apply_optional_v2_scheduler_jobs

    monkeypatch.setenv("HL_USE_XS_META_COMBINER", "true")
    monkeypatch.setenv("HL_ENABLE_V2_SHADOW_JOBS", "true")
    root = Path(__file__).resolve().parents[1]
    all_jobs = list(build_job_specs()) + _apply_optional_v2_scheduler_jobs(build_job_specs())
    seen: set[str] = set()
    mismatches: list[tuple[str, str, str]] = []
    for job in all_jobs:
        if job.name in seen:
            continue
        seen.add(job.name)
        cmd = job.build_command(root, root / "data", False)
        if len(cmd) < 2 or not str(cmd[1]).endswith(".py"):
            continue
        script = Path(cmd[1])
        spec = importlib.util.spec_from_file_location(f"cli_check_{job.name}", script)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        app_obj = getattr(mod, "app", None)
        if app_obj is None:
            continue
        click_cmd = typer.main.get_command(app_obj)
        # Support multi-subcommand Typer apps (e.g. `collect_hyperliquid_market_data.py snapshot ...`)
        args_tail = [str(a) for a in cmd[2:]]
        target_cmd = click_cmd
        if hasattr(click_cmd, "commands") and args_tail and not args_tail[0].startswith("-"):
            sub = click_cmd.commands.get(args_tail[0])
            if sub is not None:
                target_cmd = sub
                args_tail = args_tail[1:]
        valid_opts: set[str] = set()
        for p in getattr(target_cmd, "params", []):
            valid_opts.update(getattr(p, "opts", []))
            valid_opts.update(getattr(p, "secondary_opts", []))
        for arg in args_tail:
            if arg.startswith("--"):
                flag = arg.split("=")[0]
                if flag not in valid_opts:
                    mismatches.append((job.name, str(script), flag))
    assert mismatches == [], f"Scheduler CLI flag mismatches: {mismatches}"


