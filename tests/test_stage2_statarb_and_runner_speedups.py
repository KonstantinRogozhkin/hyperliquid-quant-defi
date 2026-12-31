"""Regression tests for Stage-2 Speedups Part 2:
1. Shared incremental 1h candle cache (`xsec_candle_cache`) + concurrent fetch in `hl_stat_arb_paper.py`.
2. Smart `state.json` write throttling in `scripts/ops/run_hl_low_latency_runner.py`.
"""

from __future__ import annotations

import json
from pathlib import Path
import threading
import time
from typing import Any

import httpx
import pytest
from typer.testing import CliRunner

from hl_quant import hl_stat_arb_paper as sa
from hl_quant.hl_xsec_alpha_paper import fetch_hypercore_candles_cached
from hl_quant.apps.low_latency_runner import LowLatencyRunnerConfig
from hl_quant.market_data_bus import (
    MarketDataBus,
    SharedMarketSnapshotStore,
    default_market_snapshot_path,
)

from hl_quant.apps.low_latency_daemon import daemon as ll_daemon
from scripts.ops import run_hl_low_latency_runner as ll_cli


def _make_hourly_candles(
    base_px: float,
    *,
    now_ms: int,
    bars: int,
    include_current_incomplete: bool = True,
) -> list[dict[str, Any]]:
    """Build synthetic HyperCore 1h candleSnapshot rows ending at ``now_ms``."""
    ms_h = 3_600_000
    cur_hour_ms = (now_ms // ms_h) * ms_h
    rows: list[dict[str, Any]] = []
    for idx in range(bars):
        t_open = cur_hour_ms - (bars - idx) * ms_h
        px = round(base_px * (1.0 + 0.0005 * ((idx % 7) - 3)), 4)
        rows.append({"t": t_open, "T": t_open + ms_h - 1, "c": str(px), "h": str(px * 1.002), "l": str(px * 0.998)})
    if include_current_incomplete:
        rows.append(
            {
                "t": cur_hour_ms,
                "T": cur_hour_ms + ms_h - 1,
                "c": str(round(base_px * 1.5, 4)),
            }
        )
    return rows


def _publish_fresh_snapshot(data_root: Path, *, ts_ms: int, coins_bbo: list[tuple[str, float, float]]) -> None:
    store = SharedMarketSnapshotStore(default_market_snapshot_path(data_root))
    bus = MarketDataBus(snapshot_store=store, max_stale_ms=10_000)
    bus.ws_connected = True
    for coin, bid, ask in coins_bbo:
        bus.ingest_ws_message(
            {
                "channel": "l2Book",
                "data": {
                    "coin": coin,
                    "time": ts_ms,
                    "levels": [
                        [{"px": str(bid), "sz": "50.0"}, {"px": str(bid * 0.999), "sz": "200.0"}],
                        [{"px": str(ask), "sz": "50.0"}, {"px": str(ask * 1.001), "sz": "200.0"}],
                    ],
                },
            },
            now_ms=ts_ms,
        )
    assert bus.flush_to_store(now_ms=ts_ms) is not None


# --------------------------------------------------------------------------- 1. Stat-Arb Shared Candle Cache & Concurrency


def test_stat_arb_reuses_warm_xsec_candle_cache_with_zero_http_requests(tmp_path: Path) -> None:
    now_ms = 1_796_600_120_000  # 2 minutes into an hour
    cur_hour_ms = (now_ms // 3_600_000) * 3_600_000
    cache_dir = tmp_path / "xsec_candle_cache"
    state_dir = tmp_path / "hl_stat_arb_paper"

    candles_by_coin = {
        "BTC": _make_hourly_candles(90_000.0, now_ms=now_ms, bars=120),
        "ETH": _make_hourly_candles(3_000.0, now_ms=now_ms, bars=120),
    }

    # Step 1: Warm shared xsec_candle_cache via XS sleeve fetcher
    warm_calls: list[str] = []

    def _warm_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        coin = str(body["req"]["coin"])
        warm_calls.append(coin)
        return httpx.Response(200, json=candles_by_coin[coin])

    with httpx.Client(transport=httpx.MockTransport(_warm_handler)) as warm_client:
        for coin in ("BTC", "ETH"):
            rows = fetch_hypercore_candles_cached(
                warm_client,
                coin,
                cur_hour_ms - 100 * 3_600_000,
                now_ms,
                cache_dir=cache_dir,
                fresh_ttl_ms=600_000,
            )
            assert len(rows) >= 100
    assert warm_calls == ["BTC", "ETH"]

    # Step 2: Stat-Arb fetcher MUST hit warm cache with ZERO HTTP requests and exclude incomplete hour
    http_calls_direct = 0

    def _fail_if_called(_request: httpx.Request) -> httpx.Response:
        nonlocal http_calls_direct
        http_calls_direct += 1
        raise AssertionError("Expected 0 HTTP requests against warm xsec_candle_cache")

    with httpx.Client(transport=httpx.MockTransport(_fail_if_called)) as no_http_client:
        closes_by_ts = sa._fetch_hourly_closes_by_ts(
            no_http_client,
            {"ETH", "BTC"},
            lookback_bars=60,
            now_ms=now_ms,
            candle_cache_dir=cache_dir,
            fresh_ttl_ms=600_000,
        )
    assert http_calls_direct == 0
    assert list(closes_by_ts.keys()) == ["BTC", "ETH"]
    for coin in ("BTC", "ETH"):
        assert len(closes_by_ts[coin]) == 60
        assert max(closes_by_ts[coin].keys()) < cur_hour_ms

    # Step 3: End-to-end run_stat_arb_paper_tick automatically points at state_dir.parent / "xsec_candle_cache"
    with httpx.Client(transport=httpx.MockTransport(_fail_if_called)) as no_http_client:
        res = sa.run_stat_arb_paper_tick(
            client=no_http_client,
            state_dir=state_dir,
            cfg=sa.StatArbPaperConfig(lookback_bars=60),
            now_ms=now_ms + 60_000,  # 1 minute later (still inside 10m fresh_ttl_ms)
            pairs=(("ETH", "BTC"),),
            live_marks={"ETH": 3_000.0, "BTC": 90_000.0},
            funding_rates_h={"ETH": 0.0, "BTC": 0.0},
        )
    assert http_calls_direct == 0
    assert res["status"] == "ok"


def test_stat_arb_extended_1440_lookback_caches_incrementally_and_preserves_all_bars(tmp_path: Path) -> None:
    now_ms = 1_796_600_120_000
    cache_dir = tmp_path / "xsec_candle_cache"
    all_btc = _make_hourly_candles(90_000.0, now_ms=now_ms, bars=1500)

    http_requests: list[tuple[int, int]] = []

    def _range_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        req = body["req"]
        s_ms = int(req["startTime"])
        e_ms = int(req["endTime"])
        http_requests.append((s_ms, e_ms))
        sliced = [r for r in all_btc if s_ms <= int(r["t"]) <= e_ms]
        return httpx.Response(200, json=sliced)

    # Tick 1 (cold): fetches recent 32d into xsec_candle_cache + older slice into .statarb_hist.json
    with httpx.Client(transport=httpx.MockTransport(_range_handler)) as mock_client:
        res1 = sa._fetch_hourly_closes_by_ts(
            mock_client,
            {"BTC"},
            lookback_bars=1440,
            now_ms=now_ms,
            candle_cache_dir=cache_dir,
            fresh_ttl_ms=600_000,
        )
    assert len(res1["BTC"]) == 1440
    assert len(http_requests) == 2
    assert (cache_dir / "BTC.json").is_file()
    assert (cache_dir / "BTC.statarb_hist.json").is_file()

    # Tick 2 (warm, 2 minutes later): ZERO HTTP requests and identical 1440 bars!
    http_requests.clear()
    with httpx.Client(transport=httpx.MockTransport(_range_handler)) as mock_client:
        res2 = sa._fetch_hourly_closes_by_ts(
            mock_client,
            {"BTC"},
            lookback_bars=1440,
            now_ms=now_ms + 120_000,
            candle_cache_dir=cache_dir,
            fresh_ttl_ms=600_000,
        )
    assert http_requests == []
    assert res2["BTC"] == res1["BTC"]


def test_stat_arb_concurrent_fetch_when_client_is_none_and_sequential_when_explicit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now_ms = 1_796_600_120_000
    coins = {"SOL", "ETH", "BTC", "AVAX", "LINK", "SUI"}
    candles = {c: _make_hourly_candles(100.0 + idx * 10.0, now_ms=now_ms, bars=80) for idx, c in enumerate(sorted(coins))}

    # 1. Explicit client -> strictly sequential on caller thread (zero worker threads spawned)
    caller_tid = threading.get_ident()
    seq_tids: set[int] = set()
    seq_order: list[str] = []

    def _seq_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        coin = str(body["req"]["coin"])
        seq_tids.add(threading.get_ident())
        seq_order.append(coin)
        return httpx.Response(200, json=candles[coin])

    with httpx.Client(transport=httpx.MockTransport(_seq_handler)) as explicit_client:
        seq_res = sa._fetch_hourly_closes_by_ts(
            explicit_client,
            coins,
            lookback_bars=60,
            now_ms=now_ms,
            candle_cache_dir=tmp_path / "seq_cache",
        )
    assert seq_tids == {caller_tid}
    assert seq_order == sorted(coins)
    assert list(seq_res.keys()) == sorted(coins)

    # 2. client=None -> bounded concurrent ThreadPoolExecutor with pooled httpx.Client & deterministic coin order
    lock = threading.Lock()
    in_flight = 0
    max_in_flight = 0
    conc_tids: set[int] = set()
    barrier = threading.Barrier(2, timeout=2.0)

    def _conc_handler(request: httpx.Request) -> httpx.Response:
        nonlocal in_flight, max_in_flight
        body = json.loads(request.content.decode("utf-8"))
        coin = str(body["req"]["coin"])
        with lock:
            in_flight += 1
            max_in_flight = max(max_in_flight, in_flight)
            conc_tids.add(threading.get_ident())
        try:
            try:
                barrier.wait()
            except threading.BrokenBarrierError:
                time.sleep(0.01)
            return httpx.Response(200, json=candles[coin])
        finally:
            with lock:
                in_flight -= 1

    real_httpx_client = httpx.Client

    def _mocked_client(*args: Any, **kwargs: Any) -> httpx.Client:
        kwargs["transport"] = httpx.MockTransport(_conc_handler)
        return real_httpx_client(*args, **kwargs)

    monkeypatch.setattr(sa.httpx, "Client", _mocked_client)

    conc_res = sa._fetch_hourly_closes_by_ts(
        None,
        coins,
        lookback_bars=60,
        now_ms=now_ms,
        candle_cache_dir=tmp_path / "conc_cache",
        max_workers=6,
    )
    assert max_in_flight >= 2, "Expected concurrent multi-coin candle fetches when client=None"
    assert len(conc_tids) >= 2
    assert list(conc_res.keys()) == sorted(coins)
    assert conc_res == seq_res


# --------------------------------------------------------------------------- 2. Low-Latency Runner State-Flush Throttle


def test_run_low_latency_once_write_state_flag(tmp_path: Path) -> None:
    data_root = tmp_path / "paper"
    data_root.mkdir(parents=True)
    state_path = data_root / "hl_low_latency_runner" / "state.json"
    now_ms = 1_796_600_000_000

    # Missing snapshot + write_state=False -> returns payload, does NOT touch state.json
    res_missing = ll_cli.run_low_latency_once(data_root, now_ms=now_ms, write_state=False)
    assert res_missing["status"] == "no_snapshot"
    assert res_missing["halted"] is True
    assert not state_path.exists()

    # Fresh snapshot + write_state=False -> returns full ok payload, still does NOT touch state.json
    _publish_fresh_snapshot(data_root, ts_ms=now_ms, coins_bbo=[("xyz:NVDA", 140.0, 140.14)])
    res_ok_no_write = ll_cli.run_low_latency_once(
        data_root,
        coins=["xyz:NVDA"],
        config=LowLatencyRunnerConfig(hip3_growth_only=True, dry_run=True),
        now_ms=now_ms,
        write_state=False,
    )
    assert res_ok_no_write["status"] == "ok"
    assert res_ok_no_write["active_coins"] == ["xyz:NVDA"]
    assert not state_path.exists()

    # Default write_state=True -> writes state.json atomically
    res_ok_write = ll_cli.run_low_latency_once(
        data_root,
        coins=["xyz:NVDA"],
        config=LowLatencyRunnerConfig(hip3_growth_only=True, dry_run=True),
        now_ms=now_ms,
    )
    assert res_ok_write["status"] == "ok"
    assert state_path.is_file()
    persisted = json.loads(state_path.read_text(encoding="utf-8"))
    assert persisted["status"] == "ok"
    assert persisted["active_coins"] == ["xyz:NVDA"]


def test_should_flush_runner_state_throttle_logic() -> None:
    base_state: dict[str, Any] = {
        "observed_at_ms": 1_796_600_000_000,
        "seq": 10,
        "status": "ok",
        "halted": False,
        "halt_reason": None,
        "mm_quotes_refreshed": 0,
        "stale_quotes_cancelled": 0,
        "pre_settlement_triggered": False,
        "orders_submitted": 0,
        "active_quotes_count": 1,
        "active_coins": ["xyz:NVDA"],
    }

    # 1. First tick always flushes
    assert ll_cli._should_flush_runner_state(
        base_state, None, ticks=0, now_mono=100.0, last_flush_mono=100.0, flush_interval_ms=2000
    )

    # 2. Unchanged no-op tick within interval -> suppressed!
    assert not ll_cli._should_flush_runner_state(
        {**base_state, "observed_at_ms": 1_796_600_000_500, "seq": 11},
        base_state,
        ticks=1,
        now_mono=100.5,
        last_flush_mono=100.0,
        flush_interval_ms=2000,
    )

    # 3. Immediate flush on quote refresh, cancel, order submit, or pre-settlement trigger
    for event_patch in (
        {"mm_quotes_refreshed": 1},
        {"stale_quotes_cancelled": 2},
        {"orders_submitted": 1},
        {"pre_settlement_triggered": True},
    ):
        assert ll_cli._should_flush_runner_state(
            {**base_state, **event_patch},
            base_state,
            ticks=2,
            now_mono=100.2,
            last_flush_mono=100.0,
            flush_interval_ms=2000,
        ), f"Expected immediate flush on {event_patch}"

    # 4. Immediate flush on status, halted, halt_reason, active_quotes_count, or active_coins change
    for diff_patch in (
        {"status": "halted"},
        {"halted": True},
        {"halt_reason": "circuit_breaker:dd"},
        {"active_quotes_count": 2},
        {"active_coins": ["ETH", "xyz:NVDA"]},
    ):
        assert ll_cli._should_flush_runner_state(
            {**base_state, **diff_patch},
            base_state,
            ticks=3,
            now_mono=100.2,
            last_flush_mono=100.0,
            flush_interval_ms=2000,
        ), f"Expected immediate flush on state diff {diff_patch}"

    # 5. Heartbeat interval elapsed -> flushes even if nothing changed
    assert ll_cli._should_flush_runner_state(
        {**base_state, "observed_at_ms": 1_796_600_002_000},
        base_state,
        ticks=4,
        now_mono=102.0,
        last_flush_mono=100.0,
        flush_interval_ms=2000,
    )


def test_low_latency_daemon_throttles_redundant_state_json_writes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data_root = tmp_path / "paper"
    data_root.mkdir(parents=True)
    now_ms = int(time.time() * 1000)
    _publish_fresh_snapshot(data_root, ts_ms=now_ms, coins_bbo=[("xyz:NVDA", 140.0, 140.14)])

    write_calls = 0
    orig_write = ll_cli._atomic_write_json

    def _counted_write(path: Path, payload: Any) -> Path:
        nonlocal write_calls
        write_calls += 1
        return orig_write(path, payload)

    # The daemon loop lives in hl_quant.apps.low_latency_daemon.daemon and looks the writer up there.
    monkeypatch.setattr(ll_daemon, "_atomic_write_json", _counted_write)

    cli_runner = CliRunner()
    res = cli_runner.invoke(
        ll_cli.app,
        [
            "--data-root",
            str(data_root),
            "--coins",
            "xyz:NVDA",
            "--max-quote-age-ms",
            "60000",
            "--poll-interval-ms",
            "10",
            "--state-flush-interval-ms",
            "10000",
            "--duration-sec",
            "0.12",
        ],
    )
    assert res.exit_code == 0, res.output
    doc = json.loads(res.stdout)
    ticks_executed = int(doc["ticks_executed"])
    assert ticks_executed >= 4
    # Tick 0 flushes initial quote creation + final shutdown flushes cancel => far fewer writes than ticks!
    assert write_calls >= 1, "state.json writer was never called (patch target drifted?)"
    assert write_calls <= 2, f"Expected throttled writes (<=2), got {write_calls} across {ticks_executed} ticks"
    assert (data_root / "hl_low_latency_runner" / "state.json").is_file()
