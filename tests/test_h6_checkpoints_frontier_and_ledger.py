"""Hypothesis #6 regression tests:
1. `hl_funding_settlement_study` incremental per-coin atomic checkpointing, mid-study resume,
   stale checkpoint pruning, and shared `xsec_funding_cache` reuse.
2. `hl_frontier_persistence` bounded ThreadPoolExecutor concurrency when live (`client=None`)
   with deterministic output ordering and strict sequential execution when an explicit `client`
   is supplied.
3. `scripts/ops/run_hl_low_latency_runner.py` opt-in shadow `OrderLedger` telemetry recording
   (`--record-shadow-ledger` / `HL_LL_RECORD_SHADOW_LEDGER`) populating `hl_order_ledger/shadow_summary.json`
   with `total_events > 0` and live SLO metrics while staying 100% dry-run / zero network calls.
"""

from __future__ import annotations

import asyncio
import json
import math
from pathlib import Path
import threading
import time
from typing import Any

import httpx
import pandas as pd
import pytest
from typer.testing import CliRunner

from hl_quant import hl_boros_fixed_funding as boros_mod
from hl_quant import hl_frontier_persistence as fp
from hl_quant import hl_funding_settlement_study as fss
from hl_quant import hl_hip3_builder_arb as hip3_mod
from hl_quant import hl_hyperevm_yield_stack as ys_mod
from hl_quant import hl_xsec_alpha_paper as xsec
from hl_quant.apps.low_latency_runner import LowLatencyRunnerConfig
from hl_quant.market_data_bus import (
    MarketDataBus,
    SharedMarketSnapshotStore,
    default_market_snapshot_path,
)
from hl_quant.metrics import build_openmetrics_text
from hl_quant.order_ledger import OrderLedger, default_order_ledger_path

from scripts.ops import run_hl_low_latency_runner as ll_cli


# --------------------------------------------------------------------------- Helpers


def _build_synthetic_15m_coin_series(
    base_hour_ms: int,
    *,
    hours: int = 24,
    funding_rate: str = "-0.0001",
    drop_bps: float = 8.0,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    hour = fss.HOUR_MS
    m15 = fss.FIFTEEN_MIN_MS
    candles: list[dict[str, Any]] = []
    funding: list[dict[str, Any]] = []
    for h in range(hours):
        t0 = base_hour_ms + h * hour
        funding.append({"time": t0, "fundingRate": funding_rate})
        if h >= 1:
            jitter = 0.004 * ((h % 3) - 1)
            p_post = 100.0 * (1.0 - drop_bps * 1e-4) + jitter
            candles.extend(
                [
                    {"t": t0 - m15, "T": t0 - 1, "o": "100.00", "c": "100.02", "v": "1000"},
                    {"t": t0, "T": t0 + m15 - 1, "o": "100.02", "c": f"{p_post:.4f}", "v": "1200"},
                    {"t": t0 + m15, "T": t0 + 2 * m15 - 1, "o": f"{p_post:.4f}", "c": f"{p_post - 0.02:.4f}", "v": "1100"},
                ]
            )
    return candles, funding


def _build_synthetic_5m_coin_series(
    base_hour_ms: int,
    *,
    hours: int = 20,
    funding_rate: str = "-0.0001",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    hour = fss.HOUR_MS
    m5 = fss.FIVE_MIN_MS
    candles: list[dict[str, Any]] = []
    funding: list[dict[str, Any]] = []
    for h in range(hours):
        t0 = base_hour_ms + h * hour
        funding.append({"time": t0, "fundingRate": funding_rate})
        if h >= 1:
            jitter = 0.003 * ((h % 3) - 1)
            c_post5 = 99.96 + jitter
            c_post15 = 99.94 + jitter
            candles.extend(
                [
                    {"t": t0 - 3 * m5, "T": t0 - 2 * m5 - 1, "o": "100.00", "c": "100.00", "v": "500"},
                    {"t": t0 - m5, "T": t0 - 1, "o": "100.00", "c": "100.04", "v": "600"},
                    {"t": t0, "T": t0 + m5 - 1, "o": "100.04", "c": f"{c_post5:.4f}", "v": "700"},
                    {"t": t0 + m5, "T": t0 + 2 * m5 - 1, "o": f"{c_post5:.4f}", "c": "99.95", "v": "650"},
                    {"t": t0 + 2 * m5, "T": t0 + 3 * m5 - 1, "o": "99.95", "c": f"{c_post15:.4f}", "v": "620"},
                ]
            )
    return candles, funding


def _fake_frontier_snaps(ts_ms: int) -> tuple[
    hip3_mod.Hip3ScannerSnapshot,
    boros_mod.BorosScannerSnapshot,
    ys_mod.HyperEvmYieldSnapshot,
]:
    hip3 = hip3_mod.Hip3ScannerSnapshot(
        observed_at_ms=ts_ms,
        ny_session="NY_REGULAR",
        builders_discovered=8,
        active_markets_count=120,
        total_hip3_day_vol_usd=1_800_000_000.0,
        cross_builder_opps=[
            hip3_mod.Hip3CrossBuilderOpp(
                base_symbol="NVDA",
                short_symbol="xyz:NVDA",
                long_symbol="io:NVDA",
                short_dex="xyz",
                long_dex="io",
                short_apr_pct=48.0,
                long_apr_pct=6.0,
                spread_apr_pct=42.0,
                mark_basis_bps=1.5,
                exec_basis_5k_bps=-3.0,
                l2_slip_5k_bps=1.2,
                l2_slip_25k_bps=2.8,
                depth_5k_ok=True,
                depth_25k_ok=True,
                payback_hours_5k=5.0,
                any_only_isolated=False,
                short_vol_usd=150_000_000.0,
                long_vol_usd=15_000_000.0,
                short_oi_usd=80_000_000.0,
                long_oi_usd=7_000_000.0,
                both_growth_mode=True,
                oracle_divergence_bps=9.0,
                oracle_risk_warning=False,
                est_rt_maker_fee_bps=1.2,
                est_rt_taker_fee_bps=3.6,
                payback_hours_5k_taker=8.0,
            ),
            hip3_mod.Hip3CrossBuilderOpp(
                base_symbol="TSLA",
                short_symbol="xyz:TSLA",
                long_symbol="io:TSLA",
                short_dex="xyz",
                long_dex="io",
                short_apr_pct=32.0,
                long_apr_pct=4.0,
                spread_apr_pct=28.0,
                mark_basis_bps=2.0,
                exec_basis_5k_bps=-4.0,
                l2_slip_5k_bps=1.8,
                l2_slip_25k_bps=3.5,
                depth_5k_ok=True,
                depth_25k_ok=True,
                payback_hours_5k=7.0,
                any_only_isolated=False,
                short_vol_usd=90_000_000.0,
                long_vol_usd=12_000_000.0,
                short_oi_usd=45_000_000.0,
                long_oi_usd=5_000_000.0,
                both_growth_mode=True,
                oracle_divergence_bps=11.0,
                oracle_risk_warning=False,
                est_rt_maker_fee_bps=1.2,
                est_rt_taker_fee_bps=3.6,
                payback_hours_5k_taker=10.0,
            ),
        ],
        top_tradfi_markets=[],
    )
    boros = boros_mod.BorosScannerSnapshot(
        observed_at_ms=ts_ms,
        total_markets_scanned=200,
        active_markets_count=30,
        hl_and_spread_count=1,
        markets=[
            boros_mod.BorosActiveMarket(
                market_id=83,
                name="Hyperliquid HYPE 25 Dec 2026",
                symbol="HL-HYPE-25DEC26",
                underlying="HYPE",
                is_spread_market=False,
                is_hyperliquid=True,
                maturity_ts=1_798_156_800,
                days_to_maturity=28.0,
                mark_apr_pct=9.5,
                mid_apr_pct=9.5,
                best_bid_apr_pct=9.2,
                best_ask_apr_pct=9.8,
                floating_apr_pct=11.0,
                boros_bid_ask_apr_pct=0.6,
                maturity_spread_cost_bps=3.1,
                fixed_minus_float_bid_pct=-1.8,
                float_minus_fixed_ask_pct=1.2,
                notional_oi=400_000.0,
                volume_24h=60_000.0,
                recommended_action="Lock Fixed Carry",
            )
        ],
    )
    ys = ys_mod.HyperEvmYieldSnapshot(
        inputs=ys_mod.HyperEvmYieldInputs(
            observed_at_ms=ts_ms,
            hype_mark_px=35.0,
            hype_funding_apr_pct=11.0,
            boros_hype_market_name="Hyperliquid HYPE 25 Dec 2026",
            boros_hype_fixed_bid_apr_pct=9.2,
            boros_hype_days_to_maturity=28.0,
            khype_apy_pct=1.9,
            khype_tvl_usd=500_000_000.0,
            sthype_apy_pct=2.0,
            sthype_tvl_usd=130_000_000.0,
            morpho_feusd_apy_pct=5.2,
            morpho_feusd_tvl_usd=13_000_000.0,
            hyperlend_khype_tvl_usd=150_000_000.0,
            felix_whype_tvl_usd=16_000_000.0,
            liminal_xhype_apy_pct=10.0,
            hlp_apr_pct=15.0,
            hlp_tvl_usd=150_000_000.0,
        ),
        strategies=[
            ys_mod.YieldStackStrategyRow(
                name="Composable Loop kHYPE + Boros",
                rate_type="Fixed (Boros)",
                gross_stacked_apr_pct=11.1,
                capital_efficiency_pct=100.0,
                net_deposit_apr_pct=9.3,
                spread_vs_hlp_pct=-5.7,
                perp_leverage=2.0,
                liq_buffer_pct=36.0,
                key_risks="LST depeg",
            )
        ],
    )
    return hip3, boros, ys


def _publish_fresh_snapshot(
    data_root: Path,
    *,
    ts_ms: int,
    coins_bbo: list[tuple[str, float, float]],
) -> None:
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


# --------------------------------------------------------------------------- 1. Settlement Study Checkpointing & Cache


def test_settlement_study_checkpoint_resume_skips_completed_coins_and_matches_stats(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    hour = fss.HOUR_MS
    now_ms = 1_796_600_000_000 - (1_796_600_000_000 % hour) + 60_000
    base_ms = now_ms - 26 * hour - (now_ms % hour)

    coin_data = {
        "BTC": _build_synthetic_15m_coin_series(base_ms, hours=24, funding_rate="-0.0001", drop_bps=8.0),
        "ETH": _build_synthetic_15m_coin_series(base_ms, hours=24, funding_rate="-0.00012", drop_bps=10.0),
        "SOL": _build_synthetic_15m_coin_series(base_ms, hours=24, funding_rate="0.00011", drop_bps=7.0),
    }

    async def fake_sleep(_s: float) -> None:
        return None

    monkeypatch.setattr(fss.asyncio, "sleep", fake_sleep)

    universe_payload = [
        {"universe": [{"name": "BTC"}, {"name": "ETH"}, {"name": "SOL"}]},
        [
            {"markPx": "90000", "openInterest": "1000", "dayNtlVlm": "50000000", "funding": "-0.0001"},
            {"markPx": "3000", "openInterest": "15000", "dayNtlVlm": "30000000", "funding": "-0.0001"},
            {"markPx": "150", "openInterest": "100000", "dayNtlVlm": "20000000", "funding": "0.0001"},
        ],
    ]

    # Step 1: Simulate mid-study interruption where SOL fails (HTTP 400) after BTC & ETH checkpoint
    run1_calls: list[tuple[str, str]] = []

    def handler_interrupted(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        rtype = body.get("type")
        if rtype == "metaAndAssetCtxs":
            return httpx.Response(200, json=universe_payload)
        if rtype == "candleSnapshot":
            coin = body["req"]["coin"]
            run1_calls.append(("candle", coin))
            if coin == "SOL":
                return httpx.Response(400, json={"error": "simulated_interruption"})
            return httpx.Response(200, json=coin_data[coin][0])
        if rtype == "fundingHistory":
            coin = body["coin"]
            run1_calls.append(("fund", coin))
            return httpx.Response(200, json=coin_data[coin][1])
        return httpx.Response(404)

    real_async_client = httpx.AsyncClient

    def _make_client(handler):
        def _patched(*args: Any, **kwargs: Any) -> httpx.AsyncClient:
            kwargs["transport"] = httpx.MockTransport(handler)
            return real_async_client(*args, **kwargs)

        return _patched

    out_dir = tmp_path / "hl_funding_settlement_study"
    monkeypatch.setattr(fss.httpx, "AsyncClient", _make_client(handler_interrupted))

    df_partial, meta_partial = asyncio.run(
        fss.fetch_settlement_dataset(
            bar_interval="15m",
            max_coins=3,
            output_dir=out_dir,
            now_ms=now_ms,
        )
    )
    assert meta_partial["coins_collected"] == 2
    assert meta_partial["coins_failed"] == ["SOL"]
    assert meta_partial["degraded"] is True
    ckpt_path = out_dir / "checkpoint.json"
    assert ckpt_path.is_file()
    assert not list(out_dir.glob("checkpoint.json.tmp.*"))
    ckpt_doc = json.loads(ckpt_path.read_text(encoding="utf-8"))
    checkpointed_coins = {entry["coin"] for entry in ckpt_doc["entries"].values()}
    assert checkpointed_coins == {"BTC", "ETH"}

    # Step 2: Resume 15 minutes later -> ZERO HTTP calls allowed for BTC or ETH; only SOL fetched!
    run2_calls: list[tuple[str, str]] = []

    def handler_resume(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        rtype = body.get("type")
        if rtype == "metaAndAssetCtxs":
            return httpx.Response(200, json=universe_payload)
        if rtype == "candleSnapshot":
            coin = body["req"]["coin"]
            assert coin == "SOL", f"Checkpointed coin {coin} should NOT trigger candleSnapshot HTTP call!"
            run2_calls.append(("candle", coin))
            return httpx.Response(200, json=coin_data[coin][0])
        if rtype == "fundingHistory":
            coin = body["coin"]
            assert coin == "SOL", f"Checkpointed coin {coin} should NOT trigger fundingHistory HTTP call!"
            run2_calls.append(("fund", coin))
            return httpx.Response(200, json=coin_data[coin][1])
        return httpx.Response(404)

    monkeypatch.setattr(fss.httpx, "AsyncClient", _make_client(handler_resume))
    df_resumed, meta_resumed = asyncio.run(
        fss.fetch_settlement_dataset(
            bar_interval="15m",
            max_coins=3,
            output_dir=out_dir,
            now_ms=now_ms + 15 * 60_000,
        )
    )
    assert meta_resumed["coins_collected"] == 3
    assert meta_resumed["coins_failed"] == []
    assert meta_resumed["degraded"] is False
    assert meta_resumed["coins_resumed_from_checkpoint"] == 2
    assert run2_calls == [("candle", "SOL"), ("fund", "SOL")]

    # Step 3: Compare against a clean full baseline run (no checkpoint) -> IDENTICAL stats!
    def handler_full(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        rtype = body.get("type")
        if rtype == "metaAndAssetCtxs":
            return httpx.Response(200, json=universe_payload)
        if rtype == "candleSnapshot":
            return httpx.Response(200, json=coin_data[body["req"]["coin"]][0])
        if rtype == "fundingHistory":
            return httpx.Response(200, json=coin_data[body["coin"]][1])
        return httpx.Response(404)

    monkeypatch.setattr(fss.httpx, "AsyncClient", _make_client(handler_full))
    df_baseline, meta_baseline = asyncio.run(
        fss.fetch_settlement_dataset(
            bar_interval="15m",
            max_coins=3,
            output_dir=None,
            now_ms=now_ms + 15 * 60_000,
        )
    )
    assert meta_baseline["coins_collected"] == 3
    stats_resumed = fss.evaluate_settlement_strategies(df_resumed)
    stats_baseline = fss.evaluate_settlement_strategies(df_baseline)
    pd.testing.assert_frame_equal(stats_resumed, stats_baseline)

    # Step 4: Stale checkpoint pruning removes expired entries cleanly (>12h TTL)
    removed = fss.prune_stale_checkpoints(ckpt_path, now_ms=now_ms + 13 * hour, ttl_hours=12.0)
    assert removed == 3
    assert not ckpt_path.exists()


def test_settlement_study_reuses_warm_shared_xsec_funding_cache(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    hour = fss.HOUR_MS
    now_ms = 1_796_600_000_000 - (1_796_600_000_000 % hour) + 120_000
    base_ms = now_ms - 22 * hour - (now_ms % hour)
    candles_5m, funding_rows = _build_synthetic_5m_coin_series(base_ms, hours=22, funding_rate="-0.0001")

    paper_root = tmp_path / "paper"
    funding_cache_dir = paper_root / "xsec_funding_cache"
    out_dir = paper_root / "hl_funding_settlement_study"

    # Warm shared xsec_funding_cache via canonical fetch_hypercore_funding_history_paginated
    def _warm_handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=funding_rows)

    with httpx.Client(transport=httpx.MockTransport(_warm_handler)) as warm_client:
        warmed = xsec.fetch_hypercore_funding_history_paginated(
            warm_client,
            "BTC",
            base_ms - 2 * hour,
            now_ms,
            cache_dir=funding_cache_dir,
        )
        assert len(warmed) == len(funding_rows)
    assert (funding_cache_dir / "BTC.json").is_file()

    # Now run settlement study -> MUST hit warm xsec_funding_cache with ZERO fundingHistory HTTP calls!
    async def fake_sleep(_s: float) -> None:
        return None

    monkeypatch.setattr(fss.asyncio, "sleep", fake_sleep)

    funding_http_calls = 0

    def _study_handler(req: httpx.Request) -> httpx.Response:
        nonlocal funding_http_calls
        body = json.loads(req.content)
        rtype = body.get("type")
        if rtype == "metaAndAssetCtxs":
            return httpx.Response(
                200,
                json=[
                    {"universe": [{"name": "BTC"}]},
                    [{"markPx": "90000", "openInterest": "1000", "dayNtlVlm": "50000000", "funding": "-0.0001"}],
                ],
            )
        if rtype == "candleSnapshot":
            return httpx.Response(200, json=candles_5m)
        if rtype == "fundingHistory":
            funding_http_calls += 1
            raise AssertionError("Expected 0 fundingHistory HTTP calls against warm xsec_funding_cache")
        return httpx.Response(404)

    real_async_client = httpx.AsyncClient

    def _patched_client(*args: Any, **kwargs: Any) -> httpx.AsyncClient:
        kwargs["transport"] = httpx.MockTransport(_study_handler)
        return real_async_client(*args, **kwargs)

    monkeypatch.setattr(fss.httpx, "AsyncClient", _patched_client)

    df, meta = asyncio.run(
        fss.fetch_settlement_dataset(
            bar_interval="5m",
            max_coins=1,
            output_dir=out_dir,
            now_ms=now_ms + 60_000,  # within 10m fresh_ttl_ms
        )
    )
    assert funding_http_calls == 0
    assert meta["funding_cache_hits"] == 1
    assert meta["coins_collected"] == 1
    assert not df.empty


# --------------------------------------------------------------------------- 2. Frontier Persistence Parallelization


def test_frontier_persistence_concurrent_when_live_and_sequential_when_explicit_client(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    t0 = 1_796_600_000_000
    hip3_snap, boros_snap, yield_snap = _fake_frontier_snaps(t0)

    # Part A: Explicit mock client -> strictly sequential on caller thread in deterministic order
    caller_tid = threading.get_ident()
    seq_tids: set[int] = set()
    seq_order: list[str] = []

    def _seq_hip3(_client: httpx.Client) -> hip3_mod.Hip3ScannerSnapshot:
        seq_tids.add(threading.get_ident())
        seq_order.append("hip3")
        return hip3_snap

    def _seq_boros(_client: httpx.Client) -> boros_mod.BorosScannerSnapshot:
        seq_tids.add(threading.get_ident())
        seq_order.append("boros")
        return boros_snap

    def _seq_yield(_client: httpx.Client) -> ys_mod.HyperEvmYieldSnapshot:
        seq_tids.add(threading.get_ident())
        seq_order.append("yield")
        return yield_snap

    monkeypatch.setattr(fp.hip3_mod, "run_hip3_builder_scan", _seq_hip3)
    monkeypatch.setattr(fp.boros_mod, "run_boros_fixed_funding_scan", _seq_boros)
    monkeypatch.setattr(fp.ys_mod, "run_hyperevm_yield_stack_scan", _seq_yield)

    seq_root = tmp_path / "seq_data"
    with httpx.Client(transport=httpx.MockTransport(lambda _r: httpx.Response(200, json={}))) as explicit_client:
        seq_summary = fp.run_frontier_persistence_tick(
            data_root=seq_root,
            now_ms=t0,
            client=explicit_client,
        )
    assert seq_tids == {caller_tid}
    assert seq_order == ["hip3", "boros", "yield"]

    # Part B: Live mode (client=None) -> concurrent ThreadPoolExecutor with deterministic identical output!
    lock = threading.Lock()
    in_flight = 0
    max_in_flight = 0
    conc_tids: set[int] = set()
    barrier = threading.Barrier(3, timeout=2.0)

    def _wrap_conc(result: Any):
        def _fn(_client: httpx.Client) -> Any:
            nonlocal in_flight, max_in_flight
            with lock:
                in_flight += 1
                max_in_flight = max(max_in_flight, in_flight)
                conc_tids.add(threading.get_ident())
            try:
                barrier.wait()
                return result
            finally:
                with lock:
                    in_flight -= 1

        return _fn

    monkeypatch.setattr(fp.hip3_mod, "run_hip3_builder_scan", _wrap_conc(hip3_snap))
    monkeypatch.setattr(fp.boros_mod, "run_boros_fixed_funding_scan", _wrap_conc(boros_snap))
    monkeypatch.setattr(fp.ys_mod, "run_hyperevm_yield_stack_scan", _wrap_conc(yield_snap))

    conc_root = tmp_path / "conc_data"
    conc_summary = fp.run_frontier_persistence_tick(
        data_root=conc_root,
        now_ms=t0,
        client=None,
        max_workers=6,
    )
    assert max_in_flight == 3, f"Expected all 3 frontier scanners to execute concurrently, got max_in_flight={max_in_flight}"
    assert len(conc_tids) >= 3
    assert conc_summary == seq_summary
    pd.testing.assert_frame_equal(
        pd.read_parquet(conc_root / "hl_frontier_history" / "hip3_history.parquet"),
        pd.read_parquet(seq_root / "hl_frontier_history" / "hip3_history.parquet"),
    )


# --------------------------------------------------------------------------- 3. Live Shadow OrderLedger Telemetry


def test_low_latency_runner_shadow_ledger_populates_summary_and_slo_metrics_offline(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data_root = tmp_path / "paper"
    data_root.mkdir(parents=True)
    now_ms = 1_796_600_000_000
    _publish_fresh_snapshot(
        data_root,
        ts_ms=now_ms,
        coins_bbo=[("xyz:NVDA", 140.0, 140.14)],
    )

    # Enforce ZERO network calls and untouched fail-closed testnet execution toggle
    monkeypatch.delenv("HL_ENABLE_TESTNET_EXECUTION", raising=False)
    monkeypatch.delenv("HL_LL_RECORD_SHADOW_LEDGER", raising=False)

    def _forbid_network(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("Shadow ledger recording must be 100% offline with zero network calls!")

    monkeypatch.setattr(httpx, "Client", _forbid_network)
    monkeypatch.setattr(httpx, "AsyncClient", _forbid_network)

    # 1. Default (record_shadow_ledger=False) MUST NOT touch hl_order_ledger/
    res_default = ll_cli.run_low_latency_once(
        data_root,
        coins=["xyz:NVDA"],
        config=LowLatencyRunnerConfig(hip3_growth_only=True, dry_run=True),
        now_ms=now_ms,
    )
    assert res_default["status"] == "ok"
    assert res_default["dry_run"] is True
    assert not (data_root / "hl_order_ledger" / "shadow_summary.json").exists()

    # 2. Opt-in record_shadow_ledger=True in dry_run=True mode populates OrderLedger + shadow_summary.json
    res_shadow = ll_cli.run_low_latency_once(
        data_root,
        coins=["xyz:NVDA"],
        config=LowLatencyRunnerConfig(hip3_growth_only=True, dry_run=True),
        now_ms=now_ms,
        record_shadow_ledger=True,
    )
    assert res_shadow["status"] == "ok"
    assert res_shadow["dry_run"] is True
    assert res_shadow["mm_quotes_refreshed"] == 1
    assert res_shadow["orders_submitted"] == 0  # still strictly dry_run on runner!

    db_path = default_order_ledger_path(data_root)
    summary_path = data_root / "hl_order_ledger" / "shadow_summary.json"
    assert db_path.is_file()
    assert summary_path.is_file()

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["total_events"] > 0
    assert summary["alo_submitted_count"] >= 1
    assert summary["shadow_mode"] is True
    assert 0.0 <= summary["alo_reject_cancel_ratio"] <= 1.0
    assert isinstance(summary["signal_to_ack_latencies_ms"], list)
    assert len(summary["signal_to_ack_latencies_ms"]) >= 1
    assert summary["signal_to_ack_ms"]["latest"] >= 0.0
    assert math.isfinite(summary["signal_to_ack_ms"]["p50"])
    assert math.isfinite(summary["signal_to_ack_ms"]["p95"])

    # Verify SQLite OrderLedger persisted real order_events durably
    with OrderLedger(db_path, read_only=True) as ro_ledger:
        assert len(ro_ledger.get_open_orders()) >= 1

    # Verify Prometheus / OpenMetrics SLO exporter picks up live shadow telemetry cleanly
    prom_text = build_openmetrics_text(data_root)
    assert 'hl_quant_execution_signal_to_ack_ms{stat="latest"}' in prom_text
    assert "hl_quant_alo_reject_cancel_ratio" in prom_text


def test_low_latency_cli_shadow_ledger_flag_and_env_var_records_cancels_on_shutdown(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data_root = tmp_path / "paper"
    data_root.mkdir(parents=True)
    now_ms = int(time.time() * 1000)
    _publish_fresh_snapshot(
        data_root,
        ts_ms=now_ms,
        coins_bbo=[("xyz:NVDA", 140.0, 140.14)],
    )

    monkeypatch.setenv("HL_LL_RECORD_SHADOW_LEDGER", "true")
    monkeypatch.delenv("HL_ENABLE_TESTNET_EXECUTION", raising=False)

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
            "15",
            "--state-flush-interval-ms",
            "5000",
            "--duration-sec",
            "0.06",
        ],
    )
    assert res.exit_code == 0, res.output
    doc = json.loads(res.stdout)
    assert doc["dry_run"] is True
    assert doc["ticks_executed"] >= 1

    summary_path = data_root / "hl_order_ledger" / "shadow_summary.json"
    assert summary_path.is_file()
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    # Initial quote submission + shutdown cancellation both recorded in OrderLedger!
    assert summary["total_events"] >= 4
    assert summary["alo_submitted_count"] >= 2
    assert summary["alo_cancelled_count"] >= 2
    assert summary["open_orders_count"] == 0
    assert summary["shadow_mode"] is True

    # Explicit --no-record-shadow-ledger overrides HL_LL_RECORD_SHADOW_LEDGER=true
    data_root_off = tmp_path / "paper_off"
    data_root_off.mkdir(parents=True)
    _publish_fresh_snapshot(
        data_root_off,
        ts_ms=now_ms,
        coins_bbo=[("xyz:NVDA", 140.0, 140.14)],
    )
    res_off = cli_runner.invoke(
        ll_cli.app,
        [
            "--data-root",
            str(data_root_off),
            "--coins",
            "xyz:NVDA",
            "--no-record-shadow-ledger",
            "--once",
        ],
    )
    assert res_off.exit_code == 0, res_off.output
    assert not (data_root_off / "hl_order_ledger" / "shadow_summary.json").exists()
