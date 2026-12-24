"""Regression tests for:
1. MM realized +60s markout maturing across a 15-minute cron gap via historical +60s prices
   (1m candleSnapshot or local MarketDataBus trade tape) while never mis-evaluating against ``now``.
2. 0-fill MM coins reporting ``0.0`` markouts and ``markout_60s_source == "no_fills"``.
3. Atomic post-eviction synchronization of ``hl_mm_universe.json`` with ``summary.json``
   and ``LowLatencyExecutionRunner``.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from hl_quant import hl_mm_avellaneda_stoikov as mm
from hl_quant.apps.low_latency_runner import LowLatencyExecutionRunner, LowLatencyRunnerConfig
from hl_quant.data.market_data_bus import MarketDataBus
from hl_quant.instrument_registry import InstrumentRegistry


def _make_l2_msg(coin: str, bid: float, ask: float, *, ts_ms: int) -> dict[str, Any]:
    return {
        "channel": "l2Book",
        "data": {
            "coin": coin,
            "time": ts_ms,
            "levels": [
                [{"px": str(bid), "sz": "20.0", "n": 1}],
                [{"px": str(ask), "sz": "20.0", "n": 1}],
            ],
        },
    }


def _seed_healthy_calibration(data_root: Path, coins: list[str], *, ts_ms: int) -> None:
    cal_dir = data_root / "hl_mm_calibration"
    cal_dir.mkdir(parents=True, exist_ok=True)
    cal = {
        c: {
            "calibration_ok": True,
            "r2_fit": 0.90,
            "implied_min_half_spread_bps": 2.5,
            "adverse_term_bps": 2.0,
            "empirical_sigma_tau_bps": 6.0,
            "kappa_per_bp": 0.5,
            "observed_at_ms": ts_ms,
            "is_growth_mode": True,
        }
        for c in coins
    }
    (cal_dir / "calibration.json").write_text(json.dumps(cal), encoding="utf-8")


def test_mm_realized_60s_markout_matures_across_15min_gap_via_1m_candles_and_bus_trades(
    tmp_path: Path,
) -> None:
    t0 = 1_796_650_000_000
    t1 = t0 + 900_000  # +15 minutes (cron cadence)
    coin = "xyz:NVDA"

    # Case A: 15-minute gap resolved via Hyperliquid 1m candleSnapshot at fill_ts + 60s
    # Bid fill at 100.00 -> at +60s candle close = 100.12 (+12 bps - 0.3 fee = +11.7 bps),
    # even though at +15m live mid dropped to 98.00 (-200 bps)!
    dir_a = tmp_path / "case_a"
    _seed_healthy_calibration(dir_a, [coin], ts_ms=t0)
    out_dir_a = dir_a / "hl_mm_paper_queue"
    out_dir_a.mkdir(parents=True, exist_ok=True)
    seed_summary_json = json.dumps(
        {
            "observed_at_ms": t0,
            "active_universe": [coin],
            "summaries": {
                coin: {
                    "coin": coin,
                    "fills_count": 1,
                    "adverse_fills_count": 1,
                    "non_adverse_fills_count": 0,
                    "vw_markout_5s_bps": -4.0,
                    "vw_markout_60s_bps": -15.0,
                    "synthetic_vw_markout_60s_bps": -15.0,
                    "realized_60s_fills_count": 0,
                    "realized_60s_fill_notional_usd": 0.0,
                    "markout_60s_source": "synthetic_sqrt_fallback",
                    "markout_60s_basis": mm.MARKOUT_60S_BASIS,
                    "pending_60s_markouts": [
                        {
                            "ts_ms": t0,
                            "side": "bid",
                            "fill_px": 100.0,
                            "notional_usd": 100.0,
                            "fee_bps": 0.3,
                            "count": 1,
                        }
                    ],
                    "last_mid_px": 100.0,
                    "observed_at_ms": t0,
                }
            },
        }
    )
    (out_dir_a / "summary.json").write_text(seed_summary_json, encoding="utf-8")

    candle_requests: list[dict[str, Any]] = []

    def _mock_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        if body.get("type") == "l2Book":
            # Live mid at +15m is 98.00 (-200 bps)
            return httpx.Response(
                200,
                json={"levels": [[{"px": "97.98", "sz": "20.0"}], [{"px": "98.02", "sz": "20.0"}]]},
            )
        if body.get("type") == "candleSnapshot":
            candle_requests.append(body)
            return httpx.Response(
                200,
                json=[
                    {"t": t0, "T": t0 + 59_999, "o": "100.00", "h": "100.05", "l": "99.95", "c": "100.02"},
                    {"t": t0 + 60_000, "T": t0 + 119_999, "o": "100.02", "h": "100.15", "l": "100.00", "c": "100.12"},
                ],
            )
        return httpx.Response(200, json={})

    params = mm.ASParams.retargeted_hip3_growth(hip3_growth_only=True, min_half_spread_bps=3.0)
    with httpx.Client(transport=httpx.MockTransport(_mock_handler)) as client:
        res_a = mm.run_mm_paper_queue_tick(
            dir_a,
            client=client,
            coins=(coin,),
            params=params,
            now_ms=t1,
            out_subdir="hl_mm_paper_queue",
        )
    assert len(candle_requests) == 1
    row_a = res_a["summaries"][coin]
    assert row_a["realized_60s_fills_count"] == 1
    assert row_a["markout_60s_source"] == "realized_60s"
    # +12.0 bps price recovery - 0.3 bps fee = +11.7 bps (NOT -200 bps from live mid at +15m!)
    assert row_a["realized_vw_markout_60s_bps"] == pytest.approx(11.7, abs=0.05)
    assert row_a["vw_markout_60s_bps"] == row_a["realized_vw_markout_60s_bps"]

    # Case B: Local hl_market_data_bus/snapshot.json recent_trades_by_coin resolves +60s with ZERO HTTP
    dir_b = tmp_path / "case_b"
    _seed_healthy_calibration(dir_b, [coin], ts_ms=t0)
    (dir_b / "hl_mm_paper_queue").mkdir(parents=True, exist_ok=True)
    (dir_b / "hl_mm_paper_queue" / "summary.json").write_text(seed_summary_json, encoding="utf-8")
    (dir_b / "hl_market_data_bus").mkdir(parents=True, exist_ok=True)
    (dir_b / "hl_market_data_bus" / "snapshot.json").write_text(
        json.dumps(
            {
                "recent_trades_by_coin": {
                    coin: [
                        {"time": t0 + 62_000, "px": "100.08", "sz": "1.0", "side": "B"},
                    ]
                }
            }
        ),
        encoding="utf-8",
    )
    res_b = mm.run_mm_paper_queue_tick(
        dir_b,
        coins=(coin,),
        snapshots={coin: ([(98.00, 20.0)], [(98.04, 20.0)])},
        params=params,
        now_ms=t1,
        out_subdir="hl_mm_paper_queue",
    )
    row_b = res_b["summaries"][coin]
    assert row_b["realized_60s_fills_count"] == 1
    assert row_b["markout_60s_source"] == "realized_60s"
    assert row_b["realized_vw_markout_60s_bps"] == pytest.approx(7.7, abs=0.05)

    # Case C: Strict hygiene — without historical +60s price, 15m-old fill expires (NEVER uses now's mid_px!)
    dir_c = tmp_path / "case_c"
    _seed_healthy_calibration(dir_c, [coin], ts_ms=t0)
    (dir_c / "hl_mm_paper_queue").mkdir(parents=True, exist_ok=True)
    (dir_c / "hl_mm_paper_queue" / "summary.json").write_text(seed_summary_json, encoding="utf-8")
    res_c = mm.run_mm_paper_queue_tick(
        dir_c,
        coins=(coin,),
        snapshots={coin: ([(99.98, 20.0)], [(100.02, 20.0)])},
        params=params,
        now_ms=t1,
        out_subdir="hl_mm_paper_queue",
    )
    row_c = res_c["summaries"][coin]
    assert row_c["realized_60s_fills_count"] == 0
    assert row_c["markout_60s_source"] == "synthetic_sqrt_fallback"
    assert all(int(p["ts_ms"]) != t0 for p in row_c["pending_60s_markouts"])


def test_mm_zero_fill_coins_report_zero_markouts_and_no_fills_source(tmp_path: Path) -> None:
    t0 = 1_796_650_000_000
    coins = ("xyz:PLTR", "xyz:TSLA", "xyz:NVDA")
    _seed_healthy_calibration(tmp_path, list(coins), ts_ms=t0)

    # Pre-seed a polluted 0-fill summary (exact production bug: -29.54 bps with fills_count=0)
    out_dir = tmp_path / "hl_mm_paper_queue"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(
        json.dumps(
            {
                "observed_at_ms": t0 - 60_000,
                "active_universe": list(coins),
                "summaries": {
                    "xyz:NVDA": {
                        "coin": "xyz:NVDA",
                        "fills_count": 0,
                        "vw_markout_1s_bps": 6.627,
                        "vw_markout_5s_bps": 0.0,
                        "vw_markout_15s_bps": -8.776,
                        "vw_markout_30s_bps": -17.377,
                        "vw_markout_60s_bps": -29.54,
                        "synthetic_vw_markout_60s_bps": -29.54,
                        "realized_60s_fills_count": 0,
                        "markout_60s_source": "synthetic_sqrt_fallback",
                        "last_mid_px": 130.0,
                        "observed_at_ms": t0 - 60_000,
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    # Wide half-spread so no fills occur on this tick
    params = mm.ASParams.retargeted_hip3_growth(
        hip3_growth_only=True,
        min_half_spread_bps=12.0,
        min_edge_bps=10.0,
    )
    snaps = {
        "xyz:PLTR": ([(177.95, 20.0)], [(178.05, 20.0)]),
        "xyz:TSLA": ([(363.90, 20.0)], [(364.10, 20.0)]),
        "xyz:NVDA": ([(129.98, 20.0)], [(130.02, 20.0)]),
    }
    res = mm.run_mm_paper_queue_tick(
        tmp_path,
        coins=coins,
        snapshots=snaps,
        params=params,
        now_ms=t0,
        out_subdir="hl_mm_paper_queue",
    )
    for c in coins:
        s = res["summaries"][c]
        assert s["fills_count"] == 0
        assert s["vw_markout_1s_bps"] == 0.0
        assert s["vw_markout_5s_bps"] == 0.0
        assert s["vw_markout_15s_bps"] == 0.0
        assert s["vw_markout_30s_bps"] == 0.0
        assert s["vw_markout_60s_bps"] == 0.0
        assert s["synthetic_vw_markout_60s_bps"] == 0.0
        assert s["realized_vw_markout_60s_bps"] is None
        assert s["markout_60s_source"] == "no_fills"

    # Also verify WS loop reports 0.0 / no_fills when fills_count == 0
    ws_dir = tmp_path / "ws_zero"
    _seed_healthy_calibration(ws_dir, ["xyz:PLTR"], ts_ms=t0)
    ws_res = asyncio.run(
        mm.run_mm_paper_ws_loop(
            ws_dir,
            coins=("xyz:PLTR",),
            params=params,
            ws_messages=[_make_l2_msg("xyz:PLTR", 177.95, 178.05, ts_ms=t0)],
        )
    )
    ws_s = ws_res["summaries"]["xyz:PLTR"]
    assert ws_s["fills_count"] == 0
    assert ws_s["vw_markout_60s_bps"] == 0.0
    assert ws_s["markout_60s_source"] == "no_fills"


def test_hl_mm_universe_syncs_after_toxic_eviction_and_matches_low_latency_runner(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    t0 = 1_796_650_000_000
    all_coins = ["io:OAI", "io:DRAM", "xyz:PLTR", "io:NBIS", "xyz:NVDA"]
    _seed_healthy_calibration(tmp_path, all_coins, ts_ms=t0)

    out_dir = tmp_path / "hl_mm_paper_queue"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(
        json.dumps(
            {
                "observed_at_ms": t0 - 60_000,
                "active_universe": all_coins,
                "summaries": {
                    "io:DRAM": {
                        "coin": "io:DRAM",
                        "fills_count": 3,
                        "adverse_fills_count": 2,
                        "vw_markout_1s_bps": 2.0,
                        "vw_markout_5s_bps": -5.0,
                        "vw_markout_60s_bps": -14.82,
                        "last_mid_px": 50.0,
                        "observed_at_ms": t0 - 60_000,
                    },
                    "io:NBIS": {
                        "coin": "io:NBIS",
                        "fills_count": 3,
                        "adverse_fills_count": 2,
                        "vw_markout_1s_bps": 3.0,
                        "vw_markout_5s_bps": -4.0,
                        "vw_markout_60s_bps": -16.53,
                        "last_mid_px": 97.0,
                        "observed_at_ms": t0 - 60_000,
                    },
                    "io:OAI": {
                        "coin": "io:OAI",
                        "fills_count": 3,
                        "adverse_fills_count": 0,
                        "vw_markout_1s_bps": 5.0,
                        "vw_markout_5s_bps": 4.0,
                        "vw_markout_60s_bps": 3.5,
                        "last_mid_px": 1177.0,
                        "observed_at_ms": t0 - 60_000,
                    },
                    "xyz:PLTR": {
                        "coin": "xyz:PLTR",
                        "fills_count": 0,
                        "last_mid_px": 178.0,
                        "observed_at_ms": t0 - 60_000,
                    },
                    "xyz:NVDA": {
                        "coin": "xyz:NVDA",
                        "fills_count": 0,
                        "last_mid_px": 130.0,
                        "observed_at_ms": t0 - 60_000,
                    },
                },
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setenv("HL_MM_TOXIC_EVICTION_ENABLED", "true")
    monkeypatch.setenv("HL_MM_UNIFIED_UNIVERSE", "true")

    snaps = {
        "io:OAI": ([(1176.8, 10.0)], [(1177.2, 10.0)]),
        "io:DRAM": ([(49.98, 20.0)], [(50.02, 20.0)]),
        "xyz:PLTR": ([(177.95, 20.0)], [(178.05, 20.0)]),
        "io:NBIS": ([(96.95, 20.0)], [(97.05, 20.0)]),
        "xyz:NVDA": ([(129.95, 20.0)], [(130.05, 20.0)]),
    }
    params = mm.ASParams.retargeted_hip3_growth(hip3_growth_only=True, min_half_spread_bps=4.0)
    res = mm.run_mm_paper_queue_tick(
        tmp_path,
        coins=tuple(all_coins),
        snapshots=snaps,
        params=params,
        now_ms=t0,
        out_subdir="hl_mm_paper_queue",
    )

    expected_clean = ["io:OAI", "xyz:PLTR", "xyz:NVDA"]
    assert set(res["toxic_evicted_coins"].keys()) == {"io:DRAM", "io:NBIS"}
    assert res["active_universe"] == expected_clean

    # 1. hl_mm_universe.json was atomically synchronized post-eviction
    uni_doc = json.loads((tmp_path / "hl_mm_universe.json").read_text(encoding="utf-8"))
    assert uni_doc["active_coins"] == expected_clean
    assert "io:DRAM" not in uni_doc["active_coins"]
    assert "io:NBIS" not in uni_doc["active_coins"]
    assert "io:DRAM" not in uni_doc["active_paper_coins"]
    assert "io:NBIS" not in uni_doc["active_paper_coins"]
    assert set(uni_doc["toxic_evicted_coins"].keys()) == {"io:DRAM", "io:NBIS"}

    # 2. LowLatencyExecutionRunner reads the EXACT same clean active_coins list
    reg = InstrumentRegistry()
    runner = LowLatencyExecutionRunner(
        config=LowLatencyRunnerConfig(hip3_growth_only=True, dry_run=True),
        data_root=tmp_path,
        registry=reg,
    )
    assert list(runner.mm_coins or ()) == expected_clean

    bus = MarketDataBus(max_stale_ms=10_000)
    bus.ws_connected = True
    for c, (bids, asks) in snaps.items():
        bus.ingest_ws_message(_make_l2_msg(c, bids[0][0], asks[0][0], ts_ms=t0), now_ms=t0)
    rep = runner.on_snapshot(bus.snapshot(now_ms=t0), now_ms=t0)
    assert rep.halted is False
    assert sorted(runner.active_quotes.keys()) == sorted(expected_clean)
    assert "io:DRAM" not in runner.active_quotes
    assert "io:NBIS" not in runner.active_quotes

    # 3. Dynamic update of hl_mm_universe.json evicting xyz:PLTR immediately cancels its quote
    uni_doc["active_coins"] = ["io:OAI", "xyz:NVDA"]
    uni_doc["toxic_evicted_coins"]["xyz:PLTR"] = "toxic_markout_60s:-12.0bps<=-10.0bps"
    (tmp_path / "hl_mm_universe.json").write_text(json.dumps(uni_doc), encoding="utf-8")
    t1 = t0 + 1_000
    for c, (bids, asks) in snaps.items():
        bus.ingest_ws_message(_make_l2_msg(c, bids[0][0], asks[0][0], ts_ms=t1), now_ms=t1)
    rep2 = runner.on_snapshot(bus.snapshot(now_ms=t1), now_ms=t1)
    assert rep2.halted is False
    assert list(runner.mm_coins or ()) == ["io:OAI", "xyz:NVDA"]
    assert "xyz:PLTR" not in runner.active_quotes
