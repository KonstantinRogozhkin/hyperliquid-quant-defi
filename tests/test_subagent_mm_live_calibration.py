"""Regression tests for live 270s MM calibration, unified universe toxicity, and low-latency runner cleanup."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from hl_quant.alpha.mm import ASParams
from hl_quant.apps.low_latency_runner import (
    LowLatencyExecutionRunner,
    LowLatencyRunnerConfig,
)
from hl_quant.data.market_data_bus import BookSnapshot, MarketDataSnapshot
from hl_quant.domain.instruments import InstrumentRegistry
from hl_quant.domain.mm_universe import resolve_unified_mm_universe
from hl_quant.hl_mm_avellaneda_stoikov import run_mm_paper_queue_tick


def _make_book(coin: str, mid: float, ts_ms: int, half_sp_bps: float = 2.0) -> BookSnapshot:
    bid = round(mid * (1.0 - half_sp_bps / 1e4), 4)
    ask = round(mid * (1.0 + half_sp_bps / 1e4), 4)
    return BookSnapshot(
        coin=coin,
        best_bid=bid,
        best_ask=ask,
        bid_sz1=20.0,
        ask_sz1=20.0,
        bid_usd1=bid * 20.0,
        ask_usd1=ask * 20.0,
        top5_depth_usd=mid * 100.0,
        mid_px=0.5 * (bid + ask),
        spread_bps=(ask - bid) / (0.5 * (bid + ask)) * 1e4,
        imbalance5=0.0,
        ts_ms=ts_ms,
    )


def _make_snap(books: dict[str, BookSnapshot], ts_ms: int, seq: int) -> MarketDataSnapshot:
    return MarketDataSnapshot(
        seq=seq,
        ts_ms=ts_ms,
        ws_connected=True,
        books_by_coin=books,
        bbo_by_coin={c: (b.best_bid, b.best_ask, ts_ms) for c, b in books.items()},
        recent_trades_by_coin={},
        oracle_by_coin={c: b.mid_px for c, b in books.items()},
        funding_by_coin={c: 0.0 for c in books},
        stale_coins=(),
        reconnect_count=0,
        dropped_messages=0,
    )


def test_resolve_unified_mm_universe_evicts_calibration_toxic_coins(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Calibration-toxic coins must not be re-admitted via summary_healthy_coins or liquid_fallback_coins."""
    cal_dir = tmp_path / "hl_mm_calibration"
    cal_dir.mkdir(parents=True, exist_ok=True)
    (cal_dir / "calibration.json").write_text(
        json.dumps(
            {
                "xyz:TSLA": {
                    "coin": "xyz:TSLA",
                    "calibration_ok": True,
                    "toxic_at_calibration": False,
                    "r2_fit": 0.97,
                    "implied_min_half_spread_bps": 1.85,
                    "median_book_spread_bps": 0.82,
                    "adverse_fill_share": 0.62,
                },
                "xyz:NVDA": {
                    "coin": "xyz:NVDA",
                    "calibration_ok": False,
                    "toxic_at_calibration": True,
                    "calibration_reject_reason": "adverse_exceeds_book_spread:2.42bps>0.77bps",
                    "r2_fit": 0.945,
                },
                "io:OAI": {
                    "coin": "io:OAI",
                    "calibration_ok": False,
                    "toxic_at_calibration": True,
                    "calibration_reject_reason": "high_adverse_fill_share:0.7931>=0.75",
                    "r2_fit": 1.0,
                },
                "xyz:PLTR": {
                    "coin": "xyz:PLTR",
                    "calibration_ok": False,
                    "toxic_at_calibration": True,
                    "calibration_reject_reason": "high_adverse_fill_share:0.8246>=0.75",
                    "r2_fit": 0.949,
                },
            }
        ),
        encoding="utf-8",
    )

    pq_dir = tmp_path / "hl_mm_paper_queue"
    pq_dir.mkdir(parents=True, exist_ok=True)
    (pq_dir / "summary.json").write_text(
        json.dumps(
            {
                "active_universe": ["xyz:TSLA"],
                "summaries": {
                    "xyz:TSLA": {"coin": "xyz:TSLA", "fills_count": 0},
                    "io:OAI": {"coin": "io:OAI", "fills_count": 8, "vw_markout_60s_bps": 3.47},
                    "xyz:NVDA": {"coin": "xyz:NVDA", "fills_count": 0},
                    "xyz:PLTR": {"coin": "xyz:PLTR", "fills_count": 0},
                },
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setenv("HL_MM_LIQUID_FALLBACK_ENABLED", "true")
    res = resolve_unified_mm_universe(tmp_path, InstrumentRegistry(), max_coins=6, min_active_coins=2)
    assert res.source_calibration_coins == ["xyz:TSLA"]
    assert "xyz:TSLA" in res.selected_coins
    for tox_coin in ("xyz:NVDA", "io:OAI", "xyz:PLTR"):
        assert tox_coin not in res.selected_coins
        assert tox_coin in res.evicted_toxic_coins
        assert res.evicted_toxic_coins[tox_coin].startswith("toxic_at_calibration:")


def test_low_latency_runner_cancels_orphaned_fallback_quotes_and_respects_calibration_toxicity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fallback quotes opened while active_coins lacked an L2 book must be cancelled once universe syncs."""
    monkeypatch.setenv("HL_MM_LIQUID_FALLBACK_ENABLED", "true")
    monkeypatch.setenv("HL_MM_UNIFIED_UNIVERSE", "true")

    cal_dir = tmp_path / "hl_mm_calibration"
    cal_dir.mkdir(parents=True, exist_ok=True)
    (cal_dir / "calibration.json").write_text(
        json.dumps(
            {
                "xyz:TSLA": {
                    "coin": "xyz:TSLA",
                    "calibration_ok": True,
                    "toxic_at_calibration": False,
                    "r2_fit": 0.97,
                },
                "xyz:NVDA": {
                    "coin": "xyz:NVDA",
                    "calibration_ok": False,
                    "toxic_at_calibration": True,
                    "calibration_reject_reason": "adverse_exceeds_book_spread:2.42bps>0.77bps",
                },
            }
        ),
        encoding="utf-8",
    )
    uni_path = tmp_path / "hl_mm_universe.json"
    # Initially active_coins points to a coin missing from market-data books -> triggers fallback_live
    uni_path.write_text(
        json.dumps({"active_coins": ["xyz:ANT"], "toxic_evicted_coins": {}}),
        encoding="utf-8",
    )

    runner = LowLatencyExecutionRunner(
        config=LowLatencyRunnerConfig(
            max_quote_age_ms=15_000.0,
            max_feed_stale_ms=10_000.0,
            hip3_growth_only=True,
            dry_run=True,
            use_unified_mm_universe=True,
        ),
        data_root=tmp_path,
        registry=InstrumentRegistry(),
    )

    t0 = 1_796_694_000_000
    snap1 = _make_snap(
        {
            "BTC": _make_book("BTC", 90_000.0, t0),
            "xyz:NVDA": _make_book("xyz:NVDA", 130.0, t0),
            "xyz:TSLA": _make_book("xyz:TSLA", 366.0, t0),
            "xyz:SP500": _make_book("xyz:SP500", 5_900.0, t0),
        },
        ts_ms=t0,
        seq=1,
    )
    rep1 = runner.on_snapshot(snap1, now_ms=t0)
    assert rep1.halted is False
    # fallback_live skips non-HIP3 BTC and calibration-toxic xyz:NVDA, quotes healthy HIP-3 books
    assert "BTC" not in runner.active_quotes
    assert "xyz:NVDA" not in runner.active_quotes
    assert sorted(runner.active_quotes.keys()) == ["xyz:SP500", "xyz:TSLA"]

    # Now mm_paper_queue updates hl_mm_universe.json to only ["xyz:TSLA"] (present in snap books)
    uni_path.write_text(
        json.dumps(
            {
                "active_coins": ["xyz:TSLA"],
                "fresh_calibrated_coins": ["xyz:TSLA"],
                "toxic_evicted_coins": {},
            }
        ),
        encoding="utf-8",
    )
    t1 = t0 + 1_000
    snap2 = _make_snap(
        {
            "BTC": _make_book("BTC", 90_000.0, t1),
            "xyz:NVDA": _make_book("xyz:NVDA", 130.0, t1),
            "xyz:TSLA": _make_book("xyz:TSLA", 366.0, t1),
            "xyz:SP500": _make_book("xyz:SP500", 5_900.0, t1),
        },
        ts_ms=t1,
        seq=2,
    )
    rep2 = runner.on_snapshot(snap2, now_ms=t1)
    assert rep2.halted is False
    # Orphaned fallback quote xyz:SP500 MUST be cancelled immediately!
    assert list(runner.active_quotes.keys()) == ["xyz:TSLA"]
    assert rep2.stale_quotes_cancelled >= 1


def test_run_mm_paper_queue_tick_persists_prior_toxic_evictions_across_ticks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Previously toxic-evicted coins remain in toxic_evicted_coins even when absent from next tick's eval_queue."""
    t0 = 1_796_694_000_000
    cal_dir = tmp_path / "hl_mm_calibration"
    cal_dir.mkdir(parents=True, exist_ok=True)
    (cal_dir / "calibration.json").write_text(
        json.dumps(
            {
                "xyz:TSLA": {
                    "coin": "xyz:TSLA",
                    "calibration_ok": True,
                    "toxic_at_calibration": False,
                    "r2_fit": 0.97,
                    "kappa_per_bp": 0.85,
                    "implied_min_half_spread_bps": 1.85,
                    "median_book_spread_bps": 2.0,
                    "observed_at_ms": t0,
                }
            }
        ),
        encoding="utf-8",
    )

    out_dir = tmp_path / "hl_mm_paper_queue"
    out_dir.mkdir(parents=True, exist_ok=True)
    prev_summary: dict[str, Any] = {
        "observed_at_ms": t0 - 60_000,
        "active_universe": ["xyz:TSLA"],
        "summaries": {
            "io:DRAM": {
                "coin": "io:DRAM",
                "fills_count": 2,
                "adverse_fills_count": 2,
                "vw_markout_1s_bps": 1.0,
                "vw_markout_60s_bps": -14.82,
                "inventory_usd": 0.0,
                "paused": True,
                "halt_reason": "toxic_coin_evicted:toxic_markout_60s:-14.82bps<=-10.0bps",
                "observed_at_ms": t0 - 60_000,
            },
            "xyz:TSLA": {
                "coin": "xyz:TSLA",
                "fills_count": 0,
                "inventory_usd": 0.0,
                "observed_at_ms": t0 - 60_000,
            },
        },
    }
    (out_dir / "summary.json").write_text(json.dumps(prev_summary), encoding="utf-8")

    monkeypatch.setenv("HL_MM_TOXIC_EVICTION_ENABLED", "true")
    res = run_mm_paper_queue_tick(
        tmp_path,
        coins=("xyz:TSLA",),
        snapshots={"xyz:TSLA": ([(365.90, 20.0)], [(366.10, 20.0)])},
        params=ASParams.retargeted_hip3_growth(hip3_growth_only=True, min_half_spread_bps=3.0),
        now_ms=t0,
        out_subdir="hl_mm_paper_queue",
    )
    assert "io:DRAM" in res["toxic_evicted_coins"]
    uni_doc = json.loads((tmp_path / "hl_mm_universe.json").read_text(encoding="utf-8"))
    assert "io:DRAM" in uni_doc["toxic_evicted_coins"]
    assert uni_doc["active_coins"] == ["xyz:TSLA"]
