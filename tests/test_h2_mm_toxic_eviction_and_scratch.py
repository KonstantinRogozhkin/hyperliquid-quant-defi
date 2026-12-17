"""Tests for Hypothesis #2: MM toxic-coin 60s markout eviction, 12s fast inventory scratch,
and Unified MM Universe via InstrumentRegistry.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from hl_quant.alpha.mm import (
    ASParams,
    L2BookSnapshot,
    ToxicCoinEvictionConfig,
    compute_as_quotes,
    evaluate_toxic_coin_eviction,
)
from hl_quant.apps.low_latency_runner import (
    LowLatencyExecutionRunner,
    LowLatencyRunnerConfig,
)
from hl_quant.data.market_data_bus import BookSnapshot, MarketDataSnapshot
from hl_quant.apps.mm_universe import resolve_unified_mm_universe
from hl_quant.domain import (
    EligibilityPolicy,
    InstrumentRegistry,
    InstrumentSpec,
    UnifiedMMUniverseResult,
)
from hl_quant.hl_mm_avellaneda_stoikov import run_mm_paper_queue_tick
from hl_quant.hl_testnet_executor import AssetSpec


def _make_l2_book(
    coin: str = "xyz:NVDA",
    best_bid: float = 99.98,
    best_ask: float = 100.02,
    ts_ms: int = 1_750_000_000_000,
) -> L2BookSnapshot:
    mid = 0.5 * (best_bid + best_ask)
    spread_bps = (best_ask - best_bid) / mid * 1e4
    return L2BookSnapshot(
        coin=coin,
        observed_ms=ts_ms,
        best_bid=best_bid,
        best_ask=best_ask,
        bid_sz1=20.0,
        ask_sz1=20.0,
        imbalance5=0.0,
        mid_px=mid,
        microprice=mid,
        book_spread_bps=spread_bps,
    )


def _make_bus_snapshot(
    books: dict[str, tuple[float, float]],
    *,
    seq: int = 1,
    ts_ms: int = 1_750_000_000_000,
) -> MarketDataSnapshot:
    bbo_by_coin: dict[str, tuple[float, float, int]] = {}
    books_by_coin: dict[str, BookSnapshot] = {}
    for coin, (bid, ask) in books.items():
        mid = 0.5 * (bid + ask)
        spread_bps = (ask - bid) / mid * 1e4
        bbo_by_coin[coin] = (bid, ask, ts_ms)
        books_by_coin[coin] = BookSnapshot(
            coin=coin,
            best_bid=bid,
            best_ask=ask,
            bid_sz1=20.0,
            ask_sz1=20.0,
            bid_usd1=bid * 20.0,
            ask_usd1=ask * 20.0,
            top5_depth_usd=mid * 100.0,
            mid_px=mid,
            spread_bps=spread_bps,
            imbalance5=0.0,
            ts_ms=ts_ms,
        )
    return MarketDataSnapshot(
        seq=seq,
        ts_ms=ts_ms,
        bbo_by_coin=bbo_by_coin,
        books_by_coin=books_by_coin,
        recent_trades_by_coin={},
        oracle_by_coin={c: books_by_coin[c].mid_px for c in books_by_coin},
        funding_by_coin={c: 0.0 for c in books_by_coin},
        stale_coins=(),
        ws_connected=True,
        reconnect_count=0,
        dropped_messages=0,
    )


def _make_registry() -> InstrumentRegistry:
    policy = EligibilityPolicy(
        min_oi_usd=5_000_000.0,
        min_day_vol_usd=5_000_000.0,
        max_impact_spread_bps=12.0,
        require_impact_spread=True,
        blacklist=frozenset({"xyz:BLACK"}),
    )
    reg = InstrumentRegistry(default_policy=policy)
    for coin in ("xyz:NVDA", "xyz:AAPL", "xyz:SOXS", "io:SKHX", "xyz:TSLA"):
        reg.register(
            InstrumentSpec(
                symbol=coin,
                dex=coin.split(":", 1)[0],
                base_symbol=coin.split(":", 1)[1],
                is_crypto_dvol_sensitive=False,
                is_us_equity=(coin != "io:SKHX"),
                growth_mode=True,
                deployer_fee_scale=1.0,
                maker_fee_bps=0.30,
                taker_fee_bps=0.90,
                only_isolated=True,
                sz_decimals=2,
                max_leverage=20,
                oi_usd=15_000_000.0,
                day_vol_usd=25_000_000.0,
                impact_spread_bps=3.0,
                is_eligible=True,
            )
        )
    reg.register(
        InstrumentSpec(
            symbol="xyz:ILLIQ",
            dex="xyz",
            base_symbol="ILLIQ",
            is_crypto_dvol_sensitive=False,
            is_us_equity=True,
            growth_mode=True,
            deployer_fee_scale=1.0,
            maker_fee_bps=0.30,
            taker_fee_bps=0.90,
            only_isolated=True,
            sz_decimals=2,
            max_leverage=20,
            oi_usd=500_000.0,
            day_vol_usd=500_000.0,
            impact_spread_bps=25.0,
            is_eligible=False,
            ineligible_reason="oi<5M",
        )
    )
    return reg


# --------------------------------------------------------------------------- 1. Toxic-Coin 60s Markout Eviction


def test_toxic_coin_eviction_severe_standard_adverse_share_and_healthy() -> None:
    # Severe single-fill breach: xyz:SOXS (-74.2 bps at 60s despite positive +5.1 bps at 1s)
    soxs = evaluate_toxic_coin_eviction(
        "xyz:SOXS",
        vw_markout_60s_bps=-74.2,
        vw_markout_1s_bps=5.1,
        fills=1,
        adverse_fills=1,
    )
    assert soxs.evicted is True
    assert soxs.reason.startswith("severe_markout_60s:")
    assert soxs.cooldown_minutes == 240
    assert soxs.vw_markout_60s_bps == pytest.approx(-74.2)
    assert soxs.vw_markout_1s_bps == pytest.approx(5.1)
    assert soxs.adverse_fill_share == pytest.approx(1.0)
    assert soxs.to_dict()["evicted"] is True

    # Standard 60s adverse drift: io:SKHX (-23.5 bps), io:DRAM (-19.0 bps), io:NBIS (-16.5 bps)
    for coin, mk60 in (("io:SKHX", -23.5), ("io:DRAM", -19.0), ("io:NBIS", -16.5)):
        dec = evaluate_toxic_coin_eviction(
            coin,
            vw_markout_60s_bps=mk60,
            vw_markout_1s_bps=4.2,
            fills=2,
            adverse_fills=1,
        )
        assert dec.evicted is True, f"Expected {coin} at {mk60} bps to be evicted"
        assert dec.reason.startswith("toxic_markout_60s:")
        assert dec.cooldown_minutes == 240

    # High adverse fill share (>= 0.75) with negative 60s markout
    high_adv = evaluate_toxic_coin_eviction(
        "xyz:CHOP",
        vw_markout_60s_bps=-3.5,
        vw_markout_1s_bps=2.0,
        fills=4,
        adverse_fills=3,
    )
    assert high_adv.evicted is True
    assert high_adv.reason.startswith("high_adverse_fill_share:")
    assert high_adv.adverse_fill_share == pytest.approx(0.75)

    # Healthy coin (+5.0 bps at 60s) must NEVER be evicted
    healthy = evaluate_toxic_coin_eviction(
        "xyz:NVDA",
        vw_markout_60s_bps=5.0,
        vw_markout_1s_bps=6.4,
        fills=6,
        adverse_fills=1,
    )
    assert healthy.evicted is False
    assert healthy.reason == "ok"
    assert healthy.cooldown_minutes == 0

    # High adverse share with positive 60s markout is kept
    pos_mk = evaluate_toxic_coin_eviction(
        "xyz:POS",
        vw_markout_60s_bps=1.2,
        fills=4,
        adverse_fills=4,
    )
    assert pos_mk.evicted is False

    # Single moderate negative fill above severe threshold is not evicted prematurely
    single_mild = evaluate_toxic_coin_eviction(
        "xyz:MILD",
        vw_markout_60s_bps=-15.0,
        fills=1,
        adverse_fills=1,
        config=ToxicCoinEvictionConfig(min_fills=2, severe_markout_60s_bps=-30.0),
    )
    assert single_mild.evicted is False


# --------------------------------------------------------------------------- 2. 12s Fast Inventory Scratch


def test_fast_inventory_scratch_zero_impact_default_and_tightens_without_crossing_bbo() -> None:
    book = _make_l2_book("xyz:NVDA", best_bid=99.98, best_ask=100.02)
    spec = AssetSpec(coin="xyz:NVDA", sz_decimals=2, max_leverage=20, growth_mode=True)

    # 1. Exact bit-for-bit identity when fast_scratch_age_sec == 0.0 or inventory_age_sec == 0.0
    params_off = ASParams(min_half_spread_bps=8.0, fast_scratch_age_sec=0.0)
    params_on = ASParams(min_half_spread_bps=8.0, fast_scratch_age_sec=12.0, fast_scratch_skew_mult=2.5)
    q_off = compute_as_quotes(book, spec, inventory_sz=0.25, sigma_tau_bps=10.0, params=params_off, inventory_age_sec=30.0)
    q_zero_age = compute_as_quotes(book, spec, inventory_sz=0.25, sigma_tau_bps=10.0, params=params_on, inventory_age_sec=0.0)
    q_young = compute_as_quotes(book, spec, inventory_sz=0.25, sigma_tau_bps=10.0, params=params_on, inventory_age_sec=5.0)
    assert q_off == q_zero_age
    assert q_off == q_young

    # 2. Long inventory held >= 12s ramps skew downward and tightens the unloading ask quote toward BBO
    q_12s = compute_as_quotes(book, spec, inventory_sz=0.25, sigma_tau_bps=10.0, params=params_on, inventory_age_sec=12.0)
    q_24s = compute_as_quotes(book, spec, inventory_sz=0.25, sigma_tau_bps=10.0, params=params_on, inventory_age_sec=24.0)
    q_90s = compute_as_quotes(book, spec, inventory_sz=0.25, sigma_tau_bps=10.0, params=params_on, inventory_age_sec=90.0)

    assert q_12s.skew_bps < q_zero_age.skew_bps
    assert q_24s.skew_bps < q_12s.skew_bps
    assert q_90s.skew_bps == pytest.approx(q_24s.skew_bps)
    assert q_24s.skew_bps == pytest.approx(q_zero_age.skew_bps * 2.5, rel=1e-6)

    assert q_12s.ask_px is not None and q_zero_age.ask_px is not None and q_24s.ask_px is not None
    assert q_24s.ask_px <= q_12s.ask_px < q_zero_age.ask_px
    assert q_24s.ask_px >= book.best_ask  # Never crosses BBO
    assert q_24s.bid_px is not None and q_24s.bid_px <= book.best_bid
    assert q_24s.bid_px < q_24s.ask_px

    # 3. Short inventory symmetrically tightens the unloading bid quote toward BBO without crossing
    q_short_0 = compute_as_quotes(book, spec, inventory_sz=-0.25, sigma_tau_bps=10.0, params=params_on, inventory_age_sec=0.0)
    q_short_24 = compute_as_quotes(book, spec, inventory_sz=-0.25, sigma_tau_bps=10.0, params=params_on, inventory_age_sec=24.0)
    assert q_short_24.skew_bps > q_short_0.skew_bps
    assert q_short_24.bid_px is not None and q_short_0.bid_px is not None
    assert q_short_24.bid_px > q_short_0.bid_px
    assert q_short_24.bid_px <= book.best_bid

    # 4. Even with clamp_to_bbo=False and aggressive mult, strict ALO non-crossing holds
    params_extreme = ASParams(
        clamp_to_bbo=False,
        min_half_spread_bps=3.0,
        fast_scratch_age_sec=10.0,
        fast_scratch_skew_mult=8.0,
    )
    q_ext = compute_as_quotes(book, spec, inventory_sz=0.80, sigma_tau_bps=15.0, params=params_extreme, inventory_age_sec=30.0)
    assert q_ext.ask_px is not None and q_ext.ask_px > book.best_bid
    if q_ext.bid_px is not None:
        assert q_ext.bid_px < book.best_ask
        assert q_ext.bid_px < q_ext.ask_px


# --------------------------------------------------------------------------- 3. Unified MM Universe


def test_resolve_unified_mm_universe_reconciles_calibration_toxicity_and_registry(tmp_path: Path) -> None:
    cal_dir = tmp_path / "hl_mm_calibration"
    cal_dir.mkdir(parents=True, exist_ok=True)
    (cal_dir / "calibration.json").write_text(
        json.dumps(
            {
                "xyz:NVDA": {"calibration_ok": True, "r2_fit": 0.92, "implied_min_half_spread_bps": 2.1},
                "xyz:SOXS": {"calibration_ok": True, "r2_fit": 0.95, "implied_min_half_spread_bps": 2.0},
                "io:SKHX": {"calibration_ok": True, "r2_fit": 0.88, "implied_min_half_spread_bps": 2.4},
                "xyz:BLACK": {"calibration_ok": True, "r2_fit": 0.90, "implied_min_half_spread_bps": 2.2},
                "xyz:ILLIQ": {"calibration_ok": True, "r2_fit": 0.85, "implied_min_half_spread_bps": 2.5},
                "xyz:AAPL": {"calibration_ok": True, "r2_fit": 0.81, "implied_min_half_spread_bps": 2.3},
                "xyz:BADCAL": {"calibration_ok": False, "r2_fit": 0.10},
            }
        ),
        encoding="utf-8",
    )

    pq_dir = tmp_path / "hl_mm_paper_queue"
    pq_dir.mkdir(parents=True, exist_ok=True)
    (pq_dir / "summary.json").write_text(
        json.dumps(
            {
                "active_universe": ["xyz:SOXS", "io:SKHX", "xyz:NVDA"],
                "summaries": {
                    "xyz:SOXS": {
                        "coin": "xyz:SOXS",
                        "fills_count": 3,
                        "adverse_fills_count": 3,
                        "vw_markout_1s_bps": 4.8,
                        "vw_markout_60s_bps": -74.2,
                    },
                    "io:SKHX": {
                        "coin": "io:SKHX",
                        "fills_count": 4,
                        "adverse_fills_count": 2,
                        "vw_markout_1s_bps": 3.5,
                        "vw_markout_60s_bps": -23.5,
                    },
                    "xyz:NVDA": {
                        "coin": "xyz:NVDA",
                        "fills_count": 5,
                        "adverse_fills_count": 1,
                        "vw_markout_1s_bps": 6.2,
                        "vw_markout_60s_bps": 4.5,
                    },
                },
            }
        ),
        encoding="utf-8",
    )

    reg = _make_registry()
    res = resolve_unified_mm_universe(
        tmp_path,
        reg,
        fallback_coins=("xyz:TSLA",),
        max_coins=3,
    )
    assert isinstance(res, UnifiedMMUniverseResult)
    assert "xyz:SOXS" in res.evicted_toxic_coins
    assert "io:SKHX" in res.evicted_toxic_coins
    assert "xyz:NVDA" not in res.evicted_toxic_coins
    assert "xyz:BLACK" in res.registry_filtered_out
    assert "xyz:ILLIQ" in res.registry_filtered_out
    assert "xyz:BADCAL" not in res.source_calibration_coins
    assert res.selected_coins == ["xyz:NVDA", "xyz:AAPL", "xyz:TSLA"]
    as_dict = res.to_dict()
    assert as_dict["selected_coins"] == ["xyz:NVDA", "xyz:AAPL", "xyz:TSLA"]
    assert "xyz:SOXS" in as_dict["evicted_toxic_coins"]


# --------------------------------------------------------------------------- 4. Paper Queue Toxic Eviction & Fast Scratch


def test_run_mm_paper_queue_tick_opt_in_toxic_eviction_and_fast_scratch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    out_dir = tmp_path / "hl_mm_paper_queue"
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = 1_750_000_000_000
    initial_summary: dict[str, Any] = {
        "observed_at_ms": t0,
        "active_universe": ["xyz:SOXS", "xyz:NVDA"],
        "summaries": {
            "xyz:SOXS": {
                "coin": "xyz:SOXS",
                "fills_count": 3,
                "adverse_fills_count": 3,
                "vw_markout_1s_bps": 5.0,
                "vw_markout_5s_bps": -12.0,
                "vw_markout_60s_bps": -74.2,
                "last_mid_px": 20.0,
                "inventory_usd": 0.0,
                "observed_at_ms": t0,
            },
            "xyz:NVDA": {
                "coin": "xyz:NVDA",
                "fills_count": 4,
                "adverse_fills_count": 1,
                "vw_markout_1s_bps": 5.5,
                "vw_markout_5s_bps": 4.8,
                "vw_markout_60s_bps": 4.5,
                "last_mid_px": 100.0,
                "inventory_usd": 25.0,
                "inventory_open_ts_ms": t0,
                "observed_at_ms": t0,
            },
        },
    }
    (out_dir / "summary.json").write_text(json.dumps(initial_summary), encoding="utf-8")

    snaps = {
        "xyz:SOXS": ([(19.99, 100.0)], [(20.01, 100.0)]),
        "xyz:NVDA": ([(99.98, 50.0)], [(100.02, 50.0)]),
    }
    params = ASParams(hip3_growth_mode=True, min_edge_bps=8.0, min_half_spread_bps=8.0)

    # Default (env unset): toxic eviction disabled -> backward compatible
    monkeypatch.delenv("HL_MM_TOXIC_EVICTION_ENABLED", raising=False)
    monkeypatch.delenv("HL_MM_FAST_SCRATCH_SEC", raising=False)
    res_off = run_mm_paper_queue_tick(
        tmp_path,
        coins=("xyz:SOXS", "xyz:NVDA"),
        snapshots=snaps,
        params=params,
        now_ms=t0 + 20_000,
        out_subdir="hl_mm_paper_queue",
    )
    assert res_off["toxic_evicted_coins"] == {}
    assert "xyz:SOXS" in res_off["active_universe"]
    ask_without_scratch = res_off["summaries"]["xyz:NVDA"]["last_ask_px"]

    # Reset summary and enable both HL_MM_TOXIC_EVICTION_ENABLED and HL_MM_FAST_SCRATCH_SEC
    (out_dir / "summary.json").write_text(json.dumps(initial_summary), encoding="utf-8")
    monkeypatch.setenv("HL_MM_TOXIC_EVICTION_ENABLED", "true")
    monkeypatch.setenv("HL_MM_FAST_SCRATCH_SEC", "12.0")
    res_on = run_mm_paper_queue_tick(
        tmp_path,
        coins=("xyz:SOXS", "xyz:NVDA"),
        snapshots=snaps,
        params=params,
        now_ms=t0 + 20_000,
        out_subdir="hl_mm_paper_queue",
    )
    assert "xyz:SOXS" in res_on["toxic_evicted_coins"]
    assert "xyz:SOXS" not in res_on["active_universe"]
    assert res_on["summaries"]["xyz:SOXS"]["paused"] is True
    assert str(res_on["summaries"]["xyz:SOXS"]["halt_reason"]).startswith("toxic_coin_evicted:")
    assert "xyz:NVDA" in res_on["active_universe"]
    assert res_on["summaries"]["xyz:NVDA"]["paused"] is False
    ask_with_scratch = res_on["summaries"]["xyz:NVDA"]["last_ask_px"]
    assert ask_with_scratch is not None and ask_without_scratch is not None
    assert ask_with_scratch < ask_without_scratch


# --------------------------------------------------------------------------- 5. LowLatencyExecutionRunner Wiring


def test_low_latency_runner_inventory_age_fast_scratch_and_unified_universe(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cal_dir = tmp_path / "hl_mm_calibration"
    cal_dir.mkdir(parents=True, exist_ok=True)
    (cal_dir / "calibration.json").write_text(
        json.dumps(
            {
                "xyz:NVDA": {"calibration_ok": True, "r2_fit": 0.92},
                "xyz:SOXS": {"calibration_ok": True, "r2_fit": 0.94},
            }
        ),
        encoding="utf-8",
    )
    pq_dir = tmp_path / "hl_mm_paper_queue"
    pq_dir.mkdir(parents=True, exist_ok=True)
    (pq_dir / "summary.json").write_text(
        json.dumps(
            {
                "summaries": {
                    "xyz:SOXS": {
                        "coin": "xyz:SOXS",
                        "fills_count": 2,
                        "adverse_fills_count": 2,
                        "vw_markout_60s_bps": -74.2,
                    },
                    "xyz:NVDA": {
                        "coin": "xyz:NVDA",
                        "fills_count": 3,
                        "adverse_fills_count": 0,
                        "vw_markout_60s_bps": 5.5,
                    },
                }
            }
        ),
        encoding="utf-8",
    )

    reg = _make_registry()
    monkeypatch.setenv("HL_MM_UNIFIED_UNIVERSE", "true")
    monkeypatch.setenv("HL_MM_FAST_SCRATCH_SEC", "12.0")

    runner = LowLatencyExecutionRunner(
        config=LowLatencyRunnerConfig(hip3_growth_only=True, dry_run=True),
        data_root=tmp_path,
        registry=reg,
        as_params=ASParams(min_edge_bps=8.0, min_half_spread_bps=8.0, gamma=0.05, horizon_sec=30.0),
        default_sigma_1s_bps=2.0,
    )
    # Unified universe automatically reconciled & evicted xyz:SOXS
    assert runner.mm_coins == ("xyz:NVDA",)
    assert runner.last_unified_universe is not None
    assert "xyz:SOXS" in runner.last_unified_universe.evicted_toxic_coins

    t0 = 1_750_000_000_000
    snap1 = _make_bus_snapshot({"xyz:NVDA": (99.98, 100.02), "xyz:SOXS": (19.99, 20.01)}, seq=1, ts_ms=t0)
    rep1 = runner.on_snapshot(snap1, now_ms=t0, inventory_by_coin={"xyz:NVDA": 0.25})
    assert rep1.halted is False
    assert "xyz:SOXS" not in runner.last_decisions
    assert runner._inventory_open_ts_ms["xyz:NVDA"] == t0
    dec_t0 = runner.last_decisions["xyz:NVDA"]

    # After 20s holding the same long inventory -> inventory_age_sec = 20.0 >= 12.0 -> skew ramps up
    t1 = t0 + 20_000
    snap2 = _make_bus_snapshot({"xyz:NVDA": (99.98, 100.02)}, seq=2, ts_ms=t1)
    rep2 = runner.on_snapshot(snap2, now_ms=t1, inventory_by_coin={"xyz:NVDA": 0.25})
    assert rep2.halted is False
    assert runner._inventory_open_ts_ms["xyz:NVDA"] == t0
    dec_t20 = runner.last_decisions["xyz:NVDA"]
    assert dec_t20.skew_bps < dec_t0.skew_bps
    assert dec_t20.ask_px is not None and dec_t0.ask_px is not None
    assert dec_t20.ask_px < dec_t0.ask_px
    assert dec_t20.ask_px >= 100.02

    # Flattening inventory clears the open timestamp
    t2 = t1 + 1_000
    snap3 = _make_bus_snapshot({"xyz:NVDA": (99.98, 100.02)}, seq=3, ts_ms=t2)
    runner.on_snapshot(snap3, now_ms=t2, inventory_by_coin={"xyz:NVDA": 0.0})
    assert "xyz:NVDA" not in runner._inventory_open_ts_ms
