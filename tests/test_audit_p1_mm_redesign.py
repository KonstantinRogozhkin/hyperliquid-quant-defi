"""Regression tests for P1 #4 Avellaneda-Stoikov MM Redesign."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from hl_quant import hl_mm_avellaneda_stoikov as mm
from hl_quant.hl_testnet_executor import AssetSpec
from hl_quant.apps.mm_paper import tick as mm_paper_tick_app
from scripts.analytics import run_hl_mm_paper_tick as paper_tick_cli


def _make_book(mid: float = 2500.0, half_spread_bps: float = 1.0) -> mm.L2BookSnapshot:
    half = mid * (half_spread_bps * 1e-4)
    bid = mid - half
    ask = mid + half
    return mm.L2BookSnapshot(
        coin="ETH",
        observed_ms=1_700_000_000_000,
        best_bid=bid,
        best_ask=ask,
        bid_sz1=10.0,
        ask_sz1=10.0,
        imbalance5=0.0,
        mid_px=mid,
        microprice=mid,
        book_spread_bps=half_spread_bps * 2.0,
    )


def test_hip3_growth_mode_fee_tier_and_spread_floor() -> None:
    assert mm.HIP3_GROWTH_MAKER_FEE_BPS == pytest.approx(0.30)
    tier0 = mm.ASParams()
    growth = mm.ASParams(hip3_growth_mode=True)
    assert tier0.effective_maker_fee_bps() == pytest.approx(1.5)
    assert growth.effective_maker_fee_bps() == pytest.approx(0.30)

    bk = _make_book(mid=100.0, half_spread_bps=0.5)
    spec = AssetSpec(coin="HYPE", sz_decimals=2, max_leverage=10)
    q_tier0 = mm.compute_as_quotes(bk, spec, inventory_sz=0.0, sigma_tau_bps=2.0, params=mm.ASParams(kappa=2.0))
    q_growth = mm.compute_as_quotes(
        bk, spec, inventory_sz=0.0, sigma_tau_bps=2.0, params=mm.ASParams(kappa=2.0, hip3_growth_mode=True)
    )
    assert q_growth.half_spread_bps < q_tier0.half_spread_bps
    assert q_growth.half_spread_bps == pytest.approx(1.30, abs=0.05)


def test_liq_cascade_bias_asymmetric_skew() -> None:
    bk = _make_book(mid=2500.0, half_spread_bps=1.0)
    spec = AssetSpec(coin="ETH", sz_decimals=4, max_leverage=25)
    params = mm.ASParams(kappa=0.5, gamma=0.02)

    base = mm.compute_as_quotes(bk, spec, inventory_sz=0.0, sigma_tau_bps=8.0, params=params, liq_cascade_bias=0.0)
    down = mm.compute_as_quotes(bk, spec, inventory_sz=0.0, sigma_tau_bps=8.0, params=params, liq_cascade_bias=-0.8)
    up = mm.compute_as_quotes(bk, spec, inventory_sz=0.0, sigma_tau_bps=8.0, params=params, liq_cascade_bias=0.8)

    assert down.reservation_px < base.reservation_px
    assert down.bid_half_spread_bps > base.bid_half_spread_bps
    assert down.ask_half_spread_bps == pytest.approx(base.ask_half_spread_bps)

    assert up.reservation_px > base.reservation_px
    assert up.ask_half_spread_bps > base.ask_half_spread_bps
    assert up.bid_half_spread_bps == pytest.approx(base.bid_half_spread_bps)


def test_depth_toxicity_calibration_and_interpolation() -> None:
    n = 120
    ts = np.arange(n, dtype=np.int64) * 500 + 1_700_000_000_000
    rng = np.random.default_rng(42)
    mids = 2500.0 + np.cumsum(rng.normal(0.0, 0.35, size=n))
    l2_df = pd.DataFrame(
        {
            "recv_ms": ts,
            "best_bid": mids - 0.15,
            "best_ask": mids + 0.15,
        }
    )
    cal = mm.calibrate_as_arrival_intensity(l2_df, None, coin="ETH", horizon_sec=30.0, window_sec=2.0)
    assert isinstance(cal.toxicity_by_depth_bps, dict)
    assert len(cal.toxicity_by_depth_bps) > 0
    assert mm.interpolate_depth_toxicity_bps(2.5, {}) == 0.0
    v_low = mm.interpolate_depth_toxicity_bps(0.5, cal.toxicity_by_depth_bps)
    v_mid = mm.interpolate_depth_toxicity_bps(1.5, cal.toxicity_by_depth_bps)
    assert v_low >= 0.0
    assert v_mid >= 0.0
    assert mm.interpolate_depth_toxicity_bps(2.0, {"1": 2.0, "3": 6.0}) == pytest.approx(4.0)


def test_paper_queue_lead_lag_tight_quoting_pull_and_ewma(tmp_path: Path) -> None:
    cal_dir = tmp_path / "hl_mm_calibration"
    cal_dir.mkdir(parents=True, exist_ok=True)
    cal_doc = {
        "ETH": {
            "calibration_ok": True,
            "implied_min_half_spread_bps": 4.5,
            "adverse_term_bps": 3.0,
            "kappa_per_bp": 0.45,
            "kappa_non_adverse_per_bp": 0.60,
            "arrival_a_non_adverse_per_sec": 0.35,
            "empirical_sigma_tau_bps": 10.0,
            "toxicity_by_depth_bps": {"1": 1.2, "2": 0.8, "5": 0.2},
            "depth_curve": [
                {"delta_bps": 1.0, "non_adverse_hits": 12.0},
                {"delta_bps": 2.0, "non_adverse_hits": 8.0},
                {"delta_bps": 5.0, "non_adverse_hits": 2.0},
            ],
        }
    }
    (cal_dir / "calibration.json").write_text(json.dumps(cal_doc), encoding="utf-8")

    # Tick 1: CEX lead active -> tighter quoting in 1-3 bps zone + initialize lead_basis_bps & EWMA
    snap1 = {"ETH": ([(2499.9, 5.0)], [(2500.1, 5.0)])}
    res1 = mm.run_mm_paper_queue_tick(
        tmp_path,
        coins=("ETH",),
        snapshots=snap1,
        now_ms=1_700_000_000_000,
        cex_mids={"ETH": 2500.5},
        liq_cascade_biases={"ETH": -0.5},
    )
    s1 = res1["summaries"]["ETH"]
    assert s1["lead_active"] is True
    assert s1["lead_basis_bps"] is not None
    assert s1["avg_half_spread_bps"] >= 5.5
    assert "ewma_markout_bps" in s1
    assert "ewma_kappa" in s1
    assert s1["liq_cascade_bias"] == pytest.approx(-0.5)

    # Tick 2: Sharp CEX jump (+22 bps) ahead of HL sweep (+12 bps in 30s) -> lead_pull_bps triggers cancel, avoiding adverse fill
    snap2 = {"ETH": ([(2502.9, 5.0)], [(2503.1, 5.0)])}
    res2 = mm.run_mm_paper_queue_tick(
        tmp_path,
        coins=("ETH",),
        snapshots=snap2,
        now_ms=1_700_000_030_000,
        cex_mids={"ETH": 2506.0},
    )
    s2 = res2["summaries"]["ETH"]
    assert s2["lead_pulls_count"] >= 1
    assert s2["adverse_fills_count"] == s1["adverse_fills_count"]


def test_paper_tick_cli_helpers_and_env_flag(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    liq_dir = tmp_path / "hl_liq_funding"
    liq_dir.mkdir(parents=True, exist_ok=True)
    (liq_dir / "latest.json").write_text(
        json.dumps(
            {
                "observed_at_ms": int(time.time() * 1000),
                "clusters": [
                    {"coin": "BTC", "cascade_bias": "downside_cascade", "nearest_long_dist_pct": 1.2},
                    {"coin": "SOL", "cascade_bias": "upside_squeeze", "nearest_short_dist_pct": 0.8},
                ],
            }
        ),
        encoding="utf-8",
    )
    biases = paper_tick_cli.load_liq_cascade_biases(tmp_path)
    assert biases["BTC"] < 0.0
    assert biases["SOL"] > 0.0
    assert paper_tick_cli.load_liq_cascade_biases(tmp_path / "missing") == {}

    def _mock_handler(request: httpx.Request) -> httpx.Response:
        if "binance.com" in str(request.url):
            return httpx.Response(200, json=[{"symbol": "BTCUSDT", "bidPrice": "95000", "askPrice": "95002"}])
        return httpx.Response(500)

    with httpx.Client(transport=httpx.MockTransport(_mock_handler)) as client:
        mids = paper_tick_cli.fetch_cex_bbo_mids(client, coins=("BTC", "ETH"))
    assert mids["BTC"] == pytest.approx(95001.0)

    captured: dict[str, object] = {}

    def _fake_tick(data_root: Path, **kwargs: object) -> dict[str, object]:
        captured["params"] = kwargs.get("params")
        captured["liq"] = kwargs.get("liq_cascade_biases")
        return {"equity_usd": 10000.0, "summaries": {"BTC": {}}}

    monkeypatch.setattr(mm_paper_tick_app, "_fetch_hip3_markets_safe", lambda *_a, **_kw: [])
    monkeypatch.setattr(mm_paper_tick_app, "fetch_cex_bbo_mids", lambda *_a, **_kw: {})
    monkeypatch.setattr(mm_paper_tick_app, "fetch_hip3_lead_reference_mids", lambda *_a, **_kw: {})
    monkeypatch.setattr(mm_paper_tick_app, "fetch_mm_funding_apr_by_coin", lambda *_a, **_kw: {})
    monkeypatch.setattr(mm_paper_tick_app, "warm_up_tkan_micro_burst", lambda *_a, **_kw: 0)
    monkeypatch.setattr(paper_tick_cli.mm, "discover_mm_target_coins", lambda *_a, **_kw: ("BTC",))
    monkeypatch.setattr(paper_tick_cli.mm, "fetch_deribit_btc_dvol", lambda *_a, **_kw: (None, None))
    monkeypatch.setattr(paper_tick_cli.time, "sleep", lambda *_a, **_kw: None)
    monkeypatch.setattr(paper_tick_cli.mm, "run_mm_paper_queue_tick", _fake_tick)
    monkeypatch.setenv("HL_MM_HIP3_GROWTH_MODE", "1")
    runner = CliRunner()
    res = runner.invoke(paper_tick_cli.app, ["--data-root", str(tmp_path)])
    assert res.exit_code == 0
    assert isinstance(captured["params"], mm.ASParams)
    assert captured["params"].hip3_growth_mode is True


def test_hot_path_latency_under_20_us() -> None:
    stats = mm.benchmark_tick_to_quote_latency(iterations=1_000)
    p50_limit_us = 50.0 if os.environ.get("CI") else 20.0
    assert stats["p50_us"] < p50_limit_us
