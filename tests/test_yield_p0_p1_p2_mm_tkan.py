from __future__ import annotations

import asyncio
import json
import math
import os
from pathlib import Path
from unittest.mock import patch

import httpx
import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from hl_quant import hl_lob_tkan as tkan
from hl_quant import hl_mm_avellaneda_stoikov as mm
from hl_quant import hl_testnet_executor as ex
from hl_quant import scheduler as sched
from hl_quant.cross_dex_scanner import DexMarketQuote
from hl_quant.hl_hip3_builder_arb import Hip3BuilderMarket
from hl_quant.apps.mm_paper import tick as mm_paper_tick_app
from scripts.analytics import run_hl_mm_calibration as cal_cli
from scripts.analytics import run_hl_mm_paper_tick as paper_cli
from scripts.analytics import run_hl_mm_testnet as testnet_cli


def _make_book(
    coin: str = "PENDLE",
    mid: float = 5.0,
    spread_bps: float = 8.0,
    imb5: float = 0.0,
    bid_sz1: float = 100.0,
    ask_sz1: float = 100.0,
) -> mm.L2BookSnapshot:
    half = mid * (spread_bps * 0.5) * 1e-4
    bb = mid - half
    ba = mid + half
    tot1 = bid_sz1 + ask_sz1
    micro = (bb * ask_sz1 + ba * bid_sz1) / tot1 if tot1 > 0 else mid
    return mm.L2BookSnapshot(
        coin=coin,
        observed_ms=1_796_000_000_000,
        best_bid=bb,
        best_ask=ba,
        bid_sz1=bid_sz1,
        ask_sz1=ask_sz1,
        imbalance5=imb5,
        mid_px=mid,
        microprice=micro,
        book_spread_bps=spread_bps,
    )


def _fit_sample_tkan() -> tuple[tkan.TemporalKANSplineForecaster, pd.DataFrame, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(123)
    n = 320
    imb1 = rng.uniform(-1.0, 1.0, size=n)
    imb5 = rng.uniform(-1.0, 1.0, size=n)
    disp = rng.normal(0.0, 1.5, size=n)
    sp = rng.uniform(5.0, 12.0, size=n)
    y = 3.5 * imb1 + 2.0 * np.tanh(2.0 * imb5) + rng.normal(0.0, 0.25, size=n)
    df = pd.DataFrame(
        {
            "imbalance1": imb1,
            "imbalance5": imb5,
            "micro_disp_bps": disp,
            "spread_bps": sp,
        }
    )
    fc = tkan.TemporalKANSplineForecaster(n_knots=7, lags=(0, 1, 4), ridge_alpha=2.0, max_pred_bps=10.0)
    X, names = fc.build_lagged_matrix(df)
    fc.fit(X, y, feature_names=names)
    return fc, df, X, y


# --------------------------------------------------------------------------- F20.1: Retargeting & Fee Tier


def test_asparams_backward_compat_and_retargeted_preset() -> None:
    base = mm.ASParams()
    assert base.hip3_growth_mode is False
    assert base.min_book_spread_bps == 0.0
    assert base.exclude_compressed_majors is False
    assert base.compressed_major_coins == ("BTC", "ETH", "SOL", "HYPE")
    assert base.effective_maker_fee_bps() == pytest.approx(1.5)
    assert base.tkan_tilt_weight == pytest.approx(1.0)
    assert base.tkan_halt_on_decay is False

    rt = mm.ASParams.retargeted_hip3_growth(base_order_usd=50.0)
    assert rt.hip3_growth_mode is True
    assert rt.min_book_spread_bps == pytest.approx(5.0)
    assert rt.exclude_compressed_majors is True
    assert rt.max_quoting_half_spread_bps == pytest.approx(8.0)
    assert rt.paper_adverse_pause_bps == pytest.approx(-5.0)
    assert rt.lead_pull_bps == pytest.approx(1.0)
    assert rt.base_order_usd == pytest.approx(50.0)
    assert rt.effective_maker_fee_bps() == pytest.approx(0.30)


def test_compute_as_quotes_retargeting_gates() -> None:
    rt = mm.ASParams.retargeted_hip3_growth()
    # Compressed BTC (1.5 bps < 5.0 bps) -> excluded
    btc_tight = _make_book("BTC", mid=90_000.0, spread_bps=1.5)
    dec_btc = mm.compute_as_quotes(
        btc_tight, ex.AssetSpec("BTC", sz_decimals=5, max_leverage=40), inventory_sz=0.0, sigma_tau_bps=8.0, params=rt
    )
    assert dec_btc.bid_px is None and dec_btc.ask_px is None
    assert dec_btc.halt_reason is not None and dec_btc.halt_reason.startswith("compressed_major_excluded:BTC:")

    # Non-major alt with compressed spread (3.0 bps < 5.0 bps) -> halted
    alt_tight = _make_book("DOGE", mid=0.35, spread_bps=3.0)
    dec_alt_tight = mm.compute_as_quotes(
        alt_tight, ex.AssetSpec("DOGE", sz_decimals=0, max_leverage=20), inventory_sz=0.0, sigma_tau_bps=8.0, params=rt
    )
    assert dec_alt_tight.bid_px is None and dec_alt_tight.ask_px is None
    assert dec_alt_tight.halt_reason is not None and dec_alt_tight.halt_reason.startswith("compressed_book_spread:")

    # HIP-3 Growth Mode / mid-liq alt with >= 5 bps spread quotes cleanly with 0.30 bps maker fee
    nvda = _make_book("xyz:NVDA", mid=140.0, spread_bps=7.0)
    dec_nvda = mm.compute_as_quotes(
        nvda,
        ex.AssetSpec("xyz:NVDA", sz_decimals=2, max_leverage=10, growth_mode=True),
        inventory_sz=0.0,
        sigma_tau_bps=6.0,
        params=rt,
    )
    assert dec_nvda.halt_reason is None
    assert dec_nvda.bid_px is not None and dec_nvda.ask_px is not None


def test_inventory_ledger_uses_effective_maker_fee_in_sim_and_ws() -> None:
    t0 = 1_796_000_000_000
    l2_df = pd.DataFrame(
        {
            "recv_ms": [t0, t0 + 1000, t0 + 2000],
            "best_bid": [100.0, 99.0, 100.0],
            "best_ask": [100.1, 99.1, 100.1],
            "mid_px": [100.05, 99.05, 100.05],
            "bid_sz1": [10.0, 10.0, 10.0],
            "ask_sz1": [10.0, 10.0, 10.0],
            "imbalance5": [0.0, 0.0, 0.0],
        }
    )
    spec = ex.AssetSpec("PENDLE", sz_decimals=2, max_leverage=10, growth_mode=True)
    gm_params = mm.ASParams(hip3_growth_mode=True, base_order_usd=40.0, max_inventory_usd=120.0)
    summ_sim, fills_sim, _ = mm.simulate_avellaneda_stoikov_on_l2(l2_df, spec, params=gm_params)
    assert summ_sim.fills_count >= 1
    expected_fee = -round(float(fills_sim["notional_usd"].sum()) * 0.30 * 1e-4, 4)
    assert summ_sim.fees_usd == pytest.approx(expected_fee, abs=1e-4)

    # WS multi-coin session also charges 0.30 bps in Growth Mode
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        if body.get("type") == "meta":
            return httpx.Response(200, json={"universe": [{"name": "PENDLE", "szDecimals": 2, "maxLeverage": 10, "growthMode": "enabled"}]})
        if body.get("type") == "metaAndAssetCtxs":
            return httpx.Response(200, json=[{"universe": [{"name": "PENDLE"}]}, [{"funding": "0.0"}]])
        return httpx.Response(404)

    ws_msgs = [
        {"channel": "l2Book", "data": {"coin": "PENDLE", "time": t0, "levels": [[{"px": "100.0", "sz": "10"}], [{"px": "100.1", "sz": "10"}]]}},
        {"channel": "trades", "data": [{"coin": "PENDLE", "side": "A", "px": "98.0", "sz": "1.0", "time": t0 + 100}]},
    ]
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        res_ws = asyncio.run(
            mm.run_multi_coin_mm_ws_session(
                ["PENDLE"],
                ex.DryRunAdapter(),
                execute_live=False,
                params=gm_params,
                client=client,
                ws_messages=ws_msgs,
            )
        )
    s_ws = res_ws["summaries"]["PENDLE"]
    assert s_ws.fills_count >= 1
    assert s_ws.fees_usd == pytest.approx(-s_ws.volume_usd * 0.30 * 1e-4, abs=1e-4)


def test_discover_mm_target_coins_live_and_fallback() -> None:
    # Offline / client=None -> deterministic fallback
    fb = mm.discover_mm_target_coins(None, max_coins=4)
    assert fb == mm.DEFAULT_MM_RETARGET_COINS[:4]
    assert not any(c in {"BTC", "ETH", "SOL", "HYPE"} for c in fb)

    # Live mocked discovery excludes BTC/ETH/SOL/HYPE and compressed <5 bps alts
    fake_markets = [
        Hip3BuilderMarket("xyz", "TradeXYZ", "xyz:NVDA", "NVDA", 140.0, 140.0, 0.0, 0.0, 0.0, 5_000_000.0, 1_000_000.0, False, 20, growth_mode=True),
        Hip3BuilderMarket("xyz", "TradeXYZ", "xyz:STD", "STD", 50.0, 50.0, 0.0, 0.0, 0.0, 9_000_000.0, 1_000_000.0, False, 20, growth_mode=False),
        Hip3BuilderMarket("xyz", "TradeXYZ", "xyz:BTC", "BTC", 90_000.0, 90_000.0, 0.0, 0.0, 0.0, 9_000_000.0, 1_000_000.0, False, 20, growth_mode=True),
    ]
    fake_quotes = {
        "BTC": DexMarketQuote("hyperliquid", "BTC", "BTC", 90_000.0, 0.0, 0.0, 1e9, 1e9, 0.8),
        "ETH": DexMarketQuote("hyperliquid", "ETH", "ETH", 3_000.0, 0.0, 0.0, 5e8, 5e8, 6.0),
        "TIGHTALT": DexMarketQuote("hyperliquid", "TIGHTALT", "TIGHTALT", 2.0, 0.0, 0.0, 2e6, 1e6, 3.0),
        "PENDLE": DexMarketQuote("hyperliquid", "PENDLE", "PENDLE", 5.0, 0.0, 0.0, 3e6, 1e6, 7.5),
    }
    with httpx.Client() as client, patch("hl_quant.hl_hip3_builder_arb.fetch_hip3_builders_and_markets", return_value=(1, fake_markets)), patch(
        "hl_quant.cross_dex_scanner.fetch_hyperliquid_quotes", return_value=fake_quotes
    ), patch(
        "hl_quant.hl_mm_avellaneda_stoikov._fetch_l2_bbo_spread_bps",
        side_effect=lambda _c, coin, **_kw: {"TIGHTALT": 3.0, "PENDLE": 7.5}.get(coin),
    ):
        found = mm.discover_mm_target_coins(client, min_book_spread_bps=5.0, max_coins=6)
    assert "xyz:NVDA" in found
    assert "PENDLE" in found
    assert "xyz:STD" not in found
    assert "xyz:BTC" not in found
    assert "BTC" not in found and "ETH" not in found and "TIGHTALT" not in found


def test_cli_and_scheduler_retargeted_defaults(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, object] = {}

    def _fake_tick(data_root: Path, **kwargs: object) -> dict[str, object]:
        captured["coins"] = kwargs.get("coins")
        captured["params"] = kwargs.get("params")
        return {"equity_usd": 10_000.0, "summaries": {}}

    monkeypatch.delenv("HL_MM_COINS", raising=False)
    monkeypatch.delenv("HL_MM_HIP3_GROWTH_MODE", raising=False)
    monkeypatch.delenv("HL_MM_MIN_BOOK_SPREAD_BPS", raising=False)
    monkeypatch.delenv("HL_MM_EXCLUDE_COMPRESSED_MAJORS", raising=False)

    runner = CliRunner()
    with (
        patch.object(mm_paper_tick_app, "_fetch_hip3_markets_safe", return_value=[]),
        patch.object(paper_cli.mm, "discover_mm_target_coins", return_value=("xyz:NVDA", "PENDLE")),
        patch.object(mm_paper_tick_app, "fetch_cex_bbo_mids", return_value={}),
        patch.object(mm_paper_tick_app, "fetch_hip3_lead_reference_mids", return_value={}),
        patch.object(mm_paper_tick_app, "fetch_mm_funding_apr_by_coin", return_value={}),
        patch.object(mm_paper_tick_app, "warm_up_tkan_micro_burst", return_value=0),
        patch.object(paper_cli.mm, "fetch_deribit_btc_dvol", return_value=(None, None)),
        patch.object(paper_cli.time, "sleep", return_value=None),
        patch.object(paper_cli.mm, "run_mm_paper_queue_tick", side_effect=_fake_tick),
    ):
        res_auto = runner.invoke(paper_cli.app, ["--data-root", str(tmp_path)])
    assert res_auto.exit_code == 0, res_auto.output
    assert captured["coins"] == ("xyz:NVDA", "PENDLE")
    p_auto = captured["params"]
    assert isinstance(p_auto, mm.ASParams)
    assert p_auto.hip3_growth_mode is True
    assert p_auto.min_book_spread_bps == pytest.approx(2.5)
    assert p_auto.exclude_compressed_majors is True

    # Opt-out via --no-hip3-growth-mode & explicit --coins
    with (
        patch.object(mm_paper_tick_app, "_fetch_hip3_markets_safe", return_value=[]),
        patch.object(mm_paper_tick_app, "fetch_cex_bbo_mids", return_value={}),
        patch.object(mm_paper_tick_app, "fetch_hip3_lead_reference_mids", return_value={}),
        patch.object(mm_paper_tick_app, "fetch_mm_funding_apr_by_coin", return_value={}),
        patch.object(mm_paper_tick_app, "warm_up_tkan_micro_burst", return_value=0),
        patch.object(paper_cli.mm, "fetch_deribit_btc_dvol", return_value=(None, None)),
        patch.object(paper_cli.time, "sleep", return_value=None),
        patch.object(paper_cli.mm, "run_mm_paper_queue_tick", side_effect=_fake_tick),
    ):
        res_explicit = runner.invoke(
            paper_cli.app, ["--data-root", str(tmp_path), "--coins", "ETH", "--no-hip3-growth-mode", "--min-book-spread-bps", "0"]
        )
    assert res_explicit.exit_code == 0, res_explicit.output
    p_exp = captured["params"]
    assert isinstance(p_exp, mm.ASParams)
    assert p_exp.hip3_growth_mode is False
    assert p_exp.min_book_spread_bps == 0.0
    assert p_exp.exclude_compressed_majors is False

    # Scheduler commands
    monkeypatch.delenv("HL_ENABLE_TESTNET_EXECUTION", raising=False)
    jobs = {j.name: j for j in sched.build_job_specs()}
    mm_q_cmd = jobs["mm_paper_queue"].build_command(Path("/repo"), tmp_path, False)
    assert "--hip3-growth-mode" in mm_q_cmd
    enabled_exec, _ = jobs["testnet_executor"].is_enabled()
    assert enabled_exec is False

    # Calibration CLI & Testnet CLI defaults
    cal_src = Path(cal_cli.__file__).read_text(encoding="utf-8")
    assert 'typer.Option(\n        "AUTO"' in cal_src or '"AUTO"' in cal_src
    res_bench = runner.invoke(testnet_cli.app, ["--benchmark-latency"])
    assert res_bench.exit_code == 0
    p50_limit_us = 50.0 if os.environ.get("CI") else 20.0
    assert json.loads(res_bench.output)["p50_us"] < p50_limit_us


# --------------------------------------------------------------------------- F20.2: T-KAN Wiring & Latency


def test_tkan_serialization_parity_online_engine_and_latency(tmp_path: Path) -> None:
    fc, df, X, y = _fit_sample_tkan()
    batch_preds = fc.predict_batch(X)
    max_diff = max(abs(float(batch_preds[i]) - fc.predict_one(X[i])) for i in range(len(X)))
    assert max_diff < 1e-9

    # JSON round-trip preserves exact predictions
    fc_rt = tkan.TemporalKANSplineForecaster.from_dict(json.loads(json.dumps(fc.to_dict())))
    assert fc_rt.is_fitted
    assert fc_rt.predict_one(X[100]) == pytest.approx(fc.predict_one(X[100]), abs=1e-12)

    # RollingAlphaDecayMonitor O(1) incremental IC matches numpy corrcoef & roundtrips
    mon = tkan.RollingAlphaDecayMonitor(window_size=40, min_samples=15, full_ic_threshold=0.08, zero_ic_threshold=0.0)
    for i in range(45):
        mon.update(float(batch_preds[i]), float(y[i]))
    snap = mon.snapshot()
    pairs_arr = np.asarray(mon._pairs, dtype=np.float64)
    expected_ic = float(np.corrcoef(pairs_arr[:, 0], pairs_arr[:, 1])[0, 1])
    assert snap.rolling_ic == pytest.approx(round(expected_ic, 4), abs=1e-4)
    assert snap.confidence_scale == pytest.approx(1.0)
    assert snap.decayed is False

    mon_rt = tkan.RollingAlphaDecayMonitor.from_dict(json.loads(json.dumps(mon.to_dict())))
    assert mon_rt.snapshot().rolling_ic == pytest.approx(snap.rolling_ic, abs=1e-4)

    # OnlineTKANEngine matures +5s outcomes and zeroes tilt upon alpha decay
    eng = tkan.OnlineTKANEngine(
        fc_rt,
        tkan.RollingAlphaDecayMonitor(window_size=30, min_samples=10, full_ic_threshold=0.10, zero_ic_threshold=0.0),
        horizon_ms=5_000,
    )
    t0 = 1_796_000_000_000
    for i in range(25):
        ts = t0 + i * 5_000
        # Feed bid_sz1 > ask_sz1 (positive tilt) while price drops (anti-correlated realized outcome)
        mid = 100.0 - i * 0.15
        bk = _make_book("PENDLE", mid=mid, spread_bps=8.0, imb5=0.8, bid_sz1=50.0, ask_sz1=5.0)
        tilt, d_snap = eng.on_tick(bk, ts_ms=ts, mid_px=mid)
    assert d_snap.samples >= 10
    assert d_snap.decayed is True
    assert tilt == 0.0

    # Latency gates (< 20 us p50 locally; 50 us ceiling on noisy shared CI runners)
    bench_base = mm.benchmark_tick_to_quote_latency(iterations=1_500)
    bench_tkan = mm.benchmark_tkan_tick_to_quote_latency(iterations=1_500)
    p50_limit_us = 50.0 if os.environ.get("CI") else 20.0
    assert bench_base["p50_us"] < p50_limit_us
    assert bench_tkan["p50_us"] < p50_limit_us


def test_tkan_wired_into_as_quotes_paper_queue_and_l2_sim(tmp_path: Path) -> None:
    fc, _, _, _ = _fit_sample_tkan()
    spec = ex.AssetSpec("PENDLE", sz_decimals=2, max_leverage=10, growth_mode=True)
    bk = _make_book("PENDLE", mid=5.0, spread_bps=8.0, imb5=0.5, bid_sz1=200.0, ask_sz1=50.0)

    # tkan_tilt_weight scales fair price shift & tkan_halt_on_decay halts when decayed=True
    q1 = mm.compute_as_quotes(bk, spec, inventory_sz=0.0, sigma_tau_bps=8.0, params=mm.ASParams(tkan_tilt_weight=1.0), tkan_tilt_bps=3.0)
    q2 = mm.compute_as_quotes(bk, spec, inventory_sz=0.0, sigma_tau_bps=8.0, params=mm.ASParams(tkan_tilt_weight=2.0), tkan_tilt_bps=3.0)
    assert q2.fair_px > q1.fair_px

    q_halt = mm.compute_as_quotes(
        bk,
        spec,
        inventory_sz=0.0,
        sigma_tau_bps=8.0,
        params=mm.ASParams(tkan_halt_on_decay=True),
        tkan_tilt_bps=3.0,
        tkan_decayed=True,
    )
    assert q_halt.halt_reason == "tkan_alpha_decayed"
    assert q_halt.bid_px is None and q_halt.ask_px is None

    # run_mm_paper_queue_tick loads tkan_models.json, preserves markouts/PnL fields, and appends T-KAN fields
    cal_dir = tmp_path / "hl_mm_calibration"
    cal_dir.mkdir(parents=True, exist_ok=True)
    (cal_dir / "tkan_models.json").write_text(json.dumps({"PENDLE": fc.to_dict()}), encoding="utf-8")

    snaps1 = {"PENDLE": ([(4.998, 200.0)], [(5.002, 50.0)])}
    snaps2 = {"PENDLE": ([(5.005, 200.0)], [(5.009, 50.0)])}
    t0 = 1_796_000_000_000
    r1 = mm.run_mm_paper_queue_tick(tmp_path, coins=("PENDLE",), snapshots=snaps1, params=mm.ASParams.retargeted_hip3_growth(), now_ms=t0)
    r2 = mm.run_mm_paper_queue_tick(tmp_path, coins=("PENDLE",), snapshots=snaps2, params=mm.ASParams.retargeted_hip3_growth(), now_ms=t0 + 15_000)
    s2 = r2["summaries"]["PENDLE"]
    assert "tkan_tilt_bps" in s2
    assert "tkan_alpha_ic" in s2
    assert "tkan_confidence_scale" in s2
    assert "tkan_decayed" in s2
    assert s2["tkan_tilt_bps"] == 0.0
    assert s2["tkan_confidence_scale"] == 0.0
    assert r1["summaries"]["PENDLE"]["vw_markout_5s_bps"] is not None
    assert "cum_spread_capture_usd" in s2

    # simulate_avellaneda_stoikov_on_l2 accepts tkan_forecaster without breaking
    l2_df = pd.DataFrame(
        {
            "recv_ms": [t0 + i * 1000 for i in range(15)],
            "best_bid": [5.0 - 0.002 + i * 0.0005 for i in range(15)],
            "best_ask": [5.0 + 0.002 + i * 0.0005 for i in range(15)],
            "bid_sz1": [100.0] * 15,
            "ask_sz1": [50.0] * 15,
            "imbalance5": [0.3] * 15,
        }
    )
    summ_tkan, _, _ = mm.simulate_avellaneda_stoikov_on_l2(l2_df, spec, tkan_forecaster=fc)
    assert summ_tkan.ticks_observed == 15


# --------------------------------------------------------------------------- F20.3: Passive Execution Layer


def test_passive_execution_layer_formats_alo_bounds_urgency_and_tkan() -> None:
    fc, _, X, _ = _fit_sample_tkan()
    spec_btc = ex.AssetSpec("BTC", sz_decimals=5, max_leverage=40)

    # 1. Tight major BTC via (bids_desc, asks_asc) tuple executes passively (bypasses retargeting major exclusion!)
    l2_btc = ([(89_995.0, 2.0), (89_990.0, 5.0)], [(90_005.0, 2.0), (90_010.0, 5.0)])
    q_buy = mm.compute_passive_execution_quote(
        "BTC",
        "long",
        l2_book=l2_btc,
        spec=spec_btc,
        notional_usd=1_800.0,
        urgency=0.2,
    )
    assert q_buy.side == "buy"
    assert q_buy.tif == "Alo"
    assert q_buy.halt_reason is None
    assert q_buy.used_fallback is False
    assert q_buy.post_only_safe is True
    assert q_buy.limit_px < 90_005.0
    assert q_buy.sz > 0.0

    # Higher urgency moves limit price closer to BBO touch and raises fill_prob_est
    q_buy_urgent = mm.compute_passive_execution_quote(
        "BTC",
        "buy",
        l2_book=l2_btc,
        spec=spec_btc,
        notional_usd=1_800.0,
        urgency=1.0,
    )
    assert q_buy_urgent.limit_px >= q_buy.limit_px
    assert q_buy_urgent.limit_px < 90_005.0
    assert q_buy_urgent.fill_prob_est >= q_buy.fill_prob_est

    # 2. BBO-only format + locked book strict ALO non-crossing
    q_locked_sell = mm.compute_passive_execution_quote(
        "ETH",
        "short",
        best_bid=2500.0,
        best_ask=2500.0,
        sz_decimals=4,
        notional_usd=1_000.0,
        growth_mode=True,
    )
    assert q_locked_sell.side == "sell"
    assert q_locked_sell.used_fallback is True
    assert q_locked_sell.fallback_reason == "bbo_only_no_l2_depth"
    assert q_locked_sell.post_only_safe is True
    assert q_locked_sell.limit_px > 2500.0
    assert q_locked_sell.maker_fee_bps == pytest.approx(0.30)

    # 3. mid_px fallback + T-KAN + decay gate + non-negative effective_cost_bps
    decayed_mon = tkan.RollingAlphaDecayMonitor(window_size=15, min_samples=10, full_ic_threshold=0.10, zero_ic_threshold=0.0)
    for i in range(12):
        decayed_mon.update(float(i + 1), -float(i + 1))

    q_fb_active = mm.compute_passive_execution_quote(
        "PENDLE",
        "buy",
        mid_px=5.0,
        notional_usd=500.0,
        tkan_forecaster=fc,
        tkan_feature_row=X[10],
        maker_fee_bps=4.0,
    )
    q_fb_decayed = mm.compute_passive_execution_quote(
        "PENDLE",
        "buy",
        mid_px=5.0,
        notional_usd=500.0,
        tkan_forecaster=fc,
        alpha_decay_monitor=decayed_mon,
        tkan_feature_row=X[10],
        maker_fee_bps=4.0,
    )
    assert q_fb_active.used_fallback is True
    assert q_fb_active.fallback_reason == "mid_px_fallback_no_l2"
    assert q_fb_active.post_only_safe is True
    assert q_fb_active.effective_cost_bps >= 0.0
    assert q_fb_decayed.tkan_tilt_bps == 0.0
    assert q_fb_active.expected_net_edge_bps == pytest.approx(
        q_fb_active.expected_spread_capture_bps - q_fb_active.maker_fee_bps, abs=1e-4
    )
    d = q_fb_active.to_dict()
    assert d["tif"] == "Alo"
    assert d["coin"] == "PENDLE"


def test_tkan_predict_one_handles_nan_and_inf_without_crashing() -> None:
    fc, _, X, _ = _fit_sample_tkan()
    d_tot = X.shape[1]

    # All-NaN and partial-NaN rows (list and ndarray) must return finite 0.0 without ValueError
    assert fc.predict_one([float("nan")] * d_tot) == 0.0
    partial_nan = list(X[0])
    partial_nan[2] = float("nan")
    assert fc.predict_one(partial_nan) == 0.0
    assert fc.predict_one(np.full(d_tot, np.nan, dtype=np.float64)) == 0.0

    # +/- Inf rows remain finite and match predict_batch saturation
    pos_inf = [float("inf")] * d_tot
    neg_inf = [float("-inf")] * d_tot
    assert math.isfinite(fc.predict_one(pos_inf))
    assert math.isfinite(fc.predict_one(neg_inf))
    assert fc.predict_one(pos_inf) == pytest.approx(float(fc.predict_batch(np.array([pos_inf]))[0]), abs=1e-9)
    assert fc.predict_one(neg_inf) == pytest.approx(float(fc.predict_batch(np.array([neg_inf]))[0]), abs=1e-9)

    # Wiring NaN feature row into compute_passive_execution_quote stays finite & JSON-safe
    q = mm.compute_passive_execution_quote(
        "PENDLE",
        "buy",
        best_bid=5.0,
        best_ask=5.01,
        notional_usd=100.0,
        tkan_forecaster=fc,
        tkan_feature_row=[float("nan")] * d_tot,
    )
    assert q.tkan_tilt_bps == 0.0
    assert q.post_only_safe is True
    json.dumps(q.to_dict(), allow_nan=False)


def test_passive_execution_quote_validates_books_sanitizes_l2_and_handles_one_tick_sell() -> None:
    # 1. Invalid / NaN / inverted / non-positive L2BookSnapshot raises ValueError
    bad_books = [
        mm.L2BookSnapshot("ETH", 1, float("nan"), 100.0, 1.0, 1.0, 0.0, 100.0, 100.0, 0.0),
        mm.L2BookSnapshot("ETH", 1, 105.0, 100.0, 1.0, 1.0, 0.0, 102.5, 102.5, 0.0),
        mm.L2BookSnapshot("ETH", 1, 0.0, 100.0, 1.0, 1.0, 0.0, 50.0, 50.0, 0.0),
        mm.L2BookSnapshot("ETH", 1, 100.0, 101.0, 1.0, 1.0, 0.0, 100.5, float("nan"), 10.0),
    ]
    for bad in bad_books:
        with pytest.raises(ValueError, match="Invalid L2BookSnapshot"):
            mm.compute_passive_execution_quote("ETH", "buy", book=bad)
        with pytest.raises(ValueError, match="Invalid L2BookSnapshot"):
            mm.compute_passive_execution_quote("ETH", "buy", l2_book=bad)

    # 2. Inf/NaN level sizes in l2_book tuple sanitize cleanly without leaking NaN into microprice
    q_inf_sz = mm.compute_passive_execution_quote(
        "ETH",
        "buy",
        l2_book=([(100.0, float("inf")), (99.5, float("nan"))], [(101.0, 1.0)]),
        sz_decimals=4,
        notional_usd=200.0,
    )
    assert q_inf_sz.post_only_safe is True
    assert q_inf_sz.limit_px < 101.0
    json.dumps(q_inf_sz.to_dict(), allow_nan=False)

    # 3. Non-finite numeric parameters raise ValueError rather than leaking Inf/NaN
    for bad_kwargs in [
        {"notional_usd": float("inf")},
        {"notional_usd": float("nan")},
        {"sz": float("inf")},
        {"maker_fee_bps": float("nan")},
        {"sigma_tau_bps": float("nan")},
        {"horizon_sec": float("inf")},
        {"arrival_a_per_sec": float("inf")},
        {"inventory_sz": float("nan")},
        {"urgency": float("nan")},
    ]:
        with pytest.raises(ValueError):
            mm.compute_passive_execution_quote("ETH", "buy", best_bid=100.0, best_ask=101.0, **bad_kwargs)

    # 4. 1-tick floor sell quoting succeeds cleanly in both compute_as_quotes and compute_passive_execution_quote
    for px, sz_dec in [(0.01, 4), (1.0, 6)]:
        q_sell = mm.compute_passive_execution_quote(
            "MICRO",
            "sell",
            best_bid=px,
            best_ask=px,
            sz_decimals=sz_dec,
            notional_usd=50.0,
        )
        assert q_sell.side == "sell"
        assert q_sell.post_only_safe is True
        assert q_sell.limit_px > px
        json.dumps(q_sell.to_dict(), allow_nan=False)

        dec = mm.compute_as_quotes(
            _make_book("MICRO", mid=px, spread_bps=0.0),
            ex.AssetSpec("MICRO", sz_decimals=sz_dec, max_leverage=10),
            inventory_sz=0.0,
            sigma_tau_bps=8.0,
        )
        assert dec.bid_px is None
        assert dec.ask_px is not None and dec.ask_px > px


def test_alpha_decay_monitor_resyncs_after_outlier_eviction() -> None:
    # Single extreme outlier eviction (centered small-variance stream)
    mon_inc = tkan.RollingAlphaDecayMonitor(window_size=50, min_samples=10)
    mon_exact = tkan.RollingAlphaDecayMonitor(window_size=50, min_samples=10)
    mon_inc.update(1e9, 1e9)
    for k in range(55):
        p = 0.1 * ((k % 5) - 2)
        r = -0.2 * p + 0.05 * ((k % 3) - 1)
        s_inc = mon_inc.update(p, r)
        if k >= 5:
            s_ex = mon_exact.update(p, r)
    assert abs(s_inc.rolling_ic - s_ex.rolling_ic) <= 1e-6
    assert s_inc.decayed == s_ex.decayed

    # Multi-outlier eviction into shifted high-mean low-variance stream
    mon_inc2 = tkan.RollingAlphaDecayMonitor(window_size=50, min_samples=10)
    mon_exact2 = tkan.RollingAlphaDecayMonitor(window_size=50, min_samples=10)
    mon_inc2.update(1e9, 1e9)
    mon_inc2.update(-1e9, -1e9)
    mon_inc2.update(1e6, 1e6)
    for k in range(60):
        p = 1.0 + 0.01 * ((k % 5) - 2)
        r = 0.5 * (p - 1.0) + 0.002 * ((k % 3) - 1)
        s_inc2 = mon_inc2.update(p, r)
        if k >= 10:
            s_ex2 = mon_exact2.update(p, r)
    assert abs(s_inc2.rolling_ic - s_ex2.rolling_ic) <= 1e-6


def test_fit_coin_tkan_model_filters_nan_timestamps() -> None:
    n = 60
    t0 = 1_796_000_000_000
    ts = [float(t0 + i * 500) for i in range(n)]
    ts[5] = float("nan")
    ts[20] = float("inf")
    df = pd.DataFrame(
        {
            "book_time_ms": ts,
            "best_bid": [100.0 + 0.01 * (i % 5) for i in range(n)],
            "best_ask": [100.05 + 0.01 * (i % 5) for i in range(n)],
            "bid_sz1": [10.0 + (i % 4) for i in range(n)],
            "ask_sz1": [10.0 - (i % 3) for i in range(n)],
            "imbalance5": [0.1 * ((i % 5) - 2) for i in range(n)],
        }
    )
    model_dict = cal_cli._fit_coin_tkan_model(df)
    assert model_dict is not None
    assert model_dict["fitted"] is True
    assert model_dict["fit_meta"]["n_samples"] >= 20

    # If fewer than 30 finite timestamps remain, returns None cleanly instead of IntCastingNaNError
    df_mostly_nan = df.iloc[:35].copy()
    df_mostly_nan.loc[:10, "book_time_ms"] = float("nan")
    assert cal_cli._fit_coin_tkan_model(df_mostly_nan) is None


def test_passive_execution_quote_validates_as_params_and_handles_one_tick_buy_floor() -> None:
    # 1. Invalid ASParams fields raise clean input-validation ValueError (never "invalid price nan")
    bad_params = [
        mm.ASParams(kappa=float("nan")),
        mm.ASParams(kappa=float("inf")),
        mm.ASParams(kappa=0.0),
        mm.ASParams(gamma=float("nan")),
        mm.ASParams(gamma=-0.05),
        mm.ASParams(min_half_spread_bps=float("nan")),
        mm.ASParams(max_half_spread_bps=float("inf")),
        mm.ASParams(min_edge_bps=float("nan")),
        mm.ASParams(max_lead_shift_bps=float("nan")),
        mm.ASParams(tkan_tilt_weight=float("nan")),
    ]
    for p in bad_params:
        with pytest.raises(ValueError) as exc_info:
            mm.compute_passive_execution_quote("ETH", "buy", best_bid=100.0, best_ask=101.0, params=p)
        assert "invalid price" not in str(exc_info.value).lower()

    # 2. Tight 1-tick-floor buy quotes clamp safely to best_bid with post_only_safe=True
    for bb, ba, dec in [(0.01, 0.010001, 4), (1.0, 1.0001, 6)]:
        q = mm.compute_passive_execution_quote(
            "TINY",
            "buy",
            best_bid=bb,
            best_ask=ba,
            sz_decimals=dec,
            urgency=0.0,
            notional_usd=50.0,
        )
        assert q.limit_px == pytest.approx(bb)
        assert q.post_only_safe is True
        assert q.halt_reason is None
        json.dumps(q.to_dict(), allow_nan=False)

    # 3. Locked 1-tick-floor buy has no positive post-only tick < best_ask -> graceful non-crashing halt
    for px, dec, urg in [(0.01, 4, 1.0), (1.0, 6, 0.0)]:
        q_locked = mm.compute_passive_execution_quote(
            "TINY",
            "buy",
            best_bid=px,
            best_ask=px,
            sz_decimals=dec,
            urgency=urg,
            notional_usd=50.0,
        )
        assert q_locked.limit_px == pytest.approx(px)
        assert q_locked.post_only_safe is False
        assert q_locked.halt_reason == "one_tick_floor_no_post_only_buy"
        json.dumps(q_locked.to_dict(), allow_nan=False)

    # 4. Locked book above 1-tick floor still steps back 1 tick cleanly with post_only_safe=True
    q_step = mm.compute_passive_execution_quote(
        "TINY",
        "buy",
        best_bid=0.02,
        best_ask=0.02,
        sz_decimals=4,
        urgency=1.0,
        notional_usd=50.0,
    )
    assert q_step.limit_px == pytest.approx(0.01)
    assert q_step.post_only_safe is True
    assert q_step.halt_reason is None


def test_fit_coin_tkan_model_handles_inf_sizes_and_insufficient_finite_rows() -> None:
    import warnings

    n = 32
    df_32 = pd.DataFrame(
        {
            "book_time_ms": [1_700_000_000_000.0 + i * 1_000.0 for i in range(n)],
            "best_bid": [100.0 + 0.01 * (i % 5) for i in range(n)],
            "best_ask": [100.1 + 0.01 * (i % 5) for i in range(n)],
            "bid_sz1": [float("inf") if i % 3 == 0 else 2.0 for i in range(n)],
            "ask_sz1": [2.0] * n,
            "imbalance5": [0.0] * n,
        }
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        assert cal_cli._fit_coin_tkan_model(df_32) is None

    # Larger capture with isolated inf values still fits cleanly without RuntimeWarning
    n_big = 64
    df_big = pd.DataFrame(
        {
            "book_time_ms": [1_700_000_000_000.0 + i * 500.0 for i in range(n_big)],
            "best_bid": [100.0 + 0.01 * (i % 5) for i in range(n_big)],
            "best_ask": [100.08 + 0.01 * (i % 5) for i in range(n_big)],
            "bid_sz1": [float("inf") if i == 10 else 5.0 + (i % 3) for i in range(n_big)],
            "ask_sz1": [float("-inf") if i == 25 else 5.0 + ((i + 1) % 3) for i in range(n_big)],
            "imbalance5": [float("inf") if i == 15 else 0.1 * ((i % 5) - 2) for i in range(n_big)],
        }
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        fitted = cal_cli._fit_coin_tkan_model(df_big)
    assert fitted is not None
    assert fitted["fitted"] is True
    json.dumps(fitted, allow_nan=False)


def test_online_tkan_engine_ignores_non_finite_mid_px_and_stays_json_safe() -> None:
    fc, _, _, _ = _fit_sample_tkan()
    eng = tkan.OnlineTKANEngine(
        forecaster=fc,
        monitor=tkan.RollingAlphaDecayMonitor(window_size=50, min_samples=10),
        horizon_ms=5_000,
    )
    t0 = 1_700_000_000_000
    eng.on_tick(mm.L2BookSnapshot("ETH", t0, 100.0, 100.1, 1.0, 1.0, 0.0, 100.05, 100.05, 10.0))
    for i, bad_mid in enumerate([float("inf"), float("-inf"), float("nan"), 0.0], start=1):
        tilt, _ = eng.on_tick(
            mm.L2BookSnapshot("ETH", t0 + i * 5_000, 100.0, 100.1, 1.0, 1.0, 0.0, bad_mid, 100.05, 10.0)
        )
        assert math.isfinite(tilt)
        payload = json.dumps(eng.to_dict(), allow_nan=False)
        parsed = json.loads(payload)
        assert all(math.isfinite(item[1]) and item[1] > 0.0 for item in parsed["pending"])

    # load_state_dict also filters out corrupted non-finite / non-positive pending entries
    eng2 = tkan.OnlineTKANEngine(forecaster=fc)
    eng2.load_state_dict(
        {
            "lag_buf": [[float("nan"), 0.1, float("inf"), 5.0]],
            "pending": [[t0, float("inf"), 1.0], [t0 + 1000, 0.0, 1.0], [t0 + 2000, 100.0, 0.5]],
            "monitor": eng.monitor.to_dict(),
        }
    )
    d2 = json.loads(json.dumps(eng2.to_dict(), allow_nan=False))
    assert d2["pending"] == [[t0 + 2000, 100.0, 0.5]]
    assert d2["lag_buf"] == [[0.0, 0.1, 0.0, 5.0]]


def test_passive_execution_quote_halts_on_tkan_alpha_decay_and_locked_book_no_spec() -> None:
    mon = tkan.RollingAlphaDecayMonitor(window_size=10, min_samples=10)
    for i in range(12):
        mon.update(float(i + 1), -float(i + 1))

    for side in ("buy", "sell"):
        q_decay = mm.compute_passive_execution_quote(
            "ETH",
            side,
            l2_book=([(2499.5, 10.0)], [(2500.5, 10.0)]),
            alpha_decay_monitor=mon,
            params=mm.ASParams(tkan_halt_on_decay=True),
            notional_usd=5_000.0,
        )
        assert q_decay.halt_reason == "tkan_alpha_decayed"
        assert q_decay.post_only_safe is False
        assert q_decay.sz == 0.0
        assert q_decay.notional_usd == 0.0
        assert math.isfinite(q_decay.limit_px) and q_decay.limit_px > 0.0

    # Locked book with spec=None / sz_decimals=None cannot compute safe HL tick -> must reject cleanly
    for side in ("buy", "sell"):
        q_locked_no_spec = mm.compute_passive_execution_quote(
            "ETH",
            side,
            l2_book=([(100.0, 10.0)], [(100.0, 10.0)]),
            urgency=1.0,
            notional_usd=1_000.0,
        )
        assert q_locked_no_spec.halt_reason == "locked_book_no_spec"
        assert q_locked_no_spec.post_only_safe is False
        assert q_locked_no_spec.sz == 0.0
        assert q_locked_no_spec.notional_usd == 0.0
        assert math.isfinite(q_locked_no_spec.limit_px) and q_locked_no_spec.limit_px > 0.0

    # Locked book WITH explicit spec above 1-tick floor still steps back 1 HL tick cleanly
    spec_eth = mm.AssetSpec("ETH", sz_decimals=3, max_leverage=25)
    q_locked_buy = mm.compute_passive_execution_quote(
        "ETH",
        "buy",
        l2_book=([(2500.0, 5.0)], [(2500.0, 5.0)]),
        spec=spec_eth,
        urgency=1.0,
        notional_usd=1_000.0,
    )
    assert q_locked_buy.halt_reason is None
    assert q_locked_buy.post_only_safe is True
    assert q_locked_buy.limit_px < 2500.0
    assert q_locked_buy.sz > 0.0


def test_passive_execution_quote_fails_closed_on_crossed_book_no_mid_fallback() -> None:
    spec_eth = mm.AssetSpec("ETH", sz_decimals=1, max_leverage=25)
    for sp_arg in (None, spec_eth):
        for side in ("buy", "sell"):
            for mid_arg in (None, 2500.5):
                q_l2 = mm.compute_passive_execution_quote(
                    "ETH",
                    side,
                    l2_book=([(2501.0, 100.0)], [(2500.0, 100.0)]),
                    mid_px=mid_arg,
                    spec=sp_arg,
                    urgency=1.0,
                    notional_usd=5_000.0,
                )
                assert q_l2.halt_reason == "crossed_book"
                assert q_l2.post_only_safe is False
                assert q_l2.sz == 0.0
                assert q_l2.notional_usd == 0.0
                assert q_l2.used_l2_fallback is False
                assert q_l2.used_fallback is False
                assert q_l2.fallback_reason is None
                assert math.isfinite(q_l2.limit_px) and q_l2.limit_px > 0.0

                q_bbo = mm.compute_passive_execution_quote(
                    "ETH",
                    side,
                    best_bid=2501.0,
                    best_ask=2500.0,
                    mid_px=mid_arg,
                    spec=sp_arg,
                    urgency=1.0,
                    notional_usd=5_000.0,
                )
                assert q_bbo.halt_reason == "crossed_book"
                assert q_bbo.post_only_safe is False
                assert q_bbo.sz == 0.0
                assert q_bbo.notional_usd == 0.0
                assert q_bbo.used_l2_fallback is False
                assert q_bbo.used_fallback is False
                assert q_bbo.fallback_reason is None
                assert math.isfinite(q_bbo.limit_px) and q_bbo.limit_px > 0.0

    # Genuinely absent/empty/zero L2 + BBO still uses mid_px_fallback_no_l2 cleanly
    for kwargs in (
        {"l2_book": None, "best_bid": None, "best_ask": None},
        {"l2_book": ([], []), "best_bid": None, "best_ask": None},
        {"l2_book": None, "best_bid": 0.0, "best_ask": 0.0},
    ):
        q_fb = mm.compute_passive_execution_quote(
            "ETH",
            "sell",
            mid_px=2500.5,
            notional_usd=5_000.0,
            **kwargs,
        )
        assert q_fb.halt_reason is None
        assert q_fb.post_only_safe is True
        assert q_fb.used_l2_fallback is True
        assert q_fb.fallback_reason == "mid_px_fallback_no_l2"
        assert q_fb.sz > 0.0


def test_passive_execution_quote_fails_closed_on_invalid_or_partial_tob_no_mid_fallback() -> None:
    spec_eth = mm.AssetSpec("ETH", sz_decimals=1, max_leverage=25)
    invalid_l2_books = [
        ([(float("nan"), 100.0)], [(2500.0, 100.0)]),
        ([(2500.0, 100.0)], [(float("nan"), 100.0)]),
        ([(float("inf"), 100.0)], [(2500.0, 100.0)]),
        ([(2500.0, 100.0)], [(float("-inf"), 100.0)]),
        ([(-10.0, 100.0)], [(2500.0, 100.0)]),
        ([(2500.0, 100.0)], [(-10.0, 100.0)]),
        ([(0.0, 100.0)], [(2500.0, 100.0)]),
        ([(2500.0, 100.0)], [(0.0, 100.0)]),
        ([(float("nan"), 100.0), (2499.0, 100.0)], [(2500.0, 100.0)]),
        ([], [(2500.0, 100.0)]),
        ([(2500.0, 100.0)], []),
    ]
    invalid_bbos: list[tuple[float | None, float | None]] = [
        (float("nan"), 2500.0),
        (2500.0, float("nan")),
        (float("inf"), 2500.0),
        (2500.0, float("inf")),
        (-10.0, 2500.0),
        (2500.0, -10.0),
        (-10.0, -5.0),
        (0.0, 2500.0),
        (2500.0, 0.0),
        (None, 2500.0),
        (2500.0, None),
        (0.0, None),
    ]

    for sp_arg in (None, spec_eth):
        for side in ("buy", "sell"):
            for mid_arg in (None, 2500.5):
                for bad_book in invalid_l2_books:
                    q_l2 = mm.compute_passive_execution_quote(
                        "ETH",
                        side,
                        l2_book=bad_book,
                        mid_px=mid_arg,
                        spec=sp_arg,
                        urgency=1.0,
                        notional_usd=5_000.0,
                    )
                    assert q_l2.halt_reason == "invalid_book"
                    assert q_l2.post_only_safe is False
                    assert q_l2.sz == 0.0
                    assert q_l2.notional_usd == 0.0
                    assert q_l2.used_fallback is False
                    assert q_l2.used_l2_fallback is False
                    assert q_l2.fallback_reason is None
                    assert math.isfinite(q_l2.limit_px) and q_l2.limit_px > 0.0
                    json.dumps(q_l2.to_dict(), allow_nan=False)

                for bb, ba in invalid_bbos:
                    q_bbo = mm.compute_passive_execution_quote(
                        "ETH",
                        side,
                        l2_book=([], []),
                        best_bid=bb,
                        best_ask=ba,
                        mid_px=mid_arg,
                        spec=sp_arg,
                        urgency=1.0,
                        notional_usd=5_000.0,
                    )
                    assert q_bbo.halt_reason == "invalid_book"
                    assert q_bbo.post_only_safe is False
                    assert q_bbo.sz == 0.0
                    assert q_bbo.notional_usd == 0.0
                    assert q_bbo.used_fallback is False
                    assert q_bbo.used_l2_fallback is False
                    assert q_bbo.fallback_reason is None
                    assert math.isfinite(q_bbo.limit_px) and q_bbo.limit_px > 0.0
                    json.dumps(q_bbo.to_dict(), allow_nan=False)

    # Legitimate absent / sentinel (0.0, 0.0) inputs preserve mid_px_fallback_no_l2
    for kwargs in (
        {"l2_book": None, "best_bid": None, "best_ask": None},
        {"l2_book": ([], []), "best_bid": None, "best_ask": None},
        {"l2_book": (None, None), "best_bid": None, "best_ask": None},
        {"l2_book": None, "best_bid": 0.0, "best_ask": 0.0},
        {"l2_book": ([], []), "best_bid": 0.0, "best_ask": 0.0},
    ):
        q_fb = mm.compute_passive_execution_quote(
            "ETH",
            "buy",
            mid_px=2500.5,
            notional_usd=5_000.0,
            **kwargs,
        )
        assert q_fb.halt_reason is None
        assert q_fb.post_only_safe is True
        assert q_fb.used_fallback is True
        assert q_fb.used_l2_fallback is True
        assert q_fb.fallback_reason == "mid_px_fallback_no_l2"
        assert q_fb.sz > 0.0


def test_passive_execution_quote_fails_closed_on_malformed_and_non_numeric_tob() -> None:
    spec_eth = mm.AssetSpec("ETH", sz_decimals=2, max_leverage=25)
    malformed_l2_books: list[object] = [
        "malformed",
        {"bids": [(2500.0, 100.0)], "asks": [(2501.0, 100.0)]},
        ([("bad", 100.0)], [(2500.0, 100.0)]),
        ([(None, 100.0)], [(2500.0, 100.0)]),
        ([{"px": "2500.0", "sz": "100.0"}], [(2500.0, 100.0)]),
        ([100.0], [(2500.0, 100.0)]),
        (123, [(2500.0, 100.0)]),
        ([(True, 100.0)], [(2500.0, 100.0)]),
        ([(2500.0, "bad")], [(2501.0, 100.0)]),
        ([(2500.0, 100.0)], [(2501.0, True)]),
        (0.0, 0.0),
    ]
    malformed_bbos: list[tuple[object, object]] = [
        ("bad", 2500.0),
        (2500.0, "bad"),
        ("bad", None),
        (True, 2500.0),
        (2500.0, False),
        (False, False),
    ]

    for sp_arg in (None, spec_eth):
        for side in ("buy", "sell"):
            for mid_arg in (None, 2500.5):
                for bad_book in malformed_l2_books:
                    q_l2 = mm.compute_passive_execution_quote(
                        "ETH",
                        side,
                        l2_book=bad_book,  # type: ignore[arg-type]
                        mid_px=mid_arg,
                        spec=sp_arg,
                        urgency=1.0,
                        notional_usd=5_000.0,
                    )
                    assert q_l2.halt_reason == "invalid_book"
                    assert q_l2.post_only_safe is False
                    assert q_l2.sz == 0.0
                    assert q_l2.notional_usd == 0.0
                    assert q_l2.used_fallback is False
                    assert q_l2.used_l2_fallback is False
                    assert q_l2.fallback_reason is None
                    assert math.isfinite(q_l2.limit_px) and q_l2.limit_px > 0.0
                    json.dumps(q_l2.to_dict(), allow_nan=False)

                for bb, ba in malformed_bbos:
                    q_bbo = mm.compute_passive_execution_quote(
                        "ETH",
                        side,
                        l2_book=([], []),
                        best_bid=bb,  # type: ignore[arg-type]
                        best_ask=ba,  # type: ignore[arg-type]
                        mid_px=mid_arg,
                        spec=sp_arg,
                        urgency=1.0,
                        notional_usd=5_000.0,
                    )
                    assert q_bbo.halt_reason == "invalid_book"
                    assert q_bbo.post_only_safe is False
                    assert q_bbo.sz == 0.0
                    assert q_bbo.notional_usd == 0.0
                    assert q_bbo.used_fallback is False
                    assert q_bbo.used_l2_fallback is False
                    assert q_bbo.fallback_reason is None
                    assert math.isfinite(q_bbo.limit_px) and q_bbo.limit_px > 0.0
                    json.dumps(q_bbo.to_dict(), allow_nan=False)


def test_rolling_alpha_decay_monitor_constant_window_after_history_and_dict_subclass() -> None:
    from collections import OrderedDict

    # 1. Constant window after high-variance history must report rolling_ic == 0.0, decayed == True
    for const_val in (0.1, 100.3, 1e-5, 0.0):
        mon = tkan.RollingAlphaDecayMonitor(window_size=10, min_samples=5)
        rng = np.random.default_rng(0)
        for _ in range(100):
            pv = float(rng.normal(0.0, 2.0))
            mon.update(pv, 0.3 * pv + float(rng.normal(0.0, 2.0)))
        snap = None
        for _ in range(10):
            snap = mon.update(const_val, const_val)
        assert snap is not None
        assert snap.samples == 10
        assert snap.rolling_ic == 0.0
        assert snap.confidence_scale == 0.0
        assert snap.decayed is True

    # 2. Genuine small-scale zero-mean signal must NOT be suppressed as constant
    mon_small = tkan.RollingAlphaDecayMonitor(window_size=20, min_samples=10, full_ic_threshold=0.08, zero_ic_threshold=0.0)
    rng_s = np.random.default_rng(42)
    for _ in range(30):
        pv = float(rng_s.normal(0.0, 1e-5))
        mon_small.update(pv, 0.8 * pv + float(rng_s.normal(0.0, 1e-6)))
    snap_s = mon_small.snapshot()
    assert snap_s.rolling_ic > 0.5
    assert snap_s.confidence_scale == 1.0
    assert snap_s.decayed is False

    # 3. OnlineTKANEngine.on_tick accepts dict subclasses (e.g. OrderedDict) identically to dict
    fc, _, _, _ = _fit_sample_tkan()
    eng_dict = tkan.OnlineTKANEngine(fc)
    eng_od = tkan.OnlineTKANEngine(fc)
    t0 = 1_796_000_000_000
    for i in range(6):
        payload = {
            "observed_ms": t0 + i * 1_000,
            "mid_px": 5.0 + 0.01 * i,
            "bid_sz1": 120.0,
            "ask_sz1": 80.0,
            "imbalance5": 0.25,
            "microprice": 5.0 + 0.01 * i + 0.0005,
            "book_spread_bps": 7.0,
        }
        tilt_d, snap_d = eng_dict.on_tick(payload)
        tilt_o, snap_o = eng_od.on_tick(OrderedDict(payload))
        assert tilt_o == pytest.approx(tilt_d, abs=1e-12)
        assert snap_o == snap_d


def test_compute_as_quotes_handles_non_finite_inputs_cleanly() -> None:
    spec = ex.AssetSpec("PENDLE", sz_decimals=2, max_leverage=10)
    base_bk = mm.L2BookSnapshot("PENDLE", 1_700_000_000_000, 4.9975, 5.0025, 50.0, 50.0, 0.0, 5.0, 5.0, 10.0)

    # Core invalid/NaN inputs halt cleanly without raising ValueError
    dec_nan_sig = mm.compute_as_quotes(base_bk, spec, inventory_sz=0.0, sigma_tau_bps=float("nan"))
    assert dec_nan_sig.bid_px is None and dec_nan_sig.ask_px is None
    assert dec_nan_sig.halt_reason == "non_finite_sigma"

    dec_inf_sig = mm.compute_as_quotes(base_bk, spec, inventory_sz=0.0, sigma_tau_bps=float("inf"))
    assert dec_inf_sig.bid_px is None and dec_inf_sig.ask_px is None
    assert dec_inf_sig.halt_reason is not None and dec_inf_sig.halt_reason.startswith("high_volatility:")

    dec_nan_inv = mm.compute_as_quotes(base_bk, spec, inventory_sz=float("nan"), sigma_tau_bps=10.0)
    assert dec_nan_inv.bid_px is None and dec_nan_inv.ask_px is None
    assert dec_nan_inv.halt_reason == "non_finite_inventory"

    nan_mid_bk = mm.L2BookSnapshot("PENDLE", 1_700_000_000_000, 4.9975, 5.0025, 50.0, 50.0, 0.0, float("nan"), 5.0, 10.0)
    dec_nan_mid = mm.compute_as_quotes(nan_mid_bk, spec, inventory_sz=0.0, sigma_tau_bps=10.0)
    assert dec_nan_mid.bid_px is None and dec_nan_mid.ask_px is None
    assert dec_nan_mid.halt_reason == "invalid_book_prices"

    nan_sp_bk = mm.L2BookSnapshot("PENDLE", 1_700_000_000_000, 4.9975, 5.0025, 50.0, 50.0, 0.0, 5.0, 5.0, float("nan"))
    dec_nan_sp = mm.compute_as_quotes(nan_sp_bk, spec, inventory_sz=0.0, sigma_tau_bps=10.0)
    assert dec_nan_sp.bid_px is None and dec_nan_sp.ask_px is None
    assert dec_nan_sp.halt_reason == "invalid_book_prices"

    # Optional overlay NaNs sanitize cleanly and return finite non-crossing quotes
    for kw in (
        {"lead_impulse_bps": float("nan")},
        {"funding_overlay_bps": float("nan")},
        {"portfolio_other_inv_usd": float("nan")},
        {"tkan_tilt_bps": float("nan")},
    ):
        dec_ov = mm.compute_as_quotes(base_bk, spec, inventory_sz=0.0, sigma_tau_bps=10.0, **kw)
        assert dec_ov.halt_reason is None
        assert dec_ov.bid_px is not None and dec_ov.ask_px is not None
        assert math.isfinite(dec_ov.bid_px) and math.isfinite(dec_ov.ask_px)
        assert dec_ov.bid_px < dec_ov.ask_px

    nan_micro_bk = mm.L2BookSnapshot("PENDLE", 1_700_000_000_000, 4.9975, 5.0025, 50.0, 50.0, float("nan"), 5.0, float("nan"), 10.0)
    dec_micro = mm.compute_as_quotes(nan_micro_bk, spec, inventory_sz=0.0, sigma_tau_bps=10.0)
    assert dec_micro.halt_reason is None
    assert dec_micro.bid_px is not None and dec_micro.ask_px is not None
    assert math.isfinite(dec_micro.fair_px)

    # Negative infinite sigma halts cleanly without echoing -inf; +inf preserves high_volatility halt
    dec_ninf = mm.compute_as_quotes(base_bk, spec, inventory_sz=0.0, sigma_tau_bps=float("-inf"))
    assert dec_ninf.halt_reason == "non_finite_sigma"
    assert math.isfinite(dec_ninf.sigma_tau_bps) and dec_ninf.sigma_tau_bps >= 0.0

    # side="sell" on sub-tick book halts symmetrically with side="buy" instead of rounding up 1e10x
    sub_bk = mm.L2BookSnapshot("TINY", 1_700_000_000_000, 1e-12, 1.0001e-12, 1e9, 1e9, 0.0, 1e-12, 1e-12, 1.0)
    q_sell = mm.compute_passive_execution_quote("TINY", "sell", book=sub_bk, sz_decimals=4)
    assert q_sell.post_only_safe is False
    assert q_sell.halt_reason == "one_tick_floor_no_post_only_sell"
    assert q_sell.sz == 0.0
    json.dumps(q_sell.to_dict(), allow_nan=False)


def test_pr93_review_per_market_growth_fee_dropped_unwind_and_sparse_tkan(tmp_path: Path) -> None:
    """PR #93 review fixes: per-market Growth Mode fees, dropped AUTO inventory unwind, and sparse T-KAN guard."""
    t0 = 1_796_000_000_000
    snaps = {
        "xyz:NVDA": ([(99.96, 100.0)], [(100.04, 100.0)]),
        "PENDLE": ([(4.997, 200.0)], [(5.003, 200.0)]),
    }
    res1 = mm.run_mm_paper_queue_tick(
        tmp_path,
        coins=("xyz:NVDA", "PENDLE"),
        snapshots=snaps,
        params=mm.ASParams.retargeted_hip3_growth(),
        now_ms=t0,
    )
    s_nvda = res1["summaries"]["xyz:NVDA"]
    s_pendle = res1["summaries"]["PENDLE"]
    assert s_nvda["hip3_growth_mode"] is True
    assert s_nvda["maker_fee_bps"] == pytest.approx(0.30)
    assert s_pendle["hip3_growth_mode"] is False
    assert s_pendle["maker_fee_bps"] == pytest.approx(1.50)

    # Seed nonzero inventory on DROPPED_ALT and drop it from the active universe on next tick
    summary_path = tmp_path / "hl_mm_testnet" / "summary.json"
    doc = json.loads(summary_path.read_text(encoding="utf-8"))
    doc["summaries"]["DROPPED_ALT"] = {
        "coin": "DROPPED_ALT",
        "inventory_usd": 100.0,
        "last_mid_px": 10.0,
        "observed_at_ms": t0,
        "net_pnl_usd": 0.0,
        "fills_count": 2,
        "vw_markout_5s_bps": 1.0,
    }
    summary_path.write_text(json.dumps(doc), encoding="utf-8")

    snaps2 = {
        "xyz:NVDA": ([(99.96, 100.0)], [(100.04, 100.0)]),
        "DROPPED_ALT": ([(10.995, 100.0)], [(11.005, 100.0)]),  # +10% move -> +$10 MTM before unwind fee
    }
    res2 = mm.run_mm_paper_queue_tick(
        tmp_path,
        coins=("xyz:NVDA",),
        snapshots=snaps2,
        params=mm.ASParams.retargeted_hip3_growth(),
        now_ms=t0 + 60_000,
    )
    s_drop = res2["summaries"]["DROPPED_ALT"]
    assert s_drop["inventory_usd"] == pytest.approx(0.0)
    assert s_drop["paused"] is True
    assert s_drop["halt_reason"] == "dropped_from_universe_unwind"
    assert s_drop["cum_inventory_mtm_usd"] == pytest.approx(10.0, abs=0.05)
    assert s_drop["net_pnl_usd"] < 10.0

    # Sparse 15m (900_000 ms) gap must not score +5s T-KAN prediction against 15m return
    rng = np.random.default_rng(7)
    X_tr = rng.normal(size=(80, 12))
    y_tr = 0.5 * X_tr[:, 0] - 0.3 * X_tr[:, 1]
    fc = tkan.TemporalKANSplineForecaster(lags=(0, 1, 2), n_knots=4, ridge_alpha=0.1)
    fc.fit(X_tr, y_tr)
    mon = tkan.RollingAlphaDecayMonitor(window_size=20, min_samples=10)
    eng = tkan.OnlineTKANEngine(fc, mon, horizon_ms=5_000)
    bk1 = mm.L2BookSnapshot("xyz:NVDA", t0, 99.96, 100.04, 100.0, 100.0, 0.0, 100.0, 100.0, 8.0)
    bk2 = mm.L2BookSnapshot("xyz:NVDA", t0 + 900_000, 105.0, 105.08, 100.0, 100.0, 0.0, 105.04, 105.04, 7.6)
    eng.on_tick(bk1, ts_ms=t0, mid_px=100.0)
    tilt2, snap2 = eng.on_tick(bk2, ts_ms=t0 + 900_000, mid_px=105.04)
    assert snap2.samples == 0  # stale +5s prediction discarded, not scored against 15m return
    assert len(eng._lag_buf) == 1  # stale lag buffer cleared on sparse gap

    tkan_dir = tmp_path / "sparse_tkan"
    mm.run_mm_paper_queue_tick(
        tkan_dir,
        coins=("xyz:NVDA",),
        snapshots={"xyz:NVDA": snaps["xyz:NVDA"]},
        params=mm.ASParams.retargeted_hip3_growth(),
        now_ms=t0,
        tkan_forecasters={"xyz:NVDA": fc},
    )
    r_sparse = mm.run_mm_paper_queue_tick(
        tkan_dir,
        coins=("xyz:NVDA",),
        snapshots={"xyz:NVDA": ([(105.0, 100.0)], [(105.08, 100.0)])},
        params=mm.ASParams.retargeted_hip3_growth(),
        now_ms=t0 + 900_000,
        tkan_forecasters={"xyz:NVDA": fc},
    )
    assert r_sparse["summaries"]["xyz:NVDA"]["tkan_tilt_bps"] == pytest.approx(0.0)
    assert len(r_sparse["summaries"]["xyz:NVDA"]["tkan_state"]["monitor"]["pairs"]) == 0







