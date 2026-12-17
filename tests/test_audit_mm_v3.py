from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import httpx
import numpy as np
import pandas as pd
from typer.testing import CliRunner

from hl_quant import hl_mm_avellaneda_stoikov as mm
from hl_quant.hl_testnet_executor import AssetSpec
from hl_quant.apps.mm_paper import tick as mm_paper_tick_app
from scripts.analytics import run_hl_mm_paper_tick as paper_cli


def _make_book(
    coin: str = "ETH",
    mid: float = 2500.0,
    half_spread_bps: float = 1.0,
) -> mm.L2BookSnapshot:
    half_px = mid * half_spread_bps * 1e-4
    best_bid = mid - half_px
    best_ask = mid + half_px
    return mm.L2BookSnapshot(
        coin=coin,
        observed_ms=1_700_000_000_000,
        best_bid=best_bid,
        best_ask=best_ask,
        bid_sz1=5.0,
        ask_sz1=5.0,
        imbalance5=0.0,
        mid_px=mid,
        microprice=mid,
        book_spread_bps=half_spread_bps * 2.0,
    )


def _write_calibration(data_root: Path, coin: str, *, observed_at_ms: int, implied_min_half: float = 5.0, tox: dict[str, float] | None = None) -> None:
    cal_dir = data_root / "hl_mm_calibration"
    cal_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        coin: {
            "coin": coin,
            "calibration_ok": True,
            "implied_min_half_spread_bps": implied_min_half,
            "adverse_term_bps": max(0.5, implied_min_half - 1.5),
            "maker_fee_bps": 1.5,
            "kappa_per_bp": 0.35,
            "kappa_non_adverse_per_bp": 0.45,
            "arrival_a_non_adverse_per_sec": 0.10,
            "empirical_sigma_tau_bps": 10.0,
            "observed_at_ms": observed_at_ms,
            "toxicity_by_depth_bps": tox or {"2": 3.0, "5": 2.5},
            "depth_curve": [
                {"delta_bps": 1.5, "non_adverse_hits": 10.0},
                {"delta_bps": 2.0, "non_adverse_hits": 8.0},
            ],
        }
    }
    (cal_dir / "calibration.json").write_text(json.dumps(payload), encoding="utf-8")


def test_half_spread_breakeven_floor_ignores_lead_discount(tmp_path: Path) -> None:
    t0 = 1_700_000_000_000
    _write_calibration(tmp_path, "BTC", observed_at_ms=t0 - 60_000, implied_min_half=5.0, tox={"5": 1.0, "8": 1.0})
    snap = {"BTC": ([(89995.0, 1.0)], [(90005.0, 1.0)])}
    res = mm.run_mm_paper_queue_tick(
        tmp_path,
        coins=("BTC",),
        snapshots=snap,
        params=mm.ASParams(min_edge_bps=1.0),
        now_ms=t0,
        cex_mids={"BTC": 90000.0},
    )
    btc = res["summaries"]["BTC"]
    assert btc["lead_active"] is True
    # Must be >= implied_min_half_spread_bps (5.0) + min_edge_bps (1.0) = 6.0; no 40% discount or 3.0 cap
    assert btc["avg_half_spread_bps"] >= 6.0


def test_calibrate_depth_toxicity_carries_forward_zero_hit_tail() -> None:
    n = 120
    ts = np.arange(n, dtype=np.int64) * 500 + 1_700_000_000_000
    # Construct mild upward drift + oscillations so near-touch buckets hit (>0 adverse drift) while deep tail (30 bps) has 0 hits
    mids = 100.0 + np.linspace(0.0, 0.25, n) + 0.03 * np.sin(np.arange(n))
    l2_df = pd.DataFrame(
        {
            "recv_ms": ts,
            "book_time_ms": ts,
            "best_bid": mids - 0.005,
            "best_ask": mids + 0.005,
            "bid_sz1": np.full(n, 10.0),
            "ask_sz1": np.full(n, 10.0),
            "imbalance5": np.zeros(n),
        }
    )
    trades_df = pd.DataFrame(
        {
            "trade_time_ms": ts[::3],
            "px": mids[::3],
            "sz": np.ones(len(ts[::3])),
            "side": ["B"] * len(ts[::3]),
        }
    )
    cal = mm.calibrate_as_arrival_intensity(
        l2_df,
        trades_df,
        coin="ETH",
        deltas_bps=(1.0, 2.0, 5.0, 30.0, 40.0),
        window_sec=5.0,
    )
    assert cal.toxicity_by_depth_bps["30"] > 0.0
    assert cal.toxicity_by_depth_bps["40"] > 0.0
    assert cal.implied_min_half_spread_bps == round(cal.adverse_term_bps + cal.maker_fee_bps, 2)


def test_depth_toxicity_informs_compute_as_quotes_and_paper_tick(tmp_path: Path) -> None:
    book = _make_book("ETH", mid=2500.0, half_spread_bps=0.5)
    spec = AssetSpec(coin="ETH", sz_decimals=4, max_leverage=25)
    dec_zero = mm.compute_as_quotes(book, spec, inventory_sz=0.0, sigma_tau_bps=4.0, depth_toxicity_bps=0.0)
    dec_tox = mm.compute_as_quotes(book, spec, inventory_sz=0.0, sigma_tau_bps=4.0, depth_toxicity_bps=5.5)
    assert dec_tox.half_spread_bps >= 1.5 + 5.5
    assert dec_tox.half_spread_bps > dec_zero.half_spread_bps

    t0 = 1_700_000_000_000
    _write_calibration(tmp_path, "ETH", observed_at_ms=t0 - 30_000, implied_min_half=3.0, tox={"4": 5.5, "10": 5.5})
    res = mm.run_mm_paper_queue_tick(
        tmp_path,
        coins=("ETH",),
        snapshots={"ETH": ([(2499.5, 5.0)], [(2500.5, 5.0)])},
        now_ms=t0,
    )
    eth = res["summaries"]["ETH"]
    assert eth["depth_toxicity_bps"] == 5.5
    assert eth["avg_half_spread_bps"] >= 1.5 + 5.5


def test_wide_spread_paradox_pause_gate_in_compute_and_paper(tmp_path: Path) -> None:
    book = _make_book("SOL", mid=150.0, half_spread_bps=1.0)
    spec = AssetSpec(coin="SOL", sz_decimals=2, max_leverage=25)
    params = mm.ASParams(max_quoting_half_spread_bps=8.0)
    # High sigma drives base_half_spread_bps > 8.0 -> pause
    dec = mm.compute_as_quotes(book, spec, inventory_sz=0.0, sigma_tau_bps=35.0, params=params)
    assert dec.bid_px is None
    assert dec.ask_px is None
    assert dec.halt_reason == "wide_spread_adverse_pause"

    # Paper tick wide spread pause
    t0 = 1_700_000_000_000
    _write_calibration(tmp_path, "SOL", observed_at_ms=t0 - 10_000, implied_min_half=9.0, tox={"10": 4.0})
    res_wide = mm.run_mm_paper_queue_tick(
        tmp_path,
        coins=("SOL",),
        snapshots={"SOL": ([(149.9, 5.0)], [(150.1, 5.0)])},
        params=params,
        now_ms=t0,
    )
    sol = res_wide["summaries"]["SOL"]
    assert sol["paused"] is True
    assert sol["halt_reason"] == "wide_spread_adverse_pause"
    assert sol["fills_count"] == 0

    # Paper tick adverse markout pause (>= 6 fills & ewma_markout_bps <= -5.0)
    out_dir = tmp_path / "adv_pause"
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_calibration(tmp_path, "ETH", observed_at_ms=t0 - 10_000, implied_min_half=3.0, tox={"4": 1.0})
    (out_dir / "summary.json").write_text(
        json.dumps(
            {
                "observed_at_ms": t0 - 30_000,
                "summaries": {
                    "ETH": {
                        "coin": "ETH",
                        "fills_count": 6,
                        "ewma_markout_bps": -6.0,
                        "vw_markout_5s_bps": -6.0,
                        "last_mid_px": 2500.0,
                        "observed_at_ms": t0 - 30_000,
                        "inventory_usd": 0.0,
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    res_adv = mm.run_mm_paper_queue_tick(
        tmp_path,
        coins=("ETH",),
        snapshots={"ETH": ([(2490.0, 5.0)], [(2491.0, 5.0)])},
        params=mm.ASParams(max_quoting_half_spread_bps=0.0, paper_adverse_pause_bps=-5.0),
        out_subdir="adv_pause",
        now_ms=t0,
    )
    eth = res_adv["summaries"]["ETH"]
    assert eth["paused"] is True
    assert str(eth["halt_reason"]).startswith("adverse_markout_pause:")
    assert eth["fills_count"] == 6


def test_liq_cascade_bias_disables_exposed_side_and_skips_paper_fill(tmp_path: Path) -> None:
    book = _make_book("ETH", mid=2500.0, half_spread_bps=1.0)
    spec = AssetSpec(coin="ETH", sz_decimals=4, max_leverage=25)

    dec_down = mm.compute_as_quotes(book, spec, inventory_sz=0.0, sigma_tau_bps=8.0, liq_cascade_bias=-0.6)
    assert dec_down.bid_px is None
    assert dec_down.ask_px is not None

    dec_up = mm.compute_as_quotes(book, spec, inventory_sz=0.0, sigma_tau_bps=8.0, liq_cascade_bias=0.6)
    assert dec_up.ask_px is None
    assert dec_up.bid_px is not None

    t0 = 1_700_000_000_000
    _write_calibration(tmp_path, "ETH", observed_at_ms=t0 - 10_000, implied_min_half=3.0, tox={"4": 1.0})
    mm.run_mm_paper_queue_tick(
        tmp_path,
        coins=("ETH",),
        snapshots={"ETH": ([(2499.5, 5.0)], [(2500.5, 5.0)])},
        now_ms=t0,
        liq_cascade_biases={"ETH": -0.8},
    )
    # Sharp down-move (-20 bps) when bid_px is None -> must NOT execute down-move long fill
    res2 = mm.run_mm_paper_queue_tick(
        tmp_path,
        coins=("ETH",),
        snapshots={"ETH": ([(2494.5, 5.0)], [(2495.5, 5.0)])},
        now_ms=t0 + 30_000,
        liq_cascade_biases={"ETH": -0.8},
    )
    assert res2["summaries"]["ETH"]["fills_count"] == 0
    assert res2["summaries"]["ETH"]["inventory_usd"] == 0.0


def test_calibration_staleness_and_cli_options(tmp_path: Path) -> None:
    t0 = 1_700_000_000_000
    # 4 hours old -> stale under 3.0h threshold
    _write_calibration(tmp_path, "ETH", observed_at_ms=t0 - 4 * 3600_000, implied_min_half=3.0, tox={"4": 1.0})
    res_stale = mm.run_mm_paper_queue_tick(
        tmp_path,
        coins=("ETH",),
        snapshots={"ETH": ([(2499.5, 5.0)], [(2500.5, 5.0)])},
        now_ms=t0,
        max_calibration_age_hours=3.0,
    )
    assert res_stale["summaries"]["ETH"]["calibration_stale"] is True
    assert res_stale["summaries"]["ETH"]["calibration_age_min"] == 240.0

    # 1 hour old -> fresh under 3.0h threshold
    _write_calibration(tmp_path, "ETH", observed_at_ms=t0 - 1 * 3600_000, implied_min_half=3.0, tox={"4": 1.0})
    res_fresh = mm.run_mm_paper_queue_tick(
        tmp_path,
        coins=("ETH",),
        snapshots={"ETH": ([(2499.5, 5.0)], [(2500.5, 5.0)])},
        now_ms=t0,
        max_calibration_age_hours=3.0,
    )
    assert res_fresh["summaries"]["ETH"]["calibration_stale"] is False
    assert res_fresh["summaries"]["ETH"]["calibration_age_min"] == 60.0

    # Default ASParams.lead_pull_bps preserved at 2.0
    assert mm.ASParams().lead_pull_bps == 2.0


def test_hip3_binance_symbol_none_and_cli_params(tmp_path: Path) -> None:
    assert mm.binance_futures_symbol("xyz:TSLA") is None
    assert mm.binance_futures_symbol("km:NVDA") is None
    assert mm.binance_futures_symbol("kPEPE") == "1000PEPEUSDT"

    with httpx.Client() as client:
        assert paper_cli.fetch_cex_bbo_mids(client, coins=("xyz:TSLA",)) == {}

    captured: dict[str, object] = {}

    def _fake_tick(data_root: Path, **kwargs: object) -> dict[str, object]:
        captured["coins"] = kwargs.get("coins")
        captured["params"] = kwargs.get("params")
        captured["max_calibration_age_hours"] = kwargs.get("max_calibration_age_hours")
        return {"equity_usd": 10000.0, "summaries": {"xyz:TSLA": {}}}

    runner = CliRunner()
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
        result = runner.invoke(
            paper_cli.app,
            ["--data-root", str(tmp_path), "--coins", "xyz:TSLA,BTC", "--hip3-growth-mode"],
        )
    assert result.exit_code == 0, result.output
    assert captured["coins"] == ("xyz:TSLA", "BTC")
    params = captured["params"]
    assert isinstance(params, mm.ASParams)
    assert params.lead_pull_bps == 1.0
    assert params.max_quoting_half_spread_bps == 8.0
    assert params.hip3_growth_mode is True
    assert captured["max_calibration_age_hours"] == 3.0
