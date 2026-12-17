"""Regression tests for Audit Problem #6:
1. Aligned 15-30s adverse-selection calibration horizon.
2. HIP-3 Growth Mode exclusivity & > 2.5 bps spread filter.
3. Active T-KAN weights, RollingAlphaDecayMonitor warmup_ic_pairs seeding, and sub-2s refresh cycles.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
from unittest.mock import patch

import httpx
import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT / "scripts" / "analytics"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import run_hl_mm_calibration as cal_cli  # noqa: E402
import run_hl_mm_paper_tick as paper_cli  # noqa: E402
from hl_quant import hl_mm_avellaneda_stoikov as mm  # noqa: E402
from hl_quant.cross_dex_scanner import DexMarketQuote  # noqa: E402
from hl_quant.hl_hip3_builder_arb import Hip3BuilderMarket  # noqa: E402
from hl_quant.apps.mm_paper import tick as mm_paper_tick_app


def _make_delayed_adverse_l2_df(n_ticks: int = 120) -> pd.DataFrame:
    """Create 1s L2 ticks where 5s window has touches, then price drifts strongly at +20s..+30s."""
    base_ms = 1_700_000_000_000
    rows = []
    # Oscillate gently in first 10s, then trend steadily upward so resting asks suffer 30s adverse drift
    for i in range(n_ticks):
        if i < 10:
            mid = 100.0 + (0.015 if i % 2 == 0 else -0.015)
        else:
            # +0.5 bps per second trend + small 1.5 bps micro-noise so 5s windows hit 1-2 bps
            mid = 100.0 * (1.0 + 0.00005 * (i - 10) + (0.00015 if i % 2 == 0 else -0.00015))
        half_sp = mid * 0.00015  # 3 bps full spread
        rows.append(
            {
                "coin": "xyz:NVDA",
                "recv_ms": base_ms + i * 1_000,
                "book_time_ms": base_ms + i * 1_000,
                "best_bid": mid - half_sp,
                "best_ask": mid + half_sp,
                "bid_sz1": 10.0 + (i % 5),
                "ask_sz1": 10.0 + ((i + 2) % 5),
                "imbalance5": 0.25 if i % 2 == 0 else -0.25,
            }
        )
    return pd.DataFrame(rows)


def test_adverse_horizon_30s_vs_5s_calibration() -> None:
    """30s adverse horizon captures delayed toxicity without altering 5s Poisson kappa."""
    df = _make_delayed_adverse_l2_df(120)
    cal_5 = mm.calibrate_as_arrival_intensity(df, coin="xyz:NVDA", window_sec=5.0, adverse_horizon_sec=5.0)
    cal_30 = mm.calibrate_as_arrival_intensity(df, coin="xyz:NVDA", window_sec=5.0, adverse_horizon_sec=30.0)

    assert cal_5.to_dict()["adverse_horizon_sec"] == pytest.approx(5.0)
    assert cal_30.to_dict()["adverse_horizon_sec"] == pytest.approx(30.0)
    # 5s Poisson kappa is identical because win_ms=5000 for both
    assert cal_30.kappa_per_bp == pytest.approx(cal_5.kappa_per_bp)
    # 30s adverse drift is larger than 5s adverse drift on a trending stream
    assert cal_30.adverse_fill_share > 0.0
    assert cal_30.toxicity_by_depth_bps["2"] > cal_5.toxicity_by_depth_bps["2"]


def test_calibration_cli_passes_adverse_horizon_and_hip3_filter(tmp_path: Path) -> None:
    """run_hl_mm_calibration.py uses HIP-3 Growth Mode >2.5 bps filter & passes adverse_horizon_sec."""
    df = _make_delayed_adverse_l2_df(80)
    cal_dir = tmp_path / "hl_mm_calibration"
    cal_dir.mkdir(parents=True)
    df.to_parquet(cal_dir / "l2_ticks.parquet", index=False)

    captured_calls: list[dict] = []
    orig_cal = mm.calibrate_as_arrival_intensity

    def _spy_cal(*args, **kwargs):
        captured_calls.append(dict(kwargs))
        return orig_cal(*args, **kwargs)

    runner = CliRunner()
    with patch.object(cal_cli.mm, "discover_mm_target_coins", return_value=("xyz:NVDA",)) as mock_disc, patch.object(
        cal_cli.mm, "calibrate_as_arrival_intensity", side_effect=_spy_cal
    ):
        res = runner.invoke(
            cal_cli.app,
            [
                "--coins",
                "AUTO",
                "--reuse-existing",
                "--capture-dir",
                str(cal_dir),
                "--horizon-sec",
                "30.0",
                "--adverse-horizon-sec",
                "20.0",
            ],
        )
    assert res.exit_code == 0, res.output
    mock_disc.assert_called_once()
    _, d_kwargs = mock_disc.call_args
    assert d_kwargs["include_hip3_growth"] is True
    assert d_kwargs["include_mid_liq_alts"] is False
    assert d_kwargs["min_book_spread_bps"] == pytest.approx(2.5)
    assert d_kwargs["hip3_min_book_spread_bps"] == pytest.approx(2.5)
    assert len(captured_calls) == 1
    assert captured_calls[0]["adverse_horizon_sec"] == pytest.approx(20.0)

    cal_json = json.loads((cal_dir / "calibration.json").read_text(encoding="utf-8"))
    assert cal_json["xyz:NVDA"]["adverse_horizon_sec"] == pytest.approx(20.0)
    tkan_json = json.loads((cal_dir / "tkan_models.json").read_text(encoding="utf-8"))
    assert "warmup_ic_pairs" in tkan_json["xyz:NVDA"]
    assert 1 <= len(tkan_json["xyz:NVDA"]["warmup_ic_pairs"]) <= 50


def test_discover_mm_target_coins_hip3_growth_spread_filter() -> None:
    """HIP-3 Growth Mode filter excludes compressed indices & <=2.5 bps books, keeping >2.5 bps."""
    fake_markets = [
        Hip3BuilderMarket("xyz", "TradeXYZ", "xyz:SP500", "SP500", 5900.0, 5900.0, 0.0, 0.0, 0.0, 50e6, 5e6, False, 20, growth_mode=True),
        Hip3BuilderMarket("xyz", "TradeXYZ", "xyz:XYZ100", "XYZ100", 21000.0, 21000.0, 0.0, 0.0, 0.0, 40e6, 5e6, False, 20, growth_mode=True),
        Hip3BuilderMarket("xyz", "TradeXYZ", "xyz:USTECH", "USTECH", 20000.0, 20000.0, 0.0, 0.0, 0.0, 30e6, 5e6, False, 20, growth_mode=True),
        Hip3BuilderMarket("xyz", "TradeXYZ", "xyz:TIGHT", "TIGHT", 100.0, 100.0, 0.0, 0.0, 0.0, 20e6, 2e6, False, 20, growth_mode=True),
        Hip3BuilderMarket("xyz", "TradeXYZ", "xyz:NVDA", "NVDA", 140.0, 140.0, 0.0, 0.0, 0.0, 15e6, 2e6, False, 20, growth_mode=True),
        Hip3BuilderMarket("xyz", "TradeXYZ", "xyz:MU", "MU", 95.0, 95.0, 0.0, 0.0, 0.0, 10e6, 1e6, False, 20, growth_mode=True),
        Hip3BuilderMarket("xyz", "TradeXYZ", "xyz:STD", "STD", 50.0, 50.0, 0.0, 0.0, 0.0, 25e6, 2e6, False, 20, growth_mode=False),
    ]
    fake_quotes = {
        "USELESS": DexMarketQuote("hyperliquid", "USELESS", "USELESS", 0.5, 0.0, 0.0, 5e6, 1e6, 6.0),
    }
    spread_map = {
        "xyz:SP500": 4.0,
        "xyz:XYZ100": 4.0,
        "xyz:USTECH": 4.0,
        "xyz:TIGHT": 2.4,
        "xyz:NVDA": 3.2,
        "xyz:MU": 4.5,
        "USELESS": 6.0,
    }
    with httpx.Client() as client, patch(
        "hl_quant.hl_hip3_builder_arb.fetch_hip3_builders_and_markets", return_value=(1, fake_markets)
    ), patch("hl_quant.cross_dex_scanner.fetch_hyperliquid_quotes", return_value=fake_quotes), patch(
        "hl_quant.hl_mm_avellaneda_stoikov._fetch_l2_bbo_spread_bps",
        side_effect=lambda _c, coin, **_kw: spread_map.get(coin),
    ):
        found = mm.discover_mm_target_coins(
            client,
            include_hip3_growth=True,
            include_mid_liq_alts=False,
            min_book_spread_bps=2.5,
            hip3_min_book_spread_bps=2.5,
            max_coins=8,
        )
    assert found == ("xyz:NVDA", "xyz:MU")


def test_tkan_warmup_ic_pairs_seeding_and_persistence_across_gap(tmp_path: Path) -> None:
    """warm_up_tkan_micro_burst + run_mm_paper_queue_tick preserve monitor._pairs & output non-zero T-KAN tilt/IC."""
    # Build a synthetic dataset with clear positive correlation between imbalance and +5s return
    rng = np.random.default_rng(42)
    n = 120
    base_ms = 1_700_000_000_000
    imb = np.sin(np.linspace(0, 8 * np.pi, n))
    mids = 100.0 + np.cumsum(np.r_[0.0, 0.005 * imb[:-1] + rng.normal(0.0, 0.001, n - 1)])
    l2_df = pd.DataFrame(
        {
            "coin": ["xyz:NVDA"] * n,
            "book_time_ms": base_ms + np.arange(n) * 1_000,
            "best_bid": mids - 0.02,
            "best_ask": mids + 0.02,
            "bid_sz1": 10.0 + 5.0 * np.maximum(imb, 0.0),
            "ask_sz1": 10.0 + 5.0 * np.maximum(-imb, 0.0),
            "imbalance5": imb,
        }
    )
    tkan_doc = cal_cli._fit_coin_tkan_model(l2_df)
    assert tkan_doc is not None
    assert len(tkan_doc["warmup_ic_pairs"]) >= 20

    cal_dir = tmp_path / "hl_mm_calibration"
    cal_dir.mkdir(parents=True)
    (cal_dir / "tkan_models.json").write_text(json.dumps({"xyz:NVDA": tkan_doc}), encoding="utf-8")

    # Simulate an old summary.json from 15m ago (900_000 ms gap > 20_000 ms) with an empty monitor
    out_dir = tmp_path / "hl_mm_paper_queue"
    out_dir.mkdir(parents=True)
    old_ts_ms = int(pd.Timestamp.now(tz="UTC").timestamp() * 1000) - 900_000
    (out_dir / "summary.json").write_text(
        json.dumps(
            {
                "observed_at_ms": old_ts_ms,
                "summaries": {
                    "xyz:NVDA": {
                        "coin": "xyz:NVDA",
                        "observed_at_ms": old_ts_ms,
                        "last_mid_px": 100.0,
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    # Mock l2Book POST for warm_up_tkan_micro_burst
    class _FakeResp:
        status_code = 200

        def __init__(self, px_bid: float, px_ask: float, b_sz: float, a_sz: float) -> None:
            self._doc = {
                "levels": [
                    [{"px": str(px_bid), "sz": str(b_sz)}],
                    [{"px": str(px_ask), "sz": str(a_sz)}],
                ]
            }

        def json(self) -> dict:
            return self._doc

    call_idx = {"i": 0}

    def _fake_post(*_args, **_kwargs):
        idx = call_idx["i"]
        call_idx["i"] += 1
        return _FakeResp(100.0 - 0.02 + 0.002 * idx, 100.0 + 0.02 + 0.002 * idx, 20.0, 5.0)

    with httpx.Client() as client, patch.object(client, "post", side_effect=_fake_post):
        updated = paper_cli.warm_up_tkan_micro_burst(
            tmp_path,
            client,
            coins=("xyz:NVDA",),
            out_subdir="hl_mm_paper_queue",
            steps=6,
            step_sleep_s=0.0,
        )
    assert updated == 6

    warm_summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    nvda_state = warm_summary["summaries"]["xyz:NVDA"]["tkan_state"]
    assert len(nvda_state["monitor"]["pairs"]) >= 20
    tkan_obs_ms = int(warm_summary["summaries"]["xyz:NVDA"]["tkan_observed_at_ms"])

    # Now run paper queue tick right after warm_up_tkan_micro_burst -> gap <= 20s -> non-zero tilt & IC
    res = mm.run_mm_paper_queue_tick(
        tmp_path,
        coins=("xyz:NVDA",),
        snapshots={"xyz:NVDA": ([(100.01, 20.0)], [(100.05, 5.0)])},
        params=mm.ASParams(hip3_growth_mode=True, min_book_spread_bps=2.5),
        now_ms=tkan_obs_ms + 250,
        out_subdir="hl_mm_paper_queue",
    )
    s = res["summaries"]["xyz:NVDA"]
    assert s["tkan_tilt_bps"] != 0.0
    assert s["tkan_alpha_ic"] != 0.0
    assert len(s["tkan_state"]["monitor"]["pairs"]) >= 20

    # Even if a 15m gap happens on a subsequent direct call, monitor._pairs is NEVER wiped
    res_gap = mm.run_mm_paper_queue_tick(
        tmp_path,
        coins=("xyz:NVDA",),
        snapshots={"xyz:NVDA": ([(100.01, 20.0)], [(100.05, 5.0)])},
        params=mm.ASParams(hip3_growth_mode=True, min_book_spread_bps=2.5),
        now_ms=tkan_obs_ms + 900_000,
        out_subdir="hl_mm_paper_queue",
    )
    s_gap = res_gap["summaries"]["xyz:NVDA"]
    assert len(s_gap["tkan_state"]["monitor"]["pairs"]) >= 20
    assert s_gap["tkan_alpha_ic"] != 0.0


def test_paper_tick_cli_defaults_and_refresh_cycles(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """run_hl_mm_paper_tick.py defaults to 2.5 bps HIP-3 Growth Mode and supports --refresh-cycles."""
    monkeypatch.delenv("HL_MM_COINS", raising=False)
    monkeypatch.delenv("HL_MM_MIN_BOOK_SPREAD_BPS", raising=False)
    monkeypatch.delenv("HL_MM_REFRESH_CYCLES", raising=False)

    calls: list[mm.ASParams] = []

    def _fake_tick(_data_root: Path, **kwargs) -> dict:
        calls.append(kwargs["params"])
        return {"equity_usd": 10_000.0, "summaries": {"xyz:NVDA": {}}}

    runner = CliRunner()
    with (
        patch.object(mm_paper_tick_app, "_fetch_hip3_markets_safe", return_value=[]),
        patch.object(paper_cli.mm, "discover_mm_target_coins", return_value=("xyz:NVDA",)) as mock_disc,
        patch.object(mm_paper_tick_app, "fetch_cex_bbo_mids", return_value={}),
        patch.object(mm_paper_tick_app, "fetch_hip3_lead_reference_mids", return_value={}),
        patch.object(mm_paper_tick_app, "fetch_mm_funding_apr_by_coin", return_value={}),
        patch.object(mm_paper_tick_app, "warm_up_tkan_micro_burst", return_value=0),
        patch.object(paper_cli.mm, "fetch_deribit_btc_dvol", return_value=(None, None)),
        patch.object(paper_cli.time, "sleep", return_value=None),
        patch.object(paper_cli.mm, "run_mm_paper_queue_tick", side_effect=_fake_tick),
    ):
        res = runner.invoke(
            paper_cli.app,
            [
                "--data-root",
                str(tmp_path),
                "--refresh-cycles",
                "2",
                "--refresh-interval-sec",
                "0.1",
            ],
        )
    assert res.exit_code == 0, res.output
    mock_disc.assert_called_once()
    _, d_kwargs = mock_disc.call_args
    assert d_kwargs["include_hip3_growth"] is True
    assert d_kwargs["include_mid_liq_alts"] is False
    assert d_kwargs["min_book_spread_bps"] == pytest.approx(2.5)
    assert d_kwargs["hip3_min_book_spread_bps"] == pytest.approx(2.5)
    assert len(calls) == 2
    assert calls[0].min_book_spread_bps == pytest.approx(2.5)
