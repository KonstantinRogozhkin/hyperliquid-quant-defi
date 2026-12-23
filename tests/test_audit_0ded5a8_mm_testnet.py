"""Regression tests for Audit 0ded5a8 remediation (P2 #8 MM v3/T-KAN/HIP-3 + P2 #9 Testnet Executor).

Covers:
1. ``mm_calibration`` syncing its universe to active HIP-3 Growth Mode coins (skipping dropped
   compressed majors even when legacy ``HL_MM_CALIBRATION_COINS=BTC,ETH,SOL,HYPE`` is set),
   emitting non-null ``calibration_age_min``, real toxicity, ``is_growth_mode=True``, and
   ``>= 20`` causal out-of-sample ``warmup_ic_pairs``.
2. ``mm_paper_queue`` 100% HIP-3 Growth Mode exclusive filter (stopping negative-EV 1.50 bps
   HyperCore majors while allowing zero/rebate fee overrides), persisted
   ``RollingAlphaDecayMonitor`` + ``TemporalKANSplineForecaster`` producing non-zero causal
   ``tkan_alpha_ic`` & ``tkan_tilt_bps`` (and attenuating to ``0.0`` when IC decays),
   measured ``quote_lifetime_p50_ms <= 500 ms``, and ``run_mm_paper_ws_loop`` +
   ``CrossVenueLeadLagGuard`` + ``--persistent-ws`` CLI wiring.
3. Live Testnet ALO executor strict L2 liquidity filters (``spread > 15 bps`` ->
   ``testnet_l2_spread_exceeded``, top-5 bid/ask depth ``< $5,000`` ->
   ``testnet_l2_depth_insufficient``) while NEVER blocking reduce-only closes, default liquid
   stat-arb allowlist (``BTC,ETH,SOL,HYPE,ARB,OP,SUI,AVAX``), ``spot_usdc`` idle-capital
   deadlock diagnostics, and opt-in Testnet-only ``transfer_spot_usdc_to_perps`` hard-pinned
   to ``https://api.hyperliquid-testnet.xyz``.
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from hl_quant import hl_lob_tkan as tkan
from hl_quant import hl_mm_avellaneda_stoikov as mm
from hl_quant import hl_testnet_executor as ex
from hl_quant import hl_testnet_risk as risk
from hl_quant.apps.mm_paper import tick as mm_paper_tick_app

ROOT = Path(__file__).resolve().parents[1]


def _load_script(rel_path: str, module_name: str):
    path = ROOT / rel_path
    spec = importlib.util.spec_from_file_location(module_name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_synthetic_hip3_ticks(
    coin: str,
    *,
    base_px: float = 50.0,
    start_ms: int = 1_780_000_000_000,
    n_ticks: int = 90,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate causal synthetic L2 + trades streams with positive imbalance->+5s return IC."""
    rng = np.random.default_rng(42)
    ts = start_ms + np.arange(n_ticks, dtype=np.int64) * 1_000
    imb = np.sin(np.linspace(0.0, 6.0 * np.pi, n_ticks)) * 0.75 + rng.normal(0.0, 0.05, n_ticks)
    imb = np.clip(imb, -0.95, 0.95)

    # Future mid moves in the direction of current imbalance over +5s (strictly causal)
    mids = np.empty(n_ticks, dtype=np.float64)
    mids[0] = base_px
    for i in range(1, n_ticks):
        lag_imb = imb[max(0, i - 1)]
        step_bps = 1.8 * lag_imb + float(rng.normal(0.0, 0.15))
        mids[i] = mids[i - 1] * (1.0 + step_bps / 10_000.0)

    half_spread = mids * (3.5 / 10_000.0)
    bb = mids - half_spread
    ba = mids + half_spread
    bid_sz1 = np.where(imb >= 0.0, 10.0 * (1.0 + imb), 10.0 * (1.0 - abs(imb) * 0.7))
    ask_sz1 = np.where(imb >= 0.0, 10.0 * (1.0 - imb * 0.7), 10.0 * (1.0 + abs(imb)))
    l2_df = pd.DataFrame(
        {
            "coin": coin,
            "book_time_ms": ts,
            "recv_ms": ts + 10,
            "best_bid": bb,
            "best_ask": ba,
            "mid": mids,
            "spread_bps": (ba - bb) / mids * 10_000.0,
            "bid_sz1": bid_sz1,
            "ask_sz1": ask_sz1,
            "imbalance5": imb,
        }
    )

    tr_rows = []
    for idx in range(5, n_ticks - 10, 2):
        side = "B" if idx % 4 == 1 else "A"
        depth_bps = float(1.5 + (idx % 5) * 1.2)
        px = mids[idx] * (1.0 + (depth_bps / 10_000.0 if side == "B" else -depth_bps / 10_000.0))
        tr_rows.append(
            {
                "coin": coin,
                "trade_time_ms": int(ts[idx] + 250),
                "recv_ms": int(ts[idx] + 260),
                "side": side,
                "px": float(px),
                "sz": 2.0,
                "notional_usd": float(2.0 * px),
            }
        )
    tr_df = pd.DataFrame(tr_rows)
    return l2_df, tr_df


def _make_fitted_predictive_tkan(coin: str, *, base_px: float = 50.0) -> tuple[tkan.TemporalKANSplineForecaster, list[list[float]]]:
    l2_df, _ = _make_synthetic_hip3_ticks(coin, base_px=base_px, n_ticks=120)
    cal_cli = _load_script("scripts/analytics/run_hl_mm_calibration.py", "run_hl_mm_calibration_tkan_helper")
    model_dict = cal_cli._fit_coin_tkan_model(l2_df)
    assert model_dict is not None
    fc = tkan.TemporalKANSplineForecaster.from_dict(model_dict)
    pairs = list(model_dict.get("warmup_ic_pairs") or [])
    return fc, pairs


# ---------------------------------------------------------------------------
# 1. MM v3 + T-KAN + HIP-3 Growth Mode Calibration Sync (P2 #8)
# ---------------------------------------------------------------------------


def test_mm_calibration_syncs_active_hip3_growth_universe_and_skips_dropped_majors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cal_cli = _load_script("scripts/analytics/run_hl_mm_calibration.py", "run_hl_mm_calibration_sync_test")
    capture_dir = tmp_path / "hl_mm_calibration"
    paper_dir = tmp_path / "hl_mm_paper_queue"
    paper_dir.mkdir(parents=True, exist_ok=True)
    (paper_dir / "summary.json").write_text(
        json.dumps(
            {
                "summaries": {
                    "io:NBIS": {"coin": "io:NBIS", "halt_reason": ""},
                    "io:DRAM": {"coin": "io:DRAM", "halt_reason": ""},
                    "xyz:SOXL": {"coin": "xyz:SOXL", "halt_reason": ""},
                    "io:SKHX": {"coin": "io:SKHX", "halt_reason": ""},
                    "BTC": {"coin": "BTC", "halt_reason": "dropped_from_universe_unwind"},
                    "ETH": {"coin": "ETH", "halt_reason": "non_hip3_growth_fee_excluded:maker_fee_bps=1.5"},
                }
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr(
        cal_cli.mm,
        "discover_mm_target_coins",
        lambda *_a, **_kw: ("xyz:ANT", "io:NBIS", "xyz:TSLA"),
    )

    resolved_auto = cal_cli.resolve_calibration_coins(
        "AUTO",
        capture_dir=capture_dir,
        hip3_growth_mode=True,
        sync_paper_universe=True,
    )
    assert resolved_auto[:4] == ["io:NBIS", "io:DRAM", "xyz:SOXL", "io:SKHX"]
    assert "xyz:ANT" in resolved_auto
    assert "xyz:TSLA" in resolved_auto
    assert all(mm.is_hip3_growth_market(c) for c in resolved_auto)
    for dropped in ("BTC", "ETH", "SOL", "HYPE"):
        assert dropped not in resolved_auto

    # Legacy env default "BTC,ETH,SOL,HYPE" must ALSO redirect to active HIP-3 Growth Mode coins
    resolved_legacy_env = cal_cli.resolve_calibration_coins(
        "BTC,ETH,SOL,HYPE",
        capture_dir=capture_dir,
        hip3_growth_mode=True,
        sync_paper_universe=True,
    )
    assert resolved_legacy_env == resolved_auto

    # Explicit opt-out (--no-sync-paper-universe) respects explicit coins
    resolved_explicit = cal_cli.resolve_calibration_coins(
        "BTC,ETH",
        capture_dir=capture_dir,
        hip3_growth_mode=True,
        sync_paper_universe=False,
    )
    assert resolved_explicit == ["BTC", "ETH"]


def test_mm_calibration_hip3_coins_produce_non_null_age_real_toxicity_and_tkan_warmup_pairs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cal_cli = _load_script("scripts/analytics/run_hl_mm_calibration.py", "run_hl_mm_calibration_hip3_e2e")
    capture_dir = tmp_path / "hl_mm_calibration"
    capture_dir.mkdir(parents=True, exist_ok=True)
    paper_dir = tmp_path / "hl_mm_paper_queue"
    paper_dir.mkdir(parents=True, exist_ok=True)
    (paper_dir / "summary.json").write_text(
        json.dumps(
            {
                "summaries": {
                    "io:NBIS": {"coin": "io:NBIS", "halt_reason": ""},
                    "xyz:SOXL": {"coin": "xyz:SOXL", "halt_reason": ""},
                    "BTC": {"coin": "BTC", "halt_reason": "dropped_from_universe_unwind"},
                }
            }
        ),
        encoding="utf-8",
    )

    t0 = 1_780_000_000_000
    l2_nbis, tr_nbis = _make_synthetic_hip3_ticks("io:NBIS", base_px=45.0, start_ms=t0, n_ticks=90)
    l2_soxl, tr_soxl = _make_synthetic_hip3_ticks("xyz:SOXL", base_px=28.0, start_ms=t0, n_ticks=90)
    pd.concat([l2_nbis, l2_soxl], ignore_index=True).to_parquet(capture_dir / "l2_ticks.parquet", index=False)
    pd.concat([tr_nbis, tr_soxl], ignore_index=True).to_parquet(capture_dir / "trades.parquet", index=False)

    monkeypatch.setattr(
        cal_cli.mm,
        "discover_mm_target_coins",
        lambda *_a, **_kw: ("io:NBIS", "xyz:SOXL"),
    )

    runner = CliRunner()
    res = runner.invoke(
        cal_cli.app,
        [
            "--coins",
            "BTC,ETH,SOL,HYPE",
            "--reuse-existing",
            "--capture-dir",
            str(capture_dir),
            "--hip3-growth-mode",
            "--sync-paper-universe",
        ],
    )
    assert res.exit_code == 0, res.output

    cal_doc = json.loads((capture_dir / "calibration.json").read_text(encoding="utf-8"))
    assert set(cal_doc.keys()) == {"io:NBIS", "xyz:SOXL"}
    for coin in ("io:NBIS", "xyz:SOXL"):
        entry = cal_doc[coin]
        assert entry["is_growth_mode"] is True
        assert entry["maker_fee_bps"] == pytest.approx(0.30, abs=1e-6)
        assert entry["implied_min_half_spread_bps"] == round(
            float(entry["adverse_term_bps"]) + float(entry["maker_fee_bps"]), 2
        )
        assert isinstance(entry["toxicity_by_depth_bps"], dict)
        assert len(entry["toxicity_by_depth_bps"]) >= 1

    tkan_doc = json.loads((capture_dir / "tkan_models.json").read_text(encoding="utf-8"))
    assert set(tkan_doc.keys()) == {"io:NBIS", "xyz:SOXL"}
    for coin in ("io:NBIS", "xyz:SOXL"):
        assert len(tkan_doc[coin]["warmup_ic_pairs"]) >= 20

    # Paper tick consumes the freshly calibrated HIP-3 Growth Mode calibration & T-KAN artifacts cleanly
    cal_ts_ms = int(cal_doc["io:NBIS"]["observed_at_ms"])
    tick_res = mm.run_mm_paper_queue_tick(
        tmp_path,
        coins=("io:NBIS", "xyz:SOXL"),
        params=mm.ASParams.retargeted_hip3_growth(hip3_growth_only=True),
        snapshots={
            "io:NBIS": ([(44.98, 12.0), (44.96, 20.0)], [(45.02, 12.0), (45.04, 20.0)]),
            "xyz:SOXL": ([(27.98, 15.0), (27.96, 25.0)], [(28.02, 15.0), (28.04, 25.0)]),
        },
        now_ms=cal_ts_ms + 60_000,
    )
    for coin in ("io:NBIS", "xyz:SOXL"):
        s = tick_res["summaries"][coin]
        assert s["calibration_age_min"] is not None
        assert s["calibration_age_min"] == pytest.approx(1.0, abs=0.2)
        assert s["calibration_stale"] is False
        assert s["is_growth_mode"] is True
        assert s["tkan_weights_loaded"] is True
        assert s["calibrated_adverse_bps"] == pytest.approx(float(cal_doc[coin]["adverse_term_bps"]), abs=1e-4)


def test_mm_paper_queue_hip3_growth_exclusive_filter_and_zero_fee_override(tmp_path: Path) -> None:
    now_ms = 1_780_000_100_000
    hip3_book = mm.L2BookSnapshot(
        coin="io:NBIS",
        observed_ms=now_ms,
        best_bid=49.97,
        best_ask=50.03,
        bid_sz1=20.0,
        ask_sz1=20.0,
        imbalance5=0.0,
        mid_px=50.0,
        microprice=50.0,
        book_spread_bps=12.0,
    )
    btc_book = mm.L2BookSnapshot(
        coin="BTC",
        observed_ms=now_ms,
        best_bid=99_960.0,
        best_ask=100_040.0,
        bid_sz1=5.0,
        ask_sz1=5.0,
        imbalance5=0.0,
        mid_px=100_000.0,
        microprice=100_000.0,
        book_spread_bps=8.0,
    )
    hip3_spec = ex.AssetSpec(coin="io:NBIS", sz_decimals=2, max_leverage=10)
    btc_spec = ex.AssetSpec(coin="BTC", sz_decimals=5, max_leverage=40)

    params_hip3_only = mm.ASParams.retargeted_hip3_growth(hip3_growth_only=True)
    dec_btc_blocked = mm.compute_as_quotes(btc_book, btc_spec, inventory_sz=0.0, sigma_tau_bps=8.0, params=params_hip3_only)
    assert dec_btc_blocked.bid_px is None
    assert dec_btc_blocked.ask_px is None
    assert dec_btc_blocked.halt_reason.startswith("non_hip3_growth_fee_excluded:")

    dec_hip3_ok = mm.compute_as_quotes(hip3_book, hip3_spec, inventory_sz=0.0, sigma_tau_bps=8.0, params=params_hip3_only)
    assert dec_hip3_ok.bid_px is not None and dec_hip3_ok.ask_px is not None
    assert not dec_hip3_ok.halt_reason

    # Explicit zero/rebate standard HyperCore fee tier (maker_fee_bps <= 0.0) permits standard majors
    params_zero_fee = mm.ASParams(
        maker_fee_bps=0.0,
        hip3_growth_mode=True,
        hip3_growth_only=True,
        exclude_compressed_majors=False,
        min_book_spread_bps=2.5,
    )
    dec_btc_rebate = mm.compute_as_quotes(btc_book, btc_spec, inventory_sz=0.0, sigma_tau_bps=8.0, params=params_zero_fee)
    assert dec_btc_rebate.bid_px is not None and dec_btc_rebate.ask_px is not None
    assert not dec_btc_rebate.halt_reason

    # Paper queue tick enforces hip3_growth_only on mixed universe
    tick_res = mm.run_mm_paper_queue_tick(
        tmp_path,
        coins=("io:NBIS", "BTC"),
        params=params_hip3_only,
        snapshots={
            "io:NBIS": ([(49.97, 20.0)], [(50.03, 20.0)]),
            "BTC": ([(99_960.0, 5.0)], [(100_040.0, 5.0)]),
        },
        now_ms=now_ms,
    )
    assert tick_res["summaries"]["BTC"]["halt_reason"].startswith("non_hip3_growth_fee_excluded:")
    assert tick_res["summaries"]["BTC"]["is_growth_mode"] is False
    assert not tick_res["summaries"]["io:NBIS"]["halt_reason"]
    assert tick_res["summaries"]["io:NBIS"]["is_growth_mode"] is True

    # Offline fallback of discover_mm_target_coins with include_mid_liq_alts=False never leaks standard majors
    discovered = mm.discover_mm_target_coins(
        None,
        include_hip3_growth=True,
        include_mid_liq_alts=False,
    )
    assert discovered
    assert all(mm.is_hip3_growth_market(c) for c in discovered)


def test_tkan_monitor_and_weights_persist_across_ticks_and_attenuate_on_ic_decay(tmp_path: Path) -> None:
    coin = "io:NBIS"
    fc, warmup_pairs = _make_fitted_predictive_tkan(coin, base_px=50.0)
    assert len(warmup_pairs) >= 20

    # Persist model + positive-IC warmup pairs to hl_mm_calibration/tkan_models.json
    cal_dir = tmp_path / "hl_mm_calibration"
    cal_dir.mkdir(parents=True, exist_ok=True)
    model_doc = fc.to_dict()
    model_doc["warmup_ic_pairs"] = [[float(i) * 0.15, float(i) * 0.14] for i in range(-12, 13) if i != 0]
    tkan.save_tkan_models_atomic(cal_dir / "tkan_models.json", {coin: model_doc})

    t0 = 1_780_000_200_000
    params = mm.ASParams.retargeted_hip3_growth(hip3_growth_only=True)
    # Feed 6 rapid sub-second ticks with strong positive bid imbalance to fill lags=(0, 1, 4)
    offsets_ms = [0, 250, 500, 750, 1_000, 1_250]
    res = {}
    for idx, dt_ms in enumerate(offsets_ms):
        mid = 50.0 + idx * 0.002
        res = mm.run_mm_paper_queue_tick(
            tmp_path,
            coins=(coin,),
            params=params,
            out_subdir="hl_mm_paper_queue",
            snapshots={
                coin: (
                    [(mid - 0.02, 25.0), (mid - 0.04, 30.0)],
                    [(mid + 0.02, 3.0), (mid + 0.04, 4.0)],
                )
            },
            now_ms=t0 + dt_ms,
            quote_refresh_ms=250.0,
        )

    out_dir = tmp_path / "hl_mm_paper_queue"
    assert (out_dir / "tkan_monitor_state.json").is_file()
    assert (out_dir / "tkan_models.json").is_file()

    s = res["summaries"][coin]
    assert s["tkan_weights_loaded"] is True
    assert s["tkan_alpha_ic"] > 0.10
    assert abs(s["tkan_tilt_bps"]) > 0.0
    assert s["quote_lifetime_p50_ms"] <= 500.0

    # Fresh invocation using only persisted disk state retains non-zero IC & tilt
    res_next = mm.run_mm_paper_queue_tick(
        tmp_path,
        coins=(coin,),
        params=params,
        out_subdir="hl_mm_paper_queue",
        snapshots={
            coin: (
                [(50.01 - 0.02, 25.0), (50.01 - 0.04, 30.0)],
                [(50.01 + 0.02, 3.0), (50.01 + 0.04, 4.0)],
            )
        },
        now_ms=t0 + 1_500,
        quote_refresh_ms=250.0,
    )
    s_next = res_next["summaries"][coin]
    assert s_next["tkan_alpha_ic"] > 0.10
    assert abs(s_next["tkan_tilt_bps"]) > 0.0

    # When IC decays (anti-correlated realizations), tilt smoothly attenuates to 0.0
    decayed_mon = tkan.RollingAlphaDecayMonitor(window_size=50, min_samples=20)
    for i in range(-15, 16):
        if i != 0:
            decayed_mon.update(float(i) * 0.2, -float(i) * 0.2)
    tkan.save_alpha_decay_monitors_atomic(out_dir / "tkan_monitor_state.json", {coin: decayed_mon})
    # Also replace summary tkan_state monitor so persisted decayed monitor wins cleanly
    sum_path = out_dir / "summary.json"
    doc = json.loads(sum_path.read_text(encoding="utf-8"))
    doc["summaries"][coin]["tkan_state"]["monitor"] = decayed_mon.to_dict()
    sum_path.write_text(json.dumps(doc), encoding="utf-8")

    res_decayed = mm.run_mm_paper_queue_tick(
        tmp_path,
        coins=(coin,),
        params=params,
        out_subdir="hl_mm_paper_queue",
        snapshots={
            coin: (
                [(50.01 - 0.02, 25.0), (50.01 - 0.04, 30.0)],
                [(50.01 + 0.02, 3.0), (50.01 + 0.04, 4.0)],
            )
        },
        now_ms=t0 + 1_750,
        quote_refresh_ms=250.0,
    )
    s_dec = res_decayed["summaries"][coin]
    assert s_dec["tkan_alpha_ic"] <= 0.0
    assert s_dec["tkan_tilt_bps"] == 0.0


def test_quote_lifetime_sub_500ms_and_persistent_ws_loop_with_lead_lag_guard(tmp_path: Path) -> None:
    coin = "io:NBIS"
    t0 = 1_780_000_300_000
    fc, _ = _make_fitted_predictive_tkan(coin, base_px=50.0)
    cal_dir = tmp_path / "hl_mm_calibration"
    cal_dir.mkdir(parents=True, exist_ok=True)
    model_doc = fc.to_dict()
    model_doc["warmup_ic_pairs"] = [[float(i) * 0.15, float(i) * 0.15] for i in range(-12, 13) if i != 0]
    tkan.save_tkan_models_atomic(cal_dir / "tkan_models.json", {coin: model_doc})

    # Pre-seed CrossVenueLeadLagGuard with established basis=0, then inject sharp +25 bps reference jump
    guard = mm.CrossVenueLeadLagGuard(pull_threshold_bps=1.0)
    guard.load_state_dict({coin: {"basis_bps": 0.0, "last_update_ms": t0}})

    ws_messages: list[dict] = []
    for i in range(10):
        ts_i = t0 + i * 200
        mid_i = 50.0 + (0.001 if i < 7 else 0.015)
        ws_messages.append(
            {
                "channel": "l2Book",
                "data": {
                    "coin": coin,
                    "time": ts_i,
                    "levels": [
                        [{"px": f"{mid_i - 0.02:.4f}", "sz": "22.0"}, {"px": f"{mid_i - 0.04:.4f}", "sz": "30.0"}],
                        [{"px": f"{mid_i + 0.02:.4f}", "sz": "4.0"}, {"px": f"{mid_i + 0.04:.4f}", "sz": "6.0"}],
                    ],
                },
            }
        )
        if i == 5:
            ws_messages.append(
                {
                    "channel": "trades",
                    "data": [{"coin": coin, "side": "B", "px": f"{mid_i + 0.02:.4f}", "sz": "10.0", "time": ts_i + 50}],
                }
            )
    # Reference jump at tick 8 (+25 bps above HL mid) triggers CrossVenueLeadLagGuard defensive pull
    guard.update_reference(coin, t0 + 1_800, 50.14)

    ws_res = asyncio.run(
        mm.run_mm_paper_ws_loop(
            tmp_path,
            coins=(coin,),
            params=mm.ASParams.retargeted_hip3_growth(hip3_growth_only=True),
            quote_refresh_ms=250.0,
            state_flush_sec=0.5,
            strict_adverse_fills=True,
            lead_lag_guard=guard,
            ws_messages=ws_messages,
        )
    )
    assert ws_res["mode"] == "paper_ws"
    assert ws_res["strict_adverse_fills"] is True
    assert ws_res["ticks_processed"] >= 10
    assert ws_res["flushes_completed"] >= 1
    s = ws_res["summaries"][coin]
    assert s["quote_lifetime_p50_ms"] <= 500.0
    assert s["quote_lifetime_p50_ms"] < 30_000.0
    assert s["lead_pulls_count"] >= 1
    assert s["tkan_weights_loaded"] is True
    assert (tmp_path / "hl_mm_paper_queue" / "summary.json").is_file()
    assert (tmp_path / "hl_mm_paper_queue" / "tkan_monitor_state.json").is_file()
    assert (tmp_path / "hl_mm_paper_queue" / "tkan_models.json").is_file()

    # CLI --persistent-ws routing check (offline)
    paper_cli = _load_script("scripts/analytics/run_hl_mm_paper_tick.py", "run_hl_mm_paper_tick_ws_cli")
    captured: dict[str, object] = {}

    async def _fake_ws_loop(data_root: Path, **kwargs: object) -> dict[str, object]:
        captured.update(kwargs)
        return {"equity_usd": 10_000.0, "summaries": {coin: {"quote_lifetime_p50_ms": 250.0}}}

    runner = CliRunner()
    with (
        patch.object(mm_paper_tick_app, "_fetch_hip3_markets_safe", return_value=[]),
        patch.object(mm_paper_tick_app, "fetch_cex_bbo_mids", return_value={}),
        patch.object(mm_paper_tick_app, "fetch_hip3_lead_reference_mids", return_value={coin: 50.0}),
        patch.object(mm_paper_tick_app, "fetch_mm_funding_apr_by_coin", return_value={}),
        patch.object(paper_cli.mm, "fetch_deribit_btc_dvol", return_value=(None, None)),
        patch.object(paper_cli.mm, "run_mm_paper_ws_loop", side_effect=_fake_ws_loop),
    ):
        cli_res = runner.invoke(
            paper_cli.app,
            [
                "--data-root",
                str(tmp_path),
                "--coins",
                coin,
                "--persistent-ws",
                "--ws-duration-sec",
                "5",
                "--quote-refresh-ms",
                "250",
            ],
        )
    assert cli_res.exit_code == 0, cli_res.output
    assert captured["coins"] == (coin,)
    assert captured["quote_refresh_ms"] == 250.0
    assert isinstance(captured["params"], mm.ASParams)
    assert captured["params"].hip3_growth_only is True

    # Hot-loop latency & is_growth_mode rate-limit accounting invariants
    p50_limit_us = 50.0 if os.environ.get("CI") else 20.0
    assert mm.benchmark_tick_to_quote_latency(iterations=1_000)["p50_us"] < p50_limit_us
    assert mm.benchmark_tkan_tick_to_quote_latency(iterations=1_000)["p50_us"] < p50_limit_us
    std_iv = mm.compute_adaptive_action_interval_ms(250, api_reqs=100, volume_usd=500.0, is_growth_mode=False)
    growth_iv = mm.compute_adaptive_action_interval_ms(250, api_reqs=100, volume_usd=500.0, is_growth_mode=True)
    assert growth_iv > std_iv


# ---------------------------------------------------------------------------
# 2. Live Testnet ALO Executor Hardening (P2 #9)
# ---------------------------------------------------------------------------


def test_testnet_l2_liquidity_filter_rejects_wide_spread_and_thin_depth_but_allows_reduce_only(
    tmp_path: Path,
) -> None:
    now = 1_780_000_400_000
    meta = {
        "BTC": ex.AssetSpec("BTC", sz_decimals=5, max_leverage=40),
        "ETH": ex.AssetSpec("ETH", sz_decimals=4, max_leverage=25),
        "SOL": ex.AssetSpec("SOL", sz_decimals=2, max_leverage=20),
        "HYPE": ex.AssetSpec("HYPE", sz_decimals=2, max_leverage=10),
        "WLFI": ex.AssetSpec("WLFI", sz_decimals=0, max_leverage=5),
    }
    bbo = {
        "BTC": (99_990.0, 100_010.0, now),   # 2.0 bps <= 15 bps (PASS)
        "ETH": (2_997.0, 3_003.0, now),      # 20.0 bps > 15 bps (REJECT spread)
        "SOL": (99.98, 100.02, now),         # 4.0 bps, thin bid depth (REJECT depth)
        "HYPE": (19.996, 20.004, now),       # 4.0 bps, thin ask depth (REJECT depth)
        "WLFI": (0.996, 1.004, now),         # 80.0 bps + thin depth, BUT held -> reduce-only unwind MUST pass!
    }
    depth = {
        "BTC": (50_000.0, 50_000.0),
        "ETH": (50_000.0, 50_000.0),
        "SOL": (2_000.0, 25_000.0),          # bid < $5,000
        "HYPE": (25_000.0, 3_500.0),         # ask < $5,000
        "WLFI": (400.0, 400.0),              # both < $5,000
    }
    limits = ex.RiskLimits(allowed_entry_coins=ex.DEFAULT_TESTNET_LIQUID_ALLOWLIST)
    assert limits.max_entry_spread_bps == 15.0
    assert limits.min_entry_top5_depth_usd == 5_000.0

    # Direct filter check
    rej = ex.evaluate_testnet_l2_liquidity_filters(bbo, limits, book_depth_usd=depth)
    assert "BTC" not in rej
    assert rej["ETH"] == ["testnet_l2_spread_exceeded"]
    assert rej["SOL"] == ["testnet_l2_depth_insufficient"]
    assert rej["HYPE"] == ["testnet_l2_depth_insufficient"]
    assert set(rej["WLFI"]) == {"testnet_l2_spread_exceeded", "testnet_l2_depth_insufficient"}

    # Full rebalance cycle with pre-existing WLFI position + opening targets across all 4 liquid names
    acct = ex.AccountSnapshot(
        equity_usd=10_000.0,
        free_margin_usd=9_500.0,
        positions_sz={"WLFI": 200.0},
        open_orders=[],
        observed_at_ms=now,
        position_notional_usd={"WLFI": 200.0},
    )
    adapter = ex.DryRunAdapter()
    audit_path = tmp_path / "audit.jsonl"
    res = ex.execute_rebalance_cycle(
        acct,
        {"BTC": 0.10, "ETH": -0.08, "SOL": 0.05, "HYPE": -0.05},
        meta,
        bbo,
        adapter,
        limits=limits,
        book_depth_usd=depth,
        audit_log_path=audit_path,
        now_ms=now,
    )
    assert res["status"] == "ok"
    placed_by_coin = {o["coin"]: o for o in adapter.placed}
    # BTC passes all checks; ETH/SOL/HYPE are blocked from opening
    assert "BTC" in placed_by_coin and placed_by_coin["BTC"]["reduce_only"] is False
    for blocked_coin in ("ETH", "SOL", "HYPE"):
        assert blocked_coin not in placed_by_coin
    # Pre-existing WLFI MUST still be flattened via reduce_only=True despite wide spread, thin depth, and allowlist!
    assert "WLFI" in placed_by_coin
    assert placed_by_coin["WLFI"]["side"] == "sell"
    assert placed_by_coin["WLFI"]["reduce_only"] is True

    # Diagnostics & audit trail record explicit L2 rejection codes
    assert res["l2_liquidity_rejections"]["ETH"] == ["testnet_l2_spread_exceeded"]
    assert res["l2_liquidity_rejections"]["SOL"] == ["testnet_l2_depth_insufficient"]
    assert res["l2_liquidity_rejections"]["HYPE"] == ["testnet_l2_depth_insufficient"]
    assert "testnet_universe_not_allowlisted" in res["rejection_reasons"]["WLFI"]

    audit_rec = json.loads(audit_path.read_text(encoding="utf-8").strip().splitlines()[-1])
    assert audit_rec["l2_liquidity_rejections"]["ETH"] == ["testnet_l2_spread_exceeded"]
    assert audit_rec["l2_liquidity_rejections"]["SOL"] == ["testnet_l2_depth_insufficient"]


def test_testnet_default_liquid_stat_arb_allowlist_blocks_illiquid_alts_and_unwinds_existing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert ex.DEFAULT_TESTNET_LIQUID_ALLOWLIST == ("BTC", "ETH", "SOL", "HYPE", "ARB", "OP", "SUI", "AVAX")
    runner_mod = _load_script("scripts/analytics/run_hl_testnet_executor.py", "run_hl_testnet_executor_allowlist_test")
    monkeypatch.delenv("HL_TESTNET_ALLOW_COINS", raising=False)
    monkeypatch.delenv("HL_TESTNET_ACCOUNT_ADDRESS", raising=False)
    monkeypatch.delenv("HL_TESTNET_PRIVATE_KEY", raising=False)

    now = int(1_780_000_500_000)
    coins = ("BTC", "ETH", "WLFI", "TRUMP", "SKY", "XMR", "PONS", "VVV")
    meta = {c: ex.AssetSpec(c, sz_decimals=2 if c in {"ETH", "XMR"} else (5 if c == "BTC" else 0), max_leverage=10) for c in coins}
    px_map = {"BTC": 100_000.0, "ETH": 3_000.0, "WLFI": 1.0, "TRUMP": 12.0, "SKY": 0.08, "XMR": 180.0, "PONS": 0.5, "VVV": 4.0}
    book_tops = {c: (px * 0.9998, px * 1.0002, now) for c, px in px_map.items()}
    bbo = dict(book_tops)
    depth = {c: (50_000.0, 50_000.0) for c in coins}
    ctxs = {
        c: SimpleNamespace(
            oracle_px=px,
            mark_px=px,
            funding_apr_pct=5.0,
            premium_bps=1.0,
            day_ntl_vlm_usd=200_000_000.0,
            open_interest_usd=80_000_000.0,
        )
        for c, px in px_map.items()
    }
    held_acct = ex.AccountSnapshot(
        equity_usd=10_000.0,
        free_margin_usd=9_500.0,
        positions_sz={"WLFI": 150.0},
        open_orders=[],
        observed_at_ms=now,
        position_notional_usd={"WLFI": 150.0},
    )

    monkeypatch.setenv("HL_TESTNET_ACCOUNT_ADDRESS", "0x" + "1" * 40)
    cli = CliRunner()
    with (
        patch.object(ex, "fetch_testnet_meta", return_value=meta),
        patch.object(ex, "fetch_testnet_account", return_value=held_acct),
        patch.object(ex, "fetch_testnet_book_tops_and_depth", return_value=(book_tops, depth)),
        patch.object(ex, "two_sided_bbo", return_value=bbo),
        patch.object(ex, "fetch_testnet_funding_apr", return_value={c: 5.0 for c in coins}),
        patch.object(runner_mod.risk, "fetch_testnet_asset_ctxs", return_value=ctxs),
        patch.object(runner_mod.pta, "fetch_all_user_ledger_updates", return_value=[]),
        patch.object(runner_mod.pta, "net_external_usdc_flow_usd", return_value=None),
        patch.object(runner_mod.time, "time", return_value=now / 1000.0),
    ):
        res = cli.invoke(
            runner_mod.app,
            [
                "--targets",
                "BTC=0.05,ETH=-0.05,WLFI=0.05,TRUMP=-0.05,SKY=0.05,XMR=-0.05,PONS=0.05,VVV=-0.05",
                "--hwm-state",
                str(tmp_path / "hwm.json"),
                "--mm-audit-log",
                str(tmp_path / "mm.jsonl"),
                "--onchain-events-json",
                str(tmp_path / "onchain.json"),
            ],
        )
    assert res.exit_code == 0, res.output
    payload = json.loads(res.output)
    assert payload["status"] == "ok"
    assert set(payload["target_weights"].keys()) == {"BTC", "ETH"}
    for illiquid in ("WLFI", "TRUMP", "SKY", "XMR", "PONS", "VVV"):
        assert illiquid in payload["allowlist_blocked_coins"]
    sample_by_coin = {o["coin"]: o for o in payload["sample_orders"]}
    assert "BTC" in sample_by_coin and sample_by_coin["BTC"]["reduce_only"] is False
    assert "ETH" in sample_by_coin and sample_by_coin["ETH"]["reduce_only"] is False
    # Pre-existing WLFI position MUST still be flattened via reduce-only sell!
    assert "WLFI" in sample_by_coin
    assert sample_by_coin["WLFI"]["side"] == "sell"
    assert sample_by_coin["WLFI"]["reduce_only"] is True
    for illiquid in ("TRUMP", "SKY", "XMR", "PONS", "VVV"):
        assert illiquid not in sample_by_coin


def test_testnet_spot_usdc_deadlock_detection_and_opt_in_testnet_only_transfer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    now = 1_780_000_600_000
    deadlock_acct = ex.AccountSnapshot(
        equity_usd=937.56,
        free_margin_usd=0.0,
        positions_sz={},
        open_orders=[],
        observed_at_ms=now,
        perps_equity_usd=0.0,
        is_unified=False,
        spot_usdc_usd=937.56,
        spot_usdc_hold_usd=0.0,
    )

    # 1) Explicit deadlock diagnostics in executor & risk snapshot
    diag = ex.diagnose_spot_to_perp_collateral(deadlock_acct, min_perps_equity_usd=50.0, spot_buffer_usd=10.0)
    assert diag["spot_to_perp_transfer_needed"] is True
    assert diag["perps_equity_usd"] == 0.0
    assert diag["available_spot_usdc_usd"] == pytest.approx(937.56, abs=1e-4)
    assert diag["recommended_transfer_usd"] == pytest.approx(927.56, abs=1e-4)

    snap = risk.build_risk_snapshot(
        deadlock_acct,
        high_water_mark_usd=1_000.0,
        asset_ctxs={},
        book_sides={},
        now_ms=now,
    )
    assert snap["perps_equity_usd"] == 0.0
    assert snap["spot_usdc_usd"] == pytest.approx(937.56, abs=1e-4)
    assert snap["available_spot_usdc_usd"] == pytest.approx(937.56, abs=1e-4)
    assert snap["spot_to_perp_transfer_needed"] is True
    assert snap["recommended_spot_to_perp_transfer_usd"] == pytest.approx(927.56, abs=1e-4)

    # 2) DryRunAdapter is a strict no-op
    dry = ex.DryRunAdapter()
    dry_res = dry.transfer_spot_usdc_to_perps(927.56, available_spot_usdc_usd=937.56, spot_buffer_usd=10.0)
    assert dry_res["mode"] == "dry_run"
    assert dry_res["transferred"] is False
    assert dry_res["testnet_url"] == ex.TESTNET_API_URL

    # 3) HyperliquidTestnetSDKAdapter.transfer_spot_usdc_to_perps is hard-pinned to TESTNET_API_URL
    transfers_called: list[tuple[float, bool]] = []

    class _FakeExchange:
        def __init__(self, base_url: str) -> None:
            self.base_url = base_url

        def usd_class_transfer(self, amount: float, to_perp: bool) -> dict:
            transfers_called.append((amount, to_perp))
            return {"status": "ok"}

    sdk_adapter = ex.HyperliquidTestnetSDKAdapter.__new__(ex.HyperliquidTestnetSDKAdapter)
    sdk_adapter.api_url = ex.TESTNET_API_URL
    sdk_adapter._exchange = _FakeExchange(ex.TESTNET_API_URL)

    ok_res = sdk_adapter.transfer_spot_usdc_to_perps(950.0, available_spot_usdc_usd=937.56, spot_buffer_usd=10.0)
    assert ok_res["transferred"] is True
    assert ok_res["status"] == "ok"
    assert ok_res["testnet_url"] == ex.TESTNET_API_URL
    assert ok_res["amount_usd"] == pytest.approx(927.56, abs=1e-4)
    assert transfers_called == [(927.56, True)]

    # Mutating api_url or _exchange.base_url off Testnet MUST fail closed with ValueError!
    sdk_bad_url = ex.HyperliquidTestnetSDKAdapter.__new__(ex.HyperliquidTestnetSDKAdapter)
    sdk_bad_url.api_url = "https://api.hyperliquid.xyz"
    sdk_bad_url._exchange = _FakeExchange(ex.TESTNET_API_URL)
    with pytest.raises(ValueError, match="hard-pinned"):
        sdk_bad_url.transfer_spot_usdc_to_perps(100.0, available_spot_usdc_usd=500.0)

    sdk_bad_exch = ex.HyperliquidTestnetSDKAdapter.__new__(ex.HyperliquidTestnetSDKAdapter)
    sdk_bad_exch.api_url = ex.TESTNET_API_URL
    sdk_bad_exch._exchange = _FakeExchange("https://api.hyperliquid.xyz")
    with pytest.raises(ValueError, match="hard-pinned"):
        sdk_bad_exch.transfer_spot_usdc_to_perps(100.0, available_spot_usdc_usd=500.0)

    # 4) CLI default (HL_TESTNET_AUTO_TRANSFER_SPOT_USDC unset) NEVER transfers; opt-in transfers + audits!
    runner_mod = _load_script("scripts/analytics/run_hl_testnet_executor.py", "run_hl_testnet_executor_spot_xfer")
    monkeypatch.delenv("HL_TESTNET_AUTO_TRANSFER_SPOT_USDC", raising=False)
    monkeypatch.setenv("HL_TESTNET_ACCOUNT_ADDRESS", "0x" + "3" * 40)
    monkeypatch.setenv("HL_TESTNET_PRIVATE_KEY", "0x" + "a" * 64)

    funded_acct = ex.AccountSnapshot(
        equity_usd=937.56,
        free_margin_usd=927.56,
        positions_sz={},
        open_orders=[],
        observed_at_ms=now,
        perps_equity_usd=927.56,
        is_unified=False,
        spot_usdc_usd=10.0,
        spot_usdc_hold_usd=0.0,
    )
    meta = {"BTC": ex.AssetSpec("BTC", sz_decimals=5, max_leverage=40), "ETH": ex.AssetSpec("ETH", sz_decimals=4, max_leverage=25)}
    book_tops = {"BTC": (99_990.0, 100_010.0, now), "ETH": (2_999.0, 3_001.0, now)}
    depth = {"BTC": (50_000.0, 50_000.0), "ETH": (50_000.0, 50_000.0)}
    ctxs = {
        "BTC": SimpleNamespace(oracle_px=100_000.0, mark_px=100_000.0, funding_apr_pct=5.0, premium_bps=1.0, day_ntl_vlm_usd=5e8, open_interest_usd=2e8),
        "ETH": SimpleNamespace(oracle_px=3_000.0, mark_px=3_000.0, funding_apr_pct=5.0, premium_bps=1.0, day_ntl_vlm_usd=5e8, open_interest_usd=2e8),
    }

    cli = CliRunner()
    with (
        patch.object(ex, "fetch_testnet_meta", return_value=meta),
        patch.object(ex, "fetch_testnet_account", return_value=deadlock_acct),
        patch.object(ex, "fetch_testnet_book_tops_and_depth", return_value=(book_tops, depth)),
        patch.object(ex, "two_sided_bbo", return_value=book_tops),
        patch.object(ex, "fetch_testnet_funding_apr", return_value={"BTC": 5.0, "ETH": 5.0}),
        patch.object(runner_mod.risk, "fetch_testnet_asset_ctxs", return_value=ctxs),
        patch.object(runner_mod.pta, "fetch_all_user_ledger_updates", return_value=[]),
        patch.object(runner_mod.pta, "net_external_usdc_flow_usd", return_value=None),
        patch.object(runner_mod.time, "time", return_value=now / 1000.0),
    ):
        res_default = cli.invoke(
            runner_mod.app,
            [
                "--targets",
                "BTC=0.05,ETH=-0.05",
                "--hwm-state",
                str(tmp_path / "hwm_default.json"),
                "--mm-audit-log",
                str(tmp_path / "mm.jsonl"),
                "--onchain-events-json",
                str(tmp_path / "onchain.json"),
            ],
        )
    assert res_default.exit_code == 0, res_default.output
    out_default = json.loads(res_default.output)
    assert out_default["spot_to_perp_transfer_needed"] is True
    assert out_default["available_spot_usdc_usd"] == pytest.approx(937.56, abs=1e-4)
    assert out_default["spot_transfer"] is None

    # Opt-in live Testnet transfer calls adapter.transfer_spot_usdc_to_perps, logs audit entry, and refreshes account
    class _FakeLiveAdapter(ex.DryRunAdapter):
        def __init__(self, _pk: str, _addr: str, **_kw: object) -> None:
            super().__init__()
            self.api_url = ex.TESTNET_API_URL
            self.transfer_calls: list[dict] = []

        def transfer_spot_usdc_to_perps(
            self,
            amount_usd: float,
            *,
            available_spot_usdc_usd: float | None = None,
            spot_buffer_usd: float = ex.DEFAULT_SPOT_USDC_BUFFER_USD,
        ) -> dict:
            rec = {
                "mode": "testnet_live",
                "action": "usdClassTransfer",
                "to_perp": True,
                "testnet_url": ex.TESTNET_API_URL,
                "amount_usd": round(amount_usd, 2),
                "available_spot_usdc_usd": available_spot_usdc_usd,
                "spot_buffer_usd": spot_buffer_usd,
                "status": "ok",
                "transferred": True,
            }
            self.transfer_calls.append(rec)
            return rec

    acct_calls = iter([deadlock_acct, funded_acct])
    audit_live = tmp_path / "live_audit.jsonl"
    monkeypatch.setenv("HL_ENABLE_TESTNET_EXECUTION", "true")
    with (
        patch.object(ex, "HyperliquidTestnetSDKAdapter", _FakeLiveAdapter),
        patch.object(ex, "fetch_testnet_meta", return_value=meta),
        patch.object(ex, "fetch_testnet_account", side_effect=lambda *_a, **_kw: next(acct_calls, funded_acct)),
        patch.object(ex, "fetch_testnet_book_tops_and_depth", return_value=(book_tops, depth)),
        patch.object(ex, "two_sided_bbo", return_value=book_tops),
        patch.object(ex, "fetch_testnet_funding_apr", return_value={"BTC": 5.0, "ETH": 5.0}),
        patch.object(runner_mod.risk, "fetch_testnet_asset_ctxs", return_value=ctxs),
        patch.object(runner_mod.pta, "fetch_all_user_ledger_updates", return_value=[]),
        patch.object(runner_mod.pta, "net_external_usdc_flow_usd", return_value=None),
        patch.object(ex, "reconcile_unhedged_leg_imbalance", return_value={"status": "balanced"}),
        patch.object(runner_mod.time, "time", return_value=now / 1000.0),
    ):
        res_optin = cli.invoke(
            runner_mod.app,
            [
                "--targets",
                "BTC=0.05,ETH=-0.05",
                "--execute-testnet",
                "--auto-transfer-spot-usdc",
                "--audit-log",
                str(audit_live),
                "--hwm-state",
                str(tmp_path / "hwm_live.json"),
                "--mm-audit-log",
                str(tmp_path / "mm.jsonl"),
                "--onchain-events-json",
                str(tmp_path / "onchain.json"),
            ],
        )
    assert res_optin.exit_code == 0, res_optin.output
    out_optin = json.loads(res_optin.output)
    assert out_optin["spot_transfer"]["transferred"] is True
    assert out_optin["spot_transfer"]["amount_usd"] == pytest.approx(927.56, abs=1e-4)
    assert out_optin["perps_equity_usd"] == pytest.approx(927.56, abs=1e-4)
    assert out_optin["spot_to_perp_transfer_needed"] is False
    # Dedicated transfer log holds transfer events; cycle audit log stays pure cycle schema!
    transfer_log = audit_live.with_name("hl_testnet_transfers.jsonl")
    assert transfer_log.is_file()
    transfer_events = [json.loads(ln) for ln in transfer_log.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert any(
        ev.get("event") == "spot_to_perp_collateral_transfer" and ev.get("transferred") is True
        for ev in transfer_events
    )
    audit_events = [json.loads(ln) for ln in audit_live.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert audit_events
    assert all(ev.get("event") != "spot_to_perp_collateral_transfer" for ev in audit_events)


# ---------------------------------------------------------------------------
# 3. Adversarial Security & Quant Review Regression Tests (H1, H5, M8, L5)
# ---------------------------------------------------------------------------


def test_h1_auto_transfer_blocked_by_circuit_breaker_drawdown_and_capital_floor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runner_mod = _load_script("scripts/analytics/run_hl_testnet_executor.py", "run_hl_testnet_executor_h1_gates")
    now = 1_780_000_700_000
    monkeypatch.setenv("HL_ENABLE_TESTNET_EXECUTION", "true")
    monkeypatch.setenv("HL_TESTNET_ACCOUNT_ADDRESS", "0x" + "4" * 40)
    monkeypatch.setenv("HL_TESTNET_PRIVATE_KEY", "0x" + "b" * 64)

    deadlock_acct = ex.AccountSnapshot(
        equity_usd=937.56,
        free_margin_usd=0.0,
        positions_sz={},
        open_orders=[],
        observed_at_ms=now,
        perps_equity_usd=0.0,
        is_unified=False,
        spot_usdc_usd=937.56,
        spot_usdc_hold_usd=0.0,
    )
    meta = {"BTC": ex.AssetSpec("BTC", sz_decimals=5, max_leverage=40), "ETH": ex.AssetSpec("ETH", sz_decimals=4, max_leverage=25)}
    book_tops = {"BTC": (99_990.0, 100_010.0, now), "ETH": (2_999.0, 3_001.0, now)}
    depth = {"BTC": (50_000.0, 50_000.0), "ETH": (50_000.0, 50_000.0)}
    ctxs = {
        "BTC": SimpleNamespace(oracle_px=100_000.0, mark_px=100_000.0, funding_apr_pct=5.0, premium_bps=1.0, day_ntl_vlm_usd=5e8, open_interest_usd=2e8),
        "ETH": SimpleNamespace(oracle_px=3_000.0, mark_px=3_000.0, funding_apr_pct=5.0, premium_bps=1.0, day_ntl_vlm_usd=5e8, open_interest_usd=2e8),
    }

    transfer_attempts: list[float] = []

    class _SpyAdapter(ex.DryRunAdapter):
        def __init__(self, _pk: str, _addr: str, **_kw: object) -> None:
            super().__init__()
            self.api_url = ex.TESTNET_API_URL

        def transfer_spot_usdc_to_perps(self, amount_usd: float, **_kw: object) -> dict:
            transfer_attempts.append(amount_usd)
            return {"mode": "testnet_live", "status": "ok", "transferred": True, "amount_usd": amount_usd}

    cli = CliRunner()

    def _invoke(sub_dir: Path, *, net_flow: float | None = None) -> dict:
        sub_dir.mkdir(parents=True, exist_ok=True)
        with (
            patch.object(ex, "HyperliquidTestnetSDKAdapter", _SpyAdapter),
            patch.object(ex, "fetch_testnet_meta", return_value=meta),
            patch.object(ex, "fetch_testnet_account", return_value=deadlock_acct),
            patch.object(ex, "fetch_testnet_book_tops_and_depth", return_value=(book_tops, depth)),
            patch.object(ex, "two_sided_bbo", return_value=book_tops),
            patch.object(ex, "fetch_testnet_funding_apr", return_value={"BTC": 5.0, "ETH": 5.0}),
            patch.object(runner_mod.risk, "fetch_testnet_asset_ctxs", return_value=ctxs),
            patch.object(runner_mod.pta, "fetch_all_user_ledger_updates", return_value=[]),
            patch.object(runner_mod.pta, "net_external_usdc_flow_usd", return_value=net_flow),
            patch.object(runner_mod.time, "time", return_value=now / 1000.0),
        ):
            res = cli.invoke(
                runner_mod.app,
                [
                    "--targets",
                    "BTC=0.05,ETH=-0.05",
                    "--execute-testnet",
                    "--auto-transfer-spot-usdc",
                    "--audit-log",
                    str(sub_dir / "hl_testnet_audit.jsonl"),
                    "--hwm-state",
                    str(sub_dir / "hwm.json"),
                    "--mm-audit-log",
                    str(sub_dir / "mm.jsonl"),
                    "--onchain-events-json",
                    str(sub_dir / "onchain.json"),
                ],
            )
        assert res.exit_code == 0, res.output
        return json.loads(res.output)

    # A) Active global circuit breaker MUST block auto-transfer
    cb_dir = tmp_path / "case_cb"
    cb_dir.mkdir(parents=True, exist_ok=True)
    (cb_dir / "circuit_breaker.json").write_text(
        json.dumps({"tripped": True, "severity": "halt", "reasons": [{"code": "h6_critical", "detail": "depeg"}]}),
        encoding="utf-8",
    )
    out_cb = _invoke(cb_dir)
    assert out_cb["spot_transfer"]["status"] == "blocked_by_risk_gate"
    assert out_cb["spot_transfer"]["transferred"] is False
    assert any(r.startswith("global_circuit_breaker:") for r in out_cb["spot_transfer"]["blocked_reasons"])
    assert transfer_attempts == []

    # B) Drawdown breach MUST block auto-transfer
    dd_dir = tmp_path / "case_dd"
    dd_dir.mkdir(parents=True, exist_ok=True)
    ex.save_high_water_mark(dd_dir / "hwm.json", 1_100.0)
    out_dd = _invoke(dd_dir)
    assert out_dd["spot_transfer"]["status"] == "blocked_by_risk_gate"
    assert out_dd["spot_transfer"]["transferred"] is False
    assert any(r.startswith("drawdown_limit:") for r in out_dd["spot_transfer"]["blocked_reasons"])
    assert transfer_attempts == []

    # C) Capital-floor breach MUST block auto-transfer
    cf_dir = tmp_path / "case_cf"
    cf_dir.mkdir(parents=True, exist_ok=True)
    ex.save_high_water_mark(cf_dir / "hwm.json", 937.56, net_external_flow_usd=1_200.0, last_equity_usd=937.56)
    out_cf = _invoke(cf_dir, net_flow=1_200.0)
    assert out_cf["spot_transfer"]["status"] == "blocked_by_risk_gate"
    assert out_cf["spot_transfer"]["transferred"] is False
    assert any(r.startswith("capital_floor:") for r in out_cf["spot_transfer"]["blocked_reasons"])
    assert transfer_attempts == []


def test_h1_auto_transfer_exception_redacted_and_never_aborts_reduce_only_unwind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runner_mod = _load_script("scripts/analytics/run_hl_testnet_executor.py", "run_hl_testnet_executor_h1_exc")
    now = 1_780_000_800_000
    secret_key = "0x" + "f" * 64
    wallet_addr = "0x" + "5" * 40
    monkeypatch.setenv("HL_ENABLE_TESTNET_EXECUTION", "true")
    monkeypatch.setenv("HL_TESTNET_ACCOUNT_ADDRESS", wallet_addr)
    monkeypatch.setenv("HL_TESTNET_PRIVATE_KEY", secret_key)

    acct_with_open_pos = ex.AccountSnapshot(
        equity_usd=937.56,
        free_margin_usd=0.0,
        positions_sz={"WLFI": 120.0},
        open_orders=[],
        observed_at_ms=now,
        position_notional_usd={"WLFI": 120.0},
        perps_equity_usd=0.0,
        is_unified=False,
        spot_usdc_usd=937.56,
        spot_usdc_hold_usd=0.0,
    )
    meta = {
        "BTC": ex.AssetSpec("BTC", sz_decimals=5, max_leverage=40),
        "WLFI": ex.AssetSpec("WLFI", sz_decimals=0, max_leverage=5),
    }
    book_tops = {"BTC": (99_990.0, 100_010.0, now), "WLFI": (0.998, 1.002, now)}
    depth = {"BTC": (50_000.0, 50_000.0), "WLFI": (500.0, 500.0)}
    ctxs = {
        "BTC": SimpleNamespace(oracle_px=100_000.0, mark_px=100_000.0, funding_apr_pct=5.0, premium_bps=1.0, day_ntl_vlm_usd=5e8, open_interest_usd=2e8),
        "WLFI": SimpleNamespace(oracle_px=1.0, mark_px=1.0, funding_apr_pct=5.0, premium_bps=1.0, day_ntl_vlm_usd=1e6, open_interest_usd=5e5),
    }

    placed_orders: list[dict] = []

    class _FailingTransferAdapter(ex.DryRunAdapter):
        def __init__(self, _pk: str, _addr: str, **_kw: object) -> None:
            super().__init__()
            self.api_url = ex.TESTNET_API_URL

        def transfer_spot_usdc_to_perps(self, _amount_usd: float, **_kw: object) -> dict:
            raise RuntimeError(f"agent wallet rejected usdClassTransfer key={secret_key} user={wallet_addr}")

        def place_alo_order(self, order: ex.PlannedOrder) -> dict:
            rec = super().place_alo_order(order)
            placed_orders.append(rec)
            return rec

    audit_path = tmp_path / "hl_testnet_audit.jsonl"
    cli = CliRunner()
    with (
        patch.object(ex, "HyperliquidTestnetSDKAdapter", _FailingTransferAdapter),
        patch.object(ex, "fetch_testnet_meta", return_value=meta),
        patch.object(ex, "fetch_testnet_account", return_value=acct_with_open_pos),
        patch.object(ex, "fetch_testnet_book_tops_and_depth", return_value=(book_tops, depth)),
        patch.object(ex, "two_sided_bbo", return_value=book_tops),
        patch.object(ex, "fetch_testnet_funding_apr", return_value={"BTC": 5.0, "WLFI": 5.0}),
        patch.object(runner_mod.risk, "fetch_testnet_asset_ctxs", return_value=ctxs),
        patch.object(runner_mod.pta, "fetch_all_user_ledger_updates", return_value=[]),
        patch.object(runner_mod.pta, "net_external_usdc_flow_usd", return_value=None),
        patch.object(ex, "reconcile_unhedged_leg_imbalance", return_value={"status": "balanced"}),
        patch.object(runner_mod.time, "time", return_value=now / 1000.0),
    ):
        res = cli.invoke(
            runner_mod.app,
            [
                "--targets",
                "BTC=0.05",
                "--execute-testnet",
                "--auto-transfer-spot-usdc",
                "--audit-log",
                str(audit_path),
                "--hwm-state",
                str(tmp_path / "hwm.json"),
                "--mm-audit-log",
                str(tmp_path / "mm.jsonl"),
                "--onchain-events-json",
                str(tmp_path / "onchain.json"),
            ],
        )
    assert res.exit_code == 0, res.output
    out = json.loads(res.output)
    assert out["spot_transfer"]["status"] == "error"
    assert out["spot_transfer"]["transferred"] is False
    assert secret_key not in out["spot_transfer"]["error"]
    assert "0x[REDACTED_KEY]" in out["spot_transfer"]["error"]
    # Protective reduce-only unwind on WLFI MUST still execute despite transfer failure!
    assert any(o["coin"] == "WLFI" and o["side"] == "sell" and o["reduce_only"] is True for o in placed_orders)
    # Dedicated transfer log holds the redacted error; cycle audit log remains pure cycle schema!
    transfer_log = audit_path.with_name("hl_testnet_transfers.jsonl")
    assert transfer_log.is_file()
    raw_xfer = transfer_log.read_text(encoding="utf-8")
    assert secret_key not in raw_xfer
    assert "spot_to_perp_collateral_transfer" in raw_xfer
    cycle_lines = [json.loads(ln) for ln in audit_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert cycle_lines and all(ev.get("event") != "spot_to_perp_collateral_transfer" for ev in cycle_lines)


def test_h1_reanchor_hwm_after_flatten_ignores_legacy_transfer_records(tmp_path: Path) -> None:
    hwm_path = tmp_path / "hwm.json"
    audit_path = tmp_path / "hl_testnet_audit.jsonl"
    now = 1_780_000_900_000
    t_start = now - 5 * 3_600_000
    ex.save_high_water_mark(hwm_path, 1_000.0)
    records = [
        {
            "ts_ms": t_start,
            "mode": "testnet_live",
            "status": "kill_switch_triggered",
            "derisk_mode": "flatten",
            "violations": ["drawdown_limit:20.00%>=5.00%"],
        },
        # Legacy trailing transfer record must be skipped defensively rather than breaking flatten streak
        {
            "ts_ms": now - 60_000,
            "mode": "testnet_live",
            "event": "spot_to_perp_collateral_transfer",
            "status": "ok",
            "transferred": True,
        },
    ]
    audit_path.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
    new_hwm, did_reanchor = ex.reanchor_hwm_after_flatten(
        hwm_path,
        audit_path,
        stored_hwm=1_000.0,
        oracle_equity_usd=800.0,
        gross_notional_usd=0.0,
        now_ms=now,
    )
    assert did_reanchor is True
    assert new_hwm == pytest.approx(800.0)


def test_h5_ws_loop_offloads_flush_via_to_thread_and_caps_ticks_parquet(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    coin = "io:NBIS"
    t0 = 1_780_001_000_000
    out_dir = tmp_path / "hl_mm_paper_queue"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Pre-seed ticks.parquet with 25 rows; max_tick_rows=10 MUST bound the output file to <= 10 rows
    seed_df = pd.DataFrame(
        [
            {"tick_ms": t0 - (25 - i) * 1_000, "observed_at_utc": "2026-01-01 00:00 UTC", "equity_usd": 10_000.0, "tick_pnl_usd": 0.0}
            for i in range(25)
        ]
    )
    seed_df.to_parquet(out_dir / "ticks.parquet", index=False)

    to_thread_calls: list[tuple[object, dict]] = []
    real_to_thread = asyncio.to_thread

    async def _spy_to_thread(fn, *args, **kwargs):
        to_thread_calls.append((fn, dict(kwargs)))
        return await real_to_thread(fn, *args, **kwargs)

    monkeypatch.setattr(asyncio, "to_thread", _spy_to_thread)

    ws_messages = [
        {
            "channel": "l2Book",
            "data": {
                "coin": coin,
                "time": t0 + i * 200,
                "levels": [
                    [{"px": "49.9800", "sz": "20.0"}],
                    [{"px": "50.0200", "sz": "20.0"}],
                ],
            },
        }
        for i in range(6)
    ]

    ws_res = asyncio.run(
        mm.run_mm_paper_ws_loop(
            tmp_path,
            coins=(coin,),
            params=mm.ASParams.retargeted_hip3_growth(hip3_growth_only=True),
            quote_refresh_ms=250.0,
            state_flush_sec=5.0,
            parquet_flush_sec=60.0,
            max_tick_rows=10,
            ws_messages=ws_messages,
        )
    )
    assert ws_res["flushes_completed"] >= 1
    assert ws_res["parquet_flushes_completed"] == 1
    # Verify disk flush ran off the asyncio event loop via asyncio.to_thread
    assert any(fn is mm._flush_mm_paper_state_atomic for fn, _ in to_thread_calls)
    assert any(kw.get("max_tick_rows") == 10 and kw.get("write_parquet") is True for _, kw in to_thread_calls)

    capped_df = pd.read_parquet(out_dir / "ticks.parquet")
    assert len(capped_df) == 10
    assert int(capped_df["tick_ms"].iloc[-1]) == t0 + 5 * 200


def test_m8_and_l5_ws_loop_volume_weighted_markouts_preserve_zero_and_apply_cal_adverse_cap(
    tmp_path: Path,
) -> None:
    coin = "io:NBIS"
    t0 = 1_780_001_100_000
    cal_dir = tmp_path / "hl_mm_calibration"
    cal_dir.mkdir(parents=True, exist_ok=True)
    # Calibrated adverse cap = 6.0 bps (> Fill #1 sweep of 4.5 bps, < Fill #2 sweep of 12.0 bps)
    (cal_dir / "calibration.json").write_text(
        json.dumps(
            {
                coin: {
                    "coin": coin,
                    "observed_at_ms": t0 - 60_000,
                    "adverse_term_bps": 6.0,
                    "maker_fee_bps": 0.3,
                    "implied_min_half_spread_bps": 6.3,
                    "empirical_sigma_tau_bps": 8.0,
                    "kappa_per_bp": 0.5,
                    "is_growth_mode": True,
                }
            }
        ),
        encoding="utf-8",
    )

    params = mm.ASParams.retargeted_hip3_growth(
        hip3_growth_only=True,
        min_half_spread_bps=3.0,
        max_quoting_half_spread_bps=25.0,
        base_order_usd=100.0,
    )

    def _book_msg(ts_ms: int, mid: float) -> dict:
        return {
            "channel": "l2Book",
            "data": {
                "coin": coin,
                "time": ts_ms,
                "levels": [
                    [{"px": f"{mid - 0.02:.4f}", "sz": "20.0"}],
                    [{"px": f"{mid + 0.02:.4f}", "sz": "20.0"}],
                ],
            },
        }

    # Tick 0 places resting quote at mid=50.0000;
    # Tick 1 sweeps DOWN -7.0 bps (Fill #1, adverse_cost=7.0 bps vs cal_adverse_cap=6.0 bps);
    # Tick 2 sweeps UP +15.0 bps (Fill #2, adverse_cost=15.0 bps)
    # Wait: test L5 directly too: make Fill #1 sweep -6.5 bps with cal_adverse_cap=8.0 bps so cal_adverse_cap actively floors it!
    (cal_dir / "calibration.json").write_text(
        json.dumps(
            {
                coin: {
                    "coin": coin,
                    "observed_at_ms": t0 - 60_000,
                    "adverse_term_bps": 8.0,
                    "maker_fee_bps": 0.3,
                    "implied_min_half_spread_bps": 8.3,
                    "empirical_sigma_tau_bps": 8.0,
                    "kappa_per_bp": 0.5,
                    "is_growth_mode": True,
                }
            }
        ),
        encoding="utf-8",
    )
    mid0 = 100.0
    mid1 = mid0 * (1.0 - 9.0 / 10_000.0)   # -9.0 bps down sweep -> hits resting bid (Fill #1)
    mid2 = mid1 * (1.0 + 18.0 / 10_000.0)  # +18.0 bps up sweep -> hits resting ask (Fill #2)

    ws_res = asyncio.run(
        mm.run_mm_paper_ws_loop(
            tmp_path,
            coins=(coin,),
            params=params,
            strict_adverse_fills=True,
            ws_messages=[_book_msg(t0, mid0), _book_msg(t0 + 200, mid1), _book_msg(t0 + 400, mid2)],
        )
    )
    s = ws_res["summaries"][coin]
    assert s["fills_count"] == 2
    # Fill #1 is ~$100 bid; post-fill quote recomputation enlarges the unloading ask to ~$150 (~$250 total).
    assert s["cum_fill_notional_usd"] == pytest.approx(250.0, abs=15.0)
    assert s["cum_fill_notional_usd"] > 0.0
    # Fill #2 alone has adverse=18.0 bps -> single-fill 1s markout = half_sp - 0.3 - 18*sqrt(0.2) ≈ half_sp - 8.35
    # Volume-weighted average of Fill #1 (adv=9.0) and Fill #2 (adv=18.0) has mean adv=13.5 bps!
    half_sp = float(s["avg_half_spread_bps"])
    single_fill2_60s = half_sp - 0.3 - 18.0 * math.sqrt(60.0 / 5.0)
    assert s["vw_markout_60s_bps"] > single_fill2_60s + 5.0  # strictly volume-weighted, NOT overwritten by Fill #2!
    # Also verify monotonic horizon decay 1s > 5s > 15s > 30s > 60s on adverse fills
    assert s["vw_markout_1s_bps"] > s["vw_markout_5s_bps"] > s["vw_markout_15s_bps"] > s["vw_markout_30s_bps"] > s["vw_markout_60s_bps"]

    # L5 check: when calibrated adverse_term_bps > abs(move_bps) on a sweep, cal_adverse_cap floors adverse_cost_bps
    l5_dir = tmp_path / "l5_check"
    (l5_dir / "hl_mm_calibration").mkdir(parents=True, exist_ok=True)
    (l5_dir / "hl_mm_calibration" / "calibration.json").write_text(
        json.dumps(
            {
                coin: {
                    "coin": coin,
                    "observed_at_ms": t0 - 60_000,
                    "adverse_term_bps": 12.0,
                    "maker_fee_bps": 0.3,
                    "implied_min_half_spread_bps": 4.0,
                    "empirical_sigma_tau_bps": 6.0,
                    "kappa_per_bp": 0.5,
                    "is_growth_mode": True,
                }
            }
        ),
        encoding="utf-8",
    )
    ws_l5 = asyncio.run(
        mm.run_mm_paper_ws_loop(
            l5_dir,
            coins=(coin,),
            params=params,
            strict_adverse_fills=True,
            ws_messages=[_book_msg(t0, 100.0), _book_msg(t0 + 200, 100.0 * (1.0 - 5.0 / 10_000.0))],
        )
    )
    s_l5 = ws_l5["summaries"][coin]
    assert s_l5["fills_count"] == 1
    # Adverse cost is floored at cal_adverse_cap=12.0 (> 5.0 bps move) -> 5s markout = half_sp - 0.3 - 12.0
    assert s_l5["vw_markout_5s_bps"] == pytest.approx(float(s_l5["avg_half_spread_bps"]) - 0.3 - 12.0, abs=0.15)

    # Zero-markout preservation check: legitimate 0.0 markout MUST NOT be clobbered by falsy `or new_mk`
    z_dir = tmp_path / "zero_mk_check"
    (z_dir / "hl_mm_paper_queue").mkdir(parents=True, exist_ok=True)
    (z_dir / "hl_mm_paper_queue" / "summary.json").write_text(
        json.dumps(
            {
                "starting_capital_usd": 10_000.0,
                "observed_at_ms": t0,
                "summaries": {
                    coin: {
                        "coin": coin,
                        "fills_count": 1,
                        "cum_fill_notional_usd": 100.0,
                        "vw_markout_1s_bps": 0.0,
                        "vw_markout_5s_bps": -5.5,
                        "vw_markout_15s_bps": 0.0,
                        "vw_markout_30s_bps": 0.0,
                        "vw_markout_60s_bps": 0.0,
                        "last_mid_px": 100.0,
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    ws_zero = asyncio.run(
        mm.run_mm_paper_ws_loop(
            z_dir,
            coins=(coin,),
            params=params,
            ws_messages=[_book_msg(t0 + 200, 100.0)],
        )
    )
    sz = ws_zero["summaries"][coin]
    assert sz["fills_count"] == 1
    assert sz["vw_markout_5s_bps"] == pytest.approx(-5.5, abs=1e-6)
    assert sz["vw_markout_1s_bps"] == 0.0
    assert sz["vw_markout_15s_bps"] == 0.0
    assert sz["vw_markout_30s_bps"] == 0.0
    assert sz["vw_markout_60s_bps"] == 0.0


def test_security_and_alo_batch_invariants_preserved() -> None:
    from hl_quant import hl_portfolio_netting as pn

    assert ex.TESTNET_API_URL == "https://api.hyperliquid-testnet.xyz"
    assert mm.TESTNET_API_URL == "https://api.hyperliquid-testnet.xyz"
    assert hasattr(ex, "reconcile_unhedged_leg_imbalance")
    assert hasattr(pn, "check_subaccount_stp_conflicts")
    assert "stale_feed" in ex.HARD_DATA_VIOLATIONS
    assert "drawdown_limit" in ex.ACCOUNT_RISK_VIOLATIONS
    assert "capital_floor" in ex.FLATTEN_VIOLATIONS

    mixed_batch = [
        ex.PlannedOrder(coin="BTC", side="buy", limit_px=99_990.0, sz=0.001, notional_usd=99.99, tif="Alo"),
        ex.PlannedOrder(coin="ETH", side="sell", limit_px=3_001.0, sz=0.03, notional_usd=90.03, tif="Ioc"),
    ]
    sdk = ex.HyperliquidTestnetSDKAdapter.__new__(ex.HyperliquidTestnetSDKAdapter)
    sdk.api_url = ex.TESTNET_API_URL
    sdk._exchange = SimpleNamespace(base_url=ex.TESTNET_API_URL)
    with pytest.raises(ValueError, match="pure ALO"):
        sdk.place_bulk_alo_orders(mixed_batch)


def test_codex_p2_ws_loop_preserves_reference_timestamp_and_expires_stale_ref(tmp_path: Path) -> None:
    """Codex P2 #1: static cex_mids must keep initial acquisition timestamp and expire after max_ref_age_ms."""
    t0 = 1_796_000_000_000
    params = mm.ASParams.retargeted_hip3_growth(hip3_growth_only=True)
    msgs = [
        {
            "channel": "l2Book",
            "data": {
                "coin": "io:NBIS",
                "time": t0 + 100,
                "levels": [
                    [{"px": "99.98", "sz": "100"}],
                    [{"px": "100.02", "sz": "100"}],
                ],
            },
        },
        # 10 seconds later (> 5s max_ref_age_ms): local mid moved to 100.50; frozen ref 100.00 must be EXPIRED!
        {
            "channel": "l2Book",
            "data": {
                "coin": "io:NBIS",
                "time": t0 + 10_100,
                "levels": [
                    [{"px": "100.48", "sz": "100"}],
                    [{"px": "100.52", "sz": "100"}],
                ],
            },
        },
    ]
    res = asyncio.run(
        mm.run_mm_paper_ws_loop(
            tmp_path,
            coins=("io:NBIS",),
            params=params,
            quote_refresh_ms=250.0,
            cex_mids={"io:NBIS": 100.0},
            cex_mids_observed_ms=t0,
            ws_messages=msgs,
        )
    )
    summary = res["summaries"]["io:NBIS"]
    assert summary["lead_active"] is False
    assert summary["lead_impulse_bps"] == 0.0
    assert summary["lead_pulls_count"] == 0


def test_codex_p2_ws_loop_detects_fills_against_resting_limit_price_and_on_pause(tmp_path: Path) -> None:
    """Codex P2 #2: gradual moves crossing resting limit price AND sweep-triggered pauses must record fills."""
    t0 = 1_796_000_000_000
    params = mm.ASParams.retargeted_hip3_growth(
        hip3_growth_only=True,
        min_half_spread_bps=2.0,
        requote_threshold_bps=50.0,  # keep quote resting while mid walks gradually
        max_quoting_half_spread_bps=25.0,
    )
    # 1) Place resting quote around 100.00 (4 bps book spread > 2.5 bps min_book_spread_bps; resting bid ~99.97)
    # 2) Gradual 1.5 bps step down to 99.985 (no fill yet, stays resting)
    # 3) Gradual 3.0 bps step down to 99.955 -> crosses resting bid (~99.97) even though single-tick move < half_sp!
    # 4) Next quote around 99.955, then sudden wide-spread sweep down to 98.60 (triggers wide_spread_adverse_pause)
    #    -> already-resting quote MUST still register the fill!
    msgs = [
        {
            "channel": "l2Book",
            "data": {
                "coin": "io:NBIS",
                "time": t0,
                "levels": [[{"px": "99.98", "sz": "100"}], [{"px": "100.02", "sz": "100"}]],
            },
        },
        {
            "channel": "l2Book",
            "data": {
                "coin": "io:NBIS",
                "time": t0 + 80,
                "levels": [[{"px": "99.96", "sz": "100"}], [{"px": "100.00", "sz": "100"}]],
            },
        },
        {
            "channel": "l2Book",
            "data": {
                "coin": "io:NBIS",
                "time": t0 + 160,
                "levels": [[{"px": "99.93", "sz": "100"}], [{"px": "99.955", "sz": "100"}]],
            },
        },
        {
            "channel": "l2Book",
            "data": {
                "coin": "io:NBIS",
                "time": t0 + 240,
                "levels": [[{"px": "98.00", "sz": "100"}], [{"px": "99.20", "sz": "100"}]],
            },
        },
    ]
    res = asyncio.run(
        mm.run_mm_paper_ws_loop(
            tmp_path,
            coins=("io:NBIS",),
            params=params,
            quote_refresh_ms=500.0,
            ws_messages=msgs,
        )
    )
    summary = res["summaries"]["io:NBIS"]
    assert summary["fills_count"] >= 2
    assert summary["bid_fills_count"] >= 2
    assert summary["paused"] is True
    assert "wide_" in str(summary["halt_reason"] or "")


def test_codex_p2_ws_loop_values_and_unwinds_held_dropped_inventory(tmp_path: Path) -> None:
    """Codex P2 #5: held inventory outside new WS universe must be MTM-valued, unwound, and never newly quoted."""
    t0 = 1_796_000_000_000
    out_dir = tmp_path / "hl_mm_paper_queue"
    out_dir.mkdir(parents=True, exist_ok=True)
    # Pre-seed dropped coin io:DRAM with +$500 inventory at last_mid_px=100.0
    (out_dir / "summary.json").write_text(
        json.dumps(
            {
                "mode": "paper_queue",
                "starting_capital_usd": 10_000.0,
                "equity_usd": 10_000.0,
                "observed_at_ms": t0 - 1_000,
                "summaries": {
                    "io:DRAM": {
                        "coin": "io:DRAM",
                        "inventory_usd": 500.0,
                        "last_mid_px": 100.0,
                        "net_pnl_usd": 0.0,
                        "cum_inventory_mtm_usd": 0.0,
                        "cum_spread_capture_usd": 0.0,
                        "cum_maker_fees_usd": 0.0,
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    # Restart WS loop with only io:NBIS; send a book update for dropped io:DRAM moving -2% (100 -> 98)
    msgs = [
        {
            "channel": "l2Book",
            "data": {
                "coin": "io:DRAM",
                "time": t0,
                "levels": [[{"px": "97.98", "sz": "100"}], [{"px": "98.02", "sz": "100"}]],
            },
        },
        {
            "channel": "l2Book",
            "data": {
                "coin": "io:NBIS",
                "time": t0 + 100,
                "levels": [[{"px": "49.98", "sz": "100"}], [{"px": "50.02", "sz": "100"}]],
            },
        },
    ]
    res = asyncio.run(
        mm.run_mm_paper_ws_loop(
            tmp_path,
            coins=("io:NBIS",),
            params=mm.ASParams.retargeted_hip3_growth(hip3_growth_only=True),
            ws_messages=msgs,
        )
    )
    dram = res["summaries"]["io:DRAM"]
    assert dram["halt_reason"] == "dropped_from_universe_unwind"
    assert dram["paused"] is True
    assert dram["inventory_usd"] == 0.0
    # -2% move on +$500 inventory = -$10.00 MTM minus unwind spread/fee (< -$10.0)
    assert dram["cum_inventory_mtm_usd"] == pytest.approx(-10.0, abs=0.05)
    assert dram["net_pnl_usd"] < -10.0
    assert res["equity_usd"] < 9_990.0


def test_codex_p2_flush_preserves_queue_tick_history_and_ws_hourly_anchors(tmp_path: Path) -> None:
    """Codex P2 #6: queue-tick default does not truncate 14+ day history; WS cap preserves older hourly anchors."""
    t0 = 1_796_000_000_000
    # 1) Queue-tick default (max_tick_rows=None) keeps all 2,501 rows intact
    q_dir = tmp_path / "queue_hist"
    q_dir.mkdir(parents=True, exist_ok=True)
    seed_q = pd.DataFrame(
        [
            {"tick_ms": t0 - (2_500 - i) * 600_000, "observed_at_utc": "2026-11-20 00:00 UTC", "equity_usd": 10_000.0 + i * 0.01, "tick_pnl_usd": 0.01}
            for i in range(2_500)
        ]
    )
    seed_q.to_parquet(q_dir / "ticks.parquet", index=False)
    mm._flush_mm_paper_state_atomic(
        q_dir,
        payload={"equity_usd": 10_025.0, "summaries": {}},
        tick_ms=t0,
        obs_utc="2026-12-02 00:00 UTC",
        equity_usd=10_025.0,
        tick_pnl_total=0.01,
    )
    assert len(pd.read_parquet(q_dir / "ticks.parquet")) == 2_501

    # 2) WS bounded flush (max_tick_rows=20) spanning 20 days retains oldest day anchors AND stays <= 20 rows
    w_dir = tmp_path / "ws_hist"
    w_dir.mkdir(parents=True, exist_ok=True)
    # 10 rows spanning 10 distinct earlier days + 20 rows in current hour
    rows_w = [
        {"tick_ms": t0 - (15 - d) * 86_400_000, "observed_at_utc": f"2026-11-{10 + d:02d} 00:00 UTC", "equity_usd": 10_000.0 + d, "tick_pnl_usd": 1.0}
        for d in range(10)
    ] + [
        {"tick_ms": t0 - (20 - i) * 1_000, "observed_at_utc": "2026-12-02 00:00 UTC", "equity_usd": 10_010.0, "tick_pnl_usd": 0.0}
        for i in range(20)
    ]
    pd.DataFrame(rows_w).to_parquet(w_dir / "ticks.parquet", index=False)
    mm._flush_mm_paper_state_atomic(
        w_dir,
        payload={"equity_usd": 10_010.0, "summaries": {}},
        tick_ms=t0,
        obs_utc="2026-12-02 00:00 UTC",
        equity_usd=10_010.0,
        tick_pnl_total=0.0,
        max_tick_rows=20,
    )
    out_w = pd.read_parquet(w_dir / "ticks.parquet")
    assert len(out_w) == 20
    span_days = (int(out_w["tick_ms"].max()) - int(out_w["tick_ms"].min())) / 86_400_000.0
    assert span_days >= 14.0


def test_codex_p2_ws_loop_accounts_for_skewed_resting_quote_quantity(tmp_path: Path) -> None:
    """Codex P2 #8: filled notional, inventory delta, fees, and volume must use resting quote's skewed size."""
    t0 = 1_796_000_000_000
    params = mm.ASParams.retargeted_hip3_growth(
        hip3_growth_only=True,
        base_order_usd=100.0,
        max_inventory_usd=1_000.0,
        min_half_spread_bps=3.0,
        max_quoting_half_spread_bps=25.0,
    )
    # Pre-seed q_norm = +0.5 (+$500 long inventory): bid is shrunk (~0.575x = ~$57.5), ask is enlarged (~1.25x = ~$125)
    for label, sweep_px, expect_smaller in (
        ("bid_shrunk", ("99.46", "99.50"), True),
        ("ask_enlarged", ("100.50", "100.54"), False),
    ):
        d = tmp_path / label
        out_dir = d / "hl_mm_paper_queue"
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "summary.json").write_text(
            json.dumps(
                {
                    "mode": "paper_queue",
                    "starting_capital_usd": 10_000.0,
                    "equity_usd": 10_000.0,
                    "observed_at_ms": t0 - 500,
                    "summaries": {
                        "io:NBIS": {
                            "coin": "io:NBIS",
                            "inventory_usd": 500.0,
                            "last_mid_px": 100.0,
                            "fills_count": 0,
                            "cum_fill_notional_usd": 0.0,
                            "cum_maker_fees_usd": 0.0,
                            "net_pnl_usd": 0.0,
                        }
                    },
                }
            ),
            encoding="utf-8",
        )
        msgs = [
            {
                "channel": "l2Book",
                "data": {
                    "coin": "io:NBIS",
                    "time": t0,
                    "levels": [[{"px": "99.98", "sz": "100"}], [{"px": "100.02", "sz": "100"}]],
                },
            },
            {
                "channel": "l2Book",
                "data": {
                    "coin": "io:NBIS",
                    "time": t0 + 150,
                    "levels": [[{"px": sweep_px[0], "sz": "100"}], [{"px": sweep_px[1], "sz": "100"}]],
                },
            },
        ]
        res = asyncio.run(
            mm.run_mm_paper_ws_loop(d, coins=("io:NBIS",), params=params, ws_messages=msgs)
        )
        s = res["summaries"]["io:NBIS"]
        assert s["fills_count"] == 1
        vol = float(s["cum_fill_notional_usd"])
        if expect_smaller:
            assert 40.0 <= vol < 85.0  # shrunk accumulating bid (< base_order_usd=100)
            assert s["inventory_usd"] == pytest.approx(500.0 + vol, abs=0.05)
        else:
            assert vol > 110.0  # enlarged unloading ask (> base_order_usd=100)
            assert s["inventory_usd"] == pytest.approx(500.0 - vol, abs=0.05)
        # Maker fee must match actual filled notional * 0.30 bps (not hardcoded $100)
        assert s["cum_maker_fees_usd"] == pytest.approx(-vol * (0.30 / 1e4), abs=1e-4)


def test_codex_p1_ws_loop_enforces_adverse_markout_pause_after_accounting_resting_fill(tmp_path: Path) -> None:
    """Codex P1: --persistent-ws must enforce paper_adverse_pause_bps after accounting for any resting fill."""
    t0 = 1_796_000_000_000
    params = mm.ASParams.retargeted_hip3_growth(
        hip3_growth_only=True,
        paper_adverse_pause_bps=-5.0,
        min_half_spread_bps=3.0,
        max_quoting_half_spread_bps=25.0,
    )

    # Case A: pre-seeded >= 6 fills with EWMA markout <= -5 bps -> paused immediately, 0 replacement quotes & 0 new fills
    d_a = tmp_path / "already_paused"
    out_a = d_a / "hl_mm_paper_queue"
    out_a.mkdir(parents=True, exist_ok=True)
    (out_a / "summary.json").write_text(
        json.dumps(
            {
                "mode": "paper_ws",
                "starting_capital_usd": 10_000.0,
                "equity_usd": 9_980.0,
                "observed_at_ms": t0 - 500,
                "summaries": {
                    "io:NBIS": {
                        "coin": "io:NBIS",
                        "fills_count": 6,
                        "ewma_markout_bps": -7.5,
                        "vw_markout_5s_bps": -7.5,
                        "bid_quotes_count": 0,
                        "ask_quotes_count": 0,
                        "inventory_usd": 0.0,
                        "last_mid_px": 100.0,
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    msgs_a = [
        {"channel": "l2Book", "data": {"coin": "io:NBIS", "time": t0, "levels": [[{"px": "99.95", "sz": "100"}], [{"px": "100.05", "sz": "100"}]]}},
        {"channel": "l2Book", "data": {"coin": "io:NBIS", "time": t0 + 150, "levels": [[{"px": "99.50", "sz": "100"}], [{"px": "99.60", "sz": "100"}]]}},
    ]
    res_a = asyncio.run(mm.run_mm_paper_ws_loop(d_a, coins=("io:NBIS",), params=params, ws_messages=msgs_a))
    sa = res_a["summaries"]["io:NBIS"]
    assert sa["paused"] is True
    assert "adverse_markout_pause" in str(sa["halt_reason"])
    assert sa["fills_count"] == 6
    assert sa["bid_quotes_count"] == 0
    assert sa["ask_quotes_count"] == 0

    # Case B: 5 prior fills at -4.5 bps -> tick 1 places resting quote -> tick 2 harsh sweep fills resting quote (6th fill)
    # pushing EWMA <= -5 bps -> resting fill MUST be accounted for, replacement quotes cancelled, tick 3 sweep yields 0 fills!
    d_b = tmp_path / "cross_threshold_on_6th"
    out_b = d_b / "hl_mm_paper_queue"
    out_b.mkdir(parents=True, exist_ok=True)
    (out_b / "summary.json").write_text(
        json.dumps(
            {
                "mode": "paper_ws",
                "starting_capital_usd": 10_000.0,
                "equity_usd": 9_990.0,
                "observed_at_ms": t0 - 500,
                "summaries": {
                    "io:NBIS": {
                        "coin": "io:NBIS",
                        "fills_count": 5,
                        "ewma_markout_bps": -4.5,
                        "vw_markout_5s_bps": -4.5,
                        "bid_quotes_count": 0,
                        "ask_quotes_count": 0,
                        "inventory_usd": 0.0,
                        "last_mid_px": 100.0,
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    msgs_b = [
        {"channel": "l2Book", "data": {"coin": "io:NBIS", "time": t0, "levels": [[{"px": "99.95", "sz": "100"}], [{"px": "100.05", "sz": "100"}]]}},
        {"channel": "l2Book", "data": {"coin": "io:NBIS", "time": t0 + 150, "levels": [[{"px": "99.50", "sz": "100"}], [{"px": "99.60", "sz": "100"}]]}},
        {"channel": "l2Book", "data": {"coin": "io:NBIS", "time": t0 + 300, "levels": [[{"px": "99.00", "sz": "100"}], [{"px": "99.10", "sz": "100"}]]}},
    ]
    res_b = asyncio.run(mm.run_mm_paper_ws_loop(d_b, coins=("io:NBIS",), params=params, ws_messages=msgs_b))
    sb = res_b["summaries"]["io:NBIS"]
    assert sb["fills_count"] == 6
    assert sb["inventory_usd"] > 0.0
    assert sb["paused"] is True
    assert "adverse_markout_pause" in str(sb["halt_reason"])
    assert sb["bid_quotes_count"] == 1  # only tick 1 placed; tick 2 cancelled rather than replaced


def test_codex_p2_ws_loop_records_uncapped_lifetimes_and_sweeps_quiet_markets_on_busy_ws(tmp_path: Path) -> None:
    """Codex P2: quote lifetimes must not be clamped to eff_refresh_ms, and quiet coins must refresh behind busy coins."""
    t0 = 1_796_000_000_000
    params = mm.ASParams.retargeted_hip3_growth(
        hip3_growth_only=True,
        min_half_spread_bps=3.0,
        max_quoting_half_spread_bps=25.0,
    )

    # Case A: 2,000 ms missed refresh on single coin is exposed honestly as 2000.0 ms (NOT clamped to 250.0 ms!)
    d_uncap = tmp_path / "uncapped"
    msgs_uncap = [
        {"channel": "l2Book", "data": {"coin": "io:NBIS", "time": t0, "levels": [[{"px": "99.95", "sz": "100"}], [{"px": "100.05", "sz": "100"}]]}},
        {"channel": "l2Book", "data": {"coin": "io:NBIS", "time": t0 + 2_000, "levels": [[{"px": "99.95", "sz": "100"}], [{"px": "100.05", "sz": "100"}]]}},
    ]
    res_u = asyncio.run(
        mm.run_mm_paper_ws_loop(d_uncap, coins=("io:NBIS",), params=params, quote_refresh_ms=250.0, ws_messages=msgs_uncap)
    )
    assert res_u["summaries"]["io:NBIS"]["quote_lifetime_p50_ms"] == pytest.approx(2_000.0, abs=1.0)

    # Case B: quiet coin io:NBIS behind busy coin io:PLTR (100 ms stream) still refreshes at actual ~300 ms cadence
    d_busy = tmp_path / "quiet_behind_busy"
    msgs_busy = [
        {"channel": "l2Book", "data": {"coin": "io:NBIS", "time": t0, "levels": [[{"px": "99.95", "sz": "100"}], [{"px": "100.05", "sz": "100"}]]}},
    ]
    for step in range(1, 13):
        msgs_busy.append(
            {
                "channel": "l2Book",
                "data": {
                    "coin": "io:PLTR",
                    "time": t0 + step * 100,
                    "levels": [[{"px": "49.95", "sz": "100"}], [{"px": "50.05", "sz": "100"}]],
                },
            }
        )
    res_b = asyncio.run(
        mm.run_mm_paper_ws_loop(
            d_busy,
            coins=("io:NBIS", "io:PLTR"),
            params=params,
            quote_refresh_ms=250.0,
            ws_messages=msgs_busy,
        )
    )
    quiet_p50 = float(res_b["summaries"]["io:NBIS"]["quote_lifetime_p50_ms"])
    assert 250.0 < quiet_p50 <= 350.0  # actual 300ms elapsed sweeps (neither stale 1200ms nor clamped 250ms)


def test_codex_p2_ws_loop_recomputes_replacement_quotes_post_fill_without_clamping(tmp_path: Path) -> None:
    """Codex P2: WS loop must recompute replacement quotes from post-fill inventory/markout and never clamp inventory."""
    t0 = 1_796_000_000_000
    params = mm.ASParams.retargeted_hip3_growth(
        hip3_growth_only=True,
        base_order_usd=100.0,
        max_inventory_usd=100.0,
        min_order_usd=15.0,
        paper_adverse_pause_bps=0.0,
        min_half_spread_bps=3.0,
        max_quoting_half_spread_bps=25.0,
    )

    # Case A: flat -> tick 1 places bid+ask (~$100 each) -> tick 2 downward sweep fills ~$100 bid reaching max_inventory_usd
    # -> replacement quote MUST be recomputed post-fill with bid disabled (bid_px=None, ask-only) -> tick 3 further down
    # sweep MUST produce 0 additional fills, 0 replacement bid quotes, and honest MTM loss on full ~$100 long exposure!
    d_cap = tmp_path / "post_fill_cap"
    msgs_cap = [
        {"channel": "l2Book", "data": {"coin": "io:NBIS", "time": t0, "levels": [[{"px": "99.95", "sz": "100"}], [{"px": "100.05", "sz": "100"}]]}},
        {"channel": "l2Book", "data": {"coin": "io:NBIS", "time": t0 + 150, "levels": [[{"px": "99.50", "sz": "100"}], [{"px": "99.60", "sz": "100"}]]}},
        {"channel": "l2Book", "data": {"coin": "io:NBIS", "time": t0 + 300, "levels": [[{"px": "98.50", "sz": "100"}], [{"px": "98.60", "sz": "100"}]]}},
    ]
    res_cap = asyncio.run(
        mm.run_mm_paper_ws_loop(d_cap, coins=("io:NBIS",), params=params, quote_refresh_ms=250.0, ws_messages=msgs_cap)
    )
    s_cap = res_cap["summaries"]["io:NBIS"]
    assert s_cap["fills_count"] == 1
    assert s_cap["bid_fills_count"] == 1
    assert s_cap["bid_quotes_count"] == 1  # only tick 1 placed a bid; post-fill tick 2 & tick 3 disabled bids!
    assert s_cap["ask_quotes_count"] >= 2  # unloading ask remained active post-fill
    assert s_cap["inventory_usd"] == pytest.approx(float(s_cap["cum_fill_notional_usd"]), abs=0.05)
    assert s_cap["cum_inventory_mtm_usd"] < -0.90  # honest MTM loss on tick 3 drop (~-100 bps on $100 long)

    # Case B: pre-existing inventory above a lowered max_inventory_usd cap MUST NOT be silently clamped away!
    d_noclamp = tmp_path / "preserve_overcap"
    out_nc = d_noclamp / "hl_mm_paper_queue"
    out_nc.mkdir(parents=True, exist_ok=True)
    (out_nc / "summary.json").write_text(
        json.dumps(
            {
                "mode": "paper_ws",
                "starting_capital_usd": 10_000.0,
                "equity_usd": 10_000.0,
                "observed_at_ms": t0 - 500,
                "summaries": {
                    "io:NBIS": {
                        "coin": "io:NBIS",
                        "inventory_usd": 150.0,
                        "last_mid_px": 100.0,
                        "fills_count": 1,
                        "cum_fill_notional_usd": 150.0,
                        "bid_quotes_count": 1,
                        "ask_quotes_count": 1,
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    msgs_nc = [
        {"channel": "l2Book", "data": {"coin": "io:NBIS", "time": t0, "levels": [[{"px": "99.95", "sz": "100"}], [{"px": "100.05", "sz": "100"}]]}},
        {"channel": "l2Book", "data": {"coin": "io:NBIS", "time": t0 + 150, "levels": [[{"px": "99.45", "sz": "100"}], [{"px": "99.55", "sz": "100"}]]}},
    ]
    res_nc = asyncio.run(
        mm.run_mm_paper_ws_loop(d_noclamp, coins=("io:NBIS",), params=params, quote_refresh_ms=250.0, ws_messages=msgs_nc)
    )
    s_nc = res_nc["summaries"]["io:NBIS"]
    assert s_nc["inventory_usd"] == pytest.approx(150.0, abs=0.01)  # full exposure preserved, never silently clamped to 100!
    assert s_nc["fills_count"] == 1  # no bid placed while over cap
    assert s_nc["bid_quotes_count"] == 1


def test_codex_p2_ws_loop_applies_calibrated_spread_floor_to_initial_and_replacement_quotes(tmp_path: Path) -> None:
    """Codex P2: calibrated implied_min_half_spread_bps must govern initial AND post-fill WS quotes
    even without toxicity_by_depth_bps so fills never occur inside the calibrated break-even spread."""
    coin = "io:NBIS"
    t0 = 1_796_000_000_000
    cal_dir = tmp_path / "hl_mm_calibration"
    cal_dir.mkdir(parents=True, exist_ok=True)
    # Calibrated implied_min_half_spread_bps=12.0 on HIP-3 Growth (maker 0.30 vs base 1.50 -> eff_cal_min=10.8 + min_edge 1.0 = 11.8 bps)
    # Without toxicity_by_depth_bps, AS model alone would quote ~3-5 bps; calibrated floor MUST push quotes >= 11.8 bps!
    (cal_dir / "calibration.json").write_text(
        json.dumps(
            {
                coin: {
                    "coin": coin,
                    "calibration_ok": True,
                    "observed_at_ms": t0 - 30_000,
                    "adverse_term_bps": 10.5,
                    "maker_fee_bps": 0.30,
                    "implied_min_half_spread_bps": 12.0,
                    "empirical_sigma_tau_bps": 6.0,
                    "kappa_per_bp": 0.6,
                    "is_growth_mode": True,
                }
            }
        ),
        encoding="utf-8",
    )
    params = mm.ASParams.retargeted_hip3_growth(
        hip3_growth_only=True,
        base_order_usd=40.0,
        max_inventory_usd=200.0,
        min_half_spread_bps=3.0,
        max_quoting_half_spread_bps=25.0,
        paper_adverse_pause_bps=0.0,
        tighten_unloading_quote_on_inventory=False,
    )

    def _book(ts: int, mid: float) -> dict:
        return {
            "channel": "l2Book",
            "data": {
                "coin": coin,
                "time": ts,
                "levels": [[{"px": f"{mid - 0.03:.4f}", "sz": "100"}], [{"px": f"{mid + 0.03:.4f}", "sz": "100"}]],
            },
        }

    # Check 1 (initial flat quote): -7 bps drop MUST NOT fill and quoted half-spread strictly obeys calibrated >= 11.8 bps
    flat_dir = tmp_path / "flat_cal"
    (flat_dir / "hl_mm_calibration").mkdir(parents=True, exist_ok=True)
    (flat_dir / "hl_mm_calibration" / "calibration.json").write_text(
        (cal_dir / "calibration.json").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    res_flat = asyncio.run(
        mm.run_mm_paper_ws_loop(
            flat_dir,
            coins=(coin,),
            params=params,
            quote_refresh_ms=250.0,
            ws_messages=[_book(t0, 100.00), _book(t0 + 150, 99.93)],
        )
    )
    sf = res_flat["summaries"][coin]
    assert sf["fills_count"] == 0
    assert sf["avg_half_spread_bps"] >= 11.5

    # Check 2 (fill + post-fill replacement):
    # Tick 0: mid=100.00 -> resting bid <= ~99.882 (>= 11.8 bps wide), NOT at ~99.95 (~5 bps)!
    # Tick 1: -7 bps drop to mid=99.93 (best_ask=99.96) -> MUST NOT fill; requotes resting bid down to ~99.812.
    # Tick 2: -18 bps drop from 99.93 to mid=99.75 -> crosses calibrated bid (Fill #1 at >= 11.8 bps capture!);
    #         post-fill replacement bid <= ~99.62 (>= 11.8 bps wide).
    # Tick 3: another -7 bps drop to mid=99.68 (best_ask=99.71) -> MUST NOT fill post-fill replacement inside 11.8 bps floor!
    res = asyncio.run(
        mm.run_mm_paper_ws_loop(
            tmp_path,
            coins=(coin,),
            params=params,
            quote_refresh_ms=250.0,
            ws_messages=[_book(t0, 100.00), _book(t0 + 150, 99.93), _book(t0 + 300, 99.75), _book(t0 + 450, 99.68)],
        )
    )
    s = res["summaries"][coin]
    assert s["fills_count"] == 1
    assert s["bid_fills_count"] == 1
    captured_half_sp_bps = (float(s["cum_spread_capture_usd"]) / float(s["cum_fill_notional_usd"])) * 1e4
    assert captured_half_sp_bps >= 11.5



