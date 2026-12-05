"""Focused regression tests for Wave-4 PR 2 & P0/P1/P2 audit fixes.

Covers:
1. New orthogonal HyperCore XS alpha sleeves:
   - ``xs_clv_pressure_paper`` (14d causal CLV bar-pressure dispersion)
   - ``xs_funding_vr_paper`` (30d normalized funding-vol + 14d Lo-MacKinlay variance ratio + paginated 35d cache)
2. Deribit BTC DVOL Spike Guard on ``xs_session_vol_paper`` (with absolute floor >= 48.0 so calm 30->34 never false-triggers)
3. Post-deadband neutrality guard (|net_delta| <= 2.5% NAV) + INV-08 monitoring across all 5 XS sleeves
4. Gated Vol-Targeted Portable Alpha Overlay:
   - Invariant 1 physical collateral partition conservation (sum == 100.00%)
   - Invariant 2 zero-double-counting (r_alpha == 0 => overlay net PnL <= 0 after margin opportunity cost)
   - Invariant 3 multi-governor throttling (DD brake 1.5%->2.5%, Vol Cap <= 4.5%, 0%-Netting Margin Cap <= 45%, Stressed MMR >= 8.0x)
   - Invariant 4 management fee fairness (bounded on physical NAV)
5. Confirmed P0/P1/P2 audit fixes:
   - ``autopilot_surplus_dd`` uses true peak-to-trough MaxDD (+20% -> -15% = +2% equity, 15% MaxDD MUST FAIL!)
   - Fail-closed Go-Live gates (missing reconciliation / circuit_breaker / testnet_risk OR bridge diff > 250 bps MUST FAIL!)
   - Bucket-independent ETag stability across 30s/60s TTL boundaries + ``Cache-Control: no-store`` preserved
   - ``INV-06`` downgrades legacy-only ITD fallback (0 active breaches in 24h) to ``WARN`` / ``warning``
   - Dead field ``hype_funding_30d_observed`` removed from ``HyperEvmYieldInputs``
   - Full Autopilot/Scheduler/API/Analytics/Payback/Metrics registration for all 5 XS sleeves (31 jobs)
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
import httpx
import numpy as np
import pandas as pd
import pytest

from hl_quant import (
    hl_analytics_risk as risk,
    hl_autopilot as ap,
    hl_capital_efficiency as ce,
    hl_hyperevm_yield_stack as hys,
    hl_payback as pb,
    hl_portfolio_netting as pn,
    hl_xs_clv_pressure_paper as xs_clv,
    hl_xs_funding_shock_paper as xs_fs,
    hl_xs_funding_vr_paper as xs_fvr,
    hl_xs_session_vol_paper as xs_sv,
    hl_xsec_alpha_paper as xsec,
    metrics as prom_metrics,
    scheduler as sched,
)
from hl_quant.api import app as api_app
from hl_quant.diagnostics import doctor as inv_doc


def _write_json(path: Path, obj: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")


def _make_liq_universe_and_series(
    *,
    now_ms: int,
    n_hours: int = 800,
    n_coins: int = 12,
) -> tuple[dict[str, dict[str, Any]], dict[str, list[dict[str, Any]]], dict[str, list[dict[str, Any]]]]:
    """Build synthetic LIQ30 universe with closed OHLC candles and funding history for 12 coins + BTC."""
    rng = np.random.default_rng(42)
    coins = ["BTC", "ETH", "SOL", "HYPE", "LINK", "AVAX", "SUI", "AAVE", "DOGE", "BNB", "XRP", "TAO"][:n_coins]
    ctxs: dict[str, dict[str, Any]] = {}
    candles: dict[str, list[dict[str, Any]]] = {}
    funding: dict[str, list[dict[str, Any]]] = {}

    start_ms = now_ms - n_hours * 3_600_000
    btc_rets = rng.normal(0.0001, 0.004, size=n_hours)
    for idx, coin in enumerate(coins):
        # Monotonic cross-sectional differentiation across coins for CLV, funding carry, and VR
        rank_bias = (idx - (n_coins - 1) / 2.0) / max(n_coins / 2.0, 1.0)
        px = 100.0 * (1.0 + 0.1 * idx)
        bars: list[dict[str, Any]] = []
        f_rows: list[dict[str, Any]] = []
        for h in range(n_hours):
            t_open = start_ms + h * 3_600_000
            t_close = t_open + 3_599_999
            if coin == "BTC":
                r = float(btc_rets[h])
            else:
                # Alternating mean-reversion vs persistence by rank_bias
                eps = float(rng.normal(0.0, 0.005))
                if idx < n_coins // 2:
                    r = 0.8 * float(btc_rets[h]) + eps - 0.35 * (bars[-1]["_r"] if bars else 0.0)
                else:
                    r = 0.8 * float(btc_rets[h]) + eps + 0.25 * (bars[-1]["_r"] if bars else 0.0)
            o_px = px
            c_px = max(1.0, o_px * math.exp(r))
            rng_span = max(abs(c_px - o_px) * 1.5, o_px * 0.008)
            # Bias CLV cleanly: higher idx closes near high (+0.8), lower idx near low (-0.8)
            if rank_bias >= 0:
                hi_px = max(o_px, c_px) + 0.10 * rng_span
                lo_px = min(o_px, c_px) - 0.90 * rng_span
            else:
                hi_px = max(o_px, c_px) + 0.90 * rng_span
                lo_px = min(o_px, c_px) - 0.10 * rng_span
            bars.append(
                {
                    "t": t_open,
                    "T": t_close,
                    "o": f"{o_px:.6f}",
                    "h": f"{hi_px:.6f}",
                    "l": f"{lo_px:.6f}",
                    "c": f"{c_px:.6f}",
                    "v": f"{1000.0 * (1.0 + 0.05 * idx):.2f}",
                    "_r": r,
                }
            )
            px = c_px
            # Funding rate biased cleanly by rank_bias (+0.0002 to -0.0002 hourly)
            f_hr = 0.00015 * rank_bias + float(rng.normal(0.0, 0.00001))
            f_rows.append({"time": t_open, "fundingRate": f"{f_hr:.8f}"})

        # Strip helper _r key
        clean_bars = [{k: v for k, v in b.items() if k != "_r"} for b in bars]
        candles[coin] = clean_bars
        funding[coin] = f_rows
        ctxs[coin] = {
            "coin": coin,
            "mark_px": px,
            "oracle_px": px,
            "oi_usd": 40_000_000.0,
            "day_vol_usd": 35_000_000.0,
            "day_ntl_vlm": 35_000_000.0,
            "funding_hourly": float(f_rows[-1]["fundingRate"]),
            "funding_apr_pct": float(f_rows[-1]["fundingRate"]) * 8760.0 * 100.0,
            "impact_spread_bps": 4.0,
            "premium_bps": 1.0,
            "max_leverage": 20.0,
        }
    return ctxs, candles, funding


# --------------------------------------------------------------------------- 1. New XS Sleeves + Paginated Cache


def test_xs_clv_pressure_and_funding_vr_sleeves_dollar_and_beta_neutral(tmp_path: Path) -> None:
    """Both xs_clv_pressure_paper and xs_funding_vr_paper produce causal, dollar- & BTC-beta-neutral baskets."""
    now_ms = 1_796_500_000_000
    ctxs, candles, funding = _make_liq_universe_and_series(now_ms=now_ms, n_hours=780, n_coins=12)

    clv_res = xs_clv.run_xs_clv_pressure_paper_tick(
        state_dir=tmp_path / "hl_xs_clv_pressure_paper",
        cfg=xs_clv.default_xs_clv_pressure_config(weight_ema_alpha=1.0),
        now_ms=now_ms,
        live_ctxs=ctxs,
        candles_by_coin=candles,
        funding_by_coin=funding,
    )
    clv_st = clv_res["state"]
    assert clv_st["strategy"] == "xs_clv_pressure_paper"
    assert len(clv_st["positions"]) >= 8
    assert clv_st["gross_leverage"] > 0.5
    assert abs(clv_st["net_delta_pct"]) <= 2.5
    assert abs(clv_st["net_btc_beta"]) <= 0.15
    # Verify canonical 5% operational variation-margin buffer (not 2% or 15%)
    assert xs_clv.default_xs_clv_pressure_config().margin_buffer_share == pytest.approx(0.05)

    fvr_res = xs_fvr.run_xs_funding_vr_paper_tick(
        state_dir=tmp_path / "hl_xs_funding_vr_paper",
        cfg=xs_fvr.default_xs_funding_vr_config(weight_ema_alpha=1.0),
        now_ms=now_ms,
        live_ctxs=ctxs,
        candles_by_coin=candles,
        funding_by_coin=funding,
    )
    fvr_st = fvr_res["state"]
    assert fvr_st["strategy"] == "xs_funding_vr_paper"
    assert len(fvr_st["positions"]) >= 8
    assert fvr_st["gross_leverage"] > 0.5
    assert abs(fvr_st["net_delta_pct"]) <= 2.5
    assert abs(fvr_st["net_btc_beta"]) <= 0.15
    assert xs_fvr.default_xs_funding_vr_config().margin_buffer_share == pytest.approx(0.05)
    assert xs_fs.default_xs_funding_shock_config().margin_buffer_share == pytest.approx(0.05)
    assert xs_sv.default_xs_session_vol_config().margin_buffer_share == pytest.approx(0.05)
    assert xsec.XSecAlphaConfig().margin_buffer_share == pytest.approx(0.05)


def test_paginated_funding_history_fetches_35d_and_caches_locally(tmp_path: Path) -> None:
    """_fetch_paginated_funding_history paginates >=500-row pages and reuses on-disk cache across ticks."""
    now_ms = 1_796_500_000_000
    calls: list[int] = []

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode())
        start_t = int(body.get("startTime", 0))
        calls.append(start_t)
        # Serve 500 hourly bars per page up to now_ms
        rows = []
        t = start_t
        while len(rows) < 500 and t < now_ms:
            rows.append({"time": t, "fundingRate": "0.00005"})
            t += 3_600_000
        return httpx.Response(200, json=rows)

    cache_dir = tmp_path / "funding_cache"
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        rows1 = xsec._fetch_paginated_funding_history(
            client,
            coin="ETH",
            start_ms=now_ms - 744 * 3_600_000,
            end_ms=now_ms,
            info_url="https://api.hyperliquid.xyz/info",
            cache_dir=cache_dir,
        )
        assert len(rows1) >= 720
        assert len(calls) == 2  # 500 + ~244
        assert (cache_dir / "ETH.json").is_file()

        # Second call 1h later should issue only 1 incremental fetch (not full 2-page history)
        calls.clear()
        rows2 = xsec._fetch_paginated_funding_history(
            client,
            coin="ETH",
            start_ms=(now_ms + 3_600_000) - 744 * 3_600_000,
            end_ms=now_ms + 3_600_000,
            info_url="https://api.hyperliquid.xyz/info",
            cache_dir=cache_dir,
        )
        assert len(rows2) >= 720
        assert len(calls) <= 1


# --------------------------------------------------------------------------- 2. DVOL Guard + Post-Deadband Neutrality


def test_dvol_spike_guard_respects_absolute_floor_and_throttles_real_spikes(tmp_path: Path) -> None:
    """Calm 30->34 (ratio 1.133, level < 48) must NOT trigger DVOL cut; real spikes (>65 or >=48 & ratio>1.12) MUST scale 0.40x."""
    now_ms = 1_796_500_000_000
    ctxs, candles, funding = _make_liq_universe_and_series(now_ms=now_ms, n_hours=400, n_coins=12)

    # 1. Calm vol acceleration: DVOL 30 -> 34 (ratio=1.133 > 1.12, but level 34 < 48.0 floor) => NO CUT!
    sv_cfg = xs_sv.default_xs_session_vol_config(weight_ema_alpha=1.0)
    res_calm = xs_sv.run_xs_session_vol_paper_tick(
        state_dir=tmp_path / "sv_calm",
        cfg=sv_cfg,
        now_ms=now_ms,
        live_ctxs=ctxs,
        candles_by_coin=candles,
        funding_by_coin=funding,
        btc_dvol_snap={"ok": True, "btc_dvol": 34.0, "btc_dvol_24h_ratio": 1.133},
    )
    assert res_calm["state"]["dvol_guard"]["active"] is False
    assert res_calm["state"]["dvol_guard"]["gross_scale"] == pytest.approx(1.0)
    calm_gross = res_calm["state"]["gross_leverage"]
    assert calm_gross > 0.5

    # 2. Elevated vol acceleration: DVOL 52 -> 60 (level 60 >= 48.0 AND ratio 1.154 > 1.12) => 0.40x cut!
    res_accel = xs_sv.run_xs_session_vol_paper_tick(
        state_dir=tmp_path / "sv_accel",
        cfg=sv_cfg,
        now_ms=now_ms,
        live_ctxs=ctxs,
        candles_by_coin=candles,
        funding_by_coin=funding,
        btc_dvol_snap={"ok": True, "btc_dvol": 60.0, "btc_dvol_24h_ratio": 1.154},
    )
    assert res_accel["state"]["dvol_guard"]["active"] is True
    assert res_accel["state"]["dvol_guard"]["gross_scale"] == pytest.approx(0.40)
    assert res_accel["state"]["gross_leverage"] < calm_gross * 0.55

    # 3. Absolute high vol panic: DVOL = 75.0 (ratio 1.01) => 0.40x cut!
    res_panic = xs_sv.run_xs_session_vol_paper_tick(
        state_dir=tmp_path / "sv_panic",
        cfg=sv_cfg,
        now_ms=now_ms,
        live_ctxs=ctxs,
        candles_by_coin=candles,
        funding_by_coin=funding,
        btc_dvol_snap={"ok": True, "btc_dvol": 75.0, "btc_dvol_24h_ratio": 1.01},
    )
    assert res_panic["state"]["dvol_guard"]["active"] is True
    assert res_panic["state"]["dvol_guard"]["gross_scale"] == pytest.approx(0.40)


def test_post_deadband_neutrality_guard_and_inv08_all_five_xs_sleeves(tmp_path: Path) -> None:
    """Post-deadband projection keeps |net_delta| <= 2.5%, and INV-08 audits all 5 XS sleeves."""
    # Skewed deadband-planned notionals (+$15k net delta on $50k eq = +30%) vs neutral raw targets ($0 net delta)
    eq_u = 50_000.0
    planned_ntl = {f"C{i}": (4_500.0 if i < 6 else -2_000.0) for i in range(12)}  # +$15k net
    raw_tgt_ntl = {f"C{i}": (3_750.0 if i < 6 else -3_750.0) for i in range(12)}  # $0 net
    proj = xsec._project_post_deadband_targets(
        planned_ntl,
        raw_tgt_ntl,
        skipped_coins=[f"C{i}" for i in range(12)],
        equity_usd=eq_u,
        max_net_delta_frac=0.025,
        min_position_notional_usd=250.0,
    )
    assert abs(sum(proj.values())) / eq_u <= 0.025 + 1e-6

    # INV-08 must flag >15% net directional exposure on new xs_clv_pressure_paper & xs_funding_vr_paper
    _write_json(
        tmp_path / "hl_xs_clv_pressure_paper" / "state.json",
        {
            "equity_usd": 50_000.0,
            "starting_capital_usd": 50_000.0,
            "net_dollar_exposure_usd": 12_500.0,
            "net_delta_pct": 25.0,
            "positions": {"BTC": {"coin": "BTC", "signed_notional_usd": 12_500.0}},
        },
    )
    invs, _, _ = inv_doc.evaluate_system_invariants(tmp_path, window="24h")
    inv08 = next(x for x in invs if x["id"] == "INV-08")
    assert inv08["status"] == "FAIL"
    assert any(o["strategy_id"] == "xs_clv_pressure_paper" for o in inv08["evidence"]["breaches"])


# --------------------------------------------------------------------------- 3. Portable Alpha Overlay (4 Invariants)


def test_portable_alpha_overlay_invariants_partition_governors_and_zero_double_counting(tmp_path: Path) -> None:
    """Verify all 4 Portable Alpha invariants: 100.00% partition, DD/Vol/0%-netting/MMR governors, and r_alpha==0 => ov_pnl <= 0."""
    nav = 250_000.0
    alloc = {
        "hyperevm_yield_stack": 50_000.0,  # 20%
        "stat_arb_paper": 45_000.0,        # 18%
        "cex_dex_paper": 30_000.0,         # 12%
        "xs_funding_shock_paper": 25_000.0,  # 10%
        "xs_session_vol_paper": 25_000.0,    # 10%
        "xsec_alpha_paper": 20_000.0,        # 8%
        "xs_clv_pressure_paper": 20_000.0,   # 8%
        "xs_funding_vr_paper": 20_000.0,     # 8%
        "crisis_cta": 15_000.0,              # 6%
    }
    sleeves: dict[str, dict[str, Any]] = {
        "stat_arb_paper": {"active": True, "equity_usd": 102_000.0, "starting_capital_usd": 100_000.0, "deployed_frac": 0.45, "swept_share": 0.50, "leverage": 1.1, "trailing_dd_pct": 0.3},
        "cex_dex_paper": {"active": True, "equity_usd": 25_500.0, "starting_capital_usd": 25_000.0, "deployed_frac": 0.30, "swept_share": 0.68, "leverage": 0.6, "trailing_dd_pct": 0.1},
        "xs_funding_shock_paper": {"active": True, "equity_usd": 51_000.0, "starting_capital_usd": 50_000.0, "deployed_frac": 0.50, "swept_share": 0.45, "leverage": 1.5, "trailing_dd_pct": 0.4},
        "xs_session_vol_paper": {"active": True, "equity_usd": 50_500.0, "starting_capital_usd": 50_000.0, "deployed_frac": 0.50, "swept_share": 0.45, "leverage": 1.5, "trailing_dd_pct": 0.2},
        "xsec_alpha_paper": {"active": True, "equity_usd": 50_400.0, "starting_capital_usd": 50_000.0, "deployed_frac": 0.50, "swept_share": 0.45, "leverage": 1.5, "trailing_dd_pct": 0.5},
        "xs_clv_pressure_paper": {"active": True, "equity_usd": 50_200.0, "starting_capital_usd": 50_000.0, "deployed_frac": 0.50, "swept_share": 0.45, "leverage": 1.5, "trailing_dd_pct": 0.2},
        "xs_funding_vr_paper": {"active": True, "equity_usd": 50_200.0, "starting_capital_usd": 50_000.0, "deployed_frac": 0.50, "swept_share": 0.45, "leverage": 1.5, "trailing_dd_pct": 0.2},
    }
    cfg = ap.AutopilotConfig(
        enable_portable_alpha_overlay=True,
        max_portable_alpha_overlay_weight=0.22,
        portable_alpha_target_port_vol_pct=4.5,
        portable_alpha_dd_brake_start_pct=1.5,
        portable_alpha_dd_brake_zero_pct=2.5,
        portable_alpha_min_stressed_mmr_x=8.0,
        portable_alpha_zero_netting_margin_cap=0.45,
    )

    # 1. Healthy baseline: partition == 100.00%, 0%-netting margin <= 45%, stressed MMR >= 8.0x
    res_base = ap.compute_portable_alpha_overlay(
        alloc,
        sleeves,
        portfolio_nav_usd=nav,
        portfolio_dd_pct=0.2,
        cfg=cfg,
        cta_idle_collateral_share=0.80,
        cta_gross_leverage=0.65,
        freed_hc_margin_usd=25_000.0,
    )
    assert res_base["active"] is True
    assert res_base["overlay_total_weight_pct"] > 0.0
    assert res_base["partition_check_sum_pct"] == pytest.approx(100.0, abs=1e-3)
    assert res_base["zero_netting_margin_util_pct"] <= 45.01
    assert res_base["zero_netting_stressed_mmr_x"] >= 8.0
    assert res_base["ex_ante_port_vol_pct"] <= 4.55

    # 2. DD Brake: ramps linearly 1.5% -> 2.5%, hits 0.0 at DD >= 2.5%
    res_mid_dd = ap.compute_portable_alpha_overlay(alloc, sleeves, portfolio_nav_usd=nav, portfolio_dd_pct=2.0, cfg=cfg)
    assert res_mid_dd["dd_brake_mult"] == pytest.approx(0.5, abs=1e-3)
    res_hi_dd = ap.compute_portable_alpha_overlay(alloc, sleeves, portfolio_nav_usd=nav, portfolio_dd_pct=2.6, cfg=cfg)
    assert res_hi_dd["dd_brake_mult"] == 0.0
    assert res_hi_dd["overlay_total_usd"] == 0.0
    assert res_hi_dd["active"] is False

    # 3. Vol Cap: realized vol spike >= 4.5% throttles overlay to 0.0
    res_vol = ap.compute_portable_alpha_overlay(
        alloc, sleeves, portfolio_nav_usd=nav, portfolio_dd_pct=0.0, cfg=cfg, portfolio_ann_vol_pct=5.2
    )
    assert res_vol["vol_governor_mult"] == 0.0
    assert res_vol["overlay_total_usd"] == 0.0

    # 4. Circuit breaker halt: immediately disables overlay
    res_cb = ap.compute_portable_alpha_overlay(alloc, sleeves, portfolio_nav_usd=nav, cfg=cfg, cb_halted=True)
    assert res_cb["overlay_total_usd"] == 0.0
    assert res_cb["reason"] == "circuit_breaker_halted"

    # 5. Invariant 2 (Zero Double-Counting) end-to-end inside run_autopilot_tick:
    #    When sleeve earns ONLY internal Tier-0 sweep yield (r_alpha == 0), overlay net PnL MUST be <= 0!
    t0 = 1_796_400_000_000
    t1 = t0 + 24 * 3_600_000  # 24 hours later
    xs_dir = tmp_path / "hl_xs_funding_shock_paper"
    sa_dir = tmp_path / "hl_stat_arb_paper"
    _write_json(
        xs_dir / "state.json",
        {
            "starting_capital_usd": 50_000.0,
            "equity_usd": 50_000.0,
            "margin_locked_usd": 25_000.0,
            "gross_notional_usd": 75_000.0,
            "gross_leverage": 1.5,
            "swept_treasury_usd": 22_500.0,
            "cum_idle_yield_usd": 0.0,
            "reserve_apr_pct": 6.55,
            "positions": {"BTC": {"coin": "BTC", "signed_notional_usd": 25_000.0}, "ETH": {"coin": "ETH", "signed_notional_usd": -25_000.0}},
        },
    )
    _write_json(
        sa_dir / "state.json",
        {
            "starting_capital_usd": 100_000.0,
            "equity_usd": 100_000.0,
            "margin_locked_usd": 45_000.0,
            "swept_treasury_usd": 50_000.0,
            "cum_idle_yield_usd": 0.0,
            "reserve_apr_pct": 6.55,
            "positions": {"BTC/ETH": {"coin_a": "BTC", "coin_b": "ETH", "sign_a": -1.0, "notional_a_usd": 45_000.0, "notional_b_usd": 45_000.0, "margin_locked_usd": 45_000.0}},
        },
    )
    _write_json(
        tmp_path / "hl_hyperevm_yield_stack" / "snapshot.json",
        {"inputs": {"morpho_feusd_apy_pct": 6.55, "morpho_feusd_tvl_usd": 10_000_000.0, "hlp_apr_pct": 9.0}},
    )
    closes = {c: [100.0] * 60 for c in ap.CTA_UNIVERSE}
    cfg_ap = ap.AutopilotConfig(
        max_single_sleeve_weight=0.20,
        min_stat_arb_weight=0.20,
        min_xs_funding_shock_weight=0.15,
        enable_go_live_gate_scaling=False,
        enable_portable_alpha_overlay=True,
        max_portable_alpha_overlay_weight=0.15,
        portable_alpha_target_port_vol_pct=4.5,
        enable_yield_bearing_margin_collateral=False,
        enable_standing_margin_netting_recycle=False,
    )
    r0 = ap.run_autopilot_tick(data_root=tmp_path, now_ms=t0, cfg=cfg_ap, daily_closes=closes)
    pa0 = r0["state"]["risk_telemetry"]["portable_alpha"]
    assert pa0["enabled"] is True
    assert pa0["overlay_total_usd"] > 0.0

    # Advance 24h: BOTH sleeves earn ONLY Tier-0 idle sweep yield (zero trading alpha!)
    xs_idle_24h = 22_500.0 * (0.0655 / 365.0)
    sa_idle_24h = 50_000.0 * (0.0655 / 365.0)
    xs_st1 = json.loads((xs_dir / "state.json").read_text())
    xs_st1["equity_usd"] = round(50_000.0 + xs_idle_24h, 6)
    xs_st1["cum_idle_yield_usd"] = round(xs_idle_24h, 6)
    _write_json(xs_dir / "state.json", xs_st1)

    sa_st1 = json.loads((sa_dir / "state.json").read_text())
    sa_st1["equity_usd"] = round(100_000.0 + sa_idle_24h, 6)
    sa_st1["cum_idle_yield_usd"] = round(sa_idle_24h, 6)
    _write_json(sa_dir / "state.json", sa_st1)

    r1 = ap.run_autopilot_tick(data_root=tmp_path, now_ms=t1, cfg=cfg_ap, daily_closes=closes)
    pa1 = r1["state"]["risk_telemetry"]["portable_alpha"]
    # Pure alpha == 0 => overlay net PnL MUST be strictly negative (exact Tier-0 opportunity cost of overlay margin!)
    assert pa1["tick_overlay_opp_cost_usd"] > 0.0
    assert pa1["tick_overlay_net_pnl_usd"] <= 0.0
    assert pa1["tick_overlay_net_pnl_usd"] == pytest.approx(-pa1["tick_overlay_opp_cost_usd"], abs=1e-2)
    # Invariant 4: management fee base mult remains <= 1.0 (physical NAV only)
    assert 0.0 <= r1["state"]["risk_telemetry"]["mgmt_fee_base_mult"] <= 1.0


# --------------------------------------------------------------------------- 4. P0/P1/P2 Audit Fixes


def test_p0_go_live_gate_true_max_dd_rejects_plus20_to_minus15_and_fail_closed_telemetry(tmp_path: Path) -> None:
    """P0 #1 & #2: +20% -> -15% (+2% equity, 15% MaxDD) MUST fail autopilot_surplus_dd; missing telemetry MUST fail closed."""
    t0 = 1_796_000_000_000
    # Seed ticks.parquet: $250k -> $300k (+20%) -> $255k (-15% from peak, still +2% above start!)
    ap_dir = tmp_path / "hl_autopilot"
    ap_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [
            {"tick_ms": t0, "equity_usd": 250_000.0, "net_equity_usd": 250_000.0},
            {"tick_ms": t0 + 7 * 86_400_000, "equity_usd": 300_000.0, "net_equity_usd": 300_000.0},
            {"tick_ms": t0 + 15 * 86_400_000, "equity_usd": 255_000.0, "net_equity_usd": 255_000.0},
        ]
    ).to_parquet(ap_dir / "ticks.parquet", index=False)

    ov_complete = {
        "autopilot": {
            "starting_capital_usd": 250_000.0,
            "gross_equity_usd": 255_000.0,
            "net_equity_usd": 255_000.0,
            "equity_usd": 255_000.0,
            "hwm_net_share_price": 1.20,
            "net_share_price": 1.02,
        },
        "attribution": {"real_alo_fill_rate_pct": 92.0, "total_fills": 40},
        "worker_status": {"jobs": [{"name": "autopilot_allocator", "state": "ok"}]},
        "testnet_audit_recent": [{"mode": "testnet_live", "is_agent_wallet": True}],
        "circuit_breaker": {"tripped": False},
        "reconciliation": {"ok": True},
        "testnet_risk": {"drawdown_from_peak_pct": 1.5, "capital_loss_pct": 1.0, "unmanaged_orphan_positions": 0},
    }
    payback = pb.build_payback_payload(tmp_path, overview=ov_complete)
    c3 = next(c for c in payback["go_live_gate"]["criteria"] if c["id"] == "autopilot_surplus_dd")
    assert c3["passed"] is False
    assert c3["max_drawdown_pct"] == pytest.approx(15.0, abs=0.1)
    assert "MaxDD 15.00%" in c3["actual_en"]

    # Direct fail-closed checks on missing reconciliation / circuit_breaker / testnet_risk
    base_strats = [
        {
            "strategy_id": "autopilot",
            "starting_capital_usd": 250_000.0,
            "current_equity_usd": 252_000.0,
            "net_delta_pct": 0.8,
            "net_carry_per_day_usd": 100.0,
        }
    ]
    gate_missing = pb._build_go_live_gate(
        base_strats,
        [{"strategy_id": "stat_arb_paper", "closed_count": 10, "paid_back_count": 8}],
        [{"strategy_id": "autopilot", "days_observed": 20.0, "fee_to_carry_ratio": 0.1}],
        {"attribution": {"real_alo_fill_rate_pct": 95.0, "total_fills": 50}, "worker_status": {"jobs": [{"state": "ok"}]}},
        testnet_risk={},
    )
    crit_by_id = {c["id"]: c for c in gate_missing["criteria"]}
    assert crit_by_id["reconciliation_clean"]["passed"] is False
    assert crit_by_id["reconciliation_clean"]["actual_en"] == "No telemetry"
    assert crit_by_id["global_circuit_breaker_clear"]["passed"] is False
    assert crit_by_id["global_circuit_breaker_clear"]["actual_en"] == "No telemetry"
    assert crit_by_id["testnet_alo_quality"]["passed"] is False
    assert crit_by_id["testnet_alo_quality"]["testnet_risk_telemetry_present"] is False

    # Severe paper<->live reconciliation bridge drift (-693.9 bps) MUST fail reconciliation_clean even when recon.ok=True!
    gate_bridge_bad = pb._build_go_live_gate(
        base_strats,
        [],
        [],
        {"reconciliation": {"ok": True}, "circuit_breaker": {"tripped": False}},
        reconciliation_bridge={"total_tracking_diff_bps": -693.9, "universe_mismatch_bps": -553.9},
    )
    rc_bad = next(c for c in gate_bridge_bad["criteria"] if c["id"] == "reconciliation_clean")
    assert rc_bad["passed"] is False
    assert rc_bad["bridge_tracking_diff_bps"] == pytest.approx(-693.9)
    assert "Bridge diff -694 bps" in rc_bad["actual_en"]


def test_p1_etag_stable_across_ttl_buckets_and_dead_field_removed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """ETag must stay stable when monotonic clock crosses 30s/60s TTL boundaries without file changes, keeping no-store."""
    _write_json(tmp_path / "hl_autopilot" / "state.json", {"equity_usd": 250_500.0, "starting_capital_usd": 250_000.0})
    _write_json(tmp_path / "hl_worker_status.json", {"heartbeat_utc": "2026-12-05 19:00:00 UTC", "jobs": []})

    fake_clock = [1000.0]
    monkeypatch.setattr(api_app.time, "monotonic", lambda: fake_clock[0])

    app = api_app.create_app(data_root=tmp_path, build_sha="testsha")
    client = TestClient(app)

    r1 = client.get("/api/v1/analytics")
    assert r1.status_code == 200
    assert r1.headers.get("cache-control") == "no-store"
    etag1 = r1.headers["etag"]

    # Advance monotonic clock by 180 seconds (3x 60s buckets) AND update worker_status heartbeat
    fake_clock[0] = 1180.0
    _write_json(tmp_path / "hl_worker_status.json", {"heartbeat_utc": "2026-12-05 19:03:00 UTC", "jobs": []})

    # Analytics & attribution ETags MUST stay unchanged and return 304!
    r2 = client.get("/api/v1/analytics", headers={"If-None-Match": etag1})
    assert r2.status_code == 304
    assert r2.headers["etag"] == etag1
    assert r2.headers.get("cache-control") == "no-store"

    ra1 = client.get("/api/v1/autopilot/attribution")
    assert ra1.status_code == 200
    fake_clock[0] = 1360.0
    _write_json(tmp_path / "hl_worker_status.json", {"heartbeat_utc": "2026-12-05 19:06:00 UTC", "jobs": []})
    ra2 = client.get("/api/v1/autopilot/attribution", headers={"If-None-Match": ra1.headers["etag"]})
    assert ra2.status_code == 304

    # P2 dead field check: hype_funding_30d_observed removed from HyperEvmYieldInputs
    assert not hasattr(hys.HyperEvmYieldInputs, "hype_funding_30d_observed")
    assert hasattr(hys.HyperEvmYieldInputs, "hype_funding_30d_available")


def test_wave4_pr2_full_registration_scheduler_autopilot_metrics_analytics(tmp_path: Path) -> None:
    """All 5 XS sleeves are registered across Scheduler (31 jobs), Capital Efficiency, Netting, Analytics, and Metrics."""
    jobs = {j.name: j for j in sched.build_job_specs()}
    assert len(jobs) == 31
    assert jobs["xs_clv_pressure_paper"].minutes == (6,)
    assert jobs["xs_funding_vr_paper"].minutes == (16,)
    ap_cmd = jobs["autopilot_allocator"].build_command(Path("/app"), tmp_path, False)
    assert "--min-xs-clv-pressure-weight" in ap_cmd
    assert "--min-xs-funding-vr-weight" in ap_cmd
    assert "--enable-portable-alpha-overlay" in ap_cmd
    sv_cmd = jobs["xs_session_vol_paper"].build_command(Path("/app"), tmp_path, False)
    assert "--dvol-spike-guard" in sv_cmd

    for s_id in ("xs_clv_pressure_paper", "xs_funding_vr_paper"):
        assert s_id in ce.HYPERCORE_MARGIN_SLEEVES
        assert s_id in risk.STRATEGY_NAMES
        assert s_id in ap.SLEEVE_CATEGORY
        assert s_id in ap.PORTABLE_ALPHA_ELIGIBLE_SLEEVES

    # Verify overlay_alloc_usd flows through build_autopilot_netting_snapshot without inflating nav_base
    _write_json(
        tmp_path / "hl_xs_clv_pressure_paper" / "state.json",
        {"equity_usd": 50_000.0, "positions": {"BTC": {"coin": "BTC", "signed_notional_usd": 25_000.0}}},
    )
    _write_json(
        tmp_path / "hl_xs_funding_vr_paper" / "state.json",
        {"equity_usd": 50_000.0, "positions": {"BTC": {"coin": "BTC", "signed_notional_usd": -25_000.0}}},
    )
    ap_st = {
        "gross_equity_usd": 200_000.0,
        "sleeve_allocations_usd": {"xs_clv_pressure_paper": 20_000.0, "xs_funding_vr_paper": 20_000.0},
    }
    snap_base = pn.build_autopilot_netting_snapshot(tmp_path, ap_st, avg_perp_leverage=3.0)
    snap_ov = pn.build_autopilot_netting_snapshot(
        tmp_path,
        ap_st,
        avg_perp_leverage=3.0,
        overlay_alloc_usd={"xs_clv_pressure_paper": 10_000.0, "xs_funding_vr_paper": 10_000.0},
    )
    assert snap_ov["standing_freed_margin_usd"] == pytest.approx(snap_base["standing_freed_margin_usd"] * 1.5, abs=0.05)

    # Metrics render both new XS sleeves cleanly
    prom = prom_metrics.render_prometheus_metrics(
        {
            "xs_clv_pressure_paper": {"equity_usd": 50_100.0, "starting_capital_usd": 50_000.0, "gross_leverage": 1.5, "positions": {}},
            "xs_funding_vr_paper": {"equity_usd": 50_200.0, "starting_capital_usd": 50_000.0, "gross_leverage": 1.5, "positions": {}},
        }
    )
    assert 'strategy="xs_clv_pressure_paper"' in prom
    assert 'strategy="xs_funding_vr_paper"' in prom


# --------------------------------------------------------------------------- 5. Codex Review Regression Tests


def test_dvol_guard_unpacks_fetch_deribit_btc_dvol_tuple(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """P1: live fetch_deribit_btc_dvol() returns (dvol, ratio_24h) tuple and MUST activate the 0.40x guard."""
    from hl_quant import hl_mm_avellaneda_stoikov as mm_as

    now_ms = 1_796_480_000_000
    ctxs, candles, funding = _make_liq_universe_and_series(now_ms=now_ms, n_hours=420)
    sv_cfg = xs_sv.default_xs_session_vol_config(
        enable_dvol_spike_guard=True,
        dvol_spike_level=65.0,
        dvol_spike_24h_ratio=1.12,
        dvol_spike_ratio_min_level=48.0,
        dvol_spike_gross_scale=0.40,
        weight_ema_alpha=1.0,
    )

    class _DummyClient:
        pass

    # Baseline calm tuple (35.0, 1.02)
    monkeypatch.setattr(mm_as, "fetch_deribit_btc_dvol", lambda _client, **_kw: (35.0, 1.02))
    res_calm = xs_sv.run_xs_session_vol_paper_tick(
        _DummyClient(),  # type: ignore[arg-type]
        state_dir=tmp_path / "sv_tuple_calm",
        cfg=sv_cfg,
        now_ms=now_ms,
        live_ctxs=ctxs,
        candles_by_coin=candles,
        funding_by_coin=funding,
    )
    assert res_calm["state"]["dvol_guard"]["active"] is False
    assert res_calm["state"]["dvol_guard"]["btc_dvol"] == pytest.approx(35.0)
    calm_gross = res_calm["state"]["gross_leverage"]
    assert calm_gross > 0.5

    # Spike tuple (82.5, 1.05) -> MUST unpack and cut gross exposure to 0.40x!
    monkeypatch.setattr(mm_as, "fetch_deribit_btc_dvol", lambda _client, **_kw: (82.5, 1.05))
    res_spike = xs_sv.run_xs_session_vol_paper_tick(
        _DummyClient(),  # type: ignore[arg-type]
        state_dir=tmp_path / "sv_tuple_spike",
        cfg=sv_cfg,
        now_ms=now_ms,
        live_ctxs=ctxs,
        candles_by_coin=candles,
        funding_by_coin=funding,
    )
    assert res_spike["state"]["dvol_guard"]["active"] is True
    assert res_spike["state"]["dvol_guard"]["btc_dvol"] == pytest.approx(82.5)
    assert res_spike["state"]["dvol_guard"]["gross_scale"] == pytest.approx(0.40)
    assert res_spike["state"]["gross_leverage"] < calm_gross * 0.55


def test_post_deadband_neutrality_guard_discrete_dust_removal_no_overshoot() -> None:
    """P2: 12 x $250 longs + 1 x -$1,500 short (+$1,500 net) must NOT overshoot to -$1,500."""
    eq_u = 50_000.0
    max_bound = 0.025 * eq_u  # $1,250
    planned = {f"L{i}": 250.0 for i in range(12)}
    planned["S0"] = -1_500.0
    proj = xsec._project_post_deadband_targets(
        planned,
        raw_targets=planned,
        skipped_coins=[],
        equity_usd=eq_u,
        max_net_delta_frac=0.025,
        min_position_notional_usd=250.0,
    )
    net_after = sum(proj.values())
    assert abs(net_after) <= max_bound + 1e-6
    # Kept most long legs rather than dropping all 12
    nonzero_longs = [v for k, v in proj.items() if k.startswith("L") and abs(v) > 1e-6]
    assert len(nonzero_longs) >= 10
    assert all(abs(v) >= 250.0 - 1e-6 for v in proj.values() if abs(v) > 1e-6)

    # Also test extreme opposite-side flip when min_notional > 2 * max_bound
    extreme = {"L0": 3_000.0, "S0": -4_500.0}  # -$1,500 net, S0 trims to -$3,000 -> $0 net
    proj_ext = xsec._project_post_deadband_targets(
        extreme,
        raw_targets=extreme,
        skipped_coins=[],
        equity_usd=50_000.0,
        max_net_delta_frac=0.025,
        min_position_notional_usd=3_000.0,
    )
    assert abs(sum(proj_ext.values())) <= 1_250.0 + 1e-6


def test_overview_etag_revalidates_on_sla_expiry_and_bounded_clock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P2: /api/v1/overview returns 304 within window, but returns 200 immediately when artifact SLA expires."""
    import os

    ap_path = tmp_path / "hl_autopilot" / "state.json"
    ws_path = tmp_path / "hl_worker_status.json"
    _write_json(ap_path, {"equity_usd": 250_500.0, "starting_capital_usd": 250_000.0})
    _write_json(ws_path, {"heartbeat_utc": "2026-12-05 19:00:00 UTC", "jobs": []})

    base_wall = 1_796_500_000.0
    os.utime(ap_path, (base_wall, base_wall))
    os.utime(ws_path, (base_wall, base_wall))

    fake_wall = [base_wall + 10.0]
    monkeypatch.setattr(api_app.time, "time", lambda: fake_wall[0])

    app = api_app.create_app(data_root=tmp_path, build_sha="testsha")
    client = TestClient(app)

    r1 = client.get("/api/v1/overview")
    assert r1.status_code == 200
    assert r1.json()["artifact_freshness"]["autopilot"]["is_stale"] is False
    etag1 = r1.headers["etag"]

    # Within same 120s revalidation bucket & SLA still fresh -> 304 Not Modified
    fake_wall[0] = base_wall + 30.0
    r2 = client.get("/api/v1/overview", headers={"If-None-Match": etag1})
    assert r2.status_code == 304

    # Worker stops writing files; wall clock advances past autopilot 300-min SLA -> MUST return 200 & is_stale=True!
    fake_wall[0] = base_wall + 310.0 * 60.0
    r3 = client.get("/api/v1/overview", headers={"If-None-Match": etag1})
    assert r3.status_code == 200
    assert r3.headers["etag"] != etag1
    assert r3.json()["artifact_freshness"]["autopilot"]["is_stale"] is True


def test_portable_alpha_overlay_charges_entry_and_exit_trading_costs(tmp_path: Path) -> None:
    """P2: Enabling, resizing, or unwinding Portable Alpha overlay deducts executable trading costs from NAV & churn."""
    t0 = 1_796_400_000_000
    t1 = t0 + 3_600_000
    t2 = t1 + 3_600_000
    xs_dir = tmp_path / "hl_xs_funding_shock_paper"
    sa_dir = tmp_path / "hl_stat_arb_paper"
    _write_json(
        xs_dir / "state.json",
        {
            "starting_capital_usd": 50_000.0,
            "equity_usd": 50_000.0,
            "margin_locked_usd": 25_000.0,
            "gross_notional_usd": 75_000.0,
            "gross_leverage": 1.5,
            "swept_treasury_usd": 22_500.0,
            "cum_idle_yield_usd": 0.0,
            "reserve_apr_pct": 6.55,
            "positions": {
                "SOL": {"coin": "SOL", "signed_notional_usd": 37_500.0},
                "DOGE": {"coin": "DOGE", "signed_notional_usd": -37_500.0},
            },
        },
    )
    _write_json(
        sa_dir / "state.json",
        {
            "starting_capital_usd": 100_000.0,
            "equity_usd": 100_000.0,
            "margin_locked_usd": 45_000.0,
            "swept_treasury_usd": 50_000.0,
            "cum_idle_yield_usd": 0.0,
            "reserve_apr_pct": 6.55,
            "positions": {
                "BTC/ETH": {
                    "coin_a": "BTC",
                    "coin_b": "ETH",
                    "sign_a": 1.0,
                    "notional_a_usd": 45_000.0,
                    "notional_b_usd": 45_000.0,
                    "margin_locked_usd": 45_000.0,
                }
            },
        },
    )
    _write_json(
        tmp_path / "hl_hyperevm_yield_stack" / "snapshot.json",
        {"inputs": {"morpho_feusd_apy_pct": 6.55, "morpho_feusd_tvl_usd": 10_000_000.0, "hlp_apr_pct": 9.0}},
    )
    closes = {c: [100.0] * 60 for c in ap.CTA_UNIVERSE}
    base_kwargs = dict(
        max_single_sleeve_weight=0.20,
        min_stat_arb_weight=0.20,
        min_xs_funding_shock_weight=0.15,
        enable_go_live_gate_scaling=False,
        max_portable_alpha_overlay_weight=0.15,
        portable_alpha_target_port_vol_pct=4.5,
        enable_yield_bearing_margin_collateral=False,
        enable_standing_margin_netting_recycle=False,
        min_rebalance_interval_hours=24.0,
    )

    # Tick 0: overlay OFF on initial deploy
    r0 = ap.run_autopilot_tick(
        data_root=tmp_path,
        now_ms=t0,
        cfg=ap.AutopilotConfig(**base_kwargs, enable_portable_alpha_overlay=False),
        daily_closes=closes,
    )
    st0 = r0["state"]
    assert st0["risk_telemetry"]["portable_alpha"]["overlay_total_usd"] == 0.0
    assert st0["risk_telemetry"]["portable_alpha"]["tick_overlay_rebal_cost_usd"] == 0.0
    cum_cost_0 = st0["cum_rebalance_cost_usd"]

    # Tick 1: enable overlay ON existing deployed sleeves (no physical rebalance because cooldown=24h)
    r1 = ap.run_autopilot_tick(
        data_root=tmp_path,
        now_ms=t1,
        cfg=ap.AutopilotConfig(**base_kwargs, enable_portable_alpha_overlay=True),
        daily_closes=closes,
    )
    st1 = r1["state"]
    pa1 = st1["risk_telemetry"]["portable_alpha"]
    assert st1["risk_telemetry"]["rebalanced_this_tick"] is False
    assert pa1["overlay_total_usd"] > 10_000.0
    assert pa1["tick_overlay_rebal_cost_usd"] > 5.0
    assert st1["cum_rebalance_cost_usd"] == pytest.approx(cum_cost_0 + pa1["tick_overlay_rebal_cost_usd"], abs=1e-3)
    assert abs(st1["unattributed_pnl_breakdown_usd"]["fee_accrual_rounding_usd"]) < 0.05

    # Tick 2: unwind overlay to $0 (e.g. disabling overlay / governor halt) -> MUST charge exit cost too!
    cum_cost_1 = st1["cum_rebalance_cost_usd"]
    r2 = ap.run_autopilot_tick(
        data_root=tmp_path,
        now_ms=t2,
        cfg=ap.AutopilotConfig(**base_kwargs, enable_portable_alpha_overlay=False),
        daily_closes=closes,
    )
    st2 = r2["state"]
    pa2 = st2["risk_telemetry"]["portable_alpha"]
    assert pa2["overlay_total_usd"] == 0.0
    assert pa2["tick_overlay_rebal_cost_usd"] > 5.0
    assert st2["cum_rebalance_cost_usd"] >= cum_cost_1 + pa2["tick_overlay_rebal_cost_usd"] - 1e-3
    assert abs(st2["unattributed_pnl_breakdown_usd"]["fee_accrual_rounding_usd"]) < 0.05


def test_dvol_spike_guard_bypasses_deadband_on_already_open_book(tmp_path: Path) -> None:
    """P2 (Round 2): DVOL spike on an already-open book MUST cut gross exposure despite 3% turnover deadband."""
    t0 = 1_796_480_000_000
    t1 = t0 + 3_600_000
    ctxs, candles, funding = _make_liq_universe_and_series(now_ms=t0, n_hours=420, n_coins=20)
    sv_cfg = xs_sv.default_xs_session_vol_config(
        target_gross_leverage=1.5,
        rebalance_deadband_frac=0.03,
        weight_ema_alpha=0.04,
        enable_dvol_spike_guard=True,
        dvol_spike_level=65.0,
        dvol_spike_gross_scale=0.40,
    )
    st_dir = tmp_path / "sv_open_book"

    # Tick 0: calm DVOL=35 -> opens full ~1.5x gross book (~$75k across 20 legs)
    r0 = xs_sv.run_xs_session_vol_paper_tick(
        state_dir=st_dir,
        cfg=sv_cfg,
        now_ms=t0,
        live_ctxs=ctxs,
        candles_by_coin=candles,
        funding_by_coin=funding,
        btc_dvol_snap={"ok": True, "btc_dvol": 35.0, "btc_dvol_24h_ratio": 1.01},
    )
    gross0 = r0["state"]["gross_leverage"]
    assert gross0 >= 1.2

    # Tick 1: DVOL spikes to 82.5 on the already-open book (each leg cut < $1,500 3% deadband!)
    # Guard MUST bypass deadband and reduce executed gross to ~0.60x while preserving neutrality.
    r1 = xs_sv.run_xs_session_vol_paper_tick(
        state_dir=st_dir,
        cfg=sv_cfg,
        now_ms=t1,
        live_ctxs=ctxs,
        candles_by_coin=candles,
        funding_by_coin=funding,
        btc_dvol_snap={"ok": True, "btc_dvol": 82.5, "btc_dvol_24h_ratio": 1.05},
    )
    st1 = r1["state"]
    assert st1["dvol_guard"]["active"] is True
    assert st1["gross_leverage"] <= 0.65
    assert st1["gross_leverage"] < gross0 * 0.50
    assert abs(st1["net_dollar_exposure_usd"]) / max(st1["equity_usd"], 1.0) <= 0.025 + 1e-6


def test_portable_alpha_realized_vol_cap_shuts_down_overlay_end_to_end(tmp_path: Path) -> None:
    """P2 (Round 2): Causal realized vol > 4.5% from ticks.parquet (even with NaN legacy nav_guard) MUST zero overlay."""
    t_now = 1_796_500_000_000
    xs_dir = tmp_path / "hl_xs_funding_shock_paper"
    sa_dir = tmp_path / "hl_stat_arb_paper"
    _write_json(
        xs_dir / "state.json",
        {
            "starting_capital_usd": 50_000.0,
            "equity_usd": 50_000.0,
            "margin_locked_usd": 25_000.0,
            "gross_notional_usd": 75_000.0,
            "gross_leverage": 1.5,
            "swept_treasury_usd": 22_500.0,
            "cum_idle_yield_usd": 0.0,
            "reserve_apr_pct": 6.55,
            "positions": {"SOL": {"coin": "SOL", "signed_notional_usd": 37_500.0}, "DOGE": {"coin": "DOGE", "signed_notional_usd": -37_500.0}},
        },
    )
    _write_json(
        sa_dir / "state.json",
        {
            "starting_capital_usd": 100_000.0,
            "equity_usd": 100_000.0,
            "margin_locked_usd": 45_000.0,
            "swept_treasury_usd": 50_000.0,
            "cum_idle_yield_usd": 0.0,
            "reserve_apr_pct": 6.55,
            "positions": {"BTC/ETH": {"coin_a": "BTC", "coin_b": "ETH", "sign_a": 1.0, "notional_a_usd": 45_000.0, "notional_b_usd": 45_000.0, "margin_locked_usd": 45_000.0}},
        },
    )
    _write_json(
        tmp_path / "hl_hyperevm_yield_stack" / "snapshot.json",
        {"inputs": {"morpho_feusd_apy_pct": 6.55, "morpho_feusd_tvl_usd": 10_000_000.0, "hlp_apr_pct": 9.0}},
    )
    # Seed 10 daily ticks with +-1.0% daily swings (~19% annualized realized vol >> 4.5% cap)
    # Include NaN nav_guard_triggered on legacy rows to verify legacy rows are NOT dropped!
    ap_dir = tmp_path / "hl_autopilot"
    ap_dir.mkdir(parents=True, exist_ok=True)
    tick_rows = []
    for d in range(10, 0, -1):
        eq_v = 250_000.0 * (1.01 if d % 2 == 0 else 0.99)
        tick_rows.append(
            {
                "tick_ms": t_now - d * 86_400_000,
                "equity_usd": eq_v,
                "nav_guard_triggered": float("nan") if d > 5 else False,
            }
        )
    pd.DataFrame(tick_rows).to_parquet(ap_dir / "ticks.parquet", index=False)

    closes = {c: [100.0] * 60 for c in ap.CTA_UNIVERSE}
    cfg_ap = ap.AutopilotConfig(
        max_single_sleeve_weight=0.20,
        min_stat_arb_weight=0.20,
        min_xs_funding_shock_weight=0.15,
        enable_go_live_gate_scaling=False,
        enable_portable_alpha_overlay=True,
        max_portable_alpha_overlay_weight=0.15,
        portable_alpha_target_port_vol_pct=4.5,
        enable_yield_bearing_margin_collateral=False,
        enable_standing_margin_netting_recycle=False,
    )
    res = ap.run_autopilot_tick(data_root=tmp_path, now_ms=t_now, cfg=cfg_ap, daily_closes=closes)
    pa = res["state"]["risk_telemetry"]["portable_alpha"]
    assert pa["realized_port_vol_pct"] is not None
    assert pa["realized_port_vol_pct"] > 10.0
    assert pa["vol_governor_mult"] == 0.0
    assert pa["overlay_total_usd"] == 0.0
    assert pa["active"] is False


def test_dvol_guard_bypasses_turnover_deadband_on_existing_open_book(tmp_path: Path) -> None:
    """P2 Round-2: DVOL spike on an ALREADY-OPEN book must bypass the 3% per-coin deadband and cut gross to ~0.60x."""
    t0 = 1_796_480_000_000
    t1 = t0 + 3_600_000
    ctxs, candles, funding = _make_liq_universe_and_series(now_ms=t0, n_hours=420, n_coins=24)
    sv_cfg = xs_sv.default_xs_session_vol_config(
        target_gross_leverage=1.5,
        rebalance_deadband_frac=0.03,
        weight_ema_alpha=0.04,
        enable_dvol_spike_guard=True,
        dvol_spike_level=65.0,
        dvol_spike_gross_scale=0.40,
    )
    st_dir = tmp_path / "sv_open_book"

    # Tick 0: calm DVOL -> open full ~1.5x balanced book across 24 coins (~$3k/coin, so 60% trim is ~<$1,800)
    r0 = xs_sv.run_xs_session_vol_paper_tick(
        state_dir=st_dir,
        cfg=sv_cfg,
        now_ms=t0,
        live_ctxs=ctxs,
        candles_by_coin=candles,
        funding_by_coin=funding,
        btc_dvol_snap={"ok": True, "btc_dvol": 35.0, "btc_dvol_24h_ratio": 1.01},
    )
    gross_0 = r0["state"]["gross_leverage"]
    assert gross_0 > 1.2

    # Tick 1 (1h later): DVOL spikes to 82.0 on the EXISTING open book -> MUST bypass deadband and cut gross <= 0.65x!
    r1 = xs_sv.run_xs_session_vol_paper_tick(
        state_dir=st_dir,
        cfg=sv_cfg,
        now_ms=t1,
        live_ctxs=ctxs,
        candles_by_coin=candles,
        funding_by_coin=funding,
        btc_dvol_snap={"ok": True, "btc_dvol": 82.0, "btc_dvol_24h_ratio": 1.05},
    )
    assert r1["state"]["dvol_guard"]["active"] is True
    assert r1["state"]["gross_leverage"] <= 0.65
    assert r1["state"]["gross_leverage"] < gross_0 * 0.55
    assert abs(r1["state"]["net_dollar_exposure_usd"]) / r1["state"]["equity_usd"] <= 0.025 + 1e-4


def test_portable_alpha_realized_vol_cap_shuts_down_overlay_end_to_end(tmp_path: Path) -> None:
    """P2 Round-2: Realized portfolio volatility > 4.5% from ticks.parquet shuts down overlay in run_autopilot_tick."""
    t0 = 1_796_400_000_000
    day_ms = 86_400_000
    xs_dir = tmp_path / "hl_xs_funding_shock_paper"
    sa_dir = tmp_path / "hl_stat_arb_paper"
    _write_json(
        xs_dir / "state.json",
        {
            "starting_capital_usd": 50_000.0,
            "equity_usd": 50_200.0,
            "margin_locked_usd": 25_000.0,
            "gross_notional_usd": 75_000.0,
            "gross_leverage": 1.5,
            "swept_treasury_usd": 22_500.0,
            "cum_idle_yield_usd": 5.0,
            "reserve_apr_pct": 6.55,
            "positions": {"BTC": {"coin": "BTC", "signed_notional_usd": 25_000.0}, "ETH": {"coin": "ETH", "signed_notional_usd": -25_000.0}},
        },
    )
    _write_json(
        sa_dir / "state.json",
        {
            "starting_capital_usd": 100_000.0,
            "equity_usd": 100_400.0,
            "margin_locked_usd": 45_000.0,
            "swept_treasury_usd": 50_000.0,
            "cum_idle_yield_usd": 10.0,
            "reserve_apr_pct": 6.55,
            "positions": {"BTC/ETH": {"coin_a": "BTC", "coin_b": "ETH", "sign_a": 1.0, "notional_a_usd": 45_000.0, "notional_b_usd": 45_000.0, "margin_locked_usd": 45_000.0}},
        },
    )
    _write_json(
        tmp_path / "hl_hyperevm_yield_stack" / "snapshot.json",
        {"inputs": {"morpho_feusd_apy_pct": 6.55, "morpho_feusd_tvl_usd": 10_000_000.0, "hlp_apr_pct": 9.0}},
    )
    # Seed 8 daily ticks with alternating +/-0.45% daily swings (~8.5% annualized realized vol > 4.5% cap!)
    # while keeping final equity at HWM (DD == 0%) so ONLY the realized-volatility governor shuts down the overlay.
    eq_series = [250_000.0, 251_125.0, 250_000.0, 251_250.0, 250_100.0, 251_350.0, 250_200.0, 251_500.0]
    ap_dir = tmp_path / "hl_autopilot"
    ap_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [
            {"tick_ms": t0 - (len(eq_series) - i) * day_ms, "equity_usd": eq, "nav_guard_triggered": False}
            for i, eq in enumerate(eq_series)
        ]
    ).to_parquet(ap_dir / "ticks.parquet", index=False)

    closes = {c: [100.0] * 60 for c in ap.CTA_UNIVERSE}
    cfg_ap = ap.AutopilotConfig(
        max_single_sleeve_weight=0.20,
        min_stat_arb_weight=0.20,
        min_xs_funding_shock_weight=0.15,
        enable_go_live_gate_scaling=False,
        enable_portable_alpha_overlay=True,
        max_portable_alpha_overlay_weight=0.15,
        portable_alpha_target_port_vol_pct=4.5,
        enable_yield_bearing_margin_collateral=False,
        enable_standing_margin_netting_recycle=False,
    )
    res = ap.run_autopilot_tick(data_root=tmp_path, now_ms=t0, cfg=cfg_ap, daily_closes=closes)
    pa = res["state"]["risk_telemetry"]["portable_alpha"]
    assert pa["realized_port_vol_pct"] is not None
    assert pa["realized_port_vol_pct"] > 4.5
    assert pa["vol_governor_mult"] == 0.0
    assert pa["overlay_total_usd"] == 0.0
    assert pa["active"] is False
