"""Offline unit tests for Wave 2 PR #1: Liquidity Ladder, Sleeve DD Brake & CEXxDEX Capacity."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from hl_quant import hl_analytics_risk as ar
from hl_quant import hl_autopilot as ap
from hl_quant import metrics as m
from hl_quant import scheduler as sched


def test_w2_pr1_cex_dex_paper_l2_capacity_and_fallback(tmp_path: Path):
    # Fallback when snapshot is missing
    cap_def = ar._estimate_strategy_capacity(tmp_path, "cex_dex_paper", 10_000.0)
    assert cap_def["capacity_cap_usd"] == pytest.approx(250_000.0)

    # With snapshot candidates across 2 venues
    cxd_dir = tmp_path / "hl_cex_dex_paper"
    cxd_dir.mkdir(parents=True, exist_ok=True)
    (cxd_dir / "snapshot.json").write_text(
        json.dumps(
            {
                "candidates": [
                    {"coin": "BTC", "cex_venue": "binance", "spread_apr_pct": 18.0, "hl_vol_usd": 20_000_000.0, "cex_vol_usd": 30_000_000.0},
                    {"coin": "ETH", "cex_venue": "bybit", "spread_apr_pct": 15.0, "hl_vol_usd": 10_000_000.0, "cex_vol_usd": 15_000_000.0},
                    {"coin": "SOL", "cex_venue": "okx", "spread_apr_pct": 0.0, "hl_vol_usd": 10_000_000.0, "cex_vol_usd": 10_000_000.0},
                ]
            }
        ),
        encoding="utf-8",
    )
    cap_live = ar._estimate_strategy_capacity(tmp_path, "cex_dex_paper", 50_000.0)
    assert cap_live["capacity_cap_usd"] == pytest.approx(400_000.0)
    # Two venues cannot each stay within 25% of the book: the figure is their depth, and the note says so.
    assert cap_live["bottleneck_note"] == "HL x 2 CEX: L2 depth only, <=25%/CEX needs 4+ venues"

    four = [
        {"coin": c, "cex_venue": v, "spread_apr_pct": 18.0, "hl_vol_usd": 1e7, "cex_vol_usd": 1e7}
        for c, v in (("BTC", "binance"), ("ETH", "bybit"), ("SOL", "okx"), ("TAO", "gate"))
    ]
    (cxd_dir / "snapshot.json").write_text(json.dumps({"candidates": four}), encoding="utf-8")
    cap_four = ar._estimate_strategy_capacity(tmp_path, "cex_dex_paper", 50_000.0)
    assert (cap_four["capacity_cap_usd"], cap_four["bottleneck_note"]) == (600_000.0, "HL x 4 CEX L2 (<=25%/CEX)")


def test_w2_pr1_compute_liquidity_ladder():
    alloc = {
        "tier0_lending_reserve": 50_000.0,
        "hlp_savings_reserve": 12_500.0,
        "spot_perp_paper": 75_000.0,  # deployed_frac=0.80 -> 15k idle T+0, 10k Boros locked T+4d, 50k T+1h
        "crisis_cta": 12_500.0,  # cta_gross_leverage=0.60 -> 5k idle T+0, 7.5k T+1h
    }
    sleeves = {"spot_perp_paper": {"deployed_frac": 0.80}}
    ll = ap.compute_liquidity_ladder(alloc, sleeves, boros_locked_usd=10_000.0, cta_gross_leverage=0.60)
    assert ll["total_usd"] == pytest.approx(150_000.0)
    assert ll["t0_instant_usd"] == pytest.approx(70_000.0)
    assert ll["t4d_locked_usd"] == pytest.approx(22_500.0)
    assert ll["t1h_liquid_usd"] == pytest.approx(57_500.0)
    assert ll["t0_instant_pct"] + ll["t1h_liquid_pct"] + ll["t4d_locked_pct"] == pytest.approx(100.0, abs=0.05)


def test_w2_pr1_sleeve_dd_brake_warn_and_stop(tmp_path: Path):
    # Warn sleeve at 2.5% DD -> cap halved (40% -> 20%); Stop sleeve at 5.0% DD -> cap 0%
    sleeves = {
        "spot_perp_paper": {"active": True, "returns": [0.002] * 12, "deployed_frac": 1.0, "positions_count": 2, "trailing_dd_pct": 0.0},
        "cross_dex_paper": {"active": True, "returns": [0.002] * 12, "deployed_frac": 1.0, "positions_count": 2, "trailing_dd_pct": 2.5},
        "cex_dex_paper": {"active": True, "returns": [0.002] * 12, "deployed_frac": 1.0, "positions_count": 2, "trailing_dd_pct": 5.0},
        "tier0_lending_reserve": {"active": True, "apr_pct": 5.0},
        "hlp_savings_reserve": {"active": True, "apr_pct": 12.0},
    }
    cfg = ap.AutopilotConfig(max_single_sleeve_weight=0.40, enable_sleeve_dd_brake=True, sleeve_dd_warn_pct=2.0, sleeve_dd_stop_pct=4.0)
    w = ap.compute_autopilot_target_weights(sleeves, cta_active=False, cfg=cfg)
    assert w["cex_dex_paper"] == 0.0
    assert w["cross_dex_paper"] <= 0.20 + 1e-4
    assert w["spot_perp_paper"] <= 0.40 + 1e-4
    assert sum(w.values()) == pytest.approx(1.0, abs=1e-4)

    # End-to-end ticks.parquet trailing DD reading in run_autopilot_tick
    cd_dir = tmp_path / "hl_cross_dex_paper"
    cd_dir.mkdir(parents=True, exist_ok=True)
    (cd_dir / "state.json").write_text(json.dumps({"equity_usd": 47_500.0, "starting_capital_usd": 50_000.0, "positions": {"BTC": {"leg_notional_usd": 10_000.0}}}), encoding="utf-8")
    t0 = 1_795_900_000_000
    pd.DataFrame(
        [
            {"tick_ms": t0 - 3_600_000, "equity_usd": 50_000.0},
            {"tick_ms": t0, "equity_usd": 47_500.0},  # 5.0% DD >= 4.0% stop
        ]
    ).to_parquet(cd_dir / "ticks.parquet", index=False)
    closes = {"BTC": [80_000.0 + i * 100.0 for i in range(60)]}
    res = ap.run_autopilot_tick(data_root=tmp_path, now_ms=t0, daily_closes=closes, cfg=cfg)
    rt = res["state"]["risk_telemetry"]
    assert "cross_dex_paper" in rt["dd_brake_actions"]
    assert rt["dd_brake_actions"]["cross_dex_paper"].startswith("stop(")
    assert rt["liquidity_ladder"]["total_usd"] > 0.0


def test_w2_pr1_prometheus_liquidity_metrics_and_scheduler_flag(tmp_path: Path, monkeypatch):
    prom = m.render_prometheus_metrics({})
    assert "hl_autopilot_liquidity_t0_pct" in prom
    assert "hl_autopilot_liquidity_t4d_pct" in prom

    monkeypatch.setenv("HL_AUTOPILOT_ENFORCE_READINESS_CAPS", "true")
    jobs = {j.name: j for j in sched.build_job_specs()}
    cmd = jobs["autopilot_allocator"].build_command(Path("/app"), tmp_path, False)
    assert "--enforce-readiness-caps" in cmd
