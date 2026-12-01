from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path

import pandas as pd
import pytest

from hl_quant.hl_liquidation_and_funding_alpha import (
    CoinLiquidationCluster,
    HourlyFundingMicroRow,
    LiquidationAndFundingAlphaSnapshot,
)
from hl_quant.hl_micro_alpha_paper import (
    MicroAlphaPaperConfig,
    detect_h2_bounce_setup,
    run_micro_alpha_paper_tick,
)

SUMMARY_KEYS = {
    "equity_usd",
    "starting_capital_usd",
    "return_pct",
    "net_pnl_usd",
    "funding_pnl_usd",
    "costs_usd",
    "open_positions",
    "leverage",
    "max_dd_pct",
    "current_dd_pct",
    "share_price",
    "nav_guard_active",
}


def _make_micro_row(
    coin: str,
    *,
    oi_usd: float,
    net_capture_5m_bps: float,
    mark_px: float = 100.0,
    receiver_side: str = "short",
) -> HourlyFundingMicroRow:
    return HourlyFundingMicroRow(
        coin=coin,
        mark_px=mark_px,
        open_interest_usd=oi_usd,
        funding_hourly_bps=4.0,
        funding_apr_pct=35.0,
        settlements_measured=12,
        avg_pre_5m_bps=-1.0,
        avg_post_1m_bps=3.0,
        avg_post_5m_bps=5.0,
        net_capture_1m_bps=3.0,
        net_capture_5m_bps=net_capture_5m_bps,
        receiver_side=receiver_side,
    )


def _make_cluster(
    coin: str,
    *,
    mark_px: float = 100.0,
    long_0_2: float = 0.0,
    long_2_5: float = 0.0,
    short_0_2: float = 0.0,
    short_2_5: float = 0.0,
    nearest_long_dist_pct: float | None = -1.5,
    nearest_short_dist_pct: float | None = 1.5,
) -> CoinLiquidationCluster:
    return CoinLiquidationCluster(
        coin=coin,
        mark_px=mark_px,
        whales_count=10,
        long_liq_0_2_usd=long_0_2,
        long_liq_2_5_usd=long_2_5,
        long_liq_5_10_usd=0.0,
        short_liq_0_2_usd=short_0_2,
        short_liq_2_5_usd=short_2_5,
        short_liq_5_10_usd=0.0,
        total_0_10_usd=long_0_2 + long_2_5 + short_0_2 + short_2_5,
        nearest_long_liq_px=mark_px * 0.985 if long_0_2 > 0 else None,
        nearest_long_dist_pct=nearest_long_dist_pct,
        nearest_short_liq_px=mark_px * 1.015 if short_0_2 > 0 else None,
        nearest_short_dist_pct=nearest_short_dist_pct,
        cascade_bias="downside_cascade" if long_0_2 > short_0_2 else "upside_squeeze",
    )


def test_settlement_00_filters_oi_and_capture_with_maker_fees(tmp_path: Path) -> None:
    snap = LiquidationAndFundingAlphaSnapshot(
        observed_at_ms=1_700_000_000_000,
        whales_scanned=10,
        whales_with_positions=5,
        liq_positions_count=5,
        clusters=[],
        funding_micro=[
            # Qualifies: OI >= $10M and capture >= 5.0 bps
            _make_micro_row("ETH", oi_usd=50_000_000.0, net_capture_5m_bps=8.0, mark_px=3_000.0),
            # Rejected: OI < $10M
            _make_micro_row("TINY", oi_usd=2_000_000.0, net_capture_5m_bps=25.0, mark_px=1.0),
            # Rejected: capture < 5.0 bps
            _make_micro_row("BTC", oi_usd=500_000_000.0, net_capture_5m_bps=3.5, mark_px=90_000.0),
        ],
    )
    state_dir = tmp_path / "hl_micro_alpha_paper"
    res = run_micro_alpha_paper_tick(state_dir=state_dir, now_ms=1_700_000_000_000, snapshot=snap)

    assert res["status"] == "ok"
    assert SUMMARY_KEYS.issubset(res["summary"].keys())
    assert res["tick"]["settlement_trades"] == 1
    # Notional $4,000 * 8.0 bps net = +$3.20 net; maker RT cost = 3.0 bps = $1.20
    assert res["summary"]["costs_usd"] == pytest.approx(1.20)
    assert res["summary"]["net_pnl_usd"] == pytest.approx(3.20)
    assert (state_dir / "state.json").is_file()
    assert (state_dir / "ticks.parquet").is_file()
    assert (state_dir / "trades.parquet").is_file()


def test_h2_liq_wall_bounce_lifecycle_place_fill_and_tp(tmp_path: Path) -> None:
    cfg = MicroAlphaPaperConfig(
        h2_min_wall_usd=25_000_000.0,
        h2_max_wall_dist_pct=3.0,
        h2_default_offset_pct=2.0,
        h2_take_profit_bps=45.0,
        h2_stop_loss_bps=35.0,
    )
    # Reject symmetric or small or far walls
    assert detect_h2_bounce_setup(_make_cluster("SYM", long_0_2=30e6, short_0_2=28e6), cfg) is None
    assert detect_h2_bounce_setup(_make_cluster("SMALL", long_0_2=10e6, short_0_2=0.0), cfg) is None
    assert detect_h2_bounce_setup(_make_cluster("FAR", long_0_2=30e6, nearest_long_dist_pct=-4.5), cfg) is None

    # Valid $30M downside wall at -1.5% -> ALO long bid placed 2.0% beyond wall = -3.5% below mark (96.5)
    t0 = 1_700_000_000_000
    snap0 = {
        "observed_at_ms": t0,
        "clusters": [asdict(_make_cluster("SOL", mark_px=100.0, long_0_2=30_000_000.0, nearest_long_dist_pct=-1.5))],
        "funding_micro": [],
    }
    state_dir = tmp_path / "hl_micro_alpha_paper"
    res0 = run_micro_alpha_paper_tick(state_dir=state_dir, cfg=cfg, now_ms=t0, snapshot=snap0)
    pos0 = res0["state"]["positions"]["SOL"]
    assert pos0["status"] == "resting_alo"
    assert pos0["side"] == "long"
    assert pos0["limit_px"] == pytest.approx(96.5)

    # Tick 1: mark drops to 96.5 -> ALO fills!
    t1 = t0 + 3_600_000
    snap1 = {
        "observed_at_ms": t1,
        "clusters": [asdict(_make_cluster("SOL", mark_px=96.5, long_0_2=30_000_000.0, nearest_long_dist_pct=-1.5))],
        "funding_micro": [],
    }
    res1 = run_micro_alpha_paper_tick(state_dir=state_dir, cfg=cfg, now_ms=t1, snapshot=snap1)
    assert res1["state"]["positions"]["SOL"]["status"] == "open"
    assert res1["summary"]["leverage"] > 0.0

    # Tick 2: mark bounces to 97.2 -> hits TP (+45 bps above 96.5 = 96.934) and closes profitably
    t2 = t1 + 3_600_000
    snap2 = {
        "observed_at_ms": t2,
        "clusters": [asdict(_make_cluster("SOL", mark_px=97.2, long_0_2=30_000_000.0, nearest_long_dist_pct=-1.5))],
        "funding_micro": [],
    }
    res2 = run_micro_alpha_paper_tick(state_dir=state_dir, cfg=cfg, now_ms=t2, snapshot=snap2)
    assert "SOL" not in res2["state"]["positions"]
    assert res2["tick"]["bounce_closed"] == 1
    assert res2["summary"]["net_pnl_usd"] > 0.0


def test_idempotent_clock_and_disk_snapshot_loading(tmp_path: Path) -> None:
    liq_dir = tmp_path / "hl_liq_funding"
    liq_dir.mkdir(parents=True)
    t0 = 1_700_000_000_000
    snap = {
        "observed_at_ms": t0,
        "clusters": [],
        "funding_micro": [asdict(_make_micro_row("ETH", oi_usd=20_000_000.0, net_capture_5m_bps=6.0))],
    }
    (liq_dir / "latest.json").write_text(json.dumps(snap), encoding="utf-8")

    state_dir = tmp_path / "hl_micro_alpha_paper"
    res0 = run_micro_alpha_paper_tick(state_dir=state_dir, now_ms=t0)
    assert res0["status"] == "ok"
    assert res0["tick"]["settlement_trades"] == 1

    res_dup = run_micro_alpha_paper_tick(state_dir=state_dir, now_ms=t0 + 120_000)
    assert res_dup["status"] == "duplicate_hour_skipped"
    assert len(pd.read_parquet(state_dir / "ticks.parquet")) == 1


def test_bounded_nav_sanity_guard(tmp_path: Path) -> None:
    state_dir = tmp_path / "hl_micro_alpha_paper"
    cfg = MicroAlphaPaperConfig(starting_capital_usd=10_000.0, settlement_slot_notional_usd=10_000.0, max_tick_nav_jump_pct=5.0)
    t0 = 1_700_000_000_000
    run_micro_alpha_paper_tick(state_dir=state_dir, cfg=cfg, now_ms=t0, snapshot={"observed_at_ms": t0, "clusters": [], "funding_micro": []})

    # Anomalous +1,000 bps settlement capture -> +10% NAV jump -> clamped on first tick
    t1 = t0 + 3_600_000
    snap1 = {
        "observed_at_ms": t1,
        "clusters": [],
        "funding_micro": [asdict(_make_micro_row("ETH", oi_usd=50_000_000.0, net_capture_5m_bps=1_000.0))],
    }
    res1 = run_micro_alpha_paper_tick(state_dir=state_dir, cfg=cfg, now_ms=t1, snapshot=snap1)
    assert res1["tick"]["nav_guard_triggered"] is True
    assert res1["summary"]["nav_guard_active"] is True
    assert res1["summary"]["equity_usd"] == pytest.approx(10_000.0)
