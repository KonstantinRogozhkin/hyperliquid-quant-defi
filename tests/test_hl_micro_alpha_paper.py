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
    net_capture_1m_bps: float = 3.0,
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
        net_capture_1m_bps=net_capture_1m_bps,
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


def test_settlement_00_filters_oi_and_capture_with_realized_pnl_and_dedup(tmp_path: Path) -> None:
    t0 = 1_700_000_000_000
    snap0 = LiquidationAndFundingAlphaSnapshot(
        observed_at_ms=t0,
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
    res0 = run_micro_alpha_paper_tick(state_dir=state_dir, now_ms=t0, snapshot=snap0)

    assert res0["status"] == "ok"
    assert SUMMARY_KEYS.issubset(res0["summary"].keys())
    # Opens 1 settlement position (does NOT immediately credit historical net_capture_5m_bps)
    assert "ETH" in res0["state"]["settlement_positions"]
    assert "TINY" not in res0["state"]["settlement_positions"]
    assert "BTC" not in res0["state"]["settlement_positions"]
    assert res0["tick"]["settlement_trades"] == 0
    # Entry maker fee = $4,000 * 1.5 bps = $0.60
    assert res0["summary"]["costs_usd"] == pytest.approx(0.60)
    assert res0["summary"]["net_pnl_usd"] == pytest.approx(-0.60)
    assert "summary" in json.loads((state_dir / "state.json").read_text(encoding="utf-8"))

    # Reusing the exact same unchanged snapshot on the next hour must NOT manufacture PnL or re-open
    t1 = t0 + 3_600_000
    res1 = run_micro_alpha_paper_tick(state_dir=state_dir, now_ms=t1, snapshot=snap0)
    assert res1["tick"]["settlement_trades"] == 0
    assert res1["summary"]["net_pnl_usd"] == pytest.approx(-0.60)

    # Fresh snapshot on tick 2 with mark moving 3000 -> 2997 (+10 bps favorable for short) + 4 bps funding
    t2 = t1 + 3_600_000
    snap2 = LiquidationAndFundingAlphaSnapshot(
        observed_at_ms=t2,
        whales_scanned=10,
        whales_with_positions=5,
        liq_positions_count=5,
        clusters=[],
        funding_micro=[
            _make_micro_row("ETH", oi_usd=50_000_000.0, net_capture_5m_bps=8.0, mark_px=2_997.0),
        ],
    )
    res2 = run_micro_alpha_paper_tick(state_dir=state_dir, now_ms=t2, snapshot=snap2)
    assert res2["tick"]["settlement_trades"] == 1
    # Realized: price_pnl (+$4.00) + funding (+$1.60) - entry_fee ($0.60) - exit_fee ($0.60) - reopen_fee ($0.60) = +$3.80
    assert res2["summary"]["net_pnl_usd"] == pytest.approx(3.80)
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
    assert "ETH" in res0["state"]["settlement_positions"]

    res_dup = run_micro_alpha_paper_tick(state_dir=state_dir, now_ms=t0 + 120_000)
    assert res_dup["status"] == "duplicate_hour_skipped"
    assert len(pd.read_parquet(state_dir / "ticks.parquet")) == 1


def test_bounded_nav_sanity_guard(tmp_path: Path) -> None:
    state_dir = tmp_path / "hl_micro_alpha_paper"
    cfg = MicroAlphaPaperConfig(starting_capital_usd=10_000.0, settlement_slot_notional_usd=10_000.0, max_tick_nav_jump_pct=5.0)
    t0 = 1_700_000_000_000
    snap0 = {
        "observed_at_ms": t0,
        "clusters": [],
        "funding_micro": [asdict(_make_micro_row("ETH", oi_usd=50_000_000.0, net_capture_5m_bps=8.0, mark_px=100.0))],
    }
    run_micro_alpha_paper_tick(state_dir=state_dir, cfg=cfg, now_ms=t0, snapshot=snap0)

    # Anomalous -20% mark spike on short settlement position -> +20% NAV jump -> clamped on first tick
    t1 = t0 + 3_600_000
    snap1 = {
        "observed_at_ms": t1,
        "clusters": [],
        "funding_micro": [asdict(_make_micro_row("ETH", oi_usd=50_000_000.0, net_capture_5m_bps=8.0, mark_px=80.0))],
    }
    res1 = run_micro_alpha_paper_tick(state_dir=state_dir, cfg=cfg, now_ms=t1, snapshot=snap1)
    assert res1["tick"]["nav_guard_triggered"] is True
    assert res1["summary"]["nav_guard_active"] is True
    assert res1["summary"]["equity_usd"] == pytest.approx(9_998.5)


def test_settlement_00_adaptive_1m_5m_horizon_and_lead_sec(tmp_path: Path) -> None:
    t0 = 1_700_000_000_000
    snap = LiquidationAndFundingAlphaSnapshot(
        observed_at_ms=t0,
        whales_scanned=10,
        whales_with_positions=5,
        liq_positions_count=5,
        clusters=[],
        funding_micro=[
            # Liquid 1m coin qualifying on 1m even though 5m is below threshold
            _make_micro_row("BTC", oi_usd=500_000_000.0, net_capture_1m_bps=6.5, net_capture_5m_bps=2.0, mark_px=90_000.0),
            # Liquid 1m coin (case-insensitive kPEPE) falling back to 5m when 1m < 5.0
            _make_micro_row("kPEPE", oi_usd=50_000_000.0, net_capture_1m_bps=3.0, net_capture_5m_bps=7.5, mark_px=0.02),
            # Non-liquid coin must use 5m even if 1m is higher
            _make_micro_row("SKY", oi_usd=20_000_000.0, net_capture_1m_bps=9.0, net_capture_5m_bps=6.0, mark_px=0.08),
            # Non-liquid coin with 1m >= 5.0 but 5m < 5.0 must be rejected
            _make_micro_row("XMR", oi_usd=20_000_000.0, net_capture_1m_bps=9.0, net_capture_5m_bps=4.0, mark_px=200.0),
        ],
    )
    state_dir = tmp_path / "hl_micro_alpha_paper"
    # Hourly mode (min_tick_interval_ms=0) must NOT admit 1m-only BTC signal
    res_hourly = run_micro_alpha_paper_tick(state_dir=state_dir, now_ms=t0, snapshot=snap)
    assert res_hourly["status"] == "ok"
    assert set(res_hourly["state"]["settlement_positions"].keys()) == {"KPEPE", "SKY"}
    assert res_hourly["state"]["gross_notional_usd"] == pytest.approx(8_000.0)
    assert res_hourly["summary"]["leverage"] > 0.0

    # Intrahour 1m mode (min_tick_interval_ms=60_000) admits BTC on 1m and enforces 1m exit horizon
    ih_dir = tmp_path / "hl_micro_alpha_1m"
    cfg_1m = MicroAlphaPaperConfig(min_tick_interval_ms=60_000)
    res = run_micro_alpha_paper_tick(state_dir=ih_dir, cfg=cfg_1m, now_ms=t0, snapshot=snap)
    assert res["status"] == "ok"

    spos = res["state"]["settlement_positions"]
    assert set(spos.keys()) == {"BTC", "KPEPE", "SKY"}
    assert spos["BTC"]["exit_horizon_min"] == 1
    assert spos["BTC"]["entry_lead_sec"] == 45
    assert spos["KPEPE"]["exit_horizon_min"] == 5
    assert spos["SKY"]["exit_horizon_min"] == 5

    trades = pd.read_parquet(ih_dir / "trades.parquet")
    opens = trades[trades["action"] == "SETTLEMENT_OPEN"].set_index("coin")
    assert int(opens.loc["BTC", "exit_horizon_min"]) == 1
    assert int(opens.loc["BTC", "entry_lead_sec"]) == 45

    # After 65s (>= 1m, < 5m): BTC (1m) settles, while KPEPE/SKY (5m) remain open!
    t1 = t0 + 65_000
    snap_t1 = LiquidationAndFundingAlphaSnapshot(
        observed_at_ms=t1,
        whales_scanned=10,
        whales_with_positions=5,
        liq_positions_count=5,
        clusters=[],
        funding_micro=[
            _make_micro_row("BTC", oi_usd=500_000_000.0, net_capture_1m_bps=6.5, net_capture_5m_bps=2.0, mark_px=89_900.0),
            _make_micro_row("kPEPE", oi_usd=50_000_000.0, net_capture_1m_bps=3.0, net_capture_5m_bps=7.5, mark_px=0.02),
            _make_micro_row("SKY", oi_usd=20_000_000.0, net_capture_1m_bps=9.0, net_capture_5m_bps=6.0, mark_px=0.08),
        ],
    )
    res_t1 = run_micro_alpha_paper_tick(state_dir=ih_dir, cfg=cfg_1m, now_ms=t1, snapshot=snap_t1)
    assert res_t1["tick"]["settlement_trades"] == 1
    assert "BTC" not in res_t1["state"]["settlement_positions"]
    assert set(res_t1["state"]["settlement_positions"].keys()) == {"KPEPE", "SKY"}
    # t0 -> t0+65s does NOT cross :00 hourly boundary, so tick_funding_usd == 0.0 (pure funding)
    # and tick_settlement_price_pnl_usd captures the price move (+1/900 = +$4.4444).
    assert res_t1["tick"]["tick_funding_usd"] == pytest.approx(0.0, abs=1e-6)
    assert res_t1["tick"]["tick_settlement_price_pnl_usd"] == pytest.approx(4_000.0 * (100.0 / 90_000.0), abs=1e-2)


def test_worker_job_ok_for_running_state() -> None:
    from hl_quant.metrics import render_prometheus_metrics

    payload = {
        "worker_status": {
            "jobs": [
                {"name": "cross_dex_paper", "enabled": True, "state": "running", "runs_ok": 3, "runs_failed": 0},
                {"name": "first_run", "enabled": True, "state": "running", "runs_ok": 0, "runs_failed": 0},
                {
                    "name": "errored_run",
                    "enabled": True,
                    "state": "running",
                    "runs_ok": 3,
                    "runs_failed": 1,
                    "last_error": "boom",
                },
            ]
        }
    }
    text = render_prometheus_metrics(payload)
    assert 'hl_worker_job_ok{worker_job="cross_dex_paper"} 1' in text
    assert 'hl_worker_job_ok{worker_job="first_run"} 0' in text
    assert 'hl_worker_job_ok{worker_job="errored_run"} 0' in text
