from __future__ import annotations

import math
import sys
import tarfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from hl_quant import hl_payback as pb
from hl_quant import hl_spot_perp_arb as spa
from hl_quant import hl_spot_perp_backtest as bt

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts" / "ops") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts" / "ops"))

import backup_hl_data  # noqa: E402


def _flat_book(
    mid: float, spread_bps: float = 1.0, depth_usd: float = 250_000.0
) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    half = mid * (spread_bps / 2.0) / 1e4
    bid_px = mid - half
    ask_px = mid + half
    sz = depth_usd / mid
    return [(bid_px, sz)], [(ask_px, sz)]


def test_go_live_gate_incomplete_and_ready_states(tmp_path: Path):
    """go_live_gate accurately scores 0..100% readiness across all 6 Mainnet criteria."""
    # Case 1: Incomplete (< 14d, 0 closed deals, failed worker job)
    ov_early: dict[str, Any] = {
        "autopilot": {"starting_capital_usd": 250_000.0, "equity_usd": 249_940.0, "cum_mgmt_fees_usd": 80.0, "weights": {"spot_perp_paper": 0.0}},
        "spot_perp_paper": {"starting_capital_usd": 100_000.0, "equity_usd": 100_000.0, "hlp_reserve_usd": 0.0, "hlp_apr_pct": 0.0, "positions": {}},
        "attribution": {"equity_usd": 950.0, "real_alo_fill_rate_pct": 78.0, "total_fills": 12, "per_coin": []},
        "worker_status": {"jobs": [{"name": "spot_perp_paper", "state": "failed"}]},
        "circuit_breaker": {"tripped": True, "severity": "degraded"},
        "reconciliation": {"ok": False},
    }
    p_early = pb.build_payback_payload(tmp_path, overview=ov_early, now_utc=datetime(2026, 11, 29, 9, 0, tzinfo=timezone.utc))
    g1 = p_early["go_live_gate"]
    assert g1["ready_for_mainnet"] is False
    assert g1["passed_count"] == 0
    assert g1["total_count"] == 9
    assert g1["readiness_pct"] == 0.0

    # Case 2: All 6 gates satisfied (>=14d ticks, >=60% closed hit rate, surplus, low fee_to_carry, >=85% ALO, 0 failed jobs)
    ap_dir = tmp_path / "hl_autopilot"
    ap_dir.mkdir(parents=True)
    t0_ms = 1_794_000_000_000
    pd.DataFrame(
        [
            {"tick_ms": t0_ms, "net_equity_usd": 250_000.0, "rebalance_cost_usd": 0.0},
            {"tick_ms": t0_ms + 15 * 86_400_000, "net_equity_usd": 251_250.0, "rebalance_cost_usd": 12.0},
        ]
    ).to_parquet(ap_dir / "ticks.parquet", index=False)

    sp_dir = tmp_path / "hl_spot_perp_paper"
    sp_dir.mkdir(parents=True)
    closed_rows = []
    for i in range(6):
        closed_rows.append(
            {
                # Closed within the 14 days before ``now_utc``: older deals do not count towards the gate.
                "tick_ms": t0_ms + (i + 12) * 86_400_000,
                "observed_at_utc": "2026-11-28 12:00 UTC",
                "action": "CLOSE",
                "base_symbol": f"COIN{i}",
                "spot_pair": "@107",
                "notional_usd": 10_000.0,
                "cost_usd": 6.0,
                "round_trip_cost_usd": 12.0,
                "hours_held": 36.0,
                "final_net_pnl_usd": 15.0 if i < 5 else -3.0,
                "paid_back": i < 5,
                "reason": "funding_decay",
            }
        )
    pd.DataFrame(closed_rows).to_parquet(sp_dir / "trades.parquet", index=False)

    ov_ready: dict[str, Any] = {
        "autopilot": {
            "starting_capital_usd": 250_000.0,
            "equity_usd": 251_250.0,
            "cum_mgmt_fees_usd": 50.0,
            "cum_rebalance_costs_usd": 12.0,
            "weights": {"hlp_savings_reserve": 0.35, "spot_perp_paper": 0.45},
        },
        "spot_perp_paper": {
            "starting_capital_usd": 100_000.0,
            "equity_usd": 100_600.0,
            "hlp_reserve_usd": 45_000.0,
            "hlp_apr_pct": 14.6,
            "closed_positions_count": 6,
            "payback_achieved_count": 5,
            "positions": {
                "HYPE": {
                    "spot_pair": "@107",
                    "spot_token": "HYPE",
                    "spot_notional_usd": 15_000.0,
                    "perp_notional_usd": 15_000.0,
                    "live_funding_apr_pct": 18.0,
                    "entry_cost_usd": 8.0,
                    "cum_cost_usd": 8.0,
                    "cum_funding_usd": 18.0,
                    "cum_basis_mtm_usd": 0.0,
                    "net_pnl_usd": 10.0,
                    "opened_ms": t0_ms,
                }
            },
        },
        "attribution": {"equity_usd": 1015.0, "real_alo_fill_rate_pct": 91.5, "total_fills": 42, "per_coin": []},
        "worker_status": {"jobs": [{"name": "spot_perp_paper", "state": "ok"}, {"name": "autopilot_allocator", "state": "ok"}]},
        "testnet_audit": [{"mode": "testnet_live", "is_agent_wallet": True}],
        "circuit_breaker": {"tripped": False, "severity": "ok"},
        "reconciliation": {"ok": True, "total_pos_drift_usd": 0.0},
        "reconciliation_bridge": {
            "window_applied": True, "total_tracking_diff_bps": 5,
            "data_completeness": {"has_paper_comparison": True, "comparable_sources": True, "has_window_fills": True},
        },
        "testnet_risk": {"drawdown_from_peak_pct": 0.5, "capital_loss_pct": 0.0, "unmanaged_orphan_positions": 0},
    }
    p_ready = pb.build_payback_payload(tmp_path, overview=ov_ready, now_utc=datetime(2026, 11, 29, 9, 0, tzinfo=timezone.utc))
    g2 = p_ready["go_live_gate"]
    assert g2["ready_for_mainnet"] is True
    assert g2["passed_count"] == 9
    assert g2["readiness_pct"] == 100.0


def test_historical_60d_backtest_wave7_improves_hit_rate_and_hlp_yield():
    """Wave 7 protections outperform unfiltered Baseline on noisy 1-day spikes + idle regimes."""
    t0 = 1_790_000_000_000
    hours = 60 * 24  # 60 days
    steady_rate = 0.14 / spa.HOURS_PER_YEAR  # steady +14% APR
    spike_pos = 0.28 / spa.HOURS_PER_YEAR
    spike_neg = -0.25 / spa.HOURS_PER_YEAR

    btc_series: list[tuple[int, float]] = []
    zec_series: list[tuple[int, float]] = []
    for h in range(hours):
        ts = t0 + h * 3_600_000
        # BTC: steady +14% for first 30 days, then flat 0% (idle regime for 30 days)
        btc_series.append((ts, steady_rate if h < 30 * 24 else 0.0))
        # ZEC: mostly negative -25% APR with brief 8-hour positive spikes every 5 days (churn trap!)
        is_trap_spike = (h % 120) < 8
        zec_series.append((ts, spike_pos if is_trap_spike else spike_neg))

    comp = bt.compare_baseline_vs_wave7({"BTC": btc_series, "ZEC": zec_series}, hlp_apr_pct=14.6)
    base, w7, deltas = comp["baseline"], comp["wave7"], comp["deltas"]

    assert w7["hlp_yield_usd"] > base["hlp_yield_usd"]
    assert deltas["hlp_yield_gain_usd"] > 0.0
    assert w7["total_fees_usd"] < base["total_fees_usd"]
    assert deltas["fee_savings_usd"] > 0.0
    assert w7["total_return_pct"] > base["total_return_pct"]
    assert w7["payback_hit_rate_pct"] >= base["payback_hit_rate_pct"]


def test_backup_hl_data_creates_archive_excludes_tmp_and_rotates(tmp_path: Path):
    """backup_hl_data packs state/parquet files, ignores .tmp/locks/backups, and keeps N archives."""
    (tmp_path / "hl_autopilot").mkdir(parents=True)
    (tmp_path / "hl_autopilot" / "state.json").write_text('{"equity_usd": 250000}', encoding="utf-8")
    (tmp_path / "hl_autopilot" / "state.tmp.json").write_text("ignore", encoding="utf-8")
    (tmp_path / ".locks").mkdir()
    (tmp_path / ".locks" / "worker.lock").write_text("1", encoding="utf-8")

    bdir = tmp_path / "backups"
    base_t = datetime(2026, 11, 29, 0, 0, tzinfo=timezone.utc)
    for i in range(5):
        res = backup_hl_data.create_data_backup(
            tmp_path,
            backup_dir=bdir,
            keep=3,
            now_utc=base_t + timedelta(minutes=i),
        )
        assert res["status"] == "ok"
        assert res["files_count"] == 1

    archives = sorted(bdir.glob("hl_data_*.tar.gz"))
    assert len(archives) == 3
    with tarfile.open(archives[-1], "r:gz") as tf:
        names = tf.getnames()
        assert "hl_autopilot/state.json" in names
        assert not any("tmp" in n or "lock" in n for n in names)


def test_chaos_proxy_depeg_funding_shock_and_api_outage(tmp_path: Path):
    """Chaos stress: XAUT0 proxy depeg, -300% funding shock, and 12h API outage remain safe & finite."""
    cfg = spa.SpotPerpPaperConfig(
        starting_capital_usd=100_000.0,
        min_clean_streak=1,
        require_hlp_hurdle=False,
        require_capital_adjusted_hurdle=False,
        max_proxy_basis_bps=40.0,
    )

    def make_mkts(paxg_basis_bps: float, btc_apr: float) -> list[dict[str, Any]]:
        return [
            {
                "base_symbol": "BTC",
                "spot_pair": "@142",
                "spot_token": "UBTC",
                "quote_token": "USDC",
                "is_proxy_hedge": False,
                "spot_mid_px": 60_000.0,
                "spot_day_vol_usd": 30_000_000.0,
                "perp_mark_px": 60_005.0,
                "perp_oracle_px": 60_000.0,
                "funding_rate_h": btc_apr / 100.0 / spa.HOURS_PER_YEAR,
                "perp_day_vol_usd": 1_500_000_000.0,
                "perp_oi_usd": 400_000_000.0,
                "only_isolated": False,
                "max_leverage": 40,
            },
            {
                "base_symbol": "PAXG",
                "spot_pair": "@182",
                "spot_token": "XAUT0",
                "quote_token": "USDC",
                "is_proxy_hedge": True,
                "spot_mid_px": 3_600.0,
                "spot_day_vol_usd": 2_500_000.0,
                "perp_mark_px": 3_600.0 * (1.0 + paxg_basis_bps / 1e4),
                "perp_oracle_px": 3_600.0,
                "funding_rate_h": 14.0 / 100.0 / spa.HOURS_PER_YEAR,
                "perp_day_vol_usd": 6_000_000.0,
                "perp_oi_usd": 3_000_000.0,
                "only_isolated": False,
                "max_leverage": 10,
            },
        ]

    def fake_book(k: str):
        if k == "@142":
            return _flat_book(60_000.0)
        if k == "BTC":
            return _flat_book(60_005.0)
        if k == "@182":
            return _flat_book(3_600.0)
        if k == "PAXG":
            return _flat_book(3_602.0)
        return [], []

    t0 = 1_795_900_000_000
    r1 = spa.run_spot_perp_paper_tick(
        state_dir=tmp_path, cfg=cfg, now_ms=t0, markets=make_mkts(5.0, 14.0), book_fetcher=fake_book, hlp_summary=(14.0, 150e6)
    )
    assert set(r1["state"]["positions"].keys()) == {"BTC", "PAXG"}

    # Chaos 1: 12h API outage (empty markets) -> positions stay intact, equity finite, no false liquidation
    r_outage = spa.run_spot_perp_paper_tick(
        state_dir=tmp_path, cfg=cfg, now_ms=t0 + 12 * 3_600_000, markets=[], book_fetcher=fake_book, hlp_summary=(14.0, 150e6)
    )
    assert set(r_outage["state"]["positions"].keys()) == {"BTC", "PAXG"}
    assert math.isfinite(r_outage["state"]["equity_usd"])

    # Chaos 2: XAUT0 proxy depeg (+80 bps > 40*1.5=60 bps) + BTC -300% funding shock -> both exit cleanly
    r_shock = spa.run_spot_perp_paper_tick(
        state_dir=tmp_path, cfg=cfg, now_ms=t0 + 16 * 3_600_000, markets=make_mkts(80.0, -300.0), book_fetcher=fake_book, hlp_summary=(14.0, 150e6)
    )
    assert r_shock["state"]["positions"] == {}
    assert r_shock["state"]["closed_positions_count"] == 2
    assert math.isfinite(r_shock["state"]["equity_usd"])
