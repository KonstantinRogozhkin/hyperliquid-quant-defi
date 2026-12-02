from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from hl_quant import cross_dex_scanner as cds
from hl_quant import hl_analytics_risk as ar
from hl_quant import hl_cex_dex_paper as cxd
from hl_quant import hl_payback as pb
from hl_quant import hl_stat_arb_paper as sa
from hl_quant.scheduler import build_job_specs


def test_stat_arb_max_entry_z_guard_and_close_metadata(tmp_path: Path) -> None:
    t0 = 1_795_900_000_000
    sa_dir = tmp_path / "sa"
    sa_dir.mkdir()
    # HYPE/SOL has z ~ +2.4 (allowed under max_entry_z=2.75), SOL/SUI has z ~ +4.0 (blocked!)
    closes = {
        "HYPE": [50.0 + (0.5 if i % 2 else -0.5) for i in range(29)] + [52.5],
        "SOL": [100.0 for _ in range(29)] + [102.5],
        "SUI": [1.0 + (0.005 if i % 2 else -0.005) for i in range(29)] + [0.95],
    }
    marks = {"HYPE": 52.5, "SOL": 102.5, "SUI": 0.95}
    cfg = sa.StatArbPaperConfig(
        entry_z=2.0,
        max_entry_z=2.75,
        stop_z=4.0,
        slot_notional_usd=10_000.0,
        use_alo_maker=False,
        one_way_cost_bps=4.0,
    )
    res1 = sa.run_stat_arb_paper_tick(
        None,
        state_dir=sa_dir,
        cfg=cfg,
        now_ms=t0,
        pairs=(("HYPE", "SOL"), ("SOL", "SUI")),
        candle_closes=closes,
        live_marks=marks,
    )
    assert "HYPE/SOL" in res1["state"]["positions"]
    assert "SOL/SUI" not in res1["state"]["positions"]

    # Mean-reversion close writes hours_held & round_trip_cost_usd
    closes2 = {
        "HYPE": [50.0 + (0.5 if i % 2 else -0.5) for i in range(29)] + [51.25],
        "SOL": [100.0 for _ in range(29)] + [102.5],
        "SUI": [1.0] * 30,
    }
    marks2 = {"HYPE": 51.25, "SOL": 102.5, "SUI": 1.0}
    res2 = sa.run_stat_arb_paper_tick(
        None,
        state_dir=sa_dir,
        cfg=cfg,
        now_ms=t0 + 4 * 3_600_000,
        pairs=(("HYPE", "SOL"),),
        candle_closes=closes2,
        live_marks=marks2,
    )
    assert "HYPE/SOL" not in res2["state"]["positions"]
    tr = pd.read_parquet(sa_dir / "trades.parquet")
    close_row = tr[tr["action"] == "CLOSE"].iloc[0]
    assert close_row["hours_held"] == pytest.approx(4.0)
    assert close_row["round_trip_cost_usd"] == pytest.approx(15.9048, abs=0.05)


def test_cex_dex_exit_confirmation_and_close_metadata(tmp_path: Path) -> None:
    t0 = 1_795_900_000_000
    t4h = t0 + 4 * 3_600_000
    t8h = t0 + 8 * 3_600_000
    cx_dir = tmp_path / "cx"
    cx_dir.mkdir()
    (cx_dir / "state.json").write_text(
        json.dumps(
            {
                "starting_capital_usd": 100_000.0,
                "equity_usd": 99_990.0,
                "free_cash_usd": 91_990.0,
                "cum_funding_usd": 0.0,
                "cum_basis_mtm_usd": 0.0,
                "cum_costs_usd": 10.0,
                "last_tick_ms": t0,
                "positions": {
                    "ETH": {
                        "coin": "ETH",
                        "cex_venue": "bybit",
                        "cex_raw_symbol": "ETHUSDT",
                        "direction": "Short HL / Long BYBIT",
                        "hl_sign": -1.0,
                        "leg_notional_usd": 8_000.0,
                        "hl_notional_usd": 8_000.0,
                        "cex_notional_usd": 8_000.0,
                        "margin_locked_usd": 8_000.0,
                        "cex_margin_usd": 4_000.0,
                        "last_hl_px": 2_000.0,
                        "last_cex_px": 2_000.0,
                        "cum_cost_usd": 10.0,
                        "cum_funding_usd": 0.0,
                        "cum_basis_mtm_usd": 0.0,
                        "hours_held": 24.0,
                    }
                },
                "spread_streaks": {},
                "closed_pairs_count": 0,
                "payback_achieved_count": 0,
            }
        )
    )
    hl_q = {"ETH": cds.DexMarketQuote("hyperliquid", "ETH", "ETH", 2_000.0, 0.01 / 8760.0, 1.0, 1e8, 1e8, 1.0)}
    by_q = {"ETH": cds.DexMarketQuote("bybit", "ETH", "ETHUSDT", 2_000.0, 0.0, 0.0, 1e8, 1e8, 1.0)}
    books = {("hyperliquid", "ETH"): ([(1999.5, 10.0)], [(2000.5, 10.0)]), ("bybit", "ETHUSDT"): ([(1999.5, 10.0)], [(2000.5, 10.0)])}
    cfg = cxd.CexDexPaperConfig(
        exit_apr_pct=3.5,
        exit_confirm_ticks=2,
        min_hold_hours_before_soft_exit=24.0,
        require_cost_or_ewma_for_soft_exit=False,
    )

    r1 = cxd.run_cex_dex_paper_tick(None, state_dir=cx_dir, cfg=cfg, now_ms=t4h, hl_quotes=hl_q, cex_quotes_by_venue={"bybit": by_q}, book_fetcher=lambda d, s: books[(d, s)])
    assert "ETH" in r1["state"]["positions"]  # held on 1st carry_decay print

    r2 = cxd.run_cex_dex_paper_tick(None, state_dir=cx_dir, cfg=cfg, now_ms=t8h, hl_quotes=hl_q, cex_quotes_by_venue={"bybit": by_q}, book_fetcher=lambda d, s: books[(d, s)])
    assert "ETH" not in r2["state"]["positions"]  # exited on 2nd confirmed print
    tr = pd.read_parquet(cx_dir / "trades.parquet")
    close_row = tr[tr["action"] == "CLOSE"].iloc[0]
    assert close_row["hours_held"] >= 28.0
    assert close_row["round_trip_cost_usd"] > 10.0


def test_scheduler_mm_calibration_covers_all_4_coins(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HL_MM_CALIBRATION_COINS", raising=False)
    monkeypatch.delenv("HL_MM_HIP3_GROWTH_MODE", raising=False)
    jobs = {j.name: j for j in build_job_specs()}
    cmd = jobs["mm_calibration"].build_command(Path("/repo"), tmp_path, False)
    idx = cmd.index("--coins")
    assert cmd[idx + 1] == "AUTO"
    assert "--hip3-growth-mode" in cmd

    monkeypatch.setenv("HL_MM_CALIBRATION_COINS", "xyz:NVDA,PENDLE")
    monkeypatch.setenv("HL_MM_HIP3_GROWTH_MODE", "0")
    cmd_override = jobs["mm_calibration"].build_command(Path("/repo"), tmp_path, False)
    idx2 = cmd_override.index("--coins")
    assert cmd_override[idx2 + 1] == "xyz:NVDA,PENDLE"
    assert "--no-hip3-growth-mode" in cmd_override


def test_payback_pair_hours_fallback_and_true_reason_plus_deployed_notional(tmp_path: Path) -> None:
    # 1. Payback computes hours_held from OPEN/CLOSE timestamps & preserves reason
    sa_dir = tmp_path / "hl_stat_arb_paper"
    sa_dir.mkdir(parents=True)
    (sa_dir / "state.json").write_text(json.dumps({"starting_capital_usd": 100_000.0, "equity_usd": 99_800.0, "closed_pairs_count": 1}))
    t0 = 1_795_900_000_000
    pd.DataFrame(
        [
            {"tick_ms": t0, "action": "OPEN", "pair": "HYPE/SOL", "cost_usd": 8.0},
            {"tick_ms": t0 + 5 * 3_600_000, "action": "CLOSE", "pair": "HYPE/SOL", "cost_usd": 8.0, "final_net_pnl_usd": -220.0, "reason": "stop_z(3.6)"},
        ]
    ).to_parquet(sa_dir / "trades.parquet", index=False)
    pb_res = pb.build_payback_payload(tmp_path)
    deal = next(d for d in pb_res["recent_closed_deals"] if d["strategy_id"] == "stat_arb_paper")
    assert deal["hours_held"] == pytest.approx(5.0)
    assert deal["reason"] == "stop_z(3.6)"

    # 2. Deployed notional for metamodel (ticks.parquet & positions weights) and testnet_alo_live
    mm_dir = tmp_path / "hl_metamodel"
    mm_dir.mkdir(parents=True)
    (mm_dir / "state.json").write_text(
        json.dumps(
            {
                "equity_usd": 100_000.0,
                "positions": {
                    "BTC": {"hl_weight": 0.25, "cex_weight": -0.12},
                    "ETH": {"hl_weight": -0.20, "cex_weight": 0.10},
                },
            }
        )
    )
    pd.DataFrame([{"ts_ms": t0, "gross_hl": 0.45, "gross_cex": 0.22}]).to_parquet(
        mm_dir / "ticks.parquet", index=False
    )
    _, mm_cap = ar.compute_strategy_readiness_and_capacity(tmp_path, {"id": "metamodel", "equity_usd": 100_000.0, "days_tracked": 3})
    assert mm_cap["deployed_notional_usd"] == pytest.approx(67_000.0)
    assert mm_cap["deployed_utilization_pct"] == pytest.approx(67.0)

    tn_dir = tmp_path / "hl_testnet_risk"
    tn_dir.mkdir(parents=True)
    (tn_dir / "latest.json").write_text(json.dumps({"gross_notional_usd": 262.5}))
    _, tn_cap = ar.compute_strategy_readiness_and_capacity(tmp_path, {"id": "testnet_alo_live", "equity_usd": 945.0, "days_tracked": 3})
    assert tn_cap["deployed_notional_usd"] == pytest.approx(262.5)
    assert tn_cap["deployed_utilization_pct"] == pytest.approx(0.5)
