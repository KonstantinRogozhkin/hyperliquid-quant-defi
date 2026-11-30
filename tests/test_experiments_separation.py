"""Tests for Core Portfolio vs Experiments/Sandbox separation & legacy metamodel pruning."""

from __future__ import annotations

from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

from hl_quant import alpha_families as af
from hl_quant import hl_analytics_risk as ar
from hl_quant import hl_payback as pb
from hl_quant import paper_tracker as pt
from hl_quant.metrics import render_prometheus_metrics

ROOT = Path(__file__).resolve().parents[1]


def test_metamodel_prune_legacy_positions_and_cli_zero_xs_turnover(tmp_path: Path, monkeypatch) -> None:
    hours_arr = np.array([1_796_000_000_000 + i * 3_600_000 for i in range(6)], dtype="int64")
    hours = pd.Index(hours_arr, name="hour_ms")
    coins = ["CASHCAT", "PONS", "GOOD"]
    zeros = pd.DataFrame(0.0, index=hours, columns=coins)
    ones = pd.DataFrame(100.0, index=hours, columns=coins)
    ntl = pd.DataFrame(10_000_000.0, index=hours, columns=coins)
    market = af.WideMarket(
        hours=hours_arr,
        coins=coins,
        hl_close=ones,
        hl_ret_next=zeros,
        hl_fund_next=zeros,
        hl_rate_h=zeros,
        hl_notional=ntl,
        bybit_close=ones,
        bybit_ret_next=zeros,
        bybit_fund_next=zeros,
        bybit_rate_h=zeros,
        bybit_notional=ntl,
        binance_close=ones,
        binance_ret_next=zeros,
        binance_fund_next=zeros,
        binance_rate_h=zeros,
        binance_notional=ntl,
        okx_close=ones,
        okx_ret_next=zeros,
        okx_fund_next=zeros,
        okx_rate_h=zeros,
        okx_notional=ntl,
    )

    state_dir = tmp_path / "mm_prune"
    state_dir.mkdir(parents=True)
    # Pre-seed legacy positions: CASHCAT (dust 0.25%), PONS (thin book 32.7 bps), GOOD (liquid 4% @ 1.6 bps)
    legacy_state = {
        "last_hour_ms": int(hours_arr[-2]),
        "starting_capital_usd": 100_000.0,
        "equity_usd": 99_600.0,
        "cum_funding_usd": 10.0,
        "cum_costs_usd": 410.0,
        "nav_guard_triggers": 0,
        "positions": {
            "CASHCAT": {"hl_weight": 0.0025, "cex_weight": 0.0, "cex_venue": "", "cex_legs": {}, "cum_pnl_usd": -0.25},
            "PONS": {"hl_weight": -0.04, "cex_weight": 0.0, "cex_venue": "", "cex_legs": {}, "cum_pnl_usd": -22.5},
            "GOOD": {"hl_weight": -0.04, "cex_weight": 0.0, "cex_venue": "", "cex_legs": {}, "cum_pnl_usd": 5.0},
        },
    }
    (state_dir / "state.json").write_text(json.dumps(legacy_state), encoding="utf-8")

    monkeypatch.setattr(
        pt,
        "compute_latest_target_positions",
        lambda m, s: {
            "CASHCAT": {"hl_weight": 0.0025, "cex_legs": {}, "cex_weight": 0.0, "cex_venue": ""},
            "PONS": {"hl_weight": -0.04, "cex_legs": {}, "cex_weight": 0.0, "cex_venue": ""},
            "GOOD": {"hl_weight": -0.04, "cex_legs": {}, "cex_weight": 0.0, "cex_venue": ""},
        },
    )
    quotes = {
        "CASHCAT": pt.L2Quote("CASHCAT", 99.99, 100.01, 100.0, 2.0, 50_000.0, 50_000.0),
        "PONS": pt.L2Quote("PONS", 99.836, 100.164, 100.0, 32.7, 5_000.0, 5_000.0),
        "GOOD": pt.L2Quote("GOOD", 99.992, 100.008, 100.0, 1.6, 80_000.0, 80_000.0),
    }

    # With prune_legacy_positions=True, already-held CASHCAT (dust) and PONS (32.7 bps spread) are closed!
    res = pt.run_paper_tick(
        market,
        quotes,
        state_dir=state_dir,
        min_position_weight=0.015,
        max_entry_l2_spread_bps=8.0,
        max_adverse_xs_funding_apr_pct=25.0,
        prune_legacy_positions=True,
    )
    after = json.loads((state_dir / "state.json").read_text(encoding="utf-8"))
    assert set(after["positions"].keys()) == {"GOOD"}
    assert res["active_coins"] == 1

    # Verify Typer CLI script defaults xs_turnover_scale=0.0 and prune_legacy_positions=True
    cli_path = ROOT / "scripts" / "analytics" / "run_hl_metamodel_paper_tick.py"
    src_txt = cli_path.read_text(encoding="utf-8")
    assert "xs_turnover_scale: float = typer.Option(\n        0.0," in src_txt
    assert "prune_legacy_positions: bool = typer.Option(\n        True," in src_txt


def test_payback_analytics_and_metrics_separate_experiments_and_core_open_positions(tmp_path: Path) -> None:
    now_utc = datetime(2026, 11, 30, 15, 0, tzinfo=timezone.utc)
    now_ms = int(now_utc.timestamp() * 1000)

    # Seed BOTH hl_mm_testnet (old live session) AND hl_mm_paper_queue (runner default dir) to verify hl_mm_paper_queue wins!
    tn_mm_dir = tmp_path / "hl_mm_testnet"
    tn_mm_dir.mkdir(parents=True)
    (tn_mm_dir / "summary.json").write_text(
        json.dumps({"starting_capital_usd": 10_000.0, "equity_usd": 9_900.0, "summaries": {"SOL": {"inventory_usd": 100.0}}}),
        encoding="utf-8",
    )

    mm_dir = tmp_path / "hl_mm_paper_queue"
    mm_dir.mkdir(parents=True)
    mm_summary = {
        "observed_at_ms": now_ms - 60_000,
        "observed_at_utc": "2026-11-30 14:59:00 UTC",
        "starting_capital_usd": 10_000.0,
        "equity_usd": 10_012.5,
        "summaries": {
            "BTC": {"inventory_usd": 450.0, "fills_count": 10, "vw_markout_5s_bps": 1.8, "net_pnl_usd": 8.0},
            # ETH has historical fills (8) but zero current inventory -> must NOT count as an open position!
            "ETH": {"inventory_usd": 0.0, "fills_count": 8, "vw_markout_5s_bps": 1.1, "net_pnl_usd": 4.5},
        },
    }
    (mm_dir / "summary.json").write_text(json.dumps(mm_summary), encoding="utf-8")
    pd.DataFrame(
        [
            {"tick_ms": now_ms - 86_400_000, "equity_usd": 10_000.0},
            {"tick_ms": now_ms, "equity_usd": 10_012.5},
        ]
    ).to_parquet(mm_dir / "ticks.parquet", index=False)

    # Seed minimal ticks for metamodel and spot_perp so analytics includes both Core and Experimental curves
    sp_dir = tmp_path / "hl_spot_perp_paper"
    sp_dir.mkdir(parents=True)
    pd.DataFrame(
        [
            {"tick_ms": now_ms - 86_400_000, "equity_usd": 100_000.0},
            {"tick_ms": now_ms, "equity_usd": 100_120.0},
        ]
    ).to_parquet(sp_dir / "ticks.parquet", index=False)

    paper_dir = tmp_path / "hl_metamodel"
    paper_dir.mkdir(parents=True)
    (paper_dir / "state.json").write_text(
        json.dumps(
            {
                "starting_capital_usd": 100_000.0,
                "equity_usd": 99_600.0,
                "positions": {
                    "HYPE": {"hl_weight": -0.05, "cex_weight": 0.05, "cex_venue": "bybit", "cum_pnl_usd": -12.0}
                },
            }
        ),
        encoding="utf-8",
    )
    pd.DataFrame(
        [
            {"tick_hour_ms": now_ms - 86_400_000, "equity_usd": 100_000.0, "gross_hl": 0.5, "gross_cex": 0.2},
            {"tick_hour_ms": now_ms, "equity_usd": 99_600.0, "gross_hl": 0.4, "gross_cex": 0.2},
        ]
    ).to_parquet(paper_dir / "ticks.parquet", index=False)

    overview = {
        "spot_perp_paper": {
            "starting_capital_usd": 100_000.0,
            "equity_usd": 100_120.0,
            "positions": {
                "BTC": {
                    "spot_pair": "@142",
                    "asset_tier": "Crypto - Large Cap",
                    "perp_notional_usd": 10_000.0,
                    "live_funding_apr_pct": 11.0,
                    "net_pnl_usd": 25.0,
                    "effective_perp_leverage": 2.0,
                }
            },
        },
        "hip3_paper": {
            "starting_capital_usd": 50_000.0,
            "equity_usd": 50_020.0,
            "positions": {
                "NVDA": {
                    "short_dex": "xyz",
                    "long_dex": "flx",
                    "margin_mode": "cross",
                    "leg_notional_usd": 5_000.0,
                    "live_spread_apr_pct": 30.0,
                    "live_oracle_div_bps": 2.0,
                    "net_pnl_usd": 8.0,
                }
            },
        },
        "paper": {
            "starting_capital_usd": 100_000.0,
            "equity_usd": 99_600.0,
            "return_pct": -0.4,
            "active_positions": 12,
            "ticks": 24,
        },
        "paper_positions": [
            {"coin": "HYPE", "hl_weight": -0.05, "cex_weight": 0.05, "cex_venue": "bybit", "cum_pnl_usd": -12.0}
        ],
        "testnet_risk": {
            "observed_at_ms": now_ms,
            "equity_usd": 943.12,
            "free_margin_usd": 820.0,
            "drawdown_pct": 5.69,
            "open_positions": 2,
            "gross_leverage": 0.18,
            "max_mark_oracle_dev_pct": 0.5,
            "orphan_positions": {},
            "orphan_notional_usd": 0.0,
        },
        "mm_paper_queue": mm_summary,
    }

    pb_payload = pb.build_payback_payload(tmp_path, overview=overview, now_utc=now_utc)
    by_id = {s["strategy_id"]: s for s in pb_payload["strategies"]}
    assert "mm_paper_queue" in by_id
    assert by_id["mm_paper_queue"]["current_equity_usd"] == 10_012.5
    assert by_id["mm_paper_queue"]["open_positions_count"] == 1  # Only BTC (inventory_usd=450), NOT flat ETH!
    assert by_id["mm_paper_queue"]["is_experimental"] is True
    assert by_id["metamodel_paper"]["is_experimental"] is True
    assert by_id["testnet_alo_live"]["is_experimental"] is True
    assert by_id["autopilot"]["is_experimental"] is False
    assert by_id["spot_perp_paper"]["is_experimental"] is False

    # Open positions carry explicit is_experimental flags, and flat ETH is absent
    exp_pos = [p for p in pb_payload["open_positions"] if p["is_experimental"]]
    core_pos = [p for p in pb_payload["open_positions"] if not p["is_experimental"]]
    assert {p["strategy_id"] for p in exp_pos} >= {"metamodel_paper", "mm_paper_queue"}
    assert [p["symbol"] for p in exp_pos if p["strategy_id"] == "mm_paper_queue"] == ["BTC"]
    assert all(p["strategy_id"] not in pb.EXPERIMENTAL_STRATEGY_IDS for p in core_pos)

    # Analytics payload stamps is_experimental on leaderboard and curves from hl_mm_paper_queue
    an_payload = ar.build_desk_analytics_payload(tmp_path)
    lb_by_id = {r["id"]: r for r in an_payload["leaderboard"]}
    assert lb_by_id["spot_perp"]["is_experimental"] is False
    assert lb_by_id["metamodel"]["is_experimental"] is True
    assert lb_by_id["mm_paper_queue"]["is_experimental"] is True
    assert lb_by_id["mm_paper_queue"]["equity_usd"] == 10_012.5
    assert an_payload["curves"]["spot_perp"]["is_experimental"] is False
    assert an_payload["curves"]["metamodel"]["is_experimental"] is True
    assert an_payload["curves"]["mm_paper_queue"]["is_experimental"] is True

    # Prometheus metrics: Core open positions = 1 (spot_perp) + 1 (hip3) = 2; Experimental = 12 (metamodel) + 2 (testnet) + 1 (mm_queue) = 15
    prom_txt = render_prometheus_metrics(overview, analytics=an_payload, now_utc=now_utc)
    assert "hl_desk_total_open_positions 2" in prom_txt
    assert "hl_desk_experimental_open_positions 15" in prom_txt
    assert 'hl_strategy_equity_usd{strategy="mm_paper_queue",category="Experiments",mode="paper"} 10012.5' in prom_txt

    # Dynamic graduation check: if Autopilot allocates >$1 to metamodel_paper, it is NO LONGER marked experimental!
    ap_dir = tmp_path / "hl_autopilot"
    ap_dir.mkdir(parents=True)
    ap_alloc_state = {
        "starting_capital_usd": 250_000.0,
        "gross_equity_usd": 250_100.0,
        "net_equity_usd": 250_080.0,
        "sleeve_allocations_usd": {"metamodel_paper": 25_000.0, "spot_perp_paper": 87_500.0},
        "sleeves": [{"name": "metamodel_paper", "allocation_usd": 25_000.0, "actual_weight_pct": 10.0, "target_weight_pct": 10.0}],
    }
    (ap_dir / "state.json").write_text(json.dumps(ap_alloc_state), encoding="utf-8")
    ov_grad = {**overview, "autopilot": ap_alloc_state}
    pb_grad = pb.build_payback_payload(tmp_path, overview=ov_grad, now_utc=now_utc)
    by_id_grad = {s["strategy_id"]: s for s in pb_grad["strategies"]}
    assert by_id_grad["metamodel_paper"]["is_experimental"] is False
    an_grad = ar.build_desk_analytics_payload(tmp_path)
    lb_grad = {r["id"]: r for r in an_grad["leaderboard"]}
    assert lb_grad["metamodel"]["is_experimental"] is False
    prom_grad = render_prometheus_metrics(ov_grad, analytics=an_grad, now_utc=now_utc)
    assert "hl_desk_total_open_positions 14" in prom_grad  # 2 Core + 12 graduated metamodel!
    assert "hl_desk_experimental_open_positions 3" in prom_grad  # 2 Testnet + 1 MM queue!

    # Verify Grafana Row 2 filters out Observation / Live Testnet / Experiments and Row 10 isolates them
    spec = importlib.util.spec_from_file_location(
        "build_grafana_dashboard", ROOT / "scripts" / "ops" / "build_grafana_dashboard.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    dash = mod.build_dashboard()
    titles = [p["title"] for p in dash["panels"]]
    assert any("Core Portfolio — Live Leaderboard" in t for t in titles)
    assert any("Experiments & R&D Sandbox" in t for t in titles)
