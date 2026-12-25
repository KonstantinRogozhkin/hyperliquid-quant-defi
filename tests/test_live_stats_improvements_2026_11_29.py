from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
import time

import pytest

from hl_quant import hl_analytics_risk as ar
from hl_quant import hl_mm_avellaneda_stoikov as mm
from hl_quant import hl_payback as pb
from hl_quant import hl_testnet_executor as ex
from hl_quant import scheduler as sched
from scripts.analytics import run_hl_testnet_executor as rte


def test_mm_paper_queue_large_adverse_move_produces_negative_markout(tmp_path: Path) -> None:
    cal_dir = tmp_path / "hl_mm_calibration"
    cal_dir.mkdir(parents=True)
    (cal_dir / "calibration.json").write_text(
        json.dumps(
            {
                "BTC": {
                    "calibration_ok": True,
                    "adverse_term_bps": 3.4,
                    "implied_min_half_spread_bps": 4.9,
                }
            }
        ),
        encoding="utf-8",
    )
    t0 = 1_795_900_000_000
    snap1 = {"BTC": ([(99_995.0, 2.0)], [(100_005.0, 2.0)])}
    snap2 = {"BTC": ([(100_195.0, 2.0)], [(100_205.0, 2.0)])}  # +20 bps adverse move
    mm.run_mm_paper_queue_tick(tmp_path, coins=("BTC",), snapshots=snap1, now_ms=t0)
    res2 = mm.run_mm_paper_queue_tick(tmp_path, coins=("BTC",), snapshots=snap2, now_ms=t0 + 60_000)
    btc = res2["summaries"]["BTC"]
    assert btc["vw_markout_5s_bps"] < 1.0  # 1st tick +3.4, 2nd tick (2 fills) = 4.9 - 1.5 - 10.0 = -6.6 -> avg < 0
    assert btc["vw_markout_5s_bps"] < 0.0
    assert btc["net_pnl_usd"] < 0.0


def test_h6_stressed_coins_block_new_entries_but_allow_reduce_only(tmp_path: Path) -> None:
    ev_path = tmp_path / "onchain.json"
    ev_path.write_text(
        json.dumps(
            {
                "ts_ms": int(time.time() * 1000),
                "h6_events": [
                    {"coin": "WLFI", "stress_type": "CROWDED_FUNDING_BASIS", "alert": False},
                    {"coin": "TRUMP", "stress_type": "ORACLE_DECOUPLING", "alert": False},
                    {"coin": "BTC", "stress_type": "NORMAL", "alert": False},
                ]
            }
        ),
        encoding="utf-8",
    )
    blocked = rte._load_h6_stressed_coins(ev_path)
    assert blocked == {"WLFI", "TRUMP"}

    meta = {
        "BTC": ex.AssetSpec(coin="BTC", sz_decimals=4, max_leverage=40),
        "WLFI": ex.AssetSpec(coin="WLFI", sz_decimals=0, max_leverage=5),
        "TRUMP": ex.AssetSpec(coin="TRUMP", sz_decimals=1, max_leverage=10),
    }
    bbo = {
        "BTC": (59_990.0, 60_010.0, 1_795_900_000_000),
        "WLFI": (0.0137, 0.0138, 1_795_900_000_000),
        "TRUMP": (0.700, 0.701, 1_795_900_000_000),
    }
    # Account already holds TRUMP long (+50) and has 0 WLFI; target wants +BTC, +WLFI, and 0 TRUMP (reduce-only exit)
    account = ex.AccountSnapshot(
        equity_usd=1_000.0,
        free_margin_usd=900.0,
        positions_sz={"TRUMP": 50.0},
        position_notional_usd={"TRUMP": 35.025},
        open_orders=[],
        observed_at_ms=1_795_900_000_000,
    )
    adapter = ex.DryRunAdapter()
    res = ex.execute_rebalance_cycle(
        account,
        {"BTC": 0.25, "WLFI": 0.25, "TRUMP": 0.0},
        meta,
        bbo,
        adapter,
        limits=ex.RiskLimits(max_child_usd=300.0),
        now_ms=1_795_900_000_000,
        blocked_entry_coins=blocked,
    )
    coins_placed = {o["coin"]: o for o in res["orders"]}
    assert "WLFI" not in coins_placed  # blocked new entry
    assert "TRUMP" in coins_placed and coins_placed["TRUMP"]["reduce_only"] is True  # reduce-only exit allowed
    assert "BTC" in coins_placed and coins_placed["BTC"]["reduce_only"] is False

    # Asymmetry guard: if H6 blocks the long leg of a balanced pair, the opposing short leg is suppressed
    flat_acct = ex.AccountSnapshot(
        equity_usd=1_000.0,
        free_margin_usd=1_000.0,
        positions_sz={},
        position_notional_usd={},
        open_orders=[],
        observed_at_ms=1_795_900_000_000,
    )
    res_asym = ex.execute_rebalance_cycle(
        flat_acct,
        {"WLFI": 0.25, "BTC": -0.25},
        meta,
        bbo,
        ex.DryRunAdapter(),
        limits=ex.RiskLimits(max_child_usd=300.0),
        now_ms=1_795_900_000_000,
        blocked_entry_coins={"WLFI"},
    )
    assert res_asym["orders"] == []


def test_testnet_readiness_payback_zero_on_loss_and_deployed_fallback(tmp_path: Path) -> None:
    attr_dir = tmp_path / "hl_testnet_attribution"
    attr_dir.mkdir(parents=True)
    (attr_dir / "attribution.json").write_text(
        json.dumps(
            {
                "net_attributed_pnl_usd": -54.04,
                "fees_usd": -0.73,
                "total_volume_usd": 4586.66,
                "real_alo_fill_rate_pct": 80.0,
                "per_coin": [
                    {"coin": "JUP", "position_usd": 56.14},
                    {"coin": "LIT", "position_usd": -43.14},
                ],
            }
        ),
        encoding="utf-8",
    )
    readiness, cap = ar.compute_strategy_readiness_and_capacity(
        tmp_path,
        {"id": "testnet_alo_live", "equity_usd": 945.0, "days_tracked": 4},
    )
    assert readiness["axes"]["payback"] == 0.0
    assert cap["deployed_notional_usd"] == pytest.approx(99.28)


def test_payback_stat_arb_active_positions_not_marked_in_cash_waiting(tmp_path: Path) -> None:
    sa_dir = tmp_path / "hl_stat_arb_paper"
    sa_dir.mkdir(parents=True)
    t0 = 1_795_900_000_000
    (sa_dir / "state.json").write_text(
        json.dumps(
            {
                "starting_capital_usd": 100_000.0,
                "equity_usd": 99_805.81,
                "cum_pair_pnl_usd": 0.0,
                "cum_costs_usd": 31.97,
                "last_tick_ms": t0,
                "positions": {
                    "ARB/OP": {"notional_a_usd": 10_000.0, "notional_b_usd": 10_000.0},
                    "SOL/SUI": {"notional_a_usd": 9_658.0, "notional_b_usd": 9_658.0},
                },
            }
        ),
        encoding="utf-8",
    )
    payload = pb.build_payback_payload(
        tmp_path, now_utc=datetime.fromtimestamp((t0 + 86_400_000) / 1000.0, tz=timezone.utc)
    )
    by_id = {s["strategy_id"]: s for s in payload["strategies"]}
    assert by_id["stat_arb_paper"]["status_code"] == "active_positions"


def test_scheduler_testnet_executor_uses_latest_snapshot_json(tmp_path: Path) -> None:
    jobs = {j.name: j for j in sched.build_job_specs()}
    cmd = jobs["testnet_executor"].build_command(tmp_path, tmp_path / "data", False)
    idx = cmd.index("--onchain-events-json")
    assert cmd[idx + 1].endswith("paper/hl_onchain_events/latest_snapshot.json")
