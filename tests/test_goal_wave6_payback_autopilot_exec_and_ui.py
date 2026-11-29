"""Wave 6 regression suite: Autopilot HLP/CTA payback, dynamic $50k labels, @182 spot legs,
live hours_held, orphan+altcap dollar neutrality, SIGTERM dependency abort, and legacy dry-run audit detection.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path

from fastapi.testclient import TestClient
import pandas as pd
import pytest

from hl_quant import hl_payback as pb
from hl_quant import hl_testnet_executor as ex
from hl_quant.api.app import create_app
from hl_quant.hl_analytics_risk import is_dry_run_audit_rec
from hl_quant.metrics import render_prometheus_metrics
from hl_quant.scheduler import WorkerScheduler


def test_autopilot_hlp_savings_cta_dynamic_50k_labels_and_spot_pair_formatting(tmp_path: Path) -> None:
    (tmp_path / "hl_autopilot").mkdir(parents=True)
    (tmp_path / "hl_spot_perp_paper").mkdir(parents=True)
    (tmp_path / "hl_cross_dex_paper").mkdir(parents=True)
    (tmp_path / "hl_hip3_paper").mkdir(parents=True)
    (tmp_path / "hl_metamodel").mkdir(parents=True)

    now_utc = datetime(2026, 11, 29, 1, 0, tzinfo=timezone.utc)
    now_ms = int(now_utc.timestamp() * 1000)

    (tmp_path / "hl_spot_perp_paper" / "state.json").write_text(
        json.dumps(
            {
                "starting_capital_usd": 100_000.0,
                "equity_usd": 99_920.0,
                "hlp_reserve_usd": 10_000.0,
                "hlp_apr_pct": 14.6,
                "cum_funding_usd": 6.0,
                "cum_hlp_yield_usd": 5.5,
                "cum_basis_mtm_usd": -11.5,
                "cum_costs_usd": 80.0,
                "positions": {
                    "PAXG": {
                        "base_symbol": "PAXG",
                        "spot_pair": "@182",
                        "spot_token": "XAUT0",
                        "spot_notional_usd": 4_700.0,
                        "perp_notional_usd": 4_720.0,
                        "live_funding_apr_pct": 10.95,
                        "entry_cost_usd": 6.7,
                        "cum_cost_usd": 6.7,
                        "est_exit_cost_usd": 6.8,
                        "cum_funding_usd": 2.0,
                        "cum_basis_mtm_usd": 2.6,
                        "net_pnl_usd": -2.1,
                        "hours_held": 30.0,
                        "opened_ms": now_ms - int(34.5 * 3_600_000),
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "hl_cross_dex_paper" / "state.json").write_text(
        json.dumps(
            {
                "starting_capital_usd": 50_000.0,
                "equity_usd": 49_932.22,
                "cum_funding_usd": 6.82,
                "cum_basis_mtm_usd": 7.10,
                "cum_costs_usd": 81.70,
                "positions": {
                    "BNB": {
                        "coin": "BNB",
                        "direction": "Long HL / Short lighter",
                        "leg_notional_usd": 5_000.0,
                        "hl_notional_usd": 5_010.0,
                        "other_notional_usd": 5_010.0,
                        "live_spread_apr_pct": 53.94,
                        "entry_cost_usd": 4.05,
                        "cum_cost_usd": 4.05,
                        "est_exit_cost_usd": 3.31,
                        "hours_held": 0.0,
                        "opened_ms": now_ms - int(2.5 * 3_600_000),
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "hl_metamodel" / "state.json").write_text(
        json.dumps(
            {
                "starting_capital_usd": 100_000.0,
                "equity_usd": 99_500.0,
                "cum_funding_usd": 10.0,
                "cum_costs_usd": 40.0,
                "positions": {
                    "BTC": {"hl_weight": -0.05, "cex_weight": 0.05, "cex_venue": "okx", "cex_legs": {"okx": 0.05}, "cum_pnl_usd": 12.5}
                },
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "hl_autopilot" / "state.json").write_text(
        json.dumps(
            {
                "starting_capital_usd": 250_000.0,
                "gross_equity_usd": 249_940.0,
                "net_equity_usd": 249_929.72,
                "equity_usd": 249_940.0,
                "cum_mgmt_fee_usd": 9.72,
                "cum_perf_fee_usd": 0.0,
                "cum_rebalance_cost_usd": 14.70,
                "sleeves": [
                    {"name": "spot_perp_paper", "allocation_usd": 85_000.0, "actual_weight_pct": 34.0},
                    {"name": "cross_dex_paper", "allocation_usd": 64_000.0, "actual_weight_pct": 25.6},
                    {"name": "hip3_paper", "allocation_usd": 51_000.0, "actual_weight_pct": 20.4},
                    {"name": "hlp_savings_reserve", "allocation_usd": 37_500.0, "actual_weight_pct": 15.0},
                    {"name": "crisis_cta", "allocation_usd": 12_500.0, "actual_weight_pct": 5.0},
                ],
                "cta_state": {"gross_leverage": 0.28, "cum_cost_usd": 1.2, "weights": {"BTC": -0.12, "PAXG": -0.16}},
            }
        ),
        encoding="utf-8",
    )

    out = pb.build_payback_payload(tmp_path, now_utc=now_utc)
    by_id = {s["strategy_id"]: s for s in out["strategies"]}

    # 1. Cross-DEX & HIP-3 show real $50k tags instead of hardcoded $100k
    assert "($50k)" in by_id["cross_dex_paper"]["label_en"]
    assert "($50k)" in by_id["hip3_paper"]["label_ru"]

    # 2. Autopilot includes $37.5k direct HLP Savings Reserve (~+$15/d yield) + scaled Spot+Perp HLP
    ap = by_id["autopilot"]
    assert ap["reserve_notional_usd"] > 45_000.0
    assert ap["net_carry_per_day_usd"] > 18.0  # includes +$15/d from $37.5k HLP reserve!

    # 3. @182 formatted human-readably as XAUT0/USDC (@182), live hours_held > 0 between ticks, and metamodel/autopilot deals emitted
    deals = out["open_positions"]
    paxg_deal = next(d for d in deals if d["strategy_id"] == "spot_perp_paper" and d["symbol"] == "PAXG")
    assert "XAUT0/USDC (@182)" in paxg_deal["direction"]
    assert paxg_deal["hours_held"] == pytest.approx(34.5, abs=0.2)

    bnb_deal = next(d for d in deals if d["strategy_id"] == "cross_dex_paper" and d["symbol"] == "BNB")
    assert bnb_deal["hours_held"] == pytest.approx(2.5, abs=0.2)
    assert bnb_deal["entry_plus_exit_cost_usd"] == pytest.approx(4.05 + 3.31, abs=0.02)

    assert any(d["strategy_id"] == "metamodel_paper" and d["symbol"] == "BTC" for d in deals)
    assert any(d["strategy_id"] == "autopilot" and "HLP" in d["symbol"] for d in deals)
    assert len(out["churn_detectors"]) == 6

    # 4. Prometheus metrics include hl_payback_* gauges and clean spot_pair label
    client = TestClient(create_app(data_root=tmp_path, build_sha="wave6sha"))
    ov_json = client.get("/api/v1/overview").json()
    prom_txt = render_prometheus_metrics(ov_json, now_utc=now_utc)
    assert 'hl_payback_net_carry_per_day_usd{strategy="autopilot"}' in prom_txt
    assert 'spot_pair="XAUT0/USDC (@182)"' in prom_txt


def test_orphan_fixed_net_weight_with_alt_cap_preserves_dollar_neutrality() -> None:
    # Unquoted long orphan (+0.10) must be offset by target weights (-0.10) even when altcoin cap (8%) is active
    w = ex.neutralize_target_weights(
        {"BTC": 0.20, "WLFI": -0.25, "DOGE": -0.25, "ETH": -0.10},
        max_gross=0.80,
        max_single_coin_weight=0.25,
        max_alt_coin_weight=0.08,
        fixed_net_weight=0.10,
    )
    assert abs(sum(w.values()) + 0.10) < 1e-4
    assert abs(w.get("WLFI", 0.0)) <= 0.08 + 1e-6
    assert abs(w.get("DOGE", 0.0)) <= 0.08 + 1e-6


def test_scheduler_does_not_spawn_child_after_sigterm_and_legacy_dry_run_detected(tmp_path: Path) -> None:
    # Legacy top-level-modeless dry-run audit record is classified as dry_run
    legacy_rec = {"ts_ms": 1_795_000_000_000, "equity_usd": 1_000.0, "orders": [{"coin": "BTC", "mode": "dry_run"}]}
    assert is_dry_run_audit_rec(legacy_rec) is True
    assert is_dry_run_audit_rec({"ts_ms": 1_795_000_000_000, "mode": "testnet_live"}) is False

    # Open-lot stats from fills.parquet isolate current lot since latest zero-crossing
    fills = pd.DataFrame(
        [
            {"coin": "INIT", "time": 1_795_000_000_000, "startPosition": 0.0, "sz": 100.0, "side": "A", "fee": 0.04},
            {"coin": "INIT", "time": 1_795_003_600_000, "startPosition": -100.0, "sz": 100.0, "side": "B", "fee": 0.04},
            {"coin": "INIT", "time": 1_795_010_800_000, "startPosition": 0.0, "sz": 50.0, "side": "A", "fee": 0.02},
        ]
    )
    lot_stats = pb._testnet_open_lot_stats(fills, 1_795_010_800_000 + 2 * 3_600_000)
    assert lot_stats["INIT"][0] == pytest.approx(2.0)
    assert lot_stats["INIT"][1] == pytest.approx(0.02)

    # WorkerScheduler aborts run_job without invoking runner if stop_event fires while waiting on running upstream dependency
    called: list[list[str]] = []

    def fake_runner(cmd: list[str], _env: dict[str, str], _timeout: int) -> int:
        called.append(cmd)
        return 0

    sched = WorkerScheduler(root_dir=tmp_path, data_dir=tmp_path, telegram_enabled=False, runner=fake_runner)
    ap_job = next(j for j in sched.jobs if j.name == "autopilot_allocator")
    sched._state["spot_perp_paper"]["state"] = "running"
    sched._stop_event.set()
    rc = sched.run_job(ap_job, force=True)
    assert rc == 0
    assert called == []
