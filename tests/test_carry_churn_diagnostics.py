"""Regression tests for INV-06 window attribution and entry-time payback."""

from pathlib import Path
import time

import pandas as pd
import pytest

from hl_quant.diagnostics.doctor import evaluate_system_invariants
from hl_quant.diagnostics.reconciliation import build_doctor_diagnostics_payload
from hl_quant.diagnostics.telemetry.metrics_bundle import build_metrics_diagnostics_bundle
from hl_quant.diagnostics.telemetry.trade_extraction import _build_trade_history

_HOUR = 3_600_000
_NOW = 1_796_050_000_000


def _inv06(items):
    return next(x for x in items if x["id"] == "INV-06")


def _closed(sid, *, age_h=1, premature=False, cost=1.0, gross=-0.5, reason="apr_decay"):
    return {
        "strategy_id": sid,
        "status": "closed",
        "closed_at_ms": _NOW - age_h * _HOUR,
        "round_trip_cost_usd": cost,
        "funding_pnl_usd": 0.25,
        "basis_pnl_usd": gross - 0.25,
        "gross_alpha_usd": gross,
        "net_pnl_usd": gross - cost,
        "notional_usd": 5000,
        "exit_reason_raw": reason,
        "exit_diagnostics": {"premature_exit_flag": premature},
    }


def _evaluate(root, rows, window="24h"):
    # ITD portfolio earnings include open positions and cannot substitute for realized trades.
    bridge = {"gross_funding_usd": 300, "total_execution_costs_usd": 3, "cost_to_gross_alpha_ratio": 0.01}
    return evaluate_system_invariants(
        root,
        window=window,
        now_ms=_NOW,
        trades_payload={"trades": rows},
        analytics={"leaderboard": [{"strategy_id": "boros_paper", "pnl_bridge": bridge}]},
        autopilot_attr={},
        mm_diag={},
    )


def test_active_hip3_cost_burn_precedes_historical_boros_and_directional_warnings(tmp_path: Path):
    rows = [
        _closed(
            "boros_paper",
            age_h=250,
            premature=i < 15,
            cost=8.0,
            reason="edge_inverted(-2%)" if i < 13 else "underwater_roe_below_tier0(-3%)",
        )
        for i in range(17)
    ]
    rows.extend(_closed("stat_arb_paper") for _ in range(6))
    rows.extend(_closed("hip3_paper") for _ in range(6))
    invs, _, anomalies = _evaluate(tmp_path, rows)
    inv = _inv06(invs)
    assert inv["status"] == "FAIL"
    for item in (inv, _inv06(anomalies)):
        assert item["component"] == "hip3_paper"
        assert item["sample_scope"] == "24h"
        assert (item["metric_name"], item["metric_value"], item["metric_unit"]) == ("gross_alpha_usd", -3, "USD")
        assert item["message"].index("hip3_paper") < item["message"].index("boros_paper")
    hip, soft, boros = inv["evidence"]["offenders"]
    assert hip["severity"] == "critical" and soft["severity"] == boros["severity"] == "warning"
    assert hip["premature_exit_count"] == 0
    assert hip["exit_reasons"] == {"apr_decay": 6}
    assert hip["cost_to_gross_alpha_ratio"] is None
    assert (hip["funding_pnl_usd"], hip["basis_pnl_usd"], hip["round_trip_cost_usd"], hip["net_pnl_usd"]) == (
        1.5,
        -4.5,
        6,
        -9,
    )
    assert boros["window"] == "itd_fallback" and boros["window_closed_count"] == 0
    assert boros["exit_reasons"] == {"edge_inverted": 13, "underwater_roe_below_tier0": 4}
    assert boros["premature_exit_rate_pct"] == 88.2
    assert boros["gross_alpha_usd"] == -8.5 and boros["round_trip_cost_usd"] == 136

    inv = _inv06(_evaluate(tmp_path, rows, "itd")[0])
    assert (inv["component"], inv["metric_name"], inv["threshold"]) == ("boros_paper", "premature_exit_rate_pct", 40)


@pytest.mark.parametrize("cost, expected", [(0.799, "PASS"), (0.8, "FAIL"), (1.38, "FAIL")])
def test_weekly_cost_ratio_uses_unrounded_closed_trade_economics(tmp_path: Path, cost: float, expected: str):
    rows = [_closed("hip3_paper", age_h=48, cost=cost, gross=1) for _ in range(5)]
    inv = _inv06(_evaluate(tmp_path, rows, "7d")[0])
    assert inv["status"] == expected
    if expected == "FAIL":
        assert inv["metric_name"] == "cost_to_gross_alpha_ratio"
        assert inv["metric_value"] == pytest.approx(cost)
        assert inv["threshold"] == 0.8


@pytest.mark.parametrize(
    "strategy,key", [("boros_paper", "min_payback_hours_at_entry"), ("hip3_paper", "entry_payback_hours")]
)
def test_prematurity_uses_the_same_payback_as_the_entry_audit(strategy, key):
    pair = {"market_id": "123", "base_symbol": "ABC", "notional_usd": 5000, "entry_spread_apr_pct": 100}
    df = pd.DataFrame(
        [
            dict(pair, action="OPEN", ts_ms=_NOW - 10 * _HOUR, **{key: 100}),
            dict(
                pair,
                action="CLOSE",
                ts_ms=_NOW,
                hours_held=10,
                round_trip_cost_usd=1,
                final_net_pnl_usd=-1,
                exit_reason="apr_decay",
            ),
        ]
    )
    trade = _build_trade_history(df, strategy, None, None, 4.5).closed_rows[0]
    diag = trade["exit_diagnostics"]
    assert diag["min_payback_hours_at_entry"] == 100
    assert diag["hold_to_payback_ratio"] == 0.1
    assert diag["premature_exit_flag"] is True


def test_sparse_boros_history_survives_trade_pagination_and_metrics_reuse(tmp_path: Path):
    now = int(time.time() * 1000)
    for sid, count, hours, net in (("boros_paper", 5, 250, -2), ("hip3_paper", 1001, 1, 10)):
        folder = tmp_path / f"hl_{sid}"
        folder.mkdir()
        pd.DataFrame(
            [
                {
                    "ts_ms": now - hours * _HOUR - i,
                    "action": "CLOSE",
                    "base_symbol": f"B{i}",
                    "market_id": str(i),
                    "final_net_pnl_usd": net,
                    "round_trip_cost_usd": 1,
                    "hours_held": 12,
                    "notional_usd": 5000,
                    "funding_pnl_usd": net + 1,
                    "basis_pnl_usd": 0,
                }
                for i in range(count)
            ]
        ).to_parquet(folder / "trades.parquet", index=False)
    doctor = build_doctor_diagnostics_payload(tmp_path, include_deploy_epochs=False)
    inv = _inv06(doctor["invariants"])
    assert (inv["status"], inv["component"], inv["sample_scope"]) == ("WARN", "boros_paper", "itd_fallback")
    assert inv["evidence"]["offenders"][0]["closed_count"] == 5
    assert build_metrics_diagnostics_bundle(tmp_path)["invariants_summary"] == doctor["invariants_summary"]


@pytest.mark.parametrize("offset, status", [(None, "PASS"), (-60, "PASS"), (0, "FAIL"), (15, "FAIL")])
def test_doctor_and_metrics_only_infer_lag_from_observed_event_time(tmp_path: Path, offset, status):
    pos = {"coin": "ETH", "notional_usd": 1000, "settle_hour_ms": _NOW}
    if offset is not None:
        pos["opened_ms"] = _NOW + offset * 1000
    overview = {"micro_alpha_paper": {"settlement_positions": {"ETH": pos}}}
    doctor = build_doctor_diagnostics_payload(tmp_path, overview=overview, include_deploy_epochs=False)
    event = next(x for x in doctor["invariants"] if x["id"] == "INV-07")
    assert event["status"] == status
    bundle = build_metrics_diagnostics_bundle(tmp_path, overview=overview)
    assert bundle["invariants_summary"] == doctor["invariants_summary"]


def test_breach_weights_all_collateral_before_display_limit(tmp_path, monkeypatch):
    monkeypatch.setattr("hl_quant.diagnostics.invariants.context.resolve_tier0_benchmark_apr", lambda *a, **kw: 7.0)
    positions = {
        f"SMALL{i}": {"notional_usd": 100, "margin_locked_usd": 100, "live_spread_apr_pct": -10}
        for i in range(10)
    }
    positions["LARGE"] = {"notional_usd": 9000, "margin_locked_usd": 9000, "live_spread_apr_pct": 5}
    positions["HEALTHY"] = {"notional_usd": 50000, "margin_locked_usd": 50000, "live_spread_apr_pct": 8}
    invs, _, _ = evaluate_system_invariants(
        tmp_path, now_ms=_NOW, overview={"hip3_paper": {"positions": positions}},
        trades_payload={"trades": []}, analytics={}, autopilot_attr={}, mm_diag={},
    )
    item = next(i for i in invs if i["id"] == "INV-04")
    assert item["status"] == "FAIL"
    assert item["metric_value"] == -17  # worst rate, independent of locked capital
    evidence = item["evidence"]
    assert evidence["position_count"] == 11
    assert evidence["total_locked_capital_usd"] == 10_000
    assert evidence["weighted_gross_roe_pct"] == pytest.approx(3.5)
    assert evidence["estimated_tier0_gap_usd_per_day"] == pytest.approx(350 / 365)
    assert len(evidence["positions"]) == 10
    assert evidence["positions"][0]["pair"] == "LARGE"
    assert evidence["positions"][0]["estimated_tier0_gap_usd_per_day"] == pytest.approx(180 / 365)


@pytest.mark.parametrize("age,scope", [(1, "24h"), (48, "itd_fallback")])
def test_cost_burn_separates_entry_times_without_diluting_warning(tmp_path, age, scope):
    from hl_quant.common.io import write_json_atomic

    start = _NOW - (age + 1) * _HOUR
    folder = tmp_path / "hl_hip3_paper"
    write_json_atomic(folder / "state.json", {"carry_forward": {"start_ms": start}})
    opened = [start - 1, start, start + 10, None, _NOW + 1]
    rows = [
        dict(_closed("hip3_paper", age_h=age, cost=i, gross=1), opened_at_ms=stamp, config_hash="close-config")
        for i, stamp in enumerate(opened, 1)
    ]
    rows[-1]["net_pnl_usd"] = None
    inv = _inv06(_evaluate(tmp_path, rows)[0])
    assert inv["status"] == ("FAIL" if age == 1 else "WARN")
    row = inv["evidence"]["offenders"][0]
    assert row["window"] == scope
    assert row["policy_start_ms"] == start
    groups = row["by_entry_time"]
    assert groups["before_start"] == {"closed_count": 1, "round_trip_cost_usd": 1, "net_pnl_usd": 0}
    assert groups["since_start"] == {"closed_count": 2, "round_trip_cost_usd": 5, "net_pnl_usd": -3}
    assert groups["unknown"] == {"closed_count": 2, "round_trip_cost_usd": 9, "net_pnl_usd": None}
    assert sum(x["round_trip_cost_usd"] for x in groups.values()) == row["round_trip_cost_usd"]
