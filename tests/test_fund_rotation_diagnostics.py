"""The forecast, the decision and fund fee accounting use distinct cost bases."""

import json
from pathlib import Path

import pandas as pd
import pytest

from hl_quant.autopilot.config import AutopilotConfig
from hl_quant.autopilot.expected_returns import compute_rebalance_expected_daily_carry_usd
from hl_quant.autopilot.tick import run_autopilot_tick
from hl_quant.diagnostics.telemetry.deploy_epochs import compute_deploy_epoch_comparison
from hl_quant.diagnostics.telemetry.gates import build_gates_diagnostics_payload
from hl_quant.hl_payback import build_payback_payload

T0 = 1_796_000_000_000
DAY = 86_400_000
HIP = "hip3_paper"


def _ticks(root: Path, folder: str, rows: list[dict]) -> None:
    path = root / folder / "ticks.parquet"
    path.parent.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_parquet(path, index=False)


@pytest.mark.parametrize("warning", [False, True])
def test_measured_rotation_changes_marginal_return_even_below_warning(warning: bool) -> None:
    tier = "tier0_lending_reserve"
    uplift, detail = compute_rebalance_expected_daily_carry_usd(
        {HIP: 0.5, tier: 0.5},
        {HIP: 0.6, tier: 0.4},
        {HIP: {"apr_pct": 6, "churn_fee_drag_apr_pct": 2, "fee_churn_warning": warning}, tier: {"apr_pct": 5}},
        gross_equity_usd=36_500,
        tier0_apr_pct=5,
        cfg=AutopilotConfig(enable_uncertainty_adjusted_payback=False),
    )
    assert uplift == pytest.approx(-0.1)
    flows = detail["contributions"]
    assert flows[HIP]["net_apr_pct"] == 4
    assert flows[tier]["daily_delta_usd"] == -0.5
    assert sum(row["daily_delta_usd"] for row in flows.values()) == pytest.approx(uplift)


@pytest.mark.parametrize("span, expected_cost", [(DAY, 3), (0, 0)])
def test_payback_charges_observed_rotation_once_at_each_scale(tmp_path: Path, span: int, expected_cost: int) -> None:
    _ticks(
        tmp_path,
        "hl_hip3_paper",
        [
            {"tick_ms": T0, "tick_costs_usd": 100},
            {"tick_ms": T0 + span, "tick_costs_usd": 3},
        ],
    )
    payload = build_payback_payload(
        tmp_path,
        overview={
            HIP: {
                "equity_usd": 100_000,
                "cum_costs_usd": 103,
                "positions": {
                    "X": {
                        "leg_notional_usd": 36_500,
                        "live_spread_apr_pct": 10,
                        "opened_ms": T0,
                        "entry_cost_usd": 100,
                    },
                },
            },
            "autopilot": {
                "starting_capital_usd": 10_000,
                "gross_equity_usd": 10_000,
                "sleeves": [{"name": HIP, "allocation_usd": 10_000}],
            },
        },
    )
    rows = {row["strategy_id"]: row for row in payload["strategies"]}
    assert rows[HIP]["net_carry_per_day_usd"] == 10 - expected_cost
    assert rows[HIP]["ongoing_fee_burn_per_day_usd"] == expected_cost
    assert rows["autopilot"]["ongoing_fee_burn_per_day_usd"] == pytest.approx(expected_cost / 10)


@pytest.mark.parametrize("before, expected", [(20, 0.5), (None, 0), (30, 0)])
def test_fund_tracks_costs_without_charging_nav_twice(tmp_path: Path, before: float | None, expected: float) -> None:
    (tmp_path / "hl_hip3_paper").mkdir()
    (tmp_path / "hl_hip3_paper/state.json").write_text(
        json.dumps(
            {
                "starting_capital_usd": 100_000,
                "equity_usd": 99_995,
                "cum_costs_usd": 25,
                "positions": {},
            }
        )
    )
    (tmp_path / "hl_autopilot").mkdir()
    (tmp_path / "hl_autopilot/state.json").write_text(
        json.dumps(
            {
                "starting_capital_usd": 250_000,
                "gross_equity_usd": 250_000,
                "net_equity_usd": 250_000,
                "last_tick_ms": T0,
                "last_rebalance_ms": T0,
                "last_sleeve_equities": {HIP: 100_000},
                "last_sleeve_costs_usd": {HIP: before},
                "sleeve_allocations_usd": {HIP: 10_000, "tier0_lending_reserve": 240_000},
            }
        )
    )
    result = run_autopilot_tick(
        data_root=tmp_path, cfg=AutopilotConfig(max_directional_weight=0), now_ms=T0 + 3_600_000, daily_closes={}
    )["state"]
    rt = result["risk_telemetry"]
    assert rt["attributed_sleeve_fees_usd"] == expected
    assert (HIP in rt["incomplete_fee_sleeves"]) == (before != 20)
    assert result["last_sleeve_costs_usd"][HIP] == 25
    assert result["sleeve_cum_pnl_usd"][HIP] == pytest.approx(-0.5)
    row = pd.read_parquet(tmp_path / "hl_autopilot/ticks.parquet").iloc[-1]
    assert row["fund_sleeve_fees_usd"] == expected
    assert bool(row["fund_fee_coverage_complete"]) == (before == 20)


def test_doctor_does_not_add_standalone_sleeve_or_overlay_costs_to_fund(tmp_path: Path) -> None:
    base = {"build_sha": "fund", "config_hash": "cfg", "equity_usd": 100_000, "tick_ms": T0}
    _ticks(tmp_path, "hl_hip3_paper", [{**base, "tick_costs_usd": 6.59}])
    fund = {
        **base,
        "rebalance_cost_usd": 1,
        "overlay_rebal_cost_usd": 0.5,
        "fund_cta_turnover_usd": 0.2,
        "fund_mgmt_fee_usd": 0.1,
        "fund_crystallized_fee_usd": 0.3,
        "fund_sleeve_fees_usd": 0.659,
        "fund_fee_coverage_complete": True,
    }
    _ticks(tmp_path, "hl_autopilot", [fund])
    report = compute_deploy_epoch_comparison(tmp_path, build_sha="fund")["portfolio_summary"]
    assert report["current_epoch_fees_usd"] == 2.259
    assert report["current_epoch_fee_coverage"] == "complete"
    assert report["current_epoch_sleeves_fees_usd"] == 6.59
    assert report["current_epoch_attributed_sleeve_fees_usd"] == 0.659
    _ticks(tmp_path, "hl_autopilot", [fund, {**base, "tick_ms": T0 + DAY, "rebalance_cost_usd": 0.25}])
    partial = compute_deploy_epoch_comparison(tmp_path, build_sha="fund")["portfolio_summary"]
    assert partial["current_epoch_fee_coverage"] == "partial"
    assert partial["current_epoch_fees_usd"] == 2.509


def test_false_rejections_independent_of_table_limit_and_apr(tmp_path: Path) -> None:
    path = tmp_path / "hl_counterfactual/latest.json"
    path.parent.mkdir()
    results = [("X", 20), ("Y", 1), ("Z", 0), ("x", -4)]
    path.write_text(
        json.dumps(
            {
                "rejected_gates": {
                    str(i): {
                        "strategy_id": "spot_perp",
                        "venue": "hl",
                        "symbol": symbol,
                        "ts_ms": T0 + i,
                        "evaluated_at_ms": T0 + DAY + i,
                        "entry_apr_pct": 100 - i,
                        "shadow_net_pnl_24h_bps": outcome,
                    }
                    for i, (symbol, outcome) in enumerate(results)
                }
            }
        )
    )
    small, full = [
        build_gates_diagnostics_payload(tmp_path, window="itd", limit=n)["rejected_counterfactual_24h"]
        for n in (1, 100)
    ]
    assert len(small.pop("items")) == 1
    assert len(full.pop("items")) == 3
    assert small == full
    assert full["evaluated_count"] == 3
    assert full["false_rejection_rate_pct"] == 33.3
