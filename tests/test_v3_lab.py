"""The forward comparison never fills holes in history or charges the same fee twice."""

import numpy as np
import pandas as pd
import pytest

from hl_quant.autopilot.portfolios.excess import COST_COLUMNS
from hl_quant.autopilot.portfolios.v3_lab import ARMS, CONTROL, compare_lab
from hl_quant.autopilot.risk_budget import DAY_MS


def _ticks(rate: float) -> pd.DataFrame:
    times = np.arange(0, 31 * DAY_MS + 1, DAY_MS // 4)
    return pd.DataFrame(
        {
            "tick_ms": times,
            "config_hash": "v3",
            "tier0_lending_apr_pct": 5.0,
            "net_directional_exposure_pct": 0.1,
            "net_equity_usd": 250_000 + times / DAY_MS * rate,
            **dict.fromkeys(COST_COLUMNS, 0.0),
            "overlay_rebal_cost_usd": 0.2,
            "rebalance_cost_usd": 0.5,
            "fund_sleeve_fees_usd": 0.1,
            "fund_fee_coverage_complete": True,
        }
    )


def test_common_windows_and_risk_veto():
    arms = {pid: _ticks(50.0) for pid in ARMS}
    arms[CONTROL] = _ticks(-5.0)
    arms[CONTROL].loc[63, "net_equity_usd"] -= 100.0
    arms[ARMS[2]].loc[63, "net_equity_usd"] -= 500.0
    report = compare_lab(arms, 31 * DAY_MS)
    assert report["days"] == 30
    assert set(report["windows"]) == {"1", "7", "30"}
    week = report["windows"]["7"][CONTROL]
    assert week["costs_usd"] == pytest.approx(28 * 0.6)
    assert week["physical_rebalance_usd"] == pytest.approx(28 * 0.3)
    assert week["net_pnl_usd"] == -35.0
    assert report["comparisons"][ARMS[1]]["evidence_sufficient"]
    assert not report["comparisons"][ARMS[2]]["risk_no_worse"]
    assert not report["comparisons"][ARMS[2]]["evidence_sufficient"]


def test_missing_cost_observations_block_support():
    arms = {pid: _ticks(50.0) for pid in ARMS}
    arms[CONTROL] = _ticks(-5.0)
    arms[CONTROL].loc[63, "net_equity_usd"] -= 100.0
    arms[ARMS[1]].loc[23, "fund_fee_coverage_complete"] = False
    report = compare_lab(arms, 31 * DAY_MS)
    row = report["comparisons"][ARMS[1]]
    assert row["delta_after_double_costs_usd"] is None
    assert not row["evidence_sufficient"]


@pytest.mark.parametrize("change", ["gap", "config", "endpoint"])
def test_trial_restarts_on_gap_or_policy_change(change):
    arms = {pid: _ticks(10.0) for pid in ARMS}
    if change == "config":
        arms[CONTROL].loc[80:, "config_hash"] = "v4"
    elif change == "gap":
        arms[CONTROL] = arms[CONTROL].drop(index=81)
    else:
        arms[CONTROL].loc[83, "tick_ms"] -= 1
    report = compare_lab(arms, 31 * DAY_MS)
    assert 0 < report["days"] < 12
    assert report["comparisons"] == {}


def test_beating_a_losing_control_is_insufficient_if_below_tier0_or_higher_delta():
    arms = {pid: _ticks(50.0) for pid in ARMS}
    arms[CONTROL] = _ticks(-5.0)
    arms[CONTROL].loc[63, "net_equity_usd"] -= 100.0
    arms[ARMS[1]] = _ticks(10.0)
    arms[ARMS[2]].loc[99, "net_directional_exposure_pct"] = -1.0
    report = compare_lab(arms, 31 * DAY_MS)
    assert report["comparisons"][ARMS[1]]["excess_vs_tier0_usd"] < 0
    assert not report["comparisons"][ARMS[2]]["risk_no_worse"]
    assert not any(m["evidence_sufficient"] for m in report["comparisons"].values())


def test_trailing_transfer_reasons_reconcile_across_epochs():
    from hl_quant.autopilot.portfolios.v3_lab import transfer_costs

    ticks = _ticks(5).iloc[:6].copy()
    ticks.loc[2:, "config_hash"] = "updated"
    ticks.loc[3:, "config_hash"] = "risk"
    transfers = pd.DataFrame(
        {
            "tick_ms": ticks.tick_ms,
            "reason": ["", "", "", "paper_risk_budget", "", ""],
            "trigger_reason": ["", "", "regime_shift", "regime_shift", "drift_band_breach", "regime_shift"],
        }
    )
    now = int(ticks.tick_ms.iloc[-1])
    costs = transfer_costs(ticks, pd.concat([transfers, transfers]), now)
    day = costs["1"]
    assert day["ticks"] == 4
    assert day["physical_by_reason_usd"] == pytest.approx(
        dict(config_transition=0.3, protective=0.3, drift=0.3, regime_shift=0.3, unclassified=0)
    )
    week = costs["7"]
    assert week["physical_by_reason_usd"]["unclassified"] == pytest.approx(0.6)
    assert sum(week["physical_by_reason_usd"].values()) + week["overlay_usd"] == pytest.approx(3.0)
    ticks.loc[5, "rebalance_cost_usd"] = np.nan
    assert transfer_costs(ticks, pd.DataFrame(), now)["1"]["physical_by_reason_usd"] is None
    assert transfer_costs(ticks, pd.DataFrame(), now + 2 * DAY_MS)["1"]["ticks"] == 0
