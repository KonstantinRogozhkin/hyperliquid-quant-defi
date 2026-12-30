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


def test_funding_comparison_uses_matched_control_and_reserve(tmp_path):
    from hl_quant.autopilot.portfolios.funding_study import FUNDING_ARMS, funding_report, public_study
    from hl_quant.common.io import write_json_atomic
    from hl_quant.common.portfolio_store import portfolio_store

    now = 31 * DAY_MS
    for i, pid in enumerate(FUNDING_ARMS):
        store = portfolio_store(tmp_path, pid)
        ticks = _ticks([0., 100., 105., 110., 115., 40.][i])
        if not i:
            ticks.loc[63, "net_equity_usd"] -= 150
        write_json_atomic(store.state, {
            "last_tick_ms": now, "net_equity_usd": 250_000, "sleeve_allocations_usd": {"xs_funding_vr_paper": 6250},
            "portable_alpha_overlay_usd": {"xs_funding_vr_paper": 1250},
        })
        write_json_atomic(store.netting_snapshot, {"observed_at_ms": now, "net_delta_vector": {"VVV": -2500}})
        ticks.to_parquet(store.ticks)
    report = funding_report(tmp_path, now)
    write_json_atomic(tmp_path / "hl_portfolios/funding_study.json", report)
    doc = public_study(tmp_path)
    assert doc and doc["days"] == 30
    assert set(doc["comparisons"]) == set(FUNDING_ARMS[1:])
    assert doc["comparisons"]["funding_vr7"]["evidence_sufficient"]
    assert doc["current"]["funding_vr7"]["coin_net_pct"]["VVV"] == -1
    assert doc["current"]["funding_vr7"]["effective_pct"]["xs_funding_vr_paper"] == 3
    row = doc["windows"]["30"]["funding_vr7"]
    assert row["delta_vs_control_usd"] > row["delta_vs_reserve_usd"] > 0
    assert row["delta_after_double_costs_usd"] == pytest.approx(row["delta_vs_control_usd"] - 72)
    assert row["delta_without_best_day_usd"] > 0
    assert funding_report(tmp_path, now + 1)["complete"] is False


def test_dec30_three_comparisons_no_false_reserve(tmp_path):
    from hl_quant.autopilot.portfolios.funding_study import V5_DEC30_ARMS, funding_report
    from hl_quant.common.portfolio_store import portfolio_store
    from hl_quant.common.io import write_json_atomic

    for i, pid in enumerate(V5_DEC30_ARMS):
        frame = _ticks(50 if i else -5)
        if not i:
            frame.loc[63, "net_equity_usd"] -= 100.0
        if i == 2:
            frame.loc[23, "fund_fee_coverage_complete"] = False
        path = portfolio_store(tmp_path, pid).ticks
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(path)
        write_json_atomic(portfolio_store(tmp_path, pid).state, {
            "last_tick_ms": 31 * DAY_MS, "net_equity_usd": float(frame.net_equity_usd.iloc[-1]),
        })
    report = funding_report(tmp_path, 31 * DAY_MS, V5_DEC30_ARMS)
    assert report["days"] == 30
    assert set(report["comparisons"]) == set(V5_DEC30_ARMS[1:])
    assert report["comparisons"][V5_DEC30_ARMS[1]]["evidence_sufficient"]
    assert not report["comparisons"][V5_DEC30_ARMS[2]]["evidence_sufficient"]
    assert all("delta_vs_reserve_usd" not in r for r in report["windows"]["30"].values())
