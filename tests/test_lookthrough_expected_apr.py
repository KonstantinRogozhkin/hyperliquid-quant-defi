"""Look-through expected fund APR uses the autopilot's per-sleeve estimates and nets fund fees."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from hl_quant.diagnostics.telemetry.lookthrough import _compute_lookthrough_metrics
from hl_quant.domain.strategy_registry import xsec_engine_ids

NAV = 100_000.0


def _autopilot(*, breakdown: dict | None, fees: dict | None = None, sleeve: str = "xs_funding_vr_paper") -> dict:
    risk = {"tier0_lending_apr_pct": 7.0, "reserve_guard": {"blocked": False}}
    if breakdown is not None:
        risk["expected_apr_breakdown"] = {k: {"expected_apr_pct": v} for k, v in breakdown.items()}
    risk.update(fees or {})
    return {
        "gross_equity_usd": NAV,
        "sleeve_allocations_usd": {"tier0_lending_reserve": 90_000.0, sleeve: 10_000.0},
        "actual_weights": {"tier0_lending_reserve": 0.9, sleeve: 0.1},
        "risk_telemetry": risk,
    }


def _xs_sleeve_with_hot_track(root: Path, sleeve: str = "xs_funding_vr_paper") -> dict:
    """A 2-day track worth +5%: re-annualizing it alone would claim a 75%-capped APR."""
    folder = root / f"hl_{sleeve}"
    folder.mkdir(parents=True)
    t0 = 1_797_000_000_000
    pd.DataFrame(
        {"tick_ms": [t0, t0 + 48 * 3_600_000], "equity_usd": [10_000.0, 10_500.0]}
    ).to_parquet(folder / "ticks.parquet")
    return {"equity_usd": 10_500.0, "starting_capital_usd": 10_000.0, "positions": {}}


def test_sleeve_aprs_come_from_the_autopilot_breakdown(tmp_path: Path) -> None:
    overview = {"xs_funding_vr_paper": _xs_sleeve_with_hot_track(tmp_path)}
    own = _compute_lookthrough_metrics(tmp_path, ap_st=_autopilot(breakdown=None), overview=overview, analytics=None)
    shared = _compute_lookthrough_metrics(
        tmp_path,
        ap_st=_autopilot(breakdown={"tier0_lending_reserve": 7.0, "xs_funding_vr_paper": 9.0}),
        overview=overview,
        analytics=None,
    )
    assert own["expected_apr_source"] == "lookthrough"
    # Old estimator: +5% in 48h annualized, capped at 75%, shrunk 48/(48+72) toward Tier-0 -> 34.2% for XS.
    assert own["expected_blended_gross_apr_pct"] == pytest.approx(0.9 * 7.0 + 0.1 * 34.2, abs=0.05)
    assert shared["expected_apr_source"] == "autopilot"
    assert shared["expected_blended_gross_apr_pct"] == pytest.approx(0.9 * 7.0 + 0.1 * 9.0, abs=0.01)


@pytest.mark.parametrize("sleeve", xsec_engine_ids())
def test_every_xsec_book_is_estimated_from_its_own_track(tmp_path: Path, sleeve: str) -> None:
    """The promoted pool runs on the same engine; the old hand-written list of books simply predates it."""
    lt = _compute_lookthrough_metrics(
        tmp_path,
        ap_st=_autopilot(breakdown=None, sleeve=sleeve),
        overview={sleeve: _xs_sleeve_with_hot_track(tmp_path, sleeve)},
        analytics=None,
    )
    assert lt["expected_blended_gross_apr_pct"] == pytest.approx(0.9 * 7.0 + 0.1 * 34.2, abs=0.05)


def test_management_and_performance_fees_are_netted_like_the_autopilot(tmp_path: Path) -> None:
    overview = {"xs_funding_vr_paper": _xs_sleeve_with_hot_track(tmp_path)}
    fees = {
        "mgmt_fee_annual_pct": 1.0,
        "mgmt_fee_base_mult": 0.1,
        "perf_fee_pct": 10.0,
        "perf_fee_hurdle_tier0": True,
    }
    lt = _compute_lookthrough_metrics(
        tmp_path,
        ap_st=_autopilot(breakdown={"tier0_lending_reserve": 7.0, "xs_funding_vr_paper": 37.0}, fees=fees),
        overview=overview,
        analytics=None,
    )
    gross = 0.9 * 7.0 + 0.1 * 37.0  # 10.0
    after_mgmt = gross - 1.0 * 0.1  # 9.9
    perf = 0.10 * (after_mgmt - 7.0)  # 0.29
    assert lt["expected_blended_gross_apr_pct"] == pytest.approx(gross, abs=0.01)
    assert lt["expected_fund_fees_apr_pct"] == pytest.approx(0.1 + perf, abs=0.01)
    assert lt["expected_blended_net_apr_pct"] == pytest.approx(after_mgmt - perf, abs=0.01)


def test_no_performance_fee_below_the_hurdle(tmp_path: Path) -> None:
    fees = {"mgmt_fee_annual_pct": 1.0, "mgmt_fee_base_mult": 0.0, "perf_fee_pct": 10.0, "perf_fee_hurdle_tier0": True}
    lt = _compute_lookthrough_metrics(
        tmp_path,
        ap_st=_autopilot(breakdown={"tier0_lending_reserve": 7.0, "xs_funding_vr_paper": 1.0}, fees=fees),
        overview={"xs_funding_vr_paper": {"equity_usd": 10_000.0, "positions": {}}},
        analytics=None,
    )
    assert lt["expected_fund_fees_apr_pct"] == 0.0
    assert lt["expected_blended_net_apr_pct"] == pytest.approx(0.9 * 7.0 + 0.1 * 1.0, abs=0.01)


def test_performance_fee_hurdle_holds_while_reserves_are_blocked(tmp_path: Path) -> None:
    fees = {"mgmt_fee_annual_pct": 1.0, "mgmt_fee_base_mult": 0.0, "perf_fee_pct": 10.0, "perf_fee_hurdle_tier0": True}
    ap = _autopilot(breakdown={"tier0_lending_reserve": 0.0, "xs_funding_vr_paper": 50.0}, fees=fees)
    ap["risk_telemetry"]["reserve_guard"] = {"blocked": True}
    lt = _compute_lookthrough_metrics(
        tmp_path, ap_st=ap, overview={"xs_funding_vr_paper": {"equity_usd": 10_000.0, "positions": {}}}, analytics=None
    )
    # 5% expected (the blocked reserve earns nothing) stays below the 7% Tier-0 hurdle: no performance fee.
    assert lt["expected_blended_gross_apr_pct"] == pytest.approx(5.0, abs=0.01)
    assert lt["expected_fund_fees_apr_pct"] == 0.0
