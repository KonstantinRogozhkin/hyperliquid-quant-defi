"""The displayed score discounts a short or lucky history; the Autopilot's readiness caps do not see it."""

from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from hl_quant.analytics import desk_payload
from hl_quant.analytics.performance import compute_series_performance
from hl_quant.autopilot.caps import _extract_readiness_meta
from hl_quant.domain.return_evidence import AXIS_WEIGHTS, EVIDENCE_MIN_DAYS, return_evidence

FULL_AXES = {"sharpe": 100.0, "drawdown": 90.4, "neutrality": 100.0, "execution": 100.0, "payback": 100.0, "track_record": 100.0}


def _readiness() -> dict[str, Any]:
    return {"score_pct": 98.1, "tier": "Curated Core", "recommended_cap_weight_pct": 35.0, "axes": dict(FULL_AXES)}


def test_a_lucky_month_is_unproven_although_readiness_calls_it_core() -> None:
    # xs_funding_vr_paper on 2026-12-28: Sharpe 5.18 over 24 days, PSR 89%.
    out = return_evidence({"sharpe_net_low95": -1.73, "days_tracked": 24}, _readiness())
    assert out["status"] == "unproven"
    assert out["axes"]["sharpe"] == 0.0
    assert out["axes"]["track_record"] == 26.7
    assert out["axes"]["drawdown"] == 90.4
    assert out["score_pct"] == pytest.approx(65.8, abs=0.1)


@pytest.mark.parametrize(
    ("low95", "days", "status"),
    [(None, 5, "unproven"), (0.0, 200, "unproven"), (0.4, 89, "early"), (0.4, EVIDENCE_MIN_DAYS, "proven"), (2.5, 200, "proven")],
)
def test_status(low95: float | None, days: int, status: str) -> None:
    assert return_evidence({"sharpe_net_low95": low95, "days_tracked": days}, _readiness())["status"] == status


def test_a_long_strong_history_keeps_the_readiness_score() -> None:
    out = return_evidence({"sharpe_net_low95": 2.5, "days_tracked": 200}, _readiness())
    assert out["axes"] == FULL_AXES
    assert out["score_pct"] == 98.1
    assert math.isclose(sum(AXIS_WEIGHTS.values()), 1.0)


def test_evidence_never_raises_an_axis_and_leaves_readiness_alone() -> None:
    rd = _readiness() | {"axes": dict.fromkeys(FULL_AXES, 0.0)}
    assert return_evidence({"sharpe_net_low95": 3.0, "days_tracked": 200}, rd)["score_pct"] == 0.0
    rd = _readiness()
    return_evidence({"sharpe_net_low95": -1.0, "days_tracked": 20}, rd)
    assert rd == _readiness()


def _perf(daily: list[float]) -> dict[str, Any]:
    start = datetime(2026, 9, 1, tzinfo=timezone.utc)
    shares = [1.0]
    for r in daily:
        shares.append(shares[-1] * (1.0 + r))
    dates = [(start + timedelta(days=i)).strftime("%Y-%m-%d") for i in range(len(shares))]
    return compute_series_performance(
        strategy_id="x", name="X", category="Market Neutral", dates=dates, gross_shares=shares, net_shares=shares
    )


@pytest.mark.parametrize("drift", [-0.002, 0.0005, 0.002, 0.004, 0.008])
def test_the_lower_bound_is_positive_exactly_when_the_psr_exceeds_95(drift: float) -> None:
    row = _perf([drift + 0.01 * math.sin(1.7 * i) + 0.004 * math.cos(5.1 * i) for i in range(40)])
    assert row["sharpe_net_low95"] < row["sharpe_net"]
    assert (row["sharpe_net_low95"] > 0.0) == (row["psr_net_pct"] > 95.0)


def test_a_history_too_short_for_a_sharpe_has_no_bound() -> None:
    row = _perf([0.01, 0.02, 0.01])
    assert row["sharpe_net"] is None and row["sharpe_net_low95"] is None


def test_the_autopilot_reads_the_readiness_cap_not_the_evidence() -> None:
    evidence = return_evidence({"sharpe_net_low95": -1.73, "days_tracked": 24}, _readiness())
    assert _extract_readiness_meta({"readiness": _readiness(), "evidence": evidence}) == (0.35, "curated core", True)


def test_only_strategy_rows_carry_evidence(tmp_path: Path) -> None:
    payload = desk_payload.build_desk_analytics_payload(tmp_path)
    for row in payload["leaderboard"]:
        assert ("evidence" in row) == (not row["is_benchmark"] and row["id"] != "autopilot")
