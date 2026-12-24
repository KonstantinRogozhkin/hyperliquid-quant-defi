"""Weight by evidence (``evidence_full_t``): off for the live fund, on for its shadow copy ``lab_live_evidence``."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from hl_quant.autopilot.portfolios.allocators import VolTargetSharpePolicy, evidence_share
from hl_quant.autopilot.portfolios.spec import PortfolioConfigError, load_portfolio_specs, parse_portfolio

REPO_CONFIG = Path(__file__).resolve().parents[1] / "config"
RESERVE = "tier0_lending_reserve"
TIER0_APR = 7.3  # 2 bps a day
DAY = TIER0_APR / 100.0 / 365.0


def _track(excess_t: float, *, daily_vol: float, days: int = 16) -> dict[str, Any]:
    """A sleeve whose daily excess over Tier-0 has exactly this t-statistic."""
    wave = np.array([1.0, -1.0] * (days // 2))
    wave = wave / np.std(wave, ddof=1) * daily_vol
    returns = wave + DAY + excess_t * daily_vol / np.sqrt(days)
    return {"active": True, "full_returns": returns.tolist(), "full_returns_dt_hours": [24] * days}


def _allocate(policy: VolTargetSharpePolicy, sleeves: dict[str, dict[str, Any]]) -> tuple[dict[str, float], dict[str, Any]]:
    base = {**dict.fromkeys(sleeves, 0.0), RESERVE: 0.0}
    return policy.allocate(sleeves, base, tier0_apr_pct=TIER0_APR, min_tier0_weight=0.05)


POLICY = VolTargetSharpePolicy(
    name="t", active_budget=0.5, max_sleeve_weight=0.5, target_ann_vol_pct=50.0, vol_floor_pct=8.0, reserve_floor=0.05
)
SLEEVES = {
    "cex_dex_paper": _track(2.5, daily_vol=0.004),
    "xs_funding_vr_paper": _track(1.0, daily_vol=0.012),
    "xs_clv_pressure_paper": _track(-0.5, daily_vol=0.012),
}


def test_mean_shrink_days_never_changes_the_weights() -> None:
    """The defect behind this option: the common factor cancels when the scores are normalized."""
    weights = [_allocate(replace(POLICY, mean_shrink_days=d), SLEEVES)[0] for d in (0.0, 21.0, 10_000.0)]
    for other in weights[1:]:
        assert other == pytest.approx(weights[0])
    # A book that lost to Tier-0 still gets weight from the inverse-volatility half.
    assert weights[0]["xs_clv_pressure_paper"] > 0.05


def test_weight_falls_with_the_t_statistic_and_the_rest_stays_in_tier0() -> None:
    plain, plain_rec = _allocate(POLICY, SLEEVES)
    scaled, rec = _allocate(replace(POLICY, evidence_full_t=2.0), SLEEVES)

    assert "evidence" not in plain_rec
    assert rec["evidence"]["excess_t"] == pytest.approx(
        {"cex_dex_paper": 2.5, "xs_funding_vr_paper": 1.0, "xs_clv_pressure_paper": -0.5}, abs=1e-3
    )
    assert scaled["cex_dex_paper"] == pytest.approx(plain["cex_dex_paper"])
    assert scaled["xs_funding_vr_paper"] == pytest.approx(plain["xs_funding_vr_paper"] / 2)
    assert scaled["xs_clv_pressure_paper"] == 0.0
    assert sum(scaled.values()) == pytest.approx(1.0)
    freed = sum(plain[k] - scaled[k] for k in SLEEVES)
    assert scaled[RESERVE] == pytest.approx(plain[RESERVE] + freed)


def test_a_track_that_only_earns_idle_interest_proves_nothing() -> None:
    """Rounding-size excess over an almost flat track must not turn into a huge t-statistic."""
    idle = _track(0.0, daily_vol=1e-7)
    idle["full_returns"] = [r + 1e-6 for r in idle["full_returns"]]
    weights, rec = _allocate(replace(POLICY, evidence_full_t=2.0), {**SLEEVES, "micro_alpha_paper": idle})
    assert rec["evidence"]["excess_t"]["micro_alpha_paper"] < 0.05
    assert weights["micro_alpha_paper"] < 0.01


@pytest.mark.parametrize(("t_stat", "share"), [(-3.0, 0.0), (0.0, 0.0), (0.5, 0.25), (2.0, 1.0), (9.0, 1.0)])
def test_evidence_share_is_linear_between_zero_and_full_t(t_stat: float, share: float) -> None:
    assert evidence_share(t_stat, 2.0) == pytest.approx(share)


def test_the_live_fund_does_not_use_it_and_its_shadow_copy_differs_only_by_it() -> None:
    specs = {s.id: s for s in load_portfolio_specs(REPO_CONFIG)}
    live, lab = specs["autopilot"].policy, specs["lab_live_evidence"].policy
    assert isinstance(live, VolTargetSharpePolicy) and isinstance(lab, VolTargetSharpePolicy)
    assert live.evidence_full_t == 0.0 and "evidence_full_t" not in live.epoch_fields()
    assert lab.epoch_fields()["evidence_full_t"] == 2.0
    assert lab == replace(live, name="lab_live_evidence", evidence_full_t=2.0)
    assert specs["lab_live_evidence"].runner == "virtual" and specs["lab_live_evidence"].enabled


@pytest.mark.parametrize("bad", [-1, 11, True, "2", float("nan")])
def test_evidence_full_t_is_validated(bad: Any) -> None:
    doc = {
        "id": "bad_evidence",
        "allocator": {"type": "vol_target_sharpe", "params": {"evidence_full_t": bad}},
        "selection": {"allowed": ["cex_dex_paper"]},
    }
    with pytest.raises(PortfolioConfigError, match="evidence_full_t"):
        parse_portfolio(doc, "test")
