"""Weight by evidence (``evidence_full_t``): the live fund and its shadow copy ``lab_live_evidence`` use it."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from hl_quant.autopilot.portfolios.allocators import VolTargetSharpePolicy, evidence_share
from hl_quant.autopilot.portfolios.spec import PortfolioConfigError, load_portfolio_specs, parse_portfolio, primary_policy
from tests.test_audit_dec25_fund import CEX, CLV, HOUR_MS, MICRO, SHOCK, STACK, T0, VR, Fund, _sleeve, healthy_reserve  # noqa: F401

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


def test_the_live_fund_uses_it_and_its_shadow_copy_differs_only_by_funding_shock() -> None:
    specs = {s.id: s for s in load_portfolio_specs(REPO_CONFIG)}
    live, lab = specs["autopilot"].policy, specs["lab_live_evidence"].policy
    assert isinstance(live, VolTargetSharpePolicy) and isinstance(lab, VolTargetSharpePolicy)
    assert live.epoch_fields()["evidence_full_t"] == lab.epoch_fields()["evidence_full_t"] == 2.0
    assert set(lab.selection.allowed) - set(live.selection.allowed) == {SHOCK}
    priors = tuple((k, w) for k, w in lab.prior_weights if k != SHOCK)
    assert live == replace(lab, name=live.name, selection=live.selection, prior_weights=priors)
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


# --------------------------------------------------------------------------- the live fund's tick

LIVE = primary_policy(REPO_CONFIG)
# What the fund held on 2026-12-28, the evening before the switch.
HELD = {CEX: 0.2116, MICRO: 0.0299, SHOCK: 0.0186, VR: 0.1042, CLV: 0.0508, STACK: 0.3989, RESERVE: 0.186}


def _hourly(excess_t: float, vol_pct: float, seed: int, days: int = 24) -> dict[str, Any]:
    """An hourly track whose complete UTC days have exactly this t-statistic over Tier-0."""
    x = np.random.default_rng(seed).normal(size=days)
    x = (x - x.mean()) / x.std(ddof=1)
    idle = TIER0_APR / 100.0 / 8760.0
    daily = DAY + vol_pct / 100.0 / np.sqrt(365.0) * (x + excess_t / np.sqrt(days))
    rets = [idle] * 16 + [float(r) / 24.0 for r in np.repeat(daily, 24)] + [idle] * 8  # T0 is 08:00 UTC
    n = len(rets)
    return {
        "returns": rets, "returns_dt_hours": [1.0] * n, "full_returns": rets, "full_returns_dt_hours": [1.0] * n,
        "full_returns_end_ms": [float(T0 - (n - 1 - i) * HOUR_MS) for i in range(n)],
    }  # fmt: skip


def _books(vr: float = 1.07, clv: float = 0.41) -> dict[str, dict[str, Any]]:
    """The live books with the t-statistics of that evening. XS still "expects" tens of percent a year."""
    reserve = {"active": True, "apr_pct": TIER0_APR, "yield_stack_healthy": True, "yield_stack_apr_pct": 11.4,
               "yield_stack_protocol_aprs": {"axis": 12.6, "tori": 11.1, "liminal": 10.3}}  # fmt: skip
    tracks = {CEX: (2.54, 1.3), MICRO: (-0.01, 0.034), SHOCK: (0.33, 28.4), VR: (vr, 24.1), CLV: (clv, 23.3)}
    out = {k: {**_sleeve(5, 5, 1), **_hourly(t, vol, i)} for i, (k, (t, vol)) in enumerate(tracks.items())}
    out[CEX]["apr_pct"] = 4.63
    return {RESERVE: reserve, **out}


def test_the_fund_sells_what_the_track_does_not_prove(tmp_path: Path) -> None:
    fund = Fund(tmp_path, HELD, policy=LIVE)
    for hour in range(4):
        st = fund.tick(hour, _books())
    held, wanted = st["actual_weights"], st["target_weights"]
    assert wanted[VR] < 0.085 and wanted[CLV] < 0.03
    for name in (VR, CLV):
        assert held[name] <= max(wanted[name] * 1.25, wanted[name] + 0.01) + 1e-3, name
    assert held[SHOCK] == 0.0 and held[MICRO] == 0.0
    # Nothing else is traded: the money waits in Tier-0 and the clock of planned rebalances stays where it was.
    assert held[CEX] == pytest.approx(HELD[CEX], abs=3e-3) and held[STACK] == pytest.approx(HELD[STACK], abs=3e-3)
    assert held[RESERVE] == pytest.approx(1.0 - sum(v for k, v in held.items() if k != RESERVE), abs=1e-3)
    assert set(fund.journal["reason"]) == {"evidence_weight"}
    assert set(fund.journal["trigger_reason"]) == {"paper_risk_budget"}
    assert fund.journal["cost_usd"].sum() < 15.0


def test_a_day_of_noise_in_the_evidence_trades_nothing(tmp_path: Path) -> None:
    held = {**HELD, SHOCK: 0.0, MICRO: 0.0, VR: 0.078, CLV: 0.022}
    held[RESERVE] = 1.0 - sum(v for k, v in held.items() if k != RESERVE)
    fund = Fund(tmp_path, held, policy=LIVE)
    for hour, shift in ((0, 0.0), (24, 0.15), (48, -0.15)):
        st = fund.tick(hour, _books(1.07 + shift, 0.41 + shift))
        assert st["risk_telemetry"]["rebalanced_this_tick"] is False, hour


def test_a_strategy_off_the_list_leaves_at_any_size(tmp_path: Path) -> None:
    held = {**HELD, SHOCK: 0.10, MICRO: 0.0, VR: 0.06, CLV: 0.02}  # above the size the tail sweep takes on its own
    held[RESERVE] = 1.0 - sum(v for k, v in held.items() if k != RESERVE)
    fund = Fund(tmp_path, held, policy=LIVE)
    for hour in range(2):
        st = fund.tick(hour, _books())
    assert st["actual_weights"][SHOCK] == 0.0
    assert "sleeve_removed" in set(fund.journal["reason"])
