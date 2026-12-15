"""Forward-trial profile D: active capital only on live evidence of excess over Tier-0."""

from __future__ import annotations

import numpy as np
import pytest

from hl_quant.autopilot.evidence_allocation import EvidencePolicy, evidence_target_weights, sleeve_evidence

TIER0 = 7.25


def _sleeve(daily_excess_mean: float, daily_sd: float, days: int, seed: int) -> dict:
    """Hourly ticks whose daily sums have the given excess over Tier-0 and dispersion."""
    rng = np.random.default_rng(seed)
    tier0_daily = TIER0 / 100.0 / 365.0
    rets: list[float] = []
    for _ in range(days):
        day = tier0_daily + daily_excess_mean + rng.normal(0.0, daily_sd)
        rets.extend([day / 24.0] * 24)
    return {"active": True, "full_returns": rets, "full_returns_dt_hours": [1.0] * len(rets)}


def test_sleeve_evidence_measures_excess_over_tier0_on_the_whole_track():
    ev = sleeve_evidence(_sleeve(0.01, 0.01, 16, seed=1), tier0_apr_pct=TIER0)
    assert ev["days"] == pytest.approx(16.0)
    assert ev["n_days"] == 16
    assert ev["t_stat"] > 2.0
    assert ev["excess_apr_pct"] == pytest.approx(365.0, rel=0.35)
    flat = sleeve_evidence(_sleeve(0.0, 1e-6, 16, seed=2), tier0_apr_pct=TIER0)
    assert abs(flat["excess_apr_pct"]) < 0.5


def test_evidence_rule_funds_proven_sleeves_and_starves_losers():
    base = {
        "hyperevm_yield_stack": 0.50,
        "crisis_cta": 0.05,
        "tier0_lending_reserve": 0.18,
        "hip3_paper": 0.10,
        "xs_funding_shock_paper": 0.04,
        "xs_funding_vr_paper": 0.05,
        "stat_arb_paper": 0.06,
        "boros_paper": 0.02,
    }
    sleeves = {
        "xs_funding_shock_paper": _sleeve(0.012, 0.006, 12, seed=3),  # proven
        "xs_funding_vr_paper": _sleeve(0.004, 0.012, 12, seed=4),  # inconclusive
        "hip3_paper": _sleeve(-0.0001, 0.0002, 18, seed=5),  # below Tier-0, clear
        "stat_arb_paper": _sleeve(-0.006, 0.004, 12, seed=6),  # losing
        "boros_paper": _sleeve(0.02, 0.001, 4, seed=7),  # too young: incubation, whatever its record
    }
    weights, telemetry = evidence_target_weights(sleeves, base, policy=EvidencePolicy(), tier0_apr_pct=TIER0)
    decisions = {k: v["decision"] for k, v in telemetry["sleeves"].items()}
    assert decisions == {
        "boros_paper": "incubating",
        "hip3_paper": "losing",
        "stat_arb_paper": "losing",
        "xs_funding_shock_paper": "proven",
        "xs_funding_vr_paper": "inconclusive",
    }
    assert weights["xs_funding_shock_paper"] == pytest.approx(0.10)  # 25% budget, 10% per-sleeve cap
    assert weights["xs_funding_vr_paper"] == pytest.approx(0.01)
    assert weights["boros_paper"] == pytest.approx(0.01)
    assert weights["hip3_paper"] == 0.0 and weights["stat_arb_paper"] == 0.0
    # The passive core and the hedge keep the base model weights; the rest is Tier-0.
    assert weights["hyperevm_yield_stack"] == pytest.approx(0.50)
    assert weights["crisis_cta"] == pytest.approx(0.05)
    assert sum(weights.values()) == pytest.approx(1.0)
    assert weights["tier0_lending_reserve"] == pytest.approx(1.0 - 0.50 - 0.05 - 0.10 - 0.01 - 0.01)


def test_active_budget_is_shared_by_t_stat_and_incubation_is_capped():
    policy = EvidencePolicy(active_budget=0.12, max_sleeve_weight=0.10, max_incubation_total=0.02)
    base = {"tier0_lending_reserve": 0.9, **{f"young_{i}": 0.01 for i in range(4)}, "a": 0.03, "b": 0.03}
    sleeves = {f"young_{i}": _sleeve(0.0, 0.01, 3, seed=10 + i) for i in range(4)}
    sleeves["a"] = _sleeve(0.012, 0.004, 14, seed=20)
    sleeves["b"] = _sleeve(0.006, 0.004, 14, seed=21)
    weights, telemetry = evidence_target_weights(sleeves, base, policy=policy, tier0_apr_pct=TIER0)
    t_a = telemetry["sleeves"]["a"]["t_stat"]
    t_b = telemetry["sleeves"]["b"]["t_stat"]
    assert t_a > t_b > 2.0
    assert weights["a"] + weights["b"] == pytest.approx(0.12)
    assert weights["a"] <= 0.10 + 1e-12
    assert all(weights[f"young_{i}"] == pytest.approx(0.005) for i in range(4))
    assert sum(weights.values()) == pytest.approx(1.0)


def test_sleeves_not_admitted_by_the_base_model_stay_at_zero():
    # Sandbox / quarantine / graduation gates live in the base model: weight 0 there means not admitted.
    sleeves = {"metamodel_paper": _sleeve(0.02, 0.002, 20, seed=40), "young": _sleeve(0.0, 0.01, 3, seed=41)}
    base = {"metamodel_paper": 0.0, "young": 0.0, "tier0_lending_reserve": 1.0}
    weights, telemetry = evidence_target_weights(sleeves, base, policy=EvidencePolicy(), tier0_apr_pct=TIER0)
    assert weights["metamodel_paper"] == 0.0 and weights["young"] == 0.0
    assert telemetry["sleeves"] == {}
    assert weights["tier0_lending_reserve"] == pytest.approx(1.0)


def test_inactive_sleeves_get_nothing():
    weights, telemetry = evidence_target_weights(
        {"x": {"active": False}}, {"x": 0.2, "tier0_lending_reserve": 0.8}, policy=EvidencePolicy(), tier0_apr_pct=TIER0
    )
    assert weights["x"] == 0.0
    assert weights["tier0_lending_reserve"] == pytest.approx(1.0)
    assert telemetry["sleeves"] == {}


def test_zero_variance_record_keeps_its_direction():
    hours = 24 * 12
    idle = {"active": True, "full_returns": [0.0] * hours, "full_returns_dt_hours": [1.0] * hours}
    ev = sleeve_evidence(idle, tier0_apr_pct=TIER0)  # earns nothing while Tier-0 pays 7.25%
    assert ev["t_stat"] < -2.0
    steady = TIER0 / 100.0 / 365.0 / 24.0 + 0.0005 / 24.0
    rich = {"active": True, "full_returns": [steady] * hours, "full_returns_dt_hours": [1.0] * hours}
    assert sleeve_evidence(rich, tier0_apr_pct=TIER0)["t_stat"] > 2.0
    base = {"idle": 0.02, "rich": 0.02, "tier0_lending_reserve": 0.96}
    _, telemetry = evidence_target_weights({"idle": idle, "rich": rich}, base, policy=EvidencePolicy(), tier0_apr_pct=TIER0)
    assert telemetry["sleeves"]["idle"]["decision"] == "losing"
    assert telemetry["sleeves"]["rich"]["decision"] == "proven"


def test_unfinished_day_does_not_move_the_statistic():
    sleeve = _sleeve(0.004, 0.003, 12, seed=50)
    before = sleeve_evidence(sleeve, tier0_apr_pct=TIER0)
    one_more_hour = {
        "active": True,
        "full_returns": [*sleeve["full_returns"], (TIER0 / 100.0 / 365.0 + 0.004) / 24.0],
        "full_returns_dt_hours": [*sleeve["full_returns_dt_hours"], 1.0],
    }
    after = sleeve_evidence(one_more_hour, tier0_apr_pct=TIER0)
    assert after["n_days"] == before["n_days"] == 12
    assert after["t_stat"] == before["t_stat"]
    assert after["days"] == pytest.approx(before["days"] + 1 / 24, abs=0.01)


def test_profile_d_targets_respect_shared_hard_sleeve_caps(tmp_path):
    from hl_quant.autopilot.config import AutopilotConfig
    from hl_quant.autopilot.tick import run_autopilot_tick

    proven = _sleeve(0.01, 0.003, 14, seed=60)
    sleeves = {
        "hip3_paper": {
            **proven,
            "returns": proven["full_returns"],
            "returns_dt_hours": proven["full_returns_dt_hours"],
            "equity_usd": 50_000.0,
            "starting_capital_usd": 50_000.0,
            "positions_count": 2,
            "deployed_frac": 0.3,
            "apr_pct": 25.0,
        },
        "tier0_lending_reserve": {"active": True, "apr_pct": TIER0},
    }
    market = {"closes": {"BTC": [100.0] * 75}, "mids": {"BTC": 100.0}, "funding": {}}
    state = run_autopilot_tick(
        data_root=tmp_path,
        cfg=AutopilotConfig(max_hip3_weight=0.02),
        now_ms=1_797_000_000_000,
        market_snapshot=market,
        sleeve_snapshot=sleeves,
        risk_policy=EvidencePolicy(),
    )["state"]
    decision = state["risk_telemetry"]["evidence_allocation"]["sleeves"]["hip3_paper"]
    assert decision["decision"] == "proven" and decision["weight"] == pytest.approx(0.10)
    assert state["target_weights"]["hip3_paper"] <= 0.02 + 1e-9


def test_ticks_crossing_midnight_are_split_so_days_match_one_day_of_tier0():
    # 1.001h ticks never align with midnight; a sleeve earning exactly Tier-0 has no evidence either way.
    dt = 1.001
    per_tick = TIER0 / 100.0 / 365.0 / 24.0 * dt
    sleeve = {"active": True, "full_returns": [per_tick] * 288, "full_returns_dt_hours": [dt] * 288}
    ev = sleeve_evidence(sleeve, tier0_apr_pct=TIER0)
    assert ev["n_days"] == 12
    assert abs(ev["excess_apr_pct"]) < 0.01  # hourly compounding of a Tier-0 accrual: ~0.001% APR
    assert abs(ev["t_stat"]) < 2.0
    base = {"s": 0.02, "tier0_lending_reserve": 0.98}
    _, telemetry = evidence_target_weights({"s": sleeve}, base, policy=EvidencePolicy(), tier0_apr_pct=TIER0)
    assert telemetry["sleeves"]["s"]["decision"] == "inconclusive"


def test_active_part_shrinks_to_keep_the_tier0_liquidity_floor():
    base = {
        "hyperevm_yield_stack": 0.50,
        "hlp_savings_reserve": 0.09,
        "crisis_cta": 0.05,
        "tier0_lending_reserve": 0.20,
        "a": 0.05,
        "b": 0.05,
        "c": 0.06,
    }
    sleeves = {k: _sleeve(0.01, 0.003, 14, seed=70 + i) for i, k in enumerate("abc")}
    weights, telemetry = evidence_target_weights(
        sleeves, base, policy=EvidencePolicy(), tier0_apr_pct=TIER0, min_tier0_weight=0.20
    )
    assert {v["decision"] for v in telemetry["sleeves"].values()} == {"proven"}
    assert weights["tier0_lending_reserve"] == pytest.approx(0.20)
    assert sum(weights[k] for k in "abc") == pytest.approx(0.16)  # 25% budget squeezed into 1 - 0.64 - 0.20
    assert telemetry["active_scale"] == pytest.approx(0.16 / 0.25)
    assert weights["hyperevm_yield_stack"] == pytest.approx(0.50)
    assert sum(weights.values()) == pytest.approx(1.0)


def test_tick_returns_compound_so_volatility_is_not_credited_as_return():
    # Alternating +0.5% / -0.5%/1.005 leaves equity unchanged: no excess, and below Tier-0.
    hours = 24 * 12
    rets = [0.005 if i % 2 == 0 else -0.005 / 1.005 for i in range(hours)]
    flat = {"active": True, "full_returns": rets, "full_returns_dt_hours": [1.0] * hours}
    ev = sleeve_evidence(flat, tier0_apr_pct=TIER0)
    assert ev["excess_apr_pct"] == pytest.approx(-TIER0, abs=0.05)
    base = {"flat": 0.02, "tier0_lending_reserve": 0.98}
    _, telemetry = evidence_target_weights({"flat": flat}, base, policy=EvidencePolicy(), tier0_apr_pct=TIER0)
    assert telemetry["sleeves"]["flat"]["decision"] == "losing"
