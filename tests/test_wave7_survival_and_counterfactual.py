"""Wave 7 P1 tests: Funding Survival Model."""

from __future__ import annotations

from itertools import pairwise
import json
import math
from pathlib import Path

import numpy as np
import pytest

from hl_quant.hl_funding_survival import (
    HORIZONS_H,
    FundingSurvivalResult,
    compute_expected_lifetime_carry_ev,
    estimate_funding_survival_curve,
)
from hl_quant.hl_payback import compute_carry_net_roe_apr, evaluate_carry_survival_ev


# ---------------------------------------------------------------------------
# Part 1: Funding Survival & Expected Lifetime Net EV Model
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "history",
    [
        [],
        [25.0],
        [30.0, 28.0, 26.0, 24.0, 22.0],
        [35.0, 34.5, 35.5, 34.8, 35.2] * 30,
        [40.0, 20.0, -5.0, 35.0, 10.0, -2.0] * 25,
        [25.0, float("nan"), 20.0, float("inf"), -10.0, 15.0, 12.0],
    ],
)
def test_survival_curve_monotonicity_and_bounds(history: list[float]) -> None:
    res = estimate_funding_survival_curve(
        history,
        current_spread_apr_pct=25.0,
        exit_threshold_apr_pct=0.0,
        horizons_h=HORIZONS_H,
        prior_half_life_hours=24.0,
    )

    assert set(res.survival_by_horizon_h.keys()) == set(HORIZONS_H)
    assert 0.0 <= res.confidence_score <= 1.0
    assert res.expected_survival_hours >= 0.0
    assert res.effective_half_life_hours > 0.0

    probs = [res.survival_by_horizon_h[h] for h in HORIZONS_H]
    for p in probs:
        assert 0.0 <= p <= 1.0
    for earlier, later in pairwise(probs):
        assert earlier >= later - 1e-12

    # Continuous survival_at() must also remain monotonically non-increasing across sub-steps & tails
    probe_hours = [0.0, 0.5, 1.0, 2.5, 4.0, 8.0, 16.0, 24.0, 48.0, 72.0, 120.0, 240.0]
    probe_vals = [res.survival_at(h) for h in probe_hours]
    assert probe_vals[0] == pytest.approx(1.0)
    for a, b in pairwise(probe_vals):
        assert 0.0 <= b <= a + 1e-12

    # Serialization round-trip sanity
    payload = json.dumps(res.to_dict())
    assert "survival_by_horizon_h" in payload


def test_short_sample_empirical_bayes_shrinkage_to_prior() -> None:
    prior_hl = 24.0

    # Empty history must reproduce exact prior exponential survival with half-life == prior_half_life_hours
    empty_res = estimate_funding_survival_curve(
        [],
        current_spread_apr_pct=30.0,
        exit_threshold_apr_pct=0.0,
        prior_half_life_hours=prior_hl,
    )
    assert empty_res.confidence_score == pytest.approx(0.0)
    assert empty_res.effective_half_life_hours == pytest.approx(prior_hl, rel=1e-6)
    assert empty_res.survival_by_horizon_h[24.0] == pytest.approx(0.5, rel=1e-6)
    assert empty_res.survival_by_horizon_h[48.0] == pytest.approx(0.25, rel=1e-6)
    assert empty_res.survival_by_horizon_h[72.0] == pytest.approx(0.125, rel=1e-6)
    expected_exact_rmst = (prior_hl / math.log(2.0)) * (1.0 - 2.0 ** (-72.0 / prior_hl))
    assert empty_res.expected_survival_hours == pytest.approx(expected_exact_rmst, rel=1e-3)

    # Very short spiky sample (2 brief spikes) must shrink strongly toward prior rather than collapsing to 0
    short_spikes = [25.0, -5.0, 25.0, -5.0]
    short_res = estimate_funding_survival_curve(
        short_spikes,
        current_spread_apr_pct=25.0,
        exit_threshold_apr_pct=0.0,
        prior_half_life_hours=prior_hl,
    )
    assert 0.0 < short_res.confidence_score < 0.25
    # Shrunk toward prior: still retains meaningful survival at 4h/8h instead of collapsing to 0
    assert short_res.survival_by_horizon_h[1.0] > 0.55
    assert short_res.effective_half_life_hours > 8.0

    # Large spiky sample (40 repeated 1h spikes) must overcome the prior and sharply lower survival
    long_spikes = [25.0, -5.0] * 40
    long_res = estimate_funding_survival_curve(
        long_spikes,
        current_spread_apr_pct=25.0,
        exit_threshold_apr_pct=0.0,
        prior_half_life_hours=prior_hl,
    )
    assert long_res.confidence_score > short_res.confidence_score
    assert long_res.survival_by_horizon_h[1.0] < 0.20
    assert long_res.effective_half_life_hours < 2.0
    assert long_res.expected_survival_hours < short_res.expected_survival_hours


def test_persistent_positive_spread_vs_fast_spiky_episodes() -> None:
    # Persistent spread oscillating noisily around +35% APR for 180 hours must NOT be misclassified
    # as white-noise fast decay by naive demeaned AR(1).
    rng = np.random.default_rng(7)
    persistent_hist = 35.0 + rng.normal(0.0, 0.8, size=180)
    spiky_hist = [35.0, 20.0, -5.0, -3.0] * 45

    pers_res = estimate_funding_survival_curve(
        persistent_hist,
        current_spread_apr_pct=35.0,
        exit_threshold_apr_pct=0.0,
        prior_half_life_hours=24.0,
    )
    spiky_res = estimate_funding_survival_curve(
        spiky_hist,
        current_spread_apr_pct=35.0,
        exit_threshold_apr_pct=0.0,
        prior_half_life_hours=24.0,
    )

    assert pers_res.survival_by_horizon_h[24.0] > 0.70
    assert pers_res.effective_half_life_hours > 40.0
    assert spiky_res.survival_by_horizon_h[24.0] < 0.05
    assert spiky_res.effective_half_life_hours < 4.0
    assert pers_res.expected_survival_hours > 5.0 * spiky_res.expected_survival_hours


def test_below_exit_threshold_returns_zero_survival_and_rejects_entry() -> None:
    surv = estimate_funding_survival_curve(
        [30.0] * 50,
        current_spread_apr_pct=0.0,
        exit_threshold_apr_pct=0.0,
    )
    assert surv.is_above_exit_threshold is False
    assert all(p == 0.0 for p in surv.survival_by_horizon_h.values())
    assert surv.expected_survival_hours == 0.0
    assert surv.effective_half_life_hours == 0.0

    ev = compute_expected_lifetime_carry_ev(
        current_spread_apr_pct=0.0,
        survival=surv,
        rt_fee_bps=8.0,
        est_slippage_bps=2.0,
    )
    assert ev.expected_gross_carry_bps == 0.0
    assert ev.expected_net_ev_bps == pytest.approx(-10.0)
    assert ev.prob_exceeds_breakeven == 0.0
    assert math.isinf(ev.breakeven_survival_hours)
    assert ev.should_enter is False
    assert ev.to_dict()["breakeven_survival_hours"] is None


def test_barrier_proximity_and_exit_threshold_monotonicity() -> None:
    rng = np.random.default_rng(19)
    hist = 20.0 + rng.normal(0.0, 8.0, size=120)

    near_barrier = estimate_funding_survival_curve(
        hist,
        current_spread_apr_pct=1.0,
        exit_threshold_apr_pct=0.0,
    )
    deep_cushion = estimate_funding_survival_curve(
        hist,
        current_spread_apr_pct=35.0,
        exit_threshold_apr_pct=0.0,
    )
    higher_exit = estimate_funding_survival_curve(
        hist,
        current_spread_apr_pct=35.0,
        exit_threshold_apr_pct=15.0,
    )

    assert deep_cushion.survival_by_horizon_h[1.0] > near_barrier.survival_by_horizon_h[1.0]
    assert deep_cushion.expected_survival_hours > near_barrier.expected_survival_hours
    assert deep_cushion.survival_by_horizon_h[24.0] >= higher_exit.survival_by_horizon_h[24.0]


def test_expected_lifetime_ev_entry_and_rejection_gates() -> None:
    persistent_hist = [60.0] * 120
    surv_strong = estimate_funding_survival_curve(
        persistent_hist,
        current_spread_apr_pct=60.0,
        exit_threshold_apr_pct=0.0,
        prior_half_life_hours=24.0,
    )

    # Strong persistent carry easily clears friction + opportunity cost
    ev_good = compute_expected_lifetime_carry_ev(
        current_spread_apr_pct=60.0,
        survival=surv_strong,
        rt_fee_bps=7.0,
        est_slippage_bps=3.0,
        expected_basis_decay_bps=1.0,
        reserve_opportunity_apr_pct=6.5,
        capital_lock_mult=1.0,
        min_breakeven_survival_prob=0.5,
    )
    assert ev_good.expected_gross_carry_bps > 25.0
    assert ev_good.expected_net_ev_bps > 10.0
    assert ev_good.expected_annualized_net_roe_pct > 0.0
    assert ev_good.breakeven_survival_hours < 20.0
    assert ev_good.prob_exceeds_breakeven > 0.70
    assert ev_good.should_enter is True

    # Negative-EV rejection: low spread cannot overcome friction + reserve opportunity cost
    ev_bad = compute_expected_lifetime_carry_ev(
        current_spread_apr_pct=12.0,
        survival=surv_strong,
        rt_fee_bps=10.0,
        est_slippage_bps=6.0,
        expected_basis_decay_bps=3.0,
        reserve_opportunity_apr_pct=6.5,
        capital_lock_mult=1.0,
    )
    assert ev_bad.expected_net_ev_bps < 0.0
    assert ev_bad.expected_annualized_net_roe_pct < 0.0
    assert ev_bad.should_enter is False

    # Probability-of-breakeven rejection even if expected_net_ev_bps > 0:
    # Construct survival curve where breakeven_h ~ 24h has S(24h)=0.40, while min_breakeven_survival_prob=0.60
    custom_surv = FundingSurvivalResult(
        current_spread_apr_pct=80.0,
        exit_threshold_apr_pct=0.0,
        survival_by_horizon_h={1.0: 0.92, 4.0: 0.78, 8.0: 0.65, 24.0: 0.42, 48.0: 0.35, 72.0: 0.30},
        expected_survival_hours=34.0,
        effective_half_life_hours=18.0,
        confidence_score=0.8,
    )
    ev_prob_gate = compute_expected_lifetime_carry_ev(
        current_spread_apr_pct=80.0,
        survival=custom_surv,
        rt_fee_bps=12.0,
        est_slippage_bps=8.0,
        reserve_opportunity_apr_pct=6.5,
        min_breakeven_survival_prob=0.60,
    )
    assert ev_prob_gate.expected_net_ev_bps > 0.0
    assert ev_prob_gate.prob_exceeds_breakeven < 0.60
    assert ev_prob_gate.should_enter is False


def test_capital_lock_mult_and_mean_reversion_decay_economics() -> None:
    surv = estimate_funding_survival_curve(
        [],
        current_spread_apr_pct=20.0,
        exit_threshold_apr_pct=0.0,
        prior_half_life_hours=36.0,
    )

    ev_1x = compute_expected_lifetime_carry_ev(
        current_spread_apr_pct=20.0,
        survival=surv,
        rt_fee_bps=6.0,
        est_slippage_bps=2.0,
        reserve_opportunity_apr_pct=8.0,
        capital_lock_mult=1.0,
    )
    ev_2x = compute_expected_lifetime_carry_ev(
        current_spread_apr_pct=20.0,
        survival=surv,
        rt_fee_bps=6.0,
        est_slippage_bps=2.0,
        reserve_opportunity_apr_pct=8.0,
        capital_lock_mult=2.0,
    )
    ev_3x = compute_expected_lifetime_carry_ev(
        current_spread_apr_pct=20.0,
        survival=surv,
        rt_fee_bps=6.0,
        est_slippage_bps=2.0,
        reserve_opportunity_apr_pct=8.0,
        capital_lock_mult=3.0,
    )

    # Opportunity cost scales linearly with capital_lock_mult
    assert ev_2x.expected_opportunity_cost_bps == pytest.approx(2.0 * ev_1x.expected_opportunity_cost_bps, rel=1e-6)
    assert ev_2x.expected_net_ev_bps < ev_1x.expected_net_ev_bps
    assert ev_2x.breakeven_survival_hours > ev_1x.breakeven_survival_hours
    # At 3x lock * 8% reserve = 24% > 20% spread -> never breaks even
    assert math.isinf(ev_3x.breakeven_survival_hours)
    assert ev_3x.prob_exceeds_breakeven == 0.0
    assert ev_3x.should_enter is False

    # Mean-reversion decay strictly lowers expected gross carry and extends breakeven
    ev_flat = compute_expected_lifetime_carry_ev(
        current_spread_apr_pct=50.0,
        survival=surv,
        rt_fee_bps=8.0,
        est_slippage_bps=2.0,
        reserve_opportunity_apr_pct=6.5,
        mean_reversion_decay_rate=0.0,
    )
    ev_decay = compute_expected_lifetime_carry_ev(
        current_spread_apr_pct=50.0,
        survival=surv,
        rt_fee_bps=8.0,
        est_slippage_bps=2.0,
        reserve_opportunity_apr_pct=6.5,
        mean_reversion_decay_rate=0.08,
    )
    ev_fast_decay = compute_expected_lifetime_carry_ev(
        current_spread_apr_pct=50.0,
        survival=surv,
        rt_fee_bps=8.0,
        est_slippage_bps=2.0,
        reserve_opportunity_apr_pct=6.5,
        mean_reversion_decay_rate=0.5,
    )
    assert ev_decay.expected_gross_carry_bps < ev_flat.expected_gross_carry_bps
    assert ev_decay.expected_net_ev_bps < ev_flat.expected_net_ev_bps
    assert ev_decay.breakeven_survival_hours > ev_flat.breakeven_survival_hours
    # Under extreme decay (0.5/h), max cumulative carry < 10 bps friction -> infinite breakeven
    assert math.isinf(ev_fast_decay.breakeven_survival_hours)
    assert ev_fast_decay.should_enter is False


def test_hl_payback_wrapper_and_backward_compatibility(tmp_path: Path) -> None:
    # Existing hl_payback.compute_carry_net_roe_apr remains completely untouched
    roe = compute_carry_net_roe_apr(
        spread_apr_pct=30.0,
        leg_notional_usd=10_000.0,
        total_locked_capital_usd=10_000.0,
        rt_cost_bps=10.0,
        amort_days=14.0,
    )
    assert roe == pytest.approx(30.0 - (10.0 / 100.0) * (365.0 / 14.0), rel=1e-6)

    # New opt-in wrapper evaluate_carry_survival_ev resolves live Tier-0 reserve APR when None
    evm_dir = tmp_path / "hl_hyperevm_defi"
    evm_dir.mkdir(parents=True, exist_ok=True)
    (evm_dir / "snapshot.json").write_text(
        json.dumps({"tier0_lending_apr_pct": 9.25}),
        encoding="utf-8",
    )
    wrapped = evaluate_carry_survival_ev(
        [55.0] * 72,
        current_spread_apr_pct=55.0,
        rt_fee_bps=7.0,
        est_slippage_bps=2.0,
        reserve_opportunity_apr_pct=None,
        data_root=tmp_path,
    )
    assert wrapped.reserve_opportunity_apr_pct == pytest.approx(9.25)
    assert wrapped.should_enter is True
    assert wrapped.survival.expected_survival_hours > 40.0
