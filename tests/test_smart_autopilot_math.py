"""Unit tests for the 4 pure Smart Autopilot portfolio math modules.

Covers:
1. ``hl_quant.portfolio.regimes``: 4-regime soft classification, exact probability
   normalization, monotonicity across stress/funding axes, temperature scaling,
   regime-blended covariance PSD guarantee + correlation inflation, and alpha blending.
2. ``hl_quant.portfolio.bayes_cusum``: Empirical Bayes small-sample vs large-sample
   Sharpe shrinkage, confidence bounds, and Page CUSUM healthy -> warn -> quarantine
   progression with continuous cliff-free budget scaling.
3. ``hl_quant.portfolio.capacity_shortfall``: concave square-root marginal capacity
   (exact 1.5x marginal-to-average impact ratio), non-sign-flipping shortfall haircut,
   RoSM 2x isolated-margin hurdle penalty, and dynamic idle-floor release.
4. ``hl_quant.portfolio.counterfactual_calibrator``: No-Trade / 1/N / Tier-0+HLP
   benchmarking and bounded auto-gamma / rebalance deadband calibration.
"""

from __future__ import annotations

from itertools import pairwise
import math

import numpy as np
import pytest

from hl_quant.portfolio import (
    REGIME_NAMES,
    SLEEVE_FAMILIES,
    CapacityShortfallConfig,
    CounterfactualCalibratorConfig,
    CusumDecayConfig,
    EmpiricalBayesConfig,
    RegimeFeatures,
    apply_shortfall_haircut_bps,
    blend_regime_alpha,
    blend_regime_covariance,
    classify_market_regime,
    compute_dynamic_idle_floor_release,
    compute_empirical_bayes_sharpe,
    compute_marginal_capacity_apr_pct,
    compute_rosm_hurdle_adjusted_alpha_bps,
    evaluate_counterfactual_calibration,
    evaluate_cusum_alpha_decay,
)


# --------------------------------------------------------------------------- 1. Regimes


class TestRegimes:
    @pytest.mark.parametrize(
        ("features", "expected_dominant"),
        [
            (
                RegimeFeatures(
                    btc_dvol=50.0,
                    median_funding_apr_pct=16.0,
                    funding_dispersion_apr_pct=15.0,
                    cross_sectional_vol_pct=42.0,
                    liquidation_impulse_z=0.0,
                ),
                "calm_positive_carry",
            ),
            (
                RegimeFeatures(
                    btc_dvol=58.0,
                    median_funding_apr_pct=-22.0,
                    funding_dispersion_apr_pct=20.0,
                    cross_sectional_vol_pct=50.0,
                    liquidation_impulse_z=0.6,
                ),
                "negative_funding_squeeze",
            ),
            (
                RegimeFeatures(
                    btc_dvol=95.0,
                    median_funding_apr_pct=-10.0,
                    funding_dispersion_apr_pct=25.0,
                    cross_sectional_vol_pct=85.0,
                    liquidation_impulse_z=3.0,
                ),
                "vol_shock_deleveraging",
            ),
            (
                RegimeFeatures(
                    btc_dvol=30.0,
                    median_funding_apr_pct=1.0,
                    funding_dispersion_apr_pct=4.0,
                    cross_sectional_vol_pct=22.0,
                    liquidation_impulse_z=0.0,
                ),
                "low_vol_chop",
            ),
        ],
    )
    def test_canonical_regimes_and_probability_normalization(
        self,
        features: RegimeFeatures,
        expected_dominant: str,
    ) -> None:
        posterior = classify_market_regime(features)
        assert tuple(posterior.probabilities.keys()) == REGIME_NAMES
        assert posterior.dominant_regime == expected_dominant
        assert math.isclose(sum(posterior.probabilities.values()), 1.0, abs_tol=1e-12)
        for p in posterior.probabilities.values():
            assert math.isfinite(p)
            assert 0.0 <= p <= 1.0
        assert 1.0 <= posterior.cov_stress_multiplier <= 2.2 + 1e-12
        assert tuple(posterior.sleeve_alpha_multipliers.keys()) == SLEEVE_FAMILIES
        payload = posterior.to_dict()
        assert payload["dominant_regime"] == expected_dominant
        assert math.isclose(sum(payload["probabilities"].values()), 1.0, abs_tol=1e-12)

    def test_vol_shock_shrinks_carry_xs_and_boosts_defensive_families(self) -> None:
        calm = classify_market_regime(
            RegimeFeatures(
                btc_dvol=48.0,
                median_funding_apr_pct=18.0,
                funding_dispersion_apr_pct=16.0,
                cross_sectional_vol_pct=40.0,
                liquidation_impulse_z=0.0,
            )
        )
        shock = classify_market_regime(
            RegimeFeatures(
                btc_dvol=105.0,
                median_funding_apr_pct=-12.0,
                funding_dispersion_apr_pct=28.0,
                cross_sectional_vol_pct=92.0,
                liquidation_impulse_z=3.5,
            )
        )
        assert shock.cov_stress_multiplier > calm.cov_stress_multiplier
        assert shock.cov_stress_multiplier > 2.0
        assert calm.cov_stress_multiplier < 1.15

        assert shock.sleeve_alpha_multipliers["carry"] < calm.sleeve_alpha_multipliers["carry"]
        assert shock.sleeve_alpha_multipliers["xs"] < calm.sleeve_alpha_multipliers["xs"]
        assert shock.sleeve_alpha_multipliers["mm"] > calm.sleeve_alpha_multipliers["mm"]
        assert shock.sleeve_alpha_multipliers["crisis_cta"] > calm.sleeve_alpha_multipliers["crisis_cta"]
        assert shock.sleeve_alpha_multipliers["yield_reserve"] > calm.sleeve_alpha_multipliers["yield_reserve"]

    def test_negative_funding_squeeze_shrinks_carry_while_xs_and_cta_hold_up(self) -> None:
        squeeze = classify_market_regime(
            RegimeFeatures(
                btc_dvol=56.0,
                median_funding_apr_pct=-30.0,
                funding_dispersion_apr_pct=22.0,
                cross_sectional_vol_pct=48.0,
                liquidation_impulse_z=0.5,
            )
        )
        assert squeeze.dominant_regime == "negative_funding_squeeze"
        assert squeeze.sleeve_alpha_multipliers["carry"] < 0.60
        assert squeeze.sleeve_alpha_multipliers["xs"] > 0.85
        assert squeeze.sleeve_alpha_multipliers["crisis_cta"] > 1.10

    def test_temperature_sharpens_and_softens_posterior(self) -> None:
        feats = RegimeFeatures(btc_dvol=52.0, median_funding_apr_pct=12.0)
        sharp = classify_market_regime(feats, temperature=0.4)
        flat = classify_market_regime(feats, temperature=3.0)
        assert sharp.probabilities[sharp.dominant_regime] > flat.probabilities[flat.dominant_regime]

    def test_blend_regime_covariance_is_symmetric_psd_and_inflates_in_stress(self) -> None:
        base_cov = np.array(
            [
                [0.04, 0.01, -0.005],
                [0.01, 0.09, 0.006],
                [-0.005, 0.006, 0.0225],
            ],
            dtype=float,
        )
        calm = classify_market_regime(
            RegimeFeatures(btc_dvol=48.0, median_funding_apr_pct=18.0, funding_dispersion_apr_pct=16.0)
        )
        shock = classify_market_regime(
            RegimeFeatures(
                btc_dvol=100.0,
                median_funding_apr_pct=-10.0,
                cross_sectional_vol_pct=90.0,
                liquidation_impulse_z=3.5,
            )
        )
        cov_calm = blend_regime_covariance(base_cov, calm)
        cov_shock = blend_regime_covariance(base_cov, shock)

        for mat in (cov_calm, cov_shock):
            assert mat.shape == (3, 3)
            assert np.allclose(mat, mat.T, atol=1e-12)
            eigvals = np.linalg.eigvalsh(mat)
            assert float(np.min(eigvals)) >= -1e-12

        # Diagonal variances and trace increase strictly under vol shock.
        assert np.all(np.diag(cov_shock) > np.diag(cov_calm))
        # Off-diagonal correlations move upward toward 1 in vol shock.
        corr_calm = cov_calm / np.outer(np.sqrt(np.diag(cov_calm)), np.sqrt(np.diag(cov_calm)))
        corr_shock = cov_shock / np.outer(np.sqrt(np.diag(cov_shock)), np.sqrt(np.diag(cov_shock)))
        assert corr_shock[0, 2] > corr_calm[0, 2]
        assert corr_shock[0, 1] > corr_calm[0, 1]

        # Non-PSD input is repaired cleanly to PSD.
        bad_cov = np.array([[1.0, 1.5], [1.5, 1.0]], dtype=float)
        repaired = blend_regime_covariance(bad_cov, calm)
        assert float(np.min(np.linalg.eigvalsh(repaired))) >= -1e-12

        with pytest.raises(ValueError):
            blend_regime_covariance(np.ones((2, 3)), calm)

    def test_blend_regime_alpha_scales_known_and_preserves_unknown_families(self) -> None:
        shock = classify_market_regime(
            RegimeFeatures(btc_dvol=98.0, cross_sectional_vol_pct=90.0, liquidation_impulse_z=3.0)
        )
        base = {"carry": 20.0, "crisis_cta": 10.0, "custom_family": 7.5}
        blended = blend_regime_alpha(base, shock)
        assert blended["carry"] < base["carry"]
        assert blended["crisis_cta"] > base["crisis_cta"]
        assert math.isclose(blended["custom_family"], 7.5, abs_tol=1e-12)


# --------------------------------------------------------------------------- 2. Bayes & CUSUM


class TestEmpiricalBayesAndCusum:
    def test_empirical_bayes_shrinkage_small_vs_large_sample(self) -> None:
        cfg = EmpiricalBayesConfig(prior_sharpe=0.6, prior_strength_n_eff=20.0)
        small = compute_empirical_bayes_sharpe("new_sleeve", raw_sharpe=3.0, n_eff_trades=2.0, config=cfg)
        medium = compute_empirical_bayes_sharpe("mid_sleeve", raw_sharpe=3.0, n_eff_trades=20.0, config=cfg)
        large = compute_empirical_bayes_sharpe("mature_sleeve", raw_sharpe=3.0, n_eff_trades=200.0, config=cfg)

        assert math.isclose(small.shrinkage_weight, 2.0 / 22.0, rel_tol=1e-12)
        assert math.isclose(medium.shrinkage_weight, 0.5, rel_tol=1e-12)
        assert math.isclose(large.shrinkage_weight, 200.0 / 220.0, rel_tol=1e-12)

        assert cfg.prior_sharpe < small.posterior_sharpe < medium.posterior_sharpe < large.posterior_sharpe < 3.0
        assert 0.25 <= small.confidence_scale <= medium.confidence_scale <= large.confidence_scale <= 1.25

        zero_obs = compute_empirical_bayes_sharpe("empty", raw_sharpe=5.0, n_eff_trades=0.0, config=cfg)
        assert math.isclose(zero_obs.posterior_sharpe, cfg.prior_sharpe, abs_tol=1e-12)
        assert math.isclose(zero_obs.confidence_scale, 1.0, abs_tol=1e-12)

        # Clipping & lower confidence floor on extreme negative Sharpe.
        bad = compute_empirical_bayes_sharpe("bad", raw_sharpe=-10.0, n_eff_trades=1000.0, config=cfg)
        assert math.isclose(bad.posterior_sharpe, cfg.min_shrunk_sharpe, abs_tol=1e-12)
        assert math.isclose(bad.confidence_scale, 0.25, abs_tol=1e-12)
        assert bad.to_dict()["sleeve_id"] == "bad"

    def test_cusum_progression_healthy_warn_quarantine_and_continuity(self) -> None:
        cfg = CusumDecayConfig(
            reference_drift_k=0.25,
            warn_threshold_h=2.5,
            quarantine_threshold_h=4.5,
            warn_cap_scale=0.50,
            quarantine_cap_scale=0.10,
            min_observations=8,
        )

        # Too few observations -> healthy regardless of negative returns.
        short = evaluate_cusum_alpha_decay("s1", [-2.0] * 5, config=cfg)
        assert short.status == "healthy"
        assert short.budget_scale == 1.0
        assert short.quarantine_required is False
        assert short.observations == 5

        # Healthy positive stream -> S = 0, scale = 1.0.
        healthy = evaluate_cusum_alpha_decay("s1", [0.4, 0.2, 0.5, 0.1, 0.3, 0.2, 0.6, 0.1, 0.3], config=cfg)
        assert healthy.status == "healthy"
        assert math.isclose(healthy.cusum_stat, 0.0, abs_tol=1e-12)
        assert math.isclose(healthy.budget_scale, 1.0, abs_tol=1e-12)
        assert healthy.quarantine_required is False

        # Moderate persistent decay -> warn state.
        # Each -0.60 observation adds (0 - (-0.60)) - 0.25 = +0.35 -> 9 * 0.35 = 3.15 (in [2.5, 4.5)).
        warn = evaluate_cusum_alpha_decay("s1", [-0.60] * 9, config=cfg)
        assert warn.status == "warn"
        assert math.isclose(warn.cusum_stat, 3.15, abs_tol=1e-9)
        assert cfg.quarantine_cap_scale < warn.budget_scale < cfg.warn_cap_scale
        assert warn.quarantine_required is False

        # Severe decay -> quarantine state requiring ShadowRunner clearance.
        # Each -1.0 observation adds 0.75 -> 8 * 0.75 = 6.0 >= 4.5.
        quar = evaluate_cusum_alpha_decay("s1", [-1.0] * 8, config=cfg)
        assert quar.status == "quarantine"
        assert quar.cusum_stat >= cfg.quarantine_threshold_h
        assert math.isclose(quar.budget_scale, cfg.quarantine_cap_scale, abs_tol=1e-12)
        assert quar.quarantine_required is True
        assert quar.to_dict()["quarantine_required"] is True

        # Verify monotonic non-increasing smooth budget_scale as negative drift intensifies.
        scales = [
            evaluate_cusum_alpha_decay("s1", [-step] * 10, config=cfg).budget_scale
            for step in np.linspace(0.0, 1.2, 25)
        ]
        for prev_s, next_s in pairwise(scales):
            assert next_s <= prev_s + 1e-12
            # No cliff jumps: smooth step-to-step change.
            assert prev_s - next_s < 0.25


# --------------------------------------------------------------------------- 3. Capacity & Shortfall


class TestCapacityShortfallAndIdleRelease:
    def test_concave_marginal_capacity_exact_ratio_and_diminishing_returns(self) -> None:
        base_apr = 25.0
        adv = 5_000_000.0
        avg_0, marg_0 = compute_marginal_capacity_apr_pct(base_apr, 0.0, adv)
        assert avg_0 == base_apr and marg_0 == base_apr

        avg_small, marg_small = compute_marginal_capacity_apr_pct(
            base_apr, 100_000.0, adv, turnover_per_year=24.0, impact_coeff_k_bps=25.0
        )
        avg_large, marg_large = compute_marginal_capacity_apr_pct(
            base_apr, 1_000_000.0, adv, turnover_per_year=24.0, impact_coeff_k_bps=25.0
        )
        assert marg_small < avg_small < base_apr
        assert marg_large < avg_large < avg_small
        assert marg_large < marg_small

        # Exact 1.5x marginal-to-average impact cost ratio from d/dC (C^(3/2)) = 1.5 * C^(1/2).
        avg_cost = base_apr - avg_large
        marg_cost = base_apr - marg_large
        assert math.isclose(marg_cost, 1.5 * avg_cost, rel_tol=1e-12)

        # Higher ADV reduces impact cost.
        avg_deep, marg_deep = compute_marginal_capacity_apr_pct(
            base_apr, 1_000_000.0, 20_000_000.0, turnover_per_year=24.0, impact_coeff_k_bps=25.0
        )
        assert avg_deep > avg_large and marg_deep > marg_large

    def test_shortfall_haircut_never_flips_sign_and_respects_cap(self) -> None:
        # Normal positive alpha shrunk by measured shortfall.
        assert math.isclose(apply_shortfall_haircut_bps(20.0, 6.0), 14.0, abs_tol=1e-12)
        # Excess shortfall floors positive alpha at 0.0 (never flips negative).
        assert apply_shortfall_haircut_bps(10.0, 40.0) == 0.0
        # Negative alpha shrinks toward 0.0 without flipping positive.
        assert math.isclose(apply_shortfall_haircut_bps(-20.0, 6.0), -14.0, abs_tol=1e-12)
        assert apply_shortfall_haircut_bps(-10.0, 40.0) == 0.0
        # Cap at max_haircut_bps.
        assert math.isclose(
            apply_shortfall_haircut_bps(100.0, 200.0, weight=1.0, max_haircut_bps=50.0),
            50.0,
            abs_tol=1e-12,
        )
        # Negative shortfall (price improvement) never inflates alpha.
        assert math.isclose(apply_shortfall_haircut_bps(15.0, -8.0), 15.0, abs_tol=1e-12)

    def test_rosm_hurdle_applies_2x_isolated_margin_penalty(self) -> None:
        alpha = 10.0
        cross = compute_rosm_hurdle_adjusted_alpha_bps(
            alpha,
            horizon_hours=24.0,
            leverage=3.0,
            only_isolated=False,
            idle_collateral_apr_pct=6.0,
            isolated_margin_multiplier=2.0,
        )
        isolated = compute_rosm_hurdle_adjusted_alpha_bps(
            alpha,
            horizon_hours=24.0,
            leverage=3.0,
            only_isolated=True,
            idle_collateral_apr_pct=6.0,
            isolated_margin_multiplier=2.0,
        )
        cross_hurdle = alpha - cross
        iso_hurdle = alpha - isolated
        assert cross_hurdle > 0.0
        assert math.isclose(iso_hurdle, 2.0 * cross_hurdle, rel_tol=1e-12)
        assert isolated < cross < alpha

        # Small alpha floored at 0 (never flips sign).
        assert compute_rosm_hurdle_adjusted_alpha_bps(0.05, horizon_hours=168.0, only_isolated=True) == 0.0
        # Negative alpha shrinks symmetrically toward 0.
        assert compute_rosm_hurdle_adjusted_alpha_bps(-10.0, only_isolated=True) > -10.0
        assert compute_rosm_hurdle_adjusted_alpha_bps(-0.05, horizon_hours=168.0, only_isolated=True) == 0.0

    def test_dynamic_idle_floor_release_frees_empty_stat_arb_floor(self) -> None:
        cfg = CapacityShortfallConfig(
            idle_floor_release_threshold_deployed_frac=0.05,
            min_retained_floor_frac=0.15,
        )
        base_floors = {
            "stat_arb_paper": 0.18,
            "spot_perp_paper": 0.25,
            "cross_dex_paper": 0.10,
        }
        deployed = {
            "stat_arb_paper": 0.0,  # Empty idle sleeve!
            "spot_perp_paper": 0.80,  # Active deployed sleeve
            "cross_dex_paper": 0.025,  # Halfway to threshold, 0 positions -> partial smooth release
        }
        open_positions = {
            "stat_arb_paper": 0,
            "spot_perp_paper": 4,
            "cross_dex_paper": 0,
        }
        out = compute_dynamic_idle_floor_release(base_floors, deployed, open_positions, config=cfg)

        # stat_arb_paper at 18% with 0 positions & 0% deployed -> retains 15% (0.027), releases 85% (0.153).
        assert math.isclose(out["adjusted_floors"]["stat_arb_paper"], 0.18 * 0.15, rel_tol=1e-12)
        assert math.isclose(out["released_by_sleeve"]["stat_arb_paper"], 0.18 * 0.85, rel_tol=1e-12)

        # Active spot_perp_paper keeps 100% of floor.
        assert math.isclose(out["adjusted_floors"]["spot_perp_paper"], 0.25, rel_tol=1e-12)
        assert out["released_by_sleeve"]["spot_perp_paper"] == 0.0

        # Halfway deployed idle sleeve smoothly retains midpoint (0.15 + 1.0) / 2 = 0.575.
        assert math.isclose(out["adjusted_floors"]["cross_dex_paper"], 0.10 * 0.575, rel_tol=1e-12)
        assert math.isclose(out["released_by_sleeve"]["cross_dex_paper"], 0.10 * 0.425, rel_tol=1e-12)

        # Conservation: adjusted + released == base_floor for every sleeve.
        for sleeve, floor_val in base_floors.items():
            assert math.isclose(
                out["adjusted_floors"][sleeve] + out["released_by_sleeve"][sleeve],
                floor_val,
                abs_tol=1e-12,
            )
        assert math.isclose(
            out["released_total_weight"],
            sum(out["released_by_sleeve"].values()),
            abs_tol=1e-12,
        )


# --------------------------------------------------------------------------- 4. Counterfactual Calibrator


class TestCounterfactualCalibrator:
    def test_increases_turnover_penalty_when_active_loses_to_no_trade(self) -> None:
        cfg = CounterfactualCalibratorConfig()
        active = [1.0, 0.5, -1.0, 0.0, 1.0, -0.5, 0.5, 0.0]  # sum = 1.5 bps
        no_trade = [3.0, 2.0, 1.5, 2.0, 2.5, 1.5, 2.0, 1.5]  # sum = 16.0 bps
        equal_w = [2.0] * 8  # sum = 16.0 bps
        tier0 = [1.0] * 8  # sum = 8.0 bps

        rep = evaluate_counterfactual_calibration(
            active,
            no_trade,
            equal_w,
            tier0,
            current_gamma=1.0,
            current_deadband_pct=8.0,
            config=cfg,
        )
        assert rep.periods == 8
        assert math.isclose(rep.alpha_vs_no_trade_bps, -14.5, abs_tol=1e-12)
        assert rep.rebalancing_value_added is False
        assert rep.action == "increase_turnover_penalty"
        assert math.isclose(rep.recommended_tc_aversion_gamma, 1.25, abs_tol=1e-12)
        assert rep.recommended_rebalance_deadband_pct > 8.0
        assert rep.to_dict()["action"] == "increase_turnover_penalty"

    def test_relaxes_turnover_penalty_when_active_beats_no_trade(self) -> None:
        cfg = CounterfactualCalibratorConfig()
        active = [5.0] * 8  # 40 bps
        no_trade = [2.0] * 8  # 16 bps
        equal_w = [2.5] * 8
        tier0 = [1.5] * 8

        rep = evaluate_counterfactual_calibration(
            active,
            no_trade,
            equal_w,
            tier0,
            current_gamma=1.5,
            current_deadband_pct=10.0,
            config=cfg,
        )
        assert rep.rebalancing_value_added is True
        assert math.isclose(rep.alpha_vs_no_trade_bps, 24.0, abs_tol=1e-12)
        assert rep.action == "relax_turnover_penalty"
        assert math.isclose(rep.recommended_tc_aversion_gamma, 1.40, abs_tol=1e-12)
        assert rep.recommended_rebalance_deadband_pct < 10.0

    def test_holds_on_short_window_or_within_tolerance_and_respects_bounds(self) -> None:
        cfg = CounterfactualCalibratorConfig(min_window_periods=7, max_tc_aversion_gamma=4.0)

        # Short window -> hold even if losing to no_trade.
        short_rep = evaluate_counterfactual_calibration(
            [-5.0] * 4,
            [5.0] * 4,
            [2.0] * 4,
            [1.0] * 4,
            current_gamma=1.0,
            current_deadband_pct=8.0,
            config=cfg,
        )
        assert short_rep.action == "hold"
        assert short_rep.recommended_tc_aversion_gamma == 1.0
        assert short_rep.recommended_rebalance_deadband_pct == 8.0

        # Within tolerance band (+/- 5 bps) -> hold.
        tol_rep = evaluate_counterfactual_calibration(
            [1.0] * 10,
            [1.3] * 10,  # diff = -3.0 bps within 5.0 bps tolerance
            [1.0] * 10,
            [0.5] * 10,
            current_gamma=1.25,
            current_deadband_pct=9.0,
            config=cfg,
        )
        assert tol_rep.action == "hold"
        assert tol_rep.recommended_tc_aversion_gamma == 1.25
        assert tol_rep.recommended_rebalance_deadband_pct == 9.0

        # Upper and lower bounds are strictly enforced.
        capped_hi = evaluate_counterfactual_calibration(
            [0.0] * 10,
            [5.0] * 10,
            [2.0] * 10,
            [1.0] * 10,
            current_gamma=3.95,
            current_deadband_pct=17.8,
            config=cfg,
        )
        assert capped_hi.recommended_tc_aversion_gamma == cfg.max_tc_aversion_gamma
        assert capped_hi.recommended_rebalance_deadband_pct == cfg.max_rebalance_deadband_pct

        capped_lo = evaluate_counterfactual_calibration(
            [5.0] * 10,
            [0.0] * 10,
            [2.0] * 10,
            [1.0] * 10,
            current_gamma=0.52,
            current_deadband_pct=8.1,
            config=cfg,
        )
        assert capped_lo.recommended_tc_aversion_gamma == cfg.min_tc_aversion_gamma
        assert capped_lo.recommended_rebalance_deadband_pct == cfg.base_rebalance_deadband_pct
