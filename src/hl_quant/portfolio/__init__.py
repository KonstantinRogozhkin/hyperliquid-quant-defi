"""Portfolio math shared by the Autopilot and the paper books: projection, regimes, Bayes/CUSUM, capacity."""

from __future__ import annotations

from hl_quant.portfolio.bayes_cusum import (
    CusumDecayConfig,
    CusumDecayState,
    EmpiricalBayesConfig,
    EmpiricalBayesEstimate,
    compute_empirical_bayes_sharpe,
    evaluate_cusum_alpha_decay,
)
from hl_quant.portfolio.capacity_shortfall import (
    CapacityShortfallConfig,
    apply_shortfall_haircut_bps,
    compute_dynamic_idle_floor_release,
    compute_marginal_capacity_apr_pct,
    compute_rosm_hurdle_adjusted_alpha_bps,
)
from hl_quant.portfolio.projection import (
    SLEEVE_RISK_CLUSTERS,
    XS_MOMENTUM_CLUSTER_SLEEVES,
    ledoit_wolf_shrink_corr,
    ledoit_wolf_shrink_cov,
    project_capped_simplex_weights,
    solve_erc_tilt_scores,
)
from hl_quant.portfolio.regimes import (
    REGIME_NAMES,
    SLEEVE_FAMILIES,
    RegimeFeatures,
    RegimePosterior,
    blend_regime_alpha,
    blend_regime_covariance,
    classify_market_regime,
)

__all__ = [
    "XS_MOMENTUM_CLUSTER_SLEEVES",
    "SLEEVE_RISK_CLUSTERS",
    "project_capped_simplex_weights",
    "ledoit_wolf_shrink_cov",
    "ledoit_wolf_shrink_corr",
    "solve_erc_tilt_scores",
    "REGIME_NAMES",
    "SLEEVE_FAMILIES",
    "RegimeFeatures",
    "RegimePosterior",
    "classify_market_regime",
    "blend_regime_covariance",
    "blend_regime_alpha",
    "EmpiricalBayesConfig",
    "EmpiricalBayesEstimate",
    "compute_empirical_bayes_sharpe",
    "CusumDecayConfig",
    "CusumDecayState",
    "evaluate_cusum_alpha_decay",
    "CapacityShortfallConfig",
    "compute_marginal_capacity_apr_pct",
    "apply_shortfall_haircut_bps",
    "compute_rosm_hurdle_adjusted_alpha_bps",
    "compute_dynamic_idle_floor_release",
]
