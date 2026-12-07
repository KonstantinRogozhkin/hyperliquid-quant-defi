"""Portfolio optimization & projection layer (pure-NumPy TC-aware optimizer + capped simplex)."""

from __future__ import annotations

from hl_quant.portfolio.optimizer import (
    PortfolioOptimizationResult,
    PortfolioOptimizerConfig,
    TargetIntent,
    UnifiedPortfolioOptimizer,
    to_execution_target_weights,
)
from hl_quant.portfolio.projection import (
    SLEEVE_RISK_CLUSTERS,
    XS_MOMENTUM_CLUSTER_SLEEVES,
    ledoit_wolf_shrink_corr,
    ledoit_wolf_shrink_cov,
    project_capped_simplex_weights,
    solve_erc_tilt_scores,
)

__all__ = [
    "TargetIntent",
    "PortfolioOptimizerConfig",
    "PortfolioOptimizationResult",
    "to_execution_target_weights",
    "UnifiedPortfolioOptimizer",
    "XS_MOMENTUM_CLUSTER_SLEEVES",
    "SLEEVE_RISK_CLUSTERS",
    "project_capped_simplex_weights",
    "ledoit_wolf_shrink_cov",
    "ledoit_wolf_shrink_corr",
    "solve_erc_tilt_scores",
]
