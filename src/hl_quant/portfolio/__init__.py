"""Portfolio optimization layer package (pure-NumPy TC-aware convex optimizer)."""

from __future__ import annotations

from hl_quant.portfolio.optimizer import (
    PortfolioOptimizationResult,
    PortfolioOptimizerConfig,
    TargetIntent,
    UnifiedPortfolioOptimizer,
    to_execution_target_weights,
)

__all__ = [
    "TargetIntent",
    "PortfolioOptimizerConfig",
    "PortfolioOptimizationResult",
    "to_execution_target_weights",
    "UnifiedPortfolioOptimizer",
]
