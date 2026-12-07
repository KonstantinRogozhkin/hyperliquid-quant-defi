"""Pure mathematical market-making toxicity, volatility, and quoting models."""

from __future__ import annotations

from hl_quant.alpha.mm.quoting import (
    ASParams,
    AssetSpecLike,
    L2BookSnapshot,
    MMQuoteDecision,
    OutcomeQuoteDecision,
    compute_adaptive_action_interval_ms,
    compute_as_quotes,
    compute_logit_outcome_quotes,
    reduce_only_is_valid,
)
from hl_quant.alpha.mm.toxicity import (
    EWMAVolatilityEstimator,
    OrderFlowToxicityEstimator,
    compute_informed_flow_surcharge,
    evaluate_dvol_mm_guard,
    interpolate_depth_toxicity_bps,
)

__all__ = [
    "ASParams",
    "AssetSpecLike",
    "EWMAVolatilityEstimator",
    "L2BookSnapshot",
    "MMQuoteDecision",
    "OrderFlowToxicityEstimator",
    "OutcomeQuoteDecision",
    "compute_adaptive_action_interval_ms",
    "compute_as_quotes",
    "compute_informed_flow_surcharge",
    "compute_logit_outcome_quotes",
    "evaluate_dvol_mm_guard",
    "interpolate_depth_toxicity_bps",
    "reduce_only_is_valid",
]
