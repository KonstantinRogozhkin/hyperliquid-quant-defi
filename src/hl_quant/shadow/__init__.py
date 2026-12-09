"""Shadow runner & parameter promotion package (Architecture v2.2 Pillar 3)."""

from __future__ import annotations

from hl_quant.shadow.promotion_gate import (
    PromotionCheckState,
    PromotionGateStatus,
    UnifiedPortfolioPromotionPolicy,
    UnifiedPortfolioPromotionVerdict,
    evaluate_unified_portfolio_promotion_gate,
)
from hl_quant.shadow.runner import (
    CONTROL_VARIANT_ID,
    SECURITY_PROTECTED_KEYS,
    ForwardJudgePromoter,
    ParameterBundle,
    ParameterStore,
    PromotionDecision,
    PromotionPolicy,
    ShadowRunner,
    SignalCallback,
    VariantMetrics,
    compute_economic_cohort_id,
    compute_economic_logic_sha,
)

__all__ = [
    "CONTROL_VARIANT_ID",
    "SECURITY_PROTECTED_KEYS",
    "SignalCallback",
    "ParameterBundle",
    "ParameterStore",
    "VariantMetrics",
    "ShadowRunner",
    "PromotionPolicy",
    "PromotionDecision",
    "ForwardJudgePromoter",
    "compute_economic_logic_sha",
    "compute_economic_cohort_id",
    "PromotionCheckState",
    "PromotionGateStatus",
    "UnifiedPortfolioPromotionPolicy",
    "UnifiedPortfolioPromotionVerdict",
    "evaluate_unified_portfolio_promotion_gate",
]
