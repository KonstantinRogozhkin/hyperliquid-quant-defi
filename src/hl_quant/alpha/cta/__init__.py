"""Crisis-Alpha CTA pure-math signal & weighting subpackage."""

from __future__ import annotations

from hl_quant.alpha.cta.crisis_cta import (
    CTA_ALT_COINS,
    CTA_HIP3_GROWTH_MACRO_UNIVERSE,
    CTA_HIP3_STANDARD_FEE_COINS,
    CTA_UNIVERSE,
    CTA_UNIVERSE_V2,
    CTA_UNIVERSE_V3,
    CrisisCtaConfig,
    CrisisCtaConfigLike,
    CrisisCtaRegimeConfigLike,
    compute_crisis_cta_weights,
    compute_donchian_signal,
    compute_tsmom_signal,
    compute_tsmom_signal_with_zscore,
    is_cta_regime_active,
)

__all__ = [
    "CTA_UNIVERSE",
    "CTA_UNIVERSE_V2",
    "CTA_HIP3_GROWTH_MACRO_UNIVERSE",
    "CTA_UNIVERSE_V3",
    "CTA_HIP3_STANDARD_FEE_COINS",
    "CTA_ALT_COINS",
    "CrisisCtaConfig",
    "CrisisCtaConfigLike",
    "CrisisCtaRegimeConfigLike",
    "compute_tsmom_signal_with_zscore",
    "compute_tsmom_signal",
    "compute_donchian_signal",
    "is_cta_regime_active",
    "compute_crisis_cta_weights",
]
