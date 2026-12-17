"""Backward-compatible re-export shim for ``hl_quant.domain.instruments`` & ``hl_quant.domain.factors``."""

from __future__ import annotations

import sys
import types
from typing import Any

from hl_quant.common.io import write_json_atomic as _atomic_write_json  # noqa: F401
from hl_quant.domain import factors as _factors
from hl_quant.domain import instruments as _instruments
from hl_quant.domain.factors import (
    _FACTOR_BOOL_FIELDS as _FACTOR_BOOL_FIELDS,
    _FACTOR_FLOAT_FIELDS as _FACTOR_FLOAT_FIELDS,
    FactorSnapshot,
    FactorStore,
    _extract_closed_hourly_closes as _extract_closed_hourly_closes,
    compute_rolling_btc_betas,
)
from hl_quant.domain.instruments import (
    COMMODITY_24X7_BASES,
    COMMODITY_AND_PREIPO_24X7_BASES,
    CRYPTO_24X7_BASES,
    CRYPTO_DVOL_SENSITIVE_HIP3_BASES,
    DEFAULT_HYPERCORE_MAKER_FEE_BPS,
    DEFAULT_HYPERCORE_TAKER_FEE_BPS,
    FX_BASES,
    HIP3_GROWTH_MAKER_FEE_BPS,
    HIP3_NON_US_EQUITY_BASES,
    INDEX_BASES,
    KNOWN_HIP3_STANDARD_FEE_MARKETS,
    KRX_EQUITY_BASES,
    LIGHTER_RWA_BASE_ALIASES,
    MS_PER_HOUR,
    NY_TZ,
    PRE_IPO_BASES,
    SEOUL_TZ,
    US_23X5_START_ET,
    VARIATIONAL_RWA_BASE_ALIASES,
    AssetClass,
    EligibilityPolicy,
    FeeTier,
    InstrumentRegistry,
    InstrumentSpec,
    TradingSessionCalendar,
    _extract_impact_spread_bps as _extract_impact_spread_bps,
    _f as _f,
    _int_safe as _int_safe,
    _iter_hypercore_ctx_items as _iter_hypercore_ctx_items,
    _opt_f as _opt_f,
    _synthesize_spec as _synthesize_spec,
    canonicalize_coin,
    cex_symbol,
    classify_asset_class,
    classify_ny_tradfi_session,
    compute_hip3_builder_fees_bps,
    is_crypto_dvol_sensitive_coin,
    is_hip3_growth_market,
    is_hip3_underlying_off_hours,
    is_hip3_us_equity,
)

__all__ = [
    "MS_PER_HOUR",
    "HIP3_GROWTH_MAKER_FEE_BPS",
    "DEFAULT_HYPERCORE_MAKER_FEE_BPS",
    "DEFAULT_HYPERCORE_TAKER_FEE_BPS",
    "AssetClass",
    "KNOWN_HIP3_STANDARD_FEE_MARKETS",
    "CRYPTO_24X7_BASES",
    "CRYPTO_DVOL_SENSITIVE_HIP3_BASES",
    "KRX_EQUITY_BASES",
    "PRE_IPO_BASES",
    "COMMODITY_24X7_BASES",
    "COMMODITY_AND_PREIPO_24X7_BASES",
    "FX_BASES",
    "INDEX_BASES",
    "HIP3_NON_US_EQUITY_BASES",
    "LIGHTER_RWA_BASE_ALIASES",
    "VARIATIONAL_RWA_BASE_ALIASES",
    "canonicalize_coin",
    "cex_symbol",
    "is_hip3_growth_market",
    "is_crypto_dvol_sensitive_coin",
    "is_hip3_us_equity",
    "classify_asset_class",
    "compute_hip3_builder_fees_bps",
    "TradingSessionCalendar",
    "NY_TZ",
    "SEOUL_TZ",
    "US_23X5_START_ET",
    "classify_ny_tradfi_session",
    "is_hip3_underlying_off_hours",
    "FeeTier",
    "EligibilityPolicy",
    "InstrumentSpec",
    "InstrumentRegistry",
    "FactorSnapshot",
    "compute_rolling_btc_betas",
    "FactorStore",
]


class _InstrumentRegistryShim(types.ModuleType):
    _forward_targets: tuple[types.ModuleType, ...] = (_instruments, _factors)

    def __getattr__(self, name: str) -> Any:
        for target in self._forward_targets:
            if name in target.__dict__:
                return target.__dict__[name]
        raise AttributeError(f"module {self.__name__!r} has no attribute {name!r}")

    def __setattr__(self, name: str, value: Any) -> None:
        super().__setattr__(name, value)
        if not (name.startswith("__") and name.endswith("__")):
            for target in self._forward_targets:
                if name in target.__dict__:
                    setattr(target, name, value)


sys.modules[__name__].__class__ = _InstrumentRegistryShim
