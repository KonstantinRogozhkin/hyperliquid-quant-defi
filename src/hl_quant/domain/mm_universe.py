"""Unified MM universe value types and the pure InstrumentRegistry admission rule.

Pure domain module (stdlib + ``hl_quant.domain`` only). The reconciliation of calibration,
60s markout toxicity and the registry into one non-toxic MM coin list reads artifacts from disk
and needs the ``alpha.mm.toxicity`` estimators, so it lives in
:func:`hl_quant.apps.mm_universe.resolve_unified_mm_universe`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from hl_quant.domain.instruments import (
    InstrumentRegistry,
    canonicalize_coin,
    is_hip3_growth_market,
)

DEFAULT_LIQUID_HIP3_GROWTH_FALLBACKS: tuple[str, ...] = (
    "xyz:NVDA",
    "xyz:TSLA",
    "xyz:SP500",
    "xyz:XYZ100",
    "xyz:SILVER",
    "xyz:CL",
    "xyz:PLTR",
)

__all__ = [
    "DEFAULT_LIQUID_HIP3_GROWTH_FALLBACKS",
    "UnifiedMMUniverseResult",
    "is_mm_registry_allowed",
]


@dataclass(frozen=True, slots=True)
class UnifiedMMUniverseResult:
    """Reconciled, non-toxic MM universe decision."""

    selected_coins: list[str]
    evicted_toxic_coins: dict[str, str]
    source_calibration_coins: list[str]
    registry_filtered_out: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "selected_coins": list(self.selected_coins),
            "evicted_toxic_coins": dict(self.evicted_toxic_coins),
            "source_calibration_coins": list(self.source_calibration_coins),
            "registry_filtered_out": list(self.registry_filtered_out),
        }


def is_mm_registry_allowed(coin: str, registry: InstrumentRegistry | None) -> bool:
    """Whether ``registry`` (blacklist, delisting, eligibility, HIP-3 policy) admits ``coin`` for MM."""
    if registry is None:
        return True
    canon = canonicalize_coin(coin)
    if not canon:
        return False
    policy = getattr(registry, "_default_policy", None)
    if policy is not None and policy.blacklist:
        bl = {canonicalize_coin(b).upper() for b in policy.blacklist} | {
            str(b).strip().upper() for b in policy.blacklist
        }
        base = canon.split(":", 1)[-1].upper() if ":" in canon else canon.upper()
        if canon.upper() in bl or base in bl:
            return False

    spec = registry.get(canon)
    if spec is not None:
        if spec.is_delisted or not spec.is_eligible:
            return False
        if spec.oi_usd > 0.0 or spec.day_vol_usd > 0.0 or spec.impact_spread_bps is not None:
            ok, _ = registry.evaluate_eligibility(canon)
            if not ok:
                return False
        elif policy is not None:
            is_hip3 = spec.dex is not None
            if is_hip3 and not policy.allow_hip3:
                return False
            if is_hip3 and policy.hip3_growth_only and not spec.growth_mode:
                return False
        return True

    if policy is not None:
        is_hip3 = ":" in canon
        if is_hip3 and not policy.allow_hip3:
            return False
        if is_hip3 and policy.hip3_growth_only and not is_hip3_growth_market(canon):
            return False
    return True


def __getattr__(name: str) -> Any:
    """Deprecated lazy alias: ``resolve_unified_mm_universe`` moved to :mod:`hl_quant.apps.mm_universe`.

    Kept only for ``scripts/ops/run_hl_market_data_daemon.py``, which still imports it from here.
    The import runs on first attribute access, never at module load, so ``domain`` stays a leaf at
    import time. Pinned in ``tests/invariants/test_architecture_boundaries.py`` (rule 1 and the
    package-cycle rule); drop it once that script imports from ``hl_quant.apps.mm_universe``.
    """
    if name == "resolve_unified_mm_universe":
        from hl_quant.apps.mm_universe import resolve_unified_mm_universe

        return resolve_unified_mm_universe
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
