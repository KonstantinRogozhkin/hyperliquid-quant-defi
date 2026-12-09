"""Backward-compatible re-export shim for ``hl_quant.treasury.central_treasury``."""

from __future__ import annotations

import sys
import types
from typing import Any

from hl_quant.treasury import central_treasury as _central_treasury
from hl_quant.treasury.central_treasury import (
    HARD_MAX_HLP_WEIGHT,
    CentralTreasuryConfig,
    CentralTreasuryEngine,
    MarginBreakdown,
    TreasuryAllocationPlan,
    _resolve_live_yield_stack_from_snapshots as _resolve_live_yield_stack_from_snapshots,
)

__all__ = [
    "HARD_MAX_HLP_WEIGHT",
    "CentralTreasuryConfig",
    "MarginBreakdown",
    "TreasuryAllocationPlan",
    "CentralTreasuryEngine",
]


class _CentralTreasuryShim(types.ModuleType):
    _forward_targets: tuple[types.ModuleType, ...] = (_central_treasury,)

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


sys.modules[__name__].__class__ = _CentralTreasuryShim
