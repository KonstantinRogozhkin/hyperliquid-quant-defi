"""Backward-compatible re-export shim for ``hl_quant.portfolio.optimizer``."""

from __future__ import annotations

import sys
import types
from typing import Any

from hl_quant.domain import contracts as _contracts
from hl_quant.portfolio import optimizer as _optimizer
from hl_quant.portfolio.optimizer import (
    PortfolioOptimizationResult,
    PortfolioOptimizerConfig,
    TargetIntent,
    UnifiedPortfolioOptimizer,
    _check_feasible as _check_feasible,
    _project_box_l1_slab as _project_box_l1_slab,
    _project_l1_ball as _project_l1_ball,
    _slab_excess as _slab_excess,
    _soft_threshold as _soft_threshold,
    to_execution_target_weights,
)

__all__ = [
    "TargetIntent",
    "PortfolioOptimizerConfig",
    "PortfolioOptimizationResult",
    "to_execution_target_weights",
    "UnifiedPortfolioOptimizer",
]


class _PortfolioOptimizerShim(types.ModuleType):
    _forward_targets: tuple[types.ModuleType, ...] = (_optimizer, _contracts)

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


sys.modules[__name__].__class__ = _PortfolioOptimizerShim
