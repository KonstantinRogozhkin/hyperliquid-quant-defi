"""Backward-compatible re-export shim for ``hl_quant.apps.low_latency_runner``."""

from __future__ import annotations

import sys
import types
from typing import Any

from hl_quant.apps import low_latency_runner as _low_latency_runner
from hl_quant.apps.low_latency_runner import (
    LowLatencyExecutionRunner,
    LowLatencyRunnerConfig,
    LowLatencyTickReport,
    _ActiveQuoteState as _ActiveQuoteState,
    _extract_resting_oid as _extract_resting_oid,
    _price_moved_beyond_deadband as _price_moved_beyond_deadband,
    is_in_pre_settlement_window,
)

__all__ = [
    "LowLatencyRunnerConfig",
    "LowLatencyTickReport",
    "is_in_pre_settlement_window",
    "LowLatencyExecutionRunner",
]


class _LowLatencyRunnerShim(types.ModuleType):
    _forward_targets: tuple[types.ModuleType, ...] = (_low_latency_runner,)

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


sys.modules[__name__].__class__ = _LowLatencyRunnerShim
