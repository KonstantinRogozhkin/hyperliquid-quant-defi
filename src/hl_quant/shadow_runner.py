"""Backward-compatible re-export shim for ``hl_quant.shadow.runner``."""

from __future__ import annotations

import sys
import types
from typing import Any

from hl_quant.shadow import runner as _runner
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
    _atomic_write_json as _atomic_write_json,
    _compute_paired_tstat as _compute_paired_tstat,
    _is_security_protected_key as _is_security_protected_key,
    _validate_and_copy_param_value as _validate_and_copy_param_value,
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
]


class _ShadowRunnerShim(types.ModuleType):
    _forward_targets: tuple[types.ModuleType, ...] = (_runner,)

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


sys.modules[__name__].__class__ = _ShadowRunnerShim
