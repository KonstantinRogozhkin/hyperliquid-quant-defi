"""Modular ExecutionCore orchestration and venue adapters (Architecture v2.1, ADR-001).

Re-exports resolve lazily (PEP 562) so ``import hl_quant.execution.adapters.paper_l2`` (offline)
does not load ``execution.core`` and, through it, the live Testnet executor (ADR-003).
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from hl_quant.execution.adapters import (
        L2TopBook,
        PaperL2QueueAdapter,
        TestnetExecutorVenueAdapter,
    )
    from hl_quant.execution.core import (
        ALLOWED_EXECUTION_MODES,
        IOC_NO_MATCH_ERROR,
        POST_ONLY_CROSS_ERROR,
        ExecutionCore,
        VenueAdapter,
        make_hl_status_envelope,
    )

_EXPORTS: dict[str, str] = {
    "ALLOWED_EXECUTION_MODES": "hl_quant.execution.core",
    "IOC_NO_MATCH_ERROR": "hl_quant.execution.core",
    "POST_ONLY_CROSS_ERROR": "hl_quant.execution.core",
    "ExecutionCore": "hl_quant.execution.core",
    "L2TopBook": "hl_quant.execution.adapters.paper_l2",
    "PaperL2QueueAdapter": "hl_quant.execution.adapters.paper_l2",
    "TestnetExecutorVenueAdapter": "hl_quant.execution.adapters.hl_testnet",
    "VenueAdapter": "hl_quant.execution.core",
    "make_hl_status_envelope": "hl_quant.execution.core",
}

__all__ = [
    "ALLOWED_EXECUTION_MODES",
    "IOC_NO_MATCH_ERROR",
    "POST_ONLY_CROSS_ERROR",
    "ExecutionCore",
    "L2TopBook",
    "PaperL2QueueAdapter",
    "TestnetExecutorVenueAdapter",
    "VenueAdapter",
    "make_hl_status_envelope",
]


def __getattr__(name: str) -> Any:
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(module), name)
    globals()[name] = value
    return value
