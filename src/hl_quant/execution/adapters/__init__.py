"""Venue adapters for :mod:`hl_quant.execution`.

Re-exports resolve lazily (PEP 562): importing the offline ``paper_l2`` adapter must not drag in
the live Testnet adapter and its ``httpx`` / ``hl_testnet_executor`` stack (ADR-003).
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from hl_quant.execution.adapters.hl_testnet import TestnetExecutorVenueAdapter
    from hl_quant.execution.adapters.paper_l2 import L2TopBook, PaperL2QueueAdapter

_EXPORTS: dict[str, str] = {
    "L2TopBook": "hl_quant.execution.adapters.paper_l2",
    "PaperL2QueueAdapter": "hl_quant.execution.adapters.paper_l2",
    "TestnetExecutorVenueAdapter": "hl_quant.execution.adapters.hl_testnet",
}

__all__ = [
    "L2TopBook",
    "PaperL2QueueAdapter",
    "TestnetExecutorVenueAdapter",
]


def __getattr__(name: str) -> Any:
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(module), name)
    globals()[name] = value
    return value
