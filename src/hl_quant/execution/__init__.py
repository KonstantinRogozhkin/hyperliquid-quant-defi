"""Modular ExecutionCore orchestration and venue adapters (Architecture v2.1, ADR-001)."""

from __future__ import annotations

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
