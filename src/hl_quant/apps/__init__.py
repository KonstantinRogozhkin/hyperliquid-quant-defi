"""Application runtime runners package (event-driven low-latency MM & execution plane).

Re-exports resolve lazily (PEP 562): importing any ``hl_quant.apps.<module>`` runs this file, and an eager import here
would load the MM engine and an HTTP client into every scheduled job.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from hl_quant.apps.inprocess_worker import (
        InProcessJobSpec,
        InProcessLoopRunner,
        InProcessRunResult,
        bus_health_probe,
        default_inprocess_job_specs,
        worker_watchdog_fast,
    )
    from hl_quant.apps.low_latency_runner import (
        LowLatencyExecutionRunner,
        LowLatencyRunnerConfig,
        LowLatencyTickReport,
        is_in_pre_settlement_window,
    )

_EXPORTS: dict[str, str] = {
    "InProcessJobSpec": "hl_quant.apps.inprocess_worker",
    "InProcessLoopRunner": "hl_quant.apps.inprocess_worker",
    "InProcessRunResult": "hl_quant.apps.inprocess_worker",
    "bus_health_probe": "hl_quant.apps.inprocess_worker",
    "default_inprocess_job_specs": "hl_quant.apps.inprocess_worker",
    "worker_watchdog_fast": "hl_quant.apps.inprocess_worker",
    "LowLatencyExecutionRunner": "hl_quant.apps.low_latency_runner",
    "LowLatencyRunnerConfig": "hl_quant.apps.low_latency_runner",
    "LowLatencyTickReport": "hl_quant.apps.low_latency_runner",
    "is_in_pre_settlement_window": "hl_quant.apps.low_latency_runner",
}

__all__ = [
    "LowLatencyRunnerConfig",
    "LowLatencyTickReport",
    "is_in_pre_settlement_window",
    "LowLatencyExecutionRunner",
    "InProcessJobSpec",
    "InProcessRunResult",
    "InProcessLoopRunner",
    "bus_health_probe",
    "worker_watchdog_fast",
    "default_inprocess_job_specs",
]


def __getattr__(name: str) -> Any:
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(module), name)
    globals()[name] = value
    return value
