"""Low-latency runner daemon: the logic behind ``scripts/ops/run_hl_low_latency_runner.py``.

- ``shadow_ledger``: offline shadow / paper ``OrderLedger`` recorder and state-file helpers;
- ``daemon``: YAML config defaults, one snapshot tick, fail-closed execution-core choice, the polling loop.
"""

from __future__ import annotations

from hl_quant.apps.low_latency_daemon.daemon import (
    load_low_latency_config_from_yaml,
    run_low_latency_daemon,
    run_low_latency_once,
)

__all__ = ["load_low_latency_config_from_yaml", "run_low_latency_daemon", "run_low_latency_once"]
