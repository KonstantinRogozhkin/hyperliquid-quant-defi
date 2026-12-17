"""Hyperliquid Testnet ALO rebalance executor (dry-run by default, hard-pinned to Testnet).

The logic behind ``scripts/analytics/run_hl_testnet_executor.py``:

- ``config``: env flags, default paper paths, target loading, transfer-error redaction;
- ``plan``: read targets, fetch the Testnet market, apply allowlists / liquidity / H6 / stop-loss gates;
- ``cycle``: adapter choice, HWM and capital-floor inputs, Spot->Perps transfer gate, rebalance, legs, report;
- ``core``: the v2.1 ``ExecutionCore`` + ``OrderLedger`` route of one rebalance cycle.
"""

from __future__ import annotations

from hl_quant.apps.testnet_executor.core import run_executor_with_v2_core
from hl_quant.apps.testnet_executor.cycle import execute_executor_plan
from hl_quant.apps.testnet_executor.plan import ExecutorPlan, build_executor_plan

__all__ = [
    "ExecutorPlan",
    "build_executor_plan",
    "execute_executor_plan",
    "run_executor_with_v2_core",
]
