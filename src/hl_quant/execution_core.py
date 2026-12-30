"""Backward-compatible re-export shim for :mod:`hl_quant.execution` (Architecture v2.1, ADR-001).

All execution orchestration and venue adapters now live in :mod:`hl_quant.execution`:
- :mod:`hl_quant.execution.core`: :class:`VenueAdapter`, :class:`ExecutionCore`,
  :func:`make_hl_status_envelope`, and shared helpers.
- :mod:`hl_quant.execution.adapters.paper_l2`: :class:`L2TopBook`, :class:`PaperL2QueueAdapter`.
- :mod:`hl_quant.execution.adapters.hl_testnet`: :class:`TestnetExecutorVenueAdapter`.

This module re-exports every public and test-imported symbol for 100% backward compatibility.
"""

from __future__ import annotations

from hl_quant.execution.adapters.dry_run import DryRunAdapter
from hl_quant.execution.adapters.hl_testnet import TestnetExecutorVenueAdapter
from hl_quant.execution.adapters.hl_testnet_sdk import HyperliquidTestnetSDKAdapter
from hl_quant.execution.adapters.paper_l2 import (
    L2TopBook,
    PaperL2QueueAdapter,
    _PaperRestingOrder as _PaperRestingOrder,
)
from hl_quant.execution.contracts import (
    TESTNET_API_URL,
    AccountSnapshot,
    AssetSpec,
    PlannedOrder,
    extract_hl_order_statuses,
    round_hl_price,
    round_hl_size,
    safe_int,
)
from hl_quant.execution.core import (
    ALLOWED_EXECUTION_MODES,
    IOC_NO_MATCH_ERROR,
    POST_ONLY_CROSS_ERROR,
    ExecutionCore,
    VenueAdapter,
    _CANCEL_GONE_ERROR as _CANCEL_GONE_ERROR,
    _CANCEL_GONE_MARKERS as _CANCEL_GONE_MARKERS,
    _CycleCloidAdapterProxy as _CycleCloidAdapterProxy,
    _ensure_testnet_pinned as _ensure_testnet_pinned,
    _make_cancel_envelope as _make_cancel_envelope,
    _opt_finite_float as _opt_finite_float,
    _record_ledger_outcome as _record_ledger_outcome,
    _record_ledger_submitted as _record_ledger_submitted,
    make_hl_status_envelope,
)
from hl_quant.execution.testnet.cycle.run import execute_rebalance_cycle
from hl_quant.hl_portfolio_netting import SleeveOrderIntent, execute_pretrade_netted_batch
from hl_quant.instrument_registry import (
    EligibilityPolicy,
    FactorSnapshot,
    FactorStore,
    InstrumentRegistry,
)
from hl_quant.risk.violations import RiskLimits
from hl_quant.order_ledger import (
    BootReconciliationReport,
    OrderEventType,
    OrderLedger,
    generate_cloid,
)

__all__ = [
    "ALLOWED_EXECUTION_MODES",
    "AccountSnapshot",
    "AssetSpec",
    "BootReconciliationReport",
    "DryRunAdapter",
    "EligibilityPolicy",
    "ExecutionCore",
    "FactorSnapshot",
    "FactorStore",
    "HyperliquidTestnetSDKAdapter",
    "IOC_NO_MATCH_ERROR",
    "InstrumentRegistry",
    "L2TopBook",
    "OrderEventType",
    "OrderLedger",
    "POST_ONLY_CROSS_ERROR",
    "PaperL2QueueAdapter",
    "PlannedOrder",
    "RiskLimits",
    "SleeveOrderIntent",
    "TESTNET_API_URL",
    "TestnetExecutorVenueAdapter",
    "VenueAdapter",
    "execute_pretrade_netted_batch",
    "execute_rebalance_cycle",
    "extract_hl_order_statuses",
    "generate_cloid",
    "make_hl_status_envelope",
    "round_hl_price",
    "round_hl_size",
    "safe_int",
]
