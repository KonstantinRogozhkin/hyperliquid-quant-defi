"""Backward-compatible re-export shim for ``hl_quant.storage.order_ledger``."""

from __future__ import annotations

import sys
import types
from typing import Any

from hl_quant.domain import contracts as _contracts
from hl_quant.storage import order_ledger as _order_ledger
from hl_quant.storage.order_ledger import (
    _SCHEMA_SQL as _SCHEMA_SQL,
    NON_TERMINAL_STATES,
    BootReconciliationReport,
    OrderEventType,
    OrderLedger,
    OrderRecord,
    OrderState,
    _fold_rows as _fold_rows,
    default_order_ledger_path,
    fill_dedup_key,
    generate_cloid,
)

__all__ = [
    "OrderState",
    "NON_TERMINAL_STATES",
    "OrderEventType",
    "generate_cloid",
    "fill_dedup_key",
    "OrderRecord",
    "BootReconciliationReport",
    "default_order_ledger_path",
    "OrderLedger",
]


class _OrderLedgerShim(types.ModuleType):
    _forward_targets: tuple[types.ModuleType, ...] = (_order_ledger, _contracts)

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


sys.modules[__name__].__class__ = _OrderLedgerShim
