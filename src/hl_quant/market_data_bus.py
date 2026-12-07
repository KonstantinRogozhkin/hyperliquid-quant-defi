"""Backward-compatible re-export shim for ``hl_quant.data.market_data_bus``."""

from __future__ import annotations

import sys
import types
from typing import Any

from hl_quant.data import market_data_bus as _market_data_bus
from hl_quant.data.market_data_bus import (
    HL_PUBLIC_WS_URL,
    BookSnapshot,
    MarketDataBus,
    MarketDataDaemon,
    MarketDataSnapshot,
    SharedMarketSnapshotStore,
    _atomic_write_json as _atomic_write_json,
    default_market_snapshot_path,
)

__all__ = [
    "HL_PUBLIC_WS_URL",
    "default_market_snapshot_path",
    "BookSnapshot",
    "MarketDataSnapshot",
    "SharedMarketSnapshotStore",
    "MarketDataBus",
    "MarketDataDaemon",
]


class _MarketDataBusShim(types.ModuleType):
    _forward_targets: tuple[types.ModuleType, ...] = (_market_data_bus,)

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


sys.modules[__name__].__class__ = _MarketDataBusShim
