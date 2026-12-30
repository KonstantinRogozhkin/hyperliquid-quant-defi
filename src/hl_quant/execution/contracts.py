"""Shared vocabulary of Testnet execution: endpoint, adapter protocol, order / account types and rounding.

Strategies, adapters and tools import these names from here, not from ``hl_testnet_executor`` (which re-exports
the same objects). Importing this module loads no network client, no exchange SDK and touches no file.

:data:`TESTNET_API_URL` is the only definition of the execution endpoint in the code base. It is a literal on
purpose: never read it from the environment, a config file or an argument (``SECURITY.md``, invariant 1).
"""

from __future__ import annotations

from typing import Any, Protocol

from hl_quant.execution.order_replies import extract_hl_order_statuses as extract_hl_order_statuses
from hl_quant.risk.precision import (
    round_hl_price as round_hl_price,
    round_hl_size as round_hl_size,
    safe_int as safe_int,
)
from hl_quant.risk.violations import (
    AccountSnapshot as AccountSnapshot,
    AssetSpec as AssetSpec,
    BookDepthUSD as BookDepthUSD,
    BookTop as BookTop,
    PlannedOrder as PlannedOrder,
)

TESTNET_API_URL = "https://api.hyperliquid-testnet.xyz"
TESTNET_INFO_URL = f"{TESTNET_API_URL}/info"


class ExchangeAdapter(Protocol):
    def place_alo_order(self, order: PlannedOrder) -> dict[str, Any]: ...
    def place_ioc_order(self, order: PlannedOrder) -> dict[str, Any]: ...
    def cancel_all_open_orders(self, open_orders: list[dict[str, Any]], *, fast: bool = False) -> list[dict[str, Any]]: ...
    def set_leverage(self, coin: str, leverage: int, *, is_cross: bool) -> dict[str, Any]: ...
