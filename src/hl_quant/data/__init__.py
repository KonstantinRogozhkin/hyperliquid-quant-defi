"""Market data layer package (shared WebSocket MarketDataBus & IPC snapshot store).

Re-exports resolve lazily (PEP 562): ``import hl_quant.data.market_data_bus`` must not load the
``httpx``-based borrow-rate / FX fetchers (ADR-003).
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from hl_quant.data.borrow_rates_public import (
        BorrowGateDecision,
        BorrowReserveState,
        clear_borrow_cache,
        evaluate_borrow_gate,
        fetch_defillama_borrow_rates,
        fetch_hypercore_borrow_reserves,
        fetch_live_borrow_reserves,
        parse_hypercore_borrow_reserve_states,
    )
    from hl_quant.data.fx_usdt_usdc import (
        USDT_QUOTED_CEX_VENUES,
        UsdtUsdcFxQuote,
        build_fx_quote_from_sources,
        clear_fx_cache,
        compute_fx_adjusted_basis_bps,
        fetch_usdt_usdc_fx_rate,
        normalize_cex_l2_book_to_usdc,
        normalize_usdt_price_to_usdc,
        resolve_usdt_per_usdc,
    )
    from hl_quant.data.market_data_bus import (
        HL_PUBLIC_WS_URL,
        BookSnapshot,
        MarketDataBus,
        MarketDataDaemon,
        MarketDataSnapshot,
        SharedMarketSnapshotStore,
        default_market_snapshot_path,
    )

_EXPORTS: dict[str, str] = {
    "BorrowGateDecision": "hl_quant.data.borrow_rates_public",
    "BorrowReserveState": "hl_quant.data.borrow_rates_public",
    "clear_borrow_cache": "hl_quant.data.borrow_rates_public",
    "evaluate_borrow_gate": "hl_quant.data.borrow_rates_public",
    "fetch_defillama_borrow_rates": "hl_quant.data.borrow_rates_public",
    "fetch_hypercore_borrow_reserves": "hl_quant.data.borrow_rates_public",
    "fetch_live_borrow_reserves": "hl_quant.data.borrow_rates_public",
    "parse_hypercore_borrow_reserve_states": "hl_quant.data.borrow_rates_public",
    "USDT_QUOTED_CEX_VENUES": "hl_quant.data.fx_usdt_usdc",
    "UsdtUsdcFxQuote": "hl_quant.data.fx_usdt_usdc",
    "build_fx_quote_from_sources": "hl_quant.data.fx_usdt_usdc",
    "clear_fx_cache": "hl_quant.data.fx_usdt_usdc",
    "compute_fx_adjusted_basis_bps": "hl_quant.data.fx_usdt_usdc",
    "fetch_usdt_usdc_fx_rate": "hl_quant.data.fx_usdt_usdc",
    "normalize_cex_l2_book_to_usdc": "hl_quant.data.fx_usdt_usdc",
    "normalize_usdt_price_to_usdc": "hl_quant.data.fx_usdt_usdc",
    "resolve_usdt_per_usdc": "hl_quant.data.fx_usdt_usdc",
    "HL_PUBLIC_WS_URL": "hl_quant.data.market_data_bus",
    "BookSnapshot": "hl_quant.data.market_data_bus",
    "MarketDataBus": "hl_quant.data.market_data_bus",
    "MarketDataDaemon": "hl_quant.data.market_data_bus",
    "MarketDataSnapshot": "hl_quant.data.market_data_bus",
    "SharedMarketSnapshotStore": "hl_quant.data.market_data_bus",
    "default_market_snapshot_path": "hl_quant.data.market_data_bus",
}

__all__ = [
    "HL_PUBLIC_WS_URL",
    "default_market_snapshot_path",
    "BookSnapshot",
    "MarketDataSnapshot",
    "SharedMarketSnapshotStore",
    "MarketDataBus",
    "MarketDataDaemon",
    "BorrowReserveState",
    "BorrowGateDecision",
    "clear_borrow_cache",
    "parse_hypercore_borrow_reserve_states",
    "evaluate_borrow_gate",
    "fetch_hypercore_borrow_reserves",
    "fetch_defillama_borrow_rates",
    "fetch_live_borrow_reserves",
    "USDT_QUOTED_CEX_VENUES",
    "UsdtUsdcFxQuote",
    "clear_fx_cache",
    "build_fx_quote_from_sources",
    "fetch_usdt_usdc_fx_rate",
    "resolve_usdt_per_usdc",
    "normalize_usdt_price_to_usdc",
    "compute_fx_adjusted_basis_bps",
    "normalize_cex_l2_book_to_usdc",
]


def __getattr__(name: str) -> Any:
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(module), name)
    globals()[name] = value
    return value
