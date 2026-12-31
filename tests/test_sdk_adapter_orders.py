"""The arguments ``HyperliquidTestnetSDKAdapter`` gives the SDK for every order type, with and without a client id."""

from __future__ import annotations

from typing import Any

import pytest

from hl_quant.execution.adapters.hl_testnet_sdk import HyperliquidTestnetSDKAdapter
from hl_quant.execution.contracts import PlannedOrder

CLOID = "0x" + "ab" * 16


class _Exchange:
    """Records ``order`` calls; an old SDK rejects the ``cloid`` keyword with ``TypeError``."""

    def __init__(self, *, accepts_cloid: bool) -> None:
        self.accepts_cloid = accepts_cloid
        self.calls: list[dict[str, Any]] = []

    def order(self, **kwargs: Any) -> dict[str, Any]:
        if "cloid" in kwargs and not self.accepts_cloid:
            raise TypeError("unexpected keyword argument 'cloid'")
        self.calls.append(kwargs)
        return {"status": "ok"}


@pytest.mark.parametrize("reduce_only", [True, False])
@pytest.mark.parametrize("side", ["buy", "sell"])
@pytest.mark.parametrize(("cloid", "accepts_cloid"), [(None, True), (CLOID, True), (CLOID, False)])
@pytest.mark.parametrize(("method", "tif"), [("place_alo_order", "Alo"), ("place_ioc_order", "Ioc")])
def test_every_order_path_keeps_side_size_price_and_reduce_only(
    method: str, tif: str, cloid: str | None, accepts_cloid: bool, side: str, reduce_only: bool
) -> None:
    pytest.importorskip("hyperliquid")
    adapter = HyperliquidTestnetSDKAdapter.__new__(HyperliquidTestnetSDKAdapter)
    exchange = _Exchange(accepts_cloid=accepts_cloid)
    adapter._exchange = exchange
    order = PlannedOrder(
        coin="ETH", side=side, sz=0.5, limit_px=3_000.0, notional_usd=1_500.0, reduce_only=reduce_only, cloid=cloid
    )

    getattr(adapter, method)(order)

    (call,) = exchange.calls
    assert ("cloid" in call) == (cloid is not None and accepts_cloid)
    call.pop("cloid", None)
    assert call == {
        "name": "ETH",
        "is_buy": side == "buy",
        "sz": 0.5,
        "limit_px": 3_000.0,
        "order_type": {"limit": {"tif": tif}},
        "reduce_only": reduce_only,
    }
