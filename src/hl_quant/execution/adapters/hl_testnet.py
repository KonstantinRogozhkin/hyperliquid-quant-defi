"""Hard-pinned Hyperliquid Testnet venue adapter with OrderLedger dual-write (ADR-001).

Security contract:
- NEVER accepts a ``base_url`` parameter.
- Fails closed unless the wrapped adapter/exchange is hard-pinned to ``TESTNET_API_URL``.
- Enforces pure-``Alo`` batching on bulk placement and bulk modification.
- Dual-writes deterministic ``cloid`` order/fill/cancel lifecycle events into ``OrderLedger``.
"""

from __future__ import annotations

from dataclasses import replace
import time
from typing import Any

from hl_quant.execution.adapters.hl_testnet_sdk import HyperliquidTestnetSDKAdapter
from hl_quant.execution.contracts import TESTNET_API_URL, PlannedOrder, extract_hl_order_statuses, safe_int
from hl_quant.execution.core import (
    _CANCEL_GONE_MARKERS,
    _ensure_testnet_pinned,
    _record_ledger_outcome,
    _record_ledger_submitted,
)
from hl_quant.storage.order_ledger import OrderEventType, OrderLedger, generate_cloid


class TestnetExecutorVenueAdapter:
    """Thin fail-closed wrapper over :class:`HyperliquidTestnetSDKAdapter` with ``OrderLedger`` dual-write.

    Security contract:
    - NEVER accepts a ``base_url`` parameter.
    - Fails closed unless wrapped adapter/exchange is hard-pinned to ``TESTNET_API_URL``.
    - Enforces pure-``Alo`` invariant on :meth:`place_bulk_alo_orders`.
    """

    __test__ = False
    mode: str = "testnet_live"

    def __init__(
        self,
        inner: Any | None = None,
        *,
        private_key: str | None = None,
        account_address: str | None = None,
        require_agent_wallet: bool = False,
        ledger: OrderLedger | None = None,
        strategy_id: str = "testnet_core",
        namespace: str = "hl_v21",
    ) -> None:
        if inner is None:
            if not private_key or not account_address:
                raise ValueError(
                    "TestnetExecutorVenueAdapter requires either an injected Testnet adapter or (private_key, account_address)"
                )
            inner = HyperliquidTestnetSDKAdapter(
                private_key=private_key,
                account_address=account_address,
                require_agent_wallet=require_agent_wallet,
            )

        _ensure_testnet_pinned(inner, label="TestnetExecutorVenueAdapter")
        self._inner: Any = inner
        self.api_url: str = TESTNET_API_URL
        self.ledger: OrderLedger | None = ledger
        self.strategy_id: str = str(strategy_id)
        self.namespace: str = str(namespace)
        self._boot_ms: int = int(time.time() * 1000)
        self._cloid_seq: int = 0
        self._oid_index: dict[int, tuple[str, PlannedOrder]] = {}

    @property
    def is_agent_wallet(self) -> bool | None:
        val = getattr(self._inner, "is_agent_wallet", None)
        return bool(val) if val is not None else None

    def _ensure_order_cloid(self, order: PlannedOrder) -> PlannedOrder:
        if order.cloid:
            return order
        self._cloid_seq += 1
        cloid = generate_cloid(
            self.namespace,
            self.strategy_id,
            order.coin,
            order.side,
            f"auto_{self._boot_ms}_{self._cloid_seq}",
            leg_index=order.child_index,
        )
        return replace(order, cloid=cloid)

    def _record_submitted(self, order: PlannedOrder, *, ts_ms: int) -> None:
        _record_ledger_submitted(
            self.ledger,
            venue=self.mode,
            strategy_id=self.strategy_id,
            order=order,
            ts_ms=ts_ms,
        )

    def _record_response_outcome(self, order: PlannedOrder, rec: dict[str, Any], *, ts_ms: int) -> None:
        _record_ledger_outcome(
            self.ledger,
            venue=self.mode,
            strategy_id=self.strategy_id,
            order=order,
            rec=rec,
            ts_ms=ts_ms,
            oid_index=self._oid_index,
        )

    def place_alo_order(self, order: PlannedOrder) -> dict[str, Any]:
        ord_c = self._ensure_order_cloid(order)
        ts_ms = int(time.time() * 1000)
        self._record_submitted(ord_c, ts_ms=ts_ms)
        rec = self._inner.place_alo_order(ord_c)
        self._record_response_outcome(ord_c, rec, ts_ms=ts_ms)
        return rec

    def place_bulk_alo_orders(self, orders: list[PlannedOrder]) -> list[dict[str, Any]]:
        if not orders:
            return []
        if any(str(o.tif) != "Alo" for o in orders):
            raise ValueError(
                "place_bulk_alo_orders requires a pure ALO batch (mixing GTC/IOC forfeits HyperCore mempool priority)"
            )
        ts_ms = int(time.time() * 1000)
        with_cloids = [self._ensure_order_cloid(o) for o in orders]
        for ord_c in with_cloids:
            self._record_submitted(ord_c, ts_ms=ts_ms)
        if hasattr(self._inner, "place_bulk_alo_orders"):
            recs = self._inner.place_bulk_alo_orders(with_cloids)
        else:
            recs = [self._inner.place_alo_order(o) for o in with_cloids]
        for ord_c, rec in zip(with_cloids, recs, strict=False):
            self._record_response_outcome(ord_c, rec, ts_ms=ts_ms)
        return recs

    def modify_bulk_alo_orders(self, modifications: list[tuple[int, PlannedOrder]]) -> list[dict[str, Any]]:
        if not modifications:
            return []
        if any(str(o.tif) != "Alo" for _, o in modifications):
            raise ValueError("modify_bulk_alo_orders requires pure ALO orders")
        ts_ms = int(time.time() * 1000)
        prepped: list[tuple[int, PlannedOrder]] = [(int(oid), self._ensure_order_cloid(o)) for oid, o in modifications]
        for _old_oid, ord_c in prepped:
            self._record_submitted(ord_c, ts_ms=ts_ms)
        recs = self._inner.modify_bulk_alo_orders(prepped)
        for (old_oid, ord_c), rec in zip(prepped, recs, strict=False):
            confirmed_replaced = False
            if isinstance(rec, dict) and not rec.get("error"):
                statuses, err_msg = extract_hl_order_statuses(rec.get("response"))
                if err_msg is None and statuses:
                    st0 = statuses[0]
                    confirmed_replaced = isinstance(st0, dict) and ("resting" in st0 or "filled" in st0)
            if confirmed_replaced:
                prev = self._oid_index.pop(old_oid, None)
                if prev is not None and self.ledger is not None:
                    prev_cloid, prev_ord = prev
                    self.ledger.append_event(
                        OrderEventType.ORDER_CANCELLED,
                        cloid=prev_cloid,
                        venue=self.mode,
                        strategy_id=self.strategy_id,
                        coin=prev_ord.coin,
                        side=prev_ord.side,
                        tif=prev_ord.tif,
                        reduce_only=prev_ord.reduce_only,
                        oid=old_oid,
                        limit_px=prev_ord.limit_px,
                        order_sz=prev_ord.sz,
                        payload={"reason": "modify_replace"},
                        ts_ms=ts_ms,
                    )
            self._record_response_outcome(ord_c, rec, ts_ms=ts_ms)
        return recs

    def place_ioc_order(self, order: PlannedOrder) -> dict[str, Any]:
        ord_c = self._ensure_order_cloid(replace(order, tif="Ioc"))
        ts_ms = int(time.time() * 1000)
        self._record_submitted(ord_c, ts_ms=ts_ms)
        rec = self._inner.place_ioc_order(ord_c)
        self._record_response_outcome(ord_c, rec, ts_ms=ts_ms)
        return rec

    def cancel_all_open_orders(
        self,
        open_orders: list[dict[str, Any]],
        *,
        fast: bool = False,
    ) -> list[dict[str, Any]]:
        recs = self._inner.cancel_all_open_orders(open_orders, fast=fast)
        if self.ledger is None or not recs:
            return recs

        ts_ms = int(time.time() * 1000)
        cloid_by_oid: dict[int, tuple[str, str]] = {}
        for oo in open_orders:
            if not isinstance(oo, dict):
                continue
            oid_v = safe_int(oo.get("oid"))
            cloid_v = str(oo.get("cloid") or "").strip()
            coin_v = str(oo.get("coin") or "").strip()
            if oid_v is not None and cloid_v:
                cloid_by_oid[oid_v] = (cloid_v, coin_v)

        for rec in recs:
            if not isinstance(rec, dict) or rec.get("error"):
                continue
            reqs = (
                rec["requests"]
                if isinstance(rec.get("requests"), list)
                else [{"coin": rec.get("coin"), "oid": rec.get("oid")}]
            )
            statuses, err_msg = extract_hl_order_statuses(rec.get("response"))
            if err_msg is not None:
                continue
            for idx, req in enumerate(reqs):
                st = statuses[idx] if idx < len(statuses) else None
                ok_cancel = st == "success" or (
                    isinstance(st, dict)
                    and st.get("error")
                    and any(m in str(st.get("error")).lower() for m in _CANCEL_GONE_MARKERS)
                )
                if not ok_cancel:
                    continue
                oid_v = safe_int((req or {}).get("oid"))
                coin_v = str((req or {}).get("coin") or "")
                tracked = self._oid_index.pop(oid_v, None) if oid_v is not None else None
                if tracked is not None:
                    t_cloid, t_ord = tracked
                    self.ledger.append_event(
                        OrderEventType.ORDER_CANCELLED,
                        cloid=t_cloid,
                        venue=self.mode,
                        strategy_id=self.strategy_id,
                        coin=t_ord.coin,
                        side=t_ord.side,
                        tif=t_ord.tif,
                        reduce_only=t_ord.reduce_only,
                        oid=oid_v,
                        limit_px=t_ord.limit_px,
                        order_sz=t_ord.sz,
                        payload={"fast": bool(fast), "status": st},
                        ts_ms=ts_ms,
                    )
                elif oid_v is not None and oid_v in cloid_by_oid:
                    c_cloid, c_coin = cloid_by_oid[oid_v]
                    self.ledger.append_event(
                        OrderEventType.ORDER_CANCELLED,
                        cloid=c_cloid,
                        venue=self.mode,
                        strategy_id=self.strategy_id,
                        coin=c_coin or coin_v,
                        side="",
                        tif="Alo",
                        oid=oid_v,
                        payload={"fast": bool(fast), "status": st},
                        ts_ms=ts_ms,
                    )
        return recs

    def set_leverage(self, coin: str, leverage: int, *, is_cross: bool) -> dict[str, Any]:
        return self._inner.set_leverage(coin, leverage, is_cross=is_cross)


__all__ = [
    "TestnetExecutorVenueAdapter",
]
