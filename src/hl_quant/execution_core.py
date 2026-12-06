"""Unified ExecutionCore and VenueAdapter layer (Architecture v2.1, ADR-001).

Provides a single venue-agnostic execution surface across L2 queue-priority paper simulation
(:class:`PaperL2QueueAdapter`) and hard-pinned Hyperliquid Testnet execution
(:class:`TestnetExecutorVenueAdapter`), wiring:

- :class:`~hl_quant.instrument_registry.InstrumentRegistry` (unified paper/live eligibility
  filtering eliminating universe drift such as ``WLFI``);
- :class:`~hl_quant.instrument_registry.FactorStore` (canonical risk & microstructure factors);
- :class:`~hl_quant.order_ledger.OrderLedger` (append-only SQLite WAL event persistence,
  deterministic 128-bit ``cloid`` generation, fill deduplication, and fail-closed
  ``reconcile_on_boot()``);
- :mod:`~hl_quant.hl_testnet_executor` (verified kill-switch, circuit-breaker, STP, EXEC-10,
  two-leg sequential ALO->IOC, and regulatory ``surveillance_meta`` pipeline).

Security invariants:
- ``TESTNET_API_URL = "https://api.hyperliquid-testnet.xyz"`` remains strictly hard-pinned.
- :class:`TestnetExecutorVenueAdapter` never accepts a ``base_url`` parameter and fails closed
  if any wrapped adapter/exchange points away from ``TESTNET_API_URL``.
- :class:`ExecutionCore` refuses unknown/non-testnet live venues.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from pathlib import Path
import time
from typing import Any, Protocol, runtime_checkable

from hl_quant.hl_portfolio_netting import SleeveOrderIntent, execute_pretrade_netted_batch
from hl_quant.hl_testnet_executor import (
    AccountSnapshot,
    AssetSpec,
    DryRunAdapter,
    HyperliquidTestnetSDKAdapter,
    PlannedOrder,
    RiskLimits,
    TESTNET_API_URL,
    execute_rebalance_cycle,
    extract_hl_order_statuses,
    round_hl_price,
    round_hl_size,
    safe_int,
)
from hl_quant.instrument_registry import (
    EligibilityPolicy,
    FactorSnapshot,
    FactorStore,
    InstrumentRegistry,
)
from hl_quant.order_ledger import (
    BootReconciliationReport,
    OrderEventType,
    OrderLedger,
    generate_cloid,
)

ALLOWED_EXECUTION_MODES: frozenset[str] = frozenset({"paper_l2", "dry_run", "testnet_live"})
POST_ONLY_CROSS_ERROR = "Post only order would have immediately matched"
IOC_NO_MATCH_ERROR = "Order could not immediately match against any resting orders."
_CANCEL_GONE_ERROR = "Order was never placed, already canceled, or filled"
_CANCEL_GONE_MARKERS = ("already canceled", "already cancelled", "filled", "never placed")


# --------------------------------------------------------------------------- Canonical Protocol & Envelope


@runtime_checkable
class VenueAdapter(Protocol):
    """Unified venue interface shared across paper L2 simulation and live Testnet execution."""

    mode: str
    is_agent_wallet: bool | None

    def place_alo_order(self, order: PlannedOrder) -> dict[str, Any]: ...

    def place_bulk_alo_orders(self, orders: list[PlannedOrder]) -> list[dict[str, Any]]: ...

    def modify_bulk_alo_orders(self, modifications: list[tuple[int, PlannedOrder]]) -> list[dict[str, Any]]: ...

    def place_ioc_order(self, order: PlannedOrder) -> dict[str, Any]: ...

    def cancel_all_open_orders(
        self,
        open_orders: list[dict[str, Any]],
        *,
        fast: bool = False,
    ) -> list[dict[str, Any]]: ...

    def set_leverage(self, coin: str, leverage: int, *, is_cross: bool) -> dict[str, Any]: ...


def make_hl_status_envelope(
    mode: str,
    order: PlannedOrder,
    status_payload: dict[str, Any],
) -> dict[str, Any]:
    """Build a canonical Hyperliquid order response envelope compatible with ``hl_testnet_executor`` helpers."""
    return {
        "mode": str(mode),
        "order": order.to_dict(),
        "response": {
            "status": "ok",
            "response": {
                "type": "order",
                "data": {
                    "statuses": [status_payload],
                },
            },
        },
    }


def _make_cancel_envelope(
    mode: str,
    *,
    coin: str,
    oid: int | None,
    fast: bool,
    status_payload: Any,
    cloid: str | None = None,
) -> dict[str, Any]:
    rec: dict[str, Any] = {
        "mode": str(mode),
        "fast": bool(fast),
        "coin": str(coin),
        "oid": oid,
        "status": "ok",
        "response": {
            "status": "ok",
            "response": {
                "type": "cancel",
                "data": {
                    "statuses": [status_payload],
                },
            },
        },
    }
    if cloid is not None:
        rec["cloid"] = cloid
    return rec


def _opt_finite_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _record_ledger_submitted(
    ledger: OrderLedger | None,
    *,
    venue: str,
    strategy_id: str,
    order: PlannedOrder,
    ts_ms: int,
) -> None:
    if ledger is None or not order.cloid:
        return
    ledger.append_event(
        OrderEventType.ORDER_SUBMITTED,
        cloid=order.cloid,
        venue=venue,
        strategy_id=strategy_id,
        coin=order.coin,
        side=order.side,
        tif=order.tif,
        reduce_only=order.reduce_only,
        limit_px=order.limit_px,
        order_sz=order.sz,
        ts_ms=ts_ms,
    )


def _record_ledger_outcome(
    ledger: OrderLedger | None,
    *,
    venue: str,
    strategy_id: str,
    order: PlannedOrder,
    rec: dict[str, Any],
    ts_ms: int,
    oid_index: dict[int, tuple[str, PlannedOrder]] | None = None,
) -> None:
    if ledger is None or not order.cloid:
        return
    if not isinstance(rec, dict) or rec.get("status") == "err" or rec.get("error"):
        ledger.append_event(
            OrderEventType.ORDER_REJECTED,
            cloid=order.cloid,
            venue=venue,
            strategy_id=strategy_id,
            coin=order.coin,
            side=order.side,
            tif=order.tif,
            reduce_only=order.reduce_only,
            limit_px=order.limit_px,
            order_sz=order.sz,
            payload={"response": rec},
            ts_ms=ts_ms,
        )
        return

    statuses, err_msg = extract_hl_order_statuses(rec.get("response"))
    if err_msg is not None:
        ledger.append_event(
            OrderEventType.ORDER_REJECTED,
            cloid=order.cloid,
            venue=venue,
            strategy_id=strategy_id,
            coin=order.coin,
            side=order.side,
            tif=order.tif,
            reduce_only=order.reduce_only,
            limit_px=order.limit_px,
            order_sz=order.sz,
            payload={"error": err_msg},
            ts_ms=ts_ms,
        )
        return

    for st in statuses:
        if not isinstance(st, dict):
            continue
        if isinstance(st.get("resting"), dict):
            oid = safe_int(st["resting"].get("oid"))
            if oid is not None and oid_index is not None:
                oid_index[oid] = (order.cloid, order)
            ledger.append_event(
                OrderEventType.ORDER_ACK_RESTING,
                cloid=order.cloid,
                venue=venue,
                strategy_id=strategy_id,
                coin=order.coin,
                side=order.side,
                tif=order.tif,
                reduce_only=order.reduce_only,
                oid=oid,
                limit_px=order.limit_px,
                order_sz=order.sz,
                payload=st,
                ts_ms=ts_ms,
            )
        elif isinstance(st.get("filled"), dict):
            f_info = st["filled"]
            oid = safe_int(f_info.get("oid"))
            fill_sz = _opt_finite_float(f_info.get("totalSz")) or 0.0
            avg_px = _opt_finite_float(f_info.get("avgPx")) or float(order.limit_px)
            if fill_sz > 0.0:
                complete = fill_sz >= order.sz - 1e-9
                ledger.record_fill(
                    cloid=order.cloid,
                    venue=venue,
                    strategy_id=strategy_id,
                    coin=order.coin,
                    side=order.side,
                    fill_sz=fill_sz,
                    fill_px=avg_px,
                    oid=oid,
                    tid=f_info.get("tid"),
                    raw_fill=f_info,
                    is_complete=complete,
                    ts_ms=ts_ms,
                )
                if order.tif == "Ioc" and not complete:
                    ledger.append_event(
                        OrderEventType.ORDER_CANCELLED,
                        cloid=order.cloid,
                        venue=venue,
                        strategy_id=strategy_id,
                        coin=order.coin,
                        side=order.side,
                        tif=order.tif,
                        reduce_only=order.reduce_only,
                        oid=oid,
                        limit_px=order.limit_px,
                        order_sz=order.sz,
                        payload={"reason": "ioc_unfilled_remainder_cancelled"},
                        ts_ms=ts_ms,
                    )
        elif st.get("error"):
            ledger.append_event(
                OrderEventType.ORDER_REJECTED,
                cloid=order.cloid,
                venue=venue,
                strategy_id=strategy_id,
                coin=order.coin,
                side=order.side,
                tif=order.tif,
                reduce_only=order.reduce_only,
                limit_px=order.limit_px,
                order_sz=order.sz,
                payload={"error": st.get("error")},
                ts_ms=ts_ms,
            )


def _ensure_testnet_pinned(target: Any, *, label: str) -> None:
    """Fail closed if a live Testnet adapter or its SDK exchange points away from ``TESTNET_API_URL``."""
    api_url = str(getattr(target, "api_url", TESTNET_API_URL) or "")
    if api_url != TESTNET_API_URL:
        raise ValueError(f"{label} is hard-pinned to {TESTNET_API_URL} (got api_url={api_url!r})")
    exch = getattr(target, "_exchange", None)
    if exch is not None:
        exch_base = getattr(exch, "base_url", None)
        if exch_base is not None and str(exch_base) != TESTNET_API_URL:
            raise ValueError(f"{label} exchange base_url is hard-pinned to {TESTNET_API_URL} (got {exch_base!r})")


# --------------------------------------------------------------------------- L2 Queue-Priority Paper Venue


@dataclass(frozen=True, slots=True)
class L2TopBook:
    """Point-in-time L2 top-of-book & depth snapshot for :class:`PaperL2QueueAdapter`."""

    coin: str
    best_bid: float
    best_ask: float
    bid_usd1: float
    ask_usd1: float
    top5_depth_usd: float
    ts_ms: int = 0
    impact_eta: float = 0.5
    impact_coeff_bps: float = 15.0


@dataclass(slots=True)
class _PaperRestingOrder:
    oid: int
    cloid: str
    coin: str
    side: str
    limit_px: float
    orig_sz: float
    remaining_sz: float
    filled_sz: float
    queue_ahead_usd: float
    reduce_only: bool
    tif: str
    created_ms: int
    updated_ms: int


class PaperL2QueueAdapter:
    """Stateful L2 queue-priority paper venue adapter implementing :class:`VenueAdapter`.

    Reuses Hyperliquid precision rules (:func:`round_hl_price`, :func:`round_hl_size`),
    pure-ALO batch enforcement, post-only crossing rejections (triggering 1-tick passive retry
    in ``_submit_alo_orders``), L2 queue depletion with partial fills, and concave-impact IOC
    sweeps bounded by ``order.limit_px``.
    """

    mode: str = "paper_l2"
    is_agent_wallet: bool | None = None

    def __init__(
        self,
        *,
        initial_equity_usd: float = 100_000.0,
        maker_fee_bps: float = 1.5,
        taker_fee_bps: float = 4.5,
        meta: dict[str, AssetSpec] | None = None,
        ledger: OrderLedger | None = None,
        strategy_id: str = "paper_core",
        books: dict[str, L2TopBook] | None = None,
    ) -> None:
        eq = float(initial_equity_usd)
        if not math.isfinite(eq) or eq <= 0.0:
            raise ValueError(f"initial_equity_usd must be finite and positive, got {initial_equity_usd!r}")
        self.initial_equity_usd: float = eq
        self.cash_usd: float = eq
        self.realized_pnl_usd: float = 0.0
        self.fees_paid_usd: float = 0.0
        self.maker_fee_bps: float = max(0.0, float(maker_fee_bps))
        self.taker_fee_bps: float = max(0.0, float(taker_fee_bps))
        self.meta: dict[str, AssetSpec] = dict(meta or {})
        self.ledger: OrderLedger | None = ledger
        self.strategy_id: str = str(strategy_id)
        self.books: dict[str, L2TopBook] = {}
        if books:
            self.update_books(books)

        self._resting_orders: dict[int, _PaperRestingOrder] = {}
        self.positions: dict[str, float] = {}
        self.entry_prices: dict[str, float] = {}
        self.leverage_by_coin: dict[str, tuple[str, int]] = {}
        self.fills: list[dict[str, Any]] = []
        self._next_oid: int = 1
        self._next_tid: int = 1
        self._cloid_seq: int = 0

    @property
    def resting_orders(self) -> dict[int, _PaperRestingOrder]:
        return dict(self._resting_orders)

    @property
    def equity_usd(self) -> float:
        upnl = 0.0
        for coin, sz in self.positions.items():
            if abs(sz) <= 1e-12:
                continue
            mark = self._mark_px(coin)
            entry = self.entry_prices.get(coin, mark)
            upnl += sz * (mark - entry)
        return self.cash_usd + upnl

    def _mark_px(self, coin: str) -> float:
        book = self.books.get(coin)
        if book is not None and book.best_bid > 0.0 and book.best_ask >= book.best_bid:
            return 0.5 * (book.best_bid + book.best_ask)
        return self.entry_prices.get(coin, 0.0)

    def _now_ms(self, coin: str | None = None, ts_ms: int | None = None) -> int:
        if ts_ms is not None and int(ts_ms) > 0:
            return int(ts_ms)
        if coin is not None:
            book = self.books.get(coin)
            if book is not None and book.ts_ms > 0:
                return int(book.ts_ms)
        max_book_ts = max((b.ts_ms for b in self.books.values() if b.ts_ms > 0), default=0)
        return int(max_book_ts) if max_book_ts > 0 else int(time.time() * 1000)

    def _alloc_oid(self) -> int:
        oid = self._next_oid
        self._next_oid += 1
        return oid

    def _alloc_tid(self) -> int:
        tid = self._next_tid
        self._next_tid += 1
        return tid

    def _resolve_cloid(self, order: PlannedOrder, *, force_fresh: bool = False) -> str:
        if order.cloid and not force_fresh:
            return str(order.cloid)
        self._cloid_seq += 1
        return generate_cloid(
            "paper_l2",
            self.strategy_id,
            order.coin,
            order.side,
            f"seq_{self._cloid_seq}",
            leg_index=order.child_index,
        )

    def _round_order(self, order: PlannedOrder, *, is_ioc: bool = False) -> tuple[float, float]:
        side = str(order.side or "").strip().lower()
        if side not in {"buy", "sell"}:
            raise ValueError(f"Unsupported order side {order.side!r}")
        raw_px = float(order.limit_px)
        raw_sz = float(order.sz)
        if not (math.isfinite(raw_px) and raw_px > 0.0):
            raise ValueError(f"Order limit_px must be finite and positive, got {order.limit_px!r}")
        if not (math.isfinite(raw_sz) and raw_sz > 0.0):
            raise ValueError(f"Order sz must be finite and positive, got {order.sz!r}")
        spec = self.meta.get(order.coin)
        if spec is None:
            return raw_px, raw_sz
        if is_ioc:
            # Keep collar price as supplied (or IOC-rounded), and always respect sz_decimals on size.
            return raw_px, round_hl_size(raw_sz, spec.sz_decimals)
        return round_hl_price(raw_px, spec.sz_decimals, side=side), round_hl_size(raw_sz, spec.sz_decimals)

    def _apply_fill_accounting(
        self,
        *,
        coin: str,
        side: str,
        fill_sz: float,
        fill_px: float,
        fee_bps: float,
    ) -> float:
        """Update perp position, average entry price, realized PnL, cash, and return fee_usd."""
        signed_fill = fill_sz if side == "buy" else -fill_sz
        fee_usd = abs(fill_sz * fill_px) * (fee_bps * 1e-4)
        old_sz = self.positions.get(coin, 0.0)
        old_entry = self.entry_prices.get(coin, fill_px)

        realized = 0.0
        if abs(old_sz) <= 1e-12:
            new_sz = signed_fill
            self.positions[coin] = new_sz
            self.entry_prices[coin] = fill_px
        elif (old_sz > 0.0 and signed_fill > 0.0) or (old_sz < 0.0 and signed_fill < 0.0):
            new_sz = old_sz + signed_fill
            self.positions[coin] = new_sz
            self.entry_prices[coin] = (abs(old_sz) * old_entry + fill_sz * fill_px) / abs(new_sz)
        else:
            closed_sz = min(abs(old_sz), fill_sz)
            if old_sz > 0.0:
                realized = closed_sz * (fill_px - old_entry)
            else:
                realized = closed_sz * (old_entry - fill_px)
            new_sz = old_sz + signed_fill
            if abs(new_sz) <= 1e-12:
                self.positions.pop(coin, None)
                self.entry_prices.pop(coin, None)
            elif (old_sz > 0.0 and new_sz < 0.0) or (old_sz < 0.0 and new_sz > 0.0):
                self.positions[coin] = new_sz
                self.entry_prices[coin] = fill_px
            else:
                self.positions[coin] = new_sz

        self.realized_pnl_usd += realized
        self.fees_paid_usd += fee_usd
        self.cash_usd += realized - fee_usd
        return fee_usd

    def update_book(self, book: L2TopBook) -> None:
        self.books[book.coin] = book

    def update_books(self, books: dict[str, L2TopBook]) -> None:
        for coin, book in books.items():
            self.books[book.coin or coin] = book

    def _alo_would_cross(self, coin: str, side: str, px: float) -> bool:
        book = self.books.get(coin)
        if book is None or not (book.best_bid > 0.0 and book.best_ask >= book.best_bid):
            return False
        if side == "buy":
            return px >= book.best_ask
        return px <= book.best_bid

    def _place_alo_internal(
        self,
        order: PlannedOrder,
        *,
        force_fresh_cloid: bool = False,
    ) -> tuple[dict[str, Any], int | None]:
        if str(order.tif) != "Alo":
            raise ValueError(f"place_alo_order requires tif='Alo', got {order.tif!r}")
        px, sz = self._round_order(order, is_ioc=False)
        side = order.side.lower()
        ts_ms = self._now_ms(order.coin)
        eff_cloid = self._resolve_cloid(order, force_fresh=force_fresh_cloid)
        eff_order = replace(
            order,
            side=side,
            limit_px=px,
            sz=sz,
            notional_usd=round(px * sz, 2),
            tif="Alo",
            cloid=eff_cloid if order.cloid is not None else None,
        )

        if sz <= 0.0:
            err = "Order has zero size after rounding"
            if self.ledger is not None:
                self.ledger.append_event(
                    OrderEventType.ORDER_SUBMITTED,
                    cloid=eff_cloid,
                    venue=self.mode,
                    strategy_id=self.strategy_id,
                    coin=order.coin,
                    side=side,
                    tif="Alo",
                    reduce_only=order.reduce_only,
                    limit_px=px,
                    order_sz=sz,
                    ts_ms=ts_ms,
                )
                self.ledger.append_event(
                    OrderEventType.ORDER_REJECTED,
                    cloid=eff_cloid,
                    venue=self.mode,
                    strategy_id=self.strategy_id,
                    coin=order.coin,
                    side=side,
                    tif="Alo",
                    reduce_only=order.reduce_only,
                    limit_px=px,
                    order_sz=sz,
                    payload={"error": err},
                    ts_ms=ts_ms,
                )
            return make_hl_status_envelope(self.mode, eff_order, {"error": err}), None

        if self._alo_would_cross(order.coin, side, px):
            if self.ledger is not None:
                self.ledger.append_event(
                    OrderEventType.ORDER_SUBMITTED,
                    cloid=eff_cloid,
                    venue=self.mode,
                    strategy_id=self.strategy_id,
                    coin=order.coin,
                    side=side,
                    tif="Alo",
                    reduce_only=order.reduce_only,
                    limit_px=px,
                    order_sz=sz,
                    ts_ms=ts_ms,
                )
                self.ledger.append_event(
                    OrderEventType.ORDER_REJECTED,
                    cloid=eff_cloid,
                    venue=self.mode,
                    strategy_id=self.strategy_id,
                    coin=order.coin,
                    side=side,
                    tif="Alo",
                    reduce_only=order.reduce_only,
                    limit_px=px,
                    order_sz=sz,
                    payload={"error": POST_ONLY_CROSS_ERROR},
                    ts_ms=ts_ms,
                )
            return make_hl_status_envelope(self.mode, eff_order, {"error": POST_ONLY_CROSS_ERROR}), None

        oid = self._alloc_oid()
        book = self.books.get(order.coin)
        queue_ahead = 0.0
        if book is not None:
            queue_ahead = max(0.0, float(book.bid_usd1 if side == "buy" else book.ask_usd1))

        self._resting_orders[oid] = _PaperRestingOrder(
            oid=oid,
            cloid=eff_cloid,
            coin=order.coin,
            side=side,
            limit_px=px,
            orig_sz=sz,
            remaining_sz=sz,
            filled_sz=0.0,
            queue_ahead_usd=queue_ahead,
            reduce_only=bool(order.reduce_only),
            tif="Alo",
            created_ms=ts_ms,
            updated_ms=ts_ms,
        )

        if self.ledger is not None:
            self.ledger.append_event(
                OrderEventType.ORDER_SUBMITTED,
                cloid=eff_cloid,
                venue=self.mode,
                strategy_id=self.strategy_id,
                coin=order.coin,
                side=side,
                tif="Alo",
                reduce_only=order.reduce_only,
                oid=oid,
                limit_px=px,
                order_sz=sz,
                ts_ms=ts_ms,
            )
            self.ledger.append_event(
                OrderEventType.ORDER_ACK_RESTING,
                cloid=eff_cloid,
                venue=self.mode,
                strategy_id=self.strategy_id,
                coin=order.coin,
                side=side,
                tif="Alo",
                reduce_only=order.reduce_only,
                oid=oid,
                limit_px=px,
                order_sz=sz,
                payload={"queue_ahead_usd": round(queue_ahead, 4)},
                ts_ms=ts_ms,
            )

        return make_hl_status_envelope(self.mode, eff_order, {"resting": {"oid": oid}}), oid

    def place_alo_order(self, order: PlannedOrder) -> dict[str, Any]:
        env, _ = self._place_alo_internal(order)
        return env

    def place_bulk_alo_orders(self, orders: list[PlannedOrder]) -> list[dict[str, Any]]:
        if not orders:
            return []
        if any(str(o.tif) != "Alo" for o in orders):
            raise ValueError(
                "place_bulk_alo_orders requires a pure ALO batch (mixing GTC/IOC forfeits HyperCore mempool priority)"
            )
        return [self.place_alo_order(o) for o in orders]

    def modify_bulk_alo_orders(self, modifications: list[tuple[int, PlannedOrder]]) -> list[dict[str, Any]]:
        if not modifications:
            return []
        if any(str(o.tif) != "Alo" for _, o in modifications):
            raise ValueError("modify_bulk_alo_orders requires pure ALO orders")

        results: list[dict[str, Any]] = []
        for raw_oid, new_order in modifications:
            old_oid = int(raw_oid)
            existing = self._resting_orders.get(old_oid)
            if existing is None:
                env = make_hl_status_envelope(
                    self.mode,
                    new_order,
                    {"error": f"Cannot modify unknown oid {old_oid}"},
                )
                env["prev_oid"] = old_oid
                results.append(env)
                continue

            px, sz = self._round_order(new_order, is_ioc=False)
            side = new_order.side.lower()
            if sz <= 0.0 or self._alo_would_cross(new_order.coin, side, px):
                err = POST_ONLY_CROSS_ERROR if sz > 0.0 else "Order has zero size after rounding"
                env = make_hl_status_envelope(self.mode, new_order, {"error": err})
                env["prev_oid"] = old_oid
                results.append(env)
                continue

            # Atomically remove old resting order and replace with refreshed queue priority.
            popped = self._resting_orders.pop(old_oid)
            ts_ms = self._now_ms(popped.coin)
            if self.ledger is not None:
                self.ledger.append_event(
                    OrderEventType.ORDER_CANCELLED,
                    cloid=popped.cloid,
                    venue=self.mode,
                    strategy_id=self.strategy_id,
                    coin=popped.coin,
                    side=popped.side,
                    tif=popped.tif,
                    reduce_only=popped.reduce_only,
                    oid=popped.oid,
                    limit_px=popped.limit_px,
                    order_sz=popped.orig_sz,
                    payload={"reason": "modify_replace"},
                    ts_ms=ts_ms,
                )

            force_fresh = (new_order.cloid is None) or (new_order.cloid == popped.cloid)
            env, _new_oid = self._place_alo_internal(new_order, force_fresh_cloid=force_fresh)
            env["prev_oid"] = old_oid
            results.append(env)
        return results

    def place_ioc_order(self, order: PlannedOrder) -> dict[str, Any]:
        collar_px, sz = self._round_order(order, is_ioc=True)
        side = order.side.lower()
        ts_ms = self._now_ms(order.coin)
        eff_cloid = self._resolve_cloid(order)
        eff_order = replace(
            order,
            side=side,
            limit_px=collar_px,
            sz=sz,
            notional_usd=round(collar_px * sz, 2),
            tif="Ioc",
            cloid=eff_cloid if order.cloid is not None else None,
        )

        if sz <= 0.0:
            return make_hl_status_envelope(self.mode, eff_order, {"error": "Order has zero size after rounding"})

        book = self.books.get(order.coin)
        spec = self.meta.get(order.coin)

        if book is not None and book.best_bid > 0.0 and book.best_ask >= book.best_bid:
            touch_px = float(book.best_ask if side == "buy" else book.best_bid)
            top5_depth = max(float(book.top5_depth_usd), 1.0)
            eta = max(1e-6, float(book.impact_eta))
            coeff_bps = max(0.0, float(book.impact_coeff_bps))
        else:
            touch_px = collar_px
            top5_depth = 1.0
            eta = 0.5
            coeff_bps = 0.0

        # Check whether touch itself violates the IOC limit collar.
        if (side == "buy" and touch_px > collar_px + 1e-12) or (side == "sell" and touch_px < collar_px - 1e-12):
            if self.ledger is not None:
                self.ledger.append_event(
                    OrderEventType.ORDER_SUBMITTED,
                    cloid=eff_cloid,
                    venue=self.mode,
                    strategy_id=self.strategy_id,
                    coin=order.coin,
                    side=side,
                    tif="Ioc",
                    reduce_only=order.reduce_only,
                    limit_px=collar_px,
                    order_sz=sz,
                    ts_ms=ts_ms,
                )
                self.ledger.append_event(
                    OrderEventType.ORDER_CANCELLED,
                    cloid=eff_cloid,
                    venue=self.mode,
                    strategy_id=self.strategy_id,
                    coin=order.coin,
                    side=side,
                    tif="Ioc",
                    reduce_only=order.reduce_only,
                    limit_px=collar_px,
                    order_sz=sz,
                    payload={"error": IOC_NO_MATCH_ERROR},
                    ts_ms=ts_ms,
                )
            return make_hl_status_envelope(self.mode, eff_order, {"error": IOC_NO_MATCH_ERROR})

        order_usd = sz * touch_px
        raw_impact_bps = coeff_bps * ((order_usd / top5_depth) ** eta) if coeff_bps > 0.0 else 0.0
        impact_bps = min(500.0, max(0.0, raw_impact_bps))
        full_exec_px = touch_px * (1.0 + impact_bps * 1e-4) if side == "buy" else touch_px * (1.0 - impact_bps * 1e-4)

        fill_sz = sz
        exec_px = full_exec_px

        collar_breached = (side == "buy" and full_exec_px > collar_px + 1e-12) or (
            side == "sell" and full_exec_px < collar_px - 1e-12
        )
        if collar_breached:
            max_impact_bps = (
                ((collar_px - touch_px) / touch_px) * 1e4
                if side == "buy"
                else ((touch_px - collar_px) / touch_px) * 1e4
            )
            if max_impact_bps <= 0.0 or coeff_bps <= 0.0:
                fill_sz = 0.0
            else:
                max_fill_usd = top5_depth * ((min(500.0, max_impact_bps) / coeff_bps) ** (1.0 / eta))
                fill_frac = min(1.0, max(0.0, max_fill_usd / max(order_usd, 1e-12)))
                fill_sz = sz * fill_frac
                if spec is not None:
                    fill_sz = round_hl_size(fill_sz, spec.sz_decimals)
                if fill_sz > 0.0:
                    part_impact = min(500.0, max(0.0, coeff_bps * (((fill_sz * touch_px) / top5_depth) ** eta)))
                    if side == "buy":
                        exec_px = min(collar_px, touch_px * (1.0 + part_impact * 1e-4))
                    else:
                        exec_px = max(collar_px, touch_px * (1.0 - part_impact * 1e-4))

        if fill_sz <= 1e-12:
            if self.ledger is not None:
                self.ledger.append_event(
                    OrderEventType.ORDER_SUBMITTED,
                    cloid=eff_cloid,
                    venue=self.mode,
                    strategy_id=self.strategy_id,
                    coin=order.coin,
                    side=side,
                    tif="Ioc",
                    reduce_only=order.reduce_only,
                    limit_px=collar_px,
                    order_sz=sz,
                    ts_ms=ts_ms,
                )
                self.ledger.append_event(
                    OrderEventType.ORDER_CANCELLED,
                    cloid=eff_cloid,
                    venue=self.mode,
                    strategy_id=self.strategy_id,
                    coin=order.coin,
                    side=side,
                    tif="Ioc",
                    reduce_only=order.reduce_only,
                    limit_px=collar_px,
                    order_sz=sz,
                    payload={"error": IOC_NO_MATCH_ERROR},
                    ts_ms=ts_ms,
                )
            return make_hl_status_envelope(self.mode, eff_order, {"error": IOC_NO_MATCH_ERROR})

        oid = self._alloc_oid()
        tid = self._alloc_tid()
        fee_usd = self._apply_fill_accounting(
            coin=order.coin,
            side=side,
            fill_sz=fill_sz,
            fill_px=exec_px,
            fee_bps=self.taker_fee_bps,
        )
        fill_rec: dict[str, Any] = {
            "coin": order.coin,
            "side": "B" if side == "buy" else "A",
            "px": f"{exec_px:.10g}",
            "sz": f"{fill_sz:.10g}",
            "time": ts_ms,
            "oid": oid,
            "tid": tid,
            "cloid": eff_cloid,
            "fee": f"{fee_usd:.8f}",
            "crossed": True,
            "dir": "IOC",
        }
        self.fills.append(fill_rec)

        is_complete = fill_sz >= sz - 1e-9
        if self.ledger is not None:
            self.ledger.append_event(
                OrderEventType.ORDER_SUBMITTED,
                cloid=eff_cloid,
                venue=self.mode,
                strategy_id=self.strategy_id,
                coin=order.coin,
                side=side,
                tif="Ioc",
                reduce_only=order.reduce_only,
                oid=oid,
                limit_px=collar_px,
                order_sz=sz,
                ts_ms=ts_ms,
            )
            self.ledger.record_fill(
                cloid=eff_cloid,
                venue=self.mode,
                strategy_id=self.strategy_id,
                coin=order.coin,
                side=side,
                fill_sz=fill_sz,
                fill_px=exec_px,
                fee_usd=fee_usd,
                oid=oid,
                tid=tid,
                raw_fill=fill_rec,
                is_complete=is_complete,
                ts_ms=ts_ms,
            )
            if not is_complete:
                self.ledger.append_event(
                    OrderEventType.ORDER_CANCELLED,
                    cloid=eff_cloid,
                    venue=self.mode,
                    strategy_id=self.strategy_id,
                    coin=order.coin,
                    side=side,
                    tif="Ioc",
                    reduce_only=order.reduce_only,
                    oid=oid,
                    limit_px=collar_px,
                    order_sz=sz,
                    payload={"reason": "ioc_unfilled_remainder_cancelled", "filled_sz": fill_sz},
                    ts_ms=ts_ms,
                )

        return make_hl_status_envelope(
            self.mode,
            eff_order,
            {
                "filled": {
                    "totalSz": f"{fill_sz:.10g}",
                    "avgPx": f"{exec_px:.10g}",
                    "oid": oid,
                }
            },
        )

    def advance_trades(
        self,
        coin: str,
        trades: list[dict[str, Any]],
        *,
        ts_ms: int | None = None,
    ) -> list[dict[str, Any]]:
        """Process incoming trade prints against resting ALO orders on ``coin`` with FIFO queue priority."""
        new_fills: list[dict[str, Any]] = []
        spec = self.meta.get(coin)

        for tr in trades:
            if not isinstance(tr, dict):
                continue
            px = _opt_finite_float(tr.get("px"))
            sz = _opt_finite_float(tr.get("sz"))
            if px is None or sz is None or px <= 0.0 or sz <= 0.0:
                continue
            tr_side = str(tr.get("side") or "").strip().upper()
            raw_t = safe_int(tr.get("time"))
            tr_ts = raw_t if (raw_t is not None and raw_t > 0) else self._now_ms(coin, ts_ms=ts_ms)
            avail_usd = px * sz

            matching_oids = sorted(oid for oid, ro in self._resting_orders.items() if ro.coin == coin)
            for oid in matching_oids:
                ro = self._resting_orders.get(oid)
                if ro is None or ro.remaining_sz <= 1e-12:
                    continue
                tol = max(1e-9, 1e-7 * ro.limit_px)
                is_trade_through = (ro.side == "buy" and px < ro.limit_px - tol) or (
                    ro.side == "sell" and px > ro.limit_px + tol
                )
                is_same_px_opposing = abs(px - ro.limit_px) <= tol and (
                    (ro.side == "buy" and tr_side in {"A", "S", "SELL"})
                    or (ro.side == "sell" and tr_side in {"B", "BUY"})
                )

                fill_sz = 0.0
                if is_trade_through:
                    fill_sz = ro.remaining_sz
                elif is_same_px_opposing and avail_usd > 0.0:
                    rem_usd = ro.remaining_sz * ro.limit_px
                    consumed_usd = avail_usd
                    fill_usd = min(rem_usd, max(0.0, consumed_usd - ro.queue_ahead_usd))
                    drained_q = min(ro.queue_ahead_usd, consumed_usd)
                    ro.queue_ahead_usd = max(0.0, ro.queue_ahead_usd - consumed_usd)
                    avail_usd = max(0.0, avail_usd - drained_q - fill_usd)
                    if fill_usd > 0.0:
                        if fill_usd >= rem_usd - 1e-9:
                            fill_sz = ro.remaining_sz
                        else:
                            cand_sz = fill_usd / ro.limit_px
                            if spec is not None:
                                cand_sz = min(ro.remaining_sz, round_hl_size(cand_sz, spec.sz_decimals))
                            fill_sz = min(ro.remaining_sz, cand_sz)

                if fill_sz <= 1e-12:
                    continue

                ro.filled_sz += fill_sz
                ro.remaining_sz = max(0.0, ro.remaining_sz - fill_sz)
                ro.updated_ms = tr_ts
                is_complete = ro.remaining_sz <= 1e-12

                tid = self._alloc_tid()
                fee_usd = self._apply_fill_accounting(
                    coin=ro.coin,
                    side=ro.side,
                    fill_sz=fill_sz,
                    fill_px=ro.limit_px,
                    fee_bps=self.maker_fee_bps,
                )
                fill_rec: dict[str, Any] = {
                    "coin": ro.coin,
                    "side": "B" if ro.side == "buy" else "A",
                    "px": f"{ro.limit_px:.10g}",
                    "sz": f"{fill_sz:.10g}",
                    "time": tr_ts,
                    "oid": ro.oid,
                    "tid": tid,
                    "cloid": ro.cloid,
                    "fee": f"{fee_usd:.8f}",
                    "crossed": False,
                    "dir": "ALO",
                }
                self.fills.append(fill_rec)
                new_fills.append(fill_rec)

                if self.ledger is not None:
                    self.ledger.record_fill(
                        cloid=ro.cloid,
                        venue=self.mode,
                        strategy_id=self.strategy_id,
                        coin=ro.coin,
                        side=ro.side,
                        fill_sz=fill_sz,
                        fill_px=ro.limit_px,
                        fee_usd=fee_usd,
                        oid=ro.oid,
                        tid=tid,
                        raw_fill=fill_rec,
                        is_complete=is_complete,
                        ts_ms=tr_ts,
                    )

                if is_complete:
                    self._resting_orders.pop(ro.oid, None)

        return new_fills

    def cancel_all_open_orders(
        self,
        open_orders: list[dict[str, Any]],
        *,
        fast: bool = False,
    ) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        for item in open_orders:
            if not isinstance(item, dict):
                continue
            oid = safe_int(item.get("oid"))
            coin = str(item.get("coin") or "").strip()
            cloid = str(item.get("cloid") or "").strip()

            ro: _PaperRestingOrder | None = None
            if oid is not None and oid in self._resting_orders:
                ro = self._resting_orders.pop(oid)
            elif cloid:
                for k_oid, cand in list(self._resting_orders.items()):
                    if cand.cloid == cloid:
                        ro = self._resting_orders.pop(k_oid)
                        break

            if ro is not None:
                ts_ms = self._now_ms(ro.coin)
                if self.ledger is not None:
                    self.ledger.append_event(
                        OrderEventType.ORDER_CANCELLED,
                        cloid=ro.cloid,
                        venue=self.mode,
                        strategy_id=self.strategy_id,
                        coin=ro.coin,
                        side=ro.side,
                        tif=ro.tif,
                        reduce_only=ro.reduce_only,
                        oid=ro.oid,
                        limit_px=ro.limit_px,
                        order_sz=ro.orig_sz,
                        payload={"fast": bool(fast)},
                        ts_ms=ts_ms,
                    )
                results.append(
                    _make_cancel_envelope(
                        self.mode,
                        coin=ro.coin,
                        oid=ro.oid,
                        fast=fast,
                        status_payload="success",
                        cloid=ro.cloid,
                    )
                )
            else:
                results.append(
                    _make_cancel_envelope(
                        self.mode,
                        coin=coin,
                        oid=oid,
                        fast=fast,
                        status_payload={"error": _CANCEL_GONE_ERROR},
                        cloid=cloid or None,
                    )
                )
        return results

    def set_leverage(self, coin: str, leverage: int, *, is_cross: bool) -> dict[str, Any]:
        lev = max(1, int(leverage))
        self.leverage_by_coin[coin] = ("cross" if is_cross else "isolated", lev)
        return {
            "mode": self.mode,
            "status": "ok",
            "coin": coin,
            "leverage": lev,
            "is_cross": bool(is_cross),
            "response": {"status": "ok"},
        }

    def fetch_account(self, ts_ms: int | None = None) -> AccountSnapshot:
        obs_ms = self._now_ms(ts_ms=ts_ms)
        pos_sz: dict[str, float] = {}
        pos_ntl: dict[str, float] = {}
        pos_entry: dict[str, float] = {}
        pos_upnl: dict[str, float] = {}
        used_margin = 0.0
        total_upnl = 0.0

        for coin, sz in self.positions.items():
            if abs(sz) <= 1e-12:
                continue
            mark = self._mark_px(coin)
            entry = self.entry_prices.get(coin, mark)
            upnl = sz * (mark - entry)
            ntl = sz * mark
            _m_mode, lev = self.leverage_by_coin.get(coin, ("cross", 3))
            used_margin += abs(ntl) / max(1, lev)
            total_upnl += upnl
            pos_sz[coin] = sz
            pos_ntl[coin] = ntl
            pos_entry[coin] = entry
            pos_upnl[coin] = upnl

        equity = self.cash_usd + total_upnl
        free_margin = max(0.0, equity - used_margin)
        open_orders = [
            {
                "coin": ro.coin,
                "side": "B" if ro.side == "buy" else "A",
                "limitPx": f"{ro.limit_px:.10g}",
                "sz": f"{ro.remaining_sz:.10g}",
                "origSz": f"{ro.orig_sz:.10g}",
                "oid": ro.oid,
                "cloid": ro.cloid,
                "reduceOnly": ro.reduce_only,
                "timestamp": ro.created_ms,
            }
            for ro in sorted(self._resting_orders.values(), key=lambda x: x.oid)
        ]
        return AccountSnapshot(
            equity_usd=equity,
            free_margin_usd=free_margin,
            positions_sz=pos_sz,
            open_orders=open_orders,
            observed_at_ms=obs_ms,
            position_leverage=dict(self.leverage_by_coin),
            position_notional_usd=pos_ntl,
            position_entry_px=pos_entry,
            position_unrealized_pnl_usd=pos_upnl,
            perps_equity_usd=equity,
            is_unified=True,
        )

    def fetch_bbo(self, coins: list[str] | None = None) -> dict[str, tuple[float, float, int]]:
        target = list(coins) if coins is not None else list(self.books.keys())
        out: dict[str, tuple[float, float, int]] = {}
        for coin in target:
            book = self.books.get(coin)
            if book is not None and book.best_bid > 0.0 and book.best_ask >= book.best_bid:
                obs = book.ts_ms if book.ts_ms > 0 else self._now_ms(coin)
                out[coin] = (float(book.best_bid), float(book.best_ask), int(obs))
        return out

    def fetch_fills(self, since_ms: int = 0) -> list[dict[str, Any]]:
        cutoff = int(since_ms)
        return [dict(f) for f in self.fills if int(f.get("time", 0)) >= cutoff]


# --------------------------------------------------------------------------- Testnet Venue Adapter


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
            f"auto_{self._cloid_seq}",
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
                rec.get("requests")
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


# --------------------------------------------------------------------------- Cycle Cloid Proxy


class _CycleCloidAdapterProxy:
    """Per-cycle adapter proxy attaching deterministic ``cloid``s to every planned order."""

    def __init__(self, core: ExecutionCore, cycle_id: str | int, *, ts_ms: int) -> None:
        self._core = core
        self._adapter = core.adapter
        self._cycle_id = cycle_id
        self._ts_ms = int(ts_ms)
        self._leg_counters: dict[tuple[str, str], int] = {}
        self._proxy_ledger: OrderLedger | None = (
            core.ledger if (core.ledger is not None and getattr(core.adapter, "ledger", None) is not core.ledger) else None
        )
        self.mode: str = core.adapter.mode
        self.is_agent_wallet: bool | None = core.adapter.is_agent_wallet
        if hasattr(core.adapter, "api_url"):
            self.api_url = getattr(core.adapter, "api_url")

    def _stamp(self, order: PlannedOrder) -> PlannedOrder:
        if order.cloid is not None:
            return order
        key = (order.coin, order.side.lower())
        leg_idx = self._leg_counters.get(key, int(order.child_index))
        self._leg_counters[key] = leg_idx + 1
        cloid = generate_cloid(
            self._core.namespace,
            self._core.strategy_id,
            order.coin,
            order.side,
            self._cycle_id,
            leg_index=leg_idx,
        )
        return replace(order, cloid=cloid)

    def place_alo_order(self, order: PlannedOrder) -> dict[str, Any]:
        stamped = self._stamp(order)
        _record_ledger_submitted(
            self._proxy_ledger,
            venue=self.mode,
            strategy_id=self._core.strategy_id,
            order=stamped,
            ts_ms=self._ts_ms,
        )
        rec = self._adapter.place_alo_order(stamped)
        _record_ledger_outcome(
            self._proxy_ledger,
            venue=self.mode,
            strategy_id=self._core.strategy_id,
            order=stamped,
            rec=rec,
            ts_ms=self._ts_ms,
        )
        return rec

    def place_bulk_alo_orders(self, orders: list[PlannedOrder]) -> list[dict[str, Any]]:
        if any(str(o.tif) != "Alo" for o in orders):
            raise ValueError(
                "place_bulk_alo_orders requires a pure ALO batch (mixing GTC/IOC forfeits HyperCore mempool priority)"
            )
        stamped_batch = [self._stamp(o) for o in orders]
        for stamped in stamped_batch:
            _record_ledger_submitted(
                self._proxy_ledger,
                venue=self.mode,
                strategy_id=self._core.strategy_id,
                order=stamped,
                ts_ms=self._ts_ms,
            )
        recs = self._adapter.place_bulk_alo_orders(stamped_batch)
        for stamped, rec in zip(stamped_batch, recs, strict=False):
            _record_ledger_outcome(
                self._proxy_ledger,
                venue=self.mode,
                strategy_id=self._core.strategy_id,
                order=stamped,
                rec=rec,
                ts_ms=self._ts_ms,
            )
        return recs

    def modify_bulk_alo_orders(self, modifications: list[tuple[int, PlannedOrder]]) -> list[dict[str, Any]]:
        prepped = [(int(oid), self._stamp(o)) for oid, o in modifications]
        for _oid, stamped in prepped:
            _record_ledger_submitted(
                self._proxy_ledger,
                venue=self.mode,
                strategy_id=self._core.strategy_id,
                order=stamped,
                ts_ms=self._ts_ms,
            )
        recs = self._adapter.modify_bulk_alo_orders(prepped)
        for (_oid, stamped), rec in zip(prepped, recs, strict=False):
            _record_ledger_outcome(
                self._proxy_ledger,
                venue=self.mode,
                strategy_id=self._core.strategy_id,
                order=stamped,
                rec=rec,
                ts_ms=self._ts_ms,
            )
        return recs

    def place_ioc_order(self, order: PlannedOrder) -> dict[str, Any]:
        stamped = self._stamp(replace(order, tif="Ioc"))
        _record_ledger_submitted(
            self._proxy_ledger,
            venue=self.mode,
            strategy_id=self._core.strategy_id,
            order=stamped,
            ts_ms=self._ts_ms,
        )
        rec = self._adapter.place_ioc_order(stamped)
        _record_ledger_outcome(
            self._proxy_ledger,
            venue=self.mode,
            strategy_id=self._core.strategy_id,
            order=stamped,
            rec=rec,
            ts_ms=self._ts_ms,
        )
        return rec

    def cancel_all_open_orders(
        self,
        open_orders: list[dict[str, Any]],
        *,
        fast: bool = False,
    ) -> list[dict[str, Any]]:
        return self._adapter.cancel_all_open_orders(open_orders, fast=fast)

    def set_leverage(self, coin: str, leverage: int, *, is_cross: bool) -> dict[str, Any]:
        return self._adapter.set_leverage(coin, leverage, is_cross=is_cross)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._adapter, name)


# --------------------------------------------------------------------------- Unified ExecutionCore


class ExecutionCore:
    """Single venue-agnostic execution entry point wiring Registry, FactorStore, Ledger, and Testnet executor."""

    def __init__(
        self,
        *,
        adapter: VenueAdapter,
        registry: InstrumentRegistry | None = None,
        factor_store: FactorStore | None = None,
        ledger: OrderLedger | None = None,
        eligibility_policy: EligibilityPolicy | None = None,
        strategy_id: str = "execution_core",
        namespace: str = "hl_v21",
    ) -> None:
        if not isinstance(adapter, VenueAdapter):
            raise TypeError(f"adapter must satisfy VenueAdapter protocol, got {type(adapter).__name__}")
        mode = str(getattr(adapter, "mode", "") or "").strip()
        if mode not in ALLOWED_EXECUTION_MODES:
            raise ValueError(
                f"ExecutionCore refuses unsupported venue mode {mode!r}; allowed modes: {sorted(ALLOWED_EXECUTION_MODES)}"
            )
        if mode == "testnet_live":
            _ensure_testnet_pinned(adapter, label="ExecutionCore(testnet_live)")

        self.adapter: VenueAdapter = adapter
        self.registry: InstrumentRegistry | None = registry
        self.factor_store: FactorStore | None = factor_store
        self.ledger: OrderLedger | None = ledger
        self.eligibility_policy: EligibilityPolicy | None = eligibility_policy
        self.strategy_id: str = str(strategy_id)
        self.namespace: str = str(namespace)

        self.boot_reconciled: bool = False
        self.boot_halted: bool = False
        self.last_boot_report: BootReconciliationReport | None = None

    def get_factor(self, symbol: str) -> FactorSnapshot | None:
        """O(1) lookup of point-in-time risk & microstructure factors for ``symbol``."""
        if self.factor_store is None:
            return None
        return self.factor_store.get(symbol)

    def net_sleeve_intents(
        self,
        intents: list[SleeveOrderIntent],
        *,
        mid_prices: dict[str, float] | None = None,
        external_fee_bps: float = 2.5,
        batch_id: str = "",
    ) -> dict[str, Any]:
        """Cross opposite-side sleeve intents internally before routing net residual deltas externally."""
        return execute_pretrade_netted_batch(
            intents,
            mid_prices=mid_prices,
            external_fee_bps=external_fee_bps,
            batch_id=batch_id,
        )

    def reconcile_on_boot(
        self,
        *,
        exchange_open_orders: list[dict[str, Any]],
        exchange_positions: dict[str, float],
        recent_fills: list[dict[str, Any]] | None = None,
        foreign_coins: set[str] | None = None,
        foreign_order_oids: set[int] | None = None,
        max_pos_drift_usd: float = 25.0,
        mark_prices: dict[str, float] | None = None,
        now_ms: int | None = None,
    ) -> BootReconciliationReport:
        """Run fail-closed startup reconciliation between ``OrderLedger`` and venue state."""
        ts_now = int(now_ms if now_ms is not None else time.time() * 1000)
        if self.ledger is None:
            report = BootReconciliationReport(
                ok=True,
                ts_ms=ts_now,
                breaches=[],
                reconciled_open=[],
                reconciled_filled=[],
                reconciled_cancelled=[],
                lost_in_flight=[],
                untracked_orders=[],
                position_drifts=[],
            )
            self.boot_reconciled = True
            self.boot_halted = False
            self.last_boot_report = report
            return report

        report = self.ledger.reconcile_on_boot(
            exchange_open_orders,
            exchange_positions,
            recent_fills=recent_fills,
            venue=self.adapter.mode,
            foreign_coins=foreign_coins,
            foreign_order_oids=foreign_order_oids,
            max_pos_drift_usd=max_pos_drift_usd,
            mark_prices=mark_prices,
            now_ms=ts_now,
        )
        self.boot_reconciled = True
        self.boot_halted = not report.ok
        self.last_boot_report = report
        return report

    def filter_targets_by_registry(
        self,
        target_weights: dict[str, float],
        *,
        open_position_coins: set[str] | None = None,
        ts_ms: int | None = None,
    ) -> tuple[dict[str, float], dict[str, str]]:
        """Filter ``target_weights`` identically across Paper and Testnet via :class:`InstrumentRegistry`.

        Ineligible coins with non-zero target weight are rejected: set to ``0.0`` when already
        held (for clean unwind) or dropped when flat, and recorded in ``rejected_reasons``.
        """
        if self.registry is None:
            return dict(target_weights), {}

        open_set = {str(c) for c in (open_position_coins or set()) if c}
        filtered: dict[str, float] = {}
        rejected_reasons: dict[str, str] = {}

        for coin, raw_w in target_weights.items():
            w = float(raw_w or 0.0)
            if abs(w) <= 1e-12:
                filtered[coin] = 0.0
                continue
            ok, reason = self.registry.evaluate_eligibility(
                coin,
                policy=self.eligibility_policy,
                ts_ms=ts_ms,
            )
            if ok:
                filtered[coin] = w
            else:
                rejected_reasons[coin] = reason or "ineligible"
                if coin in open_set:
                    filtered[coin] = 0.0
        return filtered, rejected_reasons

    def attach_deterministic_cloids(
        self,
        orders: list[PlannedOrder],
        *,
        cycle_id: str | int,
    ) -> list[PlannedOrder]:
        """Return copies of ``orders`` with deterministic Hyperliquid-compatible ``cloid`` populated."""
        seen_legs: dict[tuple[str, str], int] = {}
        out: list[PlannedOrder] = []
        for order in orders:
            key = (order.coin, order.side.lower())
            leg_idx = seen_legs.get(key, int(order.child_index))
            seen_legs[key] = leg_idx + 1
            cloid = generate_cloid(
                self.namespace,
                self.strategy_id,
                order.coin,
                order.side,
                cycle_id,
                leg_index=leg_idx,
            )
            out.append(replace(order, cloid=cloid))
        return out

    def execute_rebalance(
        self,
        *,
        account: AccountSnapshot,
        target_weights: dict[str, float],
        meta: dict[str, AssetSpec],
        bbo: dict[str, tuple[float, float, int]],
        limits: RiskLimits = RiskLimits(),
        cycle_id: str | int | None = None,
        now_ms: int | None = None,
        summary_json_path: Path | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Run one unified rebalance cycle through ``InstrumentRegistry`` gating and ``execute_rebalance_cycle``."""
        ts_now = int(now_ms if now_ms is not None else time.time() * 1000)
        eff_cycle_id: str | int = cycle_id if cycle_id is not None else ts_now
        open_pos_coins = {c for c, sz in account.positions_sz.items() if abs(float(sz or 0.0)) > 1e-12}

        eff_targets, registry_rejected = self.filter_targets_by_registry(
            target_weights,
            open_position_coins=open_pos_coins,
            ts_ms=ts_now,
        )

        call_kwargs = dict(kwargs)
        if self.boot_halted:
            # Fail-closed boot reconciliation gate: block all new entries while still permitting
            # reduce-only de-risking of already-held positions.
            call_kwargs["watchdog_reduce_only"] = True
            derisk_targets: dict[str, float] = {}
            for coin, raw_w in eff_targets.items():
                if coin not in open_pos_coins:
                    continue
                cur_sz = float(account.positions_sz.get(coin, 0.0) or 0.0)
                w = float(raw_w or 0.0)
                if abs(w) <= 1e-12 or (cur_sz > 0.0 and w > 0.0) or (cur_sz < 0.0 and w < 0.0):
                    derisk_targets[coin] = w
                else:
                    # Never flip direction while boot-halted; cap at flat unwind.
                    derisk_targets[coin] = 0.0
            eff_targets = derisk_targets

        if "fetch_account_fn" not in call_kwargs and hasattr(self.adapter, "fetch_account"):
            call_kwargs["fetch_account_fn"] = getattr(self.adapter, "fetch_account")
        if "fetch_bbo_fn" not in call_kwargs and hasattr(self.adapter, "fetch_bbo"):
            call_kwargs["fetch_bbo_fn"] = getattr(self.adapter, "fetch_bbo")

        exec_adapter: Any = (
            self.adapter
            if isinstance(self.adapter, DryRunAdapter)
            else _CycleCloidAdapterProxy(self, eff_cycle_id, ts_ms=ts_now)
        )

        summary = execute_rebalance_cycle(
            account,
            eff_targets,
            meta,
            bbo,
            exec_adapter,
            limits=limits,
            now_ms=ts_now,
            **call_kwargs,
        )

        if summary_json_path is not None and self.ledger is not None:
            self.ledger.export_summary_json(Path(summary_json_path), now_ms=ts_now)

        ledger_open = (
            [rec.to_dict() for rec in self.ledger.get_open_orders(venue=self.adapter.mode)]
            if self.ledger is not None
            else []
        )
        summary["execution_core"] = {
            "mode": self.adapter.mode,
            "cycle_id": str(eff_cycle_id),
            "strategy_id": self.strategy_id,
            "registry_rejected": dict(registry_rejected),
            "boot_reconciled": self.boot_reconciled,
            "boot_halted": self.boot_halted,
            "boot_reconciliation_halted": self.boot_halted,
            "ledger_open_orders": ledger_open,
            "ledger_open_orders_count": len(ledger_open),
        }
        if self.boot_halted:
            summary["boot_reconciliation_halted"] = True
        return summary
