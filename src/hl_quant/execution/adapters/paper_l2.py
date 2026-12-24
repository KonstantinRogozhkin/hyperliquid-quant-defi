"""Stateful L2 queue-priority paper venue adapter (Architecture v2.1, ADR-001).

Pure local order-book simulation adapter implementing :class:`~hl_quant.execution.core.VenueAdapter`
(structurally: it never imports ``execution.core``, which wires the live Testnet executor).
Reuses Hyperliquid precision rules (:func:`round_hl_price`, :func:`round_hl_size`), pure-ALO
batch enforcement, post-only crossing rejections (exercising 1-tick passive retry), FIFO L2
queue depletion with partial fills, and concave-impact IOC sweeps bounded by ``order.limit_px``.

Strict boundary: never imports network clients, WebSocket transports, or live SDK adapters.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass, replace
import math
import time
from typing import Any

from hl_quant.domain.books import L2TopBook as L2TopBook
from hl_quant.execution.envelopes import (
    _CANCEL_GONE_ERROR,
    IOC_NO_MATCH_ERROR,
    POST_ONLY_CROSS_ERROR,
    _make_cancel_envelope,
    _opt_finite_float,
    make_hl_status_envelope,
)
from hl_quant.risk.precision import round_hl_price, round_hl_size, safe_int
from hl_quant.risk.violations import AccountSnapshot, AssetSpec, PlannedOrder
from hl_quant.storage.order_ledger import OrderEventType, OrderLedger, generate_cloid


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
        self.maker_fee_bps_by_coin: dict[str, float] = {}  # e.g. 0.30 on HIP-3 Growth; else ``maker_fee_bps``
        self.clock_ms: int = 0  # time of the caller's tick: an order is never older than it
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
        if ledger is not None and not getattr(ledger, "read_only", False) and hasattr(ledger, "_require_conn"):
            lock_ctx = ledger._file_lock(shared=True) if hasattr(ledger, "_file_lock") else contextlib.nullcontext()
            with lock_ctx:
                conn = ledger._require_conn()
                oid_row = conn.execute("SELECT COALESCE(MAX(oid), 0) AS max_oid FROM order_events").fetchone()
                tid_row = conn.execute(
                    "SELECT COALESCE(MAX(CAST(SUBSTR(dedup_key, 5) AS INTEGER)), 0) AS max_tid "
                    "FROM order_events "
                    "WHERE dedup_key GLOB 'tid:[0-9]*' AND SUBSTR(dedup_key, 5) NOT GLOB '*[^0-9]*'"
                ).fetchone()
            max_oid = int(oid_row[0]) if oid_row is not None and oid_row[0] is not None else 0
            max_tid = int(tid_row[0]) if tid_row is not None and tid_row[0] is not None else 0
            self._next_oid = max(1, max_oid + 1)
            self._next_tid = max(1, max_tid + 1)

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
                return max(int(book.ts_ms), self.clock_ms)
        max_book_ts = max((b.ts_ms for b in self.books.values() if b.ts_ms > 0), default=self.clock_ms)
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

    def _record_submit_and_terminal(
        self,
        *,
        terminal_event: OrderEventType,
        cloid: str,
        coin: str,
        side: str,
        tif: str,
        reduce_only: bool,
        limit_px: float,
        order_sz: float,
        payload: dict[str, Any],
        ts_ms: int,
        oid: int | None = None,
    ) -> None:
        if self.ledger is None:
            return
        common: dict[str, Any] = {
            "cloid": cloid,
            "venue": self.mode,
            "strategy_id": self.strategy_id,
            "coin": coin,
            "side": side,
            "tif": tif,
            "reduce_only": reduce_only,
            "limit_px": limit_px,
            "order_sz": order_sz,
            "ts_ms": ts_ms,
        }
        if oid is not None:
            common["oid"] = oid
        self.ledger.append_event(OrderEventType.ORDER_SUBMITTED, **common)
        self.ledger.append_event(terminal_event, payload=payload, **common)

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
            self._record_submit_and_terminal(
                terminal_event=OrderEventType.ORDER_REJECTED,
                cloid=eff_cloid,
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
            self._record_submit_and_terminal(
                terminal_event=OrderEventType.ORDER_REJECTED,
                cloid=eff_cloid,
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

        self._record_submit_and_terminal(
            terminal_event=OrderEventType.ORDER_ACK_RESTING,
            cloid=eff_cloid,
            coin=order.coin,
            side=side,
            tif="Alo",
            reduce_only=order.reduce_only,
            limit_px=px,
            order_sz=sz,
            payload={"queue_ahead_usd": round(queue_ahead, 4)},
            ts_ms=ts_ms,
            oid=oid,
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
            self._record_submit_and_terminal(
                terminal_event=OrderEventType.ORDER_CANCELLED,
                cloid=eff_cloid,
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

        if order.reduce_only:
            cur_pos = float(self.positions.get(order.coin, 0.0))
            max_red = max(0.0, -cur_pos) if side == "buy" else max(0.0, cur_pos)
            if max_red <= 1e-12:
                self._record_submit_and_terminal(
                    terminal_event=OrderEventType.ORDER_CANCELLED,
                    cloid=eff_cloid,
                    coin=order.coin,
                    side=side,
                    tif="Ioc",
                    reduce_only=True,
                    limit_px=collar_px,
                    order_sz=sz,
                    payload={"error": "Reduce only order would increase position"},
                    ts_ms=ts_ms,
                )
                return make_hl_status_envelope(
                    self.mode, eff_order, {"error": "Reduce only order would increase position"}
                )
            fill_sz = min(fill_sz, max_red)
            if spec is not None and fill_sz < sz - 1e-12:
                fill_sz = min(max_red, round_hl_size(fill_sz, spec.sz_decimals))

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
                fill_sz = min(fill_sz, sz * fill_frac)
                if spec is not None:
                    fill_sz = round_hl_size(fill_sz, spec.sz_decimals)
                if fill_sz > 0.0:
                    part_impact = min(500.0, max(0.0, coeff_bps * (((fill_sz * touch_px) / top5_depth) ** eta)))
                    if side == "buy":
                        exec_px = min(collar_px, touch_px * (1.0 + part_impact * 1e-4))
                    else:
                        exec_px = max(collar_px, touch_px * (1.0 - part_impact * 1e-4))

        if fill_sz <= 1e-12:
            self._record_submit_and_terminal(
                terminal_event=OrderEventType.ORDER_CANCELLED,
                cloid=eff_cloid,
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

                cancel_ro_remainder = False
                if ro.reduce_only:
                    cur_pos = float(self.positions.get(ro.coin, 0.0))
                    max_red = max(0.0, -cur_pos) if ro.side == "buy" else max(0.0, cur_pos)
                    if max_red <= 1e-12:
                        ro.remaining_sz = 0.0
                        ro.updated_ms = tr_ts
                        self._resting_orders.pop(ro.oid, None)
                        if self.ledger is not None:
                            self.ledger.append_event(
                                OrderEventType.ORDER_CANCELLED,
                                cloid=ro.cloid,
                                venue=self.mode,
                                strategy_id=self.strategy_id,
                                coin=ro.coin,
                                side=ro.side,
                                tif=ro.tif,
                                reduce_only=True,
                                oid=ro.oid,
                                limit_px=ro.limit_px,
                                order_sz=ro.orig_sz,
                                payload={"reason": "reduce_only_rejected_non_reducing"},
                                ts_ms=tr_ts,
                            )
                        continue
                    if fill_sz >= max_red - 1e-12:
                        fill_sz = max_red
                        cancel_ro_remainder = ro.remaining_sz > max_red + 1e-12

                ro.filled_sz += fill_sz
                ro.remaining_sz = 0.0 if cancel_ro_remainder else max(0.0, ro.remaining_sz - fill_sz)
                ro.updated_ms = tr_ts
                is_complete = (not cancel_ro_remainder) and (ro.remaining_sz <= 1e-12)

                tid = self._alloc_tid()
                fee_usd = self._apply_fill_accounting(
                    coin=ro.coin,
                    side=ro.side,
                    fill_sz=fill_sz,
                    fill_px=ro.limit_px,
                    fee_bps=self.maker_fee_bps_by_coin.get(ro.coin, self.maker_fee_bps),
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

                if cancel_ro_remainder:
                    if self.ledger is not None:
                        self.ledger.append_event(
                            OrderEventType.ORDER_CANCELLED,
                            cloid=ro.cloid,
                            venue=self.mode,
                            strategy_id=self.strategy_id,
                            coin=ro.coin,
                            side=ro.side,
                            tif=ro.tif,
                            reduce_only=True,
                            oid=ro.oid,
                            limit_px=ro.limit_px,
                            order_sz=ro.orig_sz,
                            payload={"reason": "reduce_only_clamped_remainder_cancelled", "filled_sz": ro.filled_sz},
                            ts_ms=tr_ts,
                        )
                    self._resting_orders.pop(ro.oid, None)
                elif is_complete:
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


__all__ = [
    "L2TopBook",
    "PaperL2QueueAdapter",
]
