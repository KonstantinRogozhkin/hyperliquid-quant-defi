"""Opening balance and drift correction of an :class:`~hl_quant.storage.order_ledger.OrderLedger`.

Kept next to the ledger rather than inside it: these are the only writers of positions that no order explains.
"""

from __future__ import annotations

import time
from typing import Any

from hl_quant.domain.contracts import OrderEventType, generate_cloid
from hl_quant.storage.order_ledger import (
    _UNTRACKED_EVENT_TYPES,
    OrderLedger,
    _opt_finite_float,
    _validate_finite,
)


def ledger_is_unused(ledger: OrderLedger, *, venue: str) -> bool:
    """``True`` when this file never tracked ``venue``: no order event there and no boot reconciliation yet."""
    with ledger._file_lock(shared=True):
        conn = ledger._require_conn()
        return (
            conn.execute("SELECT 1 FROM order_events WHERE venue = ? LIMIT 1", (str(venue),)).fetchone() is None
            and conn.execute("SELECT 1 FROM reconciliation_runs LIMIT 1").fetchone() is None
        )


def ledger_tracks_order(ledger: OrderLedger, *, cloid: str | None, oid: int | None) -> bool:
    """Whether an order with this ``cloid`` or exchange ``oid`` was sent through this ledger."""
    with ledger._file_lock(shared=True):
        row = ledger._require_conn().execute(
            "SELECT 1 FROM order_events WHERE (cloid = ? OR oid = ?) AND event_type NOT IN (?, ?) LIMIT 1",
            (str(cloid or ""), oid, *sorted(_UNTRACKED_EVENT_TYPES)),
        ).fetchone()
    return row is not None


def record_position_baseline(
    ledger: OrderLedger,
    exchange_positions: dict[str, float],
    *,
    venue: str,
    reason: str,
    coins: set[str] | None = None,
    foreign_coins: set[str] | None = None,
    mark_prices: dict[str, float] | None = None,
    now_ms: int | None = None,
) -> list[dict[str, Any]]:
    """Bring the folded positions to ``exchange_positions`` with one corrective fill per coin.

    Same event shape as the ``ledger_rollover`` carry: no fee and no order behind it. Only two callers may
    accept exchange state this way: the first live cycle on a new or quarantined ledger, and the operator
    command that acknowledges a drift. ``reconcile_on_boot`` never does, so an unexplained difference keeps
    blocking entries. ``coins`` limits the correction; ``foreign_coins`` are never touched.
    """
    ts_v = int(now_ms if now_ms is not None else time.time() * 1000)
    rows: list[dict[str, Any]] = []
    with ledger._file_lock():
        local = ledger.get_net_positions(venue=venue)
        for coin in sorted((set(local) | {str(c) for c in exchange_positions}) - (foreign_coins or set())):
            if coins is not None and coin not in coins:
                continue
            exchange_qty = _validate_finite("exchange_qty", exchange_positions.get(coin, 0.0), allow_none=False)
            assert exchange_qty is not None
            local_qty = local.get(coin, 0.0)
            diff = exchange_qty - local_qty
            if abs(diff) <= 1e-12:
                continue
            side = "buy" if diff > 0.0 else "sell"
            px = _opt_finite_float((mark_prices or {}).get(coin))
            row = {"coin": coin, "local_qty": local_qty, "exchange_qty": exchange_qty, "reason": str(reason)}
            ledger.append_event(
                OrderEventType.ORDER_FILLED,
                cloid=generate_cloid(venue, "position_baseline", coin, side, ts_v),
                venue=venue,
                strategy_id="position_baseline",
                coin=coin,
                side=side,
                order_sz=abs(diff),
                fill_sz=abs(diff),
                fill_px=px if px is not None and px > 0.0 else None,
                dedup_key=f"baseline:{venue}:{coin}:{ts_v}",
                payload=row,
                ts_ms=ts_v,
            )
            rows.append(row)
    return rows
