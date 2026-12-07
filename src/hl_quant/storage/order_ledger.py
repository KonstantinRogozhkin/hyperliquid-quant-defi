"""Append-only SQLite WAL OrderLedger with deterministic cloid, fill deduplication, and boot reconciliation.

Design invariants (ADR-001 v2.1):
- Append-only durability: ``order_events`` and ``reconciliation_runs`` enforce immutability via
  SQLite ``BEFORE UPDATE`` and ``BEFORE DELETE`` ``RAISE(ABORT, ...)`` triggers.
- Deterministic 128-bit ``cloid`` generation compatible with Hyperliquid order APIs.
- Idempotent fill recording via canonical ``fill_dedup_key`` and ``UNIQUE`` constraint on ``dedup_key``.
- Fail-closed startup reconciliation (``reconcile_on_boot``) reconciling non-terminal orders,
  untracked exchange orders, and position drift against live exchange state.
- ``:ro`` backend isolation: ``export_summary_json`` writes atomic JSON snapshots so read-only
  containers never open live WAL ``.sqlite3`` files directly.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import logging
import math
import os
from pathlib import Path
import sqlite3
import time
from typing import Any

from hl_quant.domain.contracts import (
    NON_TERMINAL_STATES,
    OrderEventType,
    OrderState,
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

_BUY_SIDES = frozenset({"buy", "b", "long", "bid"})
_SELL_SIDES = frozenset({"sell", "s", "a", "short", "ask"})

_logger = logging.getLogger(__name__)
_WAL_CHECKPOINT_MODES = frozenset({"PASSIVE", "FULL", "RESTART", "TRUNCATE"})
_CORRUPTION_ERR_TOKENS = (
    "file is not a database",
    "database disk image is malformed",
    "malformed",
    "corrupt",
    "not a valid sqlite",
)


def _is_corruption_error(exc: sqlite3.DatabaseError) -> bool:
    if not isinstance(exc, sqlite3.OperationalError):
        return True
    msg = str(exc).lower()
    return any(tok in msg for tok in _CORRUPTION_ERR_TOKENS)

_UNTRACKED_EVENT_TYPES: frozenset[str] = frozenset(
    {
        OrderEventType.UNTRACKED_EXCHANGE_ORDER.value,
        OrderEventType.UNTRACKED_EXCHANGE_POSITION.value,
    }
)


@dataclass(frozen=True)
class OrderRecord:
    cloid: str
    oid: int | None
    venue: str
    strategy_id: str
    coin: str
    side: str
    tif: str
    reduce_only: bool
    state: OrderState
    limit_px: float | None
    order_sz: float | None
    filled_sz: float
    avg_fill_px: float | None
    cum_fee_usd: float
    created_ms: int
    updated_ms: int
    event_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "cloid": self.cloid,
            "oid": self.oid,
            "venue": self.venue,
            "strategy_id": self.strategy_id,
            "coin": self.coin,
            "side": self.side,
            "tif": self.tif,
            "reduce_only": self.reduce_only,
            "state": self.state.value,
            "limit_px": self.limit_px,
            "order_sz": self.order_sz,
            "filled_sz": self.filled_sz,
            "avg_fill_px": self.avg_fill_px,
            "cum_fee_usd": self.cum_fee_usd,
            "created_ms": self.created_ms,
            "updated_ms": self.updated_ms,
            "event_count": self.event_count,
        }


@dataclass(frozen=True)
class BootReconciliationReport:
    ok: bool
    ts_ms: int
    breaches: list[str]
    reconciled_open: list[str]
    reconciled_filled: list[str]
    reconciled_cancelled: list[str]
    lost_in_flight: list[str]
    untracked_orders: list[dict[str, Any]]
    position_drifts: list[dict[str, Any]]

    @property
    def reconciled_orders(self) -> list[str]:
        return [*self.reconciled_open, *self.reconciled_filled, *self.reconciled_cancelled]

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "ts_ms": self.ts_ms,
            "breaches": list(self.breaches),
            "reconciled_open": list(self.reconciled_open),
            "reconciled_filled": list(self.reconciled_filled),
            "reconciled_cancelled": list(self.reconciled_cancelled),
            "reconciled_orders": self.reconciled_orders,
            "lost_in_flight": list(self.lost_in_flight),
            "untracked_orders": list(self.untracked_orders),
            "position_drifts": list(self.position_drifts),
        }


def default_order_ledger_path(data_root: Path) -> Path:
    """Return canonical worker-side SQLite WAL path for ``OrderLedger``."""
    return Path(data_root) / "hl_order_ledger" / "order_ledger.sqlite3"


def _validate_finite(name: str, value: float | None, *, allow_none: bool = True) -> float | None:
    if value is None:
        if allow_none:
            return None
        raise ValueError(f"{name} must not be None")
    f = float(value)
    if not math.isfinite(f):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return f


def _opt_int(value: Any) -> int | None:
    if value is None or value == "":
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _opt_finite_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _side_sign(side: str) -> float:
    s = str(side or "").strip().lower()
    if s in _BUY_SIDES:
        return 1.0
    if s in _SELL_SIDES:
        return -1.0
    return 0.0


_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS order_events (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    ts_ms INTEGER NOT NULL,
    event_type TEXT NOT NULL,
    cloid TEXT NOT NULL,
    oid INTEGER,
    venue TEXT NOT NULL,
    strategy_id TEXT NOT NULL,
    coin TEXT NOT NULL,
    side TEXT NOT NULL,
    tif TEXT NOT NULL,
    reduce_only INTEGER NOT NULL DEFAULT 0,
    limit_px REAL,
    order_sz REAL,
    fill_sz REAL NOT NULL DEFAULT 0.0,
    fill_px REAL,
    fee_usd REAL NOT NULL DEFAULT 0.0,
    dedup_key TEXT UNIQUE,
    payload_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS reconciliation_runs (
    run_id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts_ms INTEGER NOT NULL,
    ok INTEGER NOT NULL,
    breaches_json TEXT NOT NULL,
    summary_json TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_order_events_cloid_seq ON order_events (cloid, seq);
CREATE INDEX IF NOT EXISTS idx_order_events_oid ON order_events (oid);
CREATE INDEX IF NOT EXISTS idx_order_events_coin_ts ON order_events (coin, ts_ms);
CREATE INDEX IF NOT EXISTS idx_order_events_event_type ON order_events (event_type);

CREATE TRIGGER IF NOT EXISTS trg_order_events_no_update
BEFORE UPDATE ON order_events
BEGIN
    SELECT RAISE(ABORT, 'order_events is append-only');
END;

CREATE TRIGGER IF NOT EXISTS trg_order_events_no_delete
BEFORE DELETE ON order_events
BEGIN
    SELECT RAISE(ABORT, 'order_events is append-only');
END;

CREATE TRIGGER IF NOT EXISTS trg_reconciliation_runs_no_update
BEFORE UPDATE ON reconciliation_runs
BEGIN
    SELECT RAISE(ABORT, 'reconciliation_runs is append-only');
END;

CREATE TRIGGER IF NOT EXISTS trg_reconciliation_runs_no_delete
BEFORE DELETE ON reconciliation_runs
BEGIN
    SELECT RAISE(ABORT, 'reconciliation_runs is append-only');
END;
"""


def _fold_rows(rows: list[sqlite3.Row]) -> OrderRecord | None:
    lifecycle_rows = [r for r in rows if str(r["event_type"]) not in _UNTRACKED_EVENT_TYPES]
    if not lifecycle_rows:
        return None

    first = lifecycle_rows[0]
    cloid = str(first["cloid"])
    oid: int | None = None
    venue = str(first["venue"])
    strategy_id = str(first["strategy_id"])
    coin = str(first["coin"])
    side = str(first["side"])
    tif = str(first["tif"])
    reduce_only = bool(first["reduce_only"])
    limit_px: float | None = None
    order_sz: float | None = None
    filled_sz = 0.0
    fill_notional = 0.0
    weighted_fill_sz = 0.0
    cum_fee_usd = 0.0
    created_ms = int(first["ts_ms"])
    updated_ms = created_ms
    state = OrderState.PENDING_SUBMIT

    for row in lifecycle_rows:
        ev = OrderEventType(str(row["event_type"]))
        ts_v = int(row["ts_ms"])
        if ts_v < created_ms:
            created_ms = ts_v
        if ts_v > updated_ms:
            updated_ms = ts_v

        if row["oid"] is not None:
            oid = int(row["oid"])
        if not venue and row["venue"]:
            venue = str(row["venue"])
        if not strategy_id and row["strategy_id"]:
            strategy_id = str(row["strategy_id"])
        if not coin and row["coin"]:
            coin = str(row["coin"])
        if not side and row["side"]:
            side = str(row["side"])
        if ev in {OrderEventType.INTENT_CREATED, OrderEventType.ORDER_SUBMITTED, OrderEventType.ORDER_ACK_RESTING}:
            if row["tif"]:
                tif = str(row["tif"])
            reduce_only = bool(row["reduce_only"])
        if row["limit_px"] is not None:
            limit_px = float(row["limit_px"])
        if row["order_sz"] is not None:
            order_sz = float(row["order_sz"])

        f_sz = float(row["fill_sz"] or 0.0)
        f_px = float(row["fill_px"]) if row["fill_px"] is not None else None
        fee_v = float(row["fee_usd"] or 0.0)
        if f_sz > 0.0:
            filled_sz += f_sz
            if f_px is not None:
                fill_notional += f_sz * f_px
                weighted_fill_sz += f_sz
        cum_fee_usd += fee_v

        if ev == OrderEventType.INTENT_CREATED:
            state = OrderState.PENDING_SUBMIT
        elif ev == OrderEventType.ORDER_SUBMITTED:
            if state == OrderState.PENDING_SUBMIT:
                state = OrderState.SUBMITTED
        elif ev == OrderEventType.ORDER_ACK_RESTING:
            if state in {OrderState.PENDING_SUBMIT, OrderState.SUBMITTED}:
                state = OrderState.PARTIALLY_FILLED if filled_sz > 0.0 else OrderState.OPEN
        elif ev == OrderEventType.ORDER_PARTIAL_FILL:
            if order_sz is not None and order_sz > 0.0 and filled_sz >= order_sz - 1e-9:
                state = OrderState.FILLED
            elif state in NON_TERMINAL_STATES:
                state = OrderState.PARTIALLY_FILLED
        elif ev == OrderEventType.ORDER_FILLED:
            state = OrderState.FILLED
        elif ev == OrderEventType.ORDER_REJECTED:
            state = OrderState.REJECTED
        elif ev == OrderEventType.CANCEL_REQUESTED:
            if state in NON_TERMINAL_STATES:
                state = OrderState.CANCEL_PENDING
        elif ev == OrderEventType.ORDER_CANCELLED:
            state = OrderState.CANCELLED
        elif ev == OrderEventType.RECONCILED_OPEN:
            if filled_sz > 0.0 and (order_sz is None or filled_sz < order_sz - 1e-9):
                state = OrderState.PARTIALLY_FILLED
            else:
                state = OrderState.OPEN
        elif ev == OrderEventType.RECONCILED_FILLED:
            state = OrderState.FILLED
        elif ev == OrderEventType.RECONCILED_CANCELLED:
            state = OrderState.CANCELLED
        elif ev == OrderEventType.LOST_IN_FLIGHT:
            state = OrderState.LOST_IN_FLIGHT

    avg_fill_px = (fill_notional / weighted_fill_sz) if weighted_fill_sz > 0.0 else None
    return OrderRecord(
        cloid=cloid,
        oid=oid,
        venue=venue,
        strategy_id=strategy_id,
        coin=coin,
        side=side,
        tif=tif,
        reduce_only=reduce_only,
        state=state,
        limit_px=limit_px,
        order_sz=order_sz,
        filled_sz=filled_sz,
        avg_fill_px=avg_fill_px,
        cum_fee_usd=cum_fee_usd,
        created_ms=created_ms,
        updated_ms=updated_ms,
        event_count=len(lifecycle_rows),
    )


class OrderLedger:
    """Append-only SQLite WAL order event store and startup reconciler."""

    def __init__(self, db_path: Path | str, *, read_only: bool = False) -> None:
        self.db_path = Path(db_path)
        self.read_only = bool(read_only)
        self._conn: sqlite3.Connection | None = None

        if self.read_only:
            uri = f"file:{self.db_path.resolve()}?mode=ro"
            self._conn = sqlite3.connect(uri, uri=True, timeout=5.0)
            self._conn.row_factory = sqlite3.Row
            self._conn.execute("PRAGMA busy_timeout=5000;")
        else:
            self._conn = self._open_rw_with_recovery()

    def _open_rw(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), timeout=5.0)
        try:
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA synchronous=FULL;")
            conn.execute("PRAGMA busy_timeout=5000;")
            conn.execute("PRAGMA foreign_keys=ON;")
            conn.executescript(_SCHEMA_SQL)
            conn.execute("SELECT seq FROM order_events LIMIT 1;").fetchone()
            conn.execute("SELECT run_id FROM reconciliation_runs LIMIT 1;").fetchone()
            conn.commit()
            return conn
        except Exception:
            try:
                conn.close()
            except Exception:
                pass
            raise

    def _quarantine_corrupt_files(self, exc: BaseException) -> list[Path]:
        ts_ms = int(time.time() * 1000)
        quarantined: list[Path] = []
        for suffix in ("", "-wal", "-shm", "-journal"):
            src = Path(f"{self.db_path}{suffix}")
            if not src.exists():
                continue
            dst = Path(f"{src}.corrupt.{ts_ms}")
            idx = 1
            while dst.exists():
                dst = Path(f"{src}.corrupt.{ts_ms}.{idx}")
                idx += 1
            try:
                src.replace(dst)
                quarantined.append(dst)
            except FileNotFoundError:
                continue
        if quarantined:
            _logger.warning(
                "Quarantined corrupt OrderLedger SQLite file(s) %s after error: %s",
                [str(p) for p in quarantined],
                exc,
            )
        return quarantined

    def _open_rw_with_recovery(self) -> sqlite3.Connection:
        try:
            if self.db_path.is_file():
                st_size = self.db_path.stat().st_size
                if st_size > 0:
                    with self.db_path.open("rb") as fh:
                        header = fh.read(16)
                    if header != b"SQLite format 3\x00":
                        raise sqlite3.DatabaseError(
                            f"file is not a database (invalid header size={st_size})"
                        )
            return self._open_rw()
        except sqlite3.DatabaseError as exc:
            if not _is_corruption_error(exc):
                raise
            self._quarantine_corrupt_files(exc)
            return self._open_rw()

    def wal_checkpoint(self, mode: str = "TRUNCATE") -> tuple[int, int, int] | None:
        """Execute ``PRAGMA wal_checkpoint(<mode>)`` on a read-write ledger connection."""
        if self.read_only:
            return None
        mode_norm = str(mode or "TRUNCATE").strip().upper()
        if mode_norm not in _WAL_CHECKPOINT_MODES:
            raise ValueError(f"Unsupported WAL checkpoint mode: {mode!r}")
        conn = self._require_conn()
        row = conn.execute(f"PRAGMA wal_checkpoint({mode_norm});").fetchone()
        if row is None:
            return None
        return (int(row[0]), int(row[1]), int(row[2]))

    def _require_conn(self) -> sqlite3.Connection:
        if self._conn is None:
            raise RuntimeError("OrderLedger connection is closed")
        return self._conn

    def __enter__(self) -> OrderLedger:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    def append_event(
        self,
        event_type: OrderEventType | str,
        *,
        cloid: str,
        venue: str,
        strategy_id: str,
        coin: str,
        side: str,
        tif: str = "Alo",
        reduce_only: bool = False,
        oid: int | None = None,
        limit_px: float | None = None,
        order_sz: float | None = None,
        fill_sz: float = 0.0,
        fill_px: float | None = None,
        fee_usd: float = 0.0,
        dedup_key: str | None = None,
        payload: dict[str, Any] | None = None,
        ts_ms: int | None = None,
    ) -> int | None:
        """Append one immutable order event; returns ``seq`` or ``None`` if ``dedup_key`` already exists."""
        conn = self._require_conn()
        ev = OrderEventType(event_type).value
        lim_px_v = _validate_finite("limit_px", limit_px, allow_none=True)
        ord_sz_v = _validate_finite("order_sz", order_sz, allow_none=True)
        fill_sz_v = _validate_finite("fill_sz", fill_sz, allow_none=False)
        fill_px_v = _validate_finite("fill_px", fill_px, allow_none=True)
        fee_v = _validate_finite("fee_usd", fee_usd, allow_none=False)
        assert fill_sz_v is not None and fee_v is not None
        if fill_sz_v < 0.0:
            raise ValueError(f"fill_sz must be non-negative, got {fill_sz_v!r}")

        ts_v = int(ts_ms if ts_ms is not None else time.time() * 1000)
        oid_v = int(oid) if oid is not None else None
        dedup_v = str(dedup_key) if dedup_key is not None and str(dedup_key) != "" else None
        payload_json = json.dumps(payload if payload is not None else {}, allow_nan=False, default=str)

        try:
            with conn:
                cur = conn.execute(
                    """
                    INSERT INTO order_events (
                        ts_ms, event_type, cloid, oid, venue, strategy_id, coin, side, tif,
                        reduce_only, limit_px, order_sz, fill_sz, fill_px, fee_usd, dedup_key, payload_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        ts_v,
                        ev,
                        str(cloid),
                        oid_v,
                        str(venue),
                        str(strategy_id),
                        str(coin),
                        str(side),
                        str(tif),
                        1 if reduce_only else 0,
                        lim_px_v,
                        ord_sz_v,
                        fill_sz_v,
                        fill_px_v,
                        fee_v,
                        dedup_v,
                        payload_json,
                    ),
                )
            return int(cur.lastrowid) if cur.lastrowid is not None else None
        except sqlite3.IntegrityError:
            if dedup_v is not None:
                return None
            raise

    def record_fill(
        self,
        *,
        cloid: str,
        venue: str,
        strategy_id: str,
        coin: str,
        side: str,
        fill_sz: float,
        fill_px: float,
        fee_usd: float = 0.0,
        oid: int | None = None,
        tid: str | int | None = None,
        raw_fill: dict[str, Any] | None = None,
        is_complete: bool = False,
        ts_ms: int | None = None,
    ) -> int | None:
        """Record an exchange fill idempotently using canonical ``fill_dedup_key``."""
        f_sz = _validate_finite("fill_sz", fill_sz, allow_none=False)
        f_px = _validate_finite("fill_px", fill_px, allow_none=False)
        fee_v = _validate_finite("fee_usd", fee_usd, allow_none=False)
        assert f_sz is not None and f_px is not None and fee_v is not None

        fill_payload = dict(raw_fill) if isinstance(raw_fill, dict) else {}
        if tid is not None and str(tid).strip() != "":
            fill_payload["tid"] = tid
        effective_ts = int(ts_ms) if ts_ms is not None else int(fill_payload.get("time") or int(time.time() * 1000))

        existing = self.get_order(cloid)
        effective_oid = oid if oid is not None else (existing.oid if existing is not None else None)
        dkey = fill_dedup_key(
            fill_payload,
            coin=coin,
            oid=effective_oid,
            side=side,
            sz=f_sz,
            ts_ms=effective_ts,
        )

        cum_filled = (existing.filled_sz if existing is not None else 0.0) + f_sz
        order_sz = existing.order_sz if existing is not None else None
        complete = bool(is_complete) or (order_sz is not None and order_sz > 0.0 and cum_filled >= order_sz - 1e-9)
        ev_type = OrderEventType.ORDER_FILLED if complete else OrderEventType.ORDER_PARTIAL_FILL

        return self.append_event(
            ev_type,
            cloid=cloid,
            venue=venue,
            strategy_id=strategy_id,
            coin=coin,
            side=side,
            tif=existing.tif if existing is not None else "Alo",
            reduce_only=existing.reduce_only if existing is not None else False,
            oid=effective_oid,
            limit_px=existing.limit_px if existing is not None else None,
            order_sz=order_sz,
            fill_sz=f_sz,
            fill_px=f_px,
            fee_usd=fee_v,
            dedup_key=dkey,
            payload=fill_payload,
            ts_ms=effective_ts,
        )

    def get_order(self, cloid: str) -> OrderRecord | None:
        """Fold all lifecycle events for ``cloid`` into an immutable ``OrderRecord``."""
        conn = self._require_conn()
        rows = conn.execute(
            "SELECT * FROM order_events WHERE cloid = ? ORDER BY seq ASC",
            (str(cloid),),
        ).fetchall()
        if not rows:
            return None
        return _fold_rows(rows)

    def _get_all_orders(
        self,
        *,
        venue: str | None = None,
        strategy_id: str | None = None,
    ) -> list[OrderRecord]:
        conn = self._require_conn()
        clauses: list[str] = ["event_type NOT IN (?, ?)"]
        params: list[Any] = [
            OrderEventType.UNTRACKED_EXCHANGE_ORDER.value,
            OrderEventType.UNTRACKED_EXCHANGE_POSITION.value,
        ]
        if venue is not None:
            clauses.append("venue = ?")
            params.append(str(venue))
        if strategy_id is not None:
            clauses.append("strategy_id = ?")
            params.append(str(strategy_id))

        where_sql = " WHERE " + " AND ".join(clauses)
        rows = conn.execute(
            f"SELECT * FROM order_events{where_sql} ORDER BY cloid ASC, seq ASC",
            params,
        ).fetchall()

        grouped: dict[str, list[sqlite3.Row]] = {}
        for row in rows:
            grouped.setdefault(str(row["cloid"]), []).append(row)

        records: list[OrderRecord] = []
        for grp in grouped.values():
            rec = _fold_rows(grp)
            if rec is not None:
                records.append(rec)
        records.sort(key=lambda r: (r.created_ms, r.cloid))
        return records

    def get_open_orders(
        self,
        *,
        venue: str | None = None,
        strategy_id: str | None = None,
    ) -> list[OrderRecord]:
        """Return all managed orders whose folded state is in ``NON_TERMINAL_STATES``."""
        return [
            rec
            for rec in self._get_all_orders(venue=venue, strategy_id=strategy_id)
            if rec.state in NON_TERMINAL_STATES
        ]

    def get_net_positions(self, *, venue: str | None = None) -> dict[str, float]:
        """Fold signed filled base quantities per coin (omitting ``abs(qty) <= 1e-12``)."""
        conn = self._require_conn()
        if venue is not None:
            rows = conn.execute(
                "SELECT coin, side, fill_sz FROM order_events WHERE fill_sz > 0.0 AND venue = ? ORDER BY seq ASC",
                (str(venue),),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT coin, side, fill_sz FROM order_events WHERE fill_sz > 0.0 ORDER BY seq ASC"
            ).fetchall()

        net: dict[str, float] = {}
        for row in rows:
            sign = _side_sign(str(row["side"]))
            if sign == 0.0:
                continue
            coin = str(row["coin"])
            net[coin] = net.get(coin, 0.0) + sign * float(row["fill_sz"])
        return {c: qty for c, qty in sorted(net.items()) if abs(qty) > 1e-12}

    def _last_fill_prices(self, *, venue: str | None = None) -> dict[str, float]:
        conn = self._require_conn()
        if venue is not None:
            rows = conn.execute(
                "SELECT coin, fill_px FROM order_events WHERE fill_sz > 0.0 AND fill_px IS NOT NULL AND venue = ? ORDER BY seq ASC",
                (str(venue),),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT coin, fill_px FROM order_events WHERE fill_sz > 0.0 AND fill_px IS NOT NULL ORDER BY seq ASC"
            ).fetchall()
        prices: dict[str, float] = {}
        for row in rows:
            px = float(row["fill_px"])
            if px > 0.0 and math.isfinite(px):
                prices[str(row["coin"])] = px
        return prices

    def get_known_coins(self, *, venue: str | None = None) -> set[str]:
        """Return coins with non-terminal orders OR non-zero folded net positions."""
        coins = {rec.coin for rec in self.get_open_orders(venue=venue) if rec.coin}
        coins.update(self.get_net_positions(venue=venue).keys())
        return coins

    def reconcile_on_boot(
        self,
        exchange_open_orders: list[dict[str, Any]],
        exchange_positions: dict[str, float],
        recent_fills: list[dict[str, Any]] | None = None,
        *,
        venue: str = "testnet",
        foreign_coins: set[str] | None = None,
        foreign_order_oids: set[int] | None = None,
        max_pos_drift_usd: float = 25.0,
        mark_prices: dict[str, float] | None = None,
        now_ms: int | None = None,
    ) -> BootReconciliationReport:
        """Fail-closed startup reconciliation between local WAL ledger and exchange state.

        Position comparison semantics:
        - When ``mark_prices`` is provided, ``exchange_positions`` is interpreted as signed base
          quantities per coin and compared in USD via ``qty * mark_prices[coin]``.
        - When ``mark_prices`` is ``None``, ``exchange_positions`` is interpreted as signed USD
          notionals per coin and compared against ``local_qty * last_fill_px[coin]``.
        """
        conn = self._require_conn()
        ts_v = int(now_ms if now_ms is not None else time.time() * 1000)
        foreign_c = {str(c) for c in (foreign_coins or set()) if c}
        foreign_oids = {int(o) for o in (foreign_order_oids or set())}

        # Track orders known before fill ingestion so orders completed by recent_fills are reported cleanly.
        pre_orders = self._get_all_orders(venue=venue)
        pre_open_cloids = {rec.cloid for rec in pre_orders if rec.state in NON_TERMINAL_STATES}
        by_cloid = {rec.cloid: rec for rec in pre_orders}
        by_oid = {rec.oid: rec for rec in pre_orders if rec.oid is not None}

        # 1. Ingest recent_fills matching known ledger cloid/oid idempotently.
        for fill in recent_fills or []:
            if not isinstance(fill, dict):
                continue
            f_cloid = str(fill.get("cloid") or "").strip()
            f_oid = _opt_int(fill.get("oid"))
            matched_rec = by_cloid.get(f_cloid) if f_cloid else None
            if matched_rec is None and f_oid is not None:
                matched_rec = by_oid.get(f_oid)
            if matched_rec is None:
                continue

            f_sz = _opt_finite_float(fill.get("sz", fill.get("fill_sz")))
            f_px = _opt_finite_float(fill.get("px", fill.get("fill_px")))
            f_fee = _opt_finite_float(fill.get("fee", fill.get("fee_usd")))
            if f_sz is None or f_sz <= 0.0 or f_px is None:
                continue
            f_ts = _opt_int(fill.get("time", fill.get("ts_ms")))
            self.record_fill(
                cloid=matched_rec.cloid,
                venue=matched_rec.venue,
                strategy_id=matched_rec.strategy_id,
                coin=matched_rec.coin,
                side=matched_rec.side,
                fill_sz=abs(f_sz),
                fill_px=f_px,
                fee_usd=f_fee if f_fee is not None else 0.0,
                oid=f_oid if f_oid is not None else matched_rec.oid,
                tid=fill.get("tid"),
                raw_fill=fill,
                ts_ms=f_ts if f_ts is not None else ts_v,
            )

        # Refresh managed orders after fill ingestion.
        all_orders = self._get_all_orders(venue=venue)
        refreshed_by_cloid = {rec.cloid: rec for rec in all_orders}
        known_cloids = set(refreshed_by_cloid.keys())
        known_oids = {rec.oid for rec in all_orders if rec.oid is not None}
        known_ledger_coins = {rec.coin for rec in all_orders if rec.coin}

        # 2. Index exchange open orders by cloid and oid.
        ex_by_cloid: dict[str, dict[str, Any]] = {}
        ex_by_oid: dict[int, dict[str, Any]] = {}
        for eo in exchange_open_orders:
            if not isinstance(eo, dict):
                continue
            eo_cloid = str(eo.get("cloid") or "").strip()
            eo_oid = _opt_int(eo.get("oid"))
            if eo_cloid:
                ex_by_cloid[eo_cloid] = eo
            if eo_oid is not None:
                ex_by_oid[eo_oid] = eo

        breaches: list[str] = []
        reconciled_open: list[str] = []
        reconciled_filled: list[str] = []
        reconciled_cancelled: list[str] = []
        lost_in_flight: list[str] = []
        untracked_orders: list[dict[str, Any]] = []
        position_drifts: list[dict[str, Any]] = []

        # 3. Reconcile every non-terminal order (plus any pre-open order completed by recent_fills).
        for rec in all_orders:
            if rec.state not in NON_TERMINAL_STATES:
                if rec.cloid in pre_open_cloids and rec.state == OrderState.FILLED:
                    self.append_event(
                        OrderEventType.RECONCILED_FILLED,
                        cloid=rec.cloid,
                        venue=rec.venue,
                        strategy_id=rec.strategy_id,
                        coin=rec.coin,
                        side=rec.side,
                        tif=rec.tif,
                        reduce_only=rec.reduce_only,
                        oid=rec.oid,
                        limit_px=rec.limit_px,
                        order_sz=rec.order_sz,
                        payload={"source": "recent_fills"},
                        ts_ms=ts_v,
                    )
                    reconciled_filled.append(rec.cloid)
                continue

            matched_eo = ex_by_cloid.get(rec.cloid)
            if matched_eo is None and rec.oid is not None:
                matched_eo = ex_by_oid.get(rec.oid)

            if matched_eo is not None:
                linked_oid = _opt_int(matched_eo.get("oid"))
                eff_oid = linked_oid if linked_oid is not None else rec.oid
                if eff_oid is not None:
                    known_oids.add(eff_oid)
                self.append_event(
                    OrderEventType.RECONCILED_OPEN,
                    cloid=rec.cloid,
                    venue=rec.venue,
                    strategy_id=rec.strategy_id,
                    coin=rec.coin,
                    side=rec.side,
                    tif=rec.tif,
                    reduce_only=rec.reduce_only,
                    oid=eff_oid,
                    limit_px=rec.limit_px,
                    order_sz=rec.order_sz,
                    payload={"exchange_order": matched_eo},
                    ts_ms=ts_v,
                )
                reconciled_open.append(rec.cloid)
            elif rec.order_sz is not None and rec.order_sz > 0.0 and rec.filled_sz >= rec.order_sz - 1e-9:
                self.append_event(
                    OrderEventType.RECONCILED_FILLED,
                    cloid=rec.cloid,
                    venue=rec.venue,
                    strategy_id=rec.strategy_id,
                    coin=rec.coin,
                    side=rec.side,
                    tif=rec.tif,
                    reduce_only=rec.reduce_only,
                    oid=rec.oid,
                    limit_px=rec.limit_px,
                    order_sz=rec.order_sz,
                    payload={"filled_sz": rec.filled_sz},
                    ts_ms=ts_v,
                )
                reconciled_filled.append(rec.cloid)
            elif rec.state == OrderState.CANCEL_PENDING:
                self.append_event(
                    OrderEventType.RECONCILED_CANCELLED,
                    cloid=rec.cloid,
                    venue=rec.venue,
                    strategy_id=rec.strategy_id,
                    coin=rec.coin,
                    side=rec.side,
                    tif=rec.tif,
                    reduce_only=rec.reduce_only,
                    oid=rec.oid,
                    limit_px=rec.limit_px,
                    order_sz=rec.order_sz,
                    payload={"prior_state": rec.state.value},
                    ts_ms=ts_v,
                )
                reconciled_cancelled.append(rec.cloid)
            else:
                self.append_event(
                    OrderEventType.LOST_IN_FLIGHT,
                    cloid=rec.cloid,
                    venue=rec.venue,
                    strategy_id=rec.strategy_id,
                    coin=rec.coin,
                    side=rec.side,
                    tif=rec.tif,
                    reduce_only=rec.reduce_only,
                    oid=rec.oid,
                    limit_px=rec.limit_px,
                    order_sz=rec.order_sz,
                    payload={"prior_state": rec.state.value, "filled_sz": rec.filled_sz},
                    ts_ms=ts_v,
                )
                lost_in_flight.append(rec.cloid)
                breaches.append(f"lost_in_flight:{rec.coin}:{rec.cloid}")

        # 4. Detect untracked exchange open orders.
        for eo in exchange_open_orders:
            if not isinstance(eo, dict):
                continue
            coin = str(eo.get("coin") or "").strip()
            eo_oid = _opt_int(eo.get("oid"))
            eo_cloid = str(eo.get("cloid") or "").strip()
            if coin in foreign_c:
                continue
            if eo_oid is not None and eo_oid in foreign_oids:
                continue
            if (eo_cloid and eo_cloid in known_cloids) or (eo_oid is not None and eo_oid in known_oids):
                continue

            synthetic_cloid = eo_cloid or f"untracked:{coin}:{eo_oid if eo_oid is not None else 'none'}"
            eo_side = str(eo.get("side") or "")
            eo_lim = _opt_finite_float(eo.get("limitPx", eo.get("limit_px")))
            eo_sz = _opt_finite_float(eo.get("sz", eo.get("origSz", eo.get("order_sz"))))
            self.append_event(
                OrderEventType.UNTRACKED_EXCHANGE_ORDER,
                cloid=synthetic_cloid,
                venue=venue,
                strategy_id="reconcile_on_boot",
                coin=coin,
                side=eo_side,
                tif="",
                oid=eo_oid,
                limit_px=eo_lim,
                order_sz=eo_sz,
                payload=eo,
                ts_ms=ts_v,
            )
            untracked_orders.append(
                {
                    "coin": coin,
                    "oid": eo_oid,
                    "cloid": eo_cloid or None,
                    "side": eo_side,
                    "limit_px": eo_lim,
                    "sz": eo_sz,
                }
            )
            breaches.append(f"untracked_exchange_order:{coin}:{eo_oid}")

        # 5. Compare folded net positions against exchange_positions.
        local_qty_map = self.get_net_positions(venue=venue)
        last_px_map = self._last_fill_prices(venue=venue)
        all_coins = sorted((set(local_qty_map.keys()) | {str(c) for c in exchange_positions.keys()}) - foreign_c)

        for coin in all_coins:
            loc_qty = float(local_qty_map.get(coin, 0.0))
            ex_raw = _opt_finite_float(exchange_positions.get(coin))
            ex_val = ex_raw if ex_raw is not None else 0.0

            if mark_prices is not None:
                mark_px = _opt_finite_float(mark_prices.get(coin))
                if mark_px is None or mark_px <= 0.0:
                    mark_px = last_px_map.get(coin, 1.0)
                loc_usd = loc_qty * mark_px
                ex_usd = ex_val * mark_px
            else:
                ref_px = last_px_map.get(coin, 1.0)
                loc_usd = loc_qty * ref_px
                ex_usd = ex_val

            drift_usd = abs(ex_usd - loc_usd)
            is_untracked_ex = (coin not in known_ledger_coins) and abs(ex_val) > 1e-12 and abs(ex_usd) > 1e-6

            if drift_usd > float(max_pos_drift_usd) or is_untracked_ex:
                drift_row = {
                    "coin": coin,
                    "local_qty": round(loc_qty, 8),
                    "local_notional_usd": round(loc_usd, 2),
                    "exchange_notional_usd": round(ex_usd, 2),
                    "drift_usd": round(drift_usd, 2),
                    "untracked": is_untracked_ex,
                }
                position_drifts.append(drift_row)
                self.append_event(
                    OrderEventType.UNTRACKED_EXCHANGE_POSITION,
                    cloid=f"untracked_pos:{venue}:{coin}",
                    venue=venue,
                    strategy_id="reconcile_on_boot",
                    coin=coin,
                    side="buy" if ex_usd >= 0.0 else "sell",
                    tif="",
                    payload=drift_row,
                    ts_ms=ts_v,
                )
                breaches.append(f"boot_position_drift:{coin}:{drift_usd:.2f}")

        ok = len(breaches) == 0
        report = BootReconciliationReport(
            ok=ok,
            ts_ms=ts_v,
            breaches=breaches,
            reconciled_open=reconciled_open,
            reconciled_filled=reconciled_filled,
            reconciled_cancelled=reconciled_cancelled,
            lost_in_flight=lost_in_flight,
            untracked_orders=untracked_orders,
            position_drifts=position_drifts,
        )

        with conn:
            conn.execute(
                """
                INSERT INTO reconciliation_runs (ts_ms, ok, breaches_json, summary_json)
                VALUES (?, ?, ?, ?)
                """,
                (
                    ts_v,
                    1 if ok else 0,
                    json.dumps(breaches, allow_nan=False),
                    json.dumps(report.to_dict(), allow_nan=False),
                ),
            )
        return report

    def export_summary_json(self, path: Path, *, now_ms: int | None = None) -> dict[str, Any]:
        """Atomically write a compact read-only JSON summary for ``backend:ro`` consumers."""
        conn = self._require_conn()
        ts_v = int(now_ms if now_ms is not None else time.time() * 1000)

        total_row = conn.execute("SELECT COUNT(*) AS cnt FROM order_events").fetchone()
        total_events = int(total_row["cnt"]) if total_row is not None else 0

        open_orders_list = [rec.to_dict() for rec in self.get_open_orders()]
        net_positions = {c: round(q, 10) for c, q in self.get_net_positions().items()}

        last_row = conn.execute(
            "SELECT run_id, ts_ms, ok, breaches_json, summary_json FROM reconciliation_runs ORDER BY run_id DESC LIMIT 1"
        ).fetchone()
        last_recon: dict[str, Any] | None = None
        if last_row is not None:
            last_recon = {
                "run_id": int(last_row["run_id"]),
                "ts_ms": int(last_row["ts_ms"]),
                "ok": bool(last_row["ok"]),
                "breaches": json.loads(str(last_row["breaches_json"])),
                "summary": json.loads(str(last_row["summary_json"])),
            }

        summary: dict[str, Any] = {
            "observed_at_ms": ts_v,
            "total_events": total_events,
            "open_orders_count": len(open_orders_list),
            "open_orders": open_orders_list,
            "net_positions": net_positions,
            "last_reconciliation": last_recon,
        }

        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = out_path.with_name(f".{out_path.name}.{os.getpid()}.{time.time_ns()}.tmp")
        try:
            tmp_path.write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
            tmp_path.replace(out_path)
        finally:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
        return summary

    def hot_backup(self, dest_path: Path) -> Path:
        """Create an online consistent single-file SQLite snapshot via ``Connection.backup()``."""
        conn = self._require_conn()
        dest = Path(dest_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name(f".{dest.name}.{os.getpid()}.{time.time_ns()}.tmp")
        try:
            dst_conn = sqlite3.connect(str(tmp), timeout=5.0)
            try:
                conn.backup(dst_conn)
                dst_conn.execute("PRAGMA journal_mode=DELETE;")
                dst_conn.commit()
            finally:
                dst_conn.close()
            for suffix in ("-wal", "-shm", "-journal"):
                Path(f"{tmp}{suffix}").unlink(missing_ok=True)
            tmp.replace(dest)
        finally:
            tmp.unlink(missing_ok=True)
            for suffix in ("-wal", "-shm", "-journal"):
                Path(f"{tmp}{suffix}").unlink(missing_ok=True)
        return dest
