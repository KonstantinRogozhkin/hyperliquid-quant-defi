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

from collections.abc import Iterator
import contextlib
from dataclasses import dataclass
try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX fallback
    fcntl = None  # type: ignore[assignment]
import json
import logging
import math
import os
from pathlib import Path
import sqlite3
import time
from typing import Any

from hl_quant.common.env import order_ledger_max_db_mb
from hl_quant.domain.contracts import (
    NON_TERMINAL_STATES,
    OrderEventType,
    OrderState,
    fill_dedup_key,
    generate_cloid,
)
from hl_quant.storage.ledger_sqlite import (
    DEFAULT_BUSY_TIMEOUT_MS as _DEFAULT_BUSY_TIMEOUT_MS,
    DEFAULT_CHECKPOINT_INTERVAL_SEC as _DEFAULT_CHECKPOINT_INTERVAL_SEC,
    DEFAULT_CHECKPOINT_WRITES as _DEFAULT_CHECKPOINT_WRITES,
    DEFAULT_MAX_CORRUPT_SNAPSHOTS as _DEFAULT_MAX_CORRUPT_SNAPSHOTS,
    DEFAULT_MAX_DB_MB as _DEFAULT_MAX_DB_MB,
    DEFAULT_WAL_AUTOCHECKPOINT as _DEFAULT_WAL_AUTOCHECKPOINT,
    SCHEMA_SQL as _SCHEMA_SQL,
    WAL_CHECKPOINT_MODES as _WAL_CHECKPOINT_MODES,
    compact_and_rollover_db,
    env_nonneg_float as _env_nonneg_float,
    env_nonneg_int as _env_nonneg_int,
    fold_order_rows,
    get_path_rlock as _get_path_rlock,
    is_corruption_error as _is_corruption_error,
    open_rw_connection,
    plan_reconcile_fills_for_order,
    prune_ledger_backups,
    quarantine_corrupt_files,
    reconnect_if_db_replaced,
    resolve_synchronous_mode as _resolve_synchronous_mode,
    stat_db_identity,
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


def _fold_rows(rows: list[sqlite3.Row]) -> OrderRecord | None:
    return fold_order_rows(rows, OrderRecord)


class OrderLedger:
    """Append-only SQLite WAL order event store and startup reconciler."""

    def __init__(
        self,
        db_path: Path | str,
        *,
        read_only: bool = False,
        synchronous: str | None = None,
        busy_timeout_ms: int = _DEFAULT_BUSY_TIMEOUT_MS,
        wal_autocheckpoint: int = _DEFAULT_WAL_AUTOCHECKPOINT,
        checkpoint_every_writes: int | None = None,
        checkpoint_interval_sec: float | None = None,
        max_db_bytes: int | None = None,
        auto_checkpoint: bool = True,
    ) -> None:
        self.db_path = Path(db_path)
        self.lock_path = Path(f"{self.db_path}.lock")
        self.read_only = bool(read_only)
        self._synchronous_mode = _resolve_synchronous_mode(synchronous)
        self._busy_timeout_ms = max(1_000, int(busy_timeout_ms))
        self._wal_autocheckpoint = max(100, int(wal_autocheckpoint))
        self._auto_checkpoint = bool(auto_checkpoint)
        self._checkpoint_every_writes = (
            max(1, int(checkpoint_every_writes))
            if checkpoint_every_writes is not None
            else max(1, _env_nonneg_int("HL_LEDGER_CHECKPOINT_WRITES", _DEFAULT_CHECKPOINT_WRITES))
        )
        self._checkpoint_interval_sec = (
            max(1.0, float(checkpoint_interval_sec))
            if checkpoint_interval_sec is not None
            else max(1.0, _env_nonneg_float("HL_LEDGER_CHECKPOINT_SEC", _DEFAULT_CHECKPOINT_INTERVAL_SEC))
        )
        if max_db_bytes is not None:
            self._max_db_bytes = max(0, int(max_db_bytes))
        else:
            env_mb = order_ledger_max_db_mb(_DEFAULT_MAX_DB_MB)
            self._max_db_bytes = int(env_mb * 1024 * 1024) if env_mb > 0.0 else 0

        self._rlock = _get_path_rlock(self.lock_path)
        self._lock_depth = 0
        self._lock_fd: int | None = None
        self._lock_exclusive = False
        self._writes_since_checkpoint = 0
        self._last_checkpoint_mono = time.monotonic()
        self._total_maintenance_ns = 0
        self._conn: sqlite3.Connection | None = None
        self._db_identity: tuple[int, int] | None = None

        if self.read_only:
            uri = f"file:{self.db_path.resolve()}?mode=ro"
            self._conn = sqlite3.connect(uri, uri=True, timeout=self._busy_timeout_ms / 1000.0)
            self._conn.row_factory = sqlite3.Row
            self._conn.execute(f"PRAGMA busy_timeout={self._busy_timeout_ms};")
        else:
            self._conn = self._open_rw_with_recovery()
        self._db_identity = stat_db_identity(self.db_path)

    @contextlib.contextmanager
    def _file_lock(self, *, shared: bool = False) -> Iterator[None]:
        """Acquire re-entrant thread RLock + POSIX advisory ``fcntl.flock`` on ``<db_path>.lock``."""
        with self._rlock:
            if self._lock_depth > 0:
                if (
                    not shared
                    and not self._lock_exclusive
                    and not self.read_only
                    and fcntl is not None
                    and self._lock_fd is not None
                ):
                    fcntl.flock(self._lock_fd, fcntl.LOCK_EX)
                    self._lock_exclusive = True
                self._lock_depth += 1
                try:
                    yield
                finally:
                    self._lock_depth -= 1
                return

            fd: int | None = None
            if fcntl is not None:
                try:
                    if not self.read_only:
                        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
                    flags = os.O_RDONLY if (self.read_only and shared) else (os.O_CREAT | os.O_RDWR)
                    fd = os.open(str(self.lock_path), flags, 0o644)
                    lock_op = fcntl.LOCK_SH if shared else fcntl.LOCK_EX
                    fcntl.flock(fd, lock_op)
                except OSError:
                    if fd is not None:
                        try:
                            os.close(fd)
                        except OSError:
                            pass
                        fd = None
                    if not self.read_only:
                        raise

            self._lock_fd = fd
            self._lock_exclusive = not shared
            self._lock_depth = 1
            try:
                self._sync_conn_identity()
                yield
            finally:
                self._lock_depth = 0
                self._lock_exclusive = False
                self._lock_fd = None
                if fd is not None:
                    try:
                        if fcntl is not None:
                            fcntl.flock(fd, fcntl.LOCK_UN)
                    except OSError:
                        pass
                    try:
                        os.close(fd)
                    except OSError:
                        pass

    def _open_rw(self) -> sqlite3.Connection:
        return open_rw_connection(
            self.db_path,
            schema_sql=_SCHEMA_SQL,
            busy_timeout_ms=self._busy_timeout_ms,
            wal_autocheckpoint=self._wal_autocheckpoint,
            synchronous_mode=self._synchronous_mode,
        )

    @property
    def total_maintenance_ns(self) -> int:
        """Cumulative monotonic nanoseconds spent inside WAL checkpoint/compaction maintenance."""
        return self._total_maintenance_ns

    def _quarantine_corrupt_files(self, exc: BaseException) -> list[Path]:
        return quarantine_corrupt_files(
            self.db_path,
            exc,
            max_corrupt_snapshots=_DEFAULT_MAX_CORRUPT_SNAPSHOTS,
            max_dir_bytes=(3 * self._max_db_bytes if self._max_db_bytes > 0 else 0),
        )

    def _open_rw_with_recovery(self) -> sqlite3.Connection:
        with self._file_lock():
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
                conn = self._open_rw()
            except sqlite3.DatabaseError as exc:
                if not _is_corruption_error(exc):
                    raise
                self._quarantine_corrupt_files(exc)
                conn = self._open_rw()
            prune_ledger_backups(
                self.db_path,
                max_corrupt_snapshots=_DEFAULT_MAX_CORRUPT_SNAPSHOTS,
                max_dir_bytes=(3 * self._max_db_bytes if self._max_db_bytes > 0 else 0),
            )
            return conn

    def wal_checkpoint(self, mode: str = "TRUNCATE") -> tuple[int, int, int] | None:
        """Execute ``PRAGMA wal_checkpoint(<mode>)`` on a read-write ledger connection."""
        if self.read_only:
            return None
        mode_norm = str(mode or "TRUNCATE").strip().upper()
        if mode_norm not in _WAL_CHECKPOINT_MODES:
            raise ValueError(f"Unsupported WAL checkpoint mode: {mode!r}")
        with self._file_lock():
            conn = self._require_conn()
            row = conn.execute(f"PRAGMA wal_checkpoint({mode_norm});").fetchone()
            self._writes_since_checkpoint = 0
            self._last_checkpoint_mono = time.monotonic()
            if row is None:
                return None
            return (int(row[0]), int(row[1]), int(row[2]))

    def _maybe_auto_checkpoint(self) -> None:
        if not self._auto_checkpoint or self.read_only or self._writes_since_checkpoint <= 0:
            return
        now_mono = time.monotonic()
        due_writes = self._writes_since_checkpoint >= self._checkpoint_every_writes
        due_time = (now_mono - self._last_checkpoint_mono) >= self._checkpoint_interval_sec
        if not (due_writes or due_time):
            return
        self.run_deferred_maintenance(force=True)

    def run_deferred_maintenance(self, *, force: bool = False) -> bool:
        """Run WAL checkpoint + oversized rollover + backup pruning outside hot ack timers."""
        if self.read_only:
            return False
        now_mono = time.monotonic()
        if not force:
            if self._writes_since_checkpoint <= 0:
                return False
            due_writes = self._writes_since_checkpoint >= self._checkpoint_every_writes
            due_time = (now_mono - self._last_checkpoint_mono) >= self._checkpoint_interval_sec
            if not (due_writes or due_time):
                return False
        m_t0 = time.perf_counter_ns()
        try:
            try:
                self.wal_checkpoint("TRUNCATE")
            except sqlite3.DatabaseError:
                self._writes_since_checkpoint = 0
                self._last_checkpoint_mono = now_mono
            if self._max_db_bytes > 0:
                try:
                    self.rotate_if_oversized(max_db_bytes=self._max_db_bytes)
                except Exception:
                    pass
            else:
                prune_ledger_backups(self.db_path, max_corrupt_snapshots=_DEFAULT_MAX_CORRUPT_SNAPSHOTS)
        finally:
            self._total_maintenance_ns += max(0, time.perf_counter_ns() - m_t0)
        return True

    def rotate_if_oversized(
        self,
        *,
        max_db_bytes: int,
        max_archives: int = 2,
        now_ms: int | None = None,
    ) -> Path | None:
        """Archive and rollover an oversized DB while preserving append-only immutability."""
        if self.read_only or max_db_bytes <= 0:
            return None
        with self._file_lock():
            conn = self._require_conn()
            try:
                archive_path, new_conn = compact_and_rollover_db(
                    db_path=self.db_path,
                    conn=conn,
                    schema_sql=_SCHEMA_SQL,
                    busy_timeout_ms=self._busy_timeout_ms,
                    wal_autocheckpoint=self._wal_autocheckpoint,
                    synchronous_mode=self._synchronous_mode,
                    max_db_bytes=max_db_bytes,
                    max_archives=max_archives,
                    now_ms=now_ms,
                    hot_backup_fn=self.hot_backup,
                    open_orders=self.get_open_orders(),
                    get_net_positions_fn=lambda v: self.get_net_positions(venue=v),
                    last_fill_prices_fn=lambda v: self._last_fill_prices(venue=v),
                    side_sign_fn=_side_sign,
                )
            except Exception:
                self._conn = None
                self._db_identity = None
                raise
            self._conn = new_conn
            self._db_identity = stat_db_identity(self.db_path)
            if archive_path is not None:
                self._writes_since_checkpoint = 0
                self._last_checkpoint_mono = time.monotonic()
            return archive_path

    def _sync_conn_identity(self) -> None:
        if self._conn is None:
            return
        self._conn, self._db_identity = reconnect_if_db_replaced(
            self.db_path, self._conn, self._db_identity,
            read_only=self.read_only, busy_timeout_ms=self._busy_timeout_ms, open_rw_fn=self._open_rw_with_recovery,
        )

    def _require_conn(self) -> sqlite3.Connection:
        self._sync_conn_identity()
        if self._conn is None:
            raise RuntimeError("OrderLedger connection is closed")
        return self._conn

    def __enter__(self) -> OrderLedger:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def close(self) -> None:
        if self._conn is not None:
            if not self.read_only and self._writes_since_checkpoint > 0:
                try:
                    self.wal_checkpoint("TRUNCATE")
                except Exception:
                    pass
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
            with self._file_lock():
                conn = self._require_conn()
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
                self._writes_since_checkpoint += 1
                self._maybe_auto_checkpoint()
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

        with self._file_lock():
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

            event_kwargs: dict[str, Any] = {
                "cloid": cloid,
                "venue": venue,
                "strategy_id": strategy_id,
                "coin": coin,
                "side": side,
                "tif": existing.tif if existing is not None else "Alo",
                "reduce_only": existing.reduce_only if existing is not None else False,
                "oid": effective_oid,
                "limit_px": existing.limit_px if existing is not None else None,
                "order_sz": order_sz,
                "fill_sz": f_sz,
                "fill_px": f_px,
                "fee_usd": fee_v,
                "payload": fill_payload,
                "ts_ms": effective_ts,
            }
            seq = self.append_event(ev_type, dedup_key=dkey, **event_kwargs)
            if seq is None and venue == "paper_l2":
                conn = self._require_conn()
                colliding = conn.execute(
                    "SELECT cloid FROM order_events WHERE dedup_key = ? LIMIT 1",
                    (dkey,),
                ).fetchone()
                if colliding is not None and str(colliding["cloid"]) != str(cloid):
                    oid_tok = effective_oid if effective_oid is not None else ""
                    fb_key = f"fb:{coin}|{oid_tok}|{side}|{round(f_sz, 8)}|{effective_ts}|{cloid}"
                    _logger.warning(
                        "OrderLedger.record_fill paper_l2 dedup_key collision on %r (existing cloid=%s != %s); retrying with %r",
                        dkey,
                        colliding["cloid"],
                        cloid,
                        fb_key,
                    )
                    seq = self.append_event(ev_type, dedup_key=fb_key, **event_kwargs)
                    if seq is None and tid is not None and str(tid).strip() != "":
                        fb_row = conn.execute(
                            "SELECT payload_json FROM order_events WHERE dedup_key = ? LIMIT 1",
                            (fb_key,),
                        ).fetchone()
                        if fb_row is not None:
                            try:
                                prev_tid = json.loads(str(fb_row["payload_json"])).get("tid")
                            except Exception:
                                prev_tid = None
                            if str(prev_tid) != str(tid):
                                seq = self.append_event(ev_type, dedup_key=f"{fb_key}|{tid}", **event_kwargs)
            return seq

    def get_order(self, cloid: str) -> OrderRecord | None:
        """Fold all lifecycle events for ``cloid`` into an immutable ``OrderRecord``."""
        with self._file_lock(shared=True):
            conn = self._require_conn()
            rows = conn.execute(
                "SELECT * FROM order_events WHERE cloid = ? ORDER BY seq ASC",
                (str(cloid),),
            ).fetchall()
        if not rows:
            return None
        return _fold_rows(rows)

    def tracks_order(self, *, cloid: str | None, oid: int | None) -> bool:
        """Whether an order with this ``cloid`` or exchange ``oid`` was sent through this ledger."""
        with self._file_lock(shared=True):
            row = self._require_conn().execute(
                "SELECT 1 FROM order_events WHERE (cloid = ? OR oid = ?) AND event_type NOT IN (?, ?) LIMIT 1",
                (str(cloid or ""), oid, *sorted(_UNTRACKED_EVENT_TYPES)),
            ).fetchone()
        return row is not None

    def _get_all_orders(
        self,
        *,
        venue: str | None = None,
        strategy_id: str | None = None,
    ) -> list[OrderRecord]:
        with self._file_lock(shared=True):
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
        with self._file_lock(shared=True):
            return [
                rec
                for rec in self._get_all_orders(venue=venue, strategy_id=strategy_id)
                if rec.state in NON_TERMINAL_STATES
            ]

    def get_net_positions(self, *, venue: str | None = None) -> dict[str, float]:
        """Fold signed filled base quantities per coin (omitting ``abs(qty) <= 1e-12``)."""
        with self._file_lock(shared=True):
            conn = self._require_conn()
            if venue is not None:
                rows = conn.execute("SELECT coin, side, fill_sz FROM order_events WHERE fill_sz > 0.0 AND venue = ? ORDER BY seq ASC", (str(venue),)).fetchall()
            else:
                rows = conn.execute("SELECT coin, side, fill_sz FROM order_events WHERE fill_sz > 0.0 ORDER BY seq ASC").fetchall()

        net: dict[str, float] = {}
        for row in rows:
            sign = _side_sign(str(row["side"]))
            if sign == 0.0:
                continue
            coin = str(row["coin"])
            net[coin] = net.get(coin, 0.0) + sign * float(row["fill_sz"])
        return {c: qty for c, qty in sorted(net.items()) if abs(qty) > 1e-12}

    def _last_fill_prices(self, *, venue: str | None = None) -> dict[str, float]:
        with self._file_lock(shared=True):
            conn = self._require_conn()
            if venue is not None:
                rows = conn.execute("SELECT coin, fill_px FROM order_events WHERE fill_sz > 0.0 AND fill_px IS NOT NULL AND venue = ? ORDER BY seq ASC", (str(venue),)).fetchall()
            else:
                rows = conn.execute("SELECT coin, fill_px FROM order_events WHERE fill_sz > 0.0 AND fill_px IS NOT NULL ORDER BY seq ASC").fetchall()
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

    def is_unused(self, *, venue: str) -> bool:
        """``True`` when this file never tracked ``venue``: no order event there and no boot reconciliation yet."""
        with self._file_lock(shared=True):
            conn = self._require_conn()
            return (
                conn.execute("SELECT 1 FROM order_events WHERE venue = ? LIMIT 1", (str(venue),)).fetchone() is None
                and conn.execute("SELECT 1 FROM reconciliation_runs LIMIT 1").fetchone() is None
            )

    def record_position_baseline(
        self,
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
        with self._file_lock():
            local = self.get_net_positions(venue=venue)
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
                self.append_event(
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
        ts_v = int(now_ms if now_ms is not None else time.time() * 1000)
        foreign_c = {str(c) for c in (foreign_coins or set()) if c}
        foreign_oids = {int(o) for o in (foreign_order_oids or set())}

        with self._file_lock():
            conn = self._require_conn()
            return self._reconcile_on_boot_locked(
                conn=conn,
                exchange_open_orders=exchange_open_orders,
                exchange_positions=exchange_positions,
                recent_fills=recent_fills,
                venue=venue,
                foreign_c=foreign_c,
                foreign_oids=foreign_oids,
                max_pos_drift_usd=max_pos_drift_usd,
                mark_prices=mark_prices,
                ts_v=ts_v,
            )

    def _reconcile_on_boot_locked(
        self,
        *,
        conn: sqlite3.Connection,
        exchange_open_orders: list[dict[str, Any]],
        exchange_positions: dict[str, float],
        recent_fills: list[dict[str, Any]] | None,
        venue: str,
        foreign_c: set[str],
        foreign_oids: set[int],
        max_pos_drift_usd: float,
        mark_prices: dict[str, float] | None,
        ts_v: int,
    ) -> BootReconciliationReport:

        # Track orders known before fill ingestion so orders completed by recent_fills are reported cleanly.
        pre_orders = self._get_all_orders(venue=venue)
        pre_open_cloids = {rec.cloid for rec in pre_orders if rec.state in NON_TERMINAL_STATES}
        by_cloid = {rec.cloid: rec for rec in pre_orders}
        by_oid = {rec.oid: rec for rec in pre_orders if rec.oid is not None}

        # 1. Ingest recent_fills matching known ledger cloid/oid idempotently (netting aggregate placement fills).
        grouped_fills: dict[str, list[tuple[dict[str, Any], float, float, float, int | None, int]]] = {}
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
            grouped_fills.setdefault(matched_rec.cloid, []).append(
                (fill, abs(f_sz), f_px, f_fee if f_fee is not None else 0.0, f_oid, f_ts if f_ts is not None else ts_v)
            )
        for m_cloid, f_items in grouped_fills.items():
            matched_rec = by_cloid[m_cloid]
            for fill, eff_sz, f_px, eff_fee, f_oid, f_ts in plan_reconcile_fills_for_order(conn, m_cloid, f_items):
                self.record_fill(
                    cloid=matched_rec.cloid,
                    venue=matched_rec.venue,
                    strategy_id=matched_rec.strategy_id,
                    coin=matched_rec.coin,
                    side=matched_rec.side,
                    fill_sz=eff_sz,
                    fill_px=f_px,
                    fee_usd=eff_fee,
                    oid=f_oid if f_oid is not None else matched_rec.oid,
                    tid=fill.get("tid"),
                    raw_fill=fill,
                    ts_ms=f_ts,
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
            elif rec.state == OrderState.CANCEL_PENDING or (
                # The exchange drops a reduce-only order itself once the position is gone. Had it filled
                # instead, the position comparison below would still catch the difference.
                rec.reduce_only and not _opt_finite_float(exchange_positions.get(rec.coin))
            ):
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

            def _record_unpriced(drift_row: dict[str, Any], diff_val: float, c: str = coin, ev: float = ex_val) -> None:
                position_drifts.append(drift_row)
                self.append_event(
                    OrderEventType.UNTRACKED_EXCHANGE_POSITION, cloid=f"untracked_pos:{venue}:{c}", venue=venue,
                    strategy_id="reconcile_on_boot", coin=c, side="buy" if ev >= 0.0 else "sell",
                    tif="", payload=drift_row, ts_ms=ts_v,
                )
                breaches.append(f"boot_position_drift_unpriced:{c}:{diff_val:.8f}")

            if mark_prices is not None:
                mark_px = _opt_finite_float(mark_prices.get(coin)) or last_px_map.get(coin)
                if mark_px is None or mark_px <= 0.0 or not math.isfinite(mark_px):
                    diff = ex_val - loc_qty
                    if abs(diff) > 1e-12:
                        _record_unpriced({"coin": coin, "local_qty": round(loc_qty, 8), "exchange_qty": round(ex_val, 8), "diff_qty": round(diff, 8), "unpriced": True, "untracked": (coin not in known_ledger_coins) and abs(ex_val) > 1e-12}, diff)
                    continue
                loc_usd, ex_usd = loc_qty * mark_px, ex_val * mark_px
            else:
                ref_px = last_px_map.get(coin)
                if abs(loc_qty) > 1e-12 and (ref_px is None or ref_px <= 0.0 or not math.isfinite(ref_px)):
                    _record_unpriced({"coin": coin, "local_qty": round(loc_qty, 8), "exchange_notional_usd": round(ex_val, 2), "unpriced": True, "untracked": (coin not in known_ledger_coins) and abs(ex_val) > 1e-12}, ex_val - loc_qty)
                    continue
                loc_usd, ex_usd = ((loc_qty * ref_px) if (ref_px is not None and ref_px > 0.0) else 0.0), ex_val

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
        self._writes_since_checkpoint += 1
        self._maybe_auto_checkpoint()
        return report

    def export_summary_json(self, path: Path, *, now_ms: int | None = None) -> dict[str, Any]:
        """Atomically write a compact read-only JSON summary for ``backend:ro`` consumers."""
        ts_v = int(now_ms if now_ms is not None else time.time() * 1000)

        with self._file_lock(shared=True):
            conn = self._require_conn()
            total_row = conn.execute("SELECT COUNT(*) AS cnt FROM order_events").fetchone()
            total_events = int(total_row["cnt"]) if total_row is not None else 0

            recon_cnt_row = conn.execute("SELECT COUNT(*) AS cnt FROM reconciliation_runs").fetchone()
            recon_runs_count = int(recon_cnt_row["cnt"]) if recon_cnt_row is not None else 0

            open_orders_list = [rec.to_dict() for rec in self.get_open_orders()]
            net_positions = {c: round(q, 10) for c, q in self.get_net_positions().items()}

            last_row = conn.execute(
                "SELECT run_id, ts_ms, ok, breaches_json, summary_json FROM reconciliation_runs ORDER BY run_id DESC LIMIT 1"
            ).fetchone()
        last_recon: dict[str, Any] | None = None
        if last_row is not None:
            last_recon = {"run_id": int(last_row["run_id"]), "ts_ms": int(last_row["ts_ms"]), "ok": bool(last_row["ok"]), "breaches": json.loads(str(last_row["breaches_json"])), "summary": json.loads(str(last_row["summary_json"]))}
        summary: dict[str, Any] = {"observed_at_ms": ts_v, "total_events": total_events, "open_orders_count": len(open_orders_list), "open_orders": open_orders_list, "net_positions": net_positions, "reconciliation_runs_count": recon_runs_count, "last_reconciliation": last_recon}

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
        with self._file_lock(shared=True):
            conn = self._require_conn()
            dest = Path(dest_path)
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_name(f".{dest.name}.{os.getpid()}.{time.time_ns()}.tmp")
            try:
                dst_conn = sqlite3.connect(str(tmp), timeout=self._busy_timeout_ms / 1000.0)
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
