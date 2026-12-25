"""Low-level SQLite WAL locking, corruption quarantine, and append-only rollover helpers for OrderLedger."""

from __future__ import annotations

import json
import logging
import math
import os
from pathlib import Path
import sqlite3
import threading
import time
from typing import Any, Callable

from hl_quant.domain.contracts import NON_TERMINAL_STATES, OrderEventType, OrderState, generate_cloid

_logger = logging.getLogger(__name__)

WAL_CHECKPOINT_MODES = frozenset({"PASSIVE", "FULL", "RESTART", "TRUNCATE"})
SYNC_MODES = frozenset({"OFF", "NORMAL", "FULL", "EXTRA"})
DEFAULT_BUSY_TIMEOUT_MS = 10_000
DEFAULT_WAL_AUTOCHECKPOINT = 1_000
DEFAULT_CHECKPOINT_WRITES = 250
DEFAULT_CHECKPOINT_INTERVAL_SEC = 60.0
DEFAULT_MAX_DB_MB = 50.0
DEFAULT_MAX_CORRUPT_SNAPSHOTS = 2

_PATH_LOCKS_GUARD = threading.Lock()
_PATH_RLOCKS: dict[str, threading.RLock] = {}

_CORRUPTION_ERR_TOKENS = (
    "file is not a database",
    "database disk image is malformed",
    "malformed",
    "corrupt",
    "not a valid sqlite",
)

UNTRACKED_EVENT_TYPES: frozenset[str] = frozenset(
    {
        OrderEventType.UNTRACKED_EXCHANGE_ORDER.value,
        OrderEventType.UNTRACKED_EXCHANGE_POSITION.value,
    }
)

SCHEMA_SQL = """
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


def fold_order_rows(rows: list[sqlite3.Row], order_record_cls: type[Any]) -> Any | None:
    """Fold immutable ``order_events`` rows for a single ``cloid`` into an ``OrderRecord``."""
    lifecycle_rows = [r for r in rows if str(r["event_type"]) not in UNTRACKED_EVENT_TYPES]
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
    return order_record_cls(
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


def get_path_rlock(lock_path: Path) -> threading.RLock:
    """Return a process-wide re-entrant lock keyed by resolved lock-file path."""
    key = str(lock_path.resolve())
    with _PATH_LOCKS_GUARD:
        rlock = _PATH_RLOCKS.get(key)
        if rlock is None:
            rlock = threading.RLock()
            _PATH_RLOCKS[key] = rlock
        return rlock


def resolve_synchronous_mode(explicit: str | None = None) -> str:
    """Resolve SQLite PRAGMA synchronous mode from explicit value or env vars."""
    if explicit is not None and str(explicit).strip():
        norm = str(explicit).strip().upper()
        if norm in SYNC_MODES:
            return norm
        raise ValueError(f"Unsupported SQLite synchronous mode: {explicit!r}")
    raw_full = os.environ.get("HL_LEDGER_SYNC_FULL")
    if raw_full is not None and str(raw_full).strip() != "":
        tok = str(raw_full).strip().lower()
        if tok in {"0", "false", "no", "off"}:
            return "NORMAL"
        if tok in {"1", "true", "yes", "on"}:
            return "FULL"
    raw_mode = os.environ.get("HL_LEDGER_SYNCHRONOUS")
    if raw_mode is not None and str(raw_mode).strip().upper() in SYNC_MODES:
        return str(raw_mode).strip().upper()
    return "FULL"


def env_nonneg_int(name: str, default: int) -> int:
    raw = str(os.environ.get(name, "")).strip()
    if not raw:
        return default
    try:
        val = int(raw)
    except ValueError:
        return default
    return val if val >= 0 else default


def env_nonneg_float(name: str, default: float) -> float:
    raw = str(os.environ.get(name, "")).strip()
    if not raw:
        return default
    try:
        val = float(raw)
    except ValueError:
        return default
    return val if (math.isfinite(val) and val >= 0.0) else default


def is_corruption_error(exc: sqlite3.DatabaseError) -> bool:
    if not isinstance(exc, sqlite3.OperationalError):
        return True
    msg = str(exc).lower()
    return any(tok in msg for tok in _CORRUPTION_ERR_TOKENS)


def open_rw_connection(
    db_path: Path,
    *,
    schema_sql: str,
    busy_timeout_ms: int,
    wal_autocheckpoint: int,
    synchronous_mode: str,
) -> sqlite3.Connection:
    """Open and initialize a WAL-mode read-write SQLite connection."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), timeout=busy_timeout_ms / 1000.0)
    try:
        conn.row_factory = sqlite3.Row
        conn.execute(f"PRAGMA busy_timeout={busy_timeout_ms};")
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute(f"PRAGMA wal_autocheckpoint={wal_autocheckpoint};")
        conn.execute(f"PRAGMA synchronous={synchronous_mode};")
        conn.execute("PRAGMA foreign_keys=ON;")
        conn.executescript(schema_sql)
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


def _token_sort_key(token: str) -> tuple[tuple[int, int | str], ...]:
    parts: list[tuple[int, int | str]] = []
    for seg in str(token).split("."):
        if seg.isdigit():
            parts.append((0, int(seg)))
        else:
            parts.append((1, seg))
    return tuple(parts)


def _safe_file_stat(path: Path) -> tuple[int, int] | None:
    try:
        st = path.stat()
        return (st.st_mtime_ns, st.st_size)
    except OSError:
        return None


def prune_ledger_backups(
    db_path: Path,
    *,
    max_corrupt_snapshots: int = DEFAULT_MAX_CORRUPT_SNAPSHOTS,
    max_dir_bytes: int = 0,
    protect_paths: set[Path] | None = None,
) -> list[Path]:
    """Prune oldest ``.corrupt.*`` snapshots and enforce total ledger directory size cap.

    Never removes the active ``db_path``, its active WAL/SHM/journal sidecars, lock file,
    ``summary.json``, or any path in ``protect_paths``.
    """
    parent = db_path.parent
    if not parent.is_dir():
        return []
    db_name = db_path.name
    protected_names = {p.name for p in (protect_paths or set())}
    removed: list[Path] = []

    corrupt_groups: dict[str, list[Path]] = {}
    for p in parent.glob(f"{db_name}*.corrupt.*"):
        if not p.is_file() or p.name in protected_names:
            continue
        _, _, tok = p.name.partition(".corrupt.")
        corrupt_groups.setdefault(tok or p.name, []).append(p)

    if max_corrupt_snapshots >= 0 and len(corrupt_groups) > int(max_corrupt_snapshots):
        ordered_groups: list[tuple[int, tuple[tuple[int, int | str], ...], str, list[Path]]] = []
        for tok, paths in corrupt_groups.items():
            mtimes = [st[0] for p in paths if (st := _safe_file_stat(p)) is not None]
            ordered_groups.append((min(mtimes) if mtimes else 0, _token_sort_key(tok), tok, paths))
        ordered_groups.sort(key=lambda item: (item[0], item[1]))
        drop_count = len(ordered_groups) - int(max_corrupt_snapshots)
        for _, _, _, paths in ordered_groups[:drop_count]:
            for p in paths:
                try:
                    p.unlink(missing_ok=True)
                    removed.append(p)
                except OSError:
                    pass

    if int(max_dir_bytes) > 0:
        cap_bytes = int(max_dir_bytes)
        total_bytes = 0
        prunable_corrupt: list[tuple[int, tuple[tuple[int, int | str], ...], Path, int]] = []
        prunable_archive: list[tuple[int, tuple[tuple[int, int | str], ...], Path, int]] = []
        for p in parent.iterdir():
            if not p.is_file():
                continue
            st = _safe_file_stat(p)
            if st is None:
                continue
            mtime_ns, sz = st
            total_bytes += sz
            name = p.name
            if name in protected_names:
                continue
            if name.startswith(db_name) and ".corrupt." in name:
                _, _, tok = name.partition(".corrupt.")
                prunable_corrupt.append((mtime_ns, _token_sort_key(tok), p, sz))
            elif name.startswith(f"{db_name}.archive."):
                _, _, tok = name.partition(".archive.")
                prunable_archive.append((mtime_ns, _token_sort_key(tok), p, sz))

        if total_bytes > cap_bytes:
            prunable_corrupt.sort(key=lambda item: (item[0], item[1]))
            prunable_archive.sort(key=lambda item: (item[0], item[1]))
            for _, _, p, sz in (*prunable_corrupt, *prunable_archive):
                if total_bytes <= cap_bytes:
                    break
                try:
                    p.unlink(missing_ok=True)
                    removed.append(p)
                    total_bytes = max(0, total_bytes - sz)
                except OSError:
                    pass
    return removed


def quarantine_corrupt_files(
    db_path: Path,
    exc: BaseException,
    *,
    max_corrupt_snapshots: int = DEFAULT_MAX_CORRUPT_SNAPSHOTS,
    max_dir_bytes: int = 0,
) -> list[Path]:
    """Move corrupt SQLite database + WAL/SHM/journal sidecars to timestamped quarantine paths."""
    ts_ms = int(time.time() * 1000)
    quarantined: list[Path] = []
    for suffix in ("", "-wal", "-shm", "-journal"):
        src = Path(f"{db_path}{suffix}")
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
    prune_ledger_backups(
        db_path,
        max_corrupt_snapshots=max_corrupt_snapshots,
        max_dir_bytes=max_dir_bytes,
    )
    return quarantined


def compact_and_rollover_db(
    *,
    db_path: Path,
    conn: sqlite3.Connection,
    schema_sql: str,
    busy_timeout_ms: int,
    wal_autocheckpoint: int,
    synchronous_mode: str,
    max_db_bytes: int,
    max_archives: int,
    now_ms: int | None,
    hot_backup_fn: Callable[[Path], Path],
    open_orders: list[Any],
    get_net_positions_fn: Callable[[str], dict[str, float]],
    last_fill_prices_fn: Callable[[str], dict[str, float]],
    side_sign_fn: Callable[[str], float],
) -> tuple[Path | None, sqlite3.Connection]:
    """Archive and replace an oversized append-only ledger while preserving live state.

    Returns ``(archive_path, active_conn)``. When no rollover is needed, returns ``(None, conn)``.
    """
    try:
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE);").fetchone()
    except sqlite3.DatabaseError:
        pass
    try:
        cur_size = db_path.stat().st_size
    except OSError:
        return None, conn
    if cur_size <= int(max_db_bytes):
        prune_ledger_backups(
            db_path,
            max_corrupt_snapshots=DEFAULT_MAX_CORRUPT_SNAPSHOTS,
            max_dir_bytes=3 * int(max_db_bytes),
        )
        return None, conn

    ts_v = int(now_ms if now_ms is not None else time.time() * 1000)
    archive_path = Path(f"{db_path}.archive.{ts_v}")
    idx = 1
    while archive_path.exists():
        archive_path = Path(f"{db_path}.archive.{ts_v}.{idx}")
        idx += 1

    open_cloids = {rec.cloid for rec in open_orders}
    open_rows: list[sqlite3.Row] = []
    if open_cloids:
        placeholders = ",".join("?" for _ in open_cloids)
        open_rows = conn.execute(
            f"SELECT * FROM order_events WHERE cloid IN ({placeholders}) ORDER BY seq ASC",
            tuple(sorted(open_cloids)),
        ).fetchall()

    venues_rows = conn.execute("SELECT DISTINCT venue FROM order_events WHERE fill_sz > 0.0").fetchall()
    carry_fills: list[tuple[str, str, float, float]] = []
    for vrow in venues_rows:
        v_name = str(vrow["venue"])
        full_net = get_net_positions_fn(v_name)
        last_px = last_fill_prices_fn(v_name)
        open_net: dict[str, float] = {}
        for r in open_rows:
            if str(r["venue"]) != v_name:
                continue
            f_sz = float(r["fill_sz"] or 0.0)
            if f_sz > 0.0:
                sgn = side_sign_fn(str(r["side"]))
                if sgn != 0.0:
                    c = str(r["coin"])
                    open_net[c] = open_net.get(c, 0.0) + sgn * f_sz
        for coin, qty in full_net.items():
            rem = qty - open_net.get(coin, 0.0)
            if abs(rem) > 1e-12:
                carry_fills.append((v_name, coin, rem, last_px.get(coin, 0.0)))

    last_recon_row = conn.execute(
        "SELECT ts_ms, ok, breaches_json, summary_json FROM reconciliation_runs ORDER BY run_id DESC LIMIT 1"
    ).fetchone()

    tmp_db = db_path.with_name(f".{db_path.name}.{os.getpid()}.{time.time_ns()}.compact.tmp")
    new_conn: sqlite3.Connection | None = None
    keep_archive = False
    try:
        hot_backup_fn(archive_path)
        dst_conn = sqlite3.connect(str(tmp_db), timeout=busy_timeout_ms / 1000.0)
        try:
            dst_conn.row_factory = sqlite3.Row
            dst_conn.execute(f"PRAGMA busy_timeout={busy_timeout_ms};")
            dst_conn.execute("PRAGMA journal_mode=WAL;")
            dst_conn.execute(f"PRAGMA wal_autocheckpoint={wal_autocheckpoint};")
            dst_conn.execute(f"PRAGMA synchronous={synchronous_mode};")
            dst_conn.execute("PRAGMA foreign_keys=ON;")
            dst_conn.executescript(schema_sql)
            with dst_conn:
                for r in open_rows:
                    dst_conn.execute(
                        """
                        INSERT INTO order_events (
                            ts_ms, event_type, cloid, oid, venue, strategy_id, coin, side, tif,
                            reduce_only, limit_px, order_sz, fill_sz, fill_px, fee_usd, dedup_key, payload_json
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            r["ts_ms"],
                            r["event_type"],
                            r["cloid"],
                            r["oid"],
                            r["venue"],
                            r["strategy_id"],
                            r["coin"],
                            r["side"],
                            r["tif"],
                            r["reduce_only"],
                            r["limit_px"],
                            r["order_sz"],
                            r["fill_sz"],
                            r["fill_px"],
                            r["fee_usd"],
                            r["dedup_key"],
                            r["payload_json"],
                        ),
                    )
                for v_name, coin, rem_qty, ref_px in carry_fills:
                    side = "buy" if rem_qty > 0.0 else "sell"
                    abs_qty = abs(rem_qty)
                    carry_cloid = generate_cloid(v_name, "ledger_rollover", coin, side, ts_v)
                    dst_conn.execute(
                        """
                        INSERT INTO order_events (
                            ts_ms, event_type, cloid, oid, venue, strategy_id, coin, side, tif,
                            reduce_only, limit_px, order_sz, fill_sz, fill_px, fee_usd, dedup_key, payload_json
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            ts_v,
                            OrderEventType.ORDER_FILLED.value,
                            carry_cloid,
                            None,
                            v_name,
                            "ledger_rollover",
                            coin,
                            side,
                            "Alo",
                            0,
                            ref_px if ref_px > 0.0 else None,
                            abs_qty,
                            abs_qty,
                            ref_px if ref_px > 0.0 else None,
                            0.0,
                            f"rollover:{v_name}:{coin}:{ts_v}",
                            json.dumps({"rollover_archive": archive_path.name}, allow_nan=False),
                        ),
                    )
                if last_recon_row is not None:
                    dst_conn.execute(
                        """
                        INSERT INTO reconciliation_runs (ts_ms, ok, breaches_json, summary_json)
                        VALUES (?, ?, ?, ?)
                        """,
                        (
                            last_recon_row["ts_ms"],
                            last_recon_row["ok"],
                            last_recon_row["breaches_json"],
                            last_recon_row["summary_json"],
                        ),
                    )
            dst_conn.execute("PRAGMA wal_checkpoint(TRUNCATE);").fetchone()
            dst_conn.execute("PRAGMA journal_mode=DELETE;").fetchone()
            dst_conn.commit()
        finally:
            dst_conn.close()

        conn.close()
        keep_archive = True  # from here on the live files change: a WAL that no checkpoint emptied is only in the archive
        for suffix in ("-wal", "-shm", "-journal"):
            Path(f"{db_path}{suffix}").unlink(missing_ok=True)
            Path(f"{tmp_db}{suffix}").unlink(missing_ok=True)
        tmp_db.replace(db_path)
        new_conn = open_rw_connection(
            db_path,
            schema_sql=schema_sql,
            busy_timeout_ms=busy_timeout_ms,
            wal_autocheckpoint=wal_autocheckpoint,
            synchronous_mode=synchronous_mode,
        )
    finally:
        if not keep_archive:  # the ledger still holds everything; every retry would leave one more full copy
            archive_path.unlink(missing_ok=True)
        tmp_db.unlink(missing_ok=True)
        for suffix in ("-wal", "-shm", "-journal"):
            Path(f"{tmp_db}{suffix}").unlink(missing_ok=True)

    if max_archives >= 0:
        archives = sorted(db_path.parent.glob(f"{db_path.name}.archive.*"), key=lambda p: p.name)
        for old_arch in archives[: max(0, len(archives) - int(max_archives))]:
            old_arch.unlink(missing_ok=True)
    prune_ledger_backups(
        db_path,
        max_corrupt_snapshots=DEFAULT_MAX_CORRUPT_SNAPSHOTS,
        max_dir_bytes=3 * int(max_db_bytes) if int(max_db_bytes) > 0 else 0,
        protect_paths={archive_path},
    )
    _logger.info(
        "Rolled over oversized OrderLedger (%d bytes > %d bytes) to archive %s",
        cur_size,
        max_db_bytes,
        archive_path,
    )
    assert new_conn is not None
    return archive_path, new_conn


def stat_db_identity(db_path: Path) -> tuple[int, int] | None:
    """Return ``(st_dev, st_ino)`` for ``db_path``, or ``None`` if absent."""
    try:
        st = db_path.stat()
        return (int(st.st_dev), int(st.st_ino))
    except OSError:
        return None


def reconnect_if_db_replaced(
    db_path: Path,
    conn: sqlite3.Connection,
    recorded_identity: tuple[int, int] | None,
    *,
    read_only: bool,
    busy_timeout_ms: int,
    open_rw_fn: Callable[[], sqlite3.Connection],
) -> tuple[sqlite3.Connection, tuple[int, int] | None]:
    """Reopen ``conn`` when ``db_path`` has been atomically replaced (inode changed) by another handle."""
    cur_identity = stat_db_identity(db_path)
    if cur_identity is None:
        return conn, recorded_identity
    if recorded_identity is not None and cur_identity == recorded_identity:
        return conn, recorded_identity
    try:
        conn.close()
    except Exception:
        pass
    if read_only:
        uri = f"file:{db_path.resolve()}?mode=ro"
        new_conn = sqlite3.connect(uri, uri=True, timeout=busy_timeout_ms / 1000.0)
        new_conn.row_factory = sqlite3.Row
        new_conn.execute(f"PRAGMA busy_timeout={busy_timeout_ms};")
    else:
        new_conn = open_rw_fn()
    return new_conn, stat_db_identity(db_path)


def plan_reconcile_fills_for_order(
    conn: sqlite3.Connection,
    cloid: str,
    incoming_fills: list[tuple[dict[str, Any], float, float, float, int | None, int]],
) -> list[tuple[dict[str, Any], float, float, float, int | None, int]]:
    """Reconcile exchange ``userFills`` against already-booked aggregate placement-response fills.

    When an IOC/marketable order fills synchronously on placement, ``ExecutionCore`` records its
    aggregate ``totalSz``/``avgPx`` without a ``tid`` (``dedup_key`` prefixed ``fb:``). Later boot
    reconciliation receives individual exchange fills keyed by ``tid:`` for the same ``cloid``.
    This helper filters already-recorded ``tid``s and nets out the ``aggregate_no_tid_sz`` already
    booked on placement so the same execution is never double-counted across boots.
    """
    if not incoming_fills:
        return []
    rows = conn.execute(
        """
        SELECT dedup_key, fill_sz FROM order_events
        WHERE cloid = ? AND event_type IN ('ORDER_PARTIAL_FILL', 'ORDER_FILLED')
        """,
        (str(cloid),),
    ).fetchall()
    recorded_tids: set[str] = set()
    aggregate_no_tid_sz = 0.0
    for row in rows:
        dkey = str(row["dedup_key"] or "")
        fsz = float(row["fill_sz"] or 0.0)
        if dkey.startswith("tid:"):
            recorded_tids.add(dkey[4:])
        elif fsz > 0.0:
            aggregate_no_tid_sz += fsz

    seen_batch_tids: set[str] = set()
    new_fills: list[tuple[dict[str, Any], float, float, float, int | None, int]] = []
    for item in incoming_fills:
        fill = item[0]
        raw_tid = fill.get("tid")
        tid_tok = str(raw_tid).strip() if raw_tid is not None and str(raw_tid).strip() != "" else ""
        if tid_tok:
            if tid_tok in recorded_tids or tid_tok in seen_batch_tids:
                continue
            seen_batch_tids.add(tid_tok)
        new_fills.append(item)

    if not new_fills or aggregate_no_tid_sz <= 1e-12:
        return new_fills

    new_fills.sort(key=lambda x: (x[5], str(x[0].get("tid") or "")))
    unbooked_sum = sum(item[1] for item in new_fills)
    if unbooked_sum <= aggregate_no_tid_sz + 1e-9:
        return []

    rem_credit = aggregate_no_tid_sz
    out: list[tuple[dict[str, Any], float, float, float, int | None, int]] = []
    for fill, f_sz, f_px, f_fee, f_oid, f_ts in new_fills:
        if rem_credit > 1e-12:
            if f_sz <= rem_credit + 1e-9:
                rem_credit = max(0.0, rem_credit - f_sz)
                continue
            eff_sz = f_sz - rem_credit
            eff_fee = f_fee * (eff_sz / f_sz) if f_sz > 0.0 else 0.0
            rem_credit = 0.0
            out.append((fill, eff_sz, f_px, eff_fee, f_oid, f_ts))
        else:
            out.append((fill, f_sz, f_px, f_fee, f_oid, f_ts))
    return out
