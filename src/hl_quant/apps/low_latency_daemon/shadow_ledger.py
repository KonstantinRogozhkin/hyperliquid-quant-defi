"""Shadow / paper ``OrderLedger`` telemetry for the low-latency runner daemon, plus its small I/O helpers.

Moved verbatim from ``scripts/ops/run_hl_low_latency_runner.py``, which stays the CLI entrypoint.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping, Sequence
import json
import math
import os
from pathlib import Path
import sqlite3
import threading
import time
from typing import Any

from hl_quant.common.env import env_bool, order_ledger_max_db_mb
from hl_quant.execution.adapters.paper_l2 import PaperL2QueueAdapter
from hl_quant.execution.contracts import AssetSpec, PlannedOrder, extract_hl_order_statuses, safe_int
from hl_quant.execution.core import ExecutionCore
from hl_quant.domain.factors import FactorStore
from hl_quant.domain.instruments import InstrumentRegistry
from hl_quant.apps.low_latency_runner import LowLatencyExecutionRunner
from hl_quant.data.market_data_bus import MarketDataSnapshot
from hl_quant.domain.contracts import OrderEventType, OrderState
from hl_quant.storage.order_ledger import NON_TERMINAL_STATES, OrderLedger, OrderRecord, default_order_ledger_path

from hl_quant.storage.ledger_sqlite import (
    DEFAULT_MAX_CORRUPT_SNAPSHOTS,
    DEFAULT_MAX_DB_MB,
    prune_ledger_backups,
)


def _env_flag(name: str, default: bool = False) -> bool:
    """Daemon boolean knob: canonical ``env_bool`` (the Testnet opt-in uses ``testnet_execution_enabled``)."""
    return env_bool(name, default)


def _env_nonneg_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return float(default)
    try:
        val = float(raw.strip())
    except ValueError:
        return float(default)
    return val if (math.isfinite(val) and val >= 0.0) else float(default)


def _load_universe_subscription_coins(data_root: Path) -> list[str]:
    """Read active MM universe coins from ``hl_mm_universe.json`` for bus subscription sync."""
    uni_path = Path(data_root) / "hl_mm_universe.json"
    if not uni_path.is_file():
        return []
    try:
        doc = json.loads(uni_path.read_text(encoding="utf-8"))
    except Exception:
        return []
    if not isinstance(doc, Mapping):
        return []
    raw_active = doc.get("active_coins")
    if not isinstance(raw_active, list):
        return []
    return list(dict.fromkeys(str(c).strip() for c in raw_active if str(c).strip()))


def _parse_coins(raw: str | None) -> list[str] | None:
    if raw is None:
        return None
    coins = [c.strip() for c in raw.split(",") if c.strip()]
    return coins if coins else None


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.{os.getpid()}.{threading.get_ident()}.{time.time_ns()}.tmp")
    try:
        tmp.write_text(
            json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        tmp.replace(target)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
    return target


def _load_registry_and_factors(data_root: Path, *, now_ms: int) -> tuple[InstrumentRegistry, FactorStore]:
    reg_path = Path(data_root) / "hl_instrument_registry" / "registry.json"
    try:
        registry = InstrumentRegistry.load_json(reg_path)
    except Exception:
        registry = InstrumentRegistry()

    factor_store = FactorStore()
    cal_path = Path(data_root) / "hl_mm_calibration" / "calibration.json"
    if cal_path.is_file():
        try:
            cal_doc = json.loads(cal_path.read_text(encoding="utf-8"))
            if isinstance(cal_doc, Mapping):
                factor_store.ingest_mm_calibration(cal_doc, now_ms=now_ms)
        except Exception:
            pass
    return registry, factor_store


def _sync_paper_adapter_from_snapshot(
    adapter: PaperL2QueueAdapter,
    snap: MarketDataSnapshot,
    registry: InstrumentRegistry,
) -> None:
    if snap.seq > 0 and getattr(adapter, "_last_synced_bus_seq", None) == snap.seq and adapter.books:
        return
    books = {}
    for coin, bk in snap.books_by_coin.items():
        books[coin] = bk.to_l2_top_book()
        if coin not in adapter.meta:
            spec = registry.resolve(coin)
            adapter.meta[coin] = AssetSpec(
                coin=coin,
                sz_decimals=int(spec.sz_decimals),
                max_leverage=int(spec.max_leverage),
                only_isolated=bool(spec.only_isolated),
                growth_mode=bool(spec.growth_mode),
            )
            adapter.maker_fee_bps_by_coin[coin] = float(spec.maker_fee_bps)
    if books:
        adapter.update_books(books)
    if snap.seq > 0:
        adapter._last_synced_bus_seq = snap.seq  # type: ignore[attr-defined]


def _state_path(data_root: Path) -> Path:
    return Path(data_root) / "hl_low_latency_runner" / "state.json"


def _order_ledger_summary_path(data_root: Path) -> Path:
    """The daemon's own file: ``summary.json`` next to it is rewritten by the executor, which times no orders."""
    return default_order_ledger_path(data_root).parent / "shadow_summary.json"


def _percentile_sorted(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = max(0.0, min(1.0, float(pct))) * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = min(len(sorted_vals) - 1, lo + 1)
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def _extract_resting_oid(envelope: Mapping[str, Any]) -> int | None:
    statuses, err = extract_hl_order_statuses(envelope.get("response"))
    if err is not None:
        return None
    for st in statuses:
        if isinstance(st, dict) and isinstance(st.get("resting"), dict):
            return safe_int(st["resting"].get("oid"))
    return None


_BUY_SIDES = frozenset({"buy", "b", "long", "bid"})
_SELL_SIDES = frozenset({"sell", "s", "a", "short", "ask"})
_UNTRACKED_EVENTS = frozenset(
    {
        OrderEventType.UNTRACKED_EXCHANGE_ORDER.value,
        OrderEventType.UNTRACKED_EXCHANGE_POSITION.value,
    }
)


def _side_sign_local(side: str) -> float:
    s = str(side or "").strip().lower()
    if s in _BUY_SIDES:
        return 1.0
    if s in _SELL_SIDES:
        return -1.0
    return 0.0


def _order_record_to_state(rec: OrderRecord) -> dict[str, Any]:
    fill_notional = (rec.avg_fill_px * rec.filled_sz) if (rec.avg_fill_px is not None and rec.filled_sz > 0.0) else 0.0
    weighted_fill_sz = rec.filled_sz if (rec.avg_fill_px is not None and rec.filled_sz > 0.0) else 0.0
    return {
        "cloid": rec.cloid,
        "oid": rec.oid,
        "venue": rec.venue,
        "strategy_id": rec.strategy_id,
        "coin": rec.coin,
        "side": rec.side,
        "tif": rec.tif,
        "reduce_only": rec.reduce_only,
        "state": rec.state,
        "limit_px": rec.limit_px,
        "order_sz": rec.order_sz,
        "filled_sz": rec.filled_sz,
        "fill_notional": fill_notional,
        "weighted_fill_sz": weighted_fill_sz,
        "cum_fee_usd": rec.cum_fee_usd,
        "created_ms": rec.created_ms,
        "updated_ms": rec.updated_ms,
        "event_count": rec.event_count,
    }


def _apply_row_to_order_state(st: dict[str, Any] | None, row: sqlite3.Row) -> dict[str, Any]:
    ev = OrderEventType(str(row["event_type"]))
    ts_v = int(row["ts_ms"])
    if st is None:
        st = {
            "cloid": str(row["cloid"]),
            "oid": None,
            "venue": str(row["venue"]),
            "strategy_id": str(row["strategy_id"]),
            "coin": str(row["coin"]),
            "side": str(row["side"]),
            "tif": str(row["tif"]),
            "reduce_only": bool(row["reduce_only"]),
            "state": OrderState.PENDING_SUBMIT,
            "limit_px": None,
            "order_sz": None,
            "filled_sz": 0.0,
            "fill_notional": 0.0,
            "weighted_fill_sz": 0.0,
            "cum_fee_usd": 0.0,
            "created_ms": ts_v,
            "updated_ms": ts_v,
            "event_count": 0,
        }
    st["event_count"] = int(st["event_count"]) + 1
    if ts_v < int(st["created_ms"]):
        st["created_ms"] = ts_v
    if ts_v > int(st["updated_ms"]):
        st["updated_ms"] = ts_v
    if row["oid"] is not None:
        st["oid"] = int(row["oid"])
    if not st["venue"] and row["venue"]:
        st["venue"] = str(row["venue"])
    if not st["strategy_id"] and row["strategy_id"]:
        st["strategy_id"] = str(row["strategy_id"])
    if not st["coin"] and row["coin"]:
        st["coin"] = str(row["coin"])
    if not st["side"] and row["side"]:
        st["side"] = str(row["side"])
    if ev in {OrderEventType.INTENT_CREATED, OrderEventType.ORDER_SUBMITTED, OrderEventType.ORDER_ACK_RESTING}:
        if row["tif"]:
            st["tif"] = str(row["tif"])
        st["reduce_only"] = bool(row["reduce_only"])
    if row["limit_px"] is not None:
        st["limit_px"] = float(row["limit_px"])
    if row["order_sz"] is not None:
        st["order_sz"] = float(row["order_sz"])

    f_sz = float(row["fill_sz"] or 0.0)
    f_px = float(row["fill_px"]) if row["fill_px"] is not None else None
    fee_v = float(row["fee_usd"] or 0.0)
    if f_sz > 0.0:
        st["filled_sz"] = float(st["filled_sz"]) + f_sz
        if f_px is not None:
            st["fill_notional"] = float(st["fill_notional"]) + f_sz * f_px
            st["weighted_fill_sz"] = float(st["weighted_fill_sz"]) + f_sz
    st["cum_fee_usd"] = float(st["cum_fee_usd"]) + fee_v

    state: OrderState = st["state"]
    filled_sz = float(st["filled_sz"])
    order_sz = st["order_sz"]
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
    st["state"] = state
    return st


def _order_state_to_dict(st: Mapping[str, Any]) -> dict[str, Any]:
    w_sz = float(st["weighted_fill_sz"])
    avg_fill_px = (float(st["fill_notional"]) / w_sz) if w_sz > 0.0 else None
    return {
        "cloid": st["cloid"],
        "oid": st["oid"],
        "venue": st["venue"],
        "strategy_id": st["strategy_id"],
        "coin": st["coin"],
        "side": st["side"],
        "tif": st["tif"],
        "reduce_only": bool(st["reduce_only"]),
        "state": st["state"].value,
        "limit_px": st["limit_px"],
        "order_sz": st["order_sz"],
        "filled_sz": float(st["filled_sz"]),
        "avg_fill_px": avg_fill_px,
        "cum_fee_usd": float(st["cum_fee_usd"]),
        "created_ms": int(st["created_ms"]),
        "updated_ms": int(st["updated_ms"]),
        "event_count": int(st["event_count"]),
    }


class _ShadowLedgerRecorder:
    """Records offline shadow/paper quote lifecycle events & SLO telemetry into ``OrderLedger``.

    In ``dry_run=True`` mode, mirrors refreshed/cancelled quotes into an offline
    :class:`PaperL2QueueAdapter` wired to :class:`OrderLedger` (zero network/exchange calls)
    so ``hl_order_ledger/shadow_summary.json`` emits live ``total_events``, ``signal_to_ack_ms``,
    and ``alo_reject_cancel_ratio`` SLO telemetry.
    """

    def __init__(
        self,
        *,
        execution_core: ExecutionCore,
        summary_path: Path,
        shadow_dry_run: bool,
        owns_ledger: bool = False,
        max_latency_samples: int = 256,
        summary_interval_ms: int = 15_000,
        checkpoint_interval_sec: float = 60.0,
        checkpoint_every_writes: int = 200,
    ) -> None:
        self.execution_core = execution_core
        self.summary_path = Path(summary_path)
        self.shadow_dry_run = bool(shadow_dry_run)
        self._owns_ledger = bool(owns_ledger)
        self.resting_by_coin: dict[str, list[tuple[int, str]]] = {}
        self.last_quote_by_coin: dict[str, tuple[float | None, float, bool, float | None, float, bool]] = {}
        self.latencies_ms: deque[float] = deque(maxlen=max(16, int(max_latency_samples)))
        self.summary_interval_ms: int = max(0, int(summary_interval_ms))
        self.checkpoint_interval_sec: float = max(1.0, float(checkpoint_interval_sec))
        self.checkpoint_every_writes: int = max(1, int(checkpoint_every_writes))
        self.dirty: bool = False
        self.flushed_once: bool = False

        self._cache_initialized: bool = False
        self._last_scanned_seq: int = 0
        self._counts_by_type: dict[str, int] = {}
        self._open_orders_by_cloid: dict[str, dict[str, Any]] = {}
        self._net_positions: dict[str, float] = {}
        self._writes_since_checkpoint: int = 0
        self._last_checkpoint_mono: float = time.monotonic()

    def _cancel_coins(self, coins: Sequence[str]) -> int:
        adapter = self.execution_core.adapter
        if not isinstance(adapter, PaperL2QueueAdapter):
            return 0
        payload: list[dict[str, Any]] = []
        for coin in coins:
            self.last_quote_by_coin.pop(coin, None)
            resting = self.resting_by_coin.pop(coin, None)
            if resting:
                for oid, cloid in resting:
                    payload.append({"coin": coin, "oid": oid, "cloid": cloid})
        if not payload:
            return 0
        adapter.cancel_all_open_orders(payload, fast=True)
        self.dirty = True
        return len(payload)

    def cancel_all_resting(self) -> int:
        if not self.shadow_dry_run or not self.resting_by_coin:
            return 0
        return self._cancel_coins(sorted(self.resting_by_coin.keys()))

    def record_tick(
        self,
        *,
        runner: LowLatencyExecutionRunner,
        report: Any,
        prev_quotes: Mapping[str, Mapping[str, Any]],
        t0_ns: int,
        ts_ms: int,
    ) -> None:
        _ = prev_quotes
        adapter = self.execution_core.adapter
        ledger = self.execution_core.ledger
        maint_t0_ns = ledger.total_maintenance_ns if ledger is not None else 0
        if self.shadow_dry_run and isinstance(adapter, PaperL2QueueAdapter):
            if report.halted:
                self.cancel_all_resting()
                return

            live_resting = adapter._resting_orders
            for coin_k in list(self.resting_by_coin.keys()):
                orig = self.resting_by_coin[coin_k]
                kept = [(oid, cloid) for oid, cloid in orig if oid in live_resting]
                if len(kept) != len(orig):
                    self.dirty = True
                    self.last_quote_by_coin.pop(coin_k, None)
                    if kept:
                        self.resting_by_coin[coin_k] = kept
                    else:
                        self.resting_by_coin.pop(coin_k, None)

            curr_quotes = runner.active_quotes
            orphaned_coins = sorted(c for c in self.resting_by_coin if c not in curr_quotes)
            if orphaned_coins:
                self._cancel_coins(orphaned_coins)

            if report.mm_quotes_refreshed <= 0 and report.stale_quotes_cancelled <= 0:
                return

            desired_by_coin: dict[str, tuple[float | None, float, bool, float | None, float, bool]] = {}
            for coin, curr in curr_quotes.items():
                raw_bid_px = curr.get("bid_px")
                bid_px = float(raw_bid_px) if raw_bid_px is not None else None
                bid_sz = float(curr.get("bid_sz") or 0.0)
                bid_ro = bool(curr.get("bid_reduce_only", curr.get("reduce_only", False)))
                if (
                    bid_px is None
                    or not math.isfinite(bid_px)
                    or bid_px <= 0.0
                    or not math.isfinite(bid_sz)
                    or bid_sz <= 0.0
                    or not (bid_ro or (bid_px * bid_sz) >= 10.0)
                ):
                    bid_px, bid_sz, bid_ro = None, 0.0, False

                raw_ask_px = curr.get("ask_px")
                ask_px = float(raw_ask_px) if raw_ask_px is not None else None
                ask_sz = float(curr.get("ask_sz") or 0.0)
                ask_ro = bool(curr.get("ask_reduce_only", curr.get("reduce_only", False)))
                if (
                    ask_px is None
                    or not math.isfinite(ask_px)
                    or ask_px <= 0.0
                    or not math.isfinite(ask_sz)
                    or ask_sz <= 0.0
                    or not (ask_ro or (ask_px * ask_sz) >= 10.0)
                ):
                    ask_px, ask_sz, ask_ro = None, 0.0, False

                if bid_px is not None or ask_px is not None:
                    desired_by_coin[coin] = (bid_px, bid_sz, bid_ro, ask_px, ask_sz, ask_ro)

            coins_to_cancel: list[str] = []
            for coin in sorted(self.resting_by_coin.keys()):
                sig = desired_by_coin.get(coin)
                if sig is None or self.last_quote_by_coin.get(coin) != sig:
                    coins_to_cancel.append(coin)
            if coins_to_cancel:
                self._cancel_coins(coins_to_cancel)

            for coin in sorted(desired_by_coin.keys()):
                sig = desired_by_coin[coin]
                if coin in self.resting_by_coin and self.last_quote_by_coin.get(coin) == sig:
                    continue
                bid_px, bid_sz, bid_ro, ask_px, ask_sz, ask_ro = sig
                planned: list[PlannedOrder] = []
                if bid_px is not None and bid_sz > 0.0 and (bid_ro or (bid_px * bid_sz) >= 10.0):
                    planned.append(
                        PlannedOrder(
                            coin=coin,
                            side="buy",
                            sz=bid_sz,
                            limit_px=bid_px,
                            notional_usd=round(bid_px * bid_sz, 2),
                            tif="Alo",
                            reduce_only=bid_ro,
                            child_index=0,
                        )
                    )
                if ask_px is not None and ask_sz > 0.0 and (ask_ro or (ask_px * ask_sz) >= 10.0):
                    planned.append(
                        PlannedOrder(
                            coin=coin,
                            side="sell",
                            sz=ask_sz,
                            limit_px=ask_px,
                            notional_usd=round(ask_px * ask_sz, 2),
                            tif="Alo",
                            reduce_only=ask_ro,
                            child_index=len(planned),
                        )
                    )
                if not planned:
                    continue
                stamped = self.execution_core.attach_deterministic_cloids(
                    planned,
                    cycle_id=f"ll_shadow_{report.seq}_{ts_ms}",
                )
                envelopes = self.execution_core.adapter.place_bulk_alo_orders(stamped)
                resting: list[tuple[int, str]] = []
                for order, env in zip(stamped, envelopes, strict=False):
                    oid = _extract_resting_oid(env)
                    if oid is not None:
                        resting.append((oid, str(order.cloid or "")))
                if resting:
                    self.resting_by_coin[coin] = resting
                    self.last_quote_by_coin[coin] = sig
                else:
                    self.last_quote_by_coin.pop(coin, None)
                maint_delta_ns = (
                    max(0, ledger.total_maintenance_ns - maint_t0_ns) if ledger is not None else 0
                )
                ack_elapsed_ns = max(0, (time.perf_counter_ns() - t0_ns) - maint_delta_ns)
                ack_ms = ack_elapsed_ns / 1_000_000.0
                if math.isfinite(ack_ms):
                    self.latencies_ms.append(round(ack_ms, 3))
                self.dirty = True
            return

        if (
            int(report.mm_quotes_refreshed) > 0
            or int(report.stale_quotes_cancelled) > 0
            or int(report.orders_submitted) > 0
        ):
            maint_delta_ns = (
                max(0, ledger.total_maintenance_ns - maint_t0_ns) if ledger is not None else 0
            )
            ack_elapsed_ns = max(0, (time.perf_counter_ns() - t0_ns) - maint_delta_ns)
            ack_ms = ack_elapsed_ns / 1_000_000.0
            if math.isfinite(ack_ms):
                self.latencies_ms.append(round(ack_ms, 3))
            self.dirty = True

    def _sync_incremental_ledger_state(self, ledger: OrderLedger) -> None:
        conn = ledger._require_conn()
        if not self._cache_initialized:
            max_row = conn.execute("SELECT COALESCE(MAX(seq), 0) AS max_seq FROM order_events").fetchone()
            self._last_scanned_seq = int(max_row["max_seq"]) if max_row is not None else 0
            counts_rows = conn.execute(
                "SELECT event_type, COUNT(*) AS cnt FROM order_events GROUP BY event_type"
            ).fetchall()
            self._counts_by_type = {str(r["event_type"]): int(r["cnt"]) for r in counts_rows}
            self._open_orders_by_cloid = {
                rec.cloid: _order_record_to_state(rec) for rec in ledger.get_open_orders()
            }
            self._net_positions = dict(ledger.get_net_positions())
            self._cache_initialized = True
            return

        new_rows = conn.execute(
            "SELECT * FROM order_events WHERE seq > ? ORDER BY seq ASC",
            (self._last_scanned_seq,),
        ).fetchall()
        for row in new_rows:
            self._last_scanned_seq = int(row["seq"])
            ev_str = str(row["event_type"])
            self._counts_by_type[ev_str] = self._counts_by_type.get(ev_str, 0) + 1
            self._writes_since_checkpoint += 1

            f_sz = float(row["fill_sz"] or 0.0)
            if f_sz > 0.0:
                sign = _side_sign_local(str(row["side"]))
                if sign != 0.0:
                    coin = str(row["coin"])
                    self._net_positions[coin] = self._net_positions.get(coin, 0.0) + sign * f_sz

            if ev_str in _UNTRACKED_EVENTS:
                continue
            cloid = str(row["cloid"])
            st = self._open_orders_by_cloid.get(cloid)
            if st is None and ev_str == OrderEventType.RECONCILED_OPEN.value:
                rec = ledger.get_order(cloid)
                if rec is not None and rec.state in NON_TERMINAL_STATES:
                    self._open_orders_by_cloid[cloid] = _order_record_to_state(rec)
                continue
            updated = _apply_row_to_order_state(st, row)
            if updated["state"] in NON_TERMINAL_STATES:
                self._open_orders_by_cloid[cloid] = updated
            else:
                self._open_orders_by_cloid.pop(cloid, None)

    def _maybe_checkpoint_wal(self, ledger: OrderLedger, *, force: bool = False) -> None:
        now_mono = time.monotonic()
        if not force:
            if self._writes_since_checkpoint <= 0:
                return
            due_writes = self._writes_since_checkpoint >= self.checkpoint_every_writes
            due_time = (now_mono - self._last_checkpoint_mono) >= self.checkpoint_interval_sec
            if not (due_writes or due_time):
                return
        try:
            ledger.wal_checkpoint("TRUNCATE")
            max_db_mb = order_ledger_max_db_mb(DEFAULT_MAX_DB_MB)
            if max_db_mb > 0.0:
                rotated = ledger.rotate_if_oversized(
                    max_db_bytes=int(max_db_mb * 1024 * 1024),
                    max_archives=2,
                )
                if rotated is not None:
                    self._cache_initialized = False
                    self._last_scanned_seq = 0
            else:
                prune_ledger_backups(
                    ledger.db_path,
                    max_corrupt_snapshots=DEFAULT_MAX_CORRUPT_SNAPSHOTS,
                )
        except (sqlite3.DatabaseError, ValueError):
            pass
        self._writes_since_checkpoint = 0
        self._last_checkpoint_mono = now_mono

    def export_summary(self, *, now_ms: int) -> dict[str, Any]:
        ledger = self.execution_core.ledger
        if ledger is None:
            return {}
        conn = ledger._require_conn()
        self._sync_incremental_ledger_state(ledger)
        self._maybe_checkpoint_wal(ledger, force=not self.flushed_once)
        if not self._cache_initialized:
            self._sync_incremental_ledger_state(ledger)

        counts_by_type = self._counts_by_type
        total_events = sum(counts_by_type.values())
        open_states = sorted(
            self._open_orders_by_cloid.values(),
            key=lambda st: (int(st["created_ms"]), str(st["cloid"])),
        )
        open_orders_list = [_order_state_to_dict(st) for st in open_states]
        net_positions = {
            c: round(q, 10) for c, q in sorted(self._net_positions.items()) if abs(q) > 1e-12
        }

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

        alo_submitted = counts_by_type.get(OrderEventType.ORDER_SUBMITTED.value, 0)
        alo_rejected = counts_by_type.get(OrderEventType.ORDER_REJECTED.value, 0)
        alo_cancelled = counts_by_type.get(OrderEventType.ORDER_CANCELLED.value, 0)
        filled_count = (
            counts_by_type.get(OrderEventType.ORDER_FILLED.value, 0)
            + counts_by_type.get(OrderEventType.ORDER_PARTIAL_FILL.value, 0)
        )
        bad_count = alo_rejected + alo_cancelled
        denom = max(alo_submitted, filled_count + bad_count, bad_count)
        alo_reject_cancel_ratio = round(min(1.0, bad_count / denom), 6) if denom > 0 else 0.0
        rej_denom = max(alo_submitted, alo_rejected)
        alo_reject_ratio = round(min(1.0, alo_rejected / rej_denom), 6) if rej_denom > 0 else 0.0
        cancel_denom = max(alo_submitted, alo_cancelled)
        mm_quote_cancel_ratio = round(min(1.0, alo_cancelled / cancel_denom), 6) if cancel_denom > 0 else 0.0

        lat_list = [round(v, 3) for v in self.latencies_ms if math.isfinite(v) and v >= 0.0]
        if lat_list:
            sorted_lats = sorted(lat_list)
            signal_to_ack_ms = {
                "p50": round(_percentile_sorted(sorted_lats, 0.50), 3),
                "p95": round(_percentile_sorted(sorted_lats, 0.95), 3),
                "latest": round(lat_list[-1], 3),
            }
        else:
            signal_to_ack_ms = {"p50": 0.0, "p95": 0.0, "latest": 0.0}

        summary: dict[str, Any] = {
            "observed_at_ms": int(now_ms),
            "total_events": int(total_events),
            "open_orders_count": len(open_orders_list),
            "open_orders": open_orders_list,
            "net_positions": net_positions,
            "last_reconciliation": last_recon,
            "alo_submitted_count": int(alo_submitted),
            "alo_rejected_count": int(alo_rejected),
            "alo_cancelled_count": int(alo_cancelled),
            "filled_count": int(filled_count),
            "alo_reject_cancel_ratio": float(alo_reject_cancel_ratio),
            "alo_reject_ratio": float(alo_reject_ratio),
            "mm_quote_cancel_ratio": float(mm_quote_cancel_ratio),
            "signal_to_ack_latencies_ms": lat_list,
            "signal_to_ack_ms": signal_to_ack_ms,
            "shadow_mode": bool(self.shadow_dry_run),
        }
        _atomic_write_json(self.summary_path, summary)
        self.dirty = False
        self.flushed_once = True
        return summary

    def close(self) -> None:
        if self._owns_ledger and self.execution_core.ledger is not None:
            if self._writes_since_checkpoint > 0:
                self._maybe_checkpoint_wal(self.execution_core.ledger, force=True)
            self.execution_core.ledger.close()

