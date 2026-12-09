#!/usr/bin/env python3
"""Run the event-driven LowLatencyExecutionRunner against SharedMarketSnapshotStore (ADR-002).

Strictly fail-closed by default (``--dry-run``): refuses ``--no-dry-run`` unless
``--execute-paper`` or explicit Testnet opt-in (``--execute-testnet`` with
``HL_ENABLE_TESTNET_EXECUTION=true`` and hard-pinned ``TESTNET_API_URL``) is provided.
Persists atomic runner telemetry to ``<data-root>/hl_low_latency_runner/state.json``.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import replace
import json
import math
import os
from pathlib import Path
import signal
import sqlite3
import sys
import threading
import time
from typing import Any

import typer

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from hl_quant.common.config_loader import load_strategy_config  # noqa: E402
from hl_quant.execution_core import (  # noqa: E402
    ExecutionCore,
    PaperL2QueueAdapter,
    TestnetExecutorVenueAdapter,
)
from hl_quant.hl_testnet_executor import (  # noqa: E402
    AssetSpec,
    HyperliquidTestnetSDKAdapter,
    PlannedOrder,
    extract_hl_order_statuses,
    safe_int,
)
from hl_quant.instrument_registry import FactorStore, InstrumentRegistry  # noqa: E402
from hl_quant.low_latency_runner import (  # noqa: E402
    LowLatencyExecutionRunner,
    LowLatencyRunnerConfig,
)
from hl_quant.market_data_bus import (  # noqa: E402
    MarketDataSnapshot,
    SharedMarketSnapshotStore,
    default_market_snapshot_path,
)
from hl_quant.order_ledger import (  # noqa: E402
    NON_TERMINAL_STATES,
    OrderEventType,
    OrderLedger,
    OrderRecord,
    OrderState,
    default_order_ledger_path,
)

from hl_quant.storage.ledger_sqlite import (  # noqa: E402
    DEFAULT_MAX_CORRUPT_SNAPSHOTS,
    DEFAULT_MAX_DB_MB,
    prune_ledger_backups,
)

app = typer.Typer(add_completion=False, help=__doc__)


def _env_flag(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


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
    if books:
        adapter.update_books(books)
    if snap.seq > 0:
        adapter._last_synced_bus_seq = snap.seq  # type: ignore[attr-defined]


def _state_path(data_root: Path) -> Path:
    return Path(data_root) / "hl_low_latency_runner" / "state.json"


def _order_ledger_summary_path(data_root: Path) -> Path:
    return default_order_ledger_path(data_root).parent / "summary.json"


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
    so ``hl_order_ledger/summary.json`` emits live ``total_events``, ``signal_to_ack_ms``,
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
            raw_max_mb = str(os.environ.get("HL_ORDER_LEDGER_MAX_MB", "")).strip()
            if not raw_max_mb:
                raw_max_mb = str(os.environ.get("HL_LEDGER_MAX_DB_MB", "")).strip()
            max_db_mb = float(raw_max_mb) if raw_max_mb else DEFAULT_MAX_DB_MB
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


def load_low_latency_config_from_yaml(
    config_root: Path | None = None,
) -> LowLatencyRunnerConfig:
    """Build :class:`LowLatencyRunnerConfig` defaults from ``config/strategies/mm_hip3.yaml``.

    Always keeps ``dry_run=True`` fail-closed regardless of YAML content.
    """
    mm_cfg = load_strategy_config("mm_hip3", config_root=config_root)
    d = LowLatencyRunnerConfig()
    min_reprice_ms = _env_nonneg_float(
        "HL_LL_MIN_QUOTE_REPRICE_MS",
        float(mm_cfg.get("min_quote_reprice_interval_ms", 5_000.0)),
    )
    min_deadband_bps = _env_nonneg_float(
        "HL_LL_MIN_REQUOTE_DEADBAND_BPS",
        float(mm_cfg.get("min_requote_deadband_bps", 3.0)),
    )
    compressed_cooldown_ms = _env_nonneg_float(
        "HL_LL_COMPRESSED_SPREAD_COOLDOWN_MS",
        float(mm_cfg.get("compressed_spread_cooldown_ms", d.compressed_spread_cooldown_ms)),
    )
    raw_min_book_sp = str(os.environ.get("HL_MM_MIN_BOOK_SPREAD_BPS", "")).strip()
    if raw_min_book_sp:
        try:
            parsed_min_sp = float(raw_min_book_sp)
            min_book_spread_bps = (
                max(0.0, parsed_min_sp)
                if math.isfinite(parsed_min_sp)
                else float(mm_cfg.get("min_book_spread_bps", 1.2))
            )
        except ValueError:
            min_book_spread_bps = float(mm_cfg.get("min_book_spread_bps", 1.2))
    else:
        min_book_spread_bps = float(mm_cfg.get("min_book_spread_bps", 1.2))
    use_unified_uni = _env_flag(
        "HL_MM_UNIFIED_UNIVERSE",
        bool(mm_cfg.get("use_unified_mm_universe", True)),
    )
    return LowLatencyRunnerConfig(
        max_quote_age_ms=float(mm_cfg.get("max_quote_age_ms", d.max_quote_age_ms)),
        max_feed_stale_ms=float(mm_cfg.get("max_feed_stale_ms", d.max_feed_stale_ms)),
        settlement_window_start_s=int(
            mm_cfg.get("settlement_window_start_s", d.settlement_window_start_s)
        ),
        settlement_window_end_s=int(
            mm_cfg.get("settlement_window_end_s", d.settlement_window_end_s)
        ),
        hip3_growth_only=bool(mm_cfg.get("hip3_growth_only", d.hip3_growth_only)),
        dry_run=True,
        use_unified_mm_universe=use_unified_uni,
        min_quote_reprice_interval_ms=max(0.0, min_reprice_ms),
        min_requote_deadband_bps=max(0.0, min_deadband_bps),
        min_book_spread_bps=max(0.0, min_book_spread_bps),
        compressed_spread_cooldown_ms=max(0.0, compressed_cooldown_ms),
    )


def _should_flush_runner_state(
    state: Mapping[str, Any],
    prev_flushed_state: Mapping[str, Any] | None,
    *,
    ticks: int,
    now_mono: float,
    last_flush_mono: float,
    flush_interval_ms: int,
) -> bool:
    """Return True when ``state.json`` should be flushed for the current daemon tick.

    Flushes immediately on the first tick, on any quote/order/settlement activity, or on any
    status/halt/active-quote transition, and throttles unchanged heartbeat writes to
    ``flush_interval_ms``.
    """
    if ticks == 0 or prev_flushed_state is None:
        return True
    if (
        int(state.get("mm_quotes_refreshed") or 0) > 0
        or int(state.get("stale_quotes_cancelled") or 0) > 0
        or int(state.get("orders_submitted") or 0) > 0
        or bool(state.get("pre_settlement_triggered"))
    ):
        return True
    for key in ("status", "halted", "halt_reason", "active_quotes_count", "active_coins"):
        if state.get(key) != prev_flushed_state.get(key):
            return True
    if flush_interval_ms <= 0:
        return True
    return (float(now_mono) - float(last_flush_mono)) * 1000.0 >= float(flush_interval_ms)


def run_low_latency_once(
    data_root: Path,
    *,
    coins: Sequence[str] | None = None,
    config: LowLatencyRunnerConfig | None = None,
    btc_dvol: float | None = None,
    now_ms: int | None = None,
    runner: LowLatencyExecutionRunner | None = None,
    execution_core: ExecutionCore | None = None,
    config_root: Path | None = None,
    snapshot_store: SharedMarketSnapshotStore | None = None,
    write_state: bool = True,
    record_shadow_ledger: bool = False,
    shadow_recorder: _ShadowLedgerRecorder | None = None,
) -> dict[str, Any]:
    """Read the latest IPC market snapshot, run one low-latency tick, and optionally write ``state.json``."""
    t0_ns = time.perf_counter_ns()
    root = Path(data_root)
    ts_ms = int(now_ms if now_ms is not None else time.time() * 1000)
    eff_config = (
        config
        if config is not None
        else load_low_latency_config_from_yaml(config_root=config_root)
    )

    store = (
        snapshot_store
        if snapshot_store is not None
        else SharedMarketSnapshotStore(default_market_snapshot_path(root), prefer_hot=True)
    )
    max_age_ms = max(1, int(eff_config.max_feed_stale_ms))
    snap = store.read_latest(max_age_ms=max_age_ms, now_ms=ts_ms, prefer_hot=True)
    if snap is not None and not snap.recent_trades_by_coin:
        full_snap = store.read_latest(max_age_ms=max_age_ms, now_ms=ts_ms, prefer_hot=False)
        if full_snap is not None and full_snap.recent_trades_by_coin:
            filtered_trades = {
                c: trs for c, trs in full_snap.recent_trades_by_coin.items() if c in snap.books_by_coin and trs
            }
            if filtered_trades:
                snap = replace(snap, recent_trades_by_coin=filtered_trades)

    if snap is None:
        cancelled = runner.cancel_all_active_quotes() if runner is not None else 0
        if shadow_recorder is not None:
            if cancelled > 0:
                shadow_recorder.cancel_all_resting()
            boot_unflushed = (
                not shadow_recorder.flushed_once
                and runner is not None
                and runner.last_boot_reconciliation is not None
            )
            if write_state and (shadow_recorder.dirty or boot_unflushed):
                shadow_recorder.export_summary(now_ms=ts_ms)
        payload: dict[str, Any] = {
            "observed_at_ms": ts_ms,
            "seq": 0,
            "status": "no_snapshot",
            "halted": True,
            "halt_reason": "no_snapshot",
            "mm_quotes_refreshed": 0,
            "stale_quotes_cancelled": int(cancelled),
            "pre_settlement_triggered": False,
            "orders_submitted": 0,
            "cycle_latency_us": round((time.perf_counter_ns() - t0_ns) / 1000.0, 2),
            "active_quotes_count": 0,
            "active_coins": [],
            "dry_run": bool(eff_config.dry_run),
        }
        if write_state:
            _atomic_write_json(_state_path(root), payload)
        return payload

    temp_recorder: _ShadowLedgerRecorder | None = None
    active_recorder = shadow_recorder
    eff_exec_core = execution_core

    try:
        if runner is None:
            registry, factor_store = _load_registry_and_factors(root, now_ms=ts_ms)
            if record_shadow_ledger and active_recorder is None:
                if eff_exec_core is None or eff_exec_core.ledger is None:
                    eff_exec_core = _build_execution_core_for_cli(
                        data_root=root,
                        dry_run=bool(eff_config.dry_run),
                        execute_paper=not bool(eff_config.dry_run),
                        execute_testnet=False,
                        registry=registry,
                        factor_store=factor_store,
                        record_shadow_ledger=True,
                    )
                    owns_temp = True
                else:
                    owns_temp = False
                assert eff_exec_core is not None
                temp_recorder = _ShadowLedgerRecorder(
                    execution_core=eff_exec_core,
                    summary_path=_order_ledger_summary_path(root),
                    shadow_dry_run=bool(eff_config.dry_run),
                    owns_ledger=owns_temp,
                )
                active_recorder = temp_recorder

            active_runner = LowLatencyExecutionRunner(
                config=eff_config,
                data_root=root,
                execution_core=eff_exec_core,
                registry=registry,
                factor_store=factor_store,
                mm_coins=list(coins) if coins is not None else None,
                btc_dvol=btc_dvol,
            )
        else:
            active_runner = runner
            registry = active_runner.registry if active_runner.registry is not None else InstrumentRegistry()
            if record_shadow_ledger and active_recorder is None:
                cand_core = active_runner.execution_core or eff_exec_core
                if cand_core is None or cand_core.ledger is None:
                    _, factor_store = _load_registry_and_factors(root, now_ms=ts_ms)
                    cand_core = _build_execution_core_for_cli(
                        data_root=root,
                        dry_run=True,
                        execute_paper=False,
                        execute_testnet=False,
                        registry=registry,
                        factor_store=factor_store,
                        record_shadow_ledger=True,
                    )
                    owns_temp = True
                else:
                    owns_temp = False
                assert cand_core is not None
                temp_recorder = _ShadowLedgerRecorder(
                    execution_core=cand_core,
                    summary_path=_order_ledger_summary_path(root),
                    shadow_dry_run=bool(eff_config.dry_run),
                    owns_ledger=owns_temp,
                )
                active_recorder = temp_recorder

        eff_core = (
            active_recorder.execution_core
            if active_recorder is not None
            else active_runner.execution_core
        )
        if eff_core is not None and isinstance(eff_core.adapter, PaperL2QueueAdapter):
            _sync_paper_adapter_from_snapshot(eff_core.adapter, snap, registry)

        sig_t0_ns = time.perf_counter_ns()
        prev_quotes = active_runner.active_quotes if active_recorder is not None else {}
        report = active_runner.on_snapshot(snap, now_ms=ts_ms, btc_dvol=btc_dvol)
        if active_recorder is not None:
            active_recorder.record_tick(
                runner=active_runner,
                report=report,
                prev_quotes=prev_quotes,
                t0_ns=sig_t0_ns,
                ts_ms=int(report.ts_ms),
            )
            if write_state and (active_recorder.dirty or not active_recorder.flushed_once):
                active_recorder.export_summary(now_ms=int(report.ts_ms))

        active_coins = sorted(active_runner.active_quotes.keys())
        universe_coins = _load_universe_subscription_coins(root)
        missing_bus_coins = [c for c in universe_coins if c not in snap.books_by_coin]
        payload = {
            "observed_at_ms": int(report.ts_ms),
            "seq": int(report.seq),
            "status": "halted" if report.halted else "ok",
            "halted": bool(report.halted),
            "halt_reason": report.halt_reason,
            "mm_quotes_refreshed": int(report.mm_quotes_refreshed),
            "stale_quotes_cancelled": int(report.stale_quotes_cancelled),
            "pre_settlement_triggered": bool(report.pre_settlement_triggered),
            "orders_submitted": int(report.orders_submitted),
            "cycle_latency_us": float(report.cycle_latency_us),
            "active_quotes_count": len(active_coins),
            "active_coins": active_coins,
            "universe_coins": universe_coins,
            "missing_bus_coins": missing_bus_coins,
            "dry_run": bool(eff_config.dry_run),
        }
        if write_state:
            _atomic_write_json(_state_path(root), payload)
        return payload
    finally:
        if temp_recorder is not None:
            temp_recorder.close()


def _build_execution_core_for_cli(
    *,
    data_root: Path,
    dry_run: bool,
    execute_paper: bool,
    execute_testnet: bool,
    registry: InstrumentRegistry,
    factor_store: FactorStore,
    record_shadow_ledger: bool = False,
) -> ExecutionCore | None:
    if dry_run:
        if not record_shadow_ledger:
            return None
        ledger = OrderLedger(default_order_ledger_path(data_root), auto_checkpoint=False)
        shadow_adapter = PaperL2QueueAdapter(
            initial_equity_usd=100_000.0,
            ledger=ledger,
            strategy_id="low_latency_runner_shadow",
        )
        return ExecutionCore(
            adapter=shadow_adapter,
            registry=registry,
            factor_store=factor_store,
            ledger=ledger,
            strategy_id="low_latency_runner_shadow",
            namespace="ll_shadow",
        )

    if execute_paper and execute_testnet:
        typer.echo("Cannot specify both --execute-paper and --execute-testnet.", err=True)
        raise typer.Exit(2)

    if execute_paper:
        ledger = OrderLedger(default_order_ledger_path(data_root), auto_checkpoint=False) if record_shadow_ledger else None
        paper_adapter = PaperL2QueueAdapter(
            initial_equity_usd=100_000.0,
            ledger=ledger,
            strategy_id="low_latency_runner_paper",
        )
        return ExecutionCore(
            adapter=paper_adapter,
            registry=registry,
            factor_store=factor_store,
            ledger=ledger,
            strategy_id="low_latency_runner_paper",
            namespace="ll_paper",
        )

    if execute_testnet:
        if not _env_flag("HL_ENABLE_TESTNET_EXECUTION", False):
            typer.echo(
                "Refusing --no-dry-run --execute-testnet: set HL_ENABLE_TESTNET_EXECUTION=true "
                "(execution stays hard-pinned to https://api.hyperliquid-testnet.xyz).",
                err=True,
            )
            raise typer.Exit(2)
        priv_key = os.environ.get("HL_TESTNET_PRIVATE_KEY", "").strip()
        acct_addr = os.environ.get("HL_TESTNET_ACCOUNT_ADDRESS", "").strip()
        if not priv_key or not acct_addr:
            typer.echo(
                "Refusing --no-dry-run --execute-testnet: missing HL_TESTNET_PRIVATE_KEY or HL_TESTNET_ACCOUNT_ADDRESS.",
                err=True,
            )
            raise typer.Exit(2)
        sdk_adapter = HyperliquidTestnetSDKAdapter(
            private_key=priv_key,
            account_address=acct_addr,
            require_agent_wallet=True,
        )
        ledger = OrderLedger(default_order_ledger_path(data_root), auto_checkpoint=False) if record_shadow_ledger else None
        venue_adapter = TestnetExecutorVenueAdapter(
            sdk_adapter,
            ledger=ledger,
            strategy_id="low_latency_runner_testnet",
        )
        return ExecutionCore(
            adapter=venue_adapter,
            registry=registry,
            factor_store=factor_store,
            ledger=ledger,
            strategy_id="low_latency_runner_testnet",
            namespace="ll_testnet",
        )

    typer.echo(
        "Refusing --no-dry-run without explicit --execute-paper or --execute-testnet "
        "(with HL_ENABLE_TESTNET_EXECUTION=true).",
        err=True,
    )
    raise typer.Exit(2)


_DEFAULT_LL_CFG = load_low_latency_config_from_yaml()


@app.command()
def main(
    data_root: Path = typer.Option(
        Path("data/paper"),
        "--data-root",
        help="Paper data root directory (reads hl_market_data_bus/snapshot.json, writes hl_low_latency_runner/state.json)",
    ),
    coins: str | None = typer.Option(
        None,
        "--coins",
        help="Optional comma-separated list of Hyperliquid coins to quote",
    ),
    max_quote_age_ms: float = typer.Option(
        _DEFAULT_LL_CFG.max_quote_age_ms,
        "--max-quote-age-ms",
        min=10.0,
        help="Maximum resting quote age in milliseconds before forced cancel/refresh",
    ),
    max_feed_stale_ms: float = typer.Option(
        _DEFAULT_LL_CFG.max_feed_stale_ms,
        "--max-feed-stale-ms",
        min=100.0,
        help="Maximum market data snapshot age in milliseconds before fail-closed halt",
    ),
    hip3_growth_only: bool = typer.Option(
        _DEFAULT_LL_CFG.hip3_growth_only,
        "--hip3-growth-only/--no-hip3-growth-only",
        help="Restrict HIP-3 quoting to Growth Mode (0.30 bps maker) markets",
    ),
    dry_run: bool = typer.Option(
        True,
        "--dry-run/--no-dry-run",
        help="Dry-run mode (default: True; --no-dry-run requires --execute-paper or explicit Testnet opt-in)",
    ),
    execute_paper: bool = typer.Option(
        False,
        "--execute-paper",
        help="Explicit opt-in to route --no-dry-run orders into PaperL2QueueAdapter",
    ),
    execute_testnet: bool = typer.Option(
        False,
        "--execute-testnet",
        help="Explicit opt-in to route --no-dry-run orders to Testnet (requires HL_ENABLE_TESTNET_EXECUTION=true)",
    ),
    poll_interval_ms: int = typer.Option(
        250,
        "--poll-interval-ms",
        min=10,
        help="Snapshot polling interval in milliseconds when not running with --once",
    ),
    state_flush_interval_ms: int = typer.Option(
        2000,
        "--state-flush-interval-ms",
        min=0,
        help="Heartbeat interval in milliseconds between unchanged state.json flushes (0 = flush every tick)",
    ),
    duration_sec: float = typer.Option(
        0.0,
        "--duration-sec",
        min=0.0,
        help="Run duration in seconds when not --once (0.0 = run until SIGTERM/SIGINT)",
    ),
    once: bool = typer.Option(
        False,
        "--once",
        help="Run a single snapshot tick and exit immediately",
    ),
    btc_dvol: float | None = typer.Option(
        None,
        "--btc-dvol",
        help="Optional BTC DVOL index level (halts crypto coins above threshold without halting TradFi HIP-3)",
    ),
    min_book_spread_bps: float | None = typer.Option(
        None,
        "--min-book-spread-bps",
        min=0.0,
        envvar="HL_MM_MIN_BOOK_SPREAD_BPS",
        help="Minimum L2 book spread in bps to quote (default: 1.2 for HIP-3 Growth Mode)",
    ),
    record_shadow_ledger: bool | None = typer.Option(
        None,
        "--record-shadow-ledger/--no-record-shadow-ledger",
        help=(
            "Opt-in shadow/paper OrderLedger telemetry recording into hl_order_ledger/order_ledger.sqlite3 "
            "and hl_order_ledger/summary.json (honors HL_LL_RECORD_SHADOW_LEDGER env var; default: False)"
        ),
    ),
) -> None:
    eff_record_shadow_ledger = (
        bool(record_shadow_ledger)
        if record_shadow_ledger is not None
        else _env_flag("HL_LL_RECORD_SHADOW_LEDGER", False)
    )
    coin_list = _parse_coins(coins)
    base_yaml_cfg = load_low_latency_config_from_yaml()
    cfg = replace(
        base_yaml_cfg,
        max_quote_age_ms=float(max_quote_age_ms),
        max_feed_stale_ms=float(max_feed_stale_ms),
        hip3_growth_only=bool(hip3_growth_only),
        dry_run=bool(dry_run),
        min_book_spread_bps=(
            max(0.0, float(min_book_spread_bps))
            if min_book_spread_bps is not None
            else base_yaml_cfg.min_book_spread_bps
        ),
    )

    now_ms = int(time.time() * 1000)
    registry, factor_store = _load_registry_and_factors(data_root, now_ms=now_ms)
    execution_core = _build_execution_core_for_cli(
        data_root=data_root,
        dry_run=bool(dry_run),
        execute_paper=bool(execute_paper),
        execute_testnet=bool(execute_testnet),
        registry=registry,
        factor_store=factor_store,
        record_shadow_ledger=eff_record_shadow_ledger,
    )
    shadow_recorder: _ShadowLedgerRecorder | None = (
        _ShadowLedgerRecorder(
            execution_core=execution_core,
            summary_path=_order_ledger_summary_path(data_root),
            shadow_dry_run=bool(dry_run),
            owns_ledger=True,
        )
        if (eff_record_shadow_ledger and execution_core is not None and execution_core.ledger is not None)
        else None
    )

    runner = LowLatencyExecutionRunner(
        config=cfg,
        data_root=data_root,
        execution_core=execution_core,
        registry=registry,
        factor_store=factor_store,
        mm_coins=coin_list,
        btc_dvol=btc_dvol,
    )
    if shadow_recorder is not None and runner.last_boot_reconciliation is not None:
        shadow_recorder.export_summary(now_ms=now_ms)
        if not once:
            shadow_recorder.flushed_once = False

    snapshot_store = SharedMarketSnapshotStore(default_market_snapshot_path(data_root), prefer_hot=True)

    if once:
        try:
            state = run_low_latency_once(
                data_root,
                coins=coin_list,
                config=cfg,
                btc_dvol=btc_dvol,
                runner=runner,
                execution_core=execution_core,
                snapshot_store=snapshot_store,
                record_shadow_ledger=eff_record_shadow_ledger,
                shadow_recorder=shadow_recorder,
            )
            typer.echo(json.dumps(state, indent=2, sort_keys=True))
            return
        finally:
            if shadow_recorder is not None:
                shadow_recorder.close()

    stop_event = threading.Event()
    prev_handlers: dict[int, Any] = {}

    def _handle_stop(_signum: int, _frame: Any) -> None:
        stop_event.set()

    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            prev_handlers[sig] = signal.getsignal(sig)
            signal.signal(sig, _handle_stop)
        except (ValueError, OSError):
            pass

    deadline = (time.monotonic() + float(duration_sec)) if float(duration_sec) > 0.0 else None
    sleep_s = max(0.01, float(poll_interval_ms) / 1000.0)
    state_path = _state_path(data_root)
    ticks = 0
    last_state: dict[str, Any] = {}
    prev_flushed_state: dict[str, Any] | None = None
    last_state_flush_mono = time.monotonic()
    last_ledger_flush_mono = last_state_flush_mono
    last_hb_mono = last_state_flush_mono
    daemon_logging = deadline is None
    if daemon_logging:
        print(
            f"[low-latency-runner] starting (data_root={data_root}, dry_run={cfg.dry_run}, "
            f"record_shadow_ledger={eff_record_shadow_ledger}, "
            f"max_quote_age_ms={cfg.max_quote_age_ms}, poll_ms={poll_interval_ms}, "
            f"state_flush_ms={state_flush_interval_ms})",
            file=sys.stderr,
            flush=True,
        )

    try:
        while not stop_event.is_set():
            last_state = run_low_latency_once(
                data_root,
                coins=coin_list,
                config=cfg,
                btc_dvol=btc_dvol,
                runner=runner,
                execution_core=execution_core,
                snapshot_store=snapshot_store,
                write_state=False,
                record_shadow_ledger=eff_record_shadow_ledger,
                shadow_recorder=shadow_recorder,
            )
            now_mono = time.monotonic()
            if _should_flush_runner_state(
                last_state,
                prev_flushed_state,
                ticks=ticks,
                now_mono=now_mono,
                last_flush_mono=last_state_flush_mono,
                flush_interval_ms=int(state_flush_interval_ms),
            ):
                _atomic_write_json(state_path, last_state)
                prev_flushed_state = last_state
                last_state_flush_mono = now_mono
            if shadow_recorder is not None and shadow_recorder.dirty:
                ledger_flush_ms = (
                    max(shadow_recorder.summary_interval_ms, int(state_flush_interval_ms))
                    if int(state_flush_interval_ms) > 0
                    else 0
                )
                ledger_interval_elapsed = (
                    ledger_flush_ms <= 0
                    or (now_mono - last_ledger_flush_mono) * 1000.0 >= float(ledger_flush_ms)
                )
                if (not shadow_recorder.flushed_once) or ledger_interval_elapsed:
                    shadow_recorder.export_summary(
                        now_ms=int(last_state.get("observed_at_ms") or time.time() * 1000)
                    )
                    last_ledger_flush_mono = now_mono
            ticks += 1
            if daemon_logging and (ticks == 1 or (now_mono - last_hb_mono) >= 60.0):
                last_hb_mono = now_mono
                print(
                    f"[low-latency-runner] heartbeat ticks={ticks} status={last_state.get('status')} "
                    f"seq={last_state.get('seq')} active_quotes={last_state.get('active_quotes_count')} "
                    f"cycle_us={last_state.get('cycle_latency_us')} halted={last_state.get('halted')}",
                    file=sys.stderr,
                    flush=True,
                )
            if deadline is not None and time.monotonic() >= deadline:
                break
            wait_s = sleep_s if deadline is None else min(sleep_s, max(0.0, deadline - time.monotonic()))
            if wait_s > 0.0:
                stop_event.wait(wait_s)
    finally:
        cancelled = runner.cancel_all_active_quotes()
        if shadow_recorder is not None:
            try:
                shadow_recorder.cancel_all_resting()
                if shadow_recorder.dirty or not shadow_recorder.flushed_once:
                    shadow_recorder.export_summary(
                        now_ms=int(last_state.get("observed_at_ms") or time.time() * 1000)
                    )
            except Exception:
                pass
            finally:
                shadow_recorder.close()
        if last_state and (cancelled > 0 or last_state is not prev_flushed_state):
            final_state = dict(last_state)
            if cancelled > 0:
                final_state["stale_quotes_cancelled"] = (
                    int(final_state.get("stale_quotes_cancelled", 0)) + int(cancelled)
                )
                final_state["active_quotes_count"] = 0
                final_state["active_coins"] = []
            try:
                _atomic_write_json(state_path, final_state)
            except Exception:
                pass
        for sig, handler in prev_handlers.items():
            try:
                signal.signal(sig, handler)
            except (ValueError, OSError):
                pass

    summary = dict(last_state)
    summary["ticks_executed"] = ticks
    typer.echo(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    app()
