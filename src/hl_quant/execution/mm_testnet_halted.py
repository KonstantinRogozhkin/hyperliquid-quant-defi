"""What the live Testnet MM runner does while it must not quote: cancel, close leftovers, refresh the ledger."""

from __future__ import annotations

import asyncio
from collections.abc import Collection
import logging
from pathlib import Path
import time
from typing import Any, Callable

import httpx

from hl_quant import mm_testnet_ledger as mtl
from hl_quant.common.num import as_float
from hl_quant.common.state_io import exclusive_directory
from hl_quant.execution.contracts import ExchangeAdapter
from hl_quant.execution.mm_session import (
    close_inherited_inventory,
    fetch_clearinghouse_state_checked,
    fetch_open_orders_checked,
)
from hl_quant.execution.testnet.info import fetch_testnet_meta
from hl_quant.log_safety import safe_exc_summary

logger = logging.getLogger(__name__)


class CircuitBreakerPollGuard:
    """Throttled read-only circuit-breaker poll shared across REST and WS live MM loops."""

    def __init__(
        self,
        data_root: Path | None,
        *,
        execute_live: bool,
        is_entries_halted_fn: Callable[[Path], tuple[bool, str]],
        interval_sec: float = 5.0,
    ) -> None:
        self._data_root = data_root
        self._execute_live = execute_live
        self._is_entries_halted_fn = is_entries_halted_fn
        self._interval_sec = interval_sec
        self.halt_reason: str | None = None
        self._last_check_mono = 0.0

    def check(self, now_m: float, *, force: bool = False) -> str | None:
        if not self._execute_live or self._data_root is None:
            return None
        if force or self.halt_reason is not None or self._last_check_mono == 0.0 or (now_m - self._last_check_mono) >= self._interval_sec:
            self._last_check_mono = now_m
            tripped, reason = self._is_entries_halted_fn(self._data_root)
            self.halt_reason = f"circuit_breaker:{reason}" if tripped else None
        return self.halt_reason


async def cancel_active_orders_for_cb_halt(
    coin_list: list[str],
    active_orders: dict[str, dict[Any, dict[str, Any]]],
    stats: dict[str, dict[str, Any]],
    last_action_mono: dict[str, float],
    adapter: Any,
    cb_reason: str | None,
    now_mono: float,
    *,
    cancel_ok_fn: Callable[[Any], bool],
    cancel_gone_fn: Callable[[Any], bool],
    sides: Collection[str] = ("buy", "sell"),
) -> None:
    """Fast-cancel the resting orders of ``sides`` across ``coin_list`` when quoting must stop."""
    for c_cb in coin_list:
        pulled = {side: o for side, o in active_orders[c_cb].items() if side in sides}
        to_c_cb = [{"coin": c_cb, "oid": o["oid"]} for o in pulled.values() if o.get("oid") is not None]
        if not to_c_cb:
            continue
        if cb_reason:
            stats[c_cb]["halt_events"].append(cb_reason)
        stats[c_cb]["api_attempts"] += len(to_c_cb)
        try:
            c_resps_cb = await asyncio.to_thread(adapter.cancel_all_open_orders, to_c_cb, fast=True)
        except Exception as exc:
            c_resps_cb = [{"status": "err", "response": str(exc)}]
        cancelled = cancel_ok_fn(c_resps_cb)
        if cancelled:
            stats[c_cb]["cancelled"] += len(to_c_cb)
        if cancelled or cancel_gone_fn(c_resps_cb):
            for side in pulled:
                active_orders[c_cb].pop(side, None)
        last_action_mono[c_cb] = now_mono


def refresh_ledger(out_dir: Path, address: str, max_drawdown_pct: float) -> dict[str, Any]:
    """``update_mm_testnet_ledger`` under the lock of ``reset_halt``: a reset made meanwhile is not overwritten."""
    with exclusive_directory(out_dir):
        return mtl.update_mm_testnet_ledger(
            out_dir, address=address, now_ms=int(time.time() * 1000), max_drawdown_pct=max_drawdown_pct
        )


def close_leftovers(address: str, make_adapter: Callable[[], ExchangeAdapter], audit_log_path: Path) -> bool:
    """Cancel the orders and close (reduce-only) the positions a cut-off session left; ``False`` when there are none.

    A halt stops quoting, not the exposure: a position left by a failed exit used to run without any limit until the
    operator reset the halt. Nothing is quoted here, and the halt itself stays. Raises when the account cannot be
    read or a cancel is not confirmed: "unknown" is not "nothing left".
    """
    with httpx.Client(timeout=15.0) as http:
        state = fetch_clearinghouse_state_checked(http, address)
        if state is None:
            raise RuntimeError("account state unavailable")
        positions = [e.get("position") for e in state["assetPositions"] if isinstance(e, dict)]
        held = any(isinstance(p, dict) and abs(as_float(p.get("szi"))) > 1e-12 for p in positions)
        if not held and fetch_open_orders_checked(http, address) == []:
            return False
        meta = fetch_testnet_meta(http)
        after = asyncio.run(
            close_inherited_inventory(http, make_adapter(), address, state, meta, audit_log_path=audit_log_path)
        )
        if after is None:
            raise RuntimeError("open orders or account state not confirmed after the cleanup")
        return True


def halted_status_payload(
    out_dir: Path,
    address: str,
    halt_reason: str,
    refresh: bool,
    max_drawdown_pct: float,
    make_adapter: Callable[[], ExchangeAdapter] | None = None,
) -> dict[str, Any]:
    """Halted status JSON with a refreshed ledger. With ``make_adapter`` leftovers of a cut-off session are closed first."""
    doc: dict[str, Any] = {"status": "halted", "halt_reason": halt_reason}
    if make_adapter is not None:
        try:
            if close_leftovers(address, make_adapter, out_dir / "mm_audit.jsonl"):
                doc["leftovers"] = "close_attempted"
        except Exception as exc:
            # Intentional broad catch: exchange SDK may raise arbitrary errors; the next run (15 minutes) tries again.
            logger.warning("mm_halted_leftovers_not_closed: %s", safe_exc_summary(exc))
            doc["leftovers"] = "close_failed"
    if refresh:
        ledger = refresh_ledger(out_dir, address, max_drawdown_pct)
        doc.update({k: ledger.get(k) for k in ("equity_usd", "open_positions_count", "drawdown_pct")})
        if ledger.get("open_positions_count"):
            logger.warning("mm_halted_with_open_position count=%s halt=%s", ledger["open_positions_count"], halt_reason)
    return doc
