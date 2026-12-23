"""Read-only halted status helper for the live Testnet MM sub-account runner."""

from __future__ import annotations

import asyncio
from pathlib import Path
import time
from typing import Any, Callable

from hl_quant import mm_testnet_ledger as mtl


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
) -> None:
    """Fast-cancel all resting orders across ``coin_list`` when the circuit breaker trips."""
    for c_cb in coin_list:
        to_c_cb = [{"coin": c_cb, "oid": o["oid"]} for o in active_orders[c_cb].values() if o.get("oid") is not None]
        if not to_c_cb:
            continue
        if cb_reason:
            stats[c_cb]["halt_events"].append(cb_reason)
        stats[c_cb]["api_attempts"] += len(to_c_cb)
        try:
            c_resps_cb = await asyncio.to_thread(adapter.cancel_all_open_orders, to_c_cb, fast=True)
        except Exception as exc:
            c_resps_cb = [{"status": "err", "response": str(exc)}]
        if cancel_ok_fn(c_resps_cb):
            stats[c_cb]["cancelled"] += len(to_c_cb)
            active_orders[c_cb].clear()
        elif cancel_gone_fn(c_resps_cb):
            active_orders[c_cb].clear()
        last_action_mono[c_cb] = now_mono


def halted_status_payload(
    out_dir: Path,
    address: str,
    halt_reason: str,
    refresh_ledger: bool,
    max_drawdown_pct: float,
) -> dict[str, Any]:
    """Build halted status JSON, refreshing the read-only ledger snapshot without placing orders."""
    doc: dict[str, Any] = {"status": "halted", "halt_reason": halt_reason}
    if refresh_ledger:
        ledger = mtl.update_mm_testnet_ledger(
            out_dir,
            address=address,
            now_ms=int(time.time() * 1000),
            max_drawdown_pct=max_drawdown_pct,
        )
        doc.update({k: ledger.get(k) for k in ("equity_usd", "open_positions_count", "drawdown_pct")})
    return doc
