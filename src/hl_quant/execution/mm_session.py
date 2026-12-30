"""Live Testnet MM session: checked account reads, cancel replies, an orderly stop on SIGTERM, inherited inventory.

Hard-pinned to Testnet through ``TESTNET_INFO_URL``; orders go only through the adapter the session was given.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
import logging
from pathlib import Path
import signal
import threading
import time
from typing import Any

import httpx

from hl_quant.execution.contracts import (
    TESTNET_INFO_URL,
    AssetSpec,
    ExchangeAdapter,
    PlannedOrder,
    extract_hl_order_statuses,
)
from hl_quant.execution.envelopes import _CANCEL_GONE_MARKERS
from hl_quant.execution.testnet.info import fetch_testnet_book_tops, two_sided_bbo
from hl_quant.log_safety import redact_log_text, safe_exc_summary
from hl_quant.risk.precision import _ioc_cross_price

logger = logging.getLogger(__name__)

# The worker sends SIGKILL 15 s after SIGTERM. The exit path makes up to a dozen exchange calls that normally take
# 0.1-0.5 s each; one that hangs must not use up the whole allowance.
SHUTDOWN_CALL_TIMEOUT_S = 3.0
INHERITED_CLOSE_COLLAR_BPS = 25.0
# An address over its request budget gets one action per 10 seconds; anything faster is refused.
ADDRESS_RATE_LIMIT_PAUSE_SEC = 10.0


def is_address_rate_limited(status: str) -> bool:
    return "too many cumulative requests" in status.lower()


def unwrap_sdk_response(resp: dict[str, Any]) -> dict[str, Any] | None:
    """Accept both ``HyperliquidTestnetSDKAdapter`` wrapper dicts and direct SDK order dicts."""
    inner = resp.get("response")
    if isinstance(inner, dict) and ("status" in inner or "response" in inner):
        return inner
    if isinstance(inner, dict) and "data" in inner:
        return resp
    return None


def _cancel_statuses(record: Any) -> list[Any] | None:
    """One status per requested cancel, or ``None`` when the reply does not say what happened to every order."""
    if not isinstance(record, dict) or record.get("status") == "err" or record.get("error"):
        return None
    statuses, err_msg = extract_hl_order_statuses(unwrap_sdk_response(record))
    requests = record.get("requests")
    expected = len(requests) if isinstance(requests, list) else 1
    return statuses if err_msg is None and len(statuses) >= max(1, expected) else None


def cancel_response_ok(cancel_resps: Any) -> bool:
    """True only when the exchange confirmed every requested cancel with ``success``.

    An error, an unreadable body or a missing status leaves the order possibly live: the caller keeps it tracked and
    cancels again, instead of quoting on stale inventory or stacking a second order on top of it.
    """
    if isinstance(cancel_resps, int):
        return cancel_resps > 0
    if not isinstance(cancel_resps, list) or not cancel_resps:
        return False
    for item in cancel_resps:
        if isinstance(item, dict) and item.get("mode") == "dry_run" and item.get("status") != "err" and not item.get("error"):
            continue
        statuses = _cancel_statuses(item)
        if statuses is None or any(st != "success" for st in statuses):
            return False
    return True


def cancel_response_confirmed_gone(cancel_resps: Any) -> bool:
    """Return True when every cancel status indicates the order was already filled/cancelled/gone.

    Distinguishes an order that is verifiably no longer resting on the book (safe to drop from ``active_orders``,
    unsafe to immediately re-quote before fill ingestion) from an HTTP 429 or transport timeout where it may STILL
    rest live (must stay in ``active_orders`` so subsequent ticks never stack duplicate orders).
    """
    if not isinstance(cancel_resps, list) or not cancel_resps:
        return False
    saw_gone = False
    for item in cancel_resps:
        for st in _cancel_statuses(item) or [None]:
            if st == "success":
                continue
            if not (isinstance(st, dict) and any(m in str(st.get("error")).lower() for m in _CANCEL_GONE_MARKERS)):
                return False
            saw_gone = True
    return saw_gone


def arm_dead_man_switch(adapter: Any, trigger_ms: int) -> str | None:
    """Ask the exchange to cancel every order at ``trigger_ms``; the reason of a refusal, ``None`` when it agreed."""
    try:
        resp = adapter.schedule_cancel(trigger_ms)
    except Exception as exc:
        # Intentional broad catch: exchange SDK may raise arbitrary errors; the session reports the refusal.
        return safe_exc_summary(exc)
    inner = resp.get("response") if isinstance(resp, dict) else None
    reply = inner if isinstance(inner, dict) else resp
    if (isinstance(resp, dict) and resp.get("status") == "ok") or (isinstance(reply, dict) and reply.get("status") == "ok"):
        return None
    _, err_msg = extract_hl_order_statuses(reply)
    return redact_log_text(err_msg or "unrecognized reply")[:200]


def fetch_open_orders_checked(http: httpx.Client, account_address: str) -> list[dict[str, Any]] | None:
    """``openOrders`` for ``account_address``, or ``None`` when the response is not a valid list.

    Callers must skip order-tracking reconciliation on ``None``: treating an error payload (dict /
    null / HTTP error) as "no live orders" would drop every tracked quote and re-place duplicates.
    """
    try:
        resp = http.post(TESTNET_INFO_URL, json={"type": "openOrders", "user": account_address})
        resp.raise_for_status()
        payload = resp.json()
    except Exception:
        return None
    if not isinstance(payload, list):
        return None
    return [o for o in payload if isinstance(o, dict)]


def fetch_user_fills_checked(http: httpx.Client, account_address: str) -> list[dict[str, Any]] | None:
    """``userFills`` for ``account_address``, or ``None`` when the response is not a valid HTTP 200 list."""
    try:
        resp = http.post(TESTNET_INFO_URL, json={"type": "userFills", "user": account_address})
        resp.raise_for_status()
        payload = resp.json()
    except Exception:
        return None
    if not isinstance(payload, list):
        return None
    return [fl for fl in payload if isinstance(fl, dict)]


def fetch_clearinghouse_state_checked(
    http: httpx.Client,
    account_address: str,
    *,
    retries: int = 3,
    backoff_sec: float = 0.05,
) -> dict[str, Any] | None:
    """Fetch verified ``clearinghouseState`` (requiring HTTP 200 and ``assetPositions`` list)."""
    attempts = max(1, int(retries))
    for attempt in range(attempts):
        try:
            resp = http.post(TESTNET_INFO_URL, json={"type": "clearinghouseState", "user": account_address})
            if resp.status_code == 200:
                payload = resp.json()
                if isinstance(payload, dict) and isinstance(payload.get("assetPositions"), list):
                    return payload
        except (httpx.HTTPError, ValueError) as exc:
            logger.warning(
                "mm_clearinghouse_fetch_failed attempt=%d/%d: %s",
                attempt + 1,
                attempts,
                safe_exc_summary(exc),
            )
        if attempt + 1 < attempts and backoff_sec > 0:
            time.sleep(backoff_sec)
    return None


class SessionStop:
    """Turn SIGTERM into an early but normal end of the session.

    Every deploy and every job timeout sends SIGTERM. Python's default action ends the process at once, without
    ``finally``: the quotes stay until the Dead Man's Switch fires and the inventory stays for good.
    """

    def __init__(self, http: httpx.Client, adapter: Any, wake: Callable[[], None]) -> None:
        self.requested = False
        self._http = http
        self._sdk: Any = getattr(adapter, "_exchange", None)
        self._wake = wake
        self._loop: asyncio.AbstractEventLoop | None = None
        self._previous: Any = None

    def request(self) -> None:
        self.requested = True
        self._http.timeout = httpx.Timeout(SHUTDOWN_CALL_TIMEOUT_S)
        if self._sdk is not None and getattr(self._sdk, "timeout", None):
            self._sdk.timeout = SHUTDOWN_CALL_TIMEOUT_S
        self._wake()

    def install(self) -> None:
        if threading.current_thread() is not threading.main_thread():
            return
        loop, previous = asyncio.get_running_loop(), signal.getsignal(signal.SIGTERM)
        try:
            loop.add_signal_handler(signal.SIGTERM, self.request)
        except (NotImplementedError, RuntimeError, ValueError):
            return
        self._loop, self._previous = loop, previous

    def uninstall(self) -> None:
        if self._loop is not None:
            self._loop.remove_signal_handler(signal.SIGTERM)
            signal.signal(signal.SIGTERM, self._previous)
            self._loop = None


async def close_inherited_inventory(
    http: httpx.Client,
    adapter: ExchangeAdapter,
    account_address: str,
    state: dict[str, Any],
    meta: dict[str, AssetSpec],
    *,
    audit_log_path: Path | None = None,
) -> dict[str, Any] | None:
    """Flatten what an interrupted session left on the MM's own account; return the account state after it.

    A session unwinds only its own delta on top of ``start_sz``, so a position left by a kill or a failed exit
    IOC would stay for ever and the next leftovers would pile up on it. Call this only for a dedicated account:
    every resting order on it is cancelled and every position is closed (reduce-only IOC). ``None`` when an old order
    may still rest: nothing tracks it, so the caller must not quote on top of it.
    """
    positions = {
        str(pos.get("coin") or ""): (float(pos.get("szi") or 0.0), abs(float(pos.get("positionValue") or 0.0)))
        for entry in state.get("assetPositions") or []
        if isinstance(entry, dict) and isinstance(pos := entry.get("position"), dict)
    }
    held = {c: v for c, v in positions.items() if c in meta and abs(v[0]) > 1e-12}
    open_orders = fetch_open_orders_checked(http, account_address)
    if not held and open_orders == []:
        return state
    orders_gone = open_orders == []
    quotes: dict[str, tuple[float, float, int]] = {}
    try:
        if open_orders:
            reply = await asyncio.to_thread(adapter.cancel_all_open_orders, open_orders)
            orders_gone = cancel_response_ok(reply) or cancel_response_confirmed_gone(reply)
    except Exception as exc:
        # Intentional broad catch: exchange SDK may raise arbitrary errors; the book is read again below.
        logger.warning("mm_inherited_cancel_failed: %s", safe_exc_summary(exc))
    try:
        quotes = two_sided_bbo(fetch_testnet_book_tops(http, sorted(held))) if held else {}
    except Exception as exc:
        # Intentional broad catch: the leftover stays as ``start_sz``.
        logger.warning("mm_inherited_cleanup_failed: %s", safe_exc_summary(exc))
    rows: list[dict[str, Any]] = []
    for coin, (szi, value_usd) in sorted(held.items()):
        if coin not in quotes:
            logger.warning("mm_inherited_position_not_closed coin=%s: no two-sided book", coin)
            continue
        side = "sell" if szi > 0.0 else "buy"
        px = _ioc_cross_price(
            side, quotes[coin][0], quotes[coin][1], meta[coin].sz_decimals, collar_bps=INHERITED_CLOSE_COLLAR_BPS
        )
        order = PlannedOrder(
            coin=coin, side=side, limit_px=px, sz=abs(szi), notional_usd=round(abs(szi) * px, 2), tif="Ioc", reduce_only=True
        )
        try:
            resp = await asyncio.to_thread(adapter.place_ioc_order, order)
        except Exception as exc:
            # Intentional broad catch: exchange SDK may raise arbitrary errors; try the remaining coins.
            logger.warning("mm_inherited_close_failed coin=%s: %s", coin, safe_exc_summary(exc))
            continue
        logger.warning("mm_inherited_position_closed coin=%s szi=%s value_usd=%.2f", coin, szi, value_usd)
        rows.append({"ts_ms": int(time.time() * 1000), "mode": "ws_inherited_ioc", "action": "ws_inherited_ioc",
                     "coin": coin, "order": order.to_dict(), "orders": [resp]})
    if rows and audit_log_path is not None:
        from hl_quant.common.jsonl_log import MM_AUDIT_LOG

        MM_AUDIT_LOG.append(audit_log_path, rows)
    if not orders_gone and fetch_open_orders_checked(http, account_address) != []:
        logger.warning("mm_inherited_orders_may_still_rest count=%s", "unknown" if open_orders is None else len(open_orders))
        return None
    return fetch_clearinghouse_state_checked(http, account_address)
