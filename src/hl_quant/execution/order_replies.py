"""Read Hyperliquid order / modify / cancel replies: accepted, rejected, filled, or unknown.

Moved verbatim from ``hl_testnet_executor``, which re-exports every name. Pure helpers without network access;
the reply shapes they read are built for the paper venue by :mod:`hl_quant.execution.envelopes`.
"""

from __future__ import annotations

import json
import re
from typing import Any

from hl_quant.execution.envelopes import _CANCEL_GONE_MARKERS
from hl_quant.risk.precision import _safe_finite_float, safe_int
from hl_quant.risk.violations import PlannedOrder

_REJECTED_BBO_RE = re.compile(r"bbo was (\d+(?:\.\d+)?)@(\d+(?:\.\d+)?)")


def extract_hl_order_statuses(resp: Any) -> tuple[list[Any], str | None]:
    """Safely extract ``response.data.statuses`` from any Hyperliquid order/modify response.

    Hyperliquid returns ``{"status": "err", "response": "<error message>"}`` on rate-limits
    or wallet/action errors where ``response`` is a string rather than a dict.
    """
    if not isinstance(resp, dict):
        return [], f"invalid_response:{type(resp).__name__}"
    status = str(resp.get("status") or "")
    inner = resp.get("response")
    if status == "err" or isinstance(inner, str):
        err_msg = inner if isinstance(inner, str) else str(inner or "unknown_error")
        return [], err_msg
    if not isinstance(inner, dict):
        return [], None
    data = inner.get("data")
    if not isinstance(data, dict):
        return [], None
    statuses = data.get("statuses")
    return (statuses if isinstance(statuses, list) else []), None


def _extract_batch_statuses(resp: Any, n_orders: int) -> tuple[list[Any], str | None]:
    """:func:`extract_hl_order_statuses` for a batch of ``n_orders``.

    A pre-validation failure returns one error for the whole payload. It belongs to every order: left without a
    status, the others would look lost in flight on the next boot and block entries for a cycle.
    """
    statuses, err_msg = extract_hl_order_statuses(resp)
    if err_msg is None and len(statuses) == 1 < n_orders and isinstance(statuses[0], dict) and statuses[0].get("error"):
        return [], str(statuses[0]["error"])
    return statuses, err_msg


def cancelled_orders_count(records: list[dict[str, Any]]) -> int:
    """Count individual open orders whose cancellation verifiably succeeded (or were already gone)."""
    total = 0
    for rec in records:
        if not isinstance(rec, dict) or rec.get("error"):
            continue
        reqs = rec["requests"] if isinstance(rec.get("requests"), list) else None
        if rec.get("mode") == "dry_run":
            total += len(reqs) if reqs is not None else 1
            continue
        statuses, err_msg = extract_hl_order_statuses(rec.get("response"))
        if err_msg is not None:
            continue
        n_expected = len(reqs) if reqs is not None else 1
        for idx in range(n_expected):
            st = statuses[idx] if idx < len(statuses) else None
            if st == "success":
                total += 1
            elif isinstance(st, dict) and st.get("error"):
                if any(m in str(st.get("error")).lower() for m in _CANCEL_GONE_MARKERS):
                    total += 1
    return total


def cancel_failed_coins(records: list[dict[str, Any]], requested: list[dict[str, Any]]) -> set[str]:
    """Coins whose cancel request did not verifiably succeed.

    Parses Hyperliquid ``cancel`` / ``bulkCancel`` responses (``response.data.statuses`` aligned
    with the request order). An error saying the order is already gone (filled / cancelled) counts
    as success; any other error, a missing status, or a transport error counts as failure so the
    caller does not stack new exposure on top of an order that may still rest.
    """
    failed: set[str] = set()
    covered: set[str] = set()
    for rec in records:
        if not isinstance(rec, dict):
            continue
        if rec.get("mode") == "dry_run":
            covered.add(str(rec.get("coin") or ""))
            continue
        reqs = rec["requests"] if isinstance(rec.get("requests"), list) else [{"coin": rec.get("coin"), "oid": rec.get("oid")}]
        coins = [str((r or {}).get("coin") or "") for r in reqs]
        covered.update(coins)
        if rec.get("error"):
            failed.update(coins)
            continue
        statuses, err_msg = extract_hl_order_statuses(rec.get("response"))
        if err_msg is not None:
            failed.update(coins)
            continue
        for idx, coin in enumerate(coins):
            st = statuses[idx] if idx < len(statuses) else None
            if st == "success":
                continue
            if isinstance(st, dict) and st.get("error"):
                if any(m in str(st.get("error")).lower() for m in _CANCEL_GONE_MARKERS):
                    continue
            failed.add(coin)
    # Requested coins without any record (e.g. adapter returned nothing) are unverified too.
    failed.update(str(o.get("coin") or "") for o in requested if str(o.get("coin") or "") not in covered)
    failed.discard("")
    return failed


def _accepted_notional_usd(orders: list[PlannedOrder], records: list[dict[str, Any]]) -> float:
    return round(sum(o.notional_usd for o, r in zip(orders, records, strict=False) if _order_record_succeeded(r)), 2)


def _order_record_succeeded(rec: Any) -> bool:
    """Return True when an adapter order record was accepted (resting or filled, not rejected/errored)."""
    if not isinstance(rec, dict):
        return False
    if rec.get("status") == "err" or rec.get("error"):
        return False
    resp = rec.get("response")
    if resp is None:
        return True
    statuses, err_msg = extract_hl_order_statuses(resp)
    if err_msg is not None:
        return False
    if isinstance(resp, dict) and "response" in resp and not statuses:
        return False
    if any(isinstance(st, dict) and st.get("error") for st in statuses):
        return False
    return True


def _extract_ioc_filled_sz(resp: object) -> tuple[float, bool]:
    """Extract confirmed filled base-asset size from raw SDK or adapter-wrapped IOC responses.

    Returns ``(filled_sz, has_exchange_statuses)`` where ``has_exchange_statuses`` is ``True``
    when the response carries a Hyperliquid ``response.data.statuses`` payload (distinguishing
    real exchange 0-fill IOC expiries from simplified dry-run/mock records).
    """
    if not isinstance(resp, dict):
        return 0.0, False
    candidate: Any = resp
    inner = resp.get("response")
    if isinstance(inner, dict) and isinstance(inner.get("response"), dict):
        candidate = inner
    statuses, err_msg = extract_hl_order_statuses(candidate)
    if err_msg is not None:
        return 0.0, True
    if not statuses:
        has_container = isinstance(candidate, dict) and isinstance(candidate.get("response"), dict) and isinstance(
            candidate["response"].get("data"), dict
        )
        return 0.0, has_container
    tot = 0.0
    for st in statuses:
        if isinstance(st, dict) and isinstance(st.get("filled"), dict):
            tot += max(0.0, _safe_finite_float((st["filled"] or {}).get("totalSz"), 0.0))
    return tot, True


def _is_post_only_cross_rejection(resp: dict[str, Any]) -> bool:
    """Return True when a Hyperliquid ALO response indicates a post-only BBO cross rejection."""
    blob = json.dumps(resp, default=str).lower()
    return (
        "post only" in blob
        or "post-only" in blob
        or "immediately matched" in blob
        or "alo_would_cross" in blob
        or "would have immediately matched" in blob
    )


def _touch_from_post_only_rejection(resp: dict[str, Any], side: str) -> float | None:
    """Own side of the book at the moment of the rejection (``... bbo was 49123@49134``): bid for a buy, ask for a sell."""
    quote = _REJECTED_BBO_RE.search(json.dumps(resp, default=str))
    return float(quote.group(1 if side == "buy" else 2)) if quote else None


def _unknown_status_record(order: PlannedOrder, err: str) -> dict[str, Any]:
    """Record of a submission that raised: the reply was lost, so the order may still rest on the exchange."""
    return {
        "order": order.to_dict(),
        "status": "err",
        "status_unknown": True,
        "response": {"status": "err", "response": err},
    }


def _resting_orders_from_replies(orders: list[PlannedOrder], records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """``{coin, oid}`` of the orders the exchange confirmed as resting, for a cancel without an account read."""
    out: list[dict[str, Any]] = []
    for order, rec in zip(orders, records, strict=False):
        statuses, _ = extract_hl_order_statuses(rec.get("response") if isinstance(rec, dict) else None)
        for st in statuses:
            oid = safe_int(st["resting"].get("oid")) if isinstance(st, dict) and isinstance(st.get("resting"), dict) else None
            if oid is not None:
                out.append({"coin": order.coin, "oid": oid})
    return out
