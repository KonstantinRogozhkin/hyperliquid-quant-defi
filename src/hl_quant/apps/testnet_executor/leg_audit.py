"""Audit record of what happens after a rebalance cycle: leg orders and the neutrality of the final positions.

``execute_rebalance_cycle`` writes its own record right after its orders, so that a crash later cannot lose it. The
orders of the leg reconciliation and the ``neutrality_review`` verdict come after that and get this second record.
It carries only its own orders and no equity, so the readers of the audit log neither count a cycle's order twice nor
draw a second equity point.
"""

from __future__ import annotations

from pathlib import Path
import time
from typing import Any

from hl_quant.common.jsonl_log import EXECUTOR_AUDIT_LOG
from hl_quant.execution.order_replies import _accepted_notional_usd, _order_record_succeeded
from hl_quant.hl_testnet_executor import TESTNET_API_URL
from hl_quant.risk.violations import PlannedOrder

LEG_RECONCILIATION_EVENT = "leg_reconciliation"
_CANCEL_ACTIONS = frozenset({"retry_cancel_unconfirmed_first_leg", "cancel_unwind_alo"})
_KEPT = ("mode", "sleeve_id", "risk_config_sha256", "foreign_coins", "watchdog_only")


def leg_audit_record(
    result: dict[str, Any], leg_reconciliation: dict[str, Any] | None, *, watchdog: bool, hwm_usd: float, now_ms: int
) -> dict[str, Any] | None:
    """The record, or ``None`` when nothing was sent and the cycle's own record already tells the outcome.

    A kill switch unbalances the book on purpose while it closes it: its own record must stay the latest one.
    """
    legs = leg_reconciliation or {}
    actions = [a for a in legs.get("actions") or [] if isinstance(a, dict)]
    neutral = (result.get("post_fill_neutrality") or {"ok": True})["ok"]
    if not actions and (watchdog or neutral or result.get("status") == "kill_switch_triggered"):
        return None
    sent = [a for a in actions if isinstance(a.get("order"), dict) and "response" in a]
    replies = [a["response"] for a in sent]
    accepted = sum(1 for r in replies if _order_record_succeeded(r))
    return {
        "ts_ms": now_ms,
        "event": LEG_RECONCILIATION_EVENT,
        "testnet_url": TESTNET_API_URL,
        **{k: result[k] for k in _KEPT if k in result},
        "high_water_mark_usd": hwm_usd,
        "status": "ok" if neutral else "neutrality_review",
        "violations": [],
        "cancelled_count": sum(int(a.get("count") or 0) for a in actions if a.get("action") in _CANCEL_ACTIONS),
        "placed_count": accepted,
        "rejected_count": len(replies) - accepted,
        "total_notional_usd": _accepted_notional_usd([PlannedOrder(**a["order"]) for a in sent], replies),
        "leg_reconciliation": {k: legs.get(k) for k in ("status", "imbalance_usd")} if legs else None,
        "post_fill_neutrality": result.get("post_fill_neutrality"),
        "orders": replies,
    }


def write_leg_audit(
    audit_log: Path | None, result: dict[str, Any], leg_reconciliation: dict[str, Any] | None, *, watchdog: bool, hwm_usd: float
) -> None:
    record = leg_audit_record(result, leg_reconciliation, watchdog=watchdog, hwm_usd=hwm_usd, now_ms=int(time.time() * 1000))
    if audit_log is not None and record is not None:
        EXECUTOR_AUDIT_LOG.append(audit_log, [record])
