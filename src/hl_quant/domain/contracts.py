"""Pure domain contracts shared across execution, storage, and portfolio layers.

Zero I/O, zero network, zero database, and zero framework dependencies.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import hashlib
from typing import Any

__all__ = [
    "OrderState",
    "NON_TERMINAL_STATES",
    "OrderEventType",
    "generate_cloid",
    "fill_dedup_key",
    "TargetIntent",
]


def generate_cloid(
    namespace: str,
    strategy_id: str,
    coin: str,
    side: str,
    cycle_id: str | int,
    leg_index: int = 0,
) -> str:
    """Return a deterministic Hyperliquid-compatible 128-bit hex ``cloid``."""
    canonical_key = f"{namespace}|{strategy_id}|{coin}|{side.lower()}|{cycle_id}|{int(leg_index)}"
    return "0x" + hashlib.sha256(canonical_key.encode("utf-8")).hexdigest()[:32]


def fill_dedup_key(
    fill: dict[str, Any],
    *,
    coin: str = "",
    oid: int | None = None,
    side: str = "",
    sz: float = 0.0,
    ts_ms: int = 0,
) -> str:
    """Return canonical deduplication key for WS/REST fill callbacks."""
    raw_tid = fill.get("tid")
    if raw_tid is not None and str(raw_tid).strip() != "":
        return f"tid:{str(raw_tid).strip()}"
    c_val = coin or fill.get("coin") or ""
    o_val = oid if oid is not None else (fill.get("oid") if fill.get("oid") is not None else "")
    s_val = side or fill.get("side") or ""
    sz_val = round(float(sz or fill.get("sz") or 0.0), 8)
    ts_val = int(ts_ms or fill.get("time") or 0)
    h_val = fill.get("hash") or ""
    return f"fb:{c_val}|{o_val}|{s_val}|{sz_val}|{ts_val}|{h_val}"


class OrderState(str, Enum):
    """Canonical order lifecycle state folded from append-only ledger events."""

    PENDING_SUBMIT = "PENDING_SUBMIT"
    SUBMITTED = "SUBMITTED"
    OPEN = "OPEN"
    PARTIALLY_FILLED = "PARTIALLY_FILLED"
    FILLED = "FILLED"
    CANCEL_PENDING = "CANCEL_PENDING"
    CANCELLED = "CANCELLED"
    REJECTED = "REJECTED"
    LOST_IN_FLIGHT = "LOST_IN_FLIGHT"


NON_TERMINAL_STATES: frozenset[OrderState] = frozenset(
    {
        OrderState.PENDING_SUBMIT,
        OrderState.SUBMITTED,
        OrderState.OPEN,
        OrderState.PARTIALLY_FILLED,
        OrderState.CANCEL_PENDING,
    }
)


class OrderEventType(str, Enum):
    """Append-only event taxonomy persisted in ``OrderLedger``."""

    INTENT_CREATED = "INTENT_CREATED"
    ORDER_SUBMITTED = "ORDER_SUBMITTED"
    ORDER_ACK_RESTING = "ORDER_ACK_RESTING"
    ORDER_PARTIAL_FILL = "ORDER_PARTIAL_FILL"
    ORDER_FILLED = "ORDER_FILLED"
    ORDER_REJECTED = "ORDER_REJECTED"
    CANCEL_REQUESTED = "CANCEL_REQUESTED"
    ORDER_CANCELLED = "ORDER_CANCELLED"
    RECONCILED_OPEN = "RECONCILED_OPEN"
    RECONCILED_FILLED = "RECONCILED_FILLED"
    RECONCILED_CANCELLED = "RECONCILED_CANCELLED"
    LOST_IN_FLIGHT = "LOST_IN_FLIGHT"
    UNTRACKED_EXCHANGE_ORDER = "UNTRACKED_EXCHANGE_ORDER"
    UNTRACKED_EXCHANGE_POSITION = "UNTRACKED_EXCHANGE_POSITION"


@dataclass(frozen=True, slots=True)
class TargetIntent:
    """Canonical strategy signal emission contract consumed by ``UnifiedPortfolioOptimizer``."""

    strategy_id: str
    symbol: str
    side: str
    alpha_bps: float
    horizon_hours: float
    risk_budget_usd: float
    target_signed_notional_usd: float
    confidence: float = 1.0
    urgency: str = "batch_hourly"
    max_slip_bps: float = 8.0
    ts_ms: int = 0
