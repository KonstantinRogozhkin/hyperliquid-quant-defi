"""Pure Hyperliquid-shaped order / cancel response envelopes shared by every venue adapter.

Stdlib + :mod:`hl_quant.risk.violations` only, so the offline
:mod:`~hl_quant.execution.adapters.paper_l2` adapter can build venue-identical responses without
importing :mod:`hl_quant.execution.core` (which wires the live Testnet executor). ``core``
re-exports every name here, so ``hl_quant.execution.core.make_hl_status_envelope`` and friends are
the same objects.
"""

from __future__ import annotations

import math
from typing import Any

from hl_quant.risk.violations import PlannedOrder

__all__ = [
    "IOC_NO_MATCH_ERROR",
    "POST_ONLY_CROSS_ERROR",
    "make_hl_status_envelope",
]

POST_ONLY_CROSS_ERROR = "Post only order would have immediately matched"
IOC_NO_MATCH_ERROR = "Order could not immediately match against any resting orders."
_CANCEL_GONE_ERROR = "Order was never placed, already canceled, or filled"
_CANCEL_GONE_MARKERS = ("already canceled", "already cancelled", "filled", "never placed")


def make_hl_status_envelope(
    mode: str,
    order: PlannedOrder,
    status_payload: dict[str, Any],
) -> dict[str, Any]:
    """Build a canonical Hyperliquid order response envelope compatible with ``hl_testnet_executor`` helpers."""
    return {
        "mode": str(mode),
        "order": order.to_dict(),
        "response": {
            "status": "ok",
            "response": {
                "type": "order",
                "data": {
                    "statuses": [status_payload],
                },
            },
        },
    }


def _make_cancel_envelope(
    mode: str,
    *,
    coin: str,
    oid: int | None,
    fast: bool,
    status_payload: Any,
    cloid: str | None = None,
) -> dict[str, Any]:
    rec: dict[str, Any] = {
        "mode": str(mode),
        "fast": bool(fast),
        "coin": str(coin),
        "oid": oid,
        "status": "ok",
        "response": {
            "status": "ok",
            "response": {
                "type": "cancel",
                "data": {
                    "statuses": [status_payload],
                },
            },
        },
    }
    if cloid is not None:
        rec["cloid"] = cloid
    return rec


def _opt_finite_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None
