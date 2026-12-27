"""Read one Hyperliquid account reply strictly: an unreadable account is not a flat one."""

from __future__ import annotations

from typing import Any

from hl_quant.common.num import opt_finite_float


class IncompleteAccountError(ValueError):
    """The exchange answered, but without readable positions or orders: that is not a flat account."""


def _held_size(entry: Any) -> tuple[dict[str, Any], str, float]:
    """``(position, coin, signed size)`` of one ``assetPositions`` row; an unreadable row fails the whole snapshot."""
    pos = entry.get("position") if isinstance(entry, dict) else None
    coin = str(pos.get("coin") or "").strip() if isinstance(pos, dict) else ""
    szi = opt_finite_float(pos.get("szi")) if isinstance(pos, dict) else None
    if not isinstance(pos, dict) or not coin or szi is None:
        raise IncompleteAccountError(f"unreadable position in clearinghouseState: {coin or 'no coin'}")
    return pos, coin, szi
