"""Leg marks of a paper position, whatever carry engine wrote it (``last_*`` price fields -> long / short leg)."""

from __future__ import annotations

import math
from typing import Any


def _f(v: Any, default: float | None = None) -> float | None:
    try:
        out = float(v)
    except (TypeError, ValueError):
        return default
    return out if math.isfinite(out) else default


def _pos_px(v: Any) -> float | None:
    out = _f(v)
    return out if out is not None and out > 0.0 else None


def extract_leg_marks(pos: dict[str, Any]) -> dict[str, float] | None:
    """Return ``{"px_long", "px_short"}`` from whatever leg-mark fields a paper position carries."""
    if not isinstance(pos, dict):
        return None
    long_px: float | None = None
    short_px: float | None = None
    if pos.get("last_long_px") is not None or pos.get("last_short_px") is not None:
        long_px, short_px = _pos_px(pos.get("last_long_px")), _pos_px(pos.get("last_short_px"))
    elif pos.get("last_hl_px") is not None and (
        pos.get("last_cex_px") is not None or pos.get("last_other_px") is not None or pos.get("last_lt_px") is not None
    ):
        hl_px = _pos_px(pos.get("last_hl_px"))
        other_px = _pos_px(pos.get("last_cex_px") or pos.get("last_other_px") or pos.get("last_lt_px"))
        short_hl = (_f(pos.get("hl_sign"), -1.0) or -1.0) < 0.0
        long_px, short_px = (other_px, hl_px) if short_hl else (hl_px, other_px)
    elif pos.get("last_px_a") is not None and pos.get("last_px_b") is not None:
        a_px, b_px = _pos_px(pos.get("last_px_a")), _pos_px(pos.get("last_px_b"))
        long_a = (_f(pos.get("sign_a"), 1.0) or 1.0) >= 0.0
        long_px, short_px = (a_px, b_px) if long_a else (b_px, a_px)
    elif pos.get("last_spot_px") is not None and pos.get("last_perp_px") is not None:
        spot_px, perp_px = _pos_px(pos.get("last_spot_px")), _pos_px(pos.get("last_perp_px"))
        # forward = long spot / short perp; reverse = short (borrowed) spot / long perp
        long_px, short_px = (perp_px, spot_px) if pos.get("direction") == "reverse" else (spot_px, perp_px)
    if long_px is None or short_px is None:
        return None
    return {"px_long": long_px, "px_short": short_px}
