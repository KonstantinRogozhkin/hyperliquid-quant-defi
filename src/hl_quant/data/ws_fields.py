"""Tolerant parsing of the fields of Hyperliquid WebSocket messages and stored snapshots."""

from __future__ import annotations

from collections.abc import Mapping
import math
from typing import Any

from hl_quant.hl_microstructure import SIDE_MAP


def _opt_finite_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _opt_pos_float(val: Any) -> float | None:
    f = _opt_finite_float(val)
    return f if (f is not None and f > 0.0) else None


def _opt_nonneg_float(val: Any) -> float | None:
    f = _opt_finite_float(val)
    return f if (f is not None and f >= 0.0) else None


def _safe_int(val: Any, default: int = 0) -> int:
    if val is None or isinstance(val, bool):
        return default
    try:
        f = float(val)
        if not math.isfinite(f):
            return default
        return int(f)
    except (TypeError, ValueError):
        return default


def _normalize_side(raw: Any) -> str:
    s = str(raw or "").strip()
    if not s:
        return ""
    u = s.upper()
    if u in SIDE_MAP:
        return SIDE_MAP[u]
    if u in {"BUY", "BID"}:
        return "buy"
    if u in {"SELL", "ASK", "S"}:
        return "sell"
    return s.lower()


def _extract_level_px_sz(level: Any) -> tuple[float, float] | None:
    if isinstance(level, Mapping):
        raw_px = level.get("px")
        raw_sz = level.get("sz")
    elif isinstance(level, (list, tuple)) and len(level) >= 2:
        raw_px, raw_sz = level[0], level[1]
    else:
        return None
    px = _opt_pos_float(raw_px)
    sz = _opt_nonneg_float(raw_sz)
    if px is None or sz is None:
        return None
    return px, sz
