"""L2 book depth of one clip: parsing, VWAP slippage, the largest clip under a slippage cap."""

from __future__ import annotations

import math
from typing import Any

from hl_quant.common.degradation import note_degraded


def _extract_l2_levels(
    raw_book: Any,
) -> tuple[list[tuple[float, float]], list[tuple[float, float]]] | None:
    """Normalize raw L2 book ``(bids, asks)``, ``{"bids": ..., "asks": ...}``, or HL ``{"levels": [bids, asks]}``."""
    if raw_book is None:
        return None
    bids_raw: Any = None
    asks_raw: Any = None
    if isinstance(raw_book, dict):
        if "levels" in raw_book and isinstance(raw_book["levels"], (list, tuple)) and len(raw_book["levels"]) >= 2:
            bids_raw, asks_raw = raw_book["levels"][0], raw_book["levels"][1]
        else:
            bids_raw, asks_raw = raw_book.get("bids"), raw_book.get("asks")
    elif isinstance(raw_book, (list, tuple)) and len(raw_book) == 2:
        bids_raw, asks_raw = raw_book[0], raw_book[1]
    if not isinstance(bids_raw, (list, tuple)) or not isinstance(asks_raw, (list, tuple)):
        return None
    bids: list[tuple[float, float]] = []
    asks: list[tuple[float, float]] = []
    for row in bids_raw:
        try:
            px = float(row["px"] if isinstance(row, dict) else row[0])
            sz = float(row["sz"] if isinstance(row, dict) else row[1])
        except (TypeError, ValueError, KeyError, IndexError) as exc:
            note_degraded(__name__, "l2_level", exc)
            continue
        if math.isfinite(px) and math.isfinite(sz) and px > 0.0 and sz > 0.0:
            bids.append((px, sz))
    for row in asks_raw:
        try:
            px = float(row["px"] if isinstance(row, dict) else row[0])
            sz = float(row["sz"] if isinstance(row, dict) else row[1])
        except (TypeError, ValueError, KeyError, IndexError) as exc:
            note_degraded(__name__, "l2_level", exc)
            continue
        if math.isfinite(px) and math.isfinite(sz) and px > 0.0 and sz > 0.0:
            asks.append((px, sz))
    if not bids or not asks:
        return None
    bids.sort(key=lambda t: -t[0])
    asks.sort(key=lambda t: t[0])
    if bids[0][0] > asks[0][0]:
        return None
    return bids, asks


def _compute_l2_book_slip_bps(
    levels: tuple[list[tuple[float, float]], list[tuple[float, float]]],
    *,
    side: str,
    clip_usd: float,
) -> float | None:
    """Compute exact one-way L2 VWAP slippage (bps vs mid) for ``clip_usd``; returns ``None`` if depth insufficient."""
    if clip_usd <= 0.0:
        return None
    bids, asks = levels
    bb, ba = bids[0][0], asks[0][0]
    mid = 0.5 * (bb + ba)
    if mid <= 0.0 or bb > ba:
        return None
    is_sell = str(side).strip().lower() == "short"
    book_side = bids if is_sell else asks
    rem_usd = float(clip_usd)
    filled_usd = 0.0
    filled_qty = 0.0
    for px, sz in book_side:
        lvl_usd = px * sz
        take_usd = min(rem_usd, lvl_usd)
        if take_usd > 0.0:
            filled_usd += take_usd
            filled_qty += take_usd / px
            rem_usd -= take_usd
        if rem_usd <= 1e-6:
            break
    if filled_usd < float(clip_usd) * 0.98 or filled_qty <= 0.0:
        return None
    vwap = filled_usd / filled_qty
    slip = ((mid - vwap) / mid * 1e4) if is_sell else ((vwap - mid) / mid * 1e4)
    return round(max(0.0, float(slip)), 4)


def _find_adaptive_l2_clip(
    *,
    full_clip_usd: float,
    max_slip_bps: float,
    min_scale: float,
    min_clip_usd: float,
    l2_levels: tuple[list[tuple[float, float]], list[tuple[float, float]]] | None,
    side: str,
    full_scalar_slip_bps: float | None,
    tob_floor_bps: float = 0.0,
    concave_eta: float = 0.55,
) -> tuple[float | None, float | None, float]:
    """Monotonically search downward in ``[min_clip, full_clip]`` for the largest clip with ``slip <= max_slip_bps``."""
    full_clip = float(full_clip_usd)
    if full_clip <= 0.0 or max_slip_bps <= 0.0:
        return None, None, 0.0
    eff_min_scale = max(0.05, min(1.0, float(min_scale)))
    eff_min_clip = max(float(min_clip_usd), round(full_clip * eff_min_scale, 2))
    if eff_min_clip > full_clip + 1e-6:
        return None, None, 0.0

    def _eval_slip(clip_val: float) -> float | None:
        if l2_levels is not None:
            return _compute_l2_book_slip_bps(l2_levels, side=side, clip_usd=clip_val)
        if full_scalar_slip_bps is None or not math.isfinite(full_scalar_slip_bps):
            return None
        ratio = max(0.0, min(1.0, clip_val / full_clip))
        base = max(0.0, min(float(tob_floor_bps), float(full_scalar_slip_bps)))
        impact_part = max(0.0, float(full_scalar_slip_bps) - base)
        return round(base + impact_part * (ratio ** concave_eta), 4)

    min_slip = _eval_slip(eff_min_clip)
    if min_slip is None or (not math.isfinite(min_slip)) or min_slip > max_slip_bps + 1e-9:
        return None, min_slip, 0.0

    lo = eff_min_clip
    hi = full_clip
    best_clip = eff_min_clip
    for _ in range(14):
        mid = round(0.5 * (lo + hi), 2)
        if mid <= lo + 0.5:
            break
        m_slip = _eval_slip(mid)
        if m_slip is not None and math.isfinite(m_slip) and m_slip <= max_slip_bps + 1e-9:
            best_clip = mid
            lo = mid
        else:
            hi = mid

    best_clip = round(min(full_clip, max(eff_min_clip, best_clip)), 2)
    final_slip = _eval_slip(best_clip)
    if final_slip is None or final_slip > max_slip_bps + 1e-9:
        best_clip = round(eff_min_clip, 2)
        final_slip = min_slip
    scale = round(best_clip / full_clip, 4)
    return best_clip, final_slip, scale
