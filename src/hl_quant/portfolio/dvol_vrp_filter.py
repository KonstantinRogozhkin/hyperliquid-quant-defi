"""Pure D1 DVOL-VRP regime filter (Deribit BTC DVOL minus realized 21d vol)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from typing import Any

DAYS_PER_YEAR = 365.0


def compute_btc_rv21_ann_pct(
    daily_closes: Mapping[str, Sequence[float]] | None,
    *,
    window_days: int = 21,
) -> float | None:
    """Compute annualized BTC realized volatility (%) from completed daily closes."""
    if not isinstance(daily_closes, Mapping):
        return None
    raw = daily_closes.get("BTC")
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
        return None
    closes: list[float] = []
    for value in raw:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        px = float(value)
        if math.isfinite(px) and px > 0.0:
            closes.append(px)
    win = max(2, int(window_days))
    if len(closes) < win + 1:
        return None
    tail = closes[-(win + 1) :]
    log_rets = [math.log(tail[i] / tail[i - 1]) for i in range(1, len(tail))]
    mean_r = sum(log_rets) / len(log_rets)
    var_r = sum((r - mean_r) ** 2 for r in log_rets) / (len(log_rets) - 1)
    ann_vol_pct = math.sqrt(max(0.0, var_r)) * math.sqrt(DAYS_PER_YEAR) * 100.0
    if not math.isfinite(ann_vol_pct):
        return None
    return ann_vol_pct


def evaluate_dvol_vrp_scale(
    *,
    btc_dvol: float | None,
    daily_closes: Mapping[str, Sequence[float]] | None,
    vrp_threshold_pct: float = 0.0,
    negative_vrp_scale: float = 0.50,
    rv_window_days: int = 21,
) -> dict[str, Any]:
    """Scale active risk when BTC Variance Risk Premium (DVOL - RV21) turns negative.

    Fails open (``scale = 1.0``) when ``btc_dvol`` or BTC daily closes are unavailable.
    """
    threshold = float(vrp_threshold_pct)
    neg_scale = max(0.0, min(1.0, float(negative_vrp_scale)))

    dvol_val: float | None = None
    if btc_dvol is not None:
        try:
            cand = float(btc_dvol)
            if math.isfinite(cand) and cand > 0.0:
                dvol_val = cand
        except (TypeError, ValueError):
            dvol_val = None

    rv21_pct = compute_btc_rv21_ann_pct(daily_closes, window_days=rv_window_days)
    if dvol_val is None or rv21_pct is None:
        return {
            "enabled": True,
            "triggered": False,
            "scale": 1.0,
            "btc_dvol_pct": None if dvol_val is None else round(dvol_val, 4),
            "btc_rv21_pct": None if rv21_pct is None else round(rv21_pct, 4),
            "vrp_pct": None,
            "threshold_pct": round(threshold, 4),
            "reason": "missing_dvol_or_rv",
        }

    vrp_pct = dvol_val - rv21_pct
    triggered = vrp_pct < threshold
    scale = neg_scale if triggered else 1.0
    return {
        "enabled": True,
        "triggered": triggered,
        "scale": round(scale, 4),
        "btc_dvol_pct": round(dvol_val, 4),
        "btc_rv21_pct": round(rv21_pct, 4),
        "vrp_pct": round(vrp_pct, 4),
        "threshold_pct": round(threshold, 4),
        "reason": "negative_vrp_derisk" if triggered else "vrp_normal",
    }


__all__ = [
    "compute_btc_rv21_ann_pct",
    "evaluate_dvol_vrp_scale",
]
