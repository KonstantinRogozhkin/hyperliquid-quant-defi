"""Shared XS shrunk-mean valuation aligned between weights, payback gate, and telemetry."""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping
import math
from typing import Any

import numpy as np

from hl_quant.common.num import as_float


def xs_aligned_series(
    s_info: dict[str, Any],
    *,
    xs_lookback_days: int,
    fallback_series: Callable[[dict[str, Any]], tuple[list[float], list[float] | None]],
) -> tuple[list[float], list[float] | None]:
    """Read ``full_returns`` when aligned lookback is enabled, else fall back to epoch series."""
    if xs_lookback_days > 0:
        full = s_info.get("full_returns")
        if isinstance(full, list) and len(full) >= 2:
            f_rets = [float(r) for r in full if isinstance(r, (int, float)) and math.isfinite(float(r))]
            raw_dts = s_info.get("full_returns_dt_hours")
            f_dts = (
                [float(d) for d in raw_dts]
                if isinstance(raw_dts, list) and len(raw_dts) == len(f_rets)
                else None
            )
            if len(f_rets) >= 3:
                return f_rets, f_dts
    return fallback_series(s_info)


def xs_aligned_shrunk_apr(
    k_name: str,
    s_info: dict[str, Any],
    *,
    res_apr: float,
    shrink_days: float,
    xs_lookback_days: int,
    vol_floor_pct: float,
    winsor_k: float,
    apr_floor_pct: float,
    apr_cap_pct: float,
    bucket_daily: Callable[[list[float], list[float] | None], list[float]],
    fallback_series: Callable[[dict[str, Any]], tuple[list[float], list[float] | None]],
) -> tuple[float, dict[str, Any]] | None:
    """Winsorized mean APR shrunk toward ``res_apr`` BEFORE capping.

    Shrinking before capping preserves the ranking across strong XS books whose raw winsorized
    means both exceed the cap (otherwise every strong book clamps to the same value and
    rotations between them deadlock).
    """
    rets, dts = xs_aligned_series(s_info, xs_lookback_days=xs_lookback_days, fallback_series=fallback_series)
    daily = np.asarray(bucket_daily(rets, dts), dtype=float)
    if xs_lookback_days > 0:
        # The allocator reads completed days only: an open one would weigh as a full observation.
        total_h = sum(max(0.05, as_float(d, 1.0)) for d in dts) if dts is not None else 4.0 * len(rets)
        if (total_h + 1e-6) % 24.0 > 2e-6:
            daily = daily[:-1]
        daily = daily[-xs_lookback_days:]
    if daily.size < 2:
        return None
    floor_daily = vol_floor_pct / 100.0 / math.sqrt(365.0)
    med = float(np.median(daily))
    mad_sigma = 1.4826 * float(np.median(np.abs(daily - med)))
    scale = max(mad_sigma, floor_daily)
    clipped = np.clip(daily, med - winsor_k * scale, med + winsor_k * scale)
    raw_mean_apr = float(np.mean(clipped)) * 365.0 * 100.0
    days = float(daily.size)
    w_obs = days / (days + shrink_days)
    shrunk = res_apr + w_obs * (raw_mean_apr - res_apr)
    uncapped = round(max(apr_floor_pct, shrunk), 3)
    est = round(max(apr_floor_pct, min(apr_cap_pct, shrunk)), 3)
    return est, {
        "days": days,
        "clipped_days": float(int(np.sum(np.abs(clipped - daily) > 1e-12))),
        "mean_apr_pct": round(raw_mean_apr, 3),
        "w_obs": round(w_obs, 4),
        "shrink_days": round(shrink_days, 2),
        "lookback_days": int(xs_lookback_days),
        "uncapped_shrunk_apr_pct": uncapped,
        "expected_apr_pct": est,
    }


def xs_internal_flow_shares(
    actual_weights: Mapping[str, float],
    planned_weights: Mapping[str, float],
    xs_sleeves: Collection[str],
) -> dict[str, float]:
    """Fraction of each XS sleeve's rebalance leg matched by an opposite XS leg (XS<->XS rotation).

    Pure ``Tier-0 -> XS`` flows receive ``0.0`` (kept under the conservative APR cap); pure
    ``XS_a -> XS_b`` rotations receive ``1.0`` (compared on uncapped shrunk APRs so two strong XS
    sleeves do not tie at the cap); mixed rebalances decompose linearly.
    """
    deltas = {
        k: float(planned_weights.get(k, 0.0) or 0.0) - float(actual_weights.get(k, 0.0) or 0.0)
        for k in xs_sleeves
    }
    xs_in = sum(dw for dw in deltas.values() if dw > 1e-12)
    xs_out = sum(-dw for dw in deltas.values() if dw < -1e-12)
    internal = min(xs_in, xs_out)
    if internal <= 1e-12:
        return {}
    out: dict[str, float] = {}
    for k, dw in deltas.items():
        if dw > 1e-12 and xs_in > 1e-12:
            out[k] = internal / xs_in
        elif dw < -1e-12 and xs_out > 1e-12:
            out[k] = internal / xs_out
    return out


def xs_aligned_uncertainty_sleeve_view(
    s_info: dict[str, Any],
    *,
    xs_lookback_days: int,
    fallback_series: Callable[[dict[str, Any]], tuple[list[float], list[float] | None]],
) -> dict[str, Any]:
    """Build a lightweight sleeve dict whose ``returns`` match the aligned full-history window."""
    if xs_lookback_days <= 0:
        return s_info
    rets, dts = xs_aligned_series(s_info, xs_lookback_days=xs_lookback_days, fallback_series=fallback_series)
    if not rets:
        return s_info
    view = dict(s_info)
    view["returns"] = rets
    if dts is not None:
        view["returns_dt_hours"] = dts
    else:
        view.pop("returns_dt_hours", None)
    tot_h = sum(max(0.05, as_float(d, 1.0)) for d in dts) if dts is not None else float(len(rets)) * 4.0
    if tot_h > 0.0:
        view["elapsed_days"] = min(float(xs_lookback_days), tot_h / 24.0)
    return view
