from __future__ import annotations

import math
from collections.abc import Iterable
from typing import Any

import numpy as np

from hl_quant import persistence_clock as pc
from hl_quant.alpha.xsec.config import MS_PER_HOUR, XSecAlphaConfig, _int_safe
from hl_quant.common.num import as_float, opt_finite_float
from hl_quant.instrument_registry import compute_rolling_btc_betas


def _compute_coin_liquidity_cap(
    ctx: dict[str, Any] | None,
    *,
    cfg: XSecAlphaConfig,
    equity_usd: float | None = None,
    n_eligible: int = 0,
) -> float:
    """Resolve effective per-coin weight cap combining NAV cap, $20M OI/ADV liquidity scaling, and OI/ADV share."""
    cap_w = max(0.0, float(cfg.max_single_coin_weight))
    eff_cap_w = max(0.0, float(cfg.max_effective_coin_weight))
    if eff_cap_w > 0.0 and n_eligible >= 15:
        cap_w = min(cap_w, eff_cap_w)
    if isinstance(ctx, dict):
        c_oi = as_float(ctx.get("oi_usd"), 0.0)
        c_vol = as_float(ctx.get("day_vol_usd"), 0.0)
        oi_floor = float(cfg.liquidity_cap_oi_usd)
        vol_floor = float(cfg.liquidity_cap_day_vol_usd)
        oi_ratio = min(1.0, c_oi / oi_floor) if (c_oi > 0.0 and oi_floor > 0.0) else 1.0
        vol_ratio = min(1.0, c_vol / vol_floor) if (c_vol > 0.0 and vol_floor > 0.0) else 1.0
        liq_scale = max(0.25, min(oi_ratio, vol_ratio))
        if liq_scale < 1.0 and eff_cap_w > 0.0:
            cap_w = min(cap_w, eff_cap_w * liq_scale)
        if equity_usd is not None and equity_usd > 0.0:
            if cfg.max_coin_oi_share > 0.0 and c_oi > 0.0:
                cap_w = min(cap_w, (c_oi * cfg.max_coin_oi_share) / float(equity_usd))
            if cfg.max_coin_adv_share > 0.0 and c_vol > 0.0:
                cap_w = min(cap_w, (c_vol * cfg.max_coin_adv_share) / float(equity_usd))
    return cap_w


def estimate_passive_alo_fill_probability(imp_bps: float) -> float:
    """Estimate realistic passive Post-Only ALO queue fill probability in ``[0.35, 0.85]`` from impact spread."""
    clean_imp = max(0.0, as_float(imp_bps, 2.0))
    return round(max(0.35, min(0.85, 0.85 - 0.03 * clean_imp)), 4)


def _compute_one_way_cost_bps(cfg: XSecAlphaConfig, imp_bps: float) -> tuple[float, float, float]:
    """Return ``(fee_bps, slippage_bps, one_way_bps)`` for ALO maker or IOC taker execution."""
    fee_bps = float(cfg.base_fee_bps)
    if cfg.use_maker_alo:
        if cfg.enable_realistic_alo_fill_model:
            p_alo = estimate_passive_alo_fill_probability(imp_bps)
            eff_imp = max(0.0, float(imp_bps))
            slippage_bps = round(
                max(
                    float(cfg.min_slippage_bps),
                    p_alo * 0.35 * eff_imp + (1.0 - p_alo) * 0.60 * max(eff_imp, 2.0),
                ),
                4,
            )
            fee_bps = round(
                p_alo * float(cfg.maker_fee_bps) + (1.0 - p_alo) * float(cfg.taker_fee_bps),
                4,
            )
        else:
            slippage_bps = (
                min(float(cfg.min_slippage_bps), 0.25 * imp_bps) if imp_bps > 0.0 else float(cfg.min_slippage_bps)
            )
    else:
        slippage_bps = max(float(cfg.min_slippage_bps), 0.5 * imp_bps)
    return fee_bps, slippage_bps, fee_bps + slippage_bps


def _compute_coin_btc_betas(
    candles_by_coin: dict[str, list[dict[str, Any]]] | None,
    coins: Iterable[str],
    *,
    now_ms: int,
    beta_lookback_hours: int = 168,
) -> dict[str, float]:
    """Compute trailing rolling OLS BTC betas for ``coins`` from closed hourly candles."""
    return compute_rolling_btc_betas(
        candles_by_coin,
        coins,
        now_ms=now_ms,
        beta_lookback_hours=beta_lookback_hours,
    )


def _winsorized_zscores(values: dict[str, float], clip: float = 3.0) -> dict[str, float]:
    """Cross-sectional z-scores with median/MAD fallback and winsorization."""
    if len(values) < 2:
        return {k: 0.0 for k in values}
    arr = np.array(list(values.values()), dtype=np.float64)
    mu = float(np.mean(arr))
    sd = float(np.std(arr))
    if not math.isfinite(sd) or sd <= 1e-12:
        return {k: 0.0 for k in values}
    out: dict[str, float] = {}
    for k, v in values.items():
        z = (float(v) - mu) / sd
        out[k] = float(max(-clip, min(clip, z))) if math.isfinite(z) else 0.0
    return out


def _extract_closed_hourly_closes(
    candles: list[dict[str, Any]],
    *,
    now_ms: int,
) -> list[tuple[int, float]]:
    """Return sorted ``(open_ms, close_px)`` strictly for closed hourly bars <= ``now_ms``."""
    cur_hour_floor = (int(now_ms) // MS_PER_HOUR) * MS_PER_HOUR
    pts: dict[int, float] = {}
    for bar in candles:
        if not isinstance(bar, dict):
            continue
        t_open = _int_safe(bar.get("t") if "t" in bar else bar.get("ts_ms"), 0)
        t_close = _int_safe(bar.get("T"), t_open + MS_PER_HOUR - 1)
        px = as_float(bar.get("c") if "c" in bar else bar.get("close"), 0.0)
        if t_open <= 0 or px <= 0.0:
            continue
        # Strictly causal: exclude an in-progress candle whose bar end is beyond now_ms
        # unless the bar itself is strictly before the current UTC hour boundary.
        if t_open >= cur_hour_floor and t_close > now_ms:
            continue
        pts[t_open] = px
    return sorted(pts.items(), key=lambda x: x[0])


def _extract_closed_hourly_ohlc(
    candles: list[dict[str, Any]],
    *,
    now_ms: int,
) -> list[tuple[int, float, float, float]]:
    """Return sorted ``(open_ms, high, low, close)`` strictly for closed hourly bars <= ``now_ms``."""
    cur_hour_floor = (int(now_ms) // MS_PER_HOUR) * MS_PER_HOUR
    pts: dict[int, tuple[float, float, float]] = {}
    for bar in candles:
        if not isinstance(bar, dict):
            continue
        t_open = _int_safe(bar.get("t") if "t" in bar else bar.get("ts_ms"), 0)
        t_close = _int_safe(bar.get("T"), t_open + MS_PER_HOUR - 1)
        c_px = as_float(bar.get("c") if "c" in bar else bar.get("close"), 0.0)
        h_px = as_float(bar.get("h") if "h" in bar else bar.get("high"), c_px)
        l_px = as_float(bar.get("l") if "l" in bar else bar.get("low"), c_px)
        if t_open <= 0 or c_px <= 0.0 or h_px <= 0.0 or l_px <= 0.0 or h_px < l_px:
            continue
        if t_open >= cur_hour_floor and t_close > now_ms:
            continue
        pts[t_open] = (h_px, l_px, c_px)
    return [(t, v[0], v[1], v[2]) for t, v in sorted(pts.items(), key=lambda x: x[0])]


def _extract_funding_by_hour(
    rows: list[dict[str, Any]],
    *,
    now_ms: int,
) -> dict[int, float]:
    """Map UTC hour-boundary timestamp ``ms`` -> settled hourly funding rate strictly <= ``now_ms``."""
    by_hour: dict[int, float] = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        ts = _int_safe(row.get("time") if "time" in row else row.get("ts_ms"), 0)
        if ts <= 0 or ts > now_ms:
            continue
        fr = opt_finite_float(row.get("fundingRate") if "fundingRate" in row else row.get("funding_rate"))
        if fr is None:
            continue
        nearest_h = int(round(ts / MS_PER_HOUR)) * MS_PER_HOUR
        bucket_ms = nearest_h if abs(ts - nearest_h) <= 300_000 else (ts // MS_PER_HOUR) * MS_PER_HOUR
        by_hour[bucket_ms] = fr
    return by_hour


def _extract_closed_hourly_volumes(
    candles: list[dict[str, Any]],
    *,
    now_ms: int,
) -> list[tuple[int, float]]:
    """Return sorted ``(open_ms, notional_vol_usd)`` strictly for closed hourly bars <= ``now_ms``."""
    cur_hour_floor = (int(now_ms) // MS_PER_HOUR) * MS_PER_HOUR
    pts: dict[int, float] = {}
    for bar in candles:
        if not isinstance(bar, dict):
            continue
        t_open = _int_safe(bar.get("t") if "t" in bar else bar.get("ts_ms"), 0)
        t_close = _int_safe(bar.get("T"), t_open + MS_PER_HOUR - 1)
        px = as_float(bar.get("c") if "c" in bar else bar.get("close"), 0.0)
        if t_open <= 0 or px <= 0.0:
            continue
        if t_open >= cur_hour_floor and t_close > now_ms:
            continue
        if "vol_usd" in bar or "quote_vol" in bar:
            vol_u = max(0.0, as_float(bar.get("vol_usd") if "vol_usd" in bar else bar.get("quote_vol"), 0.0))
        else:
            raw_v = max(0.0, as_float(bar.get("v") if "v" in bar else bar.get("volume"), 0.0))
            vol_u = raw_v * px
        pts[t_open] = vol_u
    return sorted(pts.items(), key=lambda x: x[0])


def _cross_sectional_rank_scores(raw: dict[str, float]) -> dict[str, float]:
    """Map cross-sectional factor values deterministically to centered ranks in ``[-1.0, +1.0]``."""
    if len(raw) < 2:
        return {k: 0.0 for k in raw}
    ordered = sorted(raw.items(), key=lambda kv: (float(kv[1]), kv[0]))
    n = len(ordered)
    out: dict[str, float] = {}
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs(ordered[j + 1][1] - ordered[i][1]) <= 1e-12:
            j += 1
        avg_rank = 0.5 * (i + j)
        score = (2.0 * avg_rank / max(1, n - 1)) - 1.0
        for idx in range(i, j + 1):
            out[ordered[idx][0]] = float(score)
        i = j + 1
    return out


def _extract_funding_series(
    rows: list[dict[str, Any]],
    *,
    now_ms: int,
) -> tuple[list[float], list[float]]:
    """Return chronologically sorted ``(funding_rates, premiums)`` strictly <= ``now_ms``."""
    valid: list[tuple[int, float, float | None]] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        ts = _int_safe(row.get("time") if "time" in row else row.get("ts_ms"), 0)
        if ts <= 0 or ts > now_ms:
            continue
        fr = opt_finite_float(row.get("fundingRate") if "fundingRate" in row else row.get("funding_rate"))
        pr = opt_finite_float(row.get("premium"))
        if fr is not None:
            valid.append((ts, fr, pr))
    valid.sort(key=lambda x: x[0])
    f_vals = [x[1] for x in valid]
    p_vals = [x[2] for x in valid if x[2] is not None]
    return f_vals, p_vals


def _compute_realized_funding_rate_sum(
    rows: list[dict[str, Any]],
    *,
    start_ms: int,
    end_ms: int,
    fallback_hourly_rate: float,
    cap_hours: float,
) -> tuple[float, int]:
    """Sum realized hourly funding rates over crossed ``:00`` settlements in ``(start_ms, end_ms]``.

    Uses realized ``fundingHistory`` rows when available for each crossed settlement hour,
    falling back to ``fallback_hourly_rate`` only for crossed hours absent from ``rows``.
    """
    settled_h = int(pc.settled_hours_between(start_ms, end_ms, cap_hours=cap_hours))
    if settled_h <= 0:
        return 0.0, 0
    end_hour = int(end_ms) // MS_PER_HOUR
    start_hour = max(int(start_ms) // MS_PER_HOUR, end_hour - settled_h)
    realized_by_hour: dict[int, float] = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        ts = _int_safe(row.get("time") if "time" in row else row.get("ts_ms"), 0)
        if ts <= 0 or ts <= start_ms or ts > end_ms:
            continue
        fr = opt_finite_float(row.get("fundingRate") if "fundingRate" in row else row.get("funding_rate"))
        if fr is None:
            continue
        # Hyperliquid hourly settlements land on :00:00 (with occasional millisecond jitter).
        nearest_h = int(round(ts / MS_PER_HOUR))
        bucket_h = nearest_h if abs(ts - nearest_h * MS_PER_HOUR) <= 300_000 else (ts // MS_PER_HOUR)
        if start_hour < bucket_h <= end_hour:
            realized_by_hour[bucket_h] = fr
    total_rate = 0.0
    for h_bucket in range(start_hour + 1, end_hour + 1):
        total_rate += realized_by_hour.get(h_bucket, fallback_hourly_rate)
    return total_rate, settled_h


def _pos_margin_locked_usd(notional_usd: float, leverage: float) -> float:
    return round(abs(as_float(notional_usd, 0.0)) / max(as_float(leverage, 1.0), 1.0), 2)
