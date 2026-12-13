from __future__ import annotations

import math
from typing import Any

import httpx

from hl_quant.alpha.carry.spot_perp.models import HL_INFO_URL, HOURS_PER_YEAR
from hl_quant.common.num import as_float


def _coerce_finite_float(v: object) -> float | None:
    if v is None or isinstance(v, bool) or type(v).__name__ in ("bool", "bool_"):
        return None
    try:
        x = float(v)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def _coerce_rate_list(items: list[Any] | tuple[Any, ...]) -> list[float]:
    out: list[float] = []
    for item in items:
        val = _coerce_finite_float(item)
        if val is not None:
            out.append(val)
    return out


def compute_funding_half_life_hours(
    rates: list[float] | tuple[float, ...],
    *,
    max_half_life_hours: float = 720.0,
    step_hours: float = 1.0,
    directional_sign: float | None = None,
) -> float | None:
    """Estimate funding-rate persistence half-life (hours) via zero-intercept AR(1) ``r_{t+1} = phi * r_t``.

    Returns ``None`` if fewer than 12 finite observations are available (or all zero with no signal).
    When ``directional_sign`` is ``+1.0`` or ``-1.0``, clips adverse-sign intervals at ``0.0`` so a
    prior opposite-sign regime cannot inflate the persistence of a brand-new sign flip.
    """
    vals = _coerce_rate_list(rates)
    if len(vals) < 12:
        return None
    dt_step = max(0.25, float(step_hours))
    if directional_sign is not None:
        sgn = 1.0 if directional_sign >= 0.0 else -1.0
        vals = [max(0.0, sgn * v) for v in vals]
        if vals[-1] <= 0.0:
            return 1.0

    # Structural-shelf & upside-spike protection (Bug 3B):
    # A transient upside funding spike (e.g. +106% -> +10.95% HL baseline) must not dominate
    # sum(y^2) 100x and collapse half-life to 1.9h when >= 85% of the lookback stays on a positive shelf.
    shelf_floor_hl: float | None = None
    if directional_sign is not None and vals[-1] > 0.0:
        sorted_v = sorted(vals)
        med_v = sorted_v[len(sorted_v) // 2]
        frac_above_cur = sum(1 for v in vals if v >= 0.80 * vals[-1]) / float(len(vals))
        span_h = float(len(vals)) * dt_step
        if med_v > 0.0 and vals[-1] >= 0.85 * med_v and frac_above_cur >= 0.85:
            spike_cap = max(2.0 * med_v, 1.5 * vals[-1])
            vals = [min(v, spike_cap) for v in vals]
            if span_h >= 24.0:
                shelf_floor_hl = min(float(max_half_life_hours), max(168.0, span_h))

    y = vals[:-1]
    y_next = vals[1:]
    denom = sum(v * v for v in y)
    if denom <= 1e-18:
        if abs(vals[-1]) <= 1e-9:
            return None
        if all(abs(v - vals[-1]) <= 1e-12 for v in vals):
            return float(max_half_life_hours)
        return round(shelf_floor_hl, 2) if shelf_floor_hl is not None else 1.0
    phi = sum(y[i] * y_next[i] for i in range(len(y))) / denom
    if not math.isfinite(phi):
        return None
    if phi >= 1.0 - 1e-6:
        mean_abs = abs(sum(vals) / len(vals))
        return float(max_half_life_hours) if mean_abs > 1e-9 else 1.0
    if phi <= 1e-6:
        return round(shelf_floor_hl, 2) if shelf_floor_hl is not None else 1.0
    hl = (-math.log(2.0) / math.log(phi)) * dt_step
    if not math.isfinite(hl):
        return None
    if shelf_floor_hl is not None:
        hl = max(hl, shelf_floor_hl)
    return round(max(1.0, min(float(max_half_life_hours), hl)), 2)


def fetch_settled_funding_sum(
    client: httpx.Client,
    coins: list[str] | set[str],
    start_ms: int,
    end_ms: int,
    *,
    info_url: str = HL_INFO_URL,
    max_window_hours: float | None = 24.0,
) -> dict[str, float]:
    """Sum realized hourly ``fundingHistory`` rates over ``[start_ms, end_ms]`` per perp coin.

    Capped at ``max_window_hours`` (default 24h) and fails closed (omits coin) if any pagination
    request fails HTTP != 200 so partial page-1 sums are never mistaken for complete windows.
    """
    out: dict[str, float] = {}
    eff_start = int(start_ms)
    if max_window_hours is not None and max_window_hours > 0:
        eff_start = max(eff_start, int(end_ms) - int(max_window_hours * 3_600_000) + 1)
    if end_ms < eff_start:
        return out
    for coin in sorted({str(c) for c in coins if c}):
        try:
            cursor = eff_start
            total_rate = 0.0
            valid = 0
            fetch_failed = False
            for _ in range(10):
                resp = client.post(
                    info_url,
                    json={"type": "fundingHistory", "coin": coin, "startTime": cursor, "endTime": int(end_ms)},
                )
                if resp.status_code != 200:
                    fetch_failed = True
                    break
                rows = resp.json()
                if not isinstance(rows, list):
                    fetch_failed = True
                    break
                if not rows:
                    break
                max_t = cursor
                for item in rows:
                    if not isinstance(item, dict) or "fundingRate" not in item:
                        continue
                    t = int(as_float(item.get("time"), -1))
                    if cursor <= t <= end_ms:
                        total_rate += as_float(item.get("fundingRate"), 0.0)
                        valid += 1
                    if t > max_t:
                        max_t = t
                if len(rows) < 500 or max_t <= cursor or max_t >= end_ms:
                    break
                cursor = max_t + 1
            if valid > 0 and not fetch_failed:
                out[coin] = total_rate
        except Exception:
            continue
    return out


def fetch_funding_history_rates(
    client: httpx.Client,
    coin: str,
    end_ms: int,
    *,
    info_url: str = HL_INFO_URL,
    lookback_hours: int = 168,
) -> list[float]:
    """Fetch chronological hourly ``fundingHistory`` rates over trailing ``lookback_hours``."""
    start_ms = int(end_ms) - int(lookback_hours * 3_600_000)
    dated_rates: list[tuple[int, float]] = []
    cursor = max(0, start_ms)
    try:
        for _ in range(4):
            resp = client.post(
                info_url,
                json={"type": "fundingHistory", "coin": str(coin), "startTime": cursor, "endTime": int(end_ms)},
            )
            if resp.status_code != 200:
                return []
            rows = resp.json()
            if not isinstance(rows, list) or not rows:
                break
            max_t = cursor
            for item in rows:
                if not isinstance(item, dict) or "fundingRate" not in item:
                    continue
                t = int(as_float(item.get("time"), -1))
                if start_ms <= t <= end_ms:
                    dated_rates.append((t, as_float(item.get("fundingRate"), 0.0)))
                if t > max_t:
                    max_t = t
            if len(rows) < 500 or max_t <= cursor or max_t >= end_ms:
                break
            cursor = max_t + 1
    except Exception:
        return []
    dated_rates.sort(key=lambda x: x[0])
    return [r for _, r in dated_rates]


def fetch_7d_funding_stability(
    client: httpx.Client,
    coin: str,
    end_ms: int,
    *,
    info_url: str = HL_INFO_URL,
    lookback_hours: int = 168,
    cached_rates: list[float] | None = None,
) -> tuple[float, float] | None:
    """Return ``(median_apr_pct, positive_share_pct)`` over trailing ``lookback_hours`` settlements."""
    rates = (
        list(cached_rates)
        if cached_rates is not None
        else fetch_funding_history_rates(client, coin, end_ms, info_url=info_url, lookback_hours=lookback_hours)
    )
    if len(rates) < 24:
        return None
    arr = sorted(rates)
    mid = len(arr) // 2
    med_h = arr[mid] if len(arr) % 2 == 1 else 0.5 * (arr[mid - 1] + arr[mid])
    med_apr = round(med_h * HOURS_PER_YEAR * 100.0, 2)
    pos_pct = round(sum(1 for r in arr if r > 0.0) / len(arr) * 100.0, 1)
    return med_apr, pos_pct
