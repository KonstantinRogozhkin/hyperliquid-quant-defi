from __future__ import annotations

import math
import statistics
from datetime import datetime, timezone
from typing import Any

from hl_quant.alpha.carry import lifecycle as lc
from hl_quant.alpha.carry.cex_dex.models import CexDexPaperConfig
from hl_quant.common.num import as_float


def estimate_carry_half_life_hours(
    samples: list[list[float]] | list[tuple[float, float]] | None,
    *,
    spread_apr: float,
    ewma_apr: float | None = None,
    default_half_life_hours: float = 72.0,
    min_samples: int = 6,
    explicit_half_life_hours: float | None = None,
    entry_apr_pct: float | None = None,
) -> float:
    """Estimate expected carry spread half-life in hours via uncentered zero-origin AR(1) + shelf guard."""
    if (
        explicit_half_life_hours is not None
        and math.isfinite(float(explicit_half_life_hours))
        and float(explicit_half_life_hours) > 0.0
    ):
        return float(explicit_half_life_hours)
    prior = max(1.0, float(default_half_life_hours))
    clean: list[tuple[float, float]] = []
    for item in samples or ():
        if isinstance(item, (list, tuple)) and len(item) >= 2:
            raw_ts, raw_apr = item[0], item[1]
            if raw_ts is None or raw_apr is None or isinstance(raw_ts, bool) or isinstance(raw_apr, bool):
                continue
            try:
                ts_v, apr_v = float(raw_ts), float(raw_apr)
            except (TypeError, ValueError):
                continue
            if math.isfinite(ts_v) and math.isfinite(apr_v):
                clean.append((ts_v, apr_v))
    if len(clean) < max(2, int(min_samples)):
        if ewma_apr is not None and math.isfinite(float(ewma_apr)) and spread_apr > 1e-6:
            if float(ewma_apr) < 0.75 * spread_apr:
                ratio = max(0.15, min(1.0, max(0.0, float(ewma_apr)) / spread_apr))
                return round(max(4.0, prior * ratio), 3)
        return round(prior, 3)

    clean.sort(key=lambda kv: kv[0])
    dts = [(clean[i][0] - clean[i - 1][0]) / 3_600_000.0 for i in range(1, len(clean)) if clean[i][0] > clean[i - 1][0]]
    dt_h = float(statistics.median(dts)) if dts else 4.0
    dt_h = max(0.25, dt_h)
    vals = [v for _, v in clean]
    mu = sum(vals) / len(vals)
    var = sum((v - mu) ** 2 for v in vals) / len(vals)
    std = math.sqrt(max(0.0, var))
    if var <= 1e-6 or (abs(mu) > 1e-6 and std <= 0.10 * abs(mu) and vals[-1] >= 0.85 * abs(mu)):
        return round(prior, 3)

    # Zero-origin (uncentered) AR(1) decay estimator: clips adverse-sign samples to 0 so persistent
    # high-mean regimes (e.g. +155%..+210% noisy around +185%) measure true decay toward 0 rather than
    # mean-reversion noise around mu, while genuine decay or sign flips still yield short half-lives.
    y_pos = [max(0.0, v) for v in vals]
    if y_pos[-1] <= 1e-9:
        return round(max(0.5, dt_h), 3)
    num = sum(y_pos[i - 1] * y_pos[i] for i in range(1, len(y_pos)))
    den = sum(y_pos[i - 1] ** 2 for i in range(1, len(y_pos)))
    if den <= 1e-9:
        emp_hl = max(0.5, dt_h)
    else:
        phi = num / den
        if phi >= 0.995:
            emp_hl = min(240.0, max(prior, dt_h * len(vals)))
        elif phi <= 0.0:
            emp_hl = max(0.5, dt_h)
        else:
            emp_hl = max(0.5, min(240.0, -dt_h * math.log(2.0) / math.log(phi)))

    # High-mean structural shelf persistence override
    span_h = max(dt_h * len(vals), (clean[-1][0] - clean[0][0]) / 3_600_000.0)
    eff_entry = float(entry_apr_pct) if (entry_apr_pct is not None and float(entry_apr_pct) > 0.0) else 0.0
    if eff_entry > 0.0 and len(vals) >= 12:
        frac_above = sum(1 for v in vals if v >= eff_entry) / float(len(vals))
        if mu >= 1.5 * eff_entry and frac_above >= 0.75 and vals[-1] >= eff_entry:
            emp_hl = max(emp_hl, min(240.0, max(24.0, span_h)))
    return round(max(0.5, min(240.0, emp_hl)), 3)


def hours_to_next_cex_settlement(
    now_utc: datetime | int | float,
    *,
    interval_hours: float = 8.0,
) -> float:
    """Return hours remaining until the next CEX funding settlement (default 8h: 00:00, 08:00, 16:00 UTC).

    ``now_utc`` is the tick time (datetime, epoch seconds or epoch ms); it is required so replays never
    depend on the wall clock.
    """
    if now_utc is None:
        raise TypeError("hours_to_next_cex_settlement requires now_utc (the tick time)")
    if isinstance(now_utc, (int, float)):
        val = float(now_utc)
        if val > 1e12:
            val /= 1000.0
        dt = datetime.fromtimestamp(val, tz=timezone.utc)
    else:
        dt = now_utc.astimezone(timezone.utc) if now_utc.tzinfo else now_utc.replace(tzinfo=timezone.utc)
    sec_in_day = dt.hour * 3600.0 + dt.minute * 60.0 + dt.second + dt.microsecond / 1e6
    period_sec = max(1.0, float(interval_hours)) * 3600.0
    rem_sec = period_sec - (sec_in_day % period_sec)
    if rem_sec <= 0.0:
        rem_sec = period_sec
    return rem_sec / 3600.0


def _hours_to_upcoming_cex_settlement(
    ts_ms: int,
    *,
    next_funding_ms: int,
    interval_hours: float,
) -> float:
    """Return hours remaining ``(0, interval_hours]`` until the next upcoming CEX settlement.

    Normalizes venues such as OKX whose ``nextFundingTime`` can be one full funding interval
    after the upcoming ``fundingTime`` (so ``next_funding_ms - ts_ms > interval_hours``) by
    folding modulo ``interval_hours``.
    """
    iv_h = max(1.0, float(interval_hours)) if (math.isfinite(interval_hours) and interval_hours > 0.0) else 8.0
    if next_funding_ms > ts_ms:
        raw_h = (next_funding_ms - ts_ms) / 3_600_000.0
        rem_h = raw_h % iv_h
        return iv_h if rem_h <= 1e-6 else rem_h
    return hours_to_next_cex_settlement(ts_ms, interval_hours=iv_h)


def _count_discrete_settlements(
    start_ms: int,
    end_ms: int,
    *,
    interval_hours: float,
    anchor_ms: int = 0,
    max_count: int = 168,
) -> int:
    """Count exact discrete funding settlement crossings in ``(start_ms, end_ms]``."""
    if end_ms <= start_ms or not math.isfinite(interval_hours) or interval_hours <= 0.0:
        return 0
    iv_ms = max(60_000, int(round(float(interval_hours) * 3_600_000.0)))
    # Round exchange-provided next_funding_ms to the nearest minute so sub-second API jitter
    # near :00:00 never creates a phantom extra or missed crossing.
    norm_anchor = int(round(float(anchor_ms) / 60_000.0)) * 60_000 if anchor_ms > 0 else 0
    phase = norm_anchor % iv_ms if norm_anchor > 0 else 0
    cnt = ((end_ms - phase) // iv_ms) - ((start_ms - phase) // iv_ms)
    return max(0, min(max(1, int(max_count)), int(cnt)))


def _rotation_excess_carry_usd(
    item: tuple[str, dict[str, Any], bool], *, cfg: CexDexPaperConfig, disc: float, idle_apr_frac: float
) -> float:
    """Rotation key of a ``(coin, position, is_underwater)`` slot: lowest excess carry rotates out first."""
    pos_d = item[1]
    p_ntl = max(1.0, as_float(pos_d.get("leg_notional_usd"), cfg.slot_notional_usd))
    p_lev = max(as_float(pos_d.get("per_leg_leverage"), cfg.per_leg_leverage), 1.0)
    return lc.rotation_excess_carry_usd(
        notional_usd=p_ntl,
        carry_apr_pct=as_float(pos_d.get("live_spread_apr_pct")),
        carry_discount=disc,
        locked_capital_usd=as_float(pos_d.get("margin_locked_usd"), 2.0 * p_ntl / p_lev),
        idle_apr_frac=idle_apr_frac,
    )
