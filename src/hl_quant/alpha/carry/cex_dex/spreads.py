from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Any

from hl_quant.alpha.carry import lifecycle as lc
from hl_quant.alpha.carry.cex_dex.models import CexDexPaperConfig
from hl_quant.common.num import as_float
from hl_quant.alpha.carry.entry_gates import estimate_carry_half_life_hours as estimate_carry_half_life_hours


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


def settles_hourly(venue: str, interval_hours: float) -> bool:
    """The venue pays funding every hour or continuously, so its next coupon is never worth waiting for."""
    return interval_hours <= 1.05 or venue in ("kraken_futures", "deribit_usdc")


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
