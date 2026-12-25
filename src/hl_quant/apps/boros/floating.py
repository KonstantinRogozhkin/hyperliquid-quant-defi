"""Floating leg of an open Boros position: the hours it accrues and the rates its reference venue really settled."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from hl_quant.apps.boros.market import _resolve_boros_venue
from hl_quant.apps.cex_dex.funding import _fetch_cex_settled_funding_events, _fetch_hl_settled_funding_events
from hl_quant.common.http import make_client
from hl_quant.common.num import as_float, as_int

HOUR_MS = 3_600_000
DAY_MS = 86_400_000
HOURS_PER_YEAR = 8_760.0

# How the reference venue of a Boros market spells the perp. Lighter is absent: its rate history has no reader here.
_FUNDING_SYMBOL = {
    "hyperliquid": "{}",
    "gate": "{}_USDT",
    "okx": "{}-USDT-SWAP",
    "binance": "{}USDT",
    "bybit": "{}USDT",
}


@dataclass(frozen=True, slots=True)
class AccrualWindow:
    hours: float  # both legs accrue over these hours
    end_ms: int  # the tick, or the maturity when it came first
    days_left: float | None  # None: the maturity is unknown and the caller counts the days as before


def accrual_window(
    pos: dict[str, Any], mkt: dict[str, Any] | None, *, prev_ms: int, ts_ms: int, dt_hours: float
) -> AccrualWindow:
    """Hours to accrue on this tick, cut at the maturity of the market.

    The feed rounds the days left, and on 8h venues it counts them from the last settlement; ``maturity_ts`` (seconds)
    does neither. It is not used when it is more than a day away from the feed's own count.
    """
    prev_days = max(0.0, as_float(pos.get("days_to_maturity")))
    days_left = prev_days - max(0, ts_ms - prev_ms) / DAY_MS
    if mkt is not None:
        days_left = as_float(mkt.get("days_to_maturity"), days_left)
    raw = as_int(pos.get("maturity_ts"), 0)
    maturity_ms = raw if raw > 10_000_000_000 else raw * 1_000
    clock_days = (maturity_ms - ts_ms) / DAY_MS
    if prev_ms <= 0 or abs(clock_days - days_left) > 1.0:
        return AccrualWindow(min(dt_hours, prev_days * 24.0) if dt_hours > 0.0 else 0.0, ts_ms, None)
    end_ms = min(ts_ms, maturity_ms)
    return AccrualWindow(max(0.0, min(dt_hours, (end_ms - prev_ms) / HOUR_MS)), end_ms, max(0.0, clock_days))


def settle_floating(
    pos: dict[str, Any],
    signed_notional_usd: float,
    live_apr_pct: float,
    window: AccrualWindow,
    *,
    prev_ms: int,
    ts_ms: int,
    cap_hours: float,
    from_venues: bool,
) -> float:
    """Correction of the floating leg accrued on this tick at the current rate, 0 without a new settlement.

    The current rate is only a forecast of the next coupon. Once the venue settles one, everything booked at forecasts
    since the previous settlement is replaced by it. ``pos`` keeps the time up to which the leg is final, the forecast
    booked after it and the tick of that record: a book that skipped a record starts again from its previous tick.
    """
    start_ms, forecast_usd = prev_ms, 0.0
    if as_int(pos.get("float_booked_ms"), 0) == prev_ms:
        start_ms, forecast_usd = as_int(pos.get("float_settled_ms"), prev_ms), as_float(pos.get("float_est_usd"))
    floor_ms = ts_ms - int(cap_hours * HOUR_MS)
    if prev_ms < floor_ms:  # a long stop of the worker: both legs accrue over the capped hours only
        start_ms, forecast_usd = floor_ms, 0.0
    usd_per_hour = signed_notional_usd * (live_apr_pct / 100.0) / HOURS_PER_YEAR
    forecast_usd += usd_per_hour * window.hours
    # A coupon is stamped a moment after its hour. The readers refuse a window that ends in the future.
    settled = _settled_floating(pos, start_ms, min(window.end_ms + 60_000, ts_ms), now_ms=ts_ms) if from_venues else None
    correction_usd = 0.0
    if settled is not None:
        share, start_ms = settled
        tail_usd = usd_per_hour * max(0.0, (window.end_ms - start_ms) / HOUR_MS)
        correction_usd = signed_notional_usd * share + tail_usd - forecast_usd
        forecast_usd = tail_usd
    pos["float_settled_ms"], pos["float_est_usd"], pos["float_booked_ms"] = start_ms, round(forecast_usd, 6), ts_ms
    return correction_usd


def _settled_floating(pos: dict[str, Any], start_ms: int, end_ms: int, *, now_ms: int) -> tuple[float, int] | None:
    """Floating leg settled over ``(start_ms, end_ms]``, as a share of the notional, and the time of the last coupon in
    it. ``None`` without a complete history: the position then stays at the current rate until a later tick.

    A coupon pays for the interval since the previous one, and only the part of it after ``start_ms`` counts.
    """
    venue = "" if pos.get("is_spread_market") else _resolve_boros_venue(pos)
    coin = str(pos.get("underlying") or "").strip().upper()
    if venue not in _FUNDING_SYMBOL or not coin or start_ms <= 0 or end_ms <= start_ms:
        return None
    symbol = _FUNDING_SYMBOL[venue].format(coin)
    since_ms = start_ms - 25 * HOUR_MS  # one earlier coupon gives the length of the first interval
    with make_client(timeout=5.0, retries=1) as client:  # four positions must fit into the 120 s of the job
        if venue == "hyperliquid":
            events = _fetch_hl_settled_funding_events(client, symbol, since_ms, end_ms)
        else:
            events = _fetch_cex_settled_funding_events(client, venue, symbol, since_ms, end_ms, now_ms=now_ms)
    share, last_ms = 0.0, 0
    for (before_ms, _), (paid_ms, rate) in zip(events or [], (events or [])[1:], strict=False):
        if paid_ms <= start_ms:
            continue
        interval_ms = paid_ms - before_ms
        if interval_ms > 24.5 * HOUR_MS or (last_ms == 0 and before_ms > start_ms):
            return None  # a hole in the history
        share += rate * min(1.0, (paid_ms - start_ms) / interval_ms)
        last_ms = paid_ms
    return (share, last_ms) if last_ms else None
