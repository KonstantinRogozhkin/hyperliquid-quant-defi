"""Funding settlements shared by XS positions and the promoted model tracker."""

from collections.abc import Mapping, Sequence
from typing import Any

from hl_quant.common.num import as_int, opt_finite_float
from hl_quant.persistence_clock import MS_PER_HOUR, settled_hours_between


def hourly_settlements(rows: Sequence[Mapping[str, Any]], now_ms: int) -> dict[int, float]:
    """Only observations already published by the valuation time, one per hour."""
    rates: dict[int, float] = {}
    for row in rows:
        if not isinstance(row, Mapping):
            continue
        ts = as_int(row.get("time", row.get("ts_ms", row.get("time_ms", row.get("t")))))
        rate = opt_finite_float(row.get("fundingRate", row.get("funding_rate", row.get("rate"))))
        if not 0 < ts <= now_ms or rate is None:
            continue
        nearest = round(ts / MS_PER_HOUR)
        hour = nearest if abs(ts - nearest * MS_PER_HOUR) <= 300_000 else ts // MS_PER_HOUR
        if hour <= now_ms // MS_PER_HOUR:
            rates[hour] = rate
    return rates


def settlement_hours(start_ms: int, end_ms: int, cap_hours: float) -> range:
    count = int(settled_hours_between(start_ms, end_ms, cap_hours=cap_hours))
    stop = end_ms // MS_PER_HOUR + 1
    return range(stop - count, stop)


def settle_funding(
    rows: Sequence[Mapping[str, Any]],
    *,
    pending: Sequence[Mapping[str, Any]],
    start_ms: int,
    end_ms: int,
    cap_hours: float,
    notional: float,
    indicative_rate: float,
    opened_ms: int,
) -> tuple[float, float, list[dict[str, Any]]]:
    """Return confirmed amounts for this position, prior positions, and unbooked estimates.

    Keep the original signed exposure through resizes, closes and reopenings. Never
    apply a late payment to the new position just because the symbol is the same.
    """
    rates = hourly_settlements(rows, end_ms)
    unpaid = {int(p["hour"]): dict(p) for p in pending}
    if notional:
        for hour in settlement_hours(start_ms, end_ms, cap_hours):
            unpaid.setdefault(
                hour,
                {
                    "hour": hour,
                    "notional": notional,
                    "opened_ms": opened_ms,
                    "estimate": -notional * indicative_rate,
                },
            )
    current = prior = 0.0
    for hour in rates.keys() & unpaid.keys():
        item = unpaid.pop(hour)
        amount = -float(item["notional"]) * rates[hour]
        if item["opened_ms"] == opened_ms and notional:
            current += amount
        else:
            prior += amount
    return current, prior, list(unpaid.values())
