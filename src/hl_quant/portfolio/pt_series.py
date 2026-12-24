"""What the worker measures about each Pendle PT series: the cost of trading it and the yield it usually trades at.

The swap cost of a lot is half of what buying it and selling it straight back would lose at two live quotes. The sale
alone loses more: on 24 December 2026 a $44k sUSDx lot sold 0.97% under its mark. Most of that is the staked
stablecoin trading below its redemption value, and a buyer gets the same discount, so it is a price and not a cost.
The quotes leave out the bridge: Circle's USDC transfer between these chains is free, and ``net_apr_pct`` already
pays 0.4-0.5% a year for bridging and rolling.

The usual yield is the median of the last week. A PT that fell 5% in a panic offers three times its usual yield and
would be the first one to buy; nothing is bought of an issuer whose PT is that far below the price at its usual yield.

Pure logic: ``apps.pt_quotes`` does the reading.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, replace
from statistics import median
from typing import Any

from hl_quant.common.io import dict_or_empty
from hl_quant.common.num import opt_finite_float
from hl_quant.portfolio.yield_stack_feed import held_pt_marks
from hl_quant.portfolio.yield_stack_mix import MS_PER_YEAR, PtMark, pt_price

PT_SERIES_FILE = "hl_autopilot/pt_series.json"
REFRESH_MS = 8 * 3_600_000
# One bad route must not set the cost: the median of a day of quotes.
COST_SAMPLES = 3
YIELD_SAMPLES = 21
MIN_YIELD_SAMPLES = 3
MAX_PT_DISCOUNT = 0.02


def half_round_trip_bps(usd_in: float, usd_back: float) -> float:
    """One-way swap cost of a lot, from the dollars left after buying it and selling it back."""
    return max(0.0, 1.0 - usd_back / usd_in) / 2.0 * 1e4


def _samples(row: Mapping[str, Any], key: str) -> list[float]:
    raw = row.get(key)
    return [v for x in raw if (v := opt_finite_float(x)) is not None] if isinstance(raw, list) else []


def next_series_row(
    previous: Mapping[str, Any], *, apr_pct: float, swap_bps: float | None, lot_usd: float, now_ms: int
) -> dict[str, Any]:
    """One series' row of ``pt_series.json`` after another reading; a failed quote keeps the earlier ones."""
    costs = _samples(previous, "swap_bps")
    if swap_bps is not None:
        costs = [*costs, round(swap_bps, 2)][-COST_SAMPLES:]
    return {
        "swap_bps": costs,
        "net_apr_pct": [*_samples(previous, "net_apr_pct"), round(apr_pct, 2)][-YIELD_SAMPLES:],
        "lot_usd": round(lot_usd, 2),
        "observed_ms": now_ms,
    }


def pt_discount(mark: PtMark, usual_apr_pct: float, now_ms: int) -> float:
    """How far a PT trades below its price at the usual yield, as a share of that price."""
    years = (mark.maturity_ms - now_ms) / MS_PER_YEAR
    return 1.0 - pt_price(mark.apr_pct, years) / pt_price(usual_apr_pct, years)


def with_pt_series(t0_info: dict[str, Any], *, now_ms: int) -> dict[str, Any]:
    """``t0_info`` with the measured swap cost on each PT mark, and the issuers whose PT is at a discount."""
    rows = dict_or_empty(dict_or_empty(t0_info.get("yield_stack_pt_series")).get("series"))
    if not rows:
        return t0_info
    marks: list[PtMark] = []
    discounted: set[str] = set()
    for mark in held_pt_marks(t0_info):
        row = dict_or_empty(rows.get(mark.pt))
        costs, yields = _samples(row, "swap_bps"), _samples(row, "net_apr_pct")
        marks.append(replace(mark, swap_bps=median(costs)) if costs else mark)
        if len(yields) >= MIN_YIELD_SAMPLES and pt_discount(mark, median(yields), now_ms) > MAX_PT_DISCOUNT:
            discounted.add(str(row.get("issuer") or ""))
    return {
        **t0_info,
        "yield_stack_pt_marks": [asdict(m) for m in marks],
        "yield_stack_pt_discounted": sorted(discounted - {""}),
    }
