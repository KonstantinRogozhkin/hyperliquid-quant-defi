"""What the worker measures about each Pendle PT series: the cost of trading it and the yield it usually trades at.

The swap cost of a lot is half of what buying it and selling it straight back would lose at two live quotes. The sale
alone loses more: on 24 December 2026 a $44k sUSDx lot sold 0.97% under its mark. Most of that is the staked
stablecoin trading below its redemption value, and a buyer gets the same discount, so it is a price and not a cost.
The quotes leave out the bridge: Circle's USDC transfer between these chains is free, and ``net_apr_pct`` already
pays 0.4-0.5% a year for bridging and rolling.

The usual yield is the median of the last week. A PT that fell 5% in a panic offers three times its usual yield and
would be the first one to buy; nothing is bought of an issuer whose PT is that far below the price at its usual yield.

The mark of a held PT is one number of one Pendle answer. A jump of its price is booked once a second snapshot shows
it too, as a stablecoin's crash is (``portfolio.issuer_peg``); until then the lot stays at its last mark.

Pure logic: ``apps.pt_quotes`` does the reading.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, replace
from statistics import median
from typing import Any

from hl_quant.common.io import dict_or_empty
from hl_quant.common.num import as_float, as_int, opt_finite_float
from hl_quant.portfolio.issuer_peg import held_issuers
from hl_quant.portfolio.yield_stack_feed import held_pt_marks
from hl_quant.portfolio.yield_stack_mix import (
    JUMP_CONFIRM_SNAPSHOTS,
    MS_PER_YEAR,
    PtMark,
    jump_snapshots,
    pt_price,
    series_mark,
    split_pt_loop,
)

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


def _is_confirmed(lot: dict[str, Any], mark: PtMark, yields: list[float], *, quotes_ms: int, now_ms: int) -> bool:
    """Whether a held lot may be priced at ``mark`` now. A jump is counted on the lot itself (``pt_jump``).

    A jump is a price more than ``MAX_PT_DISCOUNT`` away, up or down, both from the lot's last mark and from the price
    at the usual yield. A series read fewer than ``MIN_YIELD_SAMPLES`` times has no usual yield: its last mark decides.
    Consecutive snapshots that go on in the same direction are one jump, however deep it gets.
    """
    is_loop = split_pt_loop(str(lot.get("instrument") or ""))[1] > 1.0
    last = opt_finite_float(lot.get("pt_yield_pct" if is_loop else "mark_apr_pct"))
    if last is None:
        return True
    seen = dict_or_empty(lot.get("pt_jump"))
    known = bool(quotes_ms) and quotes_ms == as_int(seen.get("quotes_ms"))  # an out-of-cycle tick on the same snapshot
    anchors = [last, median(yields)] if len(yields) >= MIN_YIELD_SAMPLES else [last]
    if any(abs(pt_discount(mark, usual, now_ms)) <= MAX_PT_DISCOUNT for usual in anchors):
        if not known:
            lot.pop("pt_jump", None)
        return True
    goes_on = bool(seen) and (as_float(seen.get("apr_pct")) > as_float(seen.get("from_apr_pct"))) == (mark.apr_pct > last)
    if not (known and goes_on):
        lot["pt_jump"] = {
            "from_apr_pct": last,
            "apr_pct": mark.apr_pct,
            # The milder of two readings in a row: what both of them stand behind.
            "agreed_apr_pct": min((as_float(seen.get("apr_pct")), mark.apr_pct), key=lambda y: abs(y - last)) if goes_on else None,
            "snapshots": jump_snapshots(lot) + 1 if goes_on else 1,
            "quotes_ms": quotes_ms,
        }
    return jump_snapshots(lot) >= JUMP_CONFIRM_SNAPSHOTS


def _without_readings(t0_info: dict[str, Any], lots: Mapping[str, Any], waiting: Mapping[str, PtMark]) -> dict[str, Any]:
    """``t0_info`` as if Pendle had not quoted the ``waiting`` series: neither their marks nor the offers made of them."""
    drop = {(m.instrument_id, m.maturity_ms) for m in waiting.values()}
    bases = {m.instrument_id for m in waiting.values()}
    quotes = {
        k: q
        for k, q in dict_or_empty(t0_info.get("yield_stack_instrument_quotes")).items()
        if split_pt_loop(str(k))[0] not in bases
    }
    aprs = dict_or_empty(t0_info.get("yield_stack_protocol_aprs"))
    for p in set(waiting) & set(aprs):
        offers = [as_float(q.get("apr_pct")) for q in quotes.values() if q.get("group") == p and q.get("tradable")]
        aprs = {**aprs, p: max([as_float(lots[p].get("mark_apr_pct")), *offers])}
    return {
        **t0_info,
        "yield_stack_pt_marks": [asdict(m) for m in held_pt_marks(t0_info) if (m.instrument_id, m.maturity_ms) not in drop],
        "yield_stack_instrument_quotes": quotes,
        "yield_stack_protocol_aprs": aprs,
        "yield_stack_apr_pct": round(max((as_float(a) for a in aprs.values()), default=0.0), 2),
        "yield_stack_pt_unconfirmed": sorted(waiting),
    }


def with_confirmed_pt_marks(state: dict[str, Any], t0_info: dict[str, Any], *, now_ms: int) -> dict[str, Any]:
    """``t0_info`` without the jumps of held PTs that only one snapshot has shown so far.

    One hour of 44% in place of 13% took 1.2% off the NAV and sold every risk book until midnight, while the price had
    not moved. The caller keeps such a lot at its last mark (``carry_unquoted_held_lots``) and closes its issuer to
    new money. The count lives in the lot of ``state``, so a restart does not turn one reading into two.
    """
    lots = dict_or_empty(state.get("yield_stack_held_lots"))
    marks = held_pt_marks(t0_info)
    series = dict_or_empty(dict_or_empty(t0_info.get("yield_stack_pt_series")).get("series"))
    waiting: dict[str, PtMark] = {}
    for p in held_issuers(state):
        lot = lots.get(p)
        if not isinstance(lot, dict) or (own := series_mark(marks, lot)) is None:
            continue
        yields = _samples(dict_or_empty(series.get(own.pt)), "net_apr_pct")
        if not _is_confirmed(lot, own, yields, quotes_ms=as_int(t0_info.get("yield_stack_quotes_ms")), now_ms=now_ms):
            waiting[p] = own
    return _without_readings(t0_info, lots, waiting) if waiting else t0_info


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
