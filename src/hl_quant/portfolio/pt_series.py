"""What the worker measures about each Pendle PT series: the cost of trading it and the yield it usually trades at.

The swap cost of a lot is half of what buying it and selling it straight back would lose at two live quotes. The sale
alone loses more: on 24 December 2026 a $44k sUSDx lot sold 0.97% under its mark. Most of that is the staked
stablecoin trading below its redemption value, and a buyer gets the same discount, so it is a price and not a cost.
The quotes leave out the bridge: Circle's USDC transfer between these chains is free, and ``net_apr_pct`` already
pays 0.4-0.5% a year for bridging and rolling.

The usual yield is the median of the last week. A PT that fell 5% in a panic offers three times its usual yield and
would be the first one to buy; nothing is bought of an issuer whose PT is that far below the price at its usual yield.

The mark of a held PT is one number of one Pendle answer. A jump of its price is booked once a second snapshot shows
it too, as a stablecoin's crash is (``portfolio.issuer_peg``). That puts a loss off by a snapshot, or by hours when no
other comes; it never drops one.

Pure logic: ``apps.pt_quotes`` does the reading.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import asdict, replace
import math
from statistics import median
from typing import Any

from hl_quant.common.io import dict_or_empty
from hl_quant.common.num import as_float, as_int, opt_finite_float
from hl_quant.portfolio.issuer_peg import IssuerPegs, held_issuers
from hl_quant.portfolio.yield_stack_feed import held_pt_marks
from hl_quant.portfolio.yield_stack_mix import (
    MS_PER_YEAR,
    PT_SERIES_TOLERANCE_MS,
    PtMark,
    YieldStackMix,
    YieldStackSwitchPolicy,
    any_cost_measured,
    in_series,
    instrument_leverage,
    lot_mark,
    pt_loop_apr_pct,
    stack_leg_cost_bps,
    pt_price,
    resolve_held_mix,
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
# A jump seen once is booked at the third hourly tick at the latest, and a tick may start a little early.
JUMP_WAIT_MS = 9_000_000
JUMP_MEMORY_MS = 4 * 3_600_000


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


def _yield_to_book(
    lot: dict[str, Any], own: PtMark | None, yields: list[float], *, quotes_ms: int, now_ms: int
) -> float | None:
    """The yield a held PT is priced at now, ``None`` where the snapshot is taken as it is.

    A jump is a price more than ``MAX_PT_DISCOUNT`` away, up or down, both from the lot's last mark and from the price
    at the usual yield. A series read fewer than ``MIN_YIELD_SAMPLES`` times has no usual yield: its last mark decides.

    * Only the part of a jump that an earlier snapshot has shown too is booked; the rest waits for the next one.
    * A reading that no later snapshot follows is booked after ``JUMP_WAIT_MS``: the next one is late, the series is
      gone or Pendle is down. When a part of it is booked, the rest waits from its own first sight.
    * Readings that jump to opposite sides confirm nothing about each other: the lot keeps its mark between them.
    * A calm reading ends the wait, but the jump is remembered for ``JUMP_MEMORY_MS``: a price that is down in every
      other snapshot is down. An older one vouches for nothing.

    The record is ``pt_jump`` of the lot in the fund's state, so a restart does not turn one reading into two. The lot
    is behind it for as long as its mark is one the record left it at, also when the NAV guard threw a tick away.
    """
    last = opt_finite_float(lot.get("pt_yield_pct" if instrument_leverage(lot.get("instrument")) > 1.0 else "mark_apr_pct"))
    jump = dict_or_empty(lot.get("pt_jump"))
    if last is None or (own is None and not jump):
        return None
    behind = last != jump.get("apr_pct") and last in (jump.get("from_apr_pct"), jump.get("held_apr_pct"))
    # A tick that booked a part and was accepted left the lot at ``held_apr_pct``: what waits since then is the rest.
    part = last == jump.get("held_apr_pct") != jump.get("from_apr_pct")
    since_ms = as_int(jump.get("rest_ms" if part else "since_ms")) if behind else now_ms
    if own is None or (quotes_ms and quotes_ms == as_int(jump.get("quotes_ms"))):
        if not behind:
            return None
        booked = float(jump["apr_pct"]) if now_ms - since_ms >= JUMP_WAIT_MS else last
        # Both marks: the tick may be thrown away (the NAV guard, a paused reserve), and the wait must outlive it.
        lot["pt_jump"] = {**jump, "from_apr_pct": last, "held_apr_pct": booked, "since_ms": since_ms}
        return booked
    if now_ms - as_int(jump.get("seen_ms")) > JUMP_MEMORY_MS:
        jump, since_ms = {}, now_ms
        lot.pop("pt_jump", None)
    anchors = [last, median(yields)] if len(yields) >= MIN_YIELD_SAMPLES else [last]
    if any(abs(pt_discount(own, usual, now_ms)) <= MAX_PT_DISCOUNT for usual in anchors):
        if jump:
            lot["pt_jump"] = {k: jump[k] for k in ("apr_pct", "seen_ms", "quotes_ms")}
        return None
    low, high = sorted((last, own.apr_pct))
    agreed = min(max(as_float(jump.get("apr_pct"), last), low), high)
    whole = abs(pt_discount(own, agreed, now_ms)) <= MAX_PT_DISCOUNT
    booked = own.apr_pct if whole else round(agreed, 4)
    lot["pt_jump"] = {
        "apr_pct": own.apr_pct,
        "from_apr_pct": last,
        "agreed_apr_pct": agreed,
        "held_apr_pct": booked,
        "since_ms": since_ms,
        "rest_ms": now_ms,
        "seen_ms": now_ms,
        "quotes_ms": quotes_ms,
    }
    return booked


def _priced_at(t0_info: dict[str, Any], priced: Mapping[str, PtMark], waiting: list[str], *, now_ms: int) -> dict[str, Any]:
    """``t0_info`` with the ``priced`` series at those yields, in their marks and in the offers made of them."""
    marks = {(m.instrument_id, m.maturity_ms): m for m in [*held_pt_marks(t0_info), *priced.values()]}
    quotes = dict(dict_or_empty(t0_info.get("yield_stack_instrument_quotes")))
    aprs = dict(dict_or_empty(t0_info.get("yield_stack_protocol_aprs")))
    for p, mark in priced.items():
        for name, q in quotes.items():
            base, leverage = split_pt_loop(str(name))
            if base != mark.instrument_id or not in_series(q.get("days_to_maturity"), mark.maturity_ms, now_ms):
                continue
            borrow = opt_finite_float(q.get("borrow_apr_pct"))
            net = mark.apr_pct if borrow is None else pt_loop_apr_pct(mark.apr_pct, borrow, leverage)
            quotes[name] = {**q, "apr_pct": net}
        if p in aprs:
            offers = [as_float(q.get("apr_pct")) for q in quotes.values() if q.get("group") == p and q.get("tradable")]
            aprs[p] = max(offers, default=mark.apr_pct)
    return {
        **t0_info,
        "yield_stack_pt_marks": [asdict(m) for m in marks.values()],
        "yield_stack_instrument_quotes": quotes,
        "yield_stack_protocol_aprs": aprs,
        "yield_stack_apr_pct": round(max((as_float(a) for a in aprs.values()), default=0.0), 2),
        "yield_stack_pt_waiting": waiting,
    }


def with_confirmed_pt_marks(state: dict[str, Any], t0_info: dict[str, Any], *, now_ms: int) -> dict[str, Any]:
    """``t0_info`` with the held PTs at the yields that may be booked now (``_yield_to_book``).

    One hour of 44% in place of 13% took 1.2% off the NAV and sold every risk book until midnight, while the price had
    not moved. A lot whose reading is not booked in full is named in ``yield_stack_pt_waiting``: it takes no new money,
    and if it has to be sold, ``resolve_priced_mix`` books the reading first.
    """
    lots = dict_or_empty(state.get("yield_stack_held_lots"))
    marks = held_pt_marks(t0_info)
    series = dict_or_empty(dict_or_empty(t0_info.get("yield_stack_pt_series")).get("series"))
    priced: dict[str, PtMark] = {}
    waiting: list[str] = []
    for p in held_issuers(state):
        lot = lots.get(p)
        if not isinstance(lot, dict) or not lot.get("maturity_ms"):
            continue
        own = series_mark(marks, lot)
        yields = _samples(dict_or_empty(series.get(own.pt)), "net_apr_pct") if own else []
        booked = _yield_to_book(lot, own, yields, quotes_ms=as_int(t0_info.get("yield_stack_quotes_ms")), now_ms=now_ms)
        if booked is None:
            continue
        waits = booked != lot["pt_jump"]["apr_pct"]
        if waits:
            waiting.append(p)
        if own is not None:
            priced[p] = replace(own, apr_pct=booked)
        elif not waits:
            priced[p] = lot_mark(lot, booked)
    return _priced_at(t0_info, priced, sorted(waiting), now_ms=now_ms) if priced or waiting else t0_info


def resolve_priced_mix(
    *, held_lots: Mapping[str, Mapping[str, Any]], marks: Iterable[PtMark], pegs: IssuerPegs, **given: Any
) -> YieldStackMix:
    """``resolve_held_mix``, where a lot sold while its reading waits is sold at that reading, never at the old mark.

    A loss that waits is booked later; a lot that is gone has no later. A gain nobody has confirmed is not booked by a
    sale either: a strange yield would leave a profit that never was. The depeg stop sells at a quote measured against
    the yield of its own reading, so such a lot is priced at that yield.
    """
    marks = list(marks)
    mix = resolve_held_mix(held_lots=held_lots, marks=marks, pegs=pegs, **given)
    sold: dict[str, PtMark] = {}
    for p in pegs.waiting & set(mix.lot_ticks) - set(mix.matured):
        kept = mix.lot_ticks[p].usd_before + mix.lot_ticks[p].pnl
        if mix.stack_usd > 0.0 and mix.fractions.get(p, 0.0) * mix.stack_usd < kept * (1.0 - 1e-6):
            lot = held_lots[p]
            quoted, maturity = pegs.exit_yields.get(p, (0.0, 0)) if p in mix.stopped else (0.0, 0)
            same = abs(maturity - as_int(lot.get("maturity_ms"))) <= PT_SERIES_TOLERANCE_MS
            jump = lot["pt_jump"]
            if same or jump["apr_pct"] > jump["held_apr_pct"]:
                sold[p] = lot_mark(lot, quoted if same else float(jump["apr_pct"]))
    if not sold:
        return mix
    others = [m for m in marks if not any(series_mark([m], held_lots[p]) for p in sold)]
    lots = {p: {k: v for k, v in lot.items() if k != "pt_jump"} if p in sold else lot for p, lot in held_lots.items()}
    left = replace(pegs, waiting=pegs.waiting - set(sold))
    return resolve_priced_mix(held_lots=lots, marks=[*others, *sold.values()], pegs=left, **given)


def unbooked_loss(mix: YieldStackMix | None, pegs: IssuerPegs, now_ms: int) -> tuple[float, float]:
    """``(dollars of the stack outside the lots that wait, what a dollar of those lots loses at its last reading)``.

    A gain counts as no loss, and takes nothing off the loss of another lot: it is booked when the next snapshot
    confirms it, not by a sale before that.
    """
    waiting = {p: lot for p in pegs.waiting if mix and p in mix.fractions and "pt_jump" in (lot := mix.lots[p])}
    held = sum(mix.fractions[p] for p in waiting) if mix else 0.0
    if not mix or held <= 0.0:
        return math.inf, 0.0
    lost = 0.0
    for p, lot in waiting.items():
        jump, years = lot["pt_jump"], (int(lot["maturity_ms"]) - now_ms) / MS_PER_YEAR
        fall = max(0.0, 1.0 - pt_price(jump["apr_pct"], years) / pt_price(jump["held_apr_pct"], years))
        lost += mix.fractions[p] * instrument_leverage(lot.get("instrument")) * fall
    return mix.stack_usd * (1.0 - held), lost / held


def _lot_costs_bps(cfg: Any, mix: YieldStackMix) -> dict[str, float]:
    """One-way cost of each lot, as ``stack_leg_cost_bps`` takes it: the flat one until any was measured."""
    flat, policy = max(0.0, float(cfg.yield_stack_rebalance_cost_bps)), YieldStackSwitchPolicy.from_config(cfg)
    known = flat > 0.0 and any_cost_measured(mix.fractions, mix.lots)
    return {p: policy.leg_cost_bps(mix.lots.get(p)) if known else flat for p in mix.fractions}


def stack_entry_bps(cfg: Any, mix: YieldStackMix, pegs: IssuerPegs) -> float:
    """One-way cost of a dollar put into the stack. The share of a lot closed to new money waits in Tier-0, for free."""
    costs = _lot_costs_bps(cfg, mix)
    shut = sum(f * costs[p] for p, f in mix.fractions.items() if p in pegs.no_buy | pegs.closed)
    return max(0.0, stack_leg_cost_bps(cfg, mix.fractions, mix.lots) - shut)


def stack_sale(cfg: Any, mix: YieldStackMix | None, pegs: IssuerPegs) -> tuple[tuple[float, float], ...]:
    """``(dollars, one-way cost in bps)`` of the stack in the order ``shares_after_transfer`` takes money out of it.

    Empty for a stack without lots: what it holds is not known (a state from before the lots), so it is not free to sell.
    """
    if not mix or not mix.fractions or mix.stack_usd <= 0.0:
        return ()
    costs = _lot_costs_bps(cfg, mix)
    legs = [(mix.stack_usd * max(0.0, 1.0 - sum(mix.fractions.values())), 0.0)]
    for waits in (False, True):
        lots = {p: f for p, f in mix.fractions.items() if (p in pegs.waiting) is waits}
        if (share := sum(lots.values())) > 0.0:
            legs.append((mix.stack_usd * share, sum(f * costs[p] for p, f in lots.items()) / share))
    return tuple(legs)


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
