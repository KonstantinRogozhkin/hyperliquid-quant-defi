"""Dollar price of the stablecoins behind the Yield Stack: when to trust it, and what a weak one changes.

A Pendle yield is quoted in the issuer's own stablecoin. When msUSD lost 87% in June 2026, the yield of its PT stayed
at 8.2%, so a lot marked by yield alone shows no loss at all. The stack therefore multiplies a lot's price by the
stablecoin's dollar price, buys nothing of an issuer below ``NO_BUY_BELOW`` and sells its lot below ``STOP_BELOW``.

No single source is trusted. DefiLlama showed iUSD at $0.245 for five hours while it traded at par, and Pendle's own
price feed followed the msUSD crash seven hours late. A price both agree on is taken as it is; otherwise the sale
quote of the PT itself decides (``confirmed_price``). Pure logic: ``apps.issuer_watch`` does the reading.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
import math
from typing import Any

from hl_quant.common.io import dict_or_empty
from hl_quant.common.num import as_float, as_int, opt_finite_float

ISSUER_PRICE_FILE = "hl_autopilot/issuer_prices.json"
# Within half a cent of the dollar the price is swap noise around a coin its issuer redeems at par.
PAR_BAND = 0.995
NO_BUY_BELOW = 0.99
STOP_BELOW = 0.97
STOP_READINGS = 2
SAMPLE_INTERVAL_MS = 600_000
# A lot is sold on a sale quote at most this old; an older reading still blocks purchases.
STOP_TTL_MS = 25 * 60_000
READING_TTL_MS = 60 * 60_000
# Two sources agree within this much. A sale quote carries the swap's own cost, under 1% on the fund's lots.
AGREE_WITHIN = 0.015
# A quote further below the coin's price than this is an empty pool, not a price: the lot waits for a better one.
MIN_SALE_SHARE = 0.8
# After an hour of sources that disagree and no quote to settle it, the lower price is the honest mark.
UNRESOLVED_MARK_READINGS = 6
BUY_RESUME_MS = 3_600_000
STOPPED_REENTRY_MS = 7 * 86_400_000


def needs_sale_quote(market: float | None, pendle: float | None) -> bool:
    """True when the two price feeds alone do not show a healthy coin."""
    if market is None or pendle is None:
        return True
    return min(market, pendle) < NO_BUY_BELOW or abs(market - pendle) > AGREE_WITHIN


def confirmed_price(market: float | None, pendle: float | None, sale: float | None) -> float | None:
    """The stablecoin's price two sources stand behind, or ``None``: the median of three, or two that agree."""
    feeds: list[float] = [p for p in (market, pendle) if p is not None]
    seen: list[float] = sorted(feeds if sale is None else [*feeds, sale])
    if len(seen) == 3:
        return seen[1]
    if len(seen) == 2 and seen[1] - seen[0] <= AGREE_WITHIN:
        return min(feeds)  # the quote only vouches for the feed: its own value is short of the swap cost
    return None


def _par(price: float) -> float:
    return 1.0 if price >= PAR_BAND else price


def next_reading(
    previous: Mapping[str, Any],
    *,
    market: float | None,
    pendle: float | None,
    sale: float | None,
    now_ms: int,
) -> dict[str, Any]:
    """One issuer's row of ``issuer_prices.json`` after another reading."""
    price = confirmed_price(market, pendle, sale)
    unresolved = 0 if price is not None else as_int(previous.get("unresolved")) + 1
    below = as_int(previous.get("below_stop"))
    if price is not None:
        below = below + 1 if price < STOP_BELOW else 0
    mark = opt_finite_float(previous.get("mark"))
    if price is not None:
        # A crash is marked and sold on the same second reading. Marked on the first one, it could trip the NAV guard,
        # which then holds the fund, and the sale with it, for an hour.
        if price >= STOP_BELOW or below >= STOP_READINGS:
            mark = _par(price)
    elif unresolved >= UNRESOLVED_MARK_READINGS:
        seen = [p for p in (market, pendle) if p is not None]
        mark = _par(min(seen)) if seen else mark
    weak = price is None or price < NO_BUY_BELOW
    return {
        "price": price,
        "mark": mark,
        "market": market,
        "pendle": pendle,
        "sale_quote": sale,
        "below_stop": below,
        "unresolved": unresolved,
        "weak_ms": now_ms if weak else as_int(previous.get("weak_ms")),
    }


@dataclass(frozen=True, slots=True)
class IssuerPegs:
    """What the readings mean for the stack at one tick.

    ``marks``: stablecoin price per issuer, 1.0 at par. ``exits``: what a dollar of the stablecoin's face sells for,
    only for issuers to be sold now. ``settled``: issuers whose price passed the stop's two readings, so the NAV
    guard need not wait an hour for a second look. ``discounted``: issuers in ``no_buy`` for the price of their PT.
    ``closed``: held lots whose own instrument is no longer on offer (``portfolio.yield_stack_feed``); nothing is wrong
    with them, so the mix is free to move, but money added to the stack does not go into them. ``waiting``: held PTs
    with a price jump not booked yet (``portfolio.pt_series``). ``exit_yields``: PT yield and maturity the sale quote of
    an exit was measured against.
    """

    marks: dict[str, float] = field(default_factory=dict)
    no_buy: frozenset[str] = frozenset()
    exits: dict[str, float] = field(default_factory=dict)
    settled: frozenset[str] = frozenset()
    discounted: frozenset[str] = frozenset()
    closed: frozenset[str] = frozenset()
    waiting: frozenset[str] = frozenset()
    exit_yields: dict[str, tuple[float, int]] = field(default_factory=dict)

    @classmethod
    def read(cls, doc: Mapping[str, Any] | None, *, stopped: Mapping[str, Any], now_ms: int) -> IssuerPegs:
        """Pegs from ``issuer_prices.json``; without the file only the re-entry pause after a stop applies."""
        rows = {str(p): r for p, r in dict_or_empty((doc or {}).get("issuers")).items() if isinstance(r, dict)}
        # A portfolio may tick as of a fund tick a few minutes before the reading.
        age_ms = abs(now_ms - as_int((doc or {}).get("observed_ms")))
        fresh = age_ms <= READING_TTL_MS
        no_buy: set[str] = set()
        marks: dict[str, float] = {}
        exits: dict[str, float] = {}
        exit_yields: dict[str, tuple[float, int]] = {}
        settled: set[str] = set()
        for p, row in rows.items():
            if not fresh or now_ms - as_int(row.get("weak_ms")) < BUY_RESUME_MS:
                no_buy.add(p)
            if not fresh:
                continue
            mark = opt_finite_float(row.get("mark"))
            if mark is not None and mark > 0.0:
                marks[p] = min(1.0, mark)
            price = opt_finite_float(row.get("price"))
            if as_int(row.get("below_stop")) >= STOP_READINGS and price is not None:
                settled.add(p)
                sale = opt_finite_float(row.get("sale_quote"))
                if sale is not None and sale >= price * MIN_SALE_SHARE and age_ms <= STOP_TTL_MS:
                    exits[p] = sale
                    exit_yields[p] = as_float(row.get("net_apr_pct")), as_int(row.get("maturity_ms"))
        for p, at in stopped.items():
            if now_ms - max(as_int(at), as_int((rows.get(str(p)) or {}).get("weak_ms"))) < STOPPED_REENTRY_MS:
                no_buy.add(str(p))
        return cls(marks, frozenset(no_buy), exits, frozenset(settled), exit_yields=exit_yields)

    def due_stops(self, held: Iterable[str]) -> list[str]:
        return sorted(set(held) & set(self.exits))


def held_issuers(state: Mapping[str, Any]) -> list[str]:
    return [str(p) for p, f in dict_or_empty(state.get("yield_stack_held_mix")).items() if as_float(f) > 1e-9]


def with_issuer_pegs(state: Mapping[str, Any], t0_info: dict[str, Any], *, now_ms: int) -> dict[str, Any]:
    """``t0_info`` with ``yield_stack_pegs``, and without the offers of weak issuers the stack does not hold.

    A held issuer keeps its quotes: they price its lot, and an issuer that is not quoted is sold as gone. An issuer
    whose PT trades far below its usual price, or jumped in one snapshot alone (``portfolio.pt_series``), is weak too,
    whatever its stablecoin does.
    """
    stopped = dict_or_empty(state.get("yield_stack_stops"))
    doc = t0_info.get("yield_stack_issuer_prices")
    waiting = frozenset(t0_info.get("yield_stack_pt_waiting") or ())
    discounted = frozenset(t0_info.get("yield_stack_pt_discounted") or ()) | waiting
    if not doc and not stopped and not discounted:
        return t0_info
    pegs = IssuerPegs.read(doc, stopped=stopped, now_ms=now_ms)
    pegs = replace(pegs, no_buy=pegs.no_buy | discounted, discounted=discounted - pegs.no_buy, waiting=waiting)
    out = {**t0_info, "yield_stack_pegs": pegs}
    aprs = dict_or_empty(t0_info.get("yield_stack_protocol_aprs"))
    closed = (pegs.no_buy & set(aprs)) - set(held_issuers(state))
    if not closed:
        return out
    left = {p: apr for p, apr in aprs.items() if p not in closed}
    return {
        **out,
        "yield_stack_protocol_aprs": left,
        "yield_stack_protocol_count": len(left),
        "yield_stack_apr_pct": max((as_float(a) for a in left.values()), default=0.0),
        "yield_stack_healthy": bool(t0_info.get("yield_stack_healthy")) and bool(left),
        "yield_stack_instrument_quotes": {
            k: q
            for k, q in dict_or_empty(t0_info.get("yield_stack_instrument_quotes")).items()
            if not (isinstance(q, dict) and q.get("group") in closed)
        },
    }


def shares_after_transfer(
    fractions: Mapping[str, float], pegs: IssuerPegs, *, before_usd: float, after_usd: float
) -> dict[str, float]:
    """Shares of a stack after the fund moved money into it or out of it.

    In: a weak issuer and a closed lot keep their dollars, and the rest of their share waits in Tier-0. Out: the cash
    of the stack goes first, then every lot alike, and a lot whose price jump is not booked yet only after the others.
    """
    out = dict(fractions)
    if before_usd <= 0.0 or after_usd <= 0.0 or after_usd == before_usd:
        return out
    if after_usd > before_usd:
        for p in (pegs.no_buy | pegs.closed) & set(out):
            out[p] *= before_usd / after_usd
        return out
    waiting = pegs.waiting & set(out)
    short = 1.0 - after_usd / before_usd - max(0.0, 1.0 - sum(out.values()))
    if not waiting and short > 0.0 and sum(out.values()) >= 1.0 - 1e-9:
        return out  # nothing but lots, sold alike: their shares stay as they are
    for group in (set(out) - waiting, waiting):
        held = sum(out[p] for p in group)
        sold = min(max(0.0, short), held)
        for p in group if sold > 0.0 else ():
            out[p] *= 1.0 - sold / held
        short -= sold
    return {p: f * before_usd / after_usd for p, f in out.items() if f > 0.0}


def peg_factor(leverage: float, before: float, now: float) -> float:
    """Value of a lot after its stablecoin moved, as a multiple; a loop loses its leverage times the move."""
    if before <= 0.0 or not math.isfinite(now):
        return 1.0
    return max(0.0, 1.0 + leverage * (now / before - 1.0))
