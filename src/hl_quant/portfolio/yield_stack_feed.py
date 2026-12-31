"""Held Yield Stack lots the current snapshot does not quote: which to keep, at what mark, and until when.

The scanner reads DefiLlama and Pendle. When one of them fails, or lists a pool one hour and not the next, a held
issuer looks as if it had left the market. ``portfolio.yield_stack_mix`` sells an issuer that is gone, so what is
only unquoted for now has to be told apart before the tick prices anything.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import asdict, replace
import math
from typing import Any

from hl_quant.common.io import dict_or_empty
from hl_quant.common.num import as_float, as_int
from hl_quant.portfolio.issuer_peg import IssuerPegs
from hl_quant.portfolio.yield_stack_mix import (
    MS_PER_DAY,
    PT_SERIES_TOLERANCE_MS,
    InstrumentQuote,
    PtMark,
    runs_off,
    series_mark,
)

# A held issuer is sold as gone only after this many different snapshots in a row without it.
MISSING_CONFIRM_SNAPSHOTS = 3


def pt_marks(rows: Iterable[Any]) -> list[PtMark]:
    """Read the scanner's ``pendle_pt_marks`` (every live series of the allowlisted PTs) as marks."""
    out: list[PtMark] = []
    for r in rows:
        if not isinstance(r, Mapping):
            continue
        apr, maturity = as_float(r.get("net_apr_pct"), math.nan), as_int(r.get("maturity_ms"))
        if r.get("symbol") and math.isfinite(apr) and maturity > 0:
            name = f"Pendle {r['symbol']} ({r.get('chain') or 'Ethereum'})"
            out.append(PtMark(name, apr, maturity, pt=str(r.get("pt") or "")))
    return out


def carry_unquoted_lots(
    held_fractions: Mapping[str, float],
    held_lots: Mapping[str, Mapping[str, Any]],
    protocol_aprs: Mapping[str, float],
    *,
    pt_feed_ok: bool,
    unconfirmed: Iterable[str] = (),
    marks: Iterable[PtMark] = (),
    closed: Iterable[str] = (),
    quotes_ms: int = 0,
    now_ms: int = 0,
    runoff_days: float = 15.0,
) -> tuple[dict[str, InstrumentQuote], dict[str, dict[str, Any]]]:
    """Held lots without a quote that must be kept at their last mark: ``(issuer -> quote, updated lots)``.

    A PT lot is kept for as long as the Pendle feed is down: no answer is not a missing issuer. So is one whose price
    jumped in this snapshot alone (``unconfirmed``, from ``portfolio.pt_series``). Any other lot is kept until
    ``MISSING_CONFIRM_SNAPSHOTS`` different snapshots (``quotes_ms``) in a row leave its issuer out.
    ``closed`` issuers have a rate that is not open to new money, zero or negative too: they are quoted, not missing.
    """
    marks, jumped = list(marks), set(unconfirmed)
    quoted = {*protocol_aprs, *closed}
    carried: dict[str, InstrumentQuote] = {}
    lots = {str(p): dict(lot) for p, lot in held_lots.items() if isinstance(lot, Mapping)}
    for p, lot in lots.items():
        if float(held_fractions.get(p) or 0.0) <= 1e-9:
            continue
        feed_down = bool(lot.get("fixed")) and (not pt_feed_ok or p in jumped)
        if not feed_down:
            if p in quoted or series_mark(marks, lot) is not None or runs_off(lot, now_ms, runoff_days):
                lot.pop("missing_snapshots", None)
                lot.pop("missing_quotes_ms", None)
                continue
            if not quotes_ms or quotes_ms != lot.get("missing_quotes_ms"):
                lot["missing_snapshots"] = int(lot.get("missing_snapshots") or 0) + 1
                lot["missing_quotes_ms"] = quotes_ms
            if lot["missing_snapshots"] >= MISSING_CONFIRM_SNAPSHOTS:
                continue
        elif runs_off(lot, now_ms, runoff_days):
            continue
        maturity = lot.get("maturity_ms")
        carried[p] = InstrumentQuote(
            instrument_id=str(lot.get("instrument") or ""),
            group=p,
            apr_pct=float(lot.get("mark_apr_pct") or 0.0),
            fixed=bool(lot.get("fixed")),
            chain=str(lot.get("chain") or ""),
            days_to_maturity=(int(maturity) - now_ms) / MS_PER_DAY if maturity else None,
            borrow_apr_pct=lot.get("borrow_apr_pct"),
        )
    return carried, lots


def held_pt_marks(t0_info: dict[str, Any]) -> list[PtMark]:
    """Live marks of the Pendle PT series, bought or not (``pendle_pt_marks`` of the Yield Stack snapshot)."""
    return [PtMark(**m) for m in t0_info.get("yield_stack_pt_marks") or [] if isinstance(m, dict)]


def carry_unquoted_held_lots(state: dict[str, Any], t0_info: dict[str, Any], *, now_ms: int) -> dict[str, Any]:
    """``t0_info`` with the held lots that are unquoted for now put back at their last mark.

    Without this a Pendle outage or one incomplete snapshot looks like issuers leaving the market: the stack
    sells them at 25 bps, and the fund cuts the stack's target weight. The lots' missing-snapshot counters are
    kept in ``state``.
    """
    held = dict_or_empty(state.get("yield_stack_held_mix"))
    lots = dict_or_empty(state.get("yield_stack_held_lots"))
    if not held or not lots:
        return t0_info
    aprs = dict_or_empty(t0_info.get("yield_stack_protocol_aprs"))
    quotes = dict_or_empty(t0_info.get("yield_stack_instrument_quotes")).values()
    carried, state["yield_stack_held_lots"] = carry_unquoted_lots(
        held,
        lots,
        aprs,
        pt_feed_ok=t0_info.get("yield_stack_pt_feed_ok") is not False,
        unconfirmed=t0_info.get("yield_stack_pt_unconfirmed") or (),
        marks=held_pt_marks(t0_info),
        closed={str(q.get("group")) for q in quotes if isinstance(q, dict) and q.get("tradable") is False},
        quotes_ms=as_int(t0_info.get("yield_stack_quotes_ms")),
        now_ms=now_ms,
    )
    if not carried:
        return t0_info
    new_aprs = {**aprs, **{p: max(q.apr_pct, as_float(aprs.get(p))) for p, q in carried.items()}}
    return {
        **t0_info,
        "yield_stack_protocol_aprs": new_aprs,
        "yield_stack_protocol_count": len(new_aprs),
        "yield_stack_apr_pct": max(as_float(t0_info.get("yield_stack_apr_pct")), *(q.apr_pct for q in carried.values())),
        "yield_stack_instrument_quotes": {
            **dict_or_empty(t0_info.get("yield_stack_instrument_quotes")),
            **{q.instrument_id: asdict(q) for q in carried.values() if q.instrument_id},
        },
        # An empty snapshot reads as an unhealthy stack; any other reason (the peg) stands.
        "yield_stack_healthy": bool(t0_info.get("yield_stack_healthy")) or not aprs,
        "yield_stack_unquoted": sorted(carried),
    }


def _takes_new_money(p: str, lot: Mapping[str, Any], quotes: Iterable[Mapping[str, Any]], *, offered: bool, now_ms: int) -> bool:
    """Whether the scan offers the very instrument, and for a PT the very series, that the lot of issuer ``p`` holds."""
    rows = [q for q in quotes if q.get("group") == p]
    if not rows or not lot.get("instrument"):
        return offered
    maturity = as_int(lot.get("maturity_ms"))

    def same_series(q: Mapping[str, Any]) -> bool:
        days = q.get("days_to_maturity")
        return not maturity or days is None or abs(now_ms + days * MS_PER_DAY - maturity) <= PT_SERIES_TOLERANCE_MS

    return any(q.get("tradable") and q.get("instrument_id") == lot.get("instrument") and same_series(q) for q in rows)


def with_held_lots(
    state: Mapping[str, Any], t0_info: dict[str, Any], *, now_ms: int, runoff_days: float = 15.0
) -> dict[str, Any]:
    """``t0_info`` with what the held lots that need not be sold weigh in the fund (``yield_stack_held_weights``).

    An entry filter decides what may be bought, not what happens to a lot. Two PTs that came within 14 days of maturity
    in one hour took their issuers out of the stack's cap, and the fund sold 15% of its NAV for good. A lot counts while
    it has a live quote or runs to its maturity, the same lots ``resolve_held_mix`` holds; one whose coin broke does not.
    Lots closed to new money are named in the pegs (``IssuerPegs.closed``), so that a larger stack leaves them alone.
    A stack with offers that still reads as unhealthy is under a peg alert: it is left as before.
    """
    stack_usd = as_float(dict_or_empty(state.get("sleeve_allocations_usd")).get("hyperevm_yield_stack"))
    nav = as_float(state.get("gross_equity_usd"))
    held, lots = dict_or_empty(state.get("yield_stack_held_mix")), dict_or_empty(state.get("yield_stack_held_lots"))
    aprs = dict_or_empty(t0_info.get("yield_stack_protocol_aprs"))
    peg_alert = bool(aprs) and not t0_info.get("yield_stack_healthy")
    if stack_usd <= 0.0 or nav <= 0.0 or not held or not lots or peg_alert:
        return t0_info
    quotes = [q for q in dict_or_empty(t0_info.get("yield_stack_instrument_quotes")).values() if isinstance(q, dict)]
    quoted = {*aprs, *(str(q.get("group")) for q in quotes)}
    marks = held_pt_marks(t0_info)
    pegs = t0_info.get("yield_stack_pegs") or IssuerPegs()
    weights: dict[str, float] = {}
    closed: set[str] = set()
    for p, share in held.items():
        lot = dict_or_empty(lots.get(p))
        maturity = as_int(lot.get("maturity_ms"))
        if as_float(share) <= 1e-9 or p in pegs.exits or 0 < maturity <= now_ms:
            continue
        if p in quoted or runs_off(lot, now_ms, runoff_days) or series_mark(marks, lot) is not None:
            weights[p] = as_float(share) * stack_usd / nav
            if not _takes_new_money(p, lot, quotes, offered=p in aprs, now_ms=now_ms):
                closed.add(p)
    out = {**t0_info, "yield_stack_held_weights": weights}
    return {**out, "yield_stack_pegs": replace(pegs, closed=frozenset(closed))} if closed else out
