"""Trades of a forward-paper book: a symbol is traded only at a quote of the current tick.

A held symbol without a quote used to be closed at its last known price, which hid the loss of the outage. It now stays
in the book and its trade waits for the quote. A symbol without a quote for ``QUOTE_GONE_MS`` is treated as delisted
and settled at the last price, so that a dead position does not count as exposure forever.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

QUOTE_GONE_MS = 72 * 3_600_000


@dataclass(frozen=True, slots=True)
class BookTrades:
    positions: dict[str, float]
    turnover_usd: float
    # Held symbols whose trade waits for a quote: ``{symbol: {"weight": target, "since_ms": first missed tick}}``.
    deferred: dict[str, dict[str, Any]]


def trade_to_targets(
    positions: Mapping[str, float],
    targets: Mapping[str, float],
    symbols: Iterable[str],
    *,
    nav_usd: float,
    quotes: Mapping[str, float],
    last_marks: Mapping[str, float],
    deferred: Mapping[str, Mapping[str, Any]],
    now_ms: int,
) -> BookTrades:
    """Move ``symbols`` of the book to their target weights of ``nav_usd``; the other positions stay as they are."""
    book = dict(positions)
    waiting: dict[str, dict[str, Any]] = {}
    turnover_usd = 0.0
    for sym in sorted(set(symbols)):
        weight = float(targets.get(sym, 0.0))
        px = float(quotes.get(sym) or 0.0)
        if px <= 0.0:
            if sym not in book:
                continue  # nothing to hold, and no price to enter at
            since_ms = int((deferred.get(sym) or {}).get("since_ms") or now_ms)
            px = float(last_marks.get(sym) or 0.0)
            if px <= 0.0 or now_ms - since_ms < QUOTE_GONE_MS:
                waiting[sym] = {"weight": weight, "since_ms": since_ms}
                continue
            weight = 0.0
        new_qty = nav_usd * weight / px
        turnover_usd += abs(new_qty - book.pop(sym, 0.0)) * px
        if abs(new_qty * px) > 1e-3:
            book[sym] = round(new_qty, 8)
    return BookTrades(book, turnover_usd, waiting)


def finish_deferred(
    positions: Mapping[str, float],
    deferred: Mapping[str, Mapping[str, Any]],
    *,
    nav_usd: float,
    quotes: Mapping[str, float],
    last_marks: Mapping[str, float],
    now_ms: int,
) -> BookTrades:
    """Between rebalances: trade the waiting symbols that are quoted again."""
    held = {s: d for s, d in deferred.items() if s in positions}
    targets = {s: float(d.get("weight") or 0.0) for s, d in held.items()}
    return trade_to_targets(
        positions, targets, held, nav_usd=nav_usd, quotes=quotes, last_marks=last_marks, deferred=held, now_ms=now_ms
    )


def has_open_book(positions: Mapping[str, float], deferred: Mapping[str, Mapping[str, Any]]) -> bool:
    """Whether the book holds more than positions that only wait for a quote to be closed."""
    return any(float((deferred.get(s) or {"weight": 1.0}).get("weight") or 0.0) != 0.0 for s in positions)
