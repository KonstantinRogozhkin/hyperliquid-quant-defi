"""What the fund may conclude from the files of a paper book: whether it is still the book the fund bought."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from hl_quant.common.num import as_float, as_int, opt_finite_float
from hl_quant.common.parquet import first_tick_ms


def book_start_ms(doc: Mapping[str, Any], ticks: Path) -> int:
    """Time of the book's first tick. A position opened before it means that only ``ticks.parquet`` is new."""
    first = first_tick_ms(ticks)
    rows = doc.get("positions")
    rows = list(rows.values()) if isinstance(rows, dict) else rows if isinstance(rows, list) else []
    opened = [ms for row in rows if isinstance(row, dict) and (ms := as_int(row.get("opened_ms"))) > 0]
    return min([first, *opened])


def started_again(
    book: Mapping[str, Any], base: float, *, fund_ms: int, costs_usd: object = None, idle_yield_usd: object = None
) -> bool:
    """True when ``base``, the equity the fund last accepted, belongs to a book that is gone.

    The book must be younger than the fund's last tick (``ledger_start_ms``). That alone is no proof: a lost
    ``ticks.parquet`` looks the same, and the loss of a working book must not pass for a new start. So its totals that
    only grow are compared with what they were on that tick (``costs_usd``, ``idle_yield_usd``): one that fell belongs
    to a new book, one that grew to the old one. A base equal to the starting capital is the book's own first tick.
    """
    if not 0 < fund_ms < as_int(book.get("ledger_start_ms")) or abs(base - as_float(book.get("starting_capital_usd"))) <= 0.01:
        return False
    totals = ((book.get("reported_costs_usd"), costs_usd), (book.get("cum_idle_yield_usd"), idle_yield_usd))
    moves = [a - b for now, then in totals if (a := opt_finite_float(now)) is not None and (b := opt_finite_float(then)) is not None]
    return min(moves, default=0.0) < -1e-6 or max(moves, default=0.0) <= 1e-6
