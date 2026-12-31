"""Lighter shapes of the ``/api/v1/overview`` document, chosen with ``?view=``.

The document without ``view`` is the public contract and never changes shape. ``view=desk`` is what the Live
Desk SPA polls: the same document without the branches that no screen reads. Paths are only ever removed, so
everything the view keeps is equal to the full document; ``frontend/src/__tests__/overviewDeskView.test.ts`` fails
when the frontend starts to read a removed name (it parses the two tables below, so keep them plain literals).
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any, Literal

OverviewView = Literal["desk"]

# Dotted paths. ``mm_session`` is the same document as ``mm_paper_queue`` whenever no live session runs.
DESK_OMITTED_PATHS: tuple[str, ...] = (
    "mm_session",
    "mm_paper_queue.summaries",
    "mm_quotes",
    "cross_dex_top",
    "hlp_hedge",
    "portfolio_netting",
    "fund_portfolios",
    "autopilot.xs_valuation_marks",
    "autopilot.open_leg_pnl",
    "autopilot.cta_state.return_history",
    "frontier_history.tick_timestamps_ms",
    "hip3.top_tradfi_markets",
    "hyperevm.spot_perp_basis",
    "hyperevm.extreme_funding",
    "hyperevm.stable_peg_arb",
    "hyperevm.lst_depeg_arb",
)
# Logs and signal inputs of a paper book, removed from every book (``overview_payload.PAPER_BOOK_FILES``).
DESK_OMITTED_BOOK_KEYS: frozenset[str] = frozenset(
    {
        "recent_gate_rejections",
        "recent_gate_passes",
        "last_signal_meta",
        "closed_trade_returns_bps",
        "oi_history_by_coin",
        "known_coins",
    }
)


def _without_path(doc: dict[str, Any], path: list[str]) -> dict[str, Any]:
    """``doc`` without the value at ``path``; only the dicts on the path are copied."""
    head, rest = path[0], path[1:]
    if head not in doc:
        return doc
    if not rest:
        return {k: v for k, v in doc.items() if k != head}
    child = doc[head]
    if not isinstance(child, dict):
        return doc
    return {**doc, head: _without_path(child, rest)}


def desk_view(doc: dict[str, Any], books: Iterable[str]) -> dict[str, Any]:
    """The overview document as the Live Desk needs it; ``doc`` itself is left untouched."""
    out = doc
    for path in DESK_OMITTED_PATHS:
        out = _without_path(out, path.split("."))
    out = dict(out)
    for book in books:
        state = out.get(book)
        if isinstance(state, dict):
            out[book] = {k: v for k, v in state.items() if k not in DESK_OMITTED_BOOK_KEYS}
    return out


__all__ = ["DESK_OMITTED_BOOK_KEYS", "DESK_OMITTED_PATHS", "OverviewView", "desk_view"]
