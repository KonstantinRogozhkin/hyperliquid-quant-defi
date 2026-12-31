"""Fund NAV at live prices between the fund's hourly ticks (used by ``hl_quant.hl_live_marks``)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import TYPE_CHECKING, Any

from hl_quant.common.io import dict_or_empty, read_json_safe
from hl_quant.common.num import opt_finite_float
from hl_quant.domain.positions import PositionSnapshot, read_positions
from hl_quant.domain.strategy_registry import STRATEGY_REGISTRY, telemetry_sleeve_folders
from hl_quant.portfolio.compare_equity import marked_return
from hl_quant.portfolio.shadow_sleeve_exposures import SHADOW_ORTHOGONAL_SLEEVE_FOLDERS

if TYPE_CHECKING:
    from hl_quant.hl_live_marks import LiveMarks

# Main-dex perp ("BTC", "kPEPE") or builder-dex perp ("xyz:NVDA"); spot ("@107", "PURR/USDC") and
# synthetic keys ("BTC:settlement_00") are not daemon subscriptions, nor are legs on other venues ("lighter:189").
_COIN_RE = re.compile(r"^(?!(?:lighter|variational|extended|paradex|dydx):)(?:[a-z0-9]{1,10}:)?[A-Za-z0-9]{1,20}$")


def is_perp_coin(value: object) -> bool:
    """True for a Hyperliquid perp coin name the public WS accepts as a subscription."""
    return isinstance(value, str) and bool(_COIN_RE.match(value))


def perp_coins(snap: PositionSnapshot) -> list[str]:
    """The position's instruments the daemon can subscribe to (spot and synthetic keys dropped)."""
    return [coin for coin in snap.coins if is_perp_coin(coin)]


def position_delta(snap: PositionSnapshot, marks: LiveMarks) -> tuple[str | None, float | None, bool, float]:
    """``(coin, live_px, is_live, pnl_delta_usd)``: the move from the book's last mark to the live price."""
    coin = next(iter(perp_coins(snap)), None)
    qty = snap.qty
    ref = snap.mark_px
    if coin is None or qty is None or abs(qty) <= 1e-12 or ref is None or ref <= 0.0:
        return coin, None, False, 0.0
    px, live = marks.price(coin)
    if not live or px is None:
        return coin, None, False, 0.0
    return coin, px, True, qty * (px - ref)


@dataclass(frozen=True)
class BookNow:
    """One child book at live prices: its own last tick equity plus the move since that tick."""

    tick_ms: int
    equity: float
    live_delta: float
    live: bool
    # ``(coin, qty, last mark)`` of the positions without a live price.
    stale: tuple[tuple[str, float, float], ...] = ()


def book_now(state: dict[str, Any] | None, snapshots: list[PositionSnapshot], marks: LiveMarks) -> BookNow | None:
    equity = opt_finite_float((state or {}).get("equity_usd"))
    if equity is None or equity <= 0.0:
        return None
    delta = 0.0
    live_any = False
    stale: list[tuple[str, float, float]] = []
    for snap in snapshots:
        coin, _px, live, d = position_delta(snap, marks)
        if live:
            delta += d
            live_any = True
        elif coin is not None and snap.qty and snap.mark_px:
            stale.append((coin, snap.qty, snap.mark_px))
    tick_ms = int(opt_finite_float((state or {}).get("last_tick_ms")) or 0)
    return BookNow(tick_ms=tick_ms, equity=equity, live_delta=delta, live=live_any, stale=tuple(stale))


def _accepted_move(book: BookNow, accepted: dict[str, Any]) -> float:
    """Move the fund already booked for the legs without a live price, from its own accepted marks.

    The fund values an XS book at fresh prices on its own tick (``xs_valuation_marks``), so its baseline
    can be ahead of the book's last mark. Without this a leg that lost its feed would undo that move.
    """
    total = 0.0
    for coin, qty, ref in book.stale:
        mark = dict_or_empty(accepted.get(coin))
        identity = mark.get("identity")
        price = opt_finite_float(mark.get("price"))
        if price and isinstance(identity, list) and len(identity) == 4 and identity[0] == book.tick_ms and identity[2] == ref:
            total += qty * (price - ref)
    return total


def fund_delta(fund_state: dict[str, Any] | None, books: dict[str, BookNow], marks: LiveMarks) -> tuple[float, int]:
    """One fund's move since its own tick: every sleeve against the equity the fund last accepted for it.

    The fund books a sleeve as ``allocation * (equity now / last_sleeve_equities - 1)`` (the minute risk
    watch and its next tick use the same baseline). The book's own last mark is not that baseline: the
    book ticks at another minute of the hour, so a move from its mark loses what happened between the
    fund tick and the book tick. The same applies to books without live prices that ticked since, and to
    the portable-alpha overlay. The Crisis-CTA legs are the fund's own quantities (``cta_state`` in its
    ``state.json``), so they are revalued unscaled per fund.
    """
    if not marks.available:
        return 0.0, 0
    state = fund_state or {}
    allocs = dict_or_empty(state.get("sleeve_allocations_usd"))
    overlay = dict_or_empty(state.get("portable_alpha_overlay_usd"))
    baselines = dict_or_empty(state.get("last_sleeve_equities"))
    accepted = dict_or_empty(state.get("xs_valuation_marks"))
    total = 0.0
    used = 0
    for sleeve in dict.fromkeys([*allocs, *overlay]):
        alloc = max(0.0, opt_finite_float(allocs.get(sleeve)) or 0.0) + max(0.0, opt_finite_float(overlay.get(sleeve)) or 0.0)
        if alloc <= 0.0:
            continue
        spec = STRATEGY_REGISTRY.resolve(str(sleeve))
        name = spec.id if spec is not None else str(sleeve)
        if name == "crisis_cta":
            continue  # its positions are the fund's own quantities, added unscaled below
        book = books.get(name)
        if book is None:
            continue
        base = opt_finite_float(baselines.get(sleeve))
        if base is None or base <= 0.0:
            base = book.equity
        equity = book.equity + book.live_delta + _accepted_move(book, dict_or_empty(accepted.get(sleeve)))
        if not book.live and abs(equity - base) < 0.01:
            continue
        total += alloc * (max(0.0, equity) / base - 1.0)
        used += 1
    cta_live = False
    for snap in read_positions("crisis_cta", fund_state):
        _coin, _px, live, d = position_delta(snap, marks)
        if live:
            total += d
            cta_live = True
    return total, used + int(cta_live)


def row_at_state(row: dict[str, Any], state: dict[str, Any] | None) -> dict[str, Any]:
    """The page row moved onto the equity of ``state``, the file its positions and marks are read from.

    The page payload is cached and can be one tick older. The live move is counted from the marks of the new
    tick, so on the old equity the result of that tick would be missing until the page is rebuilt.
    """
    doc = state or {}
    equity, net = opt_finite_float(row.get("equity_usd")), opt_finite_float(row.get("net_equity_usd"))
    booked = equity if net is None else net
    current = opt_finite_float(doc.get("equity_usd" if net is None else "net_equity_usd"))
    if booked is None or current is None or abs(current - booked) < 0.01:
        return row
    move = current - booked
    pnl = opt_finite_float(row.get("pnl_usd"))
    return {
        **row,
        "equity_usd": None if equity is None else equity + move,
        "net_equity_usd": None if net is None else current,
        "pnl_usd": None if pnl is None else pnl + move,
        "return_pct": marked_return(equity, net, opt_finite_float(row.get("return_pct")), move),
    }


def fund_books(
    data_root: Path, live_books: dict[str, BookNow], marks: LiveMarks, *, live_engines: frozenset[str]
) -> dict[str, BookNow]:
    """Every child book a fund can hold: the live-priced ones plus the last tick equity of the others."""
    books = dict(live_books)
    for name, folder in {**telemetry_sleeve_folders(), **SHADOW_ORTHOGONAL_SLEEVE_FOLDERS}.items():
        if name in books:
            continue
        spec = STRATEGY_REGISTRY.resolve(name)
        if spec is not None and spec.engine in live_engines:
            continue  # unreadable or not on the page: never mix its tick marks with the fund's own
        state = read_json_safe(data_root / folder / "state.json")
        book = book_now(state if isinstance(state, dict) else None, [], marks)
        if book is not None:
            books[name] = book
    return books


def portfolio_books(root: Path, row_id: str, books: dict[str, BookNow], marks: LiveMarks) -> dict[str, BookNow]:
    """Read a V6 arm's actual child books. Never reprice it from another strategy's NAV."""
    from hl_quant.common.v6_books import BASIS, BOOKS

    overrides = BOOKS.get(row_id.removeprefix("pf_"))
    if not overrides or not marks.available:
        return books
    own = dict(books)
    for name, folder in overrides.items():
        own.pop(name, None)
        doc = read_json_safe(root / folder / "state.json")
        if isinstance(doc, dict):
            book = book_now(doc, [] if name == BASIS else read_positions(name, doc), marks)
            if book is not None:
                own[name] = book
    return own


def fund_state_paths(data_root: Path, rows_by_id: dict[str, dict[str, Any]]) -> dict[str, Path]:
    """``state.json`` of every fund portfolio on the page: the Autopilot and each ``pf_*`` portfolio."""
    from hl_quant.common.portfolio_store import store_for_row_id

    out: dict[str, Path] = {}
    for pid in rows_by_id:
        store = store_for_row_id(data_root, pid)
        if store is not None:
            out[pid] = store.state
    return out


__all__ = [
    "BookNow",
    "book_now",
    "fund_books",
    "fund_delta",
    "fund_state_paths",
    "is_perp_coin",
    "perp_coins",
    "position_delta",
    "row_at_state",
]
