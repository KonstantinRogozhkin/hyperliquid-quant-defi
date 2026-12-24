"""Live prices from the public market-data daemon, and the live overlay for ``/portfolios``.

The paper books are revalued once an hour by their own ticks, so between ticks the compare page
showed open P&L at the last tick's prices. The read-only market-data daemon
(``scripts/ops/run_hl_market_data_daemon.py``) keeps a public-WebSocket price snapshot on disk; this
module reads it and answers three questions:

* which coins the books hold right now (so the daemon subscribes to their order books),
* what the live price of a coin is, and whether it is live at all (fresh snapshot, connected feed,
  recent book update), and
* how open P&L and equity move from the last tick's marks to live prices
  (:func:`build_live_overlay`).

Only books whose positions carry a quantity and the mark they were last valued at get a live P&L:
the cross-sectional books (``xsec`` engine, valued as ``qty * (mark - last_mark)``, exactly what the
next tick books) and the Crisis-CTA sleeve. Carry, pairs and hedged event books keep their tick
values (``pnl_basis = "tick"``). Every fund portfolio (the Autopilot and each virtual ``pf_*``
portfolio of ``config/portfolios``) gets an estimate scaled from its own sleeve allocations, measured
from the sleeve equity it accepted on its last tick, plus the live move of the Crisis-CTA legs it holds.
A price that is not live is never used: the row keeps its tick values and is flagged.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import re
import time
from typing import Any

from hl_quant.common.io import dict_or_empty, read_json_safe
from hl_quant.common.num import opt_finite_float
from hl_quant.portfolio.compare_equity import marked_return
from hl_quant.domain.positions import PositionSnapshot, read_positions, snapshot_rows
from hl_quant.domain.strategy_registry import STRATEGY_REGISTRY, telemetry_sleeve_folders

LIVE_MARKS_DIRNAME = "hl_live_marks"
BUS_DIRNAME = "hl_market_data_bus"
SNAPSHOT_FILENAME = "snapshot.json"
# The daemon rewrites the full snapshot every 2.5 s while the feed moves; older than this means it
# stopped, lost the socket or the process is gone.
SNAPSHOT_MAX_AGE_MS = 15_000
# A subscribed coin's order book must have updated this recently for its mid to count as live.
COIN_MAX_AGE_MS = 20_000
# Upper bound on extra subscriptions the daemon takes for open positions (3 channels per coin).
MAX_POSITION_COINS = 80

# Books revalued as ``qty * (live - last mark)`` (the same formula their next tick books).
LIVE_PNL_ENGINES = frozenset({"xsec"})
LIVE_PNL_EXTRA_IDS = frozenset({"crisis_cta"})
# Engines whose positions name tradable perp coins worth subscribing to.
_POSITION_COIN_ENGINES = frozenset({"xsec", "carry", "pairs", "event", "listing", "cta"})
# Main-dex perp ("BTC", "kPEPE") or builder-dex perp ("xyz:NVDA"); spot ("@107", "PURR/USDC") and
# synthetic keys ("BTC:settlement_00") are not daemon subscriptions, nor are legs on other venues ("lighter:189").
_COIN_RE = re.compile(r"^(?!(?:lighter|variational|extended|paradex|dydx):)(?:[a-z0-9]{1,10}:)?[A-Za-z0-9]{1,20}$")


def is_perp_coin(value: object) -> bool:
    """True for a Hyperliquid perp coin name the public WS accepts as a subscription."""
    return isinstance(value, str) and bool(_COIN_RE.match(value))


def snapshot_candidates(data_root: Path) -> list[Path]:
    """Snapshot files to read, in order: the isolated live-marks store, then the shared bus store."""
    root = Path(data_root)
    return [root / LIVE_MARKS_DIRNAME / SNAPSHOT_FILENAME, root / BUS_DIRNAME / SNAPSHOT_FILENAME]


# --------------------------------------------------------------------------- coins held by the books


def _perp_coins(snap: PositionSnapshot) -> list[str]:
    """The position's instruments the daemon can subscribe to (spot and synthetic keys dropped)."""
    return [coin for coin in snap.coins if is_perp_coin(coin)]


def open_position_coins(data_root: Path, *, max_coins: int = MAX_POSITION_COINS) -> list[str]:
    """Perp coins in the paper books' open positions, largest total notional first.

    Read-only over the books' ``state.json`` files; any unreadable book is skipped.
    """
    from hl_quant.hl_strategy_updates import read_strategy_positions

    totals: dict[str, float] = {}
    ids: list[str] = []
    for spec in STRATEGY_REGISTRY:
        if spec.engine in _POSITION_COIN_ENGINES and spec.analytics_id and spec.mode == "paper":
            ids.append(spec.analytics_id)
    if "crisis_cta" not in ids:
        ids.append("crisis_cta")
    for pid in dict.fromkeys(ids):
        try:
            rows, _state, _ladder = read_strategy_positions(Path(data_root), pid)
            snapshots = snapshot_rows(pid, rows)
        except Exception:  # noqa: BLE001 - one broken book must not stop the daemon's refresh
            continue
        for snap in snapshots:
            notional = snap.notional_usd or 0.0
            if notional <= 0.0 and abs(snap.qty or 0.0) <= 0.0:
                continue
            for coin in _perp_coins(snap):
                totals[coin] = totals.get(coin, 0.0) + notional
    ranked = sorted(totals, key=lambda c: (-totals[c], c))
    return ranked[: max(0, int(max_coins))]


# --------------------------------------------------------------------------- reading live prices


@dataclass(frozen=True)
class LiveMarks:
    """Prices read from one daemon snapshot, with what is needed to judge if each one is live."""

    now_ms: int
    snapshot_ts_ms: int | None = None
    ws_connected: bool = False
    source: str | None = None
    book_mid: dict[str, tuple[float, int]] = field(default_factory=dict)
    mids: dict[str, float] = field(default_factory=dict)

    @property
    def snapshot_age_ms(self) -> int | None:
        return None if self.snapshot_ts_ms is None else max(0, self.now_ms - self.snapshot_ts_ms)

    @property
    def available(self) -> bool:
        """The snapshot is fresh and the daemon's socket is connected."""
        age = self.snapshot_age_ms
        return age is not None and age <= SNAPSHOT_MAX_AGE_MS and self.ws_connected

    def price(self, coin: str) -> tuple[float | None, bool]:
        """``(price, is_live)``; a price that is not live is returned as ``(None, False)``."""
        if not self.available:
            return None, False
        book = self.book_mid.get(coin)
        if book is not None and book[0] > 0.0 and (self.now_ms - book[1]) <= COIN_MAX_AGE_MS:
            return book[0], True
        mid = self.mids.get(coin)
        if mid is not None and mid > 0.0:
            # allMids carries every main-dex perp in one message; it is live while the socket is.
            return mid, True
        return None, False

    def status(self) -> dict[str, Any]:
        age = self.snapshot_age_ms
        if self.source is None:
            state = "missing"
        elif not self.ws_connected:
            state = "disconnected"
        elif age is None or age > SNAPSHOT_MAX_AGE_MS:
            state = "stale"
        else:
            state = "live"
        return {
            "state": state,
            "live": state == "live",
            "snapshot_age_s": None if age is None else round(age / 1000.0, 1),
            "max_age_s": SNAPSHOT_MAX_AGE_MS / 1000.0,
            "coins": len(set(self.book_mid) | set(self.mids)),
        }


def _parse_snapshot(raw: dict[str, Any], *, now_ms: int, source: str) -> LiveMarks:
    book_mid: dict[str, tuple[float, int]] = {}
    for coin, book in dict_or_empty(raw.get("books_by_coin")).items():
        if not isinstance(book, dict):
            continue
        bid = opt_finite_float(book.get("best_bid"))
        ask = opt_finite_float(book.get("best_ask"))
        mid = opt_finite_float(book.get("mid_px"))
        if (mid is None or mid <= 0.0) and bid and ask and bid > 0.0 and ask >= bid:
            mid = (bid + ask) / 2.0
        ts = opt_finite_float(book.get("ts_ms"))
        if mid is not None and mid > 0.0 and ts is not None:
            book_mid[str(coin)] = (float(mid), int(ts))
    mids: dict[str, float] = {}
    for coin, value in dict_or_empty(raw.get("oracle_by_coin")).items():
        px = opt_finite_float(value)
        if px is not None and px > 0.0:
            mids[str(coin)] = float(px)
    ts_ms = opt_finite_float(raw.get("ts_ms"))
    return LiveMarks(
        now_ms=now_ms,
        snapshot_ts_ms=None if ts_ms is None else int(ts_ms),
        ws_connected=bool(raw.get("ws_connected")),
        source=source,
        book_mid=book_mid,
        mids=mids,
    )


def load_live_marks(data_root: Path, *, now_ms: int | None = None) -> LiveMarks:
    """Read the freshest daemon snapshot under ``data_root`` (missing/corrupt -> nothing live)."""
    now = int(time.time() * 1000) if now_ms is None else int(now_ms)
    best: LiveMarks | None = None
    for path in snapshot_candidates(data_root):
        raw = read_json_safe(path)
        if not isinstance(raw, dict):
            continue
        marks = _parse_snapshot(raw, now_ms=now, source=path.parent.name)
        if marks.available:
            return marks
        if best is None or (marks.snapshot_ts_ms or 0) > (best.snapshot_ts_ms or 0):
            best = marks
    return best if best is not None else LiveMarks(now_ms=now)


# --------------------------------------------------------------------------- live overlay


def _round(value: float | None, digits: int = 2) -> float | None:
    return None if value is None else round(value, digits)


def _live_pnl_book(pid: str) -> bool:
    if pid in LIVE_PNL_EXTRA_IDS:
        return True
    spec = STRATEGY_REGISTRY.by_analytics_id(pid)
    return spec is not None and spec.engine in LIVE_PNL_ENGINES


def _position_delta(snap: PositionSnapshot, marks: LiveMarks) -> tuple[str | None, float | None, bool, float]:
    """``(coin, live_px, is_live, pnl_delta_usd)``: the move from the book's last mark to the live price."""
    coin = next(iter(_perp_coins(snap)), None)
    qty = snap.qty
    ref = snap.mark_px
    if coin is None or qty is None or abs(qty) <= 1e-12 or ref is None or ref <= 0.0:
        return coin, None, False, 0.0
    px, live = marks.price(coin)
    if not live or px is None:
        return coin, None, False, 0.0
    return coin, px, True, qty * (px - ref)


def _book_overlay(base: dict[str, Any], snapshots: list[PositionSnapshot], marks: LiveMarks) -> dict[str, Any]:
    from hl_quant.hl_portfolio_compare import compact_position

    positions: list[dict[str, Any]] = []
    delta = 0.0
    live_n = stale_n = 0
    for snap in snapshots:
        compact = compact_position(snap)
        _coin, px, live, d = _position_delta(snap, marks)
        if compact.get("notional_usd") is not None and abs(compact["notional_usd"] or 0.0) < 0.01:
            continue
        if live:
            live_n += 1
            delta += d
            base_pnl = compact.get("pnl_usd")
            positions.append(
                {
                    "label": compact["label"],
                    "mark_px": px,
                    # A row without its own P&L (the CTA sleeve) gets only the live price.
                    "pnl_usd": None if base_pnl is None else _round(base_pnl + d),
                    "live": True,
                }
            )
        else:
            stale_n += 1
            positions.append({"label": compact["label"], "mark_px": None, "pnl_usd": None, "live": False})
    basis = "tick" if live_n == 0 else ("live" if stale_n == 0 else "partial")
    return _apply_delta(base, delta if live_n else 0.0, basis=basis, live_n=live_n, stale_n=stale_n, positions=positions)


def _apply_delta(
    base: dict[str, Any],
    delta: float,
    *,
    basis: str,
    live_n: int,
    stale_n: int,
    positions: list[dict[str, Any]],
) -> dict[str, Any]:
    equity = opt_finite_float(base.get("equity_usd"))
    pnl = opt_finite_float(base.get("pnl_usd"))
    open_pnl = opt_finite_float(base.get("open_pnl_usd"))
    ret = opt_finite_float(base.get("return_pct"))
    net = opt_finite_float(base.get("net_equity_usd"))
    moved = basis != "tick"
    return {
        "pnl_basis": basis,
        "net_equity_usd": _round(net + delta) if moved and net is not None else _round(net),
        "delta_usd": _round(delta if moved else 0.0),
        "equity_usd": _round(equity + delta) if (moved and equity is not None) else _round(equity),
        "pnl_usd": _round(pnl + delta) if (moved and pnl is not None) else _round(pnl),
        "open_pnl_usd": _round(open_pnl + delta) if (moved and open_pnl is not None) else _round(open_pnl),
        "return_pct": _round(marked_return(equity, net, ret, delta if moved else 0.0), 4),
        "live_positions": live_n,
        "stale_positions": stale_n,
        "positions": positions,
    }


@dataclass(frozen=True)
class _BookNow:
    """One child book at live prices: its own last tick equity plus the move since that tick."""

    tick_ms: int
    equity: float
    live_delta: float
    live: bool
    # ``(coin, qty, last mark)`` of the positions without a live price.
    stale: tuple[tuple[str, float, float], ...] = ()


def _book_now(state: dict[str, Any] | None, snapshots: list[PositionSnapshot], marks: LiveMarks) -> _BookNow | None:
    equity = opt_finite_float((state or {}).get("equity_usd"))
    if equity is None or equity <= 0.0:
        return None
    delta = 0.0
    live_any = False
    stale: list[tuple[str, float, float]] = []
    for snap in snapshots:
        coin, _px, live, d = _position_delta(snap, marks)
        if live:
            delta += d
            live_any = True
        elif coin is not None and snap.qty and snap.mark_px:
            stale.append((coin, snap.qty, snap.mark_px))
    tick_ms = int(opt_finite_float((state or {}).get("last_tick_ms")) or 0)
    return _BookNow(tick_ms=tick_ms, equity=equity, live_delta=delta, live=live_any, stale=tuple(stale))


def _accepted_move(book: _BookNow, accepted: dict[str, Any]) -> float:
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


def _fund_delta(fund_state: dict[str, Any] | None, books: dict[str, _BookNow], marks: LiveMarks) -> tuple[float, int]:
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
        if not book.live and equity == base:
            continue
        total += alloc * (max(0.0, equity) / base - 1.0)
        used += 1
    cta_live = False
    for snap in read_positions("crisis_cta", fund_state):
        _coin, _px, live, d = _position_delta(snap, marks)
        if live:
            total += d
            cta_live = True
    return total, used + int(cta_live)


def _fund_books(data_root: Path, live_books: dict[str, _BookNow], marks: LiveMarks) -> dict[str, _BookNow]:
    """Every child book a fund can hold: the live-priced ones plus the last tick equity of the others."""
    from hl_quant.portfolio.shadow_sleeve_exposures import SHADOW_ORTHOGONAL_SLEEVE_FOLDERS

    books = dict(live_books)
    for name, folder in {**telemetry_sleeve_folders(), **SHADOW_ORTHOGONAL_SLEEVE_FOLDERS}.items():
        if name in books:
            continue
        spec = STRATEGY_REGISTRY.resolve(name)
        if spec is not None and spec.engine in LIVE_PNL_ENGINES:
            continue  # unreadable or not on the page: never mix its tick marks with the fund's own
        state = read_json_safe(data_root / folder / "state.json")
        book = _book_now(state if isinstance(state, dict) else None, [], marks)
        if book is not None:
            books[name] = book
    return books


def _fund_state_paths(data_root: Path, rows_by_id: dict[str, dict[str, Any]]) -> dict[str, Path]:
    """``state.json`` of every fund portfolio on the page: the Autopilot and each ``pf_*`` portfolio."""
    from hl_quant.common.portfolio_store import store_for_row_id

    out: dict[str, Path] = {}
    for pid in rows_by_id:
        store = store_for_row_id(data_root, pid)
        if store is not None:
            out[pid] = store.state
    return out


def build_live_overlay(
    data_root: Path, base_payload: dict[str, Any], *, marks: LiveMarks | None = None, now_ms: int | None = None
) -> dict[str, Any]:
    """Live values per portfolio id on top of ``/api/v1/portfolios`` (the cached tick payload)."""
    from hl_quant.hl_strategy_updates import read_strategy_positions

    marks = marks if marks is not None else load_live_marks(data_root, now_ms=now_ms)
    overlays: dict[str, dict[str, Any]] = {}
    live_books: dict[str, _BookNow] = {}
    rows_by_id = {
        str(p.get("id")): p for p in (base_payload.get("portfolios") or []) if isinstance(p, dict) and p.get("id")
    }
    funds = _fund_state_paths(Path(data_root), rows_by_id)
    for pid, base in rows_by_id.items():
        if pid in funds or not _live_pnl_book(pid):
            continue
        try:
            raw_rows, state, _ladder = read_strategy_positions(Path(data_root), pid)
            snapshots = snapshot_rows(pid, raw_rows)
        except Exception:  # noqa: BLE001 - an unreadable book keeps its tick values
            continue
        overlays[pid] = _book_overlay(base, snapshots, marks)
        book = _book_now(state, snapshots, marks)
        if book is not None and pid not in LIVE_PNL_EXTRA_IDS:
            live_books[pid] = book
    books = _fund_books(Path(data_root), live_books, marks) if funds and marks.available else {}
    for pid, state_path in funds.items():
        fund_state = read_json_safe(state_path)
        delta, used = _fund_delta(fund_state if isinstance(fund_state, dict) else None, books, marks)
        overlays[pid] = _apply_delta(
            rows_by_id[pid], delta, basis="estimate" if used else "tick", live_n=used, stale_n=0, positions=[]
        )
    return {
        "generated_at_ms": marks.now_ms,
        "marks": marks.status(),
        "portfolios": overlays,
    }


__all__ = [
    "COIN_MAX_AGE_MS",
    "LIVE_MARKS_DIRNAME",
    "MAX_POSITION_COINS",
    "SNAPSHOT_MAX_AGE_MS",
    "LiveMarks",
    "build_live_overlay",
    "is_perp_coin",
    "load_live_marks",
    "open_position_coins",
    "snapshot_candidates",
]
