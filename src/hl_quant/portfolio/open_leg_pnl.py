"""What a fund earned on the positions its books hold now (``state["open_leg_pnl"]``).

A book reports a leg's P&L since the book opened it, while the fund buys and sells shares of the book all the
time. That P&L times today's share is therefore not the fund's result: it includes months the fund did not own.
Each fund tick books, per open leg, the leg's P&L of the interval times the share of the book the fund held during
it. A sleeve the fund left entirely starts from zero when it is bought again.

A fund without this ledger (the first tick after the upgrade or after a rollback) rebuilds it once from the books'
hourly leg snapshots and its own rebalance journal. A leg those do not reach back to stays ``None``: unknown.
"""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Mapping
from functools import partial
import json
import logging
from pathlib import Path
from typing import Any, NamedTuple


from hl_quant.common.frames import string_records
from hl_quant.common.io import dict_or_empty, read_json_safe
from hl_quant.common.num import as_float, as_int
from hl_quant.common.parquet import first_tick_ms, read_parquet_cached
from hl_quant.domain.positions import position_rows, position_schema, to_snapshot
from hl_quant.domain.strategy_registry import PAPER_SLEEVE_ENGINES, STRATEGY_REGISTRY
from hl_quant.log_safety import safe_exc_summary
from hl_quant.portfolio.yield_lot_pnl import STACK_KEY, accrue_lot_pnl, retry_unknown, seed_lot_pnl
from hl_quant.portfolio.yield_stack_mix import YieldStackMix, YieldStackSwitchPolicy

__all__ = [
    "IDLE_LEG",
    "LEDGER_KEY",
    "LegPnl",
    "accrue_open_leg_pnl",
    "book_legs",
    "book_open_leg_pnl",
    "fund_leg_pnl",
    "fund_lot_pnl",
    "is_resting_order",
]

logger = logging.getLogger(__name__)

LEDGER_KEY = "open_leg_pnl"
# The book's free cash in Tier-0: one lot, held as long as the fund holds the sleeve.
IDLE_LEG = "idle_cash"
_HOUR_MS = 3_600_000
# Books snapshot their legs hourly; a wider hole means the start of the leg is lost.
_MAX_GAP_MS = 2 * _HOUR_MS


class LegPnl(NamedTuple):
    """Cumulative P&L of one leg: ``net = funding + price - cost``."""

    net: float = 0.0
    funding: float = 0.0
    cost: float = 0.0

    def plus(self, now: LegPnl, before: LegPnl, share: float) -> LegPnl:
        """This P&L after an interval in which the book's leg went from ``before`` to ``now``."""
        return LegPnl(*(a + share * (b - c) for a, b, c in zip(self, now, before, strict=True)))


def is_resting_order(row: Mapping[str, Any]) -> bool:
    """True for a Micro-Alpha ALO order that has not been filled: a quote, not a position."""
    return str(row.get("status") or "") == "resting_alo"


def book_legs(sleeve: str, book: Mapping[str, Any] | None, marks: Mapping[str, Any] | None = None) -> dict[str, tuple[int, LegPnl]]:
    """``leg key -> (opened_ms, cumulative P&L)`` of a book's open legs, partial closes included.

    ``marks`` are the prices the fund valued this XS book at (``xs_valuation_marks``), newer than the book's own.
    """
    schema = position_schema(sleeve)
    out: dict[str, tuple[int, LegPnl]] = {}
    for raw in position_rows(sleeve, book):
        if not isinstance(raw, Mapping) or is_resting_order(raw):
            continue
        snap = to_snapshot(schema, raw)
        if snap is None or snap.pnl_usd is None:
            continue
        cost = abs(as_float(raw.get("cum_cost_usd"), as_float(raw.get("entry_cost_usd"), as_float(raw.get("entry_fee_usd")))))
        part_cost = abs(as_float(raw.get("partial_realized_cost_usd"), as_float(raw.get("partial_realized_fees_usd"))))
        if raw.get("partial_realized_pnl_usd") is not None:
            part_net = as_float(raw.get("partial_realized_pnl_usd"))
        else:
            part_net = as_float(raw.get("partial_realized_gross_pnl_usd")) - part_cost
        net = snap.pnl_usd + part_net
        mark = dict_or_empty((marks or {}).get(snap.label))
        last, qty = as_float(raw.get("last_mark_px")), as_float(raw.get("qty"))
        if mark and mark.get("identity") == [as_int((book or {}).get("last_tick_ms")), as_int(raw.get("opened_ms")), last, qty]:
            net += qty * (as_float(mark.get("price"), last) - last)
        funding = (
            as_float(raw.get("cum_funding_usd"))
            + as_float(raw.get("cum_collateral_yield_usd"))
            + as_float(raw.get("partial_realized_funding_usd"))
        )
        opened_ms = snap.opened_ms or as_int(raw.get("settlement_hour_ms"))
        out[str(raw.get("key") or snap.label)] = (opened_ms, LegPnl(net, funding, cost + part_cost))
    return out


def _state_file(sleeve: str) -> str | None:
    spec = STRATEGY_REGISTRY.find(sleeve)
    return spec.state_file if spec is not None and spec.engine in PAPER_SLEEVE_ENGINES else None


class _History:
    """The share of each book the fund held in the past, from its own journals (used once, to seed the ledger)."""

    def __init__(self, fund_dir: Path, data_root: Path, now_ms: int, capital: Mapping[str, float]) -> None:
        self.data_root = data_root
        self.now_ms = now_ms
        # ``(since_ms, NAV, weights)``: what the fund held from each moment on, for as long as it is known.
        self.held: list[tuple[int, float, dict[str, Any]]] = []
        ticks = read_parquet_cached(fund_dir / "ticks.parquet")
        if ticks is None or ticks.empty or not {"tick_ms", "equity_usd"} <= set(ticks.columns):
            return
        nav0 = as_float(ticks.sort_values("tick_ms")["equity_usd"].iloc[0])
        start = as_int(ticks["tick_ms"].min())
        trades = read_parquet_cached(fund_dir / "rebalances.parquet")
        if trades is not None and len(trades) and "tick_ms" not in trades.columns:
            return  # A journal without a clock tells nothing about when the fund held what.
        rows = [] if trades is None else sorted(string_records(trades), key=lambda r: as_int(r["tick_ms"]))
        if not rows:
            total = sum(capital.values())
            self.held = [(start, nav0, {k: v / total for k, v in capital.items()} if total > 0.0 else {})]
            return
        before = self._weights(rows[0], "before_weights_json")
        if before is not None:
            self.held.append((start, nav0, before))
        for row in rows:
            if as_int(row["tick_ms"]) >= now_ms:
                break  # The trade of this very tick: the interval before it is what is being booked.
            after = self._weights(row, "after_weights_json")
            if after is None:
                self.held = []  # An old row without weights: the holdings are known only after it.
            else:
                self.held.append((as_int(row.get("tick_ms")), as_float(row.get("gross_equity_usd"), nav0), after))

    @staticmethod
    def _weights(row: Mapping[str, Any], key: str) -> dict[str, Any] | None:
        raw = row.get(key)
        doc = json.loads(raw) if isinstance(raw, str) else None
        return doc if isinstance(doc, dict) and doc else None

    def seed(self, sleeve: str, book: Mapping[str, Any], legs: Mapping[str, tuple[int, LegPnl]]) -> dict[str, LegPnl | None]:
        """The fund's P&L up to now on each of ``legs`` (and on the idle cash) since it last entered the sleeve."""
        if self.held and as_float(self.held[-1][2].get(sleeve)) <= 0.0:
            return {}  # Bought on this very tick: nothing earned yet.
        path = _state_file(sleeve)
        ticks = read_parquet_cached((self.data_root / str(path)).with_name("ticks.parquet")) if path else None
        clock = next((c for c in ("tick_ms", "ts_ms") if ticks is not None and c in ticks.columns), None)
        run: list[tuple[int, float]] = []
        for since, nav, weights in reversed(self.held):
            weight = as_float(weights.get(sleeve))
            if weight <= 0.0:
                break
            run.append((since, nav * weight))
        if ticks is None or ticks.empty or clock is None or not run:
            return {**dict.fromkeys(legs), IDLE_LEG: None}
        run.reverse()
        ticks = ticks.sort_values(clock)
        times = [as_int(v) for v in ticks[clock]]
        equity = [as_float(v) for v in ticks["equity_usd"]]
        starts = [since for since, _usd in run]
        shares = [usd / max(1.0, equity[max(0, bisect_right(times, since) - 1)]) for since, usd in run]

        def share(ms: int) -> float:
            i = bisect_right(starts, ms) - 1
            return shares[i] if i >= 0 else 0.0

        rows = {str(r.get("key")): r for r in position_rows(sleeve, book) if isinstance(r, Mapping)}
        out: dict[str, LegPnl | None] = {}
        for key, (opened_ms, now) in legs.items():
            points = [
                (
                    as_int(s.get("ts_ms")),
                    LegPnl(as_float(s.get("net_pnl_usd")), as_float(s.get("cum_funding_usd")), abs(as_float(s.get("cum_fees_usd")))),
                )
                for s in rows.get(key, {}).get("timeline_snapshots") or ()
                if isinstance(s, Mapping)
            ]
            begin = max(opened_ms, starts[0])
            if opened_ms >= starts[0]:
                points.insert(0, (opened_ms, LegPnl()))
            else:
                points = points[max(0, bisect_right([ms for ms, _p in points], begin) - 1) :]
            points.append((self.now_ms, now))
            if opened_ms <= 0 or points[0][0] > begin or points[1][0] - points[0][0] > _MAX_GAP_MS:
                out[key] = None
                continue
            total = LegPnl()
            for (ms, before), (_next, after) in zip(points, points[1:], strict=False):
                total = total.plus(after, before, share(ms))
            out[key] = total
        column = next((c for c in ("tick_idle_yield_usd", "tick_reserve_yield_usd") if c in ticks.columns), None)
        yields = [as_float(v) for v in ticks[column]] if column else []
        # A journal that misses part of the book's yield cannot say what the fund's part of it was.
        if column and abs(sum(yields) - as_float(book.get("cum_idle_yield_usd"))) <= 1.0:
            earned = sum(share(ms) * usd for ms, usd in zip([times[0], *times], yields, strict=False))
            out[IDLE_LEG] = LegPnl(earned, earned, 0.0)
        else:
            out[IDLE_LEG] = None
        return out


def accrue_open_leg_pnl(
    state: Mapping[str, Any],
    *,
    data_root: Path,
    fund_dir: Path,
    prev_ms: int,
    now_ms: int,
    clamped: bool = False,
    stack: YieldStackMix | None = None,
    stack_policy: YieldStackSwitchPolicy | None = None,
    archived: bool = False,
) -> dict[str, Any]:
    """The fund's ledger after a tick; ``state`` is the state that tick is about to publish.

    ``prev_ms`` is the previous tick. ``clamped``: the NAV guard refused this tick's marks, the interval is booked by
    the next one, as in the NAV itself. ``stack`` is what this tick did to the Yield Stack lots. ``fund_dir`` is
    the staging copy of the fund's files during a tick; ``archived`` says that the fund is the live one.
    """
    prior = dict_or_empty(state.get(LEDGER_KEY))
    known = prev_ms <= 0 or as_int(prior.get("as_of_ms")) == prev_ms
    if clamped and known and prior:
        return {**prior, "as_of_ms": now_ms}
    held = {str(k): as_float(v) for k, v in dict_or_empty(state.get("sleeve_allocations_usd")).items() if as_float(v) > 0.01}
    overlay = {str(k): as_float(v) for k, v in dict_or_empty(state.get("portable_alpha_overlay_usd")).items() if as_float(v) > 0.01}
    equities = dict_or_empty(state.get("last_sleeve_equities"))
    idle_yield = dict_or_empty(state.get("last_sleeve_idle_yield_usd"))
    history: _History | None = None
    sleeves: dict[str, Any] = {}
    for sleeve in sorted({*held, *overlay}):
        path = _state_file(sleeve)
        equity = as_float(equities.get(sleeve))
        book = read_json_safe(data_root / path) if path else None
        before = dict_or_empty(prior.get("sleeves")).get(sleeve) if known else None
        if path and first_tick_ms((data_root / path).with_name("ticks.parquet")) > prev_ms > 0:
            before = None  # the book started again: its legs and its idle yield count from zero
        if not isinstance(book, dict) or equity <= 0.0:
            if before:
                sleeves[sleeve] = before
            continue
        legs = book_legs(sleeve, book, dict_or_empty(dict_or_empty(state.get("xs_valuation_marks")).get(sleeve)))
        idle = as_float(idle_yield.get(sleeve))
        legs[IDLE_LEG] = (0, LegPnl(idle, idle, 0.0))
        fund: dict[str, LegPnl | None] = dict.fromkeys(legs, LegPnl())
        if not known:
            # The journal does not record past overlay sizes, so a sleeve with one cannot be rebuilt.
            history = history or _History(fund_dir, data_root, now_ms, held)
            fund = dict.fromkeys(legs) if sleeve in overlay else {**fund, **history.seed(sleeve, book, legs)}
        elif before:
            for key, (opened_ms, now) in legs.items():
                was = before["legs"].get(key)
                leg_share = as_float(before["idle_share" if key == IDLE_LEG else "share"])
                if was is None or as_int(was[0]) != opened_ms:
                    fund[key] = LegPnl().plus(now, LegPnl(), leg_share)  # opened by the book during the interval
                else:
                    fund[key] = None if was[2] is None else LegPnl(*was[2]).plus(now, LegPnl(*was[1]), leg_share)
        sleeves[sleeve] = {
            "share": round((held.get(sleeve, 0.0) + overlay.get(sleeve, 0.0)) / equity, 8),
            "idle_share": round(held.get(sleeve, 0.0) / equity, 8),
            "legs": {
                key: [opened_ms, [round(v, 4) for v in now], None if (own := fund[key]) is None else [round(v, 4) for v in own]]
                for key, (opened_ms, now) in legs.items()
            },
        }
    policy = stack_policy or YieldStackSwitchPolicy()
    seed = partial(seed_lot_pnl, state, data_root=data_root, fund_dir=fund_dir, archived=archived, policy=policy, now_ms=now_ms)
    booked = prior.get(STACK_KEY) if known else None
    if isinstance(booked, Mapping) or prev_ms <= 0 or (stack is not None and stack.reason == "initial"):
        lots = accrue_lot_pnl(dict_or_empty(booked), state, stack, policy=policy, now_ms=now_ms)  # bought on this tick or since
        lots = retry_unknown(lots, seed) if archived else lots
    else:
        lots = seed()
    return {"as_of_ms": now_ms, "sleeves": sleeves, STACK_KEY: lots}


def book_open_leg_pnl(state: dict[str, Any], **tick: Any) -> None:
    """Put the ledger of this tick into ``state``. It is for display: a failure drops it and never stops the fund."""
    try:
        state[LEDGER_KEY] = accrue_open_leg_pnl(state, **tick)
    except Exception as exc:  # noqa: BLE001 - the next tick rebuilds the ledger from the journals
        logger.warning("open_leg_pnl_failed: %s", safe_exc_summary(exc))
        state.pop(LEDGER_KEY, None)


def fund_lot_pnl(fund_state: Mapping[str, Any] | None, group: str, lot: Mapping[str, Any]) -> tuple[int | None, LegPnl | None]:
    """``(bought at, P&L)`` of the Yield Stack lot ``group`` holds now; ``None`` where it is not known."""
    booked = dict_or_empty(dict_or_empty(dict_or_empty((fund_state or {}).get(LEDGER_KEY)).get(STACK_KEY)).get(group))
    if str(booked.get("instrument")) != str(lot.get("instrument")) or booked.get("maturity_ms") != lot.get("maturity_ms"):
        return None, None
    return as_int(booked.get("opened_ms")) or None, None if booked.get("pnl") is None else LegPnl(*booked["pnl"])


def fund_leg_pnl(fund_state: Mapping[str, Any] | None, sleeve: str, book: Mapping[str, Any] | None) -> dict[str, LegPnl | None]:
    """What the fund earned on each leg ``book`` holds now, and on its idle cash; ``None`` where it is not known."""
    ledger = dict_or_empty((fund_state or {}).get(LEDGER_KEY))
    entry = dict_or_empty(dict_or_empty(ledger.get("sleeves")).get(sleeve))
    booked = dict_or_empty(entry.get("legs"))
    out: dict[str, LegPnl | None] = {IDLE_LEG: None}
    if IDLE_LEG in booked and booked[IDLE_LEG][2] is not None:
        out[IDLE_LEG] = LegPnl(*booked[IDLE_LEG][2])
    for key, (opened_ms, now) in book_legs(sleeve, book).items():
        row = booked.get(key)
        if row is not None and as_int(row[0]) == opened_ms:
            out[key] = None if row[2] is None else LegPnl(*row[2])
        elif entry and opened_ms > as_int(ledger.get("as_of_ms")):
            out[key] = LegPnl().plus(now, LegPnl(), as_float(entry.get("share")))  # newer than the fund's last tick
        else:
            out[key] = None
    return out
