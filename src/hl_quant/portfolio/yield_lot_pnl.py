"""What a fund earned on each Yield Stack lot it holds now (``state["open_leg_pnl"]["yield_stack"]``).

The stack books one P&L for the whole sleeve, while the fund page lists its lots. Every tick already works out what
each lot earned (``YieldStackMix.lot_ticks``); this ledger adds it up per lot, from the tick that bought the lot, and
charges the lot with the trades made into it. Dollars the fund adds to or takes from the sleeve are not P&L.

A fund without this ledger (the first tick after the upgrade or after a rollback) rebuilds it once from the hourly
allocation archive, which keeps the shares, the marks and the size of the stack. The result counts only when it
agrees with the P&L the fund itself booked for the sleeve over the same hours. Otherwise, and for a lot older than
the archive, the P&L stays ``None``: unknown. Only the live fund is archived.

The archive keeps the last tick before each run, so ticks between two runs are missing from it. A trade there would go
unnoticed. Such a gap is used when the fund never paid for a trade between lots, or when its own P&L of the gap
agrees with the rebuilt one.

A lot is one instrument: a PT loop that loses its leverage becomes a plain PT, which is a new lot. An entry whose P&L
is unknown says why, and a rebuild that failed is tried again on the next tick, unless the archive has no such past.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from datetime import datetime, timedelta, timezone
import json
import logging
from pathlib import Path
from typing import Any, NamedTuple

from hl_quant.common.degradation import note_degraded, warn_degraded
from hl_quant.common.io import dict_or_empty
from hl_quant.common.num import as_float, as_int, opt_finite_float
from hl_quant.common.parquet import read_parquet_cached
from hl_quant.common.sealed_files import read_file
from hl_quant.portfolio.yield_stack_mix import YieldStackMix, YieldStackSwitchPolicy, lot_interval_return

__all__ = ["STACK_KEY", "accrue_lot_pnl", "retry_unknown", "seed_lot_pnl"]

logger = logging.getLogger(__name__)

STACK_KEY = "yield_stack"
SLEEVE = "hyperevm_yield_stack"
ARCHIVE_DIR = "hl_allocation_archive"
_HOUR_MS = 3_600_000
# The archive is hourly; a wider hole means the start or the size of a lot is lost.
_MAX_GAP_MS = 3 * _HOUR_MS
# How far back one tick may read the archive (a day of it is parsed in a fraction of a second).
_MAX_DAYS = 30
# The rebuilt P&L must match what the fund booked for the sleeve: within a dollar, or 2% of a larger sum.
_TOLERANCE_USD = 1.0
_TOLERANCE_SHARE = 0.02
# Over ticks the archive missed: more than flows of money inside the hour explain, less than any trade costs.
_GAP_TOLERANCE_USD = 0.25
# Total switch cost under which the fund has never paid for a trade between lots (rounding of a first purchase aside).
_NO_TRADES_USD = 0.01
_DAY_MS = 24 * _HOUR_MS
# Why a P&L is unknown for good: a later tick would find the same.
_FINAL = frozenset({"not_archived", "older_than_archive", "archive_gap", "pt_loop"})
# Below this the stack holds cash worth its own line, and the lots alone cannot explain the sleeve's P&L.
_MIN_INVESTED = 0.98


class _Point(NamedTuple):
    """The stack after one fund tick, as the archive keeps it."""

    tick_ms: int
    usd: float
    # Money in the stack, but no word about its lots: the reserve was on hold, or the build wrote no mix yet.
    silent: bool
    held: dict[str, float]
    lots: dict[str, dict[str, Any]]
    # Return of the stack over the tick, before the cost the tick charged for trades between lots.
    period_return: float
    cost_usd: float
    # The tick bought every lot it holds: the first one of a stack, at no cost.
    adopted: bool


def _same_lot(a: Mapping[str, Any] | None, b: Mapping[str, Any] | None) -> bool:
    """One position: the same instrument, and for a PT the same series."""
    if not a or not b:
        return False
    return str(a.get("instrument")) == str(b.get("instrument")) and as_int(a.get("maturity_ms")) == as_int(b.get("maturity_ms"))


def _entry(
    lot: Mapping[str, Any], opened_ms: int | None, pnl: tuple[float, float, float] | None, why: str | None = None
) -> dict[str, Any]:
    out = {
        "instrument": str(lot.get("instrument") or ""),
        "maturity_ms": lot.get("maturity_ms"),
        "opened_ms": opened_ms,
        # ``[net, carry, cost]``, as the other legs of ``open_leg_pnl``.
        "pnl": None if pnl is None else [round(v, 4) for v in pnl],
    }
    return out if pnl is not None else {**out, "why": why}


def _held_lots(state: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    held = {str(p) for p, f in dict_or_empty(state.get("yield_stack_held_mix")).items() if as_float(f) > 1e-9}
    lots = dict_or_empty(state.get("yield_stack_held_lots"))
    return {p: dict_or_empty(lots.get(p)) for p in sorted(held) if dict_or_empty(lots.get(p)).get("instrument")}


def _moved_cost(
    fraction: float, kept_usd: float, *, lot: Mapping[str, Any] | None, stack_usd: float, tick_cost_usd: float, policy: YieldStackSwitchPolicy
) -> float:
    """The part of a tick's switch cost paid for trading into or out of one lot.

    The tick kept ``kept_usd`` of the lot after its marks and left ``fraction`` of ``stack_usd`` in it.
    """
    moved = abs(fraction * stack_usd - kept_usd)
    if tick_cost_usd <= 0.0 or moved <= 2e-6 * stack_usd:  # the archive keeps six digits of a share
        return 0.0
    return moved * policy.leg_cost_bps(lot) / 1e4


def _trade_cost(group: str, mix: YieldStackMix, *, bought: bool, policy: YieldStackSwitchPolicy) -> float:
    """Dollars of this tick's switch cost paid for trading into or out of the lot ``group`` holds now."""
    tick = mix.lot_ticks.get(group)
    return _moved_cost(
        mix.fractions.get(group, 0.0), 0.0 if bought or tick is None else tick.usd_before + tick.pnl,
        lot=mix.lots.get(group), stack_usd=mix.stack_usd, tick_cost_usd=mix.switch_cost_usd, policy=policy,
    )


def accrue_lot_pnl(
    prior: Mapping[str, Any], state: Mapping[str, Any], mix: YieldStackMix | None, *, policy: YieldStackSwitchPolicy, now_ms: int
) -> dict[str, Any]:
    """The ledger after a tick. ``prior`` is the ledger of the tick before, ``mix`` what this tick did to the lots.

    ``mix`` is ``None`` when the stack did not accrue (its reserve is on hold): nothing was earned.
    """
    out: dict[str, Any] = {}
    for group, lot in _held_lots(state).items():
        was = dict_or_empty(prior.get(group))
        kept = _same_lot(was, lot)
        cost = _trade_cost(group, mix, bought=not kept, policy=policy) if mix else 0.0
        if not kept:
            out[group] = _entry(lot, now_ms, (0.0 - cost, 0.0, cost))
            continue
        if was.get("pnl") is None:
            out[group] = _entry(lot, was.get("opened_ms"), None, was.get("why"))
            continue
        net, carry, paid = (as_float(v) for v in was["pnl"])
        tick = mix.lot_ticks.get(group) if mix else None
        if tick is not None:
            net, carry = net + tick.pnl, carry + tick.carry
        out[group] = _entry(lot, was.get("opened_ms"), (net - cost, carry, paid + cost))
    return out


# --------------------------------------------------------------------------- the past, from the hourly archive


def _point(fund: Mapping[str, Any]) -> _Point:
    """One tick from a fund state: the archived copy or the state being published now."""
    raw_mix = dict_or_empty(fund.get("risk_telemetry")).get("yield_stack_mix")
    mix = dict_or_empty(raw_mix)
    usd = as_float(dict_or_empty(fund.get("sleeve_allocations_usd")).get(SLEEVE))
    return _Point(
        tick_ms=as_int(fund.get("last_tick_ms")),
        usd=usd,
        silent=usd > 0.0 and not isinstance(raw_mix, Mapping),
        held={str(p): as_float(f) for p, f in dict_or_empty(mix.get("held_fractions")).items() if as_float(f) > 1e-9},
        lots={str(p): dict_or_empty(lot) for p, lot in dict_or_empty(mix.get("lots")).items()},
        period_return=as_float(mix.get("period_return_pct")) / 100.0,
        cost_usd=as_float(mix.get("switch_cost_usd")),
        adopted=mix.get("reason") == "initial",
    )


def _points_of_day(path: Path) -> list[_Point]:
    points: list[_Point] = []
    for line in read_file(path).splitlines():
        try:
            points.append(_point(dict_or_empty(dict_or_empty(json.loads(line)).get("autopilot"))))
        except ValueError as exc:  # a torn line of an interrupted write
            note_degraded(__name__, "archive_line", exc)
    return points


def _read_points(archive: Path, lots: Mapping[str, Mapping[str, Any]], now_ms: int) -> list[_Point]:
    """Archived ticks before ``now_ms``, oldest first, back to one that holds none of ``lots``."""
    today = datetime.fromtimestamp(now_ms / 1000.0, tz=timezone.utc).date()
    points: dict[int, _Point] = {}
    for back in range(_MAX_DAYS):
        try:
            archived = _points_of_day(archive / "snapshots" / f"{(today - timedelta(days=back)).isoformat()}.jsonl")
        except FileNotFoundError:
            if back == 0:
                continue  # the first hour of a UTC day has no line yet
            break
        # Two lines of one tick are the same state: the archive runs more often than the fund on a slow hour.
        day = {p.tick_ms: p for p in archived if 0 < p.tick_ms < now_ms}
        points |= day
        first = next((day[ms] for ms in sorted(day) if not day[ms].silent), None)
        if first is not None and not any(_same_lot(first.lots.get(g), lot) for g, lot in lots.items()):
            break
    return [points[ms] for ms in sorted(points)]


def _holds(point: _Point, group: str, lot: Mapping[str, Any]) -> bool:
    return point.usd > 0.0 and group in point.held and _same_lot(point.lots.get(group), lot)


def _interval(point: _Point, group: str, after: Mapping[str, Any], end_ms: int) -> tuple[float, float] | None:
    """``(pnl, carry)`` in dollars of one lot from ``point`` to its next mark ``after``."""
    earned = lot_interval_return(point.lots[group], after, (end_ms - point.tick_ms) / _HOUR_MS, end_ms)
    usd = point.usd * point.held[group]
    return None if earned is None else (usd * earned[0], usd * earned[1])


def _journal(fund_dir: Path) -> dict[int, float | None]:
    """``tick -> P&L booked for the stack`` of every fund tick; ``None`` where the journal has no such figure."""
    ticks = read_parquet_cached(fund_dir / "ticks.parquet")
    if ticks is None or not {"tick_ms", "yield_stack_pnl_usd"} <= set(ticks.columns):
        return {}
    pairs = zip(ticks["tick_ms"], ticks["yield_stack_pnl_usd"], strict=True)
    return {as_int(ms): opt_finite_float(usd) for ms, usd in pairs}


def _agrees_with_the_fund(points: list[_Point], journal: Mapping[int, float | None], *, traded: bool) -> bool:
    """Whether the lots, rebuilt from the archive, add up to the P&L the fund booked for the sleeve.

    ``traded``: the fund has paid for trades between lots, so one can hide in a tick the archive missed.
    """
    rebuilt = by_fund = 0.0
    for point, after in zip(points, points[1:], strict=False):
        if point.usd <= 0.0 or point.silent or after.tick_ms - point.tick_ms > _MAX_GAP_MS:
            continue  # nothing to compare; a lot that lived through a hole is refused by ``_since_bought``
        booked = [usd for ms, usd in journal.items() if point.tick_ms < ms <= after.tick_ms]
        whole = sum(point.held.values()) >= _MIN_INVESTED and all(g in point.lots and _holds(after, g, point.lots[g]) for g in point.held)
        parts = [_interval(point, g, after.lots[g], after.tick_ms) for g in point.held] if whole else [None]
        missed = len(booked) != 1
        if missed and after.cost_usd > 0.0:
            return False  # the size the trade started from is that of a tick the archive missed
        if any(part is None for part in parts) or None in booked:
            if missed and traded:
                return False
            continue
        pnl = sum(part[0] for part in parts if part is not None) - after.cost_usd
        fund = sum(usd for usd in booked if usd is not None)
        # Without trades a gap can still hide a pause, or money moved in the hour a stablecoin lost its peg.
        allowed = _GAP_TOLERANCE_USD if traded else max(2.0 * _GAP_TOLERANCE_USD, _TOLERANCE_SHARE * abs(fund))
        if missed and abs(pnl - fund) > allowed:
            return False
        rebuilt, by_fund = rebuilt + pnl, by_fund + fund
    return by_fund != 0.0 and abs(rebuilt - by_fund) <= max(_TOLERANCE_USD, _TOLERANCE_SHARE * abs(by_fund))


def _first_purchase(points: list[_Point], lots: Mapping[str, Mapping[str, Any]], journal: Mapping[int, float | None]) -> _Point | None:
    """The tick that bought the whole stack, which the archive may have missed or kept without the lots.

    Only for a fund that never paid for a trade: free of charge a stack is bought at once, as a target it adopts, so the
    floating lots came with the PTs. A PT's maturity is that tick plus whole days, to the millisecond, and it stays when
    a loop loses its leverage.
    """
    dated = [as_int(lot["maturity_ms"]) for lot in lots.values() if lot.get("fixed") and lot.get("maturity_ms")]
    bought = [ms for ms in journal if dated and all((maturity - ms) % _DAY_MS == 0 for maturity in dated)]
    if len(bought) != 1:
        return None
    first = next((p for p in points if p.tick_ms >= bought[0] and not p.silent), None)
    if first is None or not set(lots) <= set(first.held) & set(first.lots):
        return None
    entry = {g: {**lot, "mark_apr_pct": lot.get("entry_apr_pct")} for g, lot in first.lots.items()}
    return first._replace(tick_ms=bought[0], lots=entry, period_return=0.0, cost_usd=0.0, adopted=True)


def seed_lot_pnl(
    state: Mapping[str, Any], *, data_root: Path, fund_dir: Path, archived: bool, policy: YieldStackSwitchPolicy, now_ms: int
) -> dict[str, Any]:
    """The ledger of a fund that never kept one: the P&L of each held lot since the fund bought it, or ``None``.

    ``fund_dir`` has the fund's tick journal; during a tick that is a staging copy, so it does not say whose it is.
    ``archived``: this is the live fund, the one the archive is about.
    """
    lots = _held_lots(state)

    def unknown(why: str) -> dict[str, Any]:
        logger.info("yield_lots_not_rebuilt: %s", why)
        return {group: _entry(lot, None, None, why) for group, lot in lots.items()}

    if not lots or not archived:
        return unknown("not_archived")
    try:
        points = _read_points(data_root / ARCHIVE_DIR, lots, now_ms)
        journal = {ms: usd for ms, usd in _journal(fund_dir).items() if ms < now_ms}
        traded = as_float(state.get("cum_yield_stack_switch_cost_usd")) >= _NO_TRADES_USD
        first = None if traded else _first_purchase(points, lots, journal)
        if first is not None:
            points = [first, *(p for p in points if p.tick_ms > first.tick_ms)]
        now = _point(state)._replace(tick_ms=now_ms)
        if not points:
            return unknown("no_archive")
        if not all(_holds(now, g, lot) for g, lot in lots.items()):
            return unknown("tick_without_mix")
        # A tick after the last archived one: the fund's own figure for the gap up to now does not exist yet.
        repriced = any(now.lots[g].get("asset_px") != points[-1].lots.get(g, {}).get("asset_px") for g in lots)
        if (traded or now.cost_usd > 0.0 or repriced) and any(ms > points[-1].tick_ms for ms in journal):
            return unknown("unarchived_tick")
        if not _agrees_with_the_fund(points, journal, traded=traded):
            return unknown("unconfirmed")
        return {group: _since_bought(group, lot, [*points, now], policy) for group, lot in lots.items()}
    except (OSError, ValueError, KeyError, TypeError) as exc:
        warn_degraded(__name__, "seed_lot_pnl", exc)
        return unknown("error")


def retry_unknown(ledger: dict[str, Any], seed: Callable[[], dict[str, Any]]) -> dict[str, Any]:
    """``ledger`` with the lots that could not be dated yet taken from a new rebuild, where it succeeds now."""
    waiting = {g for g, e in ledger.items() if e["pnl"] is None and e["opened_ms"] is None and e.get("why") not in _FINAL}
    if not waiting:
        return ledger
    rebuilt = seed()
    return {g: rebuilt.get(g, e) if g in waiting else e for g, e in ledger.items()}


def _since_bought(group: str, lot: Mapping[str, Any], points: list[_Point], policy: YieldStackSwitchPolicy) -> dict[str, Any]:
    """The lot's P&L from the tick that bought it to the last of ``points``; unknown where its past breaks off."""
    net = carry = paid = 0.0
    for before, at in zip(reversed(points[:-1]), reversed(points), strict=False):
        if at.adopted:
            return _entry(lot, at.tick_ms, (net, carry, paid))
        if before.silent or at.tick_ms - before.tick_ms > _MAX_GAP_MS:
            return _entry(lot, None, None, "archive_gap")
        if not _holds(before, group, lot):
            cost = _moved_cost(
                at.held[group], 0.0, lot=lot, stack_usd=before.usd * (1.0 + at.period_return), tick_cost_usd=at.cost_usd, policy=policy
            )
            return _entry(lot, at.tick_ms, (net - cost, carry, paid + cost))
        part = _interval(before, group, at.lots[group], at.tick_ms)
        if part is None:
            return _entry(lot, None, None, "pt_loop")
        cost = _moved_cost(
            at.held[group], before.usd * before.held[group] + part[0],
            lot=lot, stack_usd=before.usd * (1.0 + at.period_return), tick_cost_usd=at.cost_usd, policy=policy,
        )
        net, carry, paid = net + part[0] - cost, carry + part[1], paid + cost
    # Held since before the archive began, unless its first tick is the one that bought the lots.
    if points[0].adopted:
        return _entry(lot, points[0].tick_ms, (net, carry, paid))
    return _entry(lot, None, None, "older_than_archive")
