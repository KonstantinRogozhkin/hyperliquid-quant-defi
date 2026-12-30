"""What a fund earned on each Yield Stack lot it holds now (``state["open_leg_pnl"]["yield_stack"]``).

The stack books one P&L for the whole sleeve, while the fund page lists its lots. Every tick already works out what
each lot earned (``YieldStackMix.lot_ticks``); this ledger adds it up per lot, from the tick that bought the lot, and
charges the lot with the trades made into it. Dollars the fund adds to or takes from the sleeve are not P&L.

A fund without this ledger (the first tick after the upgrade or after a rollback) rebuilds it once from the hourly
allocation archive, which keeps the shares, the marks and the size of the stack. The result counts only when it
agrees with the P&L the fund itself booked for the sleeve over the same hours. Otherwise, and for a lot older than
the archive, the P&L stays ``None``: unknown. Only the live fund is archived.
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
from typing import Any, NamedTuple

from hl_quant.common.degradation import note_degraded
from hl_quant.common.io import dict_or_empty
from hl_quant.common.num import as_float, as_int
from hl_quant.common.parquet import read_parquet_cached
from hl_quant.common.portfolio_store import portfolio_store
from hl_quant.portfolio.yield_stack_mix import YieldStackMix, YieldStackSwitchPolicy, lot_interval_return

__all__ = ["STACK_KEY", "accrue_lot_pnl", "seed_lot_pnl"]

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
# Below this the stack holds cash worth its own line, and the lots alone cannot explain the sleeve's P&L.
_MIN_INVESTED = 0.98


class _Point(NamedTuple):
    """The stack after one fund tick, as the archive keeps it."""

    tick_ms: int
    usd: float
    held: dict[str, float]
    lots: dict[str, dict[str, Any]]
    # Dollars of cost the tick charged for trades between lots.
    cost_usd: float
    # The tick bought every lot it holds: the first one of a stack, at no cost.
    adopted: bool


def _same_lot(a: Mapping[str, Any] | None, b: Mapping[str, Any] | None) -> bool:
    """One position: the same instrument, and for a PT the same series."""
    if not a or not b:
        return False
    return str(a.get("instrument")) == str(b.get("instrument")) and as_int(a.get("maturity_ms")) == as_int(b.get("maturity_ms"))


def _entry(lot: Mapping[str, Any], opened_ms: int | None, pnl: tuple[float, float, float] | None) -> dict[str, Any]:
    return {
        "instrument": str(lot.get("instrument") or ""),
        "maturity_ms": lot.get("maturity_ms"),
        "opened_ms": opened_ms,
        # ``[net, carry, cost]``, as the other legs of ``open_leg_pnl``.
        "pnl": None if pnl is None else [round(v, 4) for v in pnl],
    }


def _held_lots(state: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    held = {str(p) for p, f in dict_or_empty(state.get("yield_stack_held_mix")).items() if as_float(f) > 1e-9}
    lots = dict_or_empty(state.get("yield_stack_held_lots"))
    return {p: dict_or_empty(lots.get(p)) for p in sorted(held) if dict_or_empty(lots.get(p)).get("instrument")}


def _trade_cost(group: str, mix: YieldStackMix, *, bought: bool, policy: YieldStackSwitchPolicy) -> float:
    """Dollars of this tick's switch cost paid for trading into or out of the lot ``group`` holds now."""
    if mix.switch_cost_usd <= 0.0:
        return 0.0
    now_usd = mix.fractions.get(group, 0.0) * mix.stack_usd
    tick = mix.lot_ticks.get(group)
    kept_usd = 0.0 if bought or tick is None else tick.usd_before + tick.pnl
    moved = abs(now_usd - kept_usd)
    return moved * policy.leg_cost_bps(mix.lots.get(group)) / 1e4 if moved > 1e-6 * mix.stack_usd else 0.0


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
            out[group] = _entry(lot, was.get("opened_ms"), None)
            continue
        net, carry, paid = (as_float(v) for v in was["pnl"])
        tick = mix.lot_ticks.get(group) if mix else None
        if tick is not None:
            net, carry = net + tick.pnl, carry + tick.carry
        out[group] = _entry(lot, was.get("opened_ms"), (net - cost, carry, paid + cost))
    return out


# --------------------------------------------------------------------------- the past, from the hourly archive


def _points_of_day(path: Path) -> list[_Point]:
    points: list[_Point] = []
    with path.open(encoding="utf-8") as lines:
        for line in lines:
            try:
                fund = dict_or_empty(dict_or_empty(json.loads(line)).get("autopilot"))
            except ValueError as exc:  # a torn line of an interrupted write
                note_degraded(__name__, "archive_line", exc)
                continue
            mix = dict_or_empty(dict_or_empty(fund.get("risk_telemetry")).get("yield_stack_mix"))
            points.append(
                _Point(
                    tick_ms=as_int(fund.get("last_tick_ms")),
                    usd=as_float(dict_or_empty(fund.get("sleeve_allocations_usd")).get(SLEEVE)),
                    held={str(p): as_float(f) for p, f in dict_or_empty(mix.get("held_fractions")).items() if as_float(f) > 1e-9},
                    lots={str(p): dict_or_empty(lot) for p, lot in dict_or_empty(mix.get("lots")).items()},
                    cost_usd=as_float(mix.get("switch_cost_usd")),
                    adopted=mix.get("reason") == "initial",
                )
            )
    return points


def _read_points(archive: Path, lots: Mapping[str, Mapping[str, Any]], now_ms: int) -> list[_Point]:
    """Archived ticks before ``now_ms``, oldest first, back to one that holds none of ``lots``."""
    today = datetime.fromtimestamp(now_ms / 1000.0, tz=timezone.utc).date()
    points: dict[int, _Point] = {}
    for back in range(_MAX_DAYS):
        path = archive / "snapshots" / f"{(today - timedelta(days=back)).isoformat()}.jsonl"
        if not path.is_file():
            if back == 0:
                continue  # the first hour of a UTC day has no line yet
            break
        # Two lines of one tick are the same state: the archive runs more often than the fund on a slow hour.
        day = {p.tick_ms: p for p in _points_of_day(path) if 0 < p.tick_ms < now_ms}
        points |= day
        if day and not any(_same_lot(day[min(day)].lots.get(g), lot) for g, lot in lots.items()):
            break
    return [points[ms] for ms in sorted(points)]


def _holds(point: _Point, group: str, lot: Mapping[str, Any]) -> bool:
    return point.usd > 0.0 and group in point.held and _same_lot(point.lots.get(group), lot)


def _interval(point: _Point, group: str, after: Mapping[str, Any], end_ms: int) -> tuple[float, float] | None:
    """``(pnl, carry)`` in dollars of one lot from ``point`` to its next mark ``after``."""
    earned = lot_interval_return(point.lots[group], after, (end_ms - point.tick_ms) / _HOUR_MS, end_ms)
    usd = point.usd * point.held[group]
    return None if earned is None else (usd * earned[0], usd * earned[1])


def _agrees_with_the_fund(points: list[_Point], fund_dir: Path) -> bool:
    """Whether the lots, rebuilt from the archive, add up to the P&L the fund booked for the sleeve."""
    ticks = read_parquet_cached(fund_dir / "ticks.parquet")
    if ticks is None or not {"tick_ms", "yield_stack_pnl_usd"} <= set(ticks.columns):
        return False
    booked = [(as_int(ms), as_float(usd)) for ms, usd in zip(ticks["tick_ms"], ticks["yield_stack_pnl_usd"], strict=True) if usd == usd]
    if not booked:
        return False
    first_ms = min(ms for ms, _usd in booked)
    rebuilt = by_fund = 0.0
    for point, after in zip(points, points[1:], strict=False):
        whole = sum(point.held.values()) >= _MIN_INVESTED and all(_holds(after, g, point.lots[g]) for g in point.held if g in point.lots)
        if point.tick_ms < first_ms or not whole or after.cost_usd > 0.0 or after.tick_ms - point.tick_ms > _MAX_GAP_MS:
            continue
        parts = [_interval(point, g, after.lots[g], after.tick_ms) for g in point.held]
        if any(part is None for part in parts):
            continue
        rebuilt += sum(part[0] for part in parts if part is not None)
        by_fund += sum(usd for ms, usd in booked if point.tick_ms < ms <= after.tick_ms)
    return by_fund != 0.0 and abs(rebuilt - by_fund) <= max(_TOLERANCE_USD, _TOLERANCE_SHARE * abs(by_fund))


def seed_lot_pnl(
    state: Mapping[str, Any], *, data_root: Path, fund_dir: Path, policy: YieldStackSwitchPolicy, now_ms: int
) -> dict[str, Any]:
    """The ledger of a fund that never kept one: the P&L of each held lot since the fund bought it, or ``None``."""
    lots = _held_lots(state)
    unknown = {group: _entry(lot, None, None) for group, lot in lots.items()}
    if not lots or fund_dir.resolve() != portfolio_store(data_root).root.resolve():
        return unknown
    try:
        points = _read_points(data_root / ARCHIVE_DIR, lots, now_ms)
        if not points or now_ms - points[-1].tick_ms > _MAX_GAP_MS or not _agrees_with_the_fund(points, fund_dir):
            return unknown
        return {group: _since_bought(group, lot, points, policy, now_ms) or unknown[group] for group, lot in lots.items()}
    except (OSError, ValueError, KeyError, TypeError) as exc:
        note_degraded(__name__, "seed_lot_pnl", exc)
        return unknown


def _since_bought(
    group: str, lot: Mapping[str, Any], points: list[_Point], policy: YieldStackSwitchPolicy, now_ms: int
) -> dict[str, Any] | None:
    net = carry = 0.0
    after, end_ms = lot, now_ms
    for index in range(len(points) - 1, -1, -1):
        point = points[index]
        if end_ms - point.tick_ms > _MAX_GAP_MS:
            return None
        if not _holds(point, group, lot):
            if index == len(points) - 1:
                return _entry(lot, now_ms, (0.0, 0.0, 0.0))  # bought by this very tick
            bought = points[index + 1]
            usd = bought.usd * bought.held[group]
            cost = usd * policy.leg_cost_bps(bought.lots[group]) / 1e4 if bought.cost_usd > 0.0 else 0.0
            return _entry(lot, bought.tick_ms, (net - cost, carry, cost))
        part = _interval(point, group, after, end_ms)
        if part is None:
            return None
        net, carry = net + part[0], carry + part[1]
        if point.adopted:
            return _entry(lot, point.tick_ms, (net, carry, 0.0))
        after, end_ms = point.lots[group], point.tick_ms
    return None  # held since before the archive began
