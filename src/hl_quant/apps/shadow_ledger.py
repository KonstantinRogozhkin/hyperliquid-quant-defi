"""Ledger of the shadow paper books: the state, the tick row and the trades of a tick are published as one commit.

The books run under ``serialized_tick``. A tick killed half way is finished before the next read, and an unreadable
state stops the book with an error instead of restarting it from the initial capital.
"""

from __future__ import annotations

import os
from pathlib import Path
import time
from typing import Any

import pandas as pd

from hl_quant.common.degradation import note_degraded
from hl_quant.common.num import as_float
from hl_quant.storage.paper_ledger import commit_paper_tick, read_paper_state

_POSITIONS = (dict, list)  # most of these books keep their legs in a list
_LEG_BOOK = ("opened_ms", "open_px", "cum_funding_usd", "cum_cost_usd")


def load_shadow_state(path: Path) -> dict[str, Any] | None:
    return read_paper_state(path, positions_type=_POSITIONS)


def commit_shadow_tick(directory: Path, state: dict[str, Any], *, tick: dict[str, Any], trades: list[dict[str, Any]]) -> None:
    for name in ("ticks.parquet", "trades.parquet"):
        read_history(directory / name)
    commit_paper_tick(directory, state, ticks=[tick], trades=trades, tick_key=["tick_ms"], positions_type=_POSITIONS)


def read_history(path: Path) -> pd.DataFrame | None:
    """History file of a book. A damaged one is set aside: the state holds the money, so the book goes on without it."""
    if not path.is_file():
        return None
    try:
        return pd.read_parquet(path)
    except Exception as exc:
        note_degraded(__name__, f"unreadable.{path.parent.name}.{path.name}", exc)
        os.replace(path, path.with_name(f"{path.name}.corrupt.{time.time_ns()}"))
        return None


def trade_row(ts_ms: int, action: str, coin: str, *, cost_usd: float, reason: str, **values: Any) -> dict[str, Any]:
    """One line of ``trades.parquet``. The result columns are filled on a close and empty otherwise."""
    return {
        "ts_ms": ts_ms,
        "action": action,
        "coin": coin,
        "reason": reason,
        "cost_usd": round(cost_usd, 4),
        "opened_ms": None,
        "hours_held": None,
        "price_pnl_usd": None,
        "funding_pnl_usd": None,
        "round_trip_cost_usd": None,
        "final_net_pnl_usd": None,
        **values,
    }


def leg_funding(pos: dict[str, Any], funding_usd: float) -> dict[str, float]:
    """Funding of a leg to date. Legs opened before the journal existed have no such total and get none."""
    return {"cum_funding_usd": round(as_float(pos["cum_funding_usd"]) + funding_usd, 4)} if "cum_funding_usd" in pos else {}


def record_leg(
    before: dict[str, Any] | None,
    after: dict[str, Any] | None,
    *,
    ts_ms: int,
    px: float,
    cost_usd: float,
    reason: str,
) -> dict[str, Any]:
    """Journal line of one perp leg opened, resized or closed at ``px``; ``after`` gets the leg's running totals."""
    leg = after or before or {}
    qty_before, qty_after = as_float((before or {}).get("qty")), as_float((after or {}).get("qty"))
    if before is None:
        book: dict[str, Any] = {"opened_ms": ts_ms, "open_px": round(px, 6), "cum_funding_usd": 0.0, "cum_cost_usd": 0.0}
    else:
        book = {k: before[k] for k in _LEG_BOOK if k in before}
    if "cum_cost_usd" in book:
        book["cum_cost_usd"] = round(as_float(book["cum_cost_usd"]) + cost_usd, 4)
    row = trade_row(
        ts_ms,
        "OPEN" if before is None else "CLOSE" if after is None else "REBALANCE",
        str(leg.get("coin") or ""),
        cost_usd=cost_usd,
        reason=reason,
        side=leg.get("side"),
        qty=round(qty_after - qty_before, 8),
        qty_after=qty_after,
        px=round(px, 6),
        entry_px=book.get("open_px"),
        notional_usd=round(abs(qty_after - qty_before) * px, 4),
        opened_ms=book.get("opened_ms"),
    )
    if after is not None:
        after.update(book)
        return row
    net = as_float((before or {}).get("net_pnl_usd")) - cost_usd
    row["final_net_pnl_usd"] = round(net, 4)
    if "opened_ms" in book:
        row["hours_held"] = round((ts_ms - as_float(book["opened_ms"])) / 3_600_000.0, 2)
    if "cum_funding_usd" in book and "cum_cost_usd" in book:
        row["funding_pnl_usd"] = book["cum_funding_usd"]
        row["round_trip_cost_usd"] = book["cum_cost_usd"]
        row["price_pnl_usd"] = round(net + book["cum_cost_usd"] - book["cum_funding_usd"], 4)
    return row
