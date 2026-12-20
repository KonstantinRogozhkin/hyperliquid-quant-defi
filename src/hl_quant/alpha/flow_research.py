"""Offline, fixed-rule event studies. No position sizing, fitting or strategy registration.

Timestamps denote availability, never candle opens. Compare matched events at all
three delays. Markouts are descriptive, not portfolio returns or simulated fills.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np
import pandas as pd

SWEEPS = ("sweep_refill_fade", "sweep_vacuum_follow")
LIQUIDATIONS = ("oi_flush_absorbed", "oi_reload_break")
FLOW = ("external_flow_catchup", "external_flow_flip")
COSTS = (5, 8, 10)


def _summary(
    names: tuple[str, str],
    delays: list[int],
    hold_ms: int,
    candidates: dict[str, int],
    outcomes: dict[str, list[list[float]]],
    reason: str,
    eligible: dict[str, int],
) -> dict[str, Any]:
    report = {}
    for name in names:
        rows = outcomes.get(name, [])
        signals = candidates.get(name, 0)
        status = "observed" if rows else "incomplete_windows" if signals else "no_signals"
        report[name] = {
            "status": status if eligible.get(name) else "unavailable",
            "reason": None if eligible.get(name) else reason,
            "eligible": eligible.get(name, 0),
            "signals": signals,
            "matched": len(rows),
            "hold_ms": hold_ms,
            "stress": [
                {
                    "delay_ms": delay,
                    "mean_gross_bps": round(float(gross), 5),
                    "mean_net_bps_by_cost_per_side": {str(c): round(float(gross) - 2 * c, 5) for c in COSTS},
                }
                for delay, gross in zip(delays, np.mean(rows, axis=0), strict=True)
            ]
            if rows
            else [],
        }
    return report


def _bars(frame: pd.DataFrame, fields: list[str]) -> pd.DataFrame:
    if frame.duplicated(["ts_ms"]).any():
        raise ValueError("duplicate coin/venue bar")
    data = frame.set_index("ts_ms")[fields].sort_index().astype(float)
    values = data.to_numpy(dtype=float)
    valid = np.isfinite(values).all(axis=1) & (values >= 0).all(axis=1) & (data.close.to_numpy(dtype=float) > 0)
    return data.loc[valid]


def _flow_signals(group: pd.DataFrame, step: int) -> pd.DataFrame:
    """Two independent external venues must agree on aggressive trade direction."""
    hl = _bars(group[group.venue == "HL"], ["close"])
    external = []
    for _, venue in group[group.venue != "HL"].groupby("venue"):
        v = _bars(venue, ["close", "buy_usd", "sell_usd"]).reindex(hl.index)
        total = v.buy_usd + v.sell_usd
        v["pressure"] = (v.buy_usd - v.sell_usd) / total.where(total > 0)
        v["move"] = v.close.pct_change(fill_method=None) * 1e4
        external.append(v[["pressure", "move"]])
    if len(external) < 2:
        return pd.DataFrame()
    pressure = pd.concat([v.pressure for v in external], axis=1, ignore_index=True)
    moves = pd.concat([v.move for v in external], axis=1, ignore_index=True)
    pressure = pressure.where(moves.notna())
    valid = (hl.index.to_series().diff() == step) & (pressure.count(axis=1) >= 2)
    direction = (pressure.min(axis=1) >= 0.25).astype(int) - (pressure.max(axis=1) <= -0.25).astype(int)
    direction = direction.where(valid)
    lead = moves.where(pressure.notna()).median(axis=1)
    local = hl.close.pct_change(fill_method=None) * 1e4
    # Follow an externally confirmed impulse while HL still lags by at least 1 bp.
    hl[FLOW[0]] = direction * ((lead * direction >= 1) & ((lead - local) * direction >= 1))
    # Fade an HL overshoot if external takers reverse their prior consensus.
    hl[FLOW[1]] = direction.where(valid.shift(fill_value=False)) * (
        (direction * direction.shift() == -1)
        & (local * direction <= -1)
        & ((local - lead) * direction <= -1)
        & (lead * direction < 1)
    )
    return hl


def _liq_signals(group: pd.DataFrame, step: int) -> pd.DataFrame:
    """OI is native quantity. Liquidation side is the forced trade, not the liquidated position."""
    bars = _bars(group, ["close", "open_interest", "liq_buy_usd", "liq_sell_usd"])
    bars = bars[bars.open_interest > 0].copy()
    valid = bars.index.to_series().diff() == step
    net = bars.liq_buy_usd - bars.liq_sell_usd
    total = bars.liq_buy_usd + bars.liq_sell_usd
    side = pd.Series(np.sign(net.where(valid)), index=bars.index)
    concentrated = (total > 0) & (net.abs() >= total * 0.5)
    oi = bars.open_interest.diff()
    move = bars.close.pct_change(fill_method=None) * 1e4
    # Forced flow with falling OI and little price displacement suggests absorption.
    bars[LIQUIDATIONS[0]] = -side * (concentrated & (oi < 0) & (move.abs() <= 1))
    # A second wave with fresh OI and price acceleration suggests a failed defense.
    bars[LIQUIDATIONS[1]] = side.where(valid.shift(fill_value=False)) * (
        concentrated
        & concentrated.shift(fill_value=False)
        & (net.shift() * side > 0)
        & (oi.shift() < 0)
        & (oi > 0)
        & (move * side > 1)
        & (move.shift().abs() <= 1)
    )
    return bars


def study_bars(frame: pd.DataFrame | None, *, flow: bool, bar_ms: int = 60_000, hold_bars: int = 3) -> dict[str, Any]:
    """Next-bar and delayed close-to-close HL marks, requiring complete HL paths."""
    if bar_ms <= 0 or hold_bars <= 0:
        raise ValueError("bar_ms and hold_bars must be positive")
    span = hold_bars + 3
    names = FLOW if flow else LIQUIDATIONS
    compute = _flow_signals if flow else _liq_signals
    required = {"coin", "ts_ms", "close"} | (
        {"venue", "buy_usd", "sell_usd"} if flow else {"open_interest", "liq_buy_usd", "liq_sell_usd"}
    )
    counts: dict[str, int] = defaultdict(int)
    eligible: dict[str, int] = defaultdict(int)
    outcomes: dict[str, list[list[float]]] = defaultdict(list)
    reason = "missing columns: " + ", ".join(sorted(required.difference(frame.columns if frame is not None else [])))
    if frame is not None and required.issubset(frame.columns):
        reason = (
            "no aligned HL and two external flow feeds" if flow else "no contiguous liquidation and OI observations"
        )
        for _, group in frame.groupby("coin"):
            bars = compute(group.dropna(subset=["ts_ms"]), bar_ms)
            if bars.empty:
                continue
            stamps = bars.index.to_numpy(dtype=np.int64)
            price = bars.close.to_numpy(dtype=float)
            for name in names:
                signal = bars[name].to_numpy(dtype=float)
                eligible[name] += int(np.isfinite(signal).sum())
                # Reserve the full interval at signal time regardless of availability of future marks.
                ready = -1
                for i in np.flatnonzero(np.nan_to_num(signal)):
                    if stamps[i] < ready:
                        continue
                    ready = stamps[i] + span * bar_ms
                    counts[name] += 1
                    if i + span >= len(price) or not np.all(np.diff(stamps[i : i + span + 1]) == bar_ms):
                        continue
                    outcomes[name].append(
                        (
                            signal[i] * (price[i + hold_bars + 1 : i + span + 1] / price[i + 1 : i + 4] - 1) * 1e4
                        ).tolist()
                    )
    return _summary(names, [bar_ms, 2 * bar_ms, 3 * bar_ms], hold_bars * bar_ms, counts, outcomes, reason, eligible)


def _sweep_signals(book: pd.DataFrame, trades: pd.DataFrame) -> pd.DataFrame:
    """Net multi-price bursts between genuine five-level snapshots (a sweep proxy)."""
    trades = trades.sort_values("recv_ms", kind="stable").drop_duplicates("tid")
    trades = trades[(trades.recv_ms - trades.trade_time_ms).between(0, 1_000) & (trades.notional_usd > 0)]
    bursts = trades.groupby(["recv_ms", "trade_time_ms", "side"]).agg(
        levels=("px", "nunique"), usd=("notional_usd", "sum")
    )
    bursts = bursts[bursts.levels >= 2].reset_index()
    bursts["signed"] = bursts.usd * bursts.side.map({"buy": 1, "sell": -1}).astype(float)
    depth = book[book.source == "l2Book"].copy().reset_index(drop=True)
    # Require both exchange and receipt clocks to put a burst strictly inside the same interval.
    dest = np.searchsorted(depth.recv_ms.to_numpy(), bursts.recv_ms, side="right")
    bursts["dest"] = dest
    prev = depth.shift()
    inside = (
        (bursts.recv_ms > bursts.dest.map(prev.recv_ms))
        & (bursts.trade_time_ms > bursts.dest.map(prev.book_time_ms))
        & (bursts.trade_time_ms < bursts.dest.map(depth.book_time_ms))
    )
    net = bursts[inside].groupby("dest").signed.sum().reindex(depth.index, fill_value=0.0)
    side = np.sign(net)
    before = prev.ask_usd5.where(side > 0, prev.bid_usd5)
    after = depth.ask_usd5.where(side > 0, depth.bid_usd5)
    valid = (
        depth.recv_ms.diff().between(1, 15_000) & np.isfinite(before) & np.isfinite(after) & (before > 0) & (after > 0)
    )
    shock = (net.abs() >= before * 0.20) & (side != 0)
    move = (depth.best_ask + depth.best_bid).pct_change(fill_method=None) * side * 1e4
    depth[SWEEPS[0]] = (-side * (shock & (after >= before) & (move <= 1))).where(valid)
    depth[SWEEPS[1]] = (side * (shock & (after <= 0.5 * before) & (move > 1))).where(valid)
    return depth


def study_sweeps(books: pd.DataFrame | None, trades: pd.DataFrame | None, *, hold_ms: int = 5000) -> dict[str, Any]:
    """Cross the BBO on both marks, then charge each side. No queue or size assumption."""
    if hold_ms <= 0:
        raise ValueError("hold_ms must be positive")
    delays = [250, 1_000, 2_000]
    counts: dict[str, int] = defaultdict(int)
    eligible: dict[str, int] = defaultdict(int)
    outcomes: dict[str, list[list[float]]] = defaultdict(list)
    reason = "need l2Book, bbo and trades from the same recording"
    book_fields = {"coin", "source", "recv_ms", "book_time_ms", "best_bid", "best_ask", "bid_usd5", "ask_usd5"}
    trade_fields = {"coin", "tid", "recv_ms", "trade_time_ms", "side", "px", "notional_usd"}
    if (
        books is not None
        and trades is not None
        and not trades.empty
        and book_fields.issubset(books.columns)
        and trade_fields.issubset(trades.columns)
    ):
        fresh = (books.recv_ms - books.book_time_ms).between(0, 1_000) & np.isfinite(books.best_ask)
        trades = trades[
            trades.side.isin(["buy", "sell"])
            & np.isfinite(trades.px)
            & (trades.px > 0)
            & np.isfinite(trades.notional_usd)
            & trades.tid.notna()
        ]
        books = books[fresh & (books.best_bid > 0) & (books.best_ask >= books.best_bid)]
        for coin, book in books.groupby("coin"):
            tape = trades[(trades.coin == coin) & trades.recv_ms.between(book.recv_ms.min(), book.recv_ms.max())]
            book = book.sort_values(["recv_ms", "book_time_ms"])
            book = book[book.book_time_ms == book.book_time_ms.cummax()]
            quotes = book[book.source == "bbo"].reset_index(drop=True)
            if tape.empty or quotes.empty:
                continue
            signals = _sweep_signals(book, tape)
            # Both clocks must have passed the target. Avoid pricing entries on delayed pre-signal quotes.
            ts = quotes.recv_ms.to_numpy(dtype=np.int64)
            exchange = quotes.book_time_ms.to_numpy(dtype=np.int64)
            bid, ask = quotes.best_bid.to_numpy(), quotes.best_ask.to_numpy()
            for name in SWEEPS:
                eligible[name] += int(signals[name].notna().sum())
                ready = -1
                for i in signals.index[signals[name].fillna(0) != 0]:
                    at = int(signals.recv_ms[i])
                    if at < ready:
                        continue
                    ready = at + hold_ms + max(delays) + 2_000
                    counts[name] += 1
                    start = at + np.array(delays)
                    entry = np.searchsorted(exchange, start)
                    if entry[-1] >= len(ts) or np.max(ts[entry] - start) > 1_000:
                        continue
                    end = ts[entry] + hold_ms
                    exit_idx = np.searchsorted(exchange, end)
                    if exit_idx[-1] >= len(ts) or np.max(ts[exit_idx] - end) > 1_000:
                        continue
                    if any(np.diff(clock[entry[0] : exit_idx[-1] + 1]).max() > 2_000 for clock in (ts, exchange)):
                        continue
                    side = signals[name][i]
                    entry_px, exit_px = (ask, bid) if side > 0 else (bid, ask)
                    outcomes[name].append((side * (exit_px[exit_idx] / entry_px[entry] - 1) * 1e4).tolist())
    return _summary(SWEEPS, delays, hold_ms, counts, outcomes, reason, eligible)
