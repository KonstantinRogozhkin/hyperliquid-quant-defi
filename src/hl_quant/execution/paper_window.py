"""What the paper book behind the Testnet orders earned over one window, from its own ledger."""

from __future__ import annotations

import pandas as pd

__all__ = ["PAPER_WINDOW_KEYS", "paper_window"]

PAPER_WINDOW_KEYS = ("paper_return_pct", "paper_funding_bps", "paper_fees_bps")


def _clock(frame: pd.DataFrame) -> str | None:
    return next((c for c in ("tick_ms", "ts_ms") if c in frame.columns), None)


def _fees_usd(trades: pd.DataFrame | None, costs_usd: float, start_ms: float, end_ms: float) -> float | None:
    """Exchange fees of the fills in ``(start_ms, end_ms]``, or ``None`` when the ledger does not tell them apart.

    The cost a book charges itself is the fee plus modelled slippage. The XS baskets store both parts of every fill;
    the other books do not, and a fee that hides slippage would be compared with a Testnet fee that has none.
    """
    if costs_usd == 0.0:
        return 0.0
    if trades is None or not {"action", "cost_usd", "entry_fee_usd", "exit_fee_usd"} <= set(trades.columns):
        return None
    clock = _clock(trades)
    if clock is None:
        return None
    rows = trades[(trades[clock].astype(float) > start_ms) & (trades[clock].astype(float) <= end_ms)]
    # A journal without some of the fills the ticks charged cannot say what their fees were.
    if abs(float(rows["cost_usd"].sum()) - costs_usd) > 0.01 + 1e-4 * len(rows):
        return None
    closing = rows["action"].isin(("CLOSE", "PARTIAL_CLOSE"))
    return float(rows.loc[closing, "exit_fee_usd"].sum() + rows.loc[~closing, "entry_fee_usd"].sum())


def paper_window(
    ticks: pd.DataFrame | None,
    trades: pd.DataFrame | None,
    *,
    start_ms: int,
    end_ms: int,
    max_align_ms: int,
) -> dict[str, float | None]:
    """Return, funding and fees of the book between its ticks nearest to ``start_ms`` and ``end_ms``.

    Both ticks must be within ``max_align_ms`` of the window's ends, so that the paper and the Testnet side measure
    the same hours. Funding and fees are signed P&L in bps of the starting equity (a fee is negative). A value the
    ledger does not hold is ``None``, never 0.
    """
    out: dict[str, float | None] = dict.fromkeys(PAPER_WINDOW_KEYS)
    if ticks is None or ticks.empty or "equity_usd" not in ticks.columns:
        return out
    clock = _clock(ticks)
    if clock is None:
        return out
    book = ticks.sort_values(clock)
    times = [int(t) for t in book[clock].astype(float)]
    starts = [(abs(t - start_ms), i) for i, t in enumerate(times) if t < end_ms and abs(t - start_ms) <= max_align_ms]
    ends = [(abs(t - end_ms), i) for i, t in enumerate(times) if abs(t - end_ms) <= max_align_ms]
    if not starts or not ends:
        return out
    first, last = min(starts)[1], min(ends)[1]
    equity = [float(v) for v in pd.to_numeric(book["equity_usd"], errors="coerce").fillna(0.0)]
    if last <= first or equity[first] <= 0.0 or times[last] <= times[first]:
        return out
    out["paper_return_pct"] = round((equity[last] / equity[first] - 1.0) * 100.0, 4)
    held = book.iloc[first + 1 : last + 1]
    if "tick_funding_usd" in held.columns:
        out["paper_funding_bps"] = round(float(held["tick_funding_usd"].sum()) / equity[first] * 1e4, 2)
    if "tick_costs_usd" in held.columns:
        fees = _fees_usd(trades, float(held["tick_costs_usd"].sum()), times[first], times[last])
        out["paper_fees_bps"] = None if fees is None else round(-fees / equity[first] * 1e4, 2)
    return out
