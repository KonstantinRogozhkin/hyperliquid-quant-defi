"""Equity basis shared by portfolio tick comparisons and their live overlays."""

from __future__ import annotations

from typing import Any


def cumulative_pnl(
    equity: float | None, net: float | None, start: float | None, return_pct: float | None,
) -> float | None:
    basis = net if net is not None else equity
    if basis is not None and start is not None and start > 0:
        return basis - start
    if basis is not None and return_pct is not None and return_pct > -100:
        return basis - basis / (1.0 + return_pct / 100.0)
    return None


def marked_return(
    equity: float | None, net: float | None, return_pct: float | None, delta: float,
) -> float | None:
    basis = net if net is not None else equity
    if not delta or basis is None or basis <= 0 or return_pct is None:
        return return_pct
    return ((1.0 + return_pct / 100.0) * (1.0 + delta / basis) - 1.0) * 100.0


def anchor_virtual_curve(
    dates: list[str],
    gross: list[float],
    net: list[float] | None,
    anchor_fn: Any,
) -> tuple[list[str], list[float], list[float] | None]:
    """Only prepend the synthetic prior-day anchor when fewer than two daily points exist."""
    if len(dates) < 2:
        return anchor_fn(dates, gross, net)
    return dates, gross, net
