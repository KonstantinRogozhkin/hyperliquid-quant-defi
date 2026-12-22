"""Equity basis shared by portfolio tick comparisons and their live overlays."""

from __future__ import annotations

from typing import Any

from hl_quant.autopilot.portfolios.excess import track_totals
from hl_quant.hl_analytics_risk import _with_inception_anchor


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
    dates: list[str], gross: list[float], net: list[float] | None,
) -> tuple[list[str], list[float], list[float] | None]:
    """Only prepend the synthetic prior-day anchor when fewer than two daily points exist."""
    if len(dates) < 2:
        return _with_inception_anchor(dates, gross, net)
    return dates, gross, net


def virtual_excess_pct(own: dict[str, Any] | None, start_cap: float | None) -> float | None:
    """Compute exact virtual portfolio excess (%) over Tier-0 from its tick ledger."""
    if own is None or own.get("ticks") is None or not start_cap or start_cap <= 0.0:
        return None
    totals = track_totals(own["ticks"], start_cap)
    return (totals["excess_usd"] / start_cap) * 100.0 if totals is not None else None
