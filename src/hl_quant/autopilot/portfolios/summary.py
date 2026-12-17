"""Read-side health of the fund's virtual portfolios for ``/overview`` and ``/metrics``.

The portfolio job writes ``hl_portfolios/last_run.json`` once per fund tick (see :mod:`.runner`) and
each portfolio keeps its own ``state.json``. This module joins the two into one small record per
portfolio, so a failed or stalled portfolio is visible next to the primary fund.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from hl_quant.common.io import dict_or_empty, read_json_safe
from hl_quant.common.num import opt_finite_float
from hl_quant.common.portfolio_store import PORTFOLIOS_DIR, is_portfolio_id, portfolio_store


def _round(value: float | None, digits: int) -> float | None:
    return None if value is None else round(value, digits)


def fund_portfolios_summary(data_root: Path) -> dict[str, Any] | None:
    """``{"last_run_ms", "portfolios": {id: {...}}}`` or ``None`` before the first portfolio run.

    Only portfolios of the last run are listed: a portfolio that was disabled since then drops out
    instead of turning stale.
    """
    root = Path(data_root) / PORTFOLIOS_DIR
    last_run = read_json_safe(root / "last_run.json")
    if not isinstance(last_run, dict):
        return None
    portfolios: dict[str, Any] = {}
    for pid, raw in dict_or_empty(last_run.get("portfolios")).items():
        if not is_portfolio_id(str(pid)):
            continue
        run = dict_or_empty(raw)
        state = dict_or_empty(portfolio_store(data_root, str(pid)).read_state())
        start = opt_finite_float(state.get("starting_capital_usd"))
        equity = opt_finite_float(state.get("net_equity_usd"))
        if equity is None:
            equity = opt_finite_float(run.get("net_equity_usd"))
        net_return = opt_finite_float(state.get("net_return_pct"))
        if net_return is None and equity is not None and start:
            net_return = (equity / start - 1.0) * 100.0
        share = opt_finite_float(state.get("net_share_price"))
        hwm = opt_finite_float(state.get("hwm_net_share_price"))
        below_hwm = (share / hwm - 1.0) * 100.0 if share is not None and hwm and hwm > 0.0 else None
        last_tick_ms = opt_finite_float(state.get("last_tick_ms")) or opt_finite_float(run.get("last_tick_ms"))
        portfolios[str(pid)] = {
            "status": str(run.get("status") or "unknown"),
            "last_tick_ms": int(last_tick_ms) if last_tick_ms else None,
            "net_equity_usd": _round(equity, 2),
            "net_return_pct": _round(net_return, 4),
            "below_hwm_pct": _round(min(0.0, below_hwm) if below_hwm is not None else None, 4),
            "tick_seconds": _round(opt_finite_float(run.get("seconds")), 3),
        }
    ts = opt_finite_float(last_run.get("ts_ms"))
    return {"last_run_ms": int(ts) if ts else None, "portfolios": portfolios}


__all__ = ["fund_portfolios_summary"]
