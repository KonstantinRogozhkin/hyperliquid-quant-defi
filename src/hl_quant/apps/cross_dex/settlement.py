"""Cross-DEX tick settlement: equity, NAV-guard bookkeeping, idle-cash sweep, tick row and atomic commit."""

from __future__ import annotations

import math
from typing import Any

from hl_quant.apps.cross_dex.context import CrossDexTick
from hl_quant.apps.cross_dex.pricing import _pair_gross_notional_usd
from hl_quant.common.num import as_float
from hl_quant.portfolio.reserve_sweep import apply_idle_cash_reserve_sweep_to_state
from hl_quant.storage.paper_ledger import commit_paper_tick


def settle_tick(
    tick: CrossDexTick,
    *,
    prev_swept: float,
    last_idle_ms: int,
    opened_coins: list[str],
    gated_stats: dict[str, int],
    markets_scanned: dict[str, int],
) -> dict[str, Any]:
    """Update portfolio equity, persist state / tick / trades atomically and build the tick result."""
    state = tick.state
    cfg = tick.cfg
    state_dir = tick.state_dir
    ts_ms = tick.ts_ms
    prev_ms = tick.prev_ms
    prev_risk_ms = tick.prev_risk_ms
    exit_only = tick.exit_only
    dt_hours = tick.dt_hours
    positions = tick.positions
    trade_rows = tick.trade_rows
    eff_idle_apr_pct = tick.eff_idle_apr_pct
    tick_funding_usd = tick.tick_funding_usd
    tick_basis_mtm_usd = tick.tick_basis_mtm_usd
    tick_costs_usd = tick.tick_costs_usd
    tick_idle_yield_usd = tick.tick_idle_yield_usd
    nav_guard_triggered = tick.nav_guard_triggered
    nav_guard_reason = tick.nav_guard_reason
    nav_guard_pending = tick.nav_guard_pending
    nav_guard_pending_ret = tick.nav_guard_pending_ret
    tick_net_pnl = tick_funding_usd + tick_basis_mtm_usd + tick_idle_yield_usd - tick_costs_usd
    raw_eq_xd = as_float(state.get("equity_usd"), cfg.starting_capital_usd) + tick_net_pnl
    state["equity_usd"] = round(raw_eq_xd, 4) if math.isfinite(raw_eq_xd) else round(as_float(state.get("equity_usd"), cfg.starting_capital_usd), 4)
    state["cum_funding_usd"] = round(float(state["cum_funding_usd"]) + tick_funding_usd, 4)
    state["cum_basis_mtm_usd"] = round(float(state["cum_basis_mtm_usd"]) + tick_basis_mtm_usd, 4)
    state["cum_costs_usd"] = round(float(state["cum_costs_usd"]) + tick_costs_usd, 4)
    if exit_only:
        state["last_risk_check_ms"] = prev_risk_ms if nav_guard_triggered else ts_ms
    else:
        state["last_tick_ms"] = prev_ms if nav_guard_triggered else ts_ms
    state["last_clamped_ms"] = ts_ms if nav_guard_triggered else 0
    state["nav_guard_triggered"] = nav_guard_triggered
    state["nav_guard_reason"] = nav_guard_reason
    state["nav_guard_pending_ms"] = nav_guard_pending
    state["nav_guard_pending_ret_pct"] = nav_guard_pending_ret
    state["positions"] = positions
    # Mark-to-liquidation NAV: what the book is worth if every open pair were closed now.
    est_exit_total = sum(as_float(p.get("est_exit_cost_usd"), 0.0) for p in positions.values())
    state["est_exit_costs_usd"] = round(est_exit_total, 4)
    state["liquidation_equity_usd"] = round(as_float(state.get("equity_usd"), cfg.starting_capital_usd) - est_exit_total, 4)
    gross_notional_usd = round(sum(_pair_gross_notional_usd(p) for p in positions.values()), 2)
    locked_margin_after = round(
        sum(
            _pair_gross_notional_usd(p) / max(as_float(p.get("per_leg_leverage"), cfg.per_leg_leverage), 1.0)
            for p in positions.values()
        ),
        2,
    )
    gross_leverage = round(gross_notional_usd / max(as_float(state.get("equity_usd"), cfg.starting_capital_usd), 1.0), 3)
    state["gross_notional_usd"] = gross_notional_usd
    state["margin_locked_usd"] = locked_margin_after
    state["gross_leverage"] = gross_leverage
    apply_idle_cash_reserve_sweep_to_state(
        state,
        now_ms=ts_ms,
        locked_capital_usd=locked_margin_after,
        equity_usd=float(state["equity_usd"]),
        reserve_apr_pct=eff_idle_apr_pct,
        tick_reserve_yield_usd=tick_idle_yield_usd,
        has_open_positions=bool(positions),
        margin_buffer_share=cfg.margin_buffer_share,
        prev_swept_usd=prev_swept,
        prev_last_idle_ms=last_idle_ms,
        signal_triggered=bool(opened_coins),
        nav_guard_triggered=nav_guard_triggered,
        enabled=True,
    )

    tick_row = {
        "ts_ms": ts_ms,
        "dt_hours": round(dt_hours, 3),
        "equity_usd": state["equity_usd"],
        "liquidation_equity_usd": state["liquidation_equity_usd"],
        "active_pairs": len(positions),
        "gross_notional_usd": gross_notional_usd,
        "gross_leverage": gross_leverage,
        "idle_cash_usd": state["idle_cash_usd"],
        "swept_treasury_usd": state["swept_treasury_usd"],
        "tick_funding_usd": round(tick_funding_usd, 4),
        "tick_basis_mtm_usd": round(tick_basis_mtm_usd, 4),
        "tick_costs_usd": round(tick_costs_usd, 4),
        "tick_reserve_yield_usd": round(tick_idle_yield_usd, 4),
        "tick_idle_yield_usd": round(tick_idle_yield_usd, 4),
        "tick_net_pnl_usd": round(tick_net_pnl, 4),
        "opened_count": len(opened_coins),
        "closed_count": sum(1 for t in trade_rows if t["action"] == "CLOSE"),
        "nav_guard_triggered": nav_guard_triggered,
    }
    from hl_quant.diagnostics.telemetry.recording import stamp_strategy_tick_artifacts

    stamp_strategy_tick_artifacts(state, trade_rows, cfg=cfg, ts_ms=ts_ms, tick_rows=[tick_row])
    commit_paper_tick(state_dir, state, ticks=[tick_row], trades=trade_rows, json_default=None)

    return {
        "status": "ok",
        "tick": tick_row,
        "state": state,
        "trades": trade_rows,
        "gated_stats": gated_stats,
        "markets_scanned": markets_scanned,
    }
