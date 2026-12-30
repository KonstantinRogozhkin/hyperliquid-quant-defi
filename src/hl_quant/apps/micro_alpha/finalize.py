"""End of tick: equity, Tier-0 sweep, drawdown, tick row and atomic commit."""

from __future__ import annotations

from typing import Any

from hl_quant.apps.micro_alpha.accounting import (
    _compute_locked_margin_usd,
    _int_safe,
    _update_dd_and_leverage,
    build_summary,
    compute_sharpe_ex_outliers,
)
from hl_quant.apps.micro_alpha.config import FILL_ACTIONS
from hl_quant.apps.micro_alpha.context import MicroAlphaTick
from hl_quant.autopilot.treasury import apply_treasury_auto_sweep_to_state, compute_treasury_auto_sweep
from hl_quant.common.num import as_float
from hl_quant.storage.paper_ledger import commit_paper_tick


def finalize_tick(tk: MicroAlphaTick) -> dict[str, Any]:
    """6. Settle equity, idle-cash sweep and drawdown, then commit the ledger atomically."""
    bounce_closed = tk.bounce_closed
    bounce_opened = tk.bounce_opened
    cfg = tk.cfg
    closed_returns_bps = tk.closed_returns_bps
    closed_unhedged_betas = tk.closed_unhedged_betas
    clusters = tk.clusters
    coin_loss_cooldowns = tk.coin_loss_cooldowns
    dt_hours = tk.dt_hours
    funding_micro = tk.funding_micro
    last_idle_ms = tk.last_idle_ms
    nav_guard_pending = tk.nav_guard_pending
    nav_guard_pending_ret = tk.nav_guard_pending_ret
    nav_guard_reason = tk.nav_guard_reason
    nav_guard_triggered = tk.nav_guard_triggered
    positions = tk.positions
    prev_ms = tk.prev_ms
    prev_swept = tk.prev_swept
    reserve_apr_pct = tk.reserve_apr_pct
    reserve_sweep_enabled = tk.reserve_sweep_enabled
    seen_settlements = tk.seen_settlements
    settlement_opened = tk.settlement_opened
    settlement_positions = tk.settlement_positions
    settlement_trades = tk.settlement_trades
    snap_obs_ms = tk.snap_obs_ms
    state = tk.state
    state_dir = tk.state_dir
    tick_bounce_pnl_usd = tk.tick_bounce_pnl_usd
    tick_costs_usd = tk.tick_costs_usd
    tick_funding_usd = tk.tick_funding_usd
    tick_hedge_pnl_usd = tk.tick_hedge_pnl_usd
    tick_reserve_yield_usd = tk.tick_reserve_yield_usd
    tick_settlement_capture_usd = tk.tick_settlement_capture_usd
    tick_settlement_price_pnl_usd = tk.tick_settlement_price_pnl_usd
    trade_rows = tk.trade_rows
    ts_ms = tk.ts_ms
    # 6. Finalize equity, Tier-0 idle-cash sweep, drawdown, and persist atomically
    tick_net_pnl = (
        tick_funding_usd + tick_settlement_price_pnl_usd + tick_bounce_pnl_usd + tick_reserve_yield_usd - tick_costs_usd
    )
    final_equity = round(as_float(state.get("equity_usd"), cfg.starting_capital_usd) + tick_net_pnl, 4)
    state["equity_usd"] = final_equity
    state["cum_funding_usd"] = round(as_float(state.get("cum_funding_usd")) + tick_funding_usd, 4)
    state["cum_settlement_price_pnl_usd"] = round(
        as_float(state.get("cum_settlement_price_pnl_usd")) + tick_settlement_price_pnl_usd, 4
    )
    state["cum_settlement_capture_usd"] = round(
        as_float(state.get("cum_settlement_capture_usd")) + tick_settlement_capture_usd, 4
    )
    state["cum_hedge_pnl_usd"] = round(as_float(state.get("cum_hedge_pnl_usd")) + tick_hedge_pnl_usd, 4)
    state["cum_bounce_pnl_usd"] = round(as_float(state.get("cum_bounce_pnl_usd")) + tick_bounce_pnl_usd, 4)
    state["cum_costs_usd"] = round(as_float(state.get("cum_costs_usd")) + tick_costs_usd, 4)
    state["settlement_trades_count"] = max(0, _int_safe(state.get("settlement_trades_count"), 0)) + settlement_trades
    state["closed_trade_returns_bps"] = closed_returns_bps[-1000:]
    state["closed_trades_count"] = max(0, _int_safe(state.get("settlement_trades_count"), 0)) + max(
        0, _int_safe(state.get("bounce_trades_count"), 0)
    )
    state["sharpe_ex_outliers"] = compute_sharpe_ex_outliers(state["closed_trade_returns_bps"])

    prev_beta_sum = max(0.0, as_float(state.get("unhedged_beta_sum_usd"), 0.0))
    prev_beta_cnt = max(0, _int_safe(state.get("unhedged_beta_samples"), 0))
    open_betas = [max(0.0, as_float(p.get("unhedged_beta_usd"), 0.0)) for p in settlement_positions.values()]
    state["open_unhedged_beta_usd"] = round(sum(open_betas) / len(open_betas), 4) if open_betas else 0.0
    if closed_unhedged_betas:
        new_beta_sum = prev_beta_sum + sum(closed_unhedged_betas)
        new_beta_cnt = prev_beta_cnt + len(closed_unhedged_betas)
        state["unhedged_beta_sum_usd"] = round(new_beta_sum, 4)
        state["unhedged_beta_samples"] = new_beta_cnt
        state["avg_unhedged_beta_usd"] = round(new_beta_sum / max(1, new_beta_cnt), 4)
    elif prev_beta_cnt > 0:
        state["avg_unhedged_beta_usd"] = round(prev_beta_sum / prev_beta_cnt, 4)
    elif open_betas:
        state["avg_unhedged_beta_usd"] = state["open_unhedged_beta_usd"]
    else:
        state["avg_unhedged_beta_usd"] = round(max(0.0, as_float(state.get("avg_unhedged_beta_usd"), 0.0)), 4)

    final_locked = _compute_locked_margin_usd(positions, settlement_positions, cfg)
    final_open_cnt = sum(1 for p in positions.values() if p.get("status") == "open") + len(settlement_positions)
    unallocated_cash = max(0.0, final_equity - final_locked)
    state["margin_locked_usd"] = round(final_locked, 2)
    state["idle_cash_usd"] = round(unallocated_cash, 2)
    state["reserve_sweep_enabled"] = bool(reserve_sweep_enabled)
    state["reserve_apr_pct"] = round(reserve_apr_pct, 2) if reserve_sweep_enabled else 0.0
    if reserve_sweep_enabled:
        post_sweep = compute_treasury_auto_sweep(
            final_equity,
            final_locked,
            final_open_cnt,
            margin_buffer_share=cfg.margin_buffer_share,
            prev_swept_treasury_usd=prev_swept,
            lending_apr_pct=reserve_apr_pct,
            dt_hours=0.0,
            accrue_yield=False,
            signal_triggered=bool(settlement_opened > 0 or bounce_opened > 0),
        )
        apply_treasury_auto_sweep_to_state(
            state,
            post_sweep,
            tick_idle_yield_usd=(0.0 if nav_guard_triggered else tick_reserve_yield_usd),
        )
        state["reserve_yield_usd"] = round(as_float(state.get("cum_idle_yield_usd")), 4)
        state["idle_cash_yield_usd"] = round(as_float(state.get("cum_idle_yield_usd")), 4)
    else:
        state["free_cash_usd"] = round(unallocated_cash, 2)
        state["swept_treasury_usd"] = 0.0
        state["swept_to_treasury_usd"] = 0.0
        state["pooled_treasury_usd"] = 0.0
        state["in_centralized_treasury"] = False
        state["treasury_lending_apr_pct"] = 0.0
        state["reserve_yield_usd"] = round(as_float(state.get("cum_idle_yield_usd")), 4)
        state["idle_cash_yield_usd"] = round(as_float(state.get("cum_idle_yield_usd")), 4)

    state["last_tick_ms"] = prev_ms if nav_guard_triggered else ts_ms
    state["last_idle_accrual_ms"] = last_idle_ms if nav_guard_triggered else ts_ms
    state["last_clamped_ms"] = ts_ms if nav_guard_triggered else 0
    state["nav_guard_triggered"] = nav_guard_triggered
    state["nav_guard_reason"] = nav_guard_reason
    state["nav_guard_pending_ms"] = nav_guard_pending
    state["nav_guard_pending_ret_pct"] = nav_guard_pending_ret
    state["positions"] = positions
    state["settlement_positions"] = settlement_positions
    state["seen_settlement_keys"] = seen_settlements[-500:]
    state["coin_loss_cooldown_until_ms"] = {k: v for k, v in coin_loss_cooldowns.items() if v > ts_ms}
    state["snapshot_observed_at_ms"] = snap_obs_ms
    _update_dd_and_leverage(state)
    summary = build_summary(state)
    state["summary"] = summary

    tick_row = {
        "ts_ms": ts_ms,
        "dt_hours": round(dt_hours, 3),
        "equity_usd": state["equity_usd"],
        "open_positions": len(positions),
        "gross_notional_usd": state["gross_notional_usd"],
        "tick_funding_usd": round(tick_funding_usd, 4),
        "tick_settlement_price_pnl_usd": round(tick_settlement_price_pnl_usd, 4),
        "tick_settlement_capture_usd": round(tick_settlement_capture_usd, 4),
        "tick_hedge_pnl_usd": round(tick_hedge_pnl_usd, 4),
        "tick_bounce_pnl_usd": round(tick_bounce_pnl_usd, 4),
        "tick_reserve_yield_usd": round(tick_reserve_yield_usd, 6),
        "tick_costs_usd": round(tick_costs_usd, 4),
        "tick_net_pnl_usd": round(tick_net_pnl, 4),
        "idle_cash_usd": state["idle_cash_usd"],
        "reserve_apr_pct": state["reserve_apr_pct"],
        "settlement_trades": settlement_trades,
        "bounce_opened": bounce_opened,
        "bounce_closed": bounce_closed,
        "nav_guard_triggered": nav_guard_triggered,
    }
    from hl_quant.diagnostics.telemetry.recording import stamp_strategy_tick_artifacts

    if any(str(row.get("action")) in FILL_ACTIONS for row in trade_rows):
        state["last_trade_ms"] = ts_ms
    stamp_strategy_tick_artifacts(state, trade_rows, cfg=cfg, ts_ms=ts_ms, tick_rows=[tick_row])
    commit_paper_tick(state_dir, state, ticks=[tick_row], trades=trade_rows, json_default=None)

    return {
        "status": "ok",
        "tick": tick_row,
        "state": state,
        "summary": summary,
        "trades": trade_rows,
        "clusters_scanned": len(clusters),
        "funding_micro_scanned": len(funding_micro),
    }
