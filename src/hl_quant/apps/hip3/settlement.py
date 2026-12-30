"""End of tick: equity, exit-cost liquidation NAV, margin utilization, atomic persist."""

from __future__ import annotations

from datetime import datetime, timezone
import math
from typing import Any

from hl_quant.apps.hip3.context import Hip3Tick
from hl_quant.apps.hip3.pricing import _pair_gross_notional_usd, _pos_has_rfq_leg
from hl_quant.common.num import as_float
from hl_quant.portfolio.reserve_sweep import apply_idle_cash_reserve_sweep_to_state
from hl_quant.storage.paper_ledger import commit_paper_tick


def settle_tick(tk: Hip3Tick) -> dict[str, Any]:
    """5. Update equity and the state, write the tick row and commit the ledger atomically."""
    admission = tk.admission
    cfg = tk.cfg
    dt_hours = tk.dt_hours
    eff_idle_apr_pct = tk.eff_idle_apr_pct
    exit_only = tk.exit_only
    gated_stats = tk.gated_stats
    last_idle_ms = tk.last_idle_ms
    live_markets = tk.live_markets
    nav_guard_pending = tk.nav_guard_pending
    nav_guard_pending_ret = tk.nav_guard_pending_ret
    nav_guard_reason = tk.nav_guard_reason
    nav_guard_triggered = tk.nav_guard_triggered
    ny_session = tk.ny_session
    opened_symbols = tk.opened_symbols
    opps = tk.opps
    positions = tk.positions
    prev_ms = tk.prev_ms
    prev_risk_ms = tk.prev_risk_ms
    prev_swept = tk.prev_swept
    protective_until = tk.protective_until
    reentry_pending = tk.reentry_pending
    state = tk.state
    state_dir = tk.state_dir
    tick_basis_mtm_usd = tk.tick_basis_mtm_usd
    tick_costs_usd = tk.tick_costs_usd
    tick_funding_usd = tk.tick_funding_usd
    tick_idle_yield_usd = tk.tick_idle_yield_usd
    trade_rows = tk.trade_rows
    ts_ms = tk.ts_ms
    # 5. Update portfolio equity, exit-cost liquidation NAV, split-margin utilization, and persist atomically
    for p in positions.values():
        s_q = as_float(p.get("short_qty"), 0.0)
        l_q = as_float(p.get("long_qty"), 0.0)
        s_px = as_float(p.get("last_short_px"), 0.0)
        l_px = as_float(p.get("last_long_px"), 0.0)
        cur_leg_ntl = (
            0.5 * (s_q * s_px + l_q * l_px)
            if (s_q > 0 and l_q > 0 and s_px > 0 and l_px > 0)
            else as_float(p.get("leg_notional_usd"), 0.0)
        )
        alo_exit_adv_final = (
            as_float(p.get("entry_alo_adverse_bps"), 0.0)
            if (cfg.alo_adverse_selection_half_spread_mult > 0.0 or _pos_has_rfq_leg(p))
            else 0.0
        )
        est_exit_bps = (
            (as_float(p.get("entry_fee_bps"), 0.6) + alo_exit_adv_final)
            if cfg.use_alo_maker_active
            else (
                max(
                    as_float(p.get("entry_fee_bps"), 1.8),
                    1.8 if p.get("both_growth_mode", True) else 9.0,
                )
                + as_float(p.get("entry_l2_slip_bps"), 2.0)
            )
        )
        est_exit_usd = round(cur_leg_ntl * est_exit_bps * 1e-4, 4)
        p["est_exit_cost_usd"] = est_exit_usd
        p["liquidation_net_pnl_usd"] = round(as_float(p.get("net_pnl_usd"), 0.0) - est_exit_usd, 4)

    tick_net_pnl = tick_funding_usd + tick_basis_mtm_usd + tick_idle_yield_usd - tick_costs_usd
    raw_new_equity = as_float(state.get("equity_usd"), cfg.starting_capital_usd) + tick_net_pnl
    new_equity = round(raw_new_equity, 4) if math.isfinite(raw_new_equity) else round(as_float(state.get("equity_usd"), cfg.starting_capital_usd), 4)
    est_exit_costs_usd = round(sum(as_float(p.get("est_exit_cost_usd"), 0.0) for p in positions.values()), 4)
    liquidation_equity_usd = round(new_equity - est_exit_costs_usd, 4)
    start_cap = as_float(state.get("starting_capital_usd"), cfg.starting_capital_usd)
    margin_locked = round(sum(as_float(p.get("margin_locked_usd"), 0.0) for p in positions.values()), 2)
    margin_util = round((margin_locked / new_equity) * 100.0, 2) if new_equity > 0 else 0.0
    net_delta_total = round(sum(as_float(p.get("net_delta_usd"), 0.0) for p in positions.values()), 2)

    gross_notional_usd = round(sum(_pair_gross_notional_usd(p) for p in positions.values()), 2)
    gross_leverage = round(gross_notional_usd / max(new_equity, 1.0), 3)

    state["equity_usd"] = new_equity
    state["est_exit_costs_usd"] = est_exit_costs_usd
    state["liquidation_equity_usd"] = liquidation_equity_usd
    state["return_pct"] = round(((new_equity / start_cap) - 1.0) * 100.0, 4) if start_cap > 0 else 0.0
    state["gross_notional_usd"] = gross_notional_usd
    state["gross_leverage"] = gross_leverage
    state["margin_locked_usd"] = margin_locked
    state["margin_utilization_pct"] = margin_util
    state["net_delta_usd"] = net_delta_total
    state["cum_funding_usd"] = round(float(state["cum_funding_usd"]) + tick_funding_usd, 4)
    state["cum_basis_mtm_usd"] = round(float(state["cum_basis_mtm_usd"]) + tick_basis_mtm_usd, 4)
    state["cum_costs_usd"] = round(float(state["cum_costs_usd"]) + tick_costs_usd, 4)
    apply_idle_cash_reserve_sweep_to_state(
        state,
        now_ms=ts_ms,
        locked_capital_usd=margin_locked,
        equity_usd=new_equity,
        reserve_apr_pct=eff_idle_apr_pct,
        tick_reserve_yield_usd=tick_idle_yield_usd,
        has_open_positions=bool(positions),
        margin_buffer_share=cfg.margin_buffer_share,
        prev_swept_usd=prev_swept,
        prev_last_idle_ms=last_idle_ms,
        signal_triggered=bool(opened_symbols),
        nav_guard_triggered=nav_guard_triggered,
        enabled=True,
    )
    if exit_only:
        state["last_risk_check_ms"] = prev_risk_ms if nav_guard_triggered else ts_ms
    else:
        state["last_tick_ms"] = prev_ms if nav_guard_triggered else ts_ms
    state["last_clamped_ms"] = ts_ms if nav_guard_triggered else 0
    state["nav_guard_triggered"] = nav_guard_triggered
    state["nav_guard_reason"] = nav_guard_reason
    state["nav_guard_pending_ms"] = nav_guard_pending
    state["nav_guard_pending_ret_pct"] = nav_guard_pending_ret
    state["observed_at_utc"] = datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    state["ny_session"] = ny_session
    state["positions"] = positions
    if reentry_pending:
        state["reentry_requires_confirmation"] = sorted(reentry_pending)
    else:
        state.pop("reentry_requires_confirmation", None)
    if protective_until:
        state["protective_reentry_until_ms"] = dict(sorted(protective_until.items()))
    else:
        state.pop("protective_reentry_until_ms", None)

    tick_row = {
        "ts_ms": ts_ms,
        "ny_session": ny_session,
        "dt_hours": round(dt_hours, 3),
        "equity_usd": new_equity,
        "liquidation_equity_usd": liquidation_equity_usd,
        "active_pairs": len(positions),
        "gross_notional_usd": gross_notional_usd,
        "gross_leverage": gross_leverage,
        "margin_locked_usd": margin_locked,
        "margin_utilization_pct": margin_util,
        "net_delta_usd": net_delta_total,
        "idle_cash_usd": state["idle_cash_usd"],
        "swept_treasury_usd": state["swept_treasury_usd"],
        "tick_funding_usd": round(tick_funding_usd, 4),
        "tick_basis_mtm_usd": round(tick_basis_mtm_usd, 4),
        "tick_costs_usd": round(tick_costs_usd, 4),
        "tick_reserve_yield_usd": round(tick_idle_yield_usd, 4),
        "tick_idle_yield_usd": round(tick_idle_yield_usd, 4),
        "tick_net_pnl_usd": round(tick_net_pnl, 4),
        "opened_count": len(opened_symbols),
        "closed_count": sum(1 for t in trade_rows if t["action"] == "CLOSE"),
        "nav_guard_triggered": nav_guard_triggered,
    }
    from hl_quant.diagnostics.telemetry.recording import stamp_strategy_tick_artifacts

    eff_cfg = admission.config if admission else cfg
    stamp_strategy_tick_artifacts(
        state,
        trade_rows,
        cfg=eff_cfg.to_dict() if hasattr(eff_cfg, "to_dict") else eff_cfg,
        ts_ms=ts_ms,
        tick_rows=[tick_row],
    )
    # Append Parquet ledgers BEFORE committing state.json so a mid-write SIGTERM/error retries cleanly.
    commit_paper_tick(state_dir, state, ticks=[tick_row], trades=trade_rows)

    return {
        "status": "ok",
        "tick": tick_row,
        "state": state,
        "trades": trade_rows,
        "gated_stats": gated_stats,
        "markets_scanned": len(live_markets),
        "opps_evaluated": len(opps),
    }
