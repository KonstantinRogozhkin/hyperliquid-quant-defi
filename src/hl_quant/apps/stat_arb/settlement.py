"""End of tick: treasury sweep, margin, equity, state update, tick row and atomic commit."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from hl_quant.apps.stat_arb.config import pair_cluster
from hl_quant.apps.stat_arb.context import StatArbTick
from hl_quant.autopilot.treasury import apply_treasury_auto_sweep_to_state, compute_treasury_auto_sweep
from hl_quant.common.io import write_json_atomic
from hl_quant.common.num import as_float
from hl_quant.storage.paper_ledger import commit_paper_tick


def settle_tick(tk: StatArbTick) -> dict[str, Any]:
    """5. Settle the tick and commit the ledger atomically."""
    cfg = tk.cfg
    closes_map = tk.closes_map
    eff_tier0_apr = tk.eff_tier0_apr
    exit_only = tk.exit_only
    free_cash = tk.free_cash
    nav_guard_pending = tk.nav_guard_pending
    nav_guard_pending_ret = tk.nav_guard_pending_ret
    nav_guard_reason = tk.nav_guard_reason
    nav_guard_triggered = tk.nav_guard_triggered
    obs_utc = tk.obs_utc
    opened_this_tick = tk.opened_this_tick
    pair_cooldowns_ms = tk.pair_cooldowns_ms
    positions = tk.positions
    prev_equity = tk.prev_equity
    prev_idle_ms = tk.prev_idle_ms
    prev_ms = tk.prev_ms
    prev_risk_ms = tk.prev_risk_ms
    prev_swept = tk.prev_swept
    signals = tk.signals
    snap_path = tk.snap_path
    state = tk.state
    state_dir = tk.state_dir
    tick_costs_usd = tk.tick_costs_usd
    tick_funding_usd = tk.tick_funding_usd
    tick_idle_yield = tk.tick_idle_yield
    tick_mtm_usd = tk.tick_mtm_usd
    tick_slippage_usd = tk.tick_slippage_usd
    trade_rows = tk.trade_rows
    ts_ms = tk.ts_ms
    locked_total = sum(as_float(p.get("margin_locked_usd")) for p in positions.values())
    if cfg.enable_treasury_auto_sweep:
        sig_triggered = bool(opened_this_tick and prev_swept > 0.0)
        if nav_guard_triggered:
            equity_usd = round(prev_equity, 2)
            sweep = compute_treasury_auto_sweep(
                equity_usd,
                locked_total,
                len(positions),
                margin_buffer_share=cfg.treasury_margin_buffer_share,
                prev_swept_treasury_usd=prev_swept,
                lending_apr_pct=eff_tier0_apr,
                dt_hours=0.0,
                accrue_yield=False,
                signal_triggered=False,
            )
        else:
            equity_with_yield = free_cash + locked_total
            equity_usd = round(equity_with_yield, 2)
            sweep = compute_treasury_auto_sweep(
                equity_with_yield,
                locked_total,
                len(positions),
                margin_buffer_share=cfg.treasury_margin_buffer_share,
                prev_swept_treasury_usd=prev_swept,
                lending_apr_pct=eff_tier0_apr,
                dt_hours=0.0,
                accrue_yield=False,
                signal_triggered=sig_triggered,
            )
        state["equity_usd"] = equity_usd
        apply_treasury_auto_sweep_to_state(state, sweep, tick_idle_yield_usd=tick_idle_yield)
        if not nav_guard_triggered and free_cash < 0.0:
            state["free_cash_usd"] = round(free_cash, 2)
        eff_reserve_apr = round(eff_tier0_apr, 4)
    else:
        equity_usd = round(free_cash + locked_total, 2)
        state["equity_usd"] = equity_usd
        state["free_cash_usd"] = round(free_cash, 2)
        state["swept_treasury_usd"] = 0.0
        state["swept_to_treasury_usd"] = 0.0
        state["pooled_treasury_usd"] = 0.0
        state["in_centralized_treasury"] = False
        state["capital_pullback_on_signal"] = False
        state["capital_pulled_back_usd"] = 0.0
        eff_reserve_apr = 0.0

    swept_now_usd = round(max(0.0, as_float(state.get("swept_treasury_usd"))), 2)
    idle_cash_now_usd = round(max(0.0, as_float(state.get("free_cash_usd"))), 2)
    cum_reserve_yield_now = round(as_float(state.get("cum_idle_yield_usd")), 4)
    blended_reserve_apr = round((swept_now_usd / max(equity_usd, 1.0)) * eff_reserve_apr, 2) if equity_usd > 0.0 else 0.0
    open_clusters_list = sorted(
        {
            str(p.get("cluster") or pair_cluster(str(p.get("coin_a") or ""), str(p.get("coin_b") or "")))
            for p in positions.values()
            if isinstance(p, dict)
        }
    )

    gross_ntl = sum(as_float(p.get("notional_a_usd")) + as_float(p.get("notional_b_usd")) for p in positions.values())
    net_ntl = sum(
        as_float(p.get("sign_a"), 1.0) * (as_float(p.get("notional_a_usd")) - as_float(p.get("notional_b_usd")))
        for p in positions.values()
        if isinstance(p, dict)
    )
    net_delta_pct = round(net_ntl / max(equity_usd, 1.0) * 100.0, 3)

    ex_ante_beta_btc = 0.0
    if positions and equity_usd > 0.0:
        btc_series = [float(x) for x in (closes_map.get("BTC") or []) if as_float(x) > 0.0]
        if len(btc_series) >= 20:
            coin_net_ntl: dict[str, float] = {}
            for p in positions.values():
                if not isinstance(p, dict):
                    continue
                ca = str(p.get("coin_a") or "")
                cb = str(p.get("coin_b") or "")
                sa_sgn = as_float(p.get("sign_a"), 1.0)
                if ca:
                    coin_net_ntl[ca] = coin_net_ntl.get(ca, 0.0) + sa_sgn * as_float(p.get("notional_a_usd"))
                if cb:
                    coin_net_ntl[cb] = coin_net_ntl.get(cb, 0.0) - sa_sgn * as_float(p.get("notional_b_usd"))
            for coin, c_ntl in coin_net_ntl.items():
                if abs(c_ntl) <= 1e-6:
                    continue
                if coin == "BTC":
                    beta_c = 1.0
                else:
                    c_series = [float(x) for x in (closes_map.get(coin) or []) if as_float(x) > 0.0]
                    n_c = min(len(c_series), len(btc_series), 168)
                    if n_c >= 20:
                        c_arr = np.asarray(c_series[-n_c:], dtype=float)
                        b_sub = np.asarray(btc_series[-n_c:], dtype=float)
                        c_rets = np.diff(np.log(c_arr))
                        b_rets = np.diff(np.log(b_sub))
                        var_b = float(np.var(b_rets, ddof=1)) if len(b_rets) >= 2 else 0.0
                        if var_b > 1e-12:
                            cov_cb = float(np.cov(c_rets, b_rets, ddof=1)[0, 1])
                            beta_c = cov_cb / var_b if math.isfinite(cov_cb) else 1.0
                        else:
                            beta_c = 1.0
                    else:
                        beta_c = 1.0
                ex_ante_beta_btc += (c_ntl / max(equity_usd, 1.0)) * beta_c
            ex_ante_beta_btc = round(ex_ante_beta_btc, 4)

    tick_price_pnl_usd = tick_mtm_usd - tick_funding_usd
    new_cum_pair_pnl = round(as_float(state.get("cum_pair_pnl_usd")) + tick_mtm_usd, 4)
    new_cum_funding = round(as_float(state.get("cum_funding_usd")) + tick_funding_usd, 4)
    new_cum_price_pnl = round(new_cum_pair_pnl - new_cum_funding, 4)
    new_cum_costs = round(as_float(state.get("cum_costs_usd")) + tick_costs_usd, 4)
    new_last_tick_ms = prev_ms if (nav_guard_triggered or exit_only) else ts_ms
    new_last_risk_check_ms = (prev_risk_ms if nav_guard_triggered else ts_ms) if exit_only else prev_risk_ms
    start_cap_s = max(as_float(state.get("starting_capital_usd"), cfg.starting_capital_usd), 1.0)
    gross_lev_now = round(gross_ntl / max(equity_usd, 1.0), 3)
    state.update(
        {
            "positions": positions,
            "pair_cooldowns_ms": pair_cooldowns_ms,
            "margin_locked_usd": round(locked_total, 2),
            "idle_cash_usd": idle_cash_now_usd,
            "tier0_reserve_usd": swept_now_usd,
            "unallocated_cash_usd": round(idle_cash_now_usd + swept_now_usd, 2),
            "reserve_apr_pct": eff_reserve_apr,
            "reserve_yield_usd": cum_reserve_yield_now,
            "idle_cash_yield_usd": cum_reserve_yield_now,
            "tick_reserve_yield_usd": round(tick_idle_yield, 6),
            "blended_portfolio_apr_pct": blended_reserve_apr,
            "cum_pair_pnl_usd": new_cum_pair_pnl,
            "cum_price_pnl_usd": new_cum_price_pnl,
            "cum_funding_usd": new_cum_funding,
            "cum_costs_usd": new_cum_costs,
            "cum_slippage_usd": round(as_float(state.get("cum_slippage_usd")) + tick_slippage_usd, 4),
            "net_delta_pct": net_delta_pct,
            "ex_ante_beta_btc": ex_ante_beta_btc,
            "last_tick_ms": new_last_tick_ms,
            "last_risk_check_ms": new_last_risk_check_ms,
            "last_idle_accrual_ms": prev_idle_ms if nav_guard_triggered else max(prev_idle_ms, ts_ms),
            "observed_at_utc": obs_utc,
            "nav_guard_pending_ms": nav_guard_pending if nav_guard_triggered else None,
            "nav_guard_pending_ret_pct": nav_guard_pending_ret if nav_guard_triggered else None,
            "last_clamped_ms": ts_ms if nav_guard_triggered else 0,
            "summary": {
                "strategy_id": "stat_arb_paper",
                "equity_usd": equity_usd,
                "starting_capital_usd": round(start_cap_s, 2),
                "return_pct": round((equity_usd / start_cap_s - 1.0) * 100.0, 4),
                "share_price": round(equity_usd / start_cap_s, 6),
                "open_pairs": len(positions),
                "gross_leverage": gross_lev_now,
                "net_delta_pct": net_delta_pct,
                "ex_ante_beta_btc": ex_ante_beta_btc,
                "cum_pair_pnl_usd": new_cum_pair_pnl,
                "cum_price_pnl_usd": new_cum_price_pnl,
                "cum_funding_usd": new_cum_funding,
                "cum_costs_usd": new_cum_costs,
                "reserve_yield_usd": cum_reserve_yield_now,
                "last_tick_ms": new_last_tick_ms,
                "last_risk_check_ms": new_last_risk_check_ms,
                "observed_at_utc": obs_utc,
                "exit_only": bool(exit_only),
            },
            "risk_telemetry": {
                "gross_leverage": gross_lev_now,
                "open_pairs": len(positions),
                "max_open_pairs": cfg.max_slots,
                "open_clusters": open_clusters_list,
                "idle_cash_usd": idle_cash_now_usd,
                "swept_treasury_usd": swept_now_usd,
                "reserve_apr_pct": eff_reserve_apr,
                "reserve_yield_usd": cum_reserve_yield_now,
                "net_delta_pct": net_delta_pct,
                "ex_ante_beta_btc": ex_ante_beta_btc,
                "nav_guard_triggered": nav_guard_triggered,
                "nav_guard_reason": nav_guard_reason,
            },
        }
    )

    equity_changed = abs(equity_usd - prev_equity) >= 0.01
    tick_rows_out: list[dict[str, Any]] = []
    if (not exit_only) or bool(trade_rows) or (equity_changed and not nav_guard_triggered):
        tick_rows_out.append(
            {
                "tick_ms": ts_ms,
                "observed_at_utc": obs_utc,
                "equity_usd": equity_usd,
                "free_cash_usd": as_float(state.get("free_cash_usd"), 0.0),
                "swept_treasury_usd": as_float(state.get("swept_treasury_usd"), 0.0),
                "tick_idle_yield_usd": round(tick_idle_yield, 6),
                "open_pairs": len(positions),
                "gross_notional_usd": round(gross_ntl, 2),
                "gross_leverage": gross_lev_now,
                "tick_mtm_usd": round(tick_mtm_usd, 4),
                "tick_price_pnl_usd": round(tick_price_pnl_usd, 4),
                "tick_funding_usd": round(tick_funding_usd, 4),
                "tick_costs_usd": round(tick_costs_usd, 4),
                "exit_only": bool(exit_only),
                "nav_guard_triggered": nav_guard_triggered,
            }
        )
    from hl_quant.diagnostics.telemetry.recording import stamp_strategy_tick_artifacts

    stamp_strategy_tick_artifacts(state, trade_rows, cfg=cfg, ts_ms=ts_ms, tick_rows=tick_rows_out)
    if (not exit_only) or (not snap_path.is_file()):
        write_json_atomic(snap_path, {"observed_at_ms": ts_ms, "observed_at_utc": obs_utc, "signals": signals})
    commit_paper_tick(state_dir, state, ticks=tick_rows_out, trades=trade_rows)
    return {"status": "ok", "state": state, "trades_this_tick": trade_rows, "signals": signals, "exit_only": bool(exit_only)}
