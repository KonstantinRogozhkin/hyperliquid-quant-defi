from __future__ import annotations

from hl_quant.alpha.carry.spot_perp.sizing import _pos_net_equity
from hl_quant.apps.spot_perp.context import SpotTick
from hl_quant.apps.spot_perp.valuation import NavDecision, SpotBook
from hl_quant.common.num import as_float
from hl_quant.autopilot.treasury import apply_treasury_auto_sweep_to_state, compute_treasury_auto_sweep


def sweep_idle_cash(*, tick: SpotTick, book: SpotBook, nav: NavDecision) -> None:
    # 5b. Smart Idle-Cash HLP Auto-Sweep (zero entry fee; respects hot margin buffer & 4-day lockup cap)
    if tick.cfg.enable_idle_hlp_sweep and not book.nav_guard_triggered:
        post_deployed_eq = sum(
            _pos_net_equity(p, include_boros=(p.get("rate_mode") == "boros_fixed")) for p in book.positions.values()
        )
        post_eq = round(post_deployed_eq + book.hlp_usd + book.free_cash, 2)
        hot_buf = post_eq * max(tick.cfg.min_cash_buffer_share, tick.cfg.idle_sweep_hot_cash_share)
        min_hlp = post_eq * min(tick.cfg.hlp_reserve_share, tick.cfg.idle_sweep_max_hlp_share)
        max_hlp = post_eq * max(tick.cfg.hlp_reserve_share, tick.cfg.idle_sweep_max_hlp_share)
        desired_hlp = min(max_hlp, max(min_hlp, post_eq - post_deployed_eq - hot_buf))
        if abs(desired_hlp - book.hlp_usd) / max(post_eq, 1.0) > 0.02:
            delta_sweep = desired_hlp - book.hlp_usd
            if tick.entries_halted and delta_sweep > 0:
                pass  # a halted book, like the halted fund, adds nothing to HLP
            elif delta_sweep > 0 and book.free_cash - delta_sweep >= post_eq * tick.cfg.min_cash_buffer_share:
                book.hlp_usd = round(book.hlp_usd + delta_sweep, 4)
                book.free_cash = round(book.free_cash - delta_sweep, 4)
            elif delta_sweep < 0:
                book.hlp_usd = round(book.hlp_usd + delta_sweep, 4)
                book.free_cash = round(book.free_cash - delta_sweep, 4)

    # 5c. F4: Unified Treasury / Tier-0 Lending Auto-Sweep beyond <=10% margin buffer (100% when 0 positions)
    if not book.nav_guard_triggered:
        if tick.cfg.enable_treasury_auto_sweep or tick.cfg.enable_idle_hlp_sweep:
            if book.free_cash < 0.0:
                nav.swept_usd = 0.0
                tick.state["free_cash_usd"] = round(book.free_cash, 4)
                tick.state["margin_buffer_usd"] = 0.0
                tick.state["swept_treasury_usd"] = 0.0
                tick.state["swept_to_treasury_usd"] = 0.0
                tick.state["pooled_treasury_usd"] = 0.0
                tick.state["in_centralized_treasury"] = False
                tick.state["capital_pullback_on_signal"] = any(t["action"] == "OPEN" for t in book.trade_rows)
                tick.state["capital_pulled_back_usd"] = round(book.swept_prev, 4) if book.swept_prev > 0 else 0.0
                tick.state["treasury_lending_apr_pct"] = round(max(0.0, float(book.reserve_apr_pct)), 2)
                if book.tick_idle_yield_usd > 0.0:
                    prev_idle_yield = max(0.0, as_float(tick.state.get("cum_idle_yield_usd")))
                    new_idle_yield = round(prev_idle_yield + book.tick_idle_yield_usd, 4)
                    tick.state["cum_idle_yield_usd"] = new_idle_yield
                    tick.state["cum_tier0_lending_yield_usd"] = round(
                        max(new_idle_yield, as_float(tick.state.get("cum_tier0_lending_yield_usd"))), 4
                    )
            else:
                locked_capital_usd = sum(
                    _pos_net_equity(p, include_boros=(p.get("rate_mode") == "boros_fixed"))
                    for p in book.positions.values()
                )
                pre_sweep_eq = locked_capital_usd + book.hlp_usd + book.free_cash
                eff_sweep_buf_share = (
                    min(0.10, tick.cfg.min_cash_buffer_share, tick.cfg.treasury_margin_buffer_share)
                    if tick.cfg.enable_idle_hlp_sweep
                    else min(0.10, tick.cfg.treasury_margin_buffer_share)
                )
                sweep_res = compute_treasury_auto_sweep(
                    equity_usd=pre_sweep_eq,
                    locked_capital_usd=locked_capital_usd,
                    open_positions_count=len(book.positions),
                    margin_buffer_share=eff_sweep_buf_share,
                    prev_swept_treasury_usd=book.swept_prev,
                    hlp_reserve_usd=book.hlp_usd,
                    lending_apr_pct=book.reserve_apr_pct,
                    dt_hours=0.0,
                    accrue_yield=False,
                    signal_triggered=any(t["action"] == "OPEN" for t in book.trade_rows),
                )
                apply_treasury_auto_sweep_to_state(tick.state, sweep_res, tick_idle_yield_usd=book.tick_idle_yield_usd)
                book.free_cash = sweep_res.free_cash_usd
                nav.swept_usd = sweep_res.swept_treasury_usd
                tick.state["swept_treasury_usd"] = round(nav.swept_usd, 4)
                tick.state["swept_to_treasury_usd"] = round(nav.swept_usd, 4)
                tick.state["pooled_treasury_usd"] = round(nav.swept_usd, 4)
        else:
            nav.swept_usd = 0.0
            tick.state["swept_treasury_usd"] = 0.0
            tick.state["swept_to_treasury_usd"] = 0.0
            tick.state["pooled_treasury_usd"] = 0.0
            tick.state["in_centralized_treasury"] = False
