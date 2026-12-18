"""Mark-to-market and funding accrual of open pairs, then the bounded NAV sanity guard."""

from __future__ import annotations

import math
from typing import Any

from hl_quant.apps.stat_arb.config import NAV_GUARD_CONFIRM_MS
from hl_quant.apps.stat_arb.context import StatArbTick
from hl_quant.autopilot.treasury import accrue_treasury_yield
from hl_quant.common.num import as_float, as_int
from hl_quant.diagnostics.telemetry.recording import update_position_excursion


def mark_positions(tk: StatArbTick) -> None:
    """1. Mark open pairs to market and accrue directional funding."""
    cfg = tk.cfg
    marks = tk.marks
    prev_idle_ms = tk.prev_idle_ms
    prev_ms = tk.prev_ms
    rates_h = tk.rates_h
    state = tk.state
    ts_ms = tk.ts_ms
    prev_equity = as_float(state.get("equity_usd"), cfg.starting_capital_usd)
    tk.prev_equity = prev_equity
    prev_swept = max(
        0.0,
        as_float(
            state.get("swept_treasury_usd"),
            as_float(state.get("swept_to_treasury_usd"), as_float(state.get("pooled_treasury_usd"), 0.0)),
        ),
    )
    tk.prev_swept = prev_swept
    # Pull back swept centralized Treasury cash into working free cash at tick start.
    tk.free_cash = as_float(state.get("free_cash_usd"), prev_equity) + prev_swept
    tk.positions = state.get("positions") or {}
    tk.pair_cooldowns_ms = {
        str(k): as_int(v, 0) for k, v in (state.get("pair_cooldowns_ms") or {}).items() if as_int(v, 0) > 0
    }
    positions_backup = {k: dict(v) for k, v in tk.positions.items()}
    tk.positions_backup = positions_backup
    dt_cap_h = 168.0 if state.get("nav_guard_pending_ms") else 24.0
    dt_hours = max(0.0, min(dt_cap_h, (ts_ms - prev_ms) / 3_600_000.0)) if prev_ms > 0 else 0.0
    idle_dt_hours = max(0.0, min(dt_cap_h, (ts_ms - prev_idle_ms) / 3_600_000.0)) if prev_idle_ms > 0 else 0.0
    tk.idle_dt_hours = idle_dt_hours

    # 1. MTM open positions & accrue directional funding
    tk.tick_mtm_usd = 0.0
    tk.tick_funding_usd = 0.0
    tk.tick_costs_usd = 0.0
    tk.tick_slippage_usd = 0.0
    trade_rows: list[dict[str, Any]] = []
    tk.trade_rows = trade_rows
    l2_cache: dict[str, Any] = {}
    tk.l2_cache = l2_cache
    for pos in tk.positions.values():
        ca = str(pos.get("coin_a") or "")
        cb_coin = str(pos.get("coin_b") or "")
        px_a = as_float(marks.get(ca), 0.0)
        px_b = as_float(marks.get(cb_coin), 0.0)
        if px_a <= 0.0 or px_b <= 0.0:
            continue
        p0_a = as_float(pos.get("last_px_a"), px_a)
        p0_b = as_float(pos.get("last_px_b"), px_b)
        sign_a = as_float(pos.get("sign_a"), 1.0)  # +1 = Long A / Short B; -1 = Short A / Long B
        ntl_a = as_float(pos.get("notional_a_usd"), cfg.slot_notional_usd)
        ntl_b = as_float(pos.get("notional_b_usd"), cfg.slot_notional_usd)
        pnl_a = sign_a * ntl_a * ((px_a - p0_a) / p0_a) if p0_a > 0 else 0.0
        pnl_b = (-sign_a) * ntl_b * ((px_b - p0_b) / p0_b) if p0_b > 0 else 0.0
        p_start = as_int(pos.get("last_accrual_ms"), prev_ms) or prev_ms
        pos_dt_h = max(0.0, min(dt_cap_h, (ts_ms - p_start) / 3_600_000.0)) if p_start > 0 else dt_hours
        fund_pnl = 0.0
        if cfg.accrue_funding and rates_h and pos_dt_h > 0.0:
            fund_a = (-sign_a) * ntl_a * as_float(rates_h.get(ca, 0.0), 0.0) * pos_dt_h
            fund_b = sign_a * ntl_b * as_float(rates_h.get(cb_coin, 0.0), 0.0) * pos_dt_h
            fund_pnl = fund_a + fund_b
        pair_pnl = pnl_a + pnl_b + fund_pnl
        if not (math.isfinite(pair_pnl) and math.isfinite(fund_pnl)):
            continue
        pos["last_accrual_ms"] = ts_ms
        pos["last_px_a"] = px_a
        pos["last_px_b"] = px_b
        pos["notional_a_usd"] = round(max(1.0, ntl_a * (px_a / p0_a)) if p0_a > 0 else ntl_a, 4)
        pos["notional_b_usd"] = round(max(1.0, ntl_b * (px_b / p0_b)) if p0_b > 0 else ntl_b, 4)
        # Preserve signed cross-margin equity contribution so negative pair MTM is never floored to 0.
        pos["margin_locked_usd"] = round(as_float(pos.get("margin_locked_usd")) + pair_pnl, 4)
        pos["hours_held"] = round(as_float(pos.get("hours_held")) + pos_dt_h, 2)
        pos["cum_funding_usd"] = round(as_float(pos.get("cum_funding_usd")) + fund_pnl, 4)
        pos["cum_pair_pnl_usd"] = round(as_float(pos.get("cum_pair_pnl_usd")) + pair_pnl, 4)
        pos["cum_price_pnl_usd"] = round(pos["cum_pair_pnl_usd"] - pos["cum_funding_usd"], 4)
        pos["net_pnl_usd"] = round(pos["cum_pair_pnl_usd"] - as_float(pos.get("cum_cost_usd")), 4)
        update_position_excursion(pos, notional_usd=0.5 * (pos["notional_a_usd"] + pos["notional_b_usd"]), pnl_usd=pos["net_pnl_usd"])
        tk.tick_mtm_usd += pair_pnl
        tk.tick_funding_usd += fund_pnl


def apply_nav_guard(tk: StatArbTick) -> None:
    """2. Clamp an anomalous NAV jump until confirmed; idle-cash yield and treasury pull-back."""
    cfg = tk.cfg
    eff_tier0_apr = tk.eff_tier0_apr
    idle_dt_hours = tk.idle_dt_hours
    positions_backup = tk.positions_backup
    prev_equity = tk.prev_equity
    prev_swept = tk.prev_swept
    state = tk.state
    ts_ms = tk.ts_ms
    # 2. NAV Sanity Guard
    raw_ret_pct = (tk.tick_mtm_usd / prev_equity * 100.0) if prev_equity > 0 else 0.0
    pending_raw = as_int(state.get("nav_guard_pending_ms"), 0)
    tk.nav_guard_pending = pending_raw if pending_raw > 0 else None
    pending_ret_raw = state.get("nav_guard_pending_ret_pct")
    pending_ret_f = as_float(pending_ret_raw, float("nan")) if pending_ret_raw is not None else float("nan")
    tk.nav_guard_pending_ret = pending_ret_f if math.isfinite(pending_ret_f) else None
    tk.nav_guard_triggered = False
    tk.nav_guard_reason = ""
    jump_exceeded = prev_equity > 0 and (
        (not math.isfinite(raw_ret_pct))
        or (cfg.max_tick_nav_jump_pct > 0.0 and abs(raw_ret_pct) > cfg.max_tick_nav_jump_pct)
    )
    if jump_exceeded and tk.nav_guard_pending is not None and ts_ms - tk.nav_guard_pending >= NAV_GUARD_CONFIRM_MS:
        confirmed = math.isfinite(raw_ret_pct) and (
            tk.nav_guard_pending_ret is None
            or (
                (raw_ret_pct * tk.nav_guard_pending_ret) > 0.0
                and abs(raw_ret_pct - tk.nav_guard_pending_ret)
                <= max(cfg.max_tick_nav_jump_pct, 0.5 * abs(tk.nav_guard_pending_ret))
            )
        )
        if confirmed:
            tk.nav_guard_reason = f"Tick NAV jump {raw_ret_pct:+.2f}% persisted; accepted"
            jump_exceeded = False
            tk.nav_guard_pending = None
            tk.nav_guard_pending_ret = None
        else:
            tk.nav_guard_pending = ts_ms
            tk.nav_guard_pending_ret = round(raw_ret_pct, 6) if math.isfinite(raw_ret_pct) else None
    elif not jump_exceeded:
        tk.nav_guard_pending = None
        tk.nav_guard_pending_ret = None
    if jump_exceeded:
        if tk.nav_guard_pending is None:
            tk.nav_guard_pending = ts_ms
        if tk.nav_guard_pending_ret is None:
            tk.nav_guard_pending_ret = round(raw_ret_pct, 6) if math.isfinite(raw_ret_pct) else None
        tk.nav_guard_triggered = True
        tk.nav_guard_reason = (
            "Tick NAV jump non-finite"
            if not math.isfinite(raw_ret_pct)
            else f"Tick NAV jump {raw_ret_pct:+.2f}% exceeded +/-{cfg.max_tick_nav_jump_pct:.1f}% guard"
        )
        state["nav_guard_triggers"] = as_int(state.get("nav_guard_triggers"), 0) + 1
        tk.positions = positions_backup
        tk.tick_mtm_usd = 0.0
        tk.tick_funding_usd = 0.0

    # 3. Exits (cross-margin liquidation, max hold, time-stop, stop-z, mean reversion, cointegration/vol-jump)
    tk.tick_idle_yield = 0.0
    if not tk.nav_guard_triggered and cfg.enable_treasury_auto_sweep:
        tk.tick_idle_yield = round(
            accrue_treasury_yield(prev_swept, eff_tier0_apr, idle_dt_hours),
            6,
        )
        if tk.tick_idle_yield > 0.0:
            tk.free_cash = round(tk.free_cash + tk.tick_idle_yield, 6)
    closed_this_tick: set[str] = set()
    tk.closed_this_tick = closed_this_tick
    opened_this_tick: list[str] = []
    tk.opened_this_tick = opened_this_tick
