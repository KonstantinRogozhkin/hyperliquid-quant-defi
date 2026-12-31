"""Bounded NAV sanity guard of the micro-alpha tick."""

from __future__ import annotations

import math

from hl_quant.apps.micro_alpha.accounting import _int_safe
from hl_quant.apps.micro_alpha.config import NAV_GUARD_CONFIRM_MS
from hl_quant.apps.micro_alpha.context import MicroAlphaTick
from hl_quant.common.num import as_float, opt_finite_float


def apply_nav_guard(tk: MicroAlphaTick) -> None:
    """3. Clamp an anomalous NAV jump until it persists for an hour: the tick's bookings are rolled back."""
    cfg = tk.cfg
    closed_returns_backup = tk.closed_returns_backup
    coin_loss_cooldowns_backup = tk.coin_loss_cooldowns_backup
    positions_backup = tk.positions_backup
    prev_ms = tk.prev_ms
    seen_settlements_backup = tk.seen_settlements_backup
    settlement_backup = tk.settlement_backup
    state = tk.state
    ts_ms = tk.ts_ms
    # 3. Bounded NAV Sanity Guard
    prev_equity = as_float(state.get("equity_usd"), cfg.starting_capital_usd)
    raw_tick_pnl = tk.tick_funding_usd + tk.tick_settlement_price_pnl_usd + tk.tick_bounce_pnl_usd + tk.tick_reserve_yield_usd
    raw_ret_pct = (raw_tick_pnl / prev_equity * 100.0) if prev_equity > 0 else 0.0
    pending_ms_f = opt_finite_float(state.get("nav_guard_pending_ms"))
    tk.nav_guard_pending = int(pending_ms_f) if (pending_ms_f is not None and pending_ms_f > 0.0) else None
    tk.nav_guard_pending_ret = opt_finite_float(state.get("nav_guard_pending_ret_pct"))
    jump_exceeded = (
        prev_ms > 0
        and prev_equity > 0
        and (
            (not math.isfinite(raw_ret_pct))
            or (cfg.max_tick_nav_jump_pct > 0.0 and abs(raw_ret_pct) > cfg.max_tick_nav_jump_pct)
        )
    )
    tk.nav_guard_triggered = False
    tk.nav_guard_reason = ""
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
            tk.nav_guard_reason = f"Tick NAV jump {raw_ret_pct:+.2f}% persisted >=1h; accepted"
            tk.nav_guard_pending = None
            tk.nav_guard_pending_ret = None
        else:
            tk.nav_guard_triggered = True
            tk.nav_guard_reason = (
                "Tick NAV jump non-finite; clamped"
                if not math.isfinite(raw_ret_pct)
                else f"NAV jump {raw_ret_pct:+.2f}% reversed vs pending {tk.nav_guard_pending_ret:+.2f}%; clamped"
            )
            tk.nav_guard_pending = ts_ms
            tk.nav_guard_pending_ret = round(raw_ret_pct, 4) if math.isfinite(raw_ret_pct) else None
    elif jump_exceeded:
        tk.nav_guard_triggered = True
        if tk.nav_guard_pending is None:
            tk.nav_guard_pending = ts_ms
            tk.nav_guard_pending_ret = round(raw_ret_pct, 4) if math.isfinite(raw_ret_pct) else None
        tk.nav_guard_reason = (
            "Tick NAV jump non-finite; clamped"
            if not math.isfinite(raw_ret_pct)
            else f"Tick NAV jump {raw_ret_pct:+.2f}% exceeds +/-{cfg.max_tick_nav_jump_pct:.1f}% guard; clamped"
        )
    else:
        tk.nav_guard_pending = None
        tk.nav_guard_pending_ret = None

    if tk.nav_guard_triggered:
        tk.positions = positions_backup
        tk.settlement_positions = settlement_backup
        tk.coin_loss_cooldowns = coin_loss_cooldowns_backup
        tk.seen_settlements = seen_settlements_backup
        tk.tick_funding_usd = 0.0
        tk.tick_settlement_price_pnl_usd = 0.0
        tk.tick_settlement_capture_usd = 0.0
        tk.tick_hedge_pnl_usd = 0.0
        tk.tick_bounce_pnl_usd = 0.0
        tk.tick_reserve_yield_usd = 0.0
        tk.tick_costs_usd = 0.0
        tk.trade_rows = []
        tk.closed_timelines = []
        tk.settlement_trades = 0
        tk.settlement_opened = 0
        tk.closed_unhedged_betas = []
        tk.closed_returns_bps = closed_returns_backup
        state["nav_guard_triggers"] = max(0, _int_safe(state.get("nav_guard_triggers"), 0)) + 1
