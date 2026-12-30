from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from hl_quant.alpha.carry import lifecycle as lc
from hl_quant.alpha.carry.cex_dex.models import NAV_GUARD_CONFIRM_MS
from hl_quant.alpha.carry.cex_dex.spreads import (
    _count_discrete_settlements,
    _hours_to_upcoming_cex_settlement,
    settles_hourly,
)
from hl_quant.apps.cex_dex.context import PairMarket, PairTick
from hl_quant.apps.cex_dex.funding import (
    _fetch_cex_settled_funding_events,
    _fetch_hl_settled_funding_events,
    _resolve_discrete_coupon_sum,
)
from hl_quant.common.num import as_float, as_int
from hl_quant.autopilot.reserve_yield import accrue_idle_cash_reserve_yield
from hl_quant.hl_telemetry_diagnostics import update_position_excursion
from hl_quant.portfolio.accounting import TickPnl


def cex_leg_is_liquidated(pos: dict[str, Any]) -> bool:
    cex_mmr = as_float(pos.get("cex_mmr")) or lc.FALLBACK_LEG_MMR
    return as_float(pos.get("cex_margin_usd")) <= as_float(pos.get("cex_notional_usd")) * cex_mmr


def liquidation_relief_usd(pos: dict[str, Any]) -> float:
    """What a forced close adds to the book beyond the marks of both legs.

    A negative margin is the venue's loss. What is left above zero is the venue's too: a centralized exchange takes the
    position over at its bankruptcy price and puts the rest of the margin into its insurance fund.
    """
    cex_margin = as_float(pos.get("cex_margin_usd"))
    return max(0.0, -as_float(pos.get("hl_margin_usd"))) - (cex_margin if cex_leg_is_liquidated(pos) else 0.0)


@dataclass(slots=True)
class PairBook:
    dt_hours: float
    dt_cap_h: float
    prev_equity: float
    positions: dict[str, dict[str, Any]]
    prev_swept: float
    last_idle_ms: int
    eff_idle_apr_pct: float
    tick_idle_yield_usd: float
    free_cash: float
    spread_streaks: dict[str, Any]
    trade_rows: list[dict[str, Any]]
    tick_funding_usd: float
    tick_basis_mtm_usd: float
    tick_costs_usd: float
    nav_guard_triggered: bool
    nav_guard_reason: str
    nav_guard_pending: int | None
    nav_guard_pending_ret: float | None
    closed_this_tick: set[str]


def awaits_settlement(pos: dict[str, Any], *, tick: PairTick) -> bool:
    """A soft exit or a rotation of the pair waits while its own CEX leg settles within 1.5 hours."""
    interval_h = as_float(pos.get("cex_funding_interval_hours"), 8.0)
    if not tick.cfg.enforce_cex_settlement_clock or settles_hourly(str(pos.get("cex_venue") or ""), interval_h):
        return False
    next_ms = as_int(pos.get("cex_next_funding_ms"), 0)
    return _hours_to_upcoming_cex_settlement(tick.ts_ms, next_funding_ms=next_ms, interval_hours=interval_h) <= 1.5


def mark_pairs(
    *,
    settled_funding_fetcher: Callable[[str, str, int, int], list[tuple[int, float]]] | None,
    tick: PairTick,
    market: PairMarket,
) -> PairBook:
    dt_cap_h = 168.0 if tick.state.get("nav_guard_pending_ms") else 24.0
    dt_hours = max(0.0, min(dt_cap_h, (tick.ts_ms - tick.prev_ms) / 3_600_000.0)) if tick.prev_ms > 0 else 0.0
    prev_equity = as_float(tick.state.get("equity_usd"), tick.cfg.starting_capital_usd)
    positions: dict[str, dict[str, Any]] = tick.state.get("positions") or {}
    positions_backup = {k: dict(v) for k, v in positions.items()}
    prev_swept = as_float(tick.state.get("swept_treasury_usd"), as_float(tick.state.get("swept_to_treasury_usd"), 0.0))
    locked_start = sum(as_float(p.get("margin_locked_usd")) for p in positions.values())
    liquid_cash_prev = prev_equity - locked_start
    idle_accrual = accrue_idle_cash_reserve_yield(
        tick.state,
        now_ms=tick.ts_ms,
        locked_capital_usd=locked_start,
        equity_usd=prev_equity,
        reserve_apr_pct=tick.cfg.idle_cash_lending_apr_pct,
        data_root=tick.state_dir.parent,
        has_open_positions=bool(positions),
        margin_buffer_share=tick.cfg.min_cash_buffer_share,
        dt_cap_hours=dt_cap_h,
        prev_tick_ms=tick.prev_ms,
        enabled=True,
    )
    last_idle_ms = int(idle_accrual["last_idle_accrual_ms"])
    eff_idle_apr_pct = float(idle_accrual["reserve_apr_pct"])
    tick_idle_yield_usd = float(idle_accrual["tick_reserve_yield_usd"])
    free_cash_prev = liquid_cash_prev
    free_cash = round(liquid_cash_prev + tick_idle_yield_usd, 4)
    spread_streaks: dict[str, Any] = tick.state.get("spread_streaks") or {}
    trade_rows: list[dict[str, Any]] = []

    tick_funding_usd = 0.0
    tick_basis_mtm_usd = 0.0
    tick_costs_usd = 0.0
    nav_guard_triggered = False
    nav_guard_reason = ""

    # 1. Mark-to-market open positions & accrue directional funding
    for coin, pos in positions.items():
        v = str(pos.get("cex_venue") or "")
        hl_q = market.hl_map.get(coin)
        cq = (market.cex_maps.get(v) or {}).get(coin)
        if hl_q is None or cq is None:
            continue
        pos["missing_quote_ticks"] = 0
        pos.pop("missing_streak", None)
        p_start = as_int(pos.get("last_accrual_ms"), tick.prev_ms) or tick.prev_ms
        pos_dt_h = max(0.0, min(dt_cap_h, (tick.ts_ms - p_start) / 3_600_000.0)) if p_start > 0 else dt_hours
        pos["last_accrual_ms"] = tick.ts_ms

        hl_sign = as_float(pos.get("hl_sign"), -1.0)
        p0_hl = as_float(pos.get("last_hl_px"), 0.0)
        p0_cex = as_float(pos.get("last_cex_px"), 0.0)
        # One-time currency migration for legacy USDT-persisted positions before USDC MTM comparison.
        if str(pos.get("cex_px_currency") or "").strip().lower() != "usdc":
            if p0_cex > 0.0:
                p0_cex = market.normalize_price(v, p0_cex)
                pos["last_cex_px"] = p0_cex
            pos["cex_px_currency"] = "usdc"
        cur_hl_px = hl_q.mark_px if (math.isfinite(hl_q.mark_px) and hl_q.mark_px > 0.0) else p0_hl
        cur_cex_px = (
            market.normalize_price(v, cq.mark_px) if (math.isfinite(cq.mark_px) and cq.mark_px > 0.0) else p0_cex
        )
        if cur_hl_px <= 0.0 or cur_cex_px <= 0.0:
            continue
        if p0_hl <= 0.0:
            p0_hl = cur_hl_px
        if p0_cex <= 0.0:
            p0_cex = cur_cex_px
        hl_ntl = as_float(pos.get("hl_notional_usd"), as_float(pos.get("leg_notional_usd")))
        cex_ntl = as_float(pos.get("cex_notional_usd"), as_float(pos.get("leg_notional_usd")))
        hl_pnl = hl_sign * hl_ntl * ((cur_hl_px - p0_hl) / p0_hl) if p0_hl > 0 else 0.0
        cex_pnl = (-hl_sign) * cex_ntl * ((cur_cex_px - p0_cex) / p0_cex) if p0_cex > 0 else 0.0
        basis_pnl = hl_pnl + cex_pnl

        live_cex_iv_h = float(
            getattr(cq, "funding_interval_h", None)
            or getattr(cq, "funding_interval_hours", None)
            or pos.get("cex_funding_interval_hours")
            or 8.0
        )
        cex_apr_pct = cq.funding_apr_pct
        cur_cex_rate_h = as_float(cq.funding_rate_h, 0.0)
        pos_iv_h = as_float(pos.get("cex_funding_interval_hours"), 0.0)
        if getattr(cq, "interval_verified", True) is False and pos_iv_h > 0.0 and pos_iv_h != live_cex_iv_h:
            # The settlement rate is live, but its interval was assumed (8h) because the venue's interval
            # endpoint failed: spread it over the interval this position already knows.
            cex_apr_pct *= live_cex_iv_h / pos_iv_h
            cur_cex_rate_h *= live_cex_iv_h / pos_iv_h
            live_cex_iv_h = pos_iv_h
        prev_live_dir = as_float(pos.get("live_spread_apr_pct"), 0.0)
        live_dir_apr = (
            hl_sign * (cex_apr_pct - hl_q.funding_apr_pct)
            if (math.isfinite(cex_apr_pct) and math.isfinite(hl_q.funding_apr_pct))
            else prev_live_dir
        )
        # Note: hl_sign == -1 means short HL (earns +hl_rate) & long CEX (pays +cex_rate)
        live_cex_next_ms = int(getattr(cq, "next_funding_ms", 0) or 0)
        pos["cex_funding_interval_hours"] = live_cex_iv_h
        if live_cex_next_ms > 0:
            pos["cex_next_funding_ms"] = live_cex_next_ms
        # Preserve each position's accounting mode across deploys: pre-existing legacy positions
        # without ``discrete_settlement_accrual`` already accrued continuous pro-rata funding inside
        # the current settlement period, so keep them continuous until closed instead of double-booking
        # a full CEX settlement coupon on the first post-deploy crossing.
        if "discrete_settlement_accrual" in pos:
            use_discrete_pos = bool(pos.get("discrete_settlement_accrual"))
        else:
            use_discrete_pos = False
        cur_hl_rate_h = as_float(hl_q.funding_rate_h, 0.0)
        pre_settle_hl_rate_h = as_float(pos.get("last_hl_funding_rate_h"), cur_hl_rate_h)
        pre_settle_cex_rate_h = as_float(pos.get("last_cex_funding_rate_h"), cur_cex_rate_h)
        if use_discrete_pos and p_start > 0:
            cap_window_ms = int(round(dt_cap_h * 3_600_000.0))
            eff_start_ms = max(p_start, tick.ts_ms - cap_window_ms)
            hl_crossings = _count_discrete_settlements(
                eff_start_ms,
                tick.ts_ms,
                interval_hours=1.0,
                anchor_ms=0,
                max_count=max(1, int(math.ceil(dt_cap_h))),
            )
            cex_anchor_ms = live_cex_next_ms or as_int(pos.get("cex_next_funding_ms"), 0)
            cex_crossings = _count_discrete_settlements(
                eff_start_ms,
                tick.ts_ms,
                interval_hours=live_cex_iv_h,
                anchor_ms=cex_anchor_ms,
                max_count=max(1, int(math.ceil(dt_cap_h / max(1.0, live_cex_iv_h)))),
            )
            hl_settled_events: list[tuple[int, float]] | None = None
            cex_settled_events: list[tuple[int, float]] | None = None
            if hl_crossings > 0:
                if settled_funding_fetcher is not None:
                    try:
                        hl_settled_events = settled_funding_fetcher("hyperliquid", coin, eff_start_ms + 1, tick.ts_ms)
                    except Exception:
                        hl_settled_events = None
                elif market.http_client is not None:
                    hl_settled_events = _fetch_hl_settled_funding_events(
                        market.http_client, coin, eff_start_ms + 1, tick.ts_ms
                    )
            if cex_crossings > 0:
                raw_sym_pos = str(pos.get("cex_raw_symbol") or getattr(cq, "raw_symbol", "") or "")
                if settled_funding_fetcher is not None:
                    try:
                        cex_settled_events = settled_funding_fetcher(v, raw_sym_pos, eff_start_ms + 1, tick.ts_ms)
                    except Exception:
                        cex_settled_events = None
                elif market.http_client is not None and raw_sym_pos:
                    cex_settled_events = _fetch_cex_settled_funding_events(
                        market.http_client, v, raw_sym_pos, eff_start_ms + 1, tick.ts_ms, now_ms=tick.ts_ms
                    )
            hl_coupon_sum = _resolve_discrete_coupon_sum(
                hl_settled_events,
                expected_crossings=hl_crossings,
                fallback_coupon_rate=pre_settle_hl_rate_h,
            )
            cex_coupon_sum = _resolve_discrete_coupon_sum(
                cex_settled_events,
                expected_crossings=cex_crossings,
                fallback_coupon_rate=pre_settle_cex_rate_h * live_cex_iv_h,
            )
            hl_fund_leg = (-hl_sign) * hl_ntl * hl_coupon_sum
            cex_fund_leg = hl_sign * cex_ntl * cex_coupon_sum
        else:
            hl_fund_leg = (-hl_sign) * hl_ntl * cur_hl_rate_h * pos_dt_h
            cex_fund_leg = hl_sign * cex_ntl * cur_cex_rate_h * pos_dt_h
        pos["last_hl_funding_rate_h"] = cur_hl_rate_h
        pos["last_cex_funding_rate_h"] = cur_cex_rate_h
        fund_pnl = hl_fund_leg + cex_fund_leg
        if not (math.isfinite(basis_pnl) and math.isfinite(fund_pnl)):
            continue

        pos["last_hl_px"] = cur_hl_px
        pos["last_cex_px"] = cur_cex_px
        new_hl_ntl = round(max(1.0, hl_ntl * (cur_hl_px / p0_hl)) if p0_hl > 0 else hl_ntl, 4)
        new_cex_ntl = round(max(1.0, cex_ntl * (cur_cex_px / p0_cex)) if p0_cex > 0 else cex_ntl, 4)
        pos_lev = max(as_float(pos.get("per_leg_leverage"), tick.cfg.per_leg_leverage), 1.0)
        fallback_pair_m = as_float(
            pos.get("margin_locked_usd"),
            2.0 * as_float(pos.get("leg_notional_usd"), tick.cfg.slot_notional_usd) / pos_lev,
        )
        prev_cex_m = as_float(pos.get("cex_margin_usd")) if "cex_margin_usd" in pos else 0.5 * fallback_pair_m
        prev_hl_m = as_float(pos.get("hl_margin_usd")) if "hl_margin_usd" in pos else (fallback_pair_m - prev_cex_m)
        raw_hl_m = prev_hl_m + hl_pnl + hl_fund_leg
        raw_cex_m = prev_cex_m + cex_pnl + cex_fund_leg
        if not (math.isfinite(raw_hl_m) and math.isfinite(raw_cex_m)):
            continue
        if hl_q.max_leverage:
            pos["hl_max_leverage"] = int(hl_q.max_leverage)
        hl_mmr = lc.leg_maintenance_margin_rate(as_float(pos.get("hl_max_leverage"), 0.0))
        venue_mmr = market.margin_tiers.rate(
            v, str(pos.get("cex_raw_symbol") or ""), coin=coin, mark_px=cq.mark_px, notional_usd=new_cex_ntl
        )
        if venue_mmr is not None:
            pos["cex_mmr"] = venue_mmr  # kept on the pair: a failed source must not bring the fallback back
        cex_mmr = as_float(pos.get("cex_mmr")) or lc.FALLBACK_LEG_MMR
        pos["split_margin_leg_liquidated"] = bool(
            raw_hl_m <= new_hl_ntl * hl_mmr or raw_cex_m <= new_cex_ntl * cex_mmr
        )
        pos["hl_notional_usd"] = new_hl_ntl
        pos["cex_notional_usd"] = new_cex_ntl
        # Preserve exact variation margin on active legs so floor clamping never fabricates equity;
        # isolated limited-liability relief is applied only upon split_margin_leg_liquidation exit.
        pos["hl_margin_usd"] = round(raw_hl_m, 4)
        pos["cex_margin_usd"] = round(raw_cex_m, 4)
        pos["margin_locked_usd"] = round(raw_hl_m + raw_cex_m, 4)
        pos["hours_held"] = round(as_float(pos.get("hours_held")) + pos_dt_h, 2)
        live_dir_r = round(live_dir_apr, 2)
        pos["live_spread_apr_pct"] = live_dir_r
        prev_ewma_pos = as_float(pos.get("ewma_spread_apr_pct"), as_float(pos.get("entry_spread_apr_pct"), live_dir_r))
        if pos_dt_h > 0.0 and tick.cfg.exit_ewma_half_life_hours > 0.0:
            w_alpha = min(0.95, 1.0 - math.exp(-math.log(2.0) * pos_dt_h / tick.cfg.exit_ewma_half_life_hours))
            new_ewma_pos = w_alpha * live_dir_r + (1.0 - w_alpha) * prev_ewma_pos
        else:
            new_ewma_pos = prev_ewma_pos
        pos["ewma_spread_apr_pct"] = round(new_ewma_pos, 4)
        pos["cum_funding_usd"] = round(as_float(pos.get("cum_funding_usd")) + fund_pnl, 4)
        pos["cum_basis_mtm_usd"] = round(as_float(pos.get("cum_basis_mtm_usd")) + basis_pnl, 4)
        pos["net_pnl_usd"] = round(
            pos["cum_funding_usd"] + pos["cum_basis_mtm_usd"] - as_float(pos.get("cum_cost_usd")), 4
        )
        leg_ntl_cur = 0.5 * (pos["hl_notional_usd"] + pos["cex_notional_usd"])
        update_position_excursion(pos, notional_usd=leg_ntl_cur, pnl_usd=pos["net_pnl_usd"])
        est_exit_c = leg_ntl_cur * tick.cfg.normal_exit_bps_for(v) / 1e4
        pos["est_exit_cost_usd"] = round(est_exit_c, 4)
        pos["payback_achieved"] = bool(
            (pos["cum_funding_usd"] + pos["cum_basis_mtm_usd"]) >= (as_float(pos.get("cum_cost_usd")) + est_exit_c)
        )
        tick_funding_usd += fund_pnl
        tick_basis_mtm_usd += basis_pnl

    # 2. Bounded NAV Sanity Guard
    # The relief of a liquidated leg is booked at the forced close, after this guard: a jump in either reading counts.
    pending_relief_usd = sum(liquidation_relief_usd(p) for p in positions.values() if p.get("split_margin_leg_liquidated"))
    marked_pnl = TickPnl(funding=tick_funding_usd, mark=tick_basis_mtm_usd, reserve_yield=tick_idle_yield_usd).gross
    raw_tick_pnl = max(marked_pnl, marked_pnl + pending_relief_usd, key=abs)
    raw_ret_pct = (raw_tick_pnl / prev_equity * 100.0) if prev_equity > 0 else 0.0
    pending_raw = as_int(tick.state.get("nav_guard_pending_ms"), 0)
    nav_guard_pending: int | None = pending_raw if pending_raw > 0 else None
    pending_ret_raw = tick.state.get("nav_guard_pending_ret_pct")
    pending_ret_f = as_float(pending_ret_raw, float("nan")) if pending_ret_raw is not None else float("nan")
    nav_guard_pending_ret: float | None = pending_ret_f if math.isfinite(pending_ret_f) else None
    jump_exceeded = prev_equity > 0 and (
        (not math.isfinite(raw_ret_pct))
        or (tick.cfg.max_tick_nav_jump_pct > 0.0 and abs(raw_ret_pct) > tick.cfg.max_tick_nav_jump_pct)
    )
    if jump_exceeded and nav_guard_pending is not None and tick.ts_ms - nav_guard_pending >= NAV_GUARD_CONFIRM_MS:
        confirmed = math.isfinite(raw_ret_pct) and (
            nav_guard_pending_ret is None
            or (
                (raw_ret_pct * nav_guard_pending_ret) > 0.0
                and abs(raw_ret_pct - nav_guard_pending_ret)
                <= max(tick.cfg.max_tick_nav_jump_pct, 0.5 * abs(nav_guard_pending_ret))
            )
        )
        if confirmed:
            nav_guard_reason = f"Tick NAV jump {raw_ret_pct:+.2f}% persisted; accepted"
            jump_exceeded = False
            nav_guard_pending = None
            nav_guard_pending_ret = None
        else:
            nav_guard_pending = tick.ts_ms
            nav_guard_pending_ret = round(raw_ret_pct, 6) if math.isfinite(raw_ret_pct) else None
    elif not jump_exceeded:
        nav_guard_pending = None
        nav_guard_pending_ret = None
    if jump_exceeded:
        if nav_guard_pending is None:
            nav_guard_pending = tick.ts_ms
        if nav_guard_pending_ret is None:
            nav_guard_pending_ret = round(raw_ret_pct, 6) if math.isfinite(raw_ret_pct) else None
        nav_guard_triggered = True
        nav_guard_reason = (
            "Tick NAV jump non-finite"
            if not math.isfinite(raw_ret_pct)
            else f"Tick NAV jump {raw_ret_pct:+.2f}% exceeded +/-{tick.cfg.max_tick_nav_jump_pct:.1f}% guard"
        )
        tick.state["nav_guard_triggers"] = as_int(tick.state.get("nav_guard_triggers"), 0) + 1
        positions = positions_backup
        free_cash = free_cash_prev
        tick_funding_usd = 0.0
        tick_basis_mtm_usd = 0.0
        tick_idle_yield_usd = 0.0
    # 3. Evaluate exits
    closed_this_tick: set[str] = set()

    return PairBook(
        dt_hours=dt_hours,
        dt_cap_h=dt_cap_h,
        prev_equity=prev_equity,
        positions=positions,
        prev_swept=prev_swept,
        last_idle_ms=last_idle_ms,
        eff_idle_apr_pct=eff_idle_apr_pct,
        tick_idle_yield_usd=tick_idle_yield_usd,
        free_cash=free_cash,
        spread_streaks=spread_streaks,
        trade_rows=trade_rows,
        tick_funding_usd=tick_funding_usd,
        tick_basis_mtm_usd=tick_basis_mtm_usd,
        tick_costs_usd=tick_costs_usd,
        nav_guard_triggered=nav_guard_triggered,
        nav_guard_reason=nav_guard_reason,
        nav_guard_pending=nav_guard_pending,
        nav_guard_pending_ret=nav_guard_pending_ret,
        closed_this_tick=closed_this_tick,
    )
