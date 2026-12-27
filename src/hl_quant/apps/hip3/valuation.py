"""Mark-to-market and funding accrual of open pairs, then the bounded NAV sanity guard."""

from __future__ import annotations

import math
from typing import Any

from hl_quant import hl_hip3_builder_arb as hip3
from hl_quant import persistence_clock as pc
from hl_quant.alpha.carry.lifecycle import held_hours, leg_maintenance_margin_rate
from hl_quant.apps.hip3.config import NAV_GUARD_CONFIRM_MS, Hip3PaperConfig
from hl_quant.apps.hip3.context import Hip3Tick
from hl_quant.apps.hip3.market import settled_funding_by_position
from hl_quant.apps.hip3.pricing import _is_rfq_venue_market, _leg_fee_bps, _pos_has_rfq_leg
from hl_quant.common.num import as_float, as_int
from hl_quant.diagnostics.telemetry.recording import update_position_excursion


def _mark_with_visible_leg(
    pos: dict[str, Any],
    s_mkt: hip3.Hip3BuilderMarket | None,
    l_mkt: hip3.Hip3BuilderMarket | None,
    cfg: Hip3PaperConfig,
) -> float:
    """Price change of a pair that has a quote for one leg only, and the liquidation check of that leg.

    Both legs quote the same security, so the silent one is taken to move by the same percentage. The marks add up
    from tick to tick: whatever was assumed is settled exactly on the first tick that quotes both legs again.
    """
    mkt, seen, sign = (s_mkt, "short", -1.0) if s_mkt else (l_mkt, "long", 1.0)
    prev_px = {leg: as_float(pos.get(f"last_{leg}_px")) for leg in ("short", "long")}
    qty = {leg: as_float(pos.get(f"{leg}_qty")) for leg in ("short", "long")}
    if mkt is None or not (math.isfinite(mkt.mark_px) and mkt.mark_px > 0.0) or min(*prev_px.values(), *qty.values()) <= 0.0:
        return 0.0
    px = {leg: last * mkt.mark_px / prev_px[seen] for leg, last in prev_px.items()}
    pnl = qty["long"] * (px["long"] - prev_px["long"]) - qty["short"] * (px["short"] - prev_px["short"])
    margin = as_float(pos.get("leg_notional_usd"), cfg.slot_notional_usd) / max(
        as_float(pos.get("per_leg_leverage"), cfg.per_leg_leverage), 1.0
    )
    leg_equity = (
        margin
        + sign * qty[seen] * (px[seen] - as_float(pos.get(f"entry_{seen}_px"), prev_px[seen]))
        + as_float(pos.get(f"cum_{seen}_funding_usd"))
    )
    pos["split_margin_leg_liquidated"] = leg_equity <= qty[seen] * px[seen] * leg_maintenance_margin_rate(mkt.max_leverage)
    for leg, new_px in px.items():
        pos[f"last_{leg}_px"] = new_px
        pos[f"{leg}_notional_usd"] = round(qty[leg] * new_px, 2)
    pos["net_delta_usd"] = round(pos["long_notional_usd"] - pos["short_notional_usd"], 2)
    pos["cum_basis_mtm_usd"] = round(as_float(pos.get("cum_basis_mtm_usd")) + pnl, 4)
    pos["net_pnl_usd"] = round(
        as_float(pos.get("cum_funding_usd")) + pos["cum_basis_mtm_usd"] - as_float(pos.get("cum_cost_usd")), 4
    )
    return pnl


def mark_positions(tk: Hip3Tick) -> None:
    """1. Mark open pairs to market and accrue realized (or snapshot) funding per leg."""
    by_symbol = tk.by_symbol
    cfg = tk.cfg
    dt_cap_h = tk.dt_cap_h
    dt_hours = tk.dt_hours
    http_client = tk.http_client
    info_url = tk.info_url
    markets = tk.markets
    prev_ms = tk.prev_ms
    ts_ms = tk.ts_ms
    # 1. Mark-to-market & accrue hourly funding on open dual-builder pairs; realized settlements
    # per leg (``fundingHistory``) when live, snapshot rate x hours as fallback.
    settled = (
        settled_funding_by_position(
            http_client,
            tk.positions,
            lambda p: [
                s for s in (p.get("short_symbol"), p.get("long_symbol"))
                if s and not str(s).startswith(("lighter:", "variational:"))
            ],
            prev_ms,
            ts_ms,
            cap_hours=dt_cap_h,
            info_url=info_url,
        )
        if markets is None
        else {}
    )
    for _base, pos in list(tk.positions.items()):
        s_mkt = by_symbol.get(str(pos["short_symbol"]))
        l_mkt = by_symbol.get(str(pos["long_symbol"]))
        if not (s_mkt and l_mkt):
            if prev_ms > 0:
                pos["hours_held"] = held_hours(
                    stored_hours=as_float(pos.get("hours_held"), 0.0),
                    opened_ms=as_int(pos.get("opened_ms"), 0),
                    now_ms=ts_ms,
                    step_hours=dt_hours,
                )
            if s_mkt or l_mkt:
                tk.tick_basis_mtm_usd += _mark_with_visible_leg(pos, s_mkt, l_mkt, cfg)
            continue
        notional = as_float(pos.get("leg_notional_usd"), cfg.slot_notional_usd)
        prev_s = as_float(pos.get("last_short_px"), 0.0)
        prev_l = as_float(pos.get("last_long_px"), 0.0)
        cur_s_px = s_mkt.mark_px if (math.isfinite(s_mkt.mark_px) and s_mkt.mark_px > 0.0) else prev_s
        cur_l_px = l_mkt.mark_px if (math.isfinite(l_mkt.mark_px) and l_mkt.mark_px > 0.0) else prev_l
        if cur_s_px <= 0.0 or cur_l_px <= 0.0:
            continue
        if prev_s <= 0.0:
            prev_s = cur_s_px
        if prev_l <= 0.0:
            prev_l = cur_l_px
        entry_s = as_float(pos.get("entry_short_px"), prev_s) or prev_s
        entry_l = as_float(pos.get("entry_long_px"), prev_l) or prev_l
        short_qty = as_float(pos.get("short_qty"), 0.0) or (notional / entry_s if entry_s > 0 else 0.0)
        long_qty = as_float(pos.get("long_qty"), 0.0) or (notional / entry_l if entry_l > 0 else 0.0)
        # Short leg (-short_qty) profits when price drops; long leg (+long_qty) profits when price rises.
        basis_pnl = -short_qty * (cur_s_px - prev_s) + long_qty * (cur_l_px - prev_l)
        s_notional = short_qty * cur_s_px
        l_notional = long_qty * cur_l_px
        # Per-position clock: a tick skipped for a missing quote keeps its funding interval.
        pos_prev_ms = pc.position_accrual_start_ms(pos, prev_ms)
        eff_start = max(pos_prev_ms, ts_ms - int(dt_cap_h * 3_600_000)) if dt_cap_h > 0 else pos_prev_ms
        pos_settled_hours = pc.settled_hours_between(pos_prev_ms, ts_ms, cap_hours=dt_cap_h) if prev_ms > 0 else 0.0
        pos_dt_hours = max(0.0, min(dt_cap_h, (ts_ms - pos_prev_ms) / 3_600_000.0)) if pos_prev_ms > 0 else dt_hours
        pos["last_accrual_ms"] = ts_ms
        # Short receives positive funding (+s_mkt.funding_rate_h); long pays positive funding (-l_mkt.funding_rate_h).
        s_sym, l_sym = str(pos["short_symbol"]), str(pos["long_symbol"])
        s_rate_h = as_float(s_mkt.funding_rate_h, 0.0)
        l_rate_h = as_float(l_mkt.funding_rate_h, 0.0)

        def _leg_funding_rate_sum(
            leg_sym: str,
            leg_mkt: hip3.Hip3BuilderMarket,
            leg_rate_h: float,
            prefix: str,
        ) -> tuple[float, bool]:
            settled_val = settled.get((eff_start, leg_sym), settled.get(leg_sym))
            if settled_val is not None:
                pos[f"last_{prefix}_funding_rate_h"] = leg_rate_h
                return as_float(settled_val, 0.0), True
            is_var_leg = _is_rfq_venue_market(leg_mkt) or leg_sym.startswith("variational:")
            iv_h = float(
                getattr(leg_mkt, "funding_interval_h", None)
                or pos.get(f"{prefix}_funding_interval_hours")
                or (8.0 if is_var_leg else 1.0)
            )
            next_ms = int(getattr(leg_mkt, "next_funding_ms", 0) or 0)
            pos[f"{prefix}_funding_interval_hours"] = iv_h
            if next_ms > 0:
                pos[f"{prefix}_next_funding_ms"] = next_ms
            pre_rate_h = as_float(pos.get(f"last_{prefix}_funding_rate_h"), leg_rate_h)
            pos[f"last_{prefix}_funding_rate_h"] = leg_rate_h
            use_discrete = bool(pos.get(f"discrete_{prefix}_settlement", is_var_leg or iv_h > 1.0)) and iv_h > 1.0
            if use_discrete and pos_prev_ms > 0:
                from hl_quant.hl_cex_dex_paper import _count_discrete_settlements

                anchor_ms = next_ms or as_int(pos.get(f"{prefix}_next_funding_ms"), 0)
                crossings = _count_discrete_settlements(
                    eff_start,
                    ts_ms,
                    interval_hours=iv_h,
                    anchor_ms=anchor_ms,
                    max_count=max(1, int(math.ceil(dt_cap_h / max(1.0, iv_h)))),
                )
                return (pre_rate_h * iv_h) * float(crossings), False
            return leg_rate_h * pos_settled_hours, False

        s_rate_sum, short_observed = _leg_funding_rate_sum(s_sym, s_mkt, s_rate_h, "short")
        l_rate_sum, long_observed = _leg_funding_rate_sum(l_sym, l_mkt, l_rate_h, "long")
        short_fund_pnl = s_notional * s_rate_sum
        long_fund_pnl = -l_notional * l_rate_sum
        fund_pnl = short_fund_pnl + long_fund_pnl
        if not (math.isfinite(basis_pnl) and math.isfinite(fund_pnl)):
            continue
        if pos.get("carry_cohort"):
            # External legs and failed history requests can coexist with a settled opposite leg.
            observed = (short_fund_pnl if short_observed else 0.0) + (long_fund_pnl if long_observed else 0.0)
            pos["history_funding_usd"] = round(as_float(pos.get("history_funding_usd")) + observed, 4)
        cum_short_fund = as_float(pos.get("cum_short_funding_usd"), 0.0) + short_fund_pnl
        cum_long_fund = as_float(pos.get("cum_long_funding_usd"), 0.0) + long_fund_pnl

        prev_live_apr = as_float(pos.get("live_spread_apr_pct"), 0.0)
        live_spread_apr = (
            round(s_mkt.funding_apr_pct - l_mkt.funding_apr_pct, 2)
            if (math.isfinite(s_mkt.funding_apr_pct) and math.isfinite(l_mkt.funding_apr_pct))
            else prev_live_apr
        )
        live_mark_basis = round((cur_s_px - cur_l_px) / cur_l_px * 1e4, 2) if cur_l_px > 0 else 0.0
        s_ora = s_mkt.oracle_px if (math.isfinite(s_mkt.oracle_px) and s_mkt.oracle_px > 0.0) else cur_s_px
        l_ora = l_mkt.oracle_px if (math.isfinite(l_mkt.oracle_px) and l_mkt.oracle_px > 0.0) else cur_l_px
        live_ora_div = round(abs(s_ora - l_ora) / l_ora * 1e4, 2) if l_ora > 0 else 0.0
        lev_p = max(as_float(pos.get("per_leg_leverage"), cfg.per_leg_leverage), 1.0)
        init_leg_m = notional / lev_p
        short_upnl = -short_qty * (cur_s_px - entry_s)
        long_upnl = long_qty * (cur_l_px - entry_l)
        s_mmr = leg_maintenance_margin_rate(s_mkt.max_leverage)
        l_mmr = leg_maintenance_margin_rate(l_mkt.max_leverage)
        leg_liquidated = (
            (init_leg_m + short_upnl + cum_short_fund) <= s_notional * s_mmr
            or (init_leg_m + long_upnl + cum_long_fund) <= l_notional * l_mmr
        )
        # Do NOT count unrealized profit (> 0) on the winning leg as locked margin!
        dyn_margin = max(0.0, max(init_leg_m + min(0.0, short_upnl), s_notional / lev_p)) + max(
            0.0, max(init_leg_m + min(0.0, long_upnl), l_notional / lev_p)
        )

        pos["short_qty"] = round(short_qty, 8)
        pos["long_qty"] = round(long_qty, 8)
        pos["short_notional_usd"] = round(s_notional, 2)
        pos["long_notional_usd"] = round(l_notional, 2)
        pos["net_delta_usd"] = round(l_notional - s_notional, 2)
        pos["margin_locked_usd"] = round(dyn_margin, 2)
        pos["split_margin_leg_liquidated"] = bool(leg_liquidated)
        pos["last_short_px"] = cur_s_px
        pos["last_long_px"] = cur_l_px
        pos["hours_held"] = held_hours(
            stored_hours=as_float(pos.get("hours_held"), 0.0),
            opened_ms=as_int(pos.get("opened_ms"), 0),
            now_ms=ts_ms,
            step_hours=pos_dt_hours,
        )
        pos["cum_funding_usd"] = round(as_float(pos.get("cum_funding_usd"), 0.0) + fund_pnl, 4)
        pos["cum_short_funding_usd"] = round(cum_short_fund, 4)
        pos["cum_long_funding_usd"] = round(cum_long_fund, 4)
        pos["cum_basis_mtm_usd"] = round(as_float(pos.get("cum_basis_mtm_usd"), 0.0) + basis_pnl, 4)
        pos["live_spread_apr_pct"] = live_spread_apr
        prev_ewma_pos = as_float(pos.get("ewma_spread_apr_pct"), as_float(pos.get("entry_spread_apr_pct"), live_spread_apr))
        if pos_dt_hours > 0.0 and cfg.exit_ewma_half_life_hours > 0.0:
            w_alpha = min(0.95, 1.0 - math.exp(-math.log(2.0) * pos_dt_hours / cfg.exit_ewma_half_life_hours))
            new_ewma_pos = w_alpha * live_spread_apr + (1.0 - w_alpha) * prev_ewma_pos
        else:
            new_ewma_pos = prev_ewma_pos
        pos["ewma_spread_apr_pct"] = round(new_ewma_pos, 4)
        pos["live_mark_basis_bps"] = live_mark_basis
        pos["live_oracle_div_bps"] = live_ora_div
        pos["both_growth_mode"] = bool(s_mkt.growth_mode and l_mkt.growth_mode)
        pos["net_pnl_usd"] = round(
            pos["cum_funding_usd"] + pos["cum_basis_mtm_usd"] - as_float(pos.get("cum_cost_usd"), 0.0),
            4,
        )
        cur_leg_ntl = 0.5 * (s_notional + l_notional)
        use_alo_now = cfg.use_alo_maker_active
        alo_exit_adv_now = (
            as_float(pos.get("entry_alo_adverse_bps"), 0.0)
            if (cfg.alo_adverse_selection_half_spread_mult > 0.0 or _pos_has_rfq_leg(pos))
            else 0.0
        )
        est_exit_bps_now = (
            (_leg_fee_bps(s_mkt, use_taker=False) + _leg_fee_bps(l_mkt, use_taker=False) + alo_exit_adv_now)
            if use_alo_now
            else (
                _leg_fee_bps(s_mkt, use_taker=True)
                + _leg_fee_bps(l_mkt, use_taker=True)
                + as_float(pos.get("entry_l2_slip_bps"), 2.0)
            )
        )
        pos["est_exit_cost_usd"] = round(cur_leg_ntl * est_exit_bps_now * 1e-4, 4)
        update_position_excursion(pos, notional_usd=cur_leg_ntl, pnl_usd=pos["net_pnl_usd"])
        payback_basis_usd = (
            pos["cum_funding_usd"]
            if cfg.payback_funding_only
            else (pos["cum_funding_usd"] + pos["cum_basis_mtm_usd"])
        )
        pos["payback_achieved"] = bool(payback_basis_usd >= as_float(pos.get("entry_cost_usd"), 0.0) * 2.0)

        tk.tick_funding_usd += fund_pnl
        tk.tick_basis_mtm_usd += basis_pnl


def liquidation_relief_usd(pos: dict[str, Any], *, short_px: float, long_px: float, cfg: Hip3PaperConfig) -> float:
    """What a forced close gives back to the book: a liquidated leg loses its own margin and no more."""
    s_qty, l_qty = as_float(pos.get("short_qty")), as_float(pos.get("long_qty"))
    if s_qty <= 0.0 or l_qty <= 0.0:
        return 0.0
    leg_margin = as_float(pos.get("leg_notional_usd")) / max(as_float(pos.get("per_leg_leverage"), cfg.per_leg_leverage), 1.0)
    short_pnl = -s_qty * (short_px - as_float(pos.get("entry_short_px"), short_px)) + as_float(pos.get("cum_short_funding_usd"))
    long_pnl = l_qty * (long_px - as_float(pos.get("entry_long_px"), long_px)) + as_float(pos.get("cum_long_funding_usd"))
    return max(0.0, -(leg_margin + short_pnl)) + max(0.0, -(leg_margin + long_pnl))


def _pending_liquidation_relief_usd(tk: Hip3Tick) -> float:
    """Relief the forced closes of this very tick will book after the guard."""
    total = 0.0
    for pos in tk.positions.values():
        s_mkt, l_mkt = tk.by_symbol.get(str(pos.get("short_symbol"))), tk.by_symbol.get(str(pos.get("long_symbol")))
        if pos.get("split_margin_leg_liquidated") and s_mkt and l_mkt:
            total += liquidation_relief_usd(pos, short_px=s_mkt.mark_px, long_px=l_mkt.mark_px, cfg=tk.cfg)
    return total


def apply_nav_guard(tk: Hip3Tick) -> None:
    """1b. Clamp an anomalous single-tick NAV jump until it is confirmed an hour later."""
    cfg = tk.cfg
    positions_backup = tk.positions_backup
    prev_ms = tk.prev_ms
    state = tk.state
    ts_ms = tk.ts_ms
    # 1b. Bounded NAV Sanity Guard (clamp anomalous single-tick MTM jump until >= 1h confirmation)
    prev_equity = as_float(state.get("equity_usd"), cfg.starting_capital_usd)
    # Both readings count. Two legs jumping together cancel out in the marks, and the relief of the liquidated one
    # appears at the close; a jump of one leg shows in the marks, and the relief would hide it.
    marked_pnl = tk.tick_funding_usd + tk.tick_basis_mtm_usd + tk.tick_idle_yield_usd
    raw_tick_pnl = max(marked_pnl, marked_pnl + _pending_liquidation_relief_usd(tk), key=abs)
    raw_ret_pct = (raw_tick_pnl / prev_equity * 100.0) if prev_equity > 0 else 0.0
    pending_raw = as_int(state.get("nav_guard_pending_ms"), 0)
    tk.nav_guard_pending = pending_raw if pending_raw > 0 else None
    pending_ret_raw = state.get("nav_guard_pending_ret_pct")
    pending_ret_f = as_float(pending_ret_raw, float("nan")) if pending_ret_raw is not None else float("nan")
    tk.nav_guard_pending_ret = pending_ret_f if math.isfinite(pending_ret_f) else None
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
            tk.nav_guard_reason = (
                f"Tick NAV jump {raw_ret_pct:+.2f}% persisted since the clamped tick; "
                "accepted as genuine"
            )
            tk.nav_guard_pending = None
            tk.nav_guard_pending_ret = None
            jump_exceeded = False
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
            "Tick NAV jump non-finite; clamping MTM & freezing rebalance"
            if not math.isfinite(raw_ret_pct)
            else (
                f"Tick NAV jump {raw_ret_pct:+.2f}% exceeded "
                f"+/-{cfg.max_tick_nav_jump_pct:.1f}% guard; clamping MTM & freezing rebalance"
            )
        )
        state["nav_guard_triggers"] = as_int(state.get("nav_guard_triggers"), 0) + 1
        tk.positions = positions_backup
        tk.tick_funding_usd = 0.0
        tk.tick_basis_mtm_usd = 0.0
        tk.tick_idle_yield_usd = 0.0
