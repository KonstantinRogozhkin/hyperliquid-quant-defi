"""Cross-DEX mark-to-market: funding & basis accrual, split-margin venue solvency, bounded NAV guard."""

from __future__ import annotations

import math
from typing import Any

from hl_quant import persistence_clock as pc
from hl_quant.alpha.carry.lifecycle import held_hours, leg_maintenance_margin_rate
from hl_quant.apps.cross_dex.config import NAV_GUARD_CONFIRM_MS
from hl_quant.apps.cross_dex.context import CrossDexTick
from hl_quant.apps.cross_dex.pricing import _estimate_exit_cost_usd
from hl_quant.common.num import as_float, as_int
from hl_quant.diagnostics.telemetry.recording import update_position_excursion


def mark_positions(tick: CrossDexTick, settled_hl: dict[Any, float]) -> None:
    """Mark every open pair to market and accrue both legs' funding into ``tick``."""
    cfg = tick.cfg
    ts_ms = tick.ts_ms
    prev_ms = tick.prev_ms
    dt_cap_h = tick.dt_cap_h
    dt_hours = tick.dt_hours
    hl_q = tick.hl_q
    venue_quotes = tick.venue_quotes
    positions = tick.positions
    for coin, pos in list(positions.items()):
        other_dex = str(pos.get("other_dex") or "lighter")
        h = hl_q.get(coin)
        oth = (venue_quotes.get(other_dex) or {}).get(coin)
        if not (h and oth):
            if prev_ms > 0:
                pos["hours_held"] = held_hours(
                    stored_hours=as_float(pos.get("hours_held"), 0.0),
                    opened_ms=as_int(pos.get("opened_ms"), 0),
                    now_ms=ts_ms,
                    step_hours=dt_hours,
                )
            continue
        hl_sgn = as_float(pos.get("hl_sign"), -1.0)  # -1.0 = Short HL / Long Other; +1.0 = Long HL / Short Other
        oth_sgn = -hl_sgn
        notional = as_float(pos.get("leg_notional_usd"), cfg.slot_notional_usd)

        prev_hl = as_float(pos.get("last_hl_px"), 0.0)
        prev_oth = as_float(pos.get("last_other_px"), as_float(pos.get("last_lt_px"), 0.0))
        cur_hl_px = h.mark_px if (math.isfinite(h.mark_px) and h.mark_px > 0.0) else prev_hl
        cur_oth_px = oth.mark_px if (math.isfinite(oth.mark_px) and oth.mark_px > 0.0) else prev_oth
        if cur_hl_px <= 0.0 or cur_oth_px <= 0.0:
            continue
        if prev_hl <= 0.0:
            prev_hl = cur_hl_px
        if prev_oth <= 0.0:
            prev_oth = cur_oth_px
        entry_hl = as_float(pos.get("entry_hl_px"), prev_hl) or prev_hl
        entry_oth = as_float(pos.get("entry_other_px"), as_float(pos.get("entry_lt_px"), prev_oth)) or prev_oth
        hl_qty = as_float(pos.get("hl_qty"), 0.0) or (notional / entry_hl if entry_hl > 0 else 0.0)
        oth_qty = as_float(pos.get("other_qty"), 0.0) or (notional / entry_oth if entry_oth > 0 else 0.0)
        basis_pnl = hl_sgn * hl_qty * (cur_hl_px - prev_hl) + oth_sgn * oth_qty * (cur_oth_px - prev_oth)

        # Accrue from this position's own clock: a tick skipped for a missing quote must not drop
        # the funding of that interval (the global clock already advanced past it).
        pos_prev_ms = pc.position_accrual_start_ms(pos, prev_ms)
        eff_start = max(pos_prev_ms, ts_ms - int(dt_cap_h * 3_600_000)) if dt_cap_h > 0 else pos_prev_ms
        pos_settled_hours = pc.settled_hours_between(pos_prev_ms, ts_ms, cap_hours=dt_cap_h) if prev_ms > 0 else 0.0
        pos_dt_hours = max(0.0, min(dt_cap_h, (ts_ms - pos_prev_ms) / 3_600_000.0)) if pos_prev_ms > 0 else dt_hours
        pos["last_accrual_ms"] = ts_ms
        if h.max_leverage:
            pos["hl_max_leverage"] = int(h.max_leverage)
        pos["raw_hl_symbol"] = str(pos.get("raw_hl_symbol") or h.raw_symbol or coin)
        raw_hl_sym = pos["raw_hl_symbol"]
        raw_other_sym = str(getattr(oth, "raw_symbol", "") or pos.get("raw_other_symbol") or "").strip()
        if raw_other_sym:
            pos["raw_other_symbol"] = raw_other_sym
        if other_dex == "lighter":
            lt_mid = raw_other_sym.split(":", 1)[-1].strip() if ":" in raw_other_sym else raw_other_sym
            if lt_mid.isdigit():
                pos["other_market_id"] = lt_mid
        hl_notional = hl_qty * cur_hl_px
        oth_notional = oth_qty * cur_oth_px
        settled_val = settled_hl.get((eff_start, raw_hl_sym), settled_hl.get(raw_hl_sym))
        hl_rate_h = as_float(h.funding_rate_h, 0.0)
        oth_rate_h = as_float(oth.funding_rate_h, 0.0)
        hl_fund_pnl = (
            hl_notional * (-hl_sgn) * as_float(settled_val, 0.0)
            if settled_val is not None
            else hl_notional * (-hl_sgn) * hl_rate_h * pos_settled_hours
        )
        oth_iv_h = float(
            getattr(oth, "funding_interval_h", None)
            or pos.get("other_funding_interval_hours")
            or (8.0 if other_dex in {"aster", "grvt"} else 1.0)
        )
        oth_next_ms = int(getattr(oth, "next_funding_ms", 0) or 0)
        pos["other_funding_interval_hours"] = oth_iv_h
        if oth_next_ms > 0:
            pos["other_next_funding_ms"] = oth_next_ms
        pre_settle_oth_rate_h = as_float(pos.get("last_other_funding_rate_h"), oth_rate_h)
        use_discrete_other = (
            bool(pos.get("discrete_other_settlement", other_dex in {"aster", "grvt", "variational"}))
            and oth_iv_h > 1.0
        )
        if use_discrete_other and pos_prev_ms > 0:
            from hl_quant.hl_cex_dex_paper import _count_discrete_settlements

            oth_anchor_ms = oth_next_ms or as_int(pos.get("other_next_funding_ms"), 0)
            oth_crossings = _count_discrete_settlements(
                eff_start,
                ts_ms,
                interval_hours=oth_iv_h,
                anchor_ms=oth_anchor_ms,
                max_count=max(1, int(math.ceil(dt_cap_h / max(1.0, oth_iv_h)))),
            )
            oth_fund_pnl = oth_notional * (-oth_sgn) * (pre_settle_oth_rate_h * oth_iv_h) * float(oth_crossings)
        else:
            oth_fund_pnl = oth_notional * (-oth_sgn) * oth_rate_h * pos_settled_hours
        pos["last_other_funding_rate_h"] = oth_rate_h
        fund_pnl = hl_fund_pnl + oth_fund_pnl
        if not (math.isfinite(basis_pnl) and math.isfinite(fund_pnl)):
            continue
        cum_hl_fund = as_float(pos.get("cum_hl_funding_usd"), 0.0) + hl_fund_pnl
        cum_oth_fund = as_float(pos.get("cum_other_funding_usd"), 0.0) + oth_fund_pnl

        pos["other_dex"] = other_dex
        pos["split_margin_leg_liquidated"] = False
        pos["cum_hl_funding_usd"] = round(cum_hl_fund, 4)
        pos["cum_other_funding_usd"] = round(cum_oth_fund, 4)
        pos["hl_qty"] = round(hl_qty, 8)
        pos["other_qty"] = round(oth_qty, 8)
        pos["hl_notional_usd"] = round(hl_notional, 2)
        pos["other_notional_usd"] = round(oth_notional, 2)
        pos["last_hl_px"] = cur_hl_px
        pos["last_other_px"] = cur_oth_px
        if other_dex == "lighter":
            pos["last_lt_px"] = cur_oth_px  # legacy alias kept only for Lighter legs
        else:
            pos.pop("last_lt_px", None)
            pos.pop("entry_lt_px", None)
        pos["hours_held"] = held_hours(
            stored_hours=as_float(pos.get("hours_held"), 0.0),
            opened_ms=as_int(pos.get("opened_ms"), 0),
            now_ms=ts_ms,
            step_hours=pos_dt_hours,
        )
        pos["cum_funding_usd"] = round(as_float(pos.get("cum_funding_usd"), 0.0) + fund_pnl, 4)
        pos["cum_basis_mtm_usd"] = round(as_float(pos.get("cum_basis_mtm_usd"), 0.0) + basis_pnl, 4)
        prev_live_dir_apr = as_float(pos.get("live_spread_apr_pct"), 0.0)
        live_dir_apr = (
            round((-hl_sgn) * (h.funding_apr_pct - oth.funding_apr_pct), 2)
            if (math.isfinite(h.funding_apr_pct) and math.isfinite(oth.funding_apr_pct))
            else prev_live_dir_apr
        )
        pos["live_spread_apr_pct"] = live_dir_apr
        prev_ewma_pos = as_float(pos.get("ewma_spread_apr_pct"), as_float(pos.get("entry_spread_apr_pct"), live_dir_apr))
        if pos_dt_hours > 0.0 and cfg.exit_ewma_half_life_hours > 0.0:
            w_alpha = min(0.95, 1.0 - math.exp(-math.log(2.0) * pos_dt_hours / cfg.exit_ewma_half_life_hours))
            new_ewma_pos = w_alpha * live_dir_apr + (1.0 - w_alpha) * prev_ewma_pos
        else:
            new_ewma_pos = prev_ewma_pos
        pos["ewma_spread_apr_pct"] = round(new_ewma_pos, 4)
        live_basis_bps = (-hl_sgn) * (cur_hl_px - cur_oth_px) / cur_oth_px * 1e4 if cur_oth_px > 0 else 0.0
        pos["live_mark_basis_bps"] = round(live_basis_bps, 2)
        pos["net_pnl_usd"] = round(
            pos["cum_funding_usd"] + pos["cum_basis_mtm_usd"] - float(pos.get("cum_cost_usd", 0.0)),
            4,
        )
        update_position_excursion(pos, notional_usd=0.5 * (hl_notional + oth_notional), pnl_usd=pos["net_pnl_usd"])
        # Liquidation view: net PnL if both legs were closed now (fees + entry-observed L2 slip).
        est_exit_cost = _estimate_exit_cost_usd(cfg, other_dex, hl_notional, oth_notional, pos)
        pos["est_exit_cost_usd"] = round(est_exit_cost, 4)
        pos["liquidation_net_pnl_usd"] = round(pos["net_pnl_usd"] - est_exit_cost, 4)
        pos["payback_achieved"] = bool(
            (pos["cum_funding_usd"] + pos["cum_basis_mtm_usd"]) >= (float(pos.get("cum_cost_usd", 0.0)) + est_exit_cost)
        )

        tick.tick_funding_usd += fund_pnl
        tick.tick_basis_mtm_usd += basis_pnl


def compute_venue_relief(tick: CrossDexTick) -> None:
    """Aggregate split-margin pool solvency per venue; flag liquidated legs and their deficit relief."""
    state = tick.state
    cfg = tick.cfg
    positions = tick.positions
    tick_funding_usd = tick.tick_funding_usd
    tick_basis_mtm_usd = tick.tick_basis_mtm_usd
    # Aggregate cross-margin pool solvency across ALL open pairs per venue (including held legs with
    # missing quotes valued at their last valid marks, and using actual remaining realized equity).
    venue_relief_by_coin: dict[str, float] = {}
    if positions:
        post_mtm_eq_all = float(state.get("equity_usd", cfg.starting_capital_usd)) + tick_funding_usd + tick_basis_mtm_usd
        open_net_pnl_sum = 0.0
        hl_pnl_sum = 0.0
        hl_maint_sum = 0.0
        hl_losses: dict[str, float] = {}
        oth_by_venue: dict[str, list[tuple[str, dict[str, Any], float, float]]] = {}
        for c_k, p_v in positions.items():
            p_v["split_margin_leg_liquidated"] = False
            h_cur_px = float(p_v.get("last_hl_px") or p_v.get("entry_hl_px") or 0.0)
            o_cur_px = float(
                p_v.get("last_other_px")
                or p_v.get("last_lt_px")
                or p_v.get("entry_other_px")
                or p_v.get("entry_lt_px")
                or 0.0
            )
            ent_hl_p = float(p_v.get("entry_hl_px") or h_cur_px)
            ent_oth_p = float(p_v.get("entry_other_px") or p_v.get("entry_lt_px") or o_cur_px)
            hl_sgn_v = float(p_v.get("hl_sign", -1.0))
            notional_v = float(p_v.get("leg_notional_usd", cfg.slot_notional_usd) or 0.0)
            hl_q_v = float(p_v.get("hl_qty") or (notional_v / ent_hl_p if ent_hl_p > 0 else 0.0))
            oth_q_v = float(p_v.get("other_qty") or (notional_v / ent_oth_p if ent_oth_p > 0 else 0.0))
            hl_ntl_v = hl_q_v * h_cur_px if h_cur_px > 0 else float(p_v.get("hl_notional_usd") or notional_v)
            oth_ntl_v = oth_q_v * o_cur_px if o_cur_px > 0 else float(p_v.get("other_notional_usd") or notional_v)
            pair_cost = float(p_v.get("cum_cost_usd", 0.0) or 0.0)
            hl_leg_net = (
                hl_sgn_v * hl_q_v * (h_cur_px - ent_hl_p)
                + float(p_v.get("cum_hl_funding_usd", 0.0) or 0.0)
                - 0.5 * pair_cost
            )
            oth_leg_net = (
                (-hl_sgn_v) * oth_q_v * (o_cur_px - ent_oth_p)
                + float(p_v.get("cum_other_funding_usd", 0.0) or 0.0)
                - 0.5 * pair_cost
            )
            open_net_pnl_sum += hl_leg_net + oth_leg_net
            hl_pnl_sum += hl_leg_net
            hl_maint_sum += hl_ntl_v * leg_maintenance_margin_rate(as_float(p_v.get("hl_max_leverage"), 0.0))
            if hl_leg_net < 0.0:
                hl_losses[c_k] = -hl_leg_net
            v_name = str(p_v.get("other_dex") or "lighter")
            oth_by_venue.setdefault(v_name, []).append((c_k, p_v, oth_leg_net, oth_ntl_v))

        realized_sleeve_eq = max(0.0, post_mtm_eq_all - open_net_pnl_sum)
        hl_pool_base = realized_sleeve_eq * cfg.venue_margin_share
        hl_pool_eq = hl_pool_base + hl_pnl_sum
        if hl_maint_sum > 0.0 and hl_pool_eq <= hl_maint_sum:
            for p_v in positions.values():
                p_v["split_margin_leg_liquidated"] = True
            hl_deficit = max(0.0, -hl_pool_eq)
            if hl_deficit > 0.0 and hl_losses:
                loss_tot = sum(hl_losses.values())
                for c_k, l_v in hl_losses.items():
                    venue_relief_by_coin[c_k] = venue_relief_by_coin.get(c_k, 0.0) + (
                        hl_deficit * (l_v / loss_tot) if loss_tot > 0 else 0.0
                    )

        oth_total_entry = sum(
            float(p_v.get("leg_notional_usd", 0.0) or 0.0)
            for pairs_v in oth_by_venue.values()
            for _, p_v, _, _ in pairs_v
        )
        oth_capital_budget = realized_sleeve_eq * max(0.0, 1.0 - cfg.venue_margin_share)
        for pairs_v in oth_by_venue.values():
            v_entry_sum = sum(float(p_v.get("leg_notional_usd", 0.0) or 0.0) for _, p_v, _, _ in pairs_v)
            v_share = (v_entry_sum / oth_total_entry) if oth_total_entry > 0.0 else 0.0
            v_pool_base = oth_capital_budget * v_share
            v_pnl_sum = sum(oth_leg_net for _, _, oth_leg_net, _ in pairs_v)
            v_maint_sum = sum(oth_ntl_v * leg_maintenance_margin_rate(None) for _, _, _, oth_ntl_v in pairs_v)
            v_pool_eq = v_pool_base + v_pnl_sum
            if v_maint_sum > 0.0 and v_pool_eq <= v_maint_sum:
                v_losses = {
                    c_k: -oth_leg_net
                    for c_k, _, oth_leg_net, _ in pairs_v
                    if oth_leg_net < 0.0
                }
                for c_k, _, _, _ in pairs_v:
                    positions[c_k]["split_margin_leg_liquidated"] = True
                v_deficit = max(0.0, -v_pool_eq)
                if v_deficit > 0.0 and v_losses:
                    v_loss_tot = sum(v_losses.values())
                    for c_k, l_v in v_losses.items():
                        venue_relief_by_coin[c_k] = venue_relief_by_coin.get(c_k, 0.0) + (
                            v_deficit * (l_v / v_loss_tot) if v_loss_tot > 0 else 0.0
                        )
    tick.venue_relief_by_coin = venue_relief_by_coin


def apply_nav_guard(tick: CrossDexTick, positions_backup: dict[str, dict[str, Any]]) -> None:
    """Bounded NAV sanity guard: clamp an anomalous single-tick MTM jump until it persists >= 1h."""
    state = tick.state
    cfg = tick.cfg
    ts_ms = tick.ts_ms
    prev_ms = tick.prev_ms
    tick_funding_usd = tick.tick_funding_usd
    tick_basis_mtm_usd = tick.tick_basis_mtm_usd
    tick_idle_yield_usd = tick.tick_idle_yield_usd
    prev_equity = as_float(state.get("equity_usd"), cfg.starting_capital_usd)
    # The relief of a liquidated pool is booked at the forced close, after this guard: a jump in either reading counts.
    marked_pnl = tick_funding_usd + tick_basis_mtm_usd + tick_idle_yield_usd
    raw_tick_pnl = max(marked_pnl, marked_pnl + sum(tick.venue_relief_by_coin.values()), key=abs)
    raw_ret_pct = (raw_tick_pnl / prev_equity * 100.0) if prev_equity > 0 else 0.0
    pending_raw = as_int(state.get("nav_guard_pending_ms"), 0)
    nav_guard_pending: int | None = pending_raw if pending_raw > 0 else None
    pending_ret_raw = state.get("nav_guard_pending_ret_pct")
    pending_ret_f = as_float(pending_ret_raw, float("nan")) if pending_ret_raw is not None else float("nan")
    nav_guard_pending_ret: float | None = pending_ret_f if math.isfinite(pending_ret_f) else None
    jump_exceeded = (
        prev_ms > 0
        and prev_equity > 0
        and (
            (not math.isfinite(raw_ret_pct))
            or (cfg.max_tick_nav_jump_pct > 0.0 and abs(raw_ret_pct) > cfg.max_tick_nav_jump_pct)
        )
    )
    nav_guard_triggered = False
    nav_guard_reason = ""
    if jump_exceeded and nav_guard_pending is not None and ts_ms - nav_guard_pending >= NAV_GUARD_CONFIRM_MS:
        confirmed = math.isfinite(raw_ret_pct) and (
            nav_guard_pending_ret is None
            or (
                (raw_ret_pct * nav_guard_pending_ret) > 0.0
                and abs(raw_ret_pct - nav_guard_pending_ret)
                <= max(cfg.max_tick_nav_jump_pct, 0.5 * abs(nav_guard_pending_ret))
            )
        )
        if confirmed:
            nav_guard_reason = (
                f"Tick NAV jump {raw_ret_pct:+.2f}% persisted since the clamped tick; "
                "accepted as genuine"
            )
            nav_guard_pending = None
            nav_guard_pending_ret = None
            jump_exceeded = False
        else:
            nav_guard_pending = ts_ms
            nav_guard_pending_ret = round(raw_ret_pct, 6) if math.isfinite(raw_ret_pct) else None
    elif not jump_exceeded:
        nav_guard_pending = None
        nav_guard_pending_ret = None
    if jump_exceeded:
        if nav_guard_pending is None:
            nav_guard_pending = ts_ms
        if nav_guard_pending_ret is None:
            nav_guard_pending_ret = round(raw_ret_pct, 6) if math.isfinite(raw_ret_pct) else None
        nav_guard_triggered = True
        nav_guard_reason = (
            "Tick NAV jump non-finite; clamping MTM & freezing rebalance"
            if not math.isfinite(raw_ret_pct)
            else (
                f"Tick NAV jump {raw_ret_pct:+.2f}% exceeded "
                f"+/-{cfg.max_tick_nav_jump_pct:.1f}% guard; clamping MTM & freezing rebalance"
            )
        )
        state["nav_guard_triggers"] = as_int(state.get("nav_guard_triggers"), 0) + 1
        tick.positions = positions_backup
        tick.tick_funding_usd = 0.0
        tick.tick_basis_mtm_usd = 0.0
        tick.tick_idle_yield_usd = 0.0
    tick.nav_guard_triggered = nav_guard_triggered
    tick.nav_guard_reason = nav_guard_reason
    tick.nav_guard_pending = nav_guard_pending
    tick.nav_guard_pending_ret = nav_guard_pending_ret
