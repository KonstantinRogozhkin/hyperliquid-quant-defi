"""Closing one pair: exit costs at the current books, realized P&L, trade row and re-entry blocks."""

from __future__ import annotations

from hl_quant import cross_dex_scanner as cds
from hl_quant.apps.hip3.context import Hip3Tick
from hl_quant.apps.hip3.pricing import (
    _book_half_spread_bps,
    _is_rfq_venue_market,
    _leg_fee_bps,
    _leg_rfq_vwap_slip_bps,
    _pos_has_rfq_leg,
    _split_raw_l2_book,
)
from hl_quant.apps.hip3.state import PROTECTIVE_EXIT_REASONS
from hl_quant.common.num import as_float, opt_finite_float
from hl_quant.diagnostics.telemetry.recording import finalize_closed_position_timeline
from hl_quant.persistence_clock import streak_count


def close_position(tk: Hip3Tick, close_base: str, reason: str) -> bool:
    """Close one pair at the current marks (formerly the tick's ``_close_hip3_position`` closure)."""
    admission = tk.admission
    by_symbol = tk.by_symbol
    cfg = tk.cfg
    closed_this_tick = tk.closed_this_tick
    compute_passive_execution_quote = tk.compute_passive_execution_quote
    get_book = tk.get_book
    positions = tk.positions
    protective_until = tk.protective_until
    reentry_pending = tk.reentry_pending
    state = tk.state
    state_dir = tk.state_dir
    trade_rows = tk.trade_rows
    ts_ms = tk.ts_ms
    c_pos = positions[close_base]
    cs_mkt = by_symbol.get(str(c_pos["short_symbol"]))
    cl_mkt = by_symbol.get(str(c_pos["long_symbol"]))
    notional = float(c_pos["leg_notional_usd"])
    s_qty = float(c_pos.get("short_qty") or 0.0)
    l_qty = float(c_pos.get("long_qty") or 0.0)
    exit_notional = (
        0.5 * (s_qty * cs_mkt.mark_px + l_qty * cl_mkt.mark_px)
        if (cs_mkt and cl_mkt and s_qty > 0 and l_qty > 0)
        else notional
    )
    is_forced_liq = reason == "split_margin_leg_liquidation"
    r_low = str(reason or "").lower()
    c_live_apr = float(c_pos.get("live_spread_apr_pct", 0.0))
    is_hard_or_emerg_flip = (
        c_live_apr <= cfg.emergency_flip_apr_pct
        or (
            c_live_apr <= cfg.hard_flip_apr_pct
            and streak_count(c_pos.get("hard_flip_streak")) >= max(1, cfg.hard_flip_confirm_ticks)
        )
    )
    is_protective_exit = (
        is_forced_liq
        or is_hard_or_emerg_flip
        or r_low.startswith("hard_")
        or r_low.startswith("emergency_")
        or "liq" in r_low
        or "oracle_div" in r_low
        or "missing" in r_low
        or "basis" in r_low
        or "margin" in r_low
        or "stop" in r_low
    )
    use_alo_exit = bool(cfg.use_alo_maker_active and not is_forced_liq)
    l2_slip = 0.0 if use_alo_exit else 2.0
    exit_tif = "Alo" if use_alo_exit else "Ioc"
    exit_short_limit_px: float | None = None
    exit_long_limit_px: float | None = None
    exit_post_only_safe = True
    if use_alo_exit:
        if cs_mkt and cl_mkt:
            raw_s_book = get_book(cs_mkt.full_symbol)
            raw_l_book = get_book(cl_mkt.full_symbol)
            cs_is_rfq = _is_rfq_venue_market(cs_mkt)
            cl_is_rfq = _is_rfq_venue_market(cl_mkt)
            cs_q = (
                None
                if cs_is_rfq
                else compute_passive_execution_quote(
                    cs_mkt.full_symbol,
                    "buy",
                    l2_book=raw_s_book,
                    mid_px=cs_mkt.mark_px,
                    notional_usd=exit_notional,
                    growth_mode=cs_mkt.growth_mode,
                    maker_fee_bps=_leg_fee_bps(cs_mkt, use_taker=False),
                    urgency=cfg.passive_urgency,
                    horizon_sec=cfg.passive_horizon_sec,
                    reduce_only=True,
                    now_ms=ts_ms,
                )
            )
            cl_q = (
                None
                if cl_is_rfq
                else compute_passive_execution_quote(
                    cl_mkt.full_symbol,
                    "sell",
                    l2_book=raw_l_book,
                    mid_px=cl_mkt.mark_px,
                    notional_usd=exit_notional,
                    growth_mode=cl_mkt.growth_mode,
                    maker_fee_bps=_leg_fee_bps(cl_mkt, use_taker=False),
                    urgency=cfg.passive_urgency,
                    horizon_sec=cfg.passive_horizon_sec,
                    reduce_only=True,
                    now_ms=ts_ms,
                )
            )
            exit_fee_bps = (
                (_leg_fee_bps(cs_mkt, use_taker=True) if cs_q is None else float(cs_q.maker_fee_bps))
                + (_leg_fee_bps(cl_mkt, use_taker=True) if cl_q is None else float(cl_q.maker_fee_bps))
            )
            exit_short_limit_px = None if cs_q is None else cs_q.limit_px
            exit_long_limit_px = None if cl_q is None else cl_q.limit_px
            exit_post_only_safe = bool(
                (cs_is_rfq or (cs_q is not None and cs_q.post_only_safe and cs_q.halt_reason is None))
                and (cl_is_rfq or (cl_q is not None and cl_q.post_only_safe and cl_q.halt_reason is None))
            )
            if not exit_post_only_safe:
                if not is_protective_exit:
                    return False
                exit_tif = "Ioc"
                exit_short_limit_px = None
                exit_long_limit_px = None
                sb, sa = _split_raw_l2_book(raw_s_book)
                lb, la = _split_raw_l2_book(raw_l_book)
                _, sl, full_ok = cds.compute_executable_cross_dex_entry_bps(
                    sb, sa, lb, la, short_hl=False, clip_usd=exit_notional
                )
                l2_slip = sl if (sl is not None and full_ok) else max(float(sl or 0.0), 2.0)
                exec_slip = max(l2_slip, 2.0)
                exit_fee_bps = _leg_fee_bps(cs_mkt, use_taker=True) + _leg_fee_bps(
                    cl_mkt, use_taker=True
                )
            else:
                s_exit_slip = (
                    _leg_rfq_vwap_slip_bps(raw_s_book, side="buy", clip_usd=exit_notional)
                    if cs_is_rfq
                    else (
                        cfg.alo_adverse_selection_half_spread_mult * _book_half_spread_bps(raw_s_book)
                        if cfg.alo_adverse_selection_half_spread_mult > 0.0
                        else 0.0
                    )
                )
                l_exit_slip = (
                    _leg_rfq_vwap_slip_bps(raw_l_book, side="sell", clip_usd=exit_notional)
                    if cl_is_rfq
                    else (
                        cfg.alo_adverse_selection_half_spread_mult * _book_half_spread_bps(raw_l_book)
                        if cfg.alo_adverse_selection_half_spread_mult > 0.0
                        else 0.0
                    )
                )
                exec_slip = round(s_exit_slip + l_exit_slip, 4)
        else:
            exit_fee_bps = float(c_pos.get("entry_fee_bps", 0.6))
            exit_short_limit_px = float(c_pos.get("last_short_px") or 0.0) or None
            exit_long_limit_px = float(c_pos.get("last_long_px") or 0.0) or None
            exec_slip = (
                as_float(c_pos.get("entry_alo_adverse_bps"), 0.0)
                if (cfg.alo_adverse_selection_half_spread_mult > 0.0 or _pos_has_rfq_leg(c_pos))
                else 0.0
            )
    elif cs_mkt and cl_mkt:
        sb, sa = _split_raw_l2_book(get_book(cs_mkt.full_symbol))
        lb, la = _split_raw_l2_book(get_book(cl_mkt.full_symbol))
        _, sl, full_ok = cds.compute_executable_cross_dex_entry_bps(
            sb, sa, lb, la, short_hl=False, clip_usd=exit_notional
        )
        l2_slip = sl if (sl is not None and full_ok) else max(float(sl or 0.0), 2.0)
        exec_slip = l2_slip
        exit_fee_bps = _leg_fee_bps(cs_mkt, use_taker=True) + _leg_fee_bps(
            cl_mkt, use_taker=True
        )
        exit_post_only_safe = False
    else:
        default_taker_bps = 1.8 if c_pos.get("both_growth_mode", True) else 9.0
        exit_fee_bps = max(default_taker_bps, float(c_pos.get("entry_fee_bps", default_taker_bps)))
        exec_slip = l2_slip
        exit_post_only_safe = False
    exit_cost_bps = exit_fee_bps + exec_slip
    exit_cost_usd = exit_notional * exit_cost_bps * 1e-4
    if reason == "split_margin_leg_liquidation" and cs_mkt and cl_mkt and s_qty > 0 and l_qty > 0:
        lev_liq = max(float(c_pos.get("per_leg_leverage") or cfg.per_leg_leverage), 1.0)
        init_m_liq = notional / lev_liq
        ent_s = float(c_pos.get("entry_short_px") or cs_mkt.mark_px)
        ent_l = float(c_pos.get("entry_long_px") or cl_mkt.mark_px)
        s_upnl_liq = -s_qty * (cs_mkt.mark_px - ent_s)
        l_upnl_liq = l_qty * (cl_mkt.mark_px - ent_l)
        s_def = max(0.0, -(init_m_liq + float(c_pos.get("cum_short_funding_usd", 0.0)) + s_upnl_liq))
        l_def = max(0.0, -(init_m_liq + float(c_pos.get("cum_long_funding_usd", 0.0)) + l_upnl_liq))
        relief = s_def + l_def
        if relief > 0.0:
            tk.tick_basis_mtm_usd += relief
            c_pos["cum_basis_mtm_usd"] = round(float(c_pos.get("cum_basis_mtm_usd", 0.0)) + relief, 4)
    tk.tick_costs_usd += exit_cost_usd
    c_pos["cum_cost_usd"] = round(float(c_pos.get("cum_cost_usd", 0.0)) + exit_cost_usd, 4)
    final_net = round(c_pos["cum_funding_usd"] + c_pos["cum_basis_mtm_usd"] - c_pos["cum_cost_usd"], 4)
    if reason == "apr_decay" and final_net < 0:
        reentry_pending.add(close_base)
    state["closed_pairs_count"] = int(state.get("closed_pairs_count", 0)) + 1
    closed_payback_metric = (
        c_pos["cum_funding_usd"]
        if cfg.payback_funding_only
        else (c_pos["cum_funding_usd"] + c_pos["cum_basis_mtm_usd"])
    )
    paid_back = closed_payback_metric >= c_pos["cum_cost_usd"]
    if paid_back:
        state["payback_achieved_count"] = int(state.get("payback_achieved_count", 0)) + 1
    trade_rows.append(
        {
            "ts_ms": ts_ms,
            "action": "CLOSE",
            "exit_reason": reason,
            "base_symbol": close_base,
            "short_symbol": c_pos["short_symbol"],
            "long_symbol": c_pos["long_symbol"],
            "any_only_isolated": bool(c_pos.get("any_only_isolated", False)),
            "both_growth_mode": bool(c_pos.get("both_growth_mode", False)),
            "execution_tif": exit_tif,
            "limit_px": exit_short_limit_px,
            "exit_short_limit_px": exit_short_limit_px,
            "exit_long_limit_px": exit_long_limit_px,
            "post_only_safe": exit_post_only_safe,
            "leg_notional_usd": notional,
            "margin_locked_usd": float(c_pos.get("margin_locked_usd", 0.0)),
            "spread_apr_pct": float(c_pos.get("live_spread_apr_pct", 0.0)),
            "oracle_div_bps": float(c_pos.get("live_oracle_div_bps", 0.0)),
            "l2_slip_bps": round(l2_slip, 2),
            "cost_usd": round(exit_cost_usd, 4),
            "round_trip_cost_usd": round(float(c_pos.get("cum_cost_usd", 0.0)), 4),
            "hours_held": float(c_pos.get("hours_held", 0.0)),
            "final_net_pnl_usd": final_net,
            "funding_pnl_usd": round(float(c_pos.get("cum_funding_usd", 0.0)), 4),
            "basis_pnl_usd": round(float(c_pos.get("cum_basis_mtm_usd", 0.0)), 4),
            "entry_spread_apr_pct": float(c_pos.get("entry_spread_apr_pct", 0.0)),
            "min_payback_hours_at_entry": opt_finite_float(c_pos.get("entry_payback_hours")),
            "paid_back": paid_back,
            "mae_bps": c_pos.get("mae_bps"),
            "mfe_bps": c_pos.get("mfe_bps"),
        }
    )
    finalize_closed_position_timeline(
        state_dir,
        strategy_id="hip3_paper",
        pair=close_base,
        pos=c_pos,
        ts_ms=ts_ms,
        exit_reason=reason or "apr_decay",
        spot_1h_apr=float(c_pos.get("live_spread_apr_pct", 0.0)),
        ewma_24h_apr=opt_finite_float(c_pos.get("ewma_spread_apr_pct")),
        cum_funding_usd=float(c_pos.get("cum_funding_usd", 0.0)),
        cum_fees_usd=float(c_pos.get("cum_cost_usd", 0.0)),
        net_pnl_usd=final_net,
    )
    if admission:
        admission.close(close_base, c_pos, trade_rows[-1], cooldown_hours=min(
            cfg.max_payback_hours, max(cfg.min_hold_hours_before_soft_exit, as_float(c_pos.get("entry_payback_hours")))
        ))
    positions.pop(close_base, None)
    closed_this_tick.add(close_base)
    if reason in PROTECTIVE_EXIT_REASONS and cfg.protective_exit_reentry_cooldown_hours > 0.0:
        protective_until[close_base] = ts_ms + int(cfg.protective_exit_reentry_cooldown_hours * 3_600_000)
    return True
