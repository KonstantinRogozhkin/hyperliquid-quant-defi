"""Exits: cross-margin liquidation, stops, time-stop, mean reversion, cointegration / vol-jump, cap trims, partial TP."""

from __future__ import annotations

import math

from hl_quant.apps.stat_arb.context import StatArbTick
from hl_quant.apps.stat_arb.execution import _quote_alo_pair_legs
from hl_quant.common.num import as_float, opt_finite_float
from hl_quant.diagnostics.telemetry.recording import finalize_closed_position_timeline


def evaluate_exits(tk: StatArbTick) -> None:
    """3. Evaluate exits of the open pairs."""
    book_fetcher = tk.book_fetcher
    cfg = tk.cfg
    closed_this_tick = tk.closed_this_tick
    hl_q = tk.hl_q
    http_client = tk.http_client
    info_url = tk.info_url
    l2_books = tk.l2_books
    l2_cache = tk.l2_cache
    live_marks = tk.live_marks
    maker_fee_bps_by_coin = tk.maker_fee_bps_by_coin
    marks = tk.marks
    obs_utc = tk.obs_utc
    positions = tk.positions
    rates_h = tk.rates_h
    sig_by_pair = tk.sig_by_pair
    state = tk.state
    state_dir = tk.state_dir
    trade_rows = tk.trade_rows
    ts_ms = tk.ts_ms
    vol_stats_by_pair = tk.vol_stats_by_pair
    # Settle any negative cross-margin locked shortfall against free_cash so locked_total >= 0.0
    # always holds and compute_treasury_auto_sweep preserves equity == free_cash + swept + locked.
    for p_settle in positions.values():
        m_locked = as_float(p_settle.get("margin_locked_usd"))
        if m_locked < 0.0:
            tk.free_cash = round(tk.free_cash + m_locked, 4)
            p_settle["margin_locked_usd"] = 0.0
    post_mtm_eq = tk.free_cash + sum(as_float(p.get("margin_locked_usd")) for p in positions.values())
    net_coin_notional: dict[str, float] = {}
    for p in positions.values():
        ca_n = str(p.get("coin_a") or "").strip()
        cb_n = str(p.get("coin_b") or "").strip()
        sgn_a = 1.0 if as_float(p.get("sign_a"), 1.0) >= 0.0 else -1.0
        if ca_n:
            net_coin_notional[ca_n] = net_coin_notional.get(ca_n, 0.0) + sgn_a * as_float(p.get("notional_a_usd"))
        if cb_n:
            net_coin_notional[cb_n] = net_coin_notional.get(cb_n, 0.0) - sgn_a * as_float(p.get("notional_b_usd"))
    post_mtm_net_gross = sum(abs(v) for v in net_coin_notional.values())
    acct_liquidated = bool(positions) and post_mtm_net_gross > 0.0 and post_mtm_eq <= 0.025 * post_mtm_net_gross
    for pair_id in list(positions.keys()):
        pos = positions[pair_id]
        sig = sig_by_pair.get(pair_id) or {}
        v_stats = vol_stats_by_pair.get(pair_id) or {}
        z = sig.get("zscore")
        sign_a = as_float(pos.get("sign_a"), 1.0)
        ntl_a = as_float(pos.get("notional_a_usd"), cfg.slot_notional_usd)
        ntl_b = as_float(pos.get("notional_b_usd"), cfg.slot_notional_usd)
        leg_ntl = 0.5 * (ntl_a + ntl_b)
        exit_reason = ""
        is_voluntary_tp = False
        entry_hl = as_float(pos.get("entry_half_life_hours"))
        hours_held = as_float(pos.get("hours_held"))

        # Pre-compute ALO exit quote when enabled and live marks or L2 books exist
        ca = str(pos.get("coin_a") or "")
        cb_coin = str(pos.get("coin_b") or "")
        has_live_marks = marks.get(ca, 0.0) > 0.0 and marks.get(cb_coin, 0.0) > 0.0
        has_books = (
            (l2_books is not None and ca in l2_books and cb_coin in l2_books)
            or book_fetcher is not None
        )
        q_exit_a = q_exit_b = None
        eff_exit_bps_a = eff_exit_bps_b = cfg.one_way_cost_bps
        exit_slip_bps: list[float] = []
        if cfg.use_alo_maker and (has_live_marks or has_books):
            close_side_a = "sell" if sign_a > 0 else "buy"
            close_side_b = "buy" if sign_a > 0 else "sell"
            q_exit_a, q_exit_b, eff_exit_bps_a, eff_exit_bps_b = _quote_alo_pair_legs(
                ca,
                cb_coin,
                close_side_a,
                close_side_b,
                ntl_a,
                ntl_b,
                marks=marks,
                hl_quotes=hl_q,
                l2_books=l2_books,
                book_fetcher=book_fetcher,
                http_client=http_client,
                live_marks_provided=(live_marks is not None),
                info_url=info_url,
                cfg=cfg,
                ts_ms=ts_ms,
                reduce_only=True,
                l2_cache=l2_cache,
                maker_fee_bps_by_coin=maker_fee_bps_by_coin,
                out_slippage_bps=exit_slip_bps,
            )
            alo_exit_safe = bool(
                q_exit_a.post_only_safe
                and q_exit_b.post_only_safe
                and q_exit_a.halt_reason is None
                and q_exit_b.halt_reason is None
            )
            alo_exit_cost = ntl_a * (eff_exit_bps_a / 1e4) + ntl_b * (eff_exit_bps_b / 1e4)
            alo_exit_slippage_usd = (
                ntl_a * (exit_slip_bps[0] / 1e4) + ntl_b * (exit_slip_bps[1] / 1e4)
                if len(exit_slip_bps) == 2
                else 0.0
            )
        elif cfg.use_alo_maker:
            alo_exit_safe = False
            alo_exit_cost = 2.0 * leg_ntl * (cfg.one_way_cost_bps / 1e4)
            alo_exit_slippage_usd = 0.0
        else:
            alo_exit_safe = True
            alo_exit_cost = 2.0 * leg_ntl * (cfg.one_way_cost_bps / 1e4)
            alo_exit_slippage_usd = 0.0

        avg_leg_ntl_chk = max(0.5 * (ntl_a + ntl_b), 1.0)
        net_pnl_bps = (as_float(pos.get("net_pnl_usd")) / avg_leg_ntl_chk) * 1e4
        gross_pnl_bps = (as_float(pos.get("cum_pair_pnl_usd")) / avg_leg_ntl_chk) * 1e4
        sigma_24h_bps_pos = max(
            10.0,
            as_float(sig.get("sigma_spread_24h"), as_float(pos.get("entry_spread_vol"), 0.015) * math.sqrt(24.0)) * 1e4,
        )
        if bool(pos.get("partial_tp_taken", False)) and cfg.mfe_trailing_stop_vol_mult > 0.0:
            mfe_tr_now = opt_finite_float(pos.get("mfe_bps"))
            if mfe_tr_now is not None:
                dyn_trail_bps = mfe_tr_now - float(cfg.mfe_trailing_stop_vol_mult) * sigma_24h_bps_pos
                cur_trail_bps = as_float(pos.get("trailing_stop_bps"), cfg.mfe_breakeven_stop_bps)
                pos["trailing_stop_bps"] = round(
                    max(cur_trail_bps, float(cfg.mfe_breakeven_stop_bps), dyn_trail_bps),
                    2,
                )
        eff_max_loss_bps = max(0.0, float(cfg.max_loss_bps))
        if eff_max_loss_bps > 0.0 and float(cfg.max_loss_spread_vol_mult) > 0.0:
            ent_sv = as_float(pos.get("entry_spread_vol"), 0.0)
            if ent_sv > 1e-8:
                vol_stop = float(cfg.max_loss_spread_vol_mult) * ent_sv * 1e4
                eff_max_loss_bps = max(eff_max_loss_bps, vol_stop)
            if float(cfg.max_loss_vol_cap_bps) > 0.0:
                eff_max_loss_bps = min(eff_max_loss_bps, float(cfg.max_loss_vol_cap_bps))
        if acct_liquidated:
            exit_reason = "cross_margin_liquidation"
        elif hours_held >= cfg.max_hold_hours:
            exit_reason = "max_hold"
        elif eff_max_loss_bps > 0.0 and net_pnl_bps <= -eff_max_loss_bps:
            exit_reason = f"stop_loss_bps({net_pnl_bps:+.1f}bps)"
        elif cfg.time_stop_half_life_mult > 0.0 and entry_hl > 0.0 and hours_held > cfg.time_stop_half_life_mult * entry_hl:
            exit_reason = f"time_stop({hours_held:.1f}h>{cfg.time_stop_half_life_mult:.1f}x{entry_hl:.1f}h)"
        elif z is not None and abs(float(z)) >= max(
            cfg.stop_z,
            as_float(pos.get("effective_stop_z"), cfg.stop_z),
            (abs(as_float(pos.get("entry_z"), 0.0)) + float(cfg.min_stop_z_distance))
            if (float(cfg.min_stop_z_distance) > 0.0 and abs(as_float(pos.get("entry_z"), 0.0)) > 0.0)
            else 0.0,
        ):
            exit_reason = f"stop_z({z:+.2f})"
        elif bool(pos.get("partial_tp_taken", False)) and net_pnl_bps <= as_float(pos.get("trailing_stop_bps"), cfg.mfe_breakeven_stop_bps):
            be_bps = as_float(pos.get("trailing_stop_bps"), cfg.mfe_breakeven_stop_bps)
            exit_reason = f"mfe_breakeven_stop({net_pnl_bps:+.1f}bps<={be_bps:+.1f}bps)"
            is_voluntary_tp = net_pnl_bps > 0.0
        elif z is not None:
            pos_net_fund_apr_pct = 0.0
            if rates_h and cfg.pos_funding_apr_thresh > 0.0:
                r_a_pos = float(rates_h.get(ca, 0.0))
                r_b_pos = float(rates_h.get(cb_coin, 0.0))
                net_f_h = ((-sign_a) * ntl_a * r_a_pos + sign_a * ntl_b * r_b_pos) / avg_leg_ntl_chk
                pos_net_fund_apr_pct = net_f_h * 8760.0 * 100.0
            eff_exit_z = (
                float(cfg.pos_funding_exit_z)
                if (cfg.pos_funding_apr_thresh > 0.0 and pos_net_fund_apr_pct >= float(cfg.pos_funding_apr_thresh))
                else float(cfg.exit_z)
            )
            if (
                cfg.enable_adaptive_hl_exit
                and entry_hl > 0.0
                and hours_held >= cfg.adaptive_hl_decay_start_mult * entry_hl
            ):
                decay_frac = min(
                    1.0,
                    (hours_held - cfg.adaptive_hl_decay_start_mult * entry_hl) / max(entry_hl, 6.0),
                )
                eff_exit_z = max(
                    eff_exit_z,
                    float(cfg.exit_z) + decay_frac * (float(cfg.adaptive_hl_max_exit_z) - float(cfg.exit_z)),
                )
            # When positive-carry asymmetric exit holds past zero (eff_exit_z < 0), require spread
            # to reach -eff_exit_z (for sign_a > 0) or +eff_exit_z (for sign_a < 0) before TP.
            if eff_exit_z < 0.0:
                crossed_zero = (sign_a > 0 and float(z) >= -eff_exit_z) or (sign_a < 0 and float(z) <= eff_exit_z)
                in_tp_band = crossed_zero
            else:
                crossed_zero = (sign_a > 0 and float(z) >= 0.0) or (sign_a < 0 and float(z) <= 0.0)
                in_tp_band = (sign_a > 0 and float(z) >= -eff_exit_z) or (sign_a < 0 and float(z) <= eff_exit_z)
            roe_ok = cfg.min_take_profit_roe_bps <= 0.0 or gross_pnl_bps >= cfg.min_take_profit_roe_bps or abs(float(z)) <= 0.1
            if crossed_zero:
                if not (cfg.use_alo_maker and not alo_exit_safe):
                    exit_reason = f"mean_reverted({z:+.2f})"
                    is_voluntary_tp = True
            elif in_tp_band and roe_ok:
                if not (cfg.use_alo_maker and not alo_exit_safe):
                    est_rt_cost = as_float(pos.get("cum_cost_usd")) + alo_exit_cost
                    gross_pnl_now = as_float(pos.get("cum_pair_pnl_usd"))
                    if cfg.min_tp_cost_mult <= 0.0 or gross_pnl_now > cfg.min_tp_cost_mult * est_rt_cost:
                        exit_reason = f"mean_reverted({z:+.2f})"
                        is_voluntary_tp = True

        if not exit_reason and cfg.enable_cointegration_break_exit and as_float(sig.get("std_log_ratio")) > 1e-8:
            adf_cur = sig.get("adf_tstat")
            hurst_cur = sig.get("hurst")
            hl_cur = sig.get("half_life_hours")
            hl_broken = hl_cur is None or cfg.max_half_life_hours <= 0.0 or float(hl_cur) > cfg.max_half_life_hours
            if (
                adf_cur is not None
                and float(adf_cur) > cfg.exit_max_adf_tstat
                and hurst_cur is not None
                and float(hurst_cur) > cfg.exit_max_hurst
                and hl_broken
            ):
                exit_reason = f"cointegration_break(adf={float(adf_cur):.2f},hurst={float(hurst_cur):.2f})"

        if not exit_reason and cfg.enable_vol_jump_exit:
            recent_dv = as_float(v_stats.get("recent_diff_vol"))
            base_dv = max(as_float(v_stats.get("base_diff_vol")), as_float(pos.get("entry_diff_vol")))
            eff_vol_ratio = (
                (recent_dv / base_dv)
                if (base_dv > 1e-8 and recent_dv > 0.0)
                else as_float(v_stats.get("vol_jump_ratio"), 1.0)
            )
            if eff_vol_ratio >= cfg.vol_jump_exit_mult:
                exit_reason = f"vol_jump_stop(ratio={eff_vol_ratio:.2f}x)"

        cap_trimmed_this_tick = False
        eff_gross_cap_frac = cfg.effective_max_pair_gross_equity_frac
        eff_leg_cap_frac = cfg.effective_max_leg_equity_share
        if (
            not exit_reason
            and post_mtm_eq > 0.0
            and (eff_gross_cap_frac > 0.0 or eff_leg_cap_frac > 0.0)
        ):
            cur_gross = ntl_a + ntl_b
            max_leg_ntl = max(ntl_a, ntl_b)
            gross_ceiling = (eff_gross_cap_frac * post_mtm_eq) if eff_gross_cap_frac > 0.0 else float("inf")
            leg_ceiling = (eff_leg_cap_frac * post_mtm_eq) if eff_leg_cap_frac > 0.0 else float("inf")
            hyst_mult = 1.0 + max(0.005, float(cfg.cap_trim_hysteresis_frac))
            if (cur_gross > gross_ceiling * hyst_mult) or (max_leg_ntl > leg_ceiling * hyst_mult):
                scale_factor = min(
                    (gross_ceiling / cur_gross) if (cur_gross > 0.0 and math.isfinite(gross_ceiling)) else 1.0,
                    (leg_ceiling / max_leg_ntl) if (max_leg_ntl > 0.0 and math.isfinite(leg_ceiling)) else 1.0,
                )
                if scale_factor < 0.01:
                    exit_reason = "cap_trim_full_close"
                elif scale_factor < 1.0:
                    keep_frac = min(1.0, scale_factor)
                    trim_frac = 1.0 - keep_frac
                    trim_ntl_a = ntl_a * trim_frac
                    trim_ntl_b = ntl_b * trim_frac
                    trim_leg_ntl = 0.5 * (trim_ntl_a + trim_ntl_b)
                    severe_breach = (cur_gross > gross_ceiling * 1.05) or (max_leg_ntl > leg_ceiling * 1.05)
                    if (not severe_breach) and trim_leg_ntl < max(0.0, float(cfg.cap_trim_min_notional_usd)):
                        trim_leg_ntl = 0.0
                if not exit_reason and scale_factor < 1.0 and trim_leg_ntl > 0.0:
                    if cfg.use_alo_maker and (has_live_marks or has_books):
                        if alo_exit_safe:
                            trim_exit_cost = alo_exit_cost * trim_frac
                            trim_exit_slippage = alo_exit_slippage_usd * trim_frac
                            trim_mode = "ALO"
                            trim_tif = "Alo"
                        else:
                            trim_exit_cost = 2.0 * trim_leg_ntl * (cfg.one_way_cost_bps / 1e4)
                            trim_exit_slippage = 0.0
                            trim_mode = "ALO_PROTECTIVE_FALLBACK"
                            trim_tif = "Alo"
                    else:
                        trim_exit_cost = 2.0 * trim_leg_ntl * (cfg.one_way_cost_bps / 1e4)
                        trim_exit_slippage = 0.0
                        trim_mode = "TAKER"
                        trim_tif = "Ioc"
                    tk.tick_costs_usd += trim_exit_cost
                    tk.tick_slippage_usd += trim_exit_slippage
                    realized_margin = as_float(pos.get("margin_locked_usd")) * trim_frac
                    tk.free_cash = round(tk.free_cash + realized_margin - trim_exit_cost, 4)
                    trim_gross = as_float(pos.get("cum_pair_pnl_usd")) * trim_frac
                    trim_fund = as_float(pos.get("cum_funding_usd")) * trim_frac
                    trim_entry_cost = as_float(pos.get("cum_cost_usd")) * trim_frac
                    trim_entry_slip = as_float(pos.get("cum_slippage_usd")) * trim_frac
                    pos["notional_a_usd"] = round(ntl_a * keep_frac, 4)
                    pos["notional_b_usd"] = round(ntl_b * keep_frac, 4)
                    pos["margin_locked_usd"] = round(as_float(pos.get("margin_locked_usd")) - realized_margin, 4)
                    pos["cum_pair_pnl_usd"] = round(as_float(pos.get("cum_pair_pnl_usd")) - trim_gross, 4)
                    pos["cum_funding_usd"] = round(as_float(pos.get("cum_funding_usd")) - trim_fund, 4)
                    pos["cum_price_pnl_usd"] = round(pos["cum_pair_pnl_usd"] - pos["cum_funding_usd"], 4)
                    pos["cum_cost_usd"] = round(as_float(pos.get("cum_cost_usd")) - trim_entry_cost, 4)
                    pos["cum_slippage_usd"] = round(as_float(pos.get("cum_slippage_usd")) - trim_entry_slip, 4)
                    pos["net_pnl_usd"] = round(pos["cum_pair_pnl_usd"] - pos["cum_cost_usd"], 4)
                    pos["partial_realized_gross_pnl_usd"] = round(
                        as_float(pos.get("partial_realized_gross_pnl_usd")) + trim_gross, 4
                    )
                    pos["partial_realized_funding_usd"] = round(
                        as_float(pos.get("partial_realized_funding_usd")) + trim_fund, 4
                    )
                    pos["partial_realized_cost_usd"] = round(
                        as_float(pos.get("partial_realized_cost_usd")) + trim_entry_cost + trim_exit_cost, 4
                    )
                    pos["vol_scale"] = round(as_float(pos.get("vol_scale"), 1.0) * keep_frac, 4)
                    new_gross = pos["notional_a_usd"] + pos["notional_b_usd"]
                    cap_lbl = (
                        f"${gross_ceiling:.0f}"
                        if math.isfinite(gross_ceiling)
                        else f"leg=${leg_ceiling:.0f}"
                    )
                    trade_rows.append(
                        {
                            "tick_ms": ts_ms,
                            "observed_at_utc": obs_utc,
                            "action": "PARTIAL_CLOSE",
                            "pair": pair_id,
                            "notional_usd": round(trim_leg_ntl, 2),
                            "cost_usd": round(trim_exit_cost, 4),
                            "slippage_usd": round(trim_exit_slippage, 4),
                            "round_trip_cost_usd": round(trim_entry_cost + trim_exit_cost, 4),
                            "hours_held": round(as_float(pos.get("hours_held")), 2),
                            "final_net_pnl_usd": round(trim_gross - trim_entry_cost - trim_exit_cost, 4),
                            "funding_pnl_usd": round(trim_fund, 4),
                            "mae_bps": pos.get("mae_bps"),
                            "mfe_bps": pos.get("mfe_bps"),
                            "paid_back": trim_gross >= (trim_entry_cost + trim_exit_cost),
                            "execution_mode": trim_mode,
                            "tif": trim_tif,
                            "exit_limit_px_a": round(float(q_exit_a.limit_px), 6) if q_exit_a is not None else None,
                            "exit_limit_px_b": round(float(q_exit_b.limit_px), 6) if q_exit_b is not None else None,
                            "reason": f"cap_trim(gross=${cur_gross:.0f}->${new_gross:.0f},cap={cap_lbl})",
                        }
                    )
                    cap_trimmed_this_tick = True

        if (
            not exit_reason
            and not cap_trimmed_this_tick
            and cfg.enable_mfe_partial_tp
            and not bool(pos.get("partial_tp_taken", False))
        ):
            mfe_val = opt_finite_float(pos.get("mfe_bps"))
            entry_z_val = as_float(pos.get("entry_z"))
            mfe_hit = cfg.mfe_partial_tp_bps > 0.0 and mfe_val is not None and mfe_val >= cfg.mfe_partial_tp_bps
            min_retrace_pnl = (
                max(float(cfg.mfe_partial_retrace_min_pnl_bps), float(cfg.mfe_breakeven_stop_bps) + 5.0)
                if cfg.mfe_partial_retrace_min_pnl_bps > 0.0
                else 0.0
            )
            z_retrace_hit = (
                cfg.mfe_partial_retrace_frac > 0.0
                and z is not None
                and abs(entry_z_val) > 1e-6
                and (float(z) * entry_z_val) > 0.0
                and abs(float(z)) <= (1.0 - cfg.mfe_partial_retrace_frac) * abs(entry_z_val)
                and net_pnl_bps >= min_retrace_pnl
                and net_pnl_bps > 0.0
            )
            if (mfe_hit or z_retrace_hit) and not (cfg.use_alo_maker and not alo_exit_safe):
                frac = max(0.1, min(0.9, float(cfg.mfe_partial_realize_frac)))
                rem_frac = 1.0 - frac
                partial_leg_ntl = leg_ntl * frac
                partial_exit_cost = (
                    (alo_exit_cost * frac)
                    if cfg.use_alo_maker
                    else (2.0 * partial_leg_ntl * (cfg.one_way_cost_bps / 1e4))
                )
                partial_exit_slippage = (alo_exit_slippage_usd * frac) if cfg.use_alo_maker else 0.0
                tk.tick_costs_usd += partial_exit_cost
                tk.tick_slippage_usd += partial_exit_slippage
                realized_margin = as_float(pos.get("margin_locked_usd")) * frac
                tk.free_cash = round(tk.free_cash + realized_margin - partial_exit_cost, 4)
                partial_gross = as_float(pos.get("cum_pair_pnl_usd")) * frac
                partial_fund = as_float(pos.get("cum_funding_usd")) * frac
                partial_entry_cost = as_float(pos.get("cum_cost_usd")) * frac
                partial_entry_slip = as_float(pos.get("cum_slippage_usd")) * frac
                pos["notional_a_usd"] = round(ntl_a * rem_frac, 4)
                pos["notional_b_usd"] = round(ntl_b * rem_frac, 4)
                pos["margin_locked_usd"] = round(as_float(pos.get("margin_locked_usd")) - realized_margin, 4)
                pos["cum_pair_pnl_usd"] = round(as_float(pos.get("cum_pair_pnl_usd")) - partial_gross, 4)
                pos["cum_funding_usd"] = round(as_float(pos.get("cum_funding_usd")) - partial_fund, 4)
                pos["cum_price_pnl_usd"] = round(pos["cum_pair_pnl_usd"] - pos["cum_funding_usd"], 4)
                pos["cum_cost_usd"] = round(as_float(pos.get("cum_cost_usd")) - partial_entry_cost, 4)
                pos["cum_slippage_usd"] = round(as_float(pos.get("cum_slippage_usd")) - partial_entry_slip, 4)
                pos["net_pnl_usd"] = round(pos["cum_pair_pnl_usd"] - pos["cum_cost_usd"], 4)
                pos["partial_realized_gross_pnl_usd"] = round(
                    as_float(pos.get("partial_realized_gross_pnl_usd")) + partial_gross, 4
                )
                pos["partial_realized_funding_usd"] = round(
                    as_float(pos.get("partial_realized_funding_usd")) + partial_fund, 4
                )
                pos["partial_realized_cost_usd"] = round(
                    as_float(pos.get("partial_realized_cost_usd")) + partial_entry_cost + partial_exit_cost, 4
                )
                pos["vol_scale"] = round(as_float(pos.get("vol_scale"), 1.0) * rem_frac, 4)
                pos["partial_tp_taken"] = True
                init_trail_bps = float(cfg.mfe_breakeven_stop_bps)
                if cfg.mfe_trailing_stop_vol_mult > 0.0 and mfe_val is not None:
                    init_trail_bps = round(
                        max(init_trail_bps, mfe_val - float(cfg.mfe_trailing_stop_vol_mult) * sigma_24h_bps_pos),
                        2,
                    )
                pos["trailing_stop_bps"] = init_trail_bps
                trade_rows.append(
                    {
                        "tick_ms": ts_ms,
                        "observed_at_utc": obs_utc,
                        "action": "PARTIAL_CLOSE",
                        "pair": pair_id,
                        "notional_usd": round(partial_leg_ntl, 2),
                        "cost_usd": round(partial_exit_cost, 4),
                        "slippage_usd": round(partial_exit_slippage, 4),
                        "round_trip_cost_usd": round(partial_entry_cost + partial_exit_cost, 4),
                        "hours_held": round(as_float(pos.get("hours_held")), 2),
                        "final_net_pnl_usd": round(partial_gross - partial_entry_cost - partial_exit_cost, 4),
                        "funding_pnl_usd": round(partial_fund, 4),
                        "mae_bps": pos.get("mae_bps"),
                        "mfe_bps": pos.get("mfe_bps"),
                        "paid_back": partial_gross >= (partial_entry_cost + partial_exit_cost),
                        "execution_mode": "ALO" if cfg.use_alo_maker else "TAKER",
                        "tif": "Alo" if cfg.use_alo_maker else "Ioc",
                        "exit_limit_px_a": round(float(q_exit_a.limit_px), 6) if q_exit_a is not None else None,
                        "exit_limit_px_b": round(float(q_exit_b.limit_px), 6) if q_exit_b is not None else None,
                        "reason": f"mfe_partial_tp(mfe={mfe_val or 0.0:+.1f}bps,z={float(z) if z is not None else 0.0:+.2f})",
                    }
                )

        if exit_reason:
            if cfg.use_alo_maker and (alo_exit_safe or is_voluntary_tp):
                exit_cost = alo_exit_cost
                exit_slippage_usd = alo_exit_slippage_usd
                exit_mode = "ALO"
                exit_tif = "Alo"
            else:
                exit_cost = 2.0 * leg_ntl * (cfg.one_way_cost_bps / 1e4)
                exit_slippage_usd = 0.0
                exit_mode = "ALO_PROTECTIVE_FALLBACK" if cfg.use_alo_maker else "TAKER"
                exit_tif = "Alo" if cfg.use_alo_maker else "Ioc"
            tk.tick_costs_usd += exit_cost
            tk.tick_slippage_usd += exit_slippage_usd
            released = as_float(pos.get("margin_locked_usd")) - exit_cost
            tk.free_cash = round(tk.free_cash + released, 4)
            tot_cost = as_float(pos.get("cum_cost_usd")) + exit_cost
            gross_pnl = as_float(pos.get("cum_pair_pnl_usd"))
            whole_cum_funding = round(
                as_float(pos.get("cum_funding_usd")) + as_float(pos.get("partial_realized_funding_usd")),
                4,
            )
            whole_gross_pnl = gross_pnl + as_float(pos.get("partial_realized_gross_pnl_usd"))
            whole_tot_cost = tot_cost + as_float(pos.get("partial_realized_cost_usd"))
            whole_net_pnl = round(whole_gross_pnl - whole_tot_cost, 4)
            paid_back = whole_gross_pnl >= whole_tot_cost
            state["closed_pairs_count"] = int(state.get("closed_pairs_count", 0)) + 1
            if paid_back:
                state["payback_achieved_count"] = int(state.get("payback_achieved_count", 0)) + 1
            trade_rows.append(
                {
                    "tick_ms": ts_ms,
                    "observed_at_utc": obs_utc,
                    "action": "CLOSE",
                    "pair": pair_id,
                    "notional_usd": round(leg_ntl, 2),
                    "cost_usd": round(exit_cost, 4),
                    "slippage_usd": round(exit_slippage_usd, 4),
                    "round_trip_cost_usd": round(tot_cost, 4),
                    "hours_held": round(as_float(pos.get("hours_held")), 2),
                    "final_net_pnl_usd": round(gross_pnl - tot_cost, 4),
                    "funding_pnl_usd": round(as_float(pos.get("cum_funding_usd")), 4),
                    "mae_bps": pos.get("mae_bps"),
                    "mfe_bps": pos.get("mfe_bps"),
                    "paid_back": paid_back,
                    "execution_mode": exit_mode,
                    "tif": exit_tif,
                    "exit_limit_px_a": round(float(q_exit_a.limit_px), 6) if q_exit_a is not None else None,
                    "exit_limit_px_b": round(float(q_exit_b.limit_px), 6) if q_exit_b is not None else None,
                    "reason": exit_reason,
                }
            )
            finalize_closed_position_timeline(
                state_dir,
                strategy_id="stat_arb_paper",
                pair=pair_id,
                pos=pos,
                ts_ms=ts_ms,
                exit_reason=exit_reason or "mean_reverted",
                spot_1h_apr=opt_finite_float(pos.get("live_funding_apr_pct")),
                cum_funding_usd=whole_cum_funding,
                cum_fees_usd=round(whole_tot_cost, 4),
                net_pnl_usd=whole_net_pnl,
            )
            del positions[pair_id]
            closed_this_tick.add(pair_id)
            if (
                exit_reason.startswith("stop_z")
                or exit_reason.startswith("stop_loss_bps")
                or exit_reason.startswith("cointegration_break")
                or exit_reason.startswith("vol_jump_stop")
                or exit_reason.startswith(("time_stop", "cross_margin_liquidation", "mfe_breakeven_stop"))
                or (exit_reason == "max_hold" and whole_net_pnl < 0)
            ) and cfg.stop_cooldown_hours > 0.0:
                tk.pair_cooldowns_ms[pair_id] = ts_ms + int(cfg.stop_cooldown_hours * 3_600_000)
