from __future__ import annotations

from typing import Any

from hl_quant import cross_dex_scanner as cds
from hl_quant.alpha.carry import lifecycle as lc
from hl_quant.alpha.carry.spot_perp.models import EXIT_PROFILE, HOURS_PER_YEAR
from hl_quant.alpha.carry.spot_perp.sizing import (
    _PerpMMR,
    _pos_net_equity,
    _pos_spot_equity,
    _resolve_spot_collateral_apr_pct,
    compute_spot_perp_exit_roe_hurdle_apr,
    compute_spot_perp_locked_roe_hurdle_apr,
    loop_collateral_token,
)
from hl_quant.apps.spot_perp.context import SpotMarket, SpotSources, SpotTick
from hl_quant.apps.spot_perp.market import _split_raw_l2_book
from hl_quant.apps.spot_perp.valuation import SpotBook
from hl_quant.common.num import as_float, as_int, opt_finite_float
from hl_quant.persistence_clock import advance_streak, streak_count
from hl_quant.portfolio.accounting import PositionClose, cost_from_bps


def close_positions(
    *, pos_dt_hours_by_base: dict[str, float], tick: SpotTick, sources: SpotSources, market: SpotMarket, book: SpotBook
) -> set[str]:
    # 4. Evaluate exits: short-perp liquidation, funding flip/decay, proxy basis dislocation, or missing market
    closed_this_tick: set[str] = set()
    if not book.nav_guard_triggered:
        market_online = bool(market.by_base)
        eff_max_hlp_share_exit = (
            max(tick.cfg.hlp_reserve_share, tick.cfg.idle_sweep_max_hlp_share)
            if tick.cfg.enable_idle_hlp_sweep
            else tick.cfg.max_hlp_reserve_share
        )
        cur_eq_exit = sum(_pos_net_equity(p) for p in book.positions.values()) + book.hlp_usd + book.free_cash
        hlp_room_exit = max(0.0, cur_eq_exit * eff_max_hlp_share_exit - book.hlp_usd)
        for base in list(book.positions.keys()):
            pos = book.positions[base]
            opp = market.by_base.get(base)
            exit_reason = ""
            mmr_chk = _PerpMMR(pos.get("max_leverage", 10))
            is_rev_exit = pos.get("direction") == "reverse"
            is_pm_exit = bool(pos.get("portfolio_margin")) and not is_rev_exit
            eff_margin_chk = (
                float(pos.get("perp_margin_usd", 0.0)) + float(pos.get("pm_collateral_credit_usd", 0.0))
                if is_pm_exit
                else float(pos.get("perp_margin_usd", 0.0))
            )
            spot_liq_breached = (
                is_rev_exit and _pos_spot_equity(pos) <= float(pos.get("spot_notional_usd", 0.0)) * mmr_chk
            )
            force_close_reason = pos.pop("_deleverage_force_close", None)
            khype_cdp_force_close = pos.pop("_khype_cdp_force_close", None)
            khype_b_chk = max(0.0, as_float(pos.get("khype_borrowed_margin_usd"), 0.0))
            khype_cdp_liq_breached = (
                bool(pos.get("khype_collateral_loop"))
                and not is_rev_exit
                and khype_b_chk > 0.0
                and (khype_b_chk / max(float(pos.get("spot_notional_usd", 0.0)), 1e-6)) >= tick.cfg.khype_loop_liq_ltv
            )
            if force_close_reason:
                exit_reason = str(force_close_reason)
            elif (
                eff_margin_chk <= float(pos.get("perp_notional_usd", 0.0)) * mmr_chk
                or float(pos.get("perp_liq_distance_pct", 100.0)) <= 0.0
                or spot_liq_breached
            ):
                exit_reason = "perp_margin_liquidation"
            elif khype_cdp_force_close or khype_cdp_liq_breached:
                exit_reason = str(khype_cdp_force_close or "khype_cdp_ltv_liquidation_guard")
            elif opp is None:
                if not market_online:
                    continue
                pos["missing_streak"] = advance_streak(
                    pos.get("missing_streak", pos.get("missing_quote_ticks", 0)),
                    qualifies=True,
                    now_ms=tick.ts_ms,
                    min_spacing_hours=tick.cfg.min_streak_spacing_hours,
                )
                miss = streak_count(pos["missing_streak"])
                pos["missing_quote_ticks"] = miss
                if miss >= tick.cfg.max_missing_ticks:
                    exit_reason = "missing_market"
            else:
                pos["missing_quote_ticks"] = 0
                pos.pop("missing_streak", None)
                pos_boros_locked = (
                    tick.cfg.enable_boros_fixed_lock
                    and pos.get("rate_mode") == "boros_fixed"
                    and tick.ts_ms < int(pos.get("boros_maturity_ms") or 0)
                )
                held_h = float(pos.get("hours_held", 0.0))
                live_dir_apr = (
                    -opp.funding_apr_pct - float(pos.get("borrow_apr_pct", tick.cfg.default_spot_borrow_apr_pct))
                    if is_rev_exit
                    else opp.funding_apr_pct
                )
                ewma_rec = book.ewma_exit_map.get(base)
                ewma_8h_raw = (
                    float(ewma_rec["val"])
                    if isinstance(ewma_rec, dict) and ewma_rec.get("val") is not None
                    else opp.funding_apr_pct
                )
                ewma_8h_samples = int(ewma_rec.get("samples", 1)) if isinstance(ewma_rec, dict) else 1
                pos["ewma_funding_apr_pct"] = round(ewma_8h_raw, 2)
                ewma_dir_apr = (
                    -ewma_8h_raw - float(pos.get("borrow_apr_pct", tick.cfg.default_spot_borrow_apr_pct))
                    if is_rev_exit
                    else ewma_8h_raw
                )
                ntl_chk = float(pos.get("perp_notional_usd", 0.0))
                if tick.cfg.use_alo_maker_execution and opp.alo_effective_cost_bps is not None:
                    est_exit_chk = ntl_chk * float(opp.alo_effective_cost_bps) / 1e4
                else:
                    est_exit_chk = ntl_chk * (tick.cfg.one_way_fee_bps + float(pos.get("entry_l2_slip_bps", 3.0))) / 1e4
                econ = lc.soft_exit_economics(
                    notional_usd=ntl_chk,
                    live_apr_pct=live_dir_apr,
                    est_exit_cost_usd=est_exit_chk,
                    paid_back=bool(pos.get("payback_achieved")),
                    exit_review_window_hours=tick.cfg.exit_review_window_hours,
                    exit_cost_bleed_ratio=0.0,
                    payback_bleed_exit_cost_ratio=tick.cfg.payback_bleed_exit_cost_ratio,
                )
                expected_holding_loss_usd = econ.expected_holding_loss_usd
                dt_pos_h = pos_dt_hours_by_base.get(base, book.dt_hours)
                if not pos_boros_locked and live_dir_apr < tick.cfg.exit_apr_pct:
                    pos["neg_carry_bleed_usd"] = float(pos.get("neg_carry_bleed_usd", 0.0)) + (
                        ntl_chk * (max(0.0, -live_dir_apr) / 100.0) * (dt_pos_h / HOURS_PER_YEAR)
                    )
                else:
                    pos.pop("neg_carry_bleed_usd", None)
                bleed_8h_usd = econ.bleed_8h_usd
                est_rt_cost_pb = max(0.0, as_float(pos.get("entry_cost_usd"), 0.0) + est_exit_chk)
                raw_entry_apr_pb = as_float(pos.get("entry_funding_apr_pct"), 0.0)
                if is_rev_exit:
                    borrow_apr_pb = max(0.0, as_float(pos.get("borrow_apr_pct"), tick.cfg.default_spot_borrow_apr_pct))
                    net_entry_apr_pb = (-raw_entry_apr_pb) - borrow_apr_pb
                else:
                    net_entry_apr_pb = raw_entry_apr_pb
                est_pb_h = lc.estimate_payback_hours(
                    round_trip_cost_usd=est_rt_cost_pb, notional_usd=ntl_chk, carry_apr_pct=max(0.0, net_entry_apr_pb)
                )
                if est_pb_h is None:
                    # Unknown carry with a known cost: assume the 72h cap rather than no hold at all.
                    est_pb_h = 72.0 if (est_rt_cost_pb > 0.0 and raw_entry_apr_pb != 0.0) else 0.0
                payback_min_hold_h = lc.payback_min_hold_hours(est_pb_h, mult=tick.cfg.min_payback_hold_mult)
                eff_soft_min_hold_h = max(float(tick.cfg.min_hold_hours_before_soft_exit), payback_min_hold_h)
                bleed_allows_pre_payback_exit = (
                    tick.cfg.payback_bleed_exit_cost_ratio <= 0.0
                    or bool(pos.get("payback_achieved"))
                    or held_h >= eff_soft_min_hold_h
                    or bleed_8h_usd >= tick.cfg.payback_bleed_exit_cost_ratio * max(est_exit_chk, 0.01)
                )
                opp_cap_eff_exit = (
                    (opp.capital_efficiency_pct / 100.0)
                    if opp.capital_efficiency_pct > 0
                    else (
                        float(pos.get("spot_notional_usd", 0.0))
                        / max(float(pos.get("spot_notional_usd", 0.0)) + float(pos.get("perp_margin_usd", 0.0)), 1.0)
                    )
                )
                live_opp_net_apr = (
                    max(0.0, live_dir_apr - (tick.cfg.proxy_apr_discount_pct if opp.is_proxy_hedge else 0.0))
                    * opp_cap_eff_exit
                )
                col_apr_exit = _resolve_spot_collateral_apr_pct(
                    base,
                    loop_collateral_token(
                        str(pos.get("spot_token") or opp.spot_token),
                        khype_loop=bool(pos.get("khype_collateral_loop")),
                    ),
                    market.ys_inputs,
                    tick.cfg,
                    direction=("reverse" if is_rev_exit else "forward"),
                )
                col_roe_exit = col_apr_exit * (
                    float(pos.get("spot_notional_usd", 0.0))
                    / max(float(pos.get("spot_notional_usd", 0.0)) + float(pos.get("perp_margin_usd", 0.0)), 1.0)
                )
                hyst_dt_h = lc.hysteresis_step_hours(
                    now_ms=tick.ts_ms,
                    last_step_ms=int(pos.get("_last_hyst_ms") or 0),
                    opened_ms=int(pos.get("opened_ms") or 0),
                    dt_hours=book.dt_hours,
                    dt_cap_hours=book.dt_cap_h,
                    profile=EXIT_PROFILE,
                )
                pos["_last_hyst_ms"] = tick.ts_ms
                ewma_12h = lc.ewma_update(
                    float(pos.get("ewma_12h_apr_pct", pos.get("ewma_apr_pct", pos.get("entry_apr_pct", live_dir_apr)))),
                    live_dir_apr,
                    step_hours=hyst_dt_h,
                    half_life_hours=tick.cfg.exit_ewma_half_life_hours,
                )
                pos["ewma_12h_apr_pct"] = round(ewma_12h, 4)
                pos["neg_carry_streak_hours"], pos["neg_carry_cum_bleed_usd"] = lc.accumulate_negative_carry(
                    streak_hours=float(pos.get("neg_carry_streak_hours", 0.0)),
                    cum_bleed_usd=float(pos.get("neg_carry_cum_bleed_usd", 0.0)),
                    live_apr_pct=live_dir_apr,
                    notional_usd=ntl_chk,
                    step_hours=hyst_dt_h,
                )
                exit_clock = lc.StreakClock(now_ms=tick.ts_ms, min_spacing_hours=tick.cfg.min_streak_spacing_hours)

                live_roe_exit = as_float(pos.get("live_locked_roe_apr_pct"), live_opp_net_apr + col_roe_exit)
                pos_eq_exit = max(1.0, _pos_net_equity(pos, include_boros=False))
                pos_cap_mult_exit = max(1.0, pos_eq_exit / max(ntl_chk, 1.0))
                pos_rt_bps_exit = 2.0 * (
                    float(opp.alo_effective_cost_bps)
                    if (tick.cfg.use_alo_maker_execution and opp.alo_effective_cost_bps is not None)
                    else float(tick.cfg.one_way_fee_bps)
                )
                entry_roe_hurdle_exit, _ = compute_spot_perp_locked_roe_hurdle_apr(
                    tier0_apr_pct=float(market.tier0_apr_eff),
                    hlp_apr_pct=float(book.hlp_apr) if tick.cfg.require_hlp_hurdle else 0.0,
                    rt_cost_bps=pos_rt_bps_exit,
                    capital_lock_multiplier=pos_cap_mult_exit,
                    amort_days=float(tick.cfg.hurdle_amortization_days),
                    buffer_apr_pct=float(tick.cfg.locked_roe_buffer_apr_pct),
                )
                maker_exit_cost_usd = max(
                    1.0,
                    float(pos["perp_notional_usd"]) * (tick.cfg.spot_maker_fee_bps + tick.cfg.perp_maker_fee_bps) / 1e4,
                )
                uw_exit_hurdle = compute_spot_perp_exit_roe_hurdle_apr(
                    exit_benchmark_apr_pct=float(market.tier0_apr_eff),
                    exit_cost_usd=maker_exit_cost_usd,
                    net_equity_usd=pos_eq_exit,
                    exit_amort_days=14.0,
                    entry_roe_hurdle_apr_pct=entry_roe_hurdle_exit,
                )
                is_paid_back_neg_roe = bool(pos.get("payback_achieved")) and live_roe_exit < 0.0
                uw_min_hold_h = (
                    min(6.0, max(1.0, tick.cfg.min_hold_hours_before_soft_exit))
                    if is_paid_back_neg_roe
                    else max(24.0, eff_soft_min_hold_h, tick.cfg.min_hold_hours_before_passive_uw_exit)
                )
                uw_passive_ok = (
                    not pos_boros_locked
                    and tick.cfg.enable_passive_underwater_roe_exit
                    and tick.cfg.require_capital_adjusted_hurdle
                    and tick.cfg.enable_treasury_auto_sweep
                    # The hurdle already amortizes the exit cost, so there is no separate shortfall gate.
                    and lc.underwater_roe_qualifies(
                        roe_apr_pct=live_roe_exit,
                        tier0_apr_pct=uw_exit_hurdle,
                        gap_apr_pct=0.0,
                        hours_held=held_h,
                        min_hold_hours=uw_min_hold_h,
                        shortfall_usd=0.0,
                        est_exit_cost_usd=est_exit_chk,
                        cost_mult=1.0,
                        paid_back=bool(pos.get("payback_achieved")),
                        profile=EXIT_PROFILE,
                    )
                    # Never whipsaw-close a position whose live funding currently beats Tier-0 by > 2%
                    # just because a lagging 24h EWMA dipped below a transient reserve spike.
                    and live_dir_apr <= float(market.tier0_apr_eff) + 2.0
                )
                uw_reason = f"underwater_roe_passive_exit({live_roe_exit:+.2f}%<Tier0 {market.tier0_apr_eff:+.2f}%)"
                flip_reason = f"hard_funding_flip({live_dir_apr:+.1f}%)"

                if not pos_boros_locked and lc.is_emergency_flip(live_dir_apr, tick.cfg.emergency_flip_apr_pct):
                    exit_reason = flip_reason
                elif not pos_boros_locked and tick.cfg.enable_two_tier_exit_hysteresis and live_dir_apr <= 0.0:
                    if lc.funding_hysteresis_hit(
                        live_apr_pct=live_dir_apr,
                        ewma_12h_apr_pct=ewma_12h,
                        hours_held=held_h,
                        soft_min_hold_hours=eff_soft_min_hold_h,
                        exit_ewma_apr_threshold=tick.cfg.exit_ewma_apr_threshold,
                        neg_carry_hours=float(pos.get("neg_carry_streak_hours", 0.0)),
                        neg_carry_bleed_usd=float(pos.get("neg_carry_cum_bleed_usd", 0.0)),
                        notional_usd=ntl_chk,
                        hysteresis_min_neg_hours=tick.cfg.hysteresis_min_neg_hours,
                        hysteresis_bleed_exit_cost_ratio=tick.cfg.hysteresis_bleed_exit_cost_ratio,
                        hysteresis_min_cum_bleed_bps=tick.cfg.hysteresis_min_cum_bleed_bps,
                        est_exit_cost_usd=est_exit_chk,
                        bleed_allows_pre_payback_exit=bleed_allows_pre_payback_exit,
                    ):
                        exit_reason = flip_reason
                    elif uw_passive_ok and is_paid_back_neg_roe:
                        uw = lc.evaluate_underwater_roe(
                            qualifies=True,
                            prev_streak=pos.get("underwater_roe_streak"),
                            clock=exit_clock,
                            confirm_ticks=tick.cfg.exit_confirm_ticks,
                            reason=uw_reason,
                        )
                        lc.apply_streaks(pos, uw.streaks)
                        if uw.exit:
                            exit_reason = uw.reason
                    else:
                        pos.pop("underwater_roe_streak", None)
                elif opp.is_proxy_hedge and abs(opp.mark_basis_bps) > tick.cfg.max_proxy_basis_bps * 1.5:
                    exit_reason = f"proxy_basis_break({opp.mark_basis_bps:+.1f}bps)"
                else:
                    # A moderate flip before the soft hold with no funding collected needs 2 ticks and a real bleed.
                    early_zero_fund_moderate = (
                        live_dir_apr > -20.0
                        and held_h < eff_soft_min_hold_h
                        and float(pos.get("cum_funding_usd", 0.0)) <= 0.0
                    )
                    flip = lc.evaluate_hard_flip(
                        live_dir_apr,
                        pos.get("hard_flip_streak"),
                        hard_flip_apr_pct=tick.cfg.hard_flip_apr_pct,
                        confirm_ticks=tick.cfg.hard_flip_confirm_ticks,
                        clock=exit_clock,
                        reason=flip_reason,
                        qualifies=not pos_boros_locked,
                        min_ticks=2 if early_zero_fund_moderate else 1,
                        allow_exit=bleed_allows_pre_payback_exit
                        and (
                            (not early_zero_fund_moderate)
                            or bleed_8h_usd
                            >= max(0.35, tick.cfg.payback_bleed_exit_cost_ratio) * max(est_exit_chk, 0.01)
                        ),
                    )
                    lc.apply_streaks(pos, flip.streaks)
                    if flip.exit:
                        exit_reason = flip.reason

                    if not exit_reason:
                        if (
                            not pos_boros_locked
                            and ewma_dir_apr <= tick.cfg.ewma_exit_apr_pct
                            and (ewma_8h_samples >= 2 and held_h >= eff_soft_min_hold_h)
                            and bleed_allows_pre_payback_exit
                        ):
                            exit_reason = f"ewma_funding_decay({ewma_dir_apr:+.1f}%)"
                        elif (
                            not pos_boros_locked
                            and live_dir_apr < tick.cfg.exit_apr_pct
                            and (float(pos.get("neg_carry_bleed_usd", 0.0)) + expected_holding_loss_usd) > est_exit_chk
                        ):
                            book.low_apr_streaks[base] = advance_streak(
                                book.low_apr_streaks.get(base),
                                qualifies=True,
                                now_ms=tick.ts_ms,
                                min_spacing_hours=tick.cfg.min_streak_spacing_hours,
                            )
                            if (
                                streak_count(book.low_apr_streaks[base]) >= tick.cfg.exit_confirm_ticks
                                and held_h >= eff_soft_min_hold_h
                            ):
                                exit_reason = f"funding_decay({live_dir_apr:+.1f}%)"
                        elif uw_passive_ok:
                            uw = lc.evaluate_underwater_roe(
                                qualifies=True,
                                prev_streak=pos.get("underwater_roe_streak"),
                                clock=exit_clock,
                                confirm_ticks=tick.cfg.exit_confirm_ticks,
                                reason=uw_reason,
                            )
                            lc.apply_streaks(pos, uw.streaks)
                            if uw.exit:
                                exit_reason = uw.reason
                        elif (
                            not pos_boros_locked
                            and tick.cfg.require_hlp_hurdle
                            and bool(pos.get("payback_achieved"))
                            and held_h >= max(24.0, tick.cfg.min_hold_hours_before_soft_exit)
                            and hlp_room_exit >= float(pos.get("spot_notional_usd", 0.0)) * 0.5
                            and (live_opp_net_apr + col_roe_exit) < book.hlp_apr * 0.65
                            and (book.hlp_apr - (live_opp_net_apr + col_roe_exit)) > 0.0
                            and (
                                tick.cfg.max_reserve_switch_payback_hours <= 0.0
                                or (
                                    (
                                        (est_exit_chk / max(pos_eq_exit, 1.0)) * 1e4
                                        if ntl_chk > 0.0
                                        else float(tick.cfg.one_way_fee_bps) / max(pos_cap_mult_exit, 1.0)
                                    )
                                    / ((book.hlp_apr - (live_opp_net_apr + col_roe_exit)) / 87.6)
                                )
                                <= tick.cfg.max_reserve_switch_payback_hours
                            )
                        ):
                            book.low_apr_streaks[base] = advance_streak(
                                book.low_apr_streaks.get(base),
                                qualifies=True,
                                now_ms=tick.ts_ms,
                                min_spacing_hours=tick.cfg.min_streak_spacing_hours,
                            )
                            if streak_count(book.low_apr_streaks[base]) >= tick.cfg.exit_confirm_ticks:
                                exit_reason = f"hlp_opportunity_cost({live_opp_net_apr:+.1f}%<HLP {book.hlp_apr:+.1f}%)"
                        elif (
                            not pos_boros_locked
                            and tick.cfg.require_capital_adjusted_hurdle
                            and tick.cfg.include_hlp_in_capital_hurdle
                            and tick.cfg.enable_treasury_auto_sweep
                            and bool(pos.get("payback_achieved"))
                            and held_h >= max(24.0, tick.cfg.min_hold_hours_before_soft_exit)
                            and live_dir_apr <= float(market.tier0_apr_eff) + 2.0
                            and live_roe_exit
                            < compute_spot_perp_exit_roe_hurdle_apr(
                                exit_benchmark_apr_pct=max(
                                    book.hlp_apr if tick.cfg.require_hlp_hurdle else 0.0,
                                    float(market.tier0_apr_eff),
                                ),
                                exit_cost_usd=2.0 * est_exit_chk,
                                net_equity_usd=pos_eq_exit,
                                exit_amort_days=14.0,
                                entry_roe_hurdle_apr_pct=entry_roe_hurdle_exit,
                            )
                        ):
                            book.low_apr_streaks[base] = advance_streak(
                                book.low_apr_streaks.get(base),
                                qualifies=True,
                                now_ms=tick.ts_ms,
                                min_spacing_hours=tick.cfg.min_streak_spacing_hours,
                            )
                            if streak_count(book.low_apr_streaks[base]) >= tick.cfg.exit_confirm_ticks:
                                bench_ex = max(
                                    book.hlp_apr if tick.cfg.require_hlp_hurdle else 0.0, float(market.tier0_apr_eff)
                                )
                                exit_reason = f"reserve_opportunity_cost({live_roe_exit:+.1f}%<Res {bench_ex:+.1f}%)"
                        else:
                            book.low_apr_streaks[base] = advance_streak(None, qualifies=False, now_ms=tick.ts_ms)
                            pos.pop("underwater_roe_streak", None)

            if exit_reason:
                notional = float(pos["perp_notional_usd"])
                exit_slip = 3.0
                sb_x: list[tuple[float, float]] = []
                sa_x: list[tuple[float, float]] = []
                pb_x: list[tuple[float, float]] = []
                pa_x: list[tuple[float, float]] = []
                raw_spot_x: Any = None
                raw_perp_x: Any = None
                if opp is not None:
                    raw_spot_x = market.get_book(opp.spot_pair)
                    raw_perp_x = market.get_book(base)
                    sb_x, sa_x = _split_raw_l2_book(raw_spot_x)
                    pb_x, pa_x = _split_raw_l2_book(raw_perp_x)
                    # Closing forward: buy back perp + sell spot (short_hl=False); reverse: sell perp + buy spot (short_hl=True)
                    _, sl, full_ok = cds.compute_executable_cross_dex_entry_bps(
                        pb_x, pa_x, sb_x, sa_x, short_hl=is_rev_exit, clip_usd=notional
                    )
                    exit_slip = sl if (sl is not None and full_ok) else max(float(sl or 0.0), 3.0)

                is_passive_opp_exit = exit_reason.startswith(
                    ("underwater_roe_passive_exit(", "reserve_opportunity_cost(", "hlp_opportunity_cost(")
                )
                close_exec_mode = "TAKER"
                close_tif = "Ioc"
                close_spot_limit_px: float | None = None
                close_perp_limit_px: float | None = None
                close_alo_safe: bool | None = None
                if tick.cfg.use_alo_maker_execution or is_passive_opp_exit:
                    alo_exit = sources.quote_alo(
                        base_symbol=base,
                        spot_pair=str(pos.get("spot_pair") or (opp.spot_pair if opp else base)),
                        direction=str(pos.get("direction") or "forward"),
                        is_exit=True,
                        notional_usd=notional,
                        spot_mid_px=opp.spot_mid_px if opp is not None else float(pos.get("last_spot_px", 1.0)),
                        perp_mark_px=opp.perp_mark_px if opp is not None else float(pos.get("last_perp_px", 1.0)),
                        spot_book=raw_spot_x,
                        perp_book=raw_perp_x,
                        cfg=tick.cfg,
                        now_ms=tick.ts_ms,
                    )
                    close_spot_limit_px = float(alo_exit["spot_limit_px"])
                    close_perp_limit_px = float(alo_exit["perp_limit_px"])
                    close_alo_safe = bool(alo_exit["post_only_safe"])
                    if (
                        alo_exit.get("halt_reason") is None
                        and (alo_exit["post_only_safe"] or alo_exit["used_l2_fallback"])
                        and exit_reason != "perp_margin_liquidation"
                        and exit_reason != "khype_cdp_ltv_liquidation_guard"
                        and not exit_reason.startswith("deleverage_")
                    ):
                        exit_cost = cost_from_bps(notional, float(alo_exit["effective_cost_bps"]))
                        close_exec_mode = "ALO"
                        close_tif = "Alo"
                    elif is_passive_opp_exit:
                        # Underwater-ROE / opportunity-cost unwinds MUST NOT cross as Taker and churn fees!
                        pos["pending_passive_exit_reason"] = exit_reason
                        continue
                    else:
                        exit_cost = cost_from_bps(notional, (tick.cfg.one_way_fee_bps + exit_slip))
                else:
                    exit_cost = cost_from_bps(notional, (tick.cfg.one_way_fee_bps + exit_slip))
                book.tick_costs_usd += exit_cost
                # Release spot collateral + perp margin (minus any HyperLend CDP debt repayment & exit cost)
                raw_pm_close = as_float(pos.get("perp_margin_usd"), 0.0)
                perp_rem = max(0.0, raw_pm_close) if bool(pos.get("only_isolated", False)) else raw_pm_close
                released_usd = (
                    _pos_spot_equity(pos)
                    + perp_rem
                    - as_float(pos.get("khype_borrowed_margin_usd"), 0.0)
                    + as_float(pos.get("boros_margin_usd"), 0.0)
                    - exit_cost
                )
                book.free_cash = round(book.free_cash + released_usd, 4)
                result = PositionClose.settle(
                    funding=as_float(pos.get("cum_funding_usd")),
                    mark=as_float(pos.get("cum_basis_mtm_usd")),
                    collateral_yield=as_float(pos.get("cum_collateral_yield_usd")),
                    accrued_cost=as_float(pos.get("cum_cost_usd")),
                    exit_cost=exit_cost,
                )
                tot_rt_cost = result.round_trip_cost
                final_net_pnl, paid_back_ok = round(result.net, 4), result.paid_back
                tick.state["closed_positions_count"] = as_int(tick.state.get("closed_positions_count"), 0) + 1
                if paid_back_ok:
                    tick.state["payback_achieved_count"] = as_int(tick.state.get("payback_achieved_count"), 0) + 1
                from hl_quant.hl_telemetry_diagnostics import (
                    append_trade_timeline_snapshot,
                    make_trade_id,
                    persist_closed_trade_timeline,
                )

                sp_trade_id = make_trade_id(
                    "spot_perp_paper",
                    base,
                    as_int(pos.get("opened_ms"), 0) or None,
                    fallback_ts_ms=tick.ts_ms,
                )
                append_trade_timeline_snapshot(
                    pos,
                    ts_ms=tick.ts_ms,
                    spot_1h_apr=opp.funding_apr_pct if opp else opt_finite_float(pos.get("live_funding_apr_pct")),
                    ewma_24h_apr=opt_finite_float(pos.get("ewma_24h_funding_apr_pct")),
                    fixed_yu_apr=opt_finite_float(pos.get("boros_locked_apr_pct"))
                    if pos.get("rate_mode") == "boros_fixed"
                    else None,
                    cum_funding_usd=as_float(pos.get("cum_funding_usd"), 0.0),
                    cum_fees_usd=tot_rt_cost,
                    net_pnl_usd=final_net_pnl,
                    event=f"exit:{exit_reason}",
                )
                persist_closed_trade_timeline(
                    tick.state_dir,
                    trade_id=sp_trade_id,
                    strategy_id="spot_perp_paper",
                    pair=base,
                    snapshots=list(pos.get("timeline_snapshots") or []),
                    saved_at_ms=tick.ts_ms,
                )
                book.trade_rows.append(
                    {
                        "tick_ms": tick.ts_ms,
                        "observed_at_utc": tick.obs_utc,
                        "action": "CLOSE",
                        "base_symbol": base,
                        "spot_pair": pos["spot_pair"],
                        "direction": str(pos.get("direction") or "forward"),
                        "borrow_apr_pct": round(as_float(pos.get("borrow_apr_pct"), 0.0), 4),
                        "notional_usd": round(notional, 2),
                        "funding_apr_pct": opp.funding_apr_pct if opp else 0.0,
                        "cost_usd": round(exit_cost, 4),
                        "round_trip_cost_usd": round(tot_rt_cost, 4),
                        "hours_held": round(as_float(pos.get("hours_held"), 0.0), 2),
                        "final_net_pnl_usd": final_net_pnl,
                        "funding_pnl_usd": round(as_float(pos.get("cum_funding_usd"), 0.0), 4),
                        "basis_pnl_usd": round(as_float(pos.get("cum_basis_mtm_usd"), 0.0), 4),
                        "entry_spread_apr_pct": as_float(pos.get("entry_funding_apr_pct"), 0.0),
                        "mae_bps": pos.get("mae_bps"),
                        "mfe_bps": pos.get("mfe_bps"),
                        "paid_back": paid_back_ok,
                        "reason": exit_reason,
                        "execution_mode": close_exec_mode,
                        "tif": close_tif,
                        "spot_limit_px": close_spot_limit_px,
                        "perp_limit_px": close_perp_limit_px,
                        "alo_post_only_safe": close_alo_safe,
                    }
                )
                del book.positions[base]
                book.low_apr_streaks.pop(base, None)
                closed_this_tick.add(base)

    return closed_this_tick
