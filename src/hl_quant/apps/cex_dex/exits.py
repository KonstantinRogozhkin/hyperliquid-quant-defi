from __future__ import annotations

import math

from hl_quant.alpha.carry import lifecycle as lc
from hl_quant.alpha.carry.cex_dex.models import EXIT_PROFILE
from hl_quant.alpha.carry.cex_dex.spreads import _hours_to_upcoming_cex_settlement
from hl_quant.apps.cex_dex.closing import close_pair
from hl_quant.apps.cex_dex.context import PairMarket, PairTick
from hl_quant.apps.cex_dex.state import _resolve_canonical_blacklist
from hl_quant.apps.cex_dex.valuation import PairBook, awaits_settlement
from hl_quant.common.num import as_float, as_int
from hl_quant.domain.instruments import canonicalize_coin
from hl_quant.execution_stress import evaluate_settlement_timing_overlay
from hl_quant.persistence_clock import advance_streak, streak_count


def evaluate_exits(*, tick: PairTick, market: PairMarket, book: PairBook) -> None:
    if not book.nav_guard_triggered:
        exit_blacklist = _resolve_canonical_blacklist(tick.cfg, now_ms=tick.ts_ms)
        for coin in list(book.positions.keys()):
            pos = book.positions[coin]
            v = str(pos.get("cex_venue") or "")
            hl_q = market.hl_map.get(coin)
            cq = (market.cex_maps.get(v) or {}).get(coin)
            exit_reason = ""
            coin_upper_ex = str(coin).strip().upper()
            coin_canon_ex = canonicalize_coin(coin_upper_ex).upper()
            pair_tag_ex = f"{coin_upper_ex}@{v.strip().upper()}"
            if bool(pos.get("split_margin_leg_liquidated")):
                exit_reason = "split_margin_leg_liquidation"
            elif coin_upper_ex in exit_blacklist or coin_canon_ex in exit_blacklist or pair_tag_ex in exit_blacklist:
                exit_reason = "blacklisted_coin"
            elif hl_q is None or cq is None:
                if market.hl_map and (market.cex_maps.get(v) or {}):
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
                live_apr = as_float(pos.get("live_spread_apr_pct"))
                raw_bsg = pos.get("basis_stop_guard_bps")
                if (
                    raw_bsg is not None
                    and math.isfinite(hl_q.mark_px)
                    and hl_q.mark_px > 0.0
                    and math.isfinite(cq.mark_px)
                    and cq.mark_px > 0.0
                ):
                    cq_mark_usdc = market.normalize_price(v, cq.mark_px)
                    if math.isfinite(cq_mark_usdc) and cq_mark_usdc > 0.0:
                        hl_sign_pos = as_float(pos.get("hl_sign"), -1.0)
                        live_signed_spread_bps = hl_sign_pos * (hl_q.mark_px - cq_mark_usdc) / cq_mark_usdc * 1e4
                        raw_entry_spread = pos.get("entry_signed_spread_bps")
                        if raw_entry_spread is not None and math.isfinite(as_float(raw_entry_spread, float("nan"))):
                            entry_signed_spread_bps = as_float(raw_entry_spread, live_signed_spread_bps)
                        elif (
                            as_float(pos.get("entry_cex_mark_px")) > 0.0 and as_float(pos.get("entry_hl_mark_px")) > 0.0
                        ):
                            e_hl = as_float(pos.get("entry_hl_mark_px"))
                            e_cx = as_float(pos.get("entry_cex_mark_px"))
                            entry_signed_spread_bps = hl_sign_pos * (e_hl - e_cx) / e_cx * 1e4
                        else:
                            entry_signed_spread_bps = live_signed_spread_bps
                        if (live_signed_spread_bps - entry_signed_spread_bps) <= as_float(raw_bsg):
                            exit_reason = "basis_stop_guard"
                pos_ewma = as_float(pos.get("ewma_spread_apr_pct"), live_apr)
                hours_held = as_float(pos.get("hours_held"))
                pos_cex_iv_h = as_float(pos.get("cex_funding_interval_hours"), 8.0)
                pos_cex_next_ms = as_int(pos.get("cex_next_funding_ms"), 0)
                hrs_to_pos_settle = _hours_to_upcoming_cex_settlement(
                    tick.ts_ms, next_funding_ms=pos_cex_next_ms, interval_hours=pos_cex_iv_h
                )
                mins_since_pos_settle = (pos_cex_iv_h - hrs_to_pos_settle) * 60.0
                if mins_since_pos_settle >= pos_cex_iv_h * 60.0 - 1e-6:
                    mins_since_pos_settle = 0.0
                pos_in_post_settle_blackout = (
                    tick.cfg.cex_soft_exit_blackout_min > 0.0
                    and 0.0 <= mins_since_pos_settle < float(tick.cfg.cex_soft_exit_blackout_min)
                )
                eff_defer_soft_cex_exit = awaits_settlement(pos, tick=tick) or pos_in_post_settle_blackout
                leg_ntl_chk = 0.5 * (as_float(pos.get("hl_notional_usd")) + as_float(pos.get("cex_notional_usd")))
                est_exit_chk = as_float(pos.get("est_exit_cost_usd")) or (
                    leg_ntl_chk * (tick.cfg.one_way_total_bps_for(v) + 1.0) / 1e4
                )
                paid_back_now = bool(pos.get("payback_achieved"))
                econ = lc.soft_exit_economics_for(
                    tick.cfg,
                    notional_usd=leg_ntl_chk,
                    live_apr_pct=live_apr,
                    est_exit_cost_usd=est_exit_chk,
                    paid_back=paid_back_now,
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
                    float(pos.get("ewma_12h_apr_pct", live_apr)),
                    live_apr,
                    step_hours=hyst_dt_h,
                    half_life_hours=tick.cfg.exit_ewma_half_life_hours,
                )
                pos["ewma_12h_apr_pct"] = round(ewma_12h, 4)
                pos["neg_carry_streak_hours"], pos["neg_carry_cum_bleed_usd"] = lc.accumulate_negative_carry(
                    streak_hours=float(pos.get("neg_carry_streak_hours", 0.0)),
                    cum_bleed_usd=float(pos.get("neg_carry_cum_bleed_usd", 0.0)),
                    live_apr_pct=live_apr,
                    notional_usd=leg_ntl_chk,
                    step_hours=hyst_dt_h,
                )
                exit_clock = lc.StreakClock(now_ms=tick.ts_ms, min_spacing_hours=tick.cfg.min_streak_spacing_hours)
                flip_reason = f"hard_flip({live_apr:+.1f}%)"
                in_hysteresis = tick.cfg.enable_two_tier_exit_hysteresis and live_apr <= 0.0
                if lc.is_emergency_flip(live_apr, tick.cfg.emergency_flip_apr_pct):
                    exit_reason = flip_reason
                elif in_hysteresis and lc.two_tier_hysteresis_hit(
                    lc.hysteresis_inputs(
                        tick.cfg,
                        live_apr_pct=live_apr,
                        ewma_12h_apr_pct=ewma_12h,
                        hours_held=hours_held,
                        soft_min_hold_hours=tick.cfg.min_hold_hours_before_soft_exit,
                        neg_carry_hours=float(pos.get("neg_carry_streak_hours", 0.0)),
                        neg_carry_bleed_usd=float(pos.get("neg_carry_cum_bleed_usd", 0.0)),
                        est_exit_cost_usd=est_exit_chk,
                        paid_back=paid_back_now,
                        economics=econ,
                    ),
                    profile=EXIT_PROFILE,
                ):
                    exit_reason = flip_reason
                else:
                    # Hard-flip confirmation; outside the hysteresis regime the soft APR decay follows.
                    flip = lc.evaluate_hard_flip(
                        live_apr,
                        pos.get("hard_flip_streak"),
                        hard_flip_apr_pct=tick.cfg.hard_flip_apr_pct,
                        confirm_ticks=tick.cfg.hard_flip_confirm_ticks,
                        clock=exit_clock,
                        reason=flip_reason,
                    )
                    lc.apply_streaks(pos, flip.streaks)
                    if flip.exit:
                        exit_reason = flip.reason
                    if not exit_reason and not in_hysteresis:
                        decay = lc.evaluate_soft_decay(
                            lc.soft_decay_inputs(
                                tick.cfg,
                                live_apr_pct=live_apr,
                                ewma_apr_pct=pos_ewma,
                                hours_held=hours_held,
                                min_hold_hours=tick.cfg.min_hold_hours_before_soft_exit,
                                economics=econ,
                            ),
                            prev_ewma_streak=pos.get("ewma_exit_streak"),
                            prev_low_streak=pos.get("low_apr_streak"),
                            clock=exit_clock,
                            profile=EXIT_PROFILE,
                            reason=f"carry_decay({live_apr:+.1f}%)",
                            defer=eff_defer_soft_cex_exit,
                        )
                        lc.apply_streaks(pos, decay.streaks)
                        if decay.exit:
                            exit_reason = decay.reason

                # Passive underwater ROE exit (evaluated uniformly across live_apr regimes; always resets streak on nonqualifying ticks)
                if not exit_reason and tick.cfg.enable_underwater_roe_exit:
                    pos_lev = max(as_float(pos.get("per_leg_leverage"), tick.cfg.per_leg_leverage), 1.0)
                    locked_cap_uw = max(1.0, as_float(pos.get("margin_locked_usd"), 2.0 * leg_ntl_chk / pos_lev))
                    live_roe_uw = lc.locked_roe_apr_pct(
                        lc.underwater_carry_apr_pct(
                            profile=EXIT_PROFILE,
                            ewma_apr_pct=pos_ewma,
                            live_apr_pct=live_apr,
                            ewma_12h_apr_pct=ewma_12h,
                            hours_held=hours_held,
                            min_hold_hours=tick.cfg.underwater_roe_exit_min_hold_hours,
                        ),
                        notional_usd=leg_ntl_chk,
                        locked_capital_usd=locked_cap_uw,
                    )
                    t0_bench_uw = lc.tier0_benchmark_apr_pct(
                        profile=EXIT_PROFILE,
                        reserve_benchmark_apr_pct=tick.cfg.reserve_benchmark_apr_pct,
                        idle_cash_apr_pct=tick.cfg.idle_cash_lending_apr_pct,
                    )
                    uw = lc.evaluate_underwater_roe(
                        qualifies=lc.underwater_roe_qualifies(
                            roe_apr_pct=live_roe_uw,
                            tier0_apr_pct=t0_bench_uw,
                            gap_apr_pct=tick.cfg.underwater_roe_exit_gap_apr_pct,
                            hours_held=hours_held,
                            min_hold_hours=max(1.0, float(tick.cfg.underwater_roe_exit_min_hold_hours)),
                            shortfall_usd=lc.underwater_shortfall_usd(
                                tier0_apr_pct=t0_bench_uw,
                                roe_apr_pct=live_roe_uw,
                                locked_capital_usd=locked_cap_uw,
                                horizon_days=14.0,
                            ),
                            est_exit_cost_usd=est_exit_chk,
                            cost_mult=tick.cfg.underwater_roe_exit_cost_mult,
                            paid_back=paid_back_now,
                            profile=EXIT_PROFILE,
                        ),
                        prev_streak=pos.get("underwater_roe_streak"),
                        clock=exit_clock,
                        confirm_ticks=tick.cfg.exit_confirm_ticks,
                        reason=f"underwater_roe_exit({live_roe_uw:+.1f}%<{t0_bench_uw:.1f}%)",
                        defer=eff_defer_soft_cex_exit,
                    )
                    lc.apply_streaks(pos, uw.streaks)
                    if uw.exit:
                        exit_reason = uw.reason
                elif exit_reason:
                    pos.pop("underwater_roe_streak", None)

            if exit_reason:
                if (
                    tick.cfg.enable_settlement_timing_overlay
                    and hl_q is not None
                    and lc.settlement_overlay_may_defer(exit_reason, extra_exempt_prefixes=("basis_stop_guard",))
                ):
                    defer_ex, _defer_ex_rsn = evaluate_settlement_timing_overlay(
                        tick.ts_ms,
                        hl_funding_apr_pct=float(hl_q.funding_apr_pct),
                        is_entry=False,
                        short_hl=as_float(pos.get("hl_sign"), -1.0) < 0.0,
                        high_funding_apr_threshold=tick.cfg.settlement_overlay_min_apr_pct,
                    )
                    if defer_ex:
                        continue
                close_pair(tick=tick, market=market, book=book, close_coin=coin, reason=exit_reason)
