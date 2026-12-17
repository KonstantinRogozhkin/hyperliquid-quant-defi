"""Cross-DEX exit rules: split-margin liquidation, blacklist, missing quotes, flip / decay / underwater ROE."""

from __future__ import annotations

from hl_quant import persistence_clock as pc
from hl_quant.alpha.carry import lifecycle as lc
from hl_quant.apps.cross_dex.closing import close_position
from hl_quant.apps.cross_dex.config import EXIT_PROFILE
from hl_quant.apps.cross_dex.context import CrossDexTick
from hl_quant.common.num import as_float
from hl_quant.execution_stress import evaluate_settlement_timing_overlay
from hl_quant.instrument_registry import canonicalize_coin
from hl_quant.persistence_clock import streak_count


def evaluate_exits(tick: CrossDexTick, exit_blacklist: frozenset[str]) -> None:
    """Evaluate every open pair against the exit rules and close the ones that trigger (skipped under NAV guard)."""
    cfg = tick.cfg
    ts_ms = tick.ts_ms
    dt_hours = tick.dt_hours
    dt_cap_h = tick.dt_cap_h
    hl_q = tick.hl_q
    venue_quotes = tick.venue_quotes
    positions = tick.positions
    nav_guard_triggered = tick.nav_guard_triggered
    eff_idle_apr_pct = tick.eff_idle_apr_pct
    for coin in (list(positions.keys()) if not nav_guard_triggered else []):
        pos = positions[coin]
        other_dex = str(pos.get("other_dex") or "lighter")
        venue_online = bool(hl_q) and bool(venue_quotes.get(other_dex))
        h = hl_q.get(coin)
        oth = (venue_quotes.get(other_dex) or {}).get(coin)
        exit_reason = ""
        coin_upper_ex = str(coin).strip().upper()
        coin_canon_ex = canonicalize_coin(coin_upper_ex).upper()
        pair_tag_ex = f"{coin_upper_ex}@{other_dex.strip().upper()}"
        if bool(pos.get("split_margin_leg_liquidated")):
            should_exit = True
            exit_reason = "split_margin_leg_liquidation"
        elif (
            coin_upper_ex in exit_blacklist
            or coin_canon_ex in exit_blacklist
            or pair_tag_ex in exit_blacklist
        ):
            should_exit = True
            exit_reason = "blacklisted_pair"
        elif not h or not oth:
            if not venue_online:
                # Venue feed outage: hold position untouched rather than force-closing on synthetic slippage.
                continue
            # Count missing observations in wall-clock ticks (>= 3.5 h apart), not invocations: manual
            # re-runs during a partial outage must not force-close a pair on synthetic slippage.
            pos["missing_streak"] = pc.advance_streak(
                pos.get("missing_streak"),
                qualifies=True,
                now_ms=ts_ms,
                min_spacing_hours=cfg.min_streak_spacing_hours,
            )
            missing_n = streak_count(pos["missing_streak"])
            pos["missing_quote_ticks"] = missing_n
            if missing_n < cfg.max_missing_ticks:
                continue
            should_exit = True
            exit_reason = "missing_market"
        else:
            pos["missing_quote_ticks"] = 0
            pos.pop("missing_streak", None)
            live_dir_apr = float(pos.get("live_spread_apr_pct", 0.0))
            pos_ewma = float(pos.get("ewma_spread_apr_pct", live_dir_apr))
            live_basis = float(pos.get("live_mark_basis_bps", 0.0))
            hours_held = float(pos.get("hours_held", 0.0))
            is_combo = pos.get("entry_type") == "basis_carry_combo"
            leg_ntl_chk = float(pos.get("leg_notional_usd", cfg.slot_notional_usd))
            est_exit_chk = float(pos.get("est_exit_cost_usd") or (leg_ntl_chk * 0.00035))
            paid_back_now = bool(pos.get("payback_achieved", False))
            econ = lc.soft_exit_economics_for(
                cfg, notional_usd=leg_ntl_chk, live_apr_pct=live_dir_apr, est_exit_cost_usd=est_exit_chk, paid_back=paid_back_now
            )
            should_exit = False
            hyst_dt_h = lc.hysteresis_step_hours(
                now_ms=ts_ms,
                last_step_ms=int(pos.get("_last_hyst_ms") or 0),
                opened_ms=int(pos.get("opened_ms") or 0),
                dt_hours=dt_hours,
                dt_cap_hours=dt_cap_h,
                profile=EXIT_PROFILE,
            )
            pos["_last_hyst_ms"] = ts_ms
            ewma_12h = lc.ewma_update(
                float(pos.get("ewma_12h_apr_pct", pos.get("ewma_spread_apr_pct", pos.get("entry_spread_apr_pct", live_dir_apr)))),
                live_dir_apr,
                step_hours=hyst_dt_h,
                half_life_hours=cfg.exit_ewma_half_life_hours,
            )
            pos["ewma_12h_apr_pct"] = round(ewma_12h, 4)
            pos["neg_carry_streak_hours"], pos["neg_carry_cum_bleed_usd"] = lc.accumulate_negative_carry(
                streak_hours=float(pos.get("neg_carry_streak_hours", 0.0)),
                cum_bleed_usd=float(pos.get("neg_carry_cum_bleed_usd", 0.0)),
                live_apr_pct=live_dir_apr,
                notional_usd=leg_ntl_chk,
                step_hours=hyst_dt_h,
            )
            est_pb_h = as_float(pos.get("entry_breakeven_hours"), 0.0)
            if est_pb_h <= 0.0:
                est_pb_from_entry = lc.estimate_payback_hours(
                    round_trip_cost_usd=max(0.0, as_float(pos.get("entry_cost_usd"), 0.0) + max(est_exit_chk, 0.0)),
                    notional_usd=leg_ntl_chk,
                    carry_apr_pct=abs(as_float(pos.get("entry_spread_apr_pct"), 0.0)),
                )
                if est_pb_from_entry is not None:
                    est_pb_h = est_pb_from_entry
            payback_min_hold_h = lc.payback_min_hold_hours(est_pb_h, mult=cfg.min_payback_hold_mult)
            eff_soft_min_hold_h = max(float(cfg.min_hold_hours_before_soft_exit), payback_min_hold_h)
            exit_clock = lc.StreakClock(now_ms=ts_ms, min_spacing_hours=cfg.min_streak_spacing_hours)
            flip_reason = f"hard_flip({live_dir_apr:+.1f}%)"
            in_hysteresis = cfg.enable_two_tier_exit_hysteresis and live_dir_apr <= 0.0
            if lc.is_emergency_flip(live_dir_apr, cfg.emergency_flip_apr_pct):
                should_exit = True
                exit_reason = flip_reason
            elif in_hysteresis and lc.two_tier_hysteresis_hit(
                lc.hysteresis_inputs(
                    cfg,
                    live_apr_pct=live_dir_apr,
                    ewma_12h_apr_pct=ewma_12h,
                    hours_held=hours_held,
                    soft_min_hold_hours=eff_soft_min_hold_h,
                    neg_carry_hours=float(pos.get("neg_carry_streak_hours", 0.0)),
                    neg_carry_bleed_usd=float(pos.get("neg_carry_cum_bleed_usd", 0.0)),
                    est_exit_cost_usd=est_exit_chk,
                    paid_back=paid_back_now,
                    economics=econ,
                ),
                profile=EXIT_PROFILE,
            ):
                should_exit = True
                exit_reason = flip_reason
            else:
                # Hard-flip confirmation; outside the hysteresis regime the soft APR decay follows.
                flip = lc.evaluate_hard_flip(
                    live_dir_apr,
                    pos.get("hard_flip_streak"),
                    hard_flip_apr_pct=cfg.hard_flip_apr_pct,
                    confirm_ticks=cfg.hard_flip_confirm_ticks,
                    clock=exit_clock,
                    reason=flip_reason,
                )
                lc.apply_streaks(pos, flip.streaks)
                if flip.exit:
                    should_exit = True
                    exit_reason = flip.reason
                if not should_exit and not in_hysteresis:
                    decay = lc.evaluate_soft_decay(
                        lc.soft_decay_inputs(
                            cfg,
                            live_apr_pct=live_dir_apr,
                            ewma_apr_pct=pos_ewma,
                            hours_held=hours_held,
                            min_hold_hours=eff_soft_min_hold_h,
                            economics=econ,
                        ),
                        prev_ewma_streak=pos.get("ewma_exit_streak"),
                        prev_low_streak=pos.get("low_apr_streak"),
                        clock=exit_clock,
                        profile=EXIT_PROFILE,
                        reason=f"apr_decay({live_dir_apr:+.1f}%)",
                        combo_basis_bps=live_basis if is_combo else None,
                        combo_max_hold_hours=cfg.combo_max_hold_hours,
                    )
                    lc.apply_streaks(pos, decay.streaks)
                    if decay.exit:
                        should_exit = True
                        exit_reason = decay.reason

            # Sustained-negative-spread exit: prevent positions from bleeding clearly negative carry
            # (e.g. <= -10% APR) behind 24h soft-exit / hysteresis guards or slow 24h-half-life EWMA inertia.
            if not should_exit and float(cfg.sustained_negative_apr_pct) < 0.0:
                sustained = lc.evaluate_sustained_negative(
                    live_apr_pct=live_dir_apr,
                    ewma_apr_pct=pos_ewma,
                    hours_held=hours_held,
                    neg_carry_hours=float(pos.get("neg_carry_streak_hours", 0.0)),
                    prev_streak=pos.get("sustained_neg_streak"),
                    clock=exit_clock,
                    sustained_negative_apr_pct=cfg.sustained_negative_apr_pct,
                    sustained_negative_ewma_max_apr_pct=cfg.sustained_negative_ewma_max_apr_pct,
                    sustained_negative_min_hold_hours=cfg.sustained_negative_min_hold_hours,
                    sustained_negative_confirm_ticks=cfg.sustained_negative_confirm_ticks,
                    two_tier_hysteresis=cfg.enable_two_tier_exit_hysteresis,
                    hysteresis_min_neg_hours=cfg.hysteresis_min_neg_hours,
                )
                lc.apply_streaks(pos, sustained.streaks)
                if sustained.exit:
                    should_exit = True
                    exit_reason = sustained.reason
            elif should_exit:
                pos.pop("sustained_neg_streak", None)

            # Passive underwater ROE exit (evaluated uniformly across live_dir_apr regimes; resets on non-qualifying ticks)
            if not should_exit and cfg.enable_underwater_roe_exit:
                locked_cap_uw = max(
                    1.0,
                    as_float(pos.get("margin_locked_usd"), 2.0 * leg_ntl_chk / max(cfg.per_leg_leverage, 1.0)),
                )
                live_roe_uw = lc.locked_roe_apr_pct(
                    lc.underwater_carry_apr_pct(
                        profile=EXIT_PROFILE,
                        ewma_apr_pct=pos_ewma,
                        live_apr_pct=live_dir_apr,
                        ewma_12h_apr_pct=ewma_12h,
                        hours_held=hours_held,
                        min_hold_hours=cfg.underwater_roe_exit_min_hold_hours,
                    ),
                    notional_usd=leg_ntl_chk,
                    locked_capital_usd=locked_cap_uw,
                )
                t0_bench_uw = lc.tier0_benchmark_apr_pct(
                    profile=EXIT_PROFILE,
                    reserve_benchmark_apr_pct=cfg.reserve_benchmark_apr_pct,
                    idle_cash_apr_pct=eff_idle_apr_pct,
                )
                uw = lc.evaluate_underwater_roe(
                    qualifies=lc.underwater_roe_qualifies(
                        roe_apr_pct=live_roe_uw,
                        tier0_apr_pct=t0_bench_uw,
                        gap_apr_pct=cfg.underwater_roe_exit_gap_apr_pct,
                        hours_held=hours_held,
                        min_hold_hours=max(1.0, float(cfg.underwater_roe_exit_min_hold_hours)),
                        shortfall_usd=lc.underwater_shortfall_usd(
                            tier0_apr_pct=t0_bench_uw,
                            roe_apr_pct=live_roe_uw,
                            locked_capital_usd=locked_cap_uw,
                            horizon_days=14.0,
                        ),
                        est_exit_cost_usd=est_exit_chk,
                        cost_mult=cfg.underwater_roe_exit_cost_mult,
                        paid_back=paid_back_now,
                        profile=EXIT_PROFILE,
                    ),
                    prev_streak=pos.get("underwater_roe_streak"),
                    clock=exit_clock,
                    confirm_ticks=cfg.exit_confirm_ticks,
                    reason=f"underwater_roe_exit({live_roe_uw:+.1f}%<{t0_bench_uw:.1f}%)",
                )
                lc.apply_streaks(pos, uw.streaks)
                if uw.exit:
                    should_exit = True
                    exit_reason = uw.reason
            elif should_exit:
                pos.pop("underwater_roe_streak", None)
        if should_exit:
            if (
                cfg.enable_settlement_timing_overlay
                and h is not None
                and lc.settlement_overlay_may_defer(exit_reason or "", extra_exempt_prefixes=("sustained_neg_",))
            ):
                defer_exit, _defer_rsn = evaluate_settlement_timing_overlay(
                    ts_ms,
                    hl_funding_apr_pct=float(h.funding_apr_pct),
                    is_entry=False,
                    short_hl=float(pos.get("hl_sign", -1.0)) < 0.0,
                    high_funding_apr_threshold=cfg.settlement_overlay_min_apr_pct,
                )
                if defer_exit:
                    continue
            close_position(tick, coin, exit_reason or "apr_decay")
