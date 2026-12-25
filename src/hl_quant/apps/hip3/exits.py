"""Exit rules for open pairs: leg liquidation, carry decay, oracle divergence, missing legs."""

from __future__ import annotations

from hl_quant import hl_hip3_builder_arb as hip3
from hl_quant import persistence_clock as pc
from hl_quant.alpha.carry import lifecycle as lc
from hl_quant.alpha.carry.entry_economics import CarryAdmission
from hl_quant.apps.hip3.closing import close_position
from hl_quant.apps.hip3.config import EXIT_PROFILE
from hl_quant.apps.hip3.context import Hip3Tick
from hl_quant.apps.hip3.state import _active_protective_blocks, _advance_basis_widen
from hl_quant.common.num import as_float, as_int
from hl_quant.domain.instruments import hip3_pair_session_base
from hl_quant.persistence_clock import streak_count


def evaluate_exits(tk: Hip3Tick) -> None:
    """2. Evaluate exits of the open pairs (closing goes through ``close_position``)."""
    by_symbol = tk.by_symbol
    cfg = tk.cfg
    dt_cap_h = tk.dt_cap_h
    dt_hours = tk.dt_hours
    eff_idle_apr_pct = tk.eff_idle_apr_pct
    nav_guard_triggered = tk.nav_guard_triggered
    net_entry_guard = tk.net_entry_guard
    ny_session = tk.ny_session
    positions = tk.positions
    state = tk.state
    ts_ms = tk.ts_ms
    # 2. Evaluate exits: split-margin leg liquidation, carry decay, oracle divergence spike, or delisted/missing legs
    # DEXs (builders, Lighter, Variational) with at least one market on this tick: "xyz:NVDA" -> "xyz".
    online_dexes = {sym.split(":", 1)[0] for sym in by_symbol}
    tk.hip3_online = bool(online_dexes)
    admission = CarryAdmission(state, cfg.to_dict(), ts_ms) if net_entry_guard else None
    tk.admission = admission
    closed_this_tick: set[str] = set()
    tk.closed_this_tick = closed_this_tick
    # After an unprofitable funding reversal, even a reduced-size starter
    # must rebuild the local clean streak. Switching venues or sides cannot
    # reuse observations collected before the exit.
    pending = state.get("reentry_requires_confirmation")
    reentry_pending = {b for b in pending if isinstance(b, str)} if isinstance(pending, list) else set()
    tk.reentry_pending = reentry_pending
    protective_until = _active_protective_blocks(state.get("protective_reentry_until_ms"), ts_ms)
    tk.protective_until = protective_until

    for base in (list(positions.keys()) if not nav_guard_triggered else []):
        pos = positions[base]
        s_mkt = by_symbol.get(str(pos["short_symbol"]))
        l_mkt = by_symbol.get(str(pos["long_symbol"]))
        exit_reason = ""
        is_legacy_lighter = (
            str(pos.get("short_symbol") or "").startswith("lighter:")
            or str(pos.get("long_symbol") or "").startswith("lighter:")
        )
        if bool(pos.get("split_margin_leg_liquidated", False)):
            exit_reason = "split_margin_leg_liquidation"
        elif is_legacy_lighter and (not cfg.enable_lighter_rwa) and (s_mkt and l_mkt):
            exit_reason = "venue_disabled_policy"
        elif not (s_mkt and l_mkt):
            missing_dexes = {
                str(pos[leg]).split(":", 1)[0]
                for leg, mkt in (("short_symbol", s_mkt), ("long_symbol", l_mkt))
                if not mkt
            }
            if not missing_dexes <= online_dexes:
                # Venue feed outage: hold the pair rather than force-closing on synthetic slippage. The leg that is
                # still quoted was marked and checked for liquidation in ``mark_positions``.
                pos["venue_silent_since_ms"] = as_int(pos.get("venue_silent_since_ms"), 0) or ts_ms
                pos["venue_silent_hours"] = round((ts_ms - pos["venue_silent_since_ms"]) / 3_600_000.0, 2)
                continue
            # Wall-clock ticks, not invocations (see cross_dex_paper).
            pos["missing_streak"] = pc.advance_streak(
                pos.get("missing_streak"),
                qualifies=True,
                now_ms=ts_ms,
                min_spacing_hours=cfg.min_streak_spacing_hours,
            )
            miss = streak_count(pos["missing_streak"])
            pos["missing_quote_ticks"] = miss
            if miss >= cfg.max_missing_ticks:
                exit_reason = "delisted_or_missing"
        else:
            pos["missing_quote_ticks"] = 0
            for stale in ("missing_streak", "venue_silent_since_ms", "venue_silent_hours"):
                pos.pop(stale, None)
            live_apr = float(pos.get("live_spread_apr_pct", 0.0))
            pos_ewma = float(pos.get("ewma_spread_apr_pct", live_apr))
            live_ora = float(pos.get("live_oracle_div_bps", 0.0))
            hours_held = float(pos.get("hours_held", 0.0))
            leg_ntl_chk = float(pos.get("leg_notional_usd", cfg.slot_notional_usd))
            min_exit_floor = leg_ntl_chk * (0.00006 if cfg.use_alo_maker_active else 0.0004)
            est_exit_chk = max(float(pos.get("est_exit_cost_usd") or pos.get("entry_cost_usd") or 0.0), min_exit_floor)
            paid_back_now = bool(pos.get("payback_achieved", False))
            econ = lc.soft_exit_economics_for(
                cfg, notional_usd=leg_ntl_chk, live_apr_pct=live_apr, est_exit_cost_usd=est_exit_chk, paid_back=paid_back_now
            )
            session_base = hip3_pair_session_base(base, str(pos["short_symbol"]), str(pos["long_symbol"]))
            sym_off_hours = hip3.is_hip3_underlying_off_hours(session_base, ts_ms, ny_session=ny_session)
            defer_soft = bool(cfg.defer_off_hours_soft_exits and sym_off_hours)
            hyst_dt_h = lc.hysteresis_step_hours(
                now_ms=ts_ms,
                last_step_ms=int(pos.get("_last_hyst_ms") or 0),
                opened_ms=as_int(pos.get("opened_ms"), 0),
                dt_hours=dt_hours,
                dt_cap_hours=dt_cap_h,
                profile=EXIT_PROFILE,
            )
            pos["_last_hyst_ms"] = ts_ms
            ewma_12h = lc.ewma_update(
                float(pos.get("ewma_12h_apr_pct", pos.get("ewma_spread_apr_pct", pos.get("entry_spread_apr_pct", live_apr)))),
                live_apr,
                step_hours=hyst_dt_h,
                half_life_hours=cfg.exit_ewma_half_life_hours,
            )
            pos["ewma_12h_apr_pct"] = round(ewma_12h, 4)
            neg_h, neg_bleed = lc.accumulate_negative_carry(
                streak_hours=float(pos.get("neg_carry_streak_hours", 0.0)),
                cum_bleed_usd=float(pos.get("neg_carry_cum_bleed_usd", 0.0)),
                live_apr_pct=live_apr,
                notional_usd=leg_ntl_chk,
                step_hours=hyst_dt_h,
            )
            pos["neg_carry_streak_hours"] = round(neg_h, 4)
            pos["neg_carry_cum_bleed_usd"] = round(neg_bleed, 6)
            exit_clock = lc.StreakClock(now_ms=ts_ms, min_spacing_hours=cfg.min_streak_spacing_hours)
            basis_blowout = _advance_basis_widen(pos, cfg)
            extreme_ora_cap = cfg.exit_oracle_div_bps * max(1.0, cfg.extreme_oracle_div_mult)
            if live_ora > extreme_ora_cap:
                exit_reason = "oracle_divergence"
            elif live_ora > cfg.exit_oracle_div_bps:
                if not defer_soft:
                    pos["oracle_div_streak"] = exit_clock.advance(pos.get("oracle_div_streak"))
                    if streak_count(pos["oracle_div_streak"]) >= max(1, cfg.oracle_div_confirm_ticks):
                        exit_reason = "oracle_divergence"
                # A deferred or unconfirmed oracle exit must not shadow the protective basis stop.
                if not exit_reason and basis_blowout:
                    exit_reason = "basis_blowout"
            elif basis_blowout:
                pos.pop("oracle_div_streak", None)
                exit_reason = "basis_blowout"
            elif lc.is_emergency_flip(live_apr, cfg.emergency_flip_apr_pct):
                pos.pop("oracle_div_streak", None)
                exit_reason = "apr_decay"
            elif cfg.enable_two_tier_exit_hysteresis and live_apr <= 0.0:
                pos.pop("oracle_div_streak", None)
                if not defer_soft:
                    flip = lc.evaluate_hard_flip(
                        live_apr,
                        pos.get("hard_flip_streak"),
                        hard_flip_apr_pct=cfg.hard_flip_apr_pct,
                        confirm_ticks=cfg.hard_flip_confirm_ticks,
                        clock=exit_clock,
                        reason="apr_decay",
                    )
                    low_streak, _ = lc.confirm_streak(
                        pos.get("low_apr_streak"),
                        qualifies=live_apr < cfg.exit_apr_pct or ewma_12h < cfg.exit_ewma_apr_threshold,
                        clock=exit_clock,
                        required_ticks=1,
                    )
                    lc.apply_streaks(pos, {**flip.streaks, "low_apr_streak": low_streak})
                    if lc.confirmed_bleed_hysteresis_hit(
                        lc.hysteresis_inputs(
                            cfg,
                            live_apr_pct=live_apr,
                            ewma_12h_apr_pct=ewma_12h,
                            hours_held=hours_held,
                            soft_min_hold_hours=cfg.min_hold_hours_before_soft_exit,
                            neg_carry_hours=float(pos.get("neg_carry_streak_hours", 0.0)),
                            neg_carry_bleed_usd=float(pos.get("neg_carry_cum_bleed_usd", 0.0)),
                            est_exit_cost_usd=est_exit_chk,
                            paid_back=paid_back_now,
                            economics=econ,
                        ),
                        hard_flip_confirmed=flip.exit,
                    ):
                        exit_reason = "apr_decay"
            else:
                pos.pop("oracle_div_streak", None)
                flip = lc.evaluate_hard_flip(
                    live_apr,
                    pos.get("hard_flip_streak"),
                    hard_flip_apr_pct=cfg.hard_flip_apr_pct,
                    confirm_ticks=cfg.hard_flip_confirm_ticks,
                    clock=exit_clock,
                    reason="apr_decay",
                    defer=defer_soft,
                )
                lc.apply_streaks(pos, flip.streaks)
                if flip.exit:
                    exit_reason = flip.reason
                if not exit_reason:
                    decay = lc.evaluate_soft_decay(
                        lc.soft_decay_inputs(
                            cfg,
                            live_apr_pct=live_apr,
                            ewma_apr_pct=pos_ewma,
                            hours_held=hours_held,
                            min_hold_hours=cfg.min_hold_hours_before_soft_exit,
                            economics=econ,
                        ),
                        prev_ewma_streak=pos.get("ewma_exit_streak"),
                        prev_low_streak=pos.get("low_apr_streak"),
                        clock=exit_clock,
                        profile=EXIT_PROFILE,
                        reason="apr_decay",
                        defer=defer_soft,
                    )
                    lc.apply_streaks(pos, decay.streaks)
                    if decay.exit:
                        exit_reason = decay.reason

            if (
                not exit_reason
                and cfg.enable_underwater_roe_exit
                and hours_held >= cfg.underwater_roe_min_hold_hours
                and (paid_back_now or not EXIT_PROFILE.underwater_requires_paid_back)
            ):
                margin_locked_pos = max(as_float(pos.get("margin_locked_usd"), 0.0), 1.0)
                leg_ntl_pos = max(as_float(pos.get("leg_notional_usd"), cfg.slot_notional_usd), 1.0)
                locked_roe_12h = lc.locked_roe_apr_pct(
                    lc.underwater_carry_apr_pct(
                        profile=EXIT_PROFILE,
                        ewma_apr_pct=pos_ewma,
                        live_apr_pct=live_apr,
                        ewma_12h_apr_pct=ewma_12h,
                        hours_held=hours_held,
                        min_hold_hours=cfg.underwater_roe_min_hold_hours,
                    ),
                    notional_usd=leg_ntl_pos,
                    locked_capital_usd=margin_locked_pos,
                )
                tier0_ref = lc.tier0_benchmark_apr_pct(
                    profile=EXIT_PROFILE,
                    reserve_benchmark_apr_pct=as_float(cfg.reserve_benchmark_apr_pct, 0.0),
                    idle_cash_apr_pct=eff_idle_apr_pct,
                )
                is_underwater_roe = lc.underwater_roe_qualifies(
                    roe_apr_pct=locked_roe_12h,
                    tier0_apr_pct=tier0_ref,
                    gap_apr_pct=cfg.underwater_roe_gap_apr_pct,
                    hours_held=hours_held,
                    min_hold_hours=cfg.underwater_roe_min_hold_hours,
                    shortfall_usd=lc.underwater_shortfall_usd(
                        tier0_apr_pct=tier0_ref,
                        roe_apr_pct=locked_roe_12h,
                        locked_capital_usd=margin_locked_pos,
                        horizon_days=max(1.0, cfg.underwater_roe_horizon_days),
                    ),
                    est_exit_cost_usd=est_exit_chk,
                    cost_mult=cfg.underwater_roe_exit_cost_mult,
                    paid_back=paid_back_now,
                    profile=EXIT_PROFILE,
                )
                off_hours_uw_ok = (not defer_soft) or (
                    hours_held >= cfg.underwater_off_hours_bypass_hours
                )
                # hip3 counts underwater confirmations per tick and preserves streak across off-hours deferral.
                if is_underwater_roe:
                    if off_hours_uw_ok:
                        pos["underwater_roe_streak"] = int(pos.get("underwater_roe_streak") or 0) + 1
                        if pos["underwater_roe_streak"] >= max(1, int(cfg.underwater_roe_confirm_ticks)):
                            exit_reason = f"underwater_roe_below_tier0({locked_roe_12h:+.1f}%<{tier0_ref:.1f}%)"
                else:
                    pos["underwater_roe_streak"] = 0

        if exit_reason:
            close_position(tk, base, exit_reason)
