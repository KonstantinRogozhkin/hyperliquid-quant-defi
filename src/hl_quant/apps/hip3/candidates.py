"""Pre-book entry gates of one candidate: slots, cooldowns, basis, growth mode, OI, hours, oracle, streaks."""

from __future__ import annotations

from hl_quant import hl_hip3_builder_arb as hip3
from hl_quant.apps.hip3.context import Flow, Hip3Candidate, Hip3Tick
from hl_quant.apps.hip3.pricing import _effective_hip3_oracle_caps, _is_oracle_median_blocked
from hl_quant.common.num import as_float
from hl_quant.diagnostics.telemetry.recording import record_gate_rejection
from hl_quant.data.finzdata_feed import is_high_short_interest_symbol
from hl_quant.data.uw_feed import check_earnings_blackout, get_borrow_fee_pct
from hl_quant.domain.instruments import ASIA_EQUITY_BASES, hip3_pair_session_base
from hl_quant.persistence_clock import streak_count


def _is_external_feed_blocked(tk: Hip3Tick, cand: Hip3Candidate, opp: hip3.Hip3CrossBuilderOpp) -> bool:
    """Check opt-in Unusual Whales borrow fee and FinzData short-squeeze guards."""
    cfg = tk.cfg
    if cfg.enable_uw_borrow_filter and tk.uw_snapshot is not None and cfg.uw_max_borrow_fee_pct > 0.0:
        borrow_fee = get_borrow_fee_pct(tk.uw_snapshot, opp.base_symbol)
        if borrow_fee is not None and borrow_fee >= cfg.uw_max_borrow_fee_pct and float(opp.long_apr_pct) < 0.0:
            tk.gated_stats["skipped_uw_borrow"] = tk.gated_stats.get("skipped_uw_borrow", 0) + 1
            record_gate_rejection(
                tk.state,
                ts_ms=tk.ts_ms,
                symbol=opp.base_symbol,
                venue="hip3",
                apr_pct=opp.spread_apr_pct,
                reason="uw_hard_to_borrow",
                detail=f"borrow_fee={borrow_fee:.2f}%>={cfg.uw_max_borrow_fee_pct:.1f}%",
                direction=cand.opp_dir,
            )
            return True
    if not (cfg.enable_finzdata_short_squeeze_guard and tk.finzdata_snapshot is not None):
        return False
    is_high_si, si_detail = is_high_short_interest_symbol(
        tk.finzdata_snapshot,
        opp.base_symbol,
        now_ms=tk.ts_ms,
        max_age_hours=cfg.finzdata_snapshot_max_age_hours,
    )
    if not (is_high_si and float(opp.long_apr_pct) < 0.0):
        return False
    tk.gated_stats["skipped_finzdata_short_squeeze"] = tk.gated_stats.get("skipped_finzdata_short_squeeze", 0) + 1
    record_gate_rejection(
        tk.state,
        ts_ms=tk.ts_ms,
        symbol=opp.base_symbol,
        venue="hip3",
        apr_pct=opp.spread_apr_pct,
        reason="finzdata_high_short_interest",
        detail=si_detail or "high_short_interest",
        direction=cand.opp_dir,
    )
    return True


def screen_candidate(tk: Hip3Tick, cand: Hip3Candidate, opp: hip3.Hip3CrossBuilderOpp) -> Flow:
    """Gates that need no order book; ``Flow.SKIP`` rejects the candidate, ``Flow.STOP`` ends the scan."""
    admission = tk.admission
    apr_hist_by_key = tk.apr_hist_by_key
    cfg = tk.cfg
    closed_this_tick = tk.closed_this_tick
    eff_soft_persist_enabled = tk.eff_soft_persist_enabled
    eff_soft_persist_hurdle_mult = tk.eff_soft_persist_hurdle_mult
    eff_soft_persist_scale = tk.eff_soft_persist_scale
    enable_soft_persistence_entry = tk.enable_soft_persistence_entry
    ewma_apr_by_key = tk.ewma_apr_by_key
    external_streaks = tk.external_streaks
    gated_stats = tk.gated_stats
    med_ora_by_key = tk.med_ora_by_key
    new_streaks = tk.new_streaks
    ny_session = tk.ny_session
    positions = tk.positions
    prev_ms = tk.prev_ms
    protective_until = tk.protective_until
    reentry_pending = tk.reentry_pending
    state = tk.state
    ts_ms = tk.ts_ms
    if len(positions) >= cfg.max_slots and not tk.has_paid_back_slot:
        return Flow.STOP
    if opp.base_symbol in positions or opp.base_symbol in closed_this_tick:
        return Flow.SKIP
    cand.key = f"{opp.base_symbol}:{opp.short_symbol}->{opp.long_symbol}"
    cand.opp_dir = f"{opp.short_symbol}/{opp.long_symbol}"
    if admission and opp.base_symbol in admission.until:
        admission.report["cooldown_rejections"] += 1
        record_gate_rejection(state, ts_ms=ts_ms, symbol=opp.base_symbol, venue="hip3", apr_pct=opp.spread_apr_pct,
                              reason="carry_cooldown", detail=f"until_ms={admission.until[opp.base_symbol]}", direction=cand.opp_dir)
        return Flow.SKIP
    if opp.base_symbol in protective_until:
        gated_stats["skipped_protective_cooldown"] += 1
        record_gate_rejection(state, ts_ms=ts_ms, symbol=opp.base_symbol, venue="hip3", apr_pct=opp.spread_apr_pct,
                              reason="carry_cooldown", detail=f"protective_exit_until_ms={protective_until[opp.base_symbol]}", direction=cand.opp_dir)
        return Flow.SKIP
    if cfg.max_entry_basis_bps > 0.0 and float(opp.mark_basis_bps) > cfg.max_entry_basis_bps:
        gated_stats["skipped_basis"] += 1
        record_gate_rejection(state, ts_ms=ts_ms, symbol=opp.base_symbol, venue="hip3", apr_pct=opp.spread_apr_pct,
                              reason="basis_gate", detail=f"dislocated_mark_basis={float(opp.mark_basis_bps):.2f}bps", direction=cand.opp_dir)
        return Flow.SKIP
    if cfg.require_growth_mode and not opp.both_growth_mode:
        gated_stats["skipped_growth_mode"] += 1
        record_gate_rejection(state, ts_ms=ts_ms, symbol=opp.base_symbol, venue="hip3", apr_pct=opp.spread_apr_pct, reason="growth_mode", detail="not_both_growth_mode", direction=cand.opp_dir)
        return Flow.SKIP
    if cfg.min_leg_oi_usd > 0.0:
        s_oi = float(getattr(opp, "short_oi_usd", 0.0) or 0.0)
        l_oi = float(getattr(opp, "long_oi_usd", 0.0) or 0.0)
        if (s_oi > 0.0 and s_oi < cfg.min_leg_oi_usd) or (l_oi > 0.0 and l_oi < cfg.min_leg_oi_usd):
            gated_stats["skipped_oi"] += 1
            record_gate_rejection(state, ts_ms=ts_ms, symbol=opp.base_symbol, venue="hip3", apr_pct=opp.spread_apr_pct, reason="min_oi", detail=f"s_oi={s_oi:.0f},l_oi={l_oi:.0f}<{cfg.min_leg_oi_usd:.0f}", direction=cand.opp_dir)
            return Flow.SKIP
    cand.allow_us_wknd = False
    session_base = hip3_pair_session_base(opp.base_symbol, opp.short_symbol, opp.long_symbol)
    if cfg.block_off_hours_entries and hip3.is_hip3_underlying_off_hours(
        session_base, ts_ms, ny_session=ny_session
    ):
        eff_ny_sess = ny_session or hip3.classify_ny_tradfi_session(ts_ms)
        allow_us_ovn = (
            cfg.allow_liquid_us_overnight_entries
            and eff_ny_sess == "US_OVERNIGHT"
            and session_base not in ASIA_EQUITY_BASES
            and not opp.oracle_risk_warning
            and float(opp.oracle_divergence_bps) <= float(cfg.liquid_us_overnight_max_oracle_div_bps)
            and float(opp.spread_apr_pct) >= float(cfg.liquid_us_overnight_min_spread_apr_pct)
        )
        # Measure weekend persistence strictly against weekend_min_persistent_spread_apr_pct
        # (never let ordinary 20-30% carry streaks qualify a transient spike >120%).
        wk_hist = apr_hist_by_key.get(cand.key) or []
        wk_run_cnt = 0
        wk_earliest_ms = ts_ms
        for pt in reversed(wk_hist):
            if not isinstance(pt, (list, tuple)) or len(pt) < 2:
                continue
            pt_ms = int(as_float(pt[0], 0.0))
            pt_apr = as_float(pt[1], 0.0)
            if pt_apr > float(cfg.weekend_min_persistent_spread_apr_pct):
                wk_run_cnt += 1
                if pt_ms > 0:
                    wk_earliest_ms = min(wk_earliest_ms, pt_ms)
            else:
                break
        wk_persist_hours = (ts_ms - wk_earliest_ms) / 3_600_000.0 if wk_run_cnt >= 2 else 0.0
        wk_persist_ok = (
            wk_run_cnt >= max(2, int(cfg.min_clean_streak))
            and wk_persist_hours >= float(cfg.weekend_min_persistence_hours)
        )
        cand.allow_us_wknd = (
            cfg.allow_weekend_extreme_carry_entries
            and eff_ny_sess == "US_WEEKEND"
            and session_base not in ASIA_EQUITY_BASES
            and not opp.oracle_risk_warning
            and float(opp.oracle_divergence_bps) < float(cfg.weekend_max_oracle_div_bps)
            and float(opp.spread_apr_pct) > float(cfg.weekend_min_persistent_spread_apr_pct)
            and wk_persist_ok
        )
        if not (allow_us_ovn or cand.allow_us_wknd):
            record_gate_rejection(state, ts_ms=ts_ms, symbol=opp.base_symbol, venue="hip3", apr_pct=opp.spread_apr_pct, reason="off_hours", detail="underlying_cash_closed", direction=cand.opp_dir)
            return Flow.SKIP
    if cfg.enable_uw_earnings_blackout and tk.uw_snapshot is not None:
        blk, blk_detail = check_earnings_blackout(
            tk.uw_snapshot,
            session_base,
            ts_ms,
            days_before=cfg.uw_earnings_blackout_days_before,
            days_after=cfg.uw_earnings_blackout_days_after,
        )
        if blk:
            gated_stats["skipped_earnings_blackout"] = gated_stats.get("skipped_earnings_blackout", 0) + 1
            record_gate_rejection(
                state,
                ts_ms=ts_ms,
                symbol=opp.base_symbol,
                venue="hip3",
                apr_pct=opp.spread_apr_pct,
                reason="earnings_blackout",
                detail=blk_detail or "earnings_window",
                direction=cand.opp_dir,
            )
            return Flow.SKIP
    if _is_external_feed_blocked(tk, cand, opp):
        return Flow.SKIP
    eff_ora_cap_entry, eff_med_base_entry = _effective_hip3_oracle_caps(opp, cfg)
    if opp.oracle_risk_warning or opp.oracle_divergence_bps > eff_ora_cap_entry:
        gated_stats["skipped_oracle"] += 1
        record_gate_rejection(state, ts_ms=ts_ms, symbol=opp.base_symbol, venue="hip3", apr_pct=opp.spread_apr_pct, reason="oracle_div", detail=f"ora={opp.oracle_divergence_bps:.2f}bps>{eff_ora_cap_entry:.1f}", direction=cand.opp_dir)
        return Flow.SKIP
    med_ora = float(med_ora_by_key.get(cand.key, opp.oracle_divergence_bps))
    cand.high_apr_carry = float(opp.spread_apr_pct) >= 100.0
    eff_med_ora_cap = (
        min(eff_ora_cap_entry, max(eff_med_base_entry, 12.0))
        if (cand.high_apr_carry and eff_med_base_entry > 0.0)
        else eff_med_base_entry
    )
    if _is_oracle_median_blocked(opp.base_symbol, med_ora, cfg, effective_cap_bps=eff_med_base_entry) and (not cand.high_apr_carry or med_ora > eff_med_ora_cap):
        gated_stats["skipped_oracle"] += 1
        gated_stats["skipped_oracle_median"] += 1
        record_gate_rejection(
            state,
            ts_ms=ts_ms,
            symbol=opp.base_symbol,
            venue="hip3",
            apr_pct=opp.spread_apr_pct,
            reason="oracle_div_median",
            detail=f"med_ora={med_ora:.2f}bps>{eff_med_base_entry:.1f}",
            direction=cand.opp_dir,
        )
        return Flow.SKIP
    if opp.any_only_isolated and not cfg.allow_only_isolated:
        gated_stats["skipped_isolated"] += 1
        return Flow.SKIP

    cand.ewma_apr = float(ewma_apr_by_key.get(cand.key, opp.spread_apr_pct))
    if cfg.use_ewma_entry_gate and cand.ewma_apr < cfg.entry_apr_pct:
        gated_stats["skipped_ewma"] += 1
        record_gate_rejection(state, ts_ms=ts_ms, symbol=opp.base_symbol, venue="hip3", apr_pct=opp.spread_apr_pct, reason="ewma_gate", detail=f"ewma={cand.ewma_apr:.1f}%<{cfg.entry_apr_pct:.1f}%", direction=cand.opp_dir)
        return Flow.SKIP
    local_streak = streak_count(new_streaks.get(cand.key))
    if opp.base_symbol in reentry_pending and local_streak < cfg.min_clean_streak:
        gated_stats["skipped_streak"] += 1
        record_gate_rejection(
            state, ts_ms=ts_ms, symbol=opp.base_symbol, venue="hip3",
            apr_pct=opp.spread_apr_pct, reason="persistence", direction=cand.opp_dir,
            detail=f"after_loss_streak={local_streak}<{cfg.min_clean_streak}",
        )
        return Flow.SKIP
    # The frontier tracker counts streaks at a looser oracle cap (25 bps) with no wall-clock
    # spacing. It may only bootstrap a cold ledger (first tick ever); once this ledger has its
    # own history, a pair dirty on earlier ticks must not open on its first clean tick just
    # because the external count says so (SKHX at 16-25 bps -> 11 bps).
    if prev_ms <= 0 and local_streak >= 1:
        cand.eff_streak = max(local_streak, int(external_streaks.get(cand.key, 0)))
    else:
        cand.eff_streak = local_streak
    cand.soft_persistence_starter_used = False
    cand.chosen_soft_scale = eff_soft_persist_scale
    if cand.eff_streak < cfg.min_clean_streak:
        can_soft_persist = (
            eff_soft_persist_enabled
            and len(positions) < cfg.max_slots
            and cand.eff_streak >= 1
            and float(opp.spread_apr_pct) >= eff_soft_persist_hurdle_mult * float(cfg.entry_apr_pct)
            and cand.ewma_apr > 0.0
            and ((not cfg.use_ewma_entry_gate) or cand.ewma_apr >= cfg.entry_apr_pct)
        )
        can_alo_soft_starter = (
            enable_soft_persistence_entry is not False
            and cfg.enable_soft_persistence_entry is not False
            and cfg.enable_alo_soft_starter
            and cfg.use_alo_maker_active
            and cfg.require_growth_mode
            and opp.both_growth_mode
            and len(positions) < cfg.max_slots
            and cand.eff_streak >= 1
            and float(opp.spread_apr_pct) >= max(float(cfg.entry_apr_pct), float(cfg.alo_soft_starter_min_apr_pct))
            and cand.ewma_apr > 0.0
            and ((not cfg.use_ewma_entry_gate) or cand.ewma_apr >= cfg.entry_apr_pct)
            and float(opp.mark_basis_bps) >= float(cfg.min_exec_basis_bps)
            and not opp.oracle_risk_warning
        )
        if can_soft_persist:
            cand.soft_persistence_starter_used = True
            cand.chosen_soft_scale = eff_soft_persist_scale
        elif can_alo_soft_starter:
            cand.soft_persistence_starter_used = True
            cand.chosen_soft_scale = max(0.05, min(1.0, float(cfg.alo_soft_starter_scale)))
        else:
            gated_stats["skipped_streak"] += 1
            record_gate_rejection(state, ts_ms=ts_ms, symbol=opp.base_symbol, venue="hip3", apr_pct=opp.spread_apr_pct, reason="persistence", detail=f"streak={cand.eff_streak}<{cfg.min_clean_streak}", direction=cand.opp_dir)
            return Flow.SKIP
    return Flow.NEXT
