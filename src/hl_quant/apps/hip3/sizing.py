"""Sizing of one candidate and its L2 execution check."""

from __future__ import annotations

import math

from hl_quant import hl_hip3_builder_arb as hip3
from hl_quant import cross_dex_scanner as cds
from hl_quant.apps.hip3.context import Flow, Hip3Candidate, Hip3Tick
from hl_quant.apps.hip3.pricing import _is_rfq_venue_market, _leg_fee_bps, _split_raw_l2_book
from hl_quant.diagnostics.telemetry.recording import record_gate_rejection
from hl_quant.execution_stress import compute_top5_book_depth_usd, plan_concave_child_slices


def size_candidate(tk: Hip3Tick, cand: Hip3Candidate, opp: hip3.Hip3CrossBuilderOpp) -> Flow:
    """Slot size (isolated / weekend / soft-persistence scales), OI share, margin room."""
    by_symbol = tk.by_symbol
    cfg = tk.cfg
    gated_stats = tk.gated_stats
    max_margin_usd = tk.max_margin_usd
    positions = tk.positions
    state = tk.state
    ts_ms = tk.ts_ms
    wknd_scale = max(0.05, min(1.0, float(cfg.weekend_slot_scale))) if cand.allow_us_wknd else 1.0
    iso_scale = cfg.isolated_slot_scale if opp.any_only_isolated else 1.0
    soft_scale = cand.chosen_soft_scale if cand.soft_persistence_starter_used else 1.0
    cand.eff_slot_scale = round(iso_scale * wknd_scale * soft_scale, 4)
    cand.leg_notional = round(
        cfg.slot_notional_usd * iso_scale * wknd_scale * soft_scale, 2
    )
    if cfg.max_leg_oi_share > 0.0:
        leg_ois = [
            v
            for v in (
                float(getattr(opp, "short_oi_usd", 0.0) or 0.0),
                float(getattr(opp, "long_oi_usd", 0.0) or 0.0),
            )
            if v > 0.0
        ]
        if leg_ois:
            oi_cap_ntl = round(min(leg_ois) * cfg.max_leg_oi_share, 2)
            cand.leg_notional = min(cand.leg_notional, oi_cap_ntl)
            if cand.leg_notional < cfg.min_oi_scaled_notional_usd:
                gated_stats["skipped_oi"] += 1
                return Flow.SKIP
    if cfg.child_clip_usd > 0.0 and not cfg.enable_concave_child_slicing:
        cand.leg_notional = round(min(cand.leg_notional, cfg.child_clip_usd), 2)
    min_possible_ntl = (
        round(min(cand.leg_notional, cfg.child_clip_usd), 2)
        if (cfg.enable_concave_child_slicing and cfg.child_clip_usd > 0.0)
        else cand.leg_notional
    )
    cand.need_switch = len(positions) >= cfg.max_slots
    if not cand.need_switch:
        avail_ntl = round(max(0.0, (max_margin_usd - tk.used_margin) * max(cfg.per_leg_leverage, 1.0) / 2.0), 2)
        if avail_ntl + 1e-6 < min_possible_ntl:
            gated_stats["skipped_margin"] += 1
            return Flow.SKIP
        if cfg.enable_concave_child_slicing and avail_ntl < cand.leg_notional:
            cand.leg_notional = avail_ntl
    cand.pair_margin = round((2.0 * cand.leg_notional) / max(cfg.per_leg_leverage, 1.0), 2)

    cand.s_mkt = by_symbol.get(opp.short_symbol)
    cand.l_mkt = by_symbol.get(opp.long_symbol)
    if not (cand.s_mkt and cand.l_mkt):
        return Flow.SKIP
    if not (
        math.isfinite(cand.s_mkt.mark_px)
        and cand.s_mkt.mark_px > 0.0
        and math.isfinite(cand.l_mkt.mark_px)
        and cand.l_mkt.mark_px > 0.0
        and math.isfinite(opp.spread_apr_pct)
    ):
        return Flow.SKIP

    if cand.s_mkt.oracle_px > 0:
        s_prem_bps = (cand.s_mkt.mark_px - cand.s_mkt.oracle_px) / cand.s_mkt.oracle_px * 1e4
        if s_prem_bps < -cfg.premium_contradiction_bps:
            gated_stats["skipped_premium_contradiction"] += 1
            record_gate_rejection(state, ts_ms=ts_ms, symbol=opp.base_symbol, venue="hip3", apr_pct=opp.spread_apr_pct, reason="basis_gate", detail=f"prem={s_prem_bps:.1f}bps", direction=cand.opp_dir)
            return Flow.SKIP
    return Flow.NEXT


def price_books(tk: Hip3Tick, cand: Hip3Candidate, opp: hip3.Hip3CrossBuilderOpp) -> Flow:
    """Executable entry basis and slippage on both books, maker fallback, basis gates."""
    cfg = tk.cfg
    compute_passive_execution_quote = tk.compute_passive_execution_quote
    gated_stats = tk.gated_stats
    get_book = tk.get_book
    state = tk.state
    ts_ms = tk.ts_ms
    cand.raw_s_book = get_book(opp.short_symbol)
    cand.raw_l_book = get_book(opp.long_symbol)
    sb, sa = _split_raw_l2_book(cand.raw_s_book)
    lb, la = _split_raw_l2_book(cand.raw_l_book)
    cand.l2_eval_clip = min(cand.leg_notional, cfg.child_clip_usd) if cfg.child_clip_usd > 0.0 else cand.leg_notional
    concave_impact_bps = 0.0
    if cfg.enable_concave_child_slicing and cfg.child_clip_usd > 0.0 and cand.leg_notional > cfg.child_clip_usd:
        min_d5 = min(compute_top5_book_depth_usd(sb), compute_top5_book_depth_usd(la))
        if min_d5 > 0.0:
            sl_plan = plan_concave_child_slices(
                cand.leg_notional,
                min_d5,
                eta=cfg.concave_impact_eta,
                replenishment_half_life_sec=cfg.replenishment_half_life_sec,
                max_exec_sec=cfg.max_slice_exec_sec,
                min_slice_usd=min(cfg.child_clip_usd, 500.0),
                max_slice_impact_bps=cfg.max_l2_slip_bps,
            )
            if (
                sl_plan.feasible
                and sl_plan.child_clip_usd > 0.0
                and sl_plan.total_exec_sec <= cfg.max_slice_exec_sec + 1e-6
            ):
                cand.l2_eval_clip = min(cand.leg_notional, sl_plan.child_clip_usd, cfg.child_clip_usd)
                concave_impact_bps = max(0.0, float(sl_plan.concave_impact_bps))
            else:
                cand.leg_notional = round(min(cand.leg_notional, cfg.child_clip_usd), 2)
                cand.pair_margin = round((2.0 * cand.leg_notional) / max(cfg.per_leg_leverage, 1.0), 2)
                cand.l2_eval_clip = cand.leg_notional
        else:
            cand.leg_notional = round(min(cand.leg_notional, cfg.child_clip_usd), 2)
            cand.pair_margin = round((2.0 * cand.leg_notional) / max(cfg.per_leg_leverage, 1.0), 2)
            cand.l2_eval_clip = cand.leg_notional
    eff_max_l2_slip = (
        min(15.0, cfg.max_l2_slip_bps * 2.0)
        if cand.high_apr_carry
        else (
            max(cfg.max_l2_slip_bps, 10.0)
            if (
                cfg.use_alo_maker_active
                and cfg.require_growth_mode
                and cfg.max_l2_slip_bps >= 6.0
                and float(opp.spread_apr_pct) >= 25.0
                and float(cfg.max_payback_hours) <= 72.0
            )
            else cfg.max_l2_slip_bps
        )
    )
    cand.exec_basis, cand.l2_slip, full_ok = cds.compute_executable_cross_dex_entry_bps(
        sb, sa, lb, la, short_hl=True, clip_usd=cand.l2_eval_clip
    )
    if concave_impact_bps > 0.0 and cand.l2_slip is not None and math.isfinite(cand.l2_slip):
        cand.l2_slip = round(max(float(cand.l2_slip), concave_impact_bps), 4)
    # High-APR both_growth_mode pairs (e.g. NBIS, UNITREE) failing L2 slip at >= $2k (or $1k)
    # engage concave child slicing / smaller starter clips ($1,000 / $500) before rejecting.
    if (
        opp.both_growth_mode
        and float(opp.spread_apr_pct) >= max(float(cfg.entry_apr_pct), 25.0)
        and (
            not full_ok
            or cand.l2_slip is None
            or cand.exec_basis is None
            or not math.isfinite(cand.l2_slip)
            or not math.isfinite(cand.exec_basis)
            or cand.l2_slip > eff_max_l2_slip
        )
        and (cand.l2_eval_clip > 1000.0 + 1e-6 or (cfg.enable_concave_child_slicing and cand.l2_eval_clip > 500.0 + 1e-6))
    ):
        min_d5_fb = min(compute_top5_book_depth_usd(sb), compute_top5_book_depth_usd(la))
        min_starter_floor = max(500.0, float(cfg.min_oi_scaled_notional_usd))
        for sub_clip in (1000.0, 500.0):
            if sub_clip >= cand.l2_eval_clip - 1e-6 or sub_clip < min_starter_floor - 1e-6:
                continue
            eff_sub_clip = min(cand.leg_notional, sub_clip)
            sub_basis, sub_slip, sub_full_ok = cds.compute_executable_cross_dex_entry_bps(
                sb, sa, lb, la, short_hl=True, clip_usd=eff_sub_clip
            )
            if (
                not sub_full_ok
                or sub_slip is None
                or sub_basis is None
                or not math.isfinite(sub_slip)
                or not math.isfinite(sub_basis)
            ):
                continue
            if cfg.enable_concave_child_slicing and cand.leg_notional > eff_sub_clip and min_d5_fb > 0.0:
                sl_sub = plan_concave_child_slices(
                    cand.leg_notional,
                    min_d5_fb,
                    eta=cfg.concave_impact_eta,
                    replenishment_half_life_sec=cfg.replenishment_half_life_sec,
                    max_exec_sec=cfg.max_slice_exec_sec,
                    min_slice_usd=min(eff_sub_clip, 500.0),
                    max_slice_impact_bps=eff_max_l2_slip,
                )
                if (
                    sl_sub.feasible
                    and sl_sub.child_clip_usd > 0.0
                    and sl_sub.total_exec_sec <= cfg.max_slice_exec_sec + 1e-6
                ):
                    eff_sub_slip = round(
                        max(float(sub_slip), max(0.0, float(sl_sub.concave_impact_bps))), 4
                    )
                    if eff_sub_slip <= eff_max_l2_slip:
                        cand.l2_eval_clip = min(cand.leg_notional, float(sl_sub.child_clip_usd), eff_sub_clip)
                        cand.exec_basis, cand.l2_slip, full_ok = sub_basis, eff_sub_slip, True
                        break
            if float(sub_slip) <= eff_max_l2_slip:
                cand.leg_notional = round(eff_sub_clip, 2)
                cand.pair_margin = round((2.0 * cand.leg_notional) / max(cfg.per_leg_leverage, 1.0), 2)
                cand.l2_eval_clip = cand.leg_notional
                cand.exec_basis, cand.l2_slip, full_ok = sub_basis, float(sub_slip), True
                break
    cand.use_alo_entry = cfg.use_alo_maker_active
    cand.s_is_rfq = _is_rfq_venue_market(cand.s_mkt)
    cand.l_is_rfq = _is_rfq_venue_market(cand.l_mkt)
    cand.s_q_pre = None
    cand.l_q_pre = None
    if cand.use_alo_entry and (
        not full_ok
        or cand.l2_slip is None
        or cand.exec_basis is None
        or not math.isfinite(cand.l2_slip)
        or not math.isfinite(cand.exec_basis)
    ):
        cand.s_q_pre = (
            None
            if cand.s_is_rfq
            else compute_passive_execution_quote(
                opp.short_symbol,
                "sell",
                l2_book=cand.raw_s_book,
                mid_px=cand.s_mkt.mark_px,
                notional_usd=cand.l2_eval_clip,
                growth_mode=cand.s_mkt.growth_mode,
                maker_fee_bps=_leg_fee_bps(cand.s_mkt, use_taker=False),
                urgency=cfg.passive_urgency,
                horizon_sec=cfg.passive_horizon_sec,
                reduce_only=False,
                now_ms=ts_ms,
            )
        )
        cand.l_q_pre = (
            None
            if cand.l_is_rfq
            else compute_passive_execution_quote(
                opp.long_symbol,
                "buy",
                l2_book=cand.raw_l_book,
                mid_px=cand.l_mkt.mark_px,
                notional_usd=cand.l2_eval_clip,
                growth_mode=cand.l_mkt.growth_mode,
                maker_fee_bps=_leg_fee_bps(cand.l_mkt, use_taker=False),
                urgency=cfg.passive_urgency,
                horizon_sec=cfg.passive_horizon_sec,
                reduce_only=False,
                now_ms=ts_ms,
            )
        )
        s_pre_ok = cand.s_is_rfq or (cand.s_q_pre.post_only_safe and cand.s_q_pre.halt_reason is None)
        l_pre_ok = cand.l_is_rfq or (cand.l_q_pre.post_only_safe and cand.l_q_pre.halt_reason is None)
        if (not s_pre_ok) or (not l_pre_ok):
            gated_stats["skipped_alo_safety"] += 1
            s_det = "rfq" if cand.s_is_rfq else f"{cand.s_q_pre.post_only_safe}/{cand.s_q_pre.halt_reason}"
            l_det = "rfq" if cand.l_is_rfq else f"{cand.l_q_pre.post_only_safe}/{cand.l_q_pre.halt_reason}"
            record_gate_rejection(
                state,
                ts_ms=ts_ms,
                symbol=opp.base_symbol,
                venue="hip3",
                apr_pct=opp.spread_apr_pct,
                reason="alo_safety",
                detail=f"s={s_det},l={l_det}",
                direction=cand.opp_dir,
            )
            return Flow.SKIP
    if (
        not full_ok
        or cand.l2_slip is None
        or cand.exec_basis is None
        or (not math.isfinite(cand.l2_slip))
        or (not math.isfinite(cand.exec_basis))
        or cand.l2_slip > eff_max_l2_slip
    ):
        gated_stats["skipped_l2_slip"] += 1
        record_gate_rejection(state, ts_ms=ts_ms, symbol=opp.base_symbol, venue="hip3", apr_pct=opp.spread_apr_pct, reason="l2_slippage", detail=f"l2_slip={cand.l2_slip}", direction=cand.opp_dir)
        return Flow.SKIP
    book_mid_basis = cds.compute_book_mid_basis_bps(sb, sa, lb, la, short_hl=True)
    eff_max_book_mark_div = (
        max(cfg.max_book_mark_divergence_bps, 18.0)
        if cand.high_apr_carry
        else cfg.max_book_mark_divergence_bps
    )
    if (
        book_mid_basis is None
        or (not math.isfinite(book_mid_basis))
        or abs(book_mid_basis - opp.mark_basis_bps) > eff_max_book_mark_div
    ):
        gated_stats["skipped_basis_source"] += 1
        record_gate_rejection(state, ts_ms=ts_ms, symbol=opp.base_symbol, venue="hip3", apr_pct=opp.spread_apr_pct, reason="book_mark_div", detail="book_mark_div", direction=cand.opp_dir)
        return Flow.SKIP
    # Positions are marked on mark_px: an L2 basis better than the mark basis never realizes,
    # and the part of the mark basis explained by builder oracle divergence is structural
    # (it does not converge to zero), so it is never credited as an edge.
    mark_credit = cds.credited_entry_basis_bps(cand.exec_basis, opp.mark_basis_bps)
    eff_min_exec_basis = (
        min(cfg.min_exec_basis_bps, -12.0)
        if cand.high_apr_carry
        else cfg.min_exec_basis_bps
    )
    if (not math.isfinite(mark_credit)) or mark_credit < eff_min_exec_basis:
        gated_stats["skipped_basis"] += 1
        record_gate_rejection(state, ts_ms=ts_ms, symbol=opp.base_symbol, venue="hip3", apr_pct=opp.spread_apr_pct, reason="basis_gate", detail=f"basis={mark_credit:.2f}bps", direction=cand.opp_dir)
        return Flow.SKIP
    cand.credited_basis = (
        max(0.0, mark_credit - abs(float(opp.oracle_divergence_bps))) if mark_credit > 0 else mark_credit
    )
    return Flow.NEXT
