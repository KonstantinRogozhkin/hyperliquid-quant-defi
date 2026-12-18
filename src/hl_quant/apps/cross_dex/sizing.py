"""Cross-DEX entry sizing on the L2 books: OI cap, concave child slices, adaptive clip, maker-first legging."""

from __future__ import annotations

import math
from typing import Any

from hl_quant import cross_dex_scanner as cds
from hl_quant.apps.cross_dex.context import CrossDexTick, EntrySignal, EntrySizing
from hl_quant.apps.cross_dex.pricing import (
    _compute_one_leg_slip_bps,
    _other_supports_maker_alo,
    _split_raw_l2_book,
)
from hl_quant.common.num import opt_finite_float
from hl_quant.diagnostics.telemetry.recording import record_gate_rejection
from hl_quant.execution_stress import compute_top5_book_depth_usd, plan_concave_child_slices


def size_entry(tick: CrossDexTick, sig: EntrySignal, gated_stats: dict[str, int]) -> EntrySizing | None:
    """Largest clip the books carry within the slip cap; None when the OI leg cap is below the floor."""
    cfg = tick.cfg
    state = tick.state
    ts_ms = tick.ts_ms
    get_book = tick.get_book
    eff_soft_persist_scale = tick.eff_soft_persist_scale
    coin = sig.coin
    other_dex = sig.other_dex
    direction = sig.direction
    short_hl = sig.short_hl
    spread_apr = sig.spread_apr
    h = sig.h
    oth = sig.oth
    ewma_apr = sig.ewma_apr
    mark_basis_dir = sig.mark_basis_dir
    soft_persistence_starter_used = sig.soft_persistence_starter_used
    raw_hl_book = get_book("hyperliquid", h.raw_symbol)
    raw_oth_book = get_book(other_dex, oth.raw_symbol)
    hb, ha = _split_raw_l2_book(raw_hl_book)
    ob, oa = _split_raw_l2_book(raw_oth_book)
    # When concave child slicing is active, child_clip_usd bounds individual child slices,
    # NOT the parent slot notional (prevents throttling a $5k slot down to $1.75k).
    max_entry_clip_usd = (
        cfg.slot_notional_usd
        if cfg.enable_concave_child_slicing
        else (
            min(cfg.slot_notional_usd, cfg.child_clip_usd)
            if cfg.child_clip_usd > 0.0
            else cfg.slot_notional_usd
        )
    )
    if soft_persistence_starter_used:
        starter_notional = round(cfg.slot_notional_usd * eff_soft_persist_scale, 2)
        max_entry_clip_usd = min(max_entry_clip_usd, starter_notional)
    if cfg.max_leg_oi_share > 0.0:
        hl_oi_c = float(getattr(h, "oi_usd", 0.0) or 0.0)
        oth_oi_c = float(getattr(oth, "oi_usd", 0.0) or 0.0)
        pos_ois = [x for x in (hl_oi_c, oth_oi_c) if x > 0.0]
        if pos_ois:
            oi_cap_usd = round(min(pos_ois) * float(cfg.max_leg_oi_share), 2)
            if oi_cap_usd < min(cfg.min_adaptive_clip_usd, 500.0):
                gated_stats["skipped_oi"] += 1
                record_gate_rejection(
                    state,
                    ts_ms=ts_ms,
                    symbol=coin,
                    venue=other_dex,
                    apr_pct=spread_apr,
                    reason="min_oi_leg_cap",
                    detail=f"max_leg_oi_cap:{oi_cap_usd:.0f}<500",
                    direction=direction,
                    short_hl=short_hl,
                )
                return None
            max_entry_clip_usd = min(max_entry_clip_usd, oi_cap_usd)
    eff_clip_usd = max_entry_clip_usd
    alo_order_clip_usd = eff_clip_usd
    maker_first_leg = ""
    concave_slice_count = 1
    concave_child_clip_usd = eff_clip_usd
    concave_exec_sec = 0.0
    exec_basis, l2_slip, full_ok = cds.compute_executable_cross_dex_entry_bps(
        hb, ha, ob, oa, short_hl=short_hl, clip_usd=eff_clip_usd
    )

    single_clip_cap = (
        min(max_entry_clip_usd, cfg.child_clip_usd)
        if cfg.child_clip_usd > 0.0
        else max_entry_clip_usd
    )
    # Try full-capacity concave child slicing BEFORE adaptive downsizing so a $5k slot is
    # sliced into N child clips spaced by 2*tau_replenish instead of permanently downsized.
    concave_selected = False
    if (
        cfg.enable_concave_child_slicing
        and (
            not full_ok
            or l2_slip is None
            or exec_basis is None
            or (not math.isfinite(l2_slip))
            or (not math.isfinite(exec_basis))
            or l2_slip > cfg.max_l2_slip_bps
            or (cfg.child_clip_usd > 0.0 and eff_clip_usd > cfg.child_clip_usd + 1e-6)
        )
    ):
        hl_depth_5 = compute_top5_book_depth_usd(hb if short_hl else ha)
        oth_depth_5 = compute_top5_book_depth_usd(oa if short_hl else ob)
        min_top5 = min(hl_depth_5, oth_depth_5)
        if min_top5 > 0.0:
            min_slice_floor = (
                min(cfg.min_adaptive_clip_usd, 500.0, cfg.child_clip_usd)
                if cfg.child_clip_usd > 0.0
                else min(cfg.min_adaptive_clip_usd, 500.0)
            )
            slice_plan = plan_concave_child_slices(
                max_entry_clip_usd,
                min_top5,
                eta=cfg.concave_impact_eta,
                replenishment_half_life_sec=cfg.replenishment_half_life_sec,
                max_exec_sec=cfg.max_slice_exec_sec,
                min_slice_usd=min_slice_floor,
                max_slice_impact_bps=cfg.max_l2_slip_bps,
            )
            interval_s = max(
                1.0,
                float(slice_plan.interval_sec) or (2.0 * max(1.0, float(cfg.replenishment_half_life_sec))),
            )
            max_n_time = max(1, int(math.floor(max(0.0, float(cfg.max_slice_exec_sec)) / interval_s)) + 1)
            max_n_size = max(
                1,
                int(math.floor(max_entry_clip_usd / max(1.0, min_slice_floor))),
            )
            cap_n = min(8, max_n_time, max_n_size)
            eta_c = max(0.35, min(0.85, float(cfg.concave_impact_eta)))
            if (
                slice_plan.feasible
                and slice_plan.total_exec_sec <= cfg.max_slice_exec_sec + 1e-6
            ):
                start_n = max(2, int(slice_plan.num_slices))
                if cfg.child_clip_usd > 0.0 and max_entry_clip_usd > cfg.child_clip_usd + 1e-6:
                    start_n = max(start_n, int(math.ceil(max_entry_clip_usd / cfg.child_clip_usd)))
                for cand_n in range(start_n, cap_n + 1):
                    cand_child_clip = round(max_entry_clip_usd / cand_n, 2)
                    cand_exec_sec = round((cand_n - 1) * interval_s, 1)
                    if cand_exec_sec > cfg.max_slice_exec_sec + 1e-6:
                        break
                    cand_concave_bps = round(15.0 * ((cand_child_clip / min_top5) ** eta_c), 4)
                    if cand_concave_bps > cfg.max_l2_slip_bps:
                        continue
                    s_exec, s_slip, s_ok = cds.compute_executable_cross_dex_entry_bps(
                        hb, ha, ob, oa, short_hl=short_hl, clip_usd=cand_child_clip
                    )
                    if (
                        s_ok
                        and s_slip is not None
                        and s_exec is not None
                        and math.isfinite(s_slip)
                        and math.isfinite(s_exec)
                        and s_slip <= cfg.max_l2_slip_bps
                    ):
                        eff_clip_usd = round(slice_plan.target_notional_usd, 2)
                        alo_order_clip_usd = round(cand_child_clip, 2)
                        exec_basis = s_exec
                        l2_slip = round(max(float(s_slip), float(cand_concave_bps)), 4)
                        full_ok = True
                        concave_slice_count = cand_n
                        concave_child_clip_usd = round(cand_child_clip, 2)
                        concave_exec_sec = cand_exec_sec
                        concave_selected = True
                        break
            # If full parent notional requires > cap_n child slices within max_slice_exec_sec,
            # scale parent down to the largest feasible capped schedule (cap_n * child_clip_usd)
            # rather than ever leaking an uncapped parent order > child_clip_usd.
            if (
                not concave_selected
                and cfg.child_clip_usd > 0.0
                and cap_n >= 2
                and (cap_n * cfg.child_clip_usd) < max_entry_clip_usd
            ):
                capped_child = round(float(cfg.child_clip_usd), 2)
                capped_parent = round(min(max_entry_clip_usd, cap_n * capped_child), 2)
                capped_exec_sec = round((cap_n - 1) * interval_s, 1)
                capped_concave_bps = round(15.0 * ((capped_child / min_top5) ** eta_c), 4)
                if (
                    capped_exec_sec <= cfg.max_slice_exec_sec + 1e-6
                    and capped_concave_bps <= cfg.max_l2_slip_bps
                ):
                    s_exec, s_slip, s_ok = cds.compute_executable_cross_dex_entry_bps(
                        hb, ha, ob, oa, short_hl=short_hl, clip_usd=capped_child
                    )
                    if (
                        s_ok
                        and s_slip is not None
                        and s_exec is not None
                        and math.isfinite(s_slip)
                        and math.isfinite(s_exec)
                        and s_slip <= cfg.max_l2_slip_bps
                    ):
                        eff_clip_usd = capped_parent
                        alo_order_clip_usd = capped_child
                        exec_basis = s_exec
                        l2_slip = round(max(float(s_slip), float(capped_concave_bps)), 4)
                        full_ok = True
                        concave_slice_count = cap_n
                        concave_child_clip_usd = capped_child
                        concave_exec_sec = capped_exec_sec
                        concave_selected = True

    # Hard invariant: when child_clip_usd > 0 and no multi-slice schedule was selected,
    # downsize strictly to single_clip_cap and re-verify L2 (never keep an uncapped parent order).
    if cfg.child_clip_usd > 0.0 and not concave_selected and alo_order_clip_usd > single_clip_cap + 1e-6:
        eff_clip_usd = single_clip_cap
        alo_order_clip_usd = single_clip_cap
        concave_child_clip_usd = single_clip_cap
        concave_slice_count = 1
        concave_exec_sec = 0.0
        exec_basis, l2_slip, full_ok = cds.compute_executable_cross_dex_entry_bps(
            hb, ha, ob, oa, short_hl=short_hl, clip_usd=eff_clip_usd
        )

    if (
        not full_ok
        or l2_slip is None
        or exec_basis is None
        or (not math.isfinite(l2_slip))
        or (not math.isfinite(exec_basis))
        or l2_slip > cfg.max_l2_slip_bps
    ) and cfg.enable_adaptive_clip_sizing:
        seen_clips: set[float] = set()
        adaptive_min_clip = min(cfg.min_adaptive_clip_usd, single_clip_cap)
        adaptive_cands = [
            max(adaptive_min_clip, round(single_clip_cap * sc, 2))
            for sc in (1.0, 0.75, 0.50, 0.35, 0.25)
        ] + [2_500.0, 2_000.0, 1_500.0]
        for cand_clip in adaptive_cands:
            cand_clip = max(adaptive_min_clip, min(single_clip_cap, cand_clip))
            if cand_clip > single_clip_cap or cand_clip in seen_clips:
                continue
            seen_clips.add(cand_clip)
            c_exec, c_slip, c_ok = cds.compute_executable_cross_dex_entry_bps(
                hb, ha, ob, oa, short_hl=short_hl, clip_usd=cand_clip
            )
            if (
                c_ok
                and c_slip is not None
                and c_exec is not None
                and math.isfinite(c_slip)
                and math.isfinite(c_exec)
                and c_slip <= cfg.max_l2_slip_bps
            ):
                eff_clip_usd = cand_clip
                alo_order_clip_usd = cand_clip
                concave_child_clip_usd = cand_clip
                concave_slice_count = 1
                concave_exec_sec = 0.0
                exec_basis, l2_slip, full_ok = c_exec, c_slip, c_ok
                break
    use_alo_entry = cfg.use_alo_maker_active
    other_alo_allowed = bool(cfg.use_other_maker_alo and _other_supports_maker_alo(other_dex))
    oth_fee = cfg.other_fee_bps(other_dex, is_maker=False)
    oth_maker_fee = cfg.other_fee_bps(other_dex, is_maker=True)
    lvr_v = max(0.0, float(cfg.maker_subslot_lvr_bps))
    dual_l2_failed = (
        not full_ok
        or l2_slip is None
        or exec_basis is None
        or (not math.isfinite(l2_slip))
        or (not math.isfinite(exec_basis))
        or l2_slip > cfg.max_l2_slip_bps
    )
    if (
        cfg.enable_maker_first_legging
        and hb
        and ha
        and ob
        and oa
        and (dual_l2_failed or not (use_alo_entry and other_alo_allowed))
    ):
        def _safe_bbo_xd(bids_l: Any, asks_l: Any) -> tuple[float, float] | None:
            if not isinstance(bids_l, (list, tuple)) or not isinstance(asks_l, (list, tuple)) or not bids_l or not asks_l:
                return None
            b0, a0 = bids_l[0], asks_l[0]
            if not isinstance(b0, (list, tuple)) or not isinstance(a0, (list, tuple)) or len(b0) < 2 or len(a0) < 2:
                return None
            bp_v, ap_v = opt_finite_float(b0[0]), opt_finite_float(a0[0])
            if bp_v is None or ap_v is None or bp_v <= 0.0 or ap_v <= 0.0 or bp_v > ap_v:
                return None
            return bp_v, ap_v

        hl_bbo_xd = _safe_bbo_xd(hb, ha)
        oth_bbo_xd = _safe_bbo_xd(ob, oa)
        if hl_bbo_xd is not None and oth_bbo_xd is not None:
            hl_mid = 0.5 * (hl_bbo_xd[0] + hl_bbo_xd[1])
            oth_mid = 0.5 * (oth_bbo_xd[0] + oth_bbo_xd[1])
            mf_clips = [min(eff_clip_usd, single_clip_cap)]
            if cfg.enable_adaptive_clip_sizing:
                mf_min = min(cfg.min_adaptive_clip_usd, single_clip_cap)
                for sc in (0.75, 0.50, 0.35, 0.25):
                    c_cl = max(mf_min, round(single_clip_cap * sc, 2))
                    if c_cl <= single_clip_cap and c_cl not in mf_clips:
                        mf_clips.append(c_cl)
            for mf_clip in mf_clips:
                best_mf: tuple[float, float, float, str] | None = None  # (total_one_way_cost, slip, basis, maker_leg)
                # Option A: Passive Maker ALO first leg on Lighter/Extended (+ LVR) + immediate HL TAKER market hedge.
                # On Lighter Standard, passive-first maker also avoids the 300ms taker last-look latency window.
                if hl_mid > 0.0 and _other_supports_maker_alo(other_dex):
                    if short_hl:
                        hl_exec, hl_filled = cds.compute_book_vwap(hb, mf_clip)
                        oth_passive = oth_bbo_xd[0]
                        if hl_exec is not None and hl_filled >= mf_clip * 0.98 and oth_passive > 0.0:
                            m_slip = max(0.0, (hl_mid - hl_exec) / hl_mid * 1e4)
                            if m_slip + lvr_v <= cfg.max_l2_slip_bps:
                                tot_cost_a = oth_maker_fee + lvr_v + cfg.hl_fee_bps + m_slip
                                best_mf = (tot_cost_a, round(m_slip, 4), round((hl_exec - oth_passive) / oth_passive * 1e4, 4), other_dex)
                    else:
                        hl_exec, hl_filled = cds.compute_book_vwap(ha, mf_clip)
                        oth_passive = oth_bbo_xd[1]
                        if hl_exec is not None and hl_filled >= mf_clip * 0.98 and oth_passive > 0.0:
                            m_slip = max(0.0, (hl_exec - hl_mid) / hl_mid * 1e4)
                            if m_slip + lvr_v <= cfg.max_l2_slip_bps:
                                tot_cost_a = oth_maker_fee + lvr_v + cfg.hl_fee_bps + m_slip
                                best_mf = (tot_cost_a, round(m_slip, 4), round((oth_passive - hl_exec) / hl_exec * 1e4, 4), other_dex)
                # Option B: Passive Maker ALO first leg on Hyperliquid (+ LVR) + immediate Lighter/Extended market hedge
                if oth_mid > 0.0 and cfg.use_alo_maker_active:
                    lighter_taker_pen = 1.5 if other_dex == "lighter" else 0.0
                    if short_hl:
                        oth_exec, oth_filled = cds.compute_book_vwap(oa, mf_clip)
                        hl_passive = hl_bbo_xd[1]
                        if oth_exec is not None and oth_filled >= mf_clip * 0.98 and hl_passive > 0.0:
                            m_slip = max(0.0, (oth_exec - oth_mid) / oth_mid * 1e4)
                            if m_slip + lvr_v <= cfg.max_l2_slip_bps:
                                tot_cost_b = cfg.hl_maker_fee_bps + lvr_v + oth_fee + m_slip + lighter_taker_pen
                                cand_b = (tot_cost_b, round(m_slip, 4), round((hl_passive - oth_exec) / oth_exec * 1e4, 4), "hyperliquid")
                                if best_mf is None or cand_b[0] < best_mf[0]:
                                    best_mf = cand_b
                    else:
                        oth_exec, oth_filled = cds.compute_book_vwap(ob, mf_clip)
                        hl_passive = hl_bbo_xd[0]
                        if oth_exec is not None and oth_filled >= mf_clip * 0.98 and hl_passive > 0.0:
                            m_slip = max(0.0, (oth_mid - oth_exec) / oth_mid * 1e4)
                            if m_slip + lvr_v <= cfg.max_l2_slip_bps:
                                tot_cost_b = cfg.hl_maker_fee_bps + lvr_v + oth_fee + m_slip + lighter_taker_pen
                                cand_b = (tot_cost_b, round(m_slip, 4), round((oth_exec - hl_passive) / hl_passive * 1e4, 4), "hyperliquid")
                                if best_mf is None or cand_b[0] < best_mf[0]:
                                    best_mf = cand_b
                if best_mf is not None:
                    eff_clip_usd = mf_clip
                    alo_order_clip_usd = mf_clip
                    concave_child_clip_usd = mf_clip
                    concave_slice_count = 1
                    concave_exec_sec = 0.0
                    _, l2_slip, exec_basis, maker_first_leg = best_mf
                    full_ok = True
                    break

    eff_l2_slip_cap = cfg.max_l2_slip_bps
    if (
        cfg.enable_dynamic_slip_payback_gate
        and (
            not full_ok
            or l2_slip is None
            or exec_basis is None
            or (not math.isfinite(l2_slip))
            or (not math.isfinite(exec_basis))
            or l2_slip > cfg.max_l2_slip_bps
        )
    ):
        disc_dyn = max(0.0, min(0.9, float(cfg.funding_mean_reversion_discount)))
        ref_apr_dyn = min(spread_apr, ewma_apr) if cfg.use_ewma_entry_gate else spread_apr
        hourly_bps_dyn = max(0.0, ref_apr_dyn * (1.0 - disc_dyn)) / (cds.HOURS_PER_YEAR * 100.0) * 1e4
        clip_scales = (1.0, 0.75, 0.50, 0.35, 0.25) if cfg.enable_adaptive_clip_sizing else (1.0,)
        if hourly_bps_dyn > 1e-9:
            oth_eff_dyn = oth_maker_fee if (use_alo_entry and other_alo_allowed) else oth_fee
            one_way_dyn = cfg.eff_hl_fee_bps + oth_eff_dyn
            for sc in clip_scales:
                dyn_min = min(cfg.min_adaptive_clip_usd, single_clip_cap)
                cand_clip = (
                    single_clip_cap
                    if sc >= 1.0
                    else max(dyn_min, round(single_clip_cap * sc, 2))
                )
                if cand_clip > single_clip_cap:
                    continue
                c_exec, c_slip, c_ok = cds.compute_executable_cross_dex_entry_bps(
                    hb, ha, ob, oa, short_hl=short_hl, clip_usd=cand_clip
                )
                if (
                    not c_ok
                    or c_slip is None
                    or c_exec is None
                    or (not math.isfinite(c_slip))
                    or (not math.isfinite(c_exec))
                    or c_slip > cfg.max_dynamic_l2_slip_bps
                ):
                    continue
                if use_alo_entry and other_alo_allowed:
                    eff_slip_dyn = 0.0
                elif use_alo_entry and not _other_supports_maker_alo(other_dex):
                    rfq_dyn = _compute_one_leg_slip_bps(
                        ob, oa, is_sell=(not short_hl), clip_usd=cand_clip
                    )
                    eff_slip_dyn = rfq_dyn if rfq_dyn is not None else float(c_slip)
                elif use_alo_entry:
                    eff_slip_dyn = 0.5 * float(c_slip)
                else:
                    eff_slip_dyn = float(c_slip)
                adv_basis_dyn = min(0.0, float(mark_basis_dir))
                rt_bps_dyn = max(
                    1.0,
                    2.0 * one_way_dyn + cfg.bridge_drag_bps + 2.0 * eff_slip_dyn - max(-50.0, adv_basis_dyn),
                )
                pb_h_dyn = rt_bps_dyn / hourly_bps_dyn
                if pb_h_dyn <= cfg.max_dynamic_slip_payback_hours:
                    eff_clip_usd = cand_clip
                    alo_order_clip_usd = cand_clip
                    concave_child_clip_usd = cand_clip
                    concave_slice_count = 1
                    concave_exec_sec = 0.0
                    exec_basis, l2_slip, full_ok = c_exec, c_slip, c_ok
                    eff_l2_slip_cap = max(cfg.max_l2_slip_bps, float(c_slip))
                    break

    return EntrySizing(
        raw_hl_book=raw_hl_book,
        raw_oth_book=raw_oth_book,
        hb=hb,
        ha=ha,
        ob=ob,
        oa=oa,
        eff_clip_usd=eff_clip_usd,
        alo_order_clip_usd=alo_order_clip_usd,
        maker_first_leg=maker_first_leg,
        concave_slice_count=concave_slice_count,
        concave_child_clip_usd=concave_child_clip_usd,
        concave_exec_sec=concave_exec_sec,
        exec_basis=exec_basis,
        l2_slip=l2_slip,
        full_ok=full_ok,
        use_alo_entry=use_alo_entry,
        other_alo_allowed=other_alo_allowed,
        oth_fee=oth_fee,
        oth_maker_fee=oth_maker_fee,
        lvr_v=lvr_v,
        eff_l2_slip_cap=eff_l2_slip_cap,
    )
