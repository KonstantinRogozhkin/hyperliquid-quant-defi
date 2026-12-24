from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from hl_quant import cross_dex_scanner as cds
from hl_quant.apps.cex_dex.context import PairMarket, PairTick
from hl_quant.apps.cex_dex.eligibility import SpreadSignal
from hl_quant.apps.cex_dex.valuation import PairBook
from hl_quant.common.num import opt_finite_float
from hl_quant.execution_stress import compute_top5_book_depth_usd, plan_concave_child_slices
from hl_quant.hl_telemetry_diagnostics import record_gate_rejection


@dataclass(slots=True)
class DepthQuote:
    ca: list[tuple[float, float]]
    cb: list[tuple[float, float]]
    concave_child_clip_usd: float
    concave_exec_sec: float
    concave_slice_count: int
    eff_cex_book_alo: object
    eff_clip_usd: float
    eff_l2_slip_cap: float
    eff_min_adaptive_clip: float
    exec_basis: float | None
    full_ok: bool
    ha: list[tuple[float, float]]
    hb: list[tuple[float, float]]
    l2_slip: float | None
    maker_first_leg: str
    need_switch: bool
    raw_hl_book: object


def size_from_books(
    *, r: dict[str, Any], tick: PairTick, market: PairMarket, book: PairBook, signal: SpreadSignal
) -> DepthQuote | None:
    need_switch = len(book.positions) >= tick.cfg.max_slots
    try:
        raw_hl_book = market.get_book("hyperliquid", signal.coin)
        raw_cex_book = market.get_book(signal.venue, r["cex_raw_symbol"], signal.coin)
    except Exception:
        return None
    hb, ha = market.split_book(raw_hl_book)
    cb, ca = market.split_book(raw_cex_book)
    cb, ca = market.normalize_book(signal.venue, cb, ca)
    eff_cex_book_alo = (cb, ca) if (cb or ca) else raw_cex_book
    max_entry_clip_usd = (
        min(tick.cfg.slot_notional_usd, tick.cfg.child_clip_usd)
        if (tick.cfg.child_clip_usd > 0.0 and not tick.cfg.enable_concave_child_slicing)
        else tick.cfg.slot_notional_usd
    )
    if signal.persistent_8h_squeeze_used:
        scaled_8h = round(max_entry_clip_usd * max(0.1, min(1.0, float(tick.cfg.persistent_8h_squeeze_slot_scale))), 2)
        max_entry_clip_usd = (
            max(tick.cfg.min_adaptive_clip_usd, scaled_8h)
            if max_entry_clip_usd >= tick.cfg.min_adaptive_clip_usd
            else scaled_8h
        )
    if signal.calendar_squeeze_used and tick.cfg.squeeze_mismatch_clip_usd > 0.0:
        max_entry_clip_usd = min(max_entry_clip_usd, float(tick.cfg.squeeze_mismatch_clip_usd))
    if signal.soft_persistence_starter_used:
        starter_notional = round(tick.cfg.slot_notional_usd * signal.cand_soft_persist_scale, 2)
        max_entry_clip_usd = min(max_entry_clip_usd, starter_notional)
    eff_min_adaptive_clip = (
        min(tick.cfg.min_adaptive_clip_usd, max_entry_clip_usd)
        if signal.soft_persistence_starter_used
        else tick.cfg.min_adaptive_clip_usd
    )
    # Enforce per-leg OI sizing cap across ALL execution paths (normal L2, concave, adaptive, maker-first, dual-maker, dynamic).
    if tick.cfg.max_leg_oi_share > 0.0:
        oi_caps = [
            x * float(tick.cfg.max_leg_oi_share)
            for x in (signal.hl_oi_usd, signal.oth_oi_usd)
            if math.isfinite(x) and x > 0.0
        ]
        if oi_caps:
            oi_cap_usd = round(min(oi_caps), 2)
            min_oi_clip = min(eff_min_adaptive_clip, max_entry_clip_usd)
            if oi_cap_usd < min_oi_clip or oi_cap_usd <= 0.0:
                record_gate_rejection(
                    tick.state,
                    ts_ms=tick.ts_ms,
                    symbol=signal.coin,
                    venue=signal.venue,
                    apr_pct=signal.apr_cand,
                    reason="l2_gate",
                    detail=f"oi_cap=${oi_cap_usd:.0f}<min=${min_oi_clip:.0f}",
                    direction=signal.cand_dir,
                    short_hl=signal.cand_short_hl,
                    failed_gates=["l2_gate"],
                )
                return None
            max_entry_clip_usd = min(max_entry_clip_usd, oi_cap_usd)
    eff_clip_usd = max_entry_clip_usd
    concave_slice_count = 1
    concave_child_clip_usd = (
        min(eff_clip_usd, tick.cfg.child_clip_usd)
        if (tick.cfg.enable_concave_child_slicing and tick.cfg.child_clip_usd > 0.0)
        else eff_clip_usd
    )
    if tick.cfg.enable_concave_child_slicing and concave_child_clip_usd > 0.0 and eff_clip_usd > concave_child_clip_usd:
        concave_slice_count = max(1, int(math.ceil(eff_clip_usd / concave_child_clip_usd)))
    concave_exec_sec = 0.0
    maker_first_leg = ""
    exec_basis, l2_slip, full_ok = cds.compute_executable_cross_dex_entry_bps(
        hb, ha, cb, ca, short_hl=bool(r["short_hl"]), clip_usd=eff_clip_usd
    )

    # Concave-impact child slicing runs BEFORE adaptive downsizing so full slot_notional_usd
    # (e.g. $8k split into 4 x $2k child clips) can deploy on medium-depth books instead of
    # being prematurely shrunk down to a single $2k clip.
    if tick.cfg.enable_concave_child_slicing and (
        l2_slip is None
        or exec_basis is None
        or (not full_ok)
        or (not math.isfinite(l2_slip))
        or (not math.isfinite(exec_basis))
        or l2_slip > tick.cfg.max_l2_slip_bps
    ):
        hl_d5 = compute_top5_book_depth_usd(hb if bool(r["short_hl"]) else ha)
        cex_d5 = compute_top5_book_depth_usd(ca if bool(r["short_hl"]) else cb)
        min_d5 = min(hl_d5, cex_d5)
        if min_d5 > 0.0:
            sl_plan = plan_concave_child_slices(
                max_entry_clip_usd,
                min_d5,
                eta=tick.cfg.concave_impact_eta,
                replenishment_half_life_sec=tick.cfg.replenishment_half_life_sec,
                max_exec_sec=tick.cfg.max_slice_exec_sec,
                min_slice_usd=min(tick.cfg.min_adaptive_clip_usd, 500.0),
                max_slice_impact_bps=tick.cfg.max_l2_slip_bps,
            )
            if (
                sl_plan.feasible
                and (
                    sl_plan.num_slices > 1
                    or (tick.cfg.child_clip_usd > 0.0 and tick.cfg.child_clip_usd < max_entry_clip_usd)
                )
                and sl_plan.total_exec_sec <= tick.cfg.max_slice_exec_sec + 1e-6
            ):
                planned_child = (
                    min(float(sl_plan.child_clip_usd), float(tick.cfg.child_clip_usd))
                    if tick.cfg.child_clip_usd > 0.0
                    else float(sl_plan.child_clip_usd)
                )
                planned_n = max(int(sl_plan.num_slices), int(math.ceil(max_entry_clip_usd / max(planned_child, 1.0))))
                interval_s_eff = (
                    float(sl_plan.interval_sec)
                    if float(sl_plan.interval_sec) > 0.0
                    else max(1.0, 2.0 * float(tick.cfg.replenishment_half_life_sec))
                )
                max_n_fit = max(1, int(math.floor(float(tick.cfg.max_slice_exec_sec) / interval_s_eff)) + 1)
                if planned_n > max_n_fit:
                    planned_n = max_n_fit
                    planned_target = round(min(max_entry_clip_usd, planned_child * planned_n), 2)
                else:
                    planned_target = round(max_entry_clip_usd, 2)
                planned_exec_s = round((planned_n - 1) * interval_s_eff, 1)
                sc_exec, sc_slip, sc_ok = cds.compute_executable_cross_dex_entry_bps(
                    hb, ha, cb, ca, short_hl=bool(r["short_hl"]), clip_usd=planned_child
                )
                if (
                    sc_ok
                    and sc_slip is not None
                    and sc_exec is not None
                    and math.isfinite(sc_slip)
                    and math.isfinite(sc_exec)
                    and sc_slip <= tick.cfg.max_l2_slip_bps
                    and planned_target >= eff_min_adaptive_clip
                ):
                    eff_clip_usd = planned_target
                    exec_basis = sc_exec
                    l2_slip = round(max(float(sc_slip), float(sl_plan.concave_impact_bps)), 4)
                    full_ok = True
                    concave_slice_count = int(planned_n)
                    concave_child_clip_usd = round(planned_child, 2)
                    concave_exec_sec = planned_exec_s

    if (
        l2_slip is None
        or exec_basis is None
        or (not full_ok)
        or (not math.isfinite(l2_slip))
        or (not math.isfinite(exec_basis))
        or l2_slip > tick.cfg.max_l2_slip_bps
    ) and tick.cfg.enable_adaptive_clip_sizing:
        seen_clips: set[float] = set()
        adaptive_cands = [
            max(eff_min_adaptive_clip, round(max_entry_clip_usd * scale, 2)) for scale in (0.75, 0.50, 0.35, 0.25)
        ] + [2_500.0, 2_000.0, 1_500.0]
        for cand_clip in adaptive_cands:
            cand_clip = max(eff_min_adaptive_clip, min(max_entry_clip_usd, cand_clip))
            if cand_clip > max_entry_clip_usd or cand_clip in seen_clips:
                continue
            seen_clips.add(cand_clip)
            cand_exec, cand_slip, cand_ok = cds.compute_executable_cross_dex_entry_bps(
                hb, ha, cb, ca, short_hl=bool(r["short_hl"]), clip_usd=cand_clip
            )
            if (
                cand_ok
                and cand_slip is not None
                and cand_exec is not None
                and math.isfinite(cand_slip)
                and math.isfinite(cand_exec)
                and cand_slip <= tick.cfg.max_l2_slip_bps
            ):
                eff_clip_usd = cand_clip
                concave_slice_count = 1
                concave_child_clip_usd = cand_clip
                exec_basis, l2_slip, full_ok = cand_exec, cand_slip, cand_ok
                break

    # Maker ALO first leg on Hyperliquid + immediate CEX market hedge at TWAP child clip:
    # Active whenever CEX is market-hedged (not cex_alo_active) OR dual-leg L2 depth check fails.
    # When HL is passive post-only ALO (0 bps taker sweep + maker_subslot_lvr_bps),
    # L2 sweep slippage & CEX taker fee apply on the market-hedged CEX leg!
    if (
        tick.cfg.enable_maker_first_legging
        and tick.cfg.hl_alo_active
        and hb
        and ha
        and cb
        and ca
        and (
            (not tick.cfg.cex_alo_active)
            or l2_slip is None
            or exec_basis is None
            or (not full_ok)
            or (not math.isfinite(l2_slip))
            or (not math.isfinite(exec_basis))
            or l2_slip > tick.cfg.max_l2_slip_bps
        )
    ):

        def _safe_bbo_cx(bids_l: Any, asks_l: Any) -> tuple[float, float] | None:
            if (
                not isinstance(bids_l, (list, tuple))
                or not isinstance(asks_l, (list, tuple))
                or not bids_l
                or not asks_l
            ):
                return None
            b0, a0 = bids_l[0], asks_l[0]
            if not isinstance(b0, (list, tuple)) or not isinstance(a0, (list, tuple)) or len(b0) < 2 or len(a0) < 2:
                return None
            bp_v, ap_v = opt_finite_float(b0[0]), opt_finite_float(a0[0])
            if bp_v is None or ap_v is None or bp_v <= 0.0 or ap_v <= 0.0 or bp_v > ap_v:
                return None
            return bp_v, ap_v

        hl_bbo = _safe_bbo_cx(hb, ha)
        cex_bbo = _safe_bbo_cx(cb, ca)
        cex_mid = 0.5 * (cex_bbo[0] + cex_bbo[1]) if cex_bbo is not None else 0.0
        hl_passive = (hl_bbo[1] if bool(r["short_hl"]) else hl_bbo[0]) if hl_bbo is not None else 0.0
        if cex_mid > 0.0 and hl_passive > 0.0:
            mf_clips = [eff_clip_usd]
            if tick.cfg.enable_adaptive_clip_sizing:
                for sc in (0.75, 0.50, 0.35, 0.25):
                    c_cl = max(eff_min_adaptive_clip, round(max_entry_clip_usd * sc, 2))
                    if c_cl <= max_entry_clip_usd and c_cl not in mf_clips:
                        mf_clips.append(c_cl)
            for mf_clip in mf_clips:
                if bool(r["short_hl"]):
                    cex_exec, cex_filled = cds.compute_book_vwap(ca, mf_clip)
                    if cex_exec is not None and cex_filled >= mf_clip * 0.98:
                        cex_slip = max(0.0, (cex_exec - cex_mid) / cex_mid * 1e4)
                        if cex_slip + max(0.0, float(tick.cfg.maker_subslot_lvr_bps)) <= tick.cfg.max_l2_slip_bps:
                            # Scale maker-first child clips up to maker_first_max_slices (bounded by OI-capped max_entry_clip_usd)
                            cap_total_mf = max_entry_clip_usd
                            n_mf = max(
                                1,
                                min(
                                    int(tick.cfg.maker_first_max_slices),
                                    int(math.floor(cap_total_mf / max(mf_clip, 1.0))),
                                ),
                            )
                            eff_clip_usd = round(min(cap_total_mf, mf_clip * n_mf), 2)
                            concave_slice_count = n_mf
                            concave_child_clip_usd = mf_clip
                            exec_basis = round((hl_passive - cex_exec) / cex_exec * 1e4, 4)
                            l2_slip = round(cex_slip, 4)
                            full_ok = True
                            maker_first_leg = "hyperliquid"
                            break
                else:
                    cex_exec, cex_filled = cds.compute_book_vwap(cb, mf_clip)
                    if cex_exec is not None and cex_filled >= mf_clip * 0.98:
                        cex_slip = max(0.0, (cex_mid - cex_exec) / cex_mid * 1e4)
                        if cex_slip + max(0.0, float(tick.cfg.maker_subslot_lvr_bps)) <= tick.cfg.max_l2_slip_bps:
                            cap_total_mf = max_entry_clip_usd
                            n_mf = max(
                                1,
                                min(
                                    int(tick.cfg.maker_first_max_slices),
                                    int(math.floor(cap_total_mf / max(mf_clip, 1.0))),
                                ),
                            )
                            eff_clip_usd = round(min(cap_total_mf, mf_clip * n_mf), 2)
                            concave_slice_count = n_mf
                            concave_child_clip_usd = mf_clip
                            exec_basis = round((cex_exec - hl_passive) / hl_passive * 1e4, 4)
                            l2_slip = round(cex_slip, 4)
                            full_ok = True
                            maker_first_leg = "hyperliquid"
                            break

    # Initialize effective slippage cap BEFORE the Dual-Maker ALO gate so passing it retains the relaxed cap.
    eff_l2_slip_cap = tick.cfg.max_l2_slip_bps

    # Separate Dual-Maker ALO L2 gate (decoupled from 4 bps taker sweep cap):
    # When both legs execute passively via ALO, verify ToB spread <= 12 bps and 25 bps depth >= 3x child clip.
    if (
        tick.cfg.hl_alo_active
        and tick.cfg.cex_alo_active
        and hb
        and ha
        and cb
        and ca
        and (
            l2_slip is None
            or exec_basis is None
            or (not full_ok)
            or (not math.isfinite(l2_slip))
            or (not math.isfinite(exec_basis))
            or l2_slip > tick.cfg.max_l2_slip_bps
        )
    ):

        def _alo_book_metrics(bids_l: Any, asks_l: Any) -> tuple[float, float, float, float] | None:
            if not bids_l or not asks_l:
                return None
            bp0, ap0 = opt_finite_float(bids_l[0][0]), opt_finite_float(asks_l[0][0])
            if bp0 is None or ap0 is None or bp0 <= 0.0 or ap0 <= 0.0 or bp0 > ap0:
                return None
            mid0 = 0.5 * (bp0 + ap0)
            tob0 = (ap0 - bp0) / mid0 * 1e4
            d25_b = sum(
                float(lv[0]) * float(lv[1])
                for lv in bids_l
                if len(lv) >= 2 and float(lv[0]) >= mid0 * (1.0 - 0.0025) and float(lv[1]) > 0.0
            )
            d25_a = sum(
                float(lv[0]) * float(lv[1])
                for lv in asks_l
                if len(lv) >= 2 and float(lv[0]) <= mid0 * (1.0 + 0.0025) and float(lv[1]) > 0.0
            )
            return bp0, ap0, tob0, min(d25_b, d25_a)

        hm_alo = _alo_book_metrics(hb, ha)
        cm_alo = _alo_book_metrics(cb, ca)
        child_ref_alo = concave_child_clip_usd if concave_child_clip_usd > 0.0 else min(eff_clip_usd, 2_000.0)
        if (
            hm_alo is not None
            and cm_alo is not None
            and hm_alo[2] <= float(tick.cfg.maker_alo_max_tob_spread_bps)
            and cm_alo[2] <= float(tick.cfg.maker_alo_max_tob_spread_bps)
            and min(hm_alo[3], cm_alo[3]) >= float(tick.cfg.maker_alo_min_depth_25bps_mult) * child_ref_alo
        ):
            hl_px_alo = hm_alo[1] if bool(r["short_hl"]) else hm_alo[0]
            cex_px_alo = cm_alo[0] if bool(r["short_hl"]) else cm_alo[1]
            exec_basis = round(
                ((hl_px_alo - cex_px_alo) / cex_px_alo * 1e4)
                if bool(r["short_hl"])
                else ((cex_px_alo - hl_px_alo) / hl_px_alo * 1e4),
                4,
            )
            l2_slip = round(0.25 * (hm_alo[2] + cm_alo[2]), 4)
            full_ok = True
            eff_l2_slip_cap = max(tick.cfg.max_l2_slip_bps, l2_slip)

    if tick.cfg.enable_dynamic_slip_payback_gate and (
        l2_slip is None
        or exec_basis is None
        or (not full_ok)
        or (not math.isfinite(l2_slip))
        or (not math.isfinite(exec_basis))
        or l2_slip > eff_l2_slip_cap
    ):
        disc_dyn = max(0.0, min(0.9, float(tick.cfg.funding_mean_reversion_discount)))
        ref_apr_dyn = min(signal.apr_cand, signal.ewma_apr) if tick.cfg.use_ewma_entry_gate else signal.apr_cand
        hourly_bps_dyn = max(0.0, ref_apr_dyn * (1.0 - disc_dyn)) / (cds.HOURS_PER_YEAR * 100.0) * 1e4
        clip_scales = (1.0, 0.75, 0.50, 0.35, 0.25) if tick.cfg.enable_adaptive_clip_sizing else (1.0,)
        if hourly_bps_dyn > 1e-9:
            for scale in clip_scales:
                cand_clip = (
                    max_entry_clip_usd
                    if scale >= 1.0
                    else max(eff_min_adaptive_clip, round(max_entry_clip_usd * scale, 2))
                )
                if cand_clip > max_entry_clip_usd:
                    continue
                cand_exec, cand_slip, cand_ok = cds.compute_executable_cross_dex_entry_bps(
                    hb, ha, cb, ca, short_hl=bool(r["short_hl"]), clip_usd=cand_clip
                )
                if (
                    not cand_ok
                    or cand_slip is None
                    or cand_exec is None
                    or not math.isfinite(cand_slip)
                    or not math.isfinite(cand_exec)
                    or cand_slip > tick.cfg.max_dynamic_l2_slip_bps
                ):
                    continue
                eff_slip_dyn = (
                    (
                        max(float(tick.cfg.min_dual_alo_legging_slip_bps), 0.35 * float(cand_slip))
                        if tick.cfg.enable_realistic_alo_execution
                        else 0.0
                    )
                    if (tick.cfg.hl_alo_active and tick.cfg.cex_alo_active)
                    else (0.5 * float(cand_slip) if tick.cfg.use_alo_maker_active else float(cand_slip))
                )
                # Note: cand_exec already subtracts entry cand_slip from book_mid_basis; use pre_mark_basis
                # here so entry L2 slippage is not double-counted in dynamic round-trip payback!
                adv_basis_dyn = min(0.0, float(signal.pre_mark_basis))
                rt_bps_dyn = max(
                    1.0,
                    2.0 * tick.cfg.one_way_total_bps_for(signal.venue) + 2.0 * eff_slip_dyn - max(-50.0, adv_basis_dyn),
                )
                pb_h_dyn = rt_bps_dyn / hourly_bps_dyn
                eff_dyn_pb_cap = (
                    tick.cfg.max_high_slip_payback_hours
                    if cand_slip > 16.0
                    else tick.cfg.max_dynamic_slip_payback_hours
                )
                if pb_h_dyn <= eff_dyn_pb_cap:
                    eff_clip_usd = cand_clip
                    concave_slice_count = 1
                    concave_child_clip_usd = cand_clip
                    concave_exec_sec = 0.0
                    exec_basis, l2_slip, full_ok = cand_exec, cand_slip, cand_ok
                    eff_l2_slip_cap = max(tick.cfg.max_l2_slip_bps, float(cand_slip))
                    break

    return DepthQuote(
        ca=ca,
        cb=cb,
        concave_child_clip_usd=concave_child_clip_usd,
        concave_exec_sec=concave_exec_sec,
        concave_slice_count=concave_slice_count,
        eff_cex_book_alo=eff_cex_book_alo,
        eff_clip_usd=eff_clip_usd,
        eff_l2_slip_cap=eff_l2_slip_cap,
        eff_min_adaptive_clip=eff_min_adaptive_clip,
        exec_basis=exec_basis,
        full_ok=full_ok,
        ha=ha,
        hb=hb,
        l2_slip=l2_slip,
        maker_first_leg=maker_first_leg,
        need_switch=need_switch,
        raw_hl_book=raw_hl_book,
    )
