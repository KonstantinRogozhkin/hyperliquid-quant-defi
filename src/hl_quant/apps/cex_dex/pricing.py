from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from hl_quant import cross_dex_scanner as cds
from hl_quant.apps.cex_dex.context import EntryBudget, PairMarket, PairTick
from hl_quant.apps.cex_dex.depth import DepthQuote
from hl_quant.apps.cex_dex.eligibility import SpreadSignal
from hl_quant.apps.cex_dex.valuation import PairBook
from hl_quant.common.num import as_float
from hl_quant.hl_telemetry_diagnostics import record_gate_rejection
from hl_quant.persistence_clock import streak_count


@dataclass(slots=True)
class PairQuote:
    cand_streak_confirmed: bool
    cur_streak_cand: int
    entry_alo_fill_prob: float | None
    entry_alo_post_only_safe: bool
    entry_cex_limit_px: float | None
    entry_hl_limit_px: float | None
    entry_tif: str
    exec_slip_bps: float
    extra_bm_div_cost_bps: float
    leg_margin: float
    mark_basis: float
    pair_margin: float
    cur_eq_live: float


def quote_entry(
    *,
    r: dict[str, Any],
    tick: PairTick,
    market: PairMarket,
    book: PairBook,
    budget: EntryBudget,
    signal: SpreadSignal,
    depth: DepthQuote,
) -> PairQuote | None:
    use_alo_entry = tick.cfg.use_alo_maker_active
    hl_q_alo_pre: Any = None
    cex_q_alo_pre: Any = None
    if use_alo_entry and (
        (not depth.full_ok)
        or depth.l2_slip is None
        or depth.exec_basis is None
        or (not math.isfinite(depth.l2_slip))
        or (not math.isfinite(depth.exec_basis))
    ):
        if tick.cfg.hl_alo_active:
            alo_clip_usd = (
                min(depth.eff_clip_usd, tick.cfg.child_clip_usd)
                if tick.cfg.child_clip_usd > 0.0
                else depth.eff_clip_usd
            )
            hl_q_alo_pre = market.compute_passive_execution_quote(
                signal.coin,
                "sell" if bool(r["short_hl"]) else "buy",
                l2_book=depth.raw_hl_book,
                mid_px=r["hl_mark_px"],
                notional_usd=alo_clip_usd,
                max_inventory_usd=max(alo_clip_usd, 10_000.0),
                maker_fee_bps=tick.cfg.hl_maker_fee_bps,
                urgency=tick.cfg.passive_urgency,
                horizon_sec=tick.cfg.passive_horizon_sec,
                reduce_only=False,
                now_ms=tick.ts_ms,
            )
            if (not hl_q_alo_pre.post_only_safe) or hl_q_alo_pre.halt_reason is not None:
                record_gate_rejection(
                    tick.state,
                    ts_ms=tick.ts_ms,
                    symbol=signal.coin,
                    venue=signal.venue,
                    apr_pct=signal.apr_cand,
                    reason="alo_safety",
                    detail=f"hl={hl_q_alo_pre.post_only_safe}/{hl_q_alo_pre.halt_reason}",
                    direction=signal.cand_dir,
                    short_hl=signal.cand_short_hl,
                )
                return None
        if tick.cfg.cex_alo_active and depth.maker_first_leg != "hyperliquid":
            alo_clip_usd = (
                min(depth.eff_clip_usd, tick.cfg.child_clip_usd)
                if tick.cfg.child_clip_usd > 0.0
                else depth.eff_clip_usd
            )
            cex_q_alo_pre = market.compute_passive_execution_quote(
                signal.coin,
                "buy" if bool(r["short_hl"]) else "sell",
                l2_book=depth.eff_cex_book_alo,
                mid_px=r["cex_mark_px"],
                notional_usd=alo_clip_usd,
                max_inventory_usd=max(alo_clip_usd, 10_000.0),
                maker_fee_bps=tick.cfg.cex_maker_fee_bps,
                urgency=tick.cfg.passive_urgency,
                horizon_sec=tick.cfg.passive_horizon_sec,
                reduce_only=False,
                now_ms=tick.ts_ms,
            )
            if (not cex_q_alo_pre.post_only_safe) or cex_q_alo_pre.halt_reason is not None:
                record_gate_rejection(
                    tick.state,
                    ts_ms=tick.ts_ms,
                    symbol=signal.coin,
                    venue=signal.venue,
                    apr_pct=signal.apr_cand,
                    reason="alo_safety",
                    detail=f"cex={cex_q_alo_pre.post_only_safe}/{cex_q_alo_pre.halt_reason}",
                    direction=signal.cand_dir,
                    short_hl=signal.cand_short_hl,
                )
                return None
    book_mid_basis = cds.compute_book_mid_basis_bps(
        depth.hb, depth.ha, depth.cb, depth.ca, short_hl=bool(r["short_hl"])
    )
    mark_basis = (
        (r["hl_mark_px"] - r["cex_mark_px"]) / r["cex_mark_px"] * 1e4
        if r["short_hl"]
        else (r["cex_mark_px"] - r["hl_mark_px"]) / r["hl_mark_px"] * 1e4
    )
    if (
        depth.l2_slip is None
        or depth.exec_basis is None
        or (not depth.full_ok)
        or (not math.isfinite(depth.l2_slip))
        or (not math.isfinite(depth.exec_basis))
        or depth.l2_slip > depth.eff_l2_slip_cap
    ):
        record_gate_rejection(
            tick.state,
            ts_ms=tick.ts_ms,
            symbol=signal.coin,
            venue=signal.venue,
            apr_pct=signal.apr_cand,
            reason="l2_slippage",
            detail=f"l2_slip={depth.l2_slip}",
            direction=signal.cand_dir,
            short_hl=signal.cand_short_hl,
            l2_slip_bps=depth.l2_slip if (depth.l2_slip is not None and math.isfinite(depth.l2_slip)) else None,
            exec_basis_bps=depth.exec_basis
            if (depth.exec_basis is not None and math.isfinite(depth.exec_basis))
            else None,
        )
        return None
    if depth.exec_basis < tick.cfg.max_adverse_exec_basis_bps:
        record_gate_rejection(
            tick.state,
            ts_ms=tick.ts_ms,
            symbol=signal.coin,
            venue=signal.venue,
            apr_pct=signal.apr_cand,
            reason="basis_gate",
            detail=f"exec_basis={depth.exec_basis:.2f}bps<floor={tick.cfg.max_adverse_exec_basis_bps:.2f}bps",
            direction=signal.cand_dir,
            short_hl=signal.cand_short_hl,
            l2_slip_bps=depth.l2_slip,
            exec_basis_bps=depth.exec_basis,
        )
        return None
    if signal.soft_persistence_starter_used and depth.exec_basis < float(tick.cfg.soft_persistence_min_exec_basis_bps):
        record_gate_rejection(
            tick.state,
            ts_ms=tick.ts_ms,
            symbol=signal.coin,
            venue=signal.venue,
            apr_pct=signal.apr_cand,
            reason="basis_gate",
            detail=f"soft_persistence_exec_basis={depth.exec_basis:.2f}bps<{tick.cfg.soft_persistence_min_exec_basis_bps:.2f}bps",
            direction=signal.cand_dir,
            short_hl=signal.cand_short_hl,
            l2_slip_bps=depth.l2_slip,
            exec_basis_bps=depth.exec_basis,
        )
        return None
    if depth.exec_basis < tick.cfg.min_exec_basis_bps:
        eff_one_way_fee_bps_bg = (
            (
                tick.cfg.hl_maker_fee_bps
                + max(0.0, float(tick.cfg.maker_subslot_lvr_bps))
                + tick.cfg.cex_taker_fee_bps_for(signal.venue)
                + tick.cfg.rebalance_drag_bps
            )
            if depth.maker_first_leg == "hyperliquid"
            else tick.cfg.one_way_total_bps_for(signal.venue)
        )
        rt_fee_bps_bg = 2.0 * eff_one_way_fee_bps_bg
        cur_streak_bg = streak_count(book.spread_streaks.get(signal.s_key))
        eff_max_pb_bg = (
            float(tick.cfg.max_payback_hours)
            if tick.cfg.max_payback_hours is not None
            else (
                float(tick.cfg.max_payback_hours_taker)
                if depth.maker_first_leg == "hyperliquid"
                else tick.cfg.eff_max_payback_hours
            )
        )
        if (
            tick.cfg.max_payback_hours is None
            and eff_max_pb_bg > 0.0
            and cur_streak_bg >= 2
            and (not signal.soft_persistence_starter_used)
            and float(tick.cfg.streak_relaxed_max_payback_hours) > eff_max_pb_bg
        ):
            eff_max_pb_bg = float(tick.cfg.streak_relaxed_max_payback_hours)
        basis_pb_ok = False
        total_pb_h_bg = float("inf")
        disc_bg = max(0.0, min(0.9, float(tick.cfg.funding_mean_reversion_discount)))
        eff_ewma_apr_bg = signal.ewma_apr * (1.0 - disc_bg)
        if eff_ewma_apr_bg > 0.0 and eff_max_pb_bg > 0.0:
            total_pb_h_bg = (rt_fee_bps_bg + max(0.0, -float(depth.exec_basis))) / (eff_ewma_apr_bg / 87.6)
            basis_pb_ok = total_pb_h_bg <= eff_max_pb_bg
        if not basis_pb_ok:
            record_gate_rejection(
                tick.state,
                ts_ms=tick.ts_ms,
                symbol=signal.coin,
                venue=signal.venue,
                apr_pct=signal.apr_cand,
                reason="basis_gate",
                detail=f"exec_basis={depth.exec_basis:.2f}bps,pb={total_pb_h_bg:.1f}h>{eff_max_pb_bg:.1f}h",
                direction=signal.cand_dir,
                short_hl=signal.cand_short_hl,
                l2_slip_bps=depth.l2_slip,
                exec_basis_bps=depth.exec_basis,
            )
            return None
    if signal.fast_track_ok:
        credited_ft = cds.credited_entry_basis_bps(depth.exec_basis, mark_basis)
        if credited_ft is None or credited_ft < tick.cfg.fast_track_min_basis_bps:
            record_gate_rejection(
                tick.state,
                ts_ms=tick.ts_ms,
                symbol=signal.coin,
                venue=signal.venue,
                apr_pct=signal.apr_cand,
                reason="ewma_gate",
                detail=f"fast_track_credited_basis={credited_ft}<{tick.cfg.fast_track_min_basis_bps}",
                direction=signal.cand_dir,
                short_hl=signal.cand_short_hl,
                l2_slip_bps=depth.l2_slip,
                exec_basis_bps=depth.exec_basis,
            )
            return None
    eff_max_bm_div = float(tick.cfg.max_book_mark_divergence_bps)
    if tick.cfg.enable_adaptive_book_mark_div:
        ref_apr_bm = (
            min(signal.apr_cand, signal.ewma_apr)
            if (tick.cfg.use_ewma_entry_gate and not signal.fast_track_ok)
            else signal.apr_cand
        )
        exp_24h_carry_bps = max(0.0, ref_apr_bm) / 365.0 * 100.0
        eff_max_bm_div = min(
            max(eff_max_bm_div, float(tick.cfg.max_adaptive_book_mark_div_bps)),
            max(eff_max_bm_div, 0.25 * exp_24h_carry_bps),
        )
    bm_div_bps = abs((book_mid_basis or 0.0) - mark_basis)
    if book_mid_basis is None or (not math.isfinite(book_mid_basis)) or bm_div_bps > eff_max_bm_div:
        record_gate_rejection(
            tick.state,
            ts_ms=tick.ts_ms,
            symbol=signal.coin,
            venue=signal.venue,
            apr_pct=signal.apr_cand,
            reason="book_mark_div",
            detail=f"div={bm_div_bps:.1f}bps>{eff_max_bm_div:.1f}bps",
            direction=signal.cand_dir,
            short_hl=signal.cand_short_hl,
        )
        return None
    extra_bm_div_cost_bps = (
        max(0.0, bm_div_bps - float(tick.cfg.max_book_mark_divergence_bps))
        if tick.cfg.enable_adaptive_book_mark_div
        else 0.0
    )

    leg_margin = depth.eff_clip_usd / max(tick.cfg.per_leg_leverage, 1.0)
    pair_margin = 2.0 * leg_margin
    cur_streak_cand = streak_count(book.spread_streaks.get(signal.s_key))
    cand_streak_confirmed = cur_streak_cand >= 2 and (not signal.soft_persistence_starter_used)
    if (
        (not depth.need_switch)
        and (not book.defer_soft_cex_exit)
        and tick.cfg.enable_underwater_slot_rotation
        and cand_streak_confirmed
        and (book.free_cash - pair_margin < budget.min_free_cash)
        and any(budget.is_underwater(p) for p in book.positions.values())
    ):
        depth.need_switch = True
    cur_eq_live = book.free_cash + sum(as_float(p.get("margin_locked_usd")) for p in book.positions.values())
    if not depth.need_switch:
        if book.free_cash - pair_margin < budget.min_free_cash:
            record_gate_rejection(
                tick.state,
                ts_ms=tick.ts_ms,
                symbol=signal.coin,
                venue=signal.venue,
                apr_pct=signal.apr_cand,
                reason="margin_cap",
                detail="free_cash_low",
                direction=signal.cand_dir,
                short_hl=signal.cand_short_hl,
            )
            return None
        if (
            budget.per_cex_locked.get(signal.venue, 0.0) + leg_margin
            > cur_eq_live * tick.cfg.max_venue_share_for(signal.venue) * 0.995
        ):
            record_gate_rejection(
                tick.state,
                ts_ms=tick.ts_ms,
                symbol=signal.coin,
                venue=signal.venue,
                apr_pct=signal.apr_cand,
                reason="margin_cap",
                detail=f"venue_cap:{signal.venue}",
                direction=signal.cand_dir,
                short_hl=signal.cand_short_hl,
            )
            return None

    entry_tif = "Alo" if use_alo_entry else "Ioc"
    entry_hl_limit_px: float | None = None
    entry_cex_limit_px: float | None = None
    entry_alo_post_only_safe = False
    entry_alo_fill_prob: float | None = None
    if use_alo_entry:
        safe_entry_flags: list[bool] = []
        fill_probs: list[float] = []
        alo_clip_usd = min(
            depth.eff_clip_usd,
            depth.concave_child_clip_usd,
            tick.cfg.child_clip_usd if tick.cfg.child_clip_usd > 0.0 else depth.eff_clip_usd,
        )
        if tick.cfg.hl_alo_active:
            hl_q_alo = hl_q_alo_pre or market.compute_passive_execution_quote(
                signal.coin,
                "sell" if bool(r["short_hl"]) else "buy",
                l2_book=depth.raw_hl_book,
                mid_px=r["hl_mark_px"],
                notional_usd=alo_clip_usd,
                max_inventory_usd=max(depth.eff_clip_usd, 10_000.0),
                maker_fee_bps=tick.cfg.hl_maker_fee_bps,
                urgency=tick.cfg.passive_urgency,
                horizon_sec=tick.cfg.passive_horizon_sec,
                reduce_only=False,
                now_ms=tick.ts_ms,
            )
            if (not hl_q_alo.post_only_safe) or hl_q_alo.halt_reason is not None:
                record_gate_rejection(
                    tick.state,
                    ts_ms=tick.ts_ms,
                    symbol=signal.coin,
                    venue=signal.venue,
                    apr_pct=signal.apr_cand,
                    reason="alo_safety",
                    detail=f"hl={hl_q_alo.post_only_safe}/{hl_q_alo.halt_reason}",
                    direction=signal.cand_dir,
                    short_hl=signal.cand_short_hl,
                )
                return None
            entry_hl_limit_px = hl_q_alo.limit_px
            safe_entry_flags.append(bool(hl_q_alo.post_only_safe))
            fill_probs.append(float(hl_q_alo.fill_prob_est))
        if tick.cfg.cex_alo_active and depth.maker_first_leg != "hyperliquid":
            cex_q_alo = cex_q_alo_pre or market.compute_passive_execution_quote(
                signal.coin,
                "buy" if bool(r["short_hl"]) else "sell",
                l2_book=depth.eff_cex_book_alo,
                mid_px=r["cex_mark_px"],
                notional_usd=alo_clip_usd,
                max_inventory_usd=max(depth.eff_clip_usd, 10_000.0),
                maker_fee_bps=tick.cfg.cex_maker_fee_bps,
                urgency=tick.cfg.passive_urgency,
                horizon_sec=tick.cfg.passive_horizon_sec,
                reduce_only=False,
                now_ms=tick.ts_ms,
            )
            if (not cex_q_alo.post_only_safe) or cex_q_alo.halt_reason is not None:
                record_gate_rejection(
                    tick.state,
                    ts_ms=tick.ts_ms,
                    symbol=signal.coin,
                    venue=signal.venue,
                    apr_pct=signal.apr_cand,
                    reason="alo_safety",
                    detail=f"cex={cex_q_alo.post_only_safe}/{cex_q_alo.halt_reason}",
                    direction=signal.cand_dir,
                    short_hl=signal.cand_short_hl,
                )
                return None
            entry_cex_limit_px = cex_q_alo.limit_px
            safe_entry_flags.append(bool(cex_q_alo.post_only_safe))
            fill_probs.append(float(cex_q_alo.fill_prob_est))
        entry_alo_post_only_safe = bool(safe_entry_flags) and all(safe_entry_flags)
        entry_alo_fill_prob = round(min(fill_probs), 4) if fill_probs else None
        if depth.maker_first_leg == "hyperliquid":
            # Passive HL ALO + immediate CEX market hedge: NEVER zero out CEX hedge L2 slip!
            exec_slip_bps = float(depth.l2_slip)
        elif tick.cfg.enable_realistic_alo_execution:
            p_fill_cx = max(0.20, min(0.90, float(entry_alo_fill_prob if entry_alo_fill_prob is not None else 0.65)))
            base_alo_slip = max(
                float(tick.cfg.min_dual_alo_legging_slip_bps),
                float(tick.cfg.maker_subslot_lvr_bps),
                0.35 * float(depth.l2_slip),
            )
            exec_slip_bps = round(base_alo_slip + (1.0 - p_fill_cx) * max(1.0, 0.50 * float(depth.l2_slip)), 4)
            min_fill_clip = min(depth.eff_clip_usd, max(500.0, float(depth.eff_min_adaptive_clip) * 0.5))
            depth.eff_clip_usd = round(max(min_fill_clip, depth.eff_clip_usd * p_fill_cx), 2)
            leg_margin = depth.eff_clip_usd / max(tick.cfg.per_leg_leverage, 1.0)
            pair_margin = 2.0 * leg_margin
        else:
            exec_slip_bps = 0.0 if (tick.cfg.hl_alo_active and tick.cfg.cex_alo_active) else 0.5 * float(depth.l2_slip)
    else:
        exec_slip_bps = float(depth.l2_slip)

    return PairQuote(
        cand_streak_confirmed=cand_streak_confirmed,
        cur_streak_cand=cur_streak_cand,
        entry_alo_fill_prob=entry_alo_fill_prob,
        entry_alo_post_only_safe=entry_alo_post_only_safe,
        entry_cex_limit_px=entry_cex_limit_px,
        entry_hl_limit_px=entry_hl_limit_px,
        entry_tif=entry_tif,
        exec_slip_bps=exec_slip_bps,
        extra_bm_div_cost_bps=extra_bm_div_cost_bps,
        leg_margin=leg_margin,
        mark_basis=mark_basis,
        pair_margin=pair_margin,
        cur_eq_live=cur_eq_live,
    )
