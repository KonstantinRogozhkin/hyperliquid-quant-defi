from __future__ import annotations

import functools
import math
from dataclasses import dataclass
from typing import Any

from hl_quant.alpha.carry import lifecycle as lc
from hl_quant.alpha.carry import entry_gates as eg
from hl_quant.alpha.carry.cex_dex.spreads import (
    _count_discrete_settlements,
    _hours_to_upcoming_cex_settlement,
    _rotation_excess_carry_usd,
    estimate_carry_half_life_hours,
)
from hl_quant.apps.carry_entry import reserve_benchmark_apr
from hl_quant.apps.cex_dex.closing import close_pair
from hl_quant.apps.cex_dex.context import EntryBudget, PairMarket, PairTick
from hl_quant.apps.cex_dex.depth import DepthQuote
from hl_quant.apps.cex_dex.eligibility import SpreadSignal
from hl_quant.apps.cex_dex.history import SpreadHistory
from hl_quant.apps.cex_dex.pricing import PairQuote
from hl_quant.apps.carry_entry import resolve_soft_persistence_tier0_roe_floor_pct as _resolve_soft_persistence_tier0_roe_floor_pct
from hl_quant.apps.cex_dex.valuation import PairBook, awaits_settlement
from hl_quant.common.num import as_float, as_int
from hl_quant.portfolio.carry_forecast import compute_carry_net_roe_apr
from hl_quant.hl_telemetry_diagnostics import record_gate_rejection
from hl_quant.persistence_clock import streak_count
from hl_quant.portfolio.accounting import cost_from_bps


@dataclass(frozen=True, slots=True)
class EntryEconomics:
    eff_one_way_fee_bps: float
    est_payback_h: float
    expected_hl_h: float
    hl_to_be_ratio: float
    projected_cost: float


def _settling_spread_apr(r: dict[str, Any], signal: SpreadSignal, *, now_ms: int, horizon_h: float) -> float:
    """Annualised signed coupons inside the same window that must cover the trade costs."""
    if not math.isfinite(signal.cex_interval_h_cand) or signal.cex_interval_h_cand <= 0:
        return 0.0
    end_ms = now_ms + int(horizon_h * 3_600_000)
    hl_count = _count_discrete_settlements(now_ms, end_ms, interval_hours=1.0, max_count=math.ceil(horizon_h))
    cex_count = _count_discrete_settlements(
        now_ms,
        end_ms,
        interval_hours=signal.cex_interval_h_cand,
        anchor_ms=signal.next_cex_ms_cand,
        max_count=math.ceil(horizon_h / signal.cex_interval_h_cand),
    )
    hl = float(r["hl_apr_pct"]) * hl_count
    cex = float(r["cex_apr_pct"]) * cex_count * signal.cex_interval_h_cand
    return (hl - cex if signal.cand_short_hl else cex - hl) / horizon_h


def check_payback_and_rotate(
    *,
    r: dict[str, Any],
    tick: PairTick,
    market: PairMarket,
    book: PairBook,
    history: SpreadHistory,
    budget: EntryBudget,
    signal: SpreadSignal,
    depth: DepthQuote,
    quote: PairQuote,
) -> EntryEconomics | None:
    # When maker_first_leg == "hyperliquid", HL pays Maker ALO + LVR and CEX pays TAKER fee!
    eff_one_way_fee_bps = (
        (
            tick.cfg.hl_maker_fee_bps
            + max(0.0, float(tick.cfg.maker_subslot_lvr_bps))
            + tick.cfg.cex_taker_fee_bps_for(signal.venue)
            + tick.cfg.rebalance_drag_bps
        )
        if depth.maker_first_leg == "hyperliquid"
        else tick.cfg.one_way_total_bps_for(signal.venue)
    )
    both_legs_alo_entry = (tick.cfg.hl_alo_active and tick.cfg.cex_alo_active) and (
        depth.maker_first_leg != "hyperliquid"
    )

    disc = eg.mean_reversion_discount(tick.cfg.funding_mean_reversion_discount)
    credit_basis = tick.cfg.credit_entry_basis_in_breakeven
    net_rt_bps = eg.breakeven_rt_cost_bps(
        credit_basis=credit_basis,
        rt_fee_bps=2.0 * eff_one_way_fee_bps,
        slip_bps=quote.exec_slip_bps,
        # The credited branch uses the raw executable basis; the uncredited one the mark basis
        # when the dynamic-slip payback gate is on.
        basis_bps=float(
            (depth.exec_basis or 0.0)
            if credit_basis or not tick.cfg.enable_dynamic_slip_payback_gate
            else quote.mark_basis
        ),
        credit_cap_bps=eff_one_way_fee_bps,
        extra_bps=quote.extra_bm_div_cost_bps,
        credit_extra_bps=0.0 if both_legs_alo_entry else eg.CEX_DEX_ENTRY.credit_taker_extra_bps,
    )
    est_payback_h, _ = eg.breakeven_hours(net_rt_bps, float(r["spread_apr_pct"]), disc)
    eff_max_pb = eg.payback_cap_hours(
        explicit_hours=tick.cfg.max_payback_hours,
        taker_hours=tick.cfg.max_payback_hours_taker,
        auto_hours=tick.cfg.eff_max_payback_hours,
        # CEX_DEX_ENTRY.taker_cap_maker_legs == "hyperliquid"
        taker_leg_is_maker_first=depth.maker_first_leg == "hyperliquid",
        streak=quote.cur_streak_cand,
        starter_used=signal.soft_persistence_starter_used,
        streak_relaxed_hours=tick.cfg.streak_relaxed_max_payback_hours,
    )
    if eff_max_pb > 0.0 and est_payback_h > eff_max_pb:
        record_gate_rejection(
            tick.state,
            ts_ms=tick.ts_ms,
            symbol=signal.coin,
            venue=signal.venue,
            apr_pct=signal.apr_cand,
            reason="payback_gate",
            detail=f"payback={est_payback_h:.1f}h>{eff_max_pb:.1f}h",
            direction=signal.cand_dir,
            short_hl=signal.cand_short_hl,
            l2_slip_bps=depth.l2_slip,
            exec_basis_bps=depth.exec_basis,
        )
        return None

    if signal.soft_persistence_starter_used:
        starter_locked_cap = max(1.0, 2.0 * depth.eff_clip_usd / signal.per_leg_leverage)
        starter_eff_spread = min(signal.apr_cand, signal.ewma_apr) if signal.ewma_apr > 0.0 else signal.apr_cand
        starter_locked_roe_pct = starter_eff_spread * (depth.eff_clip_usd / starter_locked_cap)
        effective_floor = signal.starter_roe_floor_pct
        if effective_floor <= 0.0:
            effective_floor = _resolve_soft_persistence_tier0_roe_floor_pct(
                book.eff_idle_apr_pct, tick.state_dir.parent
            )
        starter_net_roe = compute_carry_net_roe_apr(
            spread_apr_pct=starter_eff_spread,
            leg_notional_usd=depth.eff_clip_usd,
            total_locked_capital_usd=starter_locked_cap,
            rt_cost_bps=net_rt_bps,
            amort_days=tick.cfg.roe_hurdle_amort_days,
        )
        if starter_locked_roe_pct < effective_floor or starter_net_roe < 0.0:
            below_tier0 = starter_locked_roe_pct < effective_floor
            record_gate_rejection(
                tick.state,
                ts_ms=tick.ts_ms,
                symbol=signal.coin,
                venue=signal.venue,
                apr_pct=starter_locked_roe_pct if below_tier0 else signal.apr_cand,
                reason="roe_hurdle" if below_tier0 else "persistence",
                detail=(
                    f"soft_persistence_below_tier0_roe({starter_locked_roe_pct:.2f}%<{effective_floor:.2f}%)"
                    if below_tier0
                    else f"soft_persistence_neg_net_carry({starter_net_roe:.2f}%)"
                ),
                direction=signal.cand_dir,
                short_hl=signal.cand_short_hl,
                l2_slip_bps=depth.l2_slip,
                exec_basis_bps=depth.exec_basis,
            )
            return None

    expected_hl_h = estimate_carry_half_life_hours(
        history.spread_hist_by_key.get(signal.s_key) or [],
        spread_apr=signal.apr_cand,
        ewma_apr=signal.ewma_apr,
        default_half_life_hours=tick.cfg.default_expected_half_life_hours,
        explicit_half_life_hours=r.get("expected_half_life_hours"),
        entry_apr_pct=signal.venue_entry_apr,
    )
    stress = max(1.0, tick.cfg.stress_round_trip_mult)
    entry_bps = eff_one_way_fee_bps + quote.exec_slip_bps
    # Both books and marks are already in USDC. Charge adverse FX-adjusted basis once,
    # without treating a favourable peg or a transient basis as a guaranteed rebate.
    adverse_bps = max(0.0, -quote.mark_basis) + quote.extra_bm_div_cost_bps
    carry_apr = signal.apr_cand
    horizon_h = max(1.0, tick.cfg.roe_hurdle_amort_days) * 24.0
    hurdle_cost_bps = net_rt_bps
    if stress > 1.0:
        # The paper runner stresses new entries even with a zero extra ROE buffer.
        # Legacy unstressed simulations retain their configured amortisation window.
        horizon_h = min(horizon_h, expected_hl_h)
        if eff_max_pb > 0.0:
            horizon_h = min(horizon_h, eff_max_pb)
        if tick.cfg.use_discrete_settlement_accrual:
            carry_apr = min(carry_apr, _settling_spread_apr(r, signal, now_ms=tick.ts_ms, horizon_h=horizon_h))
        if tick.cfg.use_ewma_entry_gate and signal.s_key in history.warmed_ewma_keys:
            carry_apr = min(carry_apr, signal.ewma_apr)
        ledger_rt_bps = entry_bps + tick.cfg.normal_exit_bps_for(signal.venue) + adverse_bps
        hurdle_cost_bps = max(net_rt_bps, ledger_rt_bps) * stress

    if stress > 1.0 or tick.cfg.min_roe_excess_over_reserve_apr_pct > 0.0:
        # Compute in hours: a one-day amortisation floor overstates short-lived carry.
        annual_carry = depth.eff_clip_usd * (carry_apr / 100.0) * (1.0 - disc if stress > 1.0 else 1.0)
        annual_cost = cost_from_bps(depth.eff_clip_usd, hurdle_cost_bps) * lc.HOURS_PER_YEAR / horizon_h
        expected_net_roe_apr = (annual_carry - annual_cost) / max(quote.pair_margin, 1e-9) * 100.0
        reserve_bench = reserve_benchmark_apr(
            benchmark_apr_pct=tick.cfg.reserve_benchmark_apr_pct,
            idle_cash_lending_apr_pct=tick.cfg.idle_cash_lending_apr_pct,
            data_root=tick.state_dir.parent,
        )
        roe_hurdle_apr = max(book.eff_idle_apr_pct, reserve_bench) + max(
            0.0, tick.cfg.min_roe_excess_over_reserve_apr_pct
        )
        if not math.isfinite(expected_net_roe_apr) or expected_net_roe_apr <= roe_hurdle_apr:
            comparison = "<=" if stress > 1.0 else "<"
            detail = f"net_roe={expected_net_roe_apr:.2f}%{comparison}hurdle={roe_hurdle_apr:.2f}%"
            if stress > 1.0:
                detail += f",rt={hurdle_cost_bps:.2f}bps,horizon={horizon_h:.2f}h"
            record_gate_rejection(
                tick.state,
                ts_ms=tick.ts_ms,
                symbol=signal.coin,
                venue=signal.venue,
                apr_pct=expected_net_roe_apr,
                reason="roe_hurdle",
                detail=detail,
                direction=signal.cand_dir,
                short_hl=signal.cand_short_hl,
                l2_slip_bps=depth.l2_slip,
                exec_basis_bps=depth.exec_basis,
            )
            return None

    hl_to_be_ratio = eg.half_life_to_breakeven_ratio(expected_hl_h, est_payback_h)
    # CEX_DEX_ENTRY.half_life_gate_bypassed_by_fast_track
    if eg.half_life_gate_rejects(hl_to_be_ratio, tick.cfg.min_half_life_to_breakeven_ratio) and not signal.fast_track_ok:
        record_gate_rejection(
            tick.state,
            ts_ms=tick.ts_ms,
            symbol=signal.coin,
            venue=signal.venue,
            apr_pct=signal.apr_cand,
            reason="half_life_gate",
            detail=f"hl={expected_hl_h:.1f}h/be={est_payback_h:.1f}h={hl_to_be_ratio:.2f}<{tick.cfg.min_half_life_to_breakeven_ratio:.2f}",
            direction=signal.cand_dir,
            short_hl=signal.cand_short_hl,
            l2_slip_bps=depth.l2_slip,
            exec_basis_bps=depth.exec_basis,
        )
        return None

    if tick.cfg.require_7d_hl_funding_stability:
        short_hl_flag = bool(r["short_hl"])
        hl_apr_cur = float(r.get("hl_apr_pct", 0.0))
        cex_apr_cur = float(r.get("cex_apr_pct", 0.0))
        other_driven_long_hl = (not short_hl_flag) and cex_apr_cur > 0.0
        hl_long_tol = max(20.0, 0.35 * cex_apr_cur) if other_driven_long_hl else 5.0
        if (short_hl_flag and hl_apr_cur < -5.0) or ((not short_hl_flag) and hl_apr_cur > hl_long_tol):
            record_gate_rejection(
                tick.state,
                ts_ms=tick.ts_ms,
                symbol=signal.coin,
                venue=signal.venue,
                apr_pct=signal.apr_cand,
                reason="persistence",
                detail="7d_stability_cur",
                direction=signal.cand_dir,
                short_hl=signal.cand_short_hl,
            )
            return None
        can_query_hist = market.http_client is not None and (
            market.hl_quotes is None
            or getattr(market.http_client, "_transport", None).__class__.__name__ == "MockTransport"
        )
        if can_query_hist:
            from hl_quant.apps.spot_perp.funding import fetch_7d_funding_stability

            assert market.http_client is not None
            if signal.coin not in budget.stability_cache:
                budget.stability_cache[signal.coin] = fetch_7d_funding_stability(
                    market.http_client, signal.coin, tick.ts_ms
                )
            stab = budget.stability_cache[signal.coin]
            if stab is not None:
                med_7d, pos_7d = stab
                same_sign_pct = pos_7d if short_hl_flag else (100.0 - pos_7d)
                adverse_med_7d = (short_hl_flag and med_7d < -5.0) or ((not short_hl_flag) and med_7d > hl_long_tol)
                sign_check_fails = (not other_driven_long_hl) and (
                    same_sign_pct < tick.cfg.min_7d_hl_same_sign_share_pct
                )
                if sign_check_fails or adverse_med_7d:
                    if (
                        tick.cfg.enable_24h_regime_shift_persistence_starter
                        and (not adverse_med_7d)
                        and streak_count(book.spread_streaks.get(signal.s_key)) >= 2
                        and float(signal.ewma_apr) >= max(24.0, float(tick.cfg.entry_apr_pct) * 1.15)
                    ):
                        depth.eff_clip_usd = round(max(min(depth.eff_clip_usd, 750.0), depth.eff_clip_usd * 0.50), 2)
                        quote.leg_margin = depth.eff_clip_usd / signal.per_leg_leverage
                        quote.pair_margin = 2.0 * quote.leg_margin
                    else:
                        record_gate_rejection(
                            tick.state,
                            ts_ms=tick.ts_ms,
                            symbol=signal.coin,
                            venue=signal.venue,
                            apr_pct=signal.apr_cand,
                            reason="persistence",
                            detail="7d_stability_hist",
                            direction=signal.cand_dir,
                            short_hl=signal.cand_short_hl,
                        )
                        return None

    projected_cost = cost_from_bps(depth.eff_clip_usd, entry_bps)
    if not depth.need_switch and not tick.cfg.within_venue_budget(
        book.positions,
        signal.venue,
        depth.eff_clip_usd,
        quote.cur_eq_live - projected_cost,
    ):
        record_gate_rejection(
            tick.state,
            ts_ms=tick.ts_ms,
            symbol=signal.coin,
            venue=signal.venue,
            apr_pct=signal.apr_cand,
            reason="margin_cap",
            detail="venue_notional_cap",
            direction=signal.cand_dir,
            short_hl=signal.cand_short_hl,
        )
        return None
    if depth.need_switch:

        def _in_post_settle_blackout_pos(c_p: dict[str, Any]) -> bool:
            if tick.cfg.cex_soft_exit_blackout_min <= 0.0:
                return False
            iv_h_p = as_float(c_p.get("cex_funding_interval_hours"), 8.0)
            nxt_ms_p = as_int(c_p.get("cex_next_funding_ms"), 0)
            h_to_p = _hours_to_upcoming_cex_settlement(tick.ts_ms, next_funding_ms=nxt_ms_p, interval_hours=iv_h_p)
            m_since_p = (iv_h_p - h_to_p) * 60.0
            if m_since_p >= iv_h_p * 60.0 - 1e-6:
                m_since_p = 0.0
            return 0.0 <= m_since_p < float(tick.cfg.cex_soft_exit_blackout_min)

        rotatable_cands: list[tuple[str, dict[str, Any], bool]] = []
        for c_k, c_p in book.positions.items():
            if (
                c_p.get("split_margin_leg_liquidated")
                or _in_post_settle_blackout_pos(c_p)
                or awaits_settlement(c_p, tick=tick)
            ):
                continue
            is_uw_slot = bool(tick.cfg.enable_underwater_slot_rotation and budget.is_underwater(c_p))
            if bool(c_p.get("payback_achieved")) or (is_uw_slot and quote.cand_streak_confirmed):
                rotatable_cands.append((c_k, c_p, is_uw_slot))
        if not rotatable_cands:
            return None
        idle_apr_frac_sw = max(0.0, float(book.eff_idle_apr_pct)) / 100.0

        worst_coin, worst_pos, worst_is_underwater = min(
            rotatable_cands,
            key=functools.partial(_rotation_excess_carry_usd, cfg=tick.cfg, disc=disc, idle_apr_frac=idle_apr_frac_sw),
        )
        worst_v = str(worst_pos.get("cex_venue") or "")
        old_leg_ntl = max(1.0, as_float(worst_pos.get("leg_notional_usd"), tick.cfg.slot_notional_usd))
        old_apr = as_float(worst_pos.get("live_spread_apr_pct"))
        new_apr = float(r["spread_apr_pct"])
        uplift_apr = new_apr - old_apr
        # Compare both slots above idle on their own locked margins. A larger replacement
        # consumes idle capital just as a smaller one releases it.
        old_excess = _rotation_excess_carry_usd(
            (worst_coin, worst_pos, worst_is_underwater), cfg=tick.cfg, disc=disc, idle_apr_frac=idle_apr_frac_sw
        )
        new_excess = lc.rotation_excess_carry_usd(
            notional_usd=depth.eff_clip_usd,
            carry_apr_pct=carry_apr,
            carry_discount=disc,
            locked_capital_usd=quote.pair_margin,
            idle_apr_frac=idle_apr_frac_sw,
        )
        net_annual_uplift_usd = new_excess - old_excess
        est_worst_close_cost = as_float(
            worst_pos.get("est_exit_cost_usd"), cost_from_bps(old_leg_ntl, tick.cfg.normal_exit_bps_for(worst_v))
        )
        # Retain the existing 2 bps switch allowance as a floor if estimated normal slippage is cheaper.
        switch_floor = cost_from_bps(old_leg_ntl, tick.cfg.one_way_total_bps_for(worst_v)) + cost_from_bps(
            depth.eff_clip_usd, entry_bps + 2.0
        )
        switch_cost_usd = max(
            switch_floor,
            stress * (est_worst_close_cost + projected_cost + cost_from_bps(depth.eff_clip_usd, adverse_bps)),
        )
        switch_be_h = lc.switch_payback_hours(
            switch_cost_usd=switch_cost_usd, net_annual_uplift_usd=net_annual_uplift_usd
        )
        if not math.isfinite(switch_be_h) or switch_be_h >= min(tick.cfg.switch_max_payback_hours, horizon_h):
            return None
        use_underwater_rot = bool(worst_is_underwater and quote.cand_streak_confirmed)
        if use_underwater_rot:
            if uplift_apr <= 0.0 or new_apr <= budget.tier0_bench_rot:
                return None
        elif not worst_pos.get("payback_achieved") or uplift_apr < tick.cfg.switch_uplift_apr_pct:
            return None
        worst_cex_m = as_float(worst_pos.get("cex_margin_usd"))
        worst_locked_m = as_float(worst_pos.get("margin_locked_usd"))
        proj_free_cash = book.free_cash + worst_locked_m - est_worst_close_cost
        proj_eq_live = proj_free_cash + sum(
            as_float(p.get("margin_locked_usd")) for k_p, p in book.positions.items() if k_p != worst_coin
        )
        proj_cex_locked_v = max(
            0.0,
            budget.per_cex_locked.get(signal.venue, 0.0) - (worst_cex_m if worst_v == signal.venue else 0.0),
        )
        if (
            not tick.cfg.within_venue_budget(
                book.positions,
                signal.venue,
                depth.eff_clip_usd,
                proj_eq_live - projected_cost,
                replacing=worst_coin,
            )
            or proj_free_cash - quote.pair_margin - projected_cost < budget.min_free_cash
            or proj_cex_locked_v + quote.leg_margin > proj_eq_live * tick.cfg.max_venue_share_for(signal.venue) * 0.995
        ):
            record_gate_rejection(
                tick.state,
                ts_ms=tick.ts_ms,
                symbol=signal.coin,
                venue=signal.venue,
                apr_pct=signal.apr_cand,
                reason="margin_cap",
                detail=f"switch_infeasible:{signal.venue}",
                direction=signal.cand_dir,
                short_hl=signal.cand_short_hl,
            )
            return None
        sw_reason = (
            f"opportunity_switch(+{uplift_apr:.1f}%->{signal.coin},underwater)"
            if (use_underwater_rot and not bool(worst_pos.get("payback_achieved")))
            else f"opportunity_switch(+{uplift_apr:.1f}%->{signal.coin})"
        )
        if not close_pair(tick=tick, market=market, book=book, close_coin=worst_coin, reason=sw_reason):
            return None
        if worst_v in budget.per_cex_locked:
            budget.per_cex_locked[worst_v] = max(0.0, budget.per_cex_locked[worst_v] - worst_cex_m)
        quote.cur_eq_live = book.free_cash + sum(as_float(p.get("margin_locked_usd")) for p in book.positions.values())
        if (
            book.free_cash - quote.pair_margin < budget.min_free_cash
            or budget.per_cex_locked.get(signal.venue, 0.0) + quote.leg_margin
            > quote.cur_eq_live * tick.cfg.max_venue_share_for(signal.venue) * 0.995
        ):
            return None

    return EntryEconomics(
        eff_one_way_fee_bps=eff_one_way_fee_bps,
        est_payback_h=est_payback_h,
        expected_hl_h=expected_hl_h,
        hl_to_be_ratio=hl_to_be_ratio,
        projected_cost=projected_cost,
    )
