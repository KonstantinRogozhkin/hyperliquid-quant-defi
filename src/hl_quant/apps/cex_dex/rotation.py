from __future__ import annotations

import functools
from dataclasses import dataclass
from typing import Any

from hl_quant import cross_dex_scanner as cds
from hl_quant.alpha.carry import lifecycle as lc
from hl_quant.alpha.carry.cex_dex.spreads import (
    _hours_to_upcoming_cex_settlement,
    _rotation_excess_carry_usd,
    estimate_carry_half_life_hours,
)
from hl_quant.apps.cex_dex.closing import close_pair
from hl_quant.apps.cex_dex.context import EntryBudget, PairMarket, PairTick
from hl_quant.apps.cex_dex.depth import DepthQuote
from hl_quant.apps.cex_dex.eligibility import SpreadSignal
from hl_quant.apps.cex_dex.history import SpreadHistory
from hl_quant.apps.cex_dex.pricing import PairQuote
from hl_quant.apps.cex_dex.state import _resolve_soft_persistence_tier0_roe_floor_pct
from hl_quant.apps.cex_dex.valuation import PairBook
from hl_quant.common.num import as_float, as_int
from hl_quant.hl_payback import compute_carry_net_roe_apr, resolve_live_reserve_benchmark_apr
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

    disc = max(0.0, min(0.9, float(tick.cfg.funding_mean_reversion_discount)))
    if tick.cfg.credit_entry_basis_in_breakeven:
        rt_cost_bps = (
            2.0 * eff_one_way_fee_bps
            + quote.exec_slip_bps
            + quote.extra_bm_div_cost_bps
            + (0.0 if both_legs_alo_entry else 2.0)
        )
        eff_basis_credit = min(
            max(
                0.5 * float(depth.exec_basis or 0.0)
                if (depth.exec_basis or 0.0) > 0
                else float(depth.exec_basis or 0.0),
                -50.0,
            ),
            eff_one_way_fee_bps,
        )
        net_rt_bps = max(1.0, rt_cost_bps - eff_basis_credit)
    else:
        basis_ref_for_be = quote.mark_basis if tick.cfg.enable_dynamic_slip_payback_gate else (depth.exec_basis or 0.0)
        adverse_basis = min(0.0, float(basis_ref_for_be))
        net_rt_bps = max(
            1.0,
            2.0 * eff_one_way_fee_bps
            + 2.0 * quote.exec_slip_bps
            + quote.extra_bm_div_cost_bps
            - max(-50.0, adverse_basis),
        )
    eff_spread_apr = max(0.0, float(r["spread_apr_pct"]) * (1.0 - disc))
    hourly_spread_bps = eff_spread_apr / (cds.HOURS_PER_YEAR * 100.0) * 1e4
    est_payback_h = (net_rt_bps / hourly_spread_bps) if hourly_spread_bps > 1e-9 else float("inf")
    eff_max_pb = (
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
        and eff_max_pb > 0.0
        and quote.cur_streak_cand >= 2
        and (not signal.soft_persistence_starter_used)
        and float(tick.cfg.streak_relaxed_max_payback_hours) > eff_max_pb
    ):
        eff_max_pb = float(tick.cfg.streak_relaxed_max_payback_hours)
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
        starter_locked_cap = max(1.0, 2.0 * (depth.eff_clip_usd / max(tick.cfg.per_leg_leverage, 1.0)))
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
    if tick.cfg.min_roe_excess_over_reserve_apr_pct > 0.0:
        total_locked_capital_usd = 2.0 * (depth.eff_clip_usd / max(tick.cfg.per_leg_leverage, 1.0))
        expected_net_roe_apr = compute_carry_net_roe_apr(
            spread_apr_pct=eff_spread_apr if tick.cfg.stress_round_trip_mult > 1 else signal.apr_cand,
            leg_notional_usd=depth.eff_clip_usd,
            total_locked_capital_usd=total_locked_capital_usd,
            rt_cost_bps=net_rt_bps * max(1.0, tick.cfg.stress_round_trip_mult),
            amort_days=(
                min(tick.cfg.roe_hurdle_amort_days, max(1.0, expected_hl_h) / 24.0)
                if tick.cfg.stress_round_trip_mult > 1
                else tick.cfg.roe_hurdle_amort_days
            ),
        )
        reserve_bench = (
            float(tick.cfg.reserve_benchmark_apr_pct)
            if tick.cfg.reserve_benchmark_apr_pct > 0.0
            else resolve_live_reserve_benchmark_apr(
                tick.state_dir.parent,
                default_tier0_apr_pct=(
                    float(tick.cfg.idle_cash_lending_apr_pct)
                    if tick.cfg.idle_cash_lending_apr_pct is not None and tick.cfg.idle_cash_lending_apr_pct > 0.0
                    else 10.42
                ),
            )[2]
        )
        roe_hurdle_apr = reserve_bench + tick.cfg.min_roe_excess_over_reserve_apr_pct
        if expected_net_roe_apr < roe_hurdle_apr:
            record_gate_rejection(
                tick.state,
                ts_ms=tick.ts_ms,
                symbol=signal.coin,
                venue=signal.venue,
                apr_pct=expected_net_roe_apr,
                reason="roe_hurdle",
                detail=f"net_roe={expected_net_roe_apr:.2f}%<hurdle={roe_hurdle_apr:.2f}%",
                direction=signal.cand_dir,
                short_hl=signal.cand_short_hl,
                l2_slip_bps=depth.l2_slip,
                exec_basis_bps=depth.exec_basis,
            )
            return None

    hl_to_be_ratio = expected_hl_h / max(est_payback_h, 1e-6)
    if (
        tick.cfg.min_half_life_to_breakeven_ratio > 0.0
        and hl_to_be_ratio < tick.cfg.min_half_life_to_breakeven_ratio
        and not signal.fast_track_ok
    ):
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
                        quote.leg_margin = depth.eff_clip_usd / max(tick.cfg.per_leg_leverage, 1.0)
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

    projected_cost = cost_from_bps(depth.eff_clip_usd, eff_one_way_fee_bps + quote.exec_slip_bps)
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
            if c_p.get("split_margin_leg_liquidated") or _in_post_settle_blackout_pos(c_p):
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
        old_annual_carry_usd = old_leg_ntl * (old_apr * (1.0 - disc) / 100.0)
        released_margin = max(0.0, as_float(worst_pos.get("margin_locked_usd")) - quote.pair_margin)
        new_annual_carry_usd = depth.eff_clip_usd * (new_apr * (1.0 - disc) / 100.0) + released_margin * (
            max(0.0, book.eff_idle_apr_pct) / 100.0
        )
        net_annual_uplift_usd = new_annual_carry_usd - old_annual_carry_usd
        switch_cost_usd = old_leg_ntl * (tick.cfg.one_way_total_bps_for(worst_v) / 1e4) + depth.eff_clip_usd * (
            (eff_one_way_fee_bps + quote.exec_slip_bps + 2.0) / 1e4
        )
        switch_be_h = lc.switch_payback_hours(
            switch_cost_usd=switch_cost_usd, net_annual_uplift_usd=net_annual_uplift_usd
        )
        use_underwater_rot = bool(worst_is_underwater and quote.cand_streak_confirmed)
        if use_underwater_rot:
            if (
                uplift_apr <= 0.0
                or new_apr <= budget.tier0_bench_rot
                or net_annual_uplift_usd <= 0.0
                or switch_be_h > tick.cfg.switch_max_payback_hours
            ):
                return None
        elif (
            (not bool(worst_pos.get("payback_achieved")))
            or uplift_apr < tick.cfg.switch_uplift_apr_pct
            or net_annual_uplift_usd <= 0.0
            or switch_be_h > tick.cfg.switch_max_payback_hours
        ):
            return None
        worst_cex_m = as_float(worst_pos.get("cex_margin_usd"))
        worst_locked_m = as_float(worst_pos.get("margin_locked_usd"))
        est_worst_close_cost = old_leg_ntl * (tick.cfg.one_way_total_bps_for(worst_v) + 2.0) / 1e4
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
            or proj_free_cash - quote.pair_margin < budget.min_free_cash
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
