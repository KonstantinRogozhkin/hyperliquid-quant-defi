"""Evaluate risk breaches, smooth model weights and enforce the paper loss budget."""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass
from typing import Any

from hl_quant.autopilot.allocation_targets import ModelTargets
from hl_quant.autopilot.caps import _enforce_post_ewma_hard_caps, _evaluate_promoted_pool_for_autopilot, fixed_sleeve_cap
from hl_quant.autopilot.cta_tick import CtaValuation
from hl_quant.autopilot.fund_valuation import FundHoldings, MarkedPortfolio
from hl_quant.autopilot.risk_budget import (
    AllocationBudget,
    hold_frozen,
    loss_budget,
)
from hl_quant.autopilot.sleeve_quality import _clamp_bleeding_sleeve_increases
from hl_quant.autopilot.tick_inputs import _ACCELERATED_SLEEVES, _TRADING_SLEEVES, TickContext, TickMarket
from hl_quant.autopilot.weights import _build_projection_caps
from hl_quant.common.num import as_float
from hl_quant.portfolio.projection import SLEEVE_RISK_CLUSTERS


@dataclass(frozen=True, slots=True)
class LimitBreaches:
    """Breaches measured against pre-trade holdings, before smoothing the target."""

    reserve_floor_breach: bool
    hlp_cap_breach: bool
    xs_cluster_cap_breach: bool
    pap_grad_tick: dict[str, Any]
    pap_grad_cap_tick: float
    promoted_pool_cap_breach: bool
    dd_stop_breach: bool
    quarantined_sleeves_set: set[str]
    cusum_budget_scales_tick: dict[str, float]
    cusum_quarantine_breach: bool
    tick_hard_caps: dict[str, float]
    zero_cap_breach_sleeves: set[str]
    readiness_zero_cap_breach: bool
    emergency_breach_triggers: list[str]
    hard_breach: bool
    risk_emergency_breach: bool
    soft_cap_breach: bool


def _assess_breaches(
    ctx: TickContext,
    model: ModelTargets,
    book: MarkedPortfolio,
    holdings: FundHoldings,
) -> LimitBreaches:
    sleeves = ctx.sleeves
    eff_cfg = model.eff_cfg
    actual_weights = holdings.actual_weights
    # Prevent perpetual 4h hard_breach churn loop while HLP 96h lockup makes raising tier0 infeasible
    tier0_floor_reducible = (not holdings.hlp_lockup_active) or (
        holdings.preview_locked_w.get("tier0_lending_reserve", 0.0)
        >= actual_weights.get("tier0_lending_reserve", 0.0) + 0.01
    )
    reserve_floor_breach = holdings.total_res_w < eff_cfg.min_reserve_weight - 0.02 or (
        holdings.tier0_floor_shortfall and tier0_floor_reducible
    )
    hlp_cap_excess = holdings.actual_look_through_hlp - (eff_cfg.max_hlp_reserve_weight + 0.005)
    unlocked_hlp_excess = max(0.0, actual_weights.get("hlp_savings_reserve", 0.0) - holdings.locked_hlp_weight)
    hlp_cap_reducible = (
        (not holdings.hlp_lockup_active)
        or (unlocked_hlp_excess > 0.005)
        or (actual_weights.get("spot_perp_paper", 0.0) * holdings.internal_hlp_share > 0.005)
    )
    hlp_cap_breach = (hlp_cap_excess > 0.0) and hlp_cap_reducible
    actual_xs_cluster_w = sum(
        max(0.0, as_float(actual_weights.get(k), 0.0))
        for k in actual_weights
        if SLEEVE_RISK_CLUSTERS.get(k) == "xs_momentum_cluster"
    )
    xs_cluster_cap_breach = bool(
        eff_cfg.max_xs_cluster_weight > 0.0 and actual_xs_cluster_w > eff_cfg.max_xs_cluster_weight + 0.005
    )
    pap_grad_tick = _evaluate_promoted_pool_for_autopilot(sleeves.get("promoted_alpha_pool_paper"), eff_cfg)
    pap_grad_cap_tick = float(pap_grad_tick["cap_weight"])
    promoted_pool_cap_breach = bool(
        fixed_sleeve_cap("promoted_alpha_pool_paper", eff_cfg) is None
        and "promoted_alpha_pool_paper" not in ctx.frozen_books
        and actual_weights.get("promoted_alpha_pool_paper", 0.0) > pap_grad_cap_tick + 0.005
    )
    dd_stop_breach = bool(
        ctx.cfg.enable_sleeve_dd_brake
        and any(
            actual_weights.get(s_name, 0.0) > 0.005
            and as_float((sleeves.get(s_name) or {}).get("trailing_dd_pct")) >= ctx.cfg.sleeve_dd_stop_pct
            for s_name in sleeves
            if s_name not in ("tier0_lending_reserve", "hlp_savings_reserve", "hyperevm_yield_stack")
        )
    )
    quarantined_sleeves_set = (
        set(model.cusum_decay_telemetry.get("quarantined_sleeves") or [])
        if model.cusum_decay_telemetry.get("enabled")
        else set()
    )
    cusum_budget_scales_tick = (
        dict(model.cusum_decay_telemetry.get("budget_scales") or {})
        if model.cusum_decay_telemetry.get("enabled")
        else {}
    )
    cusum_quarantine_breach = bool(
        quarantined_sleeves_set
        and any(
            actual_weights.get(sk, 0.0) > 0.005
            and actual_weights.get(sk, 0.0) > max(0.0, as_float(book.target_weights.get(sk), 0.0)) + 0.005
            for sk in quarantined_sleeves_set
        )
    )
    _tick_hard_caps = _build_projection_caps(
        {**book.target_weights, **actual_weights},
        sleeves,
        cfg=eff_cfg,
        internal_hlp_share=holdings.internal_hlp_share,
        cusum_budget_scales=cusum_budget_scales_tick,
    )
    zero_cap_breach_sleeves = {
        sk
        for sk in actual_weights
        if sk not in ("tier0_lending_reserve", "hlp_savings_reserve", "hyperevm_yield_stack", "crisis_cta")
        and sk in sleeves
        and actual_weights.get(sk, 0.0) > 0.005
        and as_float(_tick_hard_caps.get(sk), 1.0) <= 1e-6
    }
    readiness_zero_cap_breach = bool(zero_cap_breach_sleeves)
    cb_derisk_breach = bool(
        ctx.cb_halted
        and not book.is_initial
        and any(
            actual_weights.get(tk, 0.0) - book.target_weights.get(tk, 0.0) > 0.005
            for tk in _TRADING_SLEEVES
            if tk not in ctx.frozen_books
        )
    )
    emergency_breach_triggers: list[str] = []
    if holdings.cta_cap_breach:
        emergency_breach_triggers.append("cta_cap")
    if reserve_floor_breach:
        emergency_breach_triggers.append("reserve_floor")
    if hlp_cap_breach:
        emergency_breach_triggers.append("hlp_cap")
    if xs_cluster_cap_breach:
        emergency_breach_triggers.append("xs_cluster_cap")
    if promoted_pool_cap_breach:
        emergency_breach_triggers.append("promoted_pool_cap")
    if dd_stop_breach:
        emergency_breach_triggers.append("sleeve_dd_stop")
    if cusum_quarantine_breach:
        emergency_breach_triggers.append("cusum_quarantine")
    if readiness_zero_cap_breach:
        emergency_breach_triggers.append("readiness_zero_cap")
    if cb_derisk_breach:
        emergency_breach_triggers.append("circuit_breaker_derisk")
    hard_breach = bool(emergency_breach_triggers)
    risk_emergency_breach = (
        bool(cb_derisk_breach or reserve_floor_breach) if ctx.cfg.enable_scoped_cap_remediation else hard_breach
    )
    soft_cap_breach = bool(
        ctx.cfg.enable_scoped_cap_remediation
        and (
            holdings.cta_cap_breach
            or hlp_cap_breach
            or xs_cluster_cap_breach
            or promoted_pool_cap_breach
            or dd_stop_breach
            or cusum_quarantine_breach
            or readiness_zero_cap_breach
        )
        and not risk_emergency_breach
    )
    return LimitBreaches(
        reserve_floor_breach=reserve_floor_breach,
        hlp_cap_breach=hlp_cap_breach,
        xs_cluster_cap_breach=xs_cluster_cap_breach,
        pap_grad_tick=pap_grad_tick,
        pap_grad_cap_tick=pap_grad_cap_tick,
        promoted_pool_cap_breach=promoted_pool_cap_breach,
        dd_stop_breach=dd_stop_breach,
        quarantined_sleeves_set=quarantined_sleeves_set,
        cusum_budget_scales_tick=cusum_budget_scales_tick,
        cusum_quarantine_breach=cusum_quarantine_breach,
        tick_hard_caps=_tick_hard_caps,
        zero_cap_breach_sleeves=zero_cap_breach_sleeves,
        readiness_zero_cap_breach=readiness_zero_cap_breach,
        emergency_breach_triggers=emergency_breach_triggers,
        hard_breach=hard_breach,
        risk_emergency_breach=risk_emergency_breach,
        soft_cap_breach=soft_cap_breach,
    )


@dataclass(frozen=True, slots=True)
class ConstrainedWeights:
    """Model weights after smoothing and risk controls, before vault and step constraints."""

    target_weights: dict[str, float]
    actual_weights: dict[str, float]
    pre_rebal_actual_weights: dict[str, float]
    bleeding_scaleup_blocks: dict[str, dict[str, Any]]
    budget: AllocationBudget | None
    budget_state: dict[str, Any]
    budget_breach: bool
    held: dict[str, float]
    optimizer_target_jump_pct: float | None
    frozen: Collection[str] = ()

    def clip(self, weights: dict[str, float]) -> dict[str, float]:
        """``weights`` under the risk limits, with the frozen books at what the fund holds in them."""
        return self.budget.limit(weights, self.held) if self.budget else hold_frozen(weights, self.held, self.frozen)


def _rest_to_tier0(blended: dict[str, float]) -> dict[str, float]:
    """Smoothed weights made to add up to 1.

    A sleeve that left the targets goes to zero at once while the others approach theirs step by step, so the sum
    falls short. The rest waits in Tier-0: spread over the others, it would lift each above what the model wants.
    """
    total = sum(blended.values())
    out = {k: v / max(1.0, total) for k, v in blended.items()}
    out["tier0_lending_reserve"] = out.get("tier0_lending_reserve", 0.0) + max(0.0, 1.0 - total)
    return out


def _constrain_weights(
    market: TickMarket,
    ctx: TickContext,
    cta: CtaValuation,
    model: ModelTargets,
    book: MarkedPortfolio,
    holdings: FundHoldings,
    breaches: LimitBreaches,
) -> ConstrainedWeights:
    target_weights = book.target_weights
    actual_weights = holdings.actual_weights
    pre_rebal_actual_weights = holdings.pre_rebal_actual_weights
    cfg = ctx.cfg
    sleeves = ctx.sleeves
    gross_before_rebal = holdings.gross_before_rebal
    prev_targets = ctx.state.get("target_weights")
    if (
        isinstance(prev_targets, dict)
        and prev_targets
        and 0.0 < cfg.target_weight_ewma_alpha < 1.0
        and not book.is_initial
        and not breaches.risk_emergency_breach
    ):
        alpha = cfg.target_weight_ewma_alpha
        all_keys = list(dict.fromkeys([*target_weights.keys(), *prev_targets.keys()]))
        hlp_apr_ewma = as_float((sleeves.get("hlp_savings_reserve") or {}).get("apr_pct"), 0.0)
        tier0_apr_ewma = as_float((sleeves.get("tier0_lending_reserve") or {}).get("apr_pct"), 0.0)
        base_blended: dict[str, float] = {}
        accel_want: dict[str, float] = {}
        for k in all_keys:
            tgt_v = as_float(target_weights.get(k), 0.0)
            prev_v = as_float(prev_targets.get(k), 0.0)
            if tgt_v <= 0.0:
                base_blended[k] = 0.0
                continue
            base_v = alpha * tgt_v + (1.0 - alpha) * prev_v
            if (k in breaches.cusum_budget_scales_tick or k in model.dd_halved) and prev_v > tgt_v:
                # Never pull a sleeve cut by CUSUM or the drawdown brake back above that target via prev_targets
                base_v = tgt_v
            base_blended[k] = base_v
            if k in breaches.cusum_budget_scales_tick:
                continue
            if k == "crisis_cta" and tgt_v > prev_v + 1e-6:
                # Reactivating or scaling Crisis-CTA upward in a confirmed bear regime must not
                # be choked down by EWMA (e.g. 1.25% -> 2.19% instead of 5.0%).
                accel_want[k] = max(0.0, tgt_v - base_v)
            elif (
                cfg.enable_alpha_ewma_accelerator
                and k == "hlp_savings_reserve"
                and tgt_v > prev_v
                and hlp_apr_ewma > tier0_apr_ewma + 0.50
            ):
                eff_alpha = max(alpha, 0.75)
                accel_want[k] = max(0.0, (eff_alpha * tgt_v + (1.0 - eff_alpha) * prev_v) - base_v)
            elif (
                cfg.enable_alpha_ewma_accelerator
                and k == "hyperevm_yield_stack"
                and tgt_v > prev_v + 1e-6
                and as_float((sleeves.get("tier0_lending_reserve") or {}).get("yield_stack_apr_pct"), 0.0)
                > tier0_apr_ewma + 0.50
            ):
                eff_alpha = max(alpha, 0.75)
                accel_want[k] = max(0.0, (eff_alpha * tgt_v + (1.0 - eff_alpha) * prev_v) - base_v)
            elif (
                cfg.enable_alpha_ewma_accelerator
                and (k in _ACCELERATED_SLEEVES or (k == "cex_dex_paper" and cfg.min_healthy_cex_dex_weight > 0.0))
                and tgt_v > prev_v + 1e-6
            ):
                s_info_ew = sleeves.get(k) or {}
                s_healthy_ew = as_float(s_info_ew.get("trailing_dd_pct")) < cfg.sleeve_dd_stop_pct and (
                    as_float(s_info_ew.get("equity_usd"), 1.0)
                    >= as_float(s_info_ew.get("starting_capital_usd"), 1.0) * 0.98
                )
                if s_healthy_ew:
                    eff_alpha = max(alpha, 0.75)
                    accel_want[k] = max(0.0, (eff_alpha * tgt_v + (1.0 - eff_alpha) * prev_v) - base_v)

        blended = dict(base_blended)
        if accel_want:
            # Fund accelerated EWMA increases strictly from Tier-0 headroom above min_tier0_reserve_weight
            # plus downward-moving sleeves (never pushing any sleeve past its target), keeping sum(blended)
            # invariant so normalization never dilutes Tier-0 below its floor.
            t0_room = (
                max(0.0, blended["tier0_lending_reserve"] - cfg.min_tier0_reserve_weight)
                if "tier0_lending_reserve" in blended
                else 0.0
            )
            down_rooms: dict[str, float] = {}
            for dk, dv in blended.items():
                if dk == "tier0_lending_reserve" or dk in accel_want:
                    continue
                tgt_d = as_float(target_weights.get(dk), 0.0)
                if dv > tgt_d + 1e-9:
                    down_rooms[dk] = dv - tgt_d
            tot_down_room = sum(down_rooms.values())
            tot_want = sum(accel_want.values())
            funded_total = min(tot_want, t0_room + tot_down_room)
            if funded_total > 1e-9 and tot_want > 1e-9:
                scale = funded_total / tot_want
                for ak, aw in accel_want.items():
                    blended[ak] = blended.get(ak, 0.0) + aw * scale
                t0_take = min(funded_total, t0_room)
                if t0_take > 1e-9 and "tier0_lending_reserve" in blended:
                    blended["tier0_lending_reserve"] -= t0_take
                rem_draw = funded_total - t0_take
                if rem_draw > 1e-9 and tot_down_room > 1e-9:
                    for dk, droom in down_rooms.items():
                        blended[dk] -= rem_draw * (droom / tot_down_room)
        if sum(blended.values()) > 0.0:
            normed_blended = _rest_to_tier0(blended)
            cta_floor_target = min(cfg.min_crisis_cta_floor_weight, cfg.max_directional_weight)
            if (
                cta_floor_target > 0.0
                and target_weights.get("crisis_cta", 0.0) >= cta_floor_target - 1e-6
                and normed_blended.get("crisis_cta", 0.0) < cta_floor_target - 1e-6
            ):
                cta_need = cta_floor_target - normed_blended.get("crisis_cta", 0.0)
                t0_avail = max(
                    0.0,
                    normed_blended.get("tier0_lending_reserve", 0.0) - cfg.min_tier0_reserve_weight,
                )
                take_t0 = min(cta_need, t0_avail)
                if take_t0 > 1e-9:
                    normed_blended["tier0_lending_reserve"] -= take_t0
                    normed_blended["crisis_cta"] = normed_blended.get("crisis_cta", 0.0) + take_t0
                    cta_need -= take_t0
                if cta_need > 1e-9:
                    donors = [
                        dk
                        for dk in normed_blended
                        if dk not in ("crisis_cta", "tier0_lending_reserve") and normed_blended[dk] > 0.01
                    ]
                    donor_tot = sum(normed_blended[dk] - 0.01 for dk in donors)
                    if donor_tot > 1e-9:
                        take_d = min(cta_need, donor_tot)
                        for dk in donors:
                            normed_blended[dk] -= take_d * ((normed_blended[dk] - 0.01) / donor_tot)
                        normed_blended["crisis_cta"] = normed_blended.get("crisis_cta", 0.0) + take_d
            target_weights = _enforce_post_ewma_hard_caps(
                normed_blended,
                sleeves,
                cfg=model.eff_cfg,
                internal_hlp_share=holdings.internal_hlp_share,
                floors=model.post_ewma_floors,
                cusum_budget_scales=breaches.cusum_budget_scales_tick,
            )
            for held_k, held_v in book.alloc_usd.items():
                if as_float(held_v) > 1.0 and held_k not in target_weights:
                    target_weights[held_k] = 0.0
            actual_weights = {
                k: round(book.alloc_usd.get(k, 0.0) / max(gross_before_rebal, 1.0), 4) for k in target_weights
            }
            pre_rebal_actual_weights = dict(actual_weights)

    bleeding_scaleup_blocks: dict[str, dict[str, Any]] = {}
    if not book.is_initial and model.cusum_decay_telemetry.get("enabled"):
        target_weights, bleeding_scaleup_blocks = _clamp_bleeding_sleeve_increases(
            target_weights,
            actual_weights,
            sleeves,
            cfg=model.eff_cfg,
            cusum_budget_scales=breaches.cusum_budget_scales_tick,
            tier0_apr_pct=cta.tier0_apr_cta,
        )
        if bleeding_scaleup_blocks:
            for k_bl in target_weights:
                if k_bl not in actual_weights:
                    actual_weights[k_bl] = round(book.alloc_usd.get(k_bl, 0.0) / max(gross_before_rebal, 1.0), 4)
            pre_rebal_actual_weights = dict(actual_weights)

    # Use exact weights for enforcement. Four-decimal UI weights can hide cap breaches.
    held = {k: as_float(book.alloc_usd.get(k)) / max(gross_before_rebal, 1.0) for k in target_weights}
    target_weights = hold_frozen(target_weights, held, ctx.frozen_books)
    budget = None
    budget_state = ctx.previous_budget
    budget_breach = False
    if ctx.risk_policy and not book.nav_guard_triggered:
        marked_net = ctx.prev_net * gross_before_rebal / max(ctx.prev_gross, 1.0)
        budget_state = loss_budget(
            ctx.previous_budget, now_ms=ctx.ts_ms, prev_net=ctx.prev_net, marked_net=marked_net, policy=ctx.risk_policy
        )
        budget = AllocationBudget.from_book(
            ctx.risk_policy,
            ctx.data_root,
            cta.cta_snap,
            budget_state["mode"],
            marked_net / max(1.0, gross_before_rebal),
            market.xs_exposures,
            reserve_blocked=ctx.reserve_blocked,
            now_ms=ctx.ts_ms, books=ctx.sleeves, frozen=ctx.frozen_books,
        )
        budget_breach = not book.is_initial and budget.needs_reduction(held)
        target_weights = budget.limit(target_weights, held)

    optimizer_target_jump_pct = (
        round(
            0.5
            * sum(
                abs(target_weights.get(k, 0.0) - as_float(prev_targets.get(k), 0.0))
                for k in sorted(set(target_weights) | set(prev_targets))
            )
            * 100.0,
            2,
        )
        if isinstance(prev_targets, dict) and prev_targets and not book.is_initial
        else 0.0
    )
    return ConstrainedWeights(
        target_weights=target_weights,
        actual_weights=actual_weights,
        pre_rebal_actual_weights=pre_rebal_actual_weights,
        bleeding_scaleup_blocks=bleeding_scaleup_blocks,
        budget=budget,
        budget_state=budget_state,
        budget_breach=budget_breach,
        held=held, frozen=ctx.frozen_books,
        optimizer_target_jump_pct=optimizer_target_jump_pct,
    )


@dataclass(frozen=True, slots=True)
class AllocationSnapshot:
    """Portfolio valuation and enforceable constraints at the pricing boundary."""

    cta: CtaValuation
    model: ModelTargets
    book: MarkedPortfolio
    holdings: FundHoldings
    breaches: LimitBreaches
    limits: ConstrainedWeights
