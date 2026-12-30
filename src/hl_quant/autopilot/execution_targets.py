"""Constrain a proposed rebalance to executable transfers under active risk limits."""

from __future__ import annotations

from dataclasses import dataclass

from hl_quant.autopilot.allocation_limits import AllocationSnapshot
from hl_quant.autopilot.rebalance_decision import RebalanceProposal
from hl_quant.autopilot.rebalance_plan import _apply_symmetric_step_clamp
from hl_quant.autopilot.sleeve_quality import _compute_shrunk_sleeve_quality_scores
from hl_quant.autopilot.tick_inputs import _TRADING_SLEEVES, TickContext
from hl_quant.autopilot.yield_stack import _compute_yield_stack_blended_apr, _effective_yield_stack_cap
from hl_quant.common.num import as_float, as_int
from hl_quant.portfolio.projection import (
    SLEEVE_RISK_CLUSTERS,
    _apply_hlp_lockup_constraint,
    _apply_single_step_unwind_cap,
    _enforce_xs_cluster_cap_on_weights,
    _project_capped_simplex_weights,
)


@dataclass(frozen=True, slots=True)
class ExecutableTransfers:
    """Executable moves after emergency cuts and deposit limits."""

    eff_target_weights: dict[str, float]
    scoped_cap_remediation_only: bool
    dust_unwound_sleeves: list[str]
    # Paper risk-budget cut of held weights only (no planned rebalance rides along).
    budget_trim_only: bool = False


def _execution_targets(
    ctx: TickContext,
    allocation: AllocationSnapshot,
    rotation: RebalanceProposal,
) -> ExecutableTransfers:
    plan = rotation.plan
    decision = rotation.decision
    book = allocation.book
    holdings = allocation.holdings
    breaches = allocation.breaches
    limits = allocation.limits
    cfg = ctx.cfg
    sleeves = ctx.sleeves
    eff_cfg = allocation.model.eff_cfg
    actual_weights = limits.actual_weights
    internal_hlp_share = holdings.internal_hlp_share
    hlp_lockup_active = holdings.hlp_lockup_active
    exec_target_weights = rotation.bands.exec_target_weights
    derisk_blocked_payback_only = decision.derisk_blocked_payback_only
    scoped_cap_remediation_only = False
    dust_unwound_sleeves: list[str] = []
    eff_target_weights = dict(exec_target_weights)
    if (
        (breaches.soft_cap_breach or derisk_blocked_payback_only)
        and not decision.normal_rebal_due
        and not book.is_initial
    ):
        scoped_cap_remediation_only = True
        # Scope non-emergency single-sleeve cap excesses or decoupled de-risking trims strictly
        # to the breaching/degraded sleeve(s) instead of snapping unrelated alpha sleeves.
        scoped = {
            k: max(0.0, as_float(actual_weights.get(k), 0.0)) for k in sorted(set(exec_target_weights) | set(actual_weights))
        }
        freed_w = 0.0
        if holdings.cta_cap_breach and scoped.get("crisis_cta", 0.0) > eff_cfg.max_directional_weight:
            cta_cut = scoped["crisis_cta"] - eff_cfg.max_directional_weight
            scoped["crisis_cta"] = eff_cfg.max_directional_weight
            freed_w += cta_cut
        if breaches.hlp_cap_breach:
            cur_lt_hlp = (
                scoped.get("hlp_savings_reserve", 0.0) + scoped.get("spot_perp_paper", 0.0) * internal_hlp_share
            )
            excess_hlp = max(0.0, cur_lt_hlp - eff_cfg.max_hlp_reserve_weight)
            if excess_hlp > 1e-6:
                hlp_floor_sc = holdings.locked_hlp_weight if hlp_lockup_active else 0.0
                hlp_avail_sc = max(0.0, scoped.get("hlp_savings_reserve", 0.0) - hlp_floor_sc)
                take_hlp_sc = min(excess_hlp, hlp_avail_sc)
                if take_hlp_sc > 1e-6:
                    scoped["hlp_savings_reserve"] -= take_hlp_sc
                    freed_w += take_hlp_sc
                    excess_hlp -= take_hlp_sc
            if excess_hlp > 1e-6 and internal_hlp_share > 1e-6 and scoped.get("spot_perp_paper", 0.0) > 1e-6:
                sp_cut = min(scoped["spot_perp_paper"], excess_hlp / internal_hlp_share)
                scoped["spot_perp_paper"] -= sp_cut
                freed_w += sp_cut
        if breaches.xs_cluster_cap_breach and eff_cfg.max_xs_cluster_weight > 0.0:
            xs_cut = _enforce_xs_cluster_cap_on_weights(
                scoped,
                max_xs_cluster_weight=eff_cfg.max_xs_cluster_weight,
                quality_scores=_compute_shrunk_sleeve_quality_scores(sleeves),
            )
            freed_w += xs_cut
        if breaches.promoted_pool_cap_breach:
            cur_pap = max(0.0, as_float(scoped.get("promoted_alpha_pool_paper"), 0.0))
            if cur_pap > breaches.pap_grad_cap_tick + 1e-6:
                scoped["promoted_alpha_pool_paper"] = breaches.pap_grad_cap_tick
                freed_w += cur_pap - breaches.pap_grad_cap_tick
        if breaches.dd_stop_breach:
            for sk in list(scoped.keys()):
                if sk in ("tier0_lending_reserve", "hlp_savings_reserve", "hyperevm_yield_stack"):
                    continue
                cur_sk = max(0.0, as_float(scoped.get(sk), 0.0))
                if (
                    cur_sk > 0.005
                    and as_float((sleeves.get(sk) or {}).get("trailing_dd_pct")) >= cfg.sleeve_dd_stop_pct
                ):
                    tgt_sk = min(cur_sk, max(0.0, as_float(exec_target_weights.get(sk), 0.0)))
                    if cur_sk > tgt_sk + 1e-6:
                        scoped[sk] = tgt_sk
                        freed_w += cur_sk - tgt_sk
        if breaches.cusum_quarantine_breach:
            for sk in sorted(breaches.quarantined_sleeves_set):
                if sk in ("tier0_lending_reserve", "hlp_savings_reserve", "hyperevm_yield_stack"):
                    continue
                cur_sk = max(0.0, as_float(scoped.get(sk), 0.0))
                tgt_sk = min(cur_sk, max(0.0, as_float(exec_target_weights.get(sk), 0.0)))
                if cur_sk > 0.005 and cur_sk > tgt_sk + 0.005:
                    scoped[sk] = tgt_sk
                    freed_w += cur_sk - tgt_sk
        if breaches.readiness_zero_cap_breach:
            for sk in sorted(breaches.zero_cap_breach_sleeves):
                cur_sk = max(0.0, as_float(scoped.get(sk), 0.0))
                if cur_sk > 1e-6:
                    scoped[sk] = 0.0
                    freed_w += cur_sk
        if derisk_blocked_payback_only:
            for sk in sorted(decision.derisk_blocked_payback_donors):
                cur_sk = max(0.0, as_float(scoped.get(sk), 0.0))
                tgt_sk = min(cur_sk, max(0.0, as_float(plan.planned_exec_weights.get(sk), 0.0)))
                if cur_sk > tgt_sk + 1e-6:
                    scoped[sk] = tgt_sk
                    freed_w += cur_sk - tgt_sk
        if freed_w > 1e-6:
            t0_info_sc = sleeves.get("tier0_lending_reserve") or {}
            ys_cur_sc = scoped.get("hyperevm_yield_stack", 0.0)
            # Up to the stack's own target, not to its cap: above it the money pays the entry fee to be sold back.
            eff_ys_cap_sc = min(
                _effective_yield_stack_cap(eff_cfg, t0_info_sc),
                max(ys_cur_sc, as_float(exec_target_weights.get("hyperevm_yield_stack"), 0.0)),
            )
            ys_apr_sc, _ = _compute_yield_stack_blended_apr(eff_cfg, t0_info_sc, max(eff_ys_cap_sc, ys_cur_sc, 0.05))
            if (
                not ctx.reserve_blocked
                and not ctx.cb_halted
                and eff_ys_cap_sc > ys_cur_sc + 1e-6
                and bool(t0_info_sc.get("yield_stack_healthy", False))
                and ys_apr_sc > max(eff_cfg.yield_stack_min_apr_pct, allocation.cta.tier0_apr_cta)
            ):
                add_ys_sc = min(freed_w, eff_ys_cap_sc - ys_cur_sc)
                scoped["hyperevm_yield_stack"] = ys_cur_sc + add_ys_sc
                freed_w -= add_ys_sc
            if freed_w > 1e-6:
                scoped["tier0_lending_reserve"] = scoped.get("tier0_lending_reserve", 0.0) + freed_w
        t0_info_sc_p = sleeves.get("tier0_lending_reserve") or {}
        sc_caps = {
            "crisis_cta": max(0.0, float(eff_cfg.max_directional_weight)),
            "hyperevm_yield_stack": (
                max(0.0, float(eff_cfg.max_yield_stack_weight))
                if ctx.reserve_blocked
                else _effective_yield_stack_cap(eff_cfg, t0_info_sc_p)
            ),
        }
        if breaches.promoted_pool_cap_breach:
            sc_caps["promoted_alpha_pool_paper"] = breaches.pap_grad_cap_tick
        if breaches.cusum_quarantine_breach:
            for qk in breaches.quarantined_sleeves_set:
                if qk not in ("tier0_lending_reserve", "hlp_savings_reserve", "hyperevm_yield_stack"):
                    sc_caps[qk] = min(
                        max(0.0, as_float(scoped.get(qk), 0.0)),
                        max(0.0, as_float(exec_target_weights.get(qk), 0.0)),
                    )
        if breaches.readiness_zero_cap_breach:
            for zk in breaches.zero_cap_breach_sleeves:
                sc_caps[zk] = 0.0
        if derisk_blocked_payback_only:
            for dk in decision.derisk_blocked_payback_donors:
                sc_caps[dk] = min(
                    max(0.0, as_float(scoped.get(dk), 0.0)),
                    max(0.0, as_float(plan.planned_exec_weights.get(dk), 0.0)),
                )
        sc_floors = {"hlp_savings_reserve": holdings.locked_hlp_weight} if hlp_lockup_active else None
        eff_target_weights = _project_capped_simplex_weights(
            scoped,
            caps=sc_caps,
            floors=sc_floors,
            max_xs_cluster_weight=eff_cfg.max_xs_cluster_weight if breaches.xs_cluster_cap_breach else 0.0,
            xs_quality_scores=_compute_shrunk_sleeve_quality_scores(sleeves)
            if breaches.xs_cluster_cap_breach
            else None,
        )
    if ctx.cb_halted and breaches.hard_breach and not book.is_initial:
        # Never increase trading-sleeve or Yield Stack allocations while circuit breaker is halted
        for tk in _TRADING_SLEEVES:
            eff_target_weights[tk] = min(eff_target_weights.get(tk, 0.0), actual_weights.get(tk, 0.0))
        if "hyperevm_yield_stack" in eff_target_weights:
            eff_target_weights["hyperevm_yield_stack"] = min(
                eff_target_weights["hyperevm_yield_stack"], actual_weights.get("hyperevm_yield_stack", 0.0)
            )
        hlp_cap_cb = max(
            0.0, eff_cfg.max_hlp_reserve_weight - eff_target_weights.get("spot_perp_paper", 0.0) * internal_hlp_share
        )
        hlp_min_cb = actual_weights.get("hlp_savings_reserve", 0.0) if hlp_lockup_active else 0.0
        eff_target_weights["hlp_savings_reserve"] = max(
            hlp_min_cb, min(eff_target_weights.get("hlp_savings_reserve", 0.0), hlp_cap_cb)
        )
        other_sum = sum(v for k, v in eff_target_weights.items() if k != "tier0_lending_reserve")
        eff_target_weights["tier0_lending_reserve"] = round(max(0.0, 1.0 - other_sum), 4)
        eff_target_weights, _ = _apply_hlp_lockup_constraint(
            eff_target_weights,
            actual_weights,
            hlp_lockup_active=hlp_lockup_active,
            max_hlp_reserve_weight=eff_cfg.max_hlp_reserve_weight,
            internal_hlp_share=internal_hlp_share,
            locked_hlp_weight=holdings.locked_hlp_weight,
            min_crisis_cta_floor_weight=eff_cfg.min_crisis_cta_floor_weight,
            cta_active=holdings.cta_active_now,
        )
    if not book.is_initial:
        if (not breaches.hard_breach and not derisk_blocked_payback_only) or (
            breaches.soft_cap_breach and decision.normal_rebal_due
        ):
            eff_target_weights = dict(plan.planned_exec_weights)
            dust_unwound_sleeves = list(plan.planned_dust_unwinds)
        else:
            eff_target_weights, dust_unwound_sleeves = _apply_single_step_unwind_cap(
                eff_target_weights,
                actual_weights,
                max_single_step_unwind_frac=1.0,
                dust_unwind_full_threshold_weight=plan.eff_dust_unwind_threshold,
                hlp_lockup_active=hlp_lockup_active,
                locked_floor_weights={"hlp_savings_reserve": holdings.locked_hlp_weight} if hlp_lockup_active else None,
            )
            if cfg.max_rebalance_step_weight > 0.0 and not (ctx.cb_halted or breaches.reserve_floor_breach):
                breach_exempt_dec = {
                    sk
                    for sk in eff_target_weights
                    if sk not in ("tier0_lending_reserve", "hlp_savings_reserve", "hyperevm_yield_stack")
                    and (
                        (sk == "crisis_cta" and holdings.cta_cap_breach)
                        or (sk == "spot_perp_paper" and breaches.hlp_cap_breach)
                        or (sk == "promoted_alpha_pool_paper" and breaches.promoted_pool_cap_breach)
                        or (SLEEVE_RISK_CLUSTERS.get(sk) == "xs_momentum_cluster" and breaches.xs_cluster_cap_breach)
                        or (
                            cfg.enable_sleeve_dd_brake
                            and as_float((sleeves.get(sk) or {}).get("trailing_dd_pct")) >= cfg.sleeve_dd_stop_pct
                        )
                        or (breaches.cusum_quarantine_breach and sk in breaches.quarantined_sleeves_set)
                        or (breaches.readiness_zero_cap_breach and sk in breaches.zero_cap_breach_sleeves)
                    )
                }
                eff_target_weights = _apply_symmetric_step_clamp(
                    eff_target_weights,
                    cfg,
                    allocation.model,
                    holdings,
                    actual_weights,
                    exempt_decrease_keys=breach_exempt_dec,
                    skip_keys=set(dust_unwound_sleeves),
                )
        # Cap any single-step HLP inflow strictly to <= target_hlp_reserve_weight and 24h rolling inflow cap
        cur_hlp_w_rebal = max(0.0, as_float(actual_weights.get("hlp_savings_reserve"), 0.0))
        tgt_hlp_w_rebal = max(0.0, as_float(eff_target_weights.get("hlp_savings_reserve"), 0.0))
        if tgt_hlp_w_rebal > cur_hlp_w_rebal + 1e-9:
            sp_hlp_used = max(0.0, as_float(eff_target_weights.get("spot_perp_paper"), 0.0)) * internal_hlp_share
            max_hlp_target_inflow = max(
                cur_hlp_w_rebal,
                min(
                    eff_cfg.target_hlp_reserve_weight,
                    max(0.0, eff_cfg.max_hlp_reserve_weight - sp_hlp_used),
                ),
            )
            daily_capped_hlp_w = tgt_hlp_w_rebal
            if eff_cfg.max_daily_hlp_inflow_weight > 0.0:
                recent_24h_hlp_usd = sum(
                    max(0.0, as_float(t.get("amount_usd")))
                    for t in holdings.hlp_tranches
                    if isinstance(t, dict)
                    and as_int(t.get("ts_ms"), 0) > 0
                    and (ctx.ts_ms - as_int(t.get("ts_ms"), 0)) < 86_400_000
                )
                rem_daily_hlp_usd = max(
                    0.0,
                    eff_cfg.max_daily_hlp_inflow_weight * max(holdings.gross_before_rebal, 1.0) - recent_24h_hlp_usd,
                )
                daily_capped_hlp_w = cur_hlp_w_rebal + rem_daily_hlp_usd / max(holdings.gross_before_rebal, 1.0)
            capped_hlp_w = min(
                tgt_hlp_w_rebal,
                cur_hlp_w_rebal + max(0.0, eff_cfg.target_hlp_reserve_weight),
                max_hlp_target_inflow,
                daily_capped_hlp_w,
            )
            if tgt_hlp_w_rebal > capped_hlp_w + 1e-9:
                hlp_overflow_w = round(tgt_hlp_w_rebal - capped_hlp_w, 4)
                eff_target_weights["hlp_savings_reserve"] = round(capped_hlp_w, 4)
                eff_target_weights["tier0_lending_reserve"] = round(
                    eff_target_weights.get("tier0_lending_reserve", 0.0) + hlp_overflow_w, 4
                )
    elif eff_cfg.max_daily_hlp_inflow_weight > 0.0:
        init_hlp_w = max(0.0, as_float(eff_target_weights.get("hlp_savings_reserve"), 0.0))
        if init_hlp_w > eff_cfg.max_daily_hlp_inflow_weight + 1e-9:
            init_cap_w = round(eff_cfg.max_daily_hlp_inflow_weight, 4)
            eff_target_weights["hlp_savings_reserve"] = init_cap_w
            eff_target_weights["tier0_lending_reserve"] = round(
                eff_target_weights.get("tier0_lending_reserve", 0.0) + (init_hlp_w - init_cap_w), 4
            )
    budget_trim_only = False
    if limits.budget:
        # An emergency cut alone must never finance unrelated buys.
        if limits.budget_breach and not (
            decision.normal_rebal_due or breaches.hard_breach or derisk_blocked_payback_only
        ):
            eff_target_weights = dict(limits.held)
            dust_unwound_sleeves = []
            budget_trim_only = True
        eff_target_weights = limits.budget.limit(eff_target_weights, limits.held)
    return ExecutableTransfers(
        eff_target_weights=eff_target_weights,
        scoped_cap_remediation_only=scoped_cap_remediation_only,
        dust_unwound_sleeves=dust_unwound_sleeves,
        budget_trim_only=budget_trim_only,
    )
