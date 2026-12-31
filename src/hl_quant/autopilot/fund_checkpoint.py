"""Assemble the existing Autopilot state and risk telemetry contracts."""

from __future__ import annotations

import json
import math

from hl_quant.autopilot.allocation_limits import AllocationSnapshot
from hl_quant.autopilot.config import _append_parquet
from hl_quant.autopilot.fund_telemetry import AccountClose
from hl_quant.autopilot.rebalance_decision import RebalanceProposal
from hl_quant.autopilot.risk_budget import (
    coin_weights,
    loss_budget,
)
from hl_quant.autopilot.tick_inputs import TickContext, TickMarket
from hl_quant.common.io import dict_or_empty
from hl_quant.common.num import as_float, as_int
from hl_quant.hl_capital_efficiency import compute_yield_collateral_layer
from hl_quant.hl_portfolio_netting import build_autopilot_netting_snapshot
from hl_quant.portfolio.issuer_peg import IssuerPegs, without_new_money


def _record_portfolio(
    ctx: TickContext,
    allocation: AllocationSnapshot,
    rotation: RebalanceProposal,
    closing: AccountClose,
) -> None:
    """Persist the closing account and risk measures in the staged checkpoint."""
    trade = closing.trade
    gross = closing.gross
    fees = closing.fees
    risk = closing.risk
    summary = closing.summary
    ledger = closing.ledger
    constraints = closing.constraints
    quote = rotation.quote
    model = allocation.model
    book = allocation.book
    cfg = ctx.cfg
    state = ctx.state
    nav_guard_triggered = book.nav_guard_triggered
    actual_weights = gross.actual_weights
    pegs = (ctx.sleeves.get("tier0_lending_reserve") or {}).get("yield_stack_pegs") or IssuerPegs()
    state.update(
        {
            "gross_equity_usd": gross.gross_equity,
            "equity_usd": gross.gross_equity,  # Standard key for downstream analytics readers
            "net_equity_usd": fees.net_equity,
            "gross_share_price": gross.gross_share,
            "net_share_price": fees.net_share,
            "hwm_net_share_price": fees.hwm_share,
            "hwm_hurdle_share_price": round(fees.hwm_hurdle_share, 8),
            "perf_fee_hurdle_tier0": bool(cfg.perf_fee_hurdle_tier0),
            "pre_perf_net_equity_usd": round(fees.pre_perf_net, 4),
            "accrued_perf_fee_usd": fees.accrued_perf_fee_usd,
            "perf_fee_period": fees.eff_period_key,
            "perf_fee_crystallization": cfg.perf_fee_crystallization,
            "gross_return_pct": gross.gross_ret_pct,
            "net_return_pct": fees.net_ret_pct,
            "cum_mgmt_fee_usd": round(as_float(state.get("cum_mgmt_fee_usd"), 0.0) + fees.mgmt_fee_usd, 4),
            "cum_mgmt_fee_on_passive_reserves_usd": round(
                as_float(state.get("cum_mgmt_fee_on_passive_reserves_usd"), 0.0)
                + constraints.tick_mgmt_fee_passive_usd,
                4,
            ),
            "cum_perf_fee_usd": round(as_float(state.get("cum_perf_fee_usd"), 0.0) + fees.perf_fee_usd, 4),
            "weight_constraints_active": constraints.weight_constraints_active,
            "cum_rebalance_cost_usd": ledger.eff_cum_rebal_cost,
            "reconstructed_cum_rebalance_cost_usd": ledger.reconstructed_cum_rebal_cost,
            "rebalance_cost_reconciliation_adj_usd": ledger.rebal_cost_reconciliation_adj_usd,
            "bootstrap_cost_usd": round(ledger.hist_bootstrap_cost, 4),
            "cum_tier0_lending_yield_usd": summary.cum_tier0_yield,
            "cum_hlp_savings_yield_usd": summary.cum_hlp_yield,
            "cum_yield_collateral_usd": round(
                as_float(state.get("cum_yield_collateral_usd"), 0.0)
                + (0.0 if nav_guard_triggered else book.tick_yield_collateral_usd),
                4,
            ),
            "cum_margin_netting_recycle_usd": round(
                as_float(state.get("cum_margin_netting_recycle_usd"), 0.0)
                + (0.0 if nav_guard_triggered else book.tick_margin_netting_recycle_usd),
                4,
            ),
            "cum_portable_alpha_net_pnl_usd": round(
                as_float(state.get("cum_portable_alpha_net_pnl_usd"), 0.0)
                + (0.0 if nav_guard_triggered else book.tick_portable_alpha_net_pnl_usd),
                4,
            ),
            "cum_portable_alpha_opp_cost_usd": round(
                as_float(state.get("cum_portable_alpha_opp_cost_usd"), 0.0)
                + (0.0 if nav_guard_triggered else book.tick_portable_alpha_opp_cost_usd),
                4,
            ),
            "cum_portable_alpha_rebal_cost_usd": ledger.eff_cum_pa_rebal_cost,
            "cum_fee_accrual_rounding_usd": fees.cum_fee_accrual_rounding,
            "unattributed_pnl_breakdown_usd": {
                "fee_accrual_rounding_usd": round(fees.cum_fee_accrual_rounding, 2),
            },
            "tier0_lending_first_ts_ms": summary.tier0_first_ms,
            "last_tick_ms": ctx.ts_ms,
            "last_rebalance_ms": constraints.eff_last_rebal_ms,
            "last_rebalance_ts_ms": constraints.eff_last_rebal_ms,
            "hlp_last_deposit_ts_ms": trade.hlp_last_deposit_ts_ms,
            "hlp_tranches": trade.hlp_tranches,
            "cta_marks_ts_ms": (as_int(state.get("cta_marks_ts_ms"), 0) or ctx.prev_ms)
            if nav_guard_triggered
            else ctx.ts_ms,
            "observed_at_utc": ctx.obs_utc,
            "target_weights": allocation.limits.target_weights,
            "actual_weights": actual_weights,
            "look_through_hlp_weight_pct": summary.look_through_hlp_weight_pct,
            "yield_stack_weight": summary.yield_stack_weight,
            "yield_stack_apr_pct": summary.yield_stack_apr_pct,
            "yield_stack_protocol_weights": summary.ys_proto_weights,
            # Shares of the stack per issuer group that the next tick accrues on (see resolve_yield_stack_mix).
            # Cleared when the stack is empty, so a later re-entry starts from the target instead of a stale mix.
            **(
                {
                    "yield_stack_held_mix": (
                        {}
                        if as_float(gross.alloc_usd.get("hyperevm_yield_stack")) <= 0.0
                        else (
                            without_new_money(
                                book.ys_mix.fractions,
                                pegs.no_buy | pegs.closed,
                                before_usd=as_float(book.alloc_usd.get("hyperevm_yield_stack")),
                                after_usd=as_float(gross.alloc_usd.get("hyperevm_yield_stack")),
                            )
                            if book.ys_mix is not None
                            else dict_or_empty(state.get("yield_stack_held_mix"))
                        )
                    ),
                    # Instrument lot behind each held group: locked PT rate, maturity and last mark.
                    "yield_stack_held_lots": (
                        {}
                        if as_float(gross.alloc_usd.get("hyperevm_yield_stack")) <= 0.0
                        else (
                            {p: dict(lot) for p, lot in book.ys_mix.lots.items()}
                            if book.ys_mix is not None
                            else dict_or_empty(state.get("yield_stack_held_lots"))
                        )
                    ),
                    # When a broken issuer was sold: it is not bought back for a week (``portfolio.issuer_peg``).
                    **(
                        {
                            "yield_stack_stops": {
                                **dict_or_empty(state.get("yield_stack_stops")),
                                **dict.fromkeys(book.ys_mix.stopped, ctx.ts_ms),
                            }
                        }
                        if book.ys_mix is not None and book.ys_mix.stopped
                        else {}
                    ),
                    "cum_yield_stack_switch_cost_usd": round(
                        as_float(state.get("cum_yield_stack_switch_cost_usd"), 0.0)
                        + (book.ys_mix.switch_cost_usd if book.ys_mix is not None else 0.0),
                        4,
                    ),
                    **(
                        {
                            "last_yield_stack_switch": {
                                "ts_ms": ctx.ts_ms,
                                "reason": book.ys_mix.reason,
                                "switch_cost_usd": round(book.ys_mix.switch_cost_usd, 4),
                                "held_apr_pct": round(book.ys_mix.apr_pct, 4),
                            }
                        }
                        if (book.ys_mix is not None and book.ys_mix.switched)
                        else (
                            {"last_yield_stack_switch": dict(state["last_yield_stack_switch"])}
                            if isinstance(state.get("last_yield_stack_switch"), dict)
                            else {}
                        )
                    ),
                }
                if cfg.hold_yield_stack_mix
                else {}
            ),
            "treasury_pool": summary.treasury_pool_summary,
            "sleeve_allocations_usd": gross.alloc_usd,
            "last_sleeve_equities": book.last_eq_map,
            "last_sleeve_sources": book.last_sleeve_sources,
            "last_sleeve_deployed_fracs": book.last_sleeve_deployed_fracs,
            "last_sleeve_idle_yield_usd": book.last_sleeve_idle_yield_usd,
            "sleeve_cum_pnl_usd": {
                k: round(
                    as_float((state.get("sleeve_cum_pnl_usd") or {}).get(k)) + as_float(book.sleeve_tick_pnl.get(k)), 4
                )
                for k in (set(state.get("sleeve_cum_pnl_usd") or {}) | set(book.sleeve_tick_pnl) | set(gross.alloc_usd))
            },
            "sleeve_pnl_backfill_v1": True,
            "sleeve_pnl_backfill_v2": True,
            "sleeve_pnl_backfill_v3": True,
            "rebalance_reasons": dict(state.get("rebalance_reasons") or {}),
            "rebalance_skip_counts": dict(state.get("rebalance_skip_counts") or {}),
            "cum_turnover_usd": round(as_float(state.get("cum_turnover_usd")), 2),
            "sleeves": summary.sleeve_summary,
            "cta_state": allocation.cta.cta_state,
            "risk_telemetry": {
                "gross_leverage": risk.weighted_lev,
                "leverage_30d_avg": risk.lev_30d_avg,
                "leverage_30d_max": risk.lev_30d_max,
                "net_directional_exposure_pct": risk.net_dir_pct,
                "cta_directional_exposure_pct": risk.cta_dir_pct,
                "cta_net_ret_pct": round(book.cta_net_ret * 100.0, 4)
                if (not nav_guard_triggered and math.isfinite(book.cta_net_ret))
                else 0.0,
                "directional_sleeve_pct": round(actual_weights.get("crisis_cta", 0.0) * 100.0, 2),
                "tier0_reserve_pct": round(actual_weights.get("tier0_lending_reserve", 0.0) * 100.0, 2),
                "hlp_reserve_pct": round(actual_weights.get("hlp_savings_reserve", 0.0) * 100.0, 2),
                "look_through_hlp_weight_pct": summary.look_through_hlp_weight_pct,
                "yield_stack_weight": summary.yield_stack_weight,
                "yield_stack_apr_pct": summary.yield_stack_apr_pct,
                **(
                    {"yield_stack_mix": book.ys_mix.diagnostics() if book.ys_mix is not None else None}
                    if cfg.hold_yield_stack_mix
                    else {}
                ),
                "reserve_sleeve_pct": round(
                    (
                        actual_weights.get("tier0_lending_reserve", 0.0)
                        + actual_weights.get("hlp_savings_reserve", 0.0)
                        + actual_weights.get("hyperevm_yield_stack", 0.0)
                    )
                    * 100.0,
                    2,
                ),
                "tier0_lending_apr_pct": round(
                    as_float(
                        (ctx.sleeves.get("tier0_lending_reserve") or {}).get("apr_pct"),
                        cfg.default_tier0_lending_apr_pct,
                    ),
                    2,
                ),
                "hlp_reserve_apr_pct": round(
                    as_float((ctx.sleeves.get("hlp_savings_reserve") or {}).get("apr_pct"), cfg.default_hlp_apr_pct),
                    2,
                ),
                "max_weight_drift_pct": gross.post_drift_pct,
                "pre_rebalance_max_drift_pct": gross.pre_rebalance_drift_pct,
                "l1_weight_drift_pct": gross.post_l1_drift_pct,
                "pre_rebalance_l1_drift_pct": gross.pre_rebalance_l1_drift_pct,
                "rebalanced_this_tick": bool(rotation.decision.should_rebalance and not book.is_initial),
                "rebalance_reason": trade.rebal_reason,
                "tick_rebalance_cost_usd": gross.rebal_cost_usd,
                "rebalance_derisk_donors": sorted(rotation.decision.derisk_blocked_payback_donors),
                "rebalance_skip_reason": rotation.decision.rebalance_skip_reason,
                "rebalance_deadband_pct": quote.eff_deadband_pct,
                "rebalance_l1_deadband_pct": rotation.bands.effective_l1_deadband_pct,
                "rebalance_contributions": quote.payback_uncertainty_diag.get("contributions", {}),
                "expected_apr_breakdown": quote.payback_uncertainty_diag.get("expected_apr_breakdown", {}),
                **({"evidence_allocation": model.evidence_allocation} if model.evidence_allocation else {}),
                "incomplete_fee_sleeves": list(book.incomplete_fee_sleeves),
                "attributed_sleeve_fees_usd": book.attributed_cost_usd,
                "emergency_breach_triggers": allocation.breaches.emergency_breach_triggers,
                "hours_since_last_rebalance": rotation.bands.hours_since_last_rebal,
                "min_rebalance_interval_hours": cfg.min_rebalance_interval_hours,
                "est_rebalance_cost_usd": round(quote.est_rebal_cost_usd, 4),
                "est_rebalance_cost_before_netting_usd": round(
                    quote.est_naive_cost_usd + quote.est_yield_stack_cost_usd + quote.est_cta_cost_usd, 4
                ),
                "delta_expected_daily_net_carry_usd": round(quote.delta_expected_daily_net_carry_usd, 4),
                "point_delta_expected_daily_net_carry_usd": round(
                    as_float(
                        quote.payback_uncertainty_diag.get("point_delta_daily_usd"),
                        quote.delta_expected_daily_net_carry_usd,
                    ),
                    4,
                ),
                "uncertainty_adjusted_payback_active": bool(cfg.enable_uncertainty_adjusted_payback),
                "expected_7d_yield_uplift_usd": quote.expected_7d_yield_uplift_usd,
                "rebalance_payback_days_est": quote.rebalance_payback_days_est,
                "rebalance_payback_ok": bool(quote.rebal_payback_ok),
                "policy_floor_cold_start_payback_override": bool(quote.policy_floor_cold_start_payback_override),
                "hlp_lockup_active": constraints.post_hlp_lockup_active,
                "hlp_lockup_remaining_hours": constraints.post_hlp_lockup_remaining_h,
                "hlp_lockup_blocked_weight_pct": round(rotation.bands.hlp_lockup_blocked_w * 100.0, 2),
                "dust_unwound_sleeves": trade.dust_unwound_sleeves,
                "tail_sweep_usd": trade.tail_sweep_usd,
                "mgmt_fee_base_mult": round(fees.mgmt_fee_base_mult, 4),
                "hwm_hurdle_share_price": round(fees.hwm_hurdle_share, 8),
                "perf_fee_hurdle_tier0": bool(cfg.perf_fee_hurdle_tier0),
                # Fee terms published with the expected APRs so readers net the fund fees from one source.
                "mgmt_fee_annual_pct": float(cfg.mgmt_fee_annual_pct),
                "perf_fee_pct": float(cfg.perf_fee_pct),
                "venue_breakdown_usd": risk.venue_breakdown,
                "nav_guard_triggered": nav_guard_triggered,
                "nav_guard_reason": book.nav_guard_reason,
                "circuit_breaker_halted": ctx.cb_halted,
                "circuit_breaker_reason": ctx.cb_halt_reason,
                "liquidity_ladder": summary.liquidity_ladder,
                "dd_brake_actions": summary.dd_brake_actions,
                "bleeding_scaleup_blocks": allocation.limits.bleeding_scaleup_blocks,
                "dynamic_idle_floor_release": model.dynamic_idle_floor_telemetry,
                "cusum_decay_brake": model.cusum_decay_telemetry,
                "smart_autopilot": model.smart_autopilot_regime_summary,
            },
        }
    )


def _record_netting(
    market: TickMarket,
    ctx: TickContext,
    allocation: AllocationSnapshot,
    closing: AccountClose,
) -> float:
    """Finalize look-through exposures and return leverage including the portable overlay."""
    gross = closing.gross
    cta = allocation.cta
    book = allocation.book
    limits = allocation.limits
    weighted_lev = closing.risk.weighted_lev
    budget_state = limits.budget_state
    cfg = ctx.cfg
    state = ctx.state
    cta_state = cta.cta_state
    nav_guard_triggered = book.nav_guard_triggered
    pa_telemetry = gross.pa_telemetry
    pa_post_overlay_usd = gross.pa_post_overlay_usd
    active_flow_netting = closing.constraints.active_flow_netting
    # Persist post-tick Portable Alpha Overlay (computed & cost-deducted above before NAV/fees)
    cta_idle_post_for_pa = max(
        as_float(cta_state.get("idle_collateral_swept_share"), 0.0),
        1.0 - min(1.0, closing.exposure.live_cta_gross_lev * max(0.05, cfg.cta_margin_requirement_ratio)),
    )
    hwm_gross_share_pa = max(as_float(state.get("hwm_gross_share_price"), 1.0), gross.gross_share)
    state["hwm_gross_share_price"] = round(hwm_gross_share_pa, 6)
    state["portable_alpha_overlay_usd"] = pa_post_overlay_usd
    if pa_post_overlay_usd and not nav_guard_triggered:
        ov_extra_lev = sum(
            (ov_u / max(gross.gross_equity, 1.0)) * as_float((ctx.sleeves.get(ov_k) or {}).get("leverage"), 1.5)
            for ov_k, ov_u in pa_post_overlay_usd.items()
        )
        weighted_lev = round(weighted_lev + ov_extra_lev, 3)
        state["risk_telemetry"]["gross_leverage"] = weighted_lev

    try:
        netting_report = build_autopilot_netting_snapshot(
            ctx.data_root,
            state,
            state_dir=ctx.out_dir,
            now_ms=ctx.ts_ms,
            est_fee_bps=cfg.rebalance_cost_bps,
            rebalance_flow_netting=active_flow_netting,
            tier0_apr_pct=cta.tier0_apr_cta,
            overlay_alloc_usd=pa_post_overlay_usd or None,
        )
    except AttributeError:
        # Defense-in-depth when a sleeve state.json on disk has malformed non-dict positions
        netting_report = {}
    post_freed_margin = (
        max(0.0, as_float(netting_report.get("standing_freed_margin_usd"), 0.0))
        if cfg.enable_standing_margin_netting_recycle
        else 0.0
    )
    effective_post_alloc_usd = {
        k: max(0.0, as_float(gross.alloc_usd.get(k))) + pa_post_overlay_usd.get(k, 0.0)
        for k in sorted(set(gross.alloc_usd) | set(pa_post_overlay_usd))
    }
    cap_eff_post = compute_yield_collateral_layer(
        effective_post_alloc_usd,
        ctx.sleeves,
        portfolio_nav_usd=gross.gross_equity,
        cta_idle_collateral_share=cta_idle_post_for_pa,
        cta_gross_leverage=closing.exposure.live_cta_gross_lev,
        freed_hc_margin_usd=post_freed_margin,
        cfg=book.yield_collat_cfg,
    )
    if cfg.enable_portable_alpha_overlay:
        # Refresh partition check with live post_freed_margin while keeping overlay weights fixed
        pa_telemetry["recycled_hc_margin_usd"] = round(cap_eff_post.recycled_hc_margin_usd, 2)
        pa_telemetry["net_margin_util_pct"] = round(cap_eff_post.margin_utilization_pct, 2)
        pa_telemetry["net_stressed_mmr_x"] = round(cap_eff_post.stressed_mmr_coverage_x, 2)
    pa_telemetry["tick_overlay_net_pnl_usd"] = round(
        0.0 if nav_guard_triggered else book.tick_portable_alpha_net_pnl_usd, 4
    )
    pa_telemetry["tick_overlay_opp_cost_usd"] = round(
        0.0 if nav_guard_triggered else book.tick_portable_alpha_opp_cost_usd, 4
    )
    pa_telemetry["tick_overlay_rebal_cost_usd"] = round(0.0 if nav_guard_triggered else gross.overlay_rebal_cost_usd, 4)
    pa_telemetry["tick_overlay_turnover_usd"] = round(0.0 if nav_guard_triggered else gross.overlay_turnover_usd, 2)
    pa_telemetry["tick_overlay_exec_notional_usd"] = round(
        0.0 if nav_guard_triggered else gross.overlay_exec_notional_usd, 2
    )
    pa_telemetry["cum_overlay_net_pnl_usd"] = round(as_float(state.get("cum_portable_alpha_net_pnl_usd"), 0.0), 4)
    pa_telemetry["cum_overlay_opp_cost_usd"] = round(as_float(state.get("cum_portable_alpha_opp_cost_usd"), 0.0), 4)
    pa_telemetry["cum_overlay_rebal_cost_usd"] = round(as_float(state.get("cum_portable_alpha_rebal_cost_usd"), 0.0), 4)
    # Persist live valuation checkpoints only for the guarded fund and forward trials.
    if not nav_guard_triggered and market.xs_marks is not None:
        state["xs_valuation_marks"] = market.xs_marks
        # The earlier ledger blended fees and signed funding. Freeze that
        # balance before the first accepted tick, outside the turnover stress.
        if "cum_turnover_cost_usd" not in cta_state:
            cta_state["legacy_net_cost_usd"] = cta.prior_cta_net_cost
        turnover_fee = book.cta_turnover_usd
        cta_state["cum_turnover_cost_usd"] = round(as_float(cta_state.get("cum_turnover_cost_usd")) + turnover_fee, 6)
    if ctx.risk_policy:
        if limits.budget:
            budget_state = loss_budget(
                budget_state,
                now_ms=ctx.ts_ms,
                prev_net=ctx.prev_net,
                marked_net=closing.fees.net_equity,
                policy=ctx.risk_policy,
            )
            # The overlay holds the same coins as the physical weights, so it counts in the coin and net delta.
            final_weights = {
                key: (gross.alloc_usd.get(key, 0.0) + gross.pa_post_overlay_usd.get(key, 0.0))
                / max(closing.fees.net_equity, 1.0)
                for key in {*gross.alloc_usd, *gross.pa_post_overlay_usd}
            }
            net_coins = coin_weights(final_weights, limits.budget.exposures)
            budget_state["max_coin_pct"] = round(100 * max(map(abs, net_coins.values()), default=0.0), 6)
            budget_state["forced_reduction"] = limits.budget_breach
            budget_state["coin_limit_pct"] = 100 * ctx.risk_policy.coin_cap
            if ctx.risk_policy.coin_risk_cap > 0.0:
                risks = {c: abs(d) * limits.budget.coin_risk.daily_vol(c) for c, d in net_coins.items() if d}
                worst = max(risks, key=risks.__getitem__, default="")
                budget_state["max_coin_risk"] = worst
                budget_state["max_coin_risk_pct"] = round(100 * risks.get(worst, 0.0), 6)
                budget_state["coin_risk_limit_pct"] = 100 * ctx.risk_policy.coin_risk_cap
            wanted = [key for key, weight in allocation.model.target_weights.items() if weight > 0.0]
            if unmeasured := limits.budget.unmeasured(wanted):  # the allocator wants them, the limits cannot count them
                budget_state["unmeasured_sleeves"] = unmeasured
            budget_state["xs_limit_pct"] = 100 * ctx.risk_policy.xs_cap
            budget_state["net_delta_pct"] = round(100 * sum(net_coins.values()), 6)
            budget_state["net_delta_limit_pct"] = 100 * ctx.risk_policy.net_delta_cap
            budget_state["cta_limit_pct"] = round(100 * min(ctx.risk_policy.cta_cap, allocation.model.eff_cfg.max_directional_weight), 6)
        state["risk_telemetry"]["loss_budget"] = budget_state
    state["risk_telemetry"]["portable_alpha"] = pa_telemetry
    state["risk_telemetry"]["promoted_alpha_pool_graduation"] = {
        **allocation.breaches.pap_grad_tick,
        "autopilot_actual_weight_pct": round(gross.actual_weights.get("promoted_alpha_pool_paper", 0.0) * 100.0, 2),
        "autopilot_target_weight_pct": round(limits.target_weights.get("promoted_alpha_pool_paper", 0.0) * 100.0, 2),
    }
    state["risk_telemetry"]["capital_efficiency"] = {
        **cap_eff_post.to_dict(),
        "yield_bearing_margin_enabled": bool(cfg.enable_yield_bearing_margin_collateral),
        "standing_margin_netting_recycle_enabled": bool(cfg.enable_standing_margin_netting_recycle),
        "tick_yield_collateral_usd": round(0.0 if nav_guard_triggered else book.tick_yield_collateral_usd, 4),
        "tick_margin_netting_recycle_usd": round(
            0.0 if nav_guard_triggered else book.tick_margin_netting_recycle_usd, 4
        ),
    }
    state["risk_telemetry"]["netting_efficiency_pct"] = netting_report.get("netting_efficiency_pct", 0.0)
    state["risk_telemetry"]["netted_notional_usd"] = netting_report.get("netted_notional_usd", 0.0)
    state["risk_telemetry"]["matched_internal_volume_usd"] = netting_report.get("matched_internal_volume_usd", 0.0)
    state["risk_telemetry"]["net_delta_vector"] = netting_report.get("net_delta_vector", {})
    state["risk_telemetry"]["netting_fee_savings_usd"] = netting_report.get("estimated_fee_savings_usd", 0.0)
    state["risk_telemetry"]["pretrade_netting_efficiency_pct"] = netting_report.get(
        "pretrade_netting_efficiency_pct", 0.0
    )
    state["risk_telemetry"]["pretrade_estimated_fee_savings_usd"] = netting_report.get(
        "pretrade_estimated_fee_savings_usd", 0.0
    )
    state["risk_telemetry"]["standing_freed_margin_usd"] = netting_report.get("standing_freed_margin_usd", 0.0)
    state["risk_telemetry"]["standing_margin_recycle_apr_pct"] = netting_report.get(
        "standing_margin_recycle_apr_pct", 0.0
    )
    state["risk_telemetry"]["rebalance_flow_netting_efficiency_pct"] = round(
        as_float(active_flow_netting.get("netting_efficiency_pct")), 2
    )
    state["risk_telemetry"]["rebalance_flow_netted_notional_usd"] = round(
        as_float(active_flow_netting.get("netted_notional_usd")), 2
    )
    state["risk_telemetry"]["rebalance_flow_matched_internal_volume_usd"] = round(
        as_float(
            active_flow_netting.get("matched_internal_volume_usd"),
            as_float(active_flow_netting.get("matched_one_way_notional_usd")),
        ),
        2,
    )
    state["risk_telemetry"]["rebalance_flow_netting_fee_savings_usd"] = round(
        closing.trade.rebal_flow_netting_savings_usd, 4
    )

    from hl_quant.common.build_info import compute_config_hash, current_build_sha

    state["build_sha"] = current_build_sha()
    state["config_hash"] = compute_config_hash(ctx.epoch_config)
    # Retain last_target_weights baseline across deferred ticks until a rebalance executes;
    # only initialize once for legacy states that lack the baseline.
    if not isinstance(state.get("last_target_weights"), dict):
        state["last_target_weights"] = {k: round(float(v), 6) for k, v in gross.actual_weights.items()}
    if not isinstance(state.get("last_post_rebal_weights"), dict):
        state["last_post_rebal_weights"] = {k: round(float(v), 6) for k, v in gross.actual_weights.items()}
    return weighted_lev


def _append_tick_row(
    ctx: TickContext,
    allocation: AllocationSnapshot,
    rotation: RebalanceProposal,
    closing: AccountClose,
    weighted_lev: float,
    *,
    reserve_paused: bool,
) -> None:
    """Append the matching row before the checkpoint is atomically published."""
    gross = closing.gross
    fees = closing.fees
    book = allocation.book
    guard = dict_or_empty(ctx.state["risk_telemetry"].get("reserve_guard"))
    reserve_fields = {
        "reserve_guard_reason": guard.get("reason"),
        "reserve_peg_observed_ms": guard.get("observed_ms"),
        "reserve_accrual_paused": reserve_paused,
        "yield_stack_apr_pct": closing.summary.yield_stack_apr_pct,
        "yield_stack_pnl_usd": round(book.sleeve_tick_pnl.get("hyperevm_yield_stack", 0.0), 6),
    } if guard else {}
    # Both the journal and the checkpoint remain private until the fund commit.
    _append_parquet(
        ctx.ticks_path,
        [
            {
                "tick_ms": ctx.ts_ms,
                "observed_at_utc": ctx.obs_utc,
                "equity_usd": gross.gross_equity,
                "net_equity_usd": fees.net_equity,
                "gross_share_price": gross.gross_share,
                "net_share_price": fees.net_share,
                "gross_return_pct": gross.gross_ret_pct,
                "net_return_pct": fees.net_ret_pct,
                "gross_leverage": weighted_lev,
                "net_directional_exposure_pct": closing.risk.net_dir_pct,
                "cta_directional_exposure_pct": closing.risk.cta_dir_pct,
                "cta_net_ret_pct": round(book.cta_net_ret * 100.0, 4)
                if (not book.nav_guard_triggered and math.isfinite(book.cta_net_ret))
                else 0.0,
                "max_weight_drift_pct": gross.post_drift_pct,
                "pre_rebalance_max_drift_pct": gross.pre_rebalance_drift_pct,
                "rebalanced": bool(rotation.decision.should_rebalance and not book.is_initial),
                "rebalance_cost_usd": gross.rebal_cost_usd,
                "fund_mgmt_fee_usd": round(fees.mgmt_fee_usd, 6),
                "fund_crystallized_fee_usd": round(fees.perf_fee_usd, 6),
                "fund_cta_turnover_usd": round(book.cta_turnover_usd, 6),
                "fund_sleeve_fees_usd": book.attributed_cost_usd,
                "fund_fee_coverage_complete": not book.nav_guard_triggered and not book.incomplete_fee_sleeves,
                "overlay_rebal_cost_usd": round(closing.ledger.tick_overlay_rebal_cost, 4),
                # What each sleeve earned this tick; the window P&L of ``/autopilot/attribution`` sums it.
                "sleeve_pnl_json": json.dumps({k: v for k, v in sorted(book.sleeve_tick_pnl.items()) if v}),
                "tier0_lending_apr_pct": round(allocation.cta.tier0_apr_cta, 4),
                **reserve_fields,
                "nav_guard_triggered": book.nav_guard_triggered,
                "build_sha": ctx.state["build_sha"],
                "config_hash": ctx.state["config_hash"],
            }
        ],
    )
