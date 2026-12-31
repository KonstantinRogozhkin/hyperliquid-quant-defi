"""Book actual portfolio transfers, fees and vault tranches in the staged ledger."""

from __future__ import annotations

import json
from collections.abc import Collection
from dataclasses import dataclass
from typing import Any

from hl_quant.autopilot.allocation_limits import AllocationSnapshot
from hl_quant.autopilot.config import _append_parquet
from hl_quant.autopilot.execution_targets import ExecutableTransfers, _execution_targets
from hl_quant.autopilot.expected_returns import compute_rebalance_expected_daily_carry_usd
from hl_quant.autopilot.rebalance_decision import RebalanceProposal
from hl_quant.autopilot.sleeve_quality import _sleeve_health_baseline_equity_usd
from hl_quant.autopilot.tick_inputs import TickContext
from hl_quant.autopilot.weights import _build_projection_caps
from hl_quant.autopilot.yield_stack import _compute_yield_stack_blended_apr, _effective_yield_stack_cap
from hl_quant.common.num import as_float, as_int
from hl_quant.hl_portfolio_netting import compute_rebalance_flow_netting
from hl_quant.portfolio.projection import (
    _allocate_exact_usd,
    _project_capped_simplex_weights,
)
from hl_quant.portfolio.sleeve_trades import (
    TAIL_SWEEP_TRIGGER,
    book_sleeve_trades,
    is_regime_shift,
    rotation_shift_pct,
    traded_within,
)


@dataclass(frozen=True, slots=True)
class BookedTransfers:
    """Final holdings and costs after a full rebalance, a residual sweep or a skipped trade."""

    alloc_usd: dict[str, float]
    actual_weights: dict[str, float]
    hlp_tranches: list[dict[str, Any]]
    hlp_last_deposit_ts_ms: int
    rebal_cost_usd: float
    rebal_reason: str
    tail_sweep_usd: float
    dust_unwound_sleeves: list[str]
    actual_flow_netting: dict[str, Any]
    rebal_flow_netting_savings_usd: float


@dataclass(frozen=True, slots=True)
class ExecutionQuote:
    """Realized costs of the actual transfers after risk controls."""

    rebal_turnover: float
    rebal_cost_usd: float
    actual_flow_netting: dict[str, Any]
    rebal_flow_netting_savings_usd: float


def _price_execution(
    ctx: TickContext,
    allocation: AllocationSnapshot,
    rotation: RebalanceProposal,
    orders: ExecutableTransfers,
) -> ExecutionQuote:
    costs = rotation.costs
    limits = allocation.limits
    eff_target_weights = orders.eff_target_weights
    actual_flow_netting = rotation.quote.flow_netting
    rebal_turnover = 0.5 * sum(
        abs(eff_target_weights[k] - limits.actual_weights.get(k, 0.0)) for k in eff_target_weights
    )
    if allocation.book.is_initial:
        # Bootstrap turnover into trading sleeves (sized off full initial gross capital; optionally
        # scaled by deployed_frac in prod so flat sleeves do not pay phantom entry fees).
        # HLP, Yield Stack & Tier-0 lending are vault/lending deposits; CTA entry cost was charged above.
        boot_cost = sum(
            ctx.prev_gross
            * w
            * (
                costs.traded_notional_per_usd(k, w, 0.0)
                if ctx.cfg.scale_bootstrap_by_deployed_frac
                else 1.0
            )
            * (costs.bps(k) / 1e4)
            for k, w in eff_target_weights.items()
            if k not in costs.reserves
        )
        rebal_cost_usd = round(
            boot_cost + costs.yield_stack_flow_cost_usd(eff_target_weights, {}, ctx.prev_gross), 4
        )
        rebal_flow_netting_savings_usd = 0.0
    else:
        # HLP/lending transfers and undeployed flat-sleeve cash carry 0 bps trading fee; CTA turnover inside its
        # weights is already charged separately via cta_cost_ret, a change of its capital is added below.
        raw_rebal_cost = costs.trading_cost_usd(
            eff_target_weights, limits.actual_weights, allocation.holdings.gross_before_rebal
        )
        try:
            eff_target_alloc = {k: allocation.holdings.gross_before_rebal * w for k, w in eff_target_weights.items()}
            actual_flow_netting = compute_rebalance_flow_netting(
                ctx.data_root,
                prev_alloc_usd=allocation.book.alloc_usd,
                target_alloc_usd=eff_target_alloc,
                cta_state={"weights": allocation.cta.cta_snap["weights"]},
                prev_cta_state=allocation.cta.cta_state,
                est_fee_bps=ctx.cfg.rebalance_cost_bps,
            )
        except Exception:
            actual_flow_netting = rotation.quote.flow_netting
        rebal_flow_netting_savings_usd = costs.netting_savings(
            naive_cost_usd=raw_rebal_cost,
            tgt_w=eff_target_weights,
            act_w=limits.actual_weights,
            netting_doc=actual_flow_netting,
        )
        rebal_cost_usd = round(
            max(0.0, raw_rebal_cost - rebal_flow_netting_savings_usd)
            + costs.yield_stack_flow_cost_usd(
                eff_target_weights, limits.actual_weights, allocation.holdings.gross_before_rebal
            )
            + costs.cta_flow_cost_usd(
                eff_target_weights, limits.actual_weights, allocation.holdings.gross_before_rebal
            ),
            4,
        )
    return ExecutionQuote(
        rebal_turnover=rebal_turnover,
        rebal_cost_usd=rebal_cost_usd,
        actual_flow_netting=actual_flow_netting,
        rebal_flow_netting_savings_usd=rebal_flow_netting_savings_usd,
    )


def _allocate_around_frozen(
    equity: float, weights: dict[str, float], before: dict[str, float], frozen: Collection[str]
) -> dict[str, float]:
    """Exact dollars for ``weights``. A frozen book keeps its own to the cent; the others share the costs."""
    total = sum(w for k, w in weights.items() if k not in frozen)
    if not frozen or total <= 0.0:
        return _allocate_exact_usd(equity, weights)
    kept = {k: as_float(before.get(k)) for k in weights if k in frozen}
    traded = {k: w / total for k, w in weights.items() if k not in frozen}
    return {**dict.fromkeys(weights, 0.0), **_allocate_exact_usd(equity - sum(kept.values()), traded), **kept}


def _book_rebalance(
    ctx: TickContext,
    allocation: AllocationSnapshot,
    rotation: RebalanceProposal,
) -> BookedTransfers:
    """Settle a rebalance, update deposit tranches and record the executed rotation."""
    bands = rotation.bands
    quote = rotation.quote
    cta = allocation.cta
    model = allocation.model
    book = allocation.book
    holdings = allocation.holdings
    breaches = allocation.breaches
    limits = allocation.limits
    actual_weights = limits.actual_weights
    alloc_usd = book.alloc_usd
    hlp_tranches = holdings.hlp_tranches
    hlp_last_deposit_ts_ms = holdings.hlp_last_deposit_ts_ms
    ts_ms = ctx.ts_ms
    state = ctx.state
    orders = _execution_targets(ctx, allocation, rotation)
    fill = _price_execution(ctx, allocation, rotation, orders)
    eff_target_weights = orders.eff_target_weights
    rebal_reason = ""
    prev_hlp_usd_before_rebal = as_float(alloc_usd.get("hlp_savings_reserve"))
    if book.is_initial:
        base_eq = max(ctx.prev_gross - fill.rebal_cost_usd, 1.0)
        alloc_usd = _allocate_exact_usd(base_eq, eff_target_weights)
        if book.cta_entry_cost > 0 and "crisis_cta" in alloc_usd:
            alloc_usd["crisis_cta"] = round(max(0.0, alloc_usd["crisis_cta"] - book.cta_entry_cost), 4)
        post_eq = sum(alloc_usd.values())
        hlp_dep_init = as_float(alloc_usd.get("hlp_savings_reserve"))
        if hlp_dep_init > 1e-6:
            hlp_last_deposit_ts_ms = ts_ms
            hlp_tranches = [{"ts_ms": ts_ms, "amount_usd": round(hlp_dep_init, 4)}]
    else:
        post_eq = max(holdings.gross_before_rebal - fill.rebal_cost_usd, 1.0)

        def _allocate_with_pinned_hlp(pinned_usd: float) -> tuple[dict[str, float], dict[str, float]]:
            pinned_w = min(1.0, max(0.0, pinned_usd / max(post_eq, 1.0)))
            rem_eq = max(0.0, post_eq - pinned_usd)
            proj_caps = _build_projection_caps(
                eff_target_weights,
                ctx.sleeves,
                cfg=model.eff_cfg,
                internal_hlp_share=holdings.internal_hlp_share,
                cusum_budget_scales=breaches.cusum_budget_scales_tick,
            )
            proj_w = _project_capped_simplex_weights(
                {**eff_target_weights, "hlp_savings_reserve": pinned_w},
                caps=proj_caps,
                floors={"hlp_savings_reserve": pinned_w, **{k: eff_target_weights[k] for k in ctx.frozen_books}},
                fixed_keys={"hlp_savings_reserve", *ctx.frozen_books},
                max_xs_cluster_weight=model.eff_cfg.max_xs_cluster_weight,
            )
            if limits.budget:
                proj_w = limits.budget.limit(proj_w, {**limits.held, "hlp_savings_reserve": pinned_w})
            other_w = {k: max(0.0, float(v)) for k, v in proj_w.items() if k != "hlp_savings_reserve"}
            other_sum = sum(other_w.values())
            if rem_eq > 0.0 and other_sum > 0.0:
                norm_other = {k: v / other_sum for k, v in other_w.items()}
                out_usd = _allocate_around_frozen(rem_eq, norm_other, book.alloc_usd, ctx.frozen_books)
            else:
                out_usd = {k: 0.0 for k in other_w}
            out_usd["hlp_savings_reserve"] = pinned_usd
            return out_usd, proj_w

        if (
            holdings.hlp_lockup_active
            and as_float(limits.target_weights.get("hlp_savings_reserve"))
            < actual_weights.get("hlp_savings_reserve", 0.0)
            and holdings.locked_hlp_usd >= prev_hlp_usd_before_rebal - 1e-2
        ):
            # Hold locked HLP at its exact pre-rebalance USD balance so 4dp weight rounding
            # never synthesizes a tiny deposit that would falsely restart the 96h vault lockup.
            pinned_hlp_usd = round(min(post_eq, max(0.0, prev_hlp_usd_before_rebal)), 2)
            alloc_usd, eff_target_weights = _allocate_with_pinned_hlp(pinned_hlp_usd)
        else:
            alloc_usd = _allocate_around_frozen(post_eq, eff_target_weights, book.alloc_usd, ctx.frozen_books)
            if holdings.hlp_lockup_active and holdings.locked_hlp_usd > 0.0:
                locked_floor_usd = min(post_eq, holdings.locked_hlp_usd)
                if as_float(alloc_usd.get("hlp_savings_reserve")) < locked_floor_usd - 1e-4:
                    pinned_hlp_usd = round(min(post_eq, max(locked_floor_usd, 0.0)), 2)
                    alloc_usd, eff_target_weights = _allocate_with_pinned_hlp(pinned_hlp_usd)
    before_weights_snap = dict(actual_weights)
    actual_weights = dict(eff_target_weights)
    rebal_optimizer_target_jump_pct, rebal_market_nav_drift_pct = rotation_shift_pct(
        state,
        before_weights_snap,
        eff_target_weights,
        target_jump_pct=limits.optimizer_target_jump_pct,
        nav_drift_pct=holdings.market_nav_drift_pct,
    )
    state["last_target_weights"] = {k: round(float(v), 6) for k, v in actual_weights.items()}
    state["last_post_rebal_weights"] = {k: round(float(v), 6) for k, v in actual_weights.items()}
    if not book.is_initial:
        new_hlp_usd = as_float(alloc_usd.get("hlp_savings_reserve"))
        if new_hlp_usd > prev_hlp_usd_before_rebal + holdings.hlp_dust_usd:
            added_hlp_usd = round(new_hlp_usd - prev_hlp_usd_before_rebal, 4)
            hlp_tranches.append({"ts_ms": ts_ms, "amount_usd": added_hlp_usd})
            hlp_last_deposit_ts_ms = ts_ms
        elif new_hlp_usd > prev_hlp_usd_before_rebal + 1e-2 and hlp_tranches:
            # Absorb sub-0.05% NAV rounding dust into the oldest tranche without starting a false 96h lockup
            oldest_tr_idx = min(range(len(hlp_tranches)), key=lambda i: hlp_tranches[i]["ts_ms"])
            hlp_tranches[oldest_tr_idx]["amount_usd"] = round(
                hlp_tranches[oldest_tr_idx]["amount_usd"] + (new_hlp_usd - prev_hlp_usd_before_rebal),
                4,
            )
        elif new_hlp_usd < prev_hlp_usd_before_rebal - 1e-2:
            withdraw_rem = prev_hlp_usd_before_rebal - new_hlp_usd
            # FIFO withdrawal: unlocked tranches first (oldest-first), then oldest locked if forced
            unlocked_idx = [
                i
                for i, t in enumerate(hlp_tranches)
                if holdings.hlp_lockup_ms <= 0 or (ts_ms - t["ts_ms"]) >= holdings.hlp_lockup_ms
            ]
            locked_idx = [i for i in range(len(hlp_tranches)) if i not in unlocked_idx]
            for idx in unlocked_idx + locked_idx:
                if withdraw_rem <= 1e-6:
                    break
                take_tr = min(withdraw_rem, hlp_tranches[idx]["amount_usd"])
                hlp_tranches[idx]["amount_usd"] = round(hlp_tranches[idx]["amount_usd"] - take_tr, 4)
                withdraw_rem -= take_tr
            hlp_tranches = [t for t in hlp_tranches if t["amount_usd"] > 1e-4]
            if not hlp_tranches:
                hlp_last_deposit_ts_ms = 0
        state["rebalances_count"] = as_int(state.get("rebalances_count"), 0) + 1
        # A scoped single-sleeve cap cut (e.g. CUSUM quarantine) or a paper risk-budget trim of held
        # weights leaves the planned targets unexecuted, so preserve the portfolio-wide cooldown clock
        # instead of locking out the next planned rebalance for another window. Coin-limit trims fire
        # every few hours as prices drift, which would otherwise starve planned rebalances indefinitely.
        risk_cut_only = orders.scoped_cap_remediation_only or orders.budget_trim_only
        if not (risk_cut_only and bands.last_rebal_ms > 0):
            state["last_rebalance_ms"] = ts_ms
            state["last_rebalance_ts_ms"] = ts_ms
        state["last_rebalance_deltas"] = {
            k: round(eff_target_weights.get(k, 0.0) - before_weights_snap.get(k, 0.0), 6)
            for k in (set(eff_target_weights) | set(before_weights_snap))
        }
        state["sleeve_trade_ms"] = book_sleeve_trades(
            rotation.decision.recent_trades, state["last_rebalance_deltas"], ts_ms=ts_ms, trim=risk_cut_only
        )
        if limits.budget_breach:
            rebal_reason = "paper_risk_budget"
        elif breaches.hard_breach:
            rebal_reason = "hard_limit_breach"
        elif rotation.decision.risk_cut_reason:
            rebal_reason = rotation.decision.risk_cut_reason
        elif bands.max_drift_pct >= ctx.cfg.rebalance_deadband_pct:
            rebal_reason = f"deadband_drift({bands.max_drift_pct:.2f}%)"
        elif bands.is_reserve_to_alpha and not 0.0 < bands.effective_l1_deadband_pct <= bands.l1_drift_pct:
            # Idle Tier-0 moves into the sleeves on a narrower band of its own.
            rebal_reason = f"reserve_to_alpha_drift({bands.max_drift_pct:.2f}%)"
        else:
            rebal_reason = f"deadband_l1_drift({bands.l1_drift_pct:.2f}%)"
        protective = breaches.hard_breach or limits.budget_breach or bool(rotation.decision.risk_cut_reason)
        canon_rebal_reason = "cap_breach" if protective else "weight_drift"
        rebal_reasons_map = dict(state.get("rebalance_reasons") or {})
        rebal_reasons_map[canon_rebal_reason] = as_int(rebal_reasons_map.get(canon_rebal_reason), 0) + 1
        state["rebalance_reasons"] = rebal_reasons_map
        turnover_usd = round(holdings.gross_before_rebal * fill.rebal_turnover, 2)
        state["cum_turnover_usd"] = round(as_float(state.get("cum_turnover_usd")) + turnover_usd, 2)

        rebal_delta_daily_exp, _ = compute_rebalance_expected_daily_carry_usd(
            before_weights_snap,
            eff_target_weights,
            ctx.sleeves,
            gross_equity_usd=holdings.gross_before_rebal,
            cfg=ctx.cfg,
            tier0_apr_pct=cta.tier0_apr_cta,
        )
        rebal_expected_7d_uplift_usd = round(rebal_delta_daily_exp * 7.0, 4)

        from hl_quant.common.build_info import compute_config_hash, current_build_sha

        ap_sha = current_build_sha()
        ap_cfg_hash = compute_config_hash(ctx.epoch_config)
        if breaches.hard_breach:
            rebal_trigger_reason = "hard_limit_breach"
        elif risk_cut_only:
            # A cut by a limit is not a shift of the model's targets: marked as one, it would hold up the next
            # planned rebalance for a day.
            rebal_trigger_reason = "paper_risk_budget" if protective else "drift_band_breach"
        elif is_regime_shift(
            rebal_optimizer_target_jump_pct, rebal_market_nav_drift_pct, deadband_pct=ctx.cfg.rebalance_deadband_pct
        ):
            rebal_trigger_reason = "regime_shift"
            if ctx.cfg.enable_regime_shift_guard:
                ctx.state["last_regime_shift_ms"] = ts_ms
        else:
            rebal_trigger_reason = "drift_band_breach"
        _append_parquet(
            ctx.rebal_path,
            [
                {
                    "tick_ms": ts_ms,
                    "observed_at_utc": ctx.obs_utc,
                    "reason": rebal_reason,
                    "trigger_reason": rebal_trigger_reason,
                    "max_drift_pct": bands.max_drift_pct,
                    "market_nav_drift_pct": rebal_market_nav_drift_pct,
                    "optimizer_target_jump_pct": rebal_optimizer_target_jump_pct,
                    "expected_7d_yield_uplift_usd": rebal_expected_7d_uplift_usd,
                    "delta_expected_daily_net_carry_usd": round(quote.delta_expected_daily_net_carry_usd, 4),
                    "rebalance_payback_days_est": quote.rebalance_payback_days_est,
                    "policy_floor_cold_start_payback_override": bool(quote.policy_floor_cold_start_payback_override),
                    "hlp_lockup_remaining_hours": holdings.pre_rebal_hlp_lockup_remaining_h,
                    "hlp_locked_weight_before": round(holdings.locked_hlp_weight, 6),
                    "netting_fee_savings_usd": round(fill.rebal_flow_netting_savings_usd, 4),
                    "turnover_pct": round(fill.rebal_turnover * 100.0, 2),
                    "turnover_usd": turnover_usd,
                    "cost_usd": fill.rebal_cost_usd,
                    "gross_equity_usd": round(post_eq, 2),
                    "build_sha": ap_sha,
                    "config_hash": ap_cfg_hash,
                    "before_weights_json": json.dumps(before_weights_snap, sort_keys=True),
                    "after_weights_json": json.dumps(actual_weights, sort_keys=True),
                    **(limits.budget.broken_limit(limits.held) if limits.budget and limits.budget_breach else {}),
                }
            ],
        )
    return BookedTransfers(
        alloc_usd=alloc_usd,
        actual_weights=actual_weights,
        hlp_tranches=hlp_tranches,
        hlp_last_deposit_ts_ms=hlp_last_deposit_ts_ms,
        rebal_cost_usd=fill.rebal_cost_usd,
        rebal_reason=rebal_reason,
        tail_sweep_usd=0.0,
        dust_unwound_sleeves=orders.dust_unwound_sleeves,
        actual_flow_netting=fill.actual_flow_netting,
        rebal_flow_netting_savings_usd=fill.rebal_flow_netting_savings_usd,
    )


def _book_residuals(
    ctx: TickContext,
    allocation: AllocationSnapshot,
    rotation: RebalanceProposal,
) -> BookedTransfers:
    """Sweep eligible dust only when normal risk mode permits a transfer."""
    costs = rotation.costs
    book = allocation.book
    holdings = allocation.holdings
    breaches = allocation.breaches
    limits = allocation.limits
    # A copy: ``shares_after_transfer`` compares the stack after the sweep with the one marked before it.
    alloc_usd = dict(book.alloc_usd)
    actual_weights = limits.actual_weights
    hlp_tranches = holdings.hlp_tranches
    hlp_last_deposit_ts_ms = holdings.hlp_last_deposit_ts_ms
    eff_cfg = allocation.model.eff_cfg
    gross_before_rebal = holdings.gross_before_rebal
    rebal_cost_usd = 0.0
    rebal_reason = ""
    tail_sweep_usd = 0.0
    dust_unwound_sleeves: list[str] = []
    actual_flow_netting: dict[str, Any] = rotation.quote.flow_netting
    rebal_flow_netting_savings_usd = rotation.quote.est_flow_netting_savings_usd
    if (
        not ctx.reserve_blocked
        and not ctx.stop_only
        and not book.nav_guard_triggered
        and not book.is_initial
        and (not limits.budget or limits.budget.mode == "normal")
    ):
        # Unwind genuine zero-target residual dust sleeves (including <=8% zero-capped/underwater/flat residuals)
        # in a single step while NEVER ping-pong liquidating a healthy active sleeve with open positions (e.g. hip3)
        # that was recently bought or sits at >2.5% weight during a skipped/cooldown tick.
        dust_keys: list[tuple[str, float]] = []
        for dk, dv in list(alloc_usd.items()):
            dv_f = max(0.0, as_float(dv))
            if dv_f <= 1.0 or dk == "tier0_lending_reserve":
                continue
            if dk == "hlp_savings_reserve" and holdings.hlp_lockup_active:
                continue
            tgt_d = as_float(limits.target_weights.get(dk), 0.0)
            act_d = dv_f / max(gross_before_rebal, 1.0)
            if tgt_d > 1e-6 or act_d <= 0.001:
                continue
            s_inf_dk = ctx.sleeves.get(dk) or {}
            is_zero_capped_dk = (
                as_float(breaches.tick_hard_caps.get(dk), 1.0) <= 1e-6
                or dk in breaches.quarantined_sleeves_set
                or dk in breaches.zero_cap_breach_sleeves
            )
            if (
                not is_zero_capped_dk
                and traded_within(rotation.decision.recent_trades.get(dk, {}), "buy", ctx.ts_ms, 12.0)
            ):
                continue
            base_eq_dk = _sleeve_health_baseline_equity_usd(
                s_inf_dk, as_float(s_inf_dk.get("starting_capital_usd"), 0.0)
            )
            underwater_dk = base_eq_dk > 0.0 and as_float(s_inf_dk.get("equity_usd"), base_eq_dk) < base_eq_dk * 0.999
            flat_dk = as_int(s_inf_dk.get("positions_count"), 0) == 0
            eff_offcycle_dust_thresh = (
                rotation.plan.eff_dust_unwind_threshold
                if (is_zero_capped_dk or underwater_dk or flat_dk)
                else min(rotation.plan.eff_dust_unwind_threshold, 0.025)
            )
            if act_d < eff_offcycle_dust_thresh:
                dust_keys.append((dk, dv_f))
        if dust_keys:
            hlp_apr_t = as_float(
                (ctx.sleeves.get("hlp_savings_reserve") or {}).get("apr_pct"), ctx.cfg.default_hlp_apr_pct
            )
            direct_hlp_cap_t = min(
                eff_cfg.target_hlp_reserve_weight,
                max(
                    0.0,
                    eff_cfg.max_hlp_reserve_weight
                    - actual_weights.get("spot_perp_paper", 0.0) * holdings.internal_hlp_share,
                ),
            )
            hlp_room_usd = max(
                0.0,
                (direct_hlp_cap_t - actual_weights.get("hlp_savings_reserve", 0.0)) * gross_before_rebal,
            )
            swept_total_usd = 0.0
            dust_exit_cost_usd = 0.0
            for dk, dv_f in dust_keys:
                if dk not in costs.reserves:
                    exit_cost_d = round(
                        dv_f * costs.traded_notional_per_usd(dk, 0.0, 1.0) * (costs.bps(dk) / 1e4), 4
                    )
                elif dk == "hyperevm_yield_stack":
                    exit_cost_d = round(costs.yield_stack_flow_cost_usd({}, {dk: 1.0}, dv_f), 4)
                elif dk == "crisis_cta":
                    exit_cost_d = round(costs.cta_flow_cost_usd({}, {dk: 1.0}, dv_f), 4)
                else:
                    exit_cost_d = 0.0
                dust_exit_cost_usd += exit_cost_d
                net_proceeds = max(0.0, dv_f - exit_cost_d)
                alloc_usd[dk] = 0.0
                swept_total_usd += net_proceeds
                dust_unwound_sleeves.append(dk)
            rebal_cost_usd = round(dust_exit_cost_usd, 4)
            rem_sweep_usd = swept_total_usd
            to_ys_tail = 0.0
            to_hlp = 0.0
            t0_info_tail = ctx.sleeves.get("tier0_lending_reserve") or {}
            eff_ys_cap_tail = _effective_yield_stack_cap(eff_cfg, t0_info_tail)
            ys_apr_tail, _ = _compute_yield_stack_blended_apr(eff_cfg, t0_info_tail, max(eff_ys_cap_tail, 0.05))
            # Up to the stack's target: a paid purchase above it would only be sold back.
            ys_target_tail = min(eff_ys_cap_tail, as_float(limits.target_weights.get("hyperevm_yield_stack"), 0.0))
            ys_room_usd = max(
                0.0,
                (ys_target_tail - actual_weights.get("hyperevm_yield_stack", 0.0)) * gross_before_rebal,
            )
            ys_can_receive_tail = (
                ctx.cfg.enable_yield_stack_priority_sweep
                and (not ctx.cb_halted)
                and ("hyperevm_yield_stack" not in dust_unwound_sleeves)
                and bool(t0_info_tail.get("yield_stack_healthy", False))
                and ys_apr_tail > max(eff_cfg.yield_stack_min_apr_pct, allocation.cta.tier0_apr_cta)
                and ys_room_usd > 1e-2
            )
            if ys_can_receive_tail and rem_sweep_usd > 1e-6:
                to_ys_tail = min(rem_sweep_usd, ys_room_usd)
                rem_sweep_usd -= to_ys_tail
            # Never deposit tail dust into HLP while 96h lockup is active (would restart lockup)
            # or when Yield Stack priority sweep is enabled with Yield Stack out-yielding HLP.
            if eff_cfg.max_daily_hlp_inflow_weight > 0.0:
                recent_24h_tail_usd = sum(
                    max(0.0, as_float(t.get("amount_usd")))
                    for t in hlp_tranches
                    if isinstance(t, dict)
                    and as_int(t.get("ts_ms"), 0) > 0
                    and (ctx.ts_ms - as_int(t.get("ts_ms"), 0)) < 86_400_000
                )
                rem_daily_tail_usd = max(
                    0.0,
                    eff_cfg.max_daily_hlp_inflow_weight * max(gross_before_rebal, 1.0) - recent_24h_tail_usd,
                )
                hlp_room_usd = min(hlp_room_usd, rem_daily_tail_usd)
            hlp_can_receive = (
                (not ctx.cb_halted)
                and (not holdings.hlp_lockup_active)
                and ("hlp_savings_reserve" not in dust_unwound_sleeves)
                and hlp_apr_t > allocation.cta.tier0_apr_cta
                and hlp_room_usd > 1e-2
                and (
                    not (ctx.cfg.enable_yield_stack_priority_sweep and ys_can_receive_tail and ys_apr_tail >= hlp_apr_t)
                )
            )
            if hlp_can_receive and rem_sweep_usd > 1e-6:
                cand_to_hlp = min(rem_sweep_usd, hlp_room_usd)
                if (cand_to_hlp / max(gross_before_rebal, 1.0)) >= ctx.cfg.hlp_deposit_min_delta_weight:
                    to_hlp = cand_to_hlp
                    rem_sweep_usd -= to_hlp
            to_tier0 = max(0.0, rem_sweep_usd)
            if to_ys_tail > 1e-6:
                ys_entry_cost_usd = round(costs.yield_stack_leg_cost_usd(to_ys_tail), 4)
                rebal_cost_usd = round(rebal_cost_usd + ys_entry_cost_usd, 4)
                alloc_usd["hyperevm_yield_stack"] = round(
                    as_float(alloc_usd.get("hyperevm_yield_stack")) + to_ys_tail - ys_entry_cost_usd, 2
                )
            if to_hlp > 1e-6:
                alloc_usd["hlp_savings_reserve"] = round(as_float(alloc_usd.get("hlp_savings_reserve")) + to_hlp, 2)
                hlp_tranches.append({"ts_ms": ctx.ts_ms, "amount_usd": round(to_hlp, 4)})
                hlp_last_deposit_ts_ms = ctx.ts_ms
            if to_tier0 > 0.0:
                alloc_usd["tier0_lending_reserve"] = round(
                    as_float(alloc_usd.get("tier0_lending_reserve")) + to_tier0, 2
                )
            tot_after_tail = sum(max(0.0, as_float(v)) for v in alloc_usd.values())
            before_weights = dict(actual_weights)
            if tot_after_tail > 0.0:
                actual_weights = {k: round(max(0.0, as_float(v)) / tot_after_tail, 4) for k, v in alloc_usd.items()}
            # The next plan must not undo the sweep within hours, as it must not undo a rebalance.
            ctx.state["sleeve_trade_ms"] = book_sleeve_trades(
                rotation.decision.recent_trades,
                {k: actual_weights.get(k, 0.0) - before_weights.get(k, 0.0) for k in {*actual_weights, *before_weights}},
                ts_ms=ctx.ts_ms,
                trim=True,
            )
            tail_sweep_usd = round(swept_total_usd, 2)
            rebal_reason = "zero_target_tail_sweep"
            from hl_quant.common.build_info import compute_config_hash, current_build_sha

            turnover_usd = round(sum(dv_f for _, dv_f in dust_keys), 2)
            _append_parquet(
                ctx.rebal_path,
                [
                    {
                        "tick_ms": ctx.ts_ms,
                        "observed_at_utc": ctx.obs_utc,
                        "reason": rebal_reason,
                        "trigger_reason": TAIL_SWEEP_TRIGGER,
                        "max_drift_pct": rotation.bands.max_drift_pct,
                        "policy_floor_cold_start_payback_override": False,
                        "hlp_lockup_remaining_hours": holdings.pre_rebal_hlp_lockup_remaining_h,
                        "hlp_locked_weight_before": round(holdings.locked_hlp_weight, 6),
                        "turnover_pct": round(turnover_usd / max(gross_before_rebal, 1.0) * 100.0, 2),
                        "turnover_usd": turnover_usd,
                        "cost_usd": rebal_cost_usd,
                        "gross_equity_usd": round(tot_after_tail, 2),
                        "build_sha": current_build_sha(),
                        "config_hash": compute_config_hash(ctx.epoch_config),
                        "before_weights_json": json.dumps(before_weights, sort_keys=True),
                        "after_weights_json": json.dumps(actual_weights, sort_keys=True),
                    }
                ],
            )
    return BookedTransfers(
        alloc_usd=alloc_usd,
        actual_weights=actual_weights,
        hlp_tranches=hlp_tranches,
        hlp_last_deposit_ts_ms=hlp_last_deposit_ts_ms,
        rebal_cost_usd=rebal_cost_usd,
        rebal_reason=rebal_reason,
        tail_sweep_usd=tail_sweep_usd,
        dust_unwound_sleeves=dust_unwound_sleeves,
        actual_flow_netting=actual_flow_netting,
        rebal_flow_netting_savings_usd=rebal_flow_netting_savings_usd,
    )
