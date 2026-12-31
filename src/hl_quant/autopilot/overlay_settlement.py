"""Apply the portable alpha overlay before computing the closing gross NAV."""

from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass
from typing import Any

from hl_quant.common.io import dict_or_empty
from hl_quant.autopilot.allocation_limits import AllocationSnapshot
from hl_quant.autopilot.portable_alpha import (
    _compute_realized_portfolio_ann_vol_pct,
    _evaluate_portable_alpha_overlay_metrics,
    compute_portable_alpha_overlay,
)
from hl_quant.autopilot.rebalance_booking import BookedTransfers
from hl_quant.autopilot.rebalance_decision import RebalanceProposal
from hl_quant.autopilot.tick_inputs import TickContext
from hl_quant.common.num import as_float
from hl_quant.hl_portfolio_netting import compute_rebalance_flow_netting


@dataclass(frozen=True, slots=True)
class GrossSettlement:
    """Closing gross book after physical transfers, overlay costs and drift checks."""

    alloc_usd: dict[str, float]
    actual_weights: dict[str, float]
    pa_telemetry: dict[str, Any]
    pa_post_overlay_usd: dict[str, float]
    overlay_rebal_cost_usd: float
    overlay_turnover_usd: float
    overlay_exec_notional_usd: float
    physical_rebal_cost_usd: float
    rebal_cost_usd: float
    gross_equity: float
    gross_share: float
    gross_ret_pct: float
    pre_rebalance_drift_pct: float
    pre_rebalance_l1_drift_pct: float
    post_drift_pct: float
    post_l1_drift_pct: float


def _state_overlay(telemetry: dict[str, Any], overlay_usd: dict[str, float], gross_usd: float, margin_fracs: Mapping[str, float]) -> None:
    """Put the overlay the fund really holds into ``telemetry``: the desk reads its size, its margin and whether there is one.

    ``margin_fracs``: margin per dollar of overlay for the books that ``telemetry`` was made without.
    """
    was_usd, was_margin = dict_or_empty(telemetry.get("overlay_usd")), dict_or_empty(telemetry.get("per_sleeve_overlay_margin_usd"))
    fracs = {**margin_fracs, **{k: as_float(m) / as_float(was_usd[k]) for k, m in was_margin.items() if as_float(was_usd.get(k)) > 0.0}}
    gross, total = max(gross_usd, 1.0), sum(overlay_usd.values())
    telemetry |= {
        "active": total / gross > 1e-4,
        "overlay_usd": overlay_usd,
        "overlay_total_usd": round(total, 2),
        "overlay_total_weight_pct": round(total / gross * 100.0, 2),
        "overlay_weights": {k: round(v / gross, 6) for k, v in overlay_usd.items() if v / gross > 1e-5},
        "per_sleeve_overlay_margin_usd": {k: round(v * fracs.get(k, 0.0), 2) for k, v in overlay_usd.items()},
    }


def _around_frozen(target: dict[str, float], held: dict[str, float], frozen: Collection[str], *, cap_usd: float) -> dict[str, float]:
    """``target`` with the overlay of every frozen book left as it is: the others share what that leaves of the cap."""
    kept = {k: v for k, v in held.items() if k in frozen}
    others = {k: v for k, v in target.items() if k not in kept}
    total, room = sum(others.values()), max(0.0, cap_usd - sum(kept.values()))
    if kept and total > room:
        others = {k: v * room / total for k, v in others.items()}
    return others | kept


def _settle_overlay(
    ctx: TickContext,
    allocation: AllocationSnapshot,
    rotation: RebalanceProposal,
    trade: BookedTransfers,
) -> GrossSettlement:
    bands = rotation.bands
    cta = allocation.cta
    book = allocation.book
    rebal_cost_usd = trade.rebal_cost_usd
    alloc_usd = trade.alloc_usd
    actual_weights = trade.actual_weights
    cfg = ctx.cfg
    sleeves = ctx.sleeves
    start_cap = ctx.start_cap
    eff_cfg = allocation.model.eff_cfg
    prev_overlay_usd = book.prev_overlay_usd
    frozen_fracs = {k: as_float(info.get("deployed_frac")) for k, info in ctx.frozen_books.items()}
    # Compute post-tick Portable Alpha Overlay BEFORE finalizing NAV & fee accounting so
    # entry, governor-driven resizing, and exit costs are priced and deducted from NAV and churn.
    pre_ov_gross = max(sum(alloc_usd.values()), 1.0)
    pa_cta_gross_lev = float(cta.cta_snap["gross_leverage"])
    pa_cta_idle_share = max(
        as_float(cta.cta_state.get("idle_collateral_swept_share"), 0.0),
        1.0 - min(1.0, pa_cta_gross_lev * max(0.05, cfg.cta_margin_requirement_ratio)),
    )
    pre_ov_gross_share = (pre_ov_gross / start_cap) if start_cap > 0 else 1.0
    hwm_gross_share_pa = max(as_float(ctx.state.get("hwm_gross_share_price"), 1.0), pre_ov_gross_share)
    hwm_net_share_pa = as_float(ctx.state.get("hwm_net_share_price"), 1.0)
    est_net_share_pa = (
        (ctx.prev_net * (pre_ov_gross / ctx.prev_gross) / start_cap)
        if (ctx.prev_gross > 0 and start_cap > 0)
        else pre_ov_gross_share
    )
    port_dd_for_pa = max(
        0.0,
        (hwm_net_share_pa - est_net_share_pa) / max(hwm_net_share_pa, 1e-6) * 100.0,
        (hwm_gross_share_pa - pre_ov_gross_share) / max(hwm_gross_share_pa, 1e-6) * 100.0,
    )
    realized_port_vol_pct = _compute_realized_portfolio_ann_vol_pct(ctx.ticks_path, pre_ov_gross, ctx.ts_ms)
    if book.nav_guard_triggered or ctx.stop_only:
        pa_post_overlay_usd = dict(prev_overlay_usd)
        pa_telemetry = compute_portable_alpha_overlay(
            alloc_usd,
            sleeves,
            portfolio_nav_usd=pre_ov_gross,
            portfolio_dd_pct=port_dd_for_pa,
            portfolio_ann_vol_pct=realized_port_vol_pct,
            cfg=eff_cfg,
            yield_collat_cfg=book.yield_collat_cfg,
            cta_idle_collateral_share=pa_cta_idle_share,
            cta_gross_leverage=pa_cta_gross_lev,
            freed_hc_margin_usd=book.prev_freed_margin_causal,
            cb_halted=ctx.cb_halted,
            cusum_budget_scales=allocation.breaches.cusum_budget_scales_tick,
            tier0_apr_pct=cta.tier0_apr_cta,
        )
        _state_overlay(pa_telemetry, pa_post_overlay_usd, pre_ov_gross, frozen_fracs)
        pa_telemetry["reason"] = "nav_guard_preserved" if book.nav_guard_triggered else "stale_prices_preserved"
    else:
        pa_telemetry = compute_portable_alpha_overlay(
            alloc_usd,
            sleeves,
            portfolio_nav_usd=pre_ov_gross,
            portfolio_dd_pct=port_dd_for_pa,
            portfolio_ann_vol_pct=realized_port_vol_pct,
            cfg=eff_cfg,
            yield_collat_cfg=book.yield_collat_cfg,
            cta_idle_collateral_share=pa_cta_idle_share,
            cta_gross_leverage=pa_cta_gross_lev,
            freed_hc_margin_usd=0.0,
            cb_halted=(ctx.cb_halted or (allocation.limits.budget_state.get("mode", "normal") != "normal")),
            cusum_budget_scales=allocation.breaches.cusum_budget_scales_tick,
            tier0_apr_pct=cta.tier0_apr_cta,
        )
        pa_post_overlay_usd = dict(pa_telemetry.get("overlay_usd") or {})
        # Suppress 4h Portable Alpha Overlay micro-churn when L1 overlay drift stays inside deadband,
        # while NEVER suppressing any safety-driven reduction (CB halt, forced exit, or tightening of
        # vol / DD / zero-netting margin / stressed-MMR governors).
        _any_gov_tight = min(
            as_float(pa_telemetry.get("vol_governor_mult"), 1.0),
            as_float(pa_telemetry.get("dd_brake_mult"), 1.0),
            as_float(pa_telemetry.get("zero_netting_margin_mult"), 1.0),
            as_float(pa_telemetry.get("mmr_guard_mult"), 1.0),
        ) < (1.0 - 1e-9)
        _has_safety_reduction = _any_gov_tight and (
            sum(pa_post_overlay_usd.values()) < sum(prev_overlay_usd.values()) - 1e-2
            or any(
                as_float(pa_post_overlay_usd.get(k_p)) < as_float(prev_overlay_usd.get(k_p)) - 1e-2
                for k_p in prev_overlay_usd
            )
        )
        _prev_ov_tot = sum(as_float(v) for v in prev_overlay_usd.values())
        _max_ov_cap_eff = min(0.35, max(0.0, float(eff_cfg.max_portable_alpha_overlay_weight)))
        _max_single_ov_eff = max(0.01, min(0.20, float(eff_cfg.portable_alpha_max_single_sleeve_weight)))
        _max_phys_ratio_eff = max(0.10, min(1.0, float(eff_cfg.portable_alpha_max_phys_ratio)))
        _prev_exceeds_cap = _prev_ov_tot > (_max_ov_cap_eff * max(pre_ov_gross, 1.0) + 1e-2)
        _prev_exceeds_per_sleeve_cap = any(
            as_float(prev_overlay_usd.get(k_p))
            > min(
                _max_phys_ratio_eff * max(0.0, as_float(alloc_usd.get(k_p))),
                _max_single_ov_eff * max(pre_ov_gross, 1.0),
            )
            + 1e-2
            for k_p in prev_overlay_usd
            if as_float(prev_overlay_usd.get(k_p)) > 1.0
        )
        if (
            cfg.portable_alpha_rebal_deadband_pct > 0.0
            and prev_overlay_usd
            and not ctx.cb_halted
            and port_dd_for_pa < cfg.portable_alpha_dd_brake_start_pct
            and not _has_safety_reduction
            and not _prev_exceeds_cap
            and not _prev_exceeds_per_sleeve_cap
            and not any(
                as_float(prev_overlay_usd.get(k_p)) > 1.0 and as_float(pa_post_overlay_usd.get(k_p)) <= 1.0
                for k_p in prev_overlay_usd
            )
        ):
            ov_l1_usd = sum(
                abs(as_float(pa_post_overlay_usd.get(k_d)) - as_float(prev_overlay_usd.get(k_d)))
                for k_d in sorted(set(pa_post_overlay_usd) | set(prev_overlay_usd))
            )
            ov_l1_pct = (ov_l1_usd / max(pre_ov_gross, 1.0)) * 100.0
            if ov_l1_pct < float(cfg.portable_alpha_rebal_deadband_pct):
                held_metrics = _evaluate_portable_alpha_overlay_metrics(
                    alloc_usd,
                    sleeves,
                    overlay_usd=prev_overlay_usd,
                    portfolio_nav_usd=pre_ov_gross,
                    cfg=eff_cfg,
                    yield_collat_cfg=book.yield_collat_cfg,
                    cta_idle_collateral_share=pa_cta_idle_share,
                    cta_gross_leverage=pa_cta_gross_lev,
                    freed_hc_margin_usd=0.0,
                )
                pa_post_overlay_usd = dict(held_metrics["overlay_usd"])
                pa_telemetry.update(held_metrics)
                pa_telemetry["deadband_held"] = True
        budget = allocation.limits.budget
        if budget is not None and pa_post_overlay_usd:
            overlay_scale = budget.overlay_scale(
                {k_w: max(0.0, as_float(v_w)) / pre_ov_gross for k_w, v_w in alloc_usd.items()},
                {k_w: as_float(v_w) / pre_ov_gross for k_w, v_w in pa_post_overlay_usd.items()},
            )
            if overlay_scale < 1.0:
                limited_metrics = _evaluate_portable_alpha_overlay_metrics(
                    alloc_usd,
                    sleeves,
                    overlay_usd={k_w: as_float(v_w) * overlay_scale for k_w, v_w in pa_post_overlay_usd.items()},
                    portfolio_nav_usd=pre_ov_gross,
                    cfg=eff_cfg,
                    yield_collat_cfg=book.yield_collat_cfg,
                    cta_idle_collateral_share=pa_cta_idle_share,
                    cta_gross_leverage=pa_cta_gross_lev,
                    freed_hc_margin_usd=0.0,
                )
                pa_post_overlay_usd = dict(limited_metrics["overlay_usd"])
                pa_telemetry.update(limited_metrics)
                pa_telemetry["risk_limit_mult"] = round(overlay_scale, 4)
        pa_post_overlay_usd = _around_frozen(pa_post_overlay_usd, prev_overlay_usd, ctx.frozen_books, cap_usd=_max_ov_cap_eff * pre_ov_gross)
        if not frozen_fracs.keys().isdisjoint(prev_overlay_usd):
            _state_overlay(pa_telemetry, pa_post_overlay_usd, pre_ov_gross, frozen_fracs)
    pa_telemetry["realized_port_vol_pct"] = realized_port_vol_pct

    overlay_rebal_cost_usd = 0.0
    overlay_turnover_usd = overlay_exec_notional_usd = 0.0
    if not book.nav_guard_triggered and (pa_post_overlay_usd or prev_overlay_usd):
        ov_keys = sorted(set(pa_post_overlay_usd) | set(prev_overlay_usd))
        ov_deltas = {k: pa_post_overlay_usd.get(k, 0.0) - prev_overlay_usd.get(k, 0.0) for k in ov_keys}
        overlay_turnover_usd = round(sum(abs(d) for d in ov_deltas.values()), 2)
        if overlay_turnover_usd > 1e-2:
            naive_ov_notional = 0.0
            naive_ov_cost = 0.0
            for k_ov, d_ov in ov_deltas.items():
                if abs(d_ov) <= 1e-2:
                    continue
                s_info_ov = dict_or_empty(sleeves.get(k_ov))
                dep_ov = max(0.0, min(1.0, as_float(s_info_ov.get("deployed_frac"), 0.0)))
                lev_ov = max(dep_ov, as_float(s_info_ov.get("leverage"), dep_ov)) if dep_ov > 0.0 else 0.0
                exec_n_ov = abs(d_ov) * lev_ov
                naive_ov_notional += exec_n_ov
                naive_ov_cost += exec_n_ov * (rotation.costs.bps(k_ov) / 1e4)
            ov_flow_net: dict[str, Any] = {}
            try:
                ov_flow_net = compute_rebalance_flow_netting(
                    ctx.data_root,
                    prev_alloc_usd=prev_overlay_usd,
                    target_alloc_usd=pa_post_overlay_usd,
                    est_fee_bps=cfg.rebalance_cost_bps,
                )
            except Exception:
                ov_flow_net = {}
            gross_ov_flow = max(0.0, as_float(ov_flow_net.get("gross_flow_notional_usd"), 0.0))
            net_ov_flow = max(0.0, as_float(ov_flow_net.get("net_flow_notional_usd"), 0.0))
            if gross_ov_flow > 1e-2:
                part_ov = [k_ov for k_ov, d_ov in ov_deltas.items() if abs(d_ov) > 1e-2]
                wt_bps_num = sum(abs(ov_deltas[k_ov]) * rotation.costs.bps(k_ov) for k_ov in part_ov)
                wt_bps_den = sum(abs(ov_deltas[k_ov]) for k_ov in part_ov)
                eff_ov_bps = (wt_bps_num / wt_bps_den) if wt_bps_den > 1e-9 else cfg.rebalance_cost_bps
                overlay_exec_notional_usd = round(net_ov_flow, 2)
                overlay_rebal_cost_usd = round(net_ov_flow * (eff_ov_bps / 1e4), 4)
            else:
                overlay_exec_notional_usd = round(naive_ov_notional, 2)
                overlay_rebal_cost_usd = round(naive_ov_cost, 4)

    physical_rebal_cost_usd = rebal_cost_usd
    if overlay_rebal_cost_usd > 0.0:
        rebal_cost_usd = round(rebal_cost_usd + overlay_rebal_cost_usd, 4)
        ctx.state["cum_turnover_usd"] = round(as_float(ctx.state.get("cum_turnover_usd")) + overlay_turnover_usd, 2)
        lock_hlp_floor = allocation.holdings.locked_hlp_usd if allocation.holdings.hlp_lockup_active else 0.0
        headroom_map = {
            k_a: (max(0.0, as_float(v_a) - lock_hlp_floor) if k_a == "hlp_savings_reserve" else max(0.0, as_float(v_a)))
            for k_a, v_a in alloc_usd.items() if k_a not in ctx.frozen_books
        }
        tot_headroom = sum(headroom_map.values())
        if tot_headroom > overlay_rebal_cost_usd + 1.0:
            ded_rem = overlay_rebal_cost_usd
            top_k = max(headroom_map, key=lambda k_h: headroom_map[k_h])
            for k_a, hr_a in headroom_map.items():
                if hr_a <= 0.0 or k_a == top_k:
                    continue
                cut_a = round(overlay_rebal_cost_usd * (hr_a / tot_headroom), 4)
                alloc_usd[k_a] = round(max(0.0, as_float(alloc_usd.get(k_a)) - cut_a), 4)
                ded_rem -= cut_a
            alloc_usd[top_k] = round(max(0.0, as_float(alloc_usd.get(top_k)) - ded_rem), 4)
        else:
            tot_pos = sum(max(0.0, as_float(alloc_usd[k_a])) for k_a in headroom_map)
            if tot_pos > 1.0:
                scale_ov = max(1.0, tot_pos - overlay_rebal_cost_usd) / tot_pos
                alloc_usd |= {k_a: round(max(0.0, as_float(alloc_usd[k_a])) * scale_ov, 4) for k_a in headroom_map}
        tot_after_ov = sum(max(0.0, as_float(v_a)) for v_a in alloc_usd.values())
        if tot_after_ov > 0.0:
            actual_weights = {k_a: round(max(0.0, as_float(v_a)) / tot_after_ov, 4) for k_a, v_a in alloc_usd.items()}

    gross_equity = round(sum(alloc_usd.values()), 2)
    gross_share = round(gross_equity / start_cap, 6) if start_cap > 0 else 1.0
    gross_ret_pct = round((gross_share - 1.0) * 100.0, 4)
    if pa_post_overlay_usd:
        pa_telemetry["overlay_total_weight_pct"] = round(
            sum(pa_post_overlay_usd.values()) / max(gross_equity, 1.0) * 100.0, 2
        )
    # ``max_drift_pct`` above is the PRE-rebalance drift that drove the decision; telemetry and the
    # HLAutopilotRiskLimitBreach alert must see the drift that remains AFTER this tick's rebalance.
    pre_rebalance_drift_pct = bands.max_drift_pct
    pre_rebalance_l1_drift_pct = bands.l1_drift_pct
    post_drift_pct = round(
        max(
            (abs(actual_weights.get(k, 0.0) - bands.exec_target_weights[k]) * 100.0 for k in bands.exec_target_weights),
            default=0.0,
        ),
        3,
    )
    post_l1_drift_pct = round(
        sum(abs(actual_weights.get(k, 0.0) - bands.exec_target_weights[k]) for k in bands.exec_target_weights) * 100.0,
        3,
    )
    return GrossSettlement(
        alloc_usd=alloc_usd,
        actual_weights=actual_weights,
        pa_telemetry=pa_telemetry,
        pa_post_overlay_usd=pa_post_overlay_usd,
        overlay_rebal_cost_usd=overlay_rebal_cost_usd,
        overlay_turnover_usd=overlay_turnover_usd,
        overlay_exec_notional_usd=overlay_exec_notional_usd,
        physical_rebal_cost_usd=physical_rebal_cost_usd,
        rebal_cost_usd=rebal_cost_usd,
        gross_equity=gross_equity,
        gross_share=gross_share,
        gross_ret_pct=gross_ret_pct,
        pre_rebalance_drift_pct=pre_rebalance_drift_pct,
        pre_rebalance_l1_drift_pct=pre_rebalance_l1_drift_pct,
        post_drift_pct=post_drift_pct,
        post_l1_drift_pct=post_l1_drift_pct,
    )
