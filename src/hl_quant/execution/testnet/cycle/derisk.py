"""Orders that only shrink the book: unwinds of unquoted positions and the response to a kill-switch."""

from __future__ import annotations

import math
from typing import Any

from hl_quant.execution.alo_submit import _submit_alo_orders
from hl_quant.execution.order_replies import _accepted_notional_usd, _order_record_succeeded, cancelled_orders_count
from hl_quant.execution.testnet.cycle.context import RebalanceCycle
from hl_quant.execution.testnet.cycle.gates import _allow_order_with_cancel_failed
from hl_quant.execution.testnet.planner import plan_orphan_unwind_orders, plan_rebalance_orders
from hl_quant.risk.violations import PlannedOrder, effective_perp_equity_usd


def plan_orphan_unwinds(cy: RebalanceCycle) -> None:
    """Plan reduce-only unwinds of positions without a two-sided quote."""
    limits = cy.limits
    orphan_target_weights = cy.orphan_target_weights
    sl_active_coins = cy.sl_active_coins
    cy.orphan_unwinds = []
    if limits.unwind_unquoted_orphans and not cy.hard_data:
        if cy.flatten:
            eff_orphan_targets: dict[str, float] = {}
        else:
            raw_orphan_targets = (
                orphan_target_weights if orphan_target_weights is not None else cy.eff_target_weights
            )
            blocked_upper_orph = {str(c).strip().upper() for c in limits.blocked_coins if str(c).strip()}
            sl_upper_orph = {str(c).strip().upper() for c in sl_active_coins if str(c).strip()}
            eff_orphan_targets = {
                c: (
                    0.0
                    if (c in sl_active_coins or str(c).strip().upper() in (blocked_upper_orph | sl_upper_orph))
                    else w
                )
                for c, w in raw_orphan_targets.items()
            }
            if orphan_target_weights is not None and cy.sl_pair_adjustments:
                for c_adj, w_adj in cy.sl_pair_adjustments.items():
                    if c_adj in cy.foreign or c_adj in sl_active_coins or str(c_adj).strip().upper() in (blocked_upper_orph | sl_upper_orph):
                        continue
                    if c_adj not in eff_orphan_targets:
                        continue
                    cur_ow = float(eff_orphan_targets.get(c_adj, 0.0) or 0.0)
                    new_ow = cur_ow - w_adj
                    if abs(new_ow) <= 1e-6:
                        new_ow = 0.0
                    eff_orphan_targets[c_adj] = new_ow
        cy.orphan_unwinds = plan_orphan_unwind_orders(
            cy.account,
            cy.meta,
            cy.bbo,
            cy.book_tops,
            cy.reference_px,
            limits=limits,
            exclude_coins=set() if cy.flatten else cy.foreign,
            # Keep strategy-intended holdings on unquoted coins, except when flattening or stopped-out/blocked.
            target_weights=eff_orphan_targets,
        )


def _plan_derisk_orders(cy: RebalanceCycle) -> tuple[str, list[PlannedOrder]]:
    """Reduce-only orders the violations still allow, with the name of the mode."""
    account = cy.account
    bbo = cy.bbo
    flatten = cy.flatten
    foreign = cy.foreign
    limits = cy.limits
    orphan_unwinds = cy.orphan_unwinds
    derisk_mode = "none"
    derisk_orders: list[PlannedOrder] = []
    if not cy.derisk_allowed:
        orphan_unwinds = []
    elif not cy.account_risk and orphan_unwinds:
        # Feed gap (missing quotes) halts BBO rebalancing, but oracle-priced reduce-only
        # unwinds of orphans only shrink exposure and remain allowed.
        derisk_mode = "orphan_unwind_only"
        derisk_orders = list(orphan_unwinds)
    if cy.derisk_allowed and cy.account_risk:
        derisk_mode = "flatten" if flatten else "reduce_only"
        if flatten:
            plan_targets = {c: 0.0 for c in cy.eff_target_weights}
        else:
            # 1) Clamp sign reversals to 0 so the closing leg executes without opening the new side.
            plan_targets = {
                c: (0.0 if float(account.positions_sz.get(c, 0.0) or 0.0) * float(w) < 0 else float(w))
                for c, w in cy.eff_target_weights.items()
            }
            # 2) Enforce single-coin / altcoin cap so a coin_cap violation trims down to coin_weight_cap.
            plan_targets = {
                c: (
                    math.copysign(min(abs(w), limits.coin_weight_cap(c)), w)
                    if limits.coin_weight_cap(c) > 0
                    else w
                )
                for c, w in plan_targets.items()
            }
            # 3) On gross_leverage breach, scale quoted targets so total gross <= 0.95 * max_gross_leverage.
            perp_eq_derisk = effective_perp_equity_usd(account)
            if any(v.startswith("gross_leverage") for v in cy.violations) and perp_eq_derisk > 0:
                fixed_gross_w = sum(
                    abs(float(account.position_notional_usd.get(c, 0.0) or 0.0)) / perp_eq_derisk
                    for c, sz in account.positions_sz.items()
                    if abs(float(sz or 0.0)) > 1e-12 and (c not in bbo or c in foreign)
                )
                avail_gross = max(0.0, limits.max_gross_leverage * 0.95 - fixed_gross_w)
                quoted_gross = sum(
                    abs(w) for c, w in plan_targets.items() if c in bbo and c not in foreign
                )
                if quoted_gross > avail_gross and quoted_gross > 1e-9:
                    g_scale = avail_gross / quoted_gross
                    plan_targets = {c: w * g_scale for c, w in plan_targets.items()}
            # 4) On low_free_margin breach, scale targets down so held==target positions still shed margin.
            if any(v.startswith("low_free_margin") for v in cy.violations) and perp_eq_derisk > 0:
                free_pct = (account.free_margin_usd / perp_eq_derisk) * 100.0
                m_scale = (
                    0.0
                    if free_pct <= 0.0
                    else min(0.5, max(0.0, 1.0 - (limits.min_free_margin_pct - free_pct) / 50.0))
                )
                plan_targets = {c: w * m_scale for c, w in plan_targets.items()}
        derisk_orders = [
            o
            for o in plan_rebalance_orders(
                account,
                plan_targets,
                cy.meta,
                bbo,
                limits,
                funding_apr_by_coin=cy.funding_apr_by_coin,
                now_ms=cy.now_ms,
                exclude_coins=set() if flatten else foreign,
                reference_px=cy.reference_px,
                apply_exit_collar=cy.healthy_margin_for_collar,
            )
            if o.reduce_only
        ] + orphan_unwinds
    derisk_orders = [
        o
        for o in derisk_orders
        if (o.reduce_only or o.coin not in cy.entry_blocked) and _allow_order_with_cancel_failed(cy, o)
    ]
    cy.orphan_unwinds = orphan_unwinds
    return derisk_mode, derisk_orders


def run_derisk(cy: RebalanceCycle) -> dict[str, Any]:
    """Kill-switch branch: cancel-only, orphan unwinds, trimming or a full flatten; returns the cycle summary."""
    derisk_mode, derisk_orders = _plan_derisk_orders(cy)
    derisk_stp_conflicts: list[dict[str, Any]] = []
    if cy.sibling_open_orders_by_subaccount and derisk_orders:
        from hl_quant.hl_portfolio_netting import check_subaccount_stp_conflicts

        derisk_orders, derisk_stp_conflicts = check_subaccount_stp_conflicts(
            derisk_orders,
            cy.sibling_open_orders_by_subaccount,
            own_subaccount=cy.subaccount_address or cy.sleeve_id,
        )
    placed = _submit_alo_orders(cy.adapter, derisk_orders, meta=cy.meta, limits=cy.limits)
    ok_count = sum(1 for r in placed if _order_record_succeeded(r))
    rejected_count = len(placed) - ok_count
    return {
        "mode": cy.cycle_mode,
        "status": "kill_switch_triggered",
        "violations": cy.violations,
        "derisk_mode": derisk_mode,
        "stp_conflicts": derisk_stp_conflicts,
        "cancelled_count": cancelled_orders_count(cy.cancelled),
        "placed_count": ok_count,
        "rejected_count": rejected_count,
        "total_notional_usd": _accepted_notional_usd(derisk_orders, placed),
        "orphan_unwind_count": len(cy.orphan_unwinds),
        "cancel_failed_coins": sorted(cy.cancel_failed),
        "oracle_band_blocked_coins": sorted(cy.oracle_blocked),
        "thin_book_blocked_coins": sorted(cy.thin_blocked),
        "universe_mismatch_coins": cy.universe_mismatch_coins,
        "universe_parity_ok": len(cy.universe_mismatch_coins) == 0,
        "paper_universe_count": len(cy.paper_universe_list),
        "paper_dropped_coins": cy.paper_dropped_coins,
        "l2_liquidity_rejections": cy.l2_liquidity_rejections,
        "allowlist_blocked_coins": sorted(cy.allowlist_blocked),
        "rejection_reasons": cy.rejection_reasons,
        "toxic_asset_blocked_coins": sorted(cy.toxic_blocked),
        "coin_stop_loss_triggered": cy.coin_stop_loss_triggered,
        "coin_stop_loss_cooldown_coins": cy.coin_sl_cooldown_coins,
        "high_water_mark_usd": cy.hwm,
        "skipped_unquoted_coins": cy.skipped_unquoted,
        "orphan_positions": cy.orphan_positions,
        "foreign_coins": sorted(cy.foreign),
        **cy.account_fields,
        "orders": placed,
    }
