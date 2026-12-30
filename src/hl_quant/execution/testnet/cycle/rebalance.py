"""Orders of a normal cycle: plan, leverage, and the halts that strip entries before the delta guard."""

from __future__ import annotations

from typing import Any

from hl_quant.execution.testnet.cycle.context import RebalanceCycle
from hl_quant.execution.testnet.cycle.gates import _allow_order_with_cancel_failed
from hl_quant.execution.testnet.leverage import leverage_update_ok
from hl_quant.execution.testnet.planner import load_mm_calibration_kappa, plan_rebalance_orders


def plan_orders_and_leverage(cy: RebalanceCycle) -> None:
    """Plan the rebalance and set margin mode and leverage; a coin whose leverage was refused is not opened."""
    account = cy.account
    limits = cy.limits
    meta = cy.meta
    eff_cal_root = cy.data_root if cy.data_root is not None else (cy.audit_log_path.parent if cy.audit_log_path is not None else None)
    mm_cal_map = load_mm_calibration_kappa(eff_cal_root) if limits.use_kappa_alo_offset else None
    planned = plan_rebalance_orders(
        account,
        cy.eff_target_weights,
        meta,
        cy.bbo,
        limits,
        funding_apr_by_coin=cy.funding_apr_by_coin,
        now_ms=cy.now_ms,
        exclude_coins=cy.foreign,
        reference_px=cy.reference_px,
        apply_exit_collar=cy.healthy_margin_for_collar,
        mm_calibration=mm_cal_map,
    )
    cy.leverage_updates = []
    blocked_isolated_coins: set[str] = set()
    blocked_leverage_coins: set[str] = set()
    planned_non_reduce_coins = {
        o.coin for o in planned if not o.reduce_only and o.coin in meta
    }
    held_mismatched_coins: set[str] = set()
    for coin, cur_sz in account.positions_sz.items():
        if abs(float(cur_sz or 0.0)) <= 1e-12 or coin in cy.foreign or coin not in meta:
            continue
        spec = meta[coin]
        if spec.only_isolated and not limits.allow_only_isolated:
            continue
        cur_mode, cur_lev = account.position_leverage.get(coin, ("", 0))
        if not cur_mode:
            continue
        is_cross = not spec.only_isolated
        expected_mode = "cross" if is_cross else "isolated"
        target_lev = max(
            1,
            min(spec.max_leverage, limits.default_cross_leverage if is_cross else limits.default_isolated_leverage),
        )
        if cur_mode != expected_mode or cur_lev != target_lev:
            held_mismatched_coins.add(coin)

    # Preserve planned order sequence first, then normalize any held managed positions with stale leverage.
    lev_candidates: list[str] = []
    seen_lev_coins: set[str] = set()
    for o in planned:
        if not o.reduce_only and o.coin in meta and o.coin not in seen_lev_coins:
            seen_lev_coins.add(o.coin)
            lev_candidates.append(o.coin)
    for coin in sorted(held_mismatched_coins):
        if coin not in seen_lev_coins:
            seen_lev_coins.add(coin)
            lev_candidates.append(coin)

    for coin in lev_candidates:
        spec = meta[coin]
        is_cross = not spec.only_isolated
        target_lev = max(1, min(spec.max_leverage, limits.default_cross_leverage if is_cross else limits.default_isolated_leverage))
        cur_mode, cur_lev = account.position_leverage.get(coin, ("", 0))
        expected_mode = "cross" if is_cross else "isolated"
        if cur_mode == expected_mode and cur_lev == target_lev:
            continue
        try:
            upd = cy.adapter.set_leverage(coin, target_lev, is_cross=is_cross)
        except Exception as exc:
            upd = {"coin": coin, "leverage": target_lev, "is_cross": is_cross, "error": str(exc)}
        cy.leverage_updates.append(upd)
        if not leverage_update_ok(upd) and coin in planned_non_reduce_coins:
            # Never open exposure at an unknown (exchange default / max) leverage.
            (blocked_isolated_coins if spec.only_isolated else blocked_leverage_coins).add(coin)

    cy.blocked = blocked_isolated_coins | blocked_leverage_coins | cy.entry_blocked
    cy.surviving = [
        o for o in planned if (o.reduce_only or o.coin not in cy.blocked) and _allow_order_with_cancel_failed(cy, o)
    ]
    cy.blocked_isolated_coins = blocked_isolated_coins
    cy.blocked_leverage_coins = blocked_leverage_coins
    cy.planned = planned


def apply_entry_halts(cy: RebalanceCycle) -> None:
    """Strip entries stopped by the circuit breaker, the watchdog mode or a self-trade with a sibling sub-account."""
    orphan_unwinds = cy.orphan_unwinds
    sibling_open_orders_by_subaccount = cy.sibling_open_orders_by_subaccount
    surviving = cy.surviving
    # Apply Global Circuit Breaker and Sub-Account STP gates BEFORE the portfolio-rotation delta
    # guard so stripping a replacement entry leg cannot let its paired reduce_only rotation leg
    # strand an existing hedge naked (while standalone net-exposure-reducing unwinds still pass!).
    cy.cb_violations = []
    cy.cb_dropped_coins = set()
    if cy.eff_data_root is not None:
        from hl_quant.hl_circuit_breaker import is_entries_halted

        cb_halted, cb_reason = is_entries_halted(cy.eff_data_root, now_ms=cy.now_ms)
        if cb_halted:
            cy.cb_dropped_coins = {o.coin for o in surviving if not o.reduce_only}
            surviving = [o for o in surviving if o.reduce_only]
            cy.cb_violations.append(f"global_circuit_breaker:{cb_reason}")

    # Apply watchdog reduce-only entry filtering BEFORE the EXEC-10 rotation delta guard so
    # stripping a replacement entry leg during a stop-loss/orphan watchdog cycle defers its
    # paired reduce-only rotation close instead of stranding an unrelated hedge naked.
    cy.watchdog_dropped_coins = set()
    if cy.watchdog_reduce_only:
        cy.watchdog_dropped_coins = {o.coin for o in surviving if not o.reduce_only}
        surviving = [o for o in surviving if o.reduce_only]

    stp_conflicts: list[dict[str, Any]] = []
    cy.stp_dropped_coins = set()
    if sibling_open_orders_by_subaccount and (surviving or orphan_unwinds):
        from hl_quant.hl_portfolio_netting import check_subaccount_stp_conflicts

        cy.check_subaccount_stp_conflicts = check_subaccount_stp_conflicts

        if surviving:
            pre_stp_coins = {o.coin for o in surviving if not o.reduce_only}
            surviving, stp_c_main = check_subaccount_stp_conflicts(
                surviving,
                sibling_open_orders_by_subaccount,
                own_subaccount=cy.subaccount_address or cy.sleeve_id,
            )
            stp_conflicts.extend(stp_c_main)
            cy.stp_dropped_coins = pre_stp_coins - {o.coin for o in surviving if not o.reduce_only}
        if orphan_unwinds:
            orphan_unwinds, stp_c_orph = check_subaccount_stp_conflicts(
                orphan_unwinds,
                sibling_open_orders_by_subaccount,
                own_subaccount=cy.subaccount_address or cy.sleeve_id,
            )
            stp_conflicts.extend(stp_c_orph)
    cy.orphan_unwinds = orphan_unwinds
    cy.stp_conflicts = stp_conflicts
    cy.surviving = surviving
