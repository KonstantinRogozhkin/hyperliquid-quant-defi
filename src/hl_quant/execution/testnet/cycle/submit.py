"""Order the surviving legs by liquidity, check neutrality, send them and describe the cycle."""

from __future__ import annotations

from functools import partial
import math
from typing import Any

from hl_quant.execution.adapters.dry_run import DryRunAdapter
from hl_quant.execution.alo_submit import _submit_alo_orders
from hl_quant.execution.idle_targets import idle_target_reasons
from hl_quant.execution.order_replies import _accepted_notional_usd, _order_record_succeeded, cancelled_orders_count
from hl_quant.execution.testnet.cycle.context import RebalanceCycle
from hl_quant.execution.testnet.parse import opt_float
from hl_quant.execution.testnet.two_leg.run import _execute_two_leg_sequential
from hl_quant.risk.violations import PlannedOrder, compute_risk_config_hash
from hl_quant.risk.xs_neutrality import check_account


def _order_liquidity_key(cy: RebalanceCycle, order: PlannedOrder) -> tuple[int, float]:
    """Reduce-only orders first, then the least liquid coin (depth, top-of-book size or day volume)."""
    ro_prio = 0 if order.reduce_only else 1
    c_ord = order.coin
    if cy.book_depth_usd and c_ord in cy.book_depth_usd:
        b_d, a_d = cy.book_depth_usd[c_ord]
        return (ro_prio, float(b_d) + float(a_d))
    if cy.book_tops and c_ord in cy.book_tops:
        top_entry = cy.book_tops[c_ord]
        # A regular BookTop has a timestamp, not sizes. Only extended rows carry depth.
        bid, ask = top_entry[:2]
        if len(top_entry) >= 4 and bid is not None and ask is not None:
            top_mid = 0.5 * (float(bid) + float(ask))
            if top_mid > 0.0:
                return (ro_prio, (float(top_entry[2]) + float(top_entry[3])) * top_mid)
    if cy.asset_ctxs and c_ord in cy.asset_ctxs:
        ctx_obj = cy.asset_ctxs[c_ord]
        day_vol = getattr(ctx_obj, "day_ntl_vlm", None)
        if day_vol is None and isinstance(ctx_obj, dict):
            day_vol = ctx_obj.get("dayNtlVlm") or ctx_obj.get("day_ntl_vlm")
        if day_vol is not None:
            dv = opt_float(day_vol)
            if dv is not None and math.isfinite(dv):
                return (ro_prio, dv)
    return (ro_prio, float("inf"))


def submit_orders(cy: RebalanceCycle) -> None:
    """Send the surviving orders: paired entries leg by leg when enabled, otherwise as one batch."""
    adapter = cy.adapter
    limits = cy.limits
    orphan_unwinds = cy.orphan_unwinds
    surviving = cy.surviving
    order_liquidity_key = partial(_order_liquidity_key, cy)
    if len(surviving) > 1:
        surviving = sorted(surviving, key=order_liquidity_key)
    if cy.watchdog_reduce_only:
        surviving = [o for o in surviving if o.reduce_only]
    factor_report = None
    if cy.xs_constraints is not None:
        factor_report = check_account(cy.xs_constraints, cy.account, cy.bbo, cy.foreign, surviving + orphan_unwinds)
        if not factor_report["ok"]:
            # A rounded or filtered basket is not the original hedge. Never block protective exits.
            surviving = [o for o in surviving if o.reduce_only]
            factor_report["entries_blocked"] = True
    executable = surviving + orphan_unwinds
    cy.two_leg_meta = None
    has_paired_entries = (
        any(not o.reduce_only and o.side == "buy" for o in surviving)
        and any(not o.reduce_only and o.side == "sell" for o in surviving)
    )
    if (
        limits.two_leg_sequential_mode
        and not cy.watchdog_reduce_only
        and cy.fetch_account_fn is not None
        and not isinstance(adapter, DryRunAdapter)
        and has_paired_entries
    ):
        submitted_orders, cy.placed, cy.two_leg_meta = _execute_two_leg_sequential(
            adapter,
            surviving,
            orphan_unwinds,
            account=cy.account,
            meta=cy.meta,
            bbo=cy.bbo,
            limits=limits,
            order_liquidity_key=order_liquidity_key,
            fetch_account_fn=cy.fetch_account_fn,
            fetch_bbo_fn=cy.fetch_bbo_fn,
            fetch_reference_px_fn=cy.fetch_reference_px_fn,
            fetch_book_depth_fn=cy.fetch_book_depth_fn,
            reference_px=cy.reference_px,
            book_depth_usd=cy.book_depth_usd,
            now_ms=cy.ts_now,
            eff_target_weights=cy.eff_target_weights,
            high_water_mark_usd=cy.hwm,
            capital_base_usd=cy.capital_base_usd,
            capital_floor_base_usd=cy.capital_floor_base_usd,
            eff_data_root=cy.eff_data_root,
            pair_groups=cy.pair_groups,
            foreign_coins=cy.foreign,
            foreign_oids=cy.foreign_oids,
            sibling_open_orders_by_subaccount=cy.sibling_open_orders_by_subaccount,
            own_subaccount=cy.subaccount_address or cy.sleeve_id,
            poll_interval_s=cy.two_leg_poll_interval_s,
            sleep_fn=cy.sleep_fn,
            monotonic_fn=cy.monotonic_fn,
        )
    else:
        submitted_orders = executable
        cy.placed = _submit_alo_orders(adapter, submitted_orders, meta=cy.meta, limits=limits)
    cy.factor_report = factor_report
    cy.submitted_orders = submitted_orders
    cy.surviving = surviving


def rebalance_summary(cy: RebalanceCycle) -> dict[str, Any]:
    """The summary of a normal cycle."""
    factor_report = cy.factor_report
    placed = cy.placed
    submitted_orders = cy.submitted_orders
    ok_count = sum(1 for r in placed if _order_record_succeeded(r))
    rejected_count = len(placed) - ok_count
    cycle_status = "order_rejected" if (submitted_orders and ok_count == 0 and rejected_count > 0) else "ok"
    return {
        "mode": cy.cycle_mode,
        "status": cycle_status,
        "violations": cy.cb_violations,
        "is_agent_wallet": getattr(cy.adapter, "is_agent_wallet", None),
        "sleeve_id": cy.sleeve_id,
        "subaccount_address": cy.subaccount_address,
        "risk_config_sha256": compute_risk_config_hash(cy.limits),
        "cancelled_count": cancelled_orders_count(cy.cancelled),
        "placed_count": ok_count,
        "rejected_count": rejected_count,
        "total_notional_usd": _accepted_notional_usd(submitted_orders, placed),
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
        "leverage_updates": cy.leverage_updates,
        "blocked_isolated_coins": sorted(cy.blocked_isolated_coins),
        "blocked_leverage_coins": sorted(cy.blocked_leverage_coins),
        "entry_blocked_coins": sorted(cy.blocked),
        "idle_targets": idle_target_reasons(
            cy.eff_target_weights, cy.account, cy.bbo, sent_coins={o.coin for o in submitted_orders}, foreign=cy.foreign,
            min_order_usd=cy.limits.min_order_usd,
            gates={
                "thin_book": cy.thin_blocked, "oracle_band": cy.oracle_blocked, "toxic": cy.toxic_blocked,
                "allowlist": cy.allowlist_blocked, "leverage": cy.blocked_isolated_coins | cy.blocked_leverage_coins,
                "cancel_failed": cy.cancel_failed, "stop_loss": cy.sl_active_coins, "entry_filter": cy.extra_entry_blocked,
            },
            halted_by=next(iter(cy.cb_violations), "" if factor_report is None or factor_report["ok"] else "neutrality"),
        ),
        "skipped_unquoted_coins": cy.skipped_unquoted,
        "orphan_positions": cy.orphan_positions,
        "foreign_coins": sorted(cy.foreign),
        "stp_conflicts": cy.stp_conflicts,
        **({"pretrade_neutrality": factor_report} if factor_report is not None else {}),
        **({"two_leg_sequential": cy.two_leg_meta} if cy.two_leg_meta is not None else {}),
        **({"watchdog_reduce_only": True} if cy.watchdog_reduce_only else {}),
        **cy.account_fields,
        "orders": placed,
    }
