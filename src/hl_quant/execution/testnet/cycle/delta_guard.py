"""EXEC-10: when gates drop one side of a two-sided rebalance, never leave the other side as naked beta."""

from __future__ import annotations

import math

from hl_quant.execution.testnet.cycle.context import RebalanceCycle
from hl_quant.execution.testnet.cycle.gates import _allow_order_with_cancel_failed
from hl_quant.execution.testnet.planner import _emit_sliced_alo_leg, plan_rebalance_orders
from hl_quant.risk.precision import _collared_reduce_only_px
from hl_quant.risk.violations import PlannedOrder, effective_perp_equity_usd


def guard_net_delta(cy: RebalanceCycle) -> None:
    """Compare the surviving orders with an ungated plan and rebalance them if entries were dropped."""
    # EXEC-10: When oracle_blocked / thin_blocked / leverage / funding-trap / CB / STP drops non-reduce-only
    # entry orders on one side of a two-sided rebalance, scale down opposing non-reduce-only entry legs
    # proportionally so we never open large unhedged directional beta.
    unblocked_baseline = plan_rebalance_orders(
        cy.account,
        cy.eff_target_weights,
        cy.meta,
        cy.bbo,
        cy.limits,
        funding_apr_by_coin=None,
        now_ms=0,
        exclude_coins=cy.foreign,
        reference_px=cy.reference_px,
        apply_exit_collar=cy.healthy_margin_for_collar,
    )
    asymmetry_dropped_coins = (
        cy.blocked_isolated_coins
        | cy.blocked_leverage_coins
        | cy.cancel_failed
        | cy.oracle_blocked
        | cy.thin_blocked
        | cy.toxic_blocked
        | cy.allowlist_blocked
        | cy.extra_entry_blocked
        | cy.cb_dropped_coins
        | cy.watchdog_dropped_coins
        | cy.stp_dropped_coins
        | ({o.coin for o in unblocked_baseline if not o.reduce_only} - {o.coin for o in cy.planned if not o.reduce_only})
    )
    if asymmetry_dropped_coins:
        _rebalance_after_drops(cy, unblocked_baseline)


def _order_mid_ntl(cy: RebalanceCycle, order: PlannedOrder) -> float:
    bbo = cy.bbo
    mid_p = 0.5 * (bbo[order.coin][0] + bbo[order.coin][1]) if order.coin in bbo else order.limit_px
    return order.sz * mid_p


def _signed_order_ntl(cy: RebalanceCycle, order: PlannedOrder) -> float:
    return _order_mid_ntl(cy, order) if order.side == "buy" else -_order_mid_ntl(cy, order)


def _rebalance_after_drops(cy: RebalanceCycle, unblocked_baseline: list[PlannedOrder]) -> None:
    """Scale, trim or unwind until the net after this cycle is back within the tolerance."""
    account = cy.account
    bbo = cy.bbo
    limits = cy.limits
    reference_px = cy.reference_px
    perp_eq_cycle = max(0.0, effective_perp_equity_usd(account))
    managed_scope = (
        (set(account.positions_sz) | {o.coin for o in unblocked_baseline} | {o.coin for o in cy.surviving})
        - cy.foreign
    )
    cur_net_usd = 0.0
    for c_pos in managed_scope:
        c_sz = float(account.positions_sz.get(c_pos, 0.0) or 0.0)
        if abs(c_sz) <= 1e-12:
            continue
        if c_pos in bbo:
            cur_net_usd += c_sz * 0.5 * (bbo[c_pos][0] + bbo[c_pos][1])
        elif c_pos in account.position_notional_usd and abs(float(account.position_notional_usd[c_pos] or 0.0)) > 0:
            cur_net_usd += math.copysign(abs(float(account.position_notional_usd[c_pos])), c_sz)
        elif reference_px and c_pos in reference_px and float(reference_px[c_pos] or 0.0) > 0:
            cur_net_usd += c_sz * float(reference_px[c_pos])

    intended_net_usd = cur_net_usd + sum(_signed_order_ntl(cy, o) for o in unblocked_baseline)
    raw_post_net_usd = cur_net_usd + sum(_signed_order_ntl(cy, o) for o in cy.surviving)
    net_tol = max(
        abs(intended_net_usd) + float(limits.min_order_usd),
        (max(0.0, float(limits.max_post_trade_net_delta_pct)) / 100.0) * perp_eq_cycle,
    )

    intended_buy_ntl = sum(_order_mid_ntl(cy, o) for o in unblocked_baseline if not o.reduce_only and o.side == "buy")
    intended_sell_ntl = sum(_order_mid_ntl(cy, o) for o in unblocked_baseline if not o.reduce_only and o.side == "sell")
    if abs(raw_post_net_usd) > net_tol and intended_buy_ntl > 0.0 and intended_sell_ntl > 0.0:
        cy.surviving = _scale_surviving_side(cy, intended_buy_ntl, intended_sell_ntl)

    # Portfolio-rotation delta guard: when a replacement leg is blocked (e.g. rotating
    # Long SOL -> Long BTC while Short ETH stays open, and BTC is blocked), executing the
    # reduce_only SOL close would strand Short ETH 100% unhedged. Trim/defer non-mandatory
    # opposing orders in normal rebalancing so |post_net_usd| stays within tolerance.
    post_net_usd = cur_net_usd + sum(_signed_order_ntl(cy, o) for o in cy.surviving)
    if abs(post_net_usd) > net_tol:
        excess_net = post_net_usd - intended_net_usd
        trim_side = "buy" if excess_net > 0 else ("sell" if excess_net < 0 else None)
        if trim_side is not None and (post_net_usd * excess_net > 0):
            cy.surviving = _trim_opposing_orders(cy, trim_side, excess_net)

            # Stranded held-leg delta unwind: when entry-blocking a hedge leg (e.g. BTC thin/oracle-blocked)
            # leaves an ALREADY-held opposing leg (e.g. Short ETH) naked beyond net_tol with no surviving
            # orders left to trim, emit passive reduce-only ALO unwind slices on the stranded held leg(s).
            post_net_after_trim = cur_net_usd + sum(_signed_order_ntl(cy, o) for o in cy.surviving)
            rem_excess_net = post_net_after_trim - intended_net_usd
            if abs(post_net_after_trim) > net_tol and (post_net_after_trim * rem_excess_net > 0):
                _unwind_stranded_legs(cy, managed_scope, rem_excess_net)


def _scale_surviving_side(cy: RebalanceCycle, intended_buy_ntl: float, intended_sell_ntl: float) -> list[PlannedOrder]:
    """Scale the less blocked side of the entries down to the fill share of the other side."""
    bbo = cy.bbo
    limits = cy.limits
    meta = cy.meta
    surviving = cy.surviving
    surv_buy_ntl = sum(_order_mid_ntl(cy, o) for o in surviving if not o.reduce_only and o.side == "buy")
    surv_sell_ntl = sum(_order_mid_ntl(cy, o) for o in surviving if not o.reduce_only and o.side == "sell")
    r_buy = surv_buy_ntl / intended_buy_ntl
    r_sell = surv_sell_ntl / intended_sell_ntl
    scale_side: str | None = None
    side_scale = 1.0
    if r_buy + 1e-6 < r_sell and r_sell > 0:
        scale_side = "sell"
        side_scale = max(0.0, r_buy / r_sell)
    elif r_sell + 1e-6 < r_buy and r_buy > 0:
        scale_side = "buy"
        side_scale = max(0.0, r_sell / r_buy)
    if scale_side is not None and side_scale < 1.0 - 1e-6:
        coin_totals: dict[str, tuple[float, float]] = {}
        coin_order: list[str] = []
        for o in surviving:
            if o.reduce_only or o.side != scale_side:
                continue
            if o.coin not in coin_totals:
                coin_order.append(o.coin)
                coin_totals[o.coin] = (o.sz, o.limit_px)
            else:
                prev_sz, lpx = coin_totals[o.coin]
                coin_totals[o.coin] = (prev_sz + o.sz, lpx)
        resliced_by_coin: dict[str, list[PlannedOrder]] = {}
        if side_scale > 1e-9:
            for c_name in coin_order:
                if c_name not in meta:
                    continue
                tot_sz, lpx = coin_totals[c_name]
                mid_px = 0.5 * (bbo[c_name][0] + bbo[c_name][1]) if c_name in bbo else lpx
                resliced_by_coin[c_name] = _emit_sliced_alo_leg(
                    c_name,
                    scale_side,
                    tot_sz * side_scale,
                    lpx,
                    meta[c_name].sz_decimals,
                    reduce_only=False,
                    is_full_close=False,
                    max_child_usd=limits.max_child_usd,
                    min_order_usd=limits.min_order_usd,
                    start_child_index=0,
                    ref_px=mid_px,
                )
        emitted_scaled_coins: set[str] = set()
        rebalanced_surviving: list[PlannedOrder] = []
        for o in surviving:
            if o.reduce_only or o.side != scale_side:
                rebalanced_surviving.append(o)
                continue
            if o.coin not in emitted_scaled_coins:
                emitted_scaled_coins.add(o.coin)
                rebalanced_surviving.extend(resliced_by_coin.get(o.coin, []))
        surviving = rebalanced_surviving
    return surviving


def _trim_opposing_orders(cy: RebalanceCycle, trim_side: str, excess_net: float) -> list[PlannedOrder]:
    """Trim or defer the orders that push the net away from the plan (a rotation whose new leg is blocked)."""
    bbo = cy.bbo
    limits = cy.limits
    meta = cy.meta
    surviving = cy.surviving

    def _is_trimmable(order: PlannedOrder) -> bool:
        if order.side != trim_side or order.coin not in meta:
            return False
        if order.reduce_only and order.coin in cy.sl_active_coins:
            return False
        if meta[order.coin].only_isolated and not limits.allow_only_isolated:
            return False
        return True

    trim_ntl = sum(_order_mid_ntl(cy, o) for o in surviving if _is_trimmable(o))
    if trim_ntl > 0.0:
        need_cut = min(trim_ntl, abs(excess_net))
        keep_scale = max(0.0, 1.0 - need_cut / trim_ntl)
        if keep_scale < 1.0 - 1e-6:
            grp_totals: dict[tuple[str, bool], tuple[float, float]] = {}
            grp_order: list[tuple[str, bool]] = []
            for o in surviving:
                if not _is_trimmable(o):
                    continue
                gk = (o.coin, bool(o.reduce_only))
                if gk not in grp_totals:
                    grp_order.append(gk)
                    grp_totals[gk] = (o.sz, o.limit_px)
                else:
                    p_sz, lpx = grp_totals[gk]
                    grp_totals[gk] = (p_sz + o.sz, lpx)
            resliced_grp: dict[tuple[str, bool], list[PlannedOrder]] = {}
            if keep_scale > 1e-9:
                for c_name, is_ro in grp_order:
                    tot_sz, lpx = grp_totals[(c_name, is_ro)]
                    mid_px = 0.5 * (bbo[c_name][0] + bbo[c_name][1]) if c_name in bbo else lpx
                    resliced_grp[(c_name, is_ro)] = _emit_sliced_alo_leg(
                        c_name,
                        trim_side,
                        tot_sz * keep_scale,
                        lpx,
                        meta[c_name].sz_decimals,
                        reduce_only=is_ro,
                        is_full_close=False,
                        max_child_usd=limits.max_child_usd,
                        min_order_usd=limits.min_order_usd,
                        start_child_index=0,
                        ref_px=mid_px,
                    )
            emitted_grp: set[tuple[str, bool]] = set()
            trimmed_surviving: list[PlannedOrder] = []
            for o in surviving:
                if not _is_trimmable(o):
                    trimmed_surviving.append(o)
                    continue
                gk = (o.coin, bool(o.reduce_only))
                if gk not in emitted_grp:
                    emitted_grp.add(gk)
                    trimmed_surviving.extend(resliced_grp.get(gk, []))
            surviving = trimmed_surviving
    return surviving


def _unwind_stranded_legs(cy: RebalanceCycle, managed_scope: set[str], rem_excess_net: float) -> None:
    """Add reduce-only slices on held legs whose hedge may not be opened."""
    account = cy.account
    bbo = cy.bbo
    limits = cy.limits
    meta = cy.meta
    unwind_side = "sell" if rem_excess_net > 0 else "buy"
    surv_coins = {o.coin for o in cy.surviving}
    elig_held: list[tuple[str, float, float]] = []
    for c_h in sorted(managed_scope):
        if c_h in cy.foreign or c_h in surv_coins or c_h not in bbo or c_h not in meta:
            continue
        cur_sz_h = float(account.positions_sz.get(c_h, 0.0) or 0.0)
        if (rem_excess_net > 0 and cur_sz_h <= 1e-12) or (rem_excess_net < 0 and cur_sz_h >= -1e-12):
            continue
        mid_h = 0.5 * (bbo[c_h][0] + bbo[c_h][1])
        if mid_h > 0:
            elig_held.append((c_h, abs(cur_sz_h), abs(cur_sz_h) * mid_h))
    tot_elig_ntl = sum(ntl_h for _, _, ntl_h in elig_held)
    if tot_elig_ntl > 0.0:
        unwind_frac = min(1.0, abs(rem_excess_net) / tot_elig_ntl)
        stranded_unwinds: list[PlannedOrder] = []
        for c_h, abs_sz_h, _ in elig_held:
            bid_h, ask_h, _ = bbo[c_h]
            mid_h = 0.5 * (bid_h + ask_h)
            spec_h = meta[c_h]
            close_sz_h = abs_sz_h * unwind_frac
            is_full_h = unwind_frac >= 0.999
            lim_px_h = _collared_reduce_only_px(
                unwind_side,
                bid_h,
                ask_h,
                spec_h.sz_decimals,
                ref_px=(cy.reference_px or {}).get(c_h),
                max_collar_pct=limits.max_exit_oracle_collar_pct,
                apply_collar=cy.healthy_margin_for_collar,
            )
            for u_ord in _emit_sliced_alo_leg(
                c_h,
                unwind_side,
                close_sz_h,
                lim_px_h,
                spec_h.sz_decimals,
                reduce_only=True,
                is_full_close=is_full_h,
                max_child_usd=limits.max_child_usd,
                min_order_usd=limits.min_order_usd,
                start_child_index=0,
                ref_px=mid_h,
            ):
                if _allow_order_with_cancel_failed(cy, u_ord):
                    stranded_unwinds.append(u_ord)
        if stranded_unwinds and cy.sibling_open_orders_by_subaccount:
            from hl_quant.hl_portfolio_netting import check_subaccount_stp_conflicts

            stranded_unwinds, stp_c_str = check_subaccount_stp_conflicts(
                stranded_unwinds,
                cy.sibling_open_orders_by_subaccount,
                own_subaccount=cy.subaccount_address or cy.sleeve_id,
            )
            cy.stp_conflicts.extend(stp_c_str)
        cy.surviving.extend(stranded_unwinds)
