"""Account risk, cancellation of stale orders, and the reasons a coin may not be entered."""

from __future__ import annotations

from typing import Any

from hl_quant.execution.order_replies import cancel_failed_coins
from hl_quant.execution.testnet.cycle.context import RebalanceCycle
from hl_quant.risk.precision import safe_int
from hl_quant.risk.violations import (
    FLATTEN_VIOLATIONS,
    HARD_DATA_VIOLATIONS,
    PlannedOrder,
    allowlist_blocked_coins,
    capital_loss_pct,
    check_kill_switch,
    classify_violations,
    diagnose_spot_to_perp_collateral,
    drawdown_pct,
    effective_perp_equity_usd,
    evaluate_testnet_l2_liquidity_filters,
    oracle_band_blocked_coins,
    toxic_asset_blocked_coins,
)


def assess_account(cy: RebalanceCycle) -> None:
    """Run the kill-switch and decide how far de-risking may go."""
    account = cy.account
    capital_base_usd = cy.capital_base_usd
    capital_floor_base_usd = cy.capital_floor_base_usd
    limits = cy.limits
    violations = check_kill_switch(
        account,
        cy.eff_target_weights,
        cy.bbo,
        limits,
        high_water_mark_usd=cy.hwm,
        now_ms=cy.now_ms,
        retained_coins=cy.foreign,
        oracle_equity_usd=cy.oracle_equity_usd,
        capital_base_usd=capital_base_usd,
        capital_floor_base_usd=capital_floor_base_usd,
    )
    # Persist the account view the kill-switch evaluated, so the audit trail (and /metrics) show
    # equity, drawdown and orphan exposure even on cycles where nothing trips.
    orphan_notional_usd = sum(abs(float(account.position_notional_usd.get(c, 0.0) or 0.0)) for c in cy.orphan_positions)
    collateral_diag = diagnose_spot_to_perp_collateral(account)
    account_fields: dict[str, Any] = {
        "equity_usd": round(account.equity_usd, 6),
        "perps_equity_usd": collateral_diag["perps_equity_usd"],
        "spot_usdc_usd": collateral_diag["spot_usdc_usd"],
        "available_spot_usdc_usd": collateral_diag["available_spot_usdc_usd"],
        "spot_to_perp_transfer_needed": collateral_diag["spot_to_perp_transfer_needed"],
        "free_margin_usd": round(account.free_margin_usd, 6),
        "drawdown_pct": round(drawdown_pct(cy.eff_dd_eq, cy.hwm), 4),
        "orphan_notional_usd": round(orphan_notional_usd, 4),
        "positions_sz": {
            str(c): round(float(sz), 8)
            for c, sz in sorted(account.positions_sz.items())
            if abs(float(sz or 0.0)) > 1e-12
        },
        "target_weights": {
            str(c): round(float(w), 6)
            for c, w in sorted(cy.eff_target_weights.items())
            if abs(float(w or 0.0)) > 1e-9
        },
    }
    floor_base = capital_floor_base_usd if capital_floor_base_usd is not None else capital_base_usd
    cap_loss = capital_loss_pct(cy.eff_dd_eq, floor_base)
    if cap_loss is not None:
        # ``capital_base_usd`` stays the net external deposits (equity-curve consumers read it as
        # such); the floor itself is measured against the unit-NAV ``capital_floor_base_usd``.
        account_fields["capital_base_usd"] = round(float(capital_base_usd or floor_base or 0.0), 6)
        account_fields["capital_floor_base_usd"] = round(float(floor_base or 0.0), 6)
        account_fields["capital_loss_pct"] = round(cap_loss, 4)

    _, cy.account_risk, drawdown_breach = classify_violations(violations)
    drawdown_breach = drawdown_breach or any(v.startswith(FLATTEN_VIOLATIONS) for v in violations)
    cy.hard_data = any(v.startswith(HARD_DATA_VIOLATIONS) for v in violations)
    # Reduce-only de-risking is allowed unless the account snapshot itself is untrustworthy; a
    # missing-quote feed gap only removes the affected coins from the BBO planner.
    cy.derisk_allowed = bool(violations) and limits.derisk_on_kill_switch and not cy.hard_data
    cy.flatten = cy.derisk_allowed and cy.account_risk and drawdown_breach and limits.flatten_on_drawdown
    cy.account_fields = account_fields
    cy.violations = violations


def cancel_stale_orders(cy: RebalanceCycle) -> None:
    """Cancel the open orders in the scope of this cycle and remember the coins where that failed."""
    account = cy.account
    # Account-risk emergency (or explicit opt-in) cancels ALL open orders on the address. Otherwise
    # (normal cycle or a data-integrity halt) only orders in the rebalance scope are cancelled and
    # orders positively identified as another engine's (MM) are preserved.
    if (cy.violations and cy.account_risk) or cy.cancel_unmanaged_orders:
        orders_to_cancel = list(account.open_orders)
    else:
        managed_coins = (set(cy.eff_target_weights.keys()) | set(account.positions_sz.keys()) | set(cy.skipped_unquoted)) - cy.foreign
        orders_to_cancel = [
            o
            for o in account.open_orders
            if str(o.get("coin") or "") in managed_coins and safe_int(o.get("oid")) not in cy.foreign_oids
        ]
    cancelled: list[dict[str, Any]] = []
    if orders_to_cancel:
        try:
            cancelled = cy.adapter.cancel_all_open_orders(orders_to_cancel) or []
        except Exception as exc:
            cancelled = [{"mode": cy.cycle_mode, "error": f"{type(exc).__name__}: {exc}", "requests": orders_to_cancel}]
    # Never stack new exposure on a coin whose old orders may still rest, and never open exposure
    # into a book that is dislocated from the oracle or too thin/wide; reduce-only orders remain allowed.
    cy.cancel_failed = cancel_failed_coins(cancelled, orders_to_cancel) if orders_to_cancel else set()
    cy.cancelled = cancelled
    cy.orders_to_cancel = orders_to_cancel


def resolve_entry_gates(cy: RebalanceCycle) -> None:
    """Collect every reason not to open a coin: oracle band, thin book, allowlist, toxic funding, broken pair."""
    account = cy.account
    bbo = cy.bbo
    eff_target_weights = cy.eff_target_weights
    limits = cy.limits
    oracle_blocked = oracle_band_blocked_coins(bbo, cy.reference_px, limits)
    perp_eq_for_collar = effective_perp_equity_usd(account)
    free_pct_for_collar = (account.free_margin_usd / perp_eq_for_collar * 100.0) if perp_eq_for_collar > 0 else 0.0
    cy.healthy_margin_for_collar = free_pct_for_collar >= limits.min_free_margin_pct
    est_entry_notional_by_coin: dict[str, float] = {}
    if perp_eq_for_collar > 0:
        for c_t, w_t in eff_target_weights.items():
            if c_t not in bbo:
                continue
            mid_t = 0.5 * (bbo[c_t][0] + bbo[c_t][1])
            cur_ntl_t = float(account.positions_sz.get(c_t, 0.0) or 0.0) * mid_t
            tgt_ntl_t = perp_eq_for_collar * float(w_t)
            if cur_ntl_t * tgt_ntl_t < 0:
                est_entry_notional_by_coin[c_t] = abs(tgt_ntl_t)
            elif abs(tgt_ntl_t) > abs(cur_ntl_t):
                est_entry_notional_by_coin[c_t] = abs(tgt_ntl_t) - abs(cur_ntl_t)
    l2_liquidity_rejections = evaluate_testnet_l2_liquidity_filters(
        bbo,
        limits,
        book_depth_usd=cy.book_depth_usd,
        order_notional_by_coin=est_entry_notional_by_coin,
    )
    thin_blocked = set(l2_liquidity_rejections.keys())
    allowlist_blocked = allowlist_blocked_coins(
        set(eff_target_weights) | set(bbo) | {str(c) for c in (cy.blocked_entry_coins or set()) if c},
        limits,
    )
    toxic_blocked = toxic_asset_blocked_coins(
        set(eff_target_weights) | set(bbo),
        cy.asset_ctxs,
        limits,
        funding_apr_by_coin=cy.funding_apr_by_coin,
    )
    extra_entry_blocked = {str(c) for c in (cy.blocked_entry_coins or set()) if c} | cy.sl_active_coins
    extra_upper = {c.upper() for c in extra_entry_blocked} | {
        str(c).strip().upper() for c in limits.blocked_coins if str(c).strip()
    }
    extra_entry_blocked |= {c for c in eff_target_weights if c.upper() in extra_upper}
    extra_entry_blocked |= {c for c in account.positions_sz if c.upper() in extra_upper}
    if cy.pair_groups:
        pre_leg_blocked = oracle_blocked | thin_blocked | toxic_blocked | allowlist_blocked
        healthy_pair_coins: set[str] = set()
        blocked_pair_coins: set[str] = set()
        for pw in cy.pair_groups:
            if not isinstance(pw, dict):
                continue
            pw_coins = [c for c in pw if c not in cy.foreign]
            if any(c in (pre_leg_blocked | extra_entry_blocked) for c in pw_coins):
                if any(c in pre_leg_blocked for c in pw_coins):
                    blocked_pair_coins.update(pw_coins)
            else:
                healthy_pair_coins.update(pw_coins)
        for c in blocked_pair_coins - healthy_pair_coins:
            extra_entry_blocked.add(c)
    cy.entry_blocked = cy.cancel_failed | oracle_blocked | thin_blocked | toxic_blocked | allowlist_blocked | extra_entry_blocked

    cy.rejection_reasons = {c: list(rs) for c, rs in sorted(l2_liquidity_rejections.items())}
    for c_al in sorted(allowlist_blocked):
        cy.rejection_reasons.setdefault(c_al, []).append("testnet_universe_not_allowlisted")
    cy.allowlist_blocked = allowlist_blocked
    cy.extra_entry_blocked = extra_entry_blocked
    cy.l2_liquidity_rejections = l2_liquidity_rejections
    cy.oracle_blocked = oracle_blocked
    cy.thin_blocked = thin_blocked
    cy.toxic_blocked = toxic_blocked


def index_uncancelled_orders(cy: RebalanceCycle) -> None:
    """Group the orders that may still rest by coin and side."""
    # Track uncancelled open orders by (coin, side) so cancel failures never stack duplicate reduce-only closes.
    cy.uncancelled_by_coin_side = {}
    if cy.cancel_failed:
        for oo in cy.orders_to_cancel:
            if not isinstance(oo, dict):
                continue
            c_oo = str(oo.get("coin") or "").strip()
            if c_oo not in cy.cancel_failed:
                continue
            s_raw = str(oo.get("side") or "").strip().upper()
            s_norm = "buy" if s_raw in {"B", "BUY"} else ("sell" if s_raw in {"A", "S", "SELL"} else "")
            if s_norm:
                cy.uncancelled_by_coin_side.setdefault((c_oo, s_norm), []).append(oo)


def _allow_order_with_cancel_failed(cy: RebalanceCycle, order: PlannedOrder) -> bool:
    """Whether ``order`` may be sent although old orders of its coin may still rest."""
    if order.coin not in cy.cancel_failed:
        return True
    if not order.reduce_only:
        return False
    same_side_oo = cy.uncancelled_by_coin_side.get((order.coin, order.side))
    if not same_side_oo:
        return True
    if not cy.flatten:
        return False
    if not all(bool(o_rest.get("reduceOnly")) for o_rest in same_side_oo):
        return False
    rest_sz = 0.0
    for o_rest in same_side_oo:
        try:
            rest_sz += abs(float(o_rest.get("sz", o_rest.get("origSz", 0.0)) or 0.0))
        except (TypeError, ValueError):
            return False
    cur_abs = abs(float(cy.account.positions_sz.get(order.coin, 0.0) or 0.0))
    return rest_sz + 1e-9 < cur_abs
