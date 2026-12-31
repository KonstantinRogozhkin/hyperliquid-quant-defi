"""How far the legs are apart, how much is tolerated, and the filters an order has to pass."""

from __future__ import annotations

import math

from hl_quant.execution.testnet.leg_reconcile.context import LegReconcile
from hl_quant.risk.violations import AccountSnapshot, PlannedOrder, effective_perp_equity_usd


def _eff_max_imbalance(rc: LegReconcile, eq: float) -> float:
    if rc.max_residual_delta_pct_nav > 0.0:
        pct_usd = max(0.0, eq) * (float(rc.max_residual_delta_pct_nav) / 100.0)
        if rc.max_unhedged_leg_usd > 0.0:
            return max(rc.eff_limits.min_order_usd, min(float(rc.max_unhedged_leg_usd), pct_usd))
        return max(rc.eff_limits.min_order_usd, pct_usd)
    return float(rc.max_unhedged_leg_usd)


def _compute_imbalance(
    rc: LegReconcile, acct: AccountSnapshot, bbo_snap: dict[str, tuple[float, float, int]]
) -> tuple[float, float]:
    """``(net USD away from the intended net, perp equity)``."""
    perp_eq = max(0.0, effective_perp_equity_usd(acct))
    managed = (set(rc.target_weights.keys()) | set(acct.positions_sz.keys())) - rc.foreign
    net_usd = 0.0
    for c in managed:
        sz = float(acct.positions_sz.get(c, 0.0) or 0.0)
        if abs(sz) <= 1e-12:
            continue
        if c in acct.position_notional_usd and abs(float(acct.position_notional_usd[c])) > 0.0:
            net_usd += float(acct.position_notional_usd[c])
        elif c in bbo_snap:
            mid_p = 0.5 * (bbo_snap[c][0] + bbo_snap[c][1])
            net_usd += sz * mid_p
    net_weight = rc.expected_net_weight
    if net_weight is None:
        net_weight = sum(float(w) for c, w in rc.target_weights.items() if c not in rc.foreign)
    return net_usd - perp_eq * net_weight, perp_eq


def _reconcile_ioc_passes_stp(rc: LegReconcile, ord_cand: PlannedOrder) -> bool:
    if not rc.sibling_open_orders_by_subaccount:
        return True
    from hl_quant.hl_portfolio_netting import check_subaccount_stp_conflicts

    kept, conflicts = check_subaccount_stp_conflicts(
        [ord_cand],
        rc.sibling_open_orders_by_subaccount,
        own_subaccount=rc.own_subaccount,
    )
    if conflicts or not kept:
        rc.actions.append(
            {
                "action": "ioc_stp_blocked",
                "order": ord_cand.to_dict(),
                "conflicts": len(conflicts),
            }
        )
        return False
    return True


def _deep_enough(rc: LegReconcile, coin: str, order_usd: float) -> bool:
    depth_mult = max(0.0, float(rc.eff_limits.min_entry_depth_order_mult))
    req_d = max(float(rc.eff_limits.min_entry_top5_depth_usd), order_usd * depth_mult)
    if rc.depth_snap is None or req_d <= 0.0:
        return True
    return coin in rc.depth_snap and all(math.isfinite(d) and d >= req_d for d in rc.depth_snap[coin])
