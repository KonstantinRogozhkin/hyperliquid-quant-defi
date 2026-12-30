"""Step 1: buy or sell what the missing leg lacks."""

from __future__ import annotations

from hl_quant.execution.order_replies import _extract_ioc_filled_sz, _order_record_succeeded
from hl_quant.execution.testnet.leg_reconcile.checks import (
    _compute_imbalance,
    _deep_enough,
    _eff_max_imbalance,
    _reconcile_ioc_passes_stp,
)
from hl_quant.execution.testnet.leg_reconcile.context import LegReconcile
from hl_quant.risk.precision import _ioc_cross_price, round_hl_size
from hl_quant.risk.violations import PlannedOrder, _effective_entry_oracle_dev_cap


def chase_missing_leg(rc: LegReconcile) -> None:
    """Send IOC orders for the leg whose fill would shrink the imbalance."""
    eff_limits = rc.eff_limits
    # 1) Try chasing the missing opposing leg with separate IOC orders if spread & oracle dev pass gates.
    # A coin gets a further child only while its size is cut by ``max_child_usd`` and the last fill is visible.
    chase_done: set[str] = set()
    for c, w in (cw for cw in sorted(rc.target_weights.items()) for _ in range(max(1, int(rc.max_fallback_children)))):
        if not rc.allow_entry_orders:
            break
        if c in chase_done:
            continue
        if abs(rc.imbalance_usd) <= _eff_max_imbalance(rc, rc.perp_eq):
            break
        if c in rc.foreign or c in rc.preserved_pair_coins or c in rc.pending_cancel_coins or c not in rc.meta or c not in rc.bbo_snap:
            continue
        if c.upper() in rc.entry_blocked_upper:
            continue
        bid, ask, _ = rc.bbo_snap[c]
        mid = 0.5 * (bid + ask)
        if mid <= 0.0:
            continue
        cur_sz = float(rc.acct.positions_sz.get(c, 0.0) or 0.0)
        target_sz = (rc.perp_eq * float(w)) / mid
        delta_sz = target_sz - cur_sz
        delta_usd = delta_sz * mid
        if delta_usd * rc.imbalance_usd >= 0.0:
            continue
        chase_usd = min(abs(delta_usd), abs(rc.imbalance_usd))
        is_sliced = 0.0 < float(eff_limits.max_child_usd) < chase_usd
        if is_sliced:
            chase_usd = float(eff_limits.max_child_usd)
        if chase_usd < eff_limits.min_order_usd:
            continue
        spread_bps = (ask - bid) / mid * 10_000.0
        if eff_limits.max_entry_spread_bps > 0.0 and spread_bps > eff_limits.max_entry_spread_bps:
            continue
        r_px = float(rc.ref_px.get(c, 0.0) or 0.0)
        coin_dev_cap = _effective_entry_oracle_dev_cap(c, eff_limits)
        if coin_dev_cap > 0.0 and r_px > 0.0:
            if abs(mid - r_px) / r_px * 100.0 > coin_dev_cap:
                continue
        if not _deep_enough(rc, c, chase_usd):
            continue
        side = "buy" if delta_sz > 0 else "sell"
        spec = rc.meta[c]
        eff_ioc_collar_bps = (
            min(float(eff_limits.ioc_chase_slippage_bps), float(eff_limits.max_ioc_slippage_bps))
            if float(eff_limits.max_ioc_slippage_bps) > 0.0
            else float(eff_limits.ioc_chase_slippage_bps)
        )
        cross_px = _ioc_cross_price(
            side,
            bid,
            ask,
            spec.sz_decimals,
            collar_bps=eff_ioc_collar_bps,
            ref_px=r_px,
            max_oracle_dev_pct=coin_dev_cap,
        )
        sz_denom = max(mid, cross_px) if side == "buy" else mid
        sz_rounded = round_hl_size(chase_usd / sz_denom, spec.sz_decimals)
        if sz_rounded <= 0.0 or sz_rounded * cross_px < eff_limits.min_order_usd:
            continue
        ord_ioc = PlannedOrder(
            coin=c,
            side=side,
            limit_px=cross_px,
            sz=sz_rounded,
            notional_usd=round(sz_rounded * cross_px, 2),
            tif="Ioc",
            reduce_only=False,
        )
        if not _reconcile_ioc_passes_stp(rc, ord_ioc):
            continue
        resp = rc.adapter.place_ioc_order(ord_ioc)
        rc.actions.append({"action": "chase_ioc", "order": ord_ioc.to_dict(), "response": resp})
        chase_done.add(c)
        if _order_record_succeeded(resp):
            acct_after = rc.fetch_account_fn()
            refreshed_imb, refreshed_eq = _compute_imbalance(rc, acct_after, rc.bbo_snap)
            if abs(refreshed_imb - rc.imbalance_usd) > 1e-6:
                rc.acct = acct_after
                rc.imbalance_usd = refreshed_imb
                rc.perp_eq = refreshed_eq
                if is_sliced:
                    chase_done.discard(c)
            else:
                confirmed_sz, has_statuses = _extract_ioc_filled_sz(resp)
                if has_statuses:
                    if confirmed_sz > 0.0:
                        rc.imbalance_usd += (confirmed_sz * mid) if side == "buy" else -(confirmed_sz * mid)
                else:
                    rc.imbalance_usd += (sz_rounded * mid) if side == "buy" else -(sz_rounded * mid)
