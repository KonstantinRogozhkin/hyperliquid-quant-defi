"""Step 2: shrink the leg that filled too much."""

from __future__ import annotations

from hl_quant.execution.order_replies import _extract_ioc_filled_sz, _order_record_succeeded
from hl_quant.execution.testnet.leg_reconcile.checks import (
    _compute_imbalance,
    _eff_max_imbalance,
    _reconcile_ioc_passes_stp,
)
from hl_quant.execution.testnet.leg_reconcile.context import LegReconcile
from hl_quant.risk.precision import _collared_reduce_only_px, _ioc_cross_price, round_hl_size
from hl_quant.risk.violations import PlannedOrder


def unwind_excess_leg(rc: LegReconcile) -> None:
    """Reduce-only IOC on a tight book, a passive order at the oracle collar otherwise."""
    eff_limits = rc.eff_limits
    # 2) Unwind the filled/excess leg with reduce_only=True (IOC if spread tight, else oracle-collared ALO).
    for c in rc.managed_coins:
        if abs(rc.imbalance_usd) <= _eff_max_imbalance(rc, rc.perp_eq):
            break
        if c in rc.preserved_pair_coins or c not in rc.meta or c not in rc.bbo_snap:
            continue
        cur_sz = float(rc.acct.positions_sz.get(c, 0.0) or 0.0)
        if abs(cur_sz) <= 1e-12:
            continue
        if (rc.imbalance_usd > 0.0 and cur_sz <= 0.0) or (rc.imbalance_usd < 0.0 and cur_sz >= 0.0):
            continue
        bid, ask, _ = rc.bbo_snap[c]
        mid = 0.5 * (bid + ask)
        if mid <= 0.0:
            continue
        spec = rc.meta[c]
        unwind_usd = min(abs(cur_sz) * mid, abs(rc.imbalance_usd))
        sz_rounded = min(abs(cur_sz), round_hl_size(unwind_usd / mid, spec.sz_decimals))
        if sz_rounded <= 0.0 or sz_rounded * mid < eff_limits.min_order_usd:
            if abs(cur_sz) * mid >= eff_limits.min_order_usd:
                sz_rounded = round_hl_size(abs(cur_sz), spec.sz_decimals)
            else:
                continue
        side = "sell" if cur_sz > 0 else "buy"
        spread_bps = (ask - bid) / mid * 10_000.0
        tight_spread_bps = eff_limits.max_entry_spread_bps if eff_limits.max_entry_spread_bps > 0.0 else 10.0
        r_px = float(rc.ref_px.get(c, 0.0) or 0.0)
        if spread_bps <= tight_spread_bps:
            eff_unwind_collar_bps = (
                min(float(eff_limits.ioc_chase_slippage_bps), float(eff_limits.max_ioc_slippage_bps))
                if float(eff_limits.max_ioc_slippage_bps) > 0.0
                else float(eff_limits.ioc_chase_slippage_bps)
            )
            cross_px = _ioc_cross_price(
                side,
                bid,
                ask,
                spec.sz_decimals,
                collar_bps=eff_unwind_collar_bps,
                ref_px=r_px,
                max_oracle_dev_pct=eff_limits.max_exit_oracle_collar_pct,
            )
            ord_ro = PlannedOrder(
                coin=c,
                side=side,
                limit_px=cross_px,
                sz=sz_rounded,
                notional_usd=round(sz_rounded * cross_px, 2),
                tif="Ioc",
                reduce_only=True,
            )
            if not _reconcile_ioc_passes_stp(rc, ord_ro):
                continue
            resp = rc.adapter.place_ioc_order(ord_ro)
            kind = "unwind_ioc"
        else:
            alo_px = _collared_reduce_only_px(
                side,
                bid,
                ask,
                spec.sz_decimals,
                ref_px=r_px if r_px > 0.0 else None,
                max_collar_pct=eff_limits.max_exit_oracle_collar_pct,
                apply_collar=True,
            )
            ord_ro = PlannedOrder(
                coin=c,
                side=side,
                limit_px=alo_px,
                sz=sz_rounded,
                notional_usd=round(sz_rounded * alo_px, 2),
                tif="Alo",
                reduce_only=True,
            )
            resp = rc.adapter.place_alo_order(ord_ro)
            kind = "unwind_alo"
        rc.actions.append({"action": kind, "order": ord_ro.to_dict(), "response": resp})
        if kind == "unwind_alo":
            rc.unwind_statuses.append(kind)
            if _order_record_succeeded(resp):
                rc.resting_alo_unwind_coins.add(c)
        elif kind == "unwind_ioc":
            did_fill = False
            acct_refreshed = False
            confirmed_sz_ioc = 0.0
            acct_after = rc.fetch_account_fn()
            refreshed_imb, refreshed_eq = _compute_imbalance(rc, acct_after, rc.bbo_snap)
            if abs(refreshed_imb - rc.imbalance_usd) > 1e-6:
                rc.acct = acct_after
                rc.imbalance_usd = refreshed_imb
                rc.perp_eq = refreshed_eq
                did_fill = True
                acct_refreshed = True
            elif _order_record_succeeded(resp):
                confirmed_sz_ioc, has_statuses = _extract_ioc_filled_sz(resp)
                if has_statuses:
                    if confirmed_sz_ioc > 0.0:
                        rc.imbalance_usd += (confirmed_sz_ioc * mid) if side == "buy" else -(confirmed_sz_ioc * mid)
                        did_fill = True
                else:
                    confirmed_sz_ioc = sz_rounded
                    rc.imbalance_usd += (sz_rounded * mid) if side == "buy" else -(sz_rounded * mid)
                    did_fill = True
            if did_fill:
                rc.unwind_statuses.append(kind)
            # When no beta fallback is permitted (e.g. --watchdog-only) and remaining imbalance STILL
            # exceeds tolerance after a 0-fill OR partial-fill IOC unwind, leave a passive oracle-collared
            # reduce-only ALO unwind resting on the residual exposure.
            if not (rc.allow_entry_orders and rc.enable_beta_hedge_fallback) and abs(rc.imbalance_usd) > _eff_max_imbalance(rc, rc.perp_eq):
                if acct_refreshed:
                    cur_sz_rem_signed = float(rc.acct.positions_sz.get(c, 0.0) or 0.0)
                    cur_sz_rem = abs(cur_sz_rem_signed) if (
                        (rc.imbalance_usd > 0.0 and cur_sz_rem_signed > 0.0)
                        or (rc.imbalance_usd < 0.0 and cur_sz_rem_signed < 0.0)
                    ) else 0.0
                else:
                    cur_sz_rem = max(0.0, abs(cur_sz) - confirmed_sz_ioc)
                rem_unwind_usd = min(cur_sz_rem * mid, abs(rc.imbalance_usd))
                rem_sz = min(cur_sz_rem, round_hl_size(rem_unwind_usd / mid, spec.sz_decimals))
                if rem_sz <= 0.0 or rem_sz * mid < eff_limits.min_order_usd:
                    if cur_sz_rem * mid >= eff_limits.min_order_usd:
                        rem_sz = round_hl_size(cur_sz_rem, spec.sz_decimals)
                    else:
                        rem_sz = 0.0
                if rem_sz > 0.0:
                    alo_px = _collared_reduce_only_px(
                        side,
                        bid,
                        ask,
                        spec.sz_decimals,
                        ref_px=r_px if r_px > 0.0 else None,
                        max_collar_pct=eff_limits.max_exit_oracle_collar_pct,
                        apply_collar=True,
                    )
                    ord_fb_alo = PlannedOrder(
                        coin=c,
                        side=side,
                        limit_px=alo_px,
                        sz=rem_sz,
                        notional_usd=round(rem_sz * alo_px, 2),
                        tif="Alo",
                        reduce_only=True,
                    )
                    resp_fb_alo = rc.adapter.place_alo_order(ord_fb_alo)
                    rc.actions.append({"action": "unwind_alo_after_unfilled_ioc", "order": ord_fb_alo.to_dict(), "response": resp_fb_alo})
                    rc.unwind_statuses.append("unwind_alo")
                    if _order_record_succeeded(resp_fb_alo):
                        rc.resting_alo_unwind_coins.add(c)
