"""Step 3: hedge what is left with BTC or ETH."""

from __future__ import annotations

from typing import Any

from hl_quant.execution.order_replies import _extract_ioc_filled_sz, _order_record_succeeded
from hl_quant.execution.testnet.leg_reconcile.checks import (
    _compute_imbalance,
    _deep_enough,
    _eff_max_imbalance,
    _reconcile_ioc_passes_stp,
)
from hl_quant.execution.testnet.leg_reconcile.context import LegReconcile
from hl_quant.execution.testnet.leverage import _entry_leverage_set
from hl_quant.risk.precision import _collared_reduce_only_px, _ioc_cross_price, round_hl_size
from hl_quant.risk.violations import PlannedOrder, _effective_entry_oracle_dev_cap


def _next_fallback_order(rc: LegReconcile, cur_imbalance: float) -> PlannedOrder | None:
    eff_limits = rc.eff_limits
    for fb_coin in rc.residual_hedge_fallback_coins:
        fb_up = str(fb_coin or "").strip().upper()
        if (rc.allowed_entry_upper and fb_up not in rc.allowed_entry_upper) or fb_up in rc.blocked_entry_upper:
            continue
        if fb_coin in rc.foreign or fb_coin in rc.failed_fb_coins or fb_coin not in rc.meta or fb_coin not in rc.bbo_snap:
            continue
        bid, ask, _ = rc.bbo_snap[fb_coin]
        mid = 0.5 * (bid + ask)
        if mid <= 0.0:
            continue
        spread_bps = (ask - bid) / mid * 10_000.0
        if eff_limits.max_entry_spread_bps > 0.0 and spread_bps > eff_limits.max_entry_spread_bps:
            continue
        r_px = float(rc.ref_px.get(fb_coin, 0.0) or 0.0)
        fb_dev_cap = _effective_entry_oracle_dev_cap(fb_coin, eff_limits)
        if fb_dev_cap > 0.0 and r_px > 0.0:
            if abs(mid - r_px) / r_px * 100.0 > fb_dev_cap:
                continue
        hedge_usd = min(abs(cur_imbalance), float(eff_limits.max_child_usd))
        if hedge_usd < eff_limits.min_order_usd or not _deep_enough(rc, fb_coin, hedge_usd):
            continue
        side = "sell" if cur_imbalance > 0.0 else "buy"
        spec = rc.meta[fb_coin]
        eff_fb_collar_bps = (
            min(float(eff_limits.ioc_chase_slippage_bps), float(eff_limits.max_ioc_slippage_bps))
            if float(eff_limits.max_ioc_slippage_bps) > 0.0
            else float(eff_limits.ioc_chase_slippage_bps)
        )
        cross_px = _ioc_cross_price(
            side,
            bid,
            ask,
            spec.sz_decimals,
            collar_bps=eff_fb_collar_bps,
            ref_px=r_px,
            max_oracle_dev_pct=fb_dev_cap,
        )
        sz_denom = max(mid, cross_px) if side == "buy" else mid
        sz_rounded = round_hl_size(hedge_usd / sz_denom, spec.sz_decimals)
        if sz_rounded <= 0.0 or sz_rounded * cross_px < eff_limits.min_order_usd:
            continue
        return PlannedOrder(
            coin=fb_coin,
            side=side,
            limit_px=cross_px,
            sz=sz_rounded,
            notional_usd=round(sz_rounded * cross_px, 2),
            tif="Ioc",
            reduce_only=False,
        )
    return None


def hedge_residual_delta(rc: LegReconcile) -> dict[str, Any] | None:
    """Run the fallback when it is allowed and still needed; ``None`` leaves the status to the caller."""
    rc.allowed_entry_upper = {
        str(x).strip().upper() for x in (rc.eff_limits.allowed_entry_coins or ()) if str(x).strip()
    }
    rc.blocked_entry_upper = {
        str(x).strip().upper() for x in (rc.eff_limits.blocked_coins or ()) if str(x).strip()
    } | rc.entry_blocked_upper

    # 3) Residual Delta Catch-Up Hedge via liquid beta fallback (BTC / ETH) if imbalance still persists.
    if (
        rc.allow_entry_orders
        and rc.enable_beta_hedge_fallback
        and abs(rc.imbalance_usd) > _eff_max_imbalance(rc, rc.perp_eq)
        and _next_fallback_order(rc, rc.imbalance_usd) is not None
    ):
        return _run_fallback(rc)
    return None


def _run_fallback(rc: LegReconcile) -> dict[str, Any] | None:
    # Coordinate with any resting reduce-only ALO unwinds from Step 2 before opening a fallback hedge:
    # cancel and confirm cancellation so both cannot neutralize the same exposure.
    cancelled_alo_unwinds = False
    if rc.resting_alo_unwind_coins:
        rc.acct = rc.fetch_account_fn()
        open_unwinds = [
            o
            for o in rc.acct.open_orders
            if str(o.get("coin") or "") not in rc.foreign
            and str(o.get("coin") or "") in rc.resting_alo_unwind_coins
        ]
        if open_unwinds:
            rc.adapter.cancel_all_open_orders(open_unwinds, fast=True)
            cancelled_alo_unwinds = True
            rc.actions.append({"action": "cancel_unwind_alo", "count": len(open_unwinds)})
            rc.acct = rc.fetch_account_fn()
            still_resting = [
                o
                for o in rc.acct.open_orders
                if str(o.get("coin") or "") not in rc.foreign
                and str(o.get("coin") or "") in rc.resting_alo_unwind_coins
            ]
            rc.imbalance_usd, rc.perp_eq = _compute_imbalance(rc, rc.acct, rc.bbo_snap)
            if still_resting:
                return {
                    "status": "unwound_alo_cancel_unconfirmed",
                    "imbalance_usd": round(rc.imbalance_usd, 2),
                    "actions": rc.actions,
                }
        else:
            rc.imbalance_usd, rc.perp_eq = _compute_imbalance(rc, rc.acct, rc.bbo_snap)
        if abs(rc.imbalance_usd) <= _eff_max_imbalance(rc, rc.perp_eq):
            return {"status": "hedged", "imbalance_usd": round(rc.imbalance_usd, 2), "actions": rc.actions}

    fb_succeeded = 0
    for _child_idx in range(max(1, int(rc.max_fallback_children))):
        if abs(rc.imbalance_usd) <= _eff_max_imbalance(rc, rc.perp_eq):
            break
        ord_fb = _next_fallback_order(rc, rc.imbalance_usd)
        if ord_fb is None:
            break
        if not _reconcile_ioc_passes_stp(rc, ord_fb) or not _entry_leverage_set(rc.adapter, rc.acct, rc.meta[ord_fb.coin], rc.eff_limits):
            rc.failed_fb_coins.add(ord_fb.coin)
            continue
        resp = rc.adapter.place_ioc_order(ord_fb)
        rc.actions.append({"action": "fallback_hedge_ioc", "order": ord_fb.to_dict(), "response": resp})
        if _order_record_succeeded(resp):
            fb_succeeded += 1
            acct_after = rc.fetch_account_fn()
            refreshed_imb, refreshed_eq = _compute_imbalance(rc, acct_after, rc.bbo_snap)
            if abs(refreshed_imb - rc.imbalance_usd) > 1e-6:
                rc.acct = acct_after
                rc.imbalance_usd = refreshed_imb
                rc.perp_eq = refreshed_eq
            else:
                confirmed_sz, _ = _extract_ioc_filled_sz(resp)
                if confirmed_sz > 0.0:
                    fb_bid, fb_ask, _ = rc.bbo_snap[ord_fb.coin]
                    fb_mid = 0.5 * (fb_bid + fb_ask)
                    rc.imbalance_usd += (confirmed_sz * fb_mid) if ord_fb.side == "buy" else -(confirmed_sz * fb_mid)
                    # Snapshot has not caught up with confirmed fill yet -> stop instead of double-hedging.
                    break
                # Exchange snapshot showed zero fill progress on this coin; try next fallback coin.
                rc.failed_fb_coins.add(ord_fb.coin)
        else:
            rc.failed_fb_coins.add(ord_fb.coin)

    # If we cancelled resting ALO unwinds and residual imbalance still exceeds tolerance (either all
    # fallback IOCs failed or only a partial fallback succeeded), restore a resized reduce-only ALO unwind.
    restored_alo = False
    if cancelled_alo_unwinds and abs(rc.imbalance_usd) > _eff_max_imbalance(rc, rc.perp_eq):
        restored_alo = _restore_unwinds(rc)

    if fb_succeeded > 0:
        fb_status = (
            "hedged_fallback_ioc"
            if abs(rc.imbalance_usd) <= _eff_max_imbalance(rc, rc.perp_eq)
            else "partial_fallback_ioc"
        )
        return {"status": fb_status, "imbalance_usd": round(rc.imbalance_usd, 2), "actions": rc.actions}

    if cancelled_alo_unwinds and not restored_alo:
        return {"status": "unwind_alo_restore_failed", "imbalance_usd": round(rc.imbalance_usd, 2), "actions": rc.actions}
    return None


def _restore_unwinds(rc: LegReconcile) -> bool:
    """Put resized reduce-only orders back after the fallback failed to cover the imbalance."""
    eff_limits = rc.eff_limits
    restored_alo = False
    for c_restore in sorted(rc.resting_alo_unwind_coins):
        if abs(rc.imbalance_usd) <= _eff_max_imbalance(rc, rc.perp_eq):
            break
        if c_restore not in rc.meta or c_restore not in rc.bbo_snap:
            continue
        cur_sz = float(rc.acct.positions_sz.get(c_restore, 0.0) or 0.0)
        if abs(cur_sz) <= 1e-12:
            continue
        if (rc.imbalance_usd > 0.0 and cur_sz <= 0.0) or (rc.imbalance_usd < 0.0 and cur_sz >= 0.0):
            continue
        bid, ask, _ = rc.bbo_snap[c_restore]
        mid = 0.5 * (bid + ask)
        if mid <= 0.0:
            continue
        spec = rc.meta[c_restore]
        unwind_usd = min(abs(cur_sz) * mid, abs(rc.imbalance_usd))
        sz_rounded = min(abs(cur_sz), round_hl_size(unwind_usd / mid, spec.sz_decimals))
        if sz_rounded <= 0.0 or sz_rounded * mid < eff_limits.min_order_usd:
            continue
        side = "sell" if cur_sz > 0 else "buy"
        r_px = float(rc.ref_px.get(c_restore, 0.0) or 0.0)
        alo_px = _collared_reduce_only_px(
            side,
            bid,
            ask,
            spec.sz_decimals,
            ref_px=r_px if r_px > 0.0 else None,
            max_collar_pct=eff_limits.max_exit_oracle_collar_pct,
            apply_collar=True,
        )
        ord_restore = PlannedOrder(
            coin=c_restore,
            side=side,
            limit_px=alo_px,
            sz=sz_rounded,
            notional_usd=round(sz_rounded * alo_px, 2),
            tif="Alo",
            reduce_only=True,
        )
        resp_restore = rc.adapter.place_alo_order(ord_restore)
        rc.actions.append({"action": "restore_unwind_alo", "order": ord_restore.to_dict(), "response": resp_restore})
        if _order_record_succeeded(resp_restore):
            restored_alo = True
    return restored_alo
