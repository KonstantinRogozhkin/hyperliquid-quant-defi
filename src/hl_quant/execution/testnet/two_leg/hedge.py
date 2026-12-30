"""Bounded IOC fallback: finish the second leg or shrink the first when a unit ends unhedged."""

from __future__ import annotations

import logging
import math
from typing import Any

from hl_quant.execution.order_replies import _extract_ioc_filled_sz, _order_record_succeeded
from hl_quant.execution.testnet.two_leg.context import EntryUnit, TwoLegRun
from hl_quant.execution.testnet.two_leg.market import _read_account
from hl_quant.log_safety import safe_exc_summary
from hl_quant.risk.precision import _ioc_cross_price, round_hl_size, safe_int
from hl_quant.risk.violations import AccountSnapshot, PlannedOrder, _effective_entry_oracle_dev_cap

# Log records keep the name of the entry point, as before the split.
_logger = logging.getLogger("hl_quant.hl_testnet_executor")


def _ioc_filled_sz(resp: Any, sent_sz: float) -> float:
    """Size an IOC really filled. A short fill ends the attempts on its coin: the rest goes to the next one."""
    filled_sz, has_statuses = _extract_ioc_filled_sz(resp)
    if has_statuses:
        return min(filled_sz, sent_sz)
    return sent_sz if _order_record_succeeded(resp) else 0.0


def _post_trade_imbalance_usd(run: TwoLegRun, unit: EntryUnit, acct_snap: AccountSnapshot) -> float:
    cur_bbo = run.cur_bbo
    imb = 0.0
    seen_imb_coins: set[str] = set()
    for o_imb in list(unit.leg_a) + list(unit.leg_b):
        if o_imb.coin in seen_imb_coins or o_imb.coin not in cur_bbo:
            continue
        seen_imb_coins.add(o_imb.coin)
        b_i, a_i, _ = cur_bbo[o_imb.coin]
        mid_i = 0.5 * (b_i + a_i)
        if mid_i <= 0.0:
            continue
        base_i = float(unit.entry_base_pos.get(o_imb.coin, unit.entry_base_pos_b.get(o_imb.coin, 0.0)) or 0.0)
        exp_i = float(unit.expected_signed_sz.get(o_imb.coin, 0.0) or 0.0) + float(unit.expected_signed_sz_b.get(o_imb.coin, 0.0) or 0.0)
        intended_sz_i = base_i + exp_i
        cur_sz_i = float(acct_snap.positions_sz.get(o_imb.coin, 0.0) or 0.0)
        imb += (cur_sz_i - intended_sz_i) * mid_i
    return imb


def _ioc_passes_stp(run: TwoLegRun, unit: EntryUnit, ord_cand: PlannedOrder) -> bool:
    if not run.sibling_open_orders_by_subaccount:
        return True
    from hl_quant.hl_portfolio_netting import check_subaccount_stp_conflicts

    kept, conflicts = check_subaccount_stp_conflicts(
        [ord_cand],
        run.sibling_open_orders_by_subaccount,
        own_subaccount=run.own_subaccount,
    )
    if conflicts or not kept:
        run.events.append(
            {
                "unit": unit.unit_label,
                "phase": "ioc_stp_blocked",
                "coin": ord_cand.coin,
                "side": ord_cand.side,
                "limit_px": ord_cand.limit_px,
                "conflicts": len(conflicts),
            }
        )
        return False
    return True


def _ioc_oracle_ok(run: TwoLegRun, unit: EntryUnit, coin_chk: str, mid_chk: float) -> bool:
    r_chk = float(run.cur_ref_px.get(coin_chk) or 0.0)
    if r_chk > 0.0 and mid_chk > 0.0:
        dev_bps = abs(mid_chk - r_chk) / r_chk * 10_000.0
        if dev_bps >= 50.0:
            run.events.append(
                {
                    "unit": unit.unit_label,
                    "phase": "ioc_oracle_guard_blocked",
                    "coin": coin_chk,
                    "dev_bps": round(dev_bps, 4),
                    "limit_bps": 50.0,
                }
            )
            return False
    return True


def _await_second_leg(run: TwoLegRun, unit: EntryUnit) -> None:
    """Give the second leg its own timeout; a moved mid ends the wait early."""
    cur_bbo = run.cur_bbo
    limits = run.limits
    poll_s = run.poll_s
    leg_b_coins = unit.leg_b_coins
    second_timeout_s = max(0.0, float(limits.two_leg_second_leg_timeout_s))
    mid_shift_bps_cap = max(0.0, float(limits.leg_chase_mid_shift_bps))
    run.cur_acct = _read_account(run)
    resting_b = [
        o
        for o in run.cur_acct.open_orders
        if str(o.get("coin") or "") in leg_b_coins
        and safe_int(o.get("oid")) not in run.f_oids
        and not bool(o.get("reduceOnly"))
    ]
    if second_timeout_s > 0.0 and resting_b:
        init_mid_b = {
            c_b: 0.5 * (cur_bbo[c_b][0] + cur_bbo[c_b][1])
            for c_b in leg_b_coins
            if c_b in cur_bbo and (cur_bbo[c_b][0] + cur_bbo[c_b][1]) > 0.0
        }
        b_start = run.monotonic_fn()
        while resting_b and abs(_post_trade_imbalance_usd(run, unit, run.cur_acct)) > 0.015 * unit.slot_notional:
            elapsed_b = run.monotonic_fn() - b_start
            if elapsed_b >= second_timeout_s:
                break
            if run.fetch_bbo_fn is not None and init_mid_b and mid_shift_bps_cap > 0.0:
                fresh_bbo_b = run.fetch_bbo_fn(sorted(init_mid_b.keys()))
                for c_b, m0 in init_mid_b.items():
                    if c_b in fresh_bbo_b:
                        cur_bbo[c_b] = fresh_bbo_b[c_b]
                        m1 = 0.5 * (fresh_bbo_b[c_b][0] + fresh_bbo_b[c_b][1])
                        if m0 > 0.0 and m1 > 0.0:
                            shift_bps = abs(m1 - m0) / m0 * 10_000.0
                            if shift_bps >= mid_shift_bps_cap:
                                run.events.append(
                                    {
                                        "unit": unit.unit_label,
                                        "phase": "second_leg_mid_shift_triggered",
                                        "coin": c_b,
                                        "shift_bps": round(shift_bps, 4),
                                        "limit_bps": mid_shift_bps_cap,
                                    }
                                )
                                resting_b = []
                                break
                if not resting_b:
                    break
            step_b = min(poll_s if poll_s > 0.0 else 0.1, max(0.01, second_timeout_s - elapsed_b))
            run.sleep_fn(step_b)
            run.cur_acct = _read_account(run)
            resting_b = [
                o
                for o in run.cur_acct.open_orders
                if str(o.get("coin") or "") in leg_b_coins
                and safe_int(o.get("oid")) not in run.f_oids
                and not bool(o.get("reduceOnly"))
            ]
    elif resting_b and poll_s > 0.0:
        run.sleep_fn(min(poll_s, max(0.05, run.timeout_s * 0.25)))
        run.cur_acct = _read_account(run)


def _hedge_residual(run: TwoLegRun, unit: EntryUnit) -> None:
    """Cancel what still rests of the second leg, then complete it or reduce the excess with IOC orders."""
    limits = run.limits
    leg_b_coins = unit.leg_b_coins
    slot_notional = unit.slot_notional
    unhedged_delta_usd = _post_trade_imbalance_usd(run, unit, run.cur_acct)
    if abs(unhedged_delta_usd) > 0.015 * slot_notional:
        resting_b = [
            o
            for o in run.cur_acct.open_orders
            if str(o.get("coin") or "") in leg_b_coins
            and safe_int(o.get("oid")) not in run.f_oids
            and not bool(o.get("reduceOnly"))
        ]
        still_resting_b: list[dict[str, Any]] = []
        if resting_b:
            try:
                run.adapter.cancel_all_open_orders(resting_b, fast=True)
            except Exception as exc:
                # Intentional broad catch: best-effort cancel; the account is re-fetched right after to verify resting leg-B orders.
                _logger.warning(
                    "pair_leg_b_cancel_failed count=%d; re-fetching account to verify resting orders: %s",
                    len(resting_b),
                    safe_exc_summary(exc),
                )
            run.cur_acct = _read_account(run)
            unhedged_delta_usd = _post_trade_imbalance_usd(run, unit, run.cur_acct)
            still_resting_b = [
                o
                for o in run.cur_acct.open_orders
                if str(o.get("coin") or "") in leg_b_coins
                and safe_int(o.get("oid")) not in run.f_oids
                and not bool(o.get("reduceOnly"))
            ]
            if still_resting_b:
                run.events.append(
                    {
                        "unit": unit.unit_label,
                        "phase": "ioc_hedge_deferred_unconfirmed_cancel_b",
                        "remaining_resting_b": len(still_resting_b),
                        "unhedged_delta_usd": round(unhedged_delta_usd, 4),
                    }
                )
        if not still_resting_b and abs(unhedged_delta_usd) > 0.015 * slot_notional:
            child_cap_usd = float(limits.max_child_usd) if float(limits.max_child_usd) > 0.0 else float("inf")
            eff_ioc_collar_bps = (
                min(float(limits.ioc_chase_slippage_bps), float(limits.max_ioc_slippage_bps))
                if float(limits.max_ioc_slippage_bps) > 0.0
                else float(limits.ioc_chase_slippage_bps)
            )

            ioc_submitted = _complete_second_leg(run, unit, unhedged_delta_usd, child_cap_usd, eff_ioc_collar_bps)
            if ioc_submitted:
                run.cur_acct = _read_account(run)
                unhedged_delta_usd = _post_trade_imbalance_usd(run, unit, run.cur_acct)
            # Otherwise (or if completion IOC was rejected/partial), submit canonical reduce_only IOC unwind
            if abs(unhedged_delta_usd) > 0.015 * slot_notional:
                _reduce_excess_leg(run, unit, unhedged_delta_usd, child_cap_usd, eff_ioc_collar_bps)


def _complete_second_leg(
    run: TwoLegRun, unit: EntryUnit, unhedged_delta_usd: float, child_cap_usd: float, eff_ioc_collar_bps: float
) -> bool:
    """Fill what the second leg is missing; returns whether any IOC order was sent."""
    cur_bbo = run.cur_bbo
    limits = run.limits
    meta = run.meta
    slot_notional = unit.slot_notional
    ioc_submitted = False
    # Prefer completing liquid leg_b coins whose remaining target reduces abs(unhedged_delta_usd)
    if abs(unhedged_delta_usd) >= float(limits.min_order_usd):
        seen_comp_coins: set[str] = set()
        rem_comp_usd = abs(unhedged_delta_usd)
        for o_b in unit.leg_b:
            if rem_comp_usd <= 0.015 * slot_notional or rem_comp_usd < float(limits.min_order_usd):
                break
            if o_b.coin in seen_comp_coins or o_b.coin not in meta or o_b.coin not in cur_bbo:
                continue
            seen_comp_coins.add(o_b.coin)
            bid_b, ask_b, _ = cur_bbo[o_b.coin]
            mid_b = 0.5 * (bid_b + ask_b)
            if mid_b <= 0.0 or not _ioc_oracle_ok(run, unit, o_b.coin, mid_b):
                continue
            base_b = float(unit.entry_base_pos_b.get(o_b.coin, 0.0) or 0.0)
            intended_b = base_b + float(unit.expected_signed_sz_b.get(o_b.coin, 0.0) or 0.0)
            cur_b = float(run.cur_acct.positions_sz.get(o_b.coin, 0.0) or 0.0)
            rem_signed_b = intended_b - cur_b
            # Only complete if filling rem_signed_b moves net imbalance toward zero
            if rem_signed_b * unhedged_delta_usd >= 0.0:
                continue
            coin_rem_usd = min(rem_comp_usd, abs(rem_signed_b) * mid_b)
            if coin_rem_usd < float(limits.min_order_usd):
                continue
            spec_b = meta[o_b.coin]
            ioc_px = _ioc_cross_price(
                o_b.side,
                bid_b,
                ask_b,
                spec_b.sz_decimals,
                collar_bps=eff_ioc_collar_bps,
                ref_px=float(run.cur_ref_px.get(o_b.coin) or 0.0),
                max_oracle_dev_pct=_effective_entry_oracle_dev_cap(o_b.coin, limits),
            )
            if ioc_px <= 0.0:
                continue
            rem_coin_usd = coin_rem_usd
            while rem_coin_usd >= float(limits.min_order_usd):
                slice_usd = min(rem_coin_usd, child_cap_usd)
                ioc_sz = round_hl_size(slice_usd / mid_b, spec_b.sz_decimals)
                if ioc_sz <= 0.0 or ioc_sz * mid_b < float(limits.min_order_usd):
                    break
                ioc_ord = PlannedOrder(
                    coin=o_b.coin,
                    side=o_b.side,
                    limit_px=ioc_px,
                    sz=ioc_sz,
                    notional_usd=round(ioc_sz * ioc_px, 2),
                    reduce_only=False,
                    tif="Ioc",
                )
                if not _ioc_passes_stp(run, unit, ioc_ord):
                    break
                ioc_resp = run.adapter.place_ioc_order(ioc_ord)
                run.submitted.append(ioc_ord)
                run.placed.append(ioc_resp)
                ioc_submitted = True
                filled_sz = _ioc_filled_sz(ioc_resp, ioc_sz)
                rem_coin_usd = rem_coin_usd - filled_sz * mid_b if filled_sz >= ioc_sz * (1.0 - 1e-9) else 0.0
                rem_comp_usd = max(0.0, rem_comp_usd - filled_sz * mid_b)
                run.events.append(
                    {
                        "unit": unit.unit_label,
                        "phase": "ioc_hedge_completion_fallback",
                        "coin": o_b.coin,
                        "side": o_b.side,
                        "reduce_only": False,
                        "slice_notional_usd": round(ioc_sz * ioc_px, 2),
                        "unhedged_delta_usd": round(unhedged_delta_usd, 4),
                        "unhedged_pct_of_slot": round((abs(unhedged_delta_usd) / slot_notional) * 100.0, 4),
                    }
                )
    return ioc_submitted


def _reduce_excess_leg(
    run: TwoLegRun, unit: EntryUnit, unhedged_delta_usd: float, child_cap_usd: float, eff_ioc_collar_bps: float
) -> None:
    """Shrink held legs on the overweight side with reduce-only IOC orders."""
    cur_bbo = run.cur_bbo
    limits = run.limits
    meta = run.meta
    slot_notional = unit.slot_notional
    seen_excess_coins: set[str] = set()
    rem_unwind_usd = abs(unhedged_delta_usd)
    for o_ex in list(unit.leg_a) + list(unit.leg_b):
        if rem_unwind_usd <= 0.015 * slot_notional:
            break
        if o_ex.coin in seen_excess_coins or o_ex.coin not in meta or o_ex.coin not in cur_bbo:
            continue
        seen_excess_coins.add(o_ex.coin)
        cur_sz_ex = float(run.cur_acct.positions_sz.get(o_ex.coin, 0.0) or 0.0)
        if abs(cur_sz_ex) <= 1e-12:
            continue
        if cur_sz_ex * unhedged_delta_usd <= 0.0:
            continue
        close_side = "sell" if cur_sz_ex > 0.0 else "buy"
        bid_ex, ask_ex, _ = cur_bbo[o_ex.coin]
        mid_ex = 0.5 * (bid_ex + ask_ex)
        if mid_ex <= 0.0 or not _ioc_oracle_ok(run, unit, o_ex.coin, mid_ex):
            continue
        spec_ex = meta[o_ex.coin]
        ioc_px = _ioc_cross_price(
            close_side,
            bid_ex,
            ask_ex,
            spec_ex.sz_decimals,
            collar_bps=eff_ioc_collar_bps,
            ref_px=float(run.cur_ref_px.get(o_ex.coin) or 0.0),
            max_oracle_dev_pct=float(limits.max_exit_oracle_collar_pct),
        )
        if ioc_px <= 0.0:
            continue
        rem_close_sz = min(abs(cur_sz_ex), rem_unwind_usd / mid_ex)
        max_child_sz = (child_cap_usd / mid_ex) if math.isfinite(child_cap_usd) else rem_close_sz
        while rem_close_sz > 1e-12 and rem_unwind_usd > 0.015 * slot_notional:
            slice_sz = min(rem_close_sz, max_child_sz)
            ioc_sz = round_hl_size(slice_sz, spec_ex.sz_decimals)
            if ioc_sz <= 0.0:
                break
            ioc_ord = PlannedOrder(
                coin=o_ex.coin,
                side=close_side,
                limit_px=ioc_px,
                sz=ioc_sz,
                notional_usd=round(ioc_sz * ioc_px, 2),
                reduce_only=True,
                tif="Ioc",
            )
            if not _ioc_passes_stp(run, unit, ioc_ord):
                break
            ioc_resp = run.adapter.place_ioc_order(ioc_ord)
            run.submitted.append(ioc_ord)
            run.placed.append(ioc_resp)
            filled_sz = _ioc_filled_sz(ioc_resp, ioc_sz)
            rem_close_sz = rem_close_sz - filled_sz if filled_sz >= ioc_sz * (1.0 - 1e-9) else 0.0
            rem_unwind_usd = max(0.0, rem_unwind_usd - filled_sz * mid_ex)
            run.events.append(
                {
                    "unit": unit.unit_label,
                    "phase": "ioc_reduce_unhedged_fallback",
                    "coin": o_ex.coin,
                    "side": close_side,
                    "reduce_only": True,
                    "unhedged_delta_usd": round(unhedged_delta_usd, 4),
                    "unhedged_pct_of_slot": round((abs(unhedged_delta_usd) / slot_notional) * 100.0, 4),
                }
            )
