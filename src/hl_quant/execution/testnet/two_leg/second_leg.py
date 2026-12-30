"""The second leg: checked again after the wait, scaled to what the first leg filled, and sent."""

from __future__ import annotations

from hl_quant.execution.alo_submit import _submit_alo_orders
from hl_quant.execution.testnet.planner import _emit_sliced_alo_leg
from hl_quant.execution.testnet.two_leg.context import EntryUnit, TwoLegRun
from hl_quant.execution.testnet.two_leg.market import _order_ntl, _refresh_and_validate_orders


def _prepare_second_leg(run: TwoLegRun, unit: EntryUnit) -> bool:
    """Refresh the market and scale the leg to the filled notional; ``False`` when the leg may not be sent."""
    # Refresh & revalidate market data before submitting the delayed second leg.
    waited_s = max(0.0, run.monotonic_fn() - unit.start_t)
    if waited_s > 0.0 or unit.unit_idx > 0:
        validated_b, b_val_reasons = _refresh_and_validate_orders(run, unit.leg_b, refresh_market=True)
        if b_val_reasons or not validated_b:
            run.events.append(
                {
                    "unit": unit.unit_label,
                    "phase": "second_leg_skipped_stale_or_dislocated",
                    "first_leg_coins": unit.leg_a_coins,
                    "second_leg_coins": unit.leg_b_coins,
                    "fill_ratio": round(unit.fill_ratio, 4),
                    "reasons": b_val_reasons,
                    "first_leg_cancel_unconfirmed": unit.cancel_unconfirmed,
                }
            )
            return False
        unit.leg_b = validated_b
        unit.planned_b_ntl = sum(_order_ntl(run, o) for o in unit.leg_b)

    # Scale second leg proportionally to actual filled notional of first leg.
    if unit.fill_ratio >= 0.99:
        unit.scaled_b = list(unit.leg_b)
    else:
        b_scale = (
            min(1.0, (unit.planned_a_ntl * unit.fill_ratio) / max(unit.planned_b_ntl, 1e-9)) if unit.planned_b_ntl > 0.0 else unit.fill_ratio
        )
        coin_side_totals: dict[tuple[str, str], tuple[float, float]] = {}
        coin_side_order: list[tuple[str, str]] = []
        for o in unit.leg_b:
            k = (o.coin, o.side)
            if k not in coin_side_totals:
                coin_side_order.append(k)
                coin_side_totals[k] = (o.sz, o.limit_px)
            else:
                prev_sz, lpx = coin_side_totals[k]
                coin_side_totals[k] = (prev_sz + o.sz, lpx)
        unit.scaled_b = []
        for c_b, side_b in coin_side_order:
            if c_b not in run.meta:
                continue
            tot_sz, lpx = coin_side_totals[(c_b, side_b)]
            mid_b = 0.5 * (run.cur_bbo[c_b][0] + run.cur_bbo[c_b][1]) if c_b in run.cur_bbo else lpx
            unit.scaled_b.extend(
                _emit_sliced_alo_leg(
                    c_b,
                    side_b,
                    tot_sz * b_scale,
                    lpx,
                    run.meta[c_b].sz_decimals,
                    reduce_only=False,
                    is_full_close=False,
                    max_child_usd=run.limits.max_child_usd,
                    min_order_usd=run.limits.min_order_usd,
                    start_child_index=0,
                    ref_px=mid_b,
                )
            )
    return True


def _send_second_leg(run: TwoLegRun, unit: EntryUnit) -> None:
    expected_signed_sz_b = unit.expected_signed_sz_b
    entry_base_pos_b = unit.entry_base_pos_b
    for o in unit.leg_b:
        expected_signed_sz_b[o.coin] = expected_signed_sz_b.get(o.coin, 0.0) + (o.sz if o.side == "buy" else -o.sz)
    for c_b, exp_sz_b in expected_signed_sz_b.items():
        raw_pos_b = float(run.cur_acct.positions_sz.get(c_b, 0.0) or 0.0)
        if (raw_pos_b * exp_sz_b < 0.0) or (c_b in run.ro_coins and raw_pos_b * exp_sz_b <= 0.0):
            entry_base_pos_b[c_b] = 0.0
        else:
            entry_base_pos_b[c_b] = raw_pos_b

    if unit.scaled_b:
        resps_b = _submit_alo_orders(run.adapter, unit.scaled_b, meta=run.meta, limits=run.limits)
        run.submitted.extend(unit.scaled_b)
        run.placed.extend(resps_b)
        run.events.append(
            {
                "unit": unit.unit_label,
                "phase": "second_leg_submitted",
                "first_leg_coins": unit.leg_a_coins,
                "second_leg_coins": unit.leg_b_coins,
                "fill_ratio": round(unit.fill_ratio, 4),
                "second_leg_orders": len(unit.scaled_b),
                "first_leg_cancel_unconfirmed": unit.cancel_unconfirmed,
            }
        )
    else:
        run.events.append(
            {
                "unit": unit.unit_label,
                "phase": "second_leg_below_min_order",
                "first_leg_coins": unit.leg_a_coins,
                "second_leg_coins": unit.leg_b_coins,
                "fill_ratio": round(unit.fill_ratio, 4),
                "first_leg_cancel_unconfirmed": unit.cancel_unconfirmed,
            }
        )
