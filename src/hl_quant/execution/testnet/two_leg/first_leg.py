"""The first, less liquid leg: checks before it is sent, submission, and the wait for its fills."""

from __future__ import annotations

from typing import Any

from hl_quant.execution.alo_submit import _submit_alo_orders
from hl_quant.execution.order_replies import _order_record_succeeded, _resting_orders_from_replies
from hl_quant.execution.testnet.two_leg.context import EntryUnit, TwoLegRun
from hl_quant.execution.testnet.two_leg.market import (
    _current_now_ms,
    _order_ntl,
    _read_account,
    _refresh_and_validate_orders,
)
from hl_quant.risk.precision import safe_int
from hl_quant.risk.violations import AccountSnapshot, check_kill_switch


def _revalidate_unit(run: TwoLegRun, unit: EntryUnit) -> bool:
    """Check breaker, market and account risk again before a unit that starts late; ``False`` skips the unit."""
    cur_bbo = run.cur_bbo
    events = run.events
    leg_a_coins = unit.leg_a_coins
    leg_b_coins = unit.leg_b_coins
    unit_label = unit.unit_label
    # Revalidate account risk, global circuit breaker, quote freshness, and oracle/L2 gates
    # before starting any subsequent entry unit (or whenever time has elapsed since cycle start).
    unit_elapsed_s = max(0.0, run.monotonic_fn() - run.cycle_start_mono)
    if unit.unit_idx > 0 or unit_elapsed_s > 0.0:
        run.cur_acct = _read_account(run)
        eval_now_ms = _current_now_ms(run)
        if run.eff_data_root is not None:
            from hl_quant.hl_circuit_breaker import is_entries_halted

            cb_halted_u, cb_reason_u = is_entries_halted(run.eff_data_root, now_ms=eval_now_ms)
            if cb_halted_u:
                events.append(
                    {
                        "unit": unit_label,
                        "phase": "skipped_account_risk_or_circuit_breaker",
                        "first_leg_coins": leg_a_coins,
                        "second_leg_coins": leg_b_coins,
                        "reasons": [f"global_circuit_breaker:{cb_reason_u}"],
                        "fill_ratio": 0.0,
                    }
                )
                return False

        repriced_a, val_reasons_a = _refresh_and_validate_orders(run, unit.leg_a, refresh_market=True)
        repriced_b, val_reasons_b = (
            _refresh_and_validate_orders(run, unit.leg_b, refresh_market=True)
            if not val_reasons_a
            else ([], [])
        )
        val_reasons = val_reasons_a + val_reasons_b
        if val_reasons or not repriced_a or not repriced_b:
            events.append(
                {
                    "unit": unit_label,
                    "phase": "skipped_stale_or_dislocated_market",
                    "first_leg_coins": leg_a_coins,
                    "second_leg_coins": leg_b_coins,
                    "reasons": val_reasons,
                    "fill_ratio": 0.0,
                }
            )
            return False

        unit_check_bbo = {c: cur_bbo[c] for c in unit.unit_coins if c in cur_bbo}
        unit_check_targets = {
            c: float((run.eff_target_weights or {}).get(c, 0.0) or 0.0) for c in unit.unit_coins
        }
        unit_risk_violations = check_kill_switch(
            run.cur_acct,
            unit_check_targets,
            unit_check_bbo,
            run.limits,
            high_water_mark_usd=run.high_water_mark_usd,
            now_ms=_current_now_ms(run),
            retained_coins=run.foreign,
            capital_base_usd=run.capital_base_usd,
            capital_floor_base_usd=run.capital_floor_base_usd,
        )
        if unit_risk_violations:
            events.append(
                {
                    "unit": unit_label,
                    "phase": "skipped_account_risk_or_circuit_breaker",
                    "first_leg_coins": leg_a_coins,
                    "second_leg_coins": leg_b_coins,
                    "reasons": unit_risk_violations,
                    "fill_ratio": 0.0,
                }
            )
            return False
        unit.leg_a = repriced_a
        unit.leg_b = repriced_b
    return True


def _send_first_leg(run: TwoLegRun, unit: EntryUnit) -> bool:
    """Send the first leg and note the positions its fills are counted from; ``False`` when every order was refused."""
    expected_signed_sz = unit.expected_signed_sz
    entry_base_pos = unit.entry_base_pos
    leg_a = unit.leg_a
    for o in leg_a:
        expected_signed_sz[o.coin] = expected_signed_sz.get(o.coin, 0.0) + (o.sz if o.side == "buy" else -o.sz)

    # Entry-only position baseline: on sign-reversing rebalances (opposite-sign existing position
    # or reduce-only close on the same coin), movement back toward 0.0 belongs to closing the old
    # position and MUST NOT be counted as filling the new entry leg.
    for c_a, exp_sz in expected_signed_sz.items():
        raw_pos = float(run.cur_acct.positions_sz.get(c_a, 0.0) or 0.0)
        if (raw_pos * exp_sz < 0.0) or (c_a in run.ro_coins and raw_pos * exp_sz <= 0.0):
            entry_base_pos[c_a] = 0.0
        else:
            entry_base_pos[c_a] = raw_pos

    unit.planned_a_ntl = sum(_order_ntl(run, o) for o in leg_a)
    unit.planned_b_ntl = sum(_order_ntl(run, o) for o in unit.leg_b)

    resps_a = _submit_alo_orders(run.adapter, leg_a, meta=run.meta, limits=run.limits)
    run.submitted.extend(leg_a)
    run.placed.extend(resps_a)
    ok_a = sum(1 for r in resps_a if _order_record_succeeded(r))
    unit.unknown_a = any(isinstance(r, dict) and r.get("status_unknown") for r in resps_a)
    run.open_leg_a.extend(_resting_orders_from_replies(leg_a, resps_a))
    run.leg_a_outstanding = bool(run.open_leg_a) or unit.unknown_a
    if (ok_a == 0 and not unit.unknown_a) or unit.planned_a_ntl <= 1e-9:
        run.events.append(
            {
                "unit": unit.unit_label,
                "phase": "first_leg_rejected_skip_second",
                "first_leg_coins": unit.leg_a_coins,
                "second_leg_coins": unit.leg_b_coins,
                "fill_ratio": 0.0,
            }
        )
        return False
    return True


def _leg_a_fill_ratio(run: TwoLegRun, unit: EntryUnit, snap: AccountSnapshot) -> float:
    cur_bbo = run.cur_bbo
    filled_ntl = 0.0
    for c_a, exp_sz in unit.expected_signed_sz.items():
        if abs(exp_sz) <= 1e-12:
            continue
        cur_sz = float(snap.positions_sz.get(c_a, 0.0) or 0.0)
        delta = cur_sz - unit.entry_base_pos.get(c_a, 0.0)
        prog = max(0.0, min(abs(exp_sz), delta if exp_sz > 0 else -delta))
        px = 0.5 * (cur_bbo[c_a][0] + cur_bbo[c_a][1]) if c_a in cur_bbo else next(
            (o.limit_px for o in unit.leg_a if o.coin == c_a), 0.0
        )
        filled_ntl += prog * px
    return max(0.0, min(1.0, filled_ntl / max(unit.planned_a_ntl, 1e-9)))


def _resting_entry_orders(run: TwoLegRun, unit: EntryUnit, snap: AccountSnapshot) -> list[dict[str, Any]]:
    return [
        o
        for o in snap.open_orders
        if str(o.get("coin") or "") in unit.leg_a_coins
        and safe_int(o.get("oid")) not in run.f_oids
        and not bool(o.get("reduceOnly"))
    ]


def _await_first_leg(run: TwoLegRun, unit: EntryUnit) -> bool:
    """Poll the account until the leg fills or times out, then cancel the rest; ``False`` ends the unit here."""
    unit.start_t = run.monotonic_fn()
    run.cur_acct = _read_account(run)
    unit.fill_ratio = _leg_a_fill_ratio(run, unit, run.cur_acct)
    seen_resting = False
    while unit.fill_ratio < 0.99:
        elapsed = run.monotonic_fn() - unit.start_t
        resting_a = _resting_entry_orders(run, unit, run.cur_acct)
        seen_resting = seen_resting or bool(resting_a)
        if elapsed >= run.timeout_s or not resting_a:
            break
        run.sleep_fn(min(run.poll_s, max(0.0, run.timeout_s - elapsed)))
        run.cur_acct = _read_account(run)
        unit.fill_ratio = _leg_a_fill_ratio(run, unit, run.cur_acct)

    # An order with a lost reply that the account never showed may still arrive: leave it to reconciliation.
    unit.cancel_unconfirmed = unit.unknown_a and not seen_resting and unit.fill_ratio < 0.99
    if unit.fill_ratio < 0.99:
        resting_a = _resting_entry_orders(run, unit, run.cur_acct)
        if resting_a:
            try:
                run.adapter.cancel_all_open_orders(resting_a, fast=True)
            except Exception:
                unit.cancel_unconfirmed = True
            run.cur_acct = _read_account(run)
            unit.fill_ratio = _leg_a_fill_ratio(run, unit, run.cur_acct)
            if _resting_entry_orders(run, unit, run.cur_acct):
                unit.cancel_unconfirmed = True

    # From here on the first leg is filled, cancelled or reported through ``cancel_unconfirmed``.
    run.open_leg_a.clear()
    run.leg_a_outstanding = False

    if unit.fill_ratio <= 1e-6:
        run.events.append(
            {
                "unit": unit.unit_label,
                "phase": "first_leg_unfilled_cancelled",
                "first_leg_coins": unit.leg_a_coins,
                "second_leg_coins": unit.leg_b_coins,
                "fill_ratio": 0.0,
                "first_leg_cancel_unconfirmed": unit.cancel_unconfirmed,
            }
        )
        return False

    # Never finalize a partial second-leg hedge while an unfilled remainder of the first leg is
    # still resting uncancelled on the book (otherwise a later fill on the remainder creates
    # unhedged exposure after reconciliation sees 0 net delta). Defer to reconciliation to
    # confirm cancellation and protect the existing partial fill.
    if unit.cancel_unconfirmed and unit.fill_ratio < 0.99:
        run.events.append(
            {
                "unit": unit.unit_label,
                "phase": "first_leg_cancel_unconfirmed_skip_second",
                "first_leg_coins": unit.leg_a_coins,
                "second_leg_coins": unit.leg_b_coins,
                "fill_ratio": round(unit.fill_ratio, 4),
                "first_leg_cancel_unconfirmed": True,
            }
        )
        return False
    return True
