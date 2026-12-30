"""Give resting legs time to fill, then clear the book of the ones that did not."""

from __future__ import annotations

import logging

from hl_quant.execution.testnet.leg_reconcile.checks import _compute_imbalance, _eff_max_imbalance
from hl_quant.execution.testnet.leg_reconcile.context import LegReconcile
from hl_quant.log_safety import safe_exc_summary

# Log records keep the name of the entry point, as before the split.
_logger = logging.getLogger("hl_quant.hl_testnet_executor")


def retry_unconfirmed_cancels(rc: LegReconcile) -> None:
    """Cancel again the first legs whose cancellation the two-leg entry could not confirm."""
    if rc.unconfirmed_cancel_set:
        unconf_open = [
            o
            for o in rc.acct.open_orders
            if str(o.get("coin") or "") in rc.unconfirmed_cancel_set and not bool(o.get("reduceOnly"))
        ]
        if unconf_open:
            try:
                rc.adapter.cancel_all_open_orders(unconf_open, fast=True)
            except Exception as exc:
                # Intentional broad catch: best-effort cancel; the account is re-fetched right after and unconfirmed legs stay flagged.
                _logger.warning(
                    "retry_cancel_unconfirmed_first_leg_failed count=%d; re-fetching account to verify: %s",
                    len(unconf_open),
                    safe_exc_summary(exc),
                )
            rc.actions.append({"action": "retry_cancel_unconfirmed_first_leg", "count": len(unconf_open)})
            rc.acct = rc.fetch_account_fn()
            rc.unconfirmed_still_resting = any(
                str(o.get("coin") or "") in rc.unconfirmed_cancel_set and not bool(o.get("reduceOnly"))
                for o in rc.acct.open_orders
            )


def wait_for_legs(rc: LegReconcile) -> None:
    """Poll until the legs balance, the timeout passes or the mid moves away."""
    rc.managed_coins = sorted((set(rc.target_weights.keys()) | set(rc.acct.positions_sz.keys())) - rc.foreign)
    rc.bbo_snap = dict(rc.initial_bbo) if isinstance(rc.initial_bbo, dict) else {}
    ref_mids: dict[str, float] = {}
    if isinstance(rc.initial_bbo, dict):
        for c_m, q_m in rc.initial_bbo.items():
            if isinstance(q_m, (tuple, list)) and len(q_m) >= 2 and q_m[0] > 0.0 and q_m[1] > 0.0:
                ref_mids[c_m] = 0.5 * (float(q_m[0]) + float(q_m[1]))
    eff_mid_shift_bps = max(0.0, float(rc.leg_chase_mid_shift_bps))
    rc.imbalance_usd, rc.perp_eq = _compute_imbalance(rc, rc.acct, rc.bbo_snap)

    while abs(rc.imbalance_usd) > _eff_max_imbalance(rc, rc.perp_eq):
        managed_open = [
            o
            for o in rc.acct.open_orders
            if str(o.get("coin") or "") not in rc.foreign and str(o.get("coin") or "") in rc.target_weights
        ]
        elapsed = rc.monotonic_fn() - rc.start_t
        if elapsed >= rc.leg_chase_timeout_s or not managed_open:
            break
        if eff_mid_shift_bps > 0.0 and not ref_mids and rc.managed_coins:
            try:
                init_bbo = rc.fetch_bbo_fn(rc.managed_coins)
                if isinstance(init_bbo, dict):
                    rc.bbo_snap = init_bbo
                    for c_m, q_m in init_bbo.items():
                        if isinstance(q_m, (tuple, list)) and len(q_m) >= 2 and q_m[0] > 0.0 and q_m[1] > 0.0:
                            ref_mids[c_m] = 0.5 * (float(q_m[0]) + float(q_m[1]))
            except Exception as exc:
                # Intentional broad catch: injected BBO callable; a failed snapshot only disables the mid-shift early exit.
                _logger.warning("leg_chase_initial_bbo_fetch_failed: %s", safe_exc_summary(exc))
        rc.sleep_fn(min(max(0.05, rc.poll_interval_s), max(0.0, rc.leg_chase_timeout_s - elapsed)))
        rc.acct = rc.fetch_account_fn()
        if eff_mid_shift_bps > 0.0 and ref_mids and rc.managed_coins:
            try:
                cur_bbo = rc.fetch_bbo_fn(rc.managed_coins)
                if isinstance(cur_bbo, dict) and cur_bbo:
                    rc.bbo_snap = cur_bbo
                    mid_shifted = False
                    for c_m, ref_m in ref_mids.items():
                        q_m = cur_bbo.get(c_m)
                        if ref_m > 0.0 and isinstance(q_m, (tuple, list)) and len(q_m) >= 2 and q_m[0] > 0.0 and q_m[1] > 0.0:
                            cur_mid = 0.5 * (float(q_m[0]) + float(q_m[1]))
                            if abs(cur_mid - ref_m) / ref_m * 10_000.0 >= eff_mid_shift_bps:
                                mid_shifted = True
                                break
                    if mid_shifted:
                        rc.imbalance_usd, rc.perp_eq = _compute_imbalance(rc, rc.acct, rc.bbo_snap)
                        break
            except Exception as exc:
                # Intentional broad catch: injected BBO callable; a failed poll keeps chasing until the leg timeout.
                _logger.warning("leg_chase_bbo_poll_failed: %s", safe_exc_summary(exc))
        rc.imbalance_usd, rc.perp_eq = _compute_imbalance(rc, rc.acct, rc.bbo_snap)


def _balanced_pair_coins(rc: LegReconcile) -> set[str]:
    """Coins of disjoint pairs that are already balanced."""
    coin_freq: dict[str, int] = {}
    valid_pairs: list[dict[str, float]] = []
    for pw in rc.pair_groups or ():
        if not isinstance(pw, dict):
            continue
        pw_cs = [c for c, w in pw.items() if c not in rc.foreign and abs(float(w or 0.0)) > 1e-9]
        if len(pw_cs) >= 2:
            valid_pairs.append(pw)
            for c in pw_cs:
                coin_freq[c] = coin_freq.get(c, 0) + 1
    balanced_pair_coins: set[str] = set()
    pair_tol = min(float(rc.eff_limits.min_order_usd), _eff_max_imbalance(rc, rc.perp_eq))
    for pw in valid_pairs:
        pw_cs = [c for c, w in pw.items() if c not in rc.foreign and abs(float(w or 0.0)) > 1e-9]
        if any(coin_freq.get(c, 0) > 1 for c in pw_cs):
            continue
        p_net = 0.0
        for c_p in pw_cs:
            sz_p = float(rc.acct.positions_sz.get(c_p, 0.0) or 0.0)
            if abs(sz_p) <= 1e-12:
                continue
            if c_p in rc.acct.position_notional_usd and abs(float(rc.acct.position_notional_usd[c_p])) > 0.0:
                p_net += float(rc.acct.position_notional_usd[c_p])
            elif c_p in rc.bbo_snap:
                p_net += sz_p * 0.5 * (rc.bbo_snap[c_p][0] + rc.bbo_snap[c_p][1])
        p_exp = rc.perp_eq * sum(float(pw[c_p]) for c_p in pw_cs)
        if abs(p_net - p_exp) <= pair_tol:
            balanced_pair_coins.update(pw_cs)
    return balanced_pair_coins


def cancel_resting_legs(rc: LegReconcile) -> None:
    """Cancel the unfilled orders of the unbalanced legs and note the coins where that is unconfirmed."""
    # Cancel remaining unfilled ALO orders on imbalanced managed target coins before chasing or unwinding.
    # When disjoint ``pair_groups`` are supplied, preserve resting orders on already-balanced pairs AND
    # exclude those preserved coins from subsequent IOC chasing/unwinding so resting orders cannot double-fill.
    managed_open = [
        o
        for o in rc.acct.open_orders
        if str(o.get("coin") or "") not in rc.foreign and str(o.get("coin") or "") in rc.target_weights
    ]
    if rc.pair_groups:
        balanced_pair_coins = _balanced_pair_coins(rc)
        if balanced_pair_coins:
            rc.preserved_pair_coins = set(balanced_pair_coins)
            managed_open = [o for o in managed_open if str(o.get("coin") or "") not in rc.preserved_pair_coins]
    if managed_open:
        managed_open_coins = {
            str(o.get("coin") or "")
            for o in managed_open
            if str(o.get("coin") or "") and not bool(o.get("reduceOnly"))
        }
        rc.adapter.cancel_all_open_orders(managed_open, fast=True)
        rc.acct = rc.fetch_account_fn()
        rc.pending_cancel_coins = {
            str(o.get("coin") or "")
            for o in rc.acct.open_orders
            if str(o.get("coin") or "") in managed_open_coins and not bool(o.get("reduceOnly"))
        }
        if rc.pending_cancel_coins:
            rc.unconfirmed_still_resting = True


def take_market_snapshot(rc: LegReconcile) -> None:
    """Fresh quotes, oracle and depth for the orders below."""
    bbo_coins = sorted(
        set(rc.managed_coins)
        | ({c for c in rc.residual_hedge_fallback_coins if c not in rc.foreign} if rc.enable_beta_hedge_fallback else set())
    )
    rc.bbo_snap = rc.fetch_bbo_fn(bbo_coins)
    rc.ref_px = rc.fetch_reference_px_fn() if rc.fetch_reference_px_fn is not None else {}
    rc.depth_snap = rc.fetch_book_depth_fn(bbo_coins) if rc.fetch_book_depth_fn is not None else None
    rc.imbalance_usd, rc.perp_eq = _compute_imbalance(rc, rc.acct, rc.bbo_snap)
