"""Leg reconciliation: wait for paired legs to balance, then chase, unwind or hedge the rest."""

from __future__ import annotations

from collections.abc import Callable, Sequence
import logging
import time
from typing import Any

from hl_quant.execution.contracts import ExchangeAdapter
from hl_quant.execution.testnet.leg_reconcile.chase import chase_missing_leg
from hl_quant.execution.testnet.leg_reconcile.checks import _eff_max_imbalance
from hl_quant.execution.testnet.leg_reconcile.context import LegReconcile, LegReconcileError
from hl_quant.execution.testnet.leg_reconcile.fallback import hedge_residual_delta
from hl_quant.execution.testnet.leg_reconcile.unwind import unwind_excess_leg
from hl_quant.execution.testnet.leg_reconcile.wait import (
    cancel_resting_legs,
    retry_unconfirmed_cancels,
    take_market_snapshot,
    wait_for_legs,
)
from hl_quant.log_safety import safe_exc_summary
from hl_quant.risk.violations import AccountSnapshot, AssetSpec, BookDepthUSD, RiskLimits

# Log records keep the name of the entry point, as before the split.
_logger = logging.getLogger("hl_quant.hl_testnet_executor")


def reconcile_unhedged_leg_imbalance(
    adapter: ExchangeAdapter,
    meta: dict[str, AssetSpec],
    target_weights: dict[str, float],
    *,
    fetch_account_fn: Callable[[], AccountSnapshot],
    fetch_bbo_fn: Callable[[list[str]], dict[str, tuple[float, float, int]]],
    fetch_reference_px_fn: Callable[[], dict[str, float]] | None = None,
    fetch_book_depth_fn: Callable[[list[str]], dict[str, BookDepthUSD]] | None = None,
    limits: RiskLimits | None = None,
    leg_chase_timeout_s: float = 30.0,
    leg_chase_mid_shift_bps: float = 4.0,
    max_unhedged_leg_usd: float = 25.0,
    max_residual_delta_pct_nav: float = 0.0,
    residual_hedge_fallback_coins: tuple[str, ...] = ("BTC", "ETH"),
    enable_beta_hedge_fallback: bool = False,
    allow_entry_orders: bool = True,
    force_residual_unwind: bool = False,
    max_fallback_children: int = 10,
    poll_interval_s: float = 2.0,
    foreign_coins: set[str] | None = None,
    initial_bbo: dict[str, tuple[float, float, int]] | None = None,
    pair_groups: Sequence[dict[str, float]] | None = None,
    cancel_unconfirmed_coins: set[str] | None = None,
    blocked_entry_coins: set[str] | None = None,
    sibling_open_orders_by_subaccount: dict[str, list[dict[str, Any]]] | None = None,
    own_subaccount: str | None = None,
    expected_net_weight: float | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    monotonic_fn: Callable[[], float] = time.monotonic,
) -> dict[str, Any]:
    """Wait up to ``leg_chase_timeout_s`` for paired ALO legs to balance; chase or unwind if unhedged.

    ``expected_net_weight`` is the net the book is meant to hold, as a share of equity; by default the sum of the
    targets, which is wrong for a neutral book once a stop has zeroed one of them.

    ``blocked_entry_coins`` are the coins the rebalance cycle refused to open (H6 stress, toxic funding,
    liquidity): neither the leg chase nor the beta fallback may buy them; reduce-only unwinds stay allowed.

    Never mixes IOC orders into ``place_bulk_alo_orders``: any leg-chase, tight-spread
    reduce-only unwind, or residual beta fallback hedge uses a separate ``adapter.place_ioc_order(...)``
    call, while wide-spread unwinds fall back to passive oracle-collared ``adapter.place_alo_order(...)``.

    When the exchange fails after the first account read, raises :class:`LegReconcileError` with the orders sent so
    far, the unanswered one included. The caller must record them and stop.
    """
    eff_limits = limits or RiskLimits()
    foreign = set(foreign_coins or ())
    entry_blocked_upper = {str(c).strip().upper() for c in (blocked_entry_coins or ()) if str(c).strip()}

    unconfirmed_cancel_set = {str(c) for c in (cancel_unconfirmed_coins or set()) if c and str(c) not in foreign}
    has_long = any(float(w) > 1e-9 for c, w in target_weights.items() if c not in foreign)
    has_short = any(float(w) < -1e-9 for c, w in target_weights.items() if c not in foreign)
    if (
        not (has_long and has_short)
        and not (enable_beta_hedge_fallback and max_residual_delta_pct_nav > 0.0)
        and not force_residual_unwind
        and not unconfirmed_cancel_set
    ):
        return {"status": "not_paired", "imbalance_usd": 0.0, "actions": []}

    start_t = monotonic_fn()
    acct = fetch_account_fn()
    rc = LegReconcile(
        adapter=adapter,
        meta=meta,
        target_weights=target_weights,
        fetch_account_fn=fetch_account_fn,
        fetch_bbo_fn=fetch_bbo_fn,
        fetch_reference_px_fn=fetch_reference_px_fn,
        fetch_book_depth_fn=fetch_book_depth_fn,
        eff_limits=eff_limits,
        leg_chase_timeout_s=leg_chase_timeout_s,
        leg_chase_mid_shift_bps=leg_chase_mid_shift_bps,
        max_unhedged_leg_usd=max_unhedged_leg_usd,
        max_residual_delta_pct_nav=max_residual_delta_pct_nav,
        residual_hedge_fallback_coins=residual_hedge_fallback_coins,
        enable_beta_hedge_fallback=enable_beta_hedge_fallback,
        allow_entry_orders=allow_entry_orders,
        max_fallback_children=max_fallback_children,
        poll_interval_s=poll_interval_s,
        foreign=foreign,
        initial_bbo=initial_bbo,
        pair_groups=pair_groups,
        unconfirmed_cancel_set=unconfirmed_cancel_set,
        entry_blocked_upper=entry_blocked_upper,
        sibling_open_orders_by_subaccount=sibling_open_orders_by_subaccount,
        own_subaccount=own_subaccount,
        expected_net_weight=expected_net_weight,
        sleep_fn=sleep_fn,
        monotonic_fn=monotonic_fn,
        start_t=start_t,
        acct=acct,
    )
    try:
        return _run_steps(rc)
    except Exception as exc:
        # Intentional broad catch: whatever failed, no further order is sent and the ones already sent reach the caller.
        _logger.warning("leg_reconcile_aborted actions=%d: %s", len(rc.actions), safe_exc_summary(exc))
        raise LegReconcileError(
            {
                "status": "aborted",
                "error": type(exc).__name__,
                "imbalance_usd": round(rc.imbalance_usd, 2),
                "actions": rc.actions,
            },
            exc,
        ) from exc


def _run_steps(rc: LegReconcile) -> dict[str, Any]:
    retry_unconfirmed_cancels(rc)
    wait_for_legs(rc)
    if abs(rc.imbalance_usd) <= _eff_max_imbalance(rc, rc.perp_eq):
        return {
            "status": "cancel_unconfirmed" if rc.unconfirmed_still_resting else "hedged",
            "imbalance_usd": round(rc.imbalance_usd, 2),
            "actions": rc.actions,
        }

    cancel_resting_legs(rc)
    take_market_snapshot(rc)
    if abs(rc.imbalance_usd) <= _eff_max_imbalance(rc, rc.perp_eq):
        return {
            "status": "cancel_unconfirmed" if rc.unconfirmed_still_resting else "hedged",
            "imbalance_usd": round(rc.imbalance_usd, 2),
            "actions": rc.actions,
        }

    chase_missing_leg(rc)
    if abs(rc.imbalance_usd) <= _eff_max_imbalance(rc, rc.perp_eq):
        return {"status": "chased_ioc", "imbalance_usd": round(rc.imbalance_usd, 2), "actions": rc.actions}

    unwind_excess_leg(rc)
    outcome = hedge_residual_delta(rc)
    if outcome is not None:
        return outcome

    final_status = (
        "unwound_alo"
        if ("unwind_alo" in rc.unwind_statuses and abs(rc.imbalance_usd) > _eff_max_imbalance(rc, rc.perp_eq))
        else (
            "unwound_ioc"
            if "unwind_ioc" in rc.unwind_statuses
            else ("unwound_alo" if "unwind_alo" in rc.unwind_statuses else "no_action")
        )
    )
    return {"status": final_status, "imbalance_usd": round(rc.imbalance_usd, 2), "actions": rc.actions}
