"""Sequential two-leg entry: the less liquid leg first, the other one sized to its confirmed fill."""

from __future__ import annotations

from collections.abc import Callable, Sequence
import logging
from pathlib import Path
import time
from typing import Any

from hl_quant.execution.alo_submit import _submit_alo_orders
from hl_quant.execution.testnet.two_leg.context import EntryUnit, TwoLegRun
from hl_quant.execution.testnet.two_leg.first_leg import _await_first_leg, _revalidate_unit, _send_first_leg
from hl_quant.execution.testnet.two_leg.hedge import _await_second_leg, _hedge_residual
from hl_quant.execution.testnet.two_leg.market import _read_account
from hl_quant.execution.testnet.two_leg.second_leg import _prepare_second_leg, _send_second_leg
from hl_quant.execution.testnet.two_leg.units import build_units
from hl_quant.log_safety import safe_exc_summary
from hl_quant.risk.violations import AccountSnapshot, AssetSpec, BookDepthUSD, PlannedOrder, RiskLimits

# Log records keep the name of the entry point, as before the split.
_logger = logging.getLogger("hl_quant.hl_testnet_executor")


def _run_unit(run: TwoLegRun, unit_idx: int, leg_a: list[PlannedOrder], leg_b: list[PlannedOrder], unit_label: str) -> None:
    """Take one unit through both legs; a phase that returns ``False`` has recorded why the unit ends there."""
    if run.acct_is_stale:
        run.cur_acct = _read_account(run)
        run.acct_is_stale = False
    leg_a_coins = sorted({o.coin for o in leg_a})
    leg_b_coins = sorted({o.coin for o in leg_b})
    unit_coins = sorted(set(leg_a_coins) | set(leg_b_coins))
    unit = EntryUnit(unit_idx, leg_a, leg_b, unit_label, leg_a_coins, leg_b_coins, unit_coins)

    if not (_revalidate_unit(run, unit) and _send_first_leg(run, unit) and _await_first_leg(run, unit)):
        return
    if not _prepare_second_leg(run, unit):
        return
    _send_second_leg(run, unit)

    # Bounded IOC hedge/completion fallback: if paired ALO partial fill leaves unhedged delta > 1.5%
    # of slot notional, cancel any resting leg_b ALO orders and submit a separate canonical IOC
    # hedge or reduce_only order (never mixing IOC into place_bulk_alo_orders).
    unit.slot_notional = max(unit.planned_a_ntl, unit.planned_b_ntl, 1e-9)
    if hasattr(run.adapter, "place_ioc_order") and unit.slot_notional > 1e-6:
        if unit.scaled_b:
            _await_second_leg(run, unit)
        _hedge_residual(run, unit)


def _execute_two_leg_sequential(
    adapter: Any,
    surviving: list[PlannedOrder],
    orphan_unwinds: list[PlannedOrder],
    *,
    account: AccountSnapshot,
    meta: dict[str, AssetSpec],
    bbo: dict[str, tuple[float, float, int]],
    limits: RiskLimits,
    order_liquidity_key: Callable[[PlannedOrder], tuple[int, float]],
    fetch_account_fn: Callable[[], AccountSnapshot],
    fetch_bbo_fn: Callable[[list[str]], dict[str, tuple[float, float, int]]] | None = None,
    fetch_reference_px_fn: Callable[[], dict[str, float]] | None = None,
    fetch_book_depth_fn: Callable[[list[str]], dict[str, BookDepthUSD]] | None = None,
    reference_px: dict[str, float] | None = None,
    book_depth_usd: dict[str, BookDepthUSD] | None = None,
    now_ms: int = 0,
    eff_target_weights: dict[str, float] | None = None,
    high_water_mark_usd: float = 0.0,
    capital_base_usd: float | None = None,
    capital_floor_base_usd: float | None = None,
    eff_data_root: Path | None = None,
    pair_groups: Sequence[dict[str, float]] | None = None,
    foreign_coins: set[str] | None = None,
    foreign_oids: set[int] | None = None,
    sibling_open_orders_by_subaccount: dict[str, list[dict[str, Any]]] | None = None,
    own_subaccount: str | None = "",
    poll_interval_s: float = 1.0,
    sleep_fn: Callable[[float], None] = time.sleep,
    monotonic_fn: Callable[[], float] = time.monotonic,
) -> tuple[list[PlannedOrder], list[dict[str, Any]], dict[str, Any]]:
    """Execute reduce-only closes immediately, then pair entry legs sequentially (illiquid -> liquid).

    For each paired entry unit ``(leg_a, leg_b)`` where ``leg_a`` is less liquid than ``leg_b``:
    1. Revalidate quote freshness (``max_stale_feed_sec``), oracle band, and L2 spread/depth before
       subsequent units or delayed hedge submissions (refreshing market data when fetchers exist).
    2. Submit ``leg_a`` pure-ALO orders only and establish an entry-only baseline (zeroing opposite-
       sign baselines so sign-reversing reduce-only closes are never miscounted as entry fills).
    3. Poll ``fetch_account_fn`` up to ``limits.two_leg_first_leg_timeout_s`` for fill confirmation.
    4. Cancel any remaining unfilled ``leg_a`` resting orders and re-read account state.
    5. If ``leg_a`` had zero fill, skip ``leg_b`` completely (zero residual delta). Otherwise refresh
       & revalidate market data, scale ``leg_b`` proportionally to ``leg_a``'s confirmed filled
       notional, and submit ``leg_b`` pure-ALO.

    A first leg whose submission raised has an unknown status, not a rejection: it is polled and cancelled
    like a resting one. When a unit fails midway (account or market reads down), its first leg is cancelled
    by the order ids from the replies and the remaining units are skipped, so the cycle still reaches its
    audit record and the leg reconciliation.
    """
    foreign = set(foreign_coins or ())
    f_oids = set(foreign_oids or ())
    ro_orders = [o for o in surviving if o.reduce_only] + list(orphan_unwinds)
    entry_orders = [o for o in surviving if not o.reduce_only]

    submitted: list[PlannedOrder] = []
    placed: list[dict[str, Any]] = []
    events: list[dict[str, Any]] = []

    if ro_orders:
        ro_resps = _submit_alo_orders(adapter, ro_orders, meta=meta, limits=limits)
        submitted.extend(ro_orders)
        placed.extend(ro_resps)

    if not entry_orders:
        return submitted, placed, {"enabled": True, "units": 0, "events": events}

    cur_bbo: dict[str, tuple[float, float, int]] = dict(bbo)
    cur_ref_px: dict[str, float] = dict(reference_px or {})
    cur_depth: dict[str, BookDepthUSD] | None = dict(book_depth_usd) if book_depth_usd is not None else None
    cycle_start_mono = monotonic_fn()
    cycle_start_ms = int(now_ms if now_ms > 0 else time.time() * 1000)

    run = TwoLegRun(
        adapter=adapter,
        meta=meta,
        limits=limits,
        order_liquidity_key=order_liquidity_key,
        fetch_account_fn=fetch_account_fn,
        fetch_bbo_fn=fetch_bbo_fn,
        fetch_reference_px_fn=fetch_reference_px_fn,
        fetch_book_depth_fn=fetch_book_depth_fn,
        eff_target_weights=eff_target_weights,
        high_water_mark_usd=high_water_mark_usd,
        capital_base_usd=capital_base_usd,
        capital_floor_base_usd=capital_floor_base_usd,
        eff_data_root=eff_data_root,
        pair_groups=pair_groups,
        foreign=foreign,
        f_oids=f_oids,
        sibling_open_orders_by_subaccount=sibling_open_orders_by_subaccount,
        own_subaccount=own_subaccount,
        sleep_fn=sleep_fn,
        monotonic_fn=monotonic_fn,
        cur_bbo=cur_bbo,
        cur_ref_px=cur_ref_px,
        cur_depth=cur_depth,
        cycle_start_mono=cycle_start_mono,
        cycle_start_ms=cycle_start_ms,
        submitted=submitted,
        placed=placed,
        events=events,
        cur_acct=account,
    )
    units = build_units(run, entry_orders)

    run.ro_coins = {o.coin for o in ro_orders}
    run.timeout_s = max(0.0, float(limits.two_leg_first_leg_timeout_s))
    run.poll_s = max(0.05, float(poll_interval_s))
    run.acct_is_stale = bool(ro_orders)

    for unit_idx, (leg_a, leg_b, unit_label) in enumerate(units):
        try:
            _run_unit(run, unit_idx, leg_a, leg_b, unit_label)
        except Exception as exc:
            # Intentional broad catch: whatever failed, the first leg must not stay in the book unattended.
            _logger.warning("two_leg_unit_aborted unit=%s: %s", unit_label, safe_exc_summary(exc))
            if run.open_leg_a:
                try:
                    adapter.cancel_all_open_orders(list(run.open_leg_a), fast=True)
                except Exception as cancel_exc:
                    _logger.warning("two_leg_abort_cancel_failed: %s", safe_exc_summary(cancel_exc))
            events.append(
                {
                    "unit": unit_label,
                    "phase": "aborted",
                    "first_leg_coins": sorted({o.coin for o in leg_a}),
                    "second_leg_coins": sorted({o.coin for o in leg_b}),
                    "error": type(exc).__name__,
                    "skipped_units": len(units) - unit_idx - 1,
                    "first_leg_cancel_unconfirmed": run.leg_a_outstanding,
                }
            )
            break

    return submitted, placed, {"enabled": True, "units": len(units), "events": events}
