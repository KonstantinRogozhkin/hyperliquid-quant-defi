"""One complete Testnet rebalance cycle: kill-switch, cancels, entry gates, orders, audit record."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
import math
from pathlib import Path
import time
from typing import Any

from hl_quant.execution.adapters.dry_run import DryRunAdapter
from hl_quant.execution.contracts import ExchangeAdapter
from hl_quant.execution.testnet.cycle.context import RebalanceCycle
from hl_quant.execution.testnet.cycle.delta_guard import guard_net_delta
from hl_quant.execution.testnet.cycle.derisk import plan_orphan_unwinds, run_derisk
from hl_quant.execution.testnet.cycle.gates import (
    assess_account,
    cancel_stale_orders,
    index_uncancelled_orders,
    resolve_entry_gates,
)
from hl_quant.execution.testnet.cycle.rebalance import apply_entry_halts, plan_orders_and_leverage
from hl_quant.execution.testnet.cycle.report import add_surveillance_meta, track_pairs
from hl_quant.execution.testnet.cycle.submit import rebalance_summary, submit_orders
from hl_quant.execution.testnet.cycle.targets import resolve_targets, split_unquoted_positions
from hl_quant.execution.testnet.pairs import PairExecutionController
from hl_quant.portfolio.neutrality import Neutrality
from hl_quant.risk.precision import safe_int
from hl_quant.risk.violations import AccountSnapshot, AssetSpec, BookDepthUSD, BookTop, RiskLimits


def execute_rebalance_cycle(
    account: AccountSnapshot,
    target_weights: dict[str, float],
    meta: dict[str, AssetSpec],
    bbo: dict[str, tuple[float, float, int]],
    adapter: ExchangeAdapter,
    *,
    limits: RiskLimits = RiskLimits(),
    high_water_mark_usd: float | None = None,
    audit_log_path: Path | None = None,
    data_root: Path | None = None,
    now_ms: int | None = None,
    funding_apr_by_coin: dict[str, float] | None = None,
    cancel_unmanaged_orders: bool = False,
    skipped_unquoted_coins: list[str] | None = None,
    book_tops: dict[str, BookTop] | None = None,
    reference_px: dict[str, float] | None = None,
    foreign_order_oids: set[int] | None = None,
    foreign_coins: set[str] | None = None,
    orphan_target_weights: dict[str, float] | None = None,
    oracle_equity_usd: float | None = None,
    capital_base_usd: float | None = None,
    capital_floor_base_usd: float | None = None,
    book_depth_usd: dict[str, BookDepthUSD] | None = None,
    sleeve_id: str | None = None,
    subaccount_address: str | None = None,
    blocked_entry_coins: set[str] | None = None,
    sibling_open_orders_by_subaccount: dict[str, list[dict[str, Any]]] | None = None,
    asset_ctxs: dict[str, Any] | None = None,
    stop_loss_cooldowns_path: Path | None = None,
    pair_groups: Sequence[dict[str, float]] | None = None,
    paper_universe: Iterable[str] | None = None,
    fetch_account_fn: Callable[[], AccountSnapshot] | None = None,
    fetch_bbo_fn: Callable[[list[str]], dict[str, tuple[float, float, int]]] | None = None,
    fetch_reference_px_fn: Callable[[], dict[str, float]] | None = None,
    fetch_book_depth_fn: Callable[[list[str]], dict[str, BookDepthUSD]] | None = None,
    two_leg_poll_interval_s: float = 1.0,
    sleep_fn: Callable[[float], None] = time.sleep,
    monotonic_fn: Callable[[], float] = time.monotonic,
    watchdog_reduce_only: bool = False,
    pair_controller: PairExecutionController | None = None,
    pair_controller_state_path: Path | None = None,
    xs_constraints: Neutrality | None = None,
    execution_reference: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run one complete Testnet rebalance cycle: kill-switch -> cancel stale -> place sliced ALO orders.

    ``high_water_mark_usd`` must be the peak equity persisted across cycles; without it the
    drawdown gate only compares equity with itself and can never fire.

    Shared-address isolation: ``foreign_order_oids`` (e.g. ids logged by the MM in
    ``mm_audit.jsonl``) are never cancelled except on an account-risk kill-switch, and positions on
    ``foreign_coins`` (even if present in ``target_weights``) are left to their owning engine.

    Kill-switch behaviour (``summary["derisk_mode"]``):

    * hard data violations (non-finite snapshot, non-positive equity, stale feed) submit nothing;
    * a ``missing_quote`` feed gap halts BBO rebalancing but still unwinds orphan positions
      (reduce-only, oracle-priced) — ``orphan_unwind_only``;
    * account-risk violations (drawdown, free margin, gross, coin cap) cancel every open order and
      keep submitting reduce-only orders toward de-risked targets (``reduce_only``); a drawdown
      breach flattens every position instead (``flatten``, ``limits.flatten_on_drawdown``);
    * a ``capital_floor`` breach (cumulative loss vs the unit-NAV ``capital_floor_base_usd``, or
      ``capital_base_usd`` when it is not given) also flattens and, unlike
      the HWM drawdown gate, stays latched across HWM re-anchors until equity recovers above it.
    """
    cycle_mode = "dry_run" if isinstance(adapter, DryRunAdapter) else "testnet_live"
    ts_now = int(now_ms if now_ms is not None else time.time() * 1000)
    eff_data_root = data_root or (audit_log_path.parent if audit_log_path is not None else None)
    eff_sl_cd_path = (
        stop_loss_cooldowns_path
        if stop_loss_cooldowns_path is not None
        else ((eff_data_root / "hl_testnet_coin_sl_cooldowns.json") if (cycle_mode == "testnet_live" and eff_data_root is not None) else None)
    )
    eff_dd_eq = (
        min(account.equity_usd, float(oracle_equity_usd))
        if oracle_equity_usd is not None and math.isfinite(oracle_equity_usd)
        else account.equity_usd
    )
    hwm = max(float(high_water_mark_usd or 0.0), max(eff_dd_eq, 0.0))
    foreign_oids = {int(o) for o in (foreign_order_oids or set())}
    foreign_order_coins = {
        str(o.get("coin") or "")
        for o in account.open_orders
        if o.get("oid") is not None and safe_int(o.get("oid")) in foreign_oids
    }
    foreign = {c for c in (set(foreign_coins or ()) | foreign_order_coins) if c}

    cy = RebalanceCycle(
        account=account,
        target_weights=target_weights,
        meta=meta,
        bbo=bbo,
        adapter=adapter,
        limits=limits,
        audit_log_path=audit_log_path,
        data_root=data_root,
        now_ms=now_ms,
        funding_apr_by_coin=funding_apr_by_coin,
        cancel_unmanaged_orders=cancel_unmanaged_orders,
        skipped_unquoted_coins=skipped_unquoted_coins,
        book_tops=book_tops,
        reference_px=reference_px,
        orphan_target_weights=orphan_target_weights,
        oracle_equity_usd=oracle_equity_usd,
        capital_base_usd=capital_base_usd,
        capital_floor_base_usd=capital_floor_base_usd,
        book_depth_usd=book_depth_usd,
        sleeve_id=sleeve_id,
        subaccount_address=subaccount_address,
        blocked_entry_coins=blocked_entry_coins,
        sibling_open_orders_by_subaccount=sibling_open_orders_by_subaccount,
        asset_ctxs=asset_ctxs,
        pair_groups=pair_groups,
        paper_universe=paper_universe,
        fetch_account_fn=fetch_account_fn,
        fetch_bbo_fn=fetch_bbo_fn,
        fetch_reference_px_fn=fetch_reference_px_fn,
        fetch_book_depth_fn=fetch_book_depth_fn,
        two_leg_poll_interval_s=two_leg_poll_interval_s,
        sleep_fn=sleep_fn,
        monotonic_fn=monotonic_fn,
        watchdog_reduce_only=watchdog_reduce_only,
        pair_controller=pair_controller,
        pair_controller_state_path=pair_controller_state_path,
        xs_constraints=xs_constraints,
        cycle_mode=cycle_mode,
        ts_now=ts_now,
        eff_data_root=eff_data_root,
        eff_sl_cd_path=eff_sl_cd_path,
        eff_dd_eq=eff_dd_eq,
        hwm=hwm,
        foreign_oids=foreign_oids,
        foreign=foreign,
    )
    resolve_targets(cy)
    split_unquoted_positions(cy)
    assess_account(cy)
    cancel_stale_orders(cy)
    resolve_entry_gates(cy)
    index_uncancelled_orders(cy)
    plan_orphan_unwinds(cy)
    if cy.violations:
        summary = run_derisk(cy)
    else:
        plan_orders_and_leverage(cy)
        apply_entry_halts(cy)
        guard_net_delta(cy)
        submit_orders(cy)
        summary = rebalance_summary(cy)
    add_surveillance_meta(cy, summary)
    track_pairs(cy, summary)

    if audit_log_path is not None:
        from hl_quant.common.jsonl_log import EXECUTOR_AUDIT_LOG

        # flock-serialised, fsynced, rotated past HL_EXECUTOR_AUDIT_MAX_MB (64 MiB ~ a decade of cycles).
        record = {"ts_ms": now_ms or int(time.time() * 1000), **summary}
        if execution_reference and cycle_mode == "testnet_live" and not watchdog_reduce_only:
            record["execution_reference"] = _execution_reference_record(cy, execution_reference)
        EXECUTOR_AUDIT_LOG.append(audit_log_path, [record])
    return summary


def _execution_reference_record(cy: RebalanceCycle, execution_reference: dict[str, Any]) -> dict[str, Any]:
    """The immutable paper reference of the cycle, private to the audit log. Never feed it back to the order planner."""
    return {
        **execution_reference,
        "decision_ms": cy.ts_now,
        "post_risk_weights": dict(cy.eff_target_weights),
        "arrival_mids": {
            c: (bid + ask) / 2
            for c, (bid, ask, stamp) in cy.bbo.items()
            if 0 < bid <= ask and 0 <= cy.ts_now - stamp <= cy.limits.max_stale_feed_sec * 1000
        },
    }
