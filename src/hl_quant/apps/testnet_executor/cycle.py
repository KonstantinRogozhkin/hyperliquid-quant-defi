"""Execute the executor plan: pick the adapter, gate on HWM / capital floor, rebalance, reconcile legs, report.

Second half of the former ``main()`` of ``scripts/analytics/run_hl_testnet_executor.py`` (moved verbatim).
Live orders go only through ``ex.HyperliquidTestnetSDKAdapter`` (hard-pinned to ``ex.TESTNET_API_URL``) and
only with ``--execute-testnet`` plus Testnet keys; otherwise ``ex.DryRunAdapter``.
"""

from __future__ import annotations

import contextlib
import json
import math
import time
from typing import Any

import httpx
import typer

from hl_quant import hl_post_trade_attribution as pta
from hl_quant import hl_testnet_executor as ex
from hl_quant import hl_testnet_risk as risk
from hl_quant import paper_tracker as pt
from hl_quant.apps.testnet_executor.config import _redact_transfer_error
from hl_quant.apps.testnet_executor.core import (
    LEDGER_OPEN_ERRORS,
    ensure_position_baseline,
    ledger_tracked_adapter,
    run_executor_with_v2_core,
)
from hl_quant.apps.testnet_executor.leg_audit import write_leg_audit
from hl_quant.apps.testnet_executor.plan import ExecutorPlan
from hl_quant.common.jsonl_log import append_jsonl
from hl_quant.log_safety import safe_exc_summary
from hl_quant.storage.order_ledger import OrderLedger, default_order_ledger_path
from hl_quant.risk.xs_neutrality import check_account


def execute_executor_plan(plan: ExecutorPlan) -> None:
    repo_root = plan.repo_root
    targets = plan.targets
    execute_testnet = plan.execute_testnet
    watchdog_only = plan.watchdog_only
    telegram = plan.telegram
    audit_log = plan.audit_log
    hwm_state = plan.hwm_state
    stop_loss_cooldowns_path = plan.stop_loss_cooldowns_path
    leg_chase_timeout_s = plan.leg_chase_timeout_s
    max_unhedged_leg_usd = plan.max_unhedged_leg_usd
    account_addr = plan.account_addr
    priv_key = plan.priv_key
    eff_src = plan.eff_src
    uses_stat_arb = plan.uses_stat_arb
    eff_auto_transfer_spot = plan.eff_auto_transfer_spot
    eff_two_leg_seq = plan.eff_two_leg_seq
    eff_min_perps_eq = plan.eff_min_perps_eq
    eff_spot_buf = plan.eff_spot_buf
    eff_audit_log = plan.eff_audit_log
    eff_use_execution_core = plan.eff_use_execution_core
    ledger_data_root = plan.ledger_data_root
    eff_sl_cooldowns_path = plan.eff_sl_cooldowns_path
    eff_max_residual_delta_pct_nav = plan.eff_max_residual_delta_pct_nav
    limits = plan.limits
    meta = plan.meta
    account = plan.account
    collateral_diag = plan.collateral_diag
    perp_eq = plan.perp_eq
    book_tops = plan.book_tops
    book_depth_usd = plan.book_depth_usd
    bbo = plan.bbo
    asset_ctxs = plan.asset_ctxs
    reference_px = plan.reference_px
    funding_apr_by_coin = plan.funding_apr_by_coin
    mm_order_oids = plan.mm_order_oids
    foreign_coin_set = plan.foreign_coin_set
    pre_sl_active_coins = plan.pre_sl_active_coins
    all_raw_target_coins = plan.all_raw_target_coins
    allowlist_blocked = plan.allowlist_blocked
    liq_blocked = plan.liq_blocked
    h6_blocked = plan.h6_blocked
    filtered_isolated = plan.filtered_isolated
    skipped_unquoted = plan.skipped_unquoted
    intended_targets = plan.intended_targets
    valid_targets = plan.valid_targets
    sa_final_pairs = plan.sa_final_pairs
    dropped_active_coins = plan.dropped_active_coins
    xs_constraints = plan.xs_constraints
    adapter: ex.ExchangeAdapter | None = None
    spot_transfer_result: dict[str, object] | None = None
    if adapter is None:
        if execute_testnet:
            if not (priv_key and account_addr):
                raise typer.BadParameter("HL_TESTNET_PRIVATE_KEY and HL_TESTNET_ACCOUNT_ADDRESS are required for --execute-testnet")
            adapter = ex.HyperliquidTestnetSDKAdapter(priv_key, account_addr, require_agent_wallet=True)
        else:
            adapter = ex.DryRunAdapter()
    # Cap HWM ratcheting at oracle-adjusted equity so thin-book mark spikes cannot inflate HWM,
    # and never mutate persisted HWM or production audit log during dry-run executions.
    oracle_eq = risk.oracle_adjusted_equity_usd(account, asset_ctxs) if asset_ctxs else account.equity_usd
    cur_net_flow: float | None = None
    raw_prev_net_flow: float | None = None
    if account_addr:
        try:
            with httpx.Client(timeout=15.0) as ledger_client:
                ledger = pta.fetch_all_user_ledger_updates(ledger_client, account_addr)
            cur_net_flow = pta.net_external_usdc_flow_usd(ledger, account_addr)
            if cur_net_flow is None:
                cur_net_flow = 0.0  # ledger readable but no external flows yet
        except Exception:  # noqa: BLE001 - ledger outage: keep the stored HWM unchanged
            cur_net_flow = None
    with ex.hwm_file_lock(hwm_state):
        stored_hwm = ex.load_high_water_mark(hwm_state) if account_addr else 0.0
        if account_addr:
            raw_prev_net_flow = ex.load_hwm_net_flow(hwm_state)
            prev_last_eq = ex.load_hwm_last_equity(hwm_state)
            prev_net_flow = raw_prev_net_flow
            if prev_net_flow is None and cur_net_flow is not None and stored_hwm > 0:
                prev_net_flow = cur_net_flow  # first run with flow tracking: baseline, no adjustment
            stored_hwm = ex.flow_adjusted_high_water_mark(
                stored_hwm,
                prev_net_flow,
                cur_net_flow,
                current_equity_usd=oracle_eq,
                pre_flow_equity_usd=prev_last_eq,
            )
            reanchor_audit_path = audit_log if audit_log is not None else (hwm_state.parent / "hl_testnet_audit.jsonl")
            gross_ntl = ex.account_gross_notional_usd(account, reference_px=reference_px, bbo=bbo)
            stored_hwm, _ = ex.reanchor_hwm_after_flatten(
                hwm_state,
                reanchor_audit_path,
                stored_hwm=stored_hwm,
                oracle_equity_usd=oracle_eq,
                gross_notional_usd=gross_ntl,
                now_ms=account.observed_at_ms,
                net_external_flow_usd=cur_net_flow,
                persist=bool(execute_testnet and ex.hwm_persist_allowed(cur_net_flow, raw_prev_net_flow)),
            )
        # Net external capital; on a ledger outage fall back to the last stored baseline.
        capital_base = cur_net_flow if cur_net_flow is not None else raw_prev_net_flow
        # The floor gate measures loss against the unit-NAV base the risk probe owns, so moving
        # capital to another wallet does not read as a loss (read-only here; the probe persists).
        capital_floor_base = (
            risk.resolve_capital_floor_base(
                hwm_state.with_name(risk.CAPITAL_FLOOR_STATE_NAME),
                equity_usd=oracle_eq if (math.isfinite(oracle_eq) and oracle_eq > 0.0) else account.equity_usd,
                cur_net_flow_usd=cur_net_flow,
                audit_log_path=audit_log if audit_log is not None else (hwm_state.parent / "hl_testnet_audit.jsonl"),
                persist=False,
            )
            if account_addr
            else None
        )
        ratchet_eq = oracle_eq if (math.isfinite(oracle_eq) and oracle_eq > 0.0) else 0.0
        hwm = max(stored_hwm, ratchet_eq)
        if execute_testnet and account_addr and math.isfinite(account.equity_usd) and account.equity_usd > 0.0 and hwm > 0.0:
            if ex.hwm_persist_allowed(cur_net_flow, ex.load_hwm_net_flow(hwm_state)):
                ex.save_high_water_mark(
                    hwm_state, hwm, net_external_flow_usd=cur_net_flow, last_equity_usd=oracle_eq
                )
    if (
        eff_auto_transfer_spot
        and collateral_diag["spot_to_perp_transfer_needed"]
        and float(collateral_diag["recommended_transfer_usd"]) > 0.0
    ):
        from hl_quant.hl_circuit_breaker import is_entries_halted

        now_xfer_ms = int(time.time() * 1000)
        cb_roots = tuple(
            dict.fromkeys(
                p
                for p in (eff_audit_log.parent if eff_audit_log is not None else None, hwm_state.parent)
                if p is not None
            )
        )
        cb_halted = False
        cb_reason = ""
        for cb_root in cb_roots:
            halted_i, reason_i = is_entries_halted(cb_root, now_ms=now_xfer_ms)
            if halted_i:
                cb_halted = True
                cb_reason = str(reason_i or "halted")
                break
        eff_dd_eq_xfer = (
            min(account.equity_usd, float(oracle_eq))
            if (oracle_eq is not None and math.isfinite(oracle_eq))
            else account.equity_usd
        )
        dd_pct_xfer = ex.drawdown_pct(eff_dd_eq_xfer, hwm)
        dd_breached = bool(limits.max_drawdown_pct > 0 and dd_pct_xfer >= limits.max_drawdown_pct)
        cap_loss_xfer = ex.capital_loss_pct(
            eff_dd_eq_xfer, capital_floor_base if capital_floor_base is not None else capital_base
        )
        cap_floor_breached = bool(
            limits.max_capital_loss_pct > 0
            and cap_loss_xfer is not None
            and cap_loss_xfer >= limits.max_capital_loss_pct
        )
        transfer_block_reasons: list[str] = []
        if cb_halted:
            transfer_block_reasons.append(f"global_circuit_breaker:{cb_reason}")
        if dd_breached:
            transfer_block_reasons.append(f"drawdown_limit:{dd_pct_xfer:.2f}%>={limits.max_drawdown_pct:.2f}%")
        if cap_floor_breached:
            transfer_block_reasons.append(f"capital_floor:{cap_loss_xfer:.2f}%>={limits.max_capital_loss_pct:.2f}%")
        if transfer_block_reasons:
            spot_transfer_result = {
                "mode": "testnet_live" if execute_testnet else "dry_run",
                "action": "usdClassTransfer",
                "to_perp": True,
                "testnet_url": ex.TESTNET_API_URL,
                "amount_usd": 0.0,
                "available_spot_usdc_usd": float(collateral_diag["available_spot_usdc_usd"]),
                "spot_buffer_usd": eff_spot_buf,
                "status": "blocked_by_risk_gate",
                "transferred": False,
                "blocked_reasons": transfer_block_reasons,
            }
        else:
            try:
                spot_transfer_result = adapter.transfer_spot_usdc_to_perps(
                    float(collateral_diag["recommended_transfer_usd"]),
                    available_spot_usdc_usd=float(collateral_diag["available_spot_usdc_usd"]),
                    spot_buffer_usd=eff_spot_buf,
                )
            except Exception as exc:  # noqa: BLE001 - never abort protective cancels/reduce-only unwinds
                spot_transfer_result = {
                    "mode": "testnet_live" if execute_testnet else "dry_run",
                    "action": "usdClassTransfer",
                    "to_perp": True,
                    "testnet_url": ex.TESTNET_API_URL,
                    "amount_usd": 0.0,
                    "available_spot_usdc_usd": float(collateral_diag["available_spot_usdc_usd"]),
                    "spot_buffer_usd": eff_spot_buf,
                    "status": "error",
                    "transferred": False,
                    "error": _redact_transfer_error(f"{type(exc).__name__}: {exc}"),
                }
        if eff_audit_log is not None and execute_testnet:
            # Write transfer records to a dedicated sibling log: hl_testnet_audit.jsonl holds only cycles (and
            # their leg records, marked by ``event``) for reanchor_hwm_after_flatten and Prometheus tails.
            transfer_audit_path = eff_audit_log.with_name("hl_testnet_transfers.jsonl")
            try:
                transfer_audit_path.parent.mkdir(parents=True, exist_ok=True)
                audit_rec = {
                    "ts_ms": now_xfer_ms,
                    "event": "spot_to_perp_collateral_transfer",
                    "testnet_url": ex.TESTNET_API_URL,
                    "collateral_before": collateral_diag,
                    **spot_transfer_result,
                }
                append_jsonl(transfer_audit_path, [audit_rec], max_bytes=10 * 1024 * 1024, keep=2)
            except OSError:
                pass
        if execute_testnet and account_addr and spot_transfer_result.get("transferred"):
            try:
                with httpx.Client(timeout=15.0) as xfer_client:
                    account = ex.fetch_testnet_account(xfer_client, account_addr)
                collateral_diag = ex.diagnose_spot_to_perp_collateral(
                    account,
                    min_perps_equity_usd=eff_min_perps_eq,
                    spot_buffer_usd=eff_spot_buf,
                )
                perp_eq = ex.effective_perp_equity_usd(account)
                oracle_eq = risk.oracle_adjusted_equity_usd(account, asset_ctxs) if asset_ctxs else account.equity_usd
            except Exception as exc:  # noqa: BLE001 - continue cleanly to rebalance/unwind with existing snapshot
                spot_transfer_result["account_refresh_error"] = _redact_transfer_error(
                    f"{type(exc).__name__}: {exc}"
                )
    exec_kwargs: dict[str, object] = {}
    if stop_loss_cooldowns_path is not None:
        exec_kwargs["stop_loss_cooldowns_path"] = eff_sl_cooldowns_path
    if watchdog_only:
        exec_kwargs["watchdog_reduce_only"] = True

    def _run_rebalance_cycle(extra_kwargs: dict[str, Any]) -> dict[str, Any]:
        common_kwargs: dict[str, Any] = {
            "high_water_mark_usd": hwm,
            "audit_log_path": eff_audit_log,
            "funding_apr_by_coin": funding_apr_by_coin,
            "skipped_unquoted_coins": skipped_unquoted,
            "book_tops": book_tops,
            "reference_px": reference_px,
            "foreign_order_oids": mm_order_oids,
            "foreign_coins": foreign_coin_set,
            "orphan_target_weights": intended_targets,
            "oracle_equity_usd": oracle_eq,
            "capital_base_usd": capital_base,
            "capital_floor_base_usd": capital_floor_base,
            "book_depth_usd": book_depth_usd,
            "blocked_entry_coins": h6_blocked | liq_blocked | allowlist_blocked,
            "asset_ctxs": asset_ctxs,
            "pair_groups": sa_final_pairs if uses_stat_arb else None,
            "pair_controller_state_path": (
                eff_audit_log.with_name("pair_controller_state.json") if eff_audit_log is not None else None
            ),
            "paper_universe": sorted(all_raw_target_coins) if targets is None else None,
            **({"xs_constraints": xs_constraints} if xs_constraints is not None else {}),
            **extra_kwargs,
        }
        if getattr(plan, "execution_reference", None) and not watchdog_only:
            common_kwargs["execution_reference"] = plan.execution_reference
        if adapter is None:
            raise RuntimeError("Missing execution adapter")
        if eff_use_execution_core:
            return run_executor_with_v2_core(
                account=account,
                target_weights=valid_targets,
                meta=meta,
                bbo=bbo,
                adapter=adapter,
                limits=limits,
                data_root=ledger_data_root,
                execute_testnet=execute_testnet,
                strategy_id=eff_src,
                **common_kwargs,
            )
        return ex.execute_rebalance_cycle(
            account,
            valid_targets,
            meta,
            bbo,
            adapter,
            limits=limits,
            **common_kwargs,
        )

    cycle_lock_cm = (
        ex.hwm_file_lock(hwm_state.with_name("testnet_executor_cycle"))
        if execute_testnet
        else contextlib.nullcontext()
    )
    leg_reconciliation: dict[str, object] | None = None
    with cycle_lock_cm:
        if watchdog_only:
            wd_managed_pos = [
                c
                for c, sz in account.positions_sz.items()
                if c not in foreign_coin_set and abs(float(sz or 0.0)) > 1e-12
            ]
            wd_violations = ex.check_kill_switch(
                account,
                valid_targets,
                bbo,
                limits,
                high_water_mark_usd=hwm,
                now_ms=account.observed_at_ms,
                retained_coins=foreign_coin_set,
                oracle_equity_usd=oracle_eq,
                capital_base_usd=capital_base,
                capital_floor_base_usd=capital_floor_base,
            )
            wd_hard_data = any(v.startswith(ex.HARD_DATA_VIOLATIONS) for v in wd_violations)
            wd_orphans = (
                ex.plan_orphan_unwind_orders(
                    account,
                    meta,
                    bbo,
                    book_tops,
                    reference_px,
                    limits=limits,
                    exclude_coins=foreign_coin_set,
                    target_weights=intended_targets,
                )
                if (limits.unwind_unquoted_orphans and not wd_hard_data)
                else []
            )
            wd_sl_triggered = bool(pre_sl_active_coins and any(c in wd_managed_pos for c in pre_sl_active_coins))
            if wd_violations or wd_orphans or wd_sl_triggered:
                result = _run_rebalance_cycle(exec_kwargs)
            else:
                wd_ledger_down = False
                if eff_use_execution_core:
                    wd_ledger_path = default_order_ledger_path(ledger_data_root)
                    try:
                        with OrderLedger(wd_ledger_path) as wd_ledger:
                            if execute_testnet:
                                ensure_position_baseline(
                                    wd_ledger, account=account, venue="testnet_live", foreign_coins=foreign_coin_set,
                                    mark_prices=reference_px,
                                )
                            wd_ledger.export_summary_json(
                                wd_ledger_path.parent / "summary.json",
                                now_ms=int(time.time() * 1000),
                            )
                    except LEDGER_OPEN_ERRORS as exc:
                        # The bookkeeping can wait; the leg check below must not.
                        typer.echo(f"order_ledger_unavailable={safe_exc_summary(exc)}", err=True)
                        wd_ledger_down = True
                result = {
                    "mode": "testnet_live" if execute_testnet else "dry_run",
                    "status": "watchdog_flat" if not wd_managed_pos else "watchdog_ok",
                    "watchdog_only": True,
                    "watchdog_reduce_only": True,
                    "violations": [],
                    "cancelled_count": 0,
                    "placed_count": 0,
                    "rejected_count": 0,
                    "total_notional_usd": 0.0,
                    "orphan_unwind_count": 0,
                    "orphan_positions": {},
                    "foreign_coins": sorted(foreign_coin_set),
                    "target_weights": valid_targets,
                    "orders": [],
                    **({"ledger_unavailable": True} if wd_ledger_down else {}),
                }
        else:
            with contextlib.ExitStack() as seq_stack:
                if eff_two_leg_seq and execute_testnet and account_addr:
                    seq_client = seq_stack.enter_context(httpx.Client(timeout=15.0))
                    _seq_depth_cache: dict[str, ex.BookDepthUSD] = {}

                    def _seq_fetch_bbo(cs: list[str]) -> dict[str, tuple[float, float, int]]:
                        tops_i, depth_i = ex.fetch_testnet_book_tops_and_depth(seq_client, cs)
                        _seq_depth_cache.clear()
                        _seq_depth_cache.update(depth_i)
                        return ex.two_sided_bbo(tops_i)

                    exec_kwargs["fetch_account_fn"] = lambda: ex.fetch_testnet_account(seq_client, account_addr)
                    exec_kwargs["fetch_bbo_fn"] = _seq_fetch_bbo
                    exec_kwargs["fetch_reference_px_fn"] = lambda: {
                        c: ctx.oracle_px for c, ctx in risk.fetch_testnet_asset_ctxs(seq_client).items()
                    }
                    exec_kwargs["fetch_book_depth_fn"] = lambda cs: {
                        c: _seq_depth_cache[c] for c in cs if c in _seq_depth_cache
                    }
                result = _run_rebalance_cycle(exec_kwargs)
        post_sl_targets = result["target_weights"] if isinstance(result.get("target_weights"), dict) else valid_targets
        has_paired_targets = any(w > 1e-9 for w in post_sl_targets.values()) and any(
            w < -1e-9 for w in post_sl_targets.values()
        )
        cycle_status = str(result.get("status") or "")
        derisk_mode = str(result.get("derisk_mode") or "")
        cycle_violations = list(result.get("violations") or [])
        hard_data_cycle = any(str(v).startswith(ex.HARD_DATA_VIOLATIONS) for v in cycle_violations)
        entries_allowed = (
            not watchdog_only
            and cycle_status not in ("kill_switch_triggered", "halted", "circuit_breaker_halted", "error")
            and derisk_mode not in ("halt", "flatten", "reduce_only", "orphan_unwind_only")
            and not cycle_violations
            and not bool(result.get("boot_reconciliation_halted"))
        )
        # A dollar-neutral XS book must not chase the net that a stop or a filter left in its targets.
        expected_net_weight = 0.0 if xs_constraints is not None and "dollar" in xs_constraints.limits else None
        has_open_managed_pos = False
        residual_delta_pct_nav = 0.0
        residual_delta_usd = 0.0
        if perp_eq > 0.0:
            managed_res = (set(post_sl_targets.keys()) | set(account.positions_sz.keys())) - foreign_coin_set
            has_open_managed_pos = any(
                abs(float(account.positions_sz.get(c, 0.0) or 0.0)) > 1e-12 for c in managed_res
            )
            net_res_usd = 0.0
            for c in managed_res:
                sz = float(account.positions_sz.get(c, 0.0) or 0.0)
                if abs(sz) <= 1e-12:
                    continue
                if c in account.position_notional_usd and abs(float(account.position_notional_usd[c])) > 0.0:
                    net_res_usd += float(account.position_notional_usd[c])
                elif c in bbo:
                    net_res_usd += sz * 0.5 * (bbo[c][0] + bbo[c][1])
            expected_w = expected_net_weight
            if expected_w is None:
                expected_w = sum(float(w) for c, w in post_sl_targets.items() if c not in foreign_coin_set)
            residual_delta_usd = abs(net_res_usd - perp_eq * expected_w)
            residual_delta_pct_nav = residual_delta_usd / perp_eq * 100.0
        two_leg_events = (
            (result.get("two_leg_sequential") or {}).get("events")
            if isinstance(result.get("two_leg_sequential"), dict)
            else []
        )
        unconfirmed_first_leg_coins = {
            str(c)
            for ev in (two_leg_events or [])
            if isinstance(ev, dict) and ev.get("first_leg_cancel_unconfirmed")
            for c in (ev.get("first_leg_coins") or [])
            if c
        }
        if watchdog_only:
            wd_imbalanced = has_open_managed_pos and (
                (eff_max_residual_delta_pct_nav > 0.0 and residual_delta_pct_nav > eff_max_residual_delta_pct_nav)
                or (eff_max_residual_delta_pct_nav <= 0.0 and residual_delta_usd > max_unhedged_leg_usd)
            )
            # Never immediately cancel freshly submitted kill-switch/SL/orphan reduce-only orders in the same tick.
            wd_placed_protective = cycle_status == "kill_switch_triggered" or int(result.get("placed_count", 0) or 0) > 0
            should_reconcile_legs = bool(
                execute_testnet and account_addr and not hard_data_cycle and not wd_placed_protective and wd_imbalanced
            )
        else:
            should_reconcile_legs = (
                execute_testnet
                and account_addr
                and entries_allowed
                and (
                    bool(unconfirmed_first_leg_coins)
                    or (result.get("placed_count", 0) > 0 and (has_paired_targets or eff_max_residual_delta_pct_nav > 0.0))
                    or (
                        has_open_managed_pos
                        and eff_max_residual_delta_pct_nav > 0.0
                        and residual_delta_pct_nav > eff_max_residual_delta_pct_nav
                    )
                )
            )
        if should_reconcile_legs:
            leg_orders = (
                ledger_tracked_adapter(adapter, data_root=ledger_data_root, strategy_id=eff_src)
                if eff_use_execution_core
                else contextlib.nullcontext((adapter, True))
            )
            with leg_orders as (leg_adapter, leg_entries_ok), httpx.Client(timeout=15.0) as leg_client:
                leg_reconciliation = ex.reconcile_unhedged_leg_imbalance(
                    leg_adapter,
                    meta,
                    post_sl_targets,
                    fetch_account_fn=lambda: ex.fetch_testnet_account(leg_client, account_addr),
                    fetch_bbo_fn=lambda cs: ex.two_sided_bbo(ex.fetch_testnet_book_tops(leg_client, cs)),
                    fetch_reference_px_fn=lambda: {
                        c: ctx.oracle_px for c, ctx in risk.fetch_testnet_asset_ctxs(leg_client).items()
                    },
                    fetch_book_depth_fn=lambda cs: ex.fetch_testnet_book_tops_and_depth(leg_client, cs)[1],
                    limits=limits,
                    leg_chase_timeout_s=0.0 if watchdog_only else leg_chase_timeout_s,
                    max_unhedged_leg_usd=max_unhedged_leg_usd,
                    max_residual_delta_pct_nav=eff_max_residual_delta_pct_nav,
                    enable_beta_hedge_fallback=not watchdog_only and leg_entries_ok,
                    allow_entry_orders=not watchdog_only and leg_entries_ok,
                    force_residual_unwind=watchdog_only,
                    foreign_coins=foreign_coin_set,
                    initial_bbo=bbo,
                    pair_groups=sa_final_pairs if uses_stat_arb else None,
                    cancel_unconfirmed_coins=unconfirmed_first_leg_coins or None,
                    blocked_entry_coins=set(result.get("entry_blocked_coins") or ()) or None,
                    expected_net_weight=expected_net_weight,
                )
            if watchdog_only and eff_audit_log is not None and leg_reconciliation and leg_reconciliation.get("actions"):
                wd_log_path = eff_audit_log.with_name("hl_testnet_watchdog.jsonl")
                try:
                    wd_log_path.parent.mkdir(parents=True, exist_ok=True)
                    wd_rec = {
                        "ts_ms": int(time.time() * 1000),
                        "event": "testnet_orphan_watchdog_reconcile",
                        "testnet_url": ex.TESTNET_API_URL,
                        "residual_delta_pct_nav": round(residual_delta_pct_nav, 4),
                        "leg_reconciliation": leg_reconciliation,
                    }
                    append_jsonl(wd_log_path, [wd_rec], max_bytes=10 * 1024 * 1024, keep=2)
                except OSError:
                    pass
        if xs_constraints is not None and execute_testnet and account_addr:
            try:
                with httpx.Client(timeout=15.0) as observer:
                    filled_account = ex.fetch_testnet_account(observer, account_addr)
                measured = check_account(xs_constraints, filled_account, bbo, foreign_coin_set)
                measured["observed_at_ms"] = filled_account.observed_at_ms
            except (httpx.HTTPError, ValueError, RuntimeError, OSError):
                measured = {"ok": False, "breaches": ["unconfirmed_fills"]}
            result["post_fill_neutrality"] = measured
            if not measured["ok"] and result.get("status") == "ok":
                result["status"] = "neutrality_review"
        if execute_testnet:
            write_leg_audit(eff_audit_log, result, leg_reconciliation, watchdog=watchdog_only, hwm_usd=hwm)
    tg_resp = None
    if telegram:
        token, chat_id, thread_id = pt.load_telegram_credentials(
            (repo_root / ".env",)
        )
        if token and chat_id:
            try:
                rich_html = ex.format_testnet_telegram_rich_html(account, result, bbo, hwm_usd=hwm)
                tg_resp = pt.send_telegram_rich_message(rich_html, bot_token=token, chat_id=chat_id, thread_id=thread_id)
            except Exception as exc:
                typer.echo(f"telegram_warn={exc}", err=True)
    typer.echo(
        json.dumps(
            {
                "mode": "testnet_live" if execute_testnet else "testnet_dry_run",
                "testnet_url": ex.TESTNET_API_URL,
                "equity_usd": account.equity_usd,
                "perps_equity_usd": collateral_diag["perps_equity_usd"],
                "available_spot_usdc_usd": collateral_diag["available_spot_usdc_usd"],
                "spot_to_perp_transfer_needed": collateral_diag["spot_to_perp_transfer_needed"],
                "collateral_diagnostics": collateral_diag,
                "spot_transfer": spot_transfer_result,
                "valid_target_coins": len(valid_targets),
                "capped_active_coins_dropped": dropped_active_coins,
                "filtered_isolated_coins": filtered_isolated,
                "quoted_coins": len(bbo),
                **{k: v for k, v in result.items() if k not in {"orders", "mode"}},
                "leg_reconciliation": leg_reconciliation,
                "telegram": tg_resp,
                "sample_orders": result["orders"][:5],
            },
            indent=2,
            default=str,
        )
    )
    if result.get("ledger_unavailable"):
        raise typer.Exit(1)  # positions are protected, but the worker must report the broken ledger
