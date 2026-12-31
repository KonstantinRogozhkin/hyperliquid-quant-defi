"""Event-driven ``LowLatencyExecutionRunner`` daemon over ``SharedMarketSnapshotStore`` (ADR-002).

Strictly fail-closed: ``_build_execution_core_for_cli`` refuses ``dry_run=False`` unless paper execution or
explicit Testnet opt-in (``HL_ENABLE_TESTNET_EXECUTION=true``, hard-pinned ``TESTNET_API_URL``) is given.
Moved verbatim from ``scripts/ops/run_hl_low_latency_runner.py``, which stays the CLI entrypoint.
``run_low_latency_daemon`` is the former body of the script's ``main()``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
import json
import os
from pathlib import Path
import signal
import sys
import threading
import time
from typing import Any

import typer
from hl_quant.common.env import mm_min_book_spread_bps, mm_unified_universe, testnet_execution_enabled
from hl_quant.common.config_loader import load_strategy_config
from hl_quant.execution.adapters.hl_testnet import TestnetExecutorVenueAdapter
from hl_quant.execution.adapters.hl_testnet_sdk import HyperliquidTestnetSDKAdapter
from hl_quant.execution.adapters.paper_l2 import PaperL2QueueAdapter
from hl_quant.execution.core import ExecutionCore
from hl_quant.domain.factors import FactorStore
from hl_quant.domain.instruments import InstrumentRegistry
from hl_quant.apps.low_latency_live_guard import cancel_survivors_while_halted
from hl_quant.apps.low_latency_runner import LowLatencyExecutionRunner, LowLatencyRunnerConfig
from hl_quant.data.market_data_bus import SharedMarketSnapshotStore, default_market_snapshot_path
from hl_quant.storage.order_ledger import OrderLedger, default_order_ledger_path

from hl_quant.apps.low_latency_daemon.shadow_ledger import (
    _atomic_write_json,
    _env_flag,
    _env_nonneg_float,
    _load_registry_and_factors,
    _load_universe_subscription_coins,
    _order_ledger_summary_path,
    _parse_coins,
    _ShadowLedgerRecorder,
    _state_path,
    _sync_paper_adapter_from_snapshot,
)


def load_low_latency_config_from_yaml(
    config_root: Path | None = None,
) -> LowLatencyRunnerConfig:
    """Build :class:`LowLatencyRunnerConfig` defaults from ``config/strategies/mm_hip3.yaml``.

    Always keeps ``dry_run=True`` fail-closed regardless of YAML content.
    """
    mm_cfg = load_strategy_config("mm_hip3", config_root=config_root)
    d = LowLatencyRunnerConfig()
    min_reprice_ms = _env_nonneg_float(
        "HL_LL_MIN_QUOTE_REPRICE_MS",
        float(mm_cfg.get("min_quote_reprice_interval_ms", 5_000.0)),
    )
    min_deadband_bps = _env_nonneg_float(
        "HL_LL_MIN_REQUOTE_DEADBAND_BPS",
        float(mm_cfg.get("min_requote_deadband_bps", 3.0)),
    )
    compressed_cooldown_ms = _env_nonneg_float(
        "HL_LL_COMPRESSED_SPREAD_COOLDOWN_MS",
        float(mm_cfg.get("compressed_spread_cooldown_ms", d.compressed_spread_cooldown_ms)),
    )
    env_min_book_sp = mm_min_book_spread_bps()
    min_book_spread_bps = (
        max(0.0, env_min_book_sp)
        if env_min_book_sp is not None
        else float(mm_cfg.get("min_book_spread_bps", 1.2))
    )
    use_unified_uni = mm_unified_universe(bool(mm_cfg.get("use_unified_mm_universe", True)))
    return LowLatencyRunnerConfig(
        max_quote_age_ms=float(mm_cfg.get("max_quote_age_ms", d.max_quote_age_ms)),
        max_feed_stale_ms=float(mm_cfg.get("max_feed_stale_ms", d.max_feed_stale_ms)),
        settlement_window_start_s=int(
            mm_cfg.get("settlement_window_start_s", d.settlement_window_start_s)
        ),
        settlement_window_end_s=int(
            mm_cfg.get("settlement_window_end_s", d.settlement_window_end_s)
        ),
        hip3_growth_only=bool(mm_cfg.get("hip3_growth_only", d.hip3_growth_only)),
        dry_run=True,
        use_unified_mm_universe=use_unified_uni,
        min_quote_reprice_interval_ms=max(0.0, min_reprice_ms),
        min_requote_deadband_bps=max(0.0, min_deadband_bps),
        min_book_spread_bps=max(0.0, min_book_spread_bps),
        compressed_spread_cooldown_ms=max(0.0, compressed_cooldown_ms),
    )


def _should_flush_runner_state(
    state: Mapping[str, Any],
    prev_flushed_state: Mapping[str, Any] | None,
    *,
    ticks: int,
    now_mono: float,
    last_flush_mono: float,
    flush_interval_ms: int,
) -> bool:
    """Return True when ``state.json`` should be flushed for the current daemon tick.

    Flushes immediately on the first tick, on any quote/order/settlement activity, or on any
    status/halt/active-quote transition, and throttles unchanged heartbeat writes to
    ``flush_interval_ms``.
    """
    if ticks == 0 or prev_flushed_state is None:
        return True
    if (
        int(state.get("mm_quotes_refreshed") or 0) > 0
        or int(state.get("stale_quotes_cancelled") or 0) > 0
        or int(state.get("orders_submitted") or 0) > 0
        or bool(state.get("pre_settlement_triggered"))
    ):
        return True
    for key in ("status", "halted", "halt_reason", "active_quotes_count", "active_coins"):
        if state.get(key) != prev_flushed_state.get(key):
            return True
    if flush_interval_ms <= 0:
        return True
    return (float(now_mono) - float(last_flush_mono)) * 1000.0 >= float(flush_interval_ms)


def run_low_latency_once(
    data_root: Path,
    *,
    coins: Sequence[str] | None = None,
    config: LowLatencyRunnerConfig | None = None,
    btc_dvol: float | None = None,
    now_ms: int | None = None,
    runner: LowLatencyExecutionRunner | None = None,
    execution_core: ExecutionCore | None = None,
    config_root: Path | None = None,
    snapshot_store: SharedMarketSnapshotStore | None = None,
    write_state: bool = True,
    record_shadow_ledger: bool = False,
    shadow_recorder: _ShadowLedgerRecorder | None = None,
) -> dict[str, Any]:
    """Read the latest IPC market snapshot, run one low-latency tick, and optionally write ``state.json``."""
    t0_ns = time.perf_counter_ns()
    root = Path(data_root)
    ts_ms = int(now_ms if now_ms is not None else time.time() * 1000)
    eff_config = (
        config
        if config is not None
        else load_low_latency_config_from_yaml(config_root=config_root)
    )

    store = (
        snapshot_store
        if snapshot_store is not None
        else SharedMarketSnapshotStore(default_market_snapshot_path(root), prefer_hot=True)
    )
    max_age_ms = max(1, int(eff_config.max_feed_stale_ms))
    snap = store.read_latest(max_age_ms=max_age_ms, now_ms=ts_ms, prefer_hot=True)
    if snap is not None and not snap.recent_trades_by_coin:
        full_snap = store.read_latest(max_age_ms=max_age_ms, now_ms=ts_ms, prefer_hot=False)
        if full_snap is not None and full_snap.recent_trades_by_coin:
            filtered_trades = {
                c: trs for c, trs in full_snap.recent_trades_by_coin.items() if c in snap.books_by_coin and trs
            }
            if filtered_trades:
                snap = replace(snap, recent_trades_by_coin=filtered_trades)

    if snap is None:
        cancelled = (runner.cancel_all_active_quotes() + cancel_survivors_while_halted(runner, ts_ms)) if runner is not None else 0
        if shadow_recorder is not None:
            if cancelled > 0:
                shadow_recorder.cancel_all_resting()
            boot_unflushed = (
                not shadow_recorder.flushed_once
                and runner is not None
                and runner.last_boot_reconciliation is not None
            )
            if write_state and (shadow_recorder.dirty or boot_unflushed):
                shadow_recorder.export_summary(now_ms=ts_ms)
        payload: dict[str, Any] = {
            "observed_at_ms": ts_ms,
            "seq": 0,
            "status": "no_snapshot",
            "halted": True,
            "halt_reason": "no_snapshot",
            "mm_quotes_refreshed": 0,
            "stale_quotes_cancelled": int(cancelled),
            "pre_settlement_triggered": False,
            "orders_submitted": 0,
            "cycle_latency_us": round((time.perf_counter_ns() - t0_ns) / 1000.0, 2),
            "active_quotes_count": 0,
            "active_coins": [],
            "dry_run": bool(eff_config.dry_run),
        }
        if write_state:
            _atomic_write_json(_state_path(root), payload)
        return payload

    temp_recorder: _ShadowLedgerRecorder | None = None
    active_recorder = shadow_recorder
    eff_exec_core = execution_core

    try:
        if runner is None:
            registry, factor_store = _load_registry_and_factors(root, now_ms=ts_ms)
            if record_shadow_ledger and active_recorder is None:
                if eff_exec_core is None or eff_exec_core.ledger is None:
                    eff_exec_core = _build_execution_core_for_cli(
                        data_root=root,
                        dry_run=bool(eff_config.dry_run),
                        execute_paper=not bool(eff_config.dry_run),
                        execute_testnet=False,
                        registry=registry,
                        factor_store=factor_store,
                        record_shadow_ledger=True,
                    )
                    owns_temp = True
                else:
                    owns_temp = False
                assert eff_exec_core is not None
                temp_recorder = _ShadowLedgerRecorder(
                    execution_core=eff_exec_core,
                    summary_path=_order_ledger_summary_path(root),
                    shadow_dry_run=bool(eff_config.dry_run),
                    owns_ledger=owns_temp,
                )
                active_recorder = temp_recorder

            active_runner = LowLatencyExecutionRunner(
                config=eff_config,
                data_root=root,
                execution_core=eff_exec_core,
                registry=registry,
                factor_store=factor_store,
                mm_coins=list(coins) if coins is not None else None,
                btc_dvol=btc_dvol,
            )
        else:
            active_runner = runner
            registry = active_runner.registry if active_runner.registry is not None else InstrumentRegistry()
            if record_shadow_ledger and active_recorder is None:
                cand_core = active_runner.execution_core or eff_exec_core
                if cand_core is None or cand_core.ledger is None:
                    _, factor_store = _load_registry_and_factors(root, now_ms=ts_ms)
                    cand_core = _build_execution_core_for_cli(
                        data_root=root,
                        dry_run=True,
                        execute_paper=False,
                        execute_testnet=False,
                        registry=registry,
                        factor_store=factor_store,
                        record_shadow_ledger=True,
                    )
                    owns_temp = True
                else:
                    owns_temp = False
                assert cand_core is not None
                temp_recorder = _ShadowLedgerRecorder(
                    execution_core=cand_core,
                    summary_path=_order_ledger_summary_path(root),
                    shadow_dry_run=bool(eff_config.dry_run),
                    owns_ledger=owns_temp,
                )
                active_recorder = temp_recorder

        eff_core = (
            active_recorder.execution_core
            if active_recorder is not None
            else active_runner.execution_core
        )
        if eff_core is not None and isinstance(eff_core.adapter, PaperL2QueueAdapter):
            _sync_paper_adapter_from_snapshot(eff_core.adapter, snap, registry)

        sig_t0_ns = time.perf_counter_ns()
        prev_quotes = active_runner.active_quotes if active_recorder is not None else {}
        report = active_runner.on_snapshot(snap, now_ms=ts_ms, btc_dvol=btc_dvol)
        if active_recorder is not None:
            active_recorder.record_tick(
                runner=active_runner,
                report=report,
                prev_quotes=prev_quotes,
                t0_ns=sig_t0_ns,
                ts_ms=int(report.ts_ms),
            )
            if write_state and (active_recorder.dirty or not active_recorder.flushed_once):
                active_recorder.export_summary(now_ms=int(report.ts_ms))

        active_coins = sorted(active_runner.active_quotes.keys())
        universe_coins = _load_universe_subscription_coins(root)
        missing_bus_coins = [c for c in universe_coins if c not in snap.books_by_coin]
        payload = {
            "observed_at_ms": int(report.ts_ms),
            "seq": int(report.seq),
            "status": "halted" if report.halted else "ok",
            "halted": bool(report.halted),
            "halt_reason": report.halt_reason,
            "mm_quotes_refreshed": int(report.mm_quotes_refreshed),
            "stale_quotes_cancelled": int(report.stale_quotes_cancelled),
            "pre_settlement_triggered": bool(report.pre_settlement_triggered),
            "orders_submitted": int(report.orders_submitted),
            "cycle_latency_us": float(report.cycle_latency_us),
            "active_quotes_count": len(active_coins),
            "active_coins": active_coins,
            "universe_coins": universe_coins,
            "missing_bus_coins": missing_bus_coins,
            "dry_run": bool(eff_config.dry_run),
        }
        if write_state:
            _atomic_write_json(_state_path(root), payload)
        return payload
    finally:
        if temp_recorder is not None:
            temp_recorder.close()


def _leave_no_live_quotes(runner: LowLatencyExecutionRunner) -> int:
    """Cancel every live order of the runner before the process ends: nobody would manage it afterwards."""
    if runner.config.dry_run or runner.execution_core is None or isinstance(runner.execution_core.adapter, PaperL2QueueAdapter):
        return 0
    return runner.cancel_all_active_quotes() + cancel_survivors_while_halted(runner, int(time.time() * 1000))


def _build_execution_core_for_cli(
    *,
    data_root: Path,
    dry_run: bool,
    execute_paper: bool,
    execute_testnet: bool,
    registry: InstrumentRegistry,
    factor_store: FactorStore,
    record_shadow_ledger: bool = False,
) -> ExecutionCore | None:
    if dry_run:
        if not record_shadow_ledger:
            return None
        ledger = OrderLedger(default_order_ledger_path(data_root), auto_checkpoint=False)
        shadow_adapter = PaperL2QueueAdapter(
            initial_equity_usd=100_000.0,
            ledger=ledger,
            strategy_id="low_latency_runner_shadow",
        )
        return ExecutionCore(
            adapter=shadow_adapter,
            registry=registry,
            factor_store=factor_store,
            ledger=ledger,
            strategy_id="low_latency_runner_shadow",
            namespace="ll_shadow",
        )

    if execute_paper and execute_testnet:
        typer.echo("Cannot specify both --execute-paper and --execute-testnet.", err=True)
        raise typer.Exit(2)

    if execute_paper:
        ledger = OrderLedger(default_order_ledger_path(data_root), auto_checkpoint=False) if record_shadow_ledger else None
        paper_adapter = PaperL2QueueAdapter(
            initial_equity_usd=100_000.0,
            ledger=ledger,
            strategy_id="low_latency_runner_paper",
        )
        return ExecutionCore(
            adapter=paper_adapter,
            registry=registry,
            factor_store=factor_store,
            ledger=ledger,
            strategy_id="low_latency_runner_paper",
            namespace="ll_paper",
        )

    if execute_testnet:
        if not testnet_execution_enabled():
            typer.echo(
                "Refusing --no-dry-run --execute-testnet: set HL_ENABLE_TESTNET_EXECUTION=true "
                "(execution stays hard-pinned to https://api.hyperliquid-testnet.xyz).",
                err=True,
            )
            raise typer.Exit(2)
        priv_key = os.environ.get("HL_TESTNET_PRIVATE_KEY", "").strip()
        acct_addr = os.environ.get("HL_TESTNET_ACCOUNT_ADDRESS", "").strip()
        if not priv_key or not acct_addr:
            typer.echo(
                "Refusing --no-dry-run --execute-testnet: missing HL_TESTNET_PRIVATE_KEY or HL_TESTNET_ACCOUNT_ADDRESS.",
                err=True,
            )
            raise typer.Exit(2)
        sdk_adapter = HyperliquidTestnetSDKAdapter(
            private_key=priv_key,
            account_address=acct_addr,
            require_agent_wallet=True,
        )
        # Always: after a restart the ledger is the only proof of which resting orders are ours to cancel.
        ledger = OrderLedger(default_order_ledger_path(data_root), auto_checkpoint=False)
        venue_adapter = TestnetExecutorVenueAdapter(
            sdk_adapter,
            ledger=ledger,
            strategy_id="low_latency_runner_testnet",
        )
        return ExecutionCore(
            adapter=venue_adapter,
            registry=registry,
            factor_store=factor_store,
            ledger=ledger,
            strategy_id="low_latency_runner_testnet",
            namespace="ll_testnet",
        )

    typer.echo(
        "Refusing --no-dry-run without explicit --execute-paper or --execute-testnet "
        "(with HL_ENABLE_TESTNET_EXECUTION=true).",
        err=True,
    )
    raise typer.Exit(2)


def run_low_latency_daemon(
    *,
    data_root: Path,
    coins: str | None,
    max_quote_age_ms: float,
    max_feed_stale_ms: float,
    hip3_growth_only: bool,
    dry_run: bool,
    execute_paper: bool,
    execute_testnet: bool,
    poll_interval_ms: int,
    state_flush_interval_ms: int,
    duration_sec: float,
    once: bool,
    btc_dvol: float | None,
    min_book_spread_bps: float | None,
    record_shadow_ledger: bool | None,
) -> None:
    """Run ``--once`` or the polling loop until SIGTERM/SIGINT or ``duration_sec`` (the CLI ``main()`` body)."""
    eff_record_shadow_ledger = (
        bool(record_shadow_ledger)
        if record_shadow_ledger is not None
        else _env_flag("HL_LL_RECORD_SHADOW_LEDGER", False)
    )
    coin_list = _parse_coins(coins)
    base_yaml_cfg = load_low_latency_config_from_yaml()
    cfg = replace(
        base_yaml_cfg,
        max_quote_age_ms=float(max_quote_age_ms),
        max_feed_stale_ms=float(max_feed_stale_ms),
        hip3_growth_only=bool(hip3_growth_only),
        dry_run=bool(dry_run),
        min_book_spread_bps=(
            max(0.0, float(min_book_spread_bps))
            if min_book_spread_bps is not None
            else base_yaml_cfg.min_book_spread_bps
        ),
    )

    now_ms = int(time.time() * 1000)
    registry, factor_store = _load_registry_and_factors(data_root, now_ms=now_ms)
    execution_core = _build_execution_core_for_cli(
        data_root=data_root,
        dry_run=bool(dry_run),
        execute_paper=bool(execute_paper),
        execute_testnet=bool(execute_testnet),
        registry=registry,
        factor_store=factor_store,
        record_shadow_ledger=eff_record_shadow_ledger,
    )
    shadow_recorder: _ShadowLedgerRecorder | None = (
        _ShadowLedgerRecorder(
            execution_core=execution_core,
            summary_path=_order_ledger_summary_path(data_root),
            shadow_dry_run=bool(dry_run),
            owns_ledger=True,
        )
        if (eff_record_shadow_ledger and execution_core is not None and execution_core.ledger is not None)
        else None
    )

    runner = LowLatencyExecutionRunner(
        config=cfg,
        data_root=data_root,
        execution_core=execution_core,
        registry=registry,
        factor_store=factor_store,
        mm_coins=coin_list,
        btc_dvol=btc_dvol,
    )
    if shadow_recorder is not None and runner.last_boot_reconciliation is not None:
        shadow_recorder.export_summary(now_ms=now_ms)
        if not once:
            shadow_recorder.flushed_once = False

    snapshot_store = SharedMarketSnapshotStore(default_market_snapshot_path(data_root), prefer_hot=True)

    if once:
        try:
            state = run_low_latency_once(
                data_root,
                coins=coin_list,
                config=cfg,
                btc_dvol=btc_dvol,
                runner=runner,
                execution_core=execution_core,
                snapshot_store=snapshot_store,
                record_shadow_ledger=eff_record_shadow_ledger,
                shadow_recorder=shadow_recorder,
            )
            typer.echo(json.dumps(state, indent=2, sort_keys=True))
            return
        finally:
            _leave_no_live_quotes(runner)
            if shadow_recorder is not None:
                shadow_recorder.close()

    stop_event = threading.Event()
    prev_handlers: dict[int, Any] = {}

    def _handle_stop(_signum: int, _frame: Any) -> None:
        stop_event.set()

    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            prev_handlers[sig] = signal.getsignal(sig)
            signal.signal(sig, _handle_stop)
        except (ValueError, OSError):
            pass

    deadline = (time.monotonic() + float(duration_sec)) if float(duration_sec) > 0.0 else None
    sleep_s = max(0.01, float(poll_interval_ms) / 1000.0)
    state_path = _state_path(data_root)
    ticks = 0
    last_state: dict[str, Any] = {}
    prev_flushed_state: dict[str, Any] | None = None
    last_state_flush_mono = time.monotonic()
    last_ledger_flush_mono = last_state_flush_mono
    last_hb_mono = last_state_flush_mono
    daemon_logging = deadline is None
    if daemon_logging:
        print(
            f"[low-latency-runner] starting (data_root={data_root}, dry_run={cfg.dry_run}, "
            f"record_shadow_ledger={eff_record_shadow_ledger}, "
            f"max_quote_age_ms={cfg.max_quote_age_ms}, poll_ms={poll_interval_ms}, "
            f"state_flush_ms={state_flush_interval_ms})",
            file=sys.stderr,
            flush=True,
        )

    try:
        while not stop_event.is_set():
            last_state = run_low_latency_once(
                data_root,
                coins=coin_list,
                config=cfg,
                btc_dvol=btc_dvol,
                runner=runner,
                execution_core=execution_core,
                snapshot_store=snapshot_store,
                write_state=False,
                record_shadow_ledger=eff_record_shadow_ledger,
                shadow_recorder=shadow_recorder,
            )
            now_mono = time.monotonic()
            if _should_flush_runner_state(
                last_state,
                prev_flushed_state,
                ticks=ticks,
                now_mono=now_mono,
                last_flush_mono=last_state_flush_mono,
                flush_interval_ms=int(state_flush_interval_ms),
            ):
                _atomic_write_json(state_path, last_state)
                prev_flushed_state = last_state
                last_state_flush_mono = now_mono
            if shadow_recorder is not None and shadow_recorder.dirty:
                ledger_flush_ms = (
                    max(shadow_recorder.summary_interval_ms, int(state_flush_interval_ms))
                    if int(state_flush_interval_ms) > 0
                    else 0
                )
                ledger_interval_elapsed = (
                    ledger_flush_ms <= 0
                    or (now_mono - last_ledger_flush_mono) * 1000.0 >= float(ledger_flush_ms)
                )
                if (not shadow_recorder.flushed_once) or ledger_interval_elapsed:
                    shadow_recorder.export_summary(
                        now_ms=int(last_state.get("observed_at_ms") or time.time() * 1000)
                    )
                    last_ledger_flush_mono = now_mono
            ticks += 1
            if daemon_logging and (ticks == 1 or (now_mono - last_hb_mono) >= 60.0):
                last_hb_mono = now_mono
                print(
                    f"[low-latency-runner] heartbeat ticks={ticks} status={last_state.get('status')} "
                    f"seq={last_state.get('seq')} active_quotes={last_state.get('active_quotes_count')} "
                    f"cycle_us={last_state.get('cycle_latency_us')} halted={last_state.get('halted')}",
                    file=sys.stderr,
                    flush=True,
                )
            if deadline is not None and time.monotonic() >= deadline:
                break
            wait_s = sleep_s if deadline is None else min(sleep_s, max(0.0, deadline - time.monotonic()))
            if wait_s > 0.0:
                stop_event.wait(wait_s)
    finally:
        cancelled = _leave_no_live_quotes(runner) if execute_testnet else runner.cancel_all_active_quotes()
        if shadow_recorder is not None:
            try:
                shadow_recorder.cancel_all_resting()
                if shadow_recorder.dirty or not shadow_recorder.flushed_once:
                    shadow_recorder.export_summary(
                        now_ms=int(last_state.get("observed_at_ms") or time.time() * 1000)
                    )
            except Exception:
                pass
            finally:
                shadow_recorder.close()
        if last_state and (cancelled > 0 or last_state is not prev_flushed_state):
            final_state = dict(last_state)
            if cancelled > 0:
                final_state["stale_quotes_cancelled"] = (
                    int(final_state.get("stale_quotes_cancelled", 0)) + int(cancelled)
                )
                final_state["active_quotes_count"] = 0
                final_state["active_coins"] = []
            try:
                _atomic_write_json(state_path, final_state)
            except Exception:
                pass
        for sig, handler in prev_handlers.items():
            try:
                signal.signal(sig, handler)
            except (ValueError, OSError):
                pass

    summary = dict(last_state)
    summary["ticks_executed"] = ticks
    typer.echo(json.dumps(summary, indent=2, sort_keys=True))
