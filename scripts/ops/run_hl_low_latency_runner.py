#!/usr/bin/env python3
"""Run the event-driven LowLatencyExecutionRunner against SharedMarketSnapshotStore (ADR-002).

Strictly fail-closed by default (``--dry-run``): refuses ``--no-dry-run`` unless
``--execute-paper`` or explicit Testnet opt-in (``--execute-testnet`` with
``HL_ENABLE_TESTNET_EXECUTION=true`` and hard-pinned ``TESTNET_API_URL``) is provided.
Persists atomic runner telemetry to ``<data-root>/hl_low_latency_runner/state.json``.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import replace
import json
import math
import os
from pathlib import Path
import signal
import sys
import threading
import time
from typing import Any

import typer

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from hl_quant.common.config_loader import load_strategy_config  # noqa: E402
from hl_quant.execution_core import (  # noqa: E402
    ExecutionCore,
    PaperL2QueueAdapter,
    TestnetExecutorVenueAdapter,
)
from hl_quant.hl_testnet_executor import (  # noqa: E402
    AssetSpec,
    HyperliquidTestnetSDKAdapter,
    PlannedOrder,
    extract_hl_order_statuses,
    safe_int,
)
from hl_quant.instrument_registry import FactorStore, InstrumentRegistry  # noqa: E402
from hl_quant.low_latency_runner import (  # noqa: E402
    LowLatencyExecutionRunner,
    LowLatencyRunnerConfig,
)
from hl_quant.market_data_bus import (  # noqa: E402
    MarketDataSnapshot,
    SharedMarketSnapshotStore,
    default_market_snapshot_path,
)
from hl_quant.order_ledger import (  # noqa: E402
    OrderEventType,
    OrderLedger,
    default_order_ledger_path,
)

app = typer.Typer(add_completion=False, help=__doc__)


def _env_flag(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _parse_coins(raw: str | None) -> list[str] | None:
    if raw is None:
        return None
    coins = [c.strip() for c in raw.split(",") if c.strip()]
    return coins if coins else None


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.{os.getpid()}.{threading.get_ident()}.{time.time_ns()}.tmp")
    try:
        tmp.write_text(
            json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        tmp.replace(target)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
    return target


def _load_registry_and_factors(data_root: Path, *, now_ms: int) -> tuple[InstrumentRegistry, FactorStore]:
    reg_path = Path(data_root) / "hl_instrument_registry" / "registry.json"
    try:
        registry = InstrumentRegistry.load_json(reg_path)
    except Exception:
        registry = InstrumentRegistry()

    factor_store = FactorStore()
    cal_path = Path(data_root) / "hl_mm_calibration" / "calibration.json"
    if cal_path.is_file():
        try:
            cal_doc = json.loads(cal_path.read_text(encoding="utf-8"))
            if isinstance(cal_doc, Mapping):
                factor_store.ingest_mm_calibration(cal_doc, now_ms=now_ms)
        except Exception:
            pass
    return registry, factor_store


def _sync_paper_adapter_from_snapshot(
    adapter: PaperL2QueueAdapter,
    snap: MarketDataSnapshot,
    registry: InstrumentRegistry,
) -> None:
    books = {}
    for coin, bk in snap.books_by_coin.items():
        books[coin] = bk.to_l2_top_book()
        if coin not in adapter.meta:
            spec = registry.resolve(coin)
            adapter.meta[coin] = AssetSpec(
                coin=coin,
                sz_decimals=int(spec.sz_decimals),
                max_leverage=int(spec.max_leverage),
                only_isolated=bool(spec.only_isolated),
                growth_mode=bool(spec.growth_mode),
            )
    if books:
        adapter.update_books(books)


def _state_path(data_root: Path) -> Path:
    return Path(data_root) / "hl_low_latency_runner" / "state.json"


def _order_ledger_summary_path(data_root: Path) -> Path:
    return default_order_ledger_path(data_root).parent / "summary.json"


def _percentile_sorted(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = max(0.0, min(1.0, float(pct))) * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = min(len(sorted_vals) - 1, lo + 1)
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def _extract_resting_oid(envelope: Mapping[str, Any]) -> int | None:
    statuses, err = extract_hl_order_statuses(envelope.get("response"))
    if err is not None:
        return None
    for st in statuses:
        if isinstance(st, dict) and isinstance(st.get("resting"), dict):
            return safe_int(st["resting"].get("oid"))
    return None


class _ShadowLedgerRecorder:
    """Records offline shadow/paper quote lifecycle events & SLO telemetry into ``OrderLedger``.

    In ``dry_run=True`` mode, mirrors refreshed/cancelled quotes into an offline
    :class:`PaperL2QueueAdapter` wired to :class:`OrderLedger` (zero network/exchange calls)
    so ``hl_order_ledger/summary.json`` emits live ``total_events``, ``signal_to_ack_ms``,
    and ``alo_reject_cancel_ratio`` SLO telemetry.
    """

    def __init__(
        self,
        *,
        execution_core: ExecutionCore,
        summary_path: Path,
        shadow_dry_run: bool,
        owns_ledger: bool = False,
        max_latency_samples: int = 256,
    ) -> None:
        self.execution_core = execution_core
        self.summary_path = Path(summary_path)
        self.shadow_dry_run = bool(shadow_dry_run)
        self._owns_ledger = bool(owns_ledger)
        self.resting_by_coin: dict[str, list[tuple[int, str]]] = {}
        self.latencies_ms: deque[float] = deque(maxlen=max(16, int(max_latency_samples)))
        self.dirty: bool = False
        self.flushed_once: bool = False

    def _cancel_coins(self, coins: Sequence[str]) -> int:
        adapter = self.execution_core.adapter
        if not isinstance(adapter, PaperL2QueueAdapter):
            return 0
        payload: list[dict[str, Any]] = []
        for coin in coins:
            resting = self.resting_by_coin.pop(coin, None)
            if resting:
                for oid, cloid in resting:
                    payload.append({"coin": coin, "oid": oid, "cloid": cloid})
        if not payload:
            return 0
        adapter.cancel_all_open_orders(payload, fast=True)
        self.dirty = True
        return len(payload)

    def cancel_all_resting(self) -> int:
        if not self.shadow_dry_run or not self.resting_by_coin:
            return 0
        return self._cancel_coins(sorted(self.resting_by_coin.keys()))

    def record_tick(
        self,
        *,
        runner: LowLatencyExecutionRunner,
        report: Any,
        prev_quotes: Mapping[str, Mapping[str, Any]],
        t0_ns: int,
        ts_ms: int,
    ) -> None:
        if self.shadow_dry_run and isinstance(self.execution_core.adapter, PaperL2QueueAdapter):
            if report.halted:
                self.cancel_all_resting()
                return
            if report.mm_quotes_refreshed <= 0 and report.stale_quotes_cancelled <= 0:
                return

            curr_quotes = runner.active_quotes
            coins_to_cancel: list[str] = []
            for coin in sorted(self.resting_by_coin.keys()):
                curr = curr_quotes.get(coin)
                prev = prev_quotes.get(coin)
                if curr is None:
                    coins_to_cancel.append(coin)
                elif prev is None or int(curr.get("quoted_ts_ms", 0)) != int(prev.get("quoted_ts_ms", 0)):
                    coins_to_cancel.append(coin)
            if coins_to_cancel:
                self._cancel_coins(coins_to_cancel)

            for coin in sorted(curr_quotes.keys()):
                curr = curr_quotes[coin]
                prev = prev_quotes.get(coin)
                refreshed = (
                    prev is None
                    or int(curr.get("quoted_ts_ms", 0)) != int(prev.get("quoted_ts_ms", 0))
                )
                if not refreshed:
                    continue
                decision = runner.last_decisions.get(coin)
                planned: list[PlannedOrder] = []
                bid_px = decision.bid_px if decision is not None else curr.get("bid_px")
                bid_sz = float(decision.bid_sz if decision is not None else (curr.get("bid_sz") or 0.0))
                bid_ro = bool(decision.bid_reduce_only) if decision is not None else False
                if bid_px is not None and bid_sz > 0.0:
                    planned.append(
                        PlannedOrder(
                            coin=coin,
                            side="buy",
                            sz=bid_sz,
                            limit_px=float(bid_px),
                            notional_usd=round(float(bid_px) * bid_sz, 2),
                            tif="Alo",
                            reduce_only=bid_ro,
                            child_index=0,
                        )
                    )
                ask_px = decision.ask_px if decision is not None else curr.get("ask_px")
                ask_sz = float(decision.ask_sz if decision is not None else (curr.get("ask_sz") or 0.0))
                ask_ro = bool(decision.ask_reduce_only) if decision is not None else False
                if ask_px is not None and ask_sz > 0.0:
                    planned.append(
                        PlannedOrder(
                            coin=coin,
                            side="sell",
                            sz=ask_sz,
                            limit_px=float(ask_px),
                            notional_usd=round(float(ask_px) * ask_sz, 2),
                            tif="Alo",
                            reduce_only=ask_ro,
                            child_index=len(planned),
                        )
                    )
                if not planned:
                    continue
                stamped = self.execution_core.attach_deterministic_cloids(
                    planned,
                    cycle_id=f"ll_shadow_{report.seq}_{ts_ms}",
                )
                envelopes = self.execution_core.adapter.place_bulk_alo_orders(stamped)
                resting: list[tuple[int, str]] = []
                for order, env in zip(stamped, envelopes, strict=False):
                    oid = _extract_resting_oid(env)
                    if oid is not None:
                        resting.append((oid, str(order.cloid or "")))
                if resting:
                    self.resting_by_coin[coin] = resting
                ack_ms = max(0.0, (time.perf_counter_ns() - t0_ns) / 1_000_000.0)
                if math.isfinite(ack_ms):
                    self.latencies_ms.append(round(ack_ms, 3))
                self.dirty = True
            return

        if (
            int(report.mm_quotes_refreshed) > 0
            or int(report.stale_quotes_cancelled) > 0
            or int(report.orders_submitted) > 0
        ):
            ack_ms = max(0.0, (time.perf_counter_ns() - t0_ns) / 1_000_000.0)
            if math.isfinite(ack_ms):
                self.latencies_ms.append(round(ack_ms, 3))
            self.dirty = True

    def export_summary(self, *, now_ms: int) -> dict[str, Any]:
        ledger = self.execution_core.ledger
        if ledger is None:
            return {}
        conn = ledger._require_conn()
        counts_rows = conn.execute(
            "SELECT event_type, COUNT(*) AS cnt FROM order_events GROUP BY event_type"
        ).fetchall()
        counts_by_type: dict[str, int] = {
            str(r["event_type"]): int(r["cnt"]) for r in counts_rows
        }
        total_events = sum(counts_by_type.values())
        open_orders_list = [rec.to_dict() for rec in ledger.get_open_orders()]
        net_positions = {c: round(q, 10) for c, q in ledger.get_net_positions().items()}

        last_row = conn.execute(
            "SELECT run_id, ts_ms, ok, breaches_json, summary_json FROM reconciliation_runs ORDER BY run_id DESC LIMIT 1"
        ).fetchone()
        last_recon: dict[str, Any] | None = None
        if last_row is not None:
            last_recon = {
                "run_id": int(last_row["run_id"]),
                "ts_ms": int(last_row["ts_ms"]),
                "ok": bool(last_row["ok"]),
                "breaches": json.loads(str(last_row["breaches_json"])),
                "summary": json.loads(str(last_row["summary_json"])),
            }

        alo_submitted = counts_by_type.get(OrderEventType.ORDER_SUBMITTED.value, 0)
        alo_rejected = counts_by_type.get(OrderEventType.ORDER_REJECTED.value, 0)
        alo_cancelled = counts_by_type.get(OrderEventType.ORDER_CANCELLED.value, 0)
        filled_count = (
            counts_by_type.get(OrderEventType.ORDER_FILLED.value, 0)
            + counts_by_type.get(OrderEventType.ORDER_PARTIAL_FILL.value, 0)
        )
        bad_count = alo_rejected + alo_cancelled
        denom = max(alo_submitted, filled_count + bad_count, bad_count)
        alo_reject_cancel_ratio = round(min(1.0, bad_count / denom), 6) if denom > 0 else 0.0

        lat_list = [round(v, 3) for v in self.latencies_ms if math.isfinite(v) and v >= 0.0]
        if lat_list:
            sorted_lats = sorted(lat_list)
            signal_to_ack_ms = {
                "p50": round(_percentile_sorted(sorted_lats, 0.50), 3),
                "p95": round(_percentile_sorted(sorted_lats, 0.95), 3),
                "latest": round(lat_list[-1], 3),
            }
        else:
            signal_to_ack_ms = {"p50": 0.0, "p95": 0.0, "latest": 0.0}

        summary: dict[str, Any] = {
            "observed_at_ms": int(now_ms),
            "total_events": int(total_events),
            "open_orders_count": len(open_orders_list),
            "open_orders": open_orders_list,
            "net_positions": net_positions,
            "last_reconciliation": last_recon,
            "alo_submitted_count": int(alo_submitted),
            "alo_rejected_count": int(alo_rejected),
            "alo_cancelled_count": int(alo_cancelled),
            "filled_count": int(filled_count),
            "alo_reject_cancel_ratio": float(alo_reject_cancel_ratio),
            "signal_to_ack_latencies_ms": lat_list,
            "signal_to_ack_ms": signal_to_ack_ms,
            "shadow_mode": bool(self.shadow_dry_run),
        }
        _atomic_write_json(self.summary_path, summary)
        self.dirty = False
        self.flushed_once = True
        return summary

    def close(self) -> None:
        if self._owns_ledger and self.execution_core.ledger is not None:
            self.execution_core.ledger.close()


def load_low_latency_config_from_yaml(
    config_root: Path | None = None,
) -> LowLatencyRunnerConfig:
    """Build :class:`LowLatencyRunnerConfig` defaults from ``config/strategies/mm_hip3.yaml``.

    Always keeps ``dry_run=True`` fail-closed regardless of YAML content.
    """
    mm_cfg = load_strategy_config("mm_hip3", config_root=config_root)
    d = LowLatencyRunnerConfig()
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

    if snap is None:
        cancelled = runner.cancel_all_active_quotes() if runner is not None else 0
        if shadow_recorder is not None and cancelled > 0:
            shadow_recorder.cancel_all_resting()
            if write_state and shadow_recorder.dirty:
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

        prev_quotes = active_runner.active_quotes if active_recorder is not None else {}
        report = active_runner.on_snapshot(snap, now_ms=ts_ms, btc_dvol=btc_dvol)
        if active_recorder is not None:
            active_recorder.record_tick(
                runner=active_runner,
                report=report,
                prev_quotes=prev_quotes,
                t0_ns=t0_ns,
                ts_ms=int(report.ts_ms),
            )
            if write_state and (active_recorder.dirty or not active_recorder.flushed_once):
                active_recorder.export_summary(now_ms=int(report.ts_ms))

        active_coins = sorted(active_runner.active_quotes.keys())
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
            "dry_run": bool(eff_config.dry_run),
        }
        if write_state:
            _atomic_write_json(_state_path(root), payload)
        return payload
    finally:
        if temp_recorder is not None:
            temp_recorder.close()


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
        ledger = OrderLedger(default_order_ledger_path(data_root))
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
        ledger = OrderLedger(default_order_ledger_path(data_root)) if record_shadow_ledger else None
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
        if not _env_flag("HL_ENABLE_TESTNET_EXECUTION", False):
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
        ledger = OrderLedger(default_order_ledger_path(data_root)) if record_shadow_ledger else None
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


_DEFAULT_LL_CFG = load_low_latency_config_from_yaml()


@app.command()
def main(
    data_root: Path = typer.Option(
        Path("data/paper"),
        "--data-root",
        help="Paper data root directory (reads hl_market_data_bus/snapshot.json, writes hl_low_latency_runner/state.json)",
    ),
    coins: str | None = typer.Option(
        None,
        "--coins",
        help="Optional comma-separated list of Hyperliquid coins to quote",
    ),
    max_quote_age_ms: float = typer.Option(
        _DEFAULT_LL_CFG.max_quote_age_ms,
        "--max-quote-age-ms",
        min=10.0,
        help="Maximum resting quote age in milliseconds before forced cancel/refresh",
    ),
    max_feed_stale_ms: float = typer.Option(
        _DEFAULT_LL_CFG.max_feed_stale_ms,
        "--max-feed-stale-ms",
        min=100.0,
        help="Maximum market data snapshot age in milliseconds before fail-closed halt",
    ),
    hip3_growth_only: bool = typer.Option(
        _DEFAULT_LL_CFG.hip3_growth_only,
        "--hip3-growth-only/--no-hip3-growth-only",
        help="Restrict HIP-3 quoting to Growth Mode (0.30 bps maker) markets",
    ),
    dry_run: bool = typer.Option(
        True,
        "--dry-run/--no-dry-run",
        help="Dry-run mode (default: True; --no-dry-run requires --execute-paper or explicit Testnet opt-in)",
    ),
    execute_paper: bool = typer.Option(
        False,
        "--execute-paper",
        help="Explicit opt-in to route --no-dry-run orders into PaperL2QueueAdapter",
    ),
    execute_testnet: bool = typer.Option(
        False,
        "--execute-testnet",
        help="Explicit opt-in to route --no-dry-run orders to Testnet (requires HL_ENABLE_TESTNET_EXECUTION=true)",
    ),
    poll_interval_ms: int = typer.Option(
        250,
        "--poll-interval-ms",
        min=10,
        help="Snapshot polling interval in milliseconds when not running with --once",
    ),
    state_flush_interval_ms: int = typer.Option(
        2000,
        "--state-flush-interval-ms",
        min=0,
        help="Heartbeat interval in milliseconds between unchanged state.json flushes (0 = flush every tick)",
    ),
    duration_sec: float = typer.Option(
        0.0,
        "--duration-sec",
        min=0.0,
        help="Run duration in seconds when not --once (0.0 = run until SIGTERM/SIGINT)",
    ),
    once: bool = typer.Option(
        False,
        "--once",
        help="Run a single snapshot tick and exit immediately",
    ),
    btc_dvol: float | None = typer.Option(
        None,
        "--btc-dvol",
        help="Optional BTC DVOL index level (halts crypto coins above threshold without halting TradFi HIP-3)",
    ),
    record_shadow_ledger: bool | None = typer.Option(
        None,
        "--record-shadow-ledger/--no-record-shadow-ledger",
        help=(
            "Opt-in shadow/paper OrderLedger telemetry recording into hl_order_ledger/order_ledger.sqlite3 "
            "and hl_order_ledger/summary.json (honors HL_LL_RECORD_SHADOW_LEDGER env var; default: False)"
        ),
    ),
) -> None:
    eff_record_shadow_ledger = (
        bool(record_shadow_ledger)
        if record_shadow_ledger is not None
        else _env_flag("HL_LL_RECORD_SHADOW_LEDGER", False)
    )
    coin_list = _parse_coins(coins)
    cfg = replace(
        load_low_latency_config_from_yaml(),
        max_quote_age_ms=float(max_quote_age_ms),
        max_feed_stale_ms=float(max_feed_stale_ms),
        hip3_growth_only=bool(hip3_growth_only),
        dry_run=bool(dry_run),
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
                ledger_interval_elapsed = (
                    int(state_flush_interval_ms) <= 0
                    or (now_mono - last_ledger_flush_mono) * 1000.0 >= float(state_flush_interval_ms)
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
        cancelled = runner.cancel_all_active_quotes()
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


if __name__ == "__main__":
    app()
