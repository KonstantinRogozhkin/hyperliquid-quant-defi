#!/usr/bin/env python3
"""Run the event-driven LowLatencyExecutionRunner against SharedMarketSnapshotStore (ADR-002).

Strictly fail-closed by default (``--dry-run``): refuses ``--no-dry-run`` unless
``--execute-paper`` or explicit Testnet opt-in (``--execute-testnet`` with
``HL_ENABLE_TESTNET_EXECUTION=true`` and hard-pinned ``TESTNET_API_URL``) is provided.
Persists atomic runner telemetry to ``<data-root>/hl_low_latency_runner/state.json``.
"""

from __future__ import annotations

from pathlib import Path
import sys

import typer

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

# The daemon logic lives in ``hl_quant.apps.low_latency_daemon``; this script is its CLI. Helpers are
# re-exported so callers and tests that reach them through the script keep working.
from hl_quant.apps.low_latency_daemon.daemon import (  # noqa: E402, F401
    _build_execution_core_for_cli,
    _should_flush_runner_state,
    load_low_latency_config_from_yaml,
    run_low_latency_daemon,
    run_low_latency_once,
)
from hl_quant.apps.low_latency_daemon.shadow_ledger import (  # noqa: E402, F401
    _BUY_SIDES,
    _SELL_SIDES,
    _UNTRACKED_EVENTS,
    _ShadowLedgerRecorder,
    _apply_row_to_order_state,
    _atomic_write_json,
    _env_flag,
    _env_nonneg_float,
    _extract_resting_oid,
    _load_registry_and_factors,
    _load_universe_subscription_coins,
    _order_ledger_summary_path,
    _order_record_to_state,
    _order_state_to_dict,
    _parse_coins,
    _percentile_sorted,
    _side_sign_local,
    _state_path,
    _sync_paper_adapter_from_snapshot,
)

app = typer.Typer(add_completion=False, help=__doc__)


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
    min_book_spread_bps: float | None = typer.Option(
        None,
        "--min-book-spread-bps",
        min=0.0,
        envvar="HL_MM_MIN_BOOK_SPREAD_BPS",
        help="Minimum L2 book spread in bps to quote (default: 1.2 for HIP-3 Growth Mode)",
    ),
    record_shadow_ledger: bool | None = typer.Option(
        None,
        "--record-shadow-ledger/--no-record-shadow-ledger",
        help=(
            "Opt-in shadow/paper OrderLedger telemetry recording into hl_order_ledger/order_ledger.sqlite3 "
            "and hl_order_ledger/shadow_summary.json (honors HL_LL_RECORD_SHADOW_LEDGER env var; default: False)"
        ),
    ),
) -> None:
    run_low_latency_daemon(**locals())


if __name__ == "__main__":
    app()
