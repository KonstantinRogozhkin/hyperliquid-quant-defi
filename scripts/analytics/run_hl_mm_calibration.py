#!/usr/bin/env python3
"""Record real Hyperliquid WebSocket L2 + trades, calibrate Avellaneda–Stoikov (kappa, A, sigma),
and run a (gamma, kappa) parameter sweep on the captured tick stream.

Read-only public market data (default: Mainnet WS for deep liquidity calibration); zero orders sent.
"""

from __future__ import annotations

from pathlib import Path
import sys

import httpx  # noqa: F401 - re-exported: tests swap ``<cli>.httpx.Client``
import typer

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

# The calibration logic lives in ``hl_quant.apps.mm_calibration``; this script is its CLI. Module aliases and
# helpers are re-exported so callers and tests that reach them through the script keep working.
from hl_quant import hl_lob_tkan as tkan  # noqa: E402, F401
from hl_quant import hl_microstructure as ms  # noqa: E402, F401
from hl_quant import hl_mm_avellaneda_stoikov as mm  # noqa: E402, F401
from hl_quant import hl_testnet_executor as ex  # noqa: E402, F401
from hl_quant.apps.mm_calibration.capture import (  # noqa: E402, F401
    load_active_paper_mm_coins,
    load_fresh_bus_books,
    prefilter_candidates_by_live_bbo,
    record_from_bus_snapshots,
    resolve_calibration_coins,
)
from hl_quant.apps.mm_calibration.fitting import (  # noqa: E402, F401
    _KNOWN_SZ_DECIMALS,
    _atomic_write_text,
    _backfill_legacy_calibration_toxicity,
    _effective_cal_min_book_spread_bps,
    _fit_coin_tkan_model,
    _infer_sz_decimals,
    _safe_float,
    _safe_int,
)
from hl_quant.apps.mm_calibration.run import (  # noqa: E402
    run_mm_calibration,
)

app = typer.Typer(add_completion=False, help=__doc__)


@app.command()
def main(
    coins: str = typer.Option(
        "AUTO",
        "--coins",
        envvar="HL_MM_CALIBRATION_COINS",
        help="Comma-separated coins to record & calibrate (or 'AUTO' for active HIP-3 Growth Mode discovery + paper queue sync)",
    ),
    duration_sec: float = typer.Option(60.0, help="Seconds of live WebSocket L2 + trades to capture"),
    ws_network: str = typer.Option("mainnet", help="Public read-only WS source: 'mainnet' (deeper flow) or 'testnet'"),
    horizon_sec: float = typer.Option(30.0, help="Avellaneda–Stoikov inventory horizon tau (seconds)"),
    window_sec: float = typer.Option(5.0, help="Poisson hazard window length (seconds) for kappa fit"),
    adverse_horizon_sec: float | None = typer.Option(
        None,
        "--adverse-horizon-sec",
        help="Adverse-selection markout horizon in seconds (defaults to horizon_sec, i.e. 30s)",
    ),
    capture_dir: Path = typer.Option(ROOT / "data/paper/hl_mm_calibration", help="Directory for raw ticks & calibration outputs"),
    reuse_existing: bool = typer.Option(False, help="Skip WS recording and calibrate from existing parquet files in capture_dir"),
    report_path: Path | None = typer.Option(None, help="Optional markdown report path (e.g. docs/reports/YYYY-MM-DD/...)"),
    hip3_growth_mode: bool = typer.Option(
        True,
        "--hip3-growth-mode/--no-hip3-growth-mode",
        envvar="HL_MM_HIP3_GROWTH_MODE",
        help="Use HIP-3 Growth Mode 0.30 bps maker fee tier on HIP-3 markets instead of Tier-0 1.5 bps",
    ),
    sync_paper_universe: bool = typer.Option(
        True,
        "--sync-paper-universe/--no-sync-paper-universe",
        envvar="HL_MM_CALIBRATION_SYNC_PAPER_UNIVERSE",
        help="Sync calibration coins with active HIP-3 Growth Mode coins in hl_mm_paper_queue/summary.json and skip dropped majors",
    ),
    min_book_spread_bps: float = typer.Option(
        2.5,
        "--min-book-spread-bps",
        envvar="HL_MM_MIN_BOOK_SPREAD_BPS",
        help="Minimum median book spread (bps) passed to MM coin discovery so calibration matches paper queue",
    ),
    min_bbo_bps: float = typer.Option(
        1.4,
        "--min-bbo-bps",
        envvar="HL_MM_CALIBRATION_MIN_BBO_BPS",
        help="Pre-filter calibration candidates requiring live BBO spread >= this threshold (bps) before WS recording",
    ),
    reuse_bus_snapshots: bool = typer.Option(
        True,
        "--reuse-bus-snapshots/--no-reuse-bus-snapshots",
        envvar="HL_MM_CALIBRATION_REUSE_BUS_SNAPSHOTS",
        help="Reuse fresh hl_market_data_bus/snapshot.json order books for BBO pre-filtering and capture when available",
    ),
) -> None:
    run_mm_calibration(**locals())


if __name__ == "__main__":
    app()
