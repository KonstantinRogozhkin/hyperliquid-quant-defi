#!/usr/bin/env python3
"""Run one read-only passive Avellaneda-Stoikov MM paper queue tick."""

from __future__ import annotations

from pathlib import Path
import sys
import time  # noqa: F401 - re-exported: tests reach ``<cli>.time``

import httpx  # noqa: F401 - re-exported: tests swap ``<cli>.httpx.Client``
import typer

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

# The tick logic lives in ``hl_quant.apps.mm_paper``; this script is its CLI. Module aliases and helpers are
# re-exported so callers and tests that reach them through the script keep working.
from hl_quant import hl_lob_tkan as tkan  # noqa: E402, F401
from hl_quant import hl_mm_avellaneda_stoikov as mm  # noqa: E402, F401
from hl_quant import hl_onchain_event_alpha as onchain  # noqa: E402, F401
from hl_quant.mm_paper_corrections import apply_mm_paper_corrections  # noqa: E402, F401
from hl_quant.common.io import write_json_atomic  # noqa: E402, F401
from hl_quant.apps.mm_paper.refs import (  # noqa: E402, F401
    BINANCE_BOOK_TICKER_URL,
    BINANCE_VISION_BOOK_TICKER_URL,
    BYBIT_LINEAR_TICKERS_URL,
    CEX_REF_MAX_AGE_SEC,
    CEX_REF_REFRESH_SEC,
    HIP3_REF_MAX_AGE_SEC,
    HIP3_REF_REFRESH_SEC,
    HL_INFO_URL,
    OKX_SWAP_TICKERS_URL,
    POST_WARMUP_REF_BUDGET_SEC,
    _fetch_hip3_markets_safe,
    _merge_and_prune_ref_mids,
    _remaining_timeout,
    fetch_cex_bbo_mids,
    fetch_hip3_lead_reference_mids,
    fetch_mm_funding_apr_by_coin,
    resolve_relevant_hip3_dexes,
)
from hl_quant.apps.mm_paper.tick import (  # noqa: E402
    run_mm_paper_tick,
)
from hl_quant.apps.mm_paper.universe import (  # noqa: E402, F401
    _maybe_bootstrap_missing_or_stale_calibrations,
    _prioritize_calibrated_coins,
    load_liq_cascade_biases,
)
from hl_quant.apps.mm_paper.warmup import (  # noqa: E402, F401
    warm_up_tkan_micro_burst,
)

app = typer.Typer(add_completion=False, help=__doc__)


@app.command()
def main(
    data_root: Path = typer.Option(ROOT / "data/paper", help="Paper artifacts root directory"),
    out_subdir: str = typer.Option("hl_mm_paper_queue", help="Output subdirectory under data_root"),
    coins: str = typer.Option(
        "AUTO",
        "--coins",
        envvar="HL_MM_COINS",
        help="Comma-separated Hyperliquid coins (or 'AUTO' for HIP-3 Growth Mode + mid-liq alt discovery)",
    ),
    hip3_growth_mode: bool = typer.Option(
        True,
        "--hip3-growth-mode/--no-hip3-growth-mode",
        envvar="HL_MM_HIP3_GROWTH_MODE",
        help="Enable HIP-3 Growth Mode 0.30 bps maker fee tier for HIP-3 markets (native HyperCore perps use Tier-0 1.5 bps)",
    ),
    maker_fee_bps: float = typer.Option(
        1.5,
        "--maker-fee-bps",
        envvar="HL_MM_MAKER_FEE_BPS",
        help="Standard HyperCore maker fee tier in bps (set <= 0.0 for zero/rebate VIP tiers to allow standard perps)",
    ),
    hip3_growth_only: bool | None = typer.Option(
        None,
        "--hip3-growth-only/--allow-standard-hypercore",
        envvar="HL_MM_HIP3_GROWTH_ONLY",
        help="Restrict quoting strictly to HIP-3 Growth Mode (0.30 bps) unless standard maker_fee_bps <= 0.0",
    ),
    min_book_spread_bps: float = typer.Option(
        2.5,
        "--min-book-spread-bps",
        envvar="HL_MM_MIN_BOOK_SPREAD_BPS",
        help="Minimum L2 book spread in bps to quote (0 disables)",
    ),
    exclude_compressed_majors: bool | None = typer.Option(
        None,
        "--exclude-compressed-majors/--allow-compressed-majors",
        envvar="HL_MM_EXCLUDE_COMPRESSED_MAJORS",
        help="Exclude compressed-spread majors (BTC/ETH/SOL/HYPE); defaults to True when --coins=AUTO, False when explicit --coins passed",
    ),
    max_calibration_age_hours: float = typer.Option(
        3.0,
        "--max-calibration-age-hours",
        envvar="HL_MM_MAX_CALIBRATION_AGE_HOURS",
        help="Maximum calibration.json age in hours before marking calibration_stale",
    ),
    require_fresh_calibration: bool = typer.Option(
        True,
        "--require-fresh-calibration/--allow-uncalibrated",
        envvar="HL_MM_REQUIRE_FRESH_CALIBRATION",
        help="Hard-gate quoting whenever calibration_age_min is None, stale, or calibration_ok is False",
    ),
    max_quoting_half_spread_book_mult: float = typer.Option(
        6.0,
        "--max-quoting-half-spread-book-mult",
        envvar="HL_MM_MAX_QUOTING_HALF_SPREAD_BOOK_MULT",
        help="Scale wide_spread_adverse_pause cap to mult * rolling_median_half_spread_bps for wider HIP-3 books",
    ),
    max_quoting_half_spread_hard_cap_bps: float = typer.Option(
        20.0,
        "--max-quoting-half-spread-hard-cap-bps",
        envvar="HL_MM_MAX_QUOTING_HALF_SPREAD_HARD_CAP_BPS",
        help="Absolute upper cap (bps) for relative wide_spread_adverse_pause ceiling",
    ),
    refresh_cycles: int = typer.Option(
        4,
        "--refresh-cycles",
        min=1,
        envvar="HL_MM_REFRESH_CYCLES",
        help="Number of sub-second quote-refresh cycles per invocation (default: 4 @ 0.35s)",
    ),
    refresh_interval_sec: float = typer.Option(
        0.35,
        "--refresh-interval-sec",
        min=0.05,
        envvar="HL_MM_REFRESH_INTERVAL_SEC",
        help="Sleep interval in seconds between sub-second quote-refresh cycles (default: 0.35s = 350ms)",
    ),
    persistent_ws: bool = typer.Option(
        False,
        "--persistent-ws/--no-persistent-ws",
        envvar="HL_MM_PERSISTENT_WS",
        help="Run persistent read-only WebSocket sub-second paper MM loop with CrossVenueLeadLagGuard and periodic atomic flushes",
    ),
    ws_duration_sec: float = typer.Option(
        60.0,
        "--ws-duration-sec",
        min=0.0,
        envvar="HL_MM_WS_DURATION_SEC",
        help="Duration in seconds for --persistent-ws mode (0 = run continuously until terminated)",
    ),
    quote_refresh_ms: float = typer.Option(
        350.0,
        "--quote-refresh-ms",
        min=50.0,
        max=500.0,
        envvar="HL_MM_QUOTE_REFRESH_MS",
        help="Target sub-second quote refresh cadence in milliseconds (50..500 ms)",
    ),
    state_flush_sec: float = typer.Option(
        5.0,
        "--state-flush-sec",
        min=0.5,
        envvar="HL_MM_STATE_FLUSH_SEC",
        help="Atomic state flush interval in seconds for --persistent-ws mode",
    ),
    adverse_pause_cooldown_min: float = typer.Option(
        60.0,
        "--adverse-pause-cooldown-min",
        min=0.0,
        envvar="HL_MM_ADVERSE_PAUSE_COOLDOWN_MIN",
        help="Auto-recovery cooldown (minutes) after adverse_markout_pause before probing at 0.5x size with wider spread",
    ),
    us_open_toxicity_mult: float | None = typer.Option(
        None,
        "--us-open-toxicity-mult",
        min=1.0,
        envvar="HL_MM_US_OPEN_TOXICITY_MULT",
        help="Spread toxicity multiplier during weekday US equity open (13:30-14:30 UTC) for HIP-3 markets (default: 1.8 in MM v3.1)",
    ),
    mm_v31_hip3_growth: bool = typer.Option(
        True,
        "--mm-v31-hip3-growth/--no-mm-v31-hip3-growth",
        envvar="HL_MM_V31_HIP3_GROWTH",
        help="Use ASParams.mm_v31_hip3_growth() preset (5s horizon, gamma=0.08, 1.8x vol/US-open throttle, book half-spread >= calibrated floor)",
    ),
    pause_on_us_open_equities: bool = typer.Option(
        True,
        "--pause-on-us-open-equities/--no-pause-on-us-open-equities",
        help="Pause US equity HIP-3 tickers during 09:30-10:30 America/New_York cash open adverse-selection window",
    ),
    pause_on_weekend_equities: bool = typer.Option(
        False,
        "--pause-on-weekend-equities/--no-pause-on-weekend-equities",
        envvar="HL_MM_PAUSE_WEEKEND_EQUITIES",
        help="Pause non-crypto HIP-3 TradFi tickers during Saturday/Sunday NY weekend illiquidity window",
    ),
    require_book_half_spread_ge_calibrated: bool = typer.Option(
        True,
        "--require-book-half-spread-ge-calibrated/--no-require-book-half-spread-ge-calibrated",
        envvar="HL_MM_REQUIRE_BOOK_HALF_GE_CAL",
        help="Halt when rolling median book half-spread is narrower than calibrated min half-spread (disable on HIP-3 Growth Mode to quote passive fee-viable floors without starving fills)",
    ),
    enable_btc_dvol_guard: bool = typer.Option(
        True,
        "--enable-btc-dvol-guard/--no-enable-btc-dvol-guard",
        envvar="HL_MM_ENABLE_BTC_DVOL_GUARD",
        help="Apply fail-open Deribit BTC DVOL regime guard (MM-only: widen 2x & 0.25x inv cap above 60, halt above 75)",
    ),
    asset_vol_warn_sigma_1s_bps: float = typer.Option(
        0.0,
        "--asset-vol-warn-sigma-1s-bps",
        min=0.0,
        envvar="HL_MM_ASSET_VOL_WARN_SIGMA_1S_BPS",
        help="Non-crypto HIP-3 1s vol warn threshold (bps) -> 2.0x spread + 0.25x inv cap (0 = disabled)",
    ),
    asset_vol_halt_sigma_1s_bps: float = typer.Option(
        0.0,
        "--asset-vol-halt-sigma-1s-bps",
        min=0.0,
        envvar="HL_MM_ASSET_VOL_HALT_SIGMA_1S_BPS",
        help="Non-crypto HIP-3 1s vol halt threshold (bps) -> asset_vol_halt (0 = disabled)",
    ),
    asia_toxicity_mult: float = typer.Option(
        1.0,
        "--asia-toxicity-mult",
        min=1.0,
        envvar="HL_MM_ASIA_TOXICITY_MULT",
        help="Spread toxicity multiplier during Asia session (00:00-08:00 UTC)",
    ),
    weekend_spread_mult: float = typer.Option(
        1.0,
        "--weekend-spread-mult",
        min=1.0,
        envvar="HL_MM_WEEKEND_SPREAD_MULT",
        help="Spread multiplier during weekend session",
    ),
    max_quote_age_sec: float = typer.Option(
        0.0,
        "--max-quote-age-sec",
        min=0.0,
        envvar="HL_MM_MAX_QUOTE_AGE_SEC",
        help="Maximum quote age ceiling in seconds (clamped <= 2.0s when > 0)",
    ),
    bootstrap_missing_calibration: bool | None = typer.Option(
        None,
        "--bootstrap-missing-calibration/--no-bootstrap-missing-calibration",
        envvar="HL_MM_BOOTSTRAP_MISSING_CALIBRATION",
        help="Run on-demand bootstrap WS calibration when an active_universe coin is missing or stale in calibration.json",
    ),
    gamma: float | None = typer.Option(
        None,
        "--gamma",
        min=0.001,
        envvar="HL_MM_GAMMA",
        help="Optional Avellaneda-Stoikov inventory risk-aversion override (default: preset gamma)",
    ),
    fast_scratch_age_sec: float | None = typer.Option(
        None,
        "--fast-scratch-age-sec",
        min=1.0,
        envvar="HL_MM_FAST_SCRATCH_AGE_SEC",
        help="Optional inventory age threshold (sec) before fast-scratch unloading skew engages",
    ),
) -> None:
    run_mm_paper_tick(**locals())


if __name__ == "__main__":
    app()
