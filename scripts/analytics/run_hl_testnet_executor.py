#!/usr/bin/env python3
"""Hyperliquid Testnet ALO execution runner (dry-run by default, hard-pinned to Testnet).

Reads HL target weights from ``data/paper/hl_metamodel/state.json`` (or ``--targets``),
fetches live Hyperliquid Testnet metadata + L2 top-of-book, runs kill-switch checks,
and plans (or executes on Testnet if ``--execute-testnet`` + Testnet keys are set)
sliced post-only ``ALO`` child orders.
"""

from __future__ import annotations

from pathlib import Path
import sys
import time  # noqa: F401 - re-exported: tests pin the clock through ``<cli>.time.time``

import httpx  # noqa: F401 - re-exported: tests swap ``<cli>.httpx.Client``
import typer

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

# The executor logic lives in ``hl_quant.apps.testnet_executor``; this script is its CLI. Module aliases and
# helpers are re-exported so callers and tests that reach them through the script keep working.
from hl_quant import execution_core as ec  # noqa: E402, F401
from hl_quant import hl_post_trade_attribution as pta  # noqa: E402, F401
from hl_quant import hl_testnet_executor as ex  # noqa: E402, F401
from hl_quant import hl_testnet_risk as risk  # noqa: E402, F401
from hl_quant import paper_tracker as pt  # noqa: E402, F401
from hl_quant.apps.testnet_executor.config import (  # noqa: E402, F401
    _REDACT_BOT_TOKEN_RE,
    _REDACT_EVM40_RE,
    _REDACT_HEX64_RE,
    _apply_target_caps_and_gross,
    _default_paper_root,
    _env_flag,
    _env_float,
    _liquidity_ctx_source,
    _load_h6_stressed_coins,
    _load_stat_arb_targets,
    _load_targets,
    _redact_transfer_error,
)
from hl_quant.apps.testnet_executor.core import (  # noqa: E402, F401
    _PairHoldAwareRegistry,
    _build_mark_prices,
    _build_testnet_instrument_registry,
    _compute_bbo_spread_bps,
    _compute_hold_only_pair_coins,
    _extract_ctx_float,
    _extract_ctx_value,
    _opt_finite_float,
    _prepare_v2_venue_adapter,
    _resolve_boot_recent_fills,
    run_executor_with_v2_core,
)
from hl_quant.apps.testnet_executor.cycle import execute_executor_plan  # noqa: E402
from hl_quant.apps.testnet_executor.plan import build_executor_plan  # noqa: E402
from hl_quant.common.dotenv import load_dotenv as _load_dotenv  # noqa: E402
from hl_quant.risk.testnet_limits import number_or_nan  # noqa: E402

app = typer.Typer(add_completion=False, help=__doc__)


@app.command()
def main(
    state_json: Path | None = typer.Option(None, help="Metamodel paper state.json (defaults under HL_DATA_ROOT/HL_DATA_DIR)"),
    signal_source: str | None = typer.Option(
        None,
        help="Target signal source: 'stat_arb', 'spot_perp', 'xs_funding_shock', 'spot_perp+stat_arb', 'stat_arb+xs_funding_shock', or 'metamodel' (or HL_TESTNET_SIGNAL_SOURCE)",
    ),
    stat_arb_state_json: Path | None = typer.Option(
        None,
        help="Stat-Arb paper state.json (defaults under HL_DATA_ROOT/HL_DATA_DIR)",
    ),
    spot_perp_state_json: Path | None = typer.Option(
        None,
        help="Spot-Perp paper state.json (defaults under HL_DATA_ROOT/HL_DATA_DIR)",
    ),
    xs_funding_shock_state_json: Path | None = typer.Option(
        None,
        help="XS Funding-Shock paper state.json (defaults under HL_DATA_ROOT/HL_DATA_DIR)",
    ),
    xs_funding_vr_state_json: Path | None = typer.Option(
        None,
        help="XS Funding-VR paper state.json (defaults under HL_DATA_ROOT/HL_DATA_DIR)",
    ),
    micro_alpha_state_json: Path | None = typer.Option(
        None,
        help="Micro-Alpha paper state.json (defaults under HL_DATA_ROOT/HL_DATA_DIR)",
    ),
    xs_meta_combiner_state_json: Path | None = typer.Option(
        None,
        help="XS Meta-Combiner state.json (defaults under HL_DATA_ROOT/HL_DATA_DIR)",
    ),
    allow_coins: str | None = typer.Option(
        None,
        help="Optional comma-separated coin allowlist for new entries (default: HL_TESTNET_ALLOW_COINS or liquid stat_arb allowlist 'BTC,ETH,SOL,HYPE,ARB,OP,SUI,AVAX'; '*'/'ALL' opts out to dynamic liquidity whitelist)",
    ),
    blocked_coins: str | None = typer.Option(
        None,
        help="Comma-separated coins blocked from new entries (default: HL_TESTNET_BLOCKED_COINS or DEFAULT_TESTNET_BLOCKED_COINS; 'NONE'/'-' disables)",
    ),
    max_active_coins: int | None = typer.Option(
        None,
        help="Max active non-zero target coins (default: HL_TESTNET_MAX_ACTIVE_COINS, or 10 when equity <= $10,000, else 0=unlimited)",
    ),
    targets: str | None = typer.Option(None, help="Optional override, e.g. BTC=0.10,ETH=-0.10"),
    execute_testnet: bool = typer.Option(False, help="Submit live orders to Hyperliquid TESTNET (requires env keys)"),
    simulated_equity_usd: float = typer.Option(10_000.0, help="Equity used in dry-run when no Testnet account is set"),
    max_child_usd: float | None = typer.Option(None, parser=number_or_nan, help="Max USD per sliced ALO child order, at most 1000 (default: HL_TESTNET_MAX_CHILD_USD or 1000)"),
    allow_only_isolated: bool = typer.Option(False, help="Allow opening exchange onlyIsolated/strictIsolated coins"),
    default_isolated_leverage: int = typer.Option(2, help="Safe leverage cap for isolated-only coins when enabled"),
    default_cross_leverage: int = typer.Option(3, help="Default cross-margin leverage applied before new entries"),
    max_capital_loss_pct: float | None = typer.Option(
        None, parser=number_or_nan, help="Flatten and stay halted once equity is this % below net deposited capital, at most 20 (default: HL_TESTNET_MAX_CAPITAL_LOSS_PCT or 10.0)",
    ),
    max_entry_spread_bps: float | None = typer.Option(
        None, parser=number_or_nan,
        help="Max BBO spread (bps) allowed when opening new exposure (default: HL_TESTNET_MAX_ENTRY_SPREAD_BPS or 10.0; 0 disables)",
    ),
    min_entry_top5_depth_usd: float | None = typer.Option(
        None, parser=number_or_nan,
        help="Min top-5 L2 USD depth per side required for new entries (default: HL_TESTNET_MIN_TOP5_DEPTH_USD or 5000.0)",
    ),
    min_entry_depth_order_mult: float = typer.Option(
        5.0,
        help="Require top-5 L2 depth per side >= N x planned entry order notional",
    ),
    max_entry_oracle_dev_pct: float | None = typer.Option(
        None,
        help="Max book-mid deviation (%) from oracle allowed for new entries (default: HL_TESTNET_MAX_ORACLE_DEV_PCT or 0.15)",
    ),
    max_major_oracle_dev_pct: float | None = typer.Option(
        None, parser=number_or_nan,
        help="Optional looser oracle deviation (%) for liquid majors BTC/ETH/SOL/HYPE (default: HL_TESTNET_MAX_MAJOR_ORACLE_DEV_PCT or 0.0 = use max_entry_oracle_dev_pct)",
    ),
    max_alt_coin_weight: float | None = typer.Option(
        None,
        help="Max single-coin weight for non-major altcoins outside BTC/ETH/SOL/HYPE (default: HL_TESTNET_MAX_ALT_WEIGHT or 0.05)",
    ),
    max_exit_oracle_collar_pct: float | None = typer.Option(
        None,
        help="Passive ALO price collar (%) around oracle on reduce-only closes when margin is healthy (default: HL_TESTNET_MAX_EXIT_COLLAR_PCT or 3.0)",
    ),
    max_abs_funding_apr_pct: float | None = typer.Option(
        None,
        help="Max |funding APR %| allowed for new entries (default: HL_TESTNET_MAX_ABS_FUNDING_APR_PCT or 50.0; 0 disables)",
    ),
    max_abs_premium_bps: float | None = typer.Option(
        None,
        help="Max |mark-oracle premium bps| allowed for new entries (default: HL_TESTNET_MAX_ABS_PREMIUM_BPS or 25.0; 0 disables)",
    ),
    min_entry_day_vol_usd: float | None = typer.Option(
        None,
        help="Min 24h notional volume (USD, Mainnet unless HL_TESTNET_LIQUIDITY_CTX_SOURCE=testnet) required for new entries (default: HL_TESTNET_MIN_ENTRY_DAY_VOL_USD or 50000000.0; 0 disables)",
    ),
    min_entry_oi_usd: float | None = typer.Option(
        None,
        help="Min open interest (USD, Mainnet unless HL_TESTNET_LIQUIDITY_CTX_SOURCE=testnet) required for new entries (default: HL_TESTNET_MIN_ENTRY_OI_USD or 15000000.0; 0 disables)",
    ),
    max_coin_unrealized_loss_pct_equity: float | None = typer.Option(
        None,
        help="Per-coin unrealized loss stop-loss (% of equity; default: HL_TESTNET_MAX_COIN_UNREALIZED_LOSS_PCT_EQUITY or 1.5; 0 disables)",
    ),
    coin_stop_loss_cooldown_hours: float | None = typer.Option(
        None,
        help="Cooldown hours blocking re-entry after a per-coin stop-loss (default: HL_TESTNET_COIN_SL_COOLDOWN_HOURS or 24.0; 0 disables)",
    ),
    max_post_trade_net_delta_pct: float | None = typer.Option(
        None,
        help="Max post-trade net delta (% of perp equity) in EXEC-10 gate (default: HL_TESTNET_MAX_POST_TRADE_NET_DELTA_PCT or 3.0)",
    ),
    neutralize_net: bool = typer.Option(True, help="Re-center HL weights to dollar-neutral for single-venue Testnet"),
    telegram: bool = typer.Option(False, help="Send Rich HTML summary to Telegram"),
    audit_log: Path | None = typer.Option(
        None, help="Append-only execution audit log (default: data/paper/hl_testnet_audit.jsonl in live mode)"
    ),
    hwm_state: Path = typer.Option(
        ROOT / "data/paper/hl_testnet_hwm.json", help="Persisted equity high-water mark for the drawdown kill-switch"
    ),
    mm_audit_log: Path = typer.Option(
        ROOT / "data/paper/hl_mm_testnet/mm_audit.jsonl",
        help="MM order log; its order ids (and their coins) are excluded from executor cancels/closes",
    ),
    mm_coins: str | None = typer.Option(
        None, help="Comma-separated coins owned by the MM on this address (default: env HL_MM_COINS)"
    ),
    onchain_events_json: Path = typer.Option(
        ROOT / "data/paper/hl_onchain_events/latest_snapshot.json",
        help="Onchain events snapshot JSON; H6-stressed coins are blocked from new entries",
    ),
    leg_chase_timeout_s: float = typer.Option(
        20.0,
        help="Seconds to wait for opposing ALO leg in paired trades before IOC chase, unwind, or residual delta catch-up",
    ),
    max_unhedged_leg_usd: float = typer.Option(
        25.0,
        help="Max unhedged paired leg imbalance (USD) before leg-risk guard triggers",
    ),
    max_residual_delta_pct_nav: float | None = typer.Option(
        None,
        help="Max residual portfolio delta (% of NAV) before 90s leg/beta-hedge catch-up triggers (default: HL_TESTNET_MAX_RESIDUAL_DELTA_PCT_NAV or 2.5; 0 disables)",
    ),
    stop_loss_cooldowns_path: Path | None = typer.Option(
        None,
        help="Optional per-coin stop-loss cooldown JSON path (defaults under audit_log/hwm_state dir in live mode)",
    ),
    auto_transfer_spot_usdc: bool | None = typer.Option(
        None,
        "--auto-transfer-spot-usdc/--no-auto-transfer-spot-usdc",
        help="Explicit opt-in Testnet-only Spot USDC -> Perps usdClassTransfer when perps equity < min floor (default: HL_TESTNET_AUTO_TRANSFER_SPOT_USDC=false)",
    ),
    min_perps_equity_usd: float | None = typer.Option(
        None,
        help="Minimum Perps equity USD before flagging spot_to_perp_transfer_needed (default: HL_TESTNET_MIN_PERPS_EQUITY_USD or 50.0)",
    ),
    spot_usdc_buffer_usd: float | None = typer.Option(
        None,
        help="Spot USDC buffer retained on opt-in Testnet Spot->Perps transfer (default: HL_TESTNET_SPOT_USDC_BUFFER_USD or 10.0)",
    ),
    two_leg_sequential: bool | None = typer.Option(
        None,
        "--two-leg-sequential/--no-two-leg-sequential",
        help="Execute paired entries sequentially (less-liquid ALO leg first -> confirm fill -> hedge liquid leg; default: HL_TESTNET_TWO_LEG_SEQUENTIAL or false)",
    ),
    two_leg_first_leg_timeout_s: float = typer.Option(
        12.0,
        help="Seconds to wait for the less-liquid ALO leg to fill before cancelling in two-leg sequential mode",
    ),
    two_leg_second_leg_timeout_s: float = typer.Option(
        0.0,
        help="Seconds to poll the second ALO leg before IOC completion/unwind (0.0 preserves legacy single-poll)",
    ),
    leg_chase_mid_shift_bps: float = typer.Option(
        5.0,
        help="Mid-price shift (bps) on second ALO leg that triggers immediate chase/completion",
    ),
    ioc_chase_slippage_bps: float | None = typer.Option(
        None,
        help="Controlled IOC crossing slippage collar in bps for leg chase/unwind (default: HL_TESTNET_IOC_SLIPPAGE_BPS or 5.0)",
    ),
    max_ioc_slippage_bps: float = typer.Option(
        15.0,
        help="Maximum allowed IOC crossing slippage collar in bps for leg completion/unwind",
    ),
    watchdog_only: bool = typer.Option(
        False,
        "--watchdog-only/--no-watchdog-only",
        help="Protective reduce-only watchdog mode: never opens new entries; unwinds kill-switch/stop-loss/orphans/unhedged delta only",
    ),
    use_execution_core: bool = typer.Option(
        True,
        "--use-execution-core/--no-use-execution-core",
        help="Route execution through v2.1 ExecutionCore + SQLite WAL OrderLedger + reconcile_on_boot() (env HL_USE_EXECUTION_CORE)",
    ),
) -> None:
    cli_args = dict(locals())  # exactly the CLI parameters above, forwarded by name
    _load_dotenv(ROOT / ".env")
    execute_executor_plan(build_executor_plan(repo_root=ROOT, **cli_args))


if __name__ == "__main__":
    app()
