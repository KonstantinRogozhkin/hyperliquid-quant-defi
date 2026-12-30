"""Execution plane: Testnet executor, watchdog, live Testnet MM and their read-only monitors.

Every ``HL_TESTNET_*`` / ``HL_MM_TESTNET_*`` default is deliberately kept here in code, never in
``scheduler_defaults.yaml``. The jobs that send orders pass ``--execute-testnet`` and run only behind the
``testnet_execution`` / ``mm_testnet_live`` gates (``specs``): opt-in switch plus Testnet key and address.
"""

from __future__ import annotations

from collections.abc import Mapping

from hl_quant.common.env import env_raw, mm_testnet_session_sec
from hl_quant.scheduling.argv import (
    ArgvItem,
    CommandContext,
    env_nonblank,
    env_optional,
    env_toggle,
    env_value,
    paper,
    paper_root,
    telegram,
)
from hl_quant.scheduling.jobs.definition import JobDef

_DEFAULT_SIGNAL_SOURCE = "xs_funding_shock+xs_funding_vr+micro_alpha"
_TOP15_COINS = "BTC,ETH,SOL,HYPE,XRP,DOGE,SUI,LINK,AVAX,BNB,AAVE,TAO,ADA,ARB,UNI"
# Start-up, the final cancel / flatten and the ledger update around the quoting time of a live MM session.
MM_SESSION_TIMEOUT_MARGIN_S = 180


def _signal_source() -> str:
    raw = env_raw("HL_TESTNET_SIGNAL_SOURCE", _DEFAULT_SIGNAL_SOURCE)
    return raw.strip().lower() or _DEFAULT_SIGNAL_SOURCE


def _allow_coins(_ctx: CommandContext) -> list[str]:
    signal_source = _signal_source()
    allow_coins = env_raw("HL_TESTNET_ALLOW_COINS", "").strip()
    if not allow_coins and ("xs_funding" in signal_source or "micro_alpha" in signal_source or signal_source == "xs_core"):
        allow_coins = _TOP15_COINS
    return ["--allow-coins", allow_coins] if allow_coins else []


def _attributed_paper_dir(ctx: CommandContext) -> list[str]:
    """The paper book the Testnet fills are attributed to follows the executor's signal source."""
    signal_source = _signal_source()
    if signal_source == "xs_funding_vr":
        book = "hl_xs_funding_vr_paper"
    elif signal_source == "micro_alpha":
        book = "hl_micro_alpha_paper"
    elif "xs_funding_shock" in signal_source or signal_source == "xs_core":
        book = "hl_xs_funding_shock_paper" if "stat_arb" not in signal_source else "hl_stat_arb_paper"
    elif signal_source == "stat_arb":
        book = "hl_stat_arb_paper"
    else:
        book = "hl_metamodel"
    return [str(ctx.paper_dir / book)]


def _mm_session_timeout_s(_param_defaults: Mapping[str, str]) -> float:
    return mm_testnet_session_sec() + MM_SESSION_TIMEOUT_MARGIN_S


# Shared argv prefix of the executor and its orphan watchdog.
_EXECUTOR_INPUTS: tuple[ArgvItem, ...] = (
    "--state-json",
    paper("hl_metamodel/state.json"),
    "--signal-source",
    lambda _ctx: [_signal_source()],
    "--stat-arb-state-json",
    paper("hl_stat_arb_paper/state.json"),
    "--spot-perp-state-json",
    paper("hl_spot_perp_paper/state.json"),
    "--xs-funding-shock-state-json",
    paper("hl_xs_funding_shock_paper/state.json"),
    "--xs-funding-vr-state-json",
    paper("hl_xs_funding_vr_paper/state.json"),
    "--micro-alpha-state-json",
    paper("hl_micro_alpha_paper/state.json"),
    "--xs-meta-combiner-state-json",
    paper("hl_xs_meta_combiner/state.json"),
    "--audit-log",
    paper("hl_testnet_audit.jsonl"),
    "--hwm-state",
    paper("hl_testnet_hwm.json"),
    # Orders of an MM sharing the executor's address. Deliberately NOT ``hl_mm_testnet_live/``:
    # the live MM runs on its own account, and its coins must not leave the executor's targets.
    "--mm-audit-log",
    paper("hl_mm_testnet/mm_audit.jsonl"),
    "--onchain-events-json",
    paper("hl_onchain_events/latest_snapshot.json"),
    "--execute-testnet",
)

_RISK_LIMITS: tuple[ArgvItem, ...] = (
    "--max-child-usd",
    env_value("HL_TESTNET_MAX_CHILD_USD", "250"),
    "--max-entry-spread-bps",
    env_value("HL_TESTNET_MAX_ENTRY_SPREAD_BPS", "15.0"),
    # Testnet books hold ~$500-3k in the top 5 levels even on BTC/ETH, so the executor's $5k
    # default (auto-scaled to max($1k, 2x equity) on small accounts) starved every coin for days.
    # The per-order check (top-5 depth >= 5x order notional) still applies on top of this floor.
    "--min-entry-top5-depth-usd",
    env_value("HL_TESTNET_MIN_TOP5_DEPTH_USD", "500"),
    "--max-major-oracle-dev-pct",
    env_value("HL_TESTNET_MAX_MAJOR_ORACLE_DEV_PCT", "0.35"),
)

_MAX_CAPITAL_LOSS = env_optional("--max-capital-loss-pct", "HL_TESTNET_MAX_CAPITAL_LOSS_PCT")


TESTNET_EXECUTOR = JobDef(
    name="testnet_executor",
    description="Hyperliquid Testnet ALO Rebalance Executor (4h :10, opt-in)",
    cron="10 */4 * * *",
    timeout_s=300,
    readonly=False,
    bootstrap=False,
    gate="testnet_execution",
    ledger_lock_name="testnet_executor",
    plane="execution",
    script="scripts/analytics/run_hl_testnet_executor.py",
    args=(
        *_EXECUTOR_INPUTS,
        *_RISK_LIMITS,
        "--leg-chase-timeout-s",
        "20.0",
        "--two-leg-second-leg-timeout-s",
        env_value("HL_TESTNET_SECOND_LEG_TIMEOUT_S", "15.0"),
        "--max-ioc-slippage-bps",
        env_value("HL_TESTNET_MAX_IOC_SLIPPAGE_BPS", "15.0"),
        "--neutralize-net",
        _allow_coins,
        env_toggle(
            "HL_TESTNET_TWO_LEG_SEQUENTIAL", True, "--two-leg-sequential", "--no-two-leg-sequential", strict=True
        ),
        _MAX_CAPITAL_LOSS,
        telegram(),
    ),
)


TESTNET_ORPHAN_WATCHDOG = JobDef(
    name="testnet_orphan_watchdog",
    description="Hyperliquid Testnet Orphan & Delta Watchdog (15m reduce-only, opt-in)",
    cron="7,22,37,52 * * * *",
    timeout_s=120,
    readonly=False,
    bootstrap=False,
    gate="testnet_execution",
    ledger_lock_name="testnet_executor",
    plane="execution",
    script="scripts/analytics/run_hl_testnet_executor.py",
    args=(
        *_EXECUTOR_INPUTS,
        "--watchdog-only",
        *_RISK_LIMITS,
        "--neutralize-net",
        _allow_coins,
        _MAX_CAPITAL_LOSS,
    ),
)


MM_TESTNET_LIVE = JobDef(
    name="mm_testnet_live",
    description="Live Avellaneda-Stoikov MM on its own Testnet sub-account + live P&L ledger (15m :08, opt-in)",
    cron="8,23,38,53 * * * *",
    timeout_s=_mm_session_timeout_s,
    readonly=False,
    bootstrap=False,
    gate="mm_testnet_live",
    ledger_lock_name="mm_testnet_live",
    plane="execution",
    script="scripts/analytics/run_hl_mm_testnet.py",
    args=(
        "--coins",
        env_nonblank("HL_MM_TESTNET_COINS", "BTC,ETH"),
        "--execute-testnet",
        "--ws",
        "--flatten-on-exit",
        "--duration-sec",
        lambda _ctx: [str(mm_testnet_session_sec())],
        "--no-hip3-growth-mode",
        "--min-book-spread-bps",
        env_nonblank("HL_MM_TESTNET_MIN_BOOK_SPREAD_BPS", "0"),
        "--output-dir",
        paper("hl_mm_testnet_live"),
    ),
)


TESTNET_ATTRIBUTION = JobDef(
    name="testnet_attribution",
    description="4h Testnet Post-Trade Attribution, Margin/Liq & Quota Audit (4h :22)",
    cron="22 */4 * * *",
    timeout_s=240,
    readonly=True,
    bootstrap=True,
    gate="testnet_account",
    script="scripts/analytics/run_hl_testnet_attribution.py",
    args=(
        "--audit-log",
        paper("hl_testnet_audit.jsonl"),
        "--mm-audit-log",
        paper("hl_mm_testnet/mm_audit.jsonl"),
        "--paper-dir",
        _attributed_paper_dir,
        "--output-dir",
        paper("hl_testnet_attribution"),
        telegram(),
    ),
)


TESTNET_RISK_PROBE = JobDef(
    name="testnet_risk_probe",
    description="Read-only Testnet live equity/drawdown/orphan & mark-vs-oracle risk probe (15m :02)",
    cron="2-59/15 * * * *",
    timeout_s=90,
    readonly=True,
    bootstrap=True,
    gate="testnet_account",
    plane="execution",
    script="scripts/analytics/run_hl_testnet_risk_probe.py",
    args=(
        "--hwm-state",
        paper("hl_testnet_hwm.json"),
        "--metamodel-state",
        paper("hl_metamodel/state.json"),
        "--output-json",
        paper("hl_testnet_risk/latest.json"),
        _MAX_CAPITAL_LOSS,
    ),
)


TESTNET_RECONCILIATION = JobDef(
    name="testnet_reconciliation",
    description="Read-only Testnet ledger-vs-exchange reconciliation monitor (15m :09)",
    cron="9-59/15 * * * *",
    timeout_s=60,
    readonly=True,
    bootstrap=True,
    gate="testnet_account",
    plane="execution",
    script="scripts/analytics/run_hl_reconciliation_tick.py",
    args=(
        "--data-root",
        paper_root,
    ),
)
