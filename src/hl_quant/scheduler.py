"""Container-native UTC job scheduler replacing local macOS crons for Docker / Dokploy.

Runs the Hyperliquid research/paper/testnet jobs and read-only dashboard/analytics
scanners (21 UTC jobs total) in isolated subprocesses with:
- Catch-up slot evaluation + per-job non-overlapping worker threads (so a slow job at :05 never
  skips another job scheduled at :10)
- Atomic ``hl_worker_status.json`` telemetry
- Strict opt-in gating (``HL_ENABLE_TESTNET_EXECUTION=true`` + both key and address required)
- All state/HWM/attribution/report paths anchored under ``HL_DATA_DIR``
- Graceful ``SIGTERM`` propagation to active child process groups on container shutdown
"""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import html
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Callable, Sequence

import typer

from hl_quant import paper_tracker as pt
from hl_quant.apps.inprocess_worker import InProcessLoopRunner
from hl_quant.common.config_loader import (
    build_autopilot_cli_args_from_config,
    load_env_config,
)

ROOT_DIR = Path(__file__).resolve().parents[2]


_WORKER_BOT_TOKEN_RE = re.compile(r"bot\d+:[A-Za-z0-9_-]{20,}")
_WORKER_HEX64_RE = re.compile(r"(?<![0-9a-fA-F])(?:0x)?[0-9a-fA-F]{64}(?![0-9a-fA-F])")
_WORKER_EVM40_RE = re.compile(r"\b0x[0-9a-fA-F]{40}\b")


def _redact_worker_error(raw: str) -> str:
    s = _WORKER_BOT_TOKEN_RE.sub("bot[REDACTED]", raw)
    s = _WORKER_HEX64_RE.sub("0x[REDACTED_KEY]", s)
    s = _WORKER_EVM40_RE.sub(lambda m: f"{m.group(0)[:6]}...{m.group(0)[-4:]}", s)
    return s


_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_BOX_BORDER_ONLY_RE = re.compile(r"^[\s─━═╭╮╰╯┌┐└┘┏┓┗┛╔╗╚╝+\-=_*│┃║]+$")
_ERROR_LINE_RE = re.compile(r"(Error:|Exception:|BadParameter|Invalid|No such option|Missing|UsageError|Traceback)")


def _extract_meaningful_stderr(raw_err: str, max_len: int = 240) -> str:
    """Strip ANSI escapes and Rich/Typer box borders so last_error shows the real failure."""
    cleaned: list[str] = []
    for raw_line in _ANSI_ESCAPE_RE.sub("", raw_err).splitlines():
        line = raw_line.strip().strip("│┃║").strip()
        if not line or _BOX_BORDER_ONLY_RE.match(line):
            continue
        cleaned.append(line)
    if not cleaned:
        return ""
    for line in reversed(cleaned):
        if _ERROR_LINE_RE.search(line):
            return _redact_worker_error(line)[:max_len]
    summary = " | ".join(cleaned[-2:]) if len(cleaned) >= 2 else cleaned[-1]
    return _redact_worker_error(summary)[:max_len]


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    try:
        return float(raw) if raw else default
    except ValueError:
        return default


def _env_flag(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


CARRY_SLEEVE_NAMES: tuple[str, ...] = (
    "spot_perp_paper",
    "cross_dex_paper",
    "hip3_paper",
    "cex_dex_paper",
)


def build_carry_sleeve_cmd(
    sleeve_name: str,
    root: Path,
    paper_dir: Path,
    *,
    telegram: bool = False,
    exit_only: bool = False,
    python_exe: str | None = None,
) -> list[str]:
    """Build the canonical CLI argv for one of the 4 paper carry sleeves.

    Shared single source of truth between :func:`build_job_specs` and
    ``scripts/analytics/run_hl_carry_risk_monitor.py`` so ``--exit-only`` risk
    passes always receive the exact same venue/policy/risk flags as full ticks.
    """
    py = python_exe or sys.executable
    if sleeve_name == "spot_perp_paper":
        cmd = [
            py,
            str(root / "scripts/analytics/run_hl_spot_perp_paper_tick.py"),
            "--state-dir",
            str(paper_dir / "hl_spot_perp_paper"),
            "--min-streak-spacing-hours",
            os.environ.get("HL_SPOT_PERP_MIN_STREAK_SPACING_HOURS", "0.85"),
            "--min-payback-hold-mult",
            os.environ.get("HL_SPOT_PERP_MIN_PAYBACK_HOLD_MULT", "1.5"),
            "--hurdle-amortization-days",
            os.environ.get("HL_SPOT_PERP_HURDLE_AMORT_DAYS", "30.0"),
            "--locked-roe-buffer-apr-pct",
            os.environ.get("HL_SPOT_PERP_LOCKED_ROE_BUFFER_APR", "0.75"),
            "--max-payback-hours",
            os.environ.get("HL_SPOT_PERP_MAX_PAYBACK_HOURS", "360.0"),
            "--default-ueth-collateral-apr-pct",
            os.environ.get("HL_SPOT_PERP_UETH_COLLAT_APR", "0.0"),
            "--default-ubtc-collateral-apr-pct",
            os.environ.get("HL_SPOT_PERP_UBTC_COLLAT_APR", "0.0"),
            "--min-hold-hours-before-passive-uw-exit",
            os.environ.get("HL_SPOT_PERP_MIN_HOLD_PASSIVE_UW_H", "48.0"),
            "--enforce-alo-maker-fee-floor",
        ]
        sp_hlp_share = os.environ.get("HL_SPOT_PERP_HLP_RESERVE_SHARE", "").strip()
        if sp_hlp_share:
            cmd.extend(["--hlp-reserve-share", sp_hlp_share])
        sp_max_hlp = os.environ.get("HL_SPOT_PERP_MAX_HLP_RESERVE_SHARE", "").strip()
        if sp_max_hlp:
            cmd.extend(["--max-hlp-reserve-share", sp_max_hlp])
        sp_idle_hlp = os.environ.get("HL_SPOT_PERP_IDLE_SWEEP_MAX_HLP_SHARE", "").strip()
        if sp_idle_hlp:
            cmd.extend(["--idle-sweep-max-hlp-share", sp_idle_hlp])
        if _env_flag("HL_SPOT_PERP_PORTFOLIO_MARGIN", True):
            cmd.append("--enable-portfolio-margin")
        if _env_flag("HL_SPOT_PERP_ALLOW_BASELINE_CARRY", True):
            cmd.append("--allow-baseline-floor-carry")
        else:
            cmd.append("--no-allow-baseline-floor-carry")
        if telegram:
            cmd.append("--telegram")
    elif sleeve_name == "cross_dex_paper":
        cmd = [
            py,
            str(root / "scripts/analytics/run_hl_cross_dex_paper_tick.py"),
            "--state-dir",
            str(paper_dir / "hl_cross_dex_paper"),
            "--entry-apr-pct",
            os.environ.get("HL_CROSS_DEX_ENTRY_APR_PCT", "22.0"),
            "--min-other-oi-usd",
            os.environ.get("HL_CROSS_DEX_MIN_OTHER_OI_USD", "200000"),
            "--max-leg-oi-share",
            os.environ.get("HL_CROSS_DEX_MAX_LEG_OI_SHARE", "0.025"),
            "--margin-buffer-share",
            os.environ.get("HL_CROSS_DEX_MARGIN_BUFFER_SHARE", "0.0075"),
            "--min-streak-spacing-hours",
            os.environ.get("HL_CROSS_DEX_MIN_STREAK_SPACING_HOURS", "0.85"),
            "--min-payback-hold-mult",
            os.environ.get("HL_CROSS_DEX_MIN_PAYBACK_HOLD_MULT", "1.5"),
            "--max-book-mark-divergence-bps",
            os.environ.get("HL_CROSS_DEX_MAX_BOOK_MARK_DIV_BPS", "10.0"),
            "--adaptive-book-mark-div",
            "--use-passive-alo",
        ]
        cd_max_slots = os.environ.get("HL_CROSS_DEX_MAX_SLOTS", "").strip()
        if cd_max_slots:
            cmd.extend(["--max-slots", cd_max_slots])
        cd_slot_usd = os.environ.get("HL_CROSS_DEX_SLOT_NOTIONAL_USD", "").strip()
        if cd_slot_usd:
            cmd.extend(["--slot-notional-usd", cd_slot_usd])
        cd_per_leg_lev = os.environ.get("HL_CROSS_DEX_PER_LEG_LEVERAGE", "").strip()
        if cd_per_leg_lev:
            cmd.extend(["--per-leg-leverage", cd_per_leg_lev])
        if _env_flag("HL_CROSS_DEX_REQUIRE_7D_STABILITY", False):
            cmd.append("--require-7d-hl-funding-stability")
        else:
            cmd.append("--no-require-7d-hl-funding-stability")
        if _env_flag("HL_CROSS_DEX_ENABLE_PARADEX", False):
            cmd.append("--enable-paradex")
        else:
            cmd.append("--no-enable-paradex")
        if _env_flag("HL_CROSS_DEX_ENABLE_DYDX", False):
            cmd.append("--enable-dydx")
        else:
            cmd.append("--no-enable-dydx")
        if _env_flag("HL_CROSS_DEX_ENABLE_ASTER", True):
            cmd.append("--enable-aster")
        else:
            cmd.append("--no-enable-aster")
        if _env_flag("HL_CROSS_DEX_ENABLE_VARIATIONAL", True):
            cmd.append("--enable-variational")
        else:
            cmd.append("--no-enable-variational")
        if _env_flag("HL_CROSS_DEX_ENABLE_GRVT", True):
            cmd.append("--enable-grvt")
        else:
            cmd.append("--no-enable-grvt")
        if telegram:
            cmd.append("--telegram")
    elif sleeve_name == "hip3_paper":
        cmd = [
            py,
            str(root / "scripts/analytics/run_hl_hip3_paper_tick.py"),
            "--state-dir",
            str(paper_dir / "hl_hip3_paper"),
            "--frontier-summary",
            str(paper_dir / "hl_frontier_history/latest_summary.json"),
            "--max-slots",
            os.environ.get("HL_HIP3_MAX_SLOTS", "6"),
            "--slot-notional-usd",
            os.environ.get("HL_HIP3_SLOT_NOTIONAL_USD", "7500"),
            "--allowed-dexes",
            os.environ.get("HL_HIP3_ALLOWED_DEXES", "xyz,io,para"),
            "--oracle-div-allowlist",
            os.environ.get("HL_HIP3_ORACLE_DIV_ALLOWLIST", ""),
            "--default-expected-half-life-hours",
            os.environ.get("HL_HIP3_DEFAULT_HALF_LIFE_HOURS", "36.0"),
            "--min-clean-streak",
            os.environ.get("HL_HIP3_MIN_CLEAN_STREAK", "2"),
            "--min-streak-spacing-hours",
            os.environ.get("HL_HIP3_MIN_STREAK_SPACING_HOURS", "0.85"),
            "--min-exec-basis-bps",
            os.environ.get("HL_HIP3_MIN_EXEC_BASIS_BPS", "-5.0"),
            "--min-leg-oi-usd",
            os.environ.get("HL_HIP3_MIN_LEG_OI_USD", "150000"),
            "--max-leg-oi-share",
            os.environ.get("HL_HIP3_MAX_LEG_OI_SHARE", "0.025"),
            "--child-clip-usd",
            os.environ.get("HL_HIP3_CHILD_CLIP_USD", "2000"),
            "--alo-adverse-selection-half-spread-mult",
            os.environ.get("HL_HIP3_ALO_ADVERSE_HALF_SPREAD_MULT", "0.5"),
            "--margin-buffer-share",
            os.environ.get("HL_HIP3_MARGIN_BUFFER_SHARE", "0.0075"),
            "--payback-funding-only",
        ]
        if _env_flag("HL_HIP3_UNDERWATER_ROE_EXIT", True):
            cmd.append("--underwater-roe-exit")
        else:
            cmd.append("--no-underwater-roe-exit")
        if _env_flag("HL_HIP3_CONCAVE_CHILD_SLICING", True):
            cmd.append("--concave-child-slicing")
        else:
            cmd.append("--cap-to-child-clip")
        if _env_flag("HL_HIP3_ALLOW_US_OVERNIGHT", True):
            cmd.append("--allow-liquid-us-overnight-entries")
        else:
            cmd.append("--no-allow-liquid-us-overnight-entries")
        if _env_flag("HL_HIP3_ENABLE_LIGHTER_RWA", True):
            cmd.append("--lighter-rwa")
        else:
            cmd.append("--no-lighter-rwa")
        if _env_flag("HL_HIP3_ENABLE_VARIATIONAL_RWA", True):
            cmd.append("--variational-rwa")
        else:
            cmd.append("--no-variational-rwa")
        if _env_flag("HL_HIP3_ALLOW_WEEKEND_EXTREME_CARRY", True):
            cmd.append("--allow-weekend-extreme-carry-entries")
        if telegram:
            cmd.append("--telegram")
    elif sleeve_name == "cex_dex_paper":
        cmd = [
            py,
            str(root / "scripts/analytics/run_hl_cex_dex_paper_tick.py"),
            "--state-dir",
            str(paper_dir / "hl_cex_dex_paper"),
            "--child-clip-usd",
            os.environ.get("HL_CEX_DEX_CHILD_CLIP_USD", "2500"),
            "--margin-buffer-share",
            os.environ.get("HL_CEX_DEX_MARGIN_BUFFER_SHARE", "0.0075"),
            "--allow-calendar-normalized-squeeze",
            "--entry-mode",
            os.environ.get("HL_CEX_DEX_ENTRY_MODE", "maker_alo"),
            "--enabled-cex-venues",
            os.environ.get(
                "HL_CEX_DEX_VENUES",
                "okx,bybit,binance,gate,bitget,mexc,kraken_futures,deribit_usdc,phemex",
            ),
            "--cex-entry-blackout-min",
            os.environ.get("HL_CEX_DEX_ENTRY_BLACKOUT_MIN", "15.0"),
            "--cex-soft-exit-blackout-min",
            os.environ.get("HL_CEX_DEX_EXIT_BLACKOUT_MIN", "25.0"),
            "--kraken-entry-apr-pct",
            os.environ.get("HL_CEX_DEX_KRAKEN_ENTRY_APR_PCT", "22.0"),
            "--kraken-min-persistence-ticks",
            os.environ.get("HL_CEX_DEX_KRAKEN_MIN_PERSISTENCE_TICKS", "2"),
            "--kraken-min-oi-usd",
            os.environ.get("HL_CEX_DEX_KRAKEN_MIN_OI_USD", "1000000"),
            "--min-streak-spacing-hours",
            os.environ.get("HL_CEX_DEX_MIN_STREAK_SPACING_HOURS", "1.35"),
            "--underwater-roe-exit-gap-apr-pct",
            os.environ.get("HL_CEX_DEX_UW_ROE_GAP_APR_PCT", "0.5"),
            "--require-ewma-6h-spot-ratio",
            os.environ.get("HL_CEX_DEX_REQUIRE_EWMA_6H_SPOT_RATIO", "0.70"),
        ]
        cx_max_slots = os.environ.get("HL_CEX_DEX_MAX_SLOTS", "").strip()
        if cx_max_slots:
            cmd.extend(["--max-slots", cx_max_slots])
        cx_slot_usd = os.environ.get("HL_CEX_DEX_SLOT_NOTIONAL_USD", "12000").strip()
        if cx_slot_usd:
            cmd.extend(["--slot-notional-usd", cx_slot_usd])
        cx_per_leg_lev = os.environ.get("HL_CEX_DEX_PER_LEG_LEVERAGE", "").strip()
        if cx_per_leg_lev:
            cmd.extend(["--per-leg-leverage", cx_per_leg_lev])
        if _env_flag("HL_CEX_DEX_STREAK_DECAY_HYSTERESIS", True):
            cmd.append("--streak-decay-hysteresis")
        else:
            cmd.append("--no-streak-decay-hysteresis")
        if _env_flag("HL_CEX_DEX_DISCRETE_SETTLEMENT", True):
            cmd.append("--use-discrete-settlement-accrual")
        else:
            cmd.append("--no-use-discrete-settlement-accrual")
        if _env_flag("HL_CEX_DEX_REALISTIC_ALO", True):
            cmd.append("--realistic-alo-execution")
        else:
            cmd.append("--no-realistic-alo-execution")
    else:
        raise ValueError(f"Unknown carry sleeve {sleeve_name!r}; expected one of {CARRY_SLEEVE_NAMES}")

    if exit_only:
        cmd.append("--exit-only")
    return cmd


VALID_WORKER_PLANES: tuple[str, ...] = ("all", "execution", "batch")


def _load_scheduler_env_profile(
    config_root: Path | None = None,
) -> tuple[str | None, dict[str, Any] | None]:
    """Optionally load declarative ``config/envs/<HL_ENV_PROFILE>.yaml`` when configured.

    Returns ``(None, None)`` when ``HL_ENV_PROFILE`` is unset or blank. Never weakens
    runtime execution opt-in guards (``load_env_config`` enforces ``enable_testnet_execution: false``
    and ``enable_mainnet_execution: false``).
    """
    profile_name = os.environ.get("HL_ENV_PROFILE", "").strip().lower()
    if not profile_name:
        return None, None
    doc = load_env_config(profile_name, config_root=config_root)
    return profile_name, doc


@dataclass(frozen=True)
class JobSpec:
    name: str
    description: str
    cron_expr: str
    minutes: tuple[int, ...]
    hours: tuple[int, ...] | None  # None = every hour
    timeout_s: int
    readonly: bool
    bootstrap_eligible: bool
    build_command: Callable[[Path, Path, bool], list[str]]
    is_enabled: Callable[[], tuple[bool, str]]
    has_required_credentials: Callable[[], tuple[bool, str]]
    retries: int | None = None
    minute_seconds: tuple[tuple[int, int], ...] = ()
    minute_max_catchup_lag_s: tuple[tuple[int, int], ...] = ()
    ledger_lock_name: str | None = None
    plane: str = "batch"

    def second_for_minute(self, minute: int) -> int:
        for m, sec in self.minute_seconds:
            if m == minute:
                return max(0, min(59, int(sec)))
        return 0

    def max_catchup_lag_s_for_minute(self, minute: int) -> int | None:
        for m, lag_s in self.minute_max_catchup_lag_s:
            if m == minute:
                return max(0, int(lag_s))
        return None

    def matches_minute_slot(self, dt_utc: datetime) -> bool:
        if dt_utc.minute not in self.minutes:
            return False
        if self.hours is not None and dt_utc.hour not in self.hours:
            return False
        return True

    def should_run_at(self, dt_utc: datetime) -> bool:
        if not self.matches_minute_slot(dt_utc):
            return False
        return dt_utc.second >= self.second_for_minute(dt_utc.minute)

    def next_run_utc(self, after_utc: datetime) -> datetime:
        cursor = after_utc.replace(second=0, microsecond=0)
        for _ in range(60 * 24 + 3):
            if self.matches_minute_slot(cursor):
                cand = cursor.replace(second=self.second_for_minute(cursor.minute), microsecond=0)
                if cand > after_utc:
                    return cand
            cursor += timedelta(minutes=1)
        return cursor


ScheduledJob = JobSpec


def filter_jobs_by_plane(jobs: Sequence[JobSpec], plane: str = "all") -> list[JobSpec]:
    """Filter scheduled jobs by process plane (``all``, ``execution``, or ``batch``)."""
    eff = (plane or "all").strip().lower() or "all"
    if eff not in VALID_WORKER_PLANES:
        raise ValueError(f"Invalid worker plane {plane!r}; expected one of {VALID_WORKER_PLANES}")
    if eff == "all":
        return list(jobs)
    return [j for j in jobs if j.plane == eff]


def _default_enabled() -> tuple[bool, str]:
    return True, "active"


def _metamodel_enabled() -> tuple[bool, str]:
    if not _env_flag("HL_ENABLE_METAMODEL_PAPER", False):
        return False, "disabled (sandbox 0%; set HL_ENABLE_METAMODEL_PAPER=true to enable)"
    return True, "active"


def _testnet_exec_creds() -> tuple[bool, str]:
    if not os.environ.get("HL_TESTNET_PRIVATE_KEY", "").strip():
        return False, "disabled (missing HL_TESTNET_PRIVATE_KEY)"
    if not os.environ.get("HL_TESTNET_ACCOUNT_ADDRESS", "").strip():
        return False, "disabled (missing HL_TESTNET_ACCOUNT_ADDRESS)"
    return True, "credentials_ok"


def _testnet_exec_enabled() -> tuple[bool, str]:
    if not _env_flag("HL_ENABLE_TESTNET_EXECUTION", False):
        return False, "disabled (set HL_ENABLE_TESTNET_EXECUTION=true to enable)"
    creds_ok, reason = _testnet_exec_creds()
    if not creds_ok:
        return False, reason
    return True, "active"


def _testnet_attr_enabled() -> tuple[bool, str]:
    if not os.environ.get("HL_TESTNET_ACCOUNT_ADDRESS", "").strip():
        return False, "disabled (missing HL_TESTNET_ACCOUNT_ADDRESS)"
    return True, "active"


def build_job_specs() -> list[JobSpec]:
    """Return the canonical ordered list of scheduled Hyperliquid container jobs."""
    py = sys.executable

    def _onchain_cmd(root: Path, data_dir: Path, tg: bool) -> list[str]:
        cmd = [
            py,
            str(root / "scripts/analytics/run_hl_onchain_event_tick.py"),
            "--state-dir",
            str(data_dir / "paper/hl_onchain_events"),
        ]
        if tg:
            cmd.append("--telegram-on-alert")
        return cmd

    def _snapshot_cmd(root: Path, data_dir: Path, _tg: bool) -> list[str]:
        coins = os.environ.get(
            "HL_SNAPSHOT_COINS",
            "BTC,ETH,SOL,HYPE,DOGE,XRP,SUI,ENA,WIF,kPEPE,AVAX,LINK,TAO",
        )
        return [
            py,
            str(root / "scripts/analytics/collect_hyperliquid_market_data.py"),
            "snapshot",
            "--coins",
            coins,
            "--no-trades",
            "--output-root",
            str(data_dir / "raw/hyperliquid"),
        ]

    def _metamodel_cmd(root: Path, data_dir: Path, tg: bool) -> list[str]:
        cmd = [
            py,
            str(root / "scripts/analytics/run_hl_metamodel_paper_tick.py"),
            "--state-dir",
            str(data_dir / "paper/hl_metamodel"),
            "--attribution-json",
            str(data_dir / "paper/hl_testnet_attribution/attribution.json"),
            "--max-coins",
            os.environ.get("HL_PAPER_MAX_COINS", "35"),
        ]
        if tg:
            cmd.append("--telegram")
        return cmd

    default_testnet_src = "xs_funding_shock+xs_funding_vr+micro_alpha"
    default_top15_allow = "BTC,ETH,SOL,HYPE,XRP,DOGE,SUI,LINK,AVAX,BNB,AAVE,TAO,ADA,ARB,UNI"

    def _testnet_exec_cmd(root: Path, data_dir: Path, tg: bool) -> list[str]:
        signal_source = (
            os.environ.get("HL_TESTNET_SIGNAL_SOURCE", default_testnet_src).strip().lower()
            or default_testnet_src
        )
        allow_coins = os.environ.get("HL_TESTNET_ALLOW_COINS", "").strip()
        if not allow_coins and ("xs_funding" in signal_source or "micro_alpha" in signal_source or signal_source == "xs_core"):
            allow_coins = default_top15_allow
        cmd = [
            py,
            str(root / "scripts/analytics/run_hl_testnet_executor.py"),
            "--state-json",
            str(data_dir / "paper/hl_metamodel/state.json"),
            "--signal-source",
            signal_source,
            "--stat-arb-state-json",
            str(data_dir / "paper/hl_stat_arb_paper/state.json"),
            "--spot-perp-state-json",
            str(data_dir / "paper/hl_spot_perp_paper/state.json"),
            "--xs-funding-shock-state-json",
            str(data_dir / "paper/hl_xs_funding_shock_paper/state.json"),
            "--xs-funding-vr-state-json",
            str(data_dir / "paper/hl_xs_funding_vr_paper/state.json"),
            "--micro-alpha-state-json",
            str(data_dir / "paper/hl_micro_alpha_paper/state.json"),
            "--xs-meta-combiner-state-json",
            str(data_dir / "paper/hl_xs_meta_combiner/state.json"),
            "--audit-log",
            str(data_dir / "paper/hl_testnet_audit.jsonl"),
            "--hwm-state",
            str(data_dir / "paper/hl_testnet_hwm.json"),
            "--mm-audit-log",
            str(data_dir / "paper/hl_mm_testnet/mm_audit.jsonl"),
            "--onchain-events-json",
            str(data_dir / "paper/hl_onchain_events/latest_snapshot.json"),
            "--execute-testnet",
            "--max-child-usd",
            os.environ.get("HL_TESTNET_MAX_CHILD_USD", "250"),
            "--max-entry-spread-bps",
            os.environ.get("HL_TESTNET_MAX_ENTRY_SPREAD_BPS", "15.0"),
            "--max-major-oracle-dev-pct",
            os.environ.get("HL_TESTNET_MAX_MAJOR_ORACLE_DEV_PCT", "0.35"),
            "--leg-chase-timeout-s",
            "20.0",
            "--two-leg-second-leg-timeout-s",
            os.environ.get("HL_TESTNET_SECOND_LEG_TIMEOUT_S", "15.0"),
            "--max-ioc-slippage-bps",
            os.environ.get("HL_TESTNET_MAX_IOC_SLIPPAGE_BPS", "15.0"),
            "--neutralize-net",
        ]
        if allow_coins:
            cmd.extend(["--allow-coins", allow_coins])
        if _env_flag("HL_TESTNET_TWO_LEG_SEQUENTIAL", True):
            cmd.append("--two-leg-sequential")
        else:
            cmd.append("--no-two-leg-sequential")
        cap_loss = os.environ.get("HL_TESTNET_MAX_CAPITAL_LOSS_PCT", "").strip()
        if cap_loss:
            cmd.extend(["--max-capital-loss-pct", cap_loss])
        if tg:
            cmd.append("--telegram")
        return cmd

    def _testnet_watchdog_cmd(root: Path, data_dir: Path, _tg: bool) -> list[str]:
        signal_source = (
            os.environ.get("HL_TESTNET_SIGNAL_SOURCE", default_testnet_src).strip().lower()
            or default_testnet_src
        )
        allow_coins = os.environ.get("HL_TESTNET_ALLOW_COINS", "").strip()
        if not allow_coins and ("xs_funding" in signal_source or "micro_alpha" in signal_source or signal_source == "xs_core"):
            allow_coins = default_top15_allow
        cmd = [
            py,
            str(root / "scripts/analytics/run_hl_testnet_executor.py"),
            "--state-json",
            str(data_dir / "paper/hl_metamodel/state.json"),
            "--signal-source",
            signal_source,
            "--stat-arb-state-json",
            str(data_dir / "paper/hl_stat_arb_paper/state.json"),
            "--spot-perp-state-json",
            str(data_dir / "paper/hl_spot_perp_paper/state.json"),
            "--xs-funding-shock-state-json",
            str(data_dir / "paper/hl_xs_funding_shock_paper/state.json"),
            "--xs-funding-vr-state-json",
            str(data_dir / "paper/hl_xs_funding_vr_paper/state.json"),
            "--micro-alpha-state-json",
            str(data_dir / "paper/hl_micro_alpha_paper/state.json"),
            "--xs-meta-combiner-state-json",
            str(data_dir / "paper/hl_xs_meta_combiner/state.json"),
            "--audit-log",
            str(data_dir / "paper/hl_testnet_audit.jsonl"),
            "--hwm-state",
            str(data_dir / "paper/hl_testnet_hwm.json"),
            "--mm-audit-log",
            str(data_dir / "paper/hl_mm_testnet/mm_audit.jsonl"),
            "--onchain-events-json",
            str(data_dir / "paper/hl_onchain_events/latest_snapshot.json"),
            "--execute-testnet",
            "--watchdog-only",
            "--max-child-usd",
            os.environ.get("HL_TESTNET_MAX_CHILD_USD", "250"),
            "--max-entry-spread-bps",
            os.environ.get("HL_TESTNET_MAX_ENTRY_SPREAD_BPS", "15.0"),
            "--max-major-oracle-dev-pct",
            os.environ.get("HL_TESTNET_MAX_MAJOR_ORACLE_DEV_PCT", "0.35"),
            "--neutralize-net",
        ]
        if allow_coins:
            cmd.extend(["--allow-coins", allow_coins])
        cap_loss = os.environ.get("HL_TESTNET_MAX_CAPITAL_LOSS_PCT", "").strip()
        if cap_loss:
            cmd.extend(["--max-capital-loss-pct", cap_loss])
        return cmd

    def _cross_dex_paper_cmd(root: Path, data_dir: Path, tg: bool) -> list[str]:
        return build_carry_sleeve_cmd("cross_dex_paper", root, data_dir / "paper", telegram=tg, python_exe=py)

    def _cex_dex_paper_cmd(root: Path, data_dir: Path, _tg: bool) -> list[str]:
        return build_carry_sleeve_cmd("cex_dex_paper", root, data_dir / "paper", telegram=False, python_exe=py)

    def _frontier_cmd(root: Path, data_dir: Path, _tg: bool) -> list[str]:
        return [
            py,
            str(root / "scripts/analytics/run_hl_frontier_persistence_tick.py"),
            "--data-root",
            str(data_dir / "paper"),
        ]

    def _hip3_paper_cmd(root: Path, data_dir: Path, tg: bool) -> list[str]:
        return build_carry_sleeve_cmd("hip3_paper", root, data_dir / "paper", telegram=tg, python_exe=py)

    def _spot_perp_paper_cmd(root: Path, data_dir: Path, tg: bool) -> list[str]:
        return build_carry_sleeve_cmd("spot_perp_paper", root, data_dir / "paper", telegram=tg, python_exe=py)

    def _carry_risk_monitor_cmd(root: Path, data_dir: Path, _tg: bool) -> list[str]:
        return [
            py,
            str(root / "scripts/analytics/run_hl_carry_risk_monitor.py"),
            "--data-root",
            str(data_dir / "paper"),
            "--skip-counterfactuals",
        ]

    def _autopilot_cmd(root: Path, data_dir: Path, tg: bool) -> list[str]:
        cfg_root = root / "config"
        eff_cfg_root = cfg_root if (cfg_root / "strategies" / "autopilot.yaml").is_file() else None
        cmd = [
            py,
            str(root / "scripts/analytics/run_hl_autopilot_tick.py"),
            "--data-root",
            str(data_dir / "paper"),
            *build_autopilot_cli_args_from_config(environ=os.environ, config_root=eff_cfg_root),
        ]
        if tg:
            cmd.append("--telegram")
        return cmd

    def _cross_dex_scan_cmd(root: Path, data_dir: Path, _tg: bool) -> list[str]:
        return [
            py,
            str(root / "scripts/analytics/run_cross_dex_arb_scan.py"),
            "--output-dir",
            str(data_dir / "paper/hl_cross_dex_v2"),
        ]

    def _hyperevm_cmd(root: Path, data_dir: Path, _tg: bool) -> list[str]:
        return [
            py,
            str(root / "scripts/analytics/run_hl_hyperevm_defi_scan.py"),
            "--output-dir",
            str(data_dir / "paper/hl_hyperevm_defi"),
        ]

    def _liq_funding_cmd(root: Path, data_dir: Path, _tg: bool) -> list[str]:
        return [
            py,
            str(root / "scripts/analytics/run_hl_liquidation_and_funding_alpha.py"),
            "--top-whales",
            os.environ.get("HL_LIQ_TOP_WHALES", "60"),
            "--top-funding-coins",
            os.environ.get("HL_LIQ_TOP_FUNDING_COINS", "8"),
            "--lookback-hours",
            "6",
            "--output-dir",
            str(data_dir / "paper/hl_liq_funding_alpha"),
        ]

    def _mm_calibration_cmd(root: Path, data_dir: Path, _tg: bool) -> list[str]:
        cal_coins = os.environ.get("HL_MM_CALIBRATION_COINS", "").strip() or "AUTO"
        cmd = [
            py,
            str(root / "scripts/analytics/run_hl_mm_calibration.py"),
            "--coins",
            cal_coins,
            "--duration-sec",
            # >= 300s: 45s gave ~9 independent 5s windows per side, too few for a stable kappa fit.
            os.environ.get("HL_MM_CALIBRATION_SEC", "300"),
            "--horizon-sec",
            os.environ.get("HL_MM_CALIBRATION_HORIZON_SEC", "5.0"),
            "--adverse-horizon-sec",
            os.environ.get("HL_MM_CALIBRATION_ADVERSE_HORIZON_SEC", "30.0"),
            "--ws-network",
            "mainnet",
            "--min-book-spread-bps",
            os.environ.get("HL_MM_MIN_BOOK_SPREAD_BPS", "1.2"),
            "--capture-dir",
            str(data_dir / "paper/hl_mm_calibration"),
        ]
        if _env_flag("HL_MM_HIP3_GROWTH_MODE", True):
            cmd.append("--hip3-growth-mode")
        else:
            cmd.append("--no-hip3-growth-mode")
        if _env_flag("HL_MM_CALIBRATION_SYNC_PAPER_UNIVERSE", True):
            cmd.append("--sync-paper-universe")
        else:
            cmd.append("--no-sync-paper-universe")
        return cmd

    def _settlement_study_cmd(root: Path, data_dir: Path, _tg: bool) -> list[str]:
        out_dir = data_dir / "paper/hl_funding_settlement_study"
        return [
            py,
            str(root / "scripts/analytics/run_hl_funding_settlement_study.py"),
            "--interval",
            os.environ.get("HL_SETTLEMENT_INTERVAL", "15m"),
            "--max-coins",
            os.environ.get("HL_SETTLEMENT_MAX_COINS", "35"),
            "--output-dir",
            str(out_dir),
            "--report-path",
            str(out_dir / "report.md"),
        ]

    def _attribution_cmd(root: Path, data_dir: Path, tg: bool) -> list[str]:
        signal_source = (
            os.environ.get("HL_TESTNET_SIGNAL_SOURCE", default_testnet_src).strip().lower()
            or default_testnet_src
        )
        if signal_source == "xs_funding_vr":
            paper_subdir = "paper/hl_xs_funding_vr_paper"
        elif signal_source == "micro_alpha":
            paper_subdir = "paper/hl_micro_alpha_paper"
        elif "xs_funding_shock" in signal_source or signal_source == "xs_core":
            paper_subdir = "paper/hl_xs_funding_shock_paper" if "stat_arb" not in signal_source else "paper/hl_stat_arb_paper"
        elif signal_source in {"stat_arb", "stat_arb+xs_funding_shock", "xs_funding_shock+stat_arb"}:
            paper_subdir = "paper/hl_stat_arb_paper"
        else:
            paper_subdir = "paper/hl_metamodel"
        cmd = [
            py,
            str(root / "scripts/analytics/run_hl_testnet_attribution.py"),
            "--audit-log",
            str(data_dir / "paper/hl_testnet_audit.jsonl"),
            "--mm-audit-log",
            str(data_dir / "paper/hl_mm_testnet/mm_audit.jsonl"),
            "--paper-dir",
            str(data_dir / paper_subdir),
            "--output-dir",
            str(data_dir / "paper/hl_testnet_attribution"),
        ]
        if tg:
            cmd.append("--telegram")
        return cmd

    def _stat_arb_paper_cmd(root: Path, data_dir: Path, _tg: bool) -> list[str]:
        cmd = [
            py,
            str(root / "scripts/analytics/run_hl_stat_arb_paper_tick.py"),
            "--state-dir",
            str(data_dir / "paper/hl_stat_arb_paper"),
            "--entry-z",
            os.environ.get("HL_STAT_ARB_ENTRY_Z", "2.2"),
            "--stop-z",
            os.environ.get("HL_STAT_ARB_STOP_Z", "4.0"),
            "--min-stop-z-distance",
            os.environ.get("HL_STAT_ARB_MIN_STOP_Z_DISTANCE", "1.8"),
            "--max-slots",
            os.environ.get("HL_STAT_ARB_MAX_SLOTS", "14"),
            "--max-pairs-per-cluster",
            os.environ.get("HL_STAT_ARB_MAX_PAIRS_PER_CLUSTER", "4"),
            "--max-pairs-per-coin",
            os.environ.get("HL_STAT_ARB_MAX_PAIRS_PER_COIN", "4"),
            "--per-leg-leverage",
            os.environ.get("HL_STAT_ARB_PER_LEG_LEVERAGE", "3.0"),
            "--slot-equity-frac",
            os.environ.get("HL_STAT_ARB_SLOT_EQUITY_FRAC", "0.24"),
            "--max-vol-scale",
            os.environ.get("HL_STAT_ARB_MAX_VOL_SCALE", "2.0"),
            "--time-stop-half-life-mult",
            os.environ.get("HL_STAT_ARB_TIME_STOP_HL_MULT", "3.5"),
            "--blacklisted-pairs",
            os.environ.get(
                "HL_STAT_ARB_BLACKLISTED_PAIRS",
                "TON/SUI,AAVE/MKR,DYDX/ARB,PENDLE/ENA,HYPE/SOL,HYPE/ETH,SOL/SUI,AAVE/CRV,LTC/BCH,INJ/TIA,WLD/FET",
            ),
            "--extra-pairs",
            os.environ.get("HL_STAT_ARB_EXTRA_PAIRS", ""),
            "--enable-vol-normalized-drift-filter",
            "--max-drift-divergence-z",
            os.environ.get("HL_STAT_ARB_MAX_DRIFT_Z", "1.5"),
            "--mfe-trailing-stop-vol-mult",
            os.environ.get("HL_STAT_ARB_MFE_TRAIL_VOL_MULT", "0.0"),
            "--pos-funding-apr-thresh",
            os.environ.get("HL_STAT_ARB_POS_FUNDING_APR_THRESH", "15.0"),
            "--pos-funding-exit-z",
            os.environ.get("HL_STAT_ARB_POS_FUNDING_EXIT_Z", "-0.15"),
            "--min-pair-oi-usd",
            os.environ.get("HL_STAT_ARB_MIN_PAIR_OI_USD", "3500000"),
            "--max-pair-impact-spread-bps",
            os.environ.get("HL_STAT_ARB_MAX_PAIR_IMPACT_SPREAD_BPS", "15.0"),
            "--enable-realistic-alo-slippage",
            "--max-entry-z-accel",
            os.environ.get("HL_STAT_ARB_MAX_ENTRY_Z_ACCEL", "0.05"),
            "--max-adverse-funding-apr-pct",
            os.environ.get("HL_STAT_ARB_MAX_ADVERSE_FUNDING_APR_PCT", "15.0"),
            "--stationarity-lookback-bars",
            os.environ.get("HL_STAT_ARB_STATIONARITY_LOOKBACK_BARS", "168"),
            "--target-risk-usd",
            os.environ.get("HL_STAT_ARB_TARGET_RISK_USD", "1900"),
            "--treasury-margin-buffer-share",
            os.environ.get("HL_STAT_ARB_TREASURY_MARGIN_BUFFER_SHARE", "0.02"),
            "--min-cash-buffer-share",
            os.environ.get("HL_STAT_ARB_MIN_CASH_BUFFER_SHARE", "0.02"),
        ]
        rev_prob_env = os.environ.get("HL_STAT_ARB_STATIONARITY_MIN_REV_PROB", "").strip()
        if rev_prob_env:
            cmd.extend(["--stationarity-min-reversion-prob", rev_prob_env])
        max_loss_env = os.environ.get("HL_STAT_ARB_MAX_LOSS_BPS", "").strip()
        if max_loss_env:
            cmd.extend(["--max-loss-bps", max_loss_env])
        max_loss_vol_mult_env = os.environ.get("HL_STAT_ARB_MAX_LOSS_VOL_MULT", "").strip()
        if max_loss_vol_mult_env:
            cmd.extend(["--max-loss-spread-vol-mult", max_loss_vol_mult_env])
        max_loss_vol_cap_env = os.environ.get("HL_STAT_ARB_MAX_LOSS_VOL_CAP_BPS", "").strip()
        if max_loss_vol_cap_env:
            cmd.extend(["--max-loss-vol-cap-bps", max_loss_vol_cap_env])
        if _env_flag("HL_STAT_ARB_VOL_ADAPTIVE_ENTRY_Z", True):
            cmd.append("--enable-vol-adaptive-entry-z")
        else:
            cmd.append("--no-enable-vol-adaptive-entry-z")
        if _env_flag("HL_STAT_ARB_ENABLE_ADAPTIVE_HL_EXIT", True):
            cmd.append("--enable-adaptive-hl-exit")
        else:
            cmd.append("--no-enable-adaptive-hl-exit")
        if _env_flag("HL_STAT_ARB_USE_V3_UNIVERSE", True):
            cmd.append("--use-v3-ultra-liq-universe")
        else:
            cmd.append("--no-use-v3-ultra-liq-universe")
        if _env_flag("HL_STAT_ARB_ENABLE_MFE_PARTIAL_TP", False):
            cmd.append("--enable-mfe-partial-tp")
        else:
            cmd.append("--no-enable-mfe-partial-tp")
        if _env_flag("HL_STAT_ARB_ENABLE_PROB_MODEL", True):
            cmd.append("--enable-reversion-prob-model")
        else:
            cmd.append("--no-enable-reversion-prob-model")
        if _env_flag("HL_STAT_ARB_ENABLE_HIP3_GROWTH", False):
            cmd.append("--enable-hip3-growth-pairs")
        else:
            cmd.append("--no-enable-hip3-growth-pairs")
        if _env_flag("HL_STAT_ARB_REQUIRE_NON_NEG_FUNDING", False):
            cmd.append("--require-non-negative-funding")
        else:
            cmd.append("--allow-negative-funding")
        return cmd

    def _stat_arb_exit_monitor_cmd(root: Path, data_dir: Path, tg: bool) -> list[str]:
        return _stat_arb_paper_cmd(root, data_dir, tg) + ["--exit-only"]

    def _hlp_delta_hedge_cmd(root: Path, data_dir: Path, _tg: bool) -> list[str]:
        return [
            py,
            str(root / "scripts/analytics/run_hl_hlp_delta_hedge_tick.py"),
            "--data-root",
            str(data_dir / "paper"),
        ]

    def _reconciliation_cmd(root: Path, data_dir: Path, _tg: bool) -> list[str]:
        return [
            py,
            str(root / "scripts/analytics/run_hl_reconciliation_tick.py"),
            "--data-root",
            str(data_dir / "paper"),
        ]

    def _mm_paper_queue_cmd(root: Path, data_dir: Path, _tg: bool) -> list[str]:
        cmd = [
            py,
            str(root / "scripts/analytics/run_hl_mm_paper_tick.py"),
            "--data-root",
            str(data_dir / "paper"),
            "--min-book-spread-bps",
            os.environ.get("HL_MM_MIN_BOOK_SPREAD_BPS", "1.2"),
            "--asset-vol-warn-sigma-1s-bps",
            os.environ.get("HL_MM_ASSET_VOL_WARN_SIGMA_1S_BPS", "10.0"),
            "--asset-vol-halt-sigma-1s-bps",
            os.environ.get("HL_MM_ASSET_VOL_HALT_SIGMA_1S_BPS", "18.0"),
            "--asia-toxicity-mult",
            os.environ.get("HL_MM_ASIA_TOXICITY_MULT", "1.5"),
            "--us-open-toxicity-mult",
            os.environ.get("HL_MM_US_OPEN_TOXICITY_MULT", "2.5"),
            "--gamma",
            os.environ.get("HL_MM_GAMMA", "0.14"),
            "--fast-scratch-age-sec",
            os.environ.get("HL_MM_FAST_SCRATCH_AGE_SEC", "12.0"),
            "--max-quote-age-sec",
            os.environ.get("HL_MM_MAX_QUOTE_AGE_SEC", "2.0"),
        ]
        mm_coins = os.environ.get("HL_MM_COINS", "").strip()
        if mm_coins:
            cmd.extend(["--coins", mm_coins])
        if _env_flag("HL_MM_HIP3_GROWTH_MODE", True):
            cmd.append("--hip3-growth-mode")
        else:
            cmd.append("--no-hip3-growth-mode")
        if _env_flag("HL_MM_V31_HIP3_GROWTH", True):
            cmd.append("--mm-v31-hip3-growth")
        else:
            cmd.append("--no-mm-v31-hip3-growth")
        if _env_flag("HL_MM_PAUSE_US_OPEN_EQUITIES", True):
            cmd.append("--pause-on-us-open-equities")
        else:
            cmd.append("--no-pause-on-us-open-equities")
        if _env_flag("HL_MM_PAUSE_WEEKEND_EQUITIES", False):
            cmd.append("--pause-on-weekend-equities")
        if _env_flag("HL_MM_REQUIRE_BOOK_HALF_GE_CAL", False):
            cmd.append("--require-book-half-spread-ge-calibrated")
        else:
            cmd.append("--no-require-book-half-spread-ge-calibrated")
        return cmd

    def _boros_paper_cmd(root: Path, data_dir: Path, _tg: bool) -> list[str]:
        return [
            py,
            str(root / "scripts/analytics/run_hl_boros_paper_tick.py"),
            "--state-dir",
            str(data_dir / "paper/hl_boros_paper"),
            "--snapshot-path",
            str(data_dir / "paper/hl_boros/snapshot.json"),
            "--max-slots",
            os.environ.get("HL_BOROS_MAX_SLOTS", "4"),
            "--max-hl-slots",
            os.environ.get("HL_BOROS_MAX_HL_SLOTS", "2"),
            "--max-cex-slots",
            os.environ.get("HL_BOROS_MAX_CEX_SLOTS", "2"),
            "--slot-notional-usd",
            os.environ.get("HL_BOROS_SLOT_NOTIONAL_USD", "25000"),
            "--hype-max-slot-notional-usd",
            os.environ.get("HL_BOROS_HYPE_MAX_SLOT_USD", "10000"),
            "--min-days-to-maturity",
            os.environ.get("HL_BOROS_MIN_DAYS_TO_MATURITY", "10.0"),
            "--max-days-to-maturity",
            os.environ.get("HL_BOROS_MAX_DAYS_TO_MATURITY", "60.0"),
            "--min-payback-hold-mult",
            os.environ.get("HL_BOROS_MIN_PAYBACK_HOLD_MULT", "1.5"),
            "--min-entry-edge-apr-pct",
            os.environ.get("HL_BOROS_MIN_ENTRY_EDGE_APR_PCT", "6.0"),
            "--cex-min-entry-edge-apr-pct",
            os.environ.get("HL_BOROS_CEX_MIN_ENTRY_EDGE_APR_PCT", "5.0"),
            "--min-spread-apr-pct",
            os.environ.get("HL_BOROS_MIN_SPREAD_APR_PCT", "1.0"),
            "--max-payback-ttm-share",
            os.environ.get("HL_BOROS_MAX_PAYBACK_TTM_SHARE", "0.35"),
            "--hold-to-maturity",
            "--no-roll-down-exit",
            "--no-underwater-legacy-exit",
            (
                "--allow-spread-markets"
                if _env_flag("HL_BOROS_ALLOW_SPREAD_MARKETS", False)
                else "--no-allow-spread-markets"
            ),
            "--block-cex-long-yu",
            "--prefer-ewma-14d",
            "--use-market-cost-model",
            "--enable-settle-fee-accrual",
            "--use-maker-entry-order",
            "--underwater-require-nonpositive-edge",
            "--use-market-margin-ratio",
            "--child-clip-usd",
            os.environ.get("HL_BOROS_CHILD_CLIP_USD", "5000"),
            "--limit-exit",
        ]

    def _micro_alpha_paper_cmd(root: Path, data_dir: Path, _tg: bool) -> list[str]:
        cmd = [
            py,
            str(root / "scripts/analytics/run_hl_micro_alpha_paper_tick.py"),
            "--state-dir",
            str(data_dir / "paper/hl_micro_alpha_paper"),
            "--snapshot-path",
            str(data_dir / "paper/hl_liq_funding_alpha/snapshot.json"),
            "--settlement-slot-notional-usd",
            os.environ.get("HL_MICRO_ALPHA_SLOT_USD", "6000"),
            "--settlement-target-residual-vol-18m-bps",
            os.environ.get("HL_MICRO_ALPHA_TARGET_RVOL_BPS", "50.0"),
            "--settlement-tier2-slot-scale",
            os.environ.get("HL_MICRO_ALPHA_TIER2_SCALE", "0.60"),
            "--settlement-alo-rt-cost-bps",
            os.environ.get("HL_MICRO_ALPHA_ALO_RT_COST_BPS", "3.0"),
            "--settlement-min-pos-apr-pct",
            os.environ.get("HL_MICRO_ALPHA_MIN_POS_APR_PCT", "50.0"),
            "--settlement-min-net-funding-bps",
            os.environ.get("HL_MICRO_ALPHA_MIN_NET_FUNDING_BPS", "0.5"),
            "--settlement-stop-loss-rvol-mult",
            os.environ.get("HL_MICRO_ALPHA_STOP_LOSS_RVOL_MULT", "2.0"),
            "--settlement-min-post-hour-close-minutes",
            os.environ.get("HL_MICRO_ALPHA_MIN_POST_HOUR_CLOSE_MIN", "5.0"),
            "--settlement-max-spread-bps",
            os.environ.get("HL_MICRO_ALPHA_MAX_SPREAD_BPS", "25.0"),
            "--settlement-spread-ev-mult",
            os.environ.get("HL_MICRO_ALPHA_SPREAD_EV_MULT", "2.0"),
            "--h2-min-wall-usd",
            os.environ.get("HL_MICRO_ALPHA_H2_MIN_WALL_USD", "3000000"),
            "--h2-max-wall-dist-pct",
            os.environ.get("HL_MICRO_ALPHA_H2_MAX_WALL_DIST_PCT", "5.0"),
            "--onchain-snapshot-path",
            str(data_dir / "paper/hl_onchain_events/latest_snapshot.json"),
            "--enforce-entry-window",
        ]
        if _env_flag("HL_MICRO_ALPHA_OI_SCALED_CLIP_GATE", True):
            cmd.append("--oi-scaled-clip-gate")
        else:
            cmd.append("--no-oi-scaled-clip-gate")
        if _env_flag("HL_MICRO_ALPHA_ADAPTIVE_L2_CLIP", True):
            cmd.append("--adaptive-l2-clip")
        else:
            cmd.append("--no-adaptive-l2-clip")
        cmd.extend(
            [
                "--min-adaptive-clip-usd",
                os.environ.get("HL_MICRO_ALPHA_MIN_ADAPTIVE_CLIP_USD", "500"),
                "--min-adaptive-clip-scale",
                os.environ.get("HL_MICRO_ALPHA_MIN_ADAPTIVE_CLIP_SCALE", "0.08"),
                "--maker-alo",
            ]
        )
        if _env_flag("HL_MICRO_ALPHA_ECONOMIC_SPREAD_GATE", True):
            cmd.append("--economic-spread-gate")
        else:
            cmd.append("--no-economic-spread-gate")
        if _env_flag("HL_MICRO_ALPHA_POSITIVE_ONLY", False):
            cmd.append("--settlement-short-positive-funding-only")
        else:
            cmd.append("--allow-negative-funding-settlement")
        if _env_flag("HL_MICRO_ALPHA_H2_BOUNCE_ENABLED", False):
            cmd.append("--h2-bounce-enabled")
        else:
            cmd.append("--no-h2-bounce-enabled")
        return cmd

    def _xsec_alpha_paper_cmd(root: Path, data_dir: Path, _tg: bool) -> list[str]:
        use_rl = _env_flag("HL_XSEC_USE_RL_ENSEMBLE", True)
        cmd = [
            py,
            str(root / "scripts/analytics/run_hl_xsec_alpha_paper_tick.py"),
            "--state-dir",
            str(data_dir / "paper/hl_xsec_alpha_paper"),
            "--report-path",
            str(data_dir / "paper/hl_xsec_alpha_paper/report.md"),
            "--target-gross-leverage",
            os.environ.get("HL_XSEC_ALPHA_GROSS_LEV", "1.8"),
            "--per-leg-margin-leverage",
            os.environ.get("HL_XSEC_ALPHA_MARGIN_LEV", "3.0"),
            "--min-oi-usd",
            os.environ.get("HL_XSEC_ALPHA_MIN_OI_USD", "5000000" if use_rl else "10000000"),
            "--min-day-vol-usd",
            os.environ.get("HL_XSEC_ALPHA_MIN_VOL_USD", "5000000" if use_rl else "10000000"),
            "--max-impact-spread-bps",
            os.environ.get("HL_XSEC_ALPHA_MAX_IMPACT_BPS", "15.0" if use_rl else "12.0"),
            "--rebalance-interval-hours",
            os.environ.get("HL_XSEC_ALPHA_REBAL_HOURS", "2.0"),
            "--funding-shock-weight",
            os.environ.get("HL_XSEC_ALPHA_FSHOCK_WEIGHT", "0.0"),
            "--premium-disloc-weight",
            os.environ.get("HL_XSEC_ALPHA_PDISLOC_WEIGHT", "0.0"),
            "--margin-buffer-share",
            os.environ.get("HL_XS_MARGIN_BUFFER_SHARE", "0.02"),
            "--maker-alo",
        ]
        if use_rl:
            cmd.append("--rl-ensemble")
        return cmd

    def _xs_funding_shock_paper_cmd(root: Path, data_dir: Path, _tg: bool) -> list[str]:
        return [
            py,
            str(root / "scripts/analytics/run_hl_xs_funding_shock_paper_tick.py"),
            "--state-dir",
            str(data_dir / "paper/hl_xs_funding_shock_paper"),
            "--report-path",
            str(data_dir / "paper/hl_xs_funding_shock_paper/report.md"),
            "--target-gross-leverage",
            os.environ.get("HL_XS_FSHOCK_GROSS_LEV", "1.5"),
            "--per-leg-margin-leverage",
            os.environ.get("HL_XS_FSHOCK_MARGIN_LEV", "3.0"),
            "--min-oi-usd",
            os.environ.get("HL_XS_FSHOCK_MIN_OI_USD", "6000000"),
            "--min-day-vol-usd",
            os.environ.get("HL_XS_FSHOCK_MIN_VOL_USD", "5000000"),
            "--max-impact-spread-bps",
            os.environ.get("HL_XS_FSHOCK_MAX_IMPACT_BPS", "12.0"),
            "--rebalance-interval-hours",
            os.environ.get("HL_XS_FSHOCK_REBAL_HOURS", "1.0"),
            "--weight-ema-alpha",
            os.environ.get("HL_XS_FSHOCK_EMA_ALPHA", "0.08"),
            "--rebalance-deadband-frac",
            os.environ.get("HL_XS_FSHOCK_DEADBAND_FRAC", "0.03"),
            "--margin-buffer-share",
            os.environ.get("HL_XS_MARGIN_BUFFER_SHARE", "0.02"),
            "--maker-alo",
        ]

    def _xs_session_vol_paper_cmd(root: Path, data_dir: Path, _tg: bool) -> list[str]:
        return [
            py,
            str(root / "scripts/analytics/run_hl_xs_session_vol_paper_tick.py"),
            "--state-dir",
            str(data_dir / "paper/hl_xs_session_vol_paper"),
            "--report-path",
            str(data_dir / "paper/hl_xs_session_vol_paper/report.md"),
            "--target-gross-leverage",
            os.environ.get("HL_XS_SVOL_GROSS_LEV", "1.5"),
            "--per-leg-margin-leverage",
            os.environ.get("HL_XS_SVOL_MARGIN_LEV", "3.0"),
            "--min-oi-usd",
            os.environ.get("HL_XS_SVOL_MIN_OI_USD", "6000000"),
            "--min-day-vol-usd",
            os.environ.get("HL_XS_SVOL_MIN_VOL_USD", "5000000"),
            "--max-impact-spread-bps",
            os.environ.get("HL_XS_SVOL_MAX_IMPACT_BPS", "12.0"),
            "--rebalance-interval-hours",
            os.environ.get("HL_XS_SVOL_REBAL_HOURS", "4.0"),
            "--weight-ema-alpha",
            os.environ.get("HL_XS_SVOL_EMA_ALPHA", "0.08"),
            "--rebalance-deadband-frac",
            os.environ.get("HL_XS_SVOL_DEADBAND_FRAC", "0.05"),
            "--margin-buffer-share",
            os.environ.get("HL_XS_MARGIN_BUFFER_SHARE", "0.02"),
            "--maker-alo",
            "--dvol-spike-guard",
        ]

    def _xs_clv_pressure_paper_cmd(root: Path, data_dir: Path, _tg: bool) -> list[str]:
        return [
            py,
            str(root / "scripts/analytics/run_hl_xs_clv_pressure_paper_tick.py"),
            "--state-dir",
            str(data_dir / "paper/hl_xs_clv_pressure_paper"),
            "--report-path",
            str(data_dir / "paper/hl_xs_clv_pressure_paper/report.md"),
            "--target-gross-leverage",
            os.environ.get("HL_XS_CLV_GROSS_LEV", "1.25"),
            "--per-leg-margin-leverage",
            os.environ.get("HL_XS_CLV_MARGIN_LEV", "3.0"),
            "--min-oi-usd",
            os.environ.get("HL_XS_CLV_MIN_OI_USD", "6000000"),
            "--min-day-vol-usd",
            os.environ.get("HL_XS_CLV_MIN_VOL_USD", "5000000"),
            "--max-impact-spread-bps",
            os.environ.get("HL_XS_CLV_MAX_IMPACT_BPS", "12.0"),
            "--rebalance-interval-hours",
            os.environ.get("HL_XS_CLV_REBAL_HOURS", "1.0"),
            "--weight-ema-alpha",
            os.environ.get("HL_XS_CLV_EMA_ALPHA", "0.03"),
            "--rebalance-deadband-frac",
            os.environ.get("HL_XS_CLV_DEADBAND_FRAC", "0.06"),
            "--margin-buffer-share",
            os.environ.get("HL_XS_MARGIN_BUFFER_SHARE", "0.02"),
            "--maker-alo",
        ]

    def _xs_funding_vr_paper_cmd(root: Path, data_dir: Path, _tg: bool) -> list[str]:
        return [
            py,
            str(root / "scripts/analytics/run_hl_xs_funding_vr_paper_tick.py"),
            "--state-dir",
            str(data_dir / "paper/hl_xs_funding_vr_paper"),
            "--report-path",
            str(data_dir / "paper/hl_xs_funding_vr_paper/report.md"),
            "--target-gross-leverage",
            os.environ.get("HL_XS_FVR_GROSS_LEV", "1.5"),
            "--per-leg-margin-leverage",
            os.environ.get("HL_XS_FVR_MARGIN_LEV", "3.0"),
            "--min-oi-usd",
            os.environ.get("HL_XS_FVR_MIN_OI_USD", "6000000"),
            "--min-day-vol-usd",
            os.environ.get("HL_XS_FVR_MIN_VOL_USD", "5000000"),
            "--max-impact-spread-bps",
            os.environ.get("HL_XS_FVR_MAX_IMPACT_BPS", "12.0"),
            "--rebalance-interval-hours",
            os.environ.get("HL_XS_FVR_REBAL_HOURS", "1.0"),
            "--weight-ema-alpha",
            os.environ.get("HL_XS_FVR_EMA_ALPHA", "0.025"),
            "--rebalance-deadband-frac",
            os.environ.get("HL_XS_FVR_DEADBAND_FRAC", "0.03"),
            "--margin-buffer-share",
            os.environ.get("HL_XS_MARGIN_BUFFER_SHARE", "0.02"),
            "--maker-alo",
        ]

    def _listing_short_paper_cmd(root: Path, data_dir: Path, _tg: bool) -> list[str]:
        cmd = [
            py,
            str(root / "scripts/analytics/run_hl_listing_short_paper_tick.py"),
            "--state-dir",
            str(data_dir / "paper/hl_listing_short_paper"),
            "--report-path",
            str(data_dir / "paper/hl_listing_short_paper/report.md"),
            "--slot-notional-frac",
            os.environ.get("HL_LISTING_SHORT_SLOT_FRAC", "0.10"),
            "--max-slots",
            os.environ.get("HL_LISTING_SHORT_MAX_SLOTS", "6"),
            "--btc-hedge-beta",
            os.environ.get("HL_LISTING_SHORT_BTC_BETA", "1.5"),
            "--min-first-days-volume-usd",
            os.environ.get("HL_LISTING_SHORT_MIN_VOL_USD", "20000000"),
            "--stop-slippage-bps",
            os.environ.get("HL_LISTING_SHORT_STOP_SLIPPAGE_BPS", "50.0"),
            "--intrahour-candle-interval",
            os.environ.get("HL_LISTING_SHORT_STOP_INTERVAL", "15m"),
            "--max-missing-ticks",
            os.environ.get("HL_LISTING_SHORT_MAX_MISSING_TICKS", "3"),
            "--missing-market-adverse-haircut-pct",
            os.environ.get("HL_LISTING_SHORT_MISSING_HAIRCUT_PCT", "10.0"),
        ]
        if _env_flag("HL_LISTING_SHORT_INTRAHOUR_HIGH_STOP", True):
            cmd.append("--use-intrahour-high-stop")
        else:
            cmd.append("--no-intrahour-high-stop")
        if _env_flag("HL_LISTING_SHORT_IDLE_SWEEP", False):
            cmd.append("--enable-idle-cash-sweep")
        return cmd

    def _promoted_alpha_pool_paper_cmd(root: Path, data_dir: Path, _tg: bool) -> list[str]:
        cmd = [
            py,
            str(root / "scripts/analytics/run_hl_promoted_alpha_pool_tick.py"),
            "--state-dir",
            str(data_dir / "paper/hl_promoted_alpha_pool_paper"),
            "--report-out",
            str(data_dir / "paper/hl_promoted_alpha_pool_paper/report.md"),
            "--target-gross-leverage",
            os.environ.get("HL_PROMOTED_POOL_GROSS_LEV", "1.50"),
            "--rebalance-interval-hours",
            os.environ.get("HL_PROMOTED_POOL_REBAL_HOURS", "1.0"),
        ]
        reg_dir = os.environ.get("HL_PROMOTED_ALPHAS_DIR", "").strip()
        if reg_dir:
            cmd.extend(["--registry-dir", reg_dir])
        return cmd

    def _risk_probe_cmd(root: Path, data_dir: Path, _tg: bool) -> list[str]:
        cmd = [
            py,
            str(root / "scripts/analytics/run_hl_testnet_risk_probe.py"),
            "--hwm-state",
            str(data_dir / "paper/hl_testnet_hwm.json"),
            "--metamodel-state",
            str(data_dir / "paper/hl_metamodel/state.json"),
            "--output-json",
            str(data_dir / "paper/hl_testnet_risk/latest.json"),
        ]
        cap_loss = os.environ.get("HL_TESTNET_MAX_CAPITAL_LOSS_PCT", "").strip()
        if cap_loss:
            cmd.extend(["--max-capital-loss-pct", cap_loss])
        return cmd

    try:
        cal_sec = int(float(os.environ.get("HL_MM_CALIBRATION_SEC", "300").strip() or "300"))
    except ValueError:
        cal_sec = 300
    mm_cal_timeout_s = max(480, cal_sec + 180)

    four_hour = (0, 4, 8, 12, 16, 20)
    two_hour = (0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22)
    ap_hourly = _env_flag("HL_AUTOPILOT_HOURLY", False)
    stress_hourly = _env_flag("HL_STRESS_SCANNERS_HOURLY", False)
    return [
        JobSpec(
            name="onchain_events",
            description="H2 Whale Liq + H4 HyperEVM + H6 Funding Regime + HLP PnL (15m)",
            cron_expr="*/15 * * * *",
            minutes=(0, 15, 30, 45),
            hours=None,
            timeout_s=300,
            readonly=True,
            bootstrap_eligible=True,
            build_command=_onchain_cmd,
            is_enabled=_default_enabled,
            has_required_credentials=_default_enabled,
        ),
        JobSpec(
            name="market_snapshot",
            description="Hyperliquid L2 + predicted fundings snapshot (hourly :50)",
            cron_expr="50 * * * *",
            minutes=(50,),
            hours=None,
            timeout_s=180,
            readonly=True,
            bootstrap_eligible=False,
            build_command=_snapshot_cmd,
            is_enabled=_default_enabled,
            has_required_credentials=_default_enabled,
        ),
        JobSpec(
            name="metamodel_paper",
            description="HL x Bybit Metamodel L2 Paper Tick (4h :05, opt-in via HL_ENABLE_METAMODEL_PAPER)",
            cron_expr="5 */4 * * *",
            minutes=(5,),
            hours=four_hour,
            timeout_s=360,
            readonly=True,
            bootstrap_eligible=False,
            build_command=_metamodel_cmd,
            is_enabled=_metamodel_enabled,
            has_required_credentials=_default_enabled,
        ),
        JobSpec(
            name="testnet_executor",
            description="Hyperliquid Testnet ALO Rebalance Executor (4h :10, opt-in)",
            cron_expr="10 */4 * * *",
            minutes=(10,),
            hours=four_hour,
            timeout_s=300,
            readonly=False,
            bootstrap_eligible=False,
            build_command=_testnet_exec_cmd,
            is_enabled=_testnet_exec_enabled,
            has_required_credentials=_testnet_exec_creds,
            ledger_lock_name="testnet_executor",
            plane="execution",
        ),
        JobSpec(
            name="testnet_orphan_watchdog",
            description="Hyperliquid Testnet Orphan & Delta Watchdog (15m reduce-only, opt-in)",
            cron_expr="7,22,37,52 * * * *",
            minutes=(7, 22, 37, 52),
            hours=None,
            timeout_s=120,
            readonly=False,
            bootstrap_eligible=False,
            build_command=_testnet_watchdog_cmd,
            is_enabled=_testnet_exec_enabled,
            has_required_credentials=_testnet_exec_creds,
            ledger_lock_name="testnet_executor",
            plane="execution",
        ),
        JobSpec(
            name="cex_dex_paper",
            description="HL x OKX/Bybit/Binance Multi-Venue Paper Tick (30m :19,:49)",
            cron_expr="19,49 * * * *",
            minutes=(19, 49),
            hours=None,
            timeout_s=240,
            readonly=True,
            bootstrap_eligible=True,
            build_command=_cex_dex_paper_cmd,
            is_enabled=_default_enabled,
            has_required_credentials=_default_enabled,
            ledger_lock_name="cex_dex_paper",
        ),
        JobSpec(
            name="cross_dex_paper",
            description="HL x Lighter/Extended Dual-Leg Paper Tick (30m :22,:52)",
            cron_expr="22,52 * * * *",
            minutes=(22, 52),
            hours=None,
            timeout_s=240,
            readonly=True,
            bootstrap_eligible=True,
            build_command=_cross_dex_paper_cmd,
            is_enabled=_default_enabled,
            has_required_credentials=_default_enabled,
            ledger_lock_name="cross_dex_paper",
        ),
        JobSpec(
            name="frontier_persistence",
            description="HIP-3 + Pendle Boros + HyperEVM Yield Stack Persistence (30m :20,:50)",
            cron_expr="20,50 * * * *",
            minutes=(20, 50),
            hours=None,
            timeout_s=240,
            readonly=True,
            bootstrap_eligible=True,
            build_command=_frontier_cmd,
            is_enabled=_default_enabled,
            has_required_credentials=_default_enabled,
        ),
        JobSpec(
            name="hip3_paper",
            description="HIP-3 Cross-Builder Split-Margin L2 Paper Tracker (30m :24,:54)",
            cron_expr="24,54 * * * *",
            minutes=(24, 54),
            hours=None,
            timeout_s=240,
            readonly=True,
            bootstrap_eligible=True,
            build_command=_hip3_paper_cmd,
            is_enabled=_default_enabled,
            has_required_credentials=_default_enabled,
            ledger_lock_name="hip3_paper",
        ),
        JobSpec(
            name="cross_dex_scan",
            description="5-DEX Funding & L2 Depth Opportunity Scan (30m :25,:55)",
            cron_expr="25,55 * * * *",
            minutes=(25, 55),
            hours=None,
            timeout_s=240,
            readonly=True,
            bootstrap_eligible=True,
            build_command=_cross_dex_scan_cmd,
            is_enabled=_default_enabled,
            has_required_credentials=_default_enabled,
        ),
        JobSpec(
            name="spot_perp_paper",
            description="HyperCore Native Spot+Perp Funding Arb + 15% HLP Paper Tick (30m :27,:57)",
            cron_expr="27,57 * * * *",
            minutes=(27, 57),
            hours=None,
            timeout_s=240,
            readonly=True,
            bootstrap_eligible=True,
            build_command=_spot_perp_paper_cmd,
            is_enabled=_default_enabled,
            has_required_credentials=_default_enabled,
            ledger_lock_name="spot_perp_paper",
        ),
        JobSpec(
            name="stat_arb_paper",
            description="Zero-Beta HyperCore Pairs Mean-Reversion Stat-Arb Paper Tick (hourly :29)",
            cron_expr="29 * * * *",
            minutes=(29,),
            hours=None,
            timeout_s=120,
            readonly=True,
            bootstrap_eligible=True,
            build_command=_stat_arb_paper_cmd,
            is_enabled=_default_enabled,
            has_required_credentials=_default_enabled,
            ledger_lock_name="stat_arb_paper",
        ),
        JobSpec(
            name="stat_arb_exit_monitor",
            description="Fast 15m Stat-Arb --exit-only MFE Partial-TP & Stop Monitor (:14, :44, :59)",
            cron_expr="14,44,59 * * * *",
            minutes=(14, 44, 59),
            hours=None,
            timeout_s=90,
            readonly=True,
            bootstrap_eligible=False,
            build_command=_stat_arb_exit_monitor_cmd,
            is_enabled=_default_enabled,
            has_required_credentials=_default_enabled,
            ledger_lock_name="stat_arb_paper",
            plane="execution",
        ),
        JobSpec(
            name="hlp_delta_hedge",
            description="HLP Vault Live Net Directional Delta-Hedge Analyzer (4h :31)",
            cron_expr="31 */4 * * *",
            minutes=(31,),
            hours=four_hour,
            timeout_s=90,
            readonly=True,
            bootstrap_eligible=True,
            build_command=_hlp_delta_hedge_cmd,
            is_enabled=_default_enabled,
            has_required_credentials=_default_enabled,
        ),
        JobSpec(
            name="mm_paper_queue",
            description="Passive Avellaneda-Stoikov MM L2 Paper Queue Tick (15m :11)",
            cron_expr="11-59/15 * * * *",
            minutes=(11, 26, 41, 56),
            hours=None,
            timeout_s=180,
            readonly=True,
            bootstrap_eligible=True,
            build_command=_mm_paper_queue_cmd,
            is_enabled=_default_enabled,
            has_required_credentials=_default_enabled,
            plane="execution",
        ),
        JobSpec(
            name="hyperevm_defi_scan",
            description="HyperEVM Chain 999 L1Read + V3 Depth + HLP Scan (1h :32)"
            if stress_hourly
            else "HyperEVM Chain 999 L1Read + V3 Depth + HLP Scan (4h :32)",
            cron_expr="32 * * * *" if stress_hourly else "32 */4 * * *",
            minutes=(32,),
            hours=None if stress_hourly else four_hour,
            timeout_s=240,
            readonly=True,
            bootstrap_eligible=True,
            build_command=_hyperevm_cmd,
            is_enabled=_default_enabled,
            has_required_credentials=_default_enabled,
        ),
        JobSpec(
            name="liq_funding_alpha",
            description="H2 Whale Liquidation Clusters & :00 Funding Microstructure (1h :35)"
            if stress_hourly
            else "H2 Whale Liquidation Clusters & :00 Funding Microstructure (4h :35)",
            cron_expr="35 * * * *" if stress_hourly else "35 */4 * * *",
            minutes=(35,),
            hours=None if stress_hourly else four_hour,
            timeout_s=240,
            readonly=True,
            bootstrap_eligible=True,
            build_command=_liq_funding_cmd,
            is_enabled=_default_enabled,
            has_required_credentials=_default_enabled,
        ),
        JobSpec(
            name="carry_risk_monitor",
            description="Fast 30m Carry Sleeves --exit-only Risk Monitor (:12, :42)",
            cron_expr="12,42 * * * *",
            minutes=(12, 42),
            hours=None,
            timeout_s=300,
            readonly=True,
            bootstrap_eligible=False,
            build_command=_carry_risk_monitor_cmd,
            is_enabled=_default_enabled,
            has_required_credentials=_default_enabled,
            plane="execution",
        ),
        JobSpec(
            name="autopilot_allocator",
            description="Neutral Autopilot Multi-Strategy Allocator + <=5% Crisis-CTA (1h :40)"
            if ap_hourly
            else "Neutral Autopilot Multi-Strategy Allocator + <=5% Crisis-CTA (4h :40)",
            cron_expr="40 * * * *" if ap_hourly else "40 */4 * * *",
            minutes=(40,),
            hours=None if ap_hourly else four_hour,
            timeout_s=180,
            readonly=True,
            bootstrap_eligible=True,
            build_command=_autopilot_cmd,
            is_enabled=_default_enabled,
            has_required_credentials=_default_enabled,
        ),
        JobSpec(
            name="mm_calibration",
            description="Avellaneda-Stoikov Empirical Kappa WS Calibration (2h :18)",
            cron_expr="18 */2 * * *",
            minutes=(18,),
            hours=two_hour,
            timeout_s=mm_cal_timeout_s,
            readonly=True,
            bootstrap_eligible=True,
            build_command=_mm_calibration_cmd,
            is_enabled=_default_enabled,
            has_required_credentials=_default_enabled,
        ),
        JobSpec(
            name="boros_paper",
            description="Pendle Boros Long/Short YU Fixed-vs-Floating Paper Sleeve (hourly :23)",
            cron_expr="23 * * * *",
            minutes=(23,),
            hours=None,
            timeout_s=120,
            readonly=True,
            bootstrap_eligible=True,
            build_command=_boros_paper_cmd,
            is_enabled=_default_enabled,
            has_required_credentials=_default_enabled,
        ),
        JobSpec(
            name="micro_alpha_paper",
            description=":00 Settlement (:56:30 pre-settlement entry -> :01/:05/:15:00 intrahour SL/close, BTC/ETH beta-hedged) & H2 Liq-Wall Bounce (:56:30,:01:00,:05:00,:15:00)",
            cron_expr="1,5,15,56 * * * *",
            minutes=(1, 5, 15, 56),
            hours=None,
            timeout_s=120,
            readonly=True,
            bootstrap_eligible=True,
            build_command=_micro_alpha_paper_cmd,
            is_enabled=_default_enabled,
            has_required_credentials=_default_enabled,
            minute_seconds=((1, 0), (5, 0), (15, 0), (56, 30)),
            minute_max_catchup_lag_s=((56, 180), (1, 90), (5, 90)),
            plane="execution",
        ),
        JobSpec(
            name="xsec_alpha_paper",
            description="Ultra-Liquid HyperCore 24h BTC-Residual Reversal + Dislocation Paper Sleeve (hourly :34, 2h rebal)",
            cron_expr="34 * * * *",
            minutes=(34,),
            hours=None,
            timeout_s=180,
            readonly=True,
            bootstrap_eligible=True,
            build_command=_xsec_alpha_paper_cmd,
            is_enabled=_default_enabled,
            has_required_credentials=_default_enabled,
            ledger_lock_name="xsec_alpha_paper",
        ),
        JobSpec(
            name="xs_funding_shock_paper",
            description="HyperCore LIQ30 Cross-Sectional Funding-Shock Dispersion Paper Sleeve (hourly :03, zero-phase EMA)",
            cron_expr="3 * * * *",
            minutes=(3,),
            hours=None,
            timeout_s=180,
            readonly=True,
            bootstrap_eligible=True,
            build_command=_xs_funding_shock_paper_cmd,
            is_enabled=_default_enabled,
            has_required_credentials=_default_enabled,
            ledger_lock_name="xs_funding_shock_paper",
        ),
        JobSpec(
            name="xs_session_vol_paper",
            description="HyperCore LIQ30 US-Session Momentum + Vol-Surge Dispersion Paper Sleeve (hourly :11, EMA 0.04, DVOL guard)",
            cron_expr="11 * * * *",
            minutes=(11,),
            hours=None,
            timeout_s=180,
            readonly=True,
            bootstrap_eligible=True,
            build_command=_xs_session_vol_paper_cmd,
            is_enabled=_default_enabled,
            has_required_credentials=_default_enabled,
            ledger_lock_name="xs_session_vol_paper",
        ),
        JobSpec(
            name="xs_clv_pressure_paper",
            description="HyperCore LIQ30 14d CLV Bar-Pressure Dispersion Paper Sleeve (hourly :06, EMA 0.06)",
            cron_expr="6 * * * *",
            minutes=(6,),
            hours=None,
            timeout_s=180,
            readonly=True,
            bootstrap_eligible=True,
            build_command=_xs_clv_pressure_paper_cmd,
            is_enabled=_default_enabled,
            has_required_credentials=_default_enabled,
            ledger_lock_name="xs_clv_pressure_paper",
        ),
        JobSpec(
            name="xs_funding_vr_paper",
            description="HyperCore LIQ30 30d Funding-Vol + 14d Variance-Ratio Paper Sleeve (hourly :16, EMA 0.04)",
            cron_expr="16 * * * *",
            minutes=(16,),
            hours=None,
            timeout_s=180,
            readonly=True,
            bootstrap_eligible=True,
            build_command=_xs_funding_vr_paper_cmd,
            is_enabled=_default_enabled,
            has_required_credentials=_default_enabled,
            ledger_lock_name="xs_funding_vr_paper",
        ),
        JobSpec(
            name="listing_short_paper",
            description="New-Listing Short Paper Sleeve (BTC-beta 1.5 hedged, >=$20M day-0..1 volume gate, hourly :38)",
            cron_expr="38 * * * *",
            minutes=(38,),
            hours=None,
            timeout_s=180,
            readonly=True,
            bootstrap_eligible=True,
            build_command=_listing_short_paper_cmd,
            is_enabled=_default_enabled,
            has_required_credentials=_default_enabled,
            ledger_lock_name="listing_short_paper",
        ),
        JobSpec(
            name="promoted_alpha_pool_paper",
            description="Daily-Replenished Promoted Neutral Alpha Pool Paper Sleeve (8-feat sandboxed ensemble, hourly :12)",
            cron_expr="12 * * * *",
            minutes=(12,),
            hours=None,
            timeout_s=300,
            readonly=True,
            bootstrap_eligible=True,
            build_command=_promoted_alpha_pool_paper_cmd,
            is_enabled=_default_enabled,
            has_required_credentials=_default_enabled,
            ledger_lock_name="promoted_alpha_pool_paper",
            plane="batch",
        ),
        JobSpec(
            name="settlement_study",
            description=":00 Hourly Funding Settlement OOS Study Refresh (daily 05:34 UTC)",
            cron_expr="34 5 * * *",
            minutes=(34,),
            hours=(5,),
            # ~35 coins x (5,000-bar candles + ~3 funding pages) ~ 8.5k info weight, paced at
            # 900 weight/min to stay under Hyperliquid's per-IP limit -> ~10 min of collection.
            timeout_s=1500,
            readonly=True,
            bootstrap_eligible=True,
            build_command=_settlement_study_cmd,
            is_enabled=_default_enabled,
            has_required_credentials=_default_enabled,
            retries=0,
        ),
        JobSpec(
            name="testnet_attribution",
            description="4h Testnet Post-Trade Attribution, Margin/Liq & Quota Audit (4h :22)",
            cron_expr="22 */4 * * *",
            minutes=(22,),
            hours=four_hour,
            timeout_s=240,
            readonly=True,
            bootstrap_eligible=True,
            build_command=_attribution_cmd,
            is_enabled=_testnet_attr_enabled,
            has_required_credentials=_testnet_attr_enabled,
        ),
        JobSpec(
            name="testnet_risk_probe",
            description="Read-only Testnet live equity/drawdown/orphan & mark-vs-oracle risk probe (15m :02)",
            cron_expr="2-59/15 * * * *",
            minutes=(2, 17, 32, 47),
            hours=None,
            timeout_s=90,
            readonly=True,
            bootstrap_eligible=True,
            build_command=_risk_probe_cmd,
            is_enabled=_testnet_attr_enabled,
            has_required_credentials=_testnet_attr_enabled,
            plane="execution",
        ),
        JobSpec(
            name="testnet_reconciliation",
            description="Read-only Testnet ledger-vs-exchange reconciliation monitor (15m :09)",
            cron_expr="9-59/15 * * * *",
            minutes=(9, 24, 39, 54),
            hours=None,
            timeout_s=60,
            readonly=True,
            bootstrap_eligible=True,
            build_command=_reconciliation_cmd,
            is_enabled=_testnet_attr_enabled,
            has_required_credentials=_testnet_attr_enabled,
            plane="execution",
        ),
    ]


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        tmp.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
        tmp.replace(path)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)


def _fmt_next_run_utc(dt: datetime) -> str:
    return dt.strftime("%Y-%m-%d %H:%M:%S UTC") if dt.second > 0 else dt.strftime("%Y-%m-%d %H:%M UTC")


def _parse_status_utc(raw: object) -> datetime | None:
    if not isinstance(raw, str) or not raw.strip():
        return None
    s = raw.strip()
    for fmt in ("%Y-%m-%d %H:%M:%S UTC", "%Y-%m-%d %H:%M UTC"):
        try:
            return datetime.strptime(s, fmt).replace(tzinfo=timezone.utc)
        except ValueError:
            continue
    try:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except ValueError:
        return None


def format_worker_alert_rich_html(
    *,
    job: JobSpec,
    recovered: bool,
    exit_code: int,
    duration_s: float,
    attempts: int,
    last_error: str | None,
    build_sha: str,
    observed_at_utc: str,
) -> str:
    """Format a concise Telegram Rich HTML operational alert for worker job failure or recovery."""
    icon = "🟢" if recovered else "🚨"
    title = f"hl-worker: восстановлен {job.name}" if recovered else f"hl-worker: сбой {job.name}"
    err_html = (
        f"<p><b>Ошибка:</b> <code>{html.escape(last_error[:240])}</code></p>"
        if (not recovered and last_error)
        else ""
    )
    return (
        f"<h1>{icon} {html.escape(title)}</h1>"
        f"<p><b>Время:</b> {html.escape(observed_at_utc)} · <b>SHA:</b> <code>{html.escape(build_sha[:12])}</code><br>"
        f"<b>Расписание:</b> <code>{html.escape(job.cron_expr)}</code> · "
        f"<b>Exit code:</b> <code>{exit_code}</code> · "
        f"<b>Попыток:</b> {attempts} · <b>Время:</b> {duration_s:.1f}s</p>"
        f"{err_html}"
        "<footer>Автоматический watchdog hl_quant.scheduler (1ч cooldown на повторные алерты)</footer>"
    )


def _xs_meta_combiner_cmd(root: Path, data_dir: Path, _tg: bool) -> list[str]:
    cmd = [
        sys.executable,
        str(root / "scripts" / "analytics" / "run_hl_xs_meta_combiner_tick.py"),
        "--data-root",
        str(data_dir / "paper"),
    ]
    if _env_flag("HL_XS_META_INCLUDE_PROMOTED_POOL", True):
        cmd.append("--include-promoted-pool")
    else:
        cmd.append("--no-include-promoted-pool")
    if _env_flag("HL_XS_REALISTIC_ALO_FILL", True):
        cmd.append("--realistic-alo-fill")
    else:
        cmd.append("--no-realistic-alo-fill")
    return cmd


def _unified_portfolio_shadow_cmd(root: Path, data_dir: Path, _tg: bool) -> list[str]:
    return [
        sys.executable,
        str(root / "scripts" / "analytics" / "run_hl_unified_portfolio_tick.py"),
        "--data-root",
        str(data_dir / "paper"),
    ]


def _shadow_runner_eval_cmd(root: Path, data_dir: Path, _tg: bool) -> list[str]:
    return [
        sys.executable,
        str(root / "scripts" / "analytics" / "run_hl_shadow_tick.py"),
        "--data-root",
        str(data_dir / "paper"),
    ]


_XS_INDIVIDUAL_JOB_NAMES: frozenset[str] = frozenset(
    {
        "xsec_alpha_paper",
        "xs_funding_shock_paper",
        "xs_session_vol_paper",
        "xs_clv_pressure_paper",
        "xs_funding_vr_paper",
    }
)

_CANONICAL_JOB_ORDER_CACHE: dict[str, int] | None = None


def _canonical_job_order() -> dict[str, int]:
    """Return deterministic canonical rank for scheduled jobs (used across multi-plane merges)."""
    global _CANONICAL_JOB_ORDER_CACHE
    if _CANONICAL_JOB_ORDER_CACHE is None:
        names = [j.name for j in build_job_specs()]
        for extra in ("xs_meta_combiner", "unified_portfolio_shadow", "shadow_runner_eval"):
            if extra not in names:
                names.append(extra)
        _CANONICAL_JOB_ORDER_CACHE = {name: idx for idx, name in enumerate(names)}
    return _CANONICAL_JOB_ORDER_CACHE


def _apply_optional_v2_scheduler_jobs(jobs: list[JobSpec]) -> list[JobSpec]:
    """Apply opt-in Architecture v2.2 scheduler options without altering default 32-job build_job_specs()."""
    out = list(jobs)
    if _env_flag("HL_USE_XS_META_COMBINER", False):
        drop_xs = set(_XS_INDIVIDUAL_JOB_NAMES)
        if _env_flag("HL_XS_META_INCLUDE_PROMOTED_POOL", True):
            drop_xs.add("promoted_alpha_pool_paper")
        out = [j for j in out if j.name not in drop_xs]
        out.append(
            JobSpec(
                name="xs_meta_combiner",
                description="Synchronous 6-sleeve XS Meta-Combiner (shared fetch + internal crossing + FactorStore betas)",
                cron_expr="5 * * * *",
                minutes=(5,),
                hours=tuple(range(24)),
                timeout_s=300.0,
                readonly=True,
                bootstrap_eligible=True,
                build_command=_xs_meta_combiner_cmd,
                is_enabled=_default_enabled,
                has_required_credentials=_default_enabled,
                plane="batch",
            )
        )
    if _env_flag("HL_ENABLE_V2_SHADOW_JOBS", False):
        out.append(
            JobSpec(
                name="unified_portfolio_shadow",
                description="v2.2 Shadow Unified Portfolio Optimizer + Central Treasury tick (15m)",
                cron_expr="*/15 * * * *",
                minutes=(0, 15, 30, 45),
                hours=tuple(range(24)),
                timeout_s=120.0,
                readonly=True,
                bootstrap_eligible=True,
                build_command=_unified_portfolio_shadow_cmd,
                is_enabled=_default_enabled,
                has_required_credentials=_default_enabled,
                plane="batch",
            )
        )
        out.append(
            JobSpec(
                name="shadow_runner_eval",
                description="v2.2 ShadowRunner + ForwardJudgePromoter dry-run evaluation (30m)",
                cron_expr="7,37 * * * *",
                minutes=(7, 37),
                hours=tuple(range(24)),
                timeout_s=120.0,
                readonly=True,
                bootstrap_eligible=True,
                build_command=_shadow_runner_eval_cmd,
                is_enabled=_default_enabled,
                has_required_credentials=_default_enabled,
                plane="batch",
            )
        )
    return out


class WorkerScheduler:
    """UTC scheduler executing isolated subprocess ticks with non-overlapping per-job concurrency."""

    DEFAULT_JOB_DEPENDENCIES: dict[str, tuple[str | tuple[str, ...], float]] = {
        "testnet_executor": (("stat_arb_paper", "metamodel_paper"), 750.0),
        "hip3_paper": ("frontier_persistence", 510.0),
        "autopilot_allocator": (
            (
                "spot_perp_paper",
                "cross_dex_paper",
                "cex_dex_paper",
                "stat_arb_paper",
                "hip3_paper",
                "metamodel_paper",
                "xs_meta_combiner",
                "boros_paper",
                "frontier_persistence",
            ),
            750.0,
        ),
    }

    def __init__(
        self,
        *,
        root_dir: Path = ROOT_DIR,
        data_dir: Path | None = None,
        jobs: list[JobSpec] | None = None,
        telegram_enabled: bool | None = None,
        runner: Callable[[list[str], dict[str, str], int], int] | None = None,
        max_workers: int = 8,
        readonly_retries: int = 1,
        readonly_retry_delay_s: float = 15.0,
        alert_cooldown_s: float = 3600.0,
        alert_sender: Callable[[str], Any] | None = None,
        dependency_wait_s: dict[str, Any] | None = None,
        dependency_poll_s: float = 0.25,
        startup_catchup_minutes: int | None = None,
        single_job_mode: str | None = None,
        plane: str | None = None,
        inprocess_fast_jobs: bool | None = None,
        counterfactual_evaluator: Callable[[Path], dict[str, Any]] | None = None,
    ) -> None:
        self.root_dir = Path(root_dir)
        self.data_dir = Path(
            data_dir if data_dir is not None else os.environ.get("HL_DATA_DIR", str(self.root_dir / "data"))
        )
        self.paper_dir = self.data_dir / "paper"
        self.status_path = self.paper_dir / "hl_worker_status.json"
        self.status_lock_path = self.paper_dir / "hl_worker_status.lock"
        # Append-only per-run ledger feeding the Live Desk "Activity Log" (`/api/v1/activity`).
        self.runs_log_path = self.paper_dir / "hl_worker_runs.jsonl"
        self.runs_log_lock_path = self.paper_dir / "hl_worker_runs.lock"
        env_cfg_root = self.root_dir / "config"
        self.env_profile_name, self.env_profile = _load_scheduler_env_profile(
            config_root=env_cfg_root if (env_cfg_root / "envs").is_dir() else None
        )
        env_plane = os.environ.get("HL_WORKER_PLANE", "").strip().lower()
        profile_plane = (
            str(self.env_profile.get("worker_plane") or "").strip().lower()
            if self.env_profile is not None
            else ""
        )
        eff_plane = (
            (plane.strip().lower() if plane is not None else "")
            or env_plane
            or profile_plane
            or "all"
        )
        if eff_plane not in VALID_WORKER_PLANES:
            raise ValueError(f"Invalid worker plane {eff_plane!r}; expected one of {VALID_WORKER_PLANES}")
        self.plane = eff_plane
        if jobs is not None:
            self.jobs = filter_jobs_by_plane(jobs, plane=eff_plane) if plane is not None else list(jobs)
        else:
            self.jobs = filter_jobs_by_plane(_apply_optional_v2_scheduler_jobs(build_job_specs()), plane=eff_plane)
        self.max_workers = max(1, int(max_workers))
        self.readonly_retries = max(0, int(readonly_retries))
        self.readonly_retry_delay_s = max(0.0, float(readonly_retry_delay_s))
        self.alert_cooldown_s = max(0.0, float(alert_cooldown_s))
        self._alert_sender = alert_sender
        self._job_dependencies = (
            dict(dependency_wait_s) if dependency_wait_s is not None else dict(self.DEFAULT_JOB_DEPENDENCIES)
        )
        if dependency_wait_s is None and "testnet_executor" in self._job_dependencies:
            eff_te_src = (
                os.environ.get("HL_TESTNET_SIGNAL_SOURCE", "xs_funding_shock+xs_funding_vr+micro_alpha").strip().lower()
                or "xs_funding_shock+xs_funding_vr+micro_alpha"
            )
            if "xs_funding" in eff_te_src or "micro_alpha" in eff_te_src or eff_te_src == "xs_core":
                base_deps, wait_budget = self._job_dependencies["testnet_executor"]
                dep_tuple = (base_deps,) if isinstance(base_deps, str) else tuple(base_deps)
                extra_deps = (
                    "xs_meta_combiner",
                    "xs_funding_shock_paper",
                    "xs_funding_vr_paper",
                    "micro_alpha_paper",
                )
                self._job_dependencies["testnet_executor"] = (
                    dep_tuple + tuple(d for d in extra_deps if d not in dep_tuple),
                    wait_budget,
                )
        self._dependency_poll_s = max(0.01, float(dependency_poll_s))
        self._single_job_mode = single_job_mode
        # On (re)start, run each job's latest slot from the last N minutes that it has not started
        # yet, so a deploy at e.g. :37 does not silently skip a 4-hourly paper/autopilot tick.
        self.startup_catchup_minutes = max(
            0,
            int(
                startup_catchup_minutes
                if startup_catchup_minutes is not None
                else _env_float("HL_WORKER_STARTUP_CATCHUP_MIN", 20.0)
            ),
        )
        self._last_started_dt: dict[str, datetime] = {}
        self._last_failure_alert_mono: dict[str, float] = {}
        self._last_failure_alert_dt: dict[str, datetime] = {}
        self._alerted_failed_jobs: set[str] = set()
        self._queued_or_running: dict[str, int] = {}
        self._thread_local = threading.local()
        has_tg_token = bool(
            os.environ.get("TELEGRAM_SIGNAL_BOT_TOKEN", "").strip()
            or os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
        )
        has_tg_chat = bool(
            os.environ.get("TELEGRAM_SIGNAL_CHAT_ID", "").strip()
            or os.environ.get("TELEGRAM_CHAT_ID", "").strip()
        )
        self.telegram_enabled = (
            telegram_enabled
            if telegram_enabled is not None
            else (_env_flag("HL_TELEGRAM_ENABLED", True) and has_tg_token and has_tg_chat)
        )
        self._runner = runner or self._subprocess_runner
        self.started_at_utc = datetime.now(tz=timezone.utc)
        self._stop_event = threading.Event()
        self._status_lock = threading.Lock()
        self._runs_log_lock = threading.Lock()
        self._procs_lock = threading.Lock()
        self._active_procs: set[subprocess.Popen[Any]] = set()
        self._job_locks: dict[str, threading.Lock] = {j.name: threading.Lock() for j in self.jobs}
        self._ledger_locks: dict[str, threading.Lock] = {
            j.ledger_lock_name: threading.Lock()
            for j in self.jobs
            if j.ledger_lock_name
        }
        self._state: dict[str, dict[str, Any]] = {}
        self._last_slot_run: dict[str, str] = {}
        self._last_checked_minute: datetime | None = None
        self._flock_skips_total: int = 0
        self._counterfactual_lock = threading.Lock()
        self._counterfactual_evaluator = counterfactual_evaluator
        self.inprocess_fast_jobs_enabled = (
            bool(inprocess_fast_jobs)
            if inprocess_fast_jobs is not None
            else _env_flag("HL_SCHEDULER_INPROCESS_FAST_JOBS", False)
        )
        self._inprocess_runner: InProcessLoopRunner | None = (
            InProcessLoopRunner(
                data_dir=self.paper_dir,
                plane="execution" if self.plane == "execution" else self.plane,
                alert_sender=(self._dispatch_alert_html if self.telegram_enabled else None),
                alert_cooldown_s=self.alert_cooldown_s,
            )
            if (self.inprocess_fast_jobs_enabled and self.plane in {"execution", "all"})
            else None
        )
        self._load_existing_state()

    def _load_existing_state(self) -> None:
        existing: dict[str, dict[str, Any]] = {}
        if self.status_path.is_file():
            try:
                raw = json.loads(self.status_path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    raw_planes = raw.get("planes")
                    if self.plane != "all" and isinstance(raw_planes, dict) and isinstance(raw_planes.get(self.plane), dict):
                        self._flock_skips_total = max(0, int(raw_planes[self.plane].get("flock_skips_total", 0) or 0))
                    elif self.plane == "all":
                        self._flock_skips_total = max(0, int(raw.get("flock_skips_total", 0) or 0))
                    for item in raw.get("jobs") or []:
                        if isinstance(item, dict) and item.get("name"):
                            existing[str(item["name"])] = item
            except Exception:
                pass
        now = datetime.now(tz=timezone.utc)
        for job in self.jobs:
            enabled, reason = job.is_enabled()
            prev = existing.get(job.name, {})
            prev_state = str(prev.get("state") or "")
            prev_rc = prev.get("last_exit_code")
            if not enabled:
                restored_state = "disabled"
            elif prev_state == "running":
                # A job persisted as "running" was SIGKILLed / crashed before finishing its slot:
                # restore as "interrupted" (never "ok") so startup catch-up re-runs read-only jobs.
                restored_state = "interrupted"
            elif prev_state in {"ok", "failed", "interrupted"}:
                restored_state = prev_state
            elif prev_rc == 0:
                restored_state = "ok"
            elif prev_rc is not None:
                restored_state = "failed"
            else:
                restored_state = "idle"
            last_started = prev.get("last_started_at_utc")
            if restored_state == "interrupted" and job.readonly:
                # A read-only/paper job killed mid-flight by worker shutdown never finished its slot:
                # leave ``_last_slot_run`` clear and mark run history earlier than any catch-up slot so
                # ``collect_due_jobs`` re-runs the interrupted slot on startup instead of stranding it.
                self._last_started_dt[job.name] = datetime.min.replace(tzinfo=timezone.utc)
            elif isinstance(last_started, str) and len(last_started) >= 16:
                # Hydrate in-memory slot guard so a container restart inside a scheduled UTC slot
                # never executes `testnet_executor` or already-completed paper ledgers a second time,
                # while preserving second-level precision for sub-minute slots (e.g. :56:30) so an
                # earlier manual/bootstrap run between :56:00 and :56:29 never suppresses :56:30.
                parsed_started: datetime | None = None
                if len(last_started) >= 19:
                    try:
                        parsed_started = datetime.strptime(
                            last_started[:19], "%Y-%m-%d %H:%M:%S"
                        ).replace(tzinfo=timezone.utc)
                        self._last_started_dt[job.name] = parsed_started
                    except ValueError:
                        parsed_started = None
                if parsed_started is not None:
                    target_sec = job.second_for_minute(parsed_started.minute)
                    if target_sec > 0:
                        if parsed_started.second >= target_sec:
                            self._last_slot_run[job.name] = parsed_started.replace(
                                second=target_sec, microsecond=0
                            ).strftime("%Y-%m-%d %H:%M:%S")
                    else:
                        self._last_slot_run[job.name] = parsed_started.strftime("%Y-%m-%d %H:%M")
                else:
                    self._last_slot_run[job.name] = last_started[:16]
            prior_alerted = bool(prev["alerted_failed"]) if "alerted_failed" in prev else (restored_state == "failed")
            if prior_alerted and enabled:
                self._alerted_failed_jobs.add(job.name)
            prev_alert_utc = prev.get("last_failure_alert_utc")
            parsed_alert_dt = _parse_status_utc(prev_alert_utc)
            if parsed_alert_dt is not None:
                self._last_failure_alert_dt[job.name] = parsed_alert_dt
            self._state[job.name] = {
                "name": job.name,
                "description": job.description,
                "cron_expr": job.cron_expr,
                "plane": job.plane,
                "readonly": job.readonly,
                "enabled": enabled,
                "status_reason": reason,
                "state": restored_state,
                "last_started_at_utc": prev.get("last_started_at_utc"),
                "last_finished_at_utc": prev.get("last_finished_at_utc"),
                "last_exit_code": prev.get("last_exit_code"),
                "last_duration_s": prev.get("last_duration_s"),
                "last_error": prev.get("last_error"),
                "runs_ok": int(prev.get("runs_ok", 0)),
                "runs_failed": int(prev.get("runs_failed", 0)),
                "alerted_failed": job.name in self._alerted_failed_jobs,
                "last_failure_alert_utc": prev_alert_utc if isinstance(prev_alert_utc, str) else None,
                "next_run_utc": _fmt_next_run_utc(job.next_run_utc(now)),
            }

    @staticmethod
    def _signal_process_group(proc: subprocess.Popen[Any], sig: int) -> None:
        if proc.poll() is not None:
            return
        try:
            if hasattr(os, "killpg"):
                os.killpg(proc.pid, sig)
            else:
                proc.send_signal(sig)
        except ProcessLookupError:
            pass
        except OSError:
            try:
                proc.terminate() if sig == signal.SIGTERM else proc.kill()
            except OSError:
                pass

    def terminate_active_children(self, *, grace_sec: float = 15.0) -> None:
        """Forward SIGTERM to every running child process group and wait cleanly before SIGKILL."""
        with self._procs_lock:
            procs = list(self._active_procs)
        if not procs:
            return
        for proc in procs:
            self._signal_process_group(proc, signal.SIGTERM)
        deadline = time.monotonic() + max(0.5, grace_sec)
        for proc in procs:
            remaining = max(0.0, deadline - time.monotonic())
            try:
                proc.wait(timeout=remaining)
            except subprocess.TimeoutExpired:
                self._signal_process_group(proc, signal.SIGKILL)
                try:
                    proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    pass

    def _subprocess_runner(self, cmd: list[str], env: dict[str, str], timeout_s: int) -> int:
        self._thread_local.last_stderr = None
        err_file = tempfile.TemporaryFile(mode="w+b")
        try:
            proc = subprocess.Popen(cmd, env=env, stderr=err_file, start_new_session=True)
        except Exception as exc:
            err_file.close()
            red = _redact_worker_error(str(exc))
            self._thread_local.last_stderr = f"spawn_failed: {red}"[:240]
            print(f"[hl-worker] job failed to spawn: {red}", flush=True)
            return 1
        with self._procs_lock:
            self._active_procs.add(proc)
        rc_final = 1
        try:
            deadline = time.monotonic() + float(timeout_s)
            while True:
                rc = proc.poll()
                if rc is not None:
                    rc_final = int(rc)
                    break
                if self._stop_event.is_set():
                    self._signal_process_group(proc, signal.SIGTERM)
                    try:
                        rc_final = int(proc.wait(timeout=15.0))
                    except subprocess.TimeoutExpired:
                        self._signal_process_group(proc, signal.SIGKILL)
                        try:
                            rc_final = int(proc.wait(timeout=2.0))
                        except subprocess.TimeoutExpired:
                            rc_final = 137
                    break
                if time.monotonic() >= deadline:
                    print(f"[hl-worker] job timed out after {timeout_s}s: {' '.join(cmd[:3])}", flush=True)
                    self._signal_process_group(proc, signal.SIGTERM)
                    try:
                        proc.wait(timeout=5.0)
                    except subprocess.TimeoutExpired:
                        self._signal_process_group(proc, signal.SIGKILL)
                        try:
                            proc.wait(timeout=2.0)
                        except subprocess.TimeoutExpired:
                            pass
                    rc_final = 124
                    self._thread_local.last_stderr = f"timed out after {timeout_s}s"
                    break
                time.sleep(0.25)
        finally:
            with self._procs_lock:
                self._active_procs.discard(proc)
            try:
                err_file.seek(0)
                raw_err = err_file.read().decode("utf-8", errors="replace")
                if raw_err:
                    sys.stderr.write(_redact_worker_error(raw_err))
                    sys.stderr.flush()
                    if rc_final != 0:
                        extracted = _extract_meaningful_stderr(raw_err, max_len=240)
                        if extracted:
                            if rc_final == 124:
                                prefix = f"timed out after {timeout_s}s"
                                self._thread_local.last_stderr = f"{prefix}: {extracted}"[:240]
                            else:
                                self._thread_local.last_stderr = extracted
            finally:
                err_file.close()
        return rc_final

    def _acquire_status_file_lock(self) -> int:
        try:
            import fcntl

            self.status_lock_path.parent.mkdir(parents=True, exist_ok=True)
            fd = os.open(self.status_lock_path, os.O_RDWR | os.O_CREAT, 0o644)
        except (ImportError, OSError):
            return -1
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            return fd
        except OSError:
            os.close(fd)
            return -1

    RUNS_LOG_MAX_BYTES = 2_000_000
    RUNS_LOG_KEEP_LINES = 5_000

    def _append_run_record(self, record: dict[str, Any]) -> None:
        """Append one finished-run record to ``hl_worker_runs.jsonl``; never raises into the job runner.

        The ledger is size-bounded: past ``RUNS_LOG_MAX_BYTES`` it is atomically rewritten to its newest
        ``RUNS_LOG_KEEP_LINES`` lines so the read-only API tail stays O(1) and disk use stays flat.
        The whole append/read/replace runs under an exclusive ``flock`` on ``hl_worker_runs.lock`` so a
        concurrent ``--run-once`` process can never append between another process's rotation snapshot
        and its ``os.replace`` (which would silently drop that run record).
        """
        try:
            line = json.dumps(record, ensure_ascii=False, default=str)
        except (TypeError, ValueError):
            return
        with self._runs_log_lock:
            lock_fd = self._acquire_runs_log_file_lock()
            try:
                self.runs_log_path.parent.mkdir(parents=True, exist_ok=True)
                with self.runs_log_path.open("a", encoding="utf-8") as fh:
                    fh.write(line + "\n")
                if self.runs_log_path.stat().st_size > self.RUNS_LOG_MAX_BYTES:
                    lines = self.runs_log_path.read_text(encoding="utf-8", errors="replace").splitlines()
                    keep = [ln for ln in lines if ln.strip()][-self.RUNS_LOG_KEEP_LINES :]
                    fd, tmp = tempfile.mkstemp(dir=str(self.runs_log_path.parent), prefix=".hl_worker_runs.", suffix=".tmp")
                    try:
                        with os.fdopen(fd, "w", encoding="utf-8") as out:
                            out.write("\n".join(keep) + "\n")
                        os.replace(tmp, self.runs_log_path)
                    except OSError:
                        try:
                            os.unlink(tmp)
                        except OSError:
                            pass
            except OSError as exc:
                print(f"[hl-worker] could not append run record for {record.get('job')}: {exc}", flush=True)
            finally:
                self._release_process_lock(lock_fd)

    def _acquire_runs_log_file_lock(self) -> int:
        """Blocking cross-process ``flock`` guarding the runs ledger (``-1`` where flock is unavailable)."""
        try:
            import fcntl

            self.runs_log_lock_path.parent.mkdir(parents=True, exist_ok=True)
            fd = os.open(self.runs_log_lock_path, os.O_RDWR | os.O_CREAT, 0o644)
        except (ImportError, OSError):
            return -1
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            return fd
        except OSError:
            os.close(fd)
            return -1

    def publish_status(
        self,
        now_utc: datetime | None = None,
        *,
        only_job: str | None = None,
    ) -> dict[str, Any]:
        now = now_utc or datetime.now(tz=timezone.utc)
        target_only = only_job if only_job is not None else self._single_job_mode
        with self._status_lock:
            for job in self.jobs:
                enabled, reason = job.is_enabled()
                entry = self._state[job.name]
                entry["enabled"] = enabled
                entry["status_reason"] = reason
                preserve_forced_once = (
                    target_only == job.name and entry.get("state") in ("running", "ok", "failed", "interrupted")
                )
                if not enabled and entry["state"] != "running" and not preserve_forced_once:
                    entry["state"] = "disabled"
                entry["next_run_utc"] = _fmt_next_run_utc(job.next_run_utc(now))

            lock_fd = self._acquire_status_file_lock()
            try:
                disk_doc: dict[str, Any] | None = None
                if self.status_path.is_file():
                    try:
                        parsed = json.loads(self.status_path.read_text(encoding="utf-8"))
                        if isinstance(parsed, dict):
                            disk_doc = parsed
                    except Exception:
                        disk_doc = None

                if target_only and disk_doc is not None:
                    # `--run-once` mode: merge ONLY `target_only`'s updated entry into the live status file
                    # without clobbering the other 15 jobs' counters/states or the daemon's `heartbeat_utc`.
                    disk_jobs_raw = disk_doc.get("jobs")
                    disk_by_name = (
                        {str(it["name"]): dict(it) for it in disk_jobs_raw if isinstance(it, dict) and it.get("name")}
                        if isinstance(disk_jobs_raw, list)
                        else {}
                    )
                    merged_jobs: list[dict[str, Any]] = []
                    seen_names: set[str] = set()
                    for j in self.jobs:
                        seen_names.add(j.name)
                        if j.name == target_only or j.name not in disk_by_name:
                            merged_jobs.append(dict(self._state[j.name]))
                        else:
                            merged_jobs.append(disk_by_name[j.name])
                    for extra_name, extra_entry in disk_by_name.items():
                        if extra_name not in seen_names:
                            merged_jobs.append(extra_entry)
                    payload = {
                        **disk_doc,
                        "service": str(disk_doc.get("service") or "hl-worker"),
                        "build_sha": str(disk_doc.get("build_sha") or os.environ.get("HL_BUILD_SHA", "dev")),
                        "started_at_utc": str(
                            disk_doc.get("started_at_utc") or self.started_at_utc.strftime("%Y-%m-%d %H:%M UTC")
                        ),
                        "heartbeat_utc": str(disk_doc.get("heartbeat_utc") or now.strftime("%Y-%m-%d %H:%M:%S UTC")),
                        "flock_skips_total": max(
                            int(disk_doc.get("flock_skips_total", 0) or 0),
                            int(self._flock_skips_total),
                        ),
                        "jobs": merged_jobs,
                    }
                else:
                    ext_running_overrides: dict[str, dict[str, Any]] = {}
                    if disk_doc is not None and not target_only:
                        # Absorb newer external `--run-once` runs/completions for jobs not currently running in-process.
                        disk_jobs_raw = disk_doc.get("jobs")
                        if isinstance(disk_jobs_raw, list):
                            for ditem in disk_jobs_raw:
                                if not isinstance(ditem, dict) or not ditem.get("name"):
                                    continue
                                jn = str(ditem["name"])
                                if jn not in self._state:
                                    continue
                                j_lock = self._job_locks.get(jn)
                                if j_lock is not None and j_lock.locked():
                                    continue
                                mem_entry = self._state[jn]
                                if mem_entry.get("state") == "running":
                                    continue
                                if ditem.get("state") == "running":
                                    d_start = _parse_status_utc(ditem.get("last_started_at_utc"))
                                    lock_file = self.paper_dir / "locks" / f"{jn}.lock"
                                    ext_alive = (not lock_file.is_file()) or self._is_process_lock_held(jn)
                                    if ext_alive and d_start is not None and 0.0 <= (now - d_start).total_seconds() <= 1800.0:
                                        ext_running_overrides[jn] = dict(ditem)
                                        prev_st = self._last_started_dt.get(jn)
                                        if prev_st is None or d_start > prev_st:
                                            self._last_started_dt[jn] = d_start
                                        continue
                                    if not ext_alive and mem_entry.get("state") in ("idle", "running"):
                                        mem_entry["state"] = "interrupted"
                                disk_total = int(ditem.get("runs_ok", 0)) + int(ditem.get("runs_failed", 0))
                                mem_total = int(mem_entry.get("runs_ok", 0)) + int(mem_entry.get("runs_failed", 0))
                                if disk_total > mem_total:
                                    for k in (
                                        "state",
                                        "last_started_at_utc",
                                        "last_finished_at_utc",
                                        "last_exit_code",
                                        "last_duration_s",
                                        "last_error",
                                        "runs_ok",
                                        "runs_failed",
                                        "alerted_failed",
                                        "last_failure_alert_utc",
                                    ):
                                        if k in ditem:
                                            mem_entry[k] = ditem[k]
                                    d_started = _parse_status_utc(ditem.get("last_started_at_utc"))
                                    if d_started is not None:
                                        prev_started = self._last_started_dt.get(jn)
                                        if prev_started is None or d_started > prev_started:
                                            self._last_started_dt[jn] = d_started
                                    if bool(ditem.get("alerted_failed")):
                                        self._alerted_failed_jobs.add(jn)
                                        alert_dt = _parse_status_utc(ditem.get("last_failure_alert_utc"))
                                        if alert_dt is not None:
                                            self._last_failure_alert_dt[jn] = alert_dt
                                    else:
                                        self._alerted_failed_jobs.discard(jn)
                                        self._last_failure_alert_dt.pop(jn, None)
                                        self._last_failure_alert_mono.pop(jn, None)
                    own_jobs_list = [
                        dict(ext_running_overrides.get(j.name) or self._state[j.name])
                        for j in self.jobs
                    ]
                    merged_jobs_out = list(own_jobs_list)
                    planes_meta: dict[str, dict[str, Any]] = {}
                    cur_build_sha = os.environ.get("HL_BUILD_SHA", "dev")
                    if self.plane != "all":
                        own_names = {j.name for j in self.jobs}
                        if isinstance(disk_doc, dict):
                            existing_planes = disk_doc.get("planes")
                            if isinstance(existing_planes, dict):
                                for pk, pv in existing_planes.items():
                                    if isinstance(pv, dict):
                                        planes_meta[str(pk)] = dict(pv)
                            disk_jobs_raw = disk_doc.get("jobs")
                            if isinstance(disk_jobs_raw, list):
                                other_plane_jobs = [
                                    dict(d)
                                    for d in disk_jobs_raw
                                    if isinstance(d, dict)
                                    and d.get("name")
                                    and str(d["name"]) not in own_names
                                    and (str(d.get("plane") or "") != self.plane or bool(d.get("in_process")))
                                ]
                                merged_jobs_out = own_jobs_list + other_plane_jobs
                        own_plane_inproc = sum(
                            1
                            for d in merged_jobs_out
                            if bool(d.get("in_process"))
                            and str(d.get("name") or "") not in own_names
                            and str(d.get("plane") or self.plane) == self.plane
                        )
                        prev_plane_meta = dict(planes_meta.get(self.plane) or {})
                        planes_meta[self.plane] = {
                            **prev_plane_meta,
                            "started_at_utc": self.started_at_utc.strftime("%Y-%m-%d %H:%M UTC"),
                            "heartbeat_utc": now.strftime("%Y-%m-%d %H:%M:%S UTC"),
                            "jobs_count": len(self.jobs) + own_plane_inproc,
                            "build_sha": cur_build_sha,
                            "flock_skips_total": int(self._flock_skips_total),
                        }
                    elif self._inprocess_runner is not None and isinstance(disk_doc, dict):
                        own_names = {j.name for j in self.jobs}
                        existing_planes = disk_doc.get("planes")
                        if isinstance(existing_planes, dict):
                            for pk, pv in existing_planes.items():
                                if isinstance(pv, dict):
                                    planes_meta[str(pk)] = dict(pv)
                        disk_jobs_raw = disk_doc.get("jobs")
                        inproc_jobs: list[dict[str, Any]] = []
                        if isinstance(disk_jobs_raw, list):
                            inproc_jobs = [
                                dict(d)
                                for d in disk_jobs_raw
                                if isinstance(d, dict)
                                and d.get("name")
                                and str(d["name"]) not in own_names
                                and bool(d.get("in_process"))
                            ]
                            merged_jobs_out = own_jobs_list + inproc_jobs
                        if self.plane in planes_meta:
                            prev_plane_meta = dict(planes_meta.get(self.plane) or {})
                            planes_meta[self.plane] = {
                                **prev_plane_meta,
                                "started_at_utc": self.started_at_utc.strftime("%Y-%m-%d %H:%M UTC"),
                                "heartbeat_utc": now.strftime("%Y-%m-%d %H:%M:%S UTC"),
                                "jobs_count": len(self.jobs) + len(inproc_jobs),
                                "build_sha": cur_build_sha,
                                "flock_skips_total": int(self._flock_skips_total),
                            }
                    if len(merged_jobs_out) > 1:
                        job_order = _canonical_job_order()
                        merged_jobs_out.sort(
                            key=lambda item: (
                                job_order.get(str(item.get("name") or ""), 10_000),
                                str(item.get("name") or ""),
                            )
                        )
                    total_flock_skips = (
                        max(
                            int(self._flock_skips_total),
                            sum(int(pm.get("flock_skips_total", 0) or 0) for pm in planes_meta.values()),
                        )
                        if planes_meta
                        else int(self._flock_skips_total)
                    )
                    payload = {
                        "service": "hl-worker",
                        "plane": "multi" if len(planes_meta) > 1 else self.plane,
                        "build_sha": cur_build_sha,
                        "started_at_utc": self.started_at_utc.strftime("%Y-%m-%d %H:%M UTC"),
                        "heartbeat_utc": now.strftime("%Y-%m-%d %H:%M:%S UTC"),
                        "telegram_enabled": self.telegram_enabled,
                        "testnet_execution_enabled": _testnet_exec_enabled()[0],
                        "flock_skips_total": total_flock_skips,
                        "jobs": merged_jobs_out,
                    }
                    if planes_meta:
                        payload["planes"] = planes_meta
                    if self.env_profile_name is not None:
                        payload["env_profile"] = self.env_profile_name
                _write_json_atomic(self.status_path, payload)
                if not target_only:
                    try:
                        from hl_quant.hl_diagnostics_doctor import ensure_deploy_epoch_file

                        ensure_deploy_epoch_file(
                            self.paper_dir,
                            build_sha=str(payload.get("build_sha") or "dev"),
                            now_ms=int(now.timestamp() * 1000.0),
                        )
                    except Exception:
                        pass
                return payload
            finally:
                self._release_process_lock(lock_fd)

    def _mark_job_queued(self, job_name: str) -> None:
        with self._status_lock:
            self._queued_or_running[job_name] = self._queued_or_running.get(job_name, 0) + 1

    def _unmark_job_queued(self, job_name: str) -> None:
        with self._status_lock:
            cur = self._queued_or_running.get(job_name, 0) - 1
            if cur > 0:
                self._queued_or_running[job_name] = cur
            else:
                self._queued_or_running.pop(job_name, None)

    def _run_queued_job(self, job: JobSpec) -> int:
        try:
            return self.run_job(job)
        finally:
            self._unmark_job_queued(job.name)

    def _is_job_running(self, dep_name: str) -> bool:
        dep_lock = self._job_locks.get(dep_name)
        if dep_lock is not None and dep_lock.locked():
            return True
        ledger_lock = self._ledger_locks.get(dep_name)
        if ledger_lock is not None and ledger_lock.locked():
            return True
        with self._status_lock:
            if self._queued_or_running.get(dep_name, 0) > 0:
                return True
            return str((self._state.get(dep_name) or {}).get("state") or "") == "running"

    def _dependency_names_for(self, job_name: str) -> tuple[str, ...]:
        dep = self._job_dependencies.get(job_name)
        if dep is None:
            return ()
        if (
            isinstance(dep, tuple)
            and len(dep) == 2
            and isinstance(dep[1], (int, float))
            and not isinstance(dep[1], bool)
        ):
            raw_names = dep[0]
            return (raw_names,) if isinstance(raw_names, str) else tuple(str(x) for x in raw_names)
        if isinstance(dep, (tuple, list)):
            return tuple(str(x) for x in dep)
        return ()

    def _dependency_depth(self, job_name: str, _visiting: frozenset[str] = frozenset()) -> int:
        if job_name in _visiting:
            return 0
        deps = self._dependency_names_for(job_name)
        if not deps:
            return 0
        nxt = _visiting | {job_name}
        return 1 + max(self._dependency_depth(d, nxt) for d in deps)

    def _wait_for_dependency(self, job_name: str) -> bool:
        dep = self._job_dependencies.get(job_name)
        if dep is None:
            return False
        if (
            isinstance(dep, tuple)
            and len(dep) == 2
            and isinstance(dep[1], (int, float))
            and not isinstance(dep[1], bool)
        ):
            raw_names, max_wait_s = dep[0], float(dep[1])
            dep_names = (raw_names,) if isinstance(raw_names, str) else tuple(str(x) for x in raw_names)
        elif isinstance(dep, (tuple, list)):
            dep_names = tuple(str(x) for x in dep)
            max_wait_s = 750.0
        else:
            return False
        if max_wait_s <= 0 or not dep_names:
            return False
        running = [d for d in dep_names if self._is_job_running(d)]
        if not running:
            return False
        print(
            f"[hl-worker] {job_name} waiting up to {max_wait_s:.0f}s for upstream {', '.join(running)} to finish...",
            flush=True,
        )
        deadline = time.monotonic() + float(max_wait_s)
        while time.monotonic() < deadline and not self._stop_event.is_set():
            if not any(self._is_job_running(d) for d in dep_names):
                return False
            self._stop_event.wait(timeout=min(self._dependency_poll_s, max(0.01, deadline - time.monotonic())))
        return bool(self._stop_event.is_set() and any(self._is_job_running(d) for d in dep_names))

    def _record_flock_skip(self, job_name: str) -> None:
        """Increment cross-process flock skip counter and persist to ``hl_worker_status.json``."""
        with self._status_lock:
            self._flock_skips_total += 1
            entry = self._state.get(job_name)
            if isinstance(entry, dict):
                entry["flock_skips"] = int(entry.get("flock_skips", 0) or 0) + 1
        try:
            self.publish_status()
        except Exception:
            pass

    def _maybe_run_batch_counterfactual_eval(self, job: JobSpec) -> dict[str, Any] | None:
        """Offload post-exit & gate counterfactual evaluation from ``execution`` to ``batch`` plane.

        Triggered after the 30-minute ``spot_perp_paper`` batch tick (``:27, :57``) so counterfactuals
        stay fresh right after all 4 carry sleeves complete without stalling ``carry_risk_monitor``.
        """
        if job.name != "spot_perp_paper" or job.plane != "batch":
            return None
        if self.plane not in {"batch", "all"} or self._stop_event.is_set():
            return None
        if not self._counterfactual_lock.acquire(blocking=False):
            return None
        cf_fd: int | None = None
        try:
            cf_fd = self._acquire_process_lock("counterfactual_eval")
            if cf_fd is None:
                return None
            eval_fn = self._counterfactual_evaluator
            if eval_fn is None:
                from hl_quant.hl_counterfactual import evaluate_counterfactuals as _eval_cf

                eval_fn = _eval_cf
            res = eval_fn(self.paper_dir)
            if isinstance(res, dict):
                print(
                    "[hl-worker] batch counterfactual_eval completed: "
                    f"post_exit={res.get('post_exit_trades_count', 0)} "
                    f"rejected_gates={res.get('rejected_gates_count', 0)}",
                    flush=True,
                )
            return res if isinstance(res, dict) else None
        except Exception as exc:  # noqa: BLE001
            print(
                f"[hl-worker] batch counterfactual_eval failed (non-fatal): {_redact_worker_error(str(exc))}",
                file=sys.stderr,
                flush=True,
            )
            return None
        finally:
            self._release_process_lock(cf_fd)
            self._counterfactual_lock.release()

    def run_job(self, job: JobSpec, *, force: bool = False) -> int:
        enabled, reason = job.is_enabled()
        if not enabled:
            if not force:
                with self._status_lock:
                    entry = self._state[job.name]
                    entry["enabled"] = False
                    entry["status_reason"] = reason
                    entry["state"] = "disabled"
                self.publish_status()
                return 0
            creds_ok, cred_reason = job.has_required_credentials()
            if not creds_ok:
                print(f"[hl-worker] refusing forced run of {job.name}: {cred_reason}", file=sys.stderr, flush=True)
                return 2

        lock = self._job_locks.setdefault(job.name, threading.Lock())
        if not lock.acquire(blocking=False):
            print(f"[hl-worker] skipping overlapping run of {job.name}", flush=True)
            return 0
        proc_lock_fd = self._acquire_process_lock(job.name)
        if proc_lock_fd is None:
            lock.release()
            self._record_flock_skip(job.name)
            print(f"[hl-worker] skipping {job.name}: another process holds its run lock", flush=True)
            return 0
        ledger_lock: threading.Lock | None = None
        ledger_proc_fd: int | None = None
        if job.ledger_lock_name:
            acquired = self._acquire_ledger_lock(
                job.ledger_lock_name,
                timeout_s=float(max(30, min(job.timeout_s, 180))),
            )
            if acquired is None:
                self._release_process_lock(proc_lock_fd)
                lock.release()
                if not self._stop_event.is_set():
                    self._record_flock_skip(job.name)
                print(
                    f"[hl-worker] skipping {job.name}: timed out or stopped waiting for ledger lock {job.ledger_lock_name}",
                    flush=True,
                )
                return 0
            ledger_lock, ledger_proc_fd = acquired
        run_post_counterfactual = False
        try:
            if self._wait_for_dependency(job.name):
                return 0
            start_dt = datetime.now(tz=timezone.utc)
            t0 = time.monotonic()
            with self._status_lock:
                entry = self._state[job.name]
                prev_failed = entry.get("state") == "failed"
                entry["state"] = "running"
                entry["last_started_at_utc"] = start_dt.strftime("%Y-%m-%d %H:%M:%S UTC")
                self._last_started_dt[job.name] = start_dt
            self.publish_status(start_dt)

            cmd = job.build_command(self.root_dir, self.data_dir, self.telegram_enabled)
            env = dict(os.environ)
            src_path = str(self.root_dir / "src")
            env["PYTHONPATH"] = f"{src_path}:{env['PYTHONPATH']}" if env.get("PYTHONPATH") else src_path
            env["PYTHONUNBUFFERED"] = "1"

            print(f"[hl-worker] starting {job.name} ({job.cron_expr})", flush=True)
            job_retries = job.retries if job.retries is not None else (self.readonly_retries if job.readonly else 0)
            max_attempts = 1 + max(0, int(job_retries))
            exit_code = 1
            attempts_used = 0
            last_err: str | None = None
            for attempt in range(1, max_attempts + 1):
                if attempt > 1 and self._stop_event.is_set():
                    break
                attempts_used = attempt
                self._thread_local.last_stderr = None
                exit_code = self._runner(cmd, env, job.timeout_s)
                last_err = getattr(self._thread_local, "last_stderr", None)
                if exit_code == 0 or attempt >= max_attempts or self._stop_event.is_set():
                    break
                if job.name in ("settlement_study", "metamodel_paper") and exit_code == 2:
                    break
                print(
                    f"[hl-worker] readonly job {job.name} failed (rc={exit_code}); "
                    f"retrying in {self.readonly_retry_delay_s:.0f}s (attempt {attempt + 1}/{max_attempts})",
                    flush=True,
                )
                if self._stop_event.wait(timeout=self.readonly_retry_delay_s):
                    break
            duration = round(time.monotonic() - t0, 2)
            end_dt = datetime.now(tz=timezone.utc)
            end_utc_str = end_dt.strftime("%Y-%m-%d %H:%M:%S UTC")

            # A child killed by our own shutdown (SIGTERM on deploy) did not fail: record it as
            # ``interrupted`` so HLWorkerJobFailed does not fire on every deploy.
            interrupted = exit_code != 0 and self._stop_event.is_set()
            # Exit code 2 from `settlement_study` means degraded coin collection (<80%, e.g. HTTP 429)
            # with prior `stats.parquet` preserved: surface WARNING `HLSettlementStudyDegraded`, not CRITICAL `HLWorkerJobFailed`.
            degraded_retained = job.name == "settlement_study" and exit_code == 2 and not interrupted
            healthy_finish = exit_code == 0 or degraded_retained
            with self._status_lock:
                entry = self._state[job.name]
                was_failed = (job.name in self._alerted_failed_jobs) or prev_failed
                entry["state"] = "ok" if healthy_finish else ("interrupted" if interrupted else "failed")
                entry["last_finished_at_utc"] = end_utc_str
                entry["last_exit_code"] = exit_code
                entry["last_duration_s"] = duration
                if exit_code == 0:
                    entry["last_error"] = None
                elif degraded_retained:
                    entry["last_error"] = "degraded_retained_prev"
                elif interrupted:
                    entry["last_error"] = "interrupted_by_worker_shutdown"
                else:
                    entry["last_error"] = last_err or f"exit_code={exit_code}"
                if healthy_finish:
                    entry["runs_ok"] = int(entry["runs_ok"]) + 1
                    if not self.telegram_enabled:
                        self._alerted_failed_jobs.discard(job.name)
                        entry["alerted_failed"] = False
                elif not interrupted:
                    entry["runs_failed"] = int(entry["runs_failed"]) + 1
                    entry["alerted_failed"] = job.name in self._alerted_failed_jobs
                else:
                    # Preserve prior failure-alert memory across a shutdown interruption.
                    entry["alerted_failed"] = job.name in self._alerted_failed_jobs
                final_err = entry["last_error"]
            print(f"[hl-worker] finished {job.name} rc={exit_code} in {duration:.1f}s", flush=True)
            self._append_run_record(
                {
                    "ts_ms": int(end_dt.timestamp() * 1000),
                    "finished_at_utc": end_utc_str,
                    "job": job.name,
                    "state": "degraded" if degraded_retained else ("ok" if exit_code == 0 else ("interrupted" if interrupted else "failed")),
                    "exit_code": exit_code,
                    "duration_s": duration,
                    "attempts": attempts_used,
                    "last_error": final_err,
                }
            )
            if not interrupted:
                self._maybe_send_job_alert(
                    job=job,
                    exit_code=0 if healthy_finish else exit_code,
                    was_failed=was_failed,
                    duration_s=duration,
                    attempts=attempts_used,
                    last_error=final_err,
                    observed_at_utc=end_utc_str,
                    now_utc=end_dt,
                )
            self.publish_status(end_dt)
            run_post_counterfactual = exit_code == 0 and not interrupted
            rc_out = exit_code
        finally:
            if ledger_proc_fd is not None:
                self._release_process_lock(ledger_proc_fd)
            if ledger_lock is not None:
                ledger_lock.release()
            self._release_process_lock(proc_lock_fd)
            lock.release()
        if run_post_counterfactual:
            self._maybe_run_batch_counterfactual_eval(job)
        return rc_out

    def _acquire_ledger_lock(self, ledger_name: str, *, timeout_s: float = 120.0) -> tuple[threading.Lock, int] | None:
        """Serialize distinct jobs that read/write the same paper ledger (in-process & cross-process)."""
        with self._status_lock:
            t_lock = self._ledger_locks.setdefault(ledger_name, threading.Lock())
        deadline = time.monotonic() + max(0.5, float(timeout_s))
        lock_key = f"ledger_{ledger_name}"
        while not self._stop_event.is_set():
            rem = deadline - time.monotonic()
            if rem <= 0.0:
                return None
            if not t_lock.acquire(timeout=min(0.1, rem)):
                continue
            fd = self._acquire_process_lock(lock_key)
            if fd is not None:
                return t_lock, fd
            t_lock.release()
            self._stop_event.wait(timeout=min(0.1, max(0.01, deadline - time.monotonic())))
        return None

    def _is_process_lock_held(self, job_name: str) -> bool:
        """Return True when another process currently holds ``locks/{job_name}.lock``."""
        lock_path = self.paper_dir / "locks" / f"{job_name}.lock"
        if not lock_path.is_file():
            return False
        try:
            import fcntl

            fd = os.open(lock_path, os.O_RDWR)
        except (ImportError, OSError):
            return False
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            os.close(fd)
            return True
        except OSError:
            os.close(fd)
            return False
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        except OSError:
            pass
        os.close(fd)
        return False

    def _acquire_process_lock(self, job_name: str) -> int | None:
        """Kernel ``flock`` per job shared by every process using this data dir.

        The in-process ``threading.Lock`` does not stop a ``--run-once`` (e.g. via ``docker exec``)
        from running the same job — including ``testnet_executor`` — concurrently with the worker.
        Returns the locked fd, or ``None`` when another process holds it. Falls back to no
        cross-process lock (returns -1) if the lock file cannot be created.
        """
        try:
            import fcntl

            lock_dir = self.paper_dir / "locks"
            lock_dir.mkdir(parents=True, exist_ok=True)
            fd = os.open(lock_dir / f"{job_name}.lock", os.O_RDWR | os.O_CREAT, 0o644)
        except (ImportError, OSError):
            return -1
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            os.close(fd)
            return None
        except OSError:
            os.close(fd)
            return -1
        return fd

    @staticmethod
    def _release_process_lock(fd: int | None) -> None:
        if fd is None or fd < 0:
            return
        try:
            os.close(fd)  # releases the flock
        except OSError:
            pass

    def _dispatch_alert_html(self, rich_html: str) -> bool:
        if self._alert_sender is not None:
            self._alert_sender(rich_html)
            return True
        token, chat_id, thread_id = pt.load_telegram_credentials((self.root_dir / ".env",))
        if token and chat_id:
            pt.send_telegram_rich_message(rich_html, bot_token=token, chat_id=chat_id, thread_id=thread_id)
            return True
        return False

    def _maybe_send_job_alert(
        self,
        *,
        job: JobSpec,
        exit_code: int,
        was_failed: bool,
        duration_s: float,
        attempts: int,
        last_error: str | None,
        observed_at_utc: str,
        now_utc: datetime | None = None,
    ) -> None:
        if not self.telegram_enabled or self._stop_event.is_set():
            return
        now_mono = time.monotonic()
        now_dt = now_utc or _parse_status_utc(observed_at_utc) or datetime.now(tz=timezone.utc)
        should_send = False
        recovered = False
        with self._status_lock:
            if exit_code != 0:
                last_mono = self._last_failure_alert_mono.get(job.name)
                last_dt = self._last_failure_alert_dt.get(job.name)
                mono_ok = last_mono is None or (now_mono - last_mono) >= self.alert_cooldown_s
                wall_ok = last_dt is None or (now_dt - last_dt).total_seconds() >= self.alert_cooldown_s
                if mono_ok and wall_ok:
                    should_send = True
            elif was_failed and job.name in self._alerted_failed_jobs:
                should_send = True
                recovered = True
        if not should_send:
            return
        try:
            rich = format_worker_alert_rich_html(
                job=job,
                recovered=recovered,
                exit_code=exit_code,
                duration_s=duration_s,
                attempts=attempts,
                last_error=last_error,
                build_sha=os.environ.get("HL_BUILD_SHA", "dev"),
                observed_at_utc=observed_at_utc,
            )
            dispatched = self._dispatch_alert_html(rich)
        except Exception as exc:
            print(
                f"[hl-worker] failed to send Telegram alert for {job.name}: {_redact_worker_error(str(exc))}",
                file=sys.stderr,
                flush=True,
            )
            return
        if not dispatched:
            return
        # Mutate alert state ONLY after _dispatch_alert_html succeeds so failed deliveries retry cleanly!
        with self._status_lock:
            entry = self._state.get(job.name)
            if not recovered:
                self._last_failure_alert_mono[job.name] = now_mono
                self._last_failure_alert_dt[job.name] = now_dt
                self._alerted_failed_jobs.add(job.name)
                if entry is not None:
                    entry["alerted_failed"] = True
                    entry["last_failure_alert_utc"] = now_dt.strftime("%Y-%m-%d %H:%M:%S UTC")
            else:
                self._alerted_failed_jobs.discard(job.name)
                self._last_failure_alert_mono.pop(job.name, None)
                self._last_failure_alert_dt.pop(job.name, None)
                if entry is not None:
                    entry["alerted_failed"] = False
                    entry["last_failure_alert_utc"] = None

    def _bootstrap_sentinel_for(self, job_name: str) -> Path | None:
        sentinels = {
            "onchain_events": self.paper_dir / "hl_onchain_events" / "latest_snapshot.json",
            "metamodel_paper": self.paper_dir / "hl_metamodel" / "state.json",
            "cross_dex_paper": self.paper_dir / "hl_cross_dex_paper" / "state.json",
            "cex_dex_paper": self.paper_dir / "hl_cex_dex_paper" / "state.json",
            "stat_arb_paper": self.paper_dir / "hl_stat_arb_paper" / "state.json",
            "frontier_persistence": self.paper_dir / "hl_frontier_history" / "latest_summary.json",
            "hip3_paper": self.paper_dir / "hl_hip3_paper" / "state.json",
            "spot_perp_paper": self.paper_dir / "hl_spot_perp_paper" / "state.json",
            "autopilot_allocator": self.paper_dir / "hl_autopilot" / "state.json",
            "hlp_delta_hedge": self.paper_dir / "hl_hlp_hedge" / "snapshot.json",
            "cross_dex_scan": self.paper_dir / "hl_cross_dex_v2" / "opportunities.parquet",
            "hyperevm_defi_scan": self.paper_dir / "hl_hyperevm_defi" / "snapshot.json",
            "liq_funding_alpha": self.paper_dir / "hl_liq_funding_alpha" / "snapshot.json",
            "mm_calibration": self.paper_dir / "hl_mm_calibration" / "calibration.json",
            "mm_paper_queue": self.paper_dir / "hl_mm_paper_queue" / "summary.json",
            "settlement_study": self.paper_dir / "hl_funding_settlement_study" / "stats.parquet",
            "testnet_attribution": self.paper_dir / "hl_testnet_attribution" / "attribution.json",
            "testnet_risk_probe": self.paper_dir / "hl_testnet_risk" / "latest.json",
            "testnet_reconciliation": self.paper_dir / "hl_reconciliation" / "latest.json",
            "boros_paper": self.paper_dir / "hl_boros_paper" / "state.json",
            "micro_alpha_paper": self.paper_dir / "hl_micro_alpha_paper" / "state.json",
            "xsec_alpha_paper": self.paper_dir / "hl_xsec_alpha_paper" / "state.json",
            "xs_funding_shock_paper": self.paper_dir / "hl_xs_funding_shock_paper" / "state.json",
            "xs_session_vol_paper": self.paper_dir / "hl_xs_session_vol_paper" / "state.json",
            "xs_clv_pressure_paper": self.paper_dir / "hl_xs_clv_pressure_paper" / "state.json",
            "xs_funding_vr_paper": self.paper_dir / "hl_xs_funding_vr_paper" / "state.json",
            "listing_short_paper": self.paper_dir / "hl_listing_short_paper" / "state.json",
            "promoted_alpha_pool_paper": self.paper_dir / "hl_promoted_alpha_pool_paper" / "state.json",
            "xs_meta_combiner": self.paper_dir / "hl_xs_meta_combiner" / "state.json",
            "unified_portfolio_shadow": self.paper_dir / "hl_unified_portfolio" / "state.json",
            "shadow_runner_eval": self.paper_dir / "hl_shadow" / "report.json",
        }
        return sentinels.get(job_name)

    def _bootstrap_needs_refresh(self, job_name: str, sentinel: Path) -> bool:
        """Return True when an existing read-only artifact is degraded or missing current schema fields."""
        try:
            if job_name == "settlement_study":
                attempt_path = sentinel.parent / "last_attempt.json"
                if attempt_path.is_file():
                    attempt = json.loads(attempt_path.read_text(encoding="utf-8"))
                    if not isinstance(attempt, dict) or bool(attempt.get("degraded")):
                        return True
                    req_a = int(attempt.get("coins_requested") or 0)
                    col_a = int(attempt.get("coins_collected") or 0)
                    if req_a > 0 and col_a < int(math.ceil(0.8 * req_a)):
                        return True
                meta_path = sentinel.parent / "meta.json"
                if not meta_path.is_file():
                    return True
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                if not isinstance(meta, dict):
                    return True
                if bool(meta.get("degraded")):
                    return True
                req = int(meta.get("coins_requested") or 0)
                col = int(meta.get("coins_collected") or 0)
                if req > 0 and col < int(math.ceil(0.8 * req)):
                    return True
                try:
                    import pandas as pd

                    df_st = pd.read_parquet(sentinel)
                except Exception:
                    df_st = None
                if df_st is not None and (
                    df_st.empty
                    or "net_t_stat_clustered" not in df_st.columns
                    or "fdr_pass" not in df_st.columns
                ):
                    return True
            elif job_name == "testnet_attribution":
                doc = json.loads(sentinel.read_text(encoding="utf-8"))
                if (
                    not isinstance(doc, dict)
                    or "observed_at_utc" not in doc
                    or "net_external_flow_usd" not in doc
                ):
                    return True
            elif job_name == "autopilot_allocator":
                doc = json.loads(sentinel.read_text(encoding="utf-8"))
                if not isinstance(doc, dict):
                    return True
                if not doc.get("perf_fee_migrated_v2") and float(doc.get("cum_perf_fee_usd") or 0.0) > 0.0:
                    return True
            elif job_name == "mm_calibration":
                doc = json.loads(sentinel.read_text(encoding="utf-8"))
                if not isinstance(doc, dict) or not doc:
                    return True
                if any(not isinstance(v, dict) or "calibration_ok" not in v for v in doc.values()):
                    return True
            elif job_name == "frontier_persistence":
                boros_path = self.paper_dir / "hl_boros" / "snapshot.json"
                if boros_path.is_file():
                    bdoc = json.loads(boros_path.read_text(encoding="utf-8"))
                    mkts = bdoc.get("markets") if isinstance(bdoc, dict) else None
                    if not isinstance(mkts, list) or (mkts and "collateral_symbol" not in mkts[0]):
                        return True
            elif job_name == "testnet_reconciliation":
                doc = json.loads(sentinel.read_text(encoding="utf-8"))
                if not isinstance(doc, dict) or doc.get("ok") is False:
                    return True
        except Exception:
            return True
        return False

    def run_bootstrap_readonly(self) -> None:
        """Seed missing or degraded read-only snapshots on startup so every dashboard tab is healthy."""
        slow_studies = {"mm_calibration", "settlement_study"}
        fast_jobs: list[JobSpec] = []
        heavy_jobs: list[JobSpec] = []
        for job in self.jobs:
            if not (job.bootstrap_eligible and job.readonly):
                continue
            enabled, _ = job.is_enabled()
            if not enabled:
                continue
            sentinel = self._bootstrap_sentinel_for(job.name)
            needs_seed = sentinel is None or not sentinel.is_file() or self._bootstrap_needs_refresh(job.name, sentinel)
            if not needs_seed:
                continue
            if job.name in slow_studies:
                heavy_jobs.append(job)
            else:
                fast_jobs.append(job)
        fast_jobs.sort(key=lambda j: self._dependency_depth(j.name))
        all_jobs = [*fast_jobs, *heavy_jobs]
        if not all_jobs:
            return
        fast_names = {j.name for j in fast_jobs}
        for job in fast_jobs:
            self._mark_job_queued(job.name)
        names = ", ".join(j.name for j in all_jobs)
        print(f"[hl-worker] seeding missing/degraded read-only snapshots: {names}", flush=True)
        for idx, job in enumerate(all_jobs):
            if self._stop_event.is_set():
                for rem in all_jobs[idx:]:
                    if rem.name in fast_names:
                        self._unmark_job_queued(rem.name)
                break
            try:
                sentinel = self._bootstrap_sentinel_for(job.name)
                still_needed = (
                    sentinel is None
                    or not sentinel.is_file()
                    or self._bootstrap_needs_refresh(job.name, sentinel)
                )
                if still_needed:
                    self.run_job(job)
            finally:
                if job.name in fast_names:
                    self._unmark_job_queued(job.name)

    def collect_due_jobs(self, now_utc: datetime, *, max_catchup_minutes: int = 60) -> list[tuple[JobSpec, str]]:
        """Return all ``(job, slot_key)`` pairs due between the last check and ``now_utc`` inclusive."""
        cur_min = now_utc.replace(second=0, microsecond=0)
        startup_scan = self._last_checked_minute is None
        if startup_scan:
            # First poll after (re)start: also look back ``startup_catchup_minutes`` for slots
            # missed while the worker was down. Jobs already started at/after a slot are skipped.
            minutes_to_scan = [cur_min - timedelta(minutes=k) for k in range(self.startup_catchup_minutes, -1, -1)]
        else:
            # Include ``_last_checked_minute`` so sub-minute scheduled jobs (e.g. :56:30) that were
            # not yet due at :56:00 fire cleanly once ``now_utc >= :56:30`` without re-running jobs
            # whose ``_last_slot_run`` is already stamped for that minute.
            start_min = max(self._last_checked_minute, cur_min - timedelta(minutes=max_catchup_minutes))
            minutes_to_scan = []
            cursor = start_min
            while cursor <= cur_min:
                minutes_to_scan.append(cursor)
                cursor += timedelta(minutes=1)
        self._last_checked_minute = cur_min

        due: list[tuple[datetime, JobSpec, str]] = []
        seen_jobs_this_poll: set[str] = set()
        # Newest slot first, so a job that missed several slots runs once, for the latest one.
        for slot_dt in reversed(minutes_to_scan):
            minute_slot_key = slot_dt.strftime("%Y-%m-%d %H:%M")
            for job in self.jobs:
                if job.name in seen_jobs_this_poll:
                    continue
                if not job.matches_minute_slot(slot_dt):
                    continue
                target_sec = job.second_for_minute(slot_dt.minute)
                trigger_dt = slot_dt.replace(second=target_sec, microsecond=0)
                slot_key = (
                    trigger_dt.strftime("%Y-%m-%d %H:%M:%S")
                    if target_sec > 0
                    else minute_slot_key
                )
                if self._last_slot_run.get(job.name) == slot_key:
                    continue
                if trigger_dt > now_utc:
                    # Sub-minute trigger (e.g. :56:30) has not been reached yet.
                    continue
                max_lag_s = job.max_catchup_lag_s_for_minute(slot_dt.minute)
                if max_lag_s is not None and (now_utc - trigger_dt).total_seconds() > float(max_lag_s):
                    # Stale time-critical slot (e.g. pre-settlement :56:30 after :59:30 / :00:00):
                    # NEVER trigger late via startup catch-up or delayed poll!
                    continue
                started = self._last_started_dt.get(job.name)
                if startup_scan and slot_dt < cur_min and started is None:
                    # Restart catch-up only for jobs with run history; a fresh worker relies on
                    # bootstrap seeding instead of replaying the last minutes.
                    continue
                if started is not None and started >= trigger_dt:
                    # Already started at/after this slot (e.g. delayed by a dependency wait).
                    seen_jobs_this_poll.add(job.name)
                    continue
                self._last_slot_run[job.name] = slot_key
                seen_jobs_this_poll.add(job.name)
                due.append((trigger_dt, job, slot_key))
        due.sort(key=lambda item: (item[0], self._dependency_depth(item[1].name)))
        return [(job, slot_key) for _, job, slot_key in due]

    def _next_poll_wait_seconds(self, now_utc: datetime, poll_seconds: float) -> float:
        wait_s = max(0.25, float(poll_seconds))
        for job in self.jobs:
            if not job.minute_seconds:
                continue
            enabled, _ = job.is_enabled()
            if not enabled:
                continue
            nxt = job.next_run_utc(now_utc)
            delta_s = (nxt - now_utc).total_seconds()
            if 0.0 < delta_s < wait_s:
                wait_s = max(0.25, delta_s + 0.05)
        return wait_s

    def tick_minute(self, now_utc: datetime) -> list[str]:
        """Synchronously execute any jobs due at or since the last checked minute (deterministic for tests)."""
        ran: list[str] = []
        for job, _slot_key in self.collect_due_jobs(now_utc):
            if self._stop_event.is_set():
                break
            self.run_job(job)
            ran.append(job.name)
        self.publish_status(now_utc)
        return ran

    def run_forever(self, *, bootstrap: bool = True, poll_seconds: float = 15.0) -> None:
        def _handle_stop(signum: int, _frame: Any) -> None:
            print(f"[hl-worker] received signal {signum}; forwarding SIGTERM to children...", flush=True)
            self._stop_event.set()

        signal.signal(signal.SIGTERM, _handle_stop)
        signal.signal(signal.SIGINT, _handle_stop)

        self.publish_status()
        bootstrap_thread: threading.Thread | None = None
        if bootstrap:
            bootstrap_thread = threading.Thread(
                target=self.run_bootstrap_readonly,
                name="hl-bootstrap",
                daemon=True,
            )
            bootstrap_thread.start()

        if self._inprocess_runner is not None:
            self._inprocess_runner.start_background(stop_event=self._stop_event)
            print(
                f"[hl-worker] in-process fast jobs active (plane={self.plane}, jobs={len(self._inprocess_runner.jobs)})",
                flush=True,
            )

        print(
            f"[hl-worker] scheduler active (data_dir={self.data_dir}, jobs={len(self.jobs)}, workers={self.max_workers})",
            flush=True,
        )
        futures: set[Future[int]] = set()
        with ThreadPoolExecutor(max_workers=self.max_workers, thread_name_prefix="hl-job") as pool:
            try:
                while not self._stop_event.is_set():
                    now_utc = datetime.now(tz=timezone.utc)
                    due_pairs = self.collect_due_jobs(now_utc)
                    due_jobs = [job for job, _slot_key in due_pairs]
                    for job in due_jobs:
                        self._mark_job_queued(job.name)
                    for idx, job in enumerate(due_jobs):
                        if self._stop_event.is_set():
                            for rem in due_jobs[idx:]:
                                self._unmark_job_queued(rem.name)
                            break
                        try:
                            fut = pool.submit(self._run_queued_job, job)
                            futures.add(fut)
                        except Exception:
                            self._unmark_job_queued(job.name)
                            raise
                    futures = {f for f in futures if not f.done()}
                    self.publish_status(now_utc)
                    wait_s = self._next_poll_wait_seconds(datetime.now(tz=timezone.utc), poll_seconds)
                    self._stop_event.wait(timeout=wait_s)
            finally:
                if self._inprocess_runner is not None:
                    self._inprocess_runner.stop(timeout_s=5.0)
                self.terminate_active_children(grace_sec=15.0)
                if bootstrap_thread is not None and bootstrap_thread.is_alive():
                    bootstrap_thread.join(timeout=5.0)
                for fut in futures:
                    try:
                        fut.result(timeout=5.0)
                    except Exception:
                        pass
                self.publish_status()


app = typer.Typer(add_completion=False, help="Hyperliquid Quant DeFi container worker scheduler.")


@app.command()
def main(
    data_dir: Path | None = typer.Option(None, help="Override data directory (default: $HL_DATA_DIR or ./data)"),
    list_jobs: bool = typer.Option(False, "--list", help="List configured scheduled jobs and exit"),
    run_once: str | None = typer.Option(None, "--run-once", help="Execute one named job and exit"),
    force: bool = typer.Option(False, "--force", help="Allow running a disabled opt-in job with --run-once"),
    bootstrap_only: bool = typer.Option(False, "--bootstrap-only", help="Run read-only bootstrap jobs and exit"),
    no_bootstrap: bool = typer.Option(False, "--no-bootstrap", help="Skip fresh-volume bootstrap on startup"),
    plane: str | None = typer.Option(
        None,
        "--plane",
        help="Worker process plane: all, execution, or batch (default: $HL_WORKER_PLANE or all)",
    ),
) -> None:
    _, env_profile_doc = _load_scheduler_env_profile()
    env_plane_raw = os.environ.get("HL_WORKER_PLANE", "").strip().lower()
    profile_plane_raw = (
        str(env_profile_doc.get("worker_plane") or "").strip().lower()
        if env_profile_doc is not None
        else ""
    )
    eff_plane = (
        (plane.strip().lower() if plane is not None else "")
        or env_plane_raw
        or profile_plane_raw
        or "all"
    )
    if eff_plane not in VALID_WORKER_PLANES:
        typer.echo(
            f"Invalid --plane '{eff_plane}'. Valid planes: {', '.join(VALID_WORKER_PLANES)}",
            err=True,
        )
        raise typer.Exit(2)
    sched = WorkerScheduler(data_dir=data_dir, single_job_mode=run_once, plane=eff_plane)
    if list_jobs:
        for job in sched.jobs:
            enabled, reason = job.is_enabled()
            typer.echo(
                f"{job.name:22s} | {job.plane:9s} | {job.cron_expr:12s} | enabled={str(enabled):5s} | {reason}"
            )
        raise typer.Exit(0)
    if run_once is not None:
        match = next((j for j in sched.jobs if j.name == run_once), None)
        if match is None:
            valid = ", ".join(j.name for j in sched.jobs)
            typer.echo(f"Unknown job '{run_once}'. Valid jobs: {valid}", err=True)
            raise typer.Exit(2)
        enabled, reason = match.is_enabled()
        if not enabled and not force:
            typer.echo(f"Refusing to run '{run_once}': {reason} (pass --force to override opt-in gate)", err=True)
            raise typer.Exit(3)
        rc = sched.run_job(match, force=force)
        raise typer.Exit(rc)
    if bootstrap_only:
        sched.run_bootstrap_readonly()
        raise typer.Exit(0)

    bootstrap = (not no_bootstrap) and _env_flag("HL_WORKER_BOOTSTRAP_READONLY", True)
    sched.run_forever(bootstrap=bootstrap)


if __name__ == "__main__":
    app()
