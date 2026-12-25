"""Job table: ``JobSpec``, process planes, enable/credential gates and ``build_job_specs``."""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
from datetime import datetime, timedelta
from functools import cached_property
import os
from pathlib import Path
import sys
from typing import Any, Callable, Sequence

from hl_quant.common.env import (
    ai_council_enabled,
    backup_dir,
    crowdcent_daily_enabled,
    env_bool_strict,
    env_str,
    mm_testnet_session_sec,
    testnet_execution_enabled,
    uw_api_key,
    uw_feed_enabled,
    xs_meta_include_promoted_pool,
)
from hl_quant.common.config_loader import load_env_config, load_scheduler_param_defaults
from hl_quant.scheduling.commands import (
    _crowdcent_ranking_daily_cmd,
    _xs_meta_combiner_cmd,
    job_command_builders,
)
from hl_quant.scheduling.common import _env_flag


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


# Start-up, the final cancel / flatten and the ledger update around the quoting time of a live MM session.
MM_SESSION_TIMEOUT_MARGIN_S = 180


@dataclass(frozen=True)
class JobSpec:
    name: str
    description: str
    cron_expr: str
    minutes: tuple[int, ...]
    hours: tuple[int, ...] | None  # None = every hour
    timeout_s: float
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
    # Set on a variant that ticks only a part of the job (one book's stops, one portfolio). Its outcome says
    # nothing about the scheduled tick, so it is kept in ``partial_runs[<partial>]`` of the job's status entry.
    partial: str = ""

    @property
    def run_key(self) -> str:
        return f"{self.name}:{self.partial}" if self.partial else self.name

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

    @cached_property
    def _daily_run_seconds(self) -> tuple[int, ...]:
        offsets = [m * 60 + self.second_for_minute(m) for m in range(60) if m in self.minutes]
        return tuple(
            h * 3600 + offset
            for h in range(24)
            if self.hours is None or h in self.hours
            for offset in offsets
        )

    def next_run_utc(self, after_utc: datetime) -> datetime:
        """Return the first strictly future UTC slot, wrapping at midnight."""
        slots = self._daily_run_seconds
        if not slots:
            # Preserve the old scan horizon for empty/invalid custom schedules.
            return after_utc.replace(second=0, microsecond=0) + timedelta(days=1, minutes=3)
        elapsed = after_utc.hour * 3600 + after_utc.minute * 60 + after_utc.second
        index = bisect_right(slots, elapsed)
        target = slots[index] if index < len(slots) else 86400 + slots[0]
        return after_utc.replace(microsecond=0) + timedelta(seconds=target - elapsed)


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


def _cex_dex_canary_dry_enabled() -> tuple[bool, str]:
    if not _env_flag("HL_CEX_DEX_CANARY_DRY", True):
        return False, "disabled (HL_CEX_DEX_CANARY_DRY=false)"
    return True, "active"


def _testnet_exec_enabled() -> tuple[bool, str]:
    if not testnet_execution_enabled():
        return False, "disabled (set HL_ENABLE_TESTNET_EXECUTION=true to enable)"
    creds_ok, reason = _testnet_exec_creds()
    if not creds_ok:
        return False, reason
    return True, "active"


def _mm_testnet_live_creds() -> tuple[bool, str]:
    """A dedicated MM Testnet account (own wallet or sub-account) with its signing key."""
    from hl_quant.mm_testnet_ledger import resolve_mm_testnet_account

    acct, reason = resolve_mm_testnet_account()
    if acct is None:
        return False, f"disabled ({reason})"
    return True, "credentials_ok"


def _mm_testnet_live_enabled() -> tuple[bool, str]:
    """Live Testnet MM: the Testnet execution opt-in plus a dedicated MM account."""
    if not env_bool_strict("HL_MM_TESTNET_LIVE", True):
        return False, "disabled (HL_MM_TESTNET_LIVE=false)"
    if not testnet_execution_enabled():
        return False, "disabled (set HL_ENABLE_TESTNET_EXECUTION=true to enable)"
    ok, reason = _mm_testnet_live_creds()
    if not ok:
        return False, reason
    return True, "active"


def _crowdcent_daily_creds() -> tuple[bool, str]:
    if not env_str("CROWDCENT_API_KEY"):
        return False, "disabled (missing CROWDCENT_API_KEY)"
    return True, "credentials_ok"


def _crowdcent_daily_enabled() -> tuple[bool, str]:
    if not crowdcent_daily_enabled(False):
        return False, "disabled (set HL_ENABLE_CROWDCENT_DAILY=true to enable)"
    ok, reason = _crowdcent_daily_creds()
    if not ok:
        return False, reason
    return True, "active"


def _testnet_attr_enabled() -> tuple[bool, str]:
    if not os.environ.get("HL_TESTNET_ACCOUNT_ADDRESS", "").strip():
        return False, "disabled (missing HL_TESTNET_ACCOUNT_ADDRESS)"
    return True, "active"


def _ai_council_enabled() -> tuple[bool, str]:
    if not ai_council_enabled():
        return False, "disabled (set HL_AI_COUNCIL_ENABLED=true to enable)"
    return True, "active"


def _uw_feed_creds() -> tuple[bool, str]:
    if not uw_api_key():
        return False, "disabled (missing UW_API_KEY)"
    return True, "credentials_ok"


def _uw_feed_enabled() -> tuple[bool, str]:
    if not uw_feed_enabled():
        return False, "disabled (HL_UW_FEED_ENABLED=false)"
    ok, reason = _uw_feed_creds()
    if not ok:
        return False, reason
    return True, "active"


def _data_backup_enabled() -> tuple[bool, str]:
    if not backup_dir():
        return False, "disabled (set HL_BACKUP_DIR to a directory outside the data volume)"
    return True, "active"


def build_job_specs() -> list[JobSpec]:
    """Return the canonical ordered list of scheduled Hyperliquid container jobs.

    Value-parameter defaults live in ``config/strategies/scheduler_defaults.yaml`` and are
    resolved by :func:`_param` as ``os.environ.get(name, yaml_default)``: an explicitly set
    env var always wins. Execution-plane (``HL_TESTNET_*``) parameters, boolean toggles and
    env-dependent defaults stay in code.
    """
    py = sys.executable
    param_defaults = load_scheduler_param_defaults()
    cmds = job_command_builders(py, param_defaults)
    _param = cmds._param

    # The calibration duration also sizes the job timeout; an unparsable env value falls back
    # to the YAML default (originally a hard-coded 300).
    cal_sec = 300
    for raw_cal in (_param("HL_MM_CALIBRATION_SEC").strip(), param_defaults["HL_MM_CALIBRATION_SEC"]):
        try:
            cal_sec = int(float(raw_cal))
            break
        except ValueError:
            continue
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
            build_command=cmds._onchain_cmd,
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
            build_command=cmds._snapshot_cmd,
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
            build_command=cmds._metamodel_cmd,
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
            build_command=cmds._testnet_exec_cmd,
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
            build_command=cmds._testnet_watchdog_cmd,
            is_enabled=_testnet_exec_enabled,
            has_required_credentials=_testnet_exec_creds,
            ledger_lock_name="testnet_executor",
            plane="execution",
        ),
        JobSpec(
            name="mm_testnet_live",
            description="Live Avellaneda-Stoikov MM on its own Testnet sub-account + live P&L ledger (15m :08, opt-in)",
            cron_expr="8,23,38,53 * * * *",
            minutes=(8, 23, 38, 53),
            hours=None,
            timeout_s=mm_testnet_session_sec() + MM_SESSION_TIMEOUT_MARGIN_S,
            readonly=False,
            bootstrap_eligible=False,
            build_command=cmds._mm_testnet_live_cmd,
            is_enabled=_mm_testnet_live_enabled,
            has_required_credentials=_mm_testnet_live_creds,
            ledger_lock_name="mm_testnet_live",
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
            build_command=cmds._cex_dex_paper_cmd,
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
            build_command=cmds._cross_dex_paper_cmd,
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
            build_command=cmds._frontier_cmd,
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
            build_command=cmds._hip3_paper_cmd,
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
            build_command=cmds._cross_dex_scan_cmd,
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
            build_command=cmds._spot_perp_paper_cmd,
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
            build_command=cmds._stat_arb_paper_cmd,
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
            build_command=cmds._stat_arb_exit_monitor_cmd,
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
            build_command=cmds._hlp_delta_hedge_cmd,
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
            build_command=cmds._mm_paper_queue_cmd,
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
            build_command=cmds._hyperevm_cmd,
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
            build_command=cmds._liq_funding_cmd,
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
            build_command=cmds._carry_risk_monitor_cmd,
            is_enabled=_default_enabled,
            has_required_credentials=_default_enabled,
            plane="execution",
        ),
        JobSpec(
            name="autopilot_allocator",
            description="Capital Autopilot Multi-Strategy Allocator + <=5% Crisis-CTA (1h :40)"
            if ap_hourly
            else "Capital Autopilot Multi-Strategy Allocator + <=5% Crisis-CTA (4h :40)",
            cron_expr="40 * * * *" if ap_hourly else "40 */4 * * *",
            minutes=(40,),
            hours=None if ap_hourly else four_hour,
            timeout_s=180,
            readonly=True,
            bootstrap_eligible=True,
            build_command=cmds._autopilot_cmd,
            is_enabled=_default_enabled,
            has_required_credentials=_default_enabled,
        ),
        # Chained right after each successful fund tick; the :55 slot only catches up a missed hour.
        JobSpec(
            name="fund_portfolios",
            description="Fund virtual portfolios + forward-trial arms on the fund tick's snapshot (after the allocator; :55 catch-up)",
            cron_expr="55 * * * *",
            minutes=(55,),
            hours=None,
            timeout_s=900,
            readonly=True,
            bootstrap_eligible=False,
            build_command=cmds._fund_portfolios_cmd,
            is_enabled=_default_enabled,
            has_required_credentials=_default_enabled,
        ),
        JobSpec(
            name="ai_council_tick",
            description="Decoupled AI Arena LLM decision worker + episode recorder (3h :48, opt-in via HL_AI_COUNCIL_ENABLED)",
            cron_expr="48 */3 * * *",
            minutes=(48,),
            hours=(0, 3, 6, 9, 12, 15, 18, 21),
            timeout_s=600,
            readonly=True,
            bootstrap_eligible=False,
            build_command=cmds._ai_council_tick_cmd,
            is_enabled=_ai_council_enabled,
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
            build_command=cmds._mm_calibration_cmd,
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
            build_command=cmds._boros_paper_cmd,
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
            build_command=cmds._micro_alpha_paper_cmd,
            is_enabled=_default_enabled,
            has_required_credentials=_default_enabled,
            minute_seconds=((1, 0), (5, 0), (15, 0), (56, 30)),
            minute_max_catchup_lag_s=((56, 180), (1, 90), (5, 90)),
            plane="execution",
        ),
        JobSpec(
            name="xsec_alpha_paper",
            description="Ultra-Liquid HyperCore 24h BTC-Residual Reversal + Dislocation Paper Sleeve (hourly :34, 6h rebal)",
            cron_expr="34 * * * *",
            minutes=(34,),
            hours=None,
            timeout_s=180,
            readonly=True,
            bootstrap_eligible=True,
            build_command=cmds._xsec_alpha_paper_cmd,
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
            build_command=cmds._xs_funding_shock_paper_cmd,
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
            build_command=cmds._xs_session_vol_paper_cmd,
            is_enabled=_default_enabled,
            has_required_credentials=_default_enabled,
            ledger_lock_name="xs_session_vol_paper",
        ),
        JobSpec(
            name="xs_clv_pressure_paper",
            description="HyperCore LIQ30 14d CLV Bar-Pressure Dispersion Paper Sleeve (hourly :06, EMA 0.03)",
            cron_expr="6 * * * *",
            minutes=(6,),
            hours=None,
            timeout_s=180,
            readonly=True,
            bootstrap_eligible=True,
            build_command=cmds._xs_clv_pressure_paper_cmd,
            is_enabled=_default_enabled,
            has_required_credentials=_default_enabled,
            ledger_lock_name="xs_clv_pressure_paper",
        ),
        JobSpec(
            name="xs_funding_vr_paper",
            description="HyperCore LIQ30 30d Funding-Vol + 14d Variance-Ratio Paper Sleeve (hourly :16, EMA 0.025)",
            cron_expr="16 * * * *",
            minutes=(16,),
            hours=None,
            timeout_s=180,
            readonly=True,
            bootstrap_eligible=True,
            build_command=cmds._xs_funding_vr_paper_cmd,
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
            build_command=cmds._listing_short_paper_cmd,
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
            build_command=cmds._promoted_alpha_pool_paper_cmd,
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
            build_command=cmds._settlement_study_cmd,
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
            build_command=cmds._attribution_cmd,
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
            build_command=cmds._risk_probe_cmd,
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
            build_command=cmds._reconciliation_cmd,
            is_enabled=_testnet_attr_enabled,
            has_required_credentials=_testnet_attr_enabled,
            plane="execution",
        ),
        # Research evidence for allocation experiments: state the paper ledgers overwrite each tick.
        JobSpec(
            name="allocation_archive",
            description="Hourly allocation-experiment archive of weights, positions and market context (:46)",
            cron_expr="46 * * * *",
            minutes=(46,),
            hours=None,
            timeout_s=600,
            readonly=True,
            bootstrap_eligible=False,
            build_command=cmds._allocation_archive_cmd,
            is_enabled=_default_enabled,
            has_required_credentials=_default_enabled,
        ),
        JobSpec(
            name="options_vrp_paper",
            description="Hourly delta-hedged short-dated BTC/ETH options VRP paper sleeve (Xanthas model, :21)",
            cron_expr="21 * * * *",
            minutes=(21,),
            hours=None,
            timeout_s=300,
            readonly=True,
            bootstrap_eligible=False,
            build_command=cmds._options_vrp_paper_cmd,
            is_enabled=_default_enabled,
            has_required_credentials=_default_enabled,
        ),
        JobSpec(
            name="hip3_tradfi_mm_paper",
            description="Hourly HIP-3 TradFi equity perps maker-only MM paper sleeve (AdverseGuard model, :28)",
            cron_expr="28 * * * *",
            minutes=(28,),
            hours=None,
            timeout_s=300,
            readonly=True,
            bootstrap_eligible=False,
            build_command=cmds._hip3_tradfi_mm_paper_cmd,
            is_enabled=_default_enabled,
            has_required_credentials=_default_enabled,
        ),
        JobSpec(
            name="hip3_equity_rv_paper",
            description="Hourly HIP-3 equity/RWA sector-neutral relative-value dispersion sleeve (:33)",
            cron_expr="33 * * * *",
            minutes=(33,),
            hours=None,
            timeout_s=180,
            readonly=True,
            bootstrap_eligible=False,
            build_command=cmds._hip3_equity_rv_paper_cmd,
            is_enabled=_default_enabled,
            has_required_credentials=_default_enabled,
        ),
        JobSpec(
            name="cex_dex_basis_paper",
            description="Hourly cross-venue CEX vs Hyperliquid basis dislocation mean-reversion sleeve (:36)",
            cron_expr="36 * * * *",
            minutes=(36,),
            hours=None,
            timeout_s=180,
            readonly=True,
            bootstrap_eligible=False,
            build_command=cmds._cex_dex_basis_paper_cmd,
            is_enabled=_default_enabled,
            has_required_credentials=_default_enabled,
        ),
        JobSpec(
            name="cex_dex_canary_dry",
            description="Dry-run canary of cex_dex_paper on Hyperliquid + Bybit: journals orders, sends none (30m :21,:51)",
            cron_expr="21,51 * * * *",
            minutes=(21, 51),
            hours=None,
            timeout_s=240,
            readonly=True,
            bootstrap_eligible=False,
            build_command=cmds._cex_dex_canary_dry_cmd,
            is_enabled=_cex_dex_canary_dry_enabled,
            has_required_credentials=_default_enabled,
        ),
        JobSpec(
            name="crowding_fade_paper",
            description="Hourly Hyperliquid positioning crowding-fade dollar-neutral sleeve (:43)",
            cron_expr="43 * * * *",
            minutes=(43,),
            hours=None,
            timeout_s=120,
            readonly=True,
            bootstrap_eligible=False,
            build_command=cmds._crowding_fade_paper_cmd,
            is_enabled=_default_enabled,
            has_required_credentials=_default_enabled,
        ),
        JobSpec(
            name="hlp_flow_liq_paper",
            description="Hourly HLP inventory skew & whale liq-wall magnet sleeve (:48)",
            cron_expr="48 * * * *",
            minutes=(48,),
            hours=None,
            timeout_s=120,
            readonly=True,
            bootstrap_eligible=False,
            build_command=cmds._hlp_flow_liq_paper_cmd,
            is_enabled=_default_enabled,
            has_required_credentials=_default_enabled,
        ),
        JobSpec(
            name="forward_paper_tracker",
            description="4h isolated forward-paper OOS tracker for C3 multi-venue 48h candidates (0% capital)",
            cron_expr="50 */4 * * *",
            minutes=(50,),
            hours=(0, 4, 8, 12, 16, 20),
            timeout_s=180,
            readonly=True,
            bootstrap_eligible=False,
            build_command=cmds._forward_paper_tracker_cmd,
            is_enabled=_default_enabled,
            has_required_credentials=_default_enabled,
        ),
        JobSpec(
            name="uw_feed_daily",
            description="Daily Unusual Whales REST feed (greek_exposure/borrow/earnings + immutable vintage, 21:45 UTC)",
            cron_expr="45 21 * * *",
            minutes=(45,),
            hours=(21,),
            timeout_s=300,
            readonly=True,
            bootstrap_eligible=False,
            build_command=cmds._uw_feed_daily_cmd,
            is_enabled=_uw_feed_enabled,
            has_required_credentials=_uw_feed_creds,
            plane="batch",
        ),
        # 10:58 runs into the only hour block without 2h, 3h, 4h or daily jobs, and even a run that times out
        # ends well before the fund tick at :40.
        JobSpec(
            name="data_backup",
            description="Daily verified copy of the paper ledgers to a separate volume of this server (10:58 UTC)",
            cron_expr="58 10 * * *",
            minutes=(58,),
            hours=(10,),
            timeout_s=900,
            readonly=True,
            bootstrap_eligible=True,
            build_command=cmds._data_backup_cmd,
            is_enabled=_data_backup_enabled,
            has_required_credentials=_data_backup_enabled,
            # A second attempt would compare itself with the incomplete copy of the first one and pass.
            retries=0,
        ),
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
        for extra in ("xs_meta_combiner", "crowdcent_ranking_daily"):
            if extra not in names:
                names.append(extra)
        _CANONICAL_JOB_ORDER_CACHE = {name: idx for idx, name in enumerate(names)}
    return _CANONICAL_JOB_ORDER_CACHE


def _apply_optional_v2_scheduler_jobs(jobs: list[JobSpec]) -> list[JobSpec]:
    """Apply opt-in Architecture v2.2 scheduler options without altering the default build_job_specs()."""
    out = list(jobs)
    if _env_flag("HL_USE_XS_META_COMBINER", False):
        drop_xs = set(_XS_INDIVIDUAL_JOB_NAMES)
        if xs_meta_include_promoted_pool():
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
    if crowdcent_daily_enabled(False):
        out.append(
            JobSpec(
                name="crowdcent_ranking_daily",
                description="Daily CrowdCent hyperliquid-ranking prediction & submission (14:15 UTC)",
                cron_expr="15 14 * * *",
                minutes=(15,),
                hours=(14,),
                timeout_s=600.0,
                readonly=False,
                bootstrap_eligible=False,
                build_command=_crowdcent_ranking_daily_cmd,
                is_enabled=_crowdcent_daily_enabled,
                has_required_credentials=_crowdcent_daily_creds,
                plane="batch",
            )
        )
    return out
