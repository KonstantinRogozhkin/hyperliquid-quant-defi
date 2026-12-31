"""Runtime job specs: ``JobSpec``, process planes, enable/credential gates and ``build_job_specs``.

The jobs themselves are declared in ``hl_quant.scheduling.jobs``.
"""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
from datetime import datetime, timedelta
from functools import cached_property
import os
from pathlib import Path
import sys
from typing import Any, Callable, Mapping, Sequence, TypeAlias

from hl_quant.common.env import (
    ai_council_enabled,
    backup_dir,
    crowdcent_daily_enabled,
    daily_digest_enabled,
    env_bool_strict,
    env_str,
    finzdata_api_key,
    finzdata_feed_enabled,
    testnet_execution_enabled,
    uw_api_key,
    uw_feed_enabled,
    xs_meta_include_promoted_pool,
)
from hl_quant.common.config_loader import load_env_config, load_scheduler_param_defaults
from hl_quant.scheduling.common import _env_flag
from hl_quant.scheduling.jobs import SCHEDULED_JOBS
from hl_quant.scheduling.jobs.definition import GateName, JobDef, schedule_from_cron
from hl_quant.scheduling.jobs.research import (
    CROWDCENT_RANKING_DAILY,
    DAILY_PORTFOLIO_DIGEST,
    FINZDATA_FEED_DAILY,
)
from hl_quant.scheduling.jobs.testnet import MM_SESSION_TIMEOUT_MARGIN_S as MM_SESSION_TIMEOUT_MARGIN_S
from hl_quant.scheduling.jobs.xs import XS_META_COMBINER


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


GateCheck: TypeAlias = Callable[[], tuple[bool, str]]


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


def _daily_digest_enabled() -> tuple[bool, str]:
    if not daily_digest_enabled(False):
        return False, "disabled (set HL_ENABLE_DAILY_DIGEST=true to enable)"
    return True, "active"


def _finzdata_feed_creds() -> tuple[bool, str]:
    if not finzdata_api_key():
        return False, "disabled (missing FINZDATA_API_KEY)"
    return True, "credentials_ok"


def _finzdata_feed_enabled() -> tuple[bool, str]:
    if not finzdata_feed_enabled(False):
        return False, "disabled (set HL_FINZDATA_FEED_ENABLED=true to enable)"
    ok, reason = _finzdata_feed_creds()
    if not ok:
        return False, reason
    return True, "active"


def _gate_checks(gate: GateName) -> tuple[GateCheck, GateCheck]:
    """``(is_enabled, has_required_credentials)`` of a job; looked up here when the job table is built."""
    checks: dict[GateName, tuple[GateCheck, GateCheck]] = {
        "always": (_default_enabled, _default_enabled),
        "metamodel": (_metamodel_enabled, _default_enabled),
        "testnet_execution": (_testnet_exec_enabled, _testnet_exec_creds),
        "testnet_account": (_testnet_attr_enabled, _testnet_attr_enabled),
        "mm_testnet_live": (_mm_testnet_live_enabled, _mm_testnet_live_creds),
        "cex_dex_canary_dry": (_cex_dex_canary_dry_enabled, _default_enabled),
        "ai_council": (_ai_council_enabled, _default_enabled),
        "uw_feed": (_uw_feed_enabled, _uw_feed_creds),
        "data_backup": (_data_backup_enabled, _data_backup_enabled),
        "crowdcent": (_crowdcent_daily_enabled, _crowdcent_daily_creds),
        "daily_digest": (_daily_digest_enabled, _default_enabled),
        "finzdata": (_finzdata_feed_enabled, _finzdata_feed_creds),
    }
    return checks[gate]


def _job_spec(job: JobDef, py: str, param_defaults: Mapping[str, str]) -> JobSpec:
    """Runtime ``JobSpec`` of one table entry; minutes and hours come from its cron expression."""
    slots = job.schedule
    variant, cron = job, slots.cron_expr
    if job.hourly is not None and slots.hourly_cron is not None and _env_flag(job.hourly.flag, False):
        variant, cron = job.hourly, slots.hourly_cron
    minutes, hours = schedule_from_cron(cron)
    is_enabled, has_required_credentials = _gate_checks(job.gate)
    return JobSpec(
        name=job.name,
        description=variant.description,
        cron_expr=cron,
        minutes=minutes,
        hours=hours,
        timeout_s=job.timeout_s(param_defaults) if callable(job.timeout_s) else job.timeout_s,
        readonly=job.readonly,
        bootstrap_eligible=job.bootstrap,
        build_command=job.command_builder(py, param_defaults),
        is_enabled=is_enabled,
        has_required_credentials=has_required_credentials,
        retries=job.retries,
        minute_seconds=slots.minute_seconds,
        minute_max_catchup_lag_s=job.minute_max_catchup_lag_s,
        ledger_lock_name=job.ledger_lock_name,
        plane=job.plane,
    )


def build_job_specs() -> list[JobSpec]:
    """Return the canonical ordered list of scheduled Hyperliquid container jobs (``jobs.SCHEDULED_JOBS``).

    Value-parameter defaults live in ``config/strategies/scheduler_defaults.yaml``: an explicitly set
    env var always wins. Execution-plane (``HL_TESTNET_*``) parameters, boolean toggles and
    env-dependent defaults stay in code.
    """
    param_defaults = load_scheduler_param_defaults()
    return [_job_spec(job, sys.executable, param_defaults) for job in SCHEDULED_JOBS]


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
        for extra in ("xs_meta_combiner", "crowdcent_ranking_daily", "daily_portfolio_digest", "finzdata_feed_daily"):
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
        out.append(_job_spec(XS_META_COMBINER, sys.executable, {}))
    if crowdcent_daily_enabled(False):
        out.append(_job_spec(CROWDCENT_RANKING_DAILY, sys.executable, {}))
    if daily_digest_enabled(False):
        out.append(_job_spec(DAILY_PORTFOLIO_DIGEST, sys.executable, {}))
    if finzdata_feed_enabled(False):
        out.append(_job_spec(FINZDATA_FEED_DAILY, sys.executable, {}))
    return out
