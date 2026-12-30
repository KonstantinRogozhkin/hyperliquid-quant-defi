"""Command builders outside the job table: carry risk passes, combiner stop ticks, and legacy entrypoints.

The argv of every scheduled job is declared next to its schedule in ``hl_quant.scheduling.jobs``; the helpers
it is written with live in ``hl_quant.scheduling.argv``. This module keeps the import paths other code uses.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

from hl_quant.scheduling import argv, jobs
from hl_quant.scheduling.argv import (
    _env_optional as _env_optional,
    _env_toggle as _env_toggle,
    resolve_param,
)
from hl_quant.scheduling.common import _env_flag as _env_flag
from hl_quant.scheduling.jobs import SCHEDULED_JOBS, alpha, carry, definition, fund, mm, research, testnet, xs
from hl_quant.scheduling.jobs.carry import (
    CARRY_SLEEVE_NAMES as CARRY_SLEEVE_NAMES,
    build_carry_sleeve_cmd as build_carry_sleeve_cmd,
)
from hl_quant.scheduling.jobs.xs import xs_sleeve_exit_only_cmd as xs_sleeve_exit_only_cmd

# Every module a job command is built in (the ``hl_quant.scheduler`` facade forwards patches to them).
JOB_MODULES: tuple[ModuleType, ...] = (argv, jobs, definition, alpha, carry, fund, mm, research, testnet, xs)


def job_command_builders(py: str, param_defaults: Mapping[str, str]) -> SimpleNamespace:
    """``_<job name>_cmd(root, data_dir, telegram) -> argv`` of every job in the table, plus ``_param``."""
    builders = {f"_{job.name}_cmd": job.command_builder(py, param_defaults) for job in SCHEDULED_JOBS}
    return SimpleNamespace(**builders, _param=lambda name: resolve_param(param_defaults, name))


def _xs_meta_combiner_cmd(root: Path, data_dir: Path, tg: bool) -> list[str]:
    return xs.XS_META_COMBINER.command_builder(sys.executable, {})(root, data_dir, tg)


def _crowdcent_ranking_daily_cmd(root: Path, data_dir: Path, tg: bool) -> list[str]:
    """Daily idempotent multi-slot CrowdCent ``hyperliquid-ranking`` submission CLI argv."""
    return research.CROWDCENT_RANKING_DAILY.command_builder(sys.executable, {})(root, data_dir, tg)


def _daily_portfolio_digest_cmd(root: Path, data_dir: Path, tg: bool) -> list[str]:
    """Daily read-only 4-system Telegram digest CLI argv."""
    return research.DAILY_PORTFOLIO_DIGEST.command_builder(sys.executable, {})(root, data_dir, tg)
