"""``JobDef``: the one declarative description of a scheduled job."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Literal, TypeAlias

from hl_quant.common.cron import parse_cron_minutes_hours
from hl_quant.common.job_schedule import JOB_SCHEDULE_BY_NAME, JobSchedule
from hl_quant.scheduling.argv import ArgvBuilder, ArgvItem, CommandContext, render

# Enable + credential checks of a job, resolved to functions by ``specs._gate_checks``.
GateName: TypeAlias = Literal[
    "always",
    "metamodel",
    "testnet_execution",
    "testnet_account",
    "mm_testnet_live",
    "cex_dex_canary_dry",
    "ai_council",
    "uw_feed",
    "data_backup",
    "crowdcent",
    "daily_digest",
    "finzdata",
]


def schedule_from_cron(cron: str) -> tuple[tuple[int, ...], tuple[int, ...] | None]:
    """``(minutes, hours)`` of a job (``hours=None``: every hour).

    The worker keeps a daily UTC schedule: day, month and weekday fields are rejected, not ignored.
    """
    minutes, hours = parse_cron_minutes_hours(cron)
    if minutes is None or cron.split()[2:] != ["*", "*", "*"]:
        raise ValueError(f"unsupported_job_cron:{cron!r}")
    return minutes, hours


@dataclass(frozen=True)
class HourlyVariant:
    """While the boolean env var ``flag`` is on, the job runs in the ``hourly_cron`` slots of its schedule."""

    flag: str
    description: str


@dataclass(frozen=True, kw_only=True)
class JobDef:
    """Name, limits, gate and command of one job. Its run time is in ``hl_quant.common.job_schedule``, by name.

    ``readonly``, ``bootstrap`` and ``gate`` have no default on purpose: a job that places orders must say so.
    """

    name: str
    description: str
    # A function gets the YAML parameter defaults and is called when the job table is built.
    timeout_s: float | Callable[[Mapping[str, str]], float]
    readonly: bool
    bootstrap: bool
    gate: GateName
    # The command: ``python <root>/<script> <args...>``, or ``command`` that builds the whole argv.
    script: str = ""
    args: tuple[ArgvItem, ...] = ()
    command: ArgvBuilder | None = None
    hourly: HourlyVariant | None = None
    retries: int | None = None
    # Longest useful catch-up lag, keyed by a minute of the schedule.
    minute_max_catchup_lag_s: tuple[tuple[int, int], ...] = ()
    ledger_lock_name: str | None = None
    plane: str = "batch"

    def __post_init__(self) -> None:
        if bool(self.script) == (self.command is not None):
            raise ValueError(f"job {self.name!r} needs either a script or a command")
        if self.name not in JOB_SCHEDULE_BY_NAME:
            raise ValueError(f"job {self.name!r} has no slots in hl_quant.common.job_schedule")

    @property
    def schedule(self) -> JobSchedule:
        return JOB_SCHEDULE_BY_NAME[self.name]

    def argv(self, ctx: CommandContext) -> list[str]:
        if self.command is not None:
            return self.command(ctx)
        return [ctx.python, str(ctx.root / self.script), *render(self.args, ctx)]

    def command_builder(
        self, python: str, param_defaults: Mapping[str, str]
    ) -> Callable[[Path, Path, bool], list[str]]:
        """``(root, data_dir, telegram) -> argv``, the form ``JobSpec.build_command`` takes."""

        def build(root: Path, data_dir: Path, telegram: bool) -> list[str]:
            return self.argv(
                CommandContext(
                    python=python, root=root, data_dir=data_dir, telegram=telegram, param_defaults=param_defaults
                )
            )

        return build
