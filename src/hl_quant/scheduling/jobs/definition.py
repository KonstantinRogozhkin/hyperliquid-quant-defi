"""``JobDef``: the one declarative description of a scheduled job."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Literal, TypeAlias

from hl_quant.common.cron import parse_cron_minutes_hours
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
    """Schedule used instead of the default one while the boolean env var ``flag`` is on."""

    flag: str
    cron: str
    description: str


@dataclass(frozen=True, kw_only=True)
class JobDef:
    """Name, schedule, limits, gate and command of one job.

    ``readonly``, ``bootstrap`` and ``gate`` have no default on purpose: a job that places orders must say so.
    ``cron`` is the only place with the run time; minutes and hours are derived from it.
    """

    name: str
    description: str
    cron: str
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
    # Start second and longest useful catch-up lag, keyed by a minute of ``cron``.
    minute_seconds: tuple[tuple[int, int], ...] = ()
    minute_max_catchup_lag_s: tuple[tuple[int, int], ...] = ()
    ledger_lock_name: str | None = None
    plane: str = "batch"

    def __post_init__(self) -> None:
        if bool(self.script) == (self.command is not None):
            raise ValueError(f"job {self.name!r} needs either a script or a command")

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
