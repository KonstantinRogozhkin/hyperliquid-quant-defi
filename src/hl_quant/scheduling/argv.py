"""Vocabulary of the declarative job commands (``hl_quant.scheduling.jobs``).

The argv of a job is a tuple of items. An item is a literal string or a function of the
:class:`CommandContext` that returns zero or more argv entries; the helpers below build the common ones and
a job with a special case passes its own function. Everything is resolved when the command is built, right
before the run, so a changed environment variable applies to the next run.

Where a default lives:

* ``param_flags`` / ``param_nonblank``: ``config/strategies/scheduler_defaults.yaml`` (the env var wins);
* ``env_value`` / ``env_nonblank`` / ``env_optional`` / ``env_toggle``: here in code. The whole
  ``HL_TESTNET_*`` surface, execution switches and boolean toggles stay in code and never move to YAML
  (``SCHEDULER_DEFAULTS_DENIED_ENV_TOKENS``, ``SECURITY.md``).

A number of the production compose file that nobody can read becomes its production default here
(``env_check.argv_number``), so a typo does not stop the job.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, TypeAlias

from hl_quant.common.env import env_bool_strict, env_raw, env_str
from hl_quant.scheduling.common import _env_flag
from hl_quant.scheduling.env_check import argv_number


def resolve_param(param_defaults: Mapping[str, str], name: str) -> str:
    """The env var exactly as set, else its YAML default. A parameter without a YAML default is an error."""
    try:
        default = param_defaults[name]
    except KeyError:
        raise KeyError(f"scheduler_param_default_missing:{name}") from None
    return argv_number(name, env_raw(name, default))


@dataclass(frozen=True)
class CommandContext:
    """What a job command is built from."""

    python: str
    root: Path
    data_dir: Path
    telegram: bool = False
    param_defaults: Mapping[str, str] = field(default_factory=dict)
    paper_override: Path | None = None  # the carry risk monitor may tick on another paper directory

    @property
    def paper_dir(self) -> Path:
        return self.paper_override if self.paper_override is not None else self.data_dir / "paper"

    def param(self, name: str) -> str:
        return resolve_param(self.param_defaults, name)


ArgvBuilder: TypeAlias = Callable[[CommandContext], list[str]]
ArgvItem: TypeAlias = str | ArgvBuilder


def render(items: Iterable[ArgvItem], ctx: CommandContext) -> list[str]:
    out: list[str] = []
    for item in items:
        if isinstance(item, str):
            out.append(item)
        else:
            out.extend(item(ctx))
    return out


def _env_toggle(
    name: str, default: bool, on_flag: str, off_flag: str | None = None, *, strict: bool = False
) -> list[str]:
    """``[on_flag]`` when the boolean env toggle is on, else ``[off_flag]`` (or nothing).

    ``strict=True`` (execution-plane and stop/exit/pause risk toggles) keeps the fail-closed
    ``env_bool_strict`` parsing, where a garbage value is always off.
    """
    if env_bool_strict(name, default) if strict else _env_flag(name, default):
        return [on_flag]
    return [off_flag] if off_flag else []


def _env_optional(flag: str, name: str, default: str = "") -> list[str]:
    """``[flag, value]``, or nothing when the value (the env var, else ``default``) is blank."""
    raw = argv_number(name, env_raw(name, default).strip())
    return [flag, raw] if raw else []


# --------------------------------------------------------------------------- argv items


def paper(relative: str) -> ArgvBuilder:
    """A path under the paper data directory."""
    return lambda ctx: [str(ctx.paper_dir / relative)]


def paper_root(ctx: CommandContext) -> list[str]:
    """The paper data directory itself."""
    return [str(ctx.paper_dir)]


def data(relative: str) -> ArgvBuilder:
    """A path under the data directory."""
    return lambda ctx: [str(ctx.data_dir / relative)]


def param_flags(*pairs: tuple[str, str]) -> ArgvBuilder:
    """``(cli_flag, env_name)`` pairs as ``[flag, value, ...]`` in order, defaults from YAML."""
    return lambda ctx: [part for flag, name in pairs for part in (flag, ctx.param(name))]


def param_nonblank(flag: str, name: str) -> ArgvBuilder:
    """Like :func:`param_flags`, but a blank env value also falls back to the YAML default."""
    return lambda ctx: [flag, ctx.param(name).strip() or ctx.param_defaults[name]]


def env_value(name: str, default: str) -> ArgvBuilder:
    """The env var exactly as set, else ``default``."""
    return lambda _ctx: [argv_number(name, env_raw(name, default))]


def env_nonblank(name: str, default: str) -> ArgvBuilder:
    """The stripped env var, else ``default`` (also when blank)."""
    return lambda _ctx: [argv_number(name, env_str(name, default))]


def env_optional(flag: str, name: str, default: str = "") -> ArgvBuilder:
    """``[flag, value]`` only when the value (the env var, else ``default``) is not blank."""
    return lambda _ctx: _env_optional(flag, name, default)


def env_toggle(
    name: str, default: bool, on_flag: str, off_flag: str | None = None, *, strict: bool = False
) -> ArgvBuilder:
    """One of two flags by a boolean env var; ``strict=True`` for execution and risk toggles."""
    return lambda _ctx: _env_toggle(name, default, on_flag, off_flag, strict=strict)


def flag_if(is_on: Callable[[], bool], on_flag: str, off_flag: str | None = None) -> ArgvBuilder:
    """One of two flags by a typed accessor of ``hl_quant.common.env``."""
    return lambda _ctx: [on_flag] if is_on() else ([off_flag] if off_flag else [])


def telegram(flag: str = "--telegram") -> ArgvBuilder:
    """``flag`` when the run may post to Telegram."""
    return lambda ctx: [flag] if ctx.telegram else []
