"""Version of a ledger's ``state.json``: the field, the check and the upgrade steps (ADR-005).

Every checkpoint written through ``storage.paper_ledger`` or ``storage.fund_ledger`` carries the integer
``state_format``. A file without it was written before the field existed and is version 1. A file newer than the
running code stops the tick before anything is written: after a rollback the old code must not guess what the new
fields mean, and must not start the book again from its initial capital.

The field lives in the file only. :meth:`StateFormat.load` takes it off, so it never reaches the numbers, the tick
rows or a function's result. It is not a file of its own: the state is published last and atomically, and code
without this module refuses a pending tick with an unknown file name (``tick_commit._publish``).

A book that changes its format declares its own ``StateFormat(2, {1: step})`` and passes it to both the read and the
commit. Everything else stays on version 1, so a rollback of one book does not stop the others.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

STATE_FORMAT_KEY = "state_format"


class StateFormatError(ValueError):
    """The checkpoint is not readable by this code. The file is intact and must stay as it is."""


@dataclass(frozen=True)
class StateFormat:
    """Newest version the code reads and the one it writes; ``upgrades[n]`` turns a state of version n into n + 1."""

    version: int = 1
    upgrades: Mapping[int, Callable[[dict[str, Any]], dict[str, Any]]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.version < 1 or sorted(self.upgrades) != list(range(1, self.version)):
            raise ValueError(f"State format {self.version} needs one upgrade step for every version from 1")

    def load(self, doc: Mapping[str, Any], path: Path) -> dict[str, Any]:
        """The state without its version field, upgraded in memory. The next commit writes the result."""
        state = dict(doc)
        found = state.pop(STATE_FORMAT_KEY, 1)
        name = f"{path.parent.name}/{path.name}"
        if type(found) is not int or found < 1:
            raise StateFormatError(f"Invalid {STATE_FORMAT_KEY} {found!r} in {name}")
        if found > self.version:
            raise StateFormatError(
                f"{name} has state format {found}, this build reads up to {self.version}. Nothing was changed: "
                "deploy the newer build again or restore a copy made before it (Operations runbook, section 2c)"
            )
        for version in range(found, self.version):
            state = self.upgrades[version](state)
        return state

    def dump(self, state: Mapping[str, Any]) -> dict[str, Any]:
        """The document to write: the version first, then the state as it is."""
        return {STATE_FORMAT_KEY: self.version, **{k: v for k, v in state.items() if k != STATE_FORMAT_KEY}}


__all__ = ["STATE_FORMAT_KEY", "StateFormat", "StateFormatError"]
