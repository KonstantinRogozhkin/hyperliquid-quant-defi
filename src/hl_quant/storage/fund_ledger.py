"""Recoverable publication of one Autopilot tick under the per-fund writer lock."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from hl_quant.common.state_format import StateFormat
from hl_quant.common.state_io import exclusive_directory, read_state
from hl_quant.storage.tick_commit import recover_tick, stage_tick

# All writers of these files use replace-on-write. Hard links provide an inexpensive
# private view of history. Only the allocator owns these files, never risk_watch.json.
_FILES = ("rebalances.parquet", "ticks.parquet", "netting_snapshot.json", "state.json")
# The live fund and every virtual portfolio.
FUND_FORMAT = StateFormat()


def read_fund_state(path: Path) -> dict[str, Any] | None:
    """The checkpoint a tick continues from. A state newer than this code stops the tick (``StateFormatError``)."""
    state = read_state(path)
    return None if state is None else FUND_FORMAT.load(state, path)


@contextmanager
def fund_tick(directory: Path, *, durable: bool = True) -> Iterator[Path]:
    """Recover and publish an allocator tick while holding the per-fund lock.

    ``durable=False`` only for scratch ledgers that are thrown away on failure.
    """
    with exclusive_directory(directory):
        recover_tick(directory, _FILES)
        with stage_tick(directory, _FILES, durable=durable) as stage:
            yield stage
