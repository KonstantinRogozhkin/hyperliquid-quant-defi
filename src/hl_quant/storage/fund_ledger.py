"""Recoverable publication of one Autopilot tick under the per-fund writer lock."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from hl_quant.common.state_io import exclusive_directory
from hl_quant.storage.tick_commit import recover_tick, stage_tick

# All writers of these files use replace-on-write. Hard links provide an inexpensive
# private view of history. Only the allocator owns these files, never risk_watch.json.
_FILES = ("rebalances.parquet", "ticks.parquet", "netting_snapshot.json", "state.json")


@contextmanager
def fund_tick(directory: Path, *, durable: bool = True) -> Iterator[Path]:
    """Recover and publish an allocator tick while holding the per-fund lock.

    ``durable=False`` only for scratch ledgers (forward-trial profiles) that are thrown away on failure.
    """
    with exclusive_directory(directory):
        recover_tick(directory, _FILES)
        with stage_tick(directory, _FILES, durable=durable) as stage:
            yield stage
