"""Recoverable publication of one Autopilot tick under the per-fund writer lock."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
import hashlib
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from hl_quant.common.io import write_json_atomic
from hl_quant.common.state_io import exclusive_directory, read_state

# All writers of these files use replace-on-write. Hard links provide an inexpensive
# private view of history. Only the allocator owns these files, never risk_watch.json.
_FILES = ("rebalances.parquet", "ticks.parquet", "netting_snapshot.json", "state.json")
_MANIFEST = "commit.json"


def _sync(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _publish(directory: Path, pending: Path) -> None:
    """Finish a decided tick before any new NAV calculation, including on retry."""
    manifest = read_state(pending / _MANIFEST)
    if manifest is None:
        # A crash after removing the manifest can leave an empty directory.
        pending.rmdir()
        return
    if "state.json" not in manifest or set(manifest).difference(_FILES):
        raise ValueError("Invalid pending fund commit")
    # An earlier attempt may already have installed some files. Check every
    # destination or staged file before resuming. State is always installed last.
    remaining = []
    for name in _FILES:
        if name not in manifest:
            continue
        source = pending / name
        target = directory / name
        if source.is_file():
            remaining.append((source, target))
        else:
            source = target
        if _digest(source) != manifest[name]:
            raise ValueError(f"Invalid pending fund artifact: {name}")
    for source, target in remaining:
        os.replace(source, target)
    _sync(directory)
    (pending / _MANIFEST).unlink()
    pending.rmdir()
    _sync(directory)


@contextmanager
def fund_tick(directory: Path) -> Iterator[Path]:
    """Stage replace-on-write output. A directory rename is the commit decision."""
    with exclusive_directory(directory):
        pending = directory / ".pending-tick"
        if pending.exists():
            _publish(directory, pending)
        with TemporaryDirectory(prefix=".tmp-tick-", dir=directory) as scratch:
            stage = Path(scratch)
            for name in _FILES:
                try:
                    os.link(directory / name, stage / name)
                except FileNotFoundError:
                    continue
            yield stage
            changed = {}
            for name in _FILES:
                path = stage / name
                if not path.is_file():
                    continue
                if (directory / name).exists() and path.samefile(directory / name):
                    path.unlink()
                    continue
                _sync(path)
                changed[name] = _digest(path)
            if not changed:
                return
            if "state.json" not in changed:
                raise ValueError("Fund history changed without a checkpoint")
            write_json_atomic(stage / _MANIFEST, changed)
            _sync(stage / _MANIFEST)
            _sync(stage)
            os.replace(stage, pending)
            _sync(directory)
            _publish(directory, pending)
