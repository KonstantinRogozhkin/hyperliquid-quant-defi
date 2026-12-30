"""Recoverable publication of replace-on-write files under a caller-owned writer lock."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
import hashlib
import os
import re
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from hl_quant.common.io import write_json_atomic
from hl_quant.common.state_io import read_state

_MANIFEST = "commit.json"
_SCRATCH_PREFIX = ".tmp-tick-"
_OWNER = ".hl-tick-writer"
# Unfinished files of ``write_json_atomic``, ``write_parquet_atomic`` and the fund's one-time history repair.
_TEMP = re.compile(r"^\.(.+\.(?:json|parquet))\.\d+\.\d+(?:\.[0-9a-f]+)?\.tmp(?:\.parquet)?$")


def append_frame(path: Path, new_df: pd.DataFrame, *, dedup_subset: list[str] | None = None) -> None:
    """Read errors must abort the tick. Never replace unreadable history with its tail."""
    if new_df.empty:
        return
    combined = pd.concat([pd.read_parquet(path), new_df], ignore_index=True) if path.is_file() else new_df
    if dedup_subset and all(col in combined.columns for col in dedup_subset):
        combined = combined.drop_duplicates(subset=dedup_subset, keep="last").reset_index(drop=True)
    tmp = path.with_suffix(".tmp.parquet")
    combined.to_parquet(tmp, index=False)
    tmp.replace(path)


def _sync(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _publish(directory: Path, pending: Path, files: tuple[str, ...]) -> None:
    """Finish a decided tick before any new calculation, including on retry."""
    manifest = read_state(pending / _MANIFEST)
    if manifest is None:
        # A crash after removing the manifest can leave an empty directory.
        pending.rmdir()
        return
    if "state.json" not in manifest or set(manifest).difference(files):
        raise ValueError("Invalid pending ledger commit")
    # An earlier attempt may already have installed some files. Check every
    # destination or staged file before resuming. State is always installed last.
    remaining = []
    for name in files:
        if name not in manifest:
            continue
        source = pending / name
        target = directory / name
        if source.is_file():
            remaining.append((source, target))
        else:
            source = target
        if _digest(source) != manifest[name]:
            raise ValueError(f"Invalid pending ledger artifact: {name}")
    for source, target in remaining:
        os.replace(source, target)
    _sync(directory)
    _sync(pending)
    (pending / _MANIFEST).unlink()
    pending.rmdir()
    _sync(directory)


def _discard_unpublished(directory: Path, files: tuple[str, ...]) -> None:
    """Clean only marked scratch space from a killed writer under the same lock."""
    known = {*files, _MANIFEST}
    known.update(Path(name).with_suffix(".tmp.parquet").name for name in files if name.endswith(".parquet"))
    for scratch in directory.glob(f"{_SCRATCH_PREFIX}*"):
        owner = scratch / _OWNER
        if scratch.is_symlink() or not scratch.is_dir() or owner.is_symlink() or not owner.is_file():
            continue
        if owner.read_bytes() != scratch.name.encode():
            continue
        stage = scratch / "files"
        if stage.is_symlink() or any(p not in (stage, owner) for p in scratch.iterdir()):
            continue
        if stage.is_dir():
            artifacts = list(stage.iterdir())
            for path in artifacts:
                temp = _TEMP.fullmatch(path.name)
                if (
                    path.is_symlink()
                    or not path.is_file()
                    or (path.name not in known and (temp is None or temp[1] not in known))
                ):
                    break
            else:
                for path in artifacts:
                    path.unlink()
                stage.rmdir()
        if not stage.exists():
            owner.unlink()
            scratch.rmdir()


def recover_tick(directory: Path, files: tuple[str, ...]) -> None:
    """Finish any committed transaction before loading the previous state."""
    _discard_unpublished(directory, files)
    pending = directory / ".pending-tick"
    try:
        pending.lstat()
    except FileNotFoundError:
        return
    _publish(directory, pending, files)


@contextmanager
def stage_tick(directory: Path, files: tuple[str, ...], *, durable: bool = True) -> Iterator[Path]:
    """Stage replace-on-write output. A directory rename is the commit decision.

    The caller holds the same lock from recovery through publication. Hard links
    allow cheap access to history. Writers must replace files, never edit in place.
    ``durable=False`` is for scratch ledgers that are discarded on any failure: the
    same files are published, state last, without fsync, digests or a commit record.
    """
    pending = directory / ".pending-tick"
    with TemporaryDirectory(prefix=_SCRATCH_PREFIX, dir=directory) as scratch:
        workspace = Path(scratch)
        (workspace / _OWNER).write_bytes(workspace.name.encode())
        stage = workspace / "files"
        stage.mkdir()
        for name in files:
            try:
                os.link(directory / name, stage / name)
            except FileNotFoundError:
                continue
        yield stage
        changed = {}
        for name in files:
            path = stage / name
            if not path.is_file():
                continue
            if (directory / name).exists() and path.samefile(directory / name):
                path.unlink()
                continue
            if durable:
                _sync(path)
                changed[name] = _digest(path)
            else:
                changed[name] = ""
        if not changed:
            return
        if "state.json" not in changed:
            raise ValueError("Ledger history changed without a checkpoint")
        if not durable:
            # The checkpoint is installed last, as in ``_publish``.
            for name in sorted(changed, key=lambda name: name == "state.json"):
                os.replace(stage / name, directory / name)
            return
        write_json_atomic(stage / _MANIFEST, changed)
        _sync(stage / _MANIFEST)
        _sync(stage)
        os.replace(stage, pending)
        _sync(workspace)
        _sync(directory)
        _publish(directory, pending, files)
