"""Recoverable per-strategy paper ledgers. All history is published before state."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
import fcntl
from functools import wraps
import hashlib
import os
from pathlib import Path
import threading
from typing import Any, ParamSpec, TypeVar

import pandas as pd

from hl_quant.common.io import write_json_atomic
from hl_quant.common.num import opt_finite_float
from hl_quant.common.state_io import exclusive_directory, read_state
from hl_quant.storage.tick_commit import append_frame, recover_tick, stage_tick

_HISTORY = ("ticks.parquet", "trades.parquet")
_FILES = (*_HISTORY, "state.json")
_P = ParamSpec("_P")
_R = TypeVar("_R")
_held = threading.local()


def _present(path: Path) -> bool:
    try:
        path.lstat()
    except FileNotFoundError:
        return False
    return True


def _validate_checkpoint(
    state: dict[str, Any], *, nonnegative: bool, positions_type: type | tuple[type, ...] = dict
) -> None:
    equity = opt_finite_float(state.get("equity_usd"))
    positions = state.get("positions")
    legs = list(positions.values()) if isinstance(positions, dict) else positions or []
    if (
        equity is None
        or (nonnegative and equity < 0)
        or not isinstance(positions, positions_type)
        or not all(isinstance(pos, dict) for pos in legs)
    ):
        raise ValueError("Invalid paper checkpoint for existing ledger")


def read_paper_state(
    path: Path, *, strict: bool = False, positions_type: type | tuple[type, ...] = dict
) -> dict[str, Any] | None:
    """Legacy child strategies can bootstrap broken JSON only before their first row."""
    active = any(_present(path.parent / name) for name in _HISTORY)
    try:
        state = read_state(path)
    except ValueError:
        if active or strict:
            raise
        return None
    if active:
        if state is None:
            raise ValueError("Missing paper checkpoint for existing ledger")
        _validate_checkpoint(state, nonnegative=strict, positions_type=positions_type)
    return state


def checkpoint_version(directory: Path) -> str:
    """Compare separate XS planning and settlement calls, even at the same timestamp."""
    path = directory / "state.json"
    if not _present(path):
        return ""
    return hashlib.sha256(path.read_bytes()).hexdigest()


@contextmanager
def paper_ledger_lock(directory: Path, *, legacy_lock: bool = False) -> Iterator[None]:
    """Keep the existing XS/Stat-Arb lock inode. The combiner nests calls on one thread."""
    directory.mkdir(parents=True, exist_ok=True)
    key = (os.getpid(), directory.resolve())
    held = getattr(_held, "directories", frozenset())
    if key in held:
        yield
        return
    with ExitStack() as locks:
        # Preserve interoperability with older XS and Stat-Arb workers during a rollout.
        lock_file = directory / ".ledger.lock"
        if legacy_lock or _present(lock_file):
            stream = locks.enter_context(lock_file.open("a"))
            fcntl.flock(stream, fcntl.LOCK_EX)
        locks.enter_context(exclusive_directory(directory))
        recover_tick(directory, _FILES)
        _held.directories = held | {key}
        try:
            yield
        finally:
            _held.directories = held


def serialized_tick(run: Callable[_P, _R]) -> Callable[_P, _R]:
    """Serialize the complete read/compute/publish cycle for a keyword-only state_dir."""

    @wraps(run)
    def locked(*args: _P.args, **kwargs: _P.kwargs) -> _R:
        directory = kwargs["state_dir"]
        if not isinstance(directory, Path):
            raise TypeError("state_dir must be a Path")
        with paper_ledger_lock(directory):
            return run(*args, **kwargs)

    return locked


def commit_paper_tick(
    directory: Path,
    state: dict[str, Any],
    *,
    ticks: list[dict[str, Any]],
    trades: list[dict[str, Any]],
    tick_key: list[str] | None = None,
    trade_key: list[str] | None = None,
    expected_version: str | None = None,
    require_nonnegative: bool = False,
    positions_type: type | tuple[type, ...] = dict,
    json_default: Callable[[Any], Any] | None = str,
) -> None:
    """Publish one recoverable decision per strategy, including exit-only updates."""
    with paper_ledger_lock(directory):
        if expected_version is not None and checkpoint_version(directory) != expected_version:
            raise ValueError("Stale paper plan: checkpoint changed since planning")
        _validate_checkpoint(state, nonnegative=require_nonnegative, positions_type=positions_type)
        with stage_tick(directory, _FILES) as stage:
            if ticks:
                append_frame(stage / "ticks.parquet", pd.DataFrame(ticks), dedup_subset=tick_key)
            if trades:
                append_frame(stage / "trades.parquet", pd.DataFrame(trades), dedup_subset=trade_key)
            write_json_atomic(stage / "state.json", state, json_default=json_default)
