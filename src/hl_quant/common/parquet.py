"""Bounded read-only Parquet snapshots for concurrent dashboard consumers."""

from __future__ import annotations

from functools import lru_cache
import os
from pathlib import Path
import stat
import threading
from typing import Any

import pandas as pd
import pyarrow.parquet as pq

DEFAULT_PARQUET_MAX_AGE_DAYS = 30.0
DEFAULT_PARQUET_MAX_ROWS = 50_000


_GLOBAL_PARQUET_CACHE: dict[Path, tuple[tuple[int, int, int, int], pd.DataFrame]] = {}
_GLOBAL_PARQUET_LOCK = threading.Lock()
_PARQUET_READ_LOCKS = tuple(threading.Lock() for _ in range(64))


def _parquet_version(path: Path) -> tuple[int, int, int, int]:
    st = path.stat()
    if not stat.S_ISREG(st.st_mode):
        raise OSError("Expected a regular Parquet file")
    return st.st_mtime_ns, st.st_size, st.st_ino, st.st_ctime_ns


def read_parquet_file(path: Path) -> pd.DataFrame:
    """Read a file that another process may replace at any moment.

    ``pd.read_parquet(path)`` opens the path twice, for the footer and for the data. A writer that replaces the file
    in between makes the read fail, and a failed read of a book's ticks looks like a book without history.
    """
    with path.open("rb") as stream:
        return pd.read_parquet(stream)


def first_tick_ms(path: Path) -> int:
    """Time of the first row of a tick ledger from the footer alone; 0 when there is none to read.

    The minute risk watch asks for it on every pass, so one version of a file is opened once.
    """
    try:
        return _first_tick_ms(path, _parquet_version(path))
    except (OSError, ValueError):  # ``ArrowInvalid`` is a ``ValueError``
        return 0


@lru_cache(maxsize=256)
def _first_tick_ms(path: Path, _version: tuple[int, int, int, int]) -> int:
    with path.open("rb") as stream:
        footer = pq.ParquetFile(stream).metadata
        clock = next((c for c in ("tick_ms", "ts_ms", "tick_hour_ms") if c in footer.schema.names), None)
        if clock is None:
            return 0
        column = footer.schema.names.index(clock)
        stats = [footer.row_group(i).column(column).statistics for i in range(footer.num_row_groups)]
        firsts = [s.min for s in stats if s is not None and s.has_min_max]
    return int(min(firsts, default=0))


def read_parquet_cached(
    path: Path,
    parquet_cache: dict[Path, pd.DataFrame] | None = None,
) -> pd.DataFrame | None:
    """Share read-only frames. Serialize cold reads per stripe, never across all files."""
    key = path.resolve()
    if parquet_cache is not None and key in parquet_cache:
        return parquet_cache[key]
    try:
        with _PARQUET_READ_LOCKS[hash(key) % len(_PARQUET_READ_LOCKS)]:
            version = _parquet_version(key)
            with _GLOBAL_PARQUET_LOCK:
                cached = _GLOBAL_PARQUET_CACHE.get(key)
            if cached is not None and cached[0] == version:
                df = cached[1]
            else:
                df = read_parquet_file(key)
                # A writer may have atomically replaced this file while Arrow read it.
                if _parquet_version(key) == version:
                    with _GLOBAL_PARQUET_LOCK:
                        if key not in _GLOBAL_PARQUET_CACHE and len(_GLOBAL_PARQUET_CACHE) >= 64:
                            _GLOBAL_PARQUET_CACHE.pop(next(iter(_GLOBAL_PARQUET_CACHE)))
                        _GLOBAL_PARQUET_CACHE[key] = (version, df)
    except Exception:
        return None
    if parquet_cache is not None:
        parquet_cache[key] = df
    return df


def write_parquet_atomic(path: Path, df: pd.DataFrame) -> None:
    """Atomically write ``df`` to ``path`` using a pid/thread-unique temp file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        df.to_parquet(tmp, index=False)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)


def append_parquet_bounded(
    path: Path,
    rows: list[dict[str, Any]],
    *,
    max_age_days: float = DEFAULT_PARQUET_MAX_AGE_DAYS,
    max_rows: int = DEFAULT_PARQUET_MAX_ROWS,
) -> pd.DataFrame:
    """Append ``rows`` to a Parquet file with optional ``ts_ms`` age and row-count retention."""
    if not rows:
        return pd.read_parquet(path) if path.is_file() else pd.DataFrame()
    new_df = pd.DataFrame(rows)
    combined = pd.concat([pd.read_parquet(path), new_df], ignore_index=True) if path.is_file() else new_df
    if max_age_days > 0.0 and "ts_ms" in combined.columns and not combined.empty:
        ts_num = pd.to_numeric(combined["ts_ms"], errors="coerce")
        if ts_num.notna().any():
            cutoff = float(ts_num.max()) - float(max_age_days) * 86_400_000.0
            combined = combined.loc[ts_num.isna() | (ts_num >= cutoff)].reset_index(drop=True)
    if max_rows > 0 and len(combined) > max_rows:
        combined = combined.tail(max_rows).reset_index(drop=True)
    write_parquet_atomic(path, combined)
    return combined
