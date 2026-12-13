"""Bounded read-only Parquet snapshots for concurrent dashboard consumers."""

from __future__ import annotations

from pathlib import Path
import stat
import threading

import pandas as pd


_GLOBAL_PARQUET_CACHE: dict[Path, tuple[tuple[int, int, int, int], pd.DataFrame]] = {}
_GLOBAL_PARQUET_LOCK = threading.Lock()
_PARQUET_READ_LOCKS = tuple(threading.Lock() for _ in range(64))


def _parquet_version(path: Path) -> tuple[int, int, int, int]:
    st = path.stat()
    if not stat.S_ISREG(st.st_mode):
        raise OSError("Expected a regular Parquet file")
    return st.st_mtime_ns, st.st_size, st.st_ino, st.st_ctime_ns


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
                df = pd.read_parquet(key)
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
