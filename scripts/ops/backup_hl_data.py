#!/usr/bin/env python3
"""Atomic tar.gz backup & retention rotation for Hyperliquid Quant DeFi data/ ledgers."""

from __future__ import annotations

import argparse
import logging
import os
import shutil
import sqlite3
import tarfile
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import NotRequired, TypedDict

DEFAULT_KEEP = 14
_SQLITE_SUFFIXES = frozenset({".sqlite", ".sqlite3", ".db"})
_EXCLUDED_TOP_DIRS = frozenset({"backups", "logs"})
_EXCLUDED_ENDINGS = (".tmp", ".tmp.json", ".tmp.parquet", ".lock", ".flock", ".log", ".tar.gz", "-wal", "-shm", "-journal")


def _is_excluded(rel_path: Path) -> bool:
    """Temp, lock and log files, SQLite sidecars and the backups themselves."""
    parts = rel_path.parts
    if not parts or parts[0] in _EXCLUDED_TOP_DIRS or any(part.startswith(".") for part in parts):
        return True
    return rel_path.name.endswith(_EXCLUDED_ENDINGS)


def _should_include(rel_path: Path) -> bool:
    # Everything but the exclusions: an allowlist of suffixes silently dropped rotated ledgers (``*.jsonl.1``).
    return not _is_excluded(rel_path) and rel_path.suffix.lower() not in _SQLITE_SUFFIXES


def _discover_sqlite_files(data_root: Path) -> list[Path]:
    root = Path(data_root)
    if not root.exists():
        return []
    return [
        p
        for p in sorted(root.rglob("*"))
        if p.suffix.lower() in _SQLITE_SUFFIXES and p.is_file() and not _is_excluded(p.relative_to(root))
    ]


def _stable_copy(src: Path, dst: Path) -> None:
    """Copy first, then archive: a live file that shrinks while tarfile reads it would break the whole archive."""
    try:
        shutil.copy2(src, dst)
    except FileNotFoundError:
        raise
    except OSError:
        time.sleep(0.2)
        shutil.copy2(src, dst)


def _hot_backup_sqlite(src: Path, dst: Path, *, timeout: float = 5.0) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    src_conn = sqlite3.connect(str(src), timeout=timeout)
    try:
        dst_conn = sqlite3.connect(str(dst), timeout=timeout)
        try:
            src_conn.backup(dst_conn)
            dst_conn.execute("PRAGMA journal_mode=DELETE;")
            dst_conn.commit()
        finally:
            dst_conn.close()
    finally:
        src_conn.close()


class BackupResult(TypedDict):
    status: str
    archive_path: str
    files_count: int
    pruned: list[str]
    bytes: NotRequired[int]
    retained_count: NotRequired[int]
    skipped: NotRequired[list[str]]


def create_data_backup(
    data_root: Path,
    *,
    backup_dir: Path | None = None,
    keep: int = DEFAULT_KEEP,
    now_utc: datetime | None = None,
    dry_run: bool = False,
) -> BackupResult:
    """Create compressed ``hl_data_YYYYMMDD_HHMMSS.tar.gz`` snapshot and prune older archives.

    A file that could not be read is listed in ``skipped`` and makes the status ``partial``.
    """
    root = Path(data_root)
    dest_dir = Path(backup_dir) if backup_dir is not None else (root / "backups")
    now = now_utc or datetime.now(tz=timezone.utc)
    stamp = now.strftime("%Y%m%d_%H%M%S")
    archive_path = dest_dir / f"hl_data_{stamp}.tar.gz"

    files_to_pack: list[tuple[Path, Path]] = [
        (p, p.relative_to(root))
        for p in (sorted(root.rglob("*")) if root.exists() else ())
        if p.is_file() and _should_include(p.relative_to(root))
    ]
    sqlite_files = _discover_sqlite_files(root)
    packed_count = len(files_to_pack) + len(sqlite_files)

    if dry_run:
        return {"status": "dry_run", "archive_path": str(archive_path), "files_count": packed_count, "pruned": []}

    dest_dir.mkdir(parents=True, exist_ok=True)
    tmp_path = dest_dir / f".tmp_hl_data_{stamp}_{os.getpid()}.tar.gz"
    packed_count = 0
    skipped: list[str] = []
    try:
        with tempfile.TemporaryDirectory(prefix="hl_sqlite_backup_") as tmp_dir_str:
            tmp_dir = Path(tmp_dir_str)
            with tarfile.open(tmp_path, "w:gz") as tf:
                jobs = [(src, _stable_copy) for src, _rel in files_to_pack]
                for src, copy in [*jobs, *((db, _hot_backup_sqlite) for db in sqlite_files)]:
                    snap_path = tmp_dir / f"snap_{src.name}"
                    snap_path.unlink(missing_ok=True)
                    try:
                        copy(src, snap_path)
                    except FileNotFoundError as exc:
                        logging.getLogger(__name__).warning("backup skipped vanished file %s: %s", src, exc)
                        continue
                    except (OSError, sqlite3.Error) as exc:
                        logging.getLogger(__name__).warning("backup could not read %s: %s", src, exc)
                        skipped.append(str(src.relative_to(root)))
                        continue
                    tf.add(snap_path, arcname=str(src.relative_to(root)))
                    snap_path.unlink()
                    packed_count += 1
        tmp_path.replace(archive_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)

    keep_n = max(1, int(keep))
    existing = sorted(dest_dir.glob("hl_data_*.tar.gz"), key=lambda p: p.name, reverse=True)
    pruned: list[str] = []
    for old in existing[keep_n:]:
        old.unlink(missing_ok=True)
        pruned.append(str(old))

    return {
        "status": "partial" if skipped else "ok",
        "archive_path": str(archive_path),
        "files_count": packed_count,
        "bytes": archive_path.stat().st_size if archive_path.exists() else 0,
        "retained_count": min(len(existing), keep_n),
        "pruned": pruned,
        "skipped": skipped,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Create rotated tar.gz backup of data/ ledgers")
    ap.add_argument("--data-root", default=os.environ.get("HL_DATA_ROOT", "data"))
    ap.add_argument("--backup-dir", default=None, help="use another volume: the default does not survive its loss")
    ap.add_argument("--keep", type=int, default=DEFAULT_KEEP)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    res = create_data_backup(
        Path(args.data_root),
        backup_dir=Path(args.backup_dir) if args.backup_dir else None,
        keep=int(args.keep),
        dry_run=bool(args.dry_run),
    )
    print(
        f"[{res['status']}] archive={res['archive_path']} files={res['files_count']} "
        f"bytes={res.get('bytes', 0)} pruned={len(res['pruned'])} skipped={res.get('skipped', [])}"
    )
    return 1 if res["status"] == "partial" else 0


if __name__ == "__main__":
    raise SystemExit(main())
