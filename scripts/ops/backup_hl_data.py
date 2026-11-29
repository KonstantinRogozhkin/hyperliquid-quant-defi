#!/usr/bin/env python3
"""Atomic tar.gz backup & retention rotation for Hyperliquid Quant DeFi data/ ledgers."""

from __future__ import annotations

import argparse
import os
import tarfile
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_KEEP = 14


def _should_include(rel_path: Path) -> bool:
    parts = rel_path.parts
    if not parts:
        return False
    if parts[0] in {"backups", ".locks", "logs"}:
        return False
    name = rel_path.name
    if name.startswith(".tmp") or name.endswith(".tmp.json") or name.endswith(".tmp.parquet") or name.endswith(".lock"):
        return False
    return rel_path.suffix in {".json", ".parquet", ".jsonl"}


def create_data_backup(
    data_root: Path,
    *,
    backup_dir: Path | None = None,
    keep: int = DEFAULT_KEEP,
    now_utc: datetime | None = None,
    dry_run: bool = False,
) -> dict[str, object]:
    """Create compressed ``hl_data_YYYYMMDD_HHMMSS.tar.gz`` snapshot and prune older archives."""
    root = Path(data_root)
    dest_dir = Path(backup_dir) if backup_dir is not None else (root / "backups")
    now = now_utc or datetime.now(tz=timezone.utc)
    stamp = now.strftime("%Y%m%d_%H%M%S")
    archive_path = dest_dir / f"hl_data_{stamp}.tar.gz"

    files_to_pack: list[tuple[Path, Path]] = []
    if root.exists():
        for p in sorted(root.rglob("*")):
            if not p.is_file():
                continue
            rel = p.relative_to(root)
            if _should_include(rel):
                files_to_pack.append((p, rel))

    if dry_run:
        return {
            "status": "dry_run",
            "archive_path": str(archive_path),
            "files_count": len(files_to_pack),
            "pruned": [],
        }

    dest_dir.mkdir(parents=True, exist_ok=True)
    tmp_path = dest_dir / f".tmp_hl_data_{stamp}_{os.getpid()}.tar.gz"
    try:
        with tarfile.open(tmp_path, "w:gz") as tf:
            for src, rel in files_to_pack:
                tf.add(src, arcname=str(rel))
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
        "status": "ok",
        "archive_path": str(archive_path),
        "files_count": len(files_to_pack),
        "bytes": archive_path.stat().st_size if archive_path.exists() else 0,
        "retained_count": min(len(existing), keep_n),
        "pruned": pruned,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Create rotated tar.gz backup of data/ ledgers")
    ap.add_argument("--data-root", default=os.environ.get("HL_DATA_ROOT", "data"))
    ap.add_argument("--backup-dir", default=None)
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
        f"bytes={res.get('bytes', 0)} pruned={len(res.get('pruned') or [])}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
