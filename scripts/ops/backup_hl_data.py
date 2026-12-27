#!/usr/bin/env python3
"""Copy the paper ledgers to HL_BACKUP_DIR, check a copy, or unpack one for recovery."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import signal
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from hl_quant.common.env import backup_dir, backup_max_total_gb, backup_min_free_gb  # noqa: E402
from hl_quant.storage.data_backup import (  # noqa: E402
    BackupError,
    create_data_backup,
    newest_archive,
    restore_archive,
    verify_archive,
    write_status,
)


def _stop(signum: int, _frame: object) -> None:
    raise SystemExit(128 + signum)  # unwinds the temporary directories; the default handler leaves them behind


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", default=os.environ.get("HL_DATA_ROOT", "data/paper"))
    ap.add_argument("--backup-dir", default=backup_dir(), help="outside the data volume (default: HL_BACKUP_DIR)")
    ap.add_argument("--archive", help="copy to check or restore (default: the newest complete one)")
    action = ap.add_mutually_exclusive_group()
    action.add_argument("--verify", action="store_true", help="unpack a copy into a temporary directory and read it")
    action.add_argument("--restore-to", metavar="DIR", help="unpack a verified copy into a new directory")
    action.add_argument("--accept-history-loss", action="store_true", help="copy a fund reset on purpose; older copies may go")
    ap.add_argument("--allow-partial", action="store_true", help="with --restore-to: unpack a copy known to be incomplete")
    args = ap.parse_args(argv)
    if args.allow_partial and not args.restore_to:
        ap.error("--allow-partial needs --restore-to")
    if not args.backup_dir and not args.archive:
        ap.error("set HL_BACKUP_DIR or pass --backup-dir")
    signal.signal(signal.SIGTERM, _stop)

    try:
        if args.verify or args.restore_to:
            archive = Path(args.archive) if args.archive else newest_archive(Path(args.backup_dir))
            check = (
                restore_archive(archive, Path(args.restore_to), allow_partial=args.allow_partial)
                if args.restore_to
                else verify_archive(archive)
            )
            report = {"archive": str(archive), **check, "files": len(check["files"])}
        else:
            os.nice(10)  # the ticks of the same container go first
            report = create_data_backup(
                Path(args.data_root), Path(args.backup_dir),
                max_total_bytes=int(backup_max_total_gb() * 1e9), min_free_bytes=int(backup_min_free_gb() * 1e9),
                accept_history_loss=args.accept_history_loss,
            )
            write_status(Path(args.data_root), report)
    except BackupError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if report["problems"]:
        accepted = args.allow_partial  # the operator has asked for exactly this copy
        print(f"{'Warning' if accepted else 'Error'}: backup is incomplete: {'; '.join(report['problems'])}", file=sys.stderr)
        return 0 if accepted else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
