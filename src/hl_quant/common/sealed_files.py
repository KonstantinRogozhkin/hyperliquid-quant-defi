"""Files of a closed day, kept compressed: ``2026-12-20.jsonl`` becomes ``2026-12-20.jsonl.xz`` (ADR-003 ``common``).

For history that is written once a tick or once an hour and then only read. Every byte stays: the compressed file is
read back and compared before the plain one goes. A reader names the plain file and gets the bytes of whichever of the
two is there. ``xzcat`` opens a sealed file by hand.
"""

from __future__ import annotations

import lzma
import os
from pathlib import Path

SEALED_SUFFIX = ".xz"
# 32 MB of memory. A day of snapshots shrinks 7-8 times, a fund packet 16 times (gzip: 4 and 9).
_PRESET = 3

__all__ = ["SEALED_SUFFIX", "list_files", "read_file", "seal_file"]


def _sealed(path: Path) -> Path:
    return path.with_name(path.name + SEALED_SUFFIX)


def _unpack(sealed: Path) -> bytes:
    packed = sealed.read_bytes()
    try:
        return lzma.decompress(packed)
    except lzma.LZMAError as exc:
        raise ValueError(f"{sealed.name} is damaged: {exc}") from exc


def read_file(path: Path) -> bytes:
    """The bytes of ``path``, plain or sealed. ``FileNotFoundError`` when there is neither."""
    try:
        return path.read_bytes()
    except FileNotFoundError:
        return _unpack(_sealed(path))


def list_files(root: Path, suffix: str) -> list[Path]:
    """The files below ``root`` that end in ``suffix``, plain or sealed, each once and under its plain name."""
    names = (p.with_name(p.name.removesuffix(SEALED_SUFFIX)) for p in root.rglob(f"*{suffix}*"))
    return sorted({p for p in names if p.name.endswith(suffix) and not p.name.startswith(".")})


def _fsync(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def seal_file(path: Path) -> None:
    """Replace ``path`` with its compressed form. The caller holds off other writers of the directory.

    Killed at any point, it leaves the plain file, the sealed one or both of them whole; the next call finishes the
    work. ``ValueError`` when a sealed file with other content is already there: both stay.
    """
    raw, target = path.read_bytes(), _sealed(path)
    try:
        sealed: bytes | None = _unpack(target)
    except (FileNotFoundError, ValueError):  # a damaged one has nothing the plain file lacks
        sealed = None
    if sealed is None:
        tmp = path.with_name(f".{target.name}.tmp")
        try:
            tmp.write_bytes(lzma.compress(raw, preset=_PRESET))
            _fsync(tmp)
            if _unpack(tmp) != raw:
                raise OSError(f"{path.name}: the compressed copy does not read back")
            os.replace(tmp, target)
            _fsync(path.parent)
        finally:
            tmp.unlink(missing_ok=True)
    elif sealed != raw:
        raise ValueError(f"{path.name} and {target.name} differ: both are kept")
    path.unlink()
