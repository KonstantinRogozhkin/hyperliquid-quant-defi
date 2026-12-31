"""Files of a closed day, kept compressed: ``2026-12-20.jsonl`` becomes ``2026-12-20.jsonl.xz`` (ADR-003 ``common``).

For history that is written once a tick or once an hour and then only read. Every byte stays: the compressed file is
read back and compared before the plain one goes. A reader names the plain file and gets the bytes of whichever of the
two is there. ``xzcat`` opens a sealed file by hand.

The clock can go back to a closed day. Who appends calls ``unseal_file`` first. While both files are there the plain one
is the newer and has everything; should it not, ``seal_file`` joins the two.
"""

from __future__ import annotations

from collections.abc import Callable
import json
import lzma
import os
from pathlib import Path
from typing import Any

SEALED_SUFFIX = ".xz"
# 32 MB of memory. A day of snapshots shrinks 7-8 times, a fund packet 16 times (gzip: 4 and 9).
_PRESET = 3

__all__ = ["SEALED_SUFFIX", "has_file", "list_files", "read_file", "read_records", "seal_file", "unseal_file"]


def _sealed(path: Path) -> Path:
    return path.with_name(path.name + SEALED_SUFFIX)


def _unpack(sealed: Path) -> bytes:
    packed = sealed.read_bytes()
    try:
        return lzma.decompress(packed)
    except lzma.LZMAError as exc:
        raise ValueError(f"{sealed.name} is damaged: {exc}") from exc


def has_file(path: Path) -> bool:
    return path.exists() or _sealed(path).exists()


def read_file(path: Path) -> bytes:
    """The bytes of ``path``, plain or sealed. ``FileNotFoundError`` when there is neither."""
    try:
        return path.read_bytes()
    except FileNotFoundError:
        return _unpack(_sealed(path))


def read_records(path: Path) -> list[dict[str, Any]]:
    """The JSON objects of a log, one a line, oldest first. Torn lines are skipped, and no log has no records."""
    out: list[dict[str, Any]] = []
    for line in read_file(path).splitlines() if has_file(path) else ():
        try:
            record = json.loads(line)
        except ValueError:
            record = None
        if isinstance(record, dict):
            out.append(record)
    return out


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


def _publish(path: Path, stored: bytes, content: bytes, read: Callable[[Path], bytes]) -> None:
    """Put ``stored`` at ``path`` in one step, after it was read back as ``content``."""
    tmp = path.with_name(f".{path.name}.tmp")
    try:
        tmp.write_bytes(stored)
        _fsync(tmp)
        if read(tmp) != content:
            raise OSError(f"{path.name}: the new file does not read back")
        os.replace(tmp, path)
        _fsync(path.parent)
    finally:
        tmp.unlink(missing_ok=True)


def _joined(sealed: bytes, plain: bytes) -> bytes:
    """The lines of both logs: ``plain`` as it is when it goes on from ``sealed``, else its new lines after ``sealed``."""
    if plain.startswith(sealed):
        return plain
    known = set(sealed.splitlines())
    new = [line for line in plain.splitlines() if line not in known]
    if not new:
        return sealed
    return sealed.removesuffix(b"\n") + b"\n" + b"\n".join(new) + b"\n"


def seal_file(path: Path) -> None:
    """Replace ``path`` with its compressed form. The caller holds off other writers of the directory.

    Killed at any point, it leaves the plain file, the sealed one or both of them whole; the next call finishes the
    work. A sealed file that is already there gets the new lines of a log (``.jsonl``) and gives way to a newer document.
    """
    content, target = path.read_bytes(), _sealed(path)
    try:
        sealed: bytes | None = _unpack(target)
    except (FileNotFoundError, ValueError):  # a damaged one has nothing the plain file lacks
        sealed = None
    if sealed is not None and path.suffix == ".jsonl":
        content = _joined(sealed, content)
    if sealed != content:
        _publish(target, lzma.compress(content, preset=_PRESET), content, _unpack)
    path.unlink()


def unseal_file(path: Path) -> None:
    """Make a sealed file plain again for a writer that appends. The sealed one stays until ``seal_file`` replaces it.

    ``ValueError`` when it is damaged: a new file in its place would hide what is left of it.
    """
    if not path.exists() and _sealed(path).exists():
        content = _unpack(_sealed(path))
        _publish(path, content, content, Path.read_bytes)
