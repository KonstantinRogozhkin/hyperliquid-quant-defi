"""Strict reads and single-writer sections for persistent worker state."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
from typing import Any


def read_state(path: Path) -> dict[str, Any] | None:
    """Only a missing file is a cold start. Never hide unreadable or invalid state."""
    try:
        path.lstat()
    except FileNotFoundError:
        return None
    obj = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(obj, dict) or not obj:
        raise ValueError(f"Invalid state object in {path.name}")
    return obj


@contextmanager
def exclusive_directory(directory: Path) -> Iterator[None]:
    """Serialize writers on the stable parent inode, even when files are replaced."""
    directory.mkdir(parents=True, exist_ok=True)
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)
