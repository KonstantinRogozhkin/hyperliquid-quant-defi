"""Canonical JSON state-file helpers (ADR-003 ``common`` layer).

Replaces the private ``_read_json`` / ``_write_json_atomic`` /
``_atomic_write_json`` copies whose behaviour matches the majority variant
(audited 2026-12-11). Stdlib-only and import-cycle-free.

Semantics pinned here:

``read_json_safe(path, default=None)``
    Returns the parsed JSON **only if the top-level value is a ``dict``**.
    A missing path, a directory, an unreadable file, invalid UTF-8, malformed
    JSON, or a non-object top level (list, number, string, ``null``) all return
    ``default``. Any exception during read/parse is swallowed (``except
    Exception``), exactly like the original copies.

``write_json_atomic(path, payload, *, indent=2, json_default=str)``
    Creates parent directories, serializes with
    ``json.dumps(payload, indent=indent, default=json_default)`` (no trailing
    newline, keys not sorted, ``NaN`` allowed - the majority format), writes to
    a uniquely named hidden temp file in the **same directory** and publishes
    it with ``os.replace`` so readers only ever see the old or the new complete
    document. No ``fsync`` is issued (none of the original copies did).
    Serialization happens before any file is touched; on any failure the temp
    file is removed and the original target is left untouched. The temp file
    is created with the process umask (not ``mkstemp``'s ``0600``), so the
    published file keeps the same permissions as the original ``write_text``
    copies - important for read-only sidecar containers sharing ``data/``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
import json
import math
import os
from pathlib import Path
import threading
import time
from typing import Any, TypeVar

__all__ = ["csv_safe_cell", "dict_or_empty", "read_json_safe", "write_json_atomic"]


def csv_safe_cell(value: Any) -> Any:
    """Neutralize spreadsheet formula prefixes on strings and drop non-finite floats."""
    if value is None:
        return ""
    if isinstance(value, bool):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else ""
    if isinstance(value, int):
        return value
    s = str(value)
    return ("'" + s) if (s and s[0] in ("=", "+", "-", "@", "\t", "\r")) else s

_T = TypeVar("_T")


def dict_or_empty(value: object) -> dict[str, Any]:
    """Read a nested, optional JSON object without copying its contents."""
    return value if isinstance(value, dict) else {}


def read_json_safe(path: str | os.PathLike[str], default: _T = None) -> dict[str, Any] | _T:  # type: ignore[assignment]
    """Read a JSON object from ``path``; return ``default`` on any problem.

    Only a top-level JSON object (``dict``) is returned; everything else
    (missing/broken file, non-dict JSON) yields ``default``.
    """
    p = Path(path)
    if not p.is_file():
        return default
    try:
        obj = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return default
    return obj if isinstance(obj, dict) else default


def write_json_atomic(
    path: str | os.PathLike[str],
    payload: Mapping[str, Any] | Any,
    *,
    indent: int | None = 2,
    json_default: Callable[[Any], Any] | None = str,
) -> None:
    """Atomically replace ``path`` with ``payload`` serialized as JSON.

    See the module docstring for the exact format and failure semantics.
    """
    target = Path(path)
    text = json.dumps(payload, indent=indent, default=json_default)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(
        f".{target.name}.{os.getpid()}.{threading.get_ident()}.{time.time_ns()}.tmp"
    )
    try:
        with open(tmp, "x", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(tmp, target)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
