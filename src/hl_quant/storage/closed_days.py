"""Compression of the history that grows by 15 MB a day: allocation snapshots and AI Arena episodes of closed days.

``hl_allocation_archive/snapshots/<day>.jsonl`` and ``hl_ai_council/episodes/<day>/<ts>.json`` become ``.xz`` files next
to where they were. Read both through ``common.sealed_files``, which finds either form.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from hl_quant.common.sealed_files import seal_file
from hl_quant.common.state_io import exclusive_directory

SNAPSHOTS_DIR = "hl_allocation_archive/snapshots"
EPISODES_DIR = "hl_ai_council/episodes"
_DAY = "[0-9]" * 4 + "-[0-9][0-9]-[0-9][0-9]"


def seal_closed_days(data_root: Path, *, first_open_day: str) -> dict[str, Any]:
    """Compress every file of the days before ``first_open_day`` (``YYYY-MM-DD``), which nobody writes any more."""
    closed = [p for p in (data_root / SNAPSHOTS_DIR).glob(f"{_DAY}.jsonl") if p.stem < first_open_day]
    for day in (data_root / EPISODES_DIR).glob(_DAY):
        if day.name < first_open_day:
            closed.extend(day.glob("[0-9]*.json"))
    errors: list[str] = []
    for path in sorted(closed):
        try:
            with exclusive_directory(path.parent):  # the daily backup copies a directory under the same lock
                seal_file(path)
        except (OSError, ValueError) as exc:  # the plain file is still there: the next run tries again
            errors.append(f"{path.name}: {type(exc).__name__}: {str(exc)[:200]}")
    return {"files": len(closed) - len(errors), "errors": errors}
