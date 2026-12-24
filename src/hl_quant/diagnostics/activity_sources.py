"""Bounded reads behind the activity log (``hl_quant.hl_activity_log``): what is kept and what is cut."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
import json
from pathlib import Path
from typing import Any

import pandas as pd

from hl_quant.common.degradation import note_degraded


def tail_records(tail_fn: Callable[[Path, int], list[str]], path: Path, limit: int) -> list[tuple[str, dict[str, Any]]]:
    """Return ``(raw_line, record)`` pairs; the raw line is the record's stable identity key."""
    out: list[tuple[str, dict[str, Any]]] = []
    for line in tail_fn(path, limit):
        try:
            rec = json.loads(line)
        except ValueError as exc:
            note_degraded(__name__, "jsonl_line", exc)
            continue
        if isinstance(rec, dict):
            out.append((line, rec))
    return out


def audit_tail(
    tail_fn: Callable[[Path, int], list[str]], data_root: Path, rel_path: str, limit: int, hidden: Counter[str]
) -> list[tuple[str, dict[str, Any]]]:
    """Newest ``limit`` records; one more is read to learn that older ones were cut."""
    records = tail_records(tail_fn, data_root / rel_path, limit + 1)
    hidden[rel_path] += max(0, len(records) - limit)
    return records[-limit:]


def recent_trade_rows(df: pd.DataFrame, limit: int) -> pd.DataFrame:
    """The newest rows plus the newest closes and stops: hourly rebalance rows must not push a stop out."""
    closing = pd.Series(False, index=range(len(df)))
    if "action" in df.columns:
        actions = df["action"].astype(str).str.upper().reset_index(drop=True)
        closing |= actions.str.startswith(("CLOSE", "SETTLEMENT_CLOSE", "EXIT", "UNWIND"))
    for col in ("exit_reason", "reason"):
        if col in df.columns:
            closing |= df[col].astype(str).str.lower().str.contains("stop", regex=False).reset_index(drop=True)
    keep = set(range(max(0, len(df) - limit), len(df))) | set(closing.index[closing][-limit:])
    return df.iloc[sorted(keep)]


__all__ = ["audit_tail", "recent_trade_rows", "tail_records"]
