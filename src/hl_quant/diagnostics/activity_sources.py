"""Bounded reads behind the activity log (``hl_quant.hl_activity_log``): what is kept and what is cut."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
import json
from pathlib import Path
from typing import Any

import pandas as pd

from hl_quant.common.degradation import note_degraded
from hl_quant.common.io import dict_or_empty
from hl_quant.common.num import as_float, as_int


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


def executor_status_level(status: str) -> str:
    low = status.lower()
    if "fail" in low or "err" in low:
        return "error"
    return "warn" if any(k in low for k in ("skip", "block", "halt")) and "noop" not in low else "info"


def leg_reconciliation_text(rec: dict[str, Any]) -> tuple[str, str, str, str]:
    """``(level, title_en, title_ru, orders)`` of the executor's follow-up record: what it traded to even the legs out."""
    orders = [dict_or_empty(r.get("order")) for r in rec.get("orders") or [] if isinstance(r, dict)]
    signs = {"buy": "+", "sell": "-"}
    listed = "".join(
        f"{o.get('coin')} {signs.get(str(o.get('side')), '')}${as_float(o.get('notional_usd')):,.0f} · " for o in orders[:4]
    )
    if rec.get("status") == "aborted":
        unanswered = as_int(rec.get("unanswered_count"))
        more_en = f", orders without an answer: {unanswered}" if unanswered else ""
        more_ru = f", приказов без ответа биржи: {unanswered}" if unanswered else ""
        return "error", f"Executor: the leg check was cut short{more_en}", f"Исполнитель: сверка ног прервана ошибкой{more_ru}", listed
    if rec.get("status") != "ok":
        return "warn", "Executor: positions are not hedged", "Исполнитель: позиции не уравновешены", listed
    return "warn", "Executor evened out the legs", "Исполнитель выровнял ноги пары", listed
