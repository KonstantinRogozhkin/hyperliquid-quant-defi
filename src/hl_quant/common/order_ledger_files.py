"""The JSON exports of the order ledger, one file per writer (readers never open the SQLite file itself)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from hl_quant.common.io import read_json_safe

__all__ = ["ORDER_LEDGER_SUMMARY", "SHADOW_LEDGER_SUMMARY", "read_order_timing"]

# The Testnet executor: events, open orders, positions, the last reconciliation.
ORDER_LEDGER_SUMMARY = "hl_order_ledger/summary.json"
# The low-latency daemon: the same ledger plus the ACK times and reject ratios that only it measures.
SHADOW_LEDGER_SUMMARY = "hl_order_ledger/shadow_summary.json"


def read_order_timing(data_root: Path) -> dict[str, Any] | None:
    """The export with ACK times and ALO rejects: the daemon's (an older daemon wrote it to ``summary.json``)."""
    for rel in (SHADOW_LEDGER_SUMMARY, ORDER_LEDGER_SUMMARY):
        doc = read_json_safe(data_root / rel)
        if isinstance(doc, dict):
            return doc
    return None
