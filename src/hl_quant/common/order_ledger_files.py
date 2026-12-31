"""The JSON exports of the order ledger, one file per writer (readers never open the SQLite file itself)."""

from __future__ import annotations

from pathlib import Path
import time
from typing import Any

from hl_quant.common.io import read_json_safe
from hl_quant.common.num import as_int

__all__ = ["ORDER_LEDGER_SUMMARY", "SHADOW_LEDGER_SUMMARY", "SHADOW_MAX_AGE_MS", "read_order_timing"]

# The Testnet executor: events, open orders, positions, the last reconciliation.
ORDER_LEDGER_SUMMARY = "hl_order_ledger/summary.json"
# The low-latency daemon: the same ledger plus the ACK times and reject ratios that only it measures.
SHADOW_LEDGER_SUMMARY = "hl_order_ledger/shadow_summary.json"
# The daemon exports every 15 s while its quotes move, and not at all in a quiet hour. After this it has stopped, and
# its last ACK time would hold the latency alert for as long as the file lies there.
SHADOW_MAX_AGE_MS = 6 * 3_600_000


def read_order_timing(data_root: Path) -> dict[str, Any] | None:
    """The export with ACK times and ALO rejects: the daemon's while it runs (an older daemon wrote ``summary.json``)."""
    shadow = read_json_safe(data_root / SHADOW_LEDGER_SUMMARY)
    if shadow is not None and abs(time.time() * 1000 - as_int(shadow.get("observed_at_ms"))) <= SHADOW_MAX_AGE_MS:
        return shadow
    return read_json_safe(data_root / ORDER_LEDGER_SUMMARY)
