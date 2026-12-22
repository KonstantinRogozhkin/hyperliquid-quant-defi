"""Read-only halted status helper for the live Testnet MM sub-account runner."""

from __future__ import annotations

from pathlib import Path
import time
from typing import Any

from hl_quant import mm_testnet_ledger as mtl


def halted_status_payload(
    out_dir: Path,
    address: str,
    halt_reason: str,
    refresh_ledger: bool,
    max_drawdown_pct: float,
) -> dict[str, Any]:
    """Build halted status JSON, refreshing the read-only ledger snapshot without placing orders."""
    doc: dict[str, Any] = {"status": "halted", "halt_reason": halt_reason}
    if refresh_ledger:
        ledger = mtl.update_mm_testnet_ledger(
            out_dir,
            address=address,
            now_ms=int(time.time() * 1000),
            max_drawdown_pct=max_drawdown_pct,
        )
        doc.update({k: ledger.get(k) for k in ("equity_usd", "open_positions_count", "drawdown_pct")})
    return doc
