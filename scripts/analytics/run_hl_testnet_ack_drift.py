#!/usr/bin/env python3
"""Show or acknowledge a position drift between the Hyperliquid Testnet account and the OrderLedger.

Operator command. While a drift is unexplained the Testnet executor opens nothing. Without ``--confirm`` this
only prints the difference; with ``--confirm --reason "..."`` it writes a corrective event to the ledger, after
which the next cycle may trade again. Reads the public Testnet ``/info`` only and never sends an order.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys

import typer

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from hl_quant import hl_testnet_executor as ex  # noqa: E402
from hl_quant import hl_testnet_risk as risk  # noqa: E402
from hl_quant.apps.testnet_executor.ack_drift import acknowledge_position_drift  # noqa: E402
from hl_quant.apps.testnet_executor.config import _default_paper_root  # noqa: E402
from hl_quant.common.http import make_client  # noqa: E402

app = typer.Typer(add_completion=False, help=__doc__)


@app.command()
def main(
    data_root: Path | None = typer.Option(None, help="Paper artifacts root directory (defaults to HL_DATA_ROOT)"),
    account_address: str = typer.Option("", help="Hyperliquid Testnet address (defaults to HL_TESTNET_ACCOUNT_ADDRESS)"),
    mm_audit_log: Path | None = typer.Option(None, help="MM audit JSONL whose coins and orders are not ours"),
    reason: str = typer.Option("", help="Why the drift is accepted, e.g. 'manual close on 24 Dec'"),
    confirm: bool = typer.Option(False, "--confirm", help="Write the correction (default: print the difference only)"),
) -> None:
    addr = account_address.strip() or os.environ.get("HL_TESTNET_ACCOUNT_ADDRESS", "").strip()
    if not addr:
        raise typer.BadParameter("HL_TESTNET_ACCOUNT_ADDRESS is not set")
    if confirm and not reason.strip():
        raise typer.BadParameter("--confirm needs --reason")
    root = data_root or _default_paper_root(ROOT)
    with make_client(timeout=20.0, retries=2) as client:
        out = acknowledge_position_drift(
            data_root=root,
            fetch_account_fn=lambda: ex.fetch_testnet_account(client, addr),
            asset_ctxs=risk.fetch_testnet_asset_ctxs(client),
            mm_coins=os.environ.get("HL_MM_COINS", ""),
            mm_audit_log=mm_audit_log or root / "hl_mm_testnet" / "mm_audit.jsonl",
            reason=reason,
            confirm=confirm,
        )
    typer.echo(json.dumps(out, indent=2))


if __name__ == "__main__":
    app()
