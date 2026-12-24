#!/usr/bin/env python3
"""Run one read-only Hyperliquid Testnet ledger-vs-exchange reconciliation check."""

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

from hl_quant.common.http import make_client  # noqa: E402
from hl_quant import hl_reconciliation as rec  # noqa: E402

app = typer.Typer(add_completion=False, help=__doc__)


@app.command()
def main(
    data_root: Path = typer.Option(ROOT / "data/paper", help="Paper artifacts root directory"),
    account_address: str = typer.Option("", help="Hyperliquid Testnet address (defaults to HL_TESTNET_ACCOUNT_ADDRESS)"),
) -> None:
    from hl_quant.hl_circuit_breaker import evaluate_before_testnet, evaluate_global_circuit_breaker  # noqa: E402

    evaluate_before_testnet(data_root)
    addr = account_address.strip() or os.environ.get("HL_TESTNET_ACCOUNT_ADDRESS", "").strip()
    if not addr:
        typer.echo(json.dumps({"status": "skipped", "reason": "missing HL_TESTNET_ACCOUNT_ADDRESS"}))
        return
    with make_client(timeout=20.0, retries=2) as client:
        rep = rec.run_reconciliation_tick(client, data_root=data_root, account_address=addr)
    evaluate_global_circuit_breaker(data_root)
    typer.echo(
        json.dumps(
            {
                "ok": rep.get("ok"),
                "total_pos_drift_usd": rep.get("total_pos_drift_usd"),
                "equity_drift_pct": rep.get("equity_drift_pct"),
                "breaches": rep.get("breaches"),
            }
        )
    )


if __name__ == "__main__":
    app()
