#!/usr/bin/env python3
"""Archive fund state that paper ledgers overwrite, for allocation experiments (read-only).

Appends one hourly snapshot (autopilot weights and risk telemetry, sleeve positions, risk stress,
promoted pool, public perp context) and, once per UTC day, 1m candles and funding for the coins the
cross-sectional sleeves held. Calls only the public Hyperliquid info endpoint; never trades.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import typer

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from hl_quant.hl_allocation_archive import default_now_ms, run_archive  # noqa: E402
from hl_quant.hyperliquid import MAINNET_INFO_URL, HyperliquidInfoClient  # noqa: E402

app = typer.Typer(add_completion=False, help=__doc__)


@app.command()
def main(
    data_root: Path = typer.Option(ROOT / "data/paper", help="Paper data root holding hl_autopilot/ and sleeve folders"),
    offline: bool = typer.Option(False, help="Archive local state only; skip public market requests"),
) -> None:
    if offline:
        summary = run_archive(data_root, now_ms=default_now_ms(), client=None)
    else:
        with HyperliquidInfoClient(base_url=MAINNET_INFO_URL, request_delay_s=0.1) as client:
            summary = run_archive(data_root, now_ms=default_now_ms(), client=client)
    typer.echo(json.dumps(summary, sort_keys=True, default=str))
    failed_days = [d for d in summary.get("market_days") or [] if d.get("status") == "failed"]
    if summary.get("snapshot_errors") or failed_days or summary["sealed"]["errors"]:
        raise typer.Exit(code=1)


if __name__ == "__main__":
    app()
