#!/usr/bin/env python3
"""Run one idempotent tick of the HLP inventory flow & liquidation-wall paper sleeve."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import typer

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from hl_quant.apps.hlp_flow_liq import HlpFlowLiqConfig, run_hlp_flow_liq_paper_tick  # noqa: E402
from hl_quant.apps.hlp_flow_liq.config import (  # noqa: E402
    DEFAULT_HLP_HEDGE_SNAPSHOT_PATH,
    DEFAULT_ONCHAIN_SNAPSHOT_PATH,
)
from hl_quant.common.http import make_client  # noqa: E402

app = typer.Typer(add_completion=False)


@app.command()
def main(
    state_dir: Path = typer.Option(Path("data/paper/hl_hlp_flow_liq_paper"), "--state-dir"),
    onchain_path: Path = typer.Option(Path(DEFAULT_ONCHAIN_SNAPSHOT_PATH), "--onchain-path"),
    hlp_hedge_path: Path = typer.Option(Path(DEFAULT_HLP_HEDGE_SNAPSHOT_PATH), "--hlp-hedge-path"),
    starting_capital_usd: float = typer.Option(50_000.0, "--starting-capital-usd"),
) -> None:
    cfg = HlpFlowLiqConfig(starting_capital_usd=starting_capital_usd)
    with make_client(timeout=20.0) as client:
        res = run_hlp_flow_liq_paper_tick(
            client,
            state_dir=state_dir,
            cfg=cfg,
            onchain_path=onchain_path,
            hlp_hedge_path=hlp_hedge_path,
        )
    typer.echo(json.dumps({"status": res["status"], "equity_usd": res["state"]["equity_usd"]}))


if __name__ == "__main__":
    app()
