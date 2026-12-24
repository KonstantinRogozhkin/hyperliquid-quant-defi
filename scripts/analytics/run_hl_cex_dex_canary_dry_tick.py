#!/usr/bin/env python3
"""One tick of the CEX x DEX dry-run canary (Hyperliquid + Bybit): plans and journals orders, cannot send them."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time

import typer

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from hl_quant.apps.cex_dex_canary import load_contract, run_canary_tick  # noqa: E402
from hl_quant.apps.cex_dex_canary.engine import clear_halt  # noqa: E402
from hl_quant.apps.cex_dex_canary.market import PublicMarket  # noqa: E402

app = typer.Typer(add_completion=False)


@app.command()
def main(
    data_root: Path = typer.Option(Path("data/paper"), "--data-root", help="Folder with hl_cex_dex_paper and circuit_breaker.json"),
    config: Path = typer.Option(ROOT / "config/strategies/cex_dex_canary.yaml", "--config"),
    clear_halt_reason: str = typer.Option("", "--clear-halt", help="Lift a latched halt and journal this reason; no tick runs"),
) -> None:
    state_dir = data_root / "hl_cex_dex_canary_dry"
    if clear_halt_reason:
        typer.echo(json.dumps({"halt_cleared": clear_halt(state_dir, reason=clear_halt_reason)}))
        return
    contract = load_contract(config)
    with PublicMarket(clock_ms=lambda: int(time.time() * 1000)) as market:
        result = run_canary_tick(
            state_dir=state_dir,
            paper_state_path=data_root / "hl_cex_dex_paper" / "state.json",
            breaker_path=data_root / "circuit_breaker.json",
            contract=contract,
            market=market,
            sleep=time.sleep,
        )
    state = result["state"]
    typer.echo(json.dumps({
        "status": result["status"], "halted": state["halted"], "halt_reason": state["halt_reason"],
        "pairs": sorted(state["pairs"]), "equity_usd": state["equity_usd"], "summary": state.get("summary"),
    }))


if __name__ == "__main__":
    app()
