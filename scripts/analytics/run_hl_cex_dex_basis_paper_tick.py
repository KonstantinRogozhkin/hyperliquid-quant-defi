#!/usr/bin/env python3
"""Run one idempotent tick of the cross-venue CEX vs HL basis dislocation paper sleeve."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import typer

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from hl_quant.apps.cex_dex_basis import CexDexBasisConfig, run_cex_dex_basis_paper_tick  # noqa: E402
from hl_quant.common.http import make_client  # noqa: E402

app = typer.Typer(add_completion=False)


@app.command()
def main(
    state_dir: Path = typer.Option(Path("data/paper/hl_cex_dex_basis_paper"), "--state-dir"),
    starting_capital_usd: float = typer.Option(50_000.0, "--starting-capital-usd"),
) -> None:
    cfg = CexDexBasisConfig(starting_capital_usd=starting_capital_usd)
    with make_client(timeout=20.0) as client:
        res = run_cex_dex_basis_paper_tick(client, state_dir=state_dir, cfg=cfg)
    typer.echo(json.dumps({"status": res["status"], "equity_usd": res["state"]["equity_usd"]}))


if __name__ == "__main__":
    app()
