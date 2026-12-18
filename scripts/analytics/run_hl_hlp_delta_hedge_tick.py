#!/usr/bin/env python3
"""Run one read-only HLP Vault Delta-Hedge exposure analysis tick."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import typer

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from hl_quant.common.http import make_client  # noqa: E402
from hl_quant import hl_hlp_delta_hedge as hdh  # noqa: E402

app = typer.Typer(add_completion=False, help=__doc__)


@app.command()
def main(
    data_root: Path = typer.Option(ROOT / "data/paper", help="Paper artifacts root directory"),
) -> None:
    with make_client(timeout=20.0, retries=2) as client:
        rep = hdh.run_hlp_delta_hedge_tick(client, data_root=data_root)
    typer.echo(
        json.dumps(
            {
                "hlp_equity_usd": rep.get("hlp_equity_usd"),
                "hlp_net_directional_pct": rep.get("hlp_net_directional_pct"),
                "hedges": len(rep.get("recommended_hedges") or []),
            }
        )
    )


if __name__ == "__main__":
    app()
