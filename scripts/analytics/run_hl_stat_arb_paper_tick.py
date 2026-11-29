#!/usr/bin/env python3
"""Run one read-only HyperCore Stat-Arb Pairs Mean-Reversion paper tick."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import httpx
import typer

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from hl_quant import hl_stat_arb_paper as sa  # noqa: E402

app = typer.Typer(add_completion=False, help=__doc__)


@app.command()
def main(
    state_dir: Path = typer.Option(ROOT / "data/paper/hl_stat_arb_paper", help="Stat-Arb paper state directory"),
) -> None:
    with httpx.Client(timeout=20.0) as client:
        res = sa.run_stat_arb_paper_tick(client, state_dir=state_dir)
    st = res.get("state") or {}
    typer.echo(
        json.dumps(
            {
                "status": res.get("status"),
                "equity_usd": st.get("equity_usd"),
                "open_pairs": len(st.get("positions") or {}),
                "trades_this_tick": len(res.get("trades_this_tick") or []),
            }
        )
    )


if __name__ == "__main__":
    app()
