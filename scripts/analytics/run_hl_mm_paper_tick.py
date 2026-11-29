#!/usr/bin/env python3
"""Run one read-only passive Avellaneda-Stoikov MM paper queue tick."""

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

from hl_quant import hl_mm_avellaneda_stoikov as mm  # noqa: E402

app = typer.Typer(add_completion=False, help=__doc__)


@app.command()
def main(
    data_root: Path = typer.Option(ROOT / "data/paper", help="Paper artifacts root directory"),
    out_subdir: str = typer.Option("hl_mm_paper_queue", help="Output subdirectory under data_root"),
) -> None:
    with httpx.Client(timeout=15.0) as client:
        res = mm.run_mm_paper_queue_tick(data_root, client=client, out_subdir=out_subdir)
    typer.echo(json.dumps({"equity_usd": res.get("equity_usd"), "coins": len(res.get("summaries") or {})}))


if __name__ == "__main__":
    app()
