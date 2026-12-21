#!/usr/bin/env python3
"""Run stops and soft trims of one XS meta-combiner paper book (started by the live stop watch)."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import typer

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from hl_quant.apps.xsec.exit_only import run_sleeve_exit_only  # noqa: E402
from hl_quant.common.http import make_client  # noqa: E402

app = typer.Typer(add_completion=False, help=__doc__)


@app.command()
def main(
    sleeve: str = typer.Option(..., help="Book to tick, e.g. xs_funding_shock_paper"),
    data_root: Path = typer.Option(ROOT / "data/paper", help="Root paper ledger directory"),
    realistic_alo_fill: bool = typer.Option(
        True,
        "--realistic-alo-fill/--no-realistic-alo-fill",
        help="Must match the combiner's own flag, or the book opens a new config epoch",
    ),
) -> None:
    with make_client(timeout=10.0, retries=2) as client:
        res = run_sleeve_exit_only(
            client, data_root=data_root, sleeve_id=sleeve, realistic_alo_fill=realistic_alo_fill
        )
    typer.echo(json.dumps({"strategy": sleeve, "skipped": res["skipped"], "summary": res["summary"]}, indent=2))


if __name__ == "__main__":
    app()
