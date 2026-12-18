#!/usr/bin/env python3
"""Run one decoupled AI Council tick for the AI Arena virtual portfolios."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import typer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from hl_quant.autopilot.ai_council.worker import run_ai_council_tick  # noqa: E402

app = typer.Typer(add_completion=False)


@app.command()
def main(
    data_root: Path = typer.Option(ROOT / "data" / "paper", "--data-root"),
    force: bool = typer.Option(False, "--force", help="Ignore per-portfolio cadence timer."),
) -> None:
    result = run_ai_council_tick(data_root, config_root=ROOT / "config", force=force)
    typer.echo(json.dumps(result, sort_keys=True, default=str))


if __name__ == "__main__":
    app()
