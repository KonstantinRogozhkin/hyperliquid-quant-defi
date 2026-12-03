#!/usr/bin/env python3
"""Evaluate post-exit 4h/24h trade markouts and 24h rejected-signal Shadow PnL locally."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import typer

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from hl_quant.hl_counterfactual import evaluate_counterfactuals  # noqa: E402

app = typer.Typer(add_completion=False, help=__doc__)


@app.command()
def main(
    data_root: Path = typer.Option(ROOT / "data/paper", help="Paper data root directory"),
) -> None:
    res = evaluate_counterfactuals(data_root)
    typer.echo(
        json.dumps(
            {
                "observed_at_utc": res["observed_at_utc"],
                "post_exit_trades_count": res["post_exit_trades_count"],
                "rejected_gates_count": res["rejected_gates_count"],
            }
        )
    )


if __name__ == "__main__":
    app()
