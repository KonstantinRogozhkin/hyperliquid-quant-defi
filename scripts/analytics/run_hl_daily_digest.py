#!/usr/bin/env python3
"""Thin CLI entrypoint for the unified 4-system daily Telegram digest."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
from typing import Annotated

import typer

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from hl_quant.apps.daily_digest import run_daily_digest  # noqa: E402
from hl_quant.common.dotenv import load_dotenv  # noqa: E402
from hl_quant.common.env import data_root  # noqa: E402

app = typer.Typer(add_completion=False, help="Daily 4-system Telegram digest CLI (read-only).")


@app.command()
def main(
    data_root_opt: Annotated[
        Path | None,
        typer.Option("--data-root", help="Paper data root directory (default: HL_DATA_ROOT or data/paper)."),
    ] = None,
    window_hours: Annotated[
        float | None,
        typer.Option("--window-hours", help="Override Allora on-chain lookback window in hours."),
    ] = None,
    notify: Annotated[
        bool,
        typer.Option("--notify/--no-notify", help="Send the rendered digest to Telegram."),
    ] = False,
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Print JSON summary and HTML preview without sending Telegram."),
    ] = False,
) -> None:
    """Collect NMR Hedge, Allora, CrowdCent, and Numerai status into one Telegram digest."""
    if os.environ.get("HL_DISABLE_DOTENV", "").strip().lower() not in {"1", "true", "yes"}:
        load_dotenv(ROOT / ".env")
    resolved_root = data_root_opt or Path(data_root() or "data/paper")
    res = run_daily_digest(
        data_root=resolved_root,
        window_hours=window_hours,
        notify=(notify and not dry_run),
    )
    if dry_run:
        typer.echo(json.dumps({"sent": False, "snapshot": res["snapshot"], "html": res["html"]}, indent=2, ensure_ascii=False))
    else:
        typer.echo(json.dumps({"sent": res["sent"], "snapshot": res["snapshot"]}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    app()
