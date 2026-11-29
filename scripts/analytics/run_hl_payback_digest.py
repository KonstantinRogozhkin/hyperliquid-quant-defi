#!/usr/bin/env python3
"""Generate and optionally send the daily Capital & Payback Telegram digest."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import typer

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from hl_quant import hl_payback as pb  # noqa: E402
from hl_quant import hl_portfolio_dashboard as dash  # noqa: E402
from hl_quant import paper_tracker as pt  # noqa: E402

app = typer.Typer(add_completion=False, help=__doc__)


@app.command()
def main(
    data_root: Path = typer.Option(ROOT / "data/paper", help="Paper artifacts root directory"),
    telegram: bool = typer.Option(False, help="Send Rich HTML digest to Telegram"),
) -> None:
    ov = dash.collect_dashboard_payload(data_root)
    payload = pb.build_payback_payload(data_root, overview=ov)
    digest_html = pb.format_payback_telegram_digest(payload, overview=ov)

    if telegram:
        token, chat_id, thread_id = pt.load_telegram_credentials((ROOT / ".env",))
        if token and chat_id:
            resp = pt.send_telegram_rich_message(digest_html, bot_token=token, chat_id=chat_id, thread_id=thread_id)
            typer.echo(f"telegram={json.dumps(resp)}", err=True)

    typer.echo(digest_html)


if __name__ == "__main__":
    app()
