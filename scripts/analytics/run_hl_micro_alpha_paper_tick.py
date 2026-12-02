#!/usr/bin/env python3
"""Run one read-only Micro-Alpha Paper Sleeve (:00 Settlement + H2 Liq-Wall Bounce) tick."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys

import typer

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from hl_quant import hl_micro_alpha_paper as mapaper  # noqa: E402
from hl_quant import paper_tracker as pt  # noqa: E402

app = typer.Typer(add_completion=False, help=__doc__)


def _load_dotenv(path: Path) -> None:
    if not path.is_file():
        return
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        if k and not os.environ.get(k):
            os.environ[k] = v.strip().strip('"').strip("'")


def _write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


@app.command()
def main(
    state_dir: Path = typer.Option(ROOT / "data/paper/hl_micro_alpha_paper", help="Append-only paper ledger directory"),
    snapshot_path: Path | None = typer.Option(None, help="Optional hl_liq_funding/latest.json or snapshot.json path"),
    max_slots: int = typer.Option(6, help="Max concurrent H2 bounce orders / settlement slots"),
    settlement_min_oi_usd: float = typer.Option(10_000_000.0, help="Min OI ($) for :00 settlement capture"),
    settlement_min_capture_5m_bps: float = typer.Option(5.0, help="Min 5m net capture (bps) for :00 settlement"),
    h2_min_wall_usd: float = typer.Option(25_000_000.0, help="Min liquidation wall ($) within 3% of mark"),
    settlement_max_hold_minutes: float = typer.Option(20.0, help="Hard timeout (minutes) for :00 settlement directional holds"),
    exit_only: bool = typer.Option(False, "--exit-only", help="Manage open orders/positions without new entries"),
    report_path: Path | None = typer.Option(None, help="Optional markdown report path"),
    telegram: bool = typer.Option(False, help="Send Rich HTML summary to Telegram"),
) -> None:
    _load_dotenv(ROOT / ".env")
    cfg = mapaper.MicroAlphaPaperConfig(
        max_slots=max_slots,
        settlement_min_oi_usd=settlement_min_oi_usd,
        settlement_min_capture_5m_bps=settlement_min_capture_5m_bps,
        settlement_max_hold_minutes=settlement_max_hold_minutes,
        h2_min_wall_usd=h2_min_wall_usd,
    )
    res = mapaper.run_micro_alpha_paper_tick(
        state_dir=state_dir,
        cfg=cfg,
        snapshot_path=snapshot_path,
        exit_only=exit_only,
    )
    if res.get("status") == "duplicate_hour_skipped":
        typer.echo(json.dumps({"status": "duplicate_hour_skipped", "ts_ms": res["tick"]["ts_ms"]}))
        return

    md = mapaper.format_micro_alpha_paper_markdown(res)
    _write_text_atomic(state_dir / "report.md", md)
    if report_path is not None:
        _write_text_atomic(report_path, md)

    if telegram:
        token, chat_id, thread_id = pt.load_telegram_credentials((ROOT / ".env",))
        if token and chat_id:
            try:
                rich = mapaper.format_micro_alpha_paper_telegram_rich_html(res)
                tg = pt.send_telegram_rich_message(rich, bot_token=token, chat_id=chat_id, thread_id=thread_id)
                typer.echo(f"telegram={json.dumps(tg)}", err=True)
            except Exception as exc:
                typer.echo(f"telegram_warn={exc}", err=True)

    typer.echo(md)


if __name__ == "__main__":
    app()
