#!/usr/bin/env python3
"""Run post-trade PnL attribution, maker fill-rate & markout audit for Hyperliquid Testnet.

Read-only analytics over live Testnet ``userFills``, ``userFunding``, positions,
L2 mids, and ``data/paper/hl_testnet_audit.jsonl``.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys

import httpx
import pandas as pd
import typer

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from hl_quant import hl_post_trade_attribution as pta  # noqa: E402
from hl_quant import paper_tracker as pt  # noqa: E402

app = typer.Typer(add_completion=False, help=__doc__)


def _load_dotenv(path: Path) -> None:
    if not path.is_file():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if line.startswith("export "):
            line = line[7:].strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip()
        if v and v[0] in {'"', "'"} and v[-1] == v[0] and len(v) >= 2:
            v = v[1:-1]
        elif " #" in v:
            v = v.split(" #", 1)[0].strip()
        if k and not os.environ.get(k):
            os.environ[k] = v


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(content, encoding="utf-8")
    tmp.replace(path)


@app.command()
def main(
    account_address: str | None = typer.Option(None, help="Default: $HL_TESTNET_ACCOUNT_ADDRESS"),
    audit_log: Path = typer.Option(ROOT / "data/paper/hl_testnet_audit.jsonl"),
    mm_audit_log: Path = typer.Option(ROOT / "data/paper/hl_mm_testnet/mm_audit.jsonl"),
    paper_dir: Path = typer.Option(ROOT / "data/paper/hl_metamodel"),
    output_dir: Path | None = typer.Option(ROOT / "data/paper/hl_testnet_attribution"),
    is_growth_mode: bool = typer.Option(
        False,
        "--is-growth-mode/--no-is-growth-mode",
        envvar="HL_ATTRIBUTION_IS_GROWTH_MODE",
        help="Force HIP-3 Growth Mode -90% API volume weight (0.1x) across all fills (HIP-3 fills auto-detect even when False)",
    ),
    growth_coins: str | None = typer.Option(
        None,
        "--growth-coins",
        envvar="HL_ATTRIBUTION_GROWTH_COINS",
        help="Optional comma-separated list of coins to weight as HIP-3 Growth Mode (0.1x API quota)",
    ),
    telegram: bool = typer.Option(False, help="Send Rich HTML attribution table to Telegram"),
) -> None:
    _load_dotenv(ROOT / ".env")
    addr = (account_address or os.getenv("HL_TESTNET_ACCOUNT_ADDRESS", "")).strip()
    if not addr:
        raise typer.BadParameter("account_address or HL_TESTNET_ACCOUNT_ADDRESS is required")
    parsed_growth_coins = (
        [c.strip() for c in growth_coins.split(",") if c.strip()]
        if growth_coins
        else None
    )

    mk_cache_path = (output_dir / "markout_cache.json") if output_dir is not None else None
    eq_hist_path = (output_dir / "equity_history.parquet") if output_dir is not None else None
    with httpx.Client(timeout=15.0) as client:
        snap = pta.fetch_post_trade_snapshot(client, addr, markout_cache_path=mk_cache_path)

    attr = pta.compute_post_trade_attribution(
        snap,
        audit_log_path=audit_log,
        mm_audit_log_path=mm_audit_log,
        paper_dir=paper_dir,
        is_growth_mode=is_growth_mode,
        growth_mode_coins=parsed_growth_coins,
        markout_cache_path=mk_cache_path,
        equity_history_path=eq_hist_path,
    )
    md = pta.format_attribution_markdown(attr)

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        _atomic_write_text(output_dir / "report.md", md)
        _atomic_write_text(output_dir / "attribution.json", json.dumps(attr.to_dict(), indent=2))
        if attr.observed_at_ms > 0 and attr.equity_usd > 0.0 and eq_hist_path is not None:
            new_eh = pd.DataFrame(
                [
                    {
                        "ts_ms": int(attr.observed_at_ms),
                        "equity_usd": float(attr.equity_usd),
                        "net_external_flow_usd": attr.net_external_flow_usd,
                    }
                ]
            )
            if eq_hist_path.is_file():
                try:
                    old_eh = pd.read_parquet(eq_hist_path)
                    eh_comb = pd.concat([old_eh, new_eh], ignore_index=True)
                except Exception:
                    eh_comb = new_eh
            else:
                eh_comb = new_eh
            eh_comb = eh_comb.drop_duplicates(subset=["ts_ms"], keep="last").sort_values("ts_ms").tail(2000)
            eh_tmp = output_dir / f".equity_history.parquet.{os.getpid()}.tmp"
            eh_comb.to_parquet(eh_tmp, index=False)
            eh_tmp.replace(eq_hist_path)
        if snap["fills"]:
            fills_tmp = output_dir / f".fills.parquet.{os.getpid()}.tmp"
            pd.DataFrame(snap["fills"]).to_parquet(fills_tmp, index=False)
            fills_tmp.replace(output_dir / "fills.parquet")

    if telegram:
        token, chat_id, thread_id = pt.load_telegram_credentials(
            (ROOT / ".env",)
        )
        if token and chat_id:
            try:
                rich = pta.format_attribution_telegram_rich_html(attr)
                tg = pt.send_telegram_rich_message(rich, bot_token=token, chat_id=chat_id, thread_id=thread_id)
                typer.echo(f"telegram={json.dumps(tg)}", err=True)
            except Exception as exc:
                typer.echo(f"telegram_warn={exc}", err=True)

    typer.echo(md)


if __name__ == "__main__":
    app()
