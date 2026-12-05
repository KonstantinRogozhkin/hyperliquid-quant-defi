#!/usr/bin/env python3
"""Run one read-only New-Listing Short paper tick (HyperCore main-dex, BTC-beta hedged)."""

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

from hl_quant import hl_listing_short_paper as lsp  # noqa: E402

app = typer.Typer(add_completion=False, help=__doc__)


@app.command()
def main(
    state_dir: Path = typer.Option(ROOT / "data/paper/hl_listing_short_paper", help="Paper ledger directory"),
    starting_capital_usd: float = typer.Option(50_000.0, help="Initial virtual capital ($)"),
    slot_notional_frac: float = typer.Option(0.10, help="Listing-short notional per slot as a share of equity"),
    max_slots: int = typer.Option(6, help="Maximum concurrent listing shorts"),
    btc_hedge_beta: float = typer.Option(1.5, help="Long BTC hedge notional per $1 of listing short"),
    min_first_days_volume_usd: float = typer.Option(20_000_000.0, help="Minimum day-0..1 notional volume ($)"),
    hold_days: float = typer.Option(30.0, help="Time stop (days)"),
    stop_loss_frac: float = typer.Option(1.0, help="Catastrophe stop: exit when mark >= entry x (1 + frac)"),
    max_dd_halt_pct: float = typer.Option(25.0, help="Halt new entries at this sleeve drawdown (%)"),
    seed_coin: list[str] = typer.Option([], help="Coins to evaluate as fresh listings (repeatable)"),
    force: bool = typer.Option(False, help="Ignore the minimum tick spacing"),
    report_path: Path | None = typer.Option(None, help="Optional Markdown summary report output path"),
) -> None:
    cfg = lsp.default_listing_short_config(
        starting_capital_usd=starting_capital_usd,
        slot_notional_frac=slot_notional_frac,
        max_slots=max_slots,
        btc_hedge_beta=btc_hedge_beta,
        min_first_days_volume_usd=min_first_days_volume_usd,
        hold_days=hold_days,
        stop_loss_frac=stop_loss_frac,
        max_dd_halt_pct=max_dd_halt_pct,
    )
    with httpx.Client(timeout=15.0) as client:
        res = lsp.run_listing_short_paper_tick(client, state_dir=state_dir, cfg=cfg, force=force, seed_coins=list(seed_coin))
    summary = res.get("summary") or {}
    if report_path is not None and not res.get("skipped"):
        report_path.parent.mkdir(parents=True, exist_ok=True)
        lines = [
            "# New-Listing Short Paper Sleeve (`listing_short_paper`)",
            "",
            f"- **Equity:** `${summary['equity_usd']:,.2f}` (`{summary['return_pct']:+.2f}%`, Net PnL `${summary['net_pnl_usd']:+,.2f}`)",
            f"- **Open / Pending:** `{summary['open_positions']}` / `{summary['pending_listings']}` | **Gross:** `${summary['gross_notional_usd']:,.0f}` (`{summary['leverage']:.2f}x`)",
            f"- **Funding PnL:** `${summary['funding_pnl_usd']:+,.2f}` | **Costs:** `${summary['costs_usd']:,.2f}` | **Max DD:** `{summary['max_dd_pct']:.2f}%`",
            f"- **Closed Trades:** `{summary['closed_trades_count']}` (`WR {summary['win_rate_pct']:.1f}%`) | **Entries halted:** `{summary['entries_halted']}`",
        ]
        tmp = report_path.with_suffix(report_path.suffix + ".tmp")
        tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
        tmp.replace(report_path)
    typer.echo(json.dumps({"skipped": res.get("skipped"), "summary": summary}, indent=2, default=str))


if __name__ == "__main__":
    app()
