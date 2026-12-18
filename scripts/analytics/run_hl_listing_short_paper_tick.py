#!/usr/bin/env python3
"""Run one read-only New-Listing Short paper tick (HyperCore main-dex, BTC-beta hedged)."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import typer

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from hl_quant.common.http import make_client  # noqa: E402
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
    stop_loss_frac: float = typer.Option(1.0, help="Catastrophe stop: exit when mark/high >= entry x (1 + frac)"),
    stop_slippage_bps: float = typer.Option(50.0, help="Conservative stop-execution slippage above trigger (bps)"),
    use_intrahour_high_stop: bool = typer.Option(
        True,
        "--use-intrahour-high-stop/--no-intrahour-high-stop",
        help="Inspect live 15m/1m candle highs since last_tick_ms for intra-hour catastrophe stop breaches",
    ),
    intrahour_candle_interval: str = typer.Option("15m", help="Hyperliquid candleSnapshot interval for stop checks (1m, 5m, 15m)"),
    max_missing_ticks: int = typer.Option(3, help="Consecutive missing-market ticks before conservative stale_missing_exit"),
    missing_market_adverse_haircut_pct: float = typer.Option(10.0, help="Adverse price haircut (%) on unconfirmed stale exit / unsettleable delisting"),
    max_dd_halt_pct: float = typer.Option(25.0, help="Halt new entries at this sleeve drawdown (%)"),
    enable_idle_cash_sweep: bool = typer.Option(
        False,
        "--enable-idle-cash-sweep/--no-idle-cash-sweep",
        help="Sweep idle USDC collateral beyond margin buffer into live Tier-0 Treasury yield",
    ),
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
        stop_slippage_bps=max(0.0, float(stop_slippage_bps)),
        use_intrahour_high_stop=use_intrahour_high_stop,
        intrahour_candle_interval=intrahour_candle_interval,
        max_missing_ticks=max(1, int(max_missing_ticks)),
        missing_market_adverse_haircut_pct=max(0.0, float(missing_market_adverse_haircut_pct)),
        max_dd_halt_pct=max_dd_halt_pct,
        enable_idle_cash_sweep=enable_idle_cash_sweep,
    )
    with make_client(timeout=15.0, retries=2) as client:
        def _live_candle_fetcher(coin: str, start_ms: int, end_ms: int) -> list[dict]:
            return lsp.fetch_intrahour_candles(
                client,
                coin,
                start_ms,
                end_ms,
                interval=cfg.intrahour_candle_interval,
            )

        res = lsp.run_listing_short_paper_tick(
            client,
            state_dir=state_dir,
            cfg=cfg,
            force=force,
            seed_coins=list(seed_coin),
            candle_fetcher=_live_candle_fetcher if cfg.use_intrahour_high_stop else None,
        )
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
