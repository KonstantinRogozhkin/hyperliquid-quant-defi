#!/usr/bin/env python3
"""Run one idempotent HyperCore Promoted Neutral Alpha Pool paper tick."""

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
from hl_quant import hl_promoted_alpha_pool_paper as pap  # noqa: E402

app = typer.Typer(add_completion=False, help=__doc__)


@app.command()
def main(
    state_dir: Path = typer.Option(
        ROOT / "data/paper/hl_promoted_alpha_pool_paper",
        help="Output directory for state.json, pool_summary.json, model_tracker.json, ticks/trades parquet",
    ),
    report_out: Path | None = typer.Option(
        ROOT / "data/paper/hl_promoted_alpha_pool_paper/report.md",
        help="Optional Markdown report path",
    ),
    registry_dir: Path | None = typer.Option(
        None,
        help="Optional promoted alpha registry directory (defaults to config/promoted_alphas)",
    ),
    starting_capital_usd: float = typer.Option(50_000.0, min=1000.0),
    target_gross_leverage: float = typer.Option(1.50, min=0.2, max=3.0),
    rebalance_interval_hours: float = typer.Option(4.0, min=1.0, max=48.0),
    force_rebalance: bool = typer.Option(False, help="Force immediate rebalance regardless of interval"),
    exit_only: bool = typer.Option(False, help="Only accrue MTM & funding and run stops, without new rebalance trades (keeps open positions)"),
    json_out: bool = typer.Option(False, help="Print full JSON result instead of one-line summary"),
) -> None:
    from hl_quant.common.io import dict_or_empty

    cfg = pap.default_promoted_alpha_pool_config(
        starting_capital_usd=starting_capital_usd,
        target_gross_leverage=target_gross_leverage,
        rebalance_interval_hours=rebalance_interval_hours,
        registry_dir=str(registry_dir) if registry_dir is not None else None,
    )
    with make_client(timeout=12.0, retries=2) as client:
        res = pap.run_promoted_alpha_pool_paper_tick(
            client,
            state_dir=state_dir,
            cfg=cfg,
            force_rebalance=force_rebalance,
            exit_only=exit_only,
        )
    summary = dict_or_empty(res.get("summary"))
    state = dict_or_empty(res.get("state"))
    sig_meta = dict_or_empty(state.get("last_signal_meta"))

    if report_out is not None:
        report_out.parent.mkdir(parents=True, exist_ok=True)
        lines = [
            "# HyperCore Promoted Neutral Alpha Pool Paper Sleeve (`promoted_alpha_pool_paper`)",
            "",
            f"- **Equity:** `${float(summary.get('equity_usd', 0.0)):,.2f}` (`{float(summary.get('return_pct', 0.0)):+.2f}%`, Net PnL `${float(summary.get('net_pnl_usd', 0.0)):+,.2f}`)",
            f"- **Active Models:** `{int(sig_meta.get('promoted_pool_active_models', 0))}/{int(sig_meta.get('promoted_pool_models_total', 0))}` | **Internal Netting:** `{float(sig_meta.get('promoted_pool_internal_netting_pct', 0.0)):.1f}%`",
            f"- **Open Positions:** `{int(summary.get('open_positions', 0))}` | **Gross Leverage:** `{float(summary.get('gross_leverage', 0.0)):.2f}x` | **Net BTC Beta:** `{float(summary.get('net_btc_beta', 0.0)):+.4f}`",
            f"- **Funding PnL:** `${float(summary.get('funding_pnl_usd', 0.0)):+,.2f}` | **Price PnL:** `${float(summary.get('price_pnl_usd', 0.0)):+,.2f}` | **Costs:** `${float(summary.get('costs_usd', 0.0)):,.2f}`",
            f"- **Max DD:** `{float(summary.get('max_dd_pct', 0.0)):.2f}%` | **Rebalances:** `{int(summary.get('rebalance_count', 0))}` | **Closed Trades:** `{int(summary.get('closed_trades_count', 0))}`",
        ]
        tmp = report_out.with_suffix(report_out.suffix + ".tmp")
        tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
        tmp.replace(report_out)

    if json_out:
        typer.echo(json.dumps({"skipped": res.get("skipped", False), "summary": summary}, indent=2, default=str))
    else:
        typer.echo(
            f"[promoted_alpha_pool_paper] skipped={bool(res.get('skipped', False))} "
            f"eq=${float(summary.get('equity_usd', 0.0)):,.2f} "
            f"ret={float(summary.get('return_pct', 0.0)):+.2f}% "
            f"models={int(sig_meta.get('promoted_pool_active_models', 0))}/"
            f"{int(sig_meta.get('promoted_pool_models_total', 0))} "
            f"netting={float(sig_meta.get('promoted_pool_internal_netting_pct', 0.0)):.1f}%"
        )


if __name__ == "__main__":
    app()
