#!/usr/bin/env python3
"""Run one read-only Cross-Sectional US-Session Momentum + Vol-Surge paper tick (LIQ30, 1h EMA)."""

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
from hl_quant import hl_xs_session_vol_paper as xsv  # noqa: E402

app = typer.Typer(add_completion=False, help=__doc__)


@app.command()
def main(
    state_dir: Path = typer.Option(
        ROOT / "data/paper/hl_xs_session_vol_paper",
        help="Append-only paper ledger directory",
    ),
    starting_capital_usd: float = typer.Option(50_000.0, help="Initial virtual capital ($)"),
    target_gross_leverage: float = typer.Option(1.5, help="Target gross leverage (0.75x long + 0.75x short)"),
    per_leg_margin_leverage: float = typer.Option(3.0, help="Unified HyperCore cross-margin leverage"),
    min_oi_usd: float = typer.Option(6_000_000.0, help="Minimum coin OI ($) for LIQ30 universe"),
    min_day_vol_usd: float = typer.Option(5_000_000.0, help="Minimum 24h volume ($) for LIQ30 universe"),
    max_impact_spread_bps: float = typer.Option(20.0, help="Max live impact spread (bps)"),
    min_active_coins: int = typer.Option(10, help="Minimum eligible coins required for basket"),
    rebalance_interval_hours: float = typer.Option(1.0, help="Hourly zero-phase rebalance interval (hours)"),
    us_session_weight: float = typer.Option(0.50, help="Composite weight on 14d US-session (13-21 UTC) BTC-residual momentum"),
    vol_surge_weight: float = typer.Option(0.50, help="Composite weight on 12h/168h log volume-surge factor"),
    use_rank_normalization: bool = typer.Option(False, "--rank-norm/--zscore-norm", help="Use cross-sectional rank normalization [-1, +1]"),
    weight_ema_alpha: float = typer.Option(0.04, help="Hourly EMA smoothing alpha (controls turnover)"),
    rebalance_deadband_frac: float = typer.Option(0.03, help="Deadband weight delta fraction before resizing"),
    use_maker_alo: bool = typer.Option(True, "--maker-alo/--taker", help="Use Maker ALO + half-impact spread cost model"),
    enable_dvol_spike_guard: bool = typer.Option(True, "--dvol-spike-guard/--no-dvol-spike-guard", help="Defensive Deribit BTC DVOL spike cut (0.40x when DVOL>65 or 24h ratio>1.12)"),
    dvol_spike_level: float = typer.Option(65.0, help="Deribit BTC DVOL spike cut threshold"),
    dvol_spike_24h_ratio: float = typer.Option(1.12, help="Deribit BTC DVOL 24h ratio spike cut threshold"),
    dvol_spike_gross_scale: float = typer.Option(0.40, help="Target gross multiplier during BTC DVOL spikes"),
    margin_buffer_share: float = typer.Option(0.05, help="Operational variation-margin buffer share (0.05 = 5%)"),
    force_rebalance: bool = typer.Option(False, help="Force an immediate rebalance regardless of interval"),
    exit_only: bool = typer.Option(False, help="Only accrue MTM & funding without new rebalance trades"),
    report_path: Path | None = typer.Option(None, help="Optional Markdown summary report output path"),
) -> None:
    cfg = xsv.default_xs_session_vol_config(
        starting_capital_usd=starting_capital_usd,
        target_gross_leverage=target_gross_leverage,
        per_leg_margin_leverage=per_leg_margin_leverage,
        min_oi_usd=min_oi_usd,
        min_day_vol_usd=min_day_vol_usd,
        max_impact_spread_bps=max_impact_spread_bps,
        min_active_coins=min_active_coins,
        rebalance_interval_hours=rebalance_interval_hours,
        us_session_weight=us_session_weight,
        vol_surge_weight=vol_surge_weight,
        use_rank_normalization=use_rank_normalization,
        weight_ema_alpha=weight_ema_alpha,
        rebalance_deadband_frac=rebalance_deadband_frac,
        use_maker_alo=use_maker_alo,
        enable_dvol_spike_guard=enable_dvol_spike_guard,
        dvol_spike_level=dvol_spike_level,
        dvol_spike_24h_ratio=dvol_spike_24h_ratio,
        dvol_spike_gross_scale=dvol_spike_gross_scale,
        margin_buffer_share=margin_buffer_share,
    )
    with make_client(timeout=12.0, retries=2) as client:
        res = xsv.run_xs_session_vol_paper_tick(
            client,
            state_dir=state_dir,
            cfg=cfg,
            force_rebalance=force_rebalance,
            exit_only=exit_only,
        )
    summary = res["summary"]
    if report_path is not None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        lines = [
            "# HyperCore Cross-Sectional US-Session + Vol-Surge Paper Sleeve (`xs_session_vol_paper`)",
            "",
            f"- **Equity:** `${summary['equity_usd']:,.2f}` (`{summary['return_pct']:+.2f}%`, Net PnL `${summary['net_pnl_usd']:+,.2f}`)",
            f"- **Open Positions:** `{summary['open_positions']}` | **Gross Leverage:** `{summary['gross_leverage']:.2f}x` | **Net BTC Beta:** `{summary['net_btc_beta']:+.4f}`",
            f"- **Funding PnL:** `${summary['funding_pnl_usd']:+,.2f}` | **Price PnL:** `${summary['price_pnl_usd']:+,.2f}` | **Costs:** `${summary['costs_usd']:,.2f}` | **Reserve Yield:** `${summary['reserve_yield_usd']:+,.2f}`",
            f"- **Max DD:** `{summary['max_dd_pct']:.2f}%` | **Rebalances:** `{summary['rebalance_count']}` | **Closed Trades:** `{summary['closed_trades_count']}` (`WR {summary['win_rate_pct']:.1f}%`)",
        ]
        tmp = report_path.with_suffix(report_path.suffix + ".tmp")
        tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
        tmp.replace(report_path)
    typer.echo(json.dumps({"skipped": res["skipped"], "summary": summary}, indent=2))


if __name__ == "__main__":
    app()
