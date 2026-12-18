#!/usr/bin/env python3
"""Run one read-only Ultra-Liquid Cross-Sectional 24h BTC-Residual Reversal paper tick."""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import sys

import click
import typer

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from hl_quant.common.http import make_client  # noqa: E402
from hl_quant import hl_xsec_alpha_paper as xsec  # noqa: E402

app = typer.Typer(add_completion=False, help=__doc__)


@app.command()
def main(
    state_dir: Path = typer.Option(ROOT / "data/paper/hl_xsec_alpha_paper", help="Append-only paper ledger directory"),
    starting_capital_usd: float = typer.Option(50_000.0, help="Initial virtual capital ($)"),
    target_gross_leverage: float = typer.Option(1.5, help="Target gross leverage (1.5x = 0.75x long + 0.75x short)"),
    per_leg_margin_leverage: float = typer.Option(3.0, help="Unified HyperCore cross-margin leverage"),
    min_oi_usd: float = typer.Option(10_000_000.0, help="Minimum coin OI ($) for ultra-liquid universe"),
    min_day_vol_usd: float = typer.Option(10_000_000.0, help="Minimum 24h volume ($) for ultra-liquid universe"),
    max_impact_spread_bps: float = typer.Option(12.0, help="Max live impact spread (bps)"),
    rebalance_interval_hours: float = typer.Option(12.0, help="Scheduled rebalance interval (hours)"),
    rev_weight: float = typer.Option(0.80, help="Weight on 24h BTC-residual reversal factor"),
    funding_shock_weight: float = typer.Option(0.10, help="Weight on 8h-168h funding shock tilt"),
    premium_disloc_weight: float = typer.Option(0.10, help="Weight on 4h-72h mark-oracle premium dislocation tilt"),
    weight_ema_alpha: float = typer.Option(0.45, help="EMA smoothing alpha on target weights"),
    rebalance_deadband_frac: float = typer.Option(0.025, help="Absolute NAV deadband fraction before resizing"),
    relative_no_trade_buffer_frac: float = typer.Option(0.25, help="Relative per-position no-trade buffer fraction"),
    use_maker_alo: bool = typer.Option(True, "--maker-alo/--taker", help="Use Maker ALO + half-impact spread cost model"),
    use_rl_alpha_ensemble: bool = typer.Option(
        False,
        "--rl-ensemble/--no-rl-ensemble",
        help="Use verified 4-champion multi-family orthogonal neutral alpha ensemble",
    ),
    margin_buffer_share: float = typer.Option(0.05, help="Operational variation-margin buffer share (0.05 = 5%)"),
    per_coin_stop_loss_bps: float = typer.Option(1200.0, help="Per-coin BTC-residual stop-loss threshold (bps)"),
    per_coin_stop_cooldown_hours: float = typer.Option(6.0, help="Cooldown hours before re-entering a stopped-out coin"),
    force_rebalance: bool = typer.Option(False, help="Force an immediate rebalance regardless of interval"),
    exit_only: bool = typer.Option(False, help="Only accrue MTM & funding without new rebalance trades"),
    report_path: Path | None = typer.Option(None, help="Optional Markdown summary report output path"),
) -> None:
    if use_rl_alpha_ensemble:
        base_rl = xsec.default_rl_alpha_ensemble_config()
        click_ctx = click.get_current_context(silent=True)

        def _is_explicit(param_name: str, current_val: object, cli_default: object) -> bool:
            if click_ctx is not None:
                return click_ctx.get_parameter_source(param_name) == click.core.ParameterSource.COMMANDLINE
            return current_val != cli_default

        cfg = replace(
            base_rl,
            starting_capital_usd=starting_capital_usd,
            target_gross_leverage=(
                target_gross_leverage
                if _is_explicit("target_gross_leverage", target_gross_leverage, 1.5)
                else base_rl.target_gross_leverage
            ),
            per_leg_margin_leverage=(
                per_leg_margin_leverage
                if _is_explicit("per_leg_margin_leverage", per_leg_margin_leverage, 3.0)
                else base_rl.per_leg_margin_leverage
            ),
            min_oi_usd=(
                min_oi_usd
                if _is_explicit("min_oi_usd", min_oi_usd, 10_000_000.0)
                else base_rl.min_oi_usd
            ),
            min_day_vol_usd=(
                min_day_vol_usd
                if _is_explicit("min_day_vol_usd", min_day_vol_usd, 10_000_000.0)
                else base_rl.min_day_vol_usd
            ),
            max_impact_spread_bps=(
                max_impact_spread_bps
                if _is_explicit("max_impact_spread_bps", max_impact_spread_bps, 12.0)
                else base_rl.max_impact_spread_bps
            ),
            rebalance_interval_hours=(
                rebalance_interval_hours
                if _is_explicit("rebalance_interval_hours", rebalance_interval_hours, 12.0)
                else base_rl.rebalance_interval_hours
            ),
            rev_weight=(
                rev_weight
                if _is_explicit("rev_weight", rev_weight, 0.80)
                else base_rl.rev_weight
            ),
            funding_shock_weight=(
                funding_shock_weight
                if _is_explicit("funding_shock_weight", funding_shock_weight, 0.10)
                else base_rl.funding_shock_weight
            ),
            premium_disloc_weight=(
                premium_disloc_weight
                if _is_explicit("premium_disloc_weight", premium_disloc_weight, 0.10)
                else base_rl.premium_disloc_weight
            ),
            weight_ema_alpha=(
                weight_ema_alpha
                if _is_explicit("weight_ema_alpha", weight_ema_alpha, 0.45)
                else base_rl.weight_ema_alpha
            ),
            rebalance_deadband_frac=(
                rebalance_deadband_frac
                if _is_explicit("rebalance_deadband_frac", rebalance_deadband_frac, 0.025)
                else base_rl.rebalance_deadband_frac
            ),
            relative_no_trade_buffer_frac=(
                relative_no_trade_buffer_frac
                if _is_explicit("relative_no_trade_buffer_frac", relative_no_trade_buffer_frac, 0.25)
                else base_rl.relative_no_trade_buffer_frac
            ),
            use_maker_alo=(
                use_maker_alo
                if _is_explicit("use_maker_alo", use_maker_alo, True)
                else base_rl.use_maker_alo
            ),
            use_rl_alpha_ensemble=True,
            margin_buffer_share=(
                margin_buffer_share
                if _is_explicit("margin_buffer_share", margin_buffer_share, 0.05)
                else base_rl.margin_buffer_share
            ),
            per_coin_stop_loss_bps=(
                per_coin_stop_loss_bps
                if _is_explicit("per_coin_stop_loss_bps", per_coin_stop_loss_bps, 1200.0)
                else base_rl.per_coin_stop_loss_bps
            ),
            per_coin_stop_cooldown_hours=(
                per_coin_stop_cooldown_hours
                if _is_explicit("per_coin_stop_cooldown_hours", per_coin_stop_cooldown_hours, 6.0)
                else base_rl.per_coin_stop_cooldown_hours
            ),
        )
    else:
        cfg = xsec.XSecAlphaConfig(
            starting_capital_usd=starting_capital_usd,
            target_gross_leverage=target_gross_leverage,
            per_leg_margin_leverage=per_leg_margin_leverage,
            min_oi_usd=min_oi_usd,
            min_day_vol_usd=min_day_vol_usd,
            max_impact_spread_bps=max_impact_spread_bps,
            rebalance_interval_hours=rebalance_interval_hours,
            rev_weight=rev_weight,
            funding_shock_weight=funding_shock_weight,
            premium_disloc_weight=premium_disloc_weight,
            weight_ema_alpha=weight_ema_alpha,
            rebalance_deadband_frac=rebalance_deadband_frac,
            relative_no_trade_buffer_frac=relative_no_trade_buffer_frac,
            use_maker_alo=use_maker_alo,
            use_rl_alpha_ensemble=False,
            margin_buffer_share=margin_buffer_share,
            per_coin_stop_loss_bps=per_coin_stop_loss_bps,
            per_coin_stop_cooldown_hours=per_coin_stop_cooldown_hours,
        )
    with make_client(timeout=10.0, retries=2) as client:
        res = xsec.run_xsec_alpha_paper_tick(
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
            "# HyperCore Cross-Sectional Alpha Paper Sleeve (`xsec_alpha_paper`)",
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
