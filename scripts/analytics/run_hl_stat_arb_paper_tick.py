#!/usr/bin/env python3
"""Run one read-only HyperCore Stat-Arb Pairs Mean-Reversion paper tick."""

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

from hl_quant import hl_stat_arb_paper as sa  # noqa: E402

app = typer.Typer(add_completion=False, help=__doc__)


@app.command()
def main(
    state_dir: Path = typer.Option(ROOT / "data/paper/hl_stat_arb_paper", help="Stat-Arb paper state directory"),
    max_entry_z: float = typer.Option(2.75, help="Upper |z| entry cap (0 disables) to skip runaway trends near stop_z"),
    stop_z: float = typer.Option(4.0, help="Stop-loss |z| threshold"),
    stop_cooldown_hours: float = typer.Option(24.0, help="Cooldown hours blocking same-pair re-entry after stop_z"),
    min_half_life_hours: float = typer.Option(6.0, help="Minimum OU AR(1) mean-reversion half-life (hours)"),
    max_half_life_hours: float = typer.Option(72.0, help="Maximum OU AR(1) mean-reversion half-life (hours)"),
    use_beta_neutral_sizing: bool = typer.Option(True, help="Use Kalman hedge ratio beta in [0.5, 2.0] for spread & leg sizing"),
    enable_stationarity_filter: bool = typer.Option(True, help="Require ADF <= -2.86 or Hurst <= 0.45 before entry"),
    max_adf_tstat: float = typer.Option(-2.86, help="Max ADF t-statistic for stationary spread entry"),
    max_hurst: float = typer.Option(0.45, help="Max Hurst exponent for mean-reverting spread entry"),
    max_funding_drag_share: float = typer.Option(0.25, help="Max fraction of expected convergence PnL eaten by negative funding"),
    max_adverse_funding_apr_pct: float = typer.Option(10.0, help="Max annualized net adverse funding drag (% APR)"),
    time_stop_half_life_mult: float = typer.Option(2.5, help="Exit if hours_held > mult * entry_half_life_hours"),
    one_way_cost_bps: float = typer.Option(2.0, help="One-way execution cost bps (passive HyperCore ALO 1.5 bps + slip)"),
    max_slots: int = typer.Option(6, help="Maximum concurrent Stat-Arb pair slots"),
    slot_equity_frac: float = typer.Option(0.12, help="Per-slot equity fraction (> 0 overrides fixed slot_notional_usd)"),
    blacklisted_pairs: str = typer.Option("HYPE/SOL", help="Comma-separated blacklisted pairs"),
    max_loss_bps: float = typer.Option(150.0, help="Hard MAE stop-loss on open pair (bps of avg leg notional)"),
    min_take_profit_roe_bps: float = typer.Option(18.0, help="Minimum ROE hurdle (bps) before mean_reverted exit / entry"),
) -> None:
    bl_tuple = tuple(p.strip().upper() for p in blacklisted_pairs.split(",") if p.strip())
    cfg = sa.StatArbPaperConfig(
        max_entry_z=max_entry_z,
        stop_z=stop_z,
        stop_cooldown_hours=stop_cooldown_hours,
        min_half_life_hours=min_half_life_hours,
        max_half_life_hours=max_half_life_hours,
        use_beta_neutral_sizing=use_beta_neutral_sizing,
        enable_stationarity_filter=enable_stationarity_filter,
        max_adf_tstat=max_adf_tstat,
        max_hurst=max_hurst,
        max_funding_drag_share=max_funding_drag_share,
        max_adverse_funding_apr_pct=max_adverse_funding_apr_pct,
        time_stop_half_life_mult=time_stop_half_life_mult,
        one_way_cost_bps=one_way_cost_bps,
        max_slots=max_slots,
        slot_equity_frac=slot_equity_frac,
        blacklisted_pairs=bl_tuple,
        max_loss_bps=max_loss_bps,
        min_take_profit_roe_bps=min_take_profit_roe_bps,
    )
    with httpx.Client(timeout=20.0) as client:
        res = sa.run_stat_arb_paper_tick(client, state_dir=state_dir, cfg=cfg)
    st = res.get("state") or {}
    typer.echo(
        json.dumps(
            {
                "status": res.get("status"),
                "equity_usd": st.get("equity_usd"),
                "open_pairs": len(st.get("positions") or {}),
                "trades_this_tick": len(res.get("trades_this_tick") or []),
            }
        )
    )


if __name__ == "__main__":
    app()
