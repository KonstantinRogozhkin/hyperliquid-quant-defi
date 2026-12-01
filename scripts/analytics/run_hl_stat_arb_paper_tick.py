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
    min_half_life_hours: float = typer.Option(2.0, help="Minimum OU AR(1) mean-reversion half-life (hours)"),
    max_half_life_hours: float = typer.Option(48.0, help="Maximum OU AR(1) mean-reversion half-life (hours)"),
    max_funding_drag_share: float = typer.Option(0.30, help="Max fraction of expected convergence PnL eaten by negative funding"),
    one_way_cost_bps: float = typer.Option(2.0, help="One-way execution cost bps (passive HyperCore ALO 1.5 bps + slip)"),
) -> None:
    cfg = sa.StatArbPaperConfig(
        max_entry_z=max_entry_z,
        stop_z=stop_z,
        stop_cooldown_hours=stop_cooldown_hours,
        min_half_life_hours=min_half_life_hours,
        max_half_life_hours=max_half_life_hours,
        max_funding_drag_share=max_funding_drag_share,
        one_way_cost_bps=one_way_cost_bps,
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
