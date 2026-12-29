#!/usr/bin/env python3
"""Tick the fund's virtual portfolios (``config/portfolios``) apart from the live fund's own job.

The live Autopilot tick publishes its market snapshot and config (``hl_autopilot/tick_snapshot.json``) and
ends; this job then ticks every enabled virtual portfolio, the forward-trial arms included, on that snapshot
and one frozen copy of the child books. Running it twice for the same snapshot is a no-op (each portfolio
skips a tick it already committed).

``--only <id> --live`` is the out-of-cycle path: one portfolio whose minute risk watch turned urgent ticks on
fresh market data, without waking the live fund's job.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time

import typer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from hl_quant.autopilot.portfolios import load_portfolio_specs, run_portfolio_ticks  # noqa: E402
from hl_quant.autopilot.portfolios.runner import read_tick_snapshot, run_portfolio_tick_live  # noqa: E402
from hl_quant.apps.v6_job import update_research_books  # noqa: E402

app = typer.Typer(add_completion=False)


@app.command()
def main(
    data_root: Path = typer.Option(ROOT / "data" / "paper", "--data-root"),
    only: list[str] = typer.Option([], "--only", help="Tick only these portfolio ids (repeatable)."),
    live: bool = typer.Option(False, "--live", help="Fetch fresh market data instead of the fund's snapshot (needs --only)."),
) -> None:
    now_ms = int(time.time() * 1000)
    specs = [s for s in load_portfolio_specs(ROOT / "config") if not s.is_primary and s.enabled]
    if only:
        wanted = set(only)
        specs = [s for s in specs if s.id in wanted]
    if not specs:
        typer.echo(json.dumps({"status": "no_portfolios"}))
        return
    snapshot = read_tick_snapshot(data_root, now_ms=now_ms)
    if live and not only:
        raise typer.BadParameter("--live ticks named portfolios only; pass --only")
    # The worker cannot price a portfolio without the latest fund snapshot.
    if snapshot is None:
        typer.echo(json.dumps({"status": "no_snapshot"}))
        return
    ts_ms, market, cfg = snapshot
    if live:
        results = {s.id: run_portfolio_tick_live(data_root, cfg, s, now_ms=now_ms) for s in specs}
        typer.echo(json.dumps({"status": "ok", "mode": "live", "portfolios": results}, sort_keys=True))
        return
    # Advance private V6 inputs only after the shared snapshot has been consumed.
    results = run_portfolio_ticks(data_root, cfg, market, specs, now_ms=ts_ms)
    if not only and any(s.cohort == "v6" for s in specs):
        update_research_books(data_root, market, ts_ms)
    failed = sorted(pid for pid, r in results.items() if r.get("status") == "failed")
    typer.echo(json.dumps({"status": "partial_error" if failed else "ok", "ts_ms": ts_ms, "failed": failed}, sort_keys=True))
    if failed and len(failed) == len(results):
        raise typer.Exit(code=1)


if __name__ == "__main__":
    app()
