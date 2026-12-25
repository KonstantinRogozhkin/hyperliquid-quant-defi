#!/usr/bin/env python3
"""Run one synchronous 5-sleeve Cross-Sectional Meta-Combiner tick with 0 bps internal netting."""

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
from hl_quant import hl_xs_meta_combiner as xsmc  # noqa: E402

app = typer.Typer(add_completion=False, help=__doc__)


@app.command()
def main(
    data_root: Path = typer.Option(
        ROOT / "data/paper",
        help="Root paper ledger directory containing the 5 XS sleeve folders",
    ),
    force_rebalance: bool = typer.Option(False, help="Force an immediate rebalance across all XS sleeves"),
    exit_only: bool = typer.Option(False, help="Only accrue MTM & funding without new rebalance trades"),
    include_promoted_pool: bool = typer.Option(
        False,
        "--include-promoted-pool/--no-include-promoted-pool",
        help="Include promoted_alpha_pool_paper in the synchronous :05 netted XS batch",
    ),
    realistic_alo_fill: bool = typer.Option(
        True,
        "--realistic-alo-fill/--no-realistic-alo-fill",
        help="Model <100% passive ALO fill probability and adverse-selection slippage across XS sleeves",
    ),
    rebalance_shadows: bool = typer.Option(
        False,
        "--rebalance-shadows/--no-rebalance-shadows",
        help="Also advance standalone baseline, 4h-rebalance and linear-EMA shadow books of the funding-core sleeves",
    ),
) -> None:
    with make_client(timeout=15.0, retries=2) as client:
        res = xsmc.run_xs_meta_combiner_tick(
            client,
            data_root=data_root,
            force_rebalance=force_rebalance,
            exit_only=exit_only,
            include_promoted_pool=include_promoted_pool,
            realistic_alo_fill=realistic_alo_fill,
            rebalance_shadows=rebalance_shadows,
        )
    st = res["state"]
    keys = ("strategy", "ts_ms", "pretrade_netting_efficiency_pct", "gross_flow_usd", "net_flow_usd", "fee_savings_usd")
    typer.echo(json.dumps({**{k: st[k] for k in keys}, "sleeve_results": res["sleeve_results"]}, indent=2))
    failed = {sid: row["error"] for sid, row in res["sleeve_results"].items() if row.get("error")}
    if failed:
        # The job fails, so that the broken book is seen; code 2 stops a retry, which would tick the good books twice.
        typer.echo(f"xs books outside the fund failed: {failed}", err=True)
        raise typer.Exit(2)


if __name__ == "__main__":
    app()
