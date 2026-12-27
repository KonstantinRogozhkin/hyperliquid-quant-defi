#!/usr/bin/env python3
"""Journal of every alpha trial, and what survives a correction for all of them.

  - ``record``: add one checked variant, the rejected ones included.
  - ``summary``: Deflated Sharpe Ratio and FDR of every trial against the whole journal.
  - ``audit-registry``: how many code templates stand behind the promoted models (read-only).
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

import typer

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from hl_quant.common import trial_ledger as tl  # noqa: E402

app = typer.Typer(add_completion=False, help=__doc__)

REGISTRY_DIR = ROOT / "config" / "promoted_alphas"
LEDGER_OPTION = typer.Option(None, "--ledger", help="Journal path (default: the main checkout's .neira/research-cache)")
JSON_OPTION = typer.Option(False, "--json", help="Print the full result as JSON")


def _num(value: float | None, spec: str = ".2f") -> str:
    return "-" if value is None else format(value, spec)


@app.command("record")
def record(
    session: str = typer.Option(..., help="Research session id"),
    return_class: str = typer.Option(..., help="Return-source class: " + ", ".join(tl.RETURN_CLASSES)),
    mechanism: str = typer.Option(..., help="Economic mechanism, the same wording for every variant of it"),
    variant: str = typer.Option(..., help="What makes this variant different: coins, windows, horizon"),
    venue_scope: str = typer.Option(..., help="Data the idea needs: " + ", ".join(tl.VENUE_SCOPES)),
    verdict: str = typer.Option(..., help=", ".join(tl.VERDICTS)),
    returns: Path | None = typer.Option(
        None, exists=True, dir_okay=False, help="Net-of-cost returns: sandbox --save-series .npz, or .parquet/.csv"
    ),
    strategy: Path | None = typer.Option(None, exists=True, dir_okay=False, help="strategy.py of the variant"),
    config_json: str | None = typer.Option(None, help="JSON config passed to generate_weights"),
    fund_delta_sharpe: float | None = typer.Option(None, help="Sharpe uplift of the live fund with this variant"),
    ledger: Path | None = LEDGER_OPTION,
) -> None:
    """Add one checked variant to the journal."""
    try:
        config: Any = None if config_json is None else json.loads(config_json)
        if config is not None and not isinstance(config, dict):
            raise ValueError("--config-json must be a JSON object")
        entry, added = tl.record_trial(
            ledger or tl.default_ledger_path(ROOT),
            session_id=session,
            return_class=return_class,
            mechanism=mechanism,
            variant=variant,
            venue_scope=venue_scope,
            verdict=verdict,
            daily_net_returns=None if returns is None else tl.load_daily_returns(returns),
            source=None if strategy is None else strategy.read_text(encoding="utf-8"),
            config=config,
            fund_delta_sharpe=fund_delta_sharpe,
            known_sources=None if strategy is None else tl.registry_sources(REGISTRY_DIR)[0],
        )
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    if not added:
        typer.echo("Already recorded, nothing added:", err=True)
    typer.echo(json.dumps(entry, indent=2))


@app.command("summary")
def summary(
    top: int = typer.Option(15, min=1, help="Trials to list, best DSR first"),
    as_json: bool = JSON_OPTION,
    ledger: Path | None = LEDGER_OPTION,
) -> None:
    """Which trials survive a correction for everything in the journal."""
    records, unreadable = tl.read_trials(ledger or tl.default_ledger_path(ROOT))
    result = tl.summarize(records, unreadable=unreadable)
    if as_json:
        typer.echo(json.dumps(result, indent=2))
        return
    typer.echo(
        f"{result['n_trials']} trials in {len(result['by_family'])} families over {result['sessions']} sessions; "
        f"{result['significant']} pass DSR >= {tl.DSR_PASS} and FDR q <= {tl.FDR_Q}"
    )
    if unreadable:
        typer.echo(f"{unreadable} unreadable lines are counted as failed trials")
    typer.echo("\nClass  Trials  Families  Keep  Refine  Drop  Best DSR")
    for row in result["by_return_class"]:
        typer.echo(
            f"{row['return_class']:<5}  {row['trials']:>6}  {row['families']:>8}  {row['keep']:>4}  {row['refine']:>6}  "
            f"{row['drop']:>4}  {_num(row['best_dsr'], '.3f'):>8}"
        )
    typer.echo("\nLargest families")
    for row in result["by_family"][:5]:
        typer.echo(f"{row['template_family_id']}  {row['trials']} trials  {', '.join(row['mechanisms'])[:80]}")
    typer.echo("\n  DSR  FDR q  Sharpe  Days  Verdict  Variant")
    for t in result["trials"][:top]:
        typer.echo(
            f"{_num(t['dsr'], '.3f'):>5}  {t['bh_q_value']:.3f}  {_num(t['net_sharpe_ann']):>6}  {t['n_days']:>4}  "
            f"{t['verdict']:<7}  {t['variant'][:70]}"
        )


@app.command("audit-registry")
def audit_registry(
    registry_dir: Path = typer.Option(REGISTRY_DIR, exists=True, file_okay=False, help="Promoted registry directory"),
    as_json: bool = JSON_OPTION,
) -> None:
    """Count the code templates behind the promoted models."""
    result = tl.audit_registry(registry_dir)
    if as_json:
        typer.echo(json.dumps(result, indent=2))
        return
    typer.echo(
        f"{result['models']} models from {result['families']} templates "
        f"({result['models_sharing_a_family']} models share one); "
        f"active: {result['active_models']} from {result['active_families']}"
    )
    for row in result["shared_families"][:15]:
        typer.echo(f"{row['models']:>3} models, {row['active']} active  {', '.join(row['members'][:4])}")


if __name__ == "__main__":
    app()
