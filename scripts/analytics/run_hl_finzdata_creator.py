"""Thin CLI wrapper: validate, backtest, publish & register IP-safe strategies on FinzData MCP."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import typer

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from hl_quant.apps.finzdata_creator import (  # noqa: E402
    assert_ip_safe_strategy,
    build_dated_spec,
    call_finzdata_mcp,
    record_json_entry,
    resolve_strategies,
    summarize_backtest_result,
)
from hl_quant.common.env import finzdata_api_key  # noqa: E402

app = typer.Typer(add_completion=False, help=__doc__)


@app.command("dry-run")
def dry_run(
    strategy: list[str] = typer.Option(None, "--strategy", help="Strategy ID(s) to validate (default: all)."),
    days: int = typer.Option(175, "--days", help="Lookback days for dated spec validation."),
) -> None:
    """Validate public strategy specs on FinzData MCP without running or charging."""
    results = []
    for strat in resolve_strategies(strategy or None):
        assert_ip_safe_strategy(strat)
        spec = build_dated_spec(strat, days=days)
        payload = call_finzdata_mcp("run_backtest", {"spec": spec, "dry_run": True})
        results.append(summarize_backtest_result(strat, payload))
    typer.echo(json.dumps(results, indent=2))
    if any(not r["ok"] or r.get("valid") is False for r in results):
        raise typer.Exit(1)


@app.command("backtest")
def backtest(
    strategy: list[str] = typer.Option(None, "--strategy", help="Strategy ID(s) to backtest (default: all)."),
    days: int = typer.Option(175, "--days", help="Lookback days (175d fits anonymous 6-month preview)."),
) -> None:
    """Run server-side point-in-time backtests for IP-safe creator strategies."""
    results = []
    for strat in resolve_strategies(strategy or None):
        assert_ip_safe_strategy(strat)
        spec = build_dated_spec(strat, days=days)
        payload = call_finzdata_mcp("run_backtest", {"spec": spec, "dry_run": False})
        results.append(summarize_backtest_result(strat, payload))
    typer.echo(json.dumps(results, indent=2))


@app.command("publish")
def publish(
    strategy: str = typer.Option(..., "--strategy", help="Public strategy ID to publish."),
    data_root: Path = typer.Option(Path("data/paper"), "--data-root", help="Paper data root."),
    days: int = typer.Option(350, "--days", help="Lookback days for published backtest."),
    visibility: str = typer.Option("public", "--visibility", help="public or private."),
) -> None:
    """Publish one IP-safe strategy page on FinzData Hub (requires FINZDATA_API_KEY)."""
    if not finzdata_api_key():
        typer.echo("error: FINZDATA_API_KEY is required to publish strategies", err=True)
        raise typer.Exit(1)
    strat = resolve_strategies([strategy])[0]
    assert_ip_safe_strategy(strat)
    spec = build_dated_spec(strat, days=days)
    payload = call_finzdata_mcp(
        "publish_strategy",
        {"spec": spec, "title": strat.title, "description": strat.description, "visibility": visibility},
    )
    record_json_entry(
        data_root / "hl_finzdata_feed" / "published_strategies.json",
        {"strategy_id": strat.strategy_id, "title": strat.title, "response": payload},
        key_field="strategy_id",
    )
    typer.echo(json.dumps(payload, indent=2))


@app.command("register-verified")
def register_verified(
    strategy: str = typer.Option(..., "--strategy", help="Public strategy ID to register on FinzData Verified."),
    data_root: Path = typer.Option(Path("data/paper"), "--data-root", help="Paper data root."),
) -> None:
    """Register one IP-safe strategy for hash-chained forward scoring (requires FINZDATA_API_KEY)."""
    if not finzdata_api_key():
        typer.echo("error: FINZDATA_API_KEY is required for FinzData Verified registration", err=True)
        raise typer.Exit(1)
    strat = resolve_strategies([strategy])[0]
    assert_ip_safe_strategy(strat)
    if not strat.verified_registration:
        typer.echo(f"error: strategy {strategy!r} has no Verified registration formula", err=True)
        raise typer.Exit(1)
    payload = call_finzdata_mcp("register_strategy", dict(strat.verified_registration))
    record_json_entry(
        data_root / "hl_finzdata_feed" / "verified_records.json",
        {"strategy_id": strat.strategy_id, "response": payload},
        key_field="strategy_id",
    )
    typer.echo(json.dumps(payload, indent=2))


@app.command("status")
def status() -> None:
    """Inspect FinzData Verified hash-chain integrity and latest leaderboard rows."""
    chain = call_finzdata_mcp("verify_chain", {})
    board = call_finzdata_mcp("verified_board", {"limit": 10})
    typer.echo(json.dumps({"chain": chain, "board": board}, indent=2))


if __name__ == "__main__":
    app()
