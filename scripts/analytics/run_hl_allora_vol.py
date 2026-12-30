#!/usr/bin/env python3
"""Thin CLI entrypoint for Allora Forge 15m Volatility workers (BTC #79, ETH #80, XRP #81, SOL #82)."""

from __future__ import annotations

import json
import logging
from pathlib import Path
import sys
import time
from typing import Annotated

import typer

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from hl_quant.apps.allora import (  # noqa: E402
    AlloraVolConfig,
    load_allora_status,
    predict_topic_once,
    query_onchain_submissions,
    resolve_topic_specs,
    run_allora_vol_workers,
    train_topic_model,
)
from hl_quant.common.dotenv import load_dotenv  # noqa: E402

app = typer.Typer(add_completion=False, help="Allora Forge 15m Volatility workers CLI.")

_ASSETS_OPT = Annotated[
    str | None,
    typer.Option("--assets", help="Comma-separated asset filter (e.g. BTC,ETH,XRP,SOL)."),
]
_NETWORK_OPT = Annotated[
    str | None,
    typer.Option("--network", help="Target Allora network: testnet (default) or mainnet."),
]
_CACHE_DIR_OPT = Annotated[
    Path | None,
    typer.Option("--cache-dir", help="Override Allora cache/model directory."),
]


def _bootstrap(
    *,
    assets: str | None = None,
    network: str | None = None,
    cache_dir: Path | None = None,
    lookback_days: int = 365,
) -> tuple[AlloraVolConfig, tuple]:
    load_dotenv(ROOT / ".env")
    cfg = AlloraVolConfig.from_env(network=network, cache_dir=cache_dir, lookback_days=lookback_days)
    asset_list = [a.strip() for a in assets.split(",") if a.strip()] if assets else None
    specs = resolve_topic_specs(asset_list)
    return cfg, specs


@app.command()
def status(
    assets: _ASSETS_OPT = None,
    network: _NETWORK_OPT = None,
    cache_dir: _CACHE_DIR_OPT = None,
    onchain: Annotated[
        bool,
        typer.Option("--onchain/--no-onchain", help="Query Allora REST API for confirmed on-chain submissions."),
    ] = False,
    hours: Annotated[
        float,
        typer.Option("--hours", help="Lookback window in hours for --onchain verification."),
    ] = 12.0,
) -> None:
    """Show configured 15m volatility topics, cached models, OOS metrics, and latest predictions."""
    cfg, specs = _bootstrap(assets=assets, network=network, cache_dir=cache_dir)
    payload = load_allora_status(cfg, specs)
    if onchain:
        payload["onchain"] = query_onchain_submissions(cfg, specs, hours=hours)
    typer.echo(json.dumps(payload, indent=2))


@app.command()
def train(
    assets: _ASSETS_OPT = None,
    network: _NETWORK_OPT = None,
    cache_dir: _CACHE_DIR_OPT = None,
    lookback_days: Annotated[int, typer.Option("--lookback-days", help="Days of 1m spot history.")] = 365,
    refresh: Annotated[
        bool,
        typer.Option("--refresh/--no-refresh", help="Refresh Binance Spot/Futures caches before training."),
    ] = True,
) -> None:
    """Train and purged-validate HybridVolModel artifacts for selected topics."""
    cfg, specs = _bootstrap(assets=assets, network=network, cache_dir=cache_dir, lookback_days=lookback_days)
    results = [train_topic_model(spec, cfg, refresh_data=refresh) for spec in specs]
    typer.echo(json.dumps({"network": cfg.network, "trained": results}, indent=2))


@app.command()
def predict(
    assets: _ASSETS_OPT = None,
    network: _NETWORK_OPT = None,
    cache_dir: _CACHE_DIR_OPT = None,
    refresh: Annotated[
        bool,
        typer.Option("--refresh/--no-refresh", help="Refresh tail bars before predicting."),
    ] = True,
) -> None:
    """Run one inference pass across selected topics without submitting on-chain."""
    cfg, specs = _bootstrap(assets=assets, network=network, cache_dir=cache_dir)
    preds = [predict_topic_once(spec, cfg, refresh_data=refresh, auto_train=True) for spec in specs]
    typer.echo(json.dumps({"network": cfg.network, "predictions": preds}, indent=2))


def _configure_live_logging() -> None:
    logging.Formatter.converter = time.gmtime
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%SZ",
    )


@app.command("run-worker")
def run_worker(
    assets: _ASSETS_OPT = None,
    network: _NETWORK_OPT = None,
    cache_dir: _CACHE_DIR_OPT = None,
    live: Annotated[
        bool,
        typer.Option("--live/--dry-run", help="Submit live via allora-sdk (requires ALLORA_API_KEY) or run once dry."),
    ] = False,
) -> None:
    """Run dry-run predictions or live 24/7 Allora inference workers."""
    if live:
        _configure_live_logging()
    cfg, specs = _bootstrap(assets=assets, network=network, cache_dir=cache_dir)
    result = run_allora_vol_workers(specs, cfg, dry_run=not live)
    typer.echo(json.dumps(result, indent=2))


if __name__ == "__main__":
    app()
