#!/usr/bin/env python3
"""Thin CLI entrypoint for Numerai Crypto (tournament=12, 0 NMR stake) daily submissions."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Annotated

import typer

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from hl_quant.apps.numerai_crypto import (  # noqa: E402
    NumeraiCryptoClient,
    NumeraiCryptoConfig,
    run_daily_numerai_crypto,
)
from hl_quant.common.dotenv import load_dotenv  # noqa: E402

app = typer.Typer(add_completion=False, help="Numerai Crypto (tournament=12, 0 NMR stake) CLI.")


_CACHE_DIR_OPT = Annotated[
    Path | None,
    typer.Option("--cache-dir", help="Override Numerai Crypto cache/artifact directory."),
]


def _bootstrap_env(cache_dir: Path | None = None) -> NumeraiCryptoConfig:
    load_dotenv(ROOT / ".env")
    if cache_dir is not None:
        return NumeraiCryptoConfig(cache_dir=cache_dir)
    return NumeraiCryptoConfig()


@app.command()
def status(cache_dir: _CACHE_DIR_OPT = None) -> None:
    """Show current Numerai Crypto round and registered tournament=12 models."""
    cfg = _bootstrap_env(cache_dir)
    with NumeraiCryptoClient(tournament=cfg.tournament) as client:
        current_round = client.get_current_round()
        try:
            models = client.list_crypto_models()
        except Exception as exc:
            models = [{"error": f"{type(exc).__name__}: {exc}"}]
    typer.echo(json.dumps({"current_round": current_round, "models": models}, indent=2))


@app.command()
def predict(
    refresh_hypercore: Annotated[
        bool,
        typer.Option("--refresh-hypercore/--no-refresh-hypercore", help="Refresh cached HyperCore candles/funding."),
    ] = True,
    cache_dir: _CACHE_DIR_OPT = None,
) -> None:
    """Train models and write validated CSV submissions without uploading."""
    cfg = _bootstrap_env(cache_dir)
    result = run_daily_numerai_crypto(
        cfg,
        submit=False,
        refresh_hypercore=refresh_hypercore,
    )
    typer.echo(json.dumps(result, indent=2))


@app.command("submit-daily")
def submit_daily(
    force: Annotated[bool, typer.Option("--force", help="Re-submit even if current round was already submitted.")] = False,
    refresh_hypercore: Annotated[
        bool,
        typer.Option("--refresh-hypercore/--no-refresh-hypercore", help="Refresh cached HyperCore candles/funding."),
    ] = True,
    cache_dir: _CACHE_DIR_OPT = None,
) -> None:
    """Train models once and idempotently submit 0-NMR predictions for the current round."""
    cfg = _bootstrap_env(cache_dir)
    result = run_daily_numerai_crypto(
        cfg,
        submit=True,
        force=force,
        refresh_hypercore=refresh_hypercore,
    )
    typer.echo(json.dumps(result, indent=2))


if __name__ == "__main__":
    app()
