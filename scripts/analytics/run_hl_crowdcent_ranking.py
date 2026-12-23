#!/usr/bin/env python3
"""Thin CLI entrypoint for the CrowdCent ``hyperliquid-ranking`` research & submission workflow."""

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

from hl_quant.apps.crowdcent import (  # noqa: E402
    CrowdCentClient,
    CrowdCentConfig,
    run_benchmark,
    run_daily_multi_slot,
    run_meta_model_fund_study,
    run_predict_or_submit,
    run_v3_ablation,
)
from hl_quant.common.dotenv import load_dotenv  # noqa: E402

app = typer.Typer(add_completion=False, help="CrowdCent hyperliquid-ranking research & submission CLI.")


_CACHE_DIR_OPT = Annotated[
    Path | None,
    typer.Option("--cache-dir", help="Override CrowdCent cache/artifact directory (defaults to HL_DATA_DIR/paper/hl_crowdcent)."),
]


def _bootstrap_env(cache_dir: Path | None = None) -> CrowdCentConfig:
    load_dotenv(ROOT / ".env")
    if cache_dir is not None:
        return CrowdCentConfig(cache_dir=cache_dir, hypercore_cache_dir=cache_dir / "hypercore")
    return CrowdCentConfig()


@app.command()
def status() -> None:
    """Show CrowdCent challenge status, latest inference period, and existing submissions."""
    cfg = _bootstrap_env()
    with CrowdCentClient(cfg.challenge_slug, base_url=cfg.base_url) as client:
        challenge = client.get_challenge()
        periods = client.list_inference_data()
        latest = max(periods, key=lambda p: str(p.get("release_date", ""))) if periods else None
        submissions = client.list_submissions()
    typer.echo(
        json.dumps(
            {
                "challenge": challenge.get("slug"),
                "is_active": challenge.get("is_active"),
                "n_inference_periods": len(periods),
                "latest_period": {
                    "release_date": latest.get("release_date"),
                    "submission_deadline": latest.get("submission_deadline"),
                    "time_remaining": latest.get("time_remaining"),
                }
                if latest
                else None,
                "n_submissions": len(submissions),
                "submissions": submissions[:10],
            },
            indent=2,
        )
    )


@app.command()
def benchmark(cache_dir: _CACHE_DIR_OPT = None) -> None:
    """Run purged walk-forward benchmark comparing v3.0 daily features vs HyperCore 1h features."""
    cfg = _bootstrap_env(cache_dir)
    report = run_benchmark(cfg)
    typer.echo(json.dumps(report, indent=2))


@app.command("fund-study")
def fund_study(cache_dir: _CACHE_DIR_OPT = None) -> None:
    """Run Stage 0 fund-fit backtest evaluating CrowdCent meta_model.parquet against V5 XS proxies."""
    cfg = _bootstrap_env(cache_dir)
    report = run_meta_model_fund_study(cfg)
    typer.echo(json.dumps(report, indent=2))


@app.command()
def predict(
    hl_weight: Annotated[float | None, typer.Option("--hl-weight", help="Override HyperCore blend weight.")] = None,
    cache_dir: _CACHE_DIR_OPT = None,
) -> None:
    """Generate and validate ``submission_latest.parquet`` without submitting."""
    cfg = _bootstrap_env(cache_dir)
    result = run_predict_or_submit(cfg, submit=False, hl_weight_override=hl_weight)
    typer.echo(json.dumps(result, indent=2))


@app.command()
def ablate(cache_dir: _CACHE_DIR_OPT = None) -> None:
    """Run strict purge_days=31 v2 vs v3 Grandmaster ablation + 18 HyperCore feature sweep."""
    cfg = _bootstrap_env(cache_dir)
    report = run_v3_ablation(cfg)
    typer.echo(json.dumps(report, indent=2))


@app.command("submit-daily")
def submit_daily(
    force: Annotated[bool, typer.Option("--force", help="Re-submit even if current period already has submissions.")] = False,
    include_experimental: Annotated[
        bool, typer.Option("--include-experimental/--primary-only", help="Also submit experimental Slots 2-4.")
    ] = True,
    cache_dir: _CACHE_DIR_OPT = None,
) -> None:
    """Train shared full-history models once and idempotently submit up to 4 CrowdCent slots."""
    cfg = _bootstrap_env(cache_dir)
    result = run_daily_multi_slot(cfg, force=force, include_experimental=include_experimental)
    typer.echo(json.dumps(result, indent=2))


@app.command()
def submit(
    slot: Annotated[int, typer.Option("--slot", help="Submission slot number (1-based).")] = 1,
    queue_next: Annotated[bool, typer.Option("--queue-next/--no-queue-next", help="Queue for next period.")] = True,
    experimental: Annotated[bool, typer.Option("--experimental", help="Submit as experimental slot.")] = False,
    notes: Annotated[str, typer.Option("--notes", help="Private submission note.")] = "",
    hl_weight: Annotated[float | None, typer.Option("--hl-weight", help="Override HyperCore blend weight.")] = None,
    cache_dir: _CACHE_DIR_OPT = None,
) -> None:
    """Train full-history model, validate predictions, and submit to CrowdCent."""
    cfg = _bootstrap_env(cache_dir)
    result = run_predict_or_submit(
        cfg,
        submit=True,
        slot=slot,
        queue_next=queue_next,
        is_experimental=experimental,
        notes=notes,
        hl_weight_override=hl_weight,
    )
    typer.echo(json.dumps(result, indent=2))


if __name__ == "__main__":
    app()
