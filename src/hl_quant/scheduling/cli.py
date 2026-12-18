"""``python -m hl_quant.scheduler`` command line (the Docker worker entrypoint)."""

from __future__ import annotations

import os
from pathlib import Path

import typer

from hl_quant.common.run_triggers import RUN_TRIGGER_MANUAL
from hl_quant.scheduling.common import _env_flag
from hl_quant.scheduling.runner import WorkerScheduler
from hl_quant.scheduling.specs import VALID_WORKER_PLANES, _load_scheduler_env_profile


app = typer.Typer(add_completion=False, help="Hyperliquid Quant DeFi container worker scheduler.")


@app.command()
def main(
    data_dir: Path | None = typer.Option(None, help="Override data directory (default: $HL_DATA_DIR or ./data)"),
    list_jobs: bool = typer.Option(False, "--list", help="List configured scheduled jobs and exit"),
    run_once: str | None = typer.Option(None, "--run-once", help="Execute one named job and exit"),
    force: bool = typer.Option(False, "--force", help="Allow running a disabled opt-in job with --run-once"),
    bootstrap_only: bool = typer.Option(False, "--bootstrap-only", help="Run read-only bootstrap jobs and exit"),
    no_bootstrap: bool = typer.Option(False, "--no-bootstrap", help="Skip fresh-volume bootstrap on startup"),
    plane: str | None = typer.Option(
        None,
        "--plane",
        help="Worker process plane: all, execution, or batch (default: $HL_WORKER_PLANE or all)",
    ),
) -> None:
    _, env_profile_doc = _load_scheduler_env_profile()
    env_plane_raw = os.environ.get("HL_WORKER_PLANE", "").strip().lower()
    profile_plane_raw = (
        str(env_profile_doc.get("worker_plane") or "").strip().lower()
        if env_profile_doc is not None
        else ""
    )
    eff_plane = (
        (plane.strip().lower() if plane is not None else "")
        or env_plane_raw
        or profile_plane_raw
        or "all"
    )
    if eff_plane not in VALID_WORKER_PLANES:
        typer.echo(
            f"Invalid --plane '{eff_plane}'. Valid planes: {', '.join(VALID_WORKER_PLANES)}",
            err=True,
        )
        raise typer.Exit(2)
    sched = WorkerScheduler(data_dir=data_dir, single_job_mode=run_once, plane=eff_plane)
    if list_jobs:
        for job in sched.jobs:
            enabled, reason = job.is_enabled()
            typer.echo(
                f"{job.name:22s} | {job.plane:9s} | {job.cron_expr:12s} | enabled={str(enabled):5s} | {reason}"
            )
        raise typer.Exit(0)
    if run_once is not None:
        match = next((j for j in sched.jobs if j.name == run_once), None)
        if match is None:
            valid = ", ".join(j.name for j in sched.jobs)
            typer.echo(f"Unknown job '{run_once}'. Valid jobs: {valid}", err=True)
            raise typer.Exit(2)
        enabled, reason = match.is_enabled()
        if not enabled and not force:
            typer.echo(f"Refusing to run '{run_once}': {reason} (pass --force to override opt-in gate)", err=True)
            raise typer.Exit(3)
        rc = sched.run_job(match, force=force, trigger=RUN_TRIGGER_MANUAL)
        raise typer.Exit(rc)
    if bootstrap_only:
        sched.run_bootstrap_readonly()
        raise typer.Exit(0)

    bootstrap = (not no_bootstrap) and _env_flag("HL_WORKER_BOOTSTRAP_READONLY", True)
    sched.run_forever(bootstrap=bootstrap)
