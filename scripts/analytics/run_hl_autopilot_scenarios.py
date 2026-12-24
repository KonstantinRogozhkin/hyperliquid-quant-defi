#!/usr/bin/env python3
"""Run the Autopilot allocator over simulated futures (research only; live data and state are only read).

Example (on the worker host):

    python scripts/analytics/run_hl_autopilot_scenarios.py --paths 100 --days 14 \\
        --candidate below_reserve_weight_cap=0.0 --candidate derisk_below_reserve_donors=false

The baseline is the production config resolved from ``config/strategies/autopilot.yaml`` (plus ``HL_AP_*``
environment overrides) through the tick script itself, so it cannot drift from the live allocator.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import typer

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from hl_quant import hl_autopilot as ap  # noqa: E402
from hl_quant import hl_autopilot_scenarios as sc  # noqa: E402
from hl_quant.autopilot.portfolios.cohort import cohort_arms  # noqa: E402
from hl_quant.autopilot.portfolios.spec import load_portfolio_specs  # noqa: E402
from hl_quant.common.config_loader import build_autopilot_cli_args_from_config  # noqa: E402

app = typer.Typer(add_completion=False, help=__doc__)
TICK_SCRIPT = ROOT / "scripts" / "analytics" / "run_hl_autopilot_tick.py"


def _portfolio_policy(name: str) -> ap.PaperRiskPolicy | None:
    """Risk policy of a forward-trial arm (``B``) or of a portfolio file (``autopilot``, ``evidence``)."""
    specs = load_portfolio_specs(ROOT / "config")
    spec = cohort_arms(specs).get(name.upper()) or next((s for s in specs if s.id == name), None)
    if spec is None:
        raise typer.BadParameter(f"unknown trial arm or portfolio: {name}")
    return spec.policy


def production_config(config_root: Path | None = None) -> ap.AutopilotConfig:
    """Resolve the live allocator config exactly as the scheduler does, without running a tick."""
    args = build_autopilot_cli_args_from_config(environ=os.environ, config_root=config_root)
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "cfg.json"
        subprocess.run(
            [sys.executable, str(TICK_SCRIPT), *args, "--dump-config-json", str(out)],
            check=True,
            capture_output=True,
            text=True,
        )
        return sc.config_from_dict(json.loads(out.read_text(encoding="utf-8")))


@app.command()
def main(
    data_root: Path = typer.Option(ROOT / "data/paper", help="Paper artifacts root directory (read only)"),
    out_dir: Path | None = typer.Option(None, help="Output directory (defaults to <data_root>/hl_autopilot_scenarios/<UTC stamp>)"),
    capture_ms: int | None = typer.Option(None, min=1, help="UTC snapshot time in milliseconds for replaying archived inputs"),
    paths: int = typer.Option(100, min=1, help="Bootstrapped futures"),
    days: float = typer.Option(14.0, min=0.5, help="Horizon in days"),
    step_hours: float = typer.Option(4.0, min=0.5, help="Hours between simulated allocator ticks"),
    seed: int = typer.Option(7, help="Seed: equal seeds give equal futures"),
    stress_paths: int = typer.Option(20, min=0, help="Futures per stress scenario (0 = no stress scenarios)"),
    block_days: float = typer.Option(2.0, min=0.25, help="Mean block length of the bootstrap, days"),
    workers: int = typer.Option(0, min=0, help="Worker processes (0 = CPU count - 1)"),
    candidate: list[str] = typer.Option(
        [], "--candidate", help="AutopilotConfig override field=value for a paired candidate run (repeatable)"
    ),
    profile: str = typer.Option(
        "autopilot",
        help="Risk policy: a portfolio id of config/portfolios (default: the live fund), a forward-trial arm (A, B, C, ...) or 'none'",
    ),
) -> None:
    cfg = production_config()
    cand = sc.apply_overrides(cfg, candidate) if candidate else None
    policy = None if profile.lower() == "none" else _portfolio_policy(profile)
    settings = sc.SimSettings(
        paths=paths,
        horizon_days=days,
        step_hours=step_hours,
        seed=seed,
        stress_paths=stress_paths,
        block_days=block_days,
        workers=workers,
        capture_ms=capture_ms,
    )
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    target = out_dir or (data_root / "hl_autopilot_scenarios" / stamp)
    summary = sc.run_scenarios(data_root, target, cfg=cfg, candidate=cand, policy=policy, settings=settings)
    typer.echo((target / "report.md").read_text(encoding="utf-8"))
    typer.echo(json.dumps({"out_dir": str(target), "scenarios": list(summary["scenarios"])}))


if __name__ == "__main__":
    app()
