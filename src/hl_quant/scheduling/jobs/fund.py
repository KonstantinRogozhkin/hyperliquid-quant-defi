"""The fund: capital allocator, virtual portfolios, the AI Arena worker and the allocation research archive."""

from __future__ import annotations

import os

from hl_quant.common.config_loader import build_autopilot_cli_args_from_config
from hl_quant.scheduling.argv import CommandContext, paper, paper_root, telegram
from hl_quant.scheduling.jobs.definition import HourlyVariant, JobDef


def _autopilot_config_args(ctx: CommandContext) -> list[str]:
    """Allocator flags from ``config/strategies/autopilot.yaml`` and the environment."""
    config_root = ctx.root / "config"
    has_profile = (config_root / "strategies" / "autopilot.yaml").is_file()
    return build_autopilot_cli_args_from_config(environ=os.environ, config_root=config_root if has_profile else None)


def _fund_portfolios_command(ctx: CommandContext) -> list[str]:
    from hl_quant.autopilot.portfolios.worker import fund_portfolios_command

    return fund_portfolios_command(ctx.python, ctx.root, ctx.data_dir)


AUTOPILOT_ALLOCATOR = JobDef(
    name="autopilot_allocator",
    description="Capital Autopilot Multi-Strategy Allocator (4h :40)",
    hourly=HourlyVariant(
        flag="HL_AUTOPILOT_HOURLY",
        description="Capital Autopilot Multi-Strategy Allocator (1h :40)",
    ),
    timeout_s=180,
    readonly=True,
    bootstrap=True,
    gate="always",
    script="scripts/analytics/run_hl_autopilot_tick.py",
    args=(
        "--data-root",
        paper_root,
        _autopilot_config_args,
        telegram(),
    ),
)


# Chained right after each successful fund tick; the :55 slot only catches up a missed hour.
FUND_PORTFOLIOS = JobDef(
    name="fund_portfolios",
    description="Fund virtual portfolios + forward-trial arms on the fund tick's snapshot (after the allocator; :55 catch-up)",
    timeout_s=900,
    readonly=True,
    bootstrap=False,
    gate="always",
    command=_fund_portfolios_command,
)


AI_COUNCIL_TICK = JobDef(
    name="ai_council_tick",
    description="Decoupled AI Arena LLM decision worker + episode recorder (3h :48, opt-in via HL_AI_COUNCIL_ENABLED)",
    timeout_s=600,
    readonly=True,
    bootstrap=False,
    gate="ai_council",
    script="scripts/analytics/run_hl_ai_council_tick.py",
    args=(
        "--data-root",
        paper_root,
    ),
)


# Research evidence for allocation experiments: state the paper ledgers overwrite each tick.
ALLOCATION_ARCHIVE = JobDef(
    name="allocation_archive",
    description="Hourly allocation-experiment archive of weights, positions and market context (:46)",
    timeout_s=600,
    readonly=True,
    bootstrap=False,
    gate="always",
    script="scripts/analytics/run_hl_allocation_archive.py",
    args=(
        "--data-root",
        paper_root,
    ),
)


FORWARD_PAPER_TRACKER = JobDef(
    name="forward_paper_tracker",
    description="4h isolated forward-paper OOS tracker for C3 multi-venue 48h candidates (0% capital)",
    timeout_s=180,
    readonly=True,
    bootstrap=False,
    gate="always",
    script="scripts/analytics/run_hl_forward_paper_tick.py",
    args=(
        "--data-root",
        paper_root,
    ),
)


NMR_HEDGE_PAPER = JobDef(
    name="nmr_hedge_paper",
    description="4h Counter-NMR hedge forward-paper ledger (Bybit UTA NMR/proxy + HL Bear CTA, 0% capital)",
    timeout_s=240,
    readonly=True,
    bootstrap=True,
    gate="always",
    plane="batch",
    script="scripts/analytics/run_hl_nmr_hedge.py",
    args=(
        "paper-tick",
        "--cache-dir",
        paper("hl_nmr_hedge"),
        lambda ctx: ["--notify"] if ctx.telegram else [],
    ),
)

# The same book with a margin reserve: shorts are sized from the Bybit equity above its $450 floor, so a squeeze shrinks the
# hedge step by step instead of closing it for good. Any change of these options starts the 30-day forward over.
NMR_HEDGE_V3_PAPER = JobDef(
    name="nmr_hedge_v3_paper",
    description="4h Counter-NMR V3 forward-paper ledger: the H5 rules with a Bybit margin reserve (observation, 0% capital)",
    timeout_s=240,
    readonly=True,
    bootstrap=True,
    gate="always",
    plane="batch",
    script="scripts/analytics/run_hl_nmr_hedge.py",
    args=(
        "paper-tick",
        "--cache-dir",
        paper("hl_nmr_hedge_v3"),
        "--hedge-mode",
        "funding_gated_reserve",
        "--floor-headroom-mult",
        "3.0",
        "--reserve-proxy-surplus-mult",
        "2.0",
        lambda ctx: ["--notify"] if ctx.telegram else [],
    ),
)

# V3 whose shorts are closed in six steps of 5% on the way down and refilled on the way up (``apps.nmr_hedge.price_grid``).
# The anchor is the NMR price of the first tick, kept in ``state.json``.
NMR_HEDGE_V3_GRID_PAPER = JobDef(
    name="nmr_hedge_v3_grid_paper",
    description="4h Counter-NMR V3 Grid forward-paper ledger: V3 with a price grid on the NMR and Bear CTA shorts (observation, 0% capital)",
    timeout_s=240,
    readonly=True,
    bootstrap=True,
    gate="always",
    plane="batch",
    script="scripts/analytics/run_hl_nmr_hedge.py",
    args=(
        "paper-tick",
        "--cache-dir",
        paper("hl_nmr_hedge_v3_grid"),
        "--hedge-mode",
        "funding_gated_reserve",
        "--floor-headroom-mult",
        "3.0",
        "--reserve-proxy-surplus-mult",
        "2.0",
        "--grid-steps",
        "6",
        lambda ctx: ["--notify"] if ctx.telegram else [],
    ),
)
