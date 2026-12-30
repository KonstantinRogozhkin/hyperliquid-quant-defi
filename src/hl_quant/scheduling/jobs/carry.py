"""The four paper carry sleeves, their risk monitor, Pendle Boros and the CEX x DEX basis / canary jobs.

The parameters of the carry sleeves stay in code: ``build_carry_sleeve_cmd`` gives the ``--exit-only`` risk
passes of ``scripts/analytics/run_hl_carry_risk_monitor.py`` exactly the flags of the full tick.
"""

from __future__ import annotations

from pathlib import Path
import sys

from hl_quant.common.env import spot_perp_allow_baseline_carry
from hl_quant.domain.strategy_registry import carry_sleeve_ids
from hl_quant.scheduling.argv import (
    CommandContext,
    env_optional,
    env_toggle,
    env_value,
    flag_if,
    paper,
    paper_root,
    param_flags,
    telegram,
)
from hl_quant.scheduling.jobs.definition import JobDef

CARRY_SLEEVE_NAMES: tuple[str, ...] = carry_sleeve_ids()


CEX_DEX_PAPER = JobDef(
    name="cex_dex_paper",
    description="HL x CEX Multi-Venue Paper Tick (30m :19,:49)",
    cron="19,49 * * * *",
    timeout_s=240,
    readonly=True,
    bootstrap=True,
    gate="always",
    ledger_lock_name="cex_dex_paper",
    script="scripts/analytics/run_hl_cex_dex_paper_tick.py",
    args=(
        "--state-dir",
        paper("hl_cex_dex_paper"),
        "--child-clip-usd",
        env_value("HL_CEX_DEX_CHILD_CLIP_USD", "2500"),
        "--margin-buffer-share",
        env_value("HL_CEX_DEX_MARGIN_BUFFER_SHARE", "0.0075"),
        "--allow-calendar-normalized-squeeze",
        "--entry-mode",
        env_value("HL_CEX_DEX_ENTRY_MODE", "maker_alo"),
        "--enabled-cex-venues",
        env_value("HL_CEX_DEX_VENUES", "okx,bybit,binance,gate,bitget,mexc,kraken_futures,deribit_usdc,phemex"),
        "--cex-entry-blackout-min",
        env_value("HL_CEX_DEX_ENTRY_BLACKOUT_MIN", "15.0"),
        "--cex-soft-exit-blackout-min",
        env_value("HL_CEX_DEX_EXIT_BLACKOUT_MIN", "25.0"),
        "--kraken-min-persistence-ticks",
        env_value("HL_CEX_DEX_KRAKEN_MIN_PERSISTENCE_TICKS", "2"),
        "--kraken-min-oi-usd",
        env_value("HL_CEX_DEX_KRAKEN_MIN_OI_USD", "1000000"),
        "--min-streak-spacing-hours",
        env_value("HL_CEX_DEX_MIN_STREAK_SPACING_HOURS", "1.35"),
        "--underwater-roe-exit-gap-apr-pct",
        env_value("HL_CEX_DEX_UW_ROE_GAP_APR_PCT", "2.5"),
        "--require-ewma-6h-spot-ratio",
        env_value("HL_CEX_DEX_REQUIRE_EWMA_6H_SPOT_RATIO", "0.55"),
        # Only raises the common entry hurdle (22%) for Kraken Futures: a lower value changes nothing.
        env_optional("--kraken-entry-apr-pct", "HL_CEX_DEX_KRAKEN_ENTRY_APR_PCT"),
        env_optional("--max-slots", "HL_CEX_DEX_MAX_SLOTS", "12"),
        env_optional("--slot-notional-usd", "HL_CEX_DEX_SLOT_NOTIONAL_USD", "12000"),
        env_optional("--per-leg-leverage", "HL_CEX_DEX_PER_LEG_LEVERAGE", "3.0"),
        env_toggle(
            "HL_CEX_DEX_STREAK_DECAY_HYSTERESIS", True, "--streak-decay-hysteresis", "--no-streak-decay-hysteresis"
        ),
        env_toggle(
            "HL_CEX_DEX_DISCRETE_SETTLEMENT",
            True,
            "--use-discrete-settlement-accrual",
            "--no-use-discrete-settlement-accrual",
        ),
        env_toggle("HL_CEX_DEX_REALISTIC_ALO", True, "--realistic-alo-execution", "--no-realistic-alo-execution"),
        # No ``--telegram``: this sleeve posts nothing.
    ),
)


CROSS_DEX_PAPER = JobDef(
    name="cross_dex_paper",
    description="HL x Lighter/Extended Dual-Leg Paper Tick (30m :22,:52)",
    cron="22,52 * * * *",
    timeout_s=240,
    readonly=True,
    bootstrap=True,
    gate="always",
    ledger_lock_name="cross_dex_paper",
    script="scripts/analytics/run_hl_cross_dex_paper_tick.py",
    args=(
        "--state-dir",
        paper("hl_cross_dex_paper"),
        "--entry-apr-pct",
        env_value("HL_CROSS_DEX_ENTRY_APR_PCT", "22.0"),
        "--min-other-oi-usd",
        env_value("HL_CROSS_DEX_MIN_OTHER_OI_USD", "200000"),
        "--max-leg-oi-share",
        env_value("HL_CROSS_DEX_MAX_LEG_OI_SHARE", "0.025"),
        "--margin-buffer-share",
        env_value("HL_CROSS_DEX_MARGIN_BUFFER_SHARE", "0.0075"),
        "--min-streak-spacing-hours",
        env_value("HL_CROSS_DEX_MIN_STREAK_SPACING_HOURS", "0.85"),
        "--min-payback-hold-mult",
        env_value("HL_CROSS_DEX_MIN_PAYBACK_HOLD_MULT", "1.5"),
        "--max-book-mark-divergence-bps",
        env_value("HL_CROSS_DEX_MAX_BOOK_MARK_DIV_BPS", "10.0"),
        "--adaptive-book-mark-div",
        "--use-passive-alo",
        env_optional("--max-slots", "HL_CROSS_DEX_MAX_SLOTS"),
        env_optional("--slot-notional-usd", "HL_CROSS_DEX_SLOT_NOTIONAL_USD"),
        env_optional("--per-leg-leverage", "HL_CROSS_DEX_PER_LEG_LEVERAGE"),
        env_toggle(
            "HL_CROSS_DEX_REQUIRE_7D_STABILITY",
            False,
            "--require-7d-hl-funding-stability",
            "--no-require-7d-hl-funding-stability",
        ),
        env_toggle("HL_CROSS_DEX_ENABLE_PARADEX", False, "--enable-paradex", "--no-enable-paradex"),
        env_toggle("HL_CROSS_DEX_ENABLE_DYDX", False, "--enable-dydx", "--no-enable-dydx"),
        env_toggle("HL_CROSS_DEX_ENABLE_ASTER", True, "--enable-aster", "--no-enable-aster"),
        env_toggle("HL_CROSS_DEX_ENABLE_VARIATIONAL", True, "--enable-variational", "--no-enable-variational"),
        env_toggle("HL_CROSS_DEX_ENABLE_GRVT", True, "--enable-grvt", "--no-enable-grvt"),
        telegram(),
    ),
)


HIP3_PAPER = JobDef(
    name="hip3_paper",
    description="HIP-3 Cross-Builder Split-Margin L2 Paper Tracker (30m :24,:54)",
    cron="24,54 * * * *",
    timeout_s=240,
    readonly=True,
    bootstrap=True,
    gate="always",
    ledger_lock_name="hip3_paper",
    script="scripts/analytics/run_hl_hip3_paper_tick.py",
    args=(
        "--state-dir",
        paper("hl_hip3_paper"),
        "--frontier-summary",
        paper("hl_frontier_history/latest_summary.json"),
        "--max-slots",
        env_value("HL_HIP3_MAX_SLOTS", "6"),
        "--slot-notional-usd",
        env_value("HL_HIP3_SLOT_NOTIONAL_USD", "7500"),
        "--allowed-dexes",
        env_value("HL_HIP3_ALLOWED_DEXES", "xyz,io,para,flx,km,vntl,hyna,mkts"),
        "--oracle-div-allowlist",
        env_value("HL_HIP3_ORACLE_DIV_ALLOWLIST", ""),
        "--default-expected-half-life-hours",
        env_value("HL_HIP3_DEFAULT_HALF_LIFE_HOURS", "36.0"),
        "--min-clean-streak",
        env_value("HL_HIP3_MIN_CLEAN_STREAK", "2"),
        "--min-streak-spacing-hours",
        env_value("HL_HIP3_MIN_STREAK_SPACING_HOURS", "0.85"),
        "--min-exec-basis-bps",
        env_value("HL_HIP3_MIN_EXEC_BASIS_BPS", "-5.0"),
        "--min-leg-oi-usd",
        env_value("HL_HIP3_MIN_LEG_OI_USD", "150000"),
        "--max-leg-oi-share",
        env_value("HL_HIP3_MAX_LEG_OI_SHARE", "0.025"),
        "--child-clip-usd",
        env_value("HL_HIP3_CHILD_CLIP_USD", "2000"),
        "--alo-adverse-selection-half-spread-mult",
        env_value("HL_HIP3_ALO_ADVERSE_HALF_SPREAD_MULT", "0.5"),
        "--margin-buffer-share",
        env_value("HL_HIP3_MARGIN_BUFFER_SHARE", "0.0075"),
        "--payback-funding-only",
        # Risk exit: legacy strict parsing.
        env_toggle(
            "HL_HIP3_UNDERWATER_ROE_EXIT", True, "--underwater-roe-exit", "--no-underwater-roe-exit", strict=True
        ),
        env_toggle("HL_HIP3_CONCAVE_CHILD_SLICING", True, "--concave-child-slicing", "--cap-to-child-clip"),
        env_toggle(
            "HL_HIP3_ALLOW_US_OVERNIGHT",
            True,
            "--allow-liquid-us-overnight-entries",
            "--no-allow-liquid-us-overnight-entries",
        ),
        env_toggle("HL_HIP3_ENABLE_LIGHTER_RWA", True, "--lighter-rwa", "--no-lighter-rwa"),
        env_toggle("HL_HIP3_ENABLE_VARIATIONAL_RWA", True, "--variational-rwa", "--no-variational-rwa"),
        env_toggle("HL_HIP3_ALLOW_WEEKEND_EXTREME_CARRY", True, "--allow-weekend-extreme-carry-entries"),
        telegram(),
    ),
)


SPOT_PERP_PAPER = JobDef(
    name="spot_perp_paper",
    description="HyperCore Native Spot+Perp Funding Arb Paper Tick (30m :27,:57)",
    cron="27,57 * * * *",
    timeout_s=240,
    readonly=True,
    bootstrap=True,
    gate="always",
    ledger_lock_name="spot_perp_paper",
    script="scripts/analytics/run_hl_spot_perp_paper_tick.py",
    args=(
        "--state-dir",
        paper("hl_spot_perp_paper"),
        "--min-streak-spacing-hours",
        env_value("HL_SPOT_PERP_MIN_STREAK_SPACING_HOURS", "0.85"),
        "--min-payback-hold-mult",
        env_value("HL_SPOT_PERP_MIN_PAYBACK_HOLD_MULT", "2.5"),
        "--hurdle-amortization-days",
        env_value("HL_SPOT_PERP_HURDLE_AMORT_DAYS", "30.0"),
        "--locked-roe-buffer-apr-pct",
        env_value("HL_SPOT_PERP_LOCKED_ROE_BUFFER_APR", "0.75"),
        "--max-payback-hours",
        env_value("HL_SPOT_PERP_MAX_PAYBACK_HOURS", "360.0"),
        "--default-ueth-collateral-apr-pct",
        env_value("HL_SPOT_PERP_UETH_COLLAT_APR", "0.0"),
        "--default-ubtc-collateral-apr-pct",
        env_value("HL_SPOT_PERP_UBTC_COLLAT_APR", "0.0"),
        "--min-hold-hours-before-passive-uw-exit",
        env_value("HL_SPOT_PERP_MIN_HOLD_PASSIVE_UW_H", "72.0"),
        "--enforce-alo-maker-fee-floor",
        env_optional("--hlp-reserve-share", "HL_SPOT_PERP_HLP_RESERVE_SHARE"),
        env_optional("--max-hlp-reserve-share", "HL_SPOT_PERP_MAX_HLP_RESERVE_SHARE"),
        env_optional("--idle-sweep-max-hlp-share", "HL_SPOT_PERP_IDLE_SWEEP_MAX_HLP_SHARE"),
        env_toggle("HL_SPOT_PERP_PORTFOLIO_MARGIN", True, "--enable-portfolio-margin"),
        flag_if(
            lambda: spot_perp_allow_baseline_carry(default=True),
            "--allow-baseline-floor-carry",
            "--no-allow-baseline-floor-carry",
        ),
        telegram(),
    ),
)


CARRY_RISK_MONITOR = JobDef(
    name="carry_risk_monitor",
    description="Fast 30m Carry Sleeves --exit-only Risk Monitor (:12, :42)",
    cron="12,42 * * * *",
    timeout_s=300,
    readonly=True,
    bootstrap=False,
    gate="always",
    plane="execution",
    script="scripts/analytics/run_hl_carry_risk_monitor.py",
    args=(
        "--data-root",
        paper_root,
        "--skip-counterfactuals",
    ),
)


BOROS_PAPER = JobDef(
    name="boros_paper",
    description="Pendle Boros Long/Short YU Fixed-vs-Floating Paper Sleeve (hourly :23)",
    cron="23 * * * *",
    timeout_s=120,
    readonly=True,
    bootstrap=True,
    gate="always",
    script="scripts/analytics/run_hl_boros_paper_tick.py",
    args=(
        "--state-dir",
        paper("hl_boros_paper"),
        "--snapshot-path",
        paper("hl_boros/snapshot.json"),
        param_flags(
            ("--max-slots", "HL_BOROS_MAX_SLOTS"),
            ("--max-hl-slots", "HL_BOROS_MAX_HL_SLOTS"),
            ("--max-cex-slots", "HL_BOROS_MAX_CEX_SLOTS"),
            ("--slot-notional-usd", "HL_BOROS_SLOT_NOTIONAL_USD"),
            ("--hype-max-slot-notional-usd", "HL_BOROS_HYPE_MAX_SLOT_USD"),
            ("--min-days-to-maturity", "HL_BOROS_MIN_DAYS_TO_MATURITY"),
            ("--max-days-to-maturity", "HL_BOROS_MAX_DAYS_TO_MATURITY"),
            ("--min-payback-hold-mult", "HL_BOROS_MIN_PAYBACK_HOLD_MULT"),
            ("--min-entry-edge-apr-pct", "HL_BOROS_MIN_ENTRY_EDGE_APR_PCT"),
            ("--cex-min-entry-edge-apr-pct", "HL_BOROS_CEX_MIN_ENTRY_EDGE_APR_PCT"),
            ("--min-spread-apr-pct", "HL_BOROS_MIN_SPREAD_APR_PCT"),
            ("--max-payback-ttm-share", "HL_BOROS_MAX_PAYBACK_TTM_SHARE"),
        ),
        "--hold-to-maturity",
        "--no-roll-down-exit",
        "--no-underwater-legacy-exit",
        env_toggle("HL_BOROS_ALLOW_SPREAD_MARKETS", False, "--allow-spread-markets", "--no-allow-spread-markets"),
        "--block-cex-long-yu",
        "--prefer-ewma-14d",
        "--use-market-cost-model",
        "--enable-settle-fee-accrual",
        "--use-maker-entry-order",
        "--underwater-require-nonpositive-edge",
        "--use-market-margin-ratio",
        param_flags(("--child-clip-usd", "HL_BOROS_CHILD_CLIP_USD")),
        "--limit-exit",
    ),
)


CEX_DEX_BASIS_PAPER = JobDef(
    name="cex_dex_basis_paper",
    description="Hourly cross-venue CEX vs Hyperliquid basis dislocation mean-reversion sleeve (:36)",
    cron="36 * * * *",
    timeout_s=180,
    readonly=True,
    bootstrap=False,
    gate="always",
    script="scripts/analytics/run_hl_cex_dex_basis_paper_tick.py",
    args=(
        "--state-dir",
        paper("hl_cex_dex_basis_paper"),
    ),
)


CEX_DEX_CANARY_DRY = JobDef(
    name="cex_dex_canary_dry",
    description="Dry-run canary of cex_dex_paper on Hyperliquid + Bybit: journals orders, sends none (30m :21,:51)",
    cron="21,51 * * * *",
    timeout_s=240,
    readonly=True,
    bootstrap=False,
    gate="cex_dex_canary_dry",
    script="scripts/analytics/run_hl_cex_dex_canary_dry_tick.py",
    args=(
        "--data-root",
        paper_root,
    ),
)


_CARRY_SLEEVES: dict[str, JobDef] = {
    job.name: job for job in (SPOT_PERP_PAPER, CROSS_DEX_PAPER, HIP3_PAPER, CEX_DEX_PAPER)
}


def build_carry_sleeve_cmd(
    sleeve_name: str,
    root: Path,
    paper_dir: Path,
    *,
    telegram: bool = False,
    exit_only: bool = False,
    python_exe: str | None = None,
) -> list[str]:
    """Build the canonical CLI argv for one of the 4 paper carry sleeves.

    Shared single source of truth between the job table and
    ``scripts/analytics/run_hl_carry_risk_monitor.py`` so ``--exit-only`` risk
    passes always receive the exact same venue/policy/risk flags as full ticks.
    """
    job = _CARRY_SLEEVES.get(sleeve_name)
    if job is None:
        raise ValueError(f"Unknown carry sleeve {sleeve_name!r}; expected one of {CARRY_SLEEVE_NAMES}")
    ctx = CommandContext(
        python=python_exe or sys.executable,
        root=root,
        data_dir=paper_dir.parent,
        paper_override=paper_dir,
        telegram=telegram,
    )
    return [*job.argv(ctx), *(["--exit-only"] if exit_only else [])]
