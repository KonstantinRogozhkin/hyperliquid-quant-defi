"""Cross-sectional HyperCore books, the promoted alpha pool and the opt-in meta-combiner that replaces them."""

from __future__ import annotations

from pathlib import Path
import sys

from hl_quant.common.env import env_raw, xs_meta_include_promoted_pool, xsec_use_rl_ensemble
from hl_quant.scheduling.argv import (
    CommandContext,
    env_optional,
    env_toggle,
    flag_if,
    paper,
    paper_root,
    param_flags,
    render,
)
from hl_quant.scheduling.jobs.definition import JobDef

_REALISTIC_ALO_FILL = env_toggle("HL_XS_REALISTIC_ALO_FILL", True, "--realistic-alo-fill", "--no-realistic-alo-fill")


def _xsec_liquidity_gate(_ctx: CommandContext) -> list[str]:
    """The liquidity-gate defaults depend on ``HL_XSEC_USE_RL_ENSEMBLE``, so they stay in code."""
    use_rl = xsec_use_rl_ensemble()
    return [
        "--min-oi-usd",
        env_raw("HL_XSEC_ALPHA_MIN_OI_USD", "5000000" if use_rl else "10000000"),
        "--min-day-vol-usd",
        env_raw("HL_XSEC_ALPHA_MIN_VOL_USD", "5000000" if use_rl else "10000000"),
        "--max-impact-spread-bps",
        env_raw("HL_XSEC_ALPHA_MAX_IMPACT_BPS", "15.0" if use_rl else "12.0"),
    ]


XSEC_ALPHA_PAPER = JobDef(
    name="xsec_alpha_paper",
    description="Ultra-Liquid HyperCore 24h BTC-Residual Reversal + Dislocation Paper Sleeve (hourly :34, 6h rebal)",
    cron="34 * * * *",
    timeout_s=180,
    readonly=True,
    bootstrap=True,
    gate="always",
    ledger_lock_name="xsec_alpha_paper",
    script="scripts/analytics/run_hl_xsec_alpha_paper_tick.py",
    args=(
        "--state-dir",
        paper("hl_xsec_alpha_paper"),
        "--report-path",
        paper("hl_xsec_alpha_paper/report.md"),
        param_flags(
            ("--target-gross-leverage", "HL_XSEC_ALPHA_GROSS_LEV"),
            ("--per-leg-margin-leverage", "HL_XSEC_ALPHA_MARGIN_LEV"),
        ),
        _xsec_liquidity_gate,
        param_flags(
            ("--rebalance-interval-hours", "HL_XSEC_ALPHA_REBAL_HOURS"),
            ("--funding-shock-weight", "HL_XSEC_ALPHA_FSHOCK_WEIGHT"),
            ("--premium-disloc-weight", "HL_XSEC_ALPHA_PDISLOC_WEIGHT"),
            ("--margin-buffer-share", "HL_XSEC_ALPHA_MARGIN_BUFFER_SHARE"),
        ),
        "--maker-alo",
        flag_if(xsec_use_rl_ensemble, "--rl-ensemble"),
    ),
)


XS_FUNDING_SHOCK_PAPER = JobDef(
    name="xs_funding_shock_paper",
    description="HyperCore LIQ30 Cross-Sectional Funding-Shock Dispersion Paper Sleeve (hourly :03, zero-phase EMA)",
    cron="3 * * * *",
    timeout_s=180,
    readonly=True,
    bootstrap=True,
    gate="always",
    ledger_lock_name="xs_funding_shock_paper",
    script="scripts/analytics/run_hl_xs_funding_shock_paper_tick.py",
    args=(
        "--state-dir",
        paper("hl_xs_funding_shock_paper"),
        "--report-path",
        paper("hl_xs_funding_shock_paper/report.md"),
        param_flags(
            ("--target-gross-leverage", "HL_XS_FSHOCK_GROSS_LEV"),
            ("--per-leg-margin-leverage", "HL_XS_FSHOCK_MARGIN_LEV"),
            ("--min-oi-usd", "HL_XS_FSHOCK_MIN_OI_USD"),
            ("--min-day-vol-usd", "HL_XS_FSHOCK_MIN_VOL_USD"),
            ("--max-impact-spread-bps", "HL_XS_FSHOCK_MAX_IMPACT_BPS"),
            ("--rebalance-interval-hours", "HL_XS_FSHOCK_REBAL_HOURS"),
            ("--weight-ema-alpha", "HL_XS_FSHOCK_EMA_ALPHA"),
            ("--rebalance-deadband-frac", "HL_XS_FSHOCK_DEADBAND_FRAC"),
            ("--margin-buffer-share", "HL_XS_MARGIN_BUFFER_SHARE"),
        ),
        "--maker-alo",
    ),
)


XS_SESSION_VOL_PAPER = JobDef(
    name="xs_session_vol_paper",
    description="HyperCore LIQ30 US-Session Momentum + Vol-Surge Dispersion Paper Sleeve (hourly :11, EMA 0.04, DVOL guard)",
    cron="11 * * * *",
    timeout_s=180,
    readonly=True,
    bootstrap=True,
    gate="always",
    ledger_lock_name="xs_session_vol_paper",
    script="scripts/analytics/run_hl_xs_session_vol_paper_tick.py",
    args=(
        "--state-dir",
        paper("hl_xs_session_vol_paper"),
        "--report-path",
        paper("hl_xs_session_vol_paper/report.md"),
        param_flags(
            ("--target-gross-leverage", "HL_XS_SVOL_GROSS_LEV"),
            ("--per-leg-margin-leverage", "HL_XS_SVOL_MARGIN_LEV"),
            ("--min-oi-usd", "HL_XS_SVOL_MIN_OI_USD"),
            ("--min-day-vol-usd", "HL_XS_SVOL_MIN_VOL_USD"),
            ("--max-impact-spread-bps", "HL_XS_SVOL_MAX_IMPACT_BPS"),
            ("--rebalance-interval-hours", "HL_XS_SVOL_REBAL_HOURS"),
            ("--weight-ema-alpha", "HL_XS_SVOL_EMA_ALPHA"),
            ("--rebalance-deadband-frac", "HL_XS_SVOL_DEADBAND_FRAC"),
            ("--margin-buffer-share", "HL_XS_MARGIN_BUFFER_SHARE"),
        ),
        "--maker-alo",
        "--dvol-spike-guard",
    ),
)


XS_CLV_PRESSURE_PAPER = JobDef(
    name="xs_clv_pressure_paper",
    description="HyperCore LIQ30 14d CLV Bar-Pressure Dispersion Paper Sleeve (hourly :06, EMA 0.03)",
    cron="6 * * * *",
    timeout_s=180,
    readonly=True,
    bootstrap=True,
    gate="always",
    ledger_lock_name="xs_clv_pressure_paper",
    script="scripts/analytics/run_hl_xs_clv_pressure_paper_tick.py",
    args=(
        "--state-dir",
        paper("hl_xs_clv_pressure_paper"),
        "--report-path",
        paper("hl_xs_clv_pressure_paper/report.md"),
        param_flags(
            ("--target-gross-leverage", "HL_XS_CLV_GROSS_LEV"),
            ("--per-leg-margin-leverage", "HL_XS_CLV_MARGIN_LEV"),
            ("--min-oi-usd", "HL_XS_CLV_MIN_OI_USD"),
            ("--min-day-vol-usd", "HL_XS_CLV_MIN_VOL_USD"),
            ("--max-impact-spread-bps", "HL_XS_CLV_MAX_IMPACT_BPS"),
            ("--rebalance-interval-hours", "HL_XS_CLV_REBAL_HOURS"),
            ("--weight-ema-alpha", "HL_XS_CLV_EMA_ALPHA"),
            ("--rebalance-deadband-frac", "HL_XS_CLV_DEADBAND_FRAC"),
            ("--margin-buffer-share", "HL_XS_MARGIN_BUFFER_SHARE"),
        ),
        "--maker-alo",
    ),
)


XS_FUNDING_VR_PAPER = JobDef(
    name="xs_funding_vr_paper",
    description="HyperCore LIQ30 30d Funding-Vol + 14d Variance-Ratio Paper Sleeve (hourly :16, EMA 0.025)",
    cron="16 * * * *",
    timeout_s=180,
    readonly=True,
    bootstrap=True,
    gate="always",
    ledger_lock_name="xs_funding_vr_paper",
    script="scripts/analytics/run_hl_xs_funding_vr_paper_tick.py",
    args=(
        "--state-dir",
        paper("hl_xs_funding_vr_paper"),
        "--report-path",
        paper("hl_xs_funding_vr_paper/report.md"),
        param_flags(
            ("--target-gross-leverage", "HL_XS_FVR_GROSS_LEV"),
            ("--per-leg-margin-leverage", "HL_XS_FVR_MARGIN_LEV"),
            ("--min-oi-usd", "HL_XS_FVR_MIN_OI_USD"),
            ("--min-day-vol-usd", "HL_XS_FVR_MIN_VOL_USD"),
            ("--max-impact-spread-bps", "HL_XS_FVR_MAX_IMPACT_BPS"),
            ("--rebalance-interval-hours", "HL_XS_FVR_REBAL_HOURS"),
            ("--weight-ema-alpha", "HL_XS_FVR_EMA_ALPHA"),
            ("--rebalance-deadband-frac", "HL_XS_FVR_DEADBAND_FRAC"),
            ("--margin-buffer-share", "HL_XS_MARGIN_BUFFER_SHARE"),
        ),
        "--maker-alo",
    ),
)


PROMOTED_ALPHA_POOL_PAPER = JobDef(
    name="promoted_alpha_pool_paper",
    description="Daily-Replenished Promoted Neutral Alpha Pool Paper Sleeve (8-feat sandboxed ensemble, hourly :12)",
    cron="12 * * * *",
    timeout_s=300,
    readonly=True,
    bootstrap=True,
    gate="always",
    ledger_lock_name="promoted_alpha_pool_paper",
    script="scripts/analytics/run_hl_promoted_alpha_pool_tick.py",
    args=(
        "--state-dir",
        paper("hl_promoted_alpha_pool_paper"),
        "--report-out",
        paper("hl_promoted_alpha_pool_paper/report.md"),
        param_flags(
            ("--target-gross-leverage", "HL_PROMOTED_POOL_GROSS_LEV"),
            ("--rebalance-interval-hours", "HL_PROMOTED_POOL_REBAL_HOURS"),
        ),
        env_optional("--registry-dir", "HL_PROMOTED_ALPHAS_DIR"),
    ),
)


XS_META_COMBINER = JobDef(
    name="xs_meta_combiner",
    description="Synchronous 6-sleeve XS Meta-Combiner (shared fetch + internal crossing + FactorStore betas)",
    cron="5 * * * *",
    timeout_s=300.0,
    readonly=True,
    bootstrap=True,
    gate="always",
    script="scripts/analytics/run_hl_xs_meta_combiner_tick.py",
    args=(
        "--data-root",
        paper_root,
        flag_if(xs_meta_include_promoted_pool, "--include-promoted-pool", "--no-include-promoted-pool"),
        _REALISTIC_ALO_FILL,
        # Research: 4h-rebalance and linear-EMA shadows of the funding core against its standalone baseline.
        env_toggle("HL_XS_REBALANCE_SHADOWS", True, "--rebalance-shadows"),
    ),
)


def xs_sleeve_exit_only_cmd(root: Path, data_dir: Path, sleeve: str) -> list[str]:
    """Stops of one combiner book, with the combiner's own fill model so the config epoch stays the same."""
    ctx = CommandContext(python=sys.executable, root=root, data_dir=data_dir)
    script = str(root / "scripts/analytics/run_hl_xs_sleeve_exit_only_tick.py")
    return [ctx.python, script, *render(("--data-root", paper_root, _REALISTIC_ALO_FILL, "--sleeve", sleeve), ctx)]
