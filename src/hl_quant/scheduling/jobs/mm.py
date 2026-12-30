"""Market-making paper queue, its calibration and the HIP-3 TradFi maker (the live Testnet MM is in ``testnet``)."""

from __future__ import annotations

from collections.abc import Mapping

from hl_quant.scheduling.argv import (
    env_optional,
    env_toggle,
    paper,
    paper_root,
    param_flags,
    param_nonblank,
    resolve_param,
)
from hl_quant.scheduling.jobs.definition import JobDef


def _whole_seconds(raw: str) -> int | None:
    try:
        return int(float(raw))
    except ValueError:
        return None


def _mm_calibration_timeout_s(param_defaults: Mapping[str, str]) -> float:
    """The calibration duration also sizes the job timeout.

    An unparsable env value falls back to the YAML default (originally a hard-coded 300).
    """
    name = "HL_MM_CALIBRATION_SEC"
    raw_values = (resolve_param(param_defaults, name).strip(), param_defaults[name])
    cal_sec = next((sec for sec in map(_whole_seconds, raw_values) if sec is not None), 300)
    return max(480, cal_sec + 180)


MM_PAPER_QUEUE = JobDef(
    name="mm_paper_queue",
    description="Passive Avellaneda-Stoikov MM L2 Paper Queue Tick (15m :11)",
    cron="11-59/15 * * * *",
    timeout_s=180,
    readonly=True,
    bootstrap=True,
    gate="always",
    plane="execution",
    script="scripts/analytics/run_hl_mm_paper_tick.py",
    args=(
        "--data-root",
        paper_root,
        param_flags(
            ("--min-book-spread-bps", "HL_MM_MIN_BOOK_SPREAD_BPS"),
            ("--asset-vol-warn-sigma-1s-bps", "HL_MM_ASSET_VOL_WARN_SIGMA_1S_BPS"),
            ("--asset-vol-halt-sigma-1s-bps", "HL_MM_ASSET_VOL_HALT_SIGMA_1S_BPS"),
            ("--asia-toxicity-mult", "HL_MM_ASIA_TOXICITY_MULT"),
            ("--us-open-toxicity-mult", "HL_MM_US_OPEN_TOXICITY_MULT"),
            ("--gamma", "HL_MM_GAMMA"),
            ("--fast-scratch-age-sec", "HL_MM_FAST_SCRATCH_AGE_SEC"),
            ("--max-quote-age-sec", "HL_MM_MAX_QUOTE_AGE_SEC"),
        ),
        env_optional("--coins", "HL_MM_COINS"),
        env_toggle("HL_MM_HIP3_GROWTH_MODE", True, "--hip3-growth-mode", "--no-hip3-growth-mode"),
        env_toggle("HL_MM_V31_HIP3_GROWTH", True, "--mm-v31-hip3-growth", "--no-mm-v31-hip3-growth"),
        env_toggle(
            "HL_MM_PAUSE_US_OPEN_EQUITIES",
            True,
            "--pause-on-us-open-equities",
            "--no-pause-on-us-open-equities",
            strict=True,
        ),
        env_toggle("HL_MM_PAUSE_WEEKEND_EQUITIES", False, "--pause-on-weekend-equities"),
        env_toggle(
            "HL_MM_REQUIRE_BOOK_HALF_GE_CAL",
            False,
            "--require-book-half-spread-ge-calibrated",
            "--no-require-book-half-spread-ge-calibrated",
        ),
    ),
)


MM_CALIBRATION = JobDef(
    name="mm_calibration",
    description="Avellaneda-Stoikov Empirical Kappa WS Calibration (2h :18)",
    cron="18 */2 * * *",
    timeout_s=_mm_calibration_timeout_s,
    readonly=True,
    bootstrap=True,
    gate="always",
    script="scripts/analytics/run_hl_mm_calibration.py",
    args=(
        param_nonblank("--coins", "HL_MM_CALIBRATION_COINS"),
        param_flags(
            ("--duration-sec", "HL_MM_CALIBRATION_SEC"),
            ("--horizon-sec", "HL_MM_CALIBRATION_HORIZON_SEC"),
            ("--adverse-horizon-sec", "HL_MM_CALIBRATION_ADVERSE_HORIZON_SEC"),
        ),
        "--ws-network",
        "mainnet",
        param_flags(("--min-book-spread-bps", "HL_MM_MIN_BOOK_SPREAD_BPS")),
        "--capture-dir",
        paper("hl_mm_calibration"),
        env_toggle("HL_MM_HIP3_GROWTH_MODE", True, "--hip3-growth-mode", "--no-hip3-growth-mode"),
        env_toggle(
            "HL_MM_CALIBRATION_SYNC_PAPER_UNIVERSE", True, "--sync-paper-universe", "--no-sync-paper-universe"
        ),
    ),
)


HIP3_TRADFI_MM_PAPER = JobDef(
    name="hip3_tradfi_mm_paper",
    description="Hourly HIP-3 TradFi equity perps maker-only MM paper sleeve (AdverseGuard model, :28)",
    cron="28 * * * *",
    timeout_s=300,
    readonly=True,
    bootstrap=False,
    gate="always",
    script="scripts/analytics/run_hl_hip3_tradfi_mm_paper_tick.py",
    args=(
        "--state-dir",
        paper("hl_hip3_tradfi_mm_paper"),
    ),
)
