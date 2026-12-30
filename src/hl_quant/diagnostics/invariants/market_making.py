"""Calibration and ML signals of the market maker (INV-09, INV-10)."""

from __future__ import annotations

from typing import Any

from hl_quant.diagnostics.invariants.context import InvariantContext
from hl_quant.diagnostics.invariants.result import make_invariant


def check_inv09(ctx: InvariantContext) -> dict[str, Any]:
    """All active mm_paper_queue coins have calibration_age_min < 300"""
    feat_health, mm_idle, has_mm_sums = ctx.mm.feature_health, ctx.mm.idle, ctx.mm.has_coins
    uncal_active = feat_health["uncalibrated_active"]
    cal_halted = feat_health["calibrated_but_halted"]
    paused_coins = feat_health.get("paused_coins") or []
    fresh_ok_cal = feat_health.get("fresh_ok_calibrated") or []
    fresh_toxic_cal = feat_health.get("fresh_toxic_calibrated") or []
    fresh_nontoxic_fail = feat_health.get("fresh_nontoxic_failed_calibrated") or []
    fresh_toxic_set = set(fresh_toxic_cal)
    safe_toxicity_pause = bool(
        has_mm_sums
        and not uncal_active
        and float(feat_health["calibrated_active_coverage_pct"]) == 0.0
        and not cal_halted
        and len(paused_coins) > 0
        and all(c in fresh_toxic_set for c in paused_coins)
        and len(fresh_ok_cal) == 0
        and len(fresh_nontoxic_fail) == 0
    )
    cal_starved = bool(
        has_mm_sums
        and not mm_idle
        and float(feat_health["calibrated_active_coverage_pct"]) == 0.0
        and not cal_halted
        and not safe_toxicity_pause
    )
    inv09_fail = bool(uncal_active) or cal_starved
    return make_invariant(
        "INV-09",
        code="MM_UNIVERSE_CALIBRATION_DESYNC",
        status="FAIL" if inv09_fail else "PASS",
        severity="warning" if inv09_fail else "ok",
        component="mm_session",
        formula="All active mm_paper_queue coins have calibration_age_min < 300",
        message=(
            "0 active MM symbols: all universe symbols are paused without fresh calibration (0% calibrated active coverage)"
            if (cal_starved and not uncal_active)
            else (
                f"{len(uncal_active)} active symbol(s) have calibration_age_min=null or >=300m; "
                f"{len(cal_halted)} calibrated symbol(s) are halted"
                if inv09_fail
                else (
                    f"Safe pause: fresh calibration (<300m) rejected all {len(paused_coins)} paused market(s) due to toxicity guards"
                    if safe_toxicity_pause
                    else "MM idle: no market passes the quality gates"
                    if mm_idle
                    else f"No active MM symbols: {len(cal_halted)} paused with fresh calibration (<300m)"
                    if paused_coins and len(paused_coins) == int(feat_health["selected_coins_count"])
                    else (
                        "All active MM symbols have fresh calibration (<300m)"
                        if has_mm_sums
                        else "MM session not active"
                    )
                )
            )
        ),
        metric_value=feat_health["calibrated_active_coverage_pct"],
        threshold=100.0,
        evidence={
            "calibrated_active_coverage_pct": feat_health["calibrated_active_coverage_pct"],
            "uncalibrated_active": uncal_active,
            "calibrated_but_halted": cal_halted,
            "stale_calibrated_halted": feat_health.get("stale_calibrated_halted") or [],
            "paused_coins": paused_coins,
            "fresh_toxic_calibrated": fresh_toxic_cal,
            "safe_toxicity_pause": safe_toxicity_pause,
        },
        extra={
            "uncalibrated_active": uncal_active,
            "calibrated_but_halted": cal_halted,
        },
    )


def check_inv10(ctx: InvariantContext) -> dict[str, Any]:
    """Enabled ML modules (T-KAN) have nonzero_signals_24h > 0"""
    feat_health, mm_idle, has_mm_coins = ctx.mm.feature_health, ctx.mm.idle, ctx.mm.has_coins
    tkan_nz = int(feat_health["tkan_nonzero_coins_count"])
    inv10_fail = has_mm_coins and tkan_nz == 0 and not mm_idle
    return make_invariant(
        "INV-10",
        code="ML_ALPHA_DORMANT",
        status="FAIL" if inv10_fail else "PASS",
        severity="warning" if inv10_fail else "ok",
        component="mm_session",
        formula="Enabled ML modules (T-KAN) have nonzero_signals_24h > 0",
        message=(
            f"T-KAN tilt & IC are zero across all {feat_health['selected_coins_count']} MM coin(s) of the current selection ({feat_health['tkan_status']})"
            if inv10_fail
            else "MM idle: no market passes the quality gates"
            if mm_idle and tkan_nz == 0
            else f"T-KAN active on {tkan_nz} coin(s)"
            if has_mm_coins
            else "MM session not active"
        ),
        metric_value=tkan_nz,
        threshold=1,
        evidence={"tkan_status": feat_health["tkan_status"], "tkan_nonzero_coins_count": tkan_nz},
    )
