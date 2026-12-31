"""Carry books: yield below Tier-0, Boros payback against maturity and churn (INV-04, INV-05, INV-06)."""

from __future__ import annotations

import math
from typing import Any

from hl_quant.common.io import dict_or_empty, read_json_safe
from hl_quant.common.num import round_shown
from hl_quant.diagnostics.churn import evaluate_churn
from hl_quant.diagnostics.health_sla import _DIRECTIONAL_OR_RV_SLEEVES, _f, _opt_f
from hl_quant.diagnostics.invariants.context import InvariantContext
from hl_quant.diagnostics.invariants.result import make_invariant


def check_inv04(ctx: InvariantContext) -> dict[str, Any]:
    """All open carry positions (including Boros): live_locked_roe >= tier0_apr - 0.5%

    Uses the canonical helper shared with Prometheus /metrics so both surfaces stay identical.
    """
    from hl_quant.diagnostics.telemetry.metrics_bundle import iter_open_positions_excess_roe

    data_root, tier0_apr = ctx.data_root, ctx.tier0_apr
    ov = ctx.carry_books.overview
    neg_roe_positions: list[dict[str, Any]] = [
        item
        for item in iter_open_positions_excess_roe(
            data_root,
            overview=ov,
            tier0_apr_pct=tier0_apr,
        )
        if item["excess_roe_vs_tier0_pct"] < -0.5
    ]
    inv04_fail = bool(neg_roe_positions)
    worst_inv04 = min(neg_roe_positions, key=lambda x: x["excess_roe_vs_tier0_pct"]) if neg_roe_positions else None
    inv04_comp = worst_inv04["strategy_id"] if worst_inv04 else "carry"
    # A rate gap estimates gross opportunity cost at today's rates, not realized PnL.
    # Weight over ALL breaches before limiting the display to ten examples.
    locked = math.fsum(x["total_locked_capital_usd"] for x in neg_roe_positions)
    annual = math.fsum(x["total_locked_capital_usd"] * x["gross_roe_on_locked_pct"] for x in neg_roe_positions)
    daily_gap = (locked * tier0_apr - annual) / 36_500
    for item in neg_roe_positions:
        item["estimated_tier0_gap_usd_per_day"] = round(
            item["total_locked_capital_usd"] * (tier0_apr - item["gross_roe_on_locked_pct"]) / 36_500, 6
        )
    neg_roe_positions.sort(key=lambda item: -item["estimated_tier0_gap_usd_per_day"])
    inv04_pairs = ", ".join(x["pair"] for x in neg_roe_positions[:4])
    evidence04: dict[str, Any] = {"positions": neg_roe_positions[:10]}
    roe_text = "locked capital unavailable"
    if locked > 0:
        weighted = annual / locked
        roe_text = f"{round_shown(weighted, 2):.2f}% capital-weighted gross ROE vs {tier0_apr:.2f}% Tier-0 (estimated gap ${daily_gap:.2f}/day)"
        evidence04.update(
            position_count=len(neg_roe_positions),
            total_locked_capital_usd=round(locked, 2),
            weighted_gross_roe_pct=round_shown(weighted, 4),
            estimated_tier0_gap_usd_per_day=round(daily_gap, 6),
        )
    return make_invariant(
        "INV-04",
        code="NEGATIVE_EXCESS_ROE_OPEN_POS",
        status="FAIL" if inv04_fail else "PASS",
        severity="warning" if inv04_fail else "ok",
        component=inv04_comp,
        formula="live_locked_roe_pct >= tier0_apr - 0.5%",
        message=(
            f"{len(neg_roe_positions)} open position(s) below threshold ({inv04_pairs}), {roe_text}"
            if inv04_fail
            else f"All open carry positions earn within 0.5% of or above Tier-0 ({tier0_apr:.2f}%)"
        ),
        metric_value=worst_inv04["excess_roe_vs_tier0_pct"] if worst_inv04 else 0.0,
        threshold=-0.5,
        evidence=evidence04,
    )


def check_inv05(ctx: InvariantContext) -> dict[str, Any]:
    """Expiry positions (Boros): min_payback_h <= 0.6 * ttm_h"""
    data_root, ov = ctx.data_root, ctx.carry_books.overview
    norm_window, cutoff_ms = ctx.window, ctx.cutoff_ms
    closed_by_strat = ctx.closed_by_strat
    boros_ttm_breaches: list[dict[str, Any]] = []
    boros_legacy_breaches_excluded = 0
    boros_st = (
        ov["boros_paper"]
        if isinstance(ov.get("boros_paper"), dict)
        else (read_json_safe(data_root / "hl_boros_paper" / "state.json") or {})
    )
    for mid, pos in (boros_st.get("positions") or {}).items() if isinstance(boros_st.get("positions"), dict) else ():
        if not isinstance(pos, dict):
            continue
        pos_opened_ms = int(_f(pos.get("opened_ms"), 0))
        is_pre_deploy_open = (
            norm_window == "since_deploy" and cutoff_ms > 0 and pos_opened_ms > 0 and pos_opened_ms < cutoff_ms
        )
        ttm_h = _opt_f(pos.get("hours_to_maturity_at_entry"))
        if ttm_h is None and _opt_f(pos.get("entry_days_to_maturity")) is not None:
            ttm_h = _f(pos.get("entry_days_to_maturity")) * 24.0
        if ttm_h is None:
            ttm_h = _opt_f(pos.get("hours_to_maturity"))
        if ttm_h is None and _opt_f(pos.get("days_to_maturity")) is not None:
            ttm_h = _f(pos.get("days_to_maturity")) * 24.0
        pb_h = _opt_f(pos.get("min_payback_hours_at_entry"))
        if pb_h is None and _opt_f(pos.get("breakeven_days")) is not None:
            pb_h = _f(pos.get("breakeven_days")) * 24.0
        if ttm_h is not None and ttm_h > 0.0 and pb_h is not None and pb_h > 0.6 * ttm_h:
            if is_pre_deploy_open:
                boros_legacy_breaches_excluded += 1
                continue
            boros_ttm_breaches.append(
                {
                    "symbol": str(pos.get("symbol") or mid),
                    "status": "open",
                    "min_payback_h": round(pb_h, 1),
                    "ttm_h": round(ttm_h, 1),
                    "ratio": round(pb_h / ttm_h, 2),
                }
            )
    for t in closed_by_strat.get("boros_paper", []):
        eda = dict_or_empty(t.get("entry_decision_audit"))
        ed = dict_or_empty(t.get("exit_diagnostics"))
        ttm_h = _opt_f(eda.get("hours_to_maturity_at_entry"))
        if ttm_h is None and _opt_f(t.get("days_to_maturity")) is not None:
            ttm_h = _f(t.get("days_to_maturity")) * 24.0
        pb_h = _opt_f(ed.get("min_payback_hours_at_entry"))
        if (eda.get("payback_exceeds_maturity") is True) or (
            ttm_h is not None and ttm_h > 0.0 and pb_h is not None and pb_h > 0.6 * ttm_h
        ):
            boros_ttm_breaches.append(
                {
                    "symbol": str(t.get("pair") or ""),
                    "status": "closed",
                    "min_payback_h": round(pb_h, 1) if pb_h is not None else None,
                    "ttm_h": round(ttm_h, 1) if ttm_h is not None else None,
                    "ratio": round(pb_h / ttm_h, 2) if (pb_h is not None and ttm_h and ttm_h > 0) else None,
                }
            )
    inv05_fail = bool(boros_ttm_breaches)
    worst_b = max(boros_ttm_breaches, key=lambda x: _f(x.get("ratio"), 99.0)) if boros_ttm_breaches else None
    return make_invariant(
        "INV-05",
        code="BOROS_PAYBACK_EXCEEDS_MATURITY",
        status="FAIL" if inv05_fail else "PASS",
        severity="critical" if inv05_fail else "ok",
        component="boros_paper",
        formula="min_payback_h <= 0.6 * ttm_h",
        message=(
            f"{len(boros_ttm_breaches)} Boros position(s) exceed 60% TTM payback cap "
            f"(e.g. {worst_b['symbol']}: payback={worst_b['min_payback_h']}h vs TTM={worst_b['ttm_h']}h)"
            if (inv05_fail and worst_b)
            else "All Boros expiry positions satisfy min_payback_h <= 0.6 * ttm_h"
        ),
        metric_value=worst_b["ratio"] if worst_b else 0.0,
        threshold=0.6,
        evidence={"breaches": boros_ttm_breaches[:8], "legacy_open_breaches_excluded": boros_legacy_breaches_excluded},
    )


def check_inv06(ctx: InvariantContext) -> dict[str, Any]:
    """Premature exits and cost burn over the closed trades of one window (``diagnostics.churn``)."""
    return make_invariant(
        "INV-06",
        **evaluate_churn(
            ctx.window,
            ctx.closed_by_strat,
            ctx.closed_by_strat_itd,
            _DIRECTIONAL_OR_RV_SLEEVES,
            carry_starts=ctx.carry_books.starts,
        ),
    )
