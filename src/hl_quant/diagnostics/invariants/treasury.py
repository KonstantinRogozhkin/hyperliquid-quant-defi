"""Idle cash of the sleeves (INV-11)."""

from __future__ import annotations

from typing import Any

from hl_quant.common.io import read_json_safe
from hl_quant.diagnostics.health_sla import _ALL_PAPER_SLEEVE_FOLDERS, _f
from hl_quant.diagnostics.invariants.context import InvariantContext
from hl_quant.diagnostics.invariants.result import make_invariant


def check_inv11(ctx: InvariantContext) -> dict[str, Any]:
    """Active sleeves unswept 0%-yield cash share < 20%"""
    from hl_quant.analytics.lookthrough import extract_sleeve_cash_and_sweep

    data_root, ov, tier0_apr = ctx.data_root, ctx.carry_books.overview, ctx.tier0_apr
    tot_sleeve_eq = 0.0
    tot_unswept_usd = 0.0
    protected_cash_usd = 0.0
    unswept_sleeves: list[dict[str, Any]] = []
    for sid, folder in _ALL_PAPER_SLEEVE_FOLDERS:
        st = ov[sid] if isinstance(ov.get(sid), dict) else (read_json_safe(data_root / folder / "state.json") or {})
        eq_s = max(0.0, _f(st.get("equity_usd")))
        if eq_s <= 0.0:
            continue
        locked = max(0.0, _f(st.get("margin_locked_usd"), _f(st.get("collateral_used_usd"))))
        if locked <= 0.0 and isinstance(st.get("positions"), dict):
            locked = sum(
                max(
                    0.0,
                    _f(
                        p.get("margin_locked_usd"),
                        _f(
                            p.get("collateral_posted_usd"),
                            _f(p.get("spot_notional_usd")) + _f(p.get("perp_margin_usd")),
                        ),
                    ),
                )
                for p in st["positions"].values()
                if isinstance(p, dict)
            )
        if locked <= 0.0 and isinstance(st.get("positions"), dict):
            # Positions that report only notional (e.g. listing_short_paper) count their notional as
            # deployed capital, matching the leaderboard's cash split in hl_analytics_risk.
            locked = sum(
                max(0.0, _f(p.get("notional_usd") or p.get("leg_notional_usd") or p.get("perp_notional_usd")))
                for p in st["positions"].values()
                if isinstance(p, dict)
            )
        ci = extract_sleeve_cash_and_sweep(st, eq=eq_s, locked=locked, tier0_apr=tier0_apr)
        residual = float(ci["uninvested_cash_usd"])
        protected = min(residual, max(0.0, _f(st.get("margin_buffer_usd"))))
        protected_cash_usd += protected
        unswept = residual - protected
        unswept_pct = unswept / eq_s * 100.0
        tot_sleeve_eq += eq_s
        tot_unswept_usd += unswept
        if unswept_pct >= 20.0:
            unswept_sleeves.append(
                {
                    "strategy_id": sid,
                    "uninvested_cash_usd": unswept,
                    "uninvested_cash_pct": round(unswept_pct, 4),
                    "foregone_daily_usd": round(unswept * tier0_apr / 36_500, 4),
                }
            )
    agg_unswept_pct = round((tot_unswept_usd / tot_sleeve_eq) * 100.0, 2) if tot_sleeve_eq > 0.0 else 0.0
    foregone_day = round(tot_unswept_usd * (tier0_apr / 100.0) / 365.0, 2)
    inv11_warn = tot_sleeve_eq > 0.0 and (agg_unswept_pct >= 20.0 or bool(unswept_sleeves))
    return make_invariant(
        "INV-11",
        code="IDLE_CASH_UNSWEPT_HIGH",
        status="WARN" if inv11_warn else "PASS",
        severity="warning" if inv11_warn else "ok",
        component="treasury",
        formula="unswept_cash_0pct_share < 20%",
        message=(
            f"${tot_unswept_usd:,.0f} ({agg_unswept_pct:.1f}%) paper cash sits unswept at 0% (foregone -${foregone_day:.2f}/day vs Tier-0 {tier0_apr:.2f}%)"
            if inv11_warn
            else f"Unswept 0% cash share healthy ({agg_unswept_pct:.1f}% < 20%)"
        ),
        metric_value=agg_unswept_pct,
        threshold=20.0,
        evidence={
            **(
                {
                    "protected_margin_buffer_usd": round(protected_cash_usd, 2),
                    "gross_unswept_cash_usd": round(tot_unswept_usd + protected_cash_usd, 2),
                }
                if protected_cash_usd
                else {}
            ),
            "total_unswept_cash_usd": round(tot_unswept_usd, 2),
            "total_unswept_cash_pct": agg_unswept_pct,
            "foregone_daily_usd": foregone_day,
            "sleeves": unswept_sleeves,
        },
    )
