"""Settle CTA quantities using the accepted portfolio allocation."""

from __future__ import annotations

import math
from dataclasses import dataclass

from hl_quant.common.io import dict_or_empty
from hl_quant.autopilot.cta_tick import CtaValuation
from hl_quant.autopilot.fund_valuation import MarkedPortfolio
from hl_quant.autopilot.overlay_settlement import GrossSettlement
from hl_quant.autopilot.rebalance_decision import RebalanceDecision
from hl_quant.autopilot.tick_inputs import TickContext
from hl_quant.common.num import as_float, as_int


@dataclass(frozen=True, slots=True)
class CtaExposure:
    """Exposure after updating CTA quantities for the capital actually transferred."""

    live_cta_gross_lev: float
    live_cta_net_exp: float


def _settle_cta(
    ctx: TickContext,
    cta: CtaValuation,
    book: MarkedPortfolio,
    decision: RebalanceDecision,
    gross: GrossSettlement,
) -> CtaExposure:
    cfg = ctx.cfg
    cta_state = cta.cta_state
    cta_snap = cta.cta_snap
    # Update live CTA coin quantities & drifted MTM weights when not clamped
    unchanged_cta_set = set(cta_snap.get("unchanged_coins") or [])
    final_cta_usd = max(0.0, as_float(gross.alloc_usd.get("crisis_cta")))
    live_cta_gross_lev = float(cta_snap["gross_leverage"])
    live_cta_net_exp = float(cta_snap["net_exposure"])
    if not book.nav_guard_triggered:
        new_cta_qty: dict[str, float] = {}
        new_cta_weights: dict[str, float] = {}
        for coin, fw in cta_snap["weights"].items():
            px_c = as_float(cta.new_last_closes.get(coin)) or as_float(cta.prev_cta_px.get(coin))
            if abs(float(fw)) <= 1e-12 or px_c <= 0 or final_cta_usd <= 0:
                continue
            if (
                not book.is_initial
                and not decision.should_rebalance
                and coin in unchanged_cta_set
                and coin in cta.eff_prev_cta_qty
            ):
                q_c = cta.eff_prev_cta_qty[coin]
            else:
                q_c = (final_cta_usd * float(fw)) / px_c
            if book.cta_reduce_only and ctx.risk_policy:
                old_qty = cta.eff_prev_cta_qty.get(coin, 0.0)
                if q_c * old_qty <= 0.0:
                    continue
                if abs(q_c) > abs(old_qty):
                    q_c = old_qty
            new_cta_qty[coin] = q_c
            new_cta_weights[coin] = round((q_c * px_c) / final_cta_usd, 6)
        if final_cta_usd > 0 and new_cta_qty:
            live_cta_gross_lev = round(
                sum(
                    abs(q * (as_float(cta.new_last_closes.get(c)) or as_float(cta.prev_cta_px.get(c))))
                    for c, q in new_cta_qty.items()
                )
                / final_cta_usd,
                4,
            )
            live_cta_net_exp = round(
                sum(
                    q * (as_float(cta.new_last_closes.get(c)) or as_float(cta.prev_cta_px.get(c)))
                    for c, q in new_cta_qty.items()
                )
                / final_cta_usd,
                4,
            )
        elif final_cta_usd <= 0.0:
            live_cta_gross_lev = 0.0
            live_cta_net_exp = 0.0
        prev_leg_opened = dict_or_empty(cta_state.get("leg_opened_ms"))
        new_leg_opened: dict[str, int] = {}
        for coin, new_w in new_cta_weights.items():
            if abs(new_w) < 1e-4:
                continue
            old_w = as_float(cta.prev_cta_w.get(coin), 0.0)
            if abs(old_w) < 1e-4 or (old_w * new_w < 0):
                new_leg_opened[coin] = ctx.ts_ms
            elif coin in prev_leg_opened and as_int(prev_leg_opened[coin], 0) > 0:
                new_leg_opened[coin] = as_int(prev_leg_opened[coin], ctx.ts_ms)
            else:
                new_leg_opened[coin] = ctx.ts_ms
        cta_state["positions_qty"] = {c: round(q, 10) for c, q in new_cta_qty.items()}
        cta_state["weights"] = new_cta_weights
        cta_state["leg_opened_ms"] = new_leg_opened
        cta_state["last_closes"] = cta.new_last_closes
        cta_state["gross_leverage"] = live_cta_gross_lev
        cta_state["net_exposure"] = live_cta_net_exp
        cta_state["short_troughs"] = cta_snap.get("short_troughs") or {}
        cta_state["long_peaks"] = cta_snap.get("long_peaks") or {}
        cta_state["cov_vol_target_applied"] = bool(cta_snap.get("cov_vol_target_applied", False))
        cta_state["ex_ante_port_ann_vol_pct"] = cta_snap.get("ex_ante_port_ann_vol_pct")
        cta_state["funding_apr_by_coin"] = {
            c: round(as_float(f_val), 4)
            for c in sorted(set(new_cta_weights.keys()) | set((cta_snap.get("assets") or {}).keys()))
            for f_val in [cta.cta_funding_map.get(c, cta.cta_funding_map.get(c.split(":", 1)[-1].upper()))]
            if f_val is not None and math.isfinite(as_float(f_val, float("nan")))
        }
        cta_state["funding_cost_fallback_apr_pct"] = round(float(cfg.cta_funding_cost_apr_pct), 4)
        cta_state["assets"] = cta_snap["assets"]
        cta_margin_used_live = live_cta_gross_lev * max(0.0, cfg.cta_margin_requirement_ratio)
        cta_state["collateral_yield_enabled"] = bool(cfg.enable_cta_collateral_yield)
        cta_state["idle_collateral_swept_share"] = (
            round(max(0.0, min(cfg.cta_max_idle_collateral_share, 1.0 - cta_margin_used_live)), 4)
            if cfg.enable_cta_collateral_yield
            else 0.0
        )
        if not book.is_initial and cta.cta_alloc_prev > 0.0 and cta.cta_collateral_yield_ret > 0.0:
            cta_state["cum_collateral_yield_usd"] = round(
                as_float(cta_state.get("cum_collateral_yield_usd"), 0.0)
                + cta.cta_alloc_prev * cta.cta_collateral_yield_ret,
                4,
            )
    return CtaExposure(
        live_cta_gross_lev=live_cta_gross_lev,
        live_cta_net_exp=live_cta_net_exp,
    )
