"""Compute closing exposure, liquidity and attribution for a settled fund tick."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from hl_quant.autopilot.allocation_limits import AllocationSnapshot
from hl_quant.autopilot.config import SLEEVE_CATEGORY
from hl_quant.autopilot.cta_settlement import CtaExposure
from hl_quant.autopilot.cta_tick import CtaValuation
from hl_quant.autopilot.fee_accounting import CostReconciliation, FeeSettlement
from hl_quant.autopilot.fund_valuation import MarkedPortfolio
from hl_quant.autopilot.overlay_settlement import GrossSettlement
from hl_quant.autopilot.rebalance_booking import BookedTransfers
from hl_quant.autopilot.rebalance_decision import RebalanceProposal
from hl_quant.autopilot.rebalance_plan import _rebalance_step_limit_reason
from hl_quant.autopilot.sleeve_metrics import compute_liquidity_ladder
from hl_quant.autopilot.tick_inputs import TickContext
from hl_quant.autopilot.yield_stack import _compute_yield_stack_blended_apr, _effective_yield_stack_cap
from hl_quant.common.io import read_json_safe
from hl_quant.common.num import as_float, as_int


@dataclass(frozen=True, slots=True)
class ClosingExposure:
    """Venue and directional exposure for the accepted tick."""

    weighted_lev: float
    venue_breakdown: dict[str, float]
    lev_30d_avg: float
    lev_30d_max: float
    cta_dir_pct: float
    net_dir_pct: float


def _closing_exposure(
    ctx: TickContext,
    cta: CtaValuation,
    book: MarkedPortfolio,
    gross: GrossSettlement,
    exposure: CtaExposure,
) -> ClosingExposure:
    sleeves = ctx.sleeves
    # 5. Consolidated Risk Telemetry (weighted leverage, 30D avg/max, look-through venue breakdown)
    from hl_quant import hl_spot_perp_arb as spa

    prev_rt = ctx.state.get("risk_telemetry") if isinstance(ctx.state.get("risk_telemetry"), dict) else None
    if book.nav_guard_triggered and prev_rt:
        weighted_lev = round(as_float(prev_rt.get("gross_leverage")), 3)
        raw_prev_vb = prev_rt.get("venue_breakdown_usd")
        venue_breakdown = {
            str(k): round(as_float(v), 2)
            for k, v in (raw_prev_vb.items() if isinstance(raw_prev_vb, dict) else ())
            if as_float(v) > 0
        }
        lev_30d_avg, lev_30d_max = spa._compute_30d_leverage_stats(ctx.ticks_path, weighted_lev, ctx.ts_ms)
        cta_dir_pct = round(as_float(prev_rt.get("cta_directional_exposure_pct")), 3)
        net_dir_pct = round(as_float(prev_rt.get("net_directional_exposure_pct")), 3)
    else:
        weighted_lev = 0.0
        venue_breakdown = {}

        tier0_lending_venue = str(
            (sleeves.get("tier0_lending_reserve") or {}).get("venue") or "HyperEVM + Multi-Chain Lending (Morpho/Fluid)"
        )

        def _add_venue(label: str, amount_usd: float) -> None:
            if amount_usd <= 0:
                return
            if label in ("Free USDC Reserve", "Free USDC Buffer", "Idle USDC Buffer"):
                canon = "Cash / USDC"
            elif label == "HyperEVM Lending (Morpho/Felix)":
                canon = tier0_lending_venue
            else:
                canon = label
            venue_breakdown[canon] = round(venue_breakdown.get(canon, 0.0) + amount_usd, 2)

        for k, usd in gross.alloc_usd.items():
            if usd <= 0:
                continue
            w = usd / max(gross.gross_equity, 1.0)
            if k == "crisis_cta":
                lev_k = as_float(cta.cta_state.get("gross_leverage"), exposure.live_cta_gross_lev)
                dep_frac = min(1.0, max(0.0, lev_k))
                _add_venue("HyperCore Perp (CTA)", usd * dep_frac)
                rem_frac_cta = max(0.0, 1.0 - dep_frac)
                cta_swept_sh = min(
                    rem_frac_cta, max(0.0, as_float(cta.cta_state.get("idle_collateral_swept_share"), 0.0))
                )
                _add_venue(tier0_lending_venue, usd * cta_swept_sh)
                _add_venue("Cash / USDC", usd * max(0.0, rem_frac_cta - cta_swept_sh))
            elif k == "hyperevm_yield_stack":
                lev_k = 1.0
                _add_venue("HyperEVM Yield Stack", usd)
            elif k in sleeves:
                s_info = sleeves[k] if isinstance(sleeves[k], dict) else {}
                lev_k = as_float(s_info.get("leverage"), 1.0)
                venue_k = str(s_info.get("venue", "HyperCore"))
                sub_venues = s_info.get("venue_breakdown_usd")
                s_eq = as_float(s_info.get("equity_usd"))
                if (
                    k in ("spot_perp_paper", "cex_dex_paper")
                    and isinstance(sub_venues, dict)
                    and sub_venues
                    and s_eq > 0
                ):
                    pos_items = [
                        (str(sv_lbl), max(0.0, as_float(sv_amt)))
                        for sv_lbl, sv_amt in sub_venues.items()
                        if as_float(sv_amt) > 0.0
                    ]
                    pos_sum = sum(amt for _, amt in pos_items)
                    scale = usd / max(s_eq, pos_sum)
                    used = 0.0
                    sub_has_lending = False
                    for sv_lbl, sv_amt in pos_items:
                        part = sv_amt * scale
                        used += part
                        if "lending" in sv_lbl.lower():
                            sub_has_lending = True
                        _add_venue(sv_lbl, part)
                    rem_sub = max(0.0, usd - used)
                    if rem_sub > 0.0:
                        if not sub_has_lending:
                            sw_sub = min(rem_sub, usd * max(0.0, min(1.0, as_float(s_info.get("swept_share"), 0.0))))
                            _add_venue(tier0_lending_venue, sw_sub)
                            _add_venue("Cash / USDC", max(0.0, rem_sub - sw_sub))
                        else:
                            _add_venue("Cash / USDC", rem_sub)
                else:
                    dep_frac = min(1.0, max(0.0, as_float(s_info.get("deployed_frac"), 1.0)))
                    _add_venue(venue_k, usd * dep_frac)
                    rem_frac = max(0.0, 1.0 - dep_frac)
                    if rem_frac > 0.0:
                        sw_sh = min(rem_frac, max(0.0, as_float(s_info.get("swept_share"), 0.0)))
                        _add_venue(tier0_lending_venue, usd * sw_sh)
                        _add_venue("Cash / USDC", usd * max(0.0, rem_frac - sw_sh))
            else:
                lev_k = 1.0
                _add_venue("HyperCore", usd)
            weighted_lev += w * lev_k

        weighted_lev = round(weighted_lev, 3)
        lev_30d_avg, lev_30d_max = spa._compute_30d_leverage_stats(ctx.ticks_path, weighted_lev, ctx.ts_ms)
        cta_net_for_dir = as_float(cta.cta_state.get("net_exposure"), exposure.live_cta_net_exp)
        cta_dir_pct = round(gross.actual_weights.get("crisis_cta", 0.0) * cta_net_for_dir * 100.0, 3)
        # Residual delta of the "neutral" sleeves (e.g. spot_perp spot-vs-perp drift) is directional too.
        sleeve_dir_pct = (
            sum(
                gross.actual_weights.get(k, 0.0) * as_float(sleeves[k].get("net_exposure_frac"))
                for k in sleeves
                if k not in ("crisis_cta", "tier0_lending_reserve", "hlp_savings_reserve", "hyperevm_yield_stack")
            )
            * 100.0
        )
        net_dir_pct = round(cta_dir_pct + sleeve_dir_pct, 3)
    return ClosingExposure(
        weighted_lev=weighted_lev,
        venue_breakdown=venue_breakdown,
        lev_30d_avg=lev_30d_avg,
        lev_30d_max=lev_30d_max,
        cta_dir_pct=cta_dir_pct,
        net_dir_pct=net_dir_pct,
    )


@dataclass(frozen=True, slots=True)
class SleeveSummary:
    """Liquidity, capital usage and attributed reserve yield."""

    sleeve_summary: list[dict[str, Any]]
    cum_tier0_yield: float
    cum_hlp_yield: float
    tier0_first_ms: int
    liquidity_ladder: dict[str, Any]
    dd_brake_actions: dict[str, str]
    look_through_hlp_weight_pct: float
    yield_stack_weight: float
    ys_proto_weights: dict[str, float]
    yield_stack_apr_pct: float
    treasury_pool_summary: dict[str, Any]


def _describe_sleeves(
    ctx: TickContext,
    allocation: AllocationSnapshot,
    gross: GrossSettlement,
    exposure: CtaExposure,
) -> SleeveSummary:
    cta = allocation.cta
    model = allocation.model
    book = allocation.book
    limits = allocation.limits
    cfg = ctx.cfg
    sleeves = ctx.sleeves
    alloc_usd = gross.alloc_usd
    actual_weights = gross.actual_weights
    _ys_t0_info_lbl = sleeves.get("tier0_lending_reserve") or {}
    _ys_cap_lbl = _effective_yield_stack_cap(model.eff_cfg, _ys_t0_info_lbl)
    sleeve_summary = []
    for k in limits.target_weights:
        cat_k = SLEEVE_CATEGORY.get(k, "Other")
        if k == "hyperevm_yield_stack" and _ys_cap_lbl > 0.0:
            cat_k = f"HyperEVM Yield Stack (<={int(round(_ys_cap_lbl * 100.0))}%)"
        sleeve_summary.append(
            {
                "name": k,
                "category": cat_k,
                "target_weight_pct": round(limits.target_weights[k] * 100.0, 2),
                "actual_weight_pct": round(actual_weights.get(k, 0.0) * 100.0, 2),
                "drift_pct": round((actual_weights.get(k, 0.0) - limits.target_weights[k]) * 100.0, 2),
                "allocation_usd": round(alloc_usd.get(k, 0.0), 2),
                "tick_pnl_usd": round(book.sleeve_tick_pnl.get(k, 0.0), 4),
            }
        )

    cum_tier0_yield = as_float(ctx.state.get("cum_tier0_lending_yield_usd"))
    cum_hlp_yield = as_float(ctx.state.get("cum_hlp_savings_yield_usd"))
    if (not book.is_initial) and (not book.nav_guard_triggered):
        cum_tier0_yield = round(
            cum_tier0_yield + max(0.0, as_float(book.sleeve_tick_pnl.get("tier0_lending_reserve"))), 4
        )
        cum_hlp_yield = round(cum_hlp_yield + max(0.0, as_float(book.sleeve_tick_pnl.get("hlp_savings_reserve"))), 4)
    tier0_first_ms = as_int(ctx.state.get("tier0_lending_first_ts_ms"), 0)
    if tier0_first_ms <= 0 and as_float(alloc_usd.get("tier0_lending_reserve")) > 0.0:
        tier0_first_ms = ctx.ts_ms

    sp_state_for_ll = read_json_safe(ctx.data_root / "hl_spot_perp_paper" / "state.json") or {}
    sp_eq_for_ll = max(as_float(sp_state_for_ll.get("equity_usd"), 100_000.0), 1.0)
    sp_alloc_scale = max(0.0, as_float(alloc_usd.get("spot_perp_paper"))) / sp_eq_for_ll
    sp_positions_ll = sp_state_for_ll.get("positions")
    boros_locked_usd = (
        sum(
            max(0.0, as_float(p.get("boros_margin_usd")))
            for p in (sp_positions_ll.values() if isinstance(sp_positions_ll, dict) else ())
            if isinstance(p, dict) and (p.get("rate_mode") == "boros_fixed" or p.get("boros_locked"))
        )
        * sp_alloc_scale
    )
    liquidity_ladder = compute_liquidity_ladder(
        alloc_usd,
        sleeves,
        boros_locked_usd=boros_locked_usd,
        cta_gross_leverage=as_float(cta.cta_state.get("gross_leverage"), exposure.live_cta_gross_lev),
    )
    dd_brake_actions: dict[str, str] = {}
    if cfg.enable_sleeve_dd_brake:
        for s_name, s_info in sleeves.items():
            if s_name in ("tier0_lending_reserve", "hlp_savings_reserve"):
                continue
            dd_val = as_float(s_info.get("trailing_dd_pct"))
            if dd_val >= cfg.sleeve_dd_stop_pct:
                dd_brake_actions[s_name] = f"stop({dd_val:.2f}%>={cfg.sleeve_dd_stop_pct:.1f}%)"
            elif dd_val >= cfg.sleeve_dd_warn_pct and (
                s_name in model.dd_halved
                # Without an allocator of its own (or with an AI decision) the brake is the halved ceiling.
                or 0.0 < model.target_weights.get(s_name, 0.0) >= allocation.breaches.tick_hard_caps.get(s_name, 1.0) - 1e-4
            ):
                dd_brake_actions[s_name] = f"halve({dd_val:.2f}%>={cfg.sleeve_dd_warn_pct:.1f}%)"

    look_through_hlp_weight_pct = round(
        (
            actual_weights.get("hlp_savings_reserve", 0.0)
            + actual_weights.get("spot_perp_paper", 0.0) * allocation.holdings.internal_hlp_share
        )
        * 100.0,
        2,
    )
    yield_stack_weight = round(actual_weights.get("hyperevm_yield_stack", 0.0), 4)
    _ys_t0_info = sleeves.get("tier0_lending_reserve") or {}
    _ys_ref_w = (
        yield_stack_weight if yield_stack_weight > 0.0 else _effective_yield_stack_cap(model.eff_cfg, _ys_t0_info)
    )
    if ctx.reserve_blocked:
        _ys_blended_apr, _ys_proto_weights = 0.0, {}
    else:
        _ys_blended_apr, _ys_proto_weights = _compute_yield_stack_blended_apr(model.eff_cfg, _ys_t0_info, _ys_ref_w)
        _ys_mix = allocation.book.ys_mix
        if _ys_mix is not None and model.eff_cfg.hold_yield_stack_mix and yield_stack_weight > 0.0:
            # Report what the stack actually holds and earns, not the target it would re-optimize to.
            _ys_blended_apr = _ys_mix.apr_pct
            _ys_proto_weights = {p: round(f * yield_stack_weight, 6) for p, f in _ys_mix.fractions.items() if f > 1e-9}
    yield_stack_apr_pct = round(_ys_blended_apr, 2)
    cta_alloc_swept_usd = 0.0
    cta_alloc_cur = max(0.0, as_float(alloc_usd.get("crisis_cta")))
    if cta_alloc_cur > 0.0:
        cta_lev_cur = as_float(cta.cta_state.get("gross_leverage"), exposure.live_cta_gross_lev)
        cta_rem_frac = max(0.0, 1.0 - min(1.0, max(0.0, cta_lev_cur)))
        cta_swept_sh_cur = min(cta_rem_frac, max(0.0, as_float(cta.cta_state.get("idle_collateral_swept_share"), 0.0)))
        cta_alloc_swept_usd = cta_alloc_cur * cta_swept_sh_cur
    scaled_sleeve_swept_usd = (
        sum(
            max(0.0, as_float(alloc_usd.get(k))) * max(0.0, min(1.0, as_float(s.get("swept_share"), 0.0)))
            for k, s in sleeves.items()
            if isinstance(s, dict)
            and k not in ("tier0_lending_reserve", "hlp_savings_reserve", "hyperevm_yield_stack", "crisis_cta")
        )
        + cta_alloc_swept_usd
    )
    standalone_sleeves_swept_usd = sum(
        max(0.0, as_float(s.get("swept_treasury_usd"), 0.0)) for s in sleeves.values() if isinstance(s, dict)
    )
    treasury_pool_summary = {
        "master_tier0_reserve_usd": round(as_float(alloc_usd.get("tier0_lending_reserve")), 2),
        "sleeve_swept_treasury_usd": round(scaled_sleeve_swept_usd, 2),
        "standalone_sleeves_swept_usd": round(standalone_sleeves_swept_usd, 2),
        "sleeve_in_centralized_treasury": sorted(
            k for k, s in sleeves.items() if bool(s.get("in_centralized_treasury"))
        ),
        "pullback_active_sleeves": sorted(k for k, s in sleeves.items() if bool(s.get("capital_pullback_on_signal"))),
    }
    return SleeveSummary(
        sleeve_summary=sleeve_summary,
        cum_tier0_yield=cum_tier0_yield,
        cum_hlp_yield=cum_hlp_yield,
        tier0_first_ms=tier0_first_ms,
        liquidity_ladder=liquidity_ladder,
        dd_brake_actions=dd_brake_actions,
        look_through_hlp_weight_pct=look_through_hlp_weight_pct,
        yield_stack_weight=yield_stack_weight,
        ys_proto_weights=_ys_proto_weights,
        yield_stack_apr_pct=yield_stack_apr_pct,
        treasury_pool_summary=treasury_pool_summary,
    )


@dataclass(frozen=True, slots=True)
class ClosingConstraints:
    """Post-trade lockups, fees and reasons for bounded weights."""

    eff_last_rebal_ms: int
    post_hlp_lockup_active: bool
    post_hlp_lockup_remaining_h: float
    active_flow_netting: dict[str, Any]
    tick_mgmt_fee_passive_usd: float
    weight_constraints_active: list[dict[str, Any]]


def _describe_constraints(
    ctx: TickContext,
    allocation: AllocationSnapshot,
    rotation: RebalanceProposal,
    trade: BookedTransfers,
    gross: GrossSettlement,
    fees: FeeSettlement,
) -> ClosingConstraints:
    decision = rotation.decision
    holdings = allocation.holdings
    limits = allocation.limits
    actual_weights = gross.actual_weights
    eff_last_rebal_ms = max(
        as_int(ctx.state.get("last_rebalance_ms"), 0), as_int(ctx.state.get("last_rebalance_ts_ms"), 0)
    )
    post_locked_tranches = [
        t
        for t in trade.hlp_tranches
        if holdings.hlp_lockup_ms > 0 and (ctx.ts_ms - t["ts_ms"]) < holdings.hlp_lockup_ms and t["amount_usd"] > 1e-4
    ]
    post_hlp_lockup_active = bool(post_locked_tranches and actual_weights.get("hlp_savings_reserve", 0.0) > 1e-6)
    if post_hlp_lockup_active:
        post_newest_ts = max(t["ts_ms"] for t in post_locked_tranches)
        if ctx.ts_ms < post_newest_ts:
            post_hlp_lockup_remaining_h = round(max(0.0, ctx.cfg.hlp_lockup_hours), 2)
        else:
            post_hlp_lockup_remaining_h = round(
                max(0.0, (holdings.hlp_lockup_ms - (ctx.ts_ms - post_newest_ts)) / 3_600_000.0), 2
            )
    else:
        post_hlp_lockup_remaining_h = 0.0
    active_flow_netting = (
        trade.actual_flow_netting
        if (decision.should_rebalance and not allocation.book.is_initial)
        else rotation.quote.flow_netting
    )

    tick_mgmt_fee_passive_usd = (
        round(fees.mgmt_fee_usd * fees.passive_reserve_share, 4)
        if (ctx.cfg.charge_mgmt_fee_on_passive_reserves and fees.mgmt_fee_usd > 0.0)
        else 0.0
    )
    weight_constraints_active: list[dict[str, Any]] = []
    all_wc_keys = sorted(set(limits.target_weights) | set(actual_weights))
    deficits = [
        (k_d, as_float(limits.target_weights.get(k_d)) - as_float(actual_weights.get(k_d)))
        for k_d in all_wc_keys
        if as_float(limits.target_weights.get(k_d)) - as_float(actual_weights.get(k_d)) > 0.002
    ]
    deficits.sort(key=lambda kv: -kv[1])
    top_blocked_dest = deficits[0][0] if deficits else None
    for k_wc in all_wc_keys:
        tw_wc = round(as_float(limits.target_weights.get(k_wc)), 4)
        aw_wc = round(as_float(actual_weights.get(k_wc)), 4)
        if abs(aw_wc - tw_wc) <= 0.002:
            continue
        if aw_wc > tw_wc:
            step_limit_reason = (
                _rebalance_step_limit_reason(
                    k_wc,
                    pre_rebal_weight=as_float(limits.pre_rebal_actual_weights.get(k_wc)),
                    target_weight=tw_wc,
                    max_single_step_unwind_frac=ctx.cfg.max_single_step_unwind_frac,
                    max_rebalance_step_weight=ctx.cfg.max_rebalance_step_weight,
                )
                if decision.should_rebalance and not allocation.book.is_initial
                else None
            )
            if k_wc == "hlp_savings_reserve" and post_hlp_lockup_active:
                c_reason = "hlp_96h_lockup_active"
            elif step_limit_reason:
                c_reason = step_limit_reason
            elif decision.rebalance_skip_reason:
                c_reason = decision.rebalance_skip_reason
            elif ctx.cb_halted:
                c_reason = "circuit_breaker_halted"
            else:
                c_reason = "deadband_or_step_constraint"
            weight_constraints_active.append(
                {
                    "sleeve": k_wc,
                    "target_weight": tw_wc,
                    "actual_weight": aw_wc,
                    "clamp_reason": c_reason,
                    "blocked_destination_sleeve": top_blocked_dest if top_blocked_dest != k_wc else None,
                }
            )
    return ClosingConstraints(
        eff_last_rebal_ms=eff_last_rebal_ms,
        post_hlp_lockup_active=post_hlp_lockup_active,
        post_hlp_lockup_remaining_h=post_hlp_lockup_remaining_h,
        active_flow_netting=active_flow_netting,
        tick_mgmt_fee_passive_usd=tick_mgmt_fee_passive_usd,
        weight_constraints_active=weight_constraints_active,
    )


@dataclass(frozen=True, slots=True)
class AccountClose:
    """Settlement and attribution for a single accepted or guarded tick."""

    trade: BookedTransfers
    gross: GrossSettlement
    fees: FeeSettlement
    exposure: CtaExposure
    risk: ClosingExposure
    summary: SleeveSummary
    ledger: CostReconciliation
    constraints: ClosingConstraints
