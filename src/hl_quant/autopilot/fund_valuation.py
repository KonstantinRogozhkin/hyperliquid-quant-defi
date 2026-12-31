"""Accrue sleeve PnL and collateral, including deferred intervals behind the NAV guard."""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import partial
from typing import Any

from hl_quant.common.io import dict_or_empty
from hl_quant.autopilot.allocation_targets import ModelTargets
from hl_quant.autopilot.config import (
    HOURS_PER_YEAR,
    NAV_GUARD_CONFIRM_MS,
    PORTABLE_ALPHA_ELIGIBLE_SLEEVES,
)
from hl_quant.autopilot.cta_tick import CtaValuation, _cta_turnover_rate, _restrict_cta_to_reductions
from hl_quant.autopilot.expected_returns import estimate_sleeve_expected_apr_pct
from hl_quant.autopilot.risk_budget import (
    AllocationBudget,
    loss_budget,
)
from hl_quant.autopilot.tick_inputs import TickContext, TickMarket
from hl_quant.autopilot.yield_stack import _compute_yield_stack_blended_apr, _protocol_cap
from hl_quant.common.num import as_float, as_int
from hl_quant.hl_capital_efficiency import YieldCollateralConfig
from hl_quant.portfolio.book_ledger import accepted_ms, started_again
from hl_quant.portfolio.issuer_peg import IssuerPegs, held_issuers
from hl_quant.portfolio.projection import _apply_hlp_lockup_constraint
from hl_quant.portfolio.pt_series import resolve_priced_mix
from hl_quant.portfolio.yield_stack_feed import held_pt_marks
from hl_quant.portfolio.yield_stack_mix import (
    InstrumentQuote,
    YieldStackMix,
    YieldStackSwitchPolicy,
    target_mix,
)


@dataclass(frozen=True, slots=True)
class MarkedPortfolio:
    """Marked allocations and baselines after NAV confirmation and loss-budget checks."""

    alloc_usd: dict[str, float]
    last_eq_map: dict[str, float]
    last_sleeve_sources: dict[str, str]
    last_sleeve_deployed_fracs: dict[str, float]
    last_sleeve_idle_yield_usd: dict[str, float]
    prev_overlay_usd: dict[str, float]
    is_initial: bool
    sleeve_tick_pnl: dict[str, float]
    nav_guard_triggered: bool
    nav_guard_reason: str
    tick_yield_collateral_usd: float
    tick_margin_netting_recycle_usd: float
    tick_portable_alpha_net_pnl_usd: float
    tick_portable_alpha_opp_cost_usd: float
    yield_collat_cfg: YieldCollateralConfig
    prev_freed_margin_causal: float
    cta_entry_cost: float
    cta_net_ret: float
    cta_reduce_only: bool
    cta_turnover_cost_ret: float
    target_weights: dict[str, float]
    cta_turnover_usd: float
    attributed_cost_usd: float
    incomplete_fee_sleeves: tuple[str, ...]
    # Yield Stack protocol mix held after this tick's accrual; None when nothing was accrued (initial tick,
    # paused reserves, NAV-guard clamp), so the stored mix stays as it was.
    ys_mix: YieldStackMix | None = None


def _mark_portfolio(
    market: TickMarket,
    ctx: TickContext,
    cta: CtaValuation,
    model: ModelTargets,
) -> MarkedPortfolio:
    cta_cost_ret = cta.cta_cost_ret
    cta_net_ret = cta.cta_net_ret
    cta_reduce_only = cta.cta_reduce_only
    cta_turnover_cost_ret = cta.cta_turnover_cost_ret
    target_weights = model.target_weights
    cfg = ctx.cfg
    ts_ms = ctx.ts_ms
    state = ctx.state
    sleeves = ctx.sleeves
    accrual_hours = ctx.accrual_hours
    prev_gross = ctx.prev_gross
    cta_state = cta.cta_state
    alloc_usd: dict[str, float] = dict(state.get("sleeve_allocations_usd") or {})
    last_eq_map: dict[str, float] = dict(state.get("last_sleeve_equities") or {})
    # Child fees are already in each equity return. Track their contribution for reporting only.
    old_costs = dict_or_empty(state.get("last_sleeve_costs_usd"))
    costs = {
        name: value for name, info in sleeves.items()
        if math.isfinite(value := as_float(info.get("reported_costs_usd"), math.nan)) and value >= 0
    }
    attributed_cost = 0.0
    incomplete_fees: set[str] = set()
    raw_last_sources = state.get("last_sleeve_sources")
    last_sleeve_sources: dict[str, str] = (
        {str(k): str(v) for k, v in raw_last_sources.items() if str(v).strip()}
        if isinstance(raw_last_sources, dict)
        else {}
    )
    raw_last_dep = state.get("last_sleeve_deployed_fracs")
    last_sleeve_deployed_fracs: dict[str, float] = (
        {str(k): max(0.0, min(1.0, as_float(v))) for k, v in raw_last_dep.items()}
        if isinstance(raw_last_dep, dict)
        else {}
    )
    raw_last_idle_yield = state.get("last_sleeve_idle_yield_usd")
    last_sleeve_idle_yield_usd: dict[str, float] = (
        {str(k): max(0.0, as_float(v)) for k, v in raw_last_idle_yield.items()}
        if isinstance(raw_last_idle_yield, dict)
        else {}
    )
    raw_prev_overlay = state.get("portable_alpha_overlay_usd")
    prev_overlay_usd: dict[str, float] = (
        {
            str(k): max(0.0, as_float(v))
            for k, v in raw_prev_overlay.items()
            if str(k) in PORTABLE_ALPHA_ELIGIBLE_SLEEVES and as_float(v) > 1e-2
        }
        if isinstance(raw_prev_overlay, dict)
        else {}
    )
    is_initial = ctx.prev_ms == 0 or not alloc_usd

    sleeve_tick_pnl: dict[str, float] = {}
    staged_ys_mix: YieldStackMix | None = None
    nav_guard_triggered = False
    nav_guard_reason = ""
    tick_yield_collateral_usd = 0.0
    tick_margin_netting_recycle_usd = 0.0
    tick_portable_alpha_net_pnl_usd = 0.0
    tick_portable_alpha_opp_cost_usd = 0.0
    if not is_initial and cta.cta_alloc_prev <= 0.0:
        # A sleeve without money trades nothing. Its signal is compared with an empty book, so every tick would
        # charge the opening of the whole book as this interval's return.
        cta_net_ret = 0.0

    from hl_quant.hl_capital_efficiency import (
        HARD_MAX_SUSDE_NAV_SHARE,
        YieldCollateralConfig,
        compute_yield_collateral_layer,
    )

    cta_gross_lev_for_collat = sum(abs(sw) for sw in cta.signed_prev_w.values())
    cta_locked_share_for_collat = min(1.0, cta_gross_lev_for_collat * max(0.05, cfg.cta_margin_requirement_ratio))
    eff_cta_idle_for_collat = max(cta.cta_idle_share_live, 1.0 - cta_locked_share_for_collat)
    t0_info_collat = sleeves.get("tier0_lending_reserve") or {}
    live_usdh_collat_apr = as_float(t0_info_collat.get("live_hyperliquid_earn_usdc_apy_pct"), 0.0)
    live_susde_collat_apr = as_float(t0_info_collat.get("live_susde_apr_pct"), 0.0)
    yield_collat_cfg = YieldCollateralConfig(
        usdh_tbill_apr_pct=live_usdh_collat_apr if live_usdh_collat_apr > 0.0 else cfg.yield_collateral_usdh_apr_pct,
        susde_apr_pct=live_susde_collat_apr if live_susde_collat_apr > 0.0 else cfg.yield_collateral_susde_apr_pct,
        cex_yield_margin_apr_pct=cfg.yield_collateral_cex_margin_apr_pct,
        max_susde_nav_share=min(HARD_MAX_SUSDE_NAV_SHARE, max(0.0, float(cfg.yield_collateral_max_susde_nav_share))),
    )
    # Use strictly causal prior-interval deployed_frac (persisted at tick t-1) for elapsed interval accrual
    # so mid-interval opens/closes never retroactively earn or erase collateral yield over accrual_hours.
    prior_sleeves_for_collat: dict[str, dict[str, Any]] = {}
    for s_k, s_info in sleeves.items():
        if not isinstance(s_info, dict):
            continue
        prior_dep = last_sleeve_deployed_fracs.get(s_k, 0.0)
        prior_sleeves_for_collat[s_k] = {**s_info, "deployed_frac": prior_dep}
    prev_rt_net = dict_or_empty(state.get("risk_telemetry"))
    pause_reserve_accrual = ctx.pause_reserve_accrual
    pegs = (sleeves.get("tier0_lending_reserve") or {}).get("yield_stack_pegs") or IssuerPegs()
    # A wide stablecoin panic can close the reserve and break an issuer at once: its lot is still sold, unaccrued.
    depeg_stop_due = bool(pegs.due_stops(held_issuers(state)))
    prev_freed_margin_causal = (
        max(0.0, as_float(prev_rt_net.get("standing_freed_margin_usd"), 0.0))
        if cfg.enable_standing_margin_netting_recycle
        else 0.0
    )
    effective_prev_alloc_usd: dict[str, float] = {
        k: max(0.0, as_float(alloc_usd.get(k))) + prev_overlay_usd.get(k, 0.0)
        for k in sorted(set(alloc_usd) | set(prev_overlay_usd))
    }
    cap_eff_pre = compute_yield_collateral_layer(
        effective_prev_alloc_usd,
        prior_sleeves_for_collat,
        portfolio_nav_usd=prev_gross,
        cta_idle_collateral_share=eff_cta_idle_for_collat,
        cta_gross_leverage=cta_gross_lev_for_collat,
        freed_hc_margin_usd=prev_freed_margin_causal,
        cfg=yield_collat_cfg,
    )

    if is_initial and ctx.risk_policy:
        initial_budget = AllocationBudget.from_book(
            ctx.risk_policy, ctx.data_root, cta.cta_snap, "normal", 1.0, market.xs_exposures,
            reserve_blocked=ctx.reserve_blocked, now_ms=ctx.ts_ms, books=ctx.sleeves,
        )
        target_weights = initial_budget.limit(target_weights, {})
    cta_entry_cost = 0.0
    if is_initial:
        if ctx.cb_halted:
            safe_key = "uninvested_cash" if ctx.reserve_blocked else "tier0_lending_reserve"
            alloc_usd = {k: (round(prev_gross, 2) if k == safe_key else 0.0) for k in target_weights}
        else:
            alloc_usd = {k: round(prev_gross * w, 2) for k, w in target_weights.items()}
            # Opening the CTA book is not free: charge its entry turnover cost on the bootstrap tick.
            cta_entry_cost = round(alloc_usd.get("crisis_cta", 0.0) * cta_turnover_cost_ret, 4)
            if cta_entry_cost > 0:
                alloc_usd["crisis_cta"] = round(alloc_usd["crisis_cta"] - cta_entry_cost, 4)
                cta_state["cum_cost_usd"] = round(as_float(cta_state.get("cum_cost_usd"), 0.0) + cta_entry_cost, 4)
                sleeve_tick_pnl["crisis_cta"] = round(-cta_entry_cost, 4)
        for name, info_s in sleeves.items():
            if (
                name not in ("tier0_lending_reserve", "hlp_savings_reserve", "hyperevm_yield_stack", "crisis_cta")
                and "equity_usd" in info_s
            ):
                last_eq_map[name] = as_float(info_s.get("equity_usd"), 0.0)
                if info_s.get("ledger_source"):
                    last_sleeve_sources[name] = str(info_s["ledger_source"])
            if isinstance(info_s, dict) and "deployed_frac" in info_s:
                last_sleeve_deployed_fracs[name] = max(0.0, min(1.0, as_float(info_s.get("deployed_frac"), 0.0)))
            if isinstance(info_s, dict) and "cum_idle_yield_usd" in info_s:
                last_sleeve_idle_yield_usd[name] = max(0.0, as_float(info_s.get("cum_idle_yield_usd"), 0.0))
    else:
        # Accrue sleeve-level returns onto existing allocations
        raw_pnl_total = 0.0
        provisional_alloc = dict(alloc_usd)
        provisional_last_eq_map = dict(last_eq_map)
        provisional_last_sources = dict(last_sleeve_sources)
        provisional_last_idle_yield = dict(last_sleeve_idle_yield_usd)
        overlay_deficit_total = 0.0
        for name, cur_alloc in alloc_usd.items():
            ov_prev_u = prev_overlay_usd.get(name, 0.0)
            if cur_alloc <= 0 and ov_prev_u <= 0.0:
                sleeve_tick_pnl[name] = 0.0
                continue
            r = 0.0
            r_idle_sleeve = 0.0
            ov_eligible_step = False
            if pause_reserve_accrual and (
                name == "tier0_lending_reserve" or (name == "hyperevm_yield_stack" and not depeg_stop_due)
            ):
                # Keep existing principal on the ledger. Do not invent a withdrawal or an unobserved yield.
                r = 0.0
            elif name == "tier0_lending_reserve":
                tier0_apr = as_float(
                    (sleeves.get("tier0_lending_reserve") or {}).get("apr_pct"),
                    cfg.default_tier0_lending_apr_pct,
                )
                r = (tier0_apr / 100.0 / HOURS_PER_YEAR) * accrual_hours
            elif name == "hlp_savings_reserve":
                hlp_apr = as_float(sleeves["hlp_savings_reserve"].get("apr_pct"), cfg.default_hlp_apr_pct)
                r = (hlp_apr / 100.0 / HOURS_PER_YEAR) * accrual_hours
            elif name == "hyperevm_yield_stack":
                ys_alloc_w = cur_alloc / max(prev_gross, 1.0)
                ys_hours = 0.0 if pause_reserve_accrual else accrual_hours
                ys_cfg = model.eff_cfg
                ys_t0 = sleeves.get("tier0_lending_reserve") or {}
                ys_apr, ys_w = _compute_yield_stack_blended_apr(ys_cfg, ys_t0, ys_alloc_w)
                ys_frac = {p: w / ys_alloc_w for p, w in ys_w.items()} if ys_alloc_w > 1e-9 else {}
                if ys_cfg.hold_yield_stack_mix:
                    ys_single_cap = max(
                        0.0, min(ys_cfg.max_yield_stack_weight, ys_cfg.max_single_protocol_yield_stack_weight)
                    )
                    staged_ys_mix = resolve_priced_mix(
                        target_fractions=ys_frac,
                        target_apr_pct=ys_apr,
                        protocol_aprs={
                            str(p): as_float(v)
                            for p, v in dict_or_empty(ys_t0.get("yield_stack_protocol_aprs")).items()
                            if str(p).strip()
                        },
                        tier0_apr_pct=as_float(ys_t0.get("apr_pct"), ys_cfg.default_tier0_lending_apr_pct),
                        protocol_cap=partial(_protocol_cap, single_cap=ys_single_cap),
                        alloc_weight=ys_alloc_w,
                        alloc_usd=cur_alloc,
                        held_fractions={
                            str(p): max(0.0, as_float(f))
                            for p, f in dict_or_empty(state.get("yield_stack_held_mix")).items()
                        },
                        policy=YieldStackSwitchPolicy.from_config(ys_cfg),
                        quotes={
                            str(k): InstrumentQuote(**q)
                            for k, q in dict_or_empty(ys_t0.get("yield_stack_instrument_quotes")).items()
                            if isinstance(q, dict)
                            and set(q) <= set(InstrumentQuote.__slots__)
                            and {"instrument_id", "group", "apr_pct", "fixed", "chain", "days_to_maturity"} <= set(q)
                        },
                        held_lots=dict_or_empty(state.get("yield_stack_held_lots")),
                        now_ms=ts_ms,
                        prev_ms=(
                            ts_ms - int(round(ys_hours * 3_600_000.0))
                            if ys_hours > 0.0 or pause_reserve_accrual
                            else ctx.prev_ms
                        ),
                        accrual_hours=ys_hours,
                        marks=held_pt_marks(ys_t0),
                        unquoted=ys_t0.get("yield_stack_unquoted") or (),
                        pegs=pegs,
                        # The last tick held a mix, and nothing of it is left: every lot matured or was sold.
                        in_cash=isinstance(prev_rt_net.get("yield_stack_mix"), dict),
                        entries_open=not ctx.cb_halted,
                    )
                else:
                    staged_ys_mix = target_mix(ys_apr, ys_frac, "disabled", accrual_hours=accrual_hours)
                # Held lots accrue (PTs at their mark), then the switch cost is paid out of the stack,
                # so both show in the sleeve's own P&L.
                r = staged_ys_mix.period_return - (
                    staged_ys_mix.switch_cost_usd / cur_alloc if cur_alloc > 0.0 else 0.0
                )
            elif name == "crisis_cta":
                r = cta_net_ret
            elif name in sleeves:
                prev_s_eq = as_float(last_eq_map.get(name), 0.0)
                cur_eq = as_float(sleeves[name].get("equity_usd"), prev_s_eq)
                cur_src = str(sleeves[name].get("ledger_source") or "").strip()
                prev_src = str(last_sleeve_sources.get(name) or "").strip()
                cur_idle_y = max(0.0, as_float(sleeves[name].get("cum_idle_yield_usd"), 0.0))
                prev_idle_y = last_sleeve_idle_yield_usd.get(name)
                again = started_again(sleeves[name], prev_s_eq, fund_ms=accepted_ms(state, name), costs_usd=old_costs.get(name), idle_yield_usd=prev_idle_y)
                source_changed = again or bool(
                    cur_src
                    and (
                        (prev_src and cur_src != prev_src)
                        or (
                            not prev_src
                            and name == "mm_as_sleeve"
                            and cur_src == "hl_mm_paper_queue"
                            and name in last_eq_map
                        )
                    )
                )
                prior_cost = as_float(old_costs.get(name), math.nan)
                if source_changed or prev_s_eq <= 0.0 or name not in costs or not 0 <= prior_cost <= costs[name]:
                    incomplete_fees.add(name)
                else:
                    # Use the same entering capital and denominator as this interval's P&L.
                    attributed_cost += (costs[name] - prior_cost) * (cur_alloc + ov_prev_u) / prev_s_eq
                if source_changed or prev_s_eq <= 0.0:
                    # Rebase on a new ledger source or a new start: a difference between two books is not a return.
                    prev_s_eq = cur_eq
                    r = 0.0
                else:
                    r = (cur_eq - prev_s_eq) / prev_s_eq
                    ov_eligible_step = bool(ov_prev_u > 0.0 and name in PORTABLE_ALPHA_ELIGIBLE_SLEEVES)
                    if ov_eligible_step:
                        if prev_idle_y is not None and cur_idle_y >= prev_idle_y - 1e-9:
                            r_idle_sleeve = max(0.0, cur_idle_y - prev_idle_y) / prev_s_eq
                        else:
                            # Conservative fallback when upgrading from state without last_sleeve_idle_yield_usd
                            prior_dep_fb = last_sleeve_deployed_fracs.get(name, 0.0)
                            sw_fb = max(
                                0.0,
                                min(
                                    1.0, as_float(sleeves[name].get("swept_share"), max(0.0, 1.0 - prior_dep_fb - 0.02))
                                ),
                            )
                            r_idle_sleeve = sw_fb * (cta.tier0_apr_cta / 100.0 / HOURS_PER_YEAR) * accrual_hours
                provisional_last_eq_map[name] = cur_eq
                provisional_last_idle_yield[name] = cur_idle_y
                if cur_src:
                    provisional_last_sources[name] = cur_src
            elif name != "uninvested_cash":
                incomplete_fees.add(name)
            pnl = cur_alloc * r
            if ov_eligible_step and ov_prev_u > 0.0:
                # Invariant 2: Unfunded overlay earns PURE excess trading alpha (r - r_idle) ONLY,
                # minus the exact Tier-0 opportunity cost of the incremental margin pulled into HyperCore.
                r_excess_alpha = r - r_idle_sleeve
                ov_margin_prev = ov_prev_u * last_sleeve_deployed_fracs.get(name, 0.0)
                ov_opp_cost_u = ov_margin_prev * (cta.tier0_apr_cta / 100.0 / HOURS_PER_YEAR) * (accrual_hours + ctx.unfrozen_hours.get(name, 0.0))
                ov_net_step_u = ov_prev_u * r_excess_alpha - ov_opp_cost_u
                if math.isfinite(ov_net_step_u):
                    pnl += ov_net_step_u
                    tick_portable_alpha_net_pnl_usd += ov_net_step_u
                    tick_portable_alpha_opp_cost_usd += ov_opp_cost_u
            if cfg.enable_yield_bearing_margin_collateral and accrual_hours > 0.0:
                inc_collat_apr = as_float(cap_eff_pre.per_sleeve_incremental_apr_pct.get(name), 0.0)
                if inc_collat_apr > 0.0:
                    eff_collat_base = cur_alloc + (ov_prev_u if ov_eligible_step else 0.0)
                    collat_step_usd = eff_collat_base * (inc_collat_apr / 100.0 / HOURS_PER_YEAR) * (accrual_hours + ctx.unfrozen_hours.get(name, 0.0))
                    if math.isfinite(collat_step_usd) and collat_step_usd > 0.0:
                        pnl += collat_step_usd
                        tick_yield_collateral_usd += collat_step_usd
            sleeve_tick_pnl[name] = round(pnl, 4) if math.isfinite(pnl) else 0.0
            if math.isfinite(pnl):
                raw_next = cur_alloc + pnl
                if raw_next < 0.0:
                    # The part of the loss beyond the sleeve's own money is booked where it is paid from, below.
                    overlay_deficit_total += -raw_next
                    sleeve_tick_pnl[name] = round(-cur_alloc, 4)
                    provisional_alloc[name] = 0.0
                else:
                    provisional_alloc[name] = raw_next
            else:
                provisional_alloc[name] = cur_alloc
            raw_pnl_total += pnl

        # Debit any unfunded overlay deficit from Tier-0 reserve (then uninvested cash, then the largest sleeves)
        # so total equity stays conserved instead of truncating losses at zero.
        if overlay_deficit_total > 0.0:
            rem_deficit = overlay_deficit_total
            cash_keys = ("tier0_lending_reserve", "uninvested_cash")
            others = sorted((k for k in provisional_alloc if k not in cash_keys), key=lambda k: -provisional_alloc[k])
            for funding_key in (*cash_keys, *others):
                avail = max(0.0, as_float(provisional_alloc.get(funding_key), 0.0))
                if avail <= 0.0 or rem_deficit <= 0.0:
                    continue
                debit = min(avail, rem_deficit)
                provisional_alloc[funding_key] = avail - debit
                sleeve_tick_pnl[funding_key] = round(as_float(sleeve_tick_pnl.get(funding_key), 0.0) - debit, 4)
                rem_deficit -= debit

        # Causal standing cross-sleeve margin netting recycle: accrue Tier-0 yield ONLY on the exact
        # recycled_hc_margin_usd already deducted from cap_eff_pre so no dollar earns both yields.
        if (
            not pause_reserve_accrual
            and cfg.enable_standing_margin_netting_recycle
            and accrual_hours > 0.0
            and cta.tier0_apr_cta > 0.0
        ):
            recycled_principal = max(0.0, as_float(cap_eff_pre.recycled_hc_margin_usd, 0.0))
            if recycled_principal > 1e-2:
                netting_recycle_usd = recycled_principal * (cta.tier0_apr_cta / 100.0 / HOURS_PER_YEAR) * accrual_hours
                if math.isfinite(netting_recycle_usd) and netting_recycle_usd > 0.0:
                    tick_margin_netting_recycle_usd = netting_recycle_usd
                    sleeve_tick_pnl["tier0_lending_reserve"] = round(
                        as_float(sleeve_tick_pnl.get("tier0_lending_reserve"), 0.0) + netting_recycle_usd, 4
                    )
                    provisional_alloc["tier0_lending_reserve"] = (
                        as_float(provisional_alloc.get("tier0_lending_reserve"), 0.0) + netting_recycle_usd
                    )
                    raw_pnl_total += netting_recycle_usd

        # Keep equity baselines fresh for zero-allocated sleeves too, so a later allocation
        # into them does not credit Autopilot with returns earned before it held the sleeve.
        for name, info_s in sleeves.items():
            if (
                name not in ("tier0_lending_reserve", "hlp_savings_reserve", "hyperevm_yield_stack", "crisis_cta")
                and "equity_usd" in info_s
                and as_float(alloc_usd.get(name)) <= 0
            ):
                eq_s_val = as_float(info_s.get("equity_usd"), as_float(provisional_last_eq_map.get(name), 0.0))
                if eq_s_val > 0.0:
                    provisional_last_eq_map[name] = eq_s_val
                if "cum_idle_yield_usd" in info_s:
                    provisional_last_idle_yield[name] = max(0.0, as_float(info_s.get("cum_idle_yield_usd"), 0.0))
                if info_s.get("ledger_source"):
                    provisional_last_sources[name] = str(info_s["ledger_source"])
        # Bounded NAV Sanity Guard: clamp a jump once; if it persists on a tick >= 1h later, accept it.
        # Baselines (sleeve equities, CTA closes) are not advanced on a clamp, so the accepting tick
        # credits the full move; without confirmation a genuine jump froze NAV and rebalancing forever.
        pending_raw = as_int(state.get("nav_guard_pending_ms"), 0)
        nav_guard_pending: int | None = pending_raw if pending_raw > 0 else None
        pending_ret_raw = state.get("nav_guard_pending_ret_pct")
        pending_ret_f = as_float(pending_ret_raw, float("nan")) if pending_ret_raw is not None else float("nan")
        nav_guard_pending_ret: float | None = pending_ret_f if math.isfinite(pending_ret_f) else None
        # A depeg read twice and backed by a sale quote had its second look already: the guard judges the rest.
        settled_pnl = (
            as_float(alloc_usd.get("hyperevm_yield_stack")) * staged_ys_mix.settled_return if staged_ys_mix else 0.0
        )
        raw_ret_pct = ((raw_pnl_total - settled_pnl) / prev_gross * 100.0) if prev_gross > 0 else 0.0
        jump_exceeded = prev_gross > 0 and (
            (not math.isfinite(raw_ret_pct))
            or (cfg.max_tick_nav_jump_pct > 0.0 and abs(raw_ret_pct) > cfg.max_tick_nav_jump_pct)
        )
        # An hourly slot may start a little earlier than the one before it, as the rebalance cooldown allows for.
        confirm_after_ms = NAV_GUARD_CONFIRM_MS - max(0.0, float(cfg.rebalance_cooldown_jitter_minutes)) * 60_000.0
        if jump_exceeded and nav_guard_pending is not None and ts_ms - nav_guard_pending >= confirm_after_ms:
            confirmed = math.isfinite(raw_ret_pct) and (
                nav_guard_pending_ret is None
                or (
                    (raw_ret_pct * nav_guard_pending_ret) > 0.0
                    and abs(raw_ret_pct - nav_guard_pending_ret)
                    <= max(cfg.max_tick_nav_jump_pct, 0.5 * abs(nav_guard_pending_ret))
                )
            )
            if confirmed:
                nav_guard_reason = (
                    f"Master NAV jump {raw_ret_pct:+.2f}% persisted since the clamped tick; accepted as genuine"
                )
                jump_exceeded = False
                nav_guard_pending = None
                nav_guard_pending_ret = None
            else:
                nav_guard_pending = ts_ms
                nav_guard_pending_ret = round(raw_ret_pct, 6) if math.isfinite(raw_ret_pct) else None
        elif not jump_exceeded:
            nav_guard_pending = None
            nav_guard_pending_ret = None
        if jump_exceeded:
            if nav_guard_pending is None:
                nav_guard_pending = ts_ms
            if nav_guard_pending_ret is None:
                nav_guard_pending_ret = round(raw_ret_pct, 6) if math.isfinite(raw_ret_pct) else None
        state["nav_guard_pending_ms"] = nav_guard_pending if jump_exceeded else None
        state["nav_guard_pending_ret_pct"] = nav_guard_pending_ret if jump_exceeded else None
        state["last_clamped_ms"] = ts_ms if jump_exceeded else 0
        state["nav_guard_deferred_hours"] = round(accrual_hours, 6) if jump_exceeded else 0.0
        if jump_exceeded:
            nav_guard_triggered = True
            nav_guard_reason = (
                "Master NAV jump non-finite; skipping MTM & rebalance"
                if not math.isfinite(raw_ret_pct)
                else (
                    f"Master NAV jump {raw_ret_pct:+.2f}% exceeded "
                    f"+/-{cfg.max_tick_nav_jump_pct:.1f}% guard; skipping MTM & rebalance"
                )
            )
            state["nav_guard_triggers"] = as_int(state.get("nav_guard_triggers"), 0) + 1
            sleeve_tick_pnl = {k: 0.0 for k in alloc_usd}
        else:
            # Evaluate loss-budget CTA reduce-only restriction only after the NAV sanity guard
            # accepts the raw MTM move, so a clamped spike never mutates CTA state in-place.
            if ctx.risk_policy and not cta_reduce_only and cta.cta_alloc_prev > 0:
                proposed_nav = ctx.prev_net * sum(provisional_alloc.values()) / max(prev_gross, 1.0)
                decision = loss_budget(
                    ctx.previous_budget,
                    now_ms=ts_ms,
                    prev_net=ctx.prev_net,
                    marked_net=proposed_nav,
                    policy=ctx.risk_policy,
                )
                if decision["mode"] != "normal":
                    cta_reduce_only = True
                    _restrict_cta_to_reductions(cta.cta_snap, cta.cta_prev_ref)
                    sleeves["crisis_cta"]["active"] = bool(cta.cta_snap["weights"]) and cta.cta_regime_active
                    reduced_rate = _cta_turnover_rate(cfg, cta.cta_snap)
                    # Undo the estimated cost of orders which will no longer execute.
                    saved_fees = (cta_turnover_cost_ret - reduced_rate) * cta.cta_alloc_prev
                    cta_turnover_cost_ret = reduced_rate
                    cta_cost_ret = reduced_rate + cta.cta_funding_ret
                    cta_net_ret = cta.cta_tick_ret - cta_cost_ret + cta.cta_collateral_yield_ret
                    provisional_alloc["crisis_cta"] = max(0.0, provisional_alloc["crisis_cta"] + saved_fees)
                    sleeve_tick_pnl["crisis_cta"] = round(sleeve_tick_pnl["crisis_cta"] + saved_fees, 4)
                    raw_pnl_total += saved_fees
            alloc_usd = provisional_alloc
            last_eq_map = provisional_last_eq_map
            last_sleeve_sources = provisional_last_sources
            last_sleeve_idle_yield_usd = provisional_last_idle_yield
            last_sleeve_deployed_fracs = {
                str(sn): max(0.0, min(1.0, as_float(si.get("deployed_frac"), 0.0)))
                for sn, si in sleeves.items()
                if isinstance(si, dict) and "deployed_frac" in si
            } | {name: info["deployed_frac"] for name, info in ctx.frozen_books.items()}
            cta_state["cum_pnl_usd"] = round(
                as_float(cta_state.get("cum_pnl_usd"), 0.0) + cta.cta_alloc_prev * cta.cta_tick_ret, 4
            )
            cta_state["cum_cost_usd"] = round(
                as_float(cta_state.get("cum_cost_usd"), 0.0) + cta.cta_alloc_prev * cta_cost_ret, 4
            )
            if accrual_hours > 0.0 and math.isfinite(cta_net_ret) and cta.cta_alloc_prev > 0.0:
                hist_list = (
                    list(cta_state.get("return_history") or [])
                    if isinstance(cta_state.get("return_history"), list)
                    else []
                )
                hist_list.append({"dt_h": round(accrual_hours, 4), "ret": round(cta_net_ret, 8)})
                cta_state["return_history"] = hist_list[-500:]
                cta.cta_hist_rets.append(round(cta_net_ret, 8))
                cta.cta_hist_dts.append(round(accrual_hours, 4))
                sleeves["crisis_cta"]["returns"] = cta.cta_hist_rets[-500:]
                sleeves["crisis_cta"]["returns_dt_hours"] = cta.cta_hist_dts[-500:]
    if not nav_guard_triggered:
        state["last_sleeve_costs_usd"] = costs
    return MarkedPortfolio(
        cta_turnover_usd=0.0 if nav_guard_triggered else (
            cta_entry_cost if is_initial else cta.cta_alloc_prev * cta_turnover_cost_ret
        ),
        attributed_cost_usd=0.0 if nav_guard_triggered else round(attributed_cost, 6),
        incomplete_fee_sleeves=tuple(sorted(incomplete_fees)),
        ys_mix=None if nav_guard_triggered else staged_ys_mix,
        alloc_usd=alloc_usd,
        last_eq_map=last_eq_map,
        last_sleeve_sources=last_sleeve_sources,
        last_sleeve_deployed_fracs=last_sleeve_deployed_fracs,
        last_sleeve_idle_yield_usd=last_sleeve_idle_yield_usd,
        prev_overlay_usd=prev_overlay_usd,
        is_initial=is_initial,
        sleeve_tick_pnl=sleeve_tick_pnl,
        nav_guard_triggered=nav_guard_triggered,
        nav_guard_reason=nav_guard_reason,
        tick_yield_collateral_usd=tick_yield_collateral_usd,
        tick_margin_netting_recycle_usd=tick_margin_netting_recycle_usd,
        tick_portable_alpha_net_pnl_usd=tick_portable_alpha_net_pnl_usd,
        tick_portable_alpha_opp_cost_usd=tick_portable_alpha_opp_cost_usd,
        yield_collat_cfg=yield_collat_cfg,
        prev_freed_margin_causal=prev_freed_margin_causal,
        cta_entry_cost=cta_entry_cost,
        cta_net_ret=cta_net_ret,
        cta_reduce_only=cta_reduce_only,
        cta_turnover_cost_ret=cta_turnover_cost_ret,
        target_weights=target_weights,
    )


@dataclass(frozen=True, slots=True)
class FundHoldings:
    """Pre-trade weights, immediately withdrawable capital and outstanding HLP deposits."""

    gross_before_rebal: float
    actual_weights: dict[str, float]
    pre_rebal_actual_weights: dict[str, float]
    market_nav_drift_pct: float | None
    internal_hlp_share: float
    total_res_w: float
    actual_look_through_hlp: float
    cta_active_now: bool
    hlp_last_deposit_ts_ms: int
    hlp_lockup_ms: int
    hlp_tranches: list[dict[str, Any]]
    hlp_dust_usd: float
    locked_hlp_usd: float
    locked_hlp_weight: float
    hlp_lockup_active: bool
    pre_rebal_hlp_lockup_remaining_h: float
    lockup_expected_apr: dict[str, float]
    lockup_zero_pos: set[str]
    lockup_t0_floor: float
    preview_locked_w: dict[str, float]
    cta_cap_breach: bool
    tier0_floor_shortfall: bool


def _measure_holdings(
    ctx: TickContext,
    cta: CtaValuation,
    model: ModelTargets,
    book: MarkedPortfolio,
) -> FundHoldings:
    sleeves = ctx.sleeves
    eff_cfg = model.eff_cfg
    target_weights = book.target_weights
    # 3. Deadband Rebalance check
    gross_before_rebal = sum(book.alloc_usd.values())
    # Preserve any currently held non-zero sleeve in target_weights (with target 0.0) so actual_weights,
    # drift checks, turnover math, and <5% dust unwinds never silently drop retired sleeves.
    for held_k, held_v in book.alloc_usd.items():
        if as_float(held_v) > 1.0 and held_k not in target_weights:
            target_weights[held_k] = 0.0

    actual_weights = {k: round(book.alloc_usd.get(k, 0.0) / max(gross_before_rebal, 1.0), 4) for k in target_weights}
    pre_rebal_actual_weights = dict(actual_weights)
    prev_actual_w_snap = ctx.state.get("actual_weights") if isinstance(ctx.state.get("actual_weights"), dict) else {}
    market_nav_drift_pct = (
        round(
            0.5
            * sum(
                abs(actual_weights.get(k, 0.0) - as_float(prev_actual_w_snap.get(k), 0.0))
                for k in sorted(set(actual_weights) | set(prev_actual_w_snap))
            )
            * 100.0,
            2,
        )
        if not book.is_initial and prev_actual_w_snap
        else 0.0
    )

    internal_hlp_share = max(
        0.0, min(1.0, as_float((sleeves.get("spot_perp_paper") or {}).get("internal_hlp_share"), 0.0))
    )
    total_res_w = (
        actual_weights.get("tier0_lending_reserve", 0.0)
        + actual_weights.get("uninvested_cash", 0.0)
        + actual_weights.get("hlp_savings_reserve", 0.0)
        + actual_weights.get("hyperevm_yield_stack", 0.0)
    )
    actual_look_through_hlp = (
        actual_weights.get("hlp_savings_reserve", 0.0) + actual_weights.get("spot_perp_paper", 0.0) * internal_hlp_share
    )

    cta_active_now = any(abs(float(w)) > 1e-9 for w in cta.cta_snap["weights"].values())
    hlp_last_deposit_ts_ms = as_int(ctx.state.get("hlp_last_deposit_ts_ms"), 0)
    pre_rebal_hlp_deposit_ts_ms = hlp_last_deposit_ts_ms
    hlp_lockup_ms = int(round(max(0.0, ctx.cfg.hlp_lockup_hours) * 3_600_000.0))
    cur_hlp_usd_pre = max(0.0, as_float(book.alloc_usd.get("hlp_savings_reserve"), 0.0))
    raw_tranches = ctx.state.get("hlp_tranches")
    hlp_tranches: list[dict[str, Any]] = (
        [
            {"ts_ms": as_int(t.get("ts_ms"), 0), "amount_usd": round(as_float(t.get("amount_usd")), 4)}
            for t in raw_tranches
            if isinstance(t, dict) and as_int(t.get("ts_ms"), 0) > 0 and as_float(t.get("amount_usd")) > 1e-6
        ]
        if isinstance(raw_tranches, list)
        else []
    )
    if cur_hlp_usd_pre <= 1e-6:
        hlp_tranches = []
    elif not hlp_tranches and hlp_last_deposit_ts_ms > 0:
        hlp_tranches = [{"ts_ms": hlp_last_deposit_ts_ms, "amount_usd": round(cur_hlp_usd_pre, 4)}]
    elif hlp_tranches:
        tr_sum = sum(t["amount_usd"] for t in hlp_tranches)
        if tr_sum > 1e-6 and abs(cur_hlp_usd_pre - tr_sum) > 1e-4:
            scale_tr = cur_hlp_usd_pre / tr_sum
            hlp_tranches = [
                {"ts_ms": t["ts_ms"], "amount_usd": round(t["amount_usd"] * scale_tr, 4)}
                for t in hlp_tranches
                if t["amount_usd"] * scale_tr > 1e-6
            ]
    hlp_dust_usd = max(10.0, 0.0005 * gross_before_rebal)
    locked_tranches_pre = [
        t
        for t in hlp_tranches
        if hlp_lockup_ms > 0 and (ctx.ts_ms - t["ts_ms"]) < hlp_lockup_ms and t["amount_usd"] > 1e-6
    ]
    locked_hlp_usd = sum(t["amount_usd"] for t in locked_tranches_pre)
    locked_hlp_weight = round(
        min(actual_weights.get("hlp_savings_reserve", 0.0), locked_hlp_usd / max(gross_before_rebal, 1.0)),
        6,
    )
    hlp_lockup_active = bool(
        (not book.is_initial)
        and hlp_lockup_ms > 0
        and locked_hlp_usd >= hlp_dust_usd
        and actual_weights.get("hlp_savings_reserve", 0.0) > 1e-6
    )
    newest_locked_ts_ms = max((t["ts_ms"] for t in locked_tranches_pre), default=pre_rebal_hlp_deposit_ts_ms)
    pre_rebal_hlp_lockup_remaining_h = (
        round(max(0.0, (hlp_lockup_ms - max(0, ctx.ts_ms - newest_locked_ts_ms)) / 3_600_000.0), 2)
        if hlp_lockup_active
        else 0.0
    )
    # Build expected-APR map & 0-position set for lockup priority waterfall and feasibility check
    t0_info_lock = sleeves.get("tier0_lending_reserve") or {}
    t0_apr_lock = as_float(t0_info_lock.get("apr_pct"), ctx.cfg.default_tier0_lending_apr_pct)
    lockup_expected_apr: dict[str, float] = {}
    lockup_zero_pos: set[str] = set()
    for sk in set(target_weights) | set(actual_weights):
        if sk == "hyperevm_yield_stack":
            ys_b_apr, _ = _compute_yield_stack_blended_apr(
                eff_cfg, t0_info_lock, max(target_weights.get(sk, 0.0), actual_weights.get(sk, 0.0), 0.05)
            )
            lockup_expected_apr[sk] = ys_b_apr
        elif sk in ("tier0_lending_reserve", "hlp_savings_reserve"):
            lockup_expected_apr[sk] = as_float((sleeves.get(sk) or {}).get("apr_pct"), t0_apr_lock)
        else:
            lockup_expected_apr[sk] = estimate_sleeve_expected_apr_pct(
                sk, sleeves, cfg=eff_cfg, tier0_apr_pct=t0_apr_lock
            )
            if sk != "crisis_cta" and int(as_float((sleeves.get(sk) or {}).get("positions_count"), 0.0)) == 0:
                lockup_zero_pos.add(sk)
    eff_min_master_t0_breach = float(eff_cfg.min_tier0_reserve_weight)
    if eff_cfg.min_lookthrough_tier0_weight > 0.0:
        child_swept_t0_act = sum(
            max(0.0, actual_weights.get(sk, 0.0))
            * max(0.0, min(1.0, as_float((sleeves.get(sk) or {}).get("swept_share"), 0.0)))
            for sk in actual_weights
            if sk not in ("tier0_lending_reserve", "hlp_savings_reserve", "hyperevm_yield_stack", "crisis_cta")
        )
        eff_min_master_t0_breach = max(
            0.0,
            min(eff_cfg.min_tier0_reserve_weight, eff_cfg.min_lookthrough_tier0_weight - child_swept_t0_act),
        )
    lockup_t0_floor = (
        min(eff_cfg.min_tier0_lockup_floor_weight, eff_min_master_t0_breach)
        if eff_cfg.min_tier0_lockup_floor_weight > 0.0
        else 0.0
    )
    preview_locked_w, _ = _apply_hlp_lockup_constraint(
        target_weights,
        actual_weights,
        hlp_lockup_active=hlp_lockup_active,
        max_hlp_reserve_weight=eff_cfg.max_hlp_reserve_weight,
        internal_hlp_share=internal_hlp_share,
        locked_hlp_weight=locked_hlp_weight,
        min_crisis_cta_floor_weight=eff_cfg.min_crisis_cta_floor_weight,
        cta_active=cta_active_now,
        sleeve_expected_apr=lockup_expected_apr,
        zero_position_sleeves=lockup_zero_pos,
        min_tier0_floor_under_lockup=lockup_t0_floor,
    )
    cta_cap_breach = actual_weights.get("crisis_cta", 0.0) > eff_cfg.max_directional_weight + 0.005
    liquid_weight = actual_weights.get("tier0_lending_reserve", 0.0)
    if ctx.reserve_blocked:
        liquid_weight += actual_weights.get("uninvested_cash", 0.0)
    tier0_floor_shortfall = liquid_weight < eff_min_master_t0_breach - 0.02
    return FundHoldings(
        gross_before_rebal=gross_before_rebal,
        actual_weights=actual_weights,
        pre_rebal_actual_weights=pre_rebal_actual_weights,
        market_nav_drift_pct=market_nav_drift_pct,
        internal_hlp_share=internal_hlp_share,
        total_res_w=total_res_w,
        actual_look_through_hlp=actual_look_through_hlp,
        cta_active_now=cta_active_now,
        hlp_last_deposit_ts_ms=hlp_last_deposit_ts_ms,
        hlp_lockup_ms=hlp_lockup_ms,
        hlp_tranches=hlp_tranches,
        hlp_dust_usd=hlp_dust_usd,
        locked_hlp_usd=locked_hlp_usd,
        locked_hlp_weight=locked_hlp_weight,
        hlp_lockup_active=hlp_lockup_active,
        pre_rebal_hlp_lockup_remaining_h=pre_rebal_hlp_lockup_remaining_h,
        lockup_expected_apr=lockup_expected_apr,
        lockup_zero_pos=lockup_zero_pos,
        lockup_t0_floor=lockup_t0_floor,
        preview_locked_w=preview_locked_w,
        cta_cap_breach=cta_cap_breach,
        tier0_floor_shortfall=tier0_floor_shortfall,
    )
