"""Crystallize performance fees and reconcile costs with the cash ledger."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from hl_quant.autopilot.tick_history import _numeric_column
from hl_quant.autopilot.allocation_limits import ConstrainedWeights
from hl_quant.autopilot.config import (
    HOURS_PER_YEAR,
    logger,
)
from hl_quant.autopilot.cta_tick import CtaValuation
from hl_quant.autopilot.fund_valuation import MarkedPortfolio
from hl_quant.autopilot.overlay_settlement import GrossSettlement
from hl_quant.autopilot.rebalance_decision import RebalanceDecision
from hl_quant.autopilot.state import _fee_period_key
from hl_quant.autopilot.tick_inputs import TickContext
from hl_quant.common.num import as_float
from hl_quant.log_safety import safe_exc_summary
from hl_quant.portfolio.sleeve_trades import without_tail_sweeps


@dataclass(frozen=True, slots=True)
class FeeSettlement:
    """Net NAV, management fee and reversible performance fee liability at the close."""

    eff_period_key: str
    passive_reserve_share: float
    mgmt_fee_base_mult: float
    mgmt_fee_usd: float
    perf_fee_usd: float
    pre_perf_net: float
    hwm_share: float
    hwm_hurdle_share: float
    accrued_perf_fee_usd: float
    net_equity: float
    net_share: float
    net_ret_pct: float
    cum_fee_accrual_rounding: float


def _settle_fees(
    ctx: TickContext,
    cta: CtaValuation,
    book: MarkedPortfolio,
    limits: ConstrainedWeights,
    gross: GrossSettlement,
) -> FeeSettlement:
    cfg = ctx.cfg
    state = ctx.state
    start_cap = ctx.start_cap
    pre_rebal_actual_weights = limits.pre_rebal_actual_weights
    # 4. Gross vs Net-of-Fee HWM Share Price Accounting
    # ``pre_perf_net`` = net NAV after management fees but before the (accrued) performance fee.
    # The perf fee accrues as a reversible liability each tick and is crystallized (paid, HWM reset)
    # only at the first tick of a new fee period. If the prior tick was NAV-guard clamped
    # (``prior_deferred_hours > 0``), apply the confirmed ``tick_gross_ret`` BEFORE crystallizing!
    tick_gross_ret = (gross.gross_equity / ctx.prev_gross - 1.0) if ctx.prev_gross > 0 else 0.0
    hwm_share = as_float(state.get("hwm_net_share_price"), 1.0)
    hwm_hurdle_share = max(hwm_share, as_float(state.get("hwm_hurdle_share_price"), hwm_share))
    prev_accrued = as_float(state.get("accrued_perf_fee_usd"), 0.0)
    prev_pre_perf = as_float(state.get("pre_perf_net_equity_usd"), ctx.prev_net + prev_accrued)
    period_key = _fee_period_key(ctx.ts_ms, cfg.perf_fee_crystallization)
    prev_period = str(state.get("perf_fee_period") or period_key)
    eff_period_key = prev_period if book.nav_guard_triggered else period_key
    perf_fee_usd = 0.0  # crystallized this tick
    mgmt_hours = 0.0 if book.nav_guard_triggered else ctx.accrual_hours
    tier0_hurdle_growth = (
        1.0 + (max(0.0, float(cta.tier0_apr_cta)) / 100.0) * (mgmt_hours / HOURS_PER_YEAR)
        if (cfg.perf_fee_hurdle_tier0 and mgmt_hours > 0.0)
        else 1.0
    )

    def _child_idle_reserve_frac(s_info: dict[str, Any]) -> float:
        s_eq_f = as_float(s_info.get("equity_usd"), 0.0)
        # Operational margin buffer (free_cash_usd) on an active sleeve with open positions is active risk capital;
        # unswept free_cash_usd on a completely flat sleeve (positions_count == 0) is idle passive cash.
        is_flat_sleeve = int(as_float(s_info.get("positions_count"), 0.0)) == 0
        free_f = (
            (max(0.0, as_float(s_info.get("free_cash_usd"), 0.0)) / s_eq_f)
            if (is_flat_sleeve and s_eq_f > 0.0 and s_info.get("free_cash_usd") is not None)
            else 0.0
        )
        return min(
            1.0,
            max(0.0, as_float(s_info.get("swept_share"), 0.0))
            + max(0.0, as_float(s_info.get("internal_hlp_share"), 0.0))
            + free_f,
        )

    child_passive_reserve_share = sum(
        max(0.0, pre_rebal_actual_weights.get(sk, 0.0)) * _child_idle_reserve_frac(ctx.sleeves.get(sk) or ctx.frozen_books.get(sk) or {})
        for sk in pre_rebal_actual_weights
        if sk not in ("tier0_lending_reserve", "hlp_savings_reserve", "hyperevm_yield_stack", "crisis_cta")
    )
    cta_gross_lev_fee = sum(abs(sw) for sw in cta.signed_prev_w.values())
    cta_idle_fee_share = (
        max(
            0.0,
            min(
                cfg.cta_max_idle_collateral_share, 1.0 - cta_gross_lev_fee * max(0.0, cfg.cta_margin_requirement_ratio)
            ),
        )
        if cfg.enable_cta_collateral_yield
        else 0.0
    )
    passive_reserve_share = max(
        0.0,
        min(
            1.0,
            pre_rebal_actual_weights.get("tier0_lending_reserve", 0.0)
            + pre_rebal_actual_weights.get("uninvested_cash", 0.0)
            + pre_rebal_actual_weights.get("hlp_savings_reserve", 0.0)
            + pre_rebal_actual_weights.get("hyperevm_yield_stack", 0.0)
            + pre_rebal_actual_weights.get("crisis_cta", 0.0) * cta_idle_fee_share
            + child_passive_reserve_share,
        ),
    )
    mgmt_fee_base_mult = 1.0 if cfg.charge_mgmt_fee_on_passive_reserves else max(0.0, 1.0 - passive_reserve_share)

    if book.nav_guard_triggered:
        mgmt_fee_usd = 0.0
        pre_perf_net = max(prev_pre_perf, 1.0)
        accrued_perf_fee_usd = round(prev_accrued, 4)
    elif prev_period != period_key and ctx.prior_deferred_hours > 0.0:
        # Prior tick in the old period was NAV-guard clamped: apply confirmed return BEFORE crystallizing!
        if cfg.perf_fee_hurdle_tier0:
            hwm_hurdle_share = max(hwm_share, hwm_hurdle_share * tier0_hurdle_growth)
        eff_hwm_cryst = max(hwm_share, hwm_hurdle_share) if cfg.perf_fee_hurdle_tier0 else hwm_share
        pre_fee = prev_pre_perf * (1.0 + tick_gross_ret)
        mgmt_fee_usd = (
            round(pre_fee * mgmt_fee_base_mult * (cfg.mgmt_fee_annual_pct / 100.0 / HOURS_PER_YEAR) * mgmt_hours, 4)
            if mgmt_hours > 0
            else 0.0
        )
        pre_perf_after_move = max(pre_fee - mgmt_fee_usd, 1.0)
        if cfg.perf_fee_pct > 0 and start_cap > 0:
            cand_share_cryst = pre_perf_after_move / start_cap
            if cand_share_cryst > eff_hwm_cryst:
                perf_fee_usd = round((cand_share_cryst - eff_hwm_cryst) * start_cap * (cfg.perf_fee_pct / 100.0), 4)
        pre_perf_net = max(pre_perf_after_move - perf_fee_usd, 1.0)
        if perf_fee_usd > 0 and start_cap > 0:
            hwm_share = max(hwm_share, round(pre_perf_net / start_cap, 6))
            hwm_hurdle_share = max(hwm_hurdle_share, hwm_share)
        accrued_perf_fee_usd = 0.0
    else:
        cryst_clamped_by_loss = False
        if prev_period != period_key and prev_accrued > 0 and start_cap > 0:
            # Cap crystallized prior-period fee by post-boundary-move HWM excess so a boundary loss
            # never locks in a phantom performance fee, while new-period gains accrue in the new period.
            # Because ``post_move_net`` already includes ``mgmt_hours`` of benchmark growth, advance
            # the Tier-0 hurdle by ``tier0_hurdle_growth`` on this boundary check too.
            hurdle_at_tick_end = (
                max(hwm_share, hwm_hurdle_share * tier0_hurdle_growth) if cfg.perf_fee_hurdle_tier0 else hwm_share
            )
            post_move_fee_base = prev_pre_perf * (1.0 + tick_gross_ret)
            est_mgmt = (
                round(
                    post_move_fee_base
                    * mgmt_fee_base_mult
                    * (cfg.mgmt_fee_annual_pct / 100.0 / HOURS_PER_YEAR)
                    * mgmt_hours,
                    4,
                )
                if mgmt_hours > 0
                else 0.0
            )
            post_move_net = max(post_move_fee_base - est_mgmt, 1.0)
            max_cryst = max(
                0.0,
                round((post_move_net / start_cap - hurdle_at_tick_end) * start_cap * (cfg.perf_fee_pct / 100.0), 4),
            )
            accrued_r = round(prev_accrued, 4)
            perf_fee_usd = min(accrued_r, max_cryst)
            if perf_fee_usd > 0:
                if max_cryst < accrued_r:
                    # Boundary tick eroded part of prior-period gain: deduct capped fee from post-move net
                    # and ratchet HWM strictly to the post-loss net share (never the pre-loss peak!).
                    # Persist the elapsed Tier-0 benchmark growth consistently on this boundary path too.
                    cryst_clamped_by_loss = True
                    mgmt_fee_usd = est_mgmt
                    pre_perf_net = max(post_move_net - perf_fee_usd, 1.0)
                    hwm_share = max(hwm_share, round(pre_perf_net / start_cap, 6))
                    hwm_hurdle_share = max(hurdle_at_tick_end, hwm_share)
                else:
                    prev_pre_perf = prev_pre_perf - perf_fee_usd
                    hwm_share = max(hwm_share, round(prev_pre_perf / start_cap, 6))
                    hwm_hurdle_share = max(hwm_hurdle_share, hwm_share)
        if not cryst_clamped_by_loss:
            pre_fee = prev_pre_perf * (1.0 + tick_gross_ret)
            mgmt_fee_usd = (
                round(pre_fee * mgmt_fee_base_mult * (cfg.mgmt_fee_annual_pct / 100.0 / HOURS_PER_YEAR) * mgmt_hours, 4)
                if mgmt_hours > 0
                else 0.0
            )
            pre_perf_net = max(pre_fee - mgmt_fee_usd, 1.0)
            if cfg.perf_fee_hurdle_tier0:
                hwm_hurdle_share = max(hwm_share, hwm_hurdle_share * tier0_hurdle_growth)
            else:
                hwm_hurdle_share = hwm_share
        elif not cfg.perf_fee_hurdle_tier0:
            hwm_hurdle_share = hwm_share
        eff_hwm_accrue = max(hwm_share, hwm_hurdle_share) if cfg.perf_fee_hurdle_tier0 else hwm_share
        accrued_perf_fee_usd = 0.0
        if cfg.perf_fee_pct > 0 and start_cap > 0:
            cand_share = pre_perf_net / start_cap
            if cand_share > eff_hwm_accrue:
                accrued_perf_fee_usd = round((cand_share - eff_hwm_accrue) * start_cap * (cfg.perf_fee_pct / 100.0), 4)

    net_equity = round(pre_perf_net - accrued_perf_fee_usd, 2)
    net_share = round(net_equity / start_cap, 6) if start_cap > 0 else 1.0
    net_ret_pct = round((net_share - 1.0) * 100.0, 4)
    tick_net_delta_actual = net_equity - ctx.prev_net
    tick_net_delta_additive = (
        sum(book.sleeve_tick_pnl.values())
        - gross.rebal_cost_usd
        - mgmt_fee_usd
        - perf_fee_usd
        - (accrued_perf_fee_usd - prev_accrued)
    )
    tick_fee_accrual_rounding = (
        (tick_net_delta_actual - tick_net_delta_additive) if not book.nav_guard_triggered else 0.0
    )
    cum_fee_accrual_rounding = round(
        as_float(state.get("cum_fee_accrual_rounding_usd")) + tick_fee_accrual_rounding,
        4,
    )
    return FeeSettlement(
        eff_period_key=eff_period_key,
        passive_reserve_share=passive_reserve_share,
        mgmt_fee_base_mult=mgmt_fee_base_mult,
        mgmt_fee_usd=mgmt_fee_usd,
        perf_fee_usd=perf_fee_usd,
        pre_perf_net=pre_perf_net,
        hwm_share=hwm_share,
        hwm_hurdle_share=hwm_hurdle_share,
        accrued_perf_fee_usd=accrued_perf_fee_usd,
        net_equity=net_equity,
        net_share=net_share,
        net_ret_pct=net_ret_pct,
        cum_fee_accrual_rounding=cum_fee_accrual_rounding,
    )


@dataclass(frozen=True, slots=True)
class CostReconciliation:
    """Reconcile the cumulative cost deducted from NAV with the portfolio journals."""

    tick_overlay_rebal_cost: float
    eff_cum_pa_rebal_cost: float
    hist_bootstrap_cost: float
    reconstructed_cum_rebal_cost: float
    rebal_cost_reconciliation_adj_usd: float
    eff_cum_rebal_cost: float


def _reconcile_costs(
    ctx: TickContext,
    book: MarkedPortfolio,
    decision: RebalanceDecision,
    gross: GrossSettlement,
) -> CostReconciliation:
    ticks_path = ctx.ticks_path
    hist_rebal_sum = 0.0
    if ctx.rebal_path.is_file():
        try:
            # A tail sweep's cost is taken from the ticks below (``hist_tail_sweep_cost``).
            _rdf = without_tail_sweeps(pd.read_parquet(ctx.rebal_path))
            if not _rdf.empty and "cost_usd" in _rdf.columns:
                hist_rebal_sum = float(_numeric_column(_rdf, "cost_usd").fillna(0.0).abs().sum())
        except Exception:
            hist_rebal_sum = 0.0
    tick_overlay_rebal_cost = 0.0 if book.nav_guard_triggered else gross.overlay_rebal_cost_usd
    eff_cum_pa_rebal_cost = round(
        as_float(ctx.state.get("cum_portable_alpha_rebal_cost_usd"), 0.0) + tick_overlay_rebal_cost,
        4,
    )
    hist_bootstrap_cost = as_float(ctx.state.get("bootstrap_cost_usd"), 0.0)
    if book.is_initial:
        hist_bootstrap_cost = round(gross.physical_rebal_cost_usd, 4)
    elif hist_bootstrap_cost <= 0.0 and ticks_path.is_file():
        try:
            _tdf = pd.read_parquet(ticks_path)
            if not _tdf.empty:
                r0 = _tdf.iloc[0]
                r0_reb = (
                    abs(as_float(r0.get("rebalance_cost_usd"), 0.0)) if "rebalance_cost_usd" in _tdf.columns else 0.0
                )
                r0_ov = (
                    abs(as_float(r0.get("overlay_rebal_cost_usd"), 0.0))
                    if "overlay_rebal_cost_usd" in _tdf.columns
                    else 0.0
                )
                r0_phys = max(0.0, r0_reb - r0_ov)
                if r0_phys > 0.0 and not bool(r0.get("rebalanced", False)):
                    hist_bootstrap_cost = round(r0_phys, 4)
                elif "equity_usd" in _tdf.columns and not bool(r0.get("rebalanced", False)):
                    gap0 = ctx.start_cap - as_float(r0.get("equity_usd"), ctx.start_cap) - r0_ov
                    if 0.0 < gap0 <= ctx.start_cap * 0.002:
                        hist_bootstrap_cost = round(gap0, 4)
        except Exception as exc:
            # Intentional broad catch: best-effort historical bootstrap-cost detection (pandas/pyarrow errors).
            logger.warning("autopilot_bootstrap_cost_detect_failed path=%s: %s", ticks_path, safe_exc_summary(exc))
    tick_nav_rebal_cost = 0.0 if book.nav_guard_triggered else gross.rebal_cost_usd
    nav_deducted_cum_rebal_cost = round(
        as_float(ctx.state.get("cum_rebalance_cost_usd"), 0.0) + tick_nav_rebal_cost,
        4,
    )
    hist_tail_sweep_cost = 0.0
    if ticks_path.is_file():
        try:
            _tdf_ts = pd.read_parquet(ticks_path)
            if len(_tdf_ts) >= 2 and "rebalance_cost_usd" in _tdf_ts.columns and "rebalanced" in _tdf_ts.columns:
                _sub_ts = _tdf_ts.iloc[1:]
                _reb_mask = _sub_ts["rebalanced"].fillna(False).astype(bool)
                _non_reb = _sub_ts[~_reb_mask]
                if not _non_reb.empty:
                    _nr_reb = _numeric_column(_non_reb, "rebalance_cost_usd").fillna(0.0).abs()
                    _nr_ov = (
                        _numeric_column(_non_reb, "overlay_rebal_cost_usd").fillna(0.0).abs()
                        if "overlay_rebal_cost_usd" in _non_reb.columns
                        else 0.0
                    )
                    hist_tail_sweep_cost = float(np.maximum(0.0, _nr_reb - _nr_ov).sum())
        except Exception:
            hist_tail_sweep_cost = 0.0
    tick_phys_rebal_cost = 0.0 if book.nav_guard_triggered else gross.physical_rebal_cost_usd
    cur_tail_sweep_cost = tick_phys_rebal_cost if (not book.is_initial and not decision.should_rebalance) else 0.0
    reconstructed_cum_rebal_cost = round(
        hist_bootstrap_cost + hist_rebal_sum + eff_cum_pa_rebal_cost + hist_tail_sweep_cost + cur_tail_sweep_cost,
        4,
    )
    rebal_cost_reconciliation_adj_usd = round(
        reconstructed_cum_rebal_cost - nav_deducted_cum_rebal_cost,
        4,
    )
    eff_cum_rebal_cost = nav_deducted_cum_rebal_cost
    return CostReconciliation(
        tick_overlay_rebal_cost=tick_overlay_rebal_cost,
        eff_cum_pa_rebal_cost=eff_cum_pa_rebal_cost,
        hist_bootstrap_cost=hist_bootstrap_cost,
        reconstructed_cum_rebal_cost=reconstructed_cum_rebal_cost,
        rebal_cost_reconciliation_adj_usd=rebal_cost_reconciliation_adj_usd,
        eff_cum_rebal_cost=eff_cum_rebal_cost,
    )
