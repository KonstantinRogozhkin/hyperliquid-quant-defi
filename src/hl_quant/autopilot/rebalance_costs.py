"""Price the proposed rotation and determine when its expected carry covers trading costs."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

from hl_quant.autopilot.allocation_limits import AllocationSnapshot
from hl_quant.autopilot.config import (
    SLEEVE_REBALANCE_COST_BPS,
    AutopilotConfig,
    logger,
)
from hl_quant.autopilot.expected_returns import compute_rebalance_expected_daily_carry_usd
from hl_quant.autopilot.rebalance_plan import PlannedTransfers, RebalanceBands
from hl_quant.autopilot.sleeve_quality import _sleeve_health_baseline_equity_usd
from hl_quant.autopilot.tick_inputs import _ALPHA_SLEEVES, TickContext
from hl_quant.common.io import dict_or_empty
from hl_quant.common.num import as_float
from hl_quant.hl_portfolio_netting import compute_rebalance_flow_netting
from hl_quant.log_safety import safe_exc_summary


def _paid_flow_usd(netting_doc: dict[str, Any]) -> tuple[float, float]:
    """``(gross flow, crossed flow)`` of the sleeves other than Crisis-CTA, whose fees are not in the netted cost.

    An order of the CTA crossed with a sleeve's saves the sleeve its own side only.
    """
    gross = crossed = 0.0
    for row in netting_doc.get("per_coin") or []:
        flows = {k: as_float(v) for k, v in dict_or_empty(row.get("sleeves")).items()}
        bought = sum(v for v in flows.values() if v > 0.0)
        sold = -sum(v for v in flows.values() if v < 0.0)
        for sleeve, flow in flows.items():
            if sleeve != "crisis_cta" and flow != 0.0:
                gross += abs(flow)
                crossed += abs(flow) * min(bought, sold) / (bought if flow > 0.0 else sold)
    return gross, crossed


@dataclass(frozen=True, slots=True)
class RebalanceCosts:
    """Shared fee basis for planned and executed flows, including initial allocation."""

    cfg: AutopilotConfig
    sleeves: dict[str, dict[str, Any]]
    gross_before_rebal: float
    # One-way cost of the lots the stack holds now (``stack_leg_cost_bps``); None when it holds none.
    stack_bps: float | None = None
    # One-way cost of Crisis-CTA's whole book at this tick's weights, in bps of its capital.
    cta_bps: float = 0.0
    # ``portfolio.pt_series.unbooked_loss``: a loss on PT lots that is not in their marks yet.
    stack_unbooked: tuple[float, float] = (math.inf, 0.0)
    # ``portfolio.pt_series.stack_sale``: dollars of the stack in the order they leave it, each with its one-way cost in bps.
    stack_sale: tuple[tuple[float, float], ...] = ()

    def bps(self, k_name: str) -> float:
        if self.cfg.use_sleeve_maker_rebalance_costs:
            return min(self.cfg.rebalance_cost_bps, SLEEVE_REBALANCE_COST_BPS.get(k_name, self.cfg.rebalance_cost_bps))
        return self.cfg.rebalance_cost_bps

    def effective_flow_bps(self, tgt_w: dict[str, float], act_w: dict[str, float]) -> float:
        """Turnover-weighted ALO maker bps for flow netting when per-sleeve maker costs are enabled."""
        if not self.cfg.use_sleeve_maker_rebalance_costs:
            return float(self.cfg.rebalance_cost_bps)
        num = 0.0
        den = 0.0
        for k_name in sorted(set(tgt_w) | set(act_w)):
            if k_name in self.reserves:
                continue
            dw = abs(as_float(tgt_w.get(k_name), 0.0) - as_float(act_w.get(k_name), 0.0))
            if dw > 1e-9:
                num += dw * self.bps(k_name)
                den += dw
        return round(num / den, 4) if den > 1e-9 else float(self.cfg.rebalance_cost_bps)

    reserves = ("uninvested_cash", "tier0_lending_reserve", "hlp_savings_reserve", "hyperevm_yield_stack", "crisis_cta")

    def yield_stack_leg_cost_usd(self, amount_usd: float) -> float:
        """One-way cost of moving ``amount_usd`` into or out of the Yield Stack (bridge, PT swap, mint/redeem).

        Money that comes in is spread over the lots, so it costs what the lots cost by share. 0 when
        ``yield_stack_rebalance_cost_bps`` is 0 (legacy: the stack counted as a free reserve).
        """
        flat = max(0.0, float(self.cfg.yield_stack_rebalance_cost_bps))
        return max(0.0, amount_usd) * (flat if self.stack_bps is None else self.stack_bps) / 1e4

    def yield_stack_flow_cost_usd(self, tgt_w: dict[str, float], act_w: dict[str, float], gross_usd: float) -> float:
        """Cost of the stack's own leg in a rebalance. The stack stays in ``reserves`` so the
        trading-fee sum never counts it; this charges its leg instead. The cash of the stack leaves first and for free,
        lots whose loss is not booked yet leave last (``portfolio.issuer_peg.shares_after_transfer``), and what is
        sold of them pays that loss here.
        """
        sold = as_float(act_w.get("hyperevm_yield_stack")) - as_float(tgt_w.get("hyperevm_yield_stack"))
        booked_first, loss = self.stack_unbooked
        gross = max(0.0, gross_usd)
        left, cost = gross * abs(sold), 0.0
        for usd, bps in self.stack_sale if sold > 0.0 else ():
            cost += min(left, usd) * bps / 1e4
            left -= min(left, usd)
        return cost + self.yield_stack_leg_cost_usd(left) + loss * max(0.0, gross * sold - booked_first)

    def cta_flow_cost_usd(self, tgt_w: dict[str, float], act_w: dict[str, float], gross_usd: float) -> float:
        """Cost of giving Crisis-CTA more or less capital: every leg of its book is traded in proportion.

        Turnover inside its weights is charged apart (``cta_cost_ret``), on the capital it held before.
        """
        dw = abs(as_float(tgt_w.get("crisis_cta")) - as_float(act_w.get("crisis_cta")))
        return max(0.0, gross_usd) * dw * self.cta_bps / 1e4

    @property
    def min_deployed(self) -> float:
        return max(0.0, min(1.0, float(self.cfg.min_rebalance_cost_deployed_frac)))

    def deployed(self, k_name: str, tgt_v: float, act_v: float) -> float:
        dep_raw = max(0.0, min(1.0, as_float((self.sleeves.get(k_name) or {}).get("deployed_frac"), 1.0)))
        if self.cfg.sweep_all_idle_cash and tgt_v < act_v - 1e-9:
            return dep_raw
        return max(self.min_deployed, dep_raw)

    def traded_notional_per_usd(self, k_name: str, tgt_v: float, act_v: float) -> float:
        """Gross notional the sleeve trades per $1 of allocation moved.

        Fees are paid on notional, while ``deployed_frac`` is locked margin: an XS book at 1.2x gross on 4x
        margin has 0.3 deployed. Same basis as the overlay's cost (``overlay_settlement``).
        """
        dep = self.deployed(k_name, tgt_v, act_v)
        info = self.sleeves.get(k_name) or {}
        if as_float(info.get("deployed_frac"), 1.0) <= 0.0:
            return dep
        return max(dep, as_float(info.get("leverage"), dep))

    def trading_cost_usd(
        self,
        tgt_w: dict[str, float],
        act_w: dict[str, float],
        gross_usd: float,
        only: set[str] | None = None,
    ) -> float:
        """One-way fees of every trading sleeve's leg. Each leg pays in full: the other side of the move is
        either a free reserve or another sleeve that trades, and pays, its own notional.
        """
        return sum(
            max(0.0, gross_usd)
            * abs(tgt_w.get(k, 0.0) - act_w.get(k, 0.0))
            * self.traded_notional_per_usd(k, tgt_w.get(k, 0.0), act_w.get(k, 0.0))
            * (self.bps(k) / 1e4)
            for k in sorted(set(tgt_w) | set(act_w))
            if k not in self.reserves and (only is None or k in only)
        )

    def netting_savings(
        self,
        *,
        naive_cost_usd: float,
        tgt_w: dict[str, float],
        act_w: dict[str, float],
        netting_doc: dict[str, Any],
    ) -> float:
        """Normalize exposure-based netting savings onto the allocation-based cost basis.

        When sleeves hold >1 HyperCore leg per $1 of allocation (e.g. Stat-Arb 2 legs vs CEXxDEX 1 leg),
        subtracting raw flow savings from allocation-based naive cost could zero out fees even while
        residual unnetted orders remain. Scaling the cap by ``part_cost_usd * (netted_offset / gross_flow)``
        guarantees partial netting leaves proportional fees on residual trades.
        """
        # Crossed flow saves the fee on both of its sides, as both are in the naive cost.
        raw_savings = max(
            0.0,
            as_float(netting_doc.get("estimated_fee_savings_usd")),
            as_float(netting_doc.get("gross_fee_savings_usd")),
        )
        if naive_cost_usd <= 0.0 or raw_savings <= 0.0:
            return 0.0
        gross_flow = max(0.0, as_float(netting_doc.get("gross_flow_notional_usd")))
        netted_offset = max(0.0, as_float(netting_doc.get("netted_offset_usd")))
        if netted_offset > 1e-6 and "crisis_cta" in (netting_doc.get("participating_sleeves") or []):
            gross_flow, paid_offset = _paid_flow_usd(netting_doc)
            raw_savings *= paid_offset / netted_offset
            netted_offset = paid_offset
        if gross_flow <= 1e-6 or netted_offset <= 1e-6:
            return 0.0
        eff_frac = max(0.0, min(1.0, netted_offset / gross_flow))
        part_raw = netting_doc.get("participating_sleeves")
        if isinstance(part_raw, list) and part_raw:
            part_set = {str(s) for s in part_raw}
            part_cost_raw = self.trading_cost_usd(tgt_w, act_w, self.gross_before_rebal, only=part_set)
            part_cost_usd = min(naive_cost_usd, part_cost_raw)
        else:
            part_cost_usd = naive_cost_usd
        return round(min(raw_savings, part_cost_usd * eff_frac), 4)


@dataclass(frozen=True, slots=True)
class RotationQuote:
    """Projected carry and costs for the constrained rotation before the final decision."""

    flow_netting: dict[str, Any]
    est_naive_cost_usd: float
    est_flow_netting_savings_usd: float
    est_rebal_cost_usd: float
    payback_uncertainty_diag: dict[str, Any]
    delta_expected_daily_net_carry_usd: float
    expected_7d_yield_uplift_usd: float
    rebalance_payback_days_est: float | None
    rebal_payback_ok: bool
    policy_floor_cold_start_payback_override: bool
    point_delta_expected_daily_net_carry_usd: float
    eff_deadband_pct: float
    eff_deadband_triggered: bool
    eff_rebal_cooldown_ok: bool
    est_yield_stack_cost_usd: float = 0.0
    est_cta_cost_usd: float = 0.0


def _price_rotation(
    ctx: TickContext,
    allocation: AllocationSnapshot,
    bands: RebalanceBands,
    plan: PlannedTransfers,
    costs: RebalanceCosts,
) -> RotationQuote:
    cta = allocation.cta
    model = allocation.model
    breaches = allocation.breaches
    cfg = ctx.cfg
    sleeves = ctx.sleeves
    is_initial = allocation.book.is_initial
    gross_before_rebal = allocation.holdings.gross_before_rebal
    actual_weights = allocation.limits.actual_weights
    planned_exec_weights = plan.planned_exec_weights
    # Compute genuine current-rebalance cross-sleeve coin flow netting (never from stale prior-holdings overlap)
    flow_netting: dict[str, Any] = {
        "gross_flow_notional_usd": 0.0,
        "net_flow_notional_usd": 0.0,
        "matched_one_way_notional_usd": 0.0,
        "netted_offset_usd": 0.0,
        "netted_notional_usd": 0.0,
        "netting_efficiency_pct": 0.0,
        "estimated_fee_savings_usd": 0.0,
        "per_coin": [],
    }
    if not is_initial and gross_before_rebal > 0.0:
        try:
            cand_target_alloc = {k: gross_before_rebal * w for k, w in planned_exec_weights.items()}
            flow_netting = compute_rebalance_flow_netting(
                ctx.data_root,
                prev_alloc_usd=allocation.book.alloc_usd,
                target_alloc_usd=cand_target_alloc,
                cta_state={"weights": cta.cta_snap["weights"]},
                prev_cta_state=cta.cta_state,
                est_fee_bps=cfg.rebalance_cost_bps,
            )
        except Exception as exc:
            # Intentional broad catch: flow netting is an optional cost optimization; the un-netted plan stays in force.
            logger.warning("autopilot_rebalance_flow_netting_failed: %s", safe_exc_summary(exc))
    est_naive_cost_usd = (
        costs.trading_cost_usd(planned_exec_weights, actual_weights, gross_before_rebal)
        if not is_initial
        else 0.0
    )
    est_flow_netting_savings_usd = costs.netting_savings(
        naive_cost_usd=est_naive_cost_usd,
        tgt_w=planned_exec_weights,
        act_w=actual_weights,
        netting_doc=flow_netting,
    )
    est_yield_stack_cost_usd = (
        costs.yield_stack_flow_cost_usd(planned_exec_weights, actual_weights, gross_before_rebal)
        if not is_initial
        else 0.0
    )
    cta_floor_eff_pb = min(cfg.min_crisis_cta_floor_weight, cfg.max_directional_weight)
    cta_floor_funding = bool(
        planned_exec_weights.get("crisis_cta", 0.0) > actual_weights.get("crisis_cta", 0.0) + 0.005
        and allocation.holdings.cta_active_now
        and cta_floor_eff_pb > 0.0
        and actual_weights.get("crisis_cta", 0.0) < cta_floor_eff_pb - 0.005
    )
    # A hedge below its floor is funded whatever its entry costs, so that cost does not weigh on the plan's payback.
    est_cta_cost_usd = (
        0.0
        if is_initial or cta_floor_funding
        else costs.cta_flow_cost_usd(planned_exec_weights, actual_weights, gross_before_rebal)
    )
    est_rebal_cost_usd = (
        max(0.0, est_naive_cost_usd - est_flow_netting_savings_usd) + est_yield_stack_cost_usd + est_cta_cost_usd
    )

    delta_expected_daily_net_carry_usd = 0.0
    payback_uncertainty_diag: dict[str, Any] = {
        "enabled": bool(cfg.enable_uncertainty_adjusted_payback),
        "point_delta_daily_usd": 0.0,
        "adjusted_delta_daily_usd": 0.0,
        "increased_sleeve_adjustments": {},
    }
    if not is_initial and gross_before_rebal > 0.0:
        delta_expected_daily_net_carry_usd, payback_uncertainty_diag = compute_rebalance_expected_daily_carry_usd(
            actual_weights,
            planned_exec_weights,
            sleeves,
            gross_equity_usd=gross_before_rebal,
            cfg=cfg,
            tier0_apr_pct=cta.tier0_apr_cta,
        )
    expected_7d_yield_uplift_usd = round(delta_expected_daily_net_carry_usd * 7.0, 4)
    rebalance_payback_days_est = (
        round(est_rebal_cost_usd / delta_expected_daily_net_carry_usd, 2)
        if (est_rebal_cost_usd > 0.01 and delta_expected_daily_net_carry_usd > 1e-9)
        else None
    )

    rebal_payback_ok = True
    policy_floor_cold_start_payback_override = False
    point_delta_expected_daily_net_carry_usd = as_float(
        payback_uncertainty_diag.get("point_delta_daily_usd"),
        delta_expected_daily_net_carry_usd,
    )
    if (
        not is_initial
        and not breaches.risk_emergency_breach
        and (cfg.max_rebalance_payback_days > 0.0 or cfg.min_rebalance_gain_to_cost_ratio > 0.0)
        and bands.deadband_triggered
    ):
        if est_rebal_cost_usd > 0.01:
            uplift_d = delta_expected_daily_net_carry_usd
            gain_horizon_d = (
                max(1.0, float(cfg.rebalance_gain_horizon_days), float(cfg.reserve_to_alpha_gain_horizon_days))
                if (bands.is_reserve_to_alpha and cfg.reserve_to_alpha_gain_horizon_days > 0.0)
                else max(1.0, float(cfg.rebalance_gain_horizon_days))
            )
            eff_max_payback_d = (
                max(
                    float(cfg.max_rebalance_payback_days),
                    gain_horizon_d / max(float(cfg.min_rebalance_gain_to_cost_ratio), 1.0),
                )
                if (
                    bands.is_reserve_to_alpha
                    and cfg.reserve_to_alpha_gain_horizon_days > 0.0
                    and cfg.max_rebalance_payback_days > 0.0
                )
                else float(cfg.max_rebalance_payback_days)
            )
            payback_ok = (
                (uplift_d > 0.0 and (est_rebal_cost_usd / uplift_d) < eff_max_payback_d)
                if eff_max_payback_d > 0.0
                else True
            )
            gain_ratio_ok = (
                (gain_horizon_d * uplift_d >= cfg.min_rebalance_gain_to_cost_ratio * est_rebal_cost_usd)
                if cfg.min_rebalance_gain_to_cost_ratio > 0.0
                else True
            )
            rebal_payback_ok = payback_ok and gain_ratio_ok
            # Break the brand-new-epoch / cold-start policy-floor deadlock: when an explicit
            # policy-floor alpha sleeve sits at ~0% actual weight (e.g. freshly upgraded RL ensemble
            # with obs_days <= 1 whose uncertainty LCB collapses to Tier-0 < Yield Stack APR), allow
            # controlled step-clamped entry if the honest point-estimate carry uplift strictly
            # clears BOTH the payback-days and gain-to-cost hurdles and the sleeve is healthy.
            if (
                not rebal_payback_ok
                and cfg.enable_policy_floor_fast_path
                and cfg.enable_uncertainty_adjusted_payback
                and point_delta_expected_daily_net_carry_usd > 1e-9
            ):
                has_cold_start_policy_floor_sleeve = any(
                    model.post_ewma_floors.get(k, 0.0) >= 0.03
                    and (model.post_ewma_floors.get(k, 0.0) - actual_weights.get(k, 0.0)) >= 0.03
                    and actual_weights.get(k, 0.0) < 0.5 * model.post_ewma_floors.get(k, 0.0)
                    and planned_exec_weights.get(k, 0.0) >= 0.03
                    and k not in breaches.quarantined_sleeves_set
                    and as_float(breaches.cusum_budget_scales_tick.get(k), 1.0) >= 0.75
                    and int(as_float((sleeves.get(k) or {}).get("positions_count"), 0.0)) > 0
                    and as_float((sleeves.get(k) or {}).get("trailing_dd_pct"), 0.0) < cfg.sleeve_dd_stop_pct
                    and as_float((sleeves.get(k) or {}).get("equity_usd"), 0.0)
                    >= _sleeve_health_baseline_equity_usd(sleeves.get(k) or {}, 0.0) * 0.995
                    for k in _ALPHA_SLEEVES
                )
                if has_cold_start_policy_floor_sleeve:
                    pt_payback_ok = (
                        (est_rebal_cost_usd / point_delta_expected_daily_net_carry_usd) < eff_max_payback_d
                        if eff_max_payback_d > 0.0
                        else True
                    )
                    pt_gain_ratio_ok = (
                        (
                            gain_horizon_d * point_delta_expected_daily_net_carry_usd
                            >= cfg.min_rebalance_gain_to_cost_ratio * est_rebal_cost_usd
                        )
                        if cfg.min_rebalance_gain_to_cost_ratio > 0.0
                        else True
                    )
                    if pt_payback_ok and pt_gain_ratio_ok:
                        rebal_payback_ok = True
                        policy_floor_cold_start_payback_override = True
        else:
            # Close the zero-cost negative-carry loophole: even a 0-fee transfer must not
            # degrade expected daily carry (except activating an under-floor Crisis-CTA hedge).
            rebal_payback_ok = (delta_expected_daily_net_carry_usd > 1e-9) or cta_floor_funding

    # Guard paid non-policy Yield Stack exits even when FixedTargetPolicy disables global payback gating.
    if (
        rebal_payback_ok
        and not is_initial
        and not breaches.risk_emergency_breach
        and not breaches.hard_breach
        and bands.deadband_triggered
        and est_rebal_cost_usd > 0.01
        and cfg.yield_stack_rebalance_cost_bps > 0.0
    ):
        actual_ys = actual_weights.get("hyperevm_yield_stack", 0.0)
        planned_ys = planned_exec_weights.get("hyperevm_yield_stack", 0.0)
        ys_policy_floor = min(actual_ys, max(0.0, float(cfg.max_yield_stack_weight)))
        if actual_ys > 0.01 and planned_ys < ys_policy_floor - 0.01:
            max_ys_exit_payback_d = max(float(cfg.yield_stack_switch_payback_days) * 2.0, 28.0)
            if (
                delta_expected_daily_net_carry_usd <= 0.0
                or (est_rebal_cost_usd / delta_expected_daily_net_carry_usd) > max_ys_exit_payback_d
            ):
                rebal_payback_ok = False

    is_zero_cost_carry_uplift = (
        (not is_initial)
        and est_rebal_cost_usd <= 0.01
        and delta_expected_daily_net_carry_usd > 0.0
        and cfg.zero_cost_rebalance_min_interval_hours > 0.0
    )
    eff_rebal_cooldown_ok = bands.rebal_cooldown_ok
    eff_deadband_pct = bands.effective_deadband_pct
    eff_deadband_triggered = bands.deadband_triggered
    if is_zero_cost_carry_uplift:
        zc_eff_h = max(
            0.0,
            float(cfg.zero_cost_rebalance_min_interval_hours)
            - min(bands.eff_jitter_h, 0.25 * float(cfg.zero_cost_rebalance_min_interval_hours)),
        )
        eff_rebal_cooldown_ok = (
            bands.last_rebal_ms <= 0 or ((ctx.ts_ms - bands.last_rebal_ms) / 3_600_000.0) >= zc_eff_h
        )
        if cfg.zero_cost_rebalance_deadband_pct > 0.0:
            eff_deadband_pct = min(eff_deadband_pct, cfg.zero_cost_rebalance_deadband_pct)
            eff_deadband_triggered = bands.deadband_triggered or (
                bands.max_drift_pct >= cfg.zero_cost_rebalance_deadband_pct
            )
    return RotationQuote(
        flow_netting=flow_netting,
        est_naive_cost_usd=est_naive_cost_usd,
        est_flow_netting_savings_usd=est_flow_netting_savings_usd,
        est_rebal_cost_usd=est_rebal_cost_usd,
        payback_uncertainty_diag=payback_uncertainty_diag,
        delta_expected_daily_net_carry_usd=delta_expected_daily_net_carry_usd,
        expected_7d_yield_uplift_usd=expected_7d_yield_uplift_usd,
        rebalance_payback_days_est=rebalance_payback_days_est,
        rebal_payback_ok=rebal_payback_ok,
        policy_floor_cold_start_payback_override=policy_floor_cold_start_payback_override,
        point_delta_expected_daily_net_carry_usd=point_delta_expected_daily_net_carry_usd,
        eff_deadband_pct=eff_deadband_pct,
        eff_deadband_triggered=eff_deadband_triggered,
        eff_rebal_cooldown_ok=eff_rebal_cooldown_ok,
        est_yield_stack_cost_usd=est_yield_stack_cost_usd,
        est_cta_cost_usd=est_cta_cost_usd,
    )
